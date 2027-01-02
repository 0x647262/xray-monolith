// vkTextureVideo.cpp : VK_TextureRegistry's video textures (staging ring, per-frame upload). See vkTexture.h.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "vkTexture.h"
#include "vkBarrier.h"
#include "vkRenderTarget.h"
#include "vkLog.h"

#include <new>
#include <atomic>
#include <algorithm>
#include <cstring>

// ---------------------------------------------------------------------------
// Video textures
// ---------------------------------------------------------------------------
// One more slice than frames in flight. Frame N's copy is recorded in frame N+1 and known finished only
// when frame N+3 begins (it waits for the frame R5_FRAMES_IN_FLIGHT back), so the slice it read must
// stay untouched until then. A per-copy cursor, not frame_index, selects the slice, because frame_index
// repeats every R5_FRAMES_IN_FLIGHT frames.
static constexpr u32 k_video_staging_slices = R5_FRAMES_IN_FLIGHT + 1;

VkImage VK_TextureRegistry::CreateVideo(LPCSTR debug_name, u32 width, u32 height, bool yuv)
{
    //	R8G8B8A8, deliberately: DecompressFrame's shader path packs 255<<24 | y<<16 | u<<8 | v, which on
    //	a little-endian host is the byte sequence [v, u, y, 255]. yuv2rgb.ps reads Y from .z, U from .y
    //	and V from .x, so it wants .r=V, .g=U, .b=Y: R8G8B8A8 over those bytes. D3D9 asks for A8R8G8B8
    //	(genuinely BGRA), but DX10/11 remaps that to DXGI_FORMAT_R8G8B8A8_UNORM (dx10TextureUtils.cpp), and
    //	the shader was written against the remapped result. BGRA here would swap V and Y.
    Desc desc;
    desc.width = width;
    desc.height = height;
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    //	Black until the first frame arrives. In YUV that is luma 16 with both chroma at 128, in the .r=V,
    //	.g=U, .b=Y order above; frames sampled directly need opaque RGB black.
    desc.initial = yuv ? VkClearColorValue{{128.f / 255.f, 128.f / 255.f, 16.f / 255.f, 1.f}}
                       : VkClearColorValue{{0.f, 0.f, 0.f, 1.f}};

    VkImage image = Create(debug_name, desc, nullptr, 0);
    if (VK_NULL_HANDLE == image)
        return VK_NULL_HANDLE;

    xrCriticalSectionGuard guard(m_guard);
    Record& rec = m_records[image];
    rec.is_video = TRUE;
    // Align the slice stride to max(nonCoherentAtomSize, 16) (the limit is a power of two) so flushing
    // one slice stays inside its own atoms on a non-coherent heap and bufferOffset stays 16-byte aligned.
    const VkDeviceSize atom = HWVK.physical_device_props.limits.nonCoherentAtomSize;
    const VkDeviceSize align = (atom > 16) ? atom : 16;
    const VkDeviceSize raw_slice_bytes = VkDeviceSize(width) * height * 4;
    rec.slice_bytes = (raw_slice_bytes + align - 1) & ~(align - 1);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = rec.slice_bytes * k_video_staging_slices;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST; // see Upload's staging note
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VmaAllocationInfo ai{};
    if (VK_SUCCESS != vmaCreateBuffer(HWVK.vma_allocator, &bci, &aci, &rec.staging, &rec.staging_alloc, &ai))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: video staging failed for '%s' (%u B)", debug_name, u32(bci.size));
        rec.is_video = FALSE;
        return image; // image is still valid, it just will not animate
    }
    rec.staging_mapped = (u8*)ai.pMappedData;
    if (debug_name && RenderDebug::MarkersEnabled())
    {
        string256 staging_name;
        xr_sprintf(staging_name, sizeof(staging_name), "%s [video staging]", debug_name);
        HWVK.SetObjectName(VK_OBJECT_TYPE_BUFFER, (u64)rec.staging, staging_name);
    }

    // Slice stride is aligned to nonCoherentAtomSize above, so flushing one slice never overlaps a
    // neighbour on a non-coherent heap. Log when the heap is not HOST_COHERENT.
    VkMemoryPropertyFlags staging_props = 0;
    vmaGetAllocationMemoryProperties(HWVK.vma_allocator, rec.staging_alloc, &staging_props);
    if (!(staging_props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK textures: video '%s' staging is not HOST_COHERENT - flushing every dirty slice", debug_name);

    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK textures: video '%s' %ux%u, %u KB staging",
                debug_name, width, height, u32(bci.size / 1024));
    return image;
}

void* VK_TextureRegistry::VideoSlice(VkImage image, u32& out_row_pixels)
{
    out_row_pixels = 0;
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end() || !it->second.is_video || !it->second.staging_mapped)
        return nullptr;
    Record& rec = it->second;
    out_row_pixels = rec.width;
    return rec.staging_mapped + size_t(rec.write_slice) * rec.slice_bytes;
}

void VK_TextureRegistry::MarkVideoDirty(VkImage image)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end() || !it->second.is_video)
        return;
    // Queue only on the false->true edge, so marking the same video twice in a frame (both
    // vkSH_Texture.cpp call sites are live) leaves one queue entry per surface.
    if (!it->second.dirty)
        m_video_dirty.push_back(image);
    it->second.dirty = TRUE;
}

void VK_TextureRegistry::FlushVideoUploads(VkCommandBuffer cmd)
{
    xrCriticalSectionGuard guard(m_guard);

    for (VkImage image : m_video_dirty)
    {
        auto found = m_records.find(image);
        // A video can be destroyed between MarkVideoDirty and here; Release moves it to m_retired (or it
        // is gone), so skip it.
        if (found == m_records.end())
            continue;
        Record& rec = found->second;
        if (!rec.is_video || !rec.dirty)
            continue;
        rec.dirty = FALSE;

        // The source is a read: the execution dependency is the whole ordering, so srcAccessMask is 0.
        vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, 1),
                                                  rec.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                  HWVK.UploadConsumerStages(), 0,
                                                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));

        // The decoder wrote this slice through VideoSlice()'s mapped pointer on a CPU thread this class
        // does not control. AUTO_PREFER_HOST staging may be non-coherent on some devices; flushing a
        // coherent heap is a no-op, so flush unconditionally (as Upload() does).
        const VkDeviceSize offset = VkDeviceSize(rec.write_slice) * rec.slice_bytes;
        vmaFlushAllocation(HWVK.vma_allocator, rec.staging_alloc, offset, rec.slice_bytes);

        VkBufferImageCopy region{};
        region.bufferOffset = offset;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {rec.width, rec.height, 1};
        vkCmdCopyBufferToImage(cmd, rec.staging, rec.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, 1),
                                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                  HWVK.UploadConsumerStages(),
                                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));

        rec.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        // The copy just recorded reads this slice until its frame completes, and BeginFrame waits only for
        // the frame R5_FRAMES_IN_FLIGHT back. So the decoder moves to the next slice, and a slice is
        // rewritten only after k_video_staging_slices - 1 further copies, by which time the frame that
        // recorded it has been waited on.
        rec.write_slice = (rec.write_slice + 1) % k_video_staging_slices;
    }

    m_video_dirty.clear();
}
