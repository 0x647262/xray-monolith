// vkTexture.cpp : image storage, upload and lifetime. See vkTexture.h.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "vkTexture.h"
#include "vkBarrier.h"
#include "vkFormatTraits.h"
#include "vkRenderTarget.h"
#include "vkLog.h"
#include "vkTexture_internal.h"

#include <new>
#include <atomic>
#include <algorithm>
#include <cstring>

VK_TextureRegistry TexturesVK;

// Uploads run from the texture-load task pool as well as the main thread, so everything an upload
// touches is externally synchronized: the command pool (allocate, begin, record, free, not just submit)
// and the queue. Guarding only the submit is a real race (THREADING ERROR on VkCommandPool).
//
// Copies are recorded into one shared batch command buffer, submitted once per batch (HWVK's
// upload-batch API, vkHW.h). The pool, and so the recording, is serialized by HWVK's upload-batch
// guard, which AllocateUploadCmd takes and SubmitUploadCmdAsync/SubmitUploadCmd release as one span.
// HWVK.queue_guard is not that guard: a flush takes it only for the vkQueueSubmit2 itself, and the queue
// stays externally synchronized (on hardware without a dedicated transfer family it is the graphics
// queue, shared with the buffer uploads and the frame loop).
//
// Every one-shot upload here (Upload, UploadPayload, ClearToShaderRead, CreateStorageFallback) submits
// through a VK_UploadBatchScope (AllocateUploadCmd ... SubmitUploadCmdAsync, vkHW.h); the two that carry
// data take their staging from HWVK's persistent ring (StagingAcquire, before the upload span because it
// may wait on the GPU). Nothing host-waits, so no lock is held across a GPU wait: the images are consumed
// by later graphics-queue submissions (the batch is flushed at every frame boundary before any draw that
// could read the image), which the upload's final barrier (destination scope HWVK.UploadConsumerStages())
// orders after the copy, and the staging bytes / batch command buffer recycle once the upload timeline
// passes the batch's value. DemoteMips follows the same span and likewise never waits.

// 0 for non-block formats.
static u32 r5_block_size(VkFormat f)
{
    switch (f)
    {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK:
    case VK_FORMAT_BC4_SNORM_BLOCK:
        return 8;
    case VK_FORMAT_BC2_UNORM_BLOCK:
    case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK:
    case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK:
    case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK:
    case VK_FORMAT_BC7_SRGB_BLOCK:
        return 16;
    default:
        return 0;
    }
}

// bytes one mip level occupies, tightly packed
size_t r5_mip_bytes(VkFormat f, u32 w, u32 h)
{
    const u64 max = u64(-1);
    auto mul = [max](u64 a, u64 b, u64& out)
    {
        if (b && a > max / b)
            return false;
        out = a * b;
        return true;
    };
    u64 width = w, height = h, bytes = 0, blocks_w = 0, blocks_h = 0;
    if (const u32 block = r5_block_size(f))
    {
        if (width > max - 3 || height > max - 3)
            return SIZE_MAX;
        blocks_w = (width + 3) / 4;
        blocks_h = (height + 3) / 4;
        if (!mul(blocks_w, blocks_h, bytes) || !mul(bytes, block, bytes))
            return SIZE_MAX;
    }
    else if (!mul(width, height, bytes) || !mul(bytes, vk_format_texel_bytes(f), bytes))
        return SIZE_MAX;
    return size_t(bytes);
}

// Checked per-mip byte total for a candidate image shape: halves width/height/depth each level,
// source-format texel/block math only (no tiling, alignment or allocator padding), saturating to
// u64(-1) on overflow. Shared by r5_create_image's dedicated-allocation threshold and CreateFromDDS's
// pre-create target-admission estimate (rationale for the analytic estimate: CreateFromDDS in
// vkTexture.h), so there is one formula.
u64 r5_estimated_image_bytes(VkFormat format, u32 width, u32 height, u32 depth, u32 layers, u32 samples, u32 mips)
{
    const u64 max = u64(-1);
    auto mul = [max](u64 a, u64 b, u64& out)
    {
        if (b && a > max / b)
            return false;
        out = a * b;
        return true;
    };
    u64 estimated_bytes = 0;
    u64 layers_samples = 0;
    if (!mul(layers, samples, layers_samples))
        return max;
    u32 mip_width = width, mip_height = height, mip_depth = depth;
    for (u32 mip = 0; mip < mips; ++mip)
    {
        u64 level_bytes = r5_mip_bytes(format, mip_width, mip_height);
        if (level_bytes == SIZE_MAX || !mul(level_bytes, mip_depth, level_bytes) || !mul(level_bytes, layers_samples, level_bytes) || estimated_bytes > max - level_bytes)
            return max;
        estimated_bytes += level_bytes;
        mip_width = mip_width > 1 ? mip_width >> 1 : 1;
        mip_height = mip_height > 1 ? mip_height >> 1 : 1;
        mip_depth = mip_depth > 1 ? mip_depth >> 1 : 1;
    }
    return estimated_bytes;
}

// ---------------------------------------------------------------------------
// Image allocation with the WDDM-parity fallback.
//
// D3D11 never fails a texture create on VRAM pressure: WDDM virtualizes device memory and pages it
// behind the driver. Vulkan reports the heap budget and fails the allocation instead. So on failure
// the create is retried host-preferred: resident in system RAM, sampled over the bus (slower, never
// wrong). If the driver refuses optimal-tiling images in host memory (memoryTypeBits is its call), the
// retry fails too and the caller falls back to the 1x1 stand-in.
// ---------------------------------------------------------------------------
// Atomic: r5_create_image runs on texture-load worker threads (several loads concurrently) while
// DemotedStats() is read from the render thread (the alloc-attribution log in vkResidencyAuto.cpp).
// Relaxed ordering suffices: independent monotonic counters that synchronize nothing else.
static std::atomic<u32> s_demoted_images{0};
static std::atomic<u64> s_demoted_image_bytes{0};

// Relative priority for VK_EXT_memory_priority (VmaAllocationCreateInfo::priority). VMA uses it only
// when VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT is set and the allocation is dedicated (or forced
// dedicated); a suballocation in a shared block gets the block's own fixed priority (0.5, set at pool
// creation) whatever is written here.
//
// Tiers:
//  - Streamed (0.5, VMA's default): ordinary demand-streamed content from CreateFromDDS/Create, the
//    overwhelming majority of images. Nothing at creation time knows more about its importance than
//    the residency controller that size-ranks it later.
//  - PressureRecovered (0.6): DemoteMips output only, a texture the residency controller has just
//    shrunk; pushing it to system memory would add a bandwidth/latency penalty to an asset already at
//    its worst quality. Only slightly above Streamed: under sustained pressure there can be thousands,
//    and near-Critical priority for all would flatten the signal the driver needs. DemoteMips always
//    shrinks, so its candidate is by construction smaller than what it replaces and structurally
//    least likely to cross k_dedicated_texture_bytes and receive this value.
//  - Utility (0.75): this file's procedural/UI surfaces (Create2D callers: jitter/tonemap LUTs, AO
//    jitter packs, the ImGui font atlas), read every frame like a render target. Losing one breaks an
//    always-on effect or all UI text.
//  - Critical (1.0): the six 1x1 fallback stand-ins (CreateStorageFallback's storage-image/cube/3d trio
//    and Init()'s sampled "$fallback$"/"$fallback_cube$"/"$fallback_3d$" trio, matched by exact name in
//    r5_create2d_tier). The only tier forced to VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT regardless of
//    size (see prefer_dedicated); losing one is a wrong Vulkan bind on every draw touching an unbound
//    slot. All six are created once from Init(), so forcing dedicated costs 6 allocations. Utility is
//    not forced: its callers include gifPlayer's one-texture-per-GIF-frame loop and an AO jitter
//    generator with no bound on call count, the allocation-count risk k_dedicated_texture_bytes exists
//    to avoid.
static float r5_priority_for_tier(VK_TextureRegistry::ETexturePriority tier)
{
    switch (tier)
    {
    case VK_TextureRegistry::ETexturePriority::Critical:
        return 1.0f;
    case VK_TextureRegistry::ETexturePriority::Utility:
        return 0.75f;
    case VK_TextureRegistry::ETexturePriority::PressureRecovered:
        return 0.6f;
    case VK_TextureRegistry::ETexturePriority::Streamed:
    default:
        return 0.5f;
    }
}

//	Debug names for a freshly created image and its view (RenderDoc / Nsight, validation messages).
//	HWVK.SetObjectName is a no-op unless markers are on, so the suffix formatting below is guarded the
//	same way. Name each object once, right after creation.
static void r5_name_image(VkImage image, VkImageView view, LPCSTR debug_name)
{
    if (!debug_name || !RenderDebug::MarkersEnabled())
        return;
    HWVK.SetObjectName(VK_OBJECT_TYPE_IMAGE, (u64)image, debug_name);
    if (view != VK_NULL_HANDLE)
    {
        string256 view_name;
        xr_sprintf(view_name, sizeof(view_name), "%s [view]", debug_name);
        HWVK.SetObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, (u64)view, view_name);
    }
}

static VkResult r5_create_image(const VkImageCreateInfo& ici, LPCSTR debug_name,
                                VkImage* image, VmaAllocation* alloc,
                                VK_TextureRegistry::ETexturePriority tier)
{
    if (image)
        *image = VK_NULL_HANDLE;
    if (alloc)
        *alloc = nullptr;
    if (!HWVK.vma_allocator)
        return VK_ERROR_INITIALIZATION_FAILED;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    // Large texture images must return committed VkDeviceMemory when a residency demotion replaces them.
    // Shared VMA blocks stay committed until their last mixed allocation dies, so per-texture demotion
    // would only turn usage into trapped slack. Dedicated allocations cross that ownership boundary
    // cleanly; every replacement also comes through here.
    static const u64 k_dedicated_texture_bytes = []()
    {
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceProperties(HWVK.physical_device, &props);
        vkGetPhysicalDeviceMemoryProperties(HWVK.physical_device, &memory);
        //	The heap the allocator was created with.
        u64 heap_bytes = HWVK.device_local_heap_size;
        for (u32 heap = 0; 0 == HWVK.device_local_heap_size && heap < memory.memoryHeapCount; ++heap)
            if ((memory.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                memory.memoryHeaps[heap].size > heap_bytes)
                heap_bytes = memory.memoryHeaps[heap].size;

        // Reserve half the driver's allocation-count limit for shared VMA blocks, buffers, render
        // targets and replacement overlap. The 8 MiB floor keeps a 16 GiB heap below 2048 dedicated
        // texture allocations even on the Vulkan minimum 4096-allocation implementation.
        const u64 dedicated_limit = props.limits.maxMemoryAllocationCount > 1 ? u64(props.limits.maxMemoryAllocationCount) / 2 : 1;
        const u64 count_safe_threshold = heap_bytes / dedicated_limit +
                                         ((heap_bytes % dedicated_limit) ? 1 : 0);
        constexpr u64 floor_threshold = 8ull << 20;
        const u64 threshold = count_safe_threshold > floor_threshold ? count_safe_threshold : floor_threshold;
        RendererLog(ELogCategory::Memory, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK textures: dedicated allocation threshold %u MB | physical heap %u MB | max allocations %u",
                    u32(threshold >> 20), u32(heap_bytes >> 20), props.limits.maxMemoryAllocationCount);
        return threshold;
    }();
    const u64 estimated_bytes = r5_estimated_image_bytes(ici.format, ici.extent.width, ici.extent.height,
                                                         ici.extent.depth, ici.arrayLayers, ici.samples, ici.mipLevels);
    // Guarded on the extension so a driver without it gets the literal 0.5f. VMA already ignores the
    // field when VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT is unset on the allocator (set only when
    // HWVK.ext_memory_priority is TRUE, see VK_HW::CreateDevice); the guard makes that provable here.
    aci.priority = HWVK.ext_memory_priority ? r5_priority_for_tier(tier) : 0.5f;
    // Critical is forced dedicated whenever the extension is on, so its priority is never absorbed into a
    // shared block; without the extension the OR clause is false for every tier, leaving the allocation
    // strategy byte-size-only. Every other tier keeps the byte-size-only rule.
    const bool prefer_dedicated = estimated_bytes >= k_dedicated_texture_bytes ||
                                  (HWVK.ext_memory_priority && VK_TextureRegistry::ETexturePriority::Critical == tier);
    if (prefer_dedicated)
        aci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    // Driver raw-budget guard; soft streaming target stays separate.
    if (VK_TextureRegistry::ETexturePriority::Critical != tier)
        aci.flags |= VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
    VkResult res = vmaCreateImage(HWVK.vma_allocator, &ici, &aci, image, alloc, nullptr);
    if (VK_SUCCESS == res)
        return res;

    // The dedicated attempt also fails when it would pass the budget. In this retry VMA may still give the
    // image memory of its own, without a budget check: an image over half a block gets that before the shared
    // blocks are searched, and one larger than a block never fits them.
    if (prefer_dedicated)
    {
        aci.flags &= ~VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        res = vmaCreateImage(HWVK.vma_allocator, &ici, &aci, image, alloc, nullptr);
        if (VK_SUCCESS == res)
            return res;
    }

    // The budget bit refuses an allocation that would pass the driver's reported budget, but that figure
    // is an estimate and the OS can page other device-local memory out to make room. Utility surfaces
    // (UI text, procedural masks) are small and drawn every frame, so retry them device-local without
    // the guard before the host fallback, which would pin them in system memory or, for OPTIMAL tiling,
    // find no host type at all. Streamed content keeps the guard: its failure is recoverable (the RAM
    // payload is kept and retried) and the guard stops a burst of streaming from squeezing out
    // everything else.
    if (VK_ERROR_OUT_OF_DEVICE_MEMORY == res && VK_TextureRegistry::ETexturePriority::Utility == tier)
    {
        aci.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
        aci.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        res = vmaCreateImage(HWVK.vma_allocator, &ici, &aci, image, alloc, nullptr);
        if (VK_SUCCESS == res)
            return res;
    }

    VmaAllocationCreateInfo host{};
    host.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    VmaAllocationInfo ai{};
    const VkResult host_res = vmaCreateImage(HWVK.vma_allocator, &ici, &host, image, alloc, &ai);
    if (VK_SUCCESS != host_res)
    {
        //	Both placements refused: the one failure that speaks to memory capacity rather than a bad
        //	asset. HeapPressureSkip's load-time gate (vkHW.cpp) raises a texture's top-mip skip when raw
        //	free memory is short precisely so this allocation is not attempted at a size the heap cannot
        //	take, so a line here means the gate let through an allocation the driver then refused (see
        //	HeapPressureSkip's raw-budget contract in vkHW.h). `res` (the device-local attempt) is the
        //	diagnostic VkResult: OUT_OF_DEVICE_MEMORY there says the gate's budget estimate was too
        //	optimistic, and it is the call VK_EXT_pageable_device_local_memory is meant to rescue.
        //	`host_res` is expected on desktop drivers (an OPTIMAL-tiling image usually reports only
        //	DEVICE_LOCAL types in memoryTypeBits, so there is no host type) but is logged too. The image is
        //	lost: the caller leaves CTexture::pSurface null (vkSH_Texture.cpp's Load tail) and the
        //	descriptor path resolves null through FallbackViewFor, the 1x1 transparent-black stand-in.
        //	Interlocked, not a plain static bool: r5_create_image runs on several textures_load_tasks
        //	workers at once, and this line must be exactly-once (a bare flag could double-log or interleave
        //	the probe below). R5_FIRST_TIME() is that latch.
        if (R5_FIRST_TIME())
        {
            VkImage probe = VK_NULL_HANDLE;
            const VkResult probe_res = vkCreateImage(HWVK.device, &ici, nullptr, &probe);
            u32 type_bits = 0;
            if (VK_SUCCESS == probe_res)
            {
                VkMemoryRequirements mr{};
                vkGetImageMemoryRequirements(HWVK.device, probe, &mr);
                type_bits = mr.memoryTypeBits;
                vkDestroyImage(HWVK.device, probe, nullptr);
            }
            RendererLog(ELogCategory::Memory, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK textures: refused both placements - device %d, host %d, "
                        "bare vkCreateImage %d, memoryTypeBits %08X",
                        int(res), int(host_res), int(probe_res), type_bits);
            HWVK.LogMemoryTypes();
        }
        return res; // report the original failure; the retry added nothing
    }
    ++s_demoted_images;
    s_demoted_image_bytes += ai.size;
    if (s_demoted_images <= 8 || 0 == (s_demoted_images.load() & 127))
        RendererLog(ELogCategory::Memory, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                    "VK textures: device heap full (VkResult %d), '%s' placed in system memory (%u demoted, %llu MB)",
                    int(res), debug_name, s_demoted_images.load(), (unsigned long long)(s_demoted_image_bytes.load() >> 20));
    return VK_SUCCESS;
}

void VK_TextureRegistry::DemotedStats(u32& images, u64& bytes) const
{
    images = s_demoted_images;
    bytes = s_demoted_image_bytes;
}

BOOL VK_TextureRegistry::Init()
{
    PROF_LOCK_NAME(m_guard, "Lock: VK textures");
    // The unbound-SRV stand-in: 1x1 transparent black, what D3D11 returns for an unbound slot.
    const u32 black = 0;
    const void* mip0 = &black;
    m_fallback_image = Create2D("$fallback$", 1, 1, VK_FORMAT_R8G8B8A8_UNORM, 1, &mip0);
    if (VK_NULL_HANDLE == m_fallback_image)
        return FALSE;
    {
        xrCriticalSectionGuard guard(m_guard);
        m_fallback_view = m_records[m_fallback_image].view;
        m_fallback_array_view = SlotView2D(m_records[m_fallback_image], VK_IMAGE_VIEW_TYPE_2D_ARRAY);
        if (!m_fallback_array_view)
            return FALSE;
    }

    // The same stand-in as a cube, for slots the sky shaders declare as TextureCube and leave unbound
    // (s_env0/s_env1 on every frame with no environment phase). Vulkan matches the view type against the
    // shader's OpTypeImage Dim, so the flat one is a draw-time error there.
    {
        Desc cd;
        cd.width = cd.height = 1;
        cd.mips = 1;
        cd.layers = 6;
        cd.cube = TRUE;
        cd.format = VK_FORMAT_R8G8B8A8_UNORM;
        const u32 faces[6] = {0, 0, 0, 0, 0, 0};
        m_fallback_cube = Create("$fallback_cube$", cd, faces, sizeof(faces), ETexturePriority::Critical);
        if (VK_NULL_HANDLE == m_fallback_cube)
            return FALSE;
        xrCriticalSectionGuard guard(m_guard);
        m_fallback_cube_view = m_records[m_fallback_cube].view;
    }

    // And as a volume, for Texture3D declarations left unbound (the rain splash volume when its asset is
    // absent). Same Dim-match rule.
    {
        Desc vd;
        vd.width = vd.height = 1;
        vd.mips = 1;
        vd.depth = 2;
        vd.format = VK_FORMAT_R8G8B8A8_UNORM;
        const u32 texels[2] = {0, 0};
        m_fallback_3d = Create("$fallback_3d$", vd, texels, sizeof(texels), ETexturePriority::Critical);
        if (VK_NULL_HANDLE == m_fallback_3d)
            return FALSE;
        xrCriticalSectionGuard guard(m_guard);
        m_fallback_3d_view = m_records[m_fallback_3d].view;
    }

    // STORAGE_IMAGE-only stand-ins for an unbound compute UAV slot (see FallbackViewForStorage).
    // R8G8B8A8_UNORM storage-image support is in Vulkan's core-mandatory set, but every format
    // assumption is checked and logged, as for the rt_ssao R16_SFLOAT probe in vkDeviceInit.cpp.
    VkFormatProperties storage_fmt{};
    vkGetPhysicalDeviceFormatProperties(HWVK.physical_device, VK_FORMAT_R8G8B8A8_UNORM, &storage_fmt);
    if (!(storage_fmt.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: R8G8B8A8_UNORM has no STORAGE_IMAGE support - cannot build the "
                    "unbound-UAV stand-in, device does not meet the core-mandatory format table");
        return FALSE;
    }
    if (!CreateStorageFallback("$fallback_storage$", VK_IMAGE_TYPE_2D, 1, FALSE,
                               m_fallback_storage_image, m_fallback_storage_alloc, m_fallback_storage_view))
        return FALSE;
    {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = m_fallback_storage_image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &m_fallback_storage_array_view))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vkCreateImageView failed for the array storage fallback");
            return FALSE;
        }
    }
    if (!CreateStorageFallback("$fallback_storage_cube$", VK_IMAGE_TYPE_2D, 6, TRUE,
                               m_fallback_storage_cube, m_fallback_storage_cube_alloc, m_fallback_storage_cube_view))
        return FALSE;
    if (!CreateStorageFallback("$fallback_storage_3d$", VK_IMAGE_TYPE_3D, 2, FALSE,
                               m_fallback_storage_3d, m_fallback_storage_3d_alloc, m_fallback_storage_3d_view))
        return FALSE;

    // Sampler for slots the blender left untouched: D3D11's null-sampler state, which is what R4 binds there
    // (linear, clamp, no bias, no anisotropy). Not from SamplerCacheVK: a vkState with an equal desc would share
    // the handle, and the cache destroys it when a mip bias change supersedes that state's sampler.
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (VK_SUCCESS != vkCreateSampler(HWVK.device, &sci, nullptr, &m_fallback_sampler))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vkCreateSampler failed for the unbound-slot sampler");
        return FALSE;
    }
    HWVK.SetObjectName(VK_OBJECT_TYPE_SAMPLER, (u64)m_fallback_sampler, "$fallback_sampler$");

    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK textures: registry ready (fallback image + sampler)");
    return TRUE;
}

// Backs FallbackViewForStorage. Clears to zero then transitions straight to GENERAL and stays there:
// nothing samples this image, so unlike every other Record there is no shader-read resting layout.
// `layers` is arrayLayers for a 2D/cube image and depth for a 3D one (TYPE_3D images have exactly one
// array layer).
BOOL VK_TextureRegistry::CreateStorageFallback(LPCSTR debug_name, VkImageType type, u32 layers, BOOL cube,
                                               VkImage& out_image, VmaAllocation& out_alloc,
                                               VkImageView& out_view)
{
    const u32 array_layers = (VK_IMAGE_TYPE_3D == type) ? 1 : layers;
    const u32 depth = (VK_IMAGE_TYPE_3D == type) ? layers : 1;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = type;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {1, 1, depth};
    ici.mipLevels = 1;
    ici.arrayLayers = array_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (cube)
        ici.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;

    if (VK_SUCCESS != r5_create_image(ici, debug_name, &out_image, &out_alloc, VK_TextureRegistry::ETexturePriority::Critical))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vmaCreateImage failed for '%s' (storage fallback)", debug_name);
        return FALSE;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out_image;
    vci.viewType = (VK_IMAGE_TYPE_3D == type) ? VK_IMAGE_VIEW_TYPE_3D
                   : cube                     ? VK_IMAGE_VIEW_TYPE_CUBE
                                              : VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R8G8B8A8_UNORM;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, array_layers};
    if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &out_view))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vkCreateImageView failed for '%s' (storage fallback)", debug_name);
        vmaDestroyImage(HWVK.vma_allocator, out_image, out_alloc);
        out_image = VK_NULL_HANDLE;
        return FALSE;
    }
    r5_name_image(out_image, out_view, debug_name);

    // One-shot clear + transition on the shared upload pool, submitted with no host wait (see the file
    // banner). The final barrier's destination scope is every shader stage, not just compute: with no
    // wait, that scope alone orders whichever stage first binds this as a storage image after the clear.
    BOOL ok = TRUE;
    {
        VK_UploadBatchScope span;
        if (!span.valid())
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload command buffer unavailable for '%s' (storage fallback)", debug_name);
            ok = FALSE;
        }
        else
        {
            const VkCommandBuffer cmd = span.cmd();
            vk_barrier::Record(cmd, vk_barrier::Image(out_image, vk_barrier::ColorRange(0, 1, 0, array_layers),
                                                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                      VK_PIPELINE_STAGE_2_NONE, 0,
                                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));

            const VkClearColorValue clear{};
            const VkImageSubresourceRange clear_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, array_layers};
            vkCmdClearColorImage(cmd, out_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &clear_range);

            vk_barrier::Record(cmd, vk_barrier::Image(out_image, vk_barrier::ColorRange(0, 1, 0, array_layers),
                                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                      HWVK.UploadConsumerStages(),
                                                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT));

            if (!span.SubmitAsync(nullptr))
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: storage-fallback clear submit failed for '%s'", debug_name);
                ok = FALSE;
            }
        }
    }

    if (!ok)
    {
        vkDestroyImageView(HWVK.device, out_view, nullptr);
        vmaDestroyImage(HWVK.vma_allocator, out_image, out_alloc);
        out_view = VK_NULL_HANDLE;
        out_image = VK_NULL_HANDLE;
    }
    return ok;
}

// Create2D's callers are two populations: a small fixed set of session-lifetime procedural/UI/fallback
// surfaces this file can name (the unbound-SRV stand-in, jitter/tonemap LUTs, the ImGui font atlas),
// and gifPlayer's one-texture-per-decoded-frame loop, whose count is unbounded. An exact-name match
// (not substring, not "every Create2D caller") is the only signal at this call site that cannot
// misclassify the second as the first (same idiom as reduce_lod_texture_list in r5_texture_content_skip,
// vkSH_Texture.cpp, but literal). Anything not listed (gif frames included) gets Streamed, the single
// uniform 0.5f.
static VK_TextureRegistry::ETexturePriority r5_create2d_tier(LPCSTR name)
{
    // "$fallback$": Init()'s unbound-SRV 1x1 stand-in, the sampled analog of CreateStorageFallback's
    // storage-image fallbacks and the one every ordinary unbound 2D slot resolves to. Critical for the
    // same reason, with the same one-call-from-Init() bound.
    if (0 == std::strcmp(name, "$fallback$"))
        return VK_TextureRegistry::ETexturePriority::Critical;

    static const LPCSTR k_utility_names[] =
        {
            "$tonemap_fallback",  // dxEnvironmentRender.cpp
            "$user$r5_white",     // CRenderTarget
            "$user$r5_black",     // CRenderTarget
            "$user$fluid_jitter", // r5_fluid.cpp
            "$user$sun_jitter_0", // CRenderTarget
            "$user$jitter_0",     // CRenderTarget (SSAO and SSFX AO/IL/SSS, R4's jitter0)
            "$user$imgui_font",   // ImGui font atlas
        };
    for (LPCSTR candidate : k_utility_names)
        if (0 == std::strcmp(name, candidate))
            return VK_TextureRegistry::ETexturePriority::Utility;
    return VK_TextureRegistry::ETexturePriority::Streamed;
}

VkImage VK_TextureRegistry::Create2D(LPCSTR debug_name, u32 width, u32 height, VkFormat format,
                                     u32 mip_count, const void* const* mips_data)
{
    const u32 texel = vk_format_texel_bytes(format);
    if (0 == texel || 0 == width || 0 == height || 0 == mip_count)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: bad create for '%s' (%ux%u fmt %u)", debug_name, width, height, format);
        return VK_NULL_HANDLE;
    }

    Record rec;
    rec.name = debug_name;
    rec.format = format;
    rec.width = width;
    rec.height = height;
    rec.mips = mip_count;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = mip_count;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    const ETexturePriority tier = r5_create2d_tier(debug_name);
    if (VK_SUCCESS != r5_create_image(ici, debug_name, &rec.image, &rec.alloc, tier))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vmaCreateImage failed for '%s' (%ux%u)", debug_name, width, height);
        return VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = rec.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_count, 0, 1};
    if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.view))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vkCreateImageView failed for '%s'", debug_name);
        vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
        return VK_NULL_HANDLE;
    }
    r5_name_image(rec.image, rec.view, debug_name);

    if (mips_data && !Upload(rec, mips_data))
    {
        FreeRecord(rec);
        return VK_NULL_HANDLE;
    }

    xrCriticalSectionGuard guard(m_guard);
    m_records[rec.image] = rec;
    return rec.image;
}

BOOL VK_TextureRegistry::Upload(Record& rec, const void* const* mips_data)
{
    const u32 texel = vk_format_texel_bytes(rec.format);

    // Total size and per-mip offsets, tightly packed.
    VkDeviceSize total = 0;
    VkDeviceSize offsets[16];
    u32 w = rec.width, h = rec.height;
    for (u32 m = 0; m < rec.mips && m < 16; ++m)
    {
        offsets[m] = total;
        total += VkDeviceSize(w) * h * texel;
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }

    //	Staging comes from HWVK's persistent ring, reserved before the upload span opens (the reservation
    //	may wait for the GPU). PREFER_HOST memory: with resizable BAR the whole device heap is
    //	host-visible, so plain AUTO can land staging in VRAM and fail when it is full while system RAM is
    //	free. A transfer source wants system memory anyway.
    VK_HW::StagingSlice slice;
    if (!HWVK.StagingAcquire(total, slice))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: staging allocation failed (%llu B)", total);
        return FALSE;
    }

    w = rec.width;
    h = rec.height;
    for (u32 m = 0; m < rec.mips && m < 16; ++m)
    {
        memcpy((u8*)slice.mapped + offsets[m], mips_data[m], size_t(w) * h * texel);
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }
    // VMA's AUTO staging memory may be non-coherent on some devices; flushing a coherent heap is a
    // no-op, so flush unconditionally.
    HWVK.StagingFlush(slice);

    BOOL ok = TRUE;
    {
        //	Allocate, record and submit are one upload-batch span (see the file header and the batched API
        //	comment in vkHW.h): recording into the shared batch command buffer is serialized by the batch
        //	guard the scope holds until SubmitAsync, with no queue_guard held.
        VK_UploadBatchScope span;
        if (!span.valid())
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload command buffer unavailable");
            HWVK.StagingAbandon(slice);
            ok = FALSE;
        }
        else
        {
            const VkCommandBuffer cmd = span.cmd();
            vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips),
                                                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                      VK_PIPELINE_STAGE_2_NONE, 0,
                                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));

            w = rec.width;
            h = rec.height;
            for (u32 m = 0; m < rec.mips && m < 16; ++m)
            {
                VkBufferImageCopy region{};
                region.bufferOffset = slice.offset + offsets[m];
                region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                region.imageExtent = {w, h, 1};
                vkCmdCopyBufferToImage(cmd, slice.buffer, rec.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
                w = w > 1 ? w >> 1 : 1;
                h = h > 1 ? h >> 1 : 1;
            }

            //	Shader-readable rest layout, with the copy made visible to every stage that can consume the
            //	image. Nothing waits on this submit, so this barrier's destination scope is the whole
            //	ordering guarantee for later graphics-queue work.
            vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips),
                                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                      HWVK.UploadConsumerStages(),
                                                      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));

            //	Owns cmd and slice from here on, success or failure.
            if (!span.SubmitAsync(&slice))
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload submit failed");
                ok = FALSE;
            }
        }
    }
    return ok;
}

VkImage VK_TextureRegistry::Create(LPCSTR debug_name, const Desc& desc, const void* payload, size_t payload_size,
                                   ETexturePriority priority_tier)
{
    if (0 == desc.width || 0 == desc.height || 0 == desc.mips || 0 == desc.layers ||
        (0 == vk_format_texel_bytes(desc.format) && 0 == r5_block_size(desc.format)))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: bad create for '%s' (%ux%u x%u fmt %u)",
                    debug_name, desc.width, desc.height, desc.layers, desc.format);
        return VK_NULL_HANDLE;
    }

    const VkPhysicalDeviceLimits& limits = HWVK.physical_device_props.limits;
    const u32 max_extent = desc.depth > 1 ? limits.maxImageDimension3D
                           : desc.cube    ? limits.maxImageDimensionCube
                                          : limits.maxImageDimension2D;
    if (desc.width > max_extent || desc.height > max_extent || desc.depth > max_extent ||
        desc.layers > limits.maxImageArrayLayers)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: '%s' is %ux%ux%u x%u layers; this device allows extent %u and %u layers",
                    debug_name, desc.width, desc.height, desc.depth, desc.layers, max_extent, limits.maxImageArrayLayers);
        return VK_NULL_HANDLE;
    }

    Record rec;
    rec.name = debug_name;
    rec.format = desc.format;
    rec.width = desc.width;
    rec.height = desc.height;
    rec.mips = desc.mips;
    rec.layers = desc.layers;
    rec.depth = desc.depth;

    //	A cube DDS with arraySize > 1 carries 6 * arraySize layers and needs a CUBE_ARRAY view; a CUBE
    //	view over more than 6 layers is invalid. The array view type needs the imageCubeArray feature.
    if (desc.cube && (desc.layers < 6 || 0 != desc.layers % 6))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: cube '%s' has %u layers, which is not a multiple of 6", debug_name, desc.layers);
        return VK_NULL_HANDLE;
    }
    const bool cube_array = desc.cube && desc.layers > 6;
    if (cube_array && !HWVK.has_image_cube_array)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: cube array '%s' (%u layers) needs imageCubeArray, which this device lacks",
                    debug_name, desc.layers);
        return VK_NULL_HANDLE;
    }

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = desc.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ici.format = desc.format;
    ici.extent = {desc.width, desc.height, desc.depth};
    ici.mipLevels = desc.mips;
    ici.arrayLayers = desc.layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    // TRANSFER_SRC_BIT: DemoteMips reads a live texture's surviving mips via vkCmdCopyImage, which needs
    // the source image created with this bit (it cannot be added later). Every image may become a
    // demotion source, so the bit is unconditional rather than a Desc opt-in.
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (desc.cube)
        ici.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;

    if (VK_SUCCESS != r5_create_image(ici, debug_name, &rec.image, &rec.alloc, priority_tier))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: vmaCreateImage failed for '%s' (%ux%u x%u)",
                    debug_name, desc.width, desc.height, desc.layers);
        return VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = rec.image;
    vci.viewType = desc.cube ? (cube_array ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE)
                             : (desc.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D
                                               : (desc.layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D));
    rec.view_type = vci.viewType;
    rec.swizzle = desc.swizzle;
    vci.format = desc.format;
    vci.components = rec.swizzle;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, desc.mips, 0, desc.layers};
    if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.view))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: vkCreateImageView failed for '%s'", debug_name);
        vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
        return VK_NULL_HANDLE;
    }
    r5_name_image(rec.image, rec.view, debug_name);

    //	A payload-less image is still a bindable texture (video surfaces exist for frames before the
    //	first decode), so it needs defined contents and a legal layout. UploadPayload leaves the image
    //	shader-readable; without a payload nothing would, and it would sit at UNDEFINED, a draw-time
    //	error on every frame until its first upload.
    if (!payload && !ClearToShaderRead(rec, desc.initial))
    {
        FreeRecord(rec);
        return VK_NULL_HANDLE;
    }

    if (payload && !UploadPayload(rec, payload, payload_size))
    {
        FreeRecord(rec);
        return VK_NULL_HANDLE;
    }

    xrCriticalSectionGuard guard(m_guard);
    m_records[rec.image] = rec;
    return rec.image;
}

// Clears a freshly created image and puts it into the shader-read resting layout. Same one-shot pool and
// upload span the uploads use; submitted without a host wait (see the file banner).
//
// FALSE when the commands did not reach the batch: the image would stay at UNDEFINED, which no
// descriptor may name, so Create fails instead of registering it.
BOOL VK_TextureRegistry::ClearToShaderRead(Record& rec, const VkClearColorValue& color)
{
    VK_UploadBatchScope span;
    if (!span.valid())
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload command buffer unavailable - shader-read transition failed");
        return FALSE;
    }
    const VkCommandBuffer cmd = span.cmd();

    vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips, 0, rec.layers),
                                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_NONE, 0,
                                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));

    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, rec.mips, 0, rec.layers};
    vkCmdClearColorImage(cmd, rec.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);

    //	Rest layout, visible to the stages that sample it.
    vk_barrier::Record(cmd, vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips, 0, rec.layers),
                                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                              HWVK.UploadConsumerStages(),
                                              VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));

    if (!span.SubmitAsync(nullptr))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: shader-read transition submit failed");
        return FALSE;
    }
    //	rec is Create's local, registered after this returns: the record carries the layout the image rests in.
    rec.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return TRUE;
}

// One staging buffer holding the payload verbatim; one copy region per
// (layer, mip). DDS and this function agree on the layout - layer-major,
// mips descending, tight block packing - so the payload uploads untouched.
BOOL VK_TextureRegistry::UploadPayload(Record& rec, const void* payload, size_t payload_size)
{
    size_t total = 0;
    for (u32 l = 0; l < rec.layers; ++l)
    {
        u32 w = rec.width, h = rec.height, d = rec.depth;
        for (u32 m = 0; m < rec.mips; ++m)
        {
            total += r5_mip_bytes(rec.format, w, h) * d;
            w = w > 1 ? w >> 1 : 1;
            h = h > 1 ? h >> 1 : 1;
            d = d > 1 ? d >> 1 : 1;
        }
    }
    if (total > payload_size)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: payload is %u B, subresources need %u B", u32(payload_size), u32(total));
        return FALSE;
    }

    //	Staging comes from HWVK's persistent ring (see Upload), reserved before the upload span opens
    //	because the reservation may wait for the GPU.
    VK_HW::StagingSlice slice;
    if (!HWVK.StagingAcquire(total, slice))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: staging allocation failed (%u B)", u32(total));
        return FALSE;
    }
    memcpy(slice.mapped, payload, total);
    HWVK.StagingFlush(slice);

    //	One copy region per (layer, mip), built before the lock is taken.
    xr_vector<VkBufferImageCopy> regions;
    regions.reserve(size_t(rec.layers) * rec.mips);
    size_t offset = 0;
    for (u32 l = 0; l < rec.layers; ++l)
    {
        u32 w = rec.width, h = rec.height, d = rec.depth;
        for (u32 m = 0; m < rec.mips; ++m)
        {
            VkBufferImageCopy region{};
            region.bufferOffset = slice.offset + offset;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            region.imageExtent = {w, h, d};
            regions.push_back(region);
            offset += r5_mip_bytes(rec.format, w, h) * d;
            w = w > 1 ? w >> 1 : 1;
            h = h > 1 ? h >> 1 : 1;
            d = d > 1 ? d >> 1 : 1;
        }
    }

    //	Allocate, record and submit are one upload-batch span (see the file header). Nothing waits.
    VK_UploadBatchScope span;
    if (!span.valid())
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload command buffer unavailable");
        HWVK.StagingAbandon(slice);
        return FALSE;
    }
    const VkCommandBuffer cmd = span.cmd();

    const VkImageSubresourceRange whole = vk_barrier::ColorRange(0, rec.mips, 0, rec.layers);
    vk_barrier::Record(cmd, vk_barrier::Image(rec.image, whole,
                                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_NONE, 0,
                                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));

    vkCmdCopyBufferToImage(cmd, slice.buffer, rec.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           u32(regions.size()), regions.data());

    //	Rest layout, made visible to every stage that can consume the image. Nothing waits on this
    //	submit, so this destination scope is the whole ordering guarantee for later graphics-queue work.
    vk_barrier::Record(cmd, vk_barrier::Image(rec.image, whole,
                                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                              HWVK.UploadConsumerStages(),
                                              VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));

    //	Owns cmd and slice from here on, success or failure.
    if (!span.SubmitAsync(&slice))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: upload submit failed");
        return FALSE;
    }
    return TRUE;
}

BOOL VK_TextureRegistry::DescOf(VkImage image, u32& width, u32& height, u32& mips)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end())
        return FALSE;
    width = it->second.width;
    height = it->second.height;
    mips = it->second.mips;
    return TRUE;
}

BOOL VK_TextureRegistry::Shape(VkImage image, u32& width, u32& height, u32& mips, u32& layers, u32& depth,
                               u32* out_format)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end())
        return FALSE;
    width = it->second.width;
    height = it->second.height;
    mips = it->second.mips;
    layers = it->second.layers;
    depth = it->second.depth;
    if (out_format)
        *out_format = u32(it->second.format);
    return TRUE;
}

// Provenance record (contract in vkTexture.h, including why neither function adds a lock of its own).
void VK_TextureRegistry::SetSourceProvenance(VkImage image, ESourceProvenance p)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it != m_records.end())
        it->second.provenance = p;
}

VK_TextureRegistry::ESourceProvenance VK_TextureRegistry::SourceProvenance(VkImage image)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    return it == m_records.end() ? ESourceProvenance::Unknown : it->second.provenance;
}

// Manual demotion (contract in vkTexture.h). Mirrors Upload()'s asynchronous allocate/record/submit
// span (see the file header comment), but reads from an existing image via vkCmdCopyImage instead of a
// staging buffer.
VkImage VK_TextureRegistry::DemoteMips(VkImage old_image, u32 drop_mips, LPCSTR debug_name)
{
    if (VK_NULL_HANDLE == old_image || 0 == drop_mips)
        return VK_NULL_HANDLE;

    // Pin old_image for the whole operation: find + AddRef atomically under m_guard, so a concurrent
    // Release() (Unload, or another completion publishing over it) cannot retire it between this lookup
    // and the GPU copy below reading it. Released unconditionally right before this function returns.
    Record old_rec;
    {
        xrCriticalSectionGuard guard(m_guard);
        auto it = m_records.find(old_image);
        if (it == m_records.end())
            return VK_NULL_HANDLE; // already retired/unknown - reported by the caller as a plain failure
        old_rec = it->second;
        ++it->second.refs;
    }

    if (old_rec.layers != 1 || old_rec.depth != 1 || old_rec.mips <= drop_mips ||
        (0 == vk_format_texel_bytes(old_rec.format) && 0 == r5_block_size(old_rec.format)))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK residency: '%s' cannot demote (layers %u depth %u mips %u drop %u)",
                    debug_name, old_rec.layers, old_rec.depth, old_rec.mips, drop_mips);
        Release(old_image);
        return VK_NULL_HANDLE;
    }

    Record rec;
    //	The demoted image is the same logical asset, so it inherits the record's name (a refcount bump)
    //	rather than re-docking the caller's string.
    rec.name = old_rec.name;
    //	Record is rebuilt field by field rather than copied from old_rec, so any field added to Record
    //	must be carried over here too or a demoted image silently loses it.
    rec.provenance = old_rec.provenance;
    rec.swizzle = old_rec.swizzle;
    rec.format = old_rec.format;
    rec.mips = old_rec.mips - drop_mips;
    rec.layers = 1;
    rec.depth = 1;
    {
        u32 w = old_rec.width, h = old_rec.height;
        for (u32 i = 0; i < drop_mips; ++i)
        {
            w = w > 1 ? w >> 1 : 1;
            h = h > 1 ? h >> 1 : 1;
        }
        rec.width = w;
        rec.height = h;
    }

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = rec.format;
    ici.extent = {rec.width, rec.height, 1};
    ici.mipLevels = rec.mips;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (VK_SUCCESS != r5_create_image(ici, debug_name, &rec.image, &rec.alloc, VK_TextureRegistry::ETexturePriority::PressureRecovered))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK residency: vmaCreateImage failed for '%s' demote candidate (%ux%u, %u mips)",
                    debug_name, rec.width, rec.height, rec.mips);
        Release(old_image);
        return VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = rec.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = rec.format;
    vci.components = rec.swizzle;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, rec.mips, 0, 1};
    if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.view))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK residency: vkCreateImageView failed for '%s' demote candidate", debug_name);
        vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
        Release(old_image);
        return VK_NULL_HANDLE;
    }
    r5_name_image(rec.image, rec.view, debug_name);

    BOOL ok = TRUE;
    //	TRUE once commands naming rec.image have been recorded into the shared upload batch: from then on
    //	the GPU may execute them, so a failure must retire rec.image against the timelines instead of
    //	destroying it inline.
    BOOL recorded = FALSE;
    {
        // Allocate, record and submit are one upload-batch span (contract: AllocateUploadCmd, vkHW.h).
        // Asynchronous like Upload(): the copy joins the open batch, submitted at the next frame boundary
        // (or when full) before the frame submit that could sample the candidate, and nothing host-waits.
        // The old image's later free must wait for the copy that reads it: Release() below retires it
        // against upload_timeline_next, which already names this batch's value.
        VK_UploadBatchScope span;
        if (!span.valid())
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK residency: upload command buffer unavailable for '%s'", debug_name);
            ok = FALSE;
        }
        else
        {
            recorded = TRUE;
            const VkCommandBuffer cmd = span.cmd();
            const VkPipelineStageFlags2 consumers = HWVK.UploadConsumerStages();

            // One barrier call for both images' entry into the copy:
            //  [0] new candidate: UNDEFINED -> TRANSFER_DST_OPTIMAL, full range.
            //  [1] old_image's surviving mip range [drop_mips, old.mips): SHADER_READ_ONLY_OPTIMAL ->
            //      TRANSFER_SRC_OPTIMAL. The source scope is every stage that can sample an image (the
            //      upload consumer set), for sampled reads a previously submitted frame may still have in
            //      flight against it. No semaphore is needed: this barrier and the one that restores the
            //      layout below share one submission, and Vulkan's cross-submission barrier guarantee
            //      orders that submission against every other submission on this queue. So no submitted
            //      GPU state has old_image in a non-shader-read layout for a frame to observe, and its
            //      layout is unchanged on failure.
            VkImageMemoryBarrier2 pre[2];
            pre[0] = vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips),
                                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       VK_PIPELINE_STAGE_2_NONE, 0,
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            pre[1] = vk_barrier::Image(old_rec.image, vk_barrier::ColorRange(drop_mips, rec.mips),
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       consumers, 0,
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            vk_barrier::Record(cmd, pre, 2);

            xr_vector<VkImageCopy> regions;
            regions.reserve(rec.mips);
            u32 w = rec.width, h = rec.height;
            for (u32 n = 0; n < rec.mips; ++n)
            {
                VkImageCopy region{};
                region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, drop_mips + n, 0, 1};
                region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, n, 0, 1};
                region.extent = {w, h, 1};
                regions.push_back(region);
                w = w > 1 ? w >> 1 : 1;
                h = h > 1 ? h >> 1 : 1;
            }
            vkCmdCopyImage(cmd, old_rec.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           rec.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           u32(regions.size()), regions.data());

            // Both images' exit from the copy in one barrier call:
            //  [0] old_image's surviving range back to its resting layout; the dst scope makes the restore
            //      visible to every later submission on this queue (frame draws included).
            //  [1] new candidate: TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL.
            VkImageMemoryBarrier2 post[2];
            post[0] = vk_barrier::Image(old_rec.image, vk_barrier::ColorRange(drop_mips, rec.mips),
                                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                                        consumers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
            post[1] = vk_barrier::Image(rec.image, vk_barrier::ColorRange(0, rec.mips),
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                        consumers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
            vk_barrier::Record(cmd, post, 2);

            //	Owns cmd from here on, success or failure.
            if (!span.SubmitAsync(nullptr))
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK residency: demote submit failed for '%s'", debug_name);
                ok = FALSE;
            }
        }
    }

    // Drop the pin taken above, success or failure: old_image is as sampleable now as before the call.
    // After the batch above reserved its timeline value: if this was the last reference (a concurrent
    // Unload dropped the others), the retire it triggers samples upload_timeline_next, which then names
    // this batch, so the old image is not freed under the copy that reads it.
    Release(old_image);

    if (!ok)
    {
        if (!recorded)
        {
            // The GPU never saw rec.image.
            FreeRecord(rec);
            return VK_NULL_HANDLE;
        }
        // The batch may still execute (or already did) commands that write rec.image: register it and drop
        // its one reference so it retires against the frame and upload timelines like any released image,
        // not inline.
        {
            xrCriticalSectionGuard guard(m_guard);
            m_records[rec.image] = rec;
        }
        Release(rec.image);
        return VK_NULL_HANDLE;
    }

    xrCriticalSectionGuard guard(m_guard);
    m_records[rec.image] = rec;
    return rec.image;
}

void VK_TextureRegistry::AddRef(VkImage image)
{
    if (VK_NULL_HANDLE == image)
        return;
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it != m_records.end())
        ++it->second.refs;
}

void VK_TextureRegistry::Release(VkImage image)
{
    if (VK_NULL_HANDLE == image)
        return;
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end())
        return;
    if (--it->second.refs > 0)
        return;

    // A queued frame, or the one being recorded (the ImGui atlas rebuild releases the old atlas
    // mid-frame), may still sample this image, so it retires against the timeline (vkRetire.h).
    Retired r;
    r.rec = it->second;
    r.stamp = VK_RetireStamp::FrameAndUpload();
    m_retired.push_back(r);
    m_records.erase(it);

    // A retiring video's handle may still be in the dirty queue; drop it so FlushVideoUploads never
    // dereferences a retired record.
    if (r.rec.is_video)
    {
        auto dirty_it = std::find(m_video_dirty.begin(), m_video_dirty.end(), image);
        if (dirty_it != m_video_dirty.end())
            m_video_dirty.erase(dirty_it);
    }
}

void VK_TextureRegistry::CollectGarbage(BOOL force)
{
    //	A force collect frees without consulting any timeline, and the pending upload batch may still copy
    //	into these images: submit and wait it out before taking m_guard (no upload lock is taken under it).
    if (force)
        HWVK.DrainUploads();
    xrCriticalSectionGuard guard(m_guard);
    if (m_retired.empty())
        return;

    vk_reap_retired(m_retired, VK_RetireGate(force != FALSE), [this](Retired& r)
                    {
                        FreeRecord(r.rec);
                    });
}

void VK_TextureRegistry::FreeRecord(Record& rec)
{
    if (rec.staging)
    {
        vmaDestroyBuffer(HWVK.vma_allocator, rec.staging, rec.staging_alloc);
        rec.staging = VK_NULL_HANDLE;
        rec.staging_alloc = VK_NULL_HANDLE;
        rec.staging_mapped = nullptr;
    }
    if (rec.view)
        vkDestroyImageView(HWVK.device, rec.view, nullptr);
    if (rec.alt_view)
        vkDestroyImageView(HWVK.device, rec.alt_view, nullptr);
    if (rec.image)
    {
        //	Every image destruction funnels through here.
        vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
    }
    rec = Record();
    rec.refs = 0;
}

void VK_TextureRegistry::Destroy()
{
    //	Teardown frees every record regardless of timeline values: no upload batch may still be
    //	unsubmitted against them (DrainUploads is a no-op once the device is gone or DestroyStagingRing has
    //	discarded the batch).
    HWVK.DrainUploads();
    xrCriticalSectionGuard guard(m_guard);

    // Teardown runs after the frame loop's device-idle wait, so everything is safe to free.
    for (Retired& r : m_retired)
        FreeRecord(r.rec);
    m_retired.clear();

    for (auto& kv : m_records)
        FreeRecord(kv.second);
    m_records.clear();
    m_video_dirty.clear();
    //	The 2D, cube and 3D stand-ins were records, freed above; only the handles remain.
    m_fallback_image = VK_NULL_HANDLE;
    m_fallback_view = VK_NULL_HANDLE;
    m_fallback_array_view = VK_NULL_HANDLE;
    m_fallback_cube = VK_NULL_HANDLE;
    m_fallback_cube_view = VK_NULL_HANDLE;
    m_fallback_3d = VK_NULL_HANDLE;
    m_fallback_3d_view = VK_NULL_HANDLE;
    if (m_fallback_sampler)
        vkDestroySampler(HWVK.device, m_fallback_sampler, nullptr);
    m_fallback_sampler = VK_NULL_HANDLE;

    // Not in m_records (CreateStorageFallback never inserts there), so these need their own teardown.
    auto free_storage_fallback = [](VkImage& image, VmaAllocation& alloc, VkImageView& view)
    {
        if (view)
            vkDestroyImageView(HWVK.device, view, nullptr);
        if (image)
            vmaDestroyImage(HWVK.vma_allocator, image, alloc);
        image = VK_NULL_HANDLE;
        alloc = VK_NULL_HANDLE;
        view = VK_NULL_HANDLE;
    };
    if (m_fallback_storage_array_view)
        vkDestroyImageView(HWVK.device, m_fallback_storage_array_view, nullptr);
    m_fallback_storage_array_view = VK_NULL_HANDLE;
    free_storage_fallback(m_fallback_storage_image, m_fallback_storage_alloc, m_fallback_storage_view);
    free_storage_fallback(m_fallback_storage_cube, m_fallback_storage_cube_alloc, m_fallback_storage_cube_view);
    free_storage_fallback(m_fallback_storage_3d, m_fallback_storage_3d_alloc, m_fallback_storage_3d_view);
}
