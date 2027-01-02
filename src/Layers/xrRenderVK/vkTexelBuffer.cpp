// vkTexelBuffer.cpp : see vkTexelBuffer.h.

#include "stdafx.h"
#include "vkTexelBuffer.h"
#include "vkBarrier.h"

namespace
{
    constexpr VkBufferUsageFlags k_buffer_usage = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    // vkCmdUpdateBuffer takes at most 65536 bytes a call
    constexpr u32 k_update_chunk = 65536;

    // A buffer and its views waiting for the last submit that could name them.
    struct retired_texel_buffer
    {
        VkBuffer buffer;
        VmaAllocation alloc;
        VkBufferView view;
        VkBufferView view_scalar;
        VK_RetireStamp stamp;
    };

    xr_vector<retired_texel_buffer> s_retired;

    VkPipelineStageFlags2 consumer_stages()
    {
        return HWVK.UploadConsumerStages() | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    }

    void buffer_barrier(VkCommandBuffer cmd, VkBuffer buffer, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        vk_barrier::Record(cmd, vk_barrier::WholeBuffer(buffer, src_stage, src_access, dst_stage, dst_access));
    }

    // Every earlier reader and writer of the buffer against a transfer write into it: the draws and
    // dispatches of this and the frames in flight, an indirect args read, an earlier copy.
    void barrier_consumers_to_transfer(VkCommandBuffer cmd, VkBuffer buffer)
    {
        buffer_barrier(cmd, buffer, consumer_stages(),
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                           VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                       VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }

    void barrier_transfer_to_transfer(VkCommandBuffer cmd, VkBuffer buffer)
    {
        buffer_barrier(cmd, buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }

    // The transfer writes against every consumer: shader reads and writes of every stage the device has,
    // a readback copy, and the indirect args read of a dispatch.
    void barrier_transfer_to_consumers(VkCommandBuffer cmd, VkBuffer buffer)
    {
        buffer_barrier(cmd, buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, consumer_stages(),
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    }

    void free_retired(retired_texel_buffer& r)
    {
        if (VK_NULL_HANDLE != r.view_scalar)
            vkDestroyBufferView(HWVK.device, r.view_scalar, nullptr);
        if (VK_NULL_HANDLE != r.view)
            vkDestroyBufferView(HWVK.device, r.view, nullptr);
        if (VK_NULL_HANDLE != r.buffer)
            vmaDestroyBuffer(HWVK.vma_allocator, r.buffer, r.alloc);
    }
} // namespace

const char* VK_TexelBuffer::Create(u32 rows, bool uint_rows, bool storage, bool indirect, const char* name)
{
    // STORAGE_TEXEL_BUFFER is added only on request: the bit makes every view of the buffer need the storage
    // texel feature of its format (VUID-VkBufferViewCreateInfo-buffer-00934).
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = VkDeviceSize(rows) * k_row_bytes;
    bci.usage = k_buffer_usage | (storage ? VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT : 0) |
                (indirect ? VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT : 0);
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    // counts only when the buffer gets memory of its own, as one over half a block does: 0.5 as in a shared
    // block, not the default 0 that the driver pages out first
    aci.priority = 0.5f;

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_alloc = VK_NULL_HANDLE;
    if (VK_SUCCESS != vmaCreateBuffer(HWVK.vma_allocator, &bci, &aci, &new_buffer, &new_alloc, nullptr))
        return "the allocation failed";

    VkBufferViewCreateInfo vci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
    vci.buffer = new_buffer;
    vci.format = uint_rows ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT;
    vci.offset = 0;
    vci.range = VK_WHOLE_SIZE;
    VkBufferView new_view = VK_NULL_HANDLE;
    VkBufferView new_view_scalar = VK_NULL_HANDLE;
    const char* view_failure = "a texel buffer view could not be created";
    bool ok = VK_SUCCESS == vkCreateBufferView(HWVK.device, &vci, nullptr, &new_view);
    if (ok && uint_rows && storage)
    {
        // the one-uint-an-element view of RWBuffer<uint>, four elements a row: only a compute pass
        // writes through it, so only a storage buffer has it
        if (u64(rows) * 4 > HWVK.physical_device_props.limits.maxTexelBufferElements)
        {
            view_failure = "four elements a row exceed maxTexelBufferElements";
            ok = false;
        }
        else
        {
            vci.format = VK_FORMAT_R32_UINT;
            ok = VK_SUCCESS == vkCreateBufferView(HWVK.device, &vci, nullptr, &new_view_scalar);
        }
    }
    if (!ok)
    {
        if (VK_NULL_HANDLE != new_view_scalar)
            vkDestroyBufferView(HWVK.device, new_view_scalar, nullptr);
        if (VK_NULL_HANDLE != new_view)
            vkDestroyBufferView(HWVK.device, new_view, nullptr);
        vmaDestroyBuffer(HWVK.vma_allocator, new_buffer, new_alloc);
        return view_failure;
    }

    HWVK.SetObjectName(VK_OBJECT_TYPE_BUFFER, u64(uintptr_t(new_buffer)), name);

    buffer = new_buffer;
    alloc = new_alloc;
    view = new_view;
    view_scalar = new_view_scalar;
    return nullptr;
}

void VK_TexelBuffer::Retire()
{
    if (VK_NULL_HANDLE != buffer || VK_NULL_HANDLE != view || VK_NULL_HANDLE != view_scalar)
        s_retired.push_back({buffer, alloc, view, view_scalar, VK_RetireStamp::Frame()});
    *this = VK_TexelBuffer();
}

void VK_TexelBuffer::Write(VkCommandBuffer cmd, bool fresh, bool zero, const void* data, u64 bytes) const
{
    // a buffer that exists already may be read by frames in flight
    if (!fresh)
        barrier_consumers_to_transfer(cmd, buffer);

    if (zero)
        vkCmdFillBuffer(cmd, buffer, 0, VK_WHOLE_SIZE, 0);
    if (zero && bytes)
        barrier_transfer_to_transfer(cmd, buffer);
    const u8* src = static_cast<const u8*>(data);
    for (u64 at = 0; at < bytes; at += k_update_chunk)
    {
        const u64 size = std::min<u64>(bytes - at, k_update_chunk);
        vkCmdUpdateBuffer(cmd, buffer, at, size, src + at);
    }
    barrier_transfer_to_consumers(cmd, buffer);
}

void VK_TexelBuffer::CopyTo(VkCommandBuffer cmd, VkDeviceSize offset, VkDeviceSize bytes, VkBuffer dst) const
{
    // every earlier write of the buffer (compute passes of this and the frames in flight, a fill or an
    // upload) against the transfer read
    buffer_barrier(cmd, buffer, consumer_stages() | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT);

    VkBufferCopy region{};
    region.srcOffset = offset;
    region.dstOffset = 0;
    region.size = bytes;
    vkCmdCopyBuffer(cmd, buffer, dst, 1, &region);

    // the read finishes before any later write or read of the buffer starts; no data moves, so the
    // source access is the transfer read alone
    buffer_barrier(cmd, buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, consumer_stages(),
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}

void vk_texel_buffer_collect_retired(bool force)
{
    if (!s_retired.empty())
        vk_reap_retired(s_retired, VK_RetireGate(force), free_retired);
}
