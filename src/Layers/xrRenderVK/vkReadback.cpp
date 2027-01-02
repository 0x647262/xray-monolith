// vkReadback.cpp : see vkReadback.h.

#include "stdafx.h"
#include "vkReadback.h"
#include "vkFrameLoop.h"
#include "vkBarrier.h"

namespace
{
    // A buffer waiting for the timeline to pass the last submit that could name it.
    struct retired_readback
    {
        VkBuffer buffer;
        VmaAllocation alloc;
        VK_RetireStamp stamp;
    };

    xr_vector<retired_readback> s_retired;
} // namespace

bool VK_ReadbackBuffer::Create(VkDeviceSize bytes, const char* name)
{
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo ai{};
    if (VK_SUCCESS != vmaCreateBuffer(HWVK.vma_allocator, &bci, &aci, &new_buffer, &new_alloc, &ai))
        return false;
    if (!ai.pMappedData)
    {
        vmaDestroyBuffer(HWVK.vma_allocator, new_buffer, new_alloc);
        return false;
    }
    HWVK.SetObjectName(VK_OBJECT_TYPE_BUFFER, u64(uintptr_t(new_buffer)), name);
    buffer = new_buffer;
    alloc = new_alloc;
    mapped = static_cast<const u8*>(ai.pMappedData);
    return true;
}

void VK_ReadbackBuffer::Destroy()
{
    if (VK_NULL_HANDLE != buffer)
        vmaDestroyBuffer(HWVK.vma_allocator, buffer, alloc);
    *this = VK_ReadbackBuffer();
}

void VK_ReadbackBuffer::Retire()
{
    if (VK_NULL_HANDLE != buffer)
        s_retired.push_back({buffer, alloc, VK_RetireStamp::Frame()});
    *this = VK_ReadbackBuffer();
}

void VK_ReadbackBuffer::CopyFrameColor(VkCommandBuffer cmd, VkImage image, u32 left, u32 top, u32 w, u32 h) const
{
    vk_barrier::Record(cmd, vk_barrier::FrameColorToCopySrc(image));

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {s32(left), s32(top), 0};
    region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &region);

    vk_barrier::Record(cmd, vk_barrier::FrameColorFromCopySrc(image));
}

void VK_ReadbackBuffer::HostBarrier(VkCommandBuffer cmd) const
{
    vk_barrier::Record(cmd, vk_barrier::WholeBuffer(buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                                                    VK_ACCESS_2_HOST_READ_BIT));
}

void VK_ReadbackBuffer::Invalidate() const
{
    vmaInvalidateAllocation(HWVK.vma_allocator, alloc, 0, VK_WHOLE_SIZE);
}

void vk_readback_collect_retired(bool force)
{
    if (!s_retired.empty())
        vk_reap_retired(s_retired, VK_RetireGate(force),
                        [](retired_readback& r)
                        {
                            vmaDestroyBuffer(HWVK.vma_allocator, r.buffer, r.alloc);
                        });
}

VkResult vk_wait_frame_timeline(u64 value)
{
    if (!FrameLoopVK.timeline)
        return VK_SUCCESS;
    PROF_EVENT("VK::FrameTimelineWait", PROF_CAT(Wait));
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &FrameLoopVK.timeline;
    wi.pValues = &value;
    VkResult res;
    do
    {
        res = vkWaitSemaphores(HWVK.device, &wi, UINT64_MAX);
    } while (VK_TIMEOUT == res);
    return res;
}
