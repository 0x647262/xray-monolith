// vkBarrier.h : the one synchronization2 barrier builder and the one place a pipeline barrier is
// recorded, for xrRenderVK and xrRenderPC_R5.
//
// Record() is what feeds the profiler's barrier counter (vkGpuProfiler::NoteBarrier), so a barrier that
// does not go through it is invisible to the profiler. Nothing outside this header calls
// vkCmdPipelineBarrier2 except through Record().
//
// The builders fill exactly the fields they are given and leave the queue family indices at
// VK_QUEUE_FAMILY_IGNORED: no site here transfers queue ownership.

#pragma once

#include "vkGpuProfiler.h"

namespace vk_barrier
{
    inline VkImageSubresourceRange Range(VkImageAspectFlags aspect, u32 base_mip, u32 mips, u32 base_layer = 0,
                                         u32 layers = 1)
    {
        return {aspect, base_mip, mips, base_layer, layers};
    }

    inline VkImageSubresourceRange ColorRange(u32 base_mip, u32 mips, u32 base_layer = 0, u32 layers = 1)
    {
        return {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, mips, base_layer, layers};
    }

    inline VkImageMemoryBarrier2 Image(VkImage image, const VkImageSubresourceRange& range, VkImageLayout from,
                                       VkImageLayout to, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                       VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = src_stage;
        b.srcAccessMask = src_access;
        b.dstStageMask = dst_stage;
        b.dstAccessMask = dst_access;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = range;
        return b;
    }

    inline VkBufferMemoryBarrier2 WholeBuffer(VkBuffer buffer, VkPipelineStageFlags2 src_stage,
                                              VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                                              VkAccessFlags2 dst_access)
    {
        VkBufferMemoryBarrier2 b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        b.srcStageMask = src_stage;
        b.srcAccessMask = src_access;
        b.dstStageMask = dst_stage;
        b.dstAccessMask = dst_access;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = buffer;
        b.offset = 0;
        b.size = VK_WHOLE_SIZE;
        return b;
    }

    // The frame's colour image (the acquired swapchain image, or the offscreen target of a suppressed frame)
    // is in this state while a frame records: VK_FrameLoop::BeginFrame moves the swapchain image there and EndFrame
    // moves it on to present. The offscreen one stays in the layout its last use left (this one after a frame,
    // SHADER_READ_ONLY once sampled), and the target registry moves it here when the frame's first scope opens on it.
    // A transfer that reads it moves it out and back, with no rendering scope open.
    constexpr VkImageLayout k_frame_color_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    constexpr VkPipelineStageFlags2 k_frame_color_stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    constexpr VkAccessFlags2 k_frame_color_write = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    // READ as well: the next scope open may load the image with no other barrier in between.
    constexpr VkAccessFlags2 k_frame_color_resume =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

    inline VkImageMemoryBarrier2 FrameColorToCopySrc(VkImage image)
    {
        return Image(image, ColorRange(0, 1), k_frame_color_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     k_frame_color_stage, k_frame_color_write, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                     VK_ACCESS_2_TRANSFER_READ_BIT);
    }

    // The copy only read the image, so there is no source access to make available.
    inline VkImageMemoryBarrier2 FrameColorFromCopySrc(VkImage image)
    {
        return Image(image, ColorRange(0, 1), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, k_frame_color_layout,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0, k_frame_color_stage, k_frame_color_resume);
    }

    inline void Record(VkCommandBuffer cmd, const VkDependencyInfo& dep)
    {
        vkCmdPipelineBarrier2(cmd, &dep);
        vkGpuProfiler::NoteBarrier();
    }

    inline void Record(VkCommandBuffer cmd, const VkImageMemoryBarrier2* images, u32 count)
    {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = count;
        dep.pImageMemoryBarriers = images;
        Record(cmd, dep);
    }

    inline void Record(VkCommandBuffer cmd, const VkImageMemoryBarrier2& image)
    {
        Record(cmd, &image, 1);
    }

    inline void Record(VkCommandBuffer cmd, const VkBufferMemoryBarrier2& buffer)
    {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &buffer;
        Record(cmd, dep);
    }

    inline void Record(VkCommandBuffer cmd, const VkMemoryBarrier2& memory)
    {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &memory;
        Record(cmd, dep);
    }
} // namespace vk_barrier
