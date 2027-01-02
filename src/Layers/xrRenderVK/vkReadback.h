// vkReadback.h : host-visible buffers the GPU copies into for the CPU to read, and the frame
// timeline wait that goes with them. Render thread only.

#pragma once

#include "vkHW.h"

// A host-visible, cached, persistently mapped transfer destination. Copying the struct copies the
// handles, not the buffer: exactly one of the copies releases it, with Destroy or Retire.
struct VK_ReadbackBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    // valid while buffer is
    const u8* mapped = nullptr;

    // Only on an empty struct, which FALSE leaves empty. `name` is the debug object name.
    bool Create(VkDeviceSize bytes, const char* name);
    // Frees now: no pending command buffer may name the buffer.
    void Destroy();
    // For a buffer the frame being recorded may name: freed once the frame timeline passes that
    // frame's submit, by vk_readback_collect_retired.
    void Retire();
    // Records the copy of the w x h block at left, top of the frame's colour image (vkBarrier.h) into the
    // start of the buffer, moving the image out of its resting state and back. No rendering scope may be
    // open.
    void CopyFrameColor(VkCommandBuffer cmd, VkImage image, u32 left, u32 top, u32 w, u32 h) const;
    // Record after the copy, on the same command buffer: makes the transfer write visible to the host.
    void HostBarrier(VkCommandBuffer cmd) const;
    // Call before the host reads what a completed copy wrote.
    void Invalidate() const;
};

// Frees the retired buffers the timeline has passed. force frees all, only legal with the device idle.
void vk_readback_collect_retired(bool force);

// Blocks until the frame timeline reaches `value`; VK_SUCCESS at once while there is no timeline.
VkResult vk_wait_frame_timeline(u64 value);
