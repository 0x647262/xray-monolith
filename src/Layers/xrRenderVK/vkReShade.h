// The command buffers ReShade records its effects into on Vulkan (ReShadeCompat/reshade_compat.h).
#pragma once

#include "vkHW.h"

// One secondary command buffer per frame slot. ReShade can only record into a buffer it saw being allocated while
// the add-on was registered, which rules out the frame's own buffer: that one is older than the registration.
class VK_ReShadePass
{
public:
    // TRUE when the effects can be drawn into the swapchain image `image` in the recording named by `serial`
    // (FrameLoopVK.record_serial). They are drawn once per recording, though the menu asks twice; ReShade itself draws
    // them once per present. Records nothing, so a refusal leaves the frame as it was.
    BOOL Prepare(u64 serial, VkImage image);

    // After Prepare. Records the effects and executes them in `cmd`, the primary buffer of frame slot `slot`, whose
    // previous use the GPU has finished. No rendering scope may be open. `image` is in COLOR_ATTACHMENT_OPTIMAL before
    // and after, `view` its attachment view. Every state bound on `cmd` is undefined afterwards.
    void Execute(VkCommandBuffer cmd, u32 slot, u64 serial, VkImage image, VkImageView view);

    // Frees the buffers. The GPU must be done with them.
    void Destroy();

    BOOL Empty() const
    {
        return VK_NULL_HANDLE == m_pool;
    }

private:
    struct Slot
    {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        void* list = nullptr; // ReShade's wrapper of cmd
    };

    BOOL Create();

    VkCommandPool m_pool = VK_NULL_HANDLE;
    Slot m_slots[R5_FRAMES_IN_FLIGHT];
    u64 m_serial = 0;
    // Set when the buffers could not be made. Stays until Destroy, so a failure is reported and tried once.
    BOOL m_failed = FALSE;
};
