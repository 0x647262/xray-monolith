// vkGpuProfiler.h : where the Vulkan renderer reports to a GPU profiler.
//
// Every function is empty: the hooks mark the places a profiler backend needs, and cost nothing.
// Phases (R5_PHASE) and named scopes (RENDER_SCOPE) nest strictly. Enter, Leave, Begin, End and Collect
// are called by the thread that records the frame command buffer, the Note functions by any thread.

#pragma once

#include "../../xrCore/profiler.h"

// vkHW.h defines this before its own <vulkan/vulkan.h>; defining it here as well keeps the result
// the same whichever of the two headers a translation unit reaches first.
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

namespace vkGpuProfiler
{
    constexpr u32 no_scope = u32(-1);

    // Init once the device, the graphics queue and the queue-family index exist. Destroy against an idle
    // device, before vkDestroyDevice.
    inline void Init()
    {
    }
    inline void Destroy()
    {
    }

    // The frame's command buffer will not be submitted. The caller has idled the device.
    inline void AbandonFrame()
    {
    }

    // Frame end, after the last zone closed, outside a render pass and before vkEndCommandBuffer.
    // NoteSubmitted() follows once the command buffer has reached the queue.
    inline void Collect(VkCommandBuffer)
    {
    }
    inline void NoteSubmitted()
    {
    }

    // Named scopes. EndScope accepts no_scope.
    inline u32 BeginScope(VkCommandBuffer, LPCWSTR)
    {
        return no_scope;
    }
    inline void EndScope(VkCommandBuffer, u32)
    {
    }

    // Per-frame counters.
    inline void NotePsoMiss()
    {
    }
    inline void NotePushDescriptor()
    {
    }
    inline void NoteSet0FallbackAlloc()
    {
    }
    inline void NoteBarrier()
    {
    }
    inline void NoteEmergencyEviction()
    {
    }
    inline void NoteRenderScope()
    {
    }
    inline void NoteUndefinedTransitions(const VkImageMemoryBarrier2*, u32)
    {
    }
    // `kind` is VK_DrawStateCache::DescPush: 0 none, 1 buffers, 2 all.
    inline void NoteDescriptorPush(u32)
    {
    }
} // namespace vkGpuProfiler

// A GPU sub-zone inside the open phase, for the profiler only: no capture label and no r__gpu_timeline row.
#define R5_GPU_SUBZONE(Name) ((void)0)
