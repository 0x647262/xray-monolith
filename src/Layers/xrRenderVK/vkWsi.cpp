//	vkWsi.cpp : WsiVK and its native entries (vkWsi.h).

#include "stdafx.h"
#include "vkWsi.h"

namespace
{
    constexpr VK_WsiCalls kNativeWsi = {
        vkCreateWin32SurfaceKHR,
        vkDestroySurfaceKHR,
        vkCreateSwapchainKHR,
        vkDestroySwapchainKHR,
        vkGetSwapchainImagesKHR,
        vkAcquireNextImageKHR,
        vkQueuePresentKHR,
        vkDeviceWaitIdle,
    };
} // namespace

//	Constant-initialized, so it is valid before any dynamic initializer runs.
VK_WsiCalls WsiVK = kNativeWsi;

void vk_wsi_restore_native()
{
    WsiVK = kNativeWsi;
}
