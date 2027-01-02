#pragma once
//	The window-system calls of the renderer, held as a table so that an adapter can route them.

#include "vkHW.h"

//	The surface, swapchain, present and wait-idle calls the renderer makes. The surface calls are always the
//	native Vulkan functions. The others are native until Streamline is active (vkStreamline.cpp), then its
//	proxies, which must see every swapchain and present call. Call these, never the vk* names directly.
struct VK_WsiCalls
{
    PFN_vkCreateWin32SurfaceKHR CreateWin32SurfaceKHR;
    PFN_vkDestroySurfaceKHR DestroySurfaceKHR;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR;
    PFN_vkQueuePresentKHR QueuePresentKHR;
    PFN_vkDeviceWaitIdle DeviceWaitIdle;
};
//	Holds the native functions from program load.
extern VK_WsiCalls WsiVK;

//	Puts the native functions back in every entry of WsiVK.
void vk_wsi_restore_native();
