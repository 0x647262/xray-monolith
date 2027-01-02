// vkFormatTraits.h : depth/stencil facts and texel sizes of a VkFormat, in one place for xrRenderVK and
// xrRenderPC_R5.

#pragma once

// vkHW.h defines this before its own <vulkan/vulkan.h>; defining it here as well keeps the result
// the same whichever header a translation unit reaches first.
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <vulkan/vulkan.h>

inline bool vk_format_has_stencil(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
}

inline bool vk_format_has_depth(VkFormat f)
{
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_X8_D24_UNORM_PACK32 ||
           f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

// Bytes per texel of the uncompressed formats textures and render targets use; 0 for any other,
// block-compressed included.
//
// The combined depth/stencil sizes are an assumption: Vulkan does not require the two aspects to be tightly
// packed. D24_UNORM_S8_UINT is taken as 4 B (the packing desktop drivers use) and D32_SFLOAT_S8_UINT as 8 B
// (stencil padded to the depth's alignment). VMA's allocation size is what the driver actually did.
inline u32 vk_format_texel_bytes(VkFormat f)
{
    switch (f)
    {
    case VK_FORMAT_R8_UNORM:
        return 1;
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
    case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_D16_UNORM:
        return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
        return 4;
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return 16;
    default:
        return 0;
    }
}

// The aspects an image of this format carries; every non-depth/stencil format is colour.
inline VkImageAspectFlags vk_format_aspect(VkFormat f)
{
    VkImageAspectFlags aspect = 0;
    if (vk_format_has_depth(f))
        aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (vk_format_has_stencil(f))
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return aspect ? aspect : VK_IMAGE_ASPECT_COLOR_BIT;
}
