// vkTexture_internal.h : the mip byte math shared by vkTexture.cpp, vkTextureDDS.cpp and vkTextureStats.cpp.
// Not part of the interface in vkTexture.h; include it only from those files.

#pragma once

#include "vkTexture.h"

//	Defined in vkTexture.cpp, with their contracts.
size_t r5_mip_bytes(VkFormat f, u32 w, u32 h);
u64 r5_estimated_image_bytes(VkFormat format, u32 width, u32 height, u32 depth, u32 layers, u32 samples, u32 mips);
