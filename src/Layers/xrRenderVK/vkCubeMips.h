// vkCubeMips.h : the mip levels a cube map file leaves out, built on the CPU.
//
// D3DX gives every cube map it loads a full chain, filtering down from the last level the file stores. Shaders
// written against that ask a sky for level 8 whatever its file holds, and with one level in the image they
// would get the full-resolution sky instead of its average.

#pragma once

// Whether the levels of a cube of this format can be built: BC1, BC3 and 8-bit RGBA or BGRA.
bool r5_cube_mips_supported(VkFormat format);

// Writes every level below `level` (width x height, tightly packed), down to 1x1 and largest first, to `dst`:
// a 2x2 average of the stored values per step, compressed again for the BC formats. FALSE when its working
// memory could not be allocated.
bool r5_cube_mip_tail(VkFormat format, const u8* level, u32 width, u32 height, u8* dst);
