// Embedded-pass helpers shared by r5_rendertarget*.cpp and r5_output_grade.cpp.
// Each compiles its own shader object from this source and keeps its own
// state; only the identical text lives here. The image transfer they use is
// r5_pass_transfer (vkImageTransfer.h), included from here.

#pragma once

#include "../xrRenderVK/vkImageTransfer.h"

// HLSL for the SV_VertexID fullscreen triangle: no vertex buffer bound, one
// float4 position and one float2 uv out. Every embedded fullscreen pass
// compiles this same source.
extern const char r5_fullscreen_vs_hlsl[];
