#pragma once
//	Without imgui.h: with it, register_addon also asks for ReShade's table of that exact ImGui version, 1.91.8, which the
//	standard ReShade build no longer has from 6.7.0 on. The add-on draws no overlay.
#include <Windows.h>
#include <reshade/reshade.hpp>
