// r5_rendertarget_accum_internal.h - declarations shared by the light-accumulation translation
// units (r5_rendertarget_accum.cpp and the files split from it). Private to them: include it after
// stdafx.h and r5_rendertarget.h, never from anywhere else.

#pragma once

#include "r5_rendertarget_internal.h"

//	Appends `tex` to both lists of a two-list pass when `table` declares `name`. FALSE when nothing
//	was bound.
inline BOOL r5_bind_pair(STextureList* (&lists)[2], R_constant_table& table, LPCSTR name, const ref_texture& tex)
{
	const R_constant* C = table.get(name);
	if (!C || !tex)
		return FALSE;
	for (STextureList* list : lists)
		r5_bind_tex(*list, *C, tex);
	return TRUE;
}

//	Releases a pass variant that failed to build, whole, because the draw selects a variant on its
//	`ps`. TRUE when the pass can run without it.
inline BOOL r5_drop_variant(R5PassBase& pass, BOOL required)
{
	pass.release();
	return !required;
}

//	Fills `elem_count` texels, at most 4, with rejection-sampled byte pairs kept at least 32 apart
//	in L1, packed as R4's color_rgba(x0, y0, y1, x1). FALSE when a sample hit the attempt cap and
//	was accepted unseparated.
bool r5_generate_jitter(u32* dest, u32 elem_count);
