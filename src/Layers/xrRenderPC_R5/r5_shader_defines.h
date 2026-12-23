// r5_shader_defines.h : the global #define set of the R5 shaders, as a function of the settings that select it.
// r5_build_shader_defines (r5_shader_options.cpp) fills the settings from the console variables and the device, the offline
// validator (utils/r5_shader_validator) from its presets, so both compile under the same names. No engine includes.
//
// The names, values and order are what tell two configurations of the same source apart: the SPIR-V cache key hashes them.

#pragma once

#include "r5_clamp.h" // r5_clamp_finite

#include <algorithm>
#include <cstdio>

enum
{
	R5_MSAA_ATEST_NONE = 0x0,
	R5_MSAA_ATEST_DX10_0_ATOC = 0x1,
	R5_MSAA_ATEST_DX10_1_NATIVE = 0x2,
	R5_MSAA_ATEST_DX10_1_ATOC = 0x3,
};

//	The settings as the engine holds them: gating and clamping happen in r5_emit_shader_defines.
struct R5_ShaderDefineSettings
{
	unsigned smap_size = 0;
	bool fp16_filter = false, fp16_blend = false;
	bool hw_smap = false, hw_smap_pcf = false, hw_smap_fetch4 = false;
	bool sjitter = false, use_branching = false, use_vtf = false, tshadows = false;
	bool mblur = false, sunfilter = false, sunstatic = false, forceskinw = false, ssao_blur = false;
	bool shading_rate = false; // the device takes a primitive shading rate

	bool ssao_hdao = false, ssao_hbao = false, ssao_half_data = false, hbao_vectorized = false;

	bool msaa = false, msaa_opt = false;
	unsigned msaa_samples = 1, msaa_alphatest = R5_MSAA_ATEST_NONE;

	int skinning_mode = -1;

	bool advancedpp = false, soft_water = false, soft_particles = false, dof = false, steep_parallax = false;
	unsigned sunshafts_mode = 0, sun_shafts = 0, ssao = 0, ssao_mode = 0, sun_quality = 0;

	bool reflections = false;
	unsigned smaa_quality = 0;
	bool vendor_amd = false, vendor_nvidia = false;
	bool sm_4_1 = false, sm_5 = false, minmax_sm = false;

	float ssfx_rain_quality = 0, ssfx_int_grass = 0;
	int ssfx_ssr_quality = 0;
	float ssfx_water_quality = 0, ssfx_water_parallax = 0;
	int ssfx_il_quality = 0, ssfx_ao_quality = 0, ssfx_pom_refine = 0, ssfx_terrain_pom_refine = 0;
	float ssfx_sss_dir_quality = 0, ssfx_sss_omni_quality = 0;

	int shader_bus = 0;
};

// The AO family. `add` takes (const char* name, const char* value) and must copy both.
template <class Add>
void r5_emit_ao_defines(const R5_ShaderDefineSettings& s, Add&& add)
{
	if (s.ssao_hdao)
		add("HDAO", "1");
	else if (s.ssao_hbao)
	{
		add("SSAO_OPT_DATA", s.ssao_half_data ? "2" : "1");
		if (s.hbao_vectorized)
			add("VECTORIZED_CODE", "1");
		add("USE_HBAO", "1");
		//	ssao_hbao.ps declares its ray table as the legacy lower-case `uniform texture2D jitter4;`, which FXC accepts and DXC rejects
		//	("unknown type name 'texture2D'"). A macro rather than a shim rule: it exists only in this permutation, so no other shader's
		//	cache key changes, and nothing else in the tree spells the type that way. Checked offline with r5_shader_validator over the
		//	stock r3 tree and the GAMMA VFS winners (combine_1 and its _nomsaa wrapper compile with it, fail without).
		add("texture2D", "Texture2D");
	}
}

// The whole set, in cache key order. `add` as above.
template <class Add>
void r5_emit_shader_defines(const R5_ShaderDefineSettings& s, Add&& add)
{
	char tmp[32];
	auto flag = [&](bool on, const char* name)
	{
		if (on)
			add(name, "1");
	};
	auto value = [&](const char* name, int v)
	{
		std::snprintf(tmp, sizeof(tmp), "%d", v);
		add(name, tmp);
	};

	// --- SMAP_size. Plain "%d", not R4's "%04d": that emits 0768 (invalid octal to DXC) and 0256/0512 (valid octal, silently a
	// different size).
	value("SMAP_size", int(s.smap_size));

	flag(s.fp16_filter, "FP16_FILTER");
	flag(s.fp16_blend, "FP16_BLEND");
	flag(s.hw_smap, "USE_HWSMAP");
	flag(s.hw_smap_pcf, "USE_HWSMAP_PCF");
	flag(s.hw_smap_fetch4, "USE_FETCH4");
	flag(s.sjitter, "USE_SJITTER");
	flag(s.use_branching, "USE_BRANCHING");
	flag(s.use_vtf, "USE_VTF");
	flag(s.tshadows, "USE_TSHADOWS");
	flag(s.mblur, "USE_MBLUR");
	flag(s.sunfilter, "USE_SUNFILTER");
	flag(s.sunstatic, "USE_R2_STATIC_SUN");
	flag(s.forceskinw, "SKIN_COLOR");
	flag(s.ssao_blur, "USE_SSAO_BLUR");
	// R4 defines this for every shader (r4.cpp). The r3 detail shaders test it to read their blades by instance from a structured
	// buffer, which r5_detail_manager_vs.cpp feeds.
	add("USE_DX11", "1");
	// The device takes a shading rate from the vertex shader (SV_ShadingRate). Only then: a module that writes it is refused
	// otherwise (VK_HW::CreateShaderModule).
	flag(s.shading_rate, "R5_SHADING_RATE");

	// --- AO family
	r5_emit_ao_defines(s, add);

	// --- ISAMPLE, R4's slot
	if (s.msaa)
		add("ISAMPLE", "0");

	// --- skinning, R4's block
	if (s.skinning_mode < 0)
		add("SKIN_NONE", "1");
	else if (s.skinning_mode <= 4)
	{
		std::snprintf(tmp, sizeof(tmp), "SKIN_%d", s.skinning_mode);
		add(tmp, "1");
	}

	// --- advanced post-process gated options, R4's block
	auto adv_flag = [&](bool on, const char* name) { flag(s.advancedpp && on, name); };
	adv_flag(s.soft_water, "USE_SOFT_WATER");
	adv_flag(s.soft_particles, "USE_SOFT_PARTICLES");
	adv_flag(s.dof, "USE_DOF");

	auto adv_value = [&](bool on, const char* name, unsigned v)
	{
		if (s.advancedpp && on)
			value(name, int(v));
	};
	adv_value(s.sunshafts_mode != 0, "SUN_SHAFTS_QUALITY", s.sun_shafts);
	//	Local clamp only, at this define emission site. R4 instead mutates the global ps_r_ssao cvar itself (R4's
	//	CRenderTarget constructor, r4_rendertarget.cpp), gated on the live ps_r_ssao_mode cvar (the source of the mode==2/hdao
	//	special path elsewhere, e.g. r5_rendertarget.cpp's m_ssao_mode/m_ssao_ultra latch). Porting that global mutation would
	//	change what every other ps_r_ssao reader sees this frame, so only the value fed to this one define is clamped.
	//	adv_value's "on" gate stays the raw, unclamped value, as in R4's `if (... && ps_r_ssao)` gate.
	//	HBAO is clamped too, independent of the mode token: ssao_hbao.ps defines its direction/step counts only for SSAO_QUALITY
	//	1..3 and does not compile at 4, which the r2_ssao_hbao flag plus st_opt_ultra can still reach with the mode token on hdao.
	const unsigned ssao_quality_local = (2 != s.ssao_mode || s.ssao_hbao) ? std::min(s.ssao, 3u) : s.ssao;
	adv_value(s.ssao != 0, "SSAO_QUALITY", ssao_quality_local);
	adv_value(s.sun_quality != 0, "SUN_QUALITY", s.sun_quality);
	adv_flag(s.steep_parallax, "ALLOW_STEEPPARALLAX");

	// --- lvutner block, R4's shape
	flag(s.reflections, "USE_REFLECTIONS");
	if (s.smaa_quality)
		value("SMAA_QUALITY", int(s.smaa_quality));

	flag(s.vendor_amd, "INT_RENDER_AMD");
	flag(s.vendor_nvidia, "INT_RENDER_NVIDIA");

	// --- shader model
	flag(s.sm_4_1, "SM_4_1");
	flag(s.sm_5, "SM_5");
	flag(s.minmax_sm, "USE_MINMAX_SM");

	// --- SSFX quality values, all console-driven, R4's block
	auto ssfx_val = [&](const char* name, unsigned char v) { value(name, v); };
	if (s.ssfx_rain_quality > 0)
		ssfx_val("SSFX_RAIN_QUALITY", static_cast<unsigned char>(s.ssfx_rain_quality));
	if (s.ssfx_int_grass > 0)
		ssfx_val("SSFX_INT_GRASS", static_cast<unsigned char>(s.ssfx_int_grass));
	auto ssfx_int = [&](const char* name, int v, int lo, int hi)
	{
		ssfx_val(name, static_cast<unsigned char>(std::min(std::max(v, lo), hi)));
	};
	ssfx_int("SSFX_SSR_QUALITY", s.ssfx_ssr_quality, 0, 5);
	ssfx_val("SSFX_WATER_QUALITY", static_cast<unsigned char>(r5_clamp_finite(s.ssfx_water_quality, 0.0f, 4.0f)));
	ssfx_val("SSFX_WATER_PARALLAX", static_cast<unsigned char>(r5_clamp_finite(s.ssfx_water_parallax, 0.0f, 3.0f)));
	ssfx_int("SSFX_IL_QUALITY", s.ssfx_il_quality, 0, 64);
	ssfx_int("SSFX_AO_QUALITY", s.ssfx_ao_quality, 2, 8);
	ssfx_int("SSFX_POM_REFINE", s.ssfx_pom_refine, 0, 1);
	ssfx_int("SSFX_TERRA_POM_REFINE", s.ssfx_terrain_pom_refine, 0, 1);
	ssfx_int("SSFX_SSS_DIR_QUALITY", static_cast<int>(s.ssfx_sss_dir_quality), 1, 24);
	ssfx_int("SSFX_SSS_OMNI_QUALITY", static_cast<int>(s.ssfx_sss_omni_quality), 1, 12);
	add("SSFX_MODEXE", "1");

	// --- MSAA tail
	if (s.msaa)
	{
		add("USE_MSAA", "1");
		value("MSAA_SAMPLES", int(s.msaa_samples));
		flag(s.msaa_opt, "MSAA_OPTIMIZATION");
		switch (s.msaa_alphatest)
		{
		case R5_MSAA_ATEST_DX10_0_ATOC:
			add("MSAA_ALPHATEST_DX10_0_ATOC", "1");
			break;
		case R5_MSAA_ATEST_DX10_1_ATOC:
			add("MSAA_ALPHATEST_DX10_1_ATOC", "1");
			break;
		case R5_MSAA_ATEST_DX10_1_NATIVE:
			add("MSAA_ALPHATEST_DX10_1", "1");
			break;
		}
	}

	// The bus version gates shader-side declarations (`#if SHADER_BUS >= 8`), so it has to reach the cache key, as in R4.
	value("SHADER_BUS", s.shader_bus);
}
