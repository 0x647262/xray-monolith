// r5_shader_options.cpp - the shader option probes (r5_setup_shader_options) and the #define set they feed
// (r5_build_shader_defines).
//
// Two things to preserve when editing:
// 1. r5_setup_shader_options must stay re-runnable, and is re-run from CRender::create. The first call happens before the game's
//    archives are mounted, so every FS.exist() probe there answers FALSE and the whole SSFX family reports unavailable. It
//    resets its struct first for that reason.
// 2. The define names, values and order are what tell two configurations of the same source apart: the SPIR-V cache key hashes
//    them. The set itself is r5_shader_defines.h, shared with utils/r5_shader_validator.

#include "stdafx.h"
#include "r5_engine_interface.h"
#include "../../xrEngine/XR_IOConsole.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "r5_create_shader.h"
#include "r5_corpus_shader.h"
#include "r5_rendertarget.h"
#include "r5_shader_defines.h"
#include "r5_bus_buffers.h"
#include "r5_bus_mask.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkLog.h"
#include "../xrRenderVK/vkConstantTable.h"
#include "../xrRenderVK/vkVertexLayout.h"
#include "../xrRenderVK/vkConstantRing.h"
#include "../xrRenderVK/vkIndirectRing.h"
#include "../xrRenderVK/vkSamplerCache.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkPipeline.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderVK/vkSH_Texture.h" // r5_texture_tasks_resume/_stop_and_wait
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRender/FVF.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "r5_debug_render.h"
#include "../xrRender/xrRender_console.h"

#include "../../xrEngine/xr_ioc_cmd.h"

// engine-owned (xr_ioc_cmd.cpp), set from the renderer_r* token name
extern ENGINE_API BOOL r2_sun_static;

//////////////////////////////////////////////////////////////////////////
// Shader options and the #define engine: a port of R4's `o` struct setup plus its shader_compile define block.

//	Definition of the extern declared in r5_light.h. Command-line derived; the default (false) is R4's own, and nothing reads it
//	before r5_setup_shader_options() runs once at boot.
bool g_r5_noshadows = false;

//	Derives o.dx11_hdr10 from the live swapchain and reports a change. Called by r5_setup_shader_options and by
//	CRender::reset_end (after the swapchain of a full reset bracket exists, before the new CRenderTarget reads the field).
//	Logs when the (requested, active) pair changes, so a request the display could not honour is visible once per state.
void r5_refresh_hdr10_option()
{
	const u32 active = HWVK.hdr10_active() ? 1u : 0u;
	r5_o.dx11_hdr10 = active;

	static int s_last_state = -1;
	const int state = (ps_r4_hdr10_on ? 2 : 0) | int(active);
	if (state == s_last_state)
		return;
	s_last_state = state;
	if (active)
		RendererLog(ELogCategory::Presentation, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
		    "VK: HDR10 output active - o.dx11_hdr10 = 1 (swapchain format %d, color space %d): FP16 scene chain, "
		    "PQ output shaders, 16-bit PNG screenshots",
		    int(HWVK.swapchain_format), int(HWVK.swapchain_color_space));
	else if (ps_r4_hdr10_on)
		RendererLog(ELogCategory::Presentation, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
		    "r4_hdr10_on requested but the swapchain did not negotiate HDR10 (needs an HDR display with Windows "
		    "HDR enabled) - o.dx11_hdr10 = 0, rendering stays SDR");
}

//	r3_msaa is a live, settable console var (xrRender_console.cpp registers it unconditionally) and persists by name in
//	user.ltx, so a user can run with it set and get silence. Unlike the HBAO case below this must not be normalized away: it is
//	the same shared var R4 reads, so clearing it here would rewrite the config the DX renderer boots from. Report instead,
//	once per launch. The option probes run at boot alone, so CRender::reset_end calls this too, for MSAA turned on later.
void r5_report_unsupported_msaa()
{
	static bool s_reported = false;
	if (s_reported || !ps_r3_msaa)
		return;
	s_reported = true;
	RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
	    "r3_msaa is %u (%ux, alphatest mode %u) - MSAA is unsupported on R5: no multisample "
	    "attachment and no per-sample pipeline variants exist, so rendering stays at 1 sample. "
	    "Use r2_smaa for antialiasing instead",
	    ps_r3_msaa, 1u << ps_r3_msaa, ps_r3_msaa_atest);
}

//	r5_setup_shader_options' option groups, one function each, in the order it runs them.

//	Texture loading, occlusion queries, shadow-map size and the launch switches.
static void r5_probe_launch_options(R5_ShaderOptions& o)
{
	o.no_ram_textures = ps_r__common_flags.test(RFLAG_NO_RAM_TEXTURES) ||
		Core.ParamsData.test(ECoreParams::noramtex);
	vk_texture_set_ram_first(!o.no_ram_textures);

	// R4's -no_occq switches its light occlusion queries off.
	o.light_occq = !Core.ParamsData.test(ECoreParams::no_occq);

	// SMAP / DST, as R4 derives them: the DX10+ path hardcodes all of these, there is nothing to query. Same on Vulkan.
	o.HW_smap = TRUE;
	o.HW_smap_PCF = TRUE;
	o.HW_smap_FETCH4 = FALSE;
	o.fp16_filter = TRUE;
	o.fp16_blend = TRUE;

	o.smapsize = 2048; // R4's default
	if (Core.ParamsData.test(ECoreParams::smap1536)) o.smapsize = 1536;
	if (Core.ParamsData.test(ECoreParams::smap2048)) o.smapsize = 2048;
	if (Core.ParamsData.test(ECoreParams::smap2560)) o.smapsize = 2560;
	if (Core.ParamsData.test(ECoreParams::smap3072)) o.smapsize = 3072;
	if (Core.ParamsData.test(ECoreParams::smap4096)) o.smapsize = 4096;

	// R4's -volumetric1/-volumetric2/-volumetric4 launch switches: same tokens, same last-one-wins order (4 is checked last, so it
	// wins over 1/2 when more than one is passed, as R4's fall-through if-chain does). Consumed by rt_ssfx_volumetric/_tmp's
	// create-time size and phase_ssfx_volumetric_blur's blur_setup dims.
	o.volsize = 8;
	if (Core.ParamsData.test(ECoreParams::volumetric1)) o.volsize = 1;
	if (Core.ParamsData.test(ECoreParams::volumetric2)) o.volsize = 2;
	if (Core.ParamsData.test(ECoreParams::volumetric4)) o.volsize = 4;

	//	-sunfilter is not honoured. It makes the mounted sun shaders write a bare shadow term for a separate filter
	//	pass, which this renderer does not have.
	static bool s_sunfilter_reported = false;
	if (!s_sunfilter_reported && Core.ParamsData.test(ECoreParams::sunfilter))
	{
		s_sunfilter_reported = true;
		RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
		    "-sunfilter is ignored on R5: there is no filtered sun pass");
	}
	o.sjitter = Core.ParamsData.test(ECoreParams::sjitter);
	o.Tshadows = Core.ParamsData.test(ECoreParams::tsh);
	o.forceskinw = Core.ParamsData.test(ECoreParams::skinw);
	o.distortion_enabled = !Core.ParamsData.test(ECoreParams::nodistort); // R4 parity

	// R4's o.noshadows: -noshadows OR -r4_dev suppresses local/static shadow-casting. CLight_R5::is_shadowing() is the consumer.
	g_r5_noshadows = Core.ParamsData.test(ECoreParams::noshadows) ||
	                 Core.ParamsData.test(ECoreParams::r4_dev);
}

static void r5_pin_sun_and_advanced_pp(R5_ShaderOptions& o)
{
	// Both are derived from the renderer_r* token name at console time: CreateRendererList registers R5 as renderer_r4, so CCC_r2
	// treats it as R4 and the engine globals resolve the R4 way (sun_static FALSE, advanced_pp TRUE) whenever a renderer_* line
	// executes. The pins below equal that resolution and stay pinned rather than reading the globals, so the values hold even on a
	// boot where no renderer token ever runs.
	// The two pins are a parity assertion. R4 does not pin: CRender::create (r4.cpp) reads these same two globals, so if a boot
	// leaves either global at a value the pin disagrees with, R4 and R5 compile different shader permutations from the same scene.
	// o.sunstatic feeds USE_R2_STATIC_SUN (see the define engine below), which decides whether the mounted common.h resolves
	// `xmaterial` to the constant 1/4 or to L_material.w, and so whether the combine reads the G-buffer's P.w as sun-occlusion or
	// as the material word; a silent disagreement would mis-light exactly the geometry that has no baked lightmap to fall back on.
	// So the globals are reported next to the pins, once, at init, under the debug gate and routed to the dedicated VK log; a run
	// where pinned and global agree prints "match".
	if (RenderDebug::Enabled())
	{
		extern ENGINE_API BOOL r2_advanced_pp;
		const BOOL pinned_sun = FALSE, pinned_pp = TRUE;
		const bool sun_ok = (!!r2_sun_static == !!pinned_sun);
		const bool pp_ok = (!!r2_advanced_pp == !!pinned_pp);
		RendererLog(ELogCategory::Control, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
		    "%s VK permutation: sunstatic pinned %d vs engine global %d (%s) | "
		    "advancedpp pinned %d vs engine global %d (%s) | USE_R2_STATIC_SUN %s, "
		    "so xmaterial resolves to %s",
		    (sun_ok && pp_ok) ? "*" : "!",
		    int(!!pinned_sun), int(!!r2_sun_static), sun_ok ? "match" : "MISMATCH - R4 would differ",
		    int(!!pinned_pp), int(!!r2_advanced_pp), pp_ok ? "match" : "MISMATCH - R4 would differ",
		    pinned_sun ? "defined" : "NOT defined",
		    pinned_sun ? "the constant 1/4" : "L_material.w");
	}
	o.sunstatic = FALSE;
	o.advancedpp = TRUE;
}

//	The device-derived caps and the vendor flags. Returns the PCI vendor id.
static u32 r5_probe_device_caps(R5_ShaderOptions& o)
{
	// caps, as R4 derives them. The DX10+ path pins both to TRUE; every Vulkan 1.3 device satisfies them too.
	o.use_branching = TRUE;
	o.use_vtf = TRUE;
	// R4 asserts FL >= 11_0, so SM_5 is unconditional. SM_4_1 follows the registered, user.ltx-persisted "r3_use_dx10_1" mask
	// (R3FLAG_USE_DX10_1, default clear) as r4.cpp derives it; R4's extra FeatureLevel >= 10_1 term is always true here. No
	// engine-side code reads o.dx10_sm4_1; the define selects shader arms only. In the stock r3 tree those are gather.ps
	// (sm_gather / sm_minmax_gather: a real Texture2D.Gather instead of the four-SampleLevel emulation, reached from
	// create_minmax_sm.ps and shadow.h's cheap_reject) and ssao_hdao.ps's gather-coordinate snap. Every Gather there has literal
	// offsets or none, and SMAA already takes its 4_1 arm under SM_5. R5 enables shaderImageGatherExtended when the device has it
	// (VK_HW::CreateDevice), so a non-literal offset would still compile.
	// It is not pinned TRUE: that would diverge from R4's default (a cleared flag) and retarget every cached permutation name.
	// The DX10.1 MSAA side of the same flag (dx10_msaa_hybrid) stays off with MSAA off, below.
	o.sm_5 = TRUE;
	o.dx10_sm4_1 = ps_r2_ls_flags.test((u32)R3FLAG_USE_DX10_1) ? TRUE : FALSE;

	const u32 vendor = HWVK.physical_device_props.vendorID;
	o.vendor_amd = (vendor == 0x1002);
	o.vendor_nvidia = (vendor == 0x10DE);
	return vendor;
}

static void r5_probe_ssao(R5_ShaderOptions& o)
{
	// SSAO, as R4 derives it
	o.ssao_blur_on = ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_BLUR) && (ps_r_ssao != 0);
	o.ssao_opt_data = ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_OPT_DATA) && (ps_r_ssao != 0);
	o.ssao_half_data = ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_HALF_DATA) && o.ssao_opt_data && (ps_r_ssao != 0);
	o.ssao_hdao = ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_HDAO) && (ps_r_ssao != 0);
	//	HDAO and the downsampled-depth family are mutually exclusive: the HDAO body carries its own depth handling, so leaving the
	//	gate open would allocate and fill a target nothing reads.
	if (o.ssao_hdao)
		o.ssao_opt_data = FALSE;
	//	HBAO, as r4.cpp derives it. The AO is computed in place by the mounted scene combine (combine_1.ps -> ssao_hbao.ps's
	//	calc_hbao, selected by USE_HBAO), reading the downsampled depth through s_half_depth and the jitter4 ray table; there is no
	//	AO target and no separate AO pass, so m_ssao_mode stays 0 and rt_ssao is never created (r5_rendertarget.cpp). R4's side
	//	effect is kept: HBAO forces opt-data on, which is what makes rt_half_depth exist and phase_downsamp fill it.
	//	"hbao_vectorized" is R4's AMD-only per-direction path.
	o.ssao_hbao = !o.ssao_hdao && ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_HBAO) && (ps_r_ssao != 0);
	o.hbao_vectorized = FALSE;
	if (o.ssao_hbao)
	{
		if (o.vendor_amd)
			o.hbao_vectorized = TRUE;
		o.ssao_opt_data = TRUE;
	}
}

//	MSAA is pinned off; HDR10 follows the swapchain.
static void r5_probe_msaa_and_hdr10(R5_ShaderOptions& o)
{
	// R5 has no MSAA: R4 derives o.dx10_msaa live from the ps_r3_msaa console var (dx10_msaa = ps_r3_msaa && !hdr10,
	// samples = 1<<ps_r3_msaa, plus the ps_r3_msaa_atest ATOC/native alpha-test modes), and R5 pins every one of those
	// derivations OFF/1/NONE: the render-target layer and vkDraw pipeline creation have no multisample attachment and no
	// per-sample-count pipeline variants.
	o.dx10_msaa = FALSE;
	o.dx10_msaa_samples = 1;
	o.dx10_msaa_opt = FALSE;
	o.dx10_msaa_alphatest = R5_MSAA_ATEST_NONE;

	//	R4 derives this from the shared console var (o.dx11_hdr10 = !!ps_r4_hdr10_on). R5 derives it from the swapchain: it is set
	//	only when VK_HW::CreateSwapchain negotiated A2B10G10R10_UNORM_PACK32 + HDR10_ST2084_EXT (HWVK.hdr10_active()), never from
	//	the raw cvar, so a request the display cannot honour leaves every target, pass and output path as it is with the cvar off.
	//	The swapchain exists before this runs (boot: CreateDevice precedes both calls); a vid_restart / resize / surface loss
	//	rebuilds it and re-derives the field in CRender::reset_end, before the new CRenderTarget is made.
	r5_refresh_hdr10_option();

	r5_report_unsupported_msaa();
}

static void r5_probe_minmax_sm(R5_ShaderOptions& o)
{
	// min/max shadow map: derived from the cvar as R4 does. The render targets and the sun passes resolve the same cvar through
	// r5_minmax_sm_mode() (r5_rendertarget.cpp), which this assignment must stay in lockstep with (same cvar, same vendor split).
	// This field's effect here is the USE_MINMAX_SM shader define: with it derived, deployed corpus shaders compile the same
	// minmax arms they compile on R4.
	// A corpus shader taking a USE_MINMAX_SM arm outside the composite pass finds s_smap_minmax unbound there and reads the
	// transparent-black stand-in, the same reflection-gated degrade every other optional slot takes.
	o.dx10_minmax_sm = ps_r3_minmax_sm;
	if (o.dx10_minmax_sm == CRender::MMSM_AUTODETECT)
	{
		o.dx10_minmax_sm = CRender::MMSM_OFF;
		const u32 vendor = HWVK.physical_device_props.vendorID;
		if (0x1002 == vendor) // AMD
		{
			if (ps_r_sun_quality >= 3)
				o.dx10_minmax_sm = CRender::MMSM_AUTO;
			else if (ps_r_sun_shafts >= 2)
				o.dx10_minmax_sm = CRender::MMSM_AUTODETECT;
		}
		else if (0x10DE == vendor) // NVIDIA
		{
			if (ps_r_sun_shafts >= 2)
				o.dx10_minmax_sm = CRender::MMSM_AUTODETECT;
		}
		//	R4 also sets o.dx10_minmax_sm_screenarea_threshold here; R5's frame gate (r5_use_minmax_sm_this_frame,
		//	r5_rendertarget_sun.cpp) resolves the same per-vendor threshold locally.
	}
}

static void r5_probe_ssfx(R5_ShaderOptions& o)
{
	// SSFX feature probes: file existence, as R4 probes. These gate engine-side passes; none is emitted as a preprocessor define.
	string_path fn;
	o.ssfx_core = FS.exist(fn, "$game_shaders$", "r3\\screenspace_common", ".h") ? 1 : 0;
	//	Every other probe is only meaningful on top of the SSFX core, as in R4: a stray pack file without the core leaves all of them 0.
	if (o.ssfx_core)
	{
		o.ssfx_rain = FS.exist(fn, "$game_shaders$", "r3\\effects_rain_splash", ".ps") ? 1 : 0;
		o.ssfx_blood = FS.exist(fn, "$game_shaders$", "r3\\effects_wallmark_blood", ".ps") ? 1 : 0;
		o.ssfx_branches = FS.exist(fn, "$game_shaders$", "r3\\deffer_tree_branch_aref_bump-hq", ".ps") ? 1 : 0;
		o.ssfx_hud_raindrops = FS.exist(fn, "$game_shaders$", "r3\\deffer_base_hud_bump", ".ps") ? 1 : 0;
		o.ssfx_ssr = FS.exist(fn, "$game_shaders$", "r3\\ssfx_ssr", ".ps") ? 1 : 0;
		o.ssfx_terrain = FS.exist(fn, "$game_shaders$", "r3\\deffer_terrain_high_flat_d", ".ps") ? 1 : 0;
		o.ssfx_volumetric = FS.exist(fn, "$game_shaders$", "r3\\ssfx_volumetric_blur", ".ps") ? 1 : 0;
		o.ssfx_water = FS.exist(fn, "$game_shaders$", "r3\\ssfx_water", ".ps") ? 1 : 0;
		//	The Winter pack's ice water (same probe as r4.cpp). Absent from stock SSS and from every pack in the deployed GAMMA set; 0
		//	changes nothing.
		o.ssfx_ice = FS.exist(fn, "$game_shaders$", "r3\\ssfx_ice", ".ps") ? 1 : 0;
		o.ssfx_ao = FS.exist(fn, "$game_shaders$", "r3\\ssfx_ao", ".ps") ? 1 : 0;
		o.ssfx_il = FS.exist(fn, "$game_shaders$", "r3\\ssfx_il", ".ps") ? 1 : 0;
		o.ssfx_sss = FS.exist(fn, "$game_shaders$", "r3\\ssfx_sss", ".ps") ? 1 : 0;
		o.ssfx_bloom = FS.exist(fn, "$game_shaders$", "r3\\ssfx_bloom", ".ps") ? 1 : 0;
		o.ssfx_taa = FS.exist(fn, "$game_shaders$", "r3\\ssfx_taa", ".ps") ? 1 : 0;
		o.ssfx_fog = FS.exist(fn, "$game_shaders$", "r3\\ssfx_fog_scattering", ".ps") ? 1 : 0;
		o.ssfx_motionblur = FS.exist(fn, "$game_shaders$", "r3\\ssfx_motion_blur", ".ps") ? 1 : 0;
		o.ssfx_motionvectors = FS.exist(fn, "$game_shaders$", "r3\\screenspace_mvectors", ".h") ? 1 : 0;
		o.ssfx_glass = FS.exist(fn, "$game_shaders$", "r3\\ssfx_glass", ".ps") ? 1 : 0;
	}
}

//	One-time dump of what the probes resolved.
static void r5_log_shader_options(const R5_ShaderOptions& o, u32 vendor)
{
	RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
	    "VK: shader options: smap %u, msaa %u, ssao %u (hbao %u hdao %u), minmax_sm %u, tess %u, vendor %04X, "
	    "dx11_hdr10 = %u",
	    o.smapsize, o.dx10_msaa ? o.dx10_msaa_samples : 0, ps_r_ssao,
	    o.ssao_hbao, o.ssao_hdao, o.dx10_minmax_sm, o.dx11_enable_tessellation, vendor, o.dx11_hdr10);
	//	`branches` and `blood` are part of this census because `branches` is not cosmetic: it is the capability gate in the shared
	//	Blender_tree (`oBlend.value && RImplementation.o.ssfx_branches`) that swaps a tree's shader to the `tree_branch` variant.
	//	That variant's pixel shader writes the flora G-buffer sentinel as a hardcoded constant, where the plain variant writes
	//	`ms = xmaterial`, a renderer-supplied value that can miss hmodel.h's flora window and land a tree in the character or HUD
	//	branch. R4 prints its own ("SSS BRANCHES SHADER INSTALLED %i" in CRender::create, r4.cpp); a silent 1-vs-0 disagreement
	//	between R4 and R5 would change tree shading without changing any shader file.
	RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
	    "VK: SSFX core %u rain %u ssr %u water %u ice %u ao %u il %u sss %u bloom %u taa %u fog %u glass %u mvec %u "
	    "branches %u blood %u",
	    o.ssfx_core, o.ssfx_rain, o.ssfx_ssr, o.ssfx_water, o.ssfx_ice, o.ssfx_ao, o.ssfx_il,
	    o.ssfx_sss, o.ssfx_bloom, o.ssfx_taa, o.ssfx_fog, o.ssfx_glass, o.ssfx_motionvectors,
	    o.ssfx_branches, o.ssfx_blood);
	//	VendorPolicy capture gate, R5's half. The line above dumps the resolved values; this one says why the vendor-driven ones
	//	resolved that way, so a capture on an Intel part is distinguishable from an AMD part whose console settings sat below the
	//	threshold. Effective decisions only, no raw VkPhysicalDeviceFeatures dump; the device identity rides on the "VK context:"
	//	record (vkLog.cpp).
	//	Named "vendor", not "caps": "caps" is the device/swapchain lane ("VK caps:" in VK_HW::CreateSwapchain), reporting vram, hdr,
	//	vsync, tearing and swapchain format. This record is strictly the vendor-id-driven shader-option policy.
	//	The first four fields are the vendor-driven shader options. The depth field after them is renderer-specific: R4 picks a
	//	shadow-map format per vendor (D32F on AMD), R5 picks one device-verified depth-stencil format for the whole renderer (see
	//	HWVK.depth_stencil_format).
	{
		//	Resolved value first, unconditionally: r3_minmax_sm set to anything other than AUTODETECT is copied straight into
		//	o.dx10_minmax_sm above and the vendor block never runs, so deriving the name inside a vendor branch would report "off" for a
		//	forced ON. Same ladder, wording and order as R4's.
		LPCSTR minmax_name = (CRender::MMSM_AUTO == o.dx10_minmax_sm)         ? "auto"
		                     : (CRender::MMSM_AUTODETECT == o.dx10_minmax_sm) ? "autodetect"
		                     : (CRender::MMSM_ON == o.dx10_minmax_sm)         ? "on"
		                                                                      : "off";
		LPCSTR minmax_why;
		if (CRender::MMSM_AUTODETECT != ps_r3_minmax_sm)
			minmax_why = "forced by r3_minmax_sm, no vendor arm consulted";
		else if (!o.vendor_amd && !o.vendor_nvidia)
			minmax_why = "no vendor arm - neither AMD nor NVIDIA";
		else if (CRender::MMSM_AUTO == o.dx10_minmax_sm)
			minmax_why = "amd, r2_sun_quality>=3";
		else if (CRender::MMSM_AUTODETECT == o.dx10_minmax_sm)
			minmax_why = "r2_sunshafts_quality>=2, screen-area gated per frame";
		else
			minmax_why = "vendor arm present but console settings below threshold";

		RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
		    "VK vendor: vendor=%04X class=%s | minmax_sm=%s (%s) | hbao_vectorized=%d (%s)"
		    " | vendor_define=%s | vk_depth_stencil=%s (%s)",
		    vendor,
		    o.vendor_amd ? "amd" : o.vendor_nvidia ? "nvidia" : (0x8086 == vendor) ? "intel" : "other",
		    minmax_name, minmax_why,
		    o.hbao_vectorized ? 1 : 0,
		    o.ssao_hbao ? "hbao on" : "hbao not requested",
		    o.vendor_amd ? "INT_RENDER_AMD" : o.vendor_nvidia ? "INT_RENDER_NVIDIA" : "none",
		    (VK_FORMAT_D32_SFLOAT_S8_UINT == HWVK.depth_stencil_format) ? "D32_SFLOAT_S8_UINT"
		                                                               : "D24_UNORM_S8_UINT",
		    (VK_FORMAT_D32_SFLOAT_S8_UINT == HWVK.depth_stencil_format)
		        ? "one format for every vendor - d24s8 is not an attachment on amd/intel"
		        : "d32_sfloat_s8_uint refused by this device");
	}
}

void r5_setup_shader_options()
{
	R5_ShaderOptions& o = r5_o;
	o = R5_ShaderOptions();
	r5_probe_launch_options(o);
	r5_pin_sun_and_advanced_pp(o);

	// R4's o.volumetricfog gate: same flag test, and R3FLAG_VOLUMETRIC_SMOKE defaults ON. Consumed by r5_fluid_load(), not by the
	// define engine below.
	o.volumetricfog = ps_r2_ls_flags.test(R3FLAG_VOLUMETRIC_SMOKE);

	const u32 vendor = r5_probe_device_caps(o);
	r5_probe_ssao(o);
	r5_probe_msaa_and_hdr10(o);
	r5_probe_minmax_sm(o);

	//	R4's o.dx11_enable_tessellation pattern (feature level >= 11_0 && ps_r2_ls_flags_ext.test(R2FLAGEXT_ENABLE_TESSELLATION)).
	//	VK has no feature-level ladder, so the capability check is HWVK.has_tessellation, probed via vkGetPhysicalDeviceFeatures at
	//	device create and enabled in VkPhysicalDeviceFeatures2 only when the device reports tessellationShader.
	//	R2FLAGEXT_ENABLE_TESSELLATION defaults ON, as in R4, so this is live out of the box on capable hardware, and is what keeps
	//	uber_deffer's USE_VK tessellation arm reachable.
	o.dx11_enable_tessellation = HWVK.has_tessellation
	    && ps_r2_ls_flags_ext.test(R2FLAGEXT_ENABLE_TESSELLATION);

	r5_probe_ssfx(o);
	r5_log_shader_options(o, vendor);
}

thread_local u32 g_r5_smap_size_override = 0;

void r5_build_shader_defines(xr_vector<std::pair<shared_str, shared_str>>& defines)
{
	const R5_ShaderOptions& o = r5_o;

	R5_ShaderDefineSettings s;
	s.smap_size = g_r5_smap_size_override ? g_r5_smap_size_override : o.smapsize;
	s.fp16_filter = !!o.fp16_filter;
	s.fp16_blend = !!o.fp16_blend;
	s.hw_smap = !!o.HW_smap;
	s.hw_smap_pcf = !!o.HW_smap_PCF;
	s.hw_smap_fetch4 = !!o.HW_smap_FETCH4;
	s.sjitter = !!o.sjitter;
	s.use_branching = !!o.use_branching;
	s.use_vtf = !!o.use_vtf;
	s.tshadows = !!o.Tshadows;
	s.mblur = !!ps_r2_anomaly_flags.test(R2_AN_FLAG_MBLUR);
	s.sunstatic = !!o.sunstatic;
	s.forceskinw = !!o.forceskinw;
	s.ssao_blur = !!o.ssao_blur_on;
	s.shading_rate = !!HWVK.has_primitive_shading_rate;

	s.ssao_hdao = !!o.ssao_hdao;
	s.ssao_hbao = !!o.ssao_hbao;
	s.ssao_half_data = !!o.ssao_half_data;
	s.hbao_vectorized = !!o.hbao_vectorized;

	s.msaa = !!o.dx10_msaa;
	s.msaa_opt = !!o.dx10_msaa_opt;
	s.msaa_samples = o.dx10_msaa_samples;
	s.msaa_alphatest = o.dx10_msaa_alphatest;

	s.skinning_mode = Engine.External.GetSkinningMode();

	s.advancedpp = !!o.advancedpp;
	s.soft_water = !!ps_r2_ls_flags.test(R2FLAG_SOFT_WATER);
	s.soft_particles = !!ps_r2_ls_flags.test(R2FLAG_SOFT_PARTICLES);
	s.dof = !!ps_r2_ls_flags.test(R2FLAG_DOF);
	s.steep_parallax = !!ps_r2_ls_flags.test(R2FLAG_STEEP_PARALLAX);
	s.sunshafts_mode = ps_sunshafts_mode;
	s.sun_shafts = ps_r_sun_shafts;
	s.ssao = ps_r_ssao;
	s.ssao_mode = ps_r_ssao_mode;
	s.sun_quality = ps_r_sun_quality;

	s.reflections = !!ps_r2_anomaly_flags.test(R2_AN_FLAG_WATER_REFLECTIONS);
	s.smaa_quality = ps_smaa_quality;
	s.vendor_amd = !!o.vendor_amd;
	s.vendor_nvidia = !!o.vendor_nvidia;
	s.sm_4_1 = !!o.dx10_sm4_1;
	s.sm_5 = !!o.sm_5;
	s.minmax_sm = o.dx10_minmax_sm != 0;

	s.ssfx_rain_quality = ps_ssfx_rain_1.w;
	s.ssfx_int_grass = ps_ssfx_grass_interactive.y;
	s.ssfx_ssr_quality = ps_ssfx_ssr_quality;
	s.ssfx_water_quality = ps_ssfx_water_quality.x;
	s.ssfx_water_parallax = ps_ssfx_water_quality.y;
	s.ssfx_il_quality = ps_ssfx_il_quality;
	s.ssfx_ao_quality = ps_ssfx_ao_quality;
	s.ssfx_pom_refine = ps_ssfx_pom_refine;
	s.ssfx_terrain_pom_refine = ps_ssfx_terrain_pom_refine;
	s.ssfx_sss_dir_quality = ps_ssfx_sss_quality.x;
	s.ssfx_sss_omni_quality = ps_ssfx_sss_quality.y;

	s.shader_bus = ShaderBus::version();

	r5_emit_shader_defines(s, [&](LPCSTR name, LPCSTR value)
	{
		defines.push_back(std::make_pair(shared_str(name), shared_str(value)));
	});
}
