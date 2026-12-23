// r5_phase.h : the frame phases, the per-frame census counters and the scoped phase bracket (R5_PHASE).
// Part of r5.h, which includes it after what it needs: include r5.h, not this file.

#pragma once

// ---------------------------------------------------------------------------
// Frame phases. Each slot names one GPU timeline entry (gpu_timeline window, `VK gpu` line) and one Tracy zone.
enum eR5Phase
{
	R5P_hom,        // HOM.MT_RENDER - occluder rasterisation
	R5P_sky_layer,  // phase_sky_begin + RenderSky/RenderClouds (the fog layer)
	R5P_sky_mv,     // the velocity-only RenderSky(true) draw into rt_MotionVectors
	R5P_scene_begin,// CRenderTarget::phase_scene_begin: the RT clears/binds, outside render_scene_static;
	                // the "scene begin" scope starts here, not at R5P_flat
	R5P_flat,       // render_scene_static: walk, admission, state sort and the sorted draw loop
	R5P_fluid,      // r5_fluid_update over visible volumetricfog volumes,
	                //   between render_scene_static and render_scene_dynamic
	R5P_dynamic,    // render_scene_dynamic
	R5P_part_gb,    // render_scene_particles_gbuffer
	R5P_hud,        // g_hud->Render_Last (the viewmodel into the G-buffer)
	R5P_lods,       // render_scene_lods
	R5P_details,    // CDetailManager::Render (grass)
	R5P_prehud_snap,// gbuffer_prehud_snapshot: the pre-HUD position/depth copies
	R5P_wmarks,     // phase_wallmarks + the engine wallmark draw
	R5P_ssfx_data,  // SSS24 special-position draw + terrain height map update
	R5P_smap,       // render_scene_smap (bracketed by its own VK_GpuPhaseScope, not an R5_PHASE scope)
	R5P_rain,       // render_rain_smap + phase_rain
	R5P_ssfx_sss,   // phase_ssfx_sss
	R5P_water,      // render_scene_water
	R5P_distort,    // render_scene_distort
	R5P_accum,      // phase_accumulate
	R5P_smap_spot,  //   per-pack spot shadow depth pass, nested in R5P_accum: CRender::render_spot_smap per tile
	R5P_smap_point, //   point shadow depth walk, nested in phase_accumulate's point branch:
	                //   CRender::render_point_smap. One timer covers all six faces, as R5P_smap_spot
	                //   covers one light's walk regardless of caster count.
	R5P_vol_spot,   //   per-light volumetric cone march, nested in R5P_accum (CRenderTarget::phase_accumulate,
	                //   spot branch); also covers the standalone CRenderTarget::phase_volumetric_spot combine draw
	R5P_emissive,   // render_scene_emissive
	R5P_ssao,       // phase_ssao
	R5P_ssfx_ao,    //   SSFX AO build and history save, nested in R5P_ssao
	R5P_ssfx_ao_blur, // its four blur passes
	R5P_ssfx_il,    //   SSFX indirect light, build and blur, nested in R5P_ssao
	R5P_composite,  // phase_composite
	R5P_ssfx_ssr,   // phase_ssfx_ssr
	R5P_ssfx_water, // phase_ssfx_water_blur + phase_ssfx_water_waves
	R5P_ssfx_rain,  // phase_ssfx_rain, R4's slot: right before the frame's Environment().RenderLast() call
	R5P_forward,    // phase_forward_begin + RenderLast + forward + particles
	R5P_volsun,     // phase_volumetric_sun
	R5P_shafts,     // phase_sunshafts
	R5P_lum,        // phase_luminance, all three stages (nested in phase_bloom)
	R5P_bloom,      // phase_bloom MINUS phase_luminance
	R5P_ssfx_fog,   // phase_ssfx_fog_scattering
	R5P_ssfx_mblur, // phase_ssfx_motion_blur, R4's slot: right after fog scattering, before the
	                // blur-pyramid rebuild (R5P_ppchain)
	R5P_3dss_reticle, // phase_3DSSReticle (3D shader scopes), R4's slots: vanilla path, between motion
	                // blur and the pp chain; o.ssfx_core path, after TAA together with the
	                // upscaled-position pass (phase_ssfx_upscale_pos). Gated on scope_3D_fake_enabled as in R4.
	R5P_ppchain,    // phase_pp_chain (blur/pp_bloom/dof/lut/gasmask/nightvision/heatvision/fakescope),
	                // R4's slot: before phase_smaa on the vanilla path, after TAA and the 3DSS stages
	                // on the o.ssfx_core path
	R5P_smaa,       // phase_smaa (vanilla path only)
	R5P_ssfx_taa,   // phase_ssfx_taa, R4's slot: first stage of the o.ssfx_core path, before the pp chain
	R5P_upscale,    // phase_ssfx_upscale / phase_ssfx_upscale_blit: the same slot while an upscaler
	                // is active, in place of TAA
	R5P_prevpos,    // ssfx_prevpos_update: rt_Position -> rt_ssfx_prevPos copy
	R5P_combine2,   // phase_combine_final
	R5P_flares,     // RenderFlares
	R5P_pp,         // phase_pp
	R5P_ui3d,       // the HUD item / cam-attached 3D UI tail
	R5P_ppui,       // OnRenderPPUI_main (menu, PP UI)
	R5P_COUNT
};

// Per-bucket-allocation census for the spot/point shadow-map size-bucket cache.
// Incremented once per actual GPU allocation (a bucket's first use this level),
// not per pointer-repoint bucket switch; read and reset once a second by the
// phase census block as '* VK smap: N resizes'.
extern u32 g_r5_smap_resizes;

// HUD-light basis-move census (CLight_R5::hud_to_world_apply), drained once a
// second by the phase census block on its '* VK smap:' line. `applies` counts
// every accepted apply bracket (one per HUD light per frame) and is the
// denominator for `resets`, the subset where the >EPS basis-move gate dropped
// that light's frozen static-caster window. Defined in r5_smap_static.cpp; incremented
// only when RenderDebug::Enabled().
extern u32 g_r5_hud_basis_applies;
extern u32 g_r5_hud_basis_resets;

// Per-cause m_static_caster_frames reset counters, one per reset SITE
// (set_position/set_rotation/set_cone/set_range real moves, set_active's SPOT
// activation edge, set_shadow's POINT re-enable edge). They count events, not
// slots: the move/point_shadow resets zero all 6 slots, spot_activate zeroes slot
// 0 only (R4's set_active(true)->spatial_move() never touches a SPOT's omnipart
// children, which do not exist). Printed and reset once a second by the phase
// census; incremented only when RenderDebug::Enabled().
extern u32 g_r5_br_reset_position;
extern u32 g_r5_br_reset_rotation;
extern u32 g_r5_br_reset_cone;
extern u32 g_r5_br_reset_range;
extern u32 g_r5_br_reset_spot_activate;
extern u32 g_r5_br_reset_point_shadow;

//	Drops a capture-tool marker for phase `id` into the frame command buffer
//	(r5.cpp). Callers gate it on RenderDebug::MarkersEnabled().
void r5_phase_marker(u32 id);

//	The phase's short display name for the GPU timer's per-scope timeline.
//	Static storage; `id` < R5P_COUNT.
LPCWSTR r5_phase_wname(u32 id);

//	The same display name, narrow, and a category colour (0xRRGGBB: shadows / scene / lighting / water / postfx / ui) for the
//	Tracy "Vulkan Graphics" GPU timeline (vkGpuProfiler). Static storage; `id` < R5P_COUNT.
LPCSTR r5_phase_name(u32 id);
u32 r5_phase_color(u32 id);

//	Brackets phase `id` on the profiler's GPU timeline, independently of
//	RenderDebug::Enabled() / r__gpu_timeline, and opens a CPU zone of the same name on the
//	calling thread whether or not a frame is recording. The command buffer is
//	latched in the constructor so Enter and Leave land on the same one even if
//	the frame is torn down in between. Compiles away without XR_PROFILER_ENABLED.
#if XR_PROFILER_ENABLED
const xrProfiler::SrcLoc* r5_phase_srcloc(u32 id);

struct R5ProfPhase
{
	// First member: opened before and closed after the GPU bracket.
	xrProfiler::ScopedSrcZone cpu_zone;
	VkCommandBuffer cmd;
	ICF explicit R5ProfPhase(u32 i) : cpu_zone(r5_phase_srcloc(i)), cmd(VK_NULL_HANDLE)
	{
		if (FrameLoopVK.m_frame_valid)
		{
			cmd = FrameLoopVK.current().cmd;
			vkGpuProfiler::EnterPhase(cmd, i, r5_phase_name(i), r5_phase_color(i));
		}
	}
	ICF ~R5ProfPhase()
	{
		if (VK_NULL_HANDLE != cmd)
			vkGpuProfiler::LeavePhase(cmd);
	}
	R5ProfPhase(const R5ProfPhase&) = delete;
	R5ProfPhase& operator=(const R5ProfPhase&) = delete;
};
#else
struct R5ProfPhase
{
	ICF explicit R5ProfPhase(u32) {}
};
#endif

//	Brackets one phase for the Tracy zone (R5ProfPhase), the capture-tool marker and the GPU timer
//	(vkGpuPhaseTimer.h). The GPU timer runs under -vkdebug and while the gpu_timeline window records
//	(r__gpu_timeline), either of which can toggle at any frame, so the decision is latched in the
//	constructor and the destructor acts on the latched value only: Enter and Leave cannot diverge.
struct R5PhaseScope
{
	bool gpu_timed;
	R5ProfPhase prof;
	ICF R5PhaseScope(u32 i)
	    : gpu_timed(RenderDebug::Enabled() || 0 != ps_r__gpu_timeline), prof(i)
	{
		if (RenderDebug::MarkersEnabled())
			r5_phase_marker(i);
		if (gpu_timed)
			GpuPhaseTimerVK.Enter(i, r5_phase_wname(i));
	}
	ICF ~R5PhaseScope()
	{
		if (gpu_timed)
			GpuPhaseTimerVK.Leave();
	}
};

#define R5_PHASE(slot) R5PhaseScope _r5_phase_scope(slot)
