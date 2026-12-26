// r5_smap_internal.h : what the shadow-map translation units (r5_smap*.cpp) share: the grouped static
// caster replay, the rain walk job and the static caster helpers. Private to xrRenderPC_R5. Include after stdafx.h.

#pragma once

#include "r5.h"
#include "../xrRender/R_sun_fit.h"
#include "r5_engine_interface.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "../xrRender/FVisual.h" // Fvisual::m_fast/rm_geom
#include "../xrRender/FProgressive.h" // FProgressive::vk_resolve_draw (R5MdiReplay)
#include "../xrRender/DetailManager.h"
#include "../xrRender/DetailModel.h"
#include "r5_rendertarget.h"
#include "r5_ui3d_atlas.h"
#include "r5_fluid.h"
#include "r5_bus_passes.h"
#include "r5_hdr10.h"
#include "r5_bus_mask.h"
#include "r5_bus_readback.h"
#include "r5_ssfx_special_pos.h"
#include "r5_ssfx_terrain.h"
#include "r5_ssfx_water_data.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../../xrEngine/environment.h"
#include "r5_create_shader.h"
#include "../xrRender/FHierrarhyVisual.h"
#include "../xrRender/SkeletonCustom.h"
#include "../xrRender/flod.h"
#include "../xrRender/ParticleGroup.h"
#include "../xrRender/ParticleEffect.h"
#include "../xrRender/CHudInitializer.h"
#include "r5_custom_fov.h"
#include "../../xrEngine/xr_ioconsole.h"
#include "../../xrEngine/xr_ioc_cmd.h"
#include "../../xrEngine/CustomHUD.h"
#include "../../xrParticles/ParticlesAsyncManager.h"
#include "../../xrCDB/ISpatial.h"
#include "../../xrEngine/IRenderable.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRenderVK/vkState.h" // vkState::z_enable/z_write/z_func (pass legality)
#include "../xrRenderVK/vkLog.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../xrRenderVK/vkSH_Texture.h"
#include "../xrRender/LightTrack.h"
#include "../../xrEngine/xr_object.h"
#include "r5_internal.h"

//	Grouped (shadow static) replay. The sun-cascade static replay and the rain and local-light static caster
//	replay group an MT_NORMAL/MT_PROGRESSIVE draw whose pass is depth-only and order-independent:
//	R5MdiReplay::queue sets the group's element and geometry once (at group start only), resolves the draw's
//	index/vertex ranges without drawing (vk_resolve_draw) and appends them; flush() submits the whole run with one PrepareDrawVK
//	(CBackend::RenderGroupVK). Nothing may touch RCache between the group start and its flush except the
//	caller's counters and r5_vk_demand_touch_pass; any draw the replay declines flushes first, so the per-draw
//	path starts from a clean state. Everything per logical draw (counters, demand stamp, forward_seen) stays in
//	the caller.
enum R5MdiWhy : u8
{
	R5MDI_OK = 0,
	R5MDI_TREE,
	R5MDI_TYPE,
	R5MDI_TESS,
	R5MDI_LOD,
	R5MDI_STATE,
	R5MDI_NOGEOM,
	R5MDI_WHY_COUNT
};

//	Per-frame pass legality memo: last-pass hit first, then a flat vector scanned linearly (tens of distinct
//	passes per frame), cleared each frame with its capacity kept so nothing allocates after warm-up.
struct R5MdiFrame
{
	struct Ent
	{
		SPass* p;
		u8 why;
	};
	u32 stamp = 0; // Device.dwFrame + 1 of the last frame decided
	SPass* last_p = nullptr;
	u8 last_why = R5MDI_OK;
	xr_vector<Ent> memo;
};
inline R5MdiFrame r5_mdi_frame_state;
inline xr_vector<VkDrawArgs> r5_mdi_group_args; // the open group's draws, capacity kept

inline const R5MdiFrame& r5_mdi_frame()
{
	R5MdiFrame& F = r5_mdi_frame_state;
	if (F.stamp != Device.dwFrame + 1)
	{
		F.stamp = Device.dwFrame + 1;
		F.last_p = nullptr;
		F.memo.clear();
	}
	return F;
}

//	Pass-level legality: no tessellation (Render draws it from the full mesh, while vk_resolve_draw always picks the
//	slim one), no cl_LOD binder (set_LOD would write a per-draw constant) and an order-independent depth state
//	(z test + write, LESS or LESSEQUAL), so reordering a group cannot change the depth result. A pass with no state
//	at all is ineligible, never assumed legal. A pass without a hull shader holds the "null" one, whose sh is null.
inline u8 r5_mdi_pass_why(SPass* p)
{
	if (!p)
		return R5MDI_NOGEOM;
	R5MdiFrame& F = r5_mdi_frame_state;
	if (p == F.last_p)
		return F.last_why;
	u8 why = 0xFFu;
	for (const R5MdiFrame::Ent& e : F.memo)
	{
		if (e.p == p)
		{
			why = e.why;
			break;
		}
	}
	if (0xFFu == why)
	{
		why = R5MDI_OK;
		R_constant_table* t = p->constants._get();
		if (p->hs && p->hs->sh)
			why = R5MDI_TESS;
		else if (t && r5_mdi_table_has_lod(t))
			why = R5MDI_LOD;
		else
		{
			const SState* ss = p->state._get();
			const vkState* s = ss ? ss->state : nullptr;
			if (!s || !s->z_enable || !s->z_write || (D3DCMP_LESS != s->z_func && D3DCMP_LESSEQUAL != s->z_func))
				why = R5MDI_STATE;
		}
		F.memo.push_back({p, why});
	}
	F.last_p = p;
	F.last_why = why;
	return why;
}

//	The arguments V->Render(LOD) would hand RCache.Render, without drawing.
inline void r5_mdi_resolve(dxRender_Visual* V, float LOD, VkDrawArgs& a)
{
	if (MT_PROGRESSIVE == V->Type)
		static_cast<FProgressive*>(V)->vk_resolve_draw(LOD, a.baseV, a.countV, a.startI, a.PC);
	else
		static_cast<Fvisual*>(V)->vk_resolve_draw(LOD, a.baseV, a.countV, a.startI, a.PC);
}

//	The mesh a grouped shadow draw binds: the slim position-only one when the level has it (what Render selects in
//	PHASE_SMAP without tessellation, and what vk_resolve_draw's ranges index), else the full one. A pure function
//	of the visual, so the sun cull workers may call it. rm_geom belongs to IRender_Mesh, which Fvisual (and
//	FProgressive, derived from it) inherits next to dxRender_Visual, so it is not reachable from a
//	dxRender_Visual*. Every caller has already checked V->Type is MT_NORMAL or MT_PROGRESSIVE.
inline ref_geom& r5_mdi_rm_geom(dxRender_Visual* V)
{
	Fvisual* F = static_cast<Fvisual*>(V);
	return F->m_fast ? F->m_fast->rm_geom : F->rm_geom;
}

struct R5MdiReplay
{
	bool scope_ok; // the open scope has no colour attachment
	xr_vector<VkDrawArgs>& args;
	SPass* gp;
	const SGeometry* gg;

	R5MdiReplay() : args(r5_mdi_group_args), gp(nullptr), gg(nullptr)
	{
		r5_mdi_frame();
		scope_ok = 0 == RenderScopeVK.ColorCount();
		args.clear();
	}
	~R5MdiReplay() { flush(); }

	u8 classify(dxRender_Visual* V, ShaderElement* E, u32 iPass) const
	{
		const u32 t = V->Type;
		if (MT_TREE_ST == t || MT_TREE_PM == t)
			return R5MDI_TREE;
		if (MT_NORMAL != t && MT_PROGRESSIVE != t)
			return R5MDI_TYPE;
		if (!r5_mdi_rm_geom(V)._get())
			return R5MDI_NOGEOM;
		if (!scope_ok)
			return R5MDI_STATE;
		return r5_mdi_pass_why(E->passes[iPass]._get());
	}

	//	true: the draw was handled (queued, or a degenerate mesh with nothing to draw). false: the caller runs the
	//	per-draw body; the open group has been flushed, so RCache is the caller's to change.
	bool queue(dxRender_Visual* V, ShaderElement* E, u32 iPass, float LOD)
	{
		const u8 why = classify(V, E, iPass);
		if (R5MDI_OK != why)
		{
			flush();
			return false;
		}
		SPass* p = E->passes[iPass]._get();
		const SGeometry* g = r5_mdi_rm_geom(V)._get();
		if (p != gp || g != gg)
		{
			flush();
			RCache.set_Element(E, iPass);
			RCache.set_Geometry(r5_mdi_rm_geom(V));
			gp = p;
			gg = g;
		}
		VkDrawArgs a;
		r5_mdi_resolve(V, LOD, a);
		if (a.PC)
			args.push_back(a);
		return true;
	}

	//	Submit the open group.
	void flush()
	{
		gp = nullptr;
		gg = nullptr;
		const u32 n = u32(args.size());
		if (!n)
			return;
		u32 sum_verts = 0;
		for (const VkDrawArgs& a : args)
			sum_verts += a.countV;
		RCache.RenderGroupVK(args.data(), n);
		RCache.stat.r.s_static.verts += sum_verts;
		RCache.stat.r.s_static.dips += n;
		args.clear();
	}
	void finish() { flush(); }
};

#if XR_PROFILER_ENABLED
//	Per-frame diagnostics for R5SmapRun, drained once a frame by the telemetry plot (r5_device_render.cpp).
//	`direct_draws` and `demand_draws` count the draws the per-draw path would issue; `set_element` and
//	`demand_touches` count what the run hoists actually issued. Render thread only.
inline u64 r5_diag_direct_draws = 0;
inline u64 r5_diag_set_element = 0;
inline u64 r5_diag_demand_draws = 0;
inline u64 r5_diag_demand_touches = 0;
#endif

//	Per-pass-run hoists for the serial caster replay loops (sun cascade, rain, frozen and fresh local-light
//	lists), the same two the flat static loop (render_scene_static) does. Both are pure functions of the SPass:
//	 - set_Element reads nothing but the resolved pass (CBackend::set_Element) and every setter it calls returns
//	   early on equal input, so repeating it for the next direct draw of the same pass changes nothing. The
//	   element is skipped only while RCache is known to still hold it: a draw the grouped replay took (queued())
//	   moves RCache to the group's pass, so that forgets it, and so does constructing a fresh run.
//	   Fvisual/FProgressive/FTreeVisual::Render only set geometry, rewrite constants of the current table and
//	   draw; none rebinds an element.
//	 - the demand stamp only raises a texture's max projected size and ORs flags (touch_pass_pixels), so the
//	   run's max ssa and OR of flags land the same final per-texture state as stamping every draw;
//	   sqrt(max) == max(sqrt).
//	Per-visual work (set_LOD, transforms, Render, counters) stays in the callers, per draw.
struct R5SmapRun
{
	SPass* elem_p = nullptr; // the pass the last direct draw bound, nullptr = unknown
	SPass* demand_p = nullptr;
	float demand_ssa = 0.f;
	u32 demand_flags = 0;

	//	A direct (non-grouped) draw of E's pass iPass: bind it unless RCache already holds it.
	void bind_direct(ShaderElement* E, u32 iPass)
	{
		SPass* p = E->passes[iPass]._get();
#if XR_PROFILER_ENABLED
		++r5_diag_direct_draws;
#endif
		if (p == elem_p)
			return;
		RCache.set_Element(E, iPass);
		elem_p = p;
#if XR_PROFILER_ENABLED
		++r5_diag_set_element;
#endif
	}

	//	The grouped replay took this draw; its own set_Element now owns RCache.
	void queued() { elem_p = nullptr; }

	//	Accumulate one draw's stamp into the open run of `pass`; a different pass closes the run first.
	void demand(SPass* pass, float ssa, u32 flags)
	{
#if XR_PROFILER_ENABLED
		++r5_diag_demand_draws;
#endif
		if (pass != demand_p)
		{
			flush_demand();
			demand_p = pass;
		}
		demand_ssa = _max(demand_ssa, ssa);
		demand_flags |= flags;
	}

	void flush_demand()
	{
		if (demand_p)
		{
			r5_vk_demand_touch_pass(demand_p, demand_ssa, demand_flags, EVkDemandPath::SmapStatic);
#if XR_PROFILER_ENABLED
			++r5_diag_demand_touches;
#endif
		}
		demand_p = nullptr;
		demand_ssa = 0.f;
		demand_flags = 0;
	}
};

//	Replays a resolved static caster list (r5_static_cache_resort's order) with grouped submission, see
//	R5MdiReplay: the rain shelter map and the local lights' static casters, fresh or frozen. One draw is counted
//	per entry and the demand stamp is taken once per pass run (R5SmapRun), with the ssa the walk computed. The
//	open group is submitted before returning, so RCache is the caller's again.
inline void r5_replay_static_casters(CRender& R, const xr_vector<CachedStaticCasterDraw>& casters, u32& draws)
{
	R5MdiReplay replay;
	R5SmapRun run;
	for (const CachedStaticCasterDraw& D : casters)
	{
		run.demand(D.E->passes[D.iPass]._get(), D.ssa, r5_vk_demand_flags_for(D.V, D.E));
		if (!replay.queue(D.V, D.E, D.iPass, D.LOD))
		{
			run.bind_direct(D.E, D.iPass);
			R.set_LOD(D.LOD);
			D.V->Render(D.LOD);
		}
		else
			run.queued();
		++draws;
	}
	run.flush_demand();
	replay.finish();
}

//	The rain map's static caster walk (gather, cull, replay order), kept off the render thread when it can be:
//	sun_cull_begin spawns it beside the cascade culls, render_rain_smap claims it when the box it was built for is
//	still the frame's, and walks inline otherwise. Like the cascade culls it makes no RCache or Vulkan call and
//	writes only its own job: it reads Visuals[], the walk tables, the sector graph, the discard/LOD thresholds and
//	cvars and the Device camera position, all fixed from the spawn to the claim.
struct R5RainWalk
{
	R5LightWalkJob job; // seed/vBase/xform/F in; casters, items, counts and traverse stats out
	xr_task_group task;
	bool pending = false;
	bool gathered = false; // false: no seed or walk tables, so the flat Visuals[] list was culled

	void join()
	{
		if (pending)
		{
			PROF_EVENT("R5::RainWalkJoin", PROF_CAT(Wait));
			task.wait();
		}
		pending = false;
	}
};

extern R5RainWalk r5_rain_walk_state; // r5_smap_rain.cpp
void r5_rain_walk_begin(const CRender& R); // defined with render_rain_smap

//	Defined in r5_smap_static.cpp.
bool r5_gather_casters(const CRender& R, CSector_R5* seed, const CFrustum& F, const Fvector& vBase,
                              const Fmatrix& mFullXFORM, xr_vector<dxRender_Visual*>& out,
                              SectorTraverseStats* stats, CSector_R5* reach_target, bool* out_reached,
                              R5_SectorFrustums& frustums, R5_WalkScratch& scratch, bool portal_clipped);
bool r5_light_has_decor(CLight_R5* L);
