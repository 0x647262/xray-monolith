// r5_smap_internal.h : what the shadow-map translation units (r5_smap*.cpp) share: the grouped static
// caster replay, the rain walk job and the static caster helpers. Private to xrRenderPC_R5. Include after stdafx.h.

#pragma once

#include "r5.h"
#include "../xrRender/R_sun_fit.h"
#include "r5_engine_interface.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "../xrRender/FVisual.h"      // Fvisual::m_fast/rm_geom
#include "../xrRender/FProgressive.h" // FProgressive::vk_resolve_draw (R5MdiReplay)
#include "../xrRender/DetailManager.h"
#include "r5_rendertarget.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../../xrEngine/environment.h"
#include "../../xrCDB/ISpatial.h"
#include "../../xrEngine/IRenderable.h"
#include "../xrRenderVK/vkState.h" // vkState::z_enable/z_write/z_func (pass legality)
#include "../xrRenderVK/vkLog.h"
#include "../../xrEngine/xr_object.h"
#include "r5_internal.h"

//	Holds CRender::phase at PHASE_SMAP while one shadow map is recorded; the pass sets the light's matrices itself.
//	Leaving puts the previous phase and the scene's matrices back. The matrices are not optional: several passes drawn
//	after a shadow map (the light quads, the rt_Color sky dome, water, the forward set) set only their world matrix
//	and inherit the bound view/projection; left on a light's projection they clip to nothing. The failure is silent:
//	zero fragments is API-legal, and matrices ride the constant ring so no draw-state census sees it.
struct R5SmapPhaseScope
{
    CRender& render;
    const u32 saved;

    explicit R5SmapPhaseScope(CRender& R) : render(R), saved(R.phase)
    {
        render.phase = CRender::PHASE_SMAP;
    }
    ~R5SmapPhaseScope()
    {
        RCache.set_xform_world(Fidentity);
        RCache.set_xform_view(Device.mView);
        RCache.set_xform_project(Device.mProject);
        render.phase = saved;
    }
    R5SmapPhaseScope(const R5SmapPhaseScope&) = delete;
    R5SmapPhaseScope& operator=(const R5SmapPhaseScope&) = delete;
};

//	Grouped (shadow static) replay. The sun-cascade static replay and the rain and local-light static caster
//	replay group an MT_NORMAL/MT_PROGRESSIVE draw whose pass is depth-only and order-independent:
//	R5MdiReplay::queue sets the group's element and geometry once (at group start only), resolves the draw's
//	index/vertex ranges without drawing (vk_resolve_draw) and appends them; flush() submits the whole run with one PrepareDrawVK
//	(CBackend::RenderGroupVK). Nothing may touch RCache between the group start and its flush except the
//	caller's counters and r5_vk_demand_touch_pass; any draw the replay declines flushes first, so the per-draw
//	path starts from a clean state. Everything per logical draw (counters, demand stamp, forward_seen) stays in
//	the caller.

//	Per-frame pass legality memo: last-pass hit first, then a flat vector scanned linearly (tens of distinct
//	passes per frame), cleared each frame with its capacity kept so nothing allocates after warm-up.
struct R5MdiFrame
{
    struct Ent
    {
        SPass* p;
        bool ok;
    };
    u32 stamp = 0; // Device.dwFrame + 1 of the last frame decided
    SPass* last_p = nullptr;
    bool last_ok = false;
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
inline bool r5_mdi_pass_ok(SPass* p)
{
    if (!p)
        return false;
    R5MdiFrame& F = r5_mdi_frame_state;
    if (p == F.last_p)
        return F.last_ok;
    bool ok = false, memoized = false;
    for (const R5MdiFrame::Ent& e : F.memo)
    {
        if (e.p == p)
        {
            ok = e.ok;
            memoized = true;
            break;
        }
    }
    if (!memoized)
    {
        R_constant_table* t = p->constants._get();
        if (!(p->hs && p->hs->sh) && !(t && r5_mdi_table_has_lod(t)))
        {
            const SState* ss = p->state._get();
            const vkState* s = ss ? ss->state : nullptr;
            ok = s && s->z_enable && s->z_write && (D3DCMP_LESS == s->z_func || D3DCMP_LESSEQUAL == s->z_func);
        }
        F.memo.push_back({p, ok});
    }
    F.last_p = p;
    F.last_ok = ok;
    return ok;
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
    ~R5MdiReplay()
    {
        flush();
    }

    bool groupable(dxRender_Visual* V, ShaderElement* E, u32 iPass) const
    {
        const u32 t = V->Type;
        if (MT_NORMAL != t && MT_PROGRESSIVE != t)
            return false;
        if (!r5_mdi_rm_geom(V)._get() || !scope_ok)
            return false;
        return r5_mdi_pass_ok(E->passes[iPass]._get());
    }

    //	true: the draw was handled (queued, or a degenerate mesh with nothing to draw). false: the caller runs the
    //	per-draw body; the open group has been flushed, so RCache is the caller's to change.
    bool queue(dxRender_Visual* V, ShaderElement* E, u32 iPass, float LOD)
    {
        if (!groupable(V, E, iPass))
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
        RCache.stat.shadow.s_static.verts += sum_verts;
        RCache.stat.shadow.s_static.dips += n;
        args.clear();
    }
    void finish()
    {
        flush();
    }
};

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
        if (p == elem_p)
            return;
        RCache.set_Element(E, iPass);
        elem_p = p;
    }

    //	The grouped replay took this draw; its own set_Element now owns RCache.
    void queued()
    {
        elem_p = nullptr;
    }

    //	Accumulate one draw's stamp into the open run of `pass`; a different pass closes the run first.
    void demand(SPass* pass, float ssa, u32 flags)
    {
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
            D.V->Render(RCache, D.LOD, RImplementation.phase);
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

extern R5RainWalk r5_rain_walk_state;      // r5_smap_rain.cpp
void r5_rain_walk_begin(const CRender& R); // defined with render_rain_smap

//	Defined in r5_smap_static.cpp.
bool r5_gather_casters(const CRender& R, CSector_R5* seed, const CFrustum& F, const Fvector& vBase,
                       const Fmatrix& mFullXFORM, xr_vector<dxRender_Visual*>& out,
                       SectorTraverseStats* stats, CSector_R5* reach_target, bool* out_reached,
                       R5_SectorFrustums& frustums, R5_WalkScratch& scratch, bool portal_clipped);
bool r5_light_has_decor(CLight_R5* L);
