//	r5_scene_forward.cpp - CRender's draws of the stashed lists: distortion, water, self-illumination and
//	forward-blended geometry, and the HUD passes (3D UI, cam-attached, 3D scopes, jitter-free redraws).

#include "stdafx.h"
#include "r5.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "r5_fluid.h"    // r5_fluid_sorted, r5_fluid_draw
#include "r5_bus_mask.h" // r5_bus_mask_* - the shader bus object masks: tag stamp, draw capture and replay
#include "../../xrEngine/environment.h"
#include "../xrRender/CHudInitializer.h"
#include "r5_custom_fov.h"
#include "../../xrEngine/CustomHUD.h" // g_hud
#include "../xrRenderVK/vkLog.h"
#include "r5_internal.h"

//	One stashed element draw, bound at pass 0. World before element: binders such as m_texgen read the CURRENT
//	transform once, when set_Element applies the constant table, so an element set before its own world projects its
//	projective lookups through the previous draw's world. (The world, view and projection constants themselves are
//	uploaded again whenever the transform changes.) apply_object comes right before apply_lmaterial. The caller holds
//	the entry's field of view and any HUD bracket around the call.
static void r5_draw_stashed(dxRender_Visual* v, ShaderElement* e, const Fmatrix& xform, IRenderable* robj, float ssa,
                            u32 demand_flags, EVkDemandPath path)
{
    RCache.set_xform_world(xform);
    RCache.set_Element(e);
    RImplementation.apply_object(RCache, robj);
    RCache.apply_lmaterial();
    r5_vk_demand_touch_element0(e, ssa, r5_vk_demand_flags_for(v, e) | demand_flags, path);
    v->Render(RCache, calcLOD(ssa, v->vis.sphere.R), RImplementation.phase);
}

void CRender::render_scene_distort()
{
    //	Nothing distortive in view: no draws below, but rt_Distort must still hold the neutral rather than
    //	the last frame that drew something. c_final_ctl.y's scale also goes to zero (m_distort_active), so
    //	the composite is safe either way; the neutral is for r__vkdebug_gbuffer 8, which shows rt_Distort's offset
    //	from the neutral, amplified and with no m_distort_active gate.
    m_distort_active = !m_distort.empty();
    if (!m_distort_active)
    {
        //	The 127/127/0/127 neutral lands once, on the first empty frame after a write (or after the target
        //	was created: -nodistort holds m_distort empty for the WHOLE session, and mode 8 would otherwise
        //	decode undefined memory). Every later empty frame finds it already neutral and skips the scope
        //	open. phase_distort_begin() forces its scope open (RCache.set_RT_apply()) and takes no depth:
        //	nothing draws here.
        if (!Target->m_distort_dirty)
            return;
        Target->phase_distort_begin(FALSE);
        Target->m_distort_dirty = FALSE;
        return;
    }
    Target->m_distort_dirty = TRUE;
    Target->phase_distort_begin(TRUE);
    //	R4's three-phase drain (r_dsgraph_render_distort): static, then non-HUD dynamic, then HUD (one CHudInitializer swap
    //	for the third). Static and dynamic sort DESCENDING by distSQ (their Distort field's Reverse=true flips
    //	DSGraphItem::operator<, so ascending by it is descending by distSQ); mapHUDSorted's Reverse is FALSE, so HUD sorts
    //	ASCENDING: nearest drawn first. In a HUD overlap the FARTHEST element is therefore blended on top, as on R4.
    static xr_vector<const DistortEntry*> s_distort_phase;
    const auto by_distSQ_desc = [](const DistortEntry* a, const DistortEntry* b)
    {
        return a->distSQ > b->distSQ;
    };
    const auto by_distSQ_asc = [](const DistortEntry* a, const DistortEntry* b)
    {
        return a->distSQ < b->distSQ;
    };
    for (int phase = 0; phase < 3; ++phase)
    {
        s_distort_phase.clear();
        for (const DistortEntry& d : m_distort)
        {
            const bool match = phase == 0 ? (!d.hud && !d.dynamic) : phase == 1 ? (!d.hud && d.dynamic)
                                                                                : BOOL(d.hud);
            if (match)
                s_distort_phase.push_back(&d);
        }
        if (s_distort_phase.empty())
            continue;
        //	Phase 2 (HUD) drains mapHUDSorted.Distort, ascending; phases 0/1 (static/dynamic) drain
        //	mapStaticSorted/mapDynamicSorted.Distort, descending (see the R4 note above the loop).
        if (phase == 2)
            std::sort(s_distort_phase.begin(), s_distort_phase.end(), by_distSQ_asc);
        else
            std::sort(s_distort_phase.begin(), s_distort_phase.end(), by_distSQ_desc);

        const bool hud_phase = phase == 2;
        CHudInitializer hud_xform(RCache, hud_phase);
        if (hud_phase)
            rmNear();
        for (const DistortEntry* d : s_distort_phase)
        {
            //	The entry's own field of view (R4's render_graph_sorted draws each item under
            //	CCustomFOVInitializer(item.fov)) is set before the element so its table captures the custom
            //	projection. No depth change, as in R4's sorted drain.
            CCustomFOVInitializer fov_projection(d->fov);
            //	DistortEntry carries distSQ (every push site sets it from the same ssa-discard distance the
            //	collecting walk already computed), converted to ssa here.
            const float ssa = d->v->vis.sphere.R * d->v->vis.sphere.R / (d->distSQ + EPS);
            r5_draw_stashed(d->v, d->e, d->xform, d->robj, ssa, hud_phase ? vkDemandHUD : 0, EVkDemandPath::Distort);
        }
        if (hud_phase)
            rmNormal();
    }
    //	Periodic, wall-clock-throttled: the distort element count changes with the view, and a value
    //	printed at startup says nothing about the frame. Matches R4's line in
    //	r4_rendertarget_phase_combine.cpp so one grep compares the two renderers.
    {
        static u32 distort_last = 0;
        if (RenderDebug::Enabled() && RenderDebug::Throttled(distort_last, 1000))
        {
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK distort: %u elements | %u forward blended | def_distort 0.0500 | neutral 0.4980 | guard on",
                        (u32)m_distort.size(), m_forward_count);
        }
    }
    m_distort.clear();
}

//	Water surfaces drawn forward into the post-composite image, depth test on and write off, occluded by the scene
//	geometry the base pass wrote. The caller opens that scope with phase_forward_begin (rt_scene while the bloom set is
//	alive, the swapchain otherwise; rt_MotionVectors at slot 2, rt_Depth attached); this pass binds no target, and no
//	rt_Distort is in the set, so distortion the element writes has nowhere to land.
//
//	With o.ssfx_water set, ONE global shader draws every node instead of each visual's own element (R4's mapWater drain:
//	`if (o.ssfx_water) RCache.set_Shader(Target->s_ssfx_water)`). set_Shader is E[0] at pass 0, so set_Element(E[0]) is
//	the identical binding. Both shader scripts declare their own textures, samplers and state; the ssfx one samples the
//	water-SSR reflection, wave height map and perlin/caustics set, which is why the producer passes' output reaches the
//	screen only through it.
bool CRender::ssfx_ice_on() const
{
    return o.ssfx_ice && Target && Target->s_ssfx_ice._get();
}

void CRender::render_scene_water(bool ice)
{
    RCache.set_xform_world(Fidentity);
    const float WindDir = g_pGamePersistent->Environment().CurrentEnv->wind_direction;
    const float WindVel = g_pGamePersistent->Environment().CurrentEnv->wind_velocity;
    //	Resolved on first use, once per render-target generation, and only under R4's own activation
    //	condition. A failed resolve latches (m_ssfxwater_final_tried). m_water is only populated while
    //	o.ssfx_water is set (the collecting walk's own gate), so an install without the module never
    //	reaches the loop.
    ShaderElement* ssfx_e = nullptr;
    if (ice)
    {
        //	R4's r_dsgraph_render_water: `if (!o.ssfx_ice) s_ssfx_water else s_ssfx_ice`. The caller only
        //	asks for the ice drain when ssfx_ice_on(), so the element resolves.
        if (Target->s_ssfx_ice._get())
            ssfx_e = &*Target->s_ssfx_ice->E[0];
    }
    else if (o.ssfx_water && !m_water.empty())
    {
        if (!Target->m_ssfxwater_final_tried)
        {
            Target->m_ssfxwater_final_tried = TRUE;
            Target->ssfxwater_final_init();
        }
        if (Target->s_ssfx_water._get())
            ssfx_e = &*Target->s_ssfx_water->E[0];
    }
    //	R4 sorts mapWater ascending by its distSQ key before either drain.
    std::sort(m_water.begin(), m_water.end(),
              [](const WaterEntry& a, const WaterEntry& b)
              {
                  return a.distSQ < b.distSQ;
              });
    for (const WaterEntry& w : m_water)
    {
        //	Fallback is the per-visual element: neither renderer fills this list with o.ssfx_water clear, so the only way here
        //	is the flag set and the override unresolved, and drawing each visual's own water element is R5's choice over
        //	aborting the pass.
        ShaderElement* e = ssfx_e ? ssfx_e : w.e;
        RCache.set_Element(e);
        apply_object(RCache, nullptr);
        RCache.apply_lmaterial();
        RCache.set_c("wind_setup", WindDir, WindVel, 0, 0);
        //	WaterEntry.distSQ is R4's own mapWater sortKey, captured at push time, converted to ssa here.
        //	Stamped for the element actually BOUND: the demand controller is a "these textures are being
        //	sampled" signal, and the override samples a different set from the per-visual element it
        //	replaces.
        const float ssa = w.v->vis.sphere.R * w.v->vis.sphere.R / (w.distSQ + EPS);
        r5_vk_demand_touch_element0(e, ssa, r5_vk_demand_flags_for(w.v, e), EVkDemandPath::Water);
        w.v->Render(RCache, calcLOD(ssa, w.v->vis.sphere.R), RImplementation.phase);
    }
    //	R4's drain ends with mapWater.clear(): after the Part-0 ice draw nothing is left for the water SSR,
    //	the water blur/waves passes or the forward water slot.
    if (ice)
        m_water.clear();
    RCache.set_xform_world(Fidentity);
}

//	Draws the emissive entries that are not camera-attached: world entries under the world projection, then HUD entries
//	under theirs, each under its own field of view, as R4's sorted-graph drain. `check_scope` reports an element that
//	writes more outputs than the bound scope holds. Returns the number drawn.
static u32 r5_draw_emissive(const xr_vector<CRender::EmissiveEntry>& emissive, bool check_scope)
{
    u32 drawn = 0;
    for (int hud_pass = 0; hud_pass < 2; ++hud_pass)
    {
        bool any = false;
        for (const CRender::EmissiveEntry& em : emissive)
            if (BOOL(hud_pass) == em.hud && !em.cam)
            {
                any = true;
                break;
            }
        if (!any)
            continue;

        CHudInitializer hud_xform(RCache, hud_pass != 0);
        if (hud_pass)
            RImplementation.rmNear();
        for (const CRender::EmissiveEntry& em : emissive)
        {
            if (BOOL(hud_pass) != em.hud || em.cam)
                continue;
            //	Same lazy-argument gate as the sibling sites.
            if (check_scope && RenderDebug::Enabled() && em.e->passes[0] != nullptr)
                r5_report_scope_mismatch(em.e->passes[0]->ps._get(), r5_staged_color_count());
            CCustomFOVInitializer fov_projection(em.fov);
            r5_draw_stashed(em.v, em.e, em.xform, em.robj, em.ssa,
                            vkDemandEmissive | (hud_pass ? vkDemandHUD : 0), EVkDemandPath::Emissive);
            ++drawn;
        }
        if (hud_pass)
            RImplementation.rmNormal();
    }
    return drawn;
}

//	Self-illuminated elements drawn into the light accumulator at R4's DEFER_SELF_ILLUM slot (r4_R_render.cpp): after the
//	sun and ahead of the local lights. The E[4] elements carry their own blend state, which is opaque unless the script
//	sets one, so local light reaches a self-lit surface only when it is accumulated afterwards. Runs once a frame:
//	phase_accumulate draws it in that slot, and render_lighting calls again for a frame whose accumulate did not run.
//	R4 also calls set_Stencil(ALWAYS/REPLACE, ref 0x01) at this site, but the REPLACE never executes: set_Stencil only
//	mutates dx10StateManager's pending depth-stencil DESC, and SetDepthStencilState clears m_bDSSChanged before its
//	pointer compare, so the first emissive element's set_Element drops it; only the stencil REFERENCE survives. R5
//	omits the write. The local lights that follow set their own stencil state, and the scene-combine element
//	phase_composite draws tests LESSEQUAL with the REFERENCE as left operand (0x01 <= stencil), which admits every
//	G-buffer pixel (bit 0 set) and rejects the sky at 0, so an un-retired marker of 7 or 9 passes exactly as a retired 1
//	would.
//	The accumulator scope keeps the scene depth-stencil for the whole phase; this pass re-attaches rt_Depth for its
//	own depth test so an occluded lamp does not glow through a wall. HUD entries re-apply the HUD projection as in
//	render_scene_distort.
void CRender::render_scene_emissive()
{
    if (m_emissive_frame == Device.dwFrame)
        return;
    m_emissive_frame = Device.dwFrame;
    R5_PHASE(R5P_emissive);
    m_emissive_drawn = 0;
    m_emissive_collected = (u32)m_emissive.size();
    //	R4's second r_dsgraph_render_emissive call (into rt_ssfx_bloom_emissive) runs under `if (o.ssfx_bloom)` alone and
    //	its ClearRenderTargetView does not depend on the emissive list, so this block sits ahead of the m_emissive.empty()
    //	early return: an emissive-free frame must still clear, or rt_ssfx_bloom_emissive keeps the last emissive frame's
    //	image (bound as s_emissive on the build/combine/flares passes). renderHUD is FALSE on both R4 call sites.
    //	set_RT_apply forces the scope open with no draw. Required because em.cam entries are excluded from both hud_pass
    //	loops: a list that is entirely camera-attached draws nothing, and without this call the ClearNextOpen armed below
    //	would stay latched for the next scope to inherit as an unwanted clear. A frame with nothing to draw clears once and
    //	later such frames skip the scope.
    const bool bloom_emissive = o.ssfx_bloom && Target->rt_ssfx_bloom_emissive;
    bool any_drawn = false;
    if (bloom_emissive)
        for (const EmissiveEntry& em : m_emissive)
            if (!em.cam)
            {
                any_drawn = true;
                break;
            }
    if (bloom_emissive && (any_drawn || Target->m_emissive_bloom_dirty))
    {
        RenderScopeVK.ClearNextOpen("emissive ssfx_bloom producer", 0.f);
        RCache.set_RT(Target->rt_ssfx_bloom_emissive->pRT, 0);
        RCache.set_RT(nullptr, 1);
        RCache.set_RT(nullptr, 2);
        RCache.set_RT(nullptr, 3);
        if (any_drawn)
            RCache.set_ZB_Read(Target->rt_Depth->pZRT);
        else
            RCache.set_ZB(nullptr);
        RCache.set_RT_apply();
        Target->m_emissive_bloom_dirty = any_drawn;
        r5_draw_emissive(m_emissive, false);
        RCache.set_xform_world(Fidentity);
    }
    if (m_emissive.empty() || !Target->rt_Accumulator)
        return;
    PROF_EVENT("render_scene_emissive");
    //	Phase_accumulate opens the accumulator scope when it runs; if it early-returned (accumulator init
    //	failed) the scope is still the distortion one, so open the accumulator here rather than painting the
    //	emissive colour into rt_Distort.
    if (RCache.get_RT(0) != Target->rt_Accumulator->pRT)
    {
        //	Reopening is normal here (the ssfx_bloom emissive producer binds rt_ssfx_bloom_emissive on every frame it draws or
        //	clears, and phase_accumulate may have early-returned). Clearing on reopen is NOT: R4's accumulator clear is once per
        //	frame under dwAccumulatorClearMark (the first opener clears, later openers LOAD), and clearing after
        //	phase_accumulate ran would discard the frame's dynamic lighting. Only the init-failure path (mark still FALSE)
        //	clears, so the composite never samples last frame's stale light.
        if (!Target->m_accum_cleared_frame)
        {
            if (RenderDebug::Enabled())
                r5_report_gap("emissive first-cleared rt_Accumulator - phase_accumulate never ran this frame");
            RenderScopeVK.ClearNextOpen("emissive first-clear", 0.f);
            Target->m_accum_cleared_frame = TRUE;
        }
        RCache.set_RT(Target->rt_Accumulator->pRT, 0);
        RCache.set_RT(nullptr, 1);
        RCache.set_RT(nullptr, 2);
        RCache.set_RT(nullptr, 3);
    }
    RCache.set_ZB_Read(Target->rt_Depth->pZRT);
    RCache.set_xform_world(Fidentity);
    //	World entries first under the world projection, then HUD entries under theirs, as in render_scene_distort. R4's
    //	r_dsgraph_render_emissive drains three independently sorted lists (static, dynamic, mapHUDSorted.Emissive) rather
    //	than this single insertion-order pass. Deliberate non-port: only the surface that owns a pixel's depth passes the
    //	depth test, so the order between entries does not change it.
    //	em.cam entries are EXCLUDED from both passes below: R4's cam-attached emissive bucket (mapCamAttachedSorted.
    //	Emissive) is filled but has no consumer. The entries still land in m_emissive and count toward
    //	m_emissive_collected, so the collected/drawn gap shows in the scene report, but neither hud_pass draws them.
    //	The accumulator scope binds exactly one colour attachment, and an E[4] self-illumination element compiled
    //	against the shared deffer PS (SV_Target1+) writes outputs this scope has no room for, hence the check.
    m_emissive_drawn = r5_draw_emissive(m_emissive, true);
    RCache.set_xform_world(Fidentity);

    m_emissive.clear();
}

//	The HUD item / cam-attached 3D UI (detector and dosimeter screens, eSA_HUD and eSA_CamAttached script UIs), drawn
//	from render_scene_forward at R4's slot: into the LDR scene before phase_pp and combine_2 (so hud3d.ps's unencoded
//	extended-gamma output is PQ-encoded with the scene under HDR10), AFTER the world sorted/fade_render draws and BEFORE
//	the sorted HUD pass, so nearer HUD glass covers the screens. It runs at the head of the hud_pass==1 iteration (and on
//	the m_forward.empty() early return), once per frame; after the whole of render_scene_forward it would put the
//	screens over the glass. CHudInitializer/rmNear/rmNormal are the whole of R4's r_dsgraph_render_hud_ui/
//	r_dsgraph_render_cam_ui wrappers (r__dsgraph_render.cpp is not built into R5).
static void r5_render_hud_ui3d()
{
    if (!g_hud)
        return;
    R5_PHASE(R5P_ui3d);
    if (g_hud->RenderActiveItemUIQuery())
    {
        CHudInitializer hud_xform(RCache, true);
        RImplementation.rmNear();
        g_hud->RenderActiveItemUI();
        RImplementation.rmNormal();
    }

    //	The int overload, not the bool one: its switch maps 1 to SetHudMode and 2 to SetCamMode
    //	(CHudInitializer::CHudInitializer(CBackend&, int)), and cam-attached UI needs mViewCam/mProjectCam. `2` is an
    //	exact match for int, so the bool ctor does not steal the call.
    if (g_hud->RenderCamAttachedUIQuery())
    {
        CHudInitializer cam_xform(RCache, 2);
        RImplementation.rmNear();
        g_hud->RenderCamAttachedUI();
        RImplementation.rmNormal();
    }
}

//	Distance squared from the camera to the entry's bounding-sphere centre in world space.
static float r5_forward_dist_sq(const CRender::ForwardEntry& f)
{
    Fvector c;
    f.xform.transform_tiny(c, f.v->vis.sphere.P);
    return c.distance_to_sqr(Device.vCameraPosition);
}

//	Only the strict-B2F half is depth-ordered, as in R4: R4 sorts non-strict forward elements by a pointer-built sortKey
//	(r__dsgraph_types.h), not distance, and only the strict list (mapDynamicSorted.Sorted) is back to front. Sorting
//	the whole list would reorder the iPriority/2 half (water, the R1-era `vert` fences) against DX11. stable_partition
//	keeps the non-strict elements first in insertion order, an approximation (R4's order depends on allocator placement
//	and is not stable there either) that differs only where two non-strict blended elements overlap. Non-strict then
//	strict is R4's order. Back to front for the strict tail is what bStrictB2F means: these elements test depth but do
//	not write it, so draw order alone resolves two blended layers (unsorted, a weapon lens and its reticle can land in
//	either order). Distance is to the visual's bounding-sphere centre in world space. R4 drains its static strict list,
//	then its dynamic one, then the custom-FOV one (r_dsgraph_render_sorted); only the static walk files entries without
//	an object.
//	Returns where the strict-B2F tail begins.
static auto r5_sort_forward(xr_vector<CRender::ForwardEntry>& forward)
{
    const auto strict_list = [](const CRender::ForwardEntry& f)
    {
        return !f.robj ? 0 : f.fov == 0.f ? 1
                                          : 2;
    };
    const auto strict_begin =
        std::stable_partition(forward.begin(), forward.end(),
                              [](const CRender::ForwardEntry& f)
                              {
                                  return !f.e->flags.bStrictB2F;
                              });
    std::sort(strict_begin, forward.end(),
              [&](const CRender::ForwardEntry& a, const CRender::ForwardEntry& b)
              {
                  const int list_a = strict_list(a), list_b = strict_list(b);
                  if (list_a != list_b)
                      return list_a < list_b;
                  return r5_forward_dist_sq(a) > r5_forward_dist_sq(b);
              });
    return strict_begin;
}

//	Third bucket: eSA_CamAttached attachments without a field of view of their own, all strict-B2F here (R4's
//	mapCamAttachedSorted.Sorted slot, the tail of r_dsgraph_render_sorted after the sorted HUD; the non-strict ones draw
//	in r5_render_cam_deferred). They carry hud==TRUE too (RenderCamAttached holds set_HUD(TRUE)) but need the CAM
//	projection, so they are excluded from render_scene_forward's hud passes and drawn under
//	CHudInitializer(2) (the int overload, which alone reaches SetCamMode).
static void r5_draw_forward_cam(const xr_vector<CRender::ForwardEntry>& forward)
{
    bool any_cam = false;
    for (const CRender::ForwardEntry& f : forward)
        if (f.cam)
        {
            any_cam = true;
            break;
        }
    if (any_cam)
    {
        CHudInitializer cam_xform(RCache, 2);
        RImplementation.rmNear();
        for (const CRender::ForwardEntry& f : forward)
        {
            if (!f.cam)
                continue;
            //	Flagged HUD: CHudInitializer(2) is the CAM projection, HUD-adjacent.
            r5_draw_stashed(f.v, f.e, f.xform, f.robj, f.ssa, vkDemandHUD, EVkDemandPath::Forward);
        }
        RImplementation.rmNormal();
    }
}

//	Which pass each blended element drew in, and the two constants the reticle shader reads. The reticle is a pure
//	screen-space fetch (s_base.Load(pos2d.xyz) sized from screen_res and m_hud_params), so a wrong factor walks the Load
//	off the 512px texture and returns zero, which looks like depth occlusion. hud 0 means the element never got the HUD
//	depth range (depth is live); hud non-zero exonerates depth, leaving the constants.
static void r5_report_forward(const xr_vector<CRender::ForwardEntry>& forward, u32 fade_portals_drained)
{
    static u32 s_fwd_last = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_fwd_last, 10000))
    {
        u32 world = 0, hud = 0, cam = 0, water_drawn = 0;
        //	Count unique water visuals (entries with distinct v pointers). Small fixed-size table because
        //	this runs inside a wall-clock gate and the list is bounded per frame. Unique ~ total means
        //	distinct tiles; unique << total means repeated draws.
        const dxRender_Visual* wv_seen[256] = {};
        u32 water_unique = 0;
        for (const CRender::ForwardEntry& f : forward)
        {
            //	Cam is checked first: cam entries carry hud==TRUE too (see ForwardEntry), so this must stay an if/else-if chain or a
            //	cam entry counts in both buckets.
            if (f.cam)
                ++cam;
            else if (f.hud)
                ++hud;
            else
                ++world;
            if (f.e->flags.isWater)
            {
                ++water_drawn;
                u32 j = 0;
                for (; j < water_unique; ++j)
                    if (wv_seen[j] == f.v)
                        break;
                if (j == water_unique && water_unique < 256)
                    wv_seen[water_unique++] = f.v;
            }
        }
        const Fvector4& hp = g_pGamePersistent->m_pGShaderConstants->hud_params;
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK forward: %u world, %u hud, %u cam | water %u drawn (%u unique visuals) | "
                                                                                                    "screen_res %ux%u | hud_params %.4f %.4f %.4f %.4f | "
                                                                                                    "heap-pressure mip skip %u | fade portals %u",
                    world, hud, cam, water_drawn, water_unique,
                    Device.dwWidth, Device.dwHeight, hp.x, hp.y, hp.z, hp.w,
                    HWVK.HeapPressureSkip(), fade_portals_drained);

        //	Every texture the HUD forward elements sample, with its ACTUAL extent. The reticle shader sizes its lookup from a
        //	hardcoded 512.0 and reads with s_base.Load, so a texture that arrived smaller (r5_load_dds does that under heap
        //	pressure, also on UI textures) sends the Load off the image and returns zero, which looks like depth occlusion.
        for (const CRender::ForwardEntry& f : forward)
        {
            if (!f.hud || !f.e || f.e->passes.empty())
                continue;
            SPass& P = *f.e->passes[0];
            if (!P.T._get() || P.T->empty())
                continue;
            for (u32 i = 0; i < P.T->size(); ++i)
            {
                CTexture* t = (*P.T)[i].second._get();
                if (!t)
                    continue;
                //	IScopeLense is the field to read. add_Dynamic routes a HUD lens into the scope queues while scope_3D_fake_enabled
                //	is on, and drops types 2 and 3 while it is off, so a non-zero value here is a type-1 lens drawn as ordinary HUD
                //	geometry, distance-sorted against the glass in front of it: look at the sort, not the depth range.
                RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK hud tex: '%s' slot %u  %ux%u | scope lens %u%s",
                            t->cName.c_str(), (*P.T)[i].first, t->get_Width(), t->get_Height(),
                            u32(f.e->flags.iScopeLense),
                            (512 == t->get_Width() || 0 == t->get_Width() || strstr(t->cName.c_str(), "$user$"))
                                ? ""
                                : "  <-- not 512, Load will miss");
            }
        }
    }
}

//	Shader bus object masks, forward and sorted world meshes into the coverage targets, then forward HUD
//	meshes under the HUD projection (R4's r_dsgraph_render_bus_forward; the HUD part extends it to the
//	strict HUD entries R5 keeps in this list). Cam-attached entries are not redrawn here.
static void r5_replay_forward_bus_mask(const xr_vector<CRender::ForwardEntry>& forward)
{
    if (g_r5_bus_forward)
    {
        bool hud_any = false;
        for (const CRender::ForwardEntry& f : forward)
            if (!f.cam && r5_bus_mask_wants_forward(f.bus_tag))
            {
                hud_any = hud_any || f.hud;
                r5_bus_mask_capture(f.hud ? R5_BUSMASK_FORWARD_HUD : R5_BUSMASK_FORWARD, f.v, f.e, f.xform, f.robj,
                                    calcLOD(f.ssa, f.v->vis.sphere.R), f.fov, f.bus_tag);
            }
        if (hud_any)
        {
            CHudInitializer hud_xform(RCache, true);
            RImplementation.rmNear();
            r5_bus_mask_replay_forward_hud();
            RImplementation.rmNormal();
        }
    }
    r5_bus_mask_replay_forward();
}

//	Forward-blended geometry held back from the G-buffer. These write alpha-blended colour into the LDR
//	image AFTER the composite has tonemapped it (R4's rt_Generic_0; rt_scene here, the swapchain without bloom), so
//	they never pass through the tonemap curve, exposure or fog. The caller binds that image at slot 0 with rt_Depth
//	attached (phase_forward_begin). Depth test on (the scene already wrote depth), write off (blended
//	surfaces do not occlude). Each element carries its own blend state from its blender. HUD entries
//	re-apply the HUD projection, the same convention render_scene_distort uses.
void CRender::render_scene_forward()
{
    PROF_EVENT("render_scene_forward");
    //	R4's render_forward draws the world in this order: priority-1 static and dynamic queues (forward particles ride the
    //	dynamic queue), fade_render, then r_dsgraph_render_sorted (renderable UI drain, then strict-sorted geometry), then
    //	the HUD UI, sorted HUD and cam-attached buckets. This is the span between the queue-1 draws and the strict-sorted
    //	draws, and it must run exactly once per frame even with no geometry: a frame with only particles, a faded portal or
    //	a renderable UI still needs it.
    const auto between_queue1_and_sorted = [this]()
    {
        render_scene_particles();
        fade_portals_render();
        render_renderable_ui();
    };
    //	R4's fluid volume is a strict-sorted static visual (shader "fluid3d_stub", sorting(2, true)), so it draws back to
    //	front among the static strict entries and ahead of every dynamic one. A volume draw changes targets, so the
    //	forward set is rebound after each.
    static xr_vector<R5FluidDraw> s_fluids;
    s_fluids.clear();
    //	R4's volume is a static visual, so rs_render_statics hides it with the rest
    if (psDeviceFlags.test(rsDrawStatic))
        r5_fluid_sorted(s_fluids);
    size_t fluid_next = 0;
    const auto draw_fluids = [&](float min_dist_sq)
    {
        for (; fluid_next < s_fluids.size() && s_fluids[fluid_next].dist_sq >= min_dist_sq; ++fluid_next)
        {
            r5_fluid_draw(s_fluids[fluid_next].index);
            Target->phase_forward_begin(TRUE);
        }
    };
    if (m_forward.empty())
    {
        between_queue1_and_sorted();
        draw_fluids(0.f);
        //	No forward geometry, so no hud_pass==1 walk to hang the HUD UI on: draw it here, its only call on
        //	this path.
        r5_render_hud_ui3d();
        //	hidden objects redraw into the coverage targets whatever else is forward
        r5_bus_mask_replay_forward();
        return;
    }
    const auto strict_begin = r5_sort_forward(m_forward);

    //	Census: fade_portals_render() below clears m_faded_portals the moment it drains it, so the count is
    //	snapshotted before the hud_pass loop reaches it (r5_report_forward prints it).
    const u32 fade_portals_drained = u32(m_faded_portals.size());
    for (int hud_pass = 0; hud_pass < 2; ++hud_pass)
    {
        //	HUD item / cam-attached 3D UI at its R4 slot: after the world pass (hud_pass==0, including
        //	fade_portals_render and the strict-sorted half) and before the sorted HUD glass below. Ahead of the
        //	`any` check so a frame with no HUD forward entries still draws it, once.
        if (hud_pass == 1)
            r5_render_hud_ui3d();
        bool any = false;
        for (const ForwardEntry& f : m_forward)
            if (BOOL(hud_pass) == f.hud && !f.cam)
            {
                any = true;
                break;
            }
        if (!any)
        {
            //	Still run the queue-1 to sorted span at its R4 slot even when this hud_pass has nothing else
            //	to draw (see the m_forward.empty() early return above).
            if (hud_pass == 0)
            {
                between_queue1_and_sorted();
                draw_fluids(0.f);
            }
            continue;
        }
        CHudInitializer hud_xform(RCache, hud_pass != 0);
        if (hud_pass)
            rmNear();
        //	R4's render_forward slot: r_dsgraph_render_dynamic(1) (non-strict sub-loop), then fade_render(), then
        //	r_dsgraph_render_sorted(false) (strict-sorted sub-loop). The m_forward partition above lays out [non-strict]
        //	[strict-B2F, back-to-front] regardless of hud/cam flags, so splitting this hud_pass's filtered walk at strict_begin
        //	and firing between_queue1_and_sorted() once between the halves reproduces R4's relative order. That span runs only
        //	on the world pass (hud_pass==0): fade_render never touches HUD geometry, and r_dsgraph_render_sorted_hud is a
        //	separate, later R4 call.
        auto draw_entry = [](const ForwardEntry& f)
        {
            //	Own field of view: R4's queue-1 packet draw takes the near depth range with it, its
            //	strict-sorted drain does not, and a HUD entry already sits inside the HUD pass's near range.
            CCustomFOVInitializer fov_projection(f.fov, !f.hud && !f.e->flags.bStrictB2F);
            //	Texture demand treats an entry with its own field of view as HUD, also where it draws with the world
            r5_draw_stashed(f.v, f.e, f.xform, f.robj, f.ssa, f.hud || f.fov != 0.f ? vkDemandHUD : 0,
                            EVkDemandPath::Forward);
        };
        for (auto it = m_forward.begin(); it != strict_begin; ++it)
        {
            const ForwardEntry& f = *it;
            if (BOOL(hud_pass) != f.hud || f.cam)
                continue;
            draw_entry(f);
        }
        if (hud_pass == 0)
            between_queue1_and_sorted();
        for (auto it = strict_begin; it != m_forward.end(); ++it)
        {
            const ForwardEntry& f = *it;
            if (BOOL(hud_pass) != f.hud || f.cam)
                continue;
            //	Every volume precedes the first dynamic entry
            if (!hud_pass)
                draw_fluids(f.robj ? 0.f : r5_forward_dist_sq(f));
            draw_entry(f);
        }
        if (hud_pass)
            rmNormal();
        else
            draw_fluids(0.f);
    }

    r5_draw_forward_cam(m_forward);
    r5_report_forward(m_forward, fade_portals_drained);
    r5_replay_forward_bus_mask(m_forward);
    m_forward_count = (u32)m_forward.size();
    m_forward.clear();
}

//	Deferred eSA_CamAttached visuals, R4's mapCamAttached drain in r_dsgraph_render_hud: after the ordinary HUD list,
//	under the CAM projection and the near range, in the G-buffer scope. add_Dynamic runs under the HUD projection inside
//	g_hud->Render_Last, so it only files the entries here and this draws them once Render_Last has returned. Sorted
//	ascending on distSQ (nearest first), first pass only, as R4. The list is shared between translation units: add_Dynamic
//	(r5_scene_dynamic.cpp) fills it, the HUD block of Render drains it, render_static_reset (r5_scene_static.cpp) clears it.
xr_vector<CRender::ForwardEntry> g_r5_cam_deferred;

void r5_render_cam_deferred()
{
    if (g_r5_cam_deferred.empty())
        return;
    std::sort(g_r5_cam_deferred.begin(), g_r5_cam_deferred.end(),
              [](const CRender::ForwardEntry& a, const CRender::ForwardEntry& b)
              {
                  Fvector ca, cb;
                  a.xform.transform_tiny(ca, a.v->vis.sphere.P);
                  b.xform.transform_tiny(cb, b.v->vis.sphere.P);
                  return ca.distance_to_sqr(Device.vCameraPosition) < cb.distance_to_sqr(Device.vCameraPosition);
              });
    CHudInitializer cam_xform(RCache, 2);
    RImplementation.rmNear();
    for (const CRender::ForwardEntry& f : g_r5_cam_deferred)
    {
        if (RenderDebug::Enabled() && !f.e->passes.empty() && f.e->passes[0])
            r5_report_scope_mismatch(f.e->passes[0]->ps._get(), r5_staged_color_count());
        r5_draw_stashed(f.v, f.e, f.xform, f.robj, f.ssa, vkDemandHUD, EVkDemandPath::Dynamic);
    }
    //	Shader bus object mask: the same draws into the mask target under this projection, first pass only
    //	like the colour draw above (R4's r_dsgraph_render_hud_mask over mapCamAttached).
    if (g_r5_bus_hud || g_r5_bus_mask_on)
    {
        for (const CRender::ForwardEntry& f : g_r5_cam_deferred)
            if (f.bus_tag)
                r5_bus_mask_capture(R5_BUSMASK_CAM, f.v, f.e, f.xform, f.robj, calcLOD(f.ssa, f.v->vis.sphere.R), f.fov,
                                    f.bus_tag);
        r5_bus_mask_replay_cam();
    }
    RImplementation.rmNormal();
    RCache.set_xform_world(Fidentity);
    g_r5_cam_deferred.clear();
}

//	3DSS types 1/2 (back/zwrite lens), R4's r_dsgraph_render_hud. Called from the R5P_hud block right after
//	g_hud->Render_Last() returns, while its CHudInitializer(true) bracket is still live (R4 holds it for the whole of
//	r_dsgraph_render_hud). Type 1 (m_scope_back) drains under that block's rmNear(), ahead of its rmNormal(), matching
//	R4's mapHUD drain under the first rmNear()/rmNormal() pair. m_scope_back is R4's mapHUD itself: draw_dynamic_leaf's plain
//	HUD arm collects into the SAME list, keyed on distSQ, so it sorts and drains here alongside type 1 in one pass (R4's
//	single r_dsgraph_render_graph_sorted(mapHUD); see ScopeLenseEntry in r5.h). Type 2 (m_scope_zwrite) drains AFTER
//	this function's rmNormal(): R4's mapScopeHUD block runs after the first rmNormal(), under the NORMAL depth range
//	while the same CHudInitializer(true) keeps the HUD projection. Gated on scope_3D_fake_enabled as in R4; slot 3 is
//	redirected to rt_ssfx_temp for the duration of the drain, then restored to null or rt_MotionVectors depending on
//	o.ssfx_motionvectors (R4's restore branch).
void CRender::render_scope_hud()
{
    if (!scope_3D_fake_enabled)
        return;

    //	R4's r_dsgraph_render_graph_sorted reads back item.ssa (threaded in unchanged from
    //	r__dsgraph_build.cpp's CalcSSA at routing time, see ScopeLenseEntry) as
    //	`V->Render(calcLOD(item.ssa, V->vis.sphere.R))`. A forced Render(1.f) would discard that per-item
    //	SSA, always draw full detail and break the GLOD transition.
    auto draw_scope = [](const ScopeLenseEntry& s)
    {
        //	Own field of view, as R4's sorted-graph drain draws mapHUD/mapScopeHUD items; the caller's
        //	bracket holds the near range.
        CCustomFOVInitializer fov_projection(s.fov);
        r5_draw_stashed(s.v, s.e, s.xform, s.robj, s.ssa, vkDemandHUD, EVkDemandPath::ScopeHud);
    };

    if (!m_scope_back.empty())
    {
        //	This list mixes type-1 lens entries (key=EPS, is_lens=true) with ordinary HUD geometry deferred
        //	from draw_dynamic_leaf (key=distSQ, is_lens=false); R4's mapHUD shares both.
        //	DSGraphItem<float,false>::operator< (R4's mapHUD is Reverse=false) is plain ascending sortKey,
        //	matching R4's single std::sort(mapHUD) call. EPS is many orders of magnitude below any real
        //	distSQ, so every lens entry sorts ahead of every ordinary entry, as in R4.
        std::sort(m_scope_back.begin(), m_scope_back.end(),
                  [](const ScopeLenseEntry& a, const ScopeLenseEntry& b)
                  {
                      return a.key < b.key;
                  });
        rmNear();
        for (const ScopeLenseEntry& s : m_scope_back)
        {
            if (r5_bus_mask_wants(true, s.bus_tag))
                r5_bus_mask_capture(R5_BUSMASK_HUD, s.v, s.e, s.xform, s.robj, calcLOD(s.ssa, s.v->vis.sphere.R), s.fov,
                                    s.bus_tag);
            if (s.is_lens)
            {
                draw_scope(s);
                continue;
            }
            //	Ordinary HUD entry: the same per-pass immediate-mode loop as R4's mapDynamicPasses, replayed
            //	here so it shares this drain's sort order with the lens entries.
            for (u32 iPass = 0; iPass < s.e->passes.size(); ++iPass)
            {
                if (s.e->passes[iPass] == nullptr)
                    continue;
                if (RenderDebug::Enabled())
                    r5_report_scope_mismatch(s.e->passes[iPass]->ps._get(), r5_staged_color_count());
                //	World before element (see r5_draw_stashed). Do not re-swap these two lines.
                CCustomFOVInitializer fov_projection(s.fov);
                RCache.set_xform_world(s.xform);
                RCache.set_Element(s.e, iPass);
                apply_object(RCache, s.robj);
                RCache.apply_lmaterial();
                const float LOD = calcLOD(s.ssa, s.v->vis.sphere.R);
                set_LOD(LOD);
                //	Ordinary HUD entry replay of draw_dynamic_leaf's own per-pass draw loop: real ssa (s.ssa),
                //	touched per pass like the dynamic immediate site.
                r5_vk_demand_touch_pass(s.e->passes[iPass]._get(), s.ssa,
                                        r5_vk_demand_flags_for(s.v, s.e) | vkDemandHUD, EVkDemandPath::ScopeHud);
                s.v->Render(RCache, LOD, RImplementation.phase);
            }
        }
        //	The HUD mask redraw tests EQUAL against the depth this list left, and the zwrite lens below puts world depth in
        //	its place, so R4 redraws before it. Mod bits alone, without the HUD lane, wait for the end of the HUD bracket.
        if (g_r5_bus_hud)
            r5_bus_mask_replay_hud();
        rmNormal();
    }

    if (!m_scope_zwrite.empty() && Target && Target->rt_ssfx_temp)
    {
        //	Not redrawn into the HUD mask. R4 does redraw it, but with an EQUAL test of the lens's own depth against the
        //	world depth its shader has just exported, which leaves no mark.
        //	DSGraphItem<float,false>::operator< (R4's mapScopeHUD is Reverse=false): plain ascending distSQ,
        //	nearest first.
        std::sort(m_scope_zwrite.begin(), m_scope_zwrite.end(),
                  [](const ScopeLenseEntry& a, const ScopeLenseEntry& b)
                  {
                      return a.key < b.key;
                  });
        RCache.set_RT(Target->rt_ssfx_temp->pRT, 3);
        for (const ScopeLenseEntry& s : m_scope_zwrite)
            draw_scope(s);
        if (!o.ssfx_motionvectors)
            RCache.set_RT(nullptr, 3);
        else if (Target->rt_MotionVectors)
            RCache.set_RT(Target->rt_MotionVectors->pRT, 3);
    }
    RCache.set_xform_world(Fidentity);
}

//	--------------------------------------------------------------------------
//	3DSS type 3 (reticle), R4's render_Reticle()/r_dsgraph_render_ScopeSorted(): strict back-to-front under
//	HUD projection. Called from CRenderTarget::phase_3DSSReticle() (r5_rendertarget_ssfx.cpp), R4's own
//	call shape (RImplementation.render_Reticle() -> GMBase.r_dsgraph_render_ScopeSorted()).
void CRender::render_ScopeSorted()
{
    if (m_scope_reticle.empty())
        return;

    //	DSGraphItem<float,true>::operator<: `other.sortKey < sortKey`, so std::sort leaves the FARTHEST
    //	entry first: descending distSQ, R4's strict back-to-front (the direction render_scene_forward's
    //	strict-B2F tail sorts in).
    std::sort(m_scope_reticle.begin(), m_scope_reticle.end(),
              [](const ScopeLenseEntry& a, const ScopeLenseEntry& b)
              {
                  return a.key > b.key;
              });

    CHudInitializer initializer(RCache, true);
    rmNear();
    for (const ScopeLenseEntry& s : m_scope_reticle)
    {
        //	Own field of view, as R4's mapScopeHUDSorted drain.
        CCustomFOVInitializer fov_projection(s.fov);
        r5_draw_stashed(s.v, s.e, s.xform, s.robj, s.ssa, vkDemandHUD, EVkDemandPath::ScopeHud);
    }
    rmNormal();
    RCache.set_xform_world(Fidentity);
}

//	--------------------------------------------------------------------------
//	R4's r_dsgraph_render_hudfull (o.ssfx_core): the ordinary HUD geometry the G-buffer HUD draw already
//	drew, redrawn without jitter so the upscaled position pass has a jitter-free HUD depth. Same element,
//	same transform, element 0 only as R4 (the queue holds one entry per visual, not per pass). R4 does not
//	call apply_object/apply_lmaterial here; they are kept because every R5 element draw stages them, and
//	the constants they set are the same ones the original HUD draw used.
void CRender::render_hudfull(bool scope_fix)
{
    if (!m_hud_mask.empty())
    {
        std::sort(m_hud_mask.begin(), m_hud_mask.end(),
                  [](const ScopeLenseEntry& a, const ScopeLenseEntry& b)
                  {
                      return a.key < b.key;
                  });
        CHudInitializer hud_xform(RCache, true);
        rmNear();
        for (const ScopeLenseEntry& s : m_hud_mask)
        {
            RCache.set_xform_world(s.xform);
            RCache.set_Element(s.e);
            apply_object(RCache, s.robj);
            RCache.apply_lmaterial();
            //	No jitter here: R4's own override.
            RCache.set_c("ssfx_jitter", 0.f, 0.f, 0.f, 0.f);
            s.v->Render(RCache, calcLOD(s.ssa, s.v->vis.sphere.R), RImplementation.phase);
        }
        rmNormal();
        RCache.set_xform_world(Fidentity);
    }
    m_hud_mask.clear();

    if (scope_fix)
        render_scope_fix(0);
}

//	R4's r_dsgraph_render_ScopeSorted_fix: the reticle entries redrawn with the SSFX 3DSS mask shader
//	(phase 0: depth-tested silhouette of the scope mesh) or border shader (phase 1: the same mesh scaled
//	1.1x about its box centre, drawing only the ring around the silhouette). The element is the shader's
//	E[0], bound the way the other global material overrides are (render_scene_water). R4 queues these
//	entries without a field of view, so none is applied; the caller has staged the target and depth.
void CRender::render_scope_fix(int phase)
{
    if (m_scope_reticle.empty() || !Target)
        return;
    ref_shader& shader = (0 == phase) ? Target->s_ssfx_3dss_mask : Target->s_ssfx_3dss_edge;
    if (!shader._get() || !shader->E[0]._get())
        return;
    ShaderElement* e = &*shader->E[0];

    CHudInitializer hud_xform(RCache, true);
    rmNear();
    for (const ScopeLenseEntry& s : m_scope_reticle)
    {
        Fvector center;
        center.set(0.f, 0.f, 0.f);
        float scale = 1.f;
        if (0 != phase)
        {
            s.v->vis.box.getcenter(center);
            scale = 1.1f;
        }
        RCache.set_xform_world(s.xform);
        RCache.set_Element(e);
        apply_object(RCache, s.robj);
        RCache.apply_lmaterial();
        RCache.set_c("m_center", center.x, center.y, center.z, scale);
        s.v->Render(RCache, calcLOD(s.ssa, s.v->vis.sphere.R), RImplementation.phase);
    }
    rmNormal();
    RCache.set_xform_world(Fidentity);
}

//	R4's r_dsgraph_render_afterupscaling (o.ssfx_core): the afterupscaling(true) entries under HUD
//	projection, without jitter, after TAA, so they land on the resolved scene instead of being smeared by
//	the temporal blend. Element 0 only, as R4.
void CRender::render_afterupscaling()
{
    if (m_after_upscaling.empty())
        return;
    CHudInitializer hud_xform(RCache, true);
    rmNear();
    for (const ScopeLenseEntry& s : m_after_upscaling)
    {
        RCache.set_xform_world(s.xform);
        RCache.set_Element(s.e);
        apply_object(RCache, s.robj);
        RCache.apply_lmaterial();
        RCache.set_c("ssfx_jitter", 0.f, 0.f, 0.f, 0.f);
        r5_vk_demand_touch_element0(s.e, s.ssa, r5_vk_demand_flags_for(s.v, s.e) | vkDemandHUD, EVkDemandPath::Forward);
        s.v->Render(RCache, calcLOD(s.ssa, s.v->vis.sphere.R), RImplementation.phase);
    }
    rmNormal();
    RCache.set_xform_world(Fidentity);
    m_after_upscaling.clear();
}
