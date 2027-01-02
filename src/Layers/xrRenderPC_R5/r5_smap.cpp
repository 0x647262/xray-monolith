// r5_smap.cpp : CRender's sun shadow cascades for the Vulkan renderer: the cascade fit, the cull jobs,
// render_scene_smap and the dynamic casters. The other shadow maps are in r5_smap_rain.cpp, r5_smap_light.cpp
// and r5_smap_static.cpp, the occlusion queries in r5_smap_occq.cpp; shared pieces in r5_smap_internal.h.

#include "stdafx.h"
#include "r5_smap_internal.h"
#include "../xrRenderVK/vkFrameLoop.h"

//	One cascade's world->shadow-clip transform, ported from R4's anchor chain (R_sun.cpp, render_sun_cascade's
//	Prepass block, and R_sun_support.h, FixedConvexVolume::compute_caster_model_fixed). Anchoring the box at
//	`camPos + 0.6*radius*camDir` (forward-projected along the camera's facing) would sweep the anchor through an
//	arc of radius 0.6*radius (up to 48 m for cascade 2) every frame on a pure yaw with the camera standing still,
//	the cascade re-fit crawl. R4's anchor is the adapted sun light's own position (GetSunPosition(): camera origin,
//	pulled back along the fixed light direction, never the view direction), refined by a geometric alignment
//	shift and a final 4-pixel viewport snap, both functions of the light direction and the view frustum shape.
//	R4's state maps onto R5's as: L_pos/L_dir -> GetSunPosition()/GetSunDirection() (r5.cpp reproduces
//	Light_DB.cpp's AP/AD: camera position only, never facing); o.smapsize -> Target->SmapCascadeSize(c);
//	cascade.size -> `full` (ps_ssfx_shadow_cascades.{x,y,z}); cascade.rays -> m_sun_rays[cascade] (r5.h);
//	cascade.reset_chain -> `cascade == 0` (see m_sun_rays' r5.h comment for the one sunshafts-driven case this
//	omits); ex_full_inverse -> Device.mInvFullTransform (device.cpp recomputes it every frame); D3DXMatrixInverse
//	-> Fmatrix::invert(a), the affine (4x3) inverse, for cull_xform_inv/m_viewport_inv: no R5/VK source links
//	d3dx9.lib, and both matrices are affine (ortho*view, and a viewport scale+translate carry no projective row),
//	so the affine inverse is exact. The shared pieces of the fit (corner tables, ray seeding, cuboid load, light up
//	vector, viewport matrix, 4-pixel snap) live in R_sun_fit.h and run the code R4 runs; what stays here is R5's
//	input plumbing and its ortho build (R4 uses D3DXMatrixOrthoOffCenterLH, which R5 cannot link).
void CRender::build_sun_xform(u32 cascade)
{
    const float full = (0 == cascade)   ? ps_ssfx_shadow_cascades.x
                       : (1 == cascade) ? ps_ssfx_shadow_cascades.y
                                        : ps_ssfx_shadow_cascades.z;

    //	L_dir/L_pos as R_sun.cpp: built from the adapted sun light's own position (GetSunPosition), which tracks
    //	camera position only, never facing.
    Fvector L_dir = GetSunDirection();
    Fvector L_pos = GetSunPosition();

    //	R_sun.cpp's fixed light basis (R_sun_fit.h): world X as the reference axis, world Z only when the light is
    //	nearly parallel to X. L_dir is camera-independent, so the choice cannot move under rotation.
    Fvector L_up = sun::light_up_vector(L_dir);

    Fmatrix mdir_View, mdir_Project;
    mdir_View.build_camera_dir(L_pos, L_dir, L_up);

    //	R_sun.cpp: distance from the camera to the plane through L_pos perpendicular to L_dir. L_pos sits on that
    //	plane by construction (the light's own pull-back, GetSunPosition's mad), so this is a live classify() rather
    //	than the literal constant.
    Fplane light_top_plane;
    light_top_plane.build_unit_normal(L_pos, L_dir);
    const float dist = light_top_plane.classify(Device.vCameraPosition);

    mdir_Project.build_projection_ortho(full, full, 0.1f, dist + full);

    //	R_sun.cpp: the viewport matrix the 4-pixel snap below projects into, and its inverse. Both are affine, so
    //	the Fmatrix::invert(a) 4x3 fast path is exact.
    const u32 smap_px = Target ? Target->SmapCascadeSize(cascade) : 0;
    const float view_dim = float(smap_px);
    Fmatrix m_viewport = sun::shadow_viewport(view_dim);
    Fmatrix m_viewport_inv;
    m_viewport_inv.invert(m_viewport);

    Fmatrix cull_xform, cull_xform_inv;
    cull_xform.mul(mdir_Project, mdir_View);
    cull_xform_inv.invert(cull_xform);

#ifdef _DEBUG
    using t_cuboid = FixedConvexVolume<true>;
#else
    using t_cuboid = FixedConvexVolume<false>;
#endif
    static t_cuboid light_cuboid;
    light_cuboid.view_frustum_rays.clear();
    //	R_sun.cpp render_sun_cascades(): forces reset_chain true on the far cascade for exactly the frames where
    //	need_to_render_sunshafts() holds (r4_rendertarget.cpp: advancedpp, always TRUE on R5, && ps_sunshafts_mode
    //	!= 0 && intensity > 0.0001), then restores it, so the far cascade gets a fresh full-frustum fit instead of
    //	cascade 1's chained remainder on the frames a shaft march reads it. R4 saves/restores a stored per-cascade
    //	flag around the whole call; R5's `reset_chain` is a per-call local, so the restore is implicit: the next
    //	frame recomputes it and gets the chained value again when the predicate is false.
    const bool need_shaft_reset = g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv &&
                                  (0 != ps_sunshafts_mode) && (g_pGamePersistent->Environment().CurrentEnv->m_fSunShaftsIntensity > 0.0001f);
    const bool reset_chain = (0 == cascade) || (need_shaft_reset && (cascade == R5_SMAP_CASCADES - 1));
    //	Census: the far-cascade override is invisible from outside (no per-cascade state to screenshot), so log the
    //	exact frame it fires.
    if (cascade == R5_SMAP_CASCADES - 1)
    {
        static u32 s_shaft_reset_last = 0;
        if (RenderDebug::Enabled() && RenderDebug::Throttled(s_shaft_reset_last, 5000))
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK sun far-cascade: reset_chain %s (need_shaft_reset %s, ps_sunshafts_mode %u)",
                        reset_chain ? "forced (sunshafts)" : "chained",
                        need_shaft_reset ? "yes" : "no", ps_sunshafts_mode);
    }
    {
        //	R_sun.cpp: cascade 0 always reseeds its rays fresh from the camera's view frustum corners (unprojected via
        //	Device.mInvFullTransform, the general perspective inverse device.cpp maintains); cascades 1/2 pick up where
        //	the previous cascade's alignment left off (m_sun_rays[cascade], written by that cascade's own call below).
        if (reset_chain)
            sun::append_view_frustum_rays(Device.mInvFullTransform, light_cuboid.view_frustum_rays);
        else
            light_cuboid.view_frustum_rays = m_sun_rays[cascade];

        light_cuboid.view_ray.P = Device.vCameraPosition;
        light_cuboid.view_ray.D = Device.vCameraDirection;
        light_cuboid.light_ray.P = L_pos;
        light_cuboid.light_ray.D = L_dir;
    }

    //	R_sun.cpp: light-space cuboid corners/side-planes, from this cascade's own (pre-shift) cull_xform_inv.
    sun::load_light_cuboid(light_cuboid, cull_xform_inv);

    //	R_sun.cpp/R_sun_support.h: the alignment, i.e. how far to shift this fixed-size box so it best covers the
    //	view frustum slice (a geometric fit of `reset_chain`, computed above). Static scratch: sun_prepare_xforms
    //	runs every cascade serially and the fit only appends to the vector, so it is cleared here and keeps its
    //	capacity.
    static xr_vector<Fplane> cull_planes;
    cull_planes.clear();
    Fvector lightXZshift;
    light_cuboid.compute_caster_model_fixed(cull_planes, lightXZshift, full, reset_chain);

    if (cascade < R5_SMAP_CASCADES - 1)
        m_sun_rays[cascade + 1] = light_cuboid.view_frustum_rays;

    //	R_sun.cpp: rebuild the view (and cull_xform) from the shifted light position; `translate_light_model` inside
    //	compute_caster_model_fixed already folded the shift into `cull_planes`/`light_ray`, so this rebuild does not
    //	disturb them.
    Fvector cam_shifted = L_pos;
    cam_shifted.add(lightXZshift);
    mdir_View.identity();
    mdir_View.build_camera_dir(cam_shifted, L_dir, L_up);
    cull_xform.identity();
    cull_xform.mul(mdir_Project, mdir_View);
    cull_xform_inv.invert(cull_xform);

    //	R_sun.cpp: the fitted culling frustum (up to 9 planes: 4 light-cuboid sides, up to 4 view-ray edges, 1
    //	near-clip), as R4's cascade dsgraph.traverse culls against; testSphere_dirty handles an arbitrary plane count.
    m_sun_frustum[cascade]._clear();
    for (Fplane& p : cull_planes)
        m_sun_frustum[cascade]._add(p);

    //	R_sun.cpp's 4-pixel viewport snap: it references a world-space point rounded to a coarse (4 m) grid, not the
    //	continuous camera facing, so its result changes only in discrete steps when the camera moves far enough to
    //	cross one, which keeps the rendered box from crawling.
    sun::snap_cull_xform(cull_xform, cull_xform_inv, m_viewport, m_viewport_inv, Device.vCameraPosition, lightXZshift);

    m_sun_xform[cascade] = cull_xform;

    //	ssfx_cascades_delay, R_sun.cpp's schedule: with o.ssfx_core a cascade redraws only once dwFrame passes the
    //	frame it last scheduled, so the far cascades refresh every few frames and keep their map in between. The
    //	decision is made here so the cull fan-out can skip a cascade that will not draw; the commit (m_sun_frame,
    //	m_sun_map_xform) waits for render_scene_smap, where the map is redrawn, so a prepared frame that never draws
    //	leaves the schedule untouched. An invalid frame history (first frame after a reset or level load, return
    //	from a menu) redraws everything, because the maps may have been recreated. The fit above runs every frame
    //	whatever is decided: it chains m_sun_rays from one cascade to the next, as R4's does.
    const bool redraw = !o.ssfx_core || !m_history_valid || Device.dwFrame > m_sun_frame[cascade];
    if (redraw)
        m_sun_redraw_mask |= 1u << cascade;
    //	Receivers sample the map as it was drawn (m_sun_map_xform; R4: X.D.combine = m_sun_savematrix) and
    //	r5_sun_shadow_xform adds R4's receiver-side depth remap and bias on top, as its m_shadow does. m_sun_xform
    //	keeps this frame's fit for the accumulation hull, as R4's cascade.xform does. The remap must never be baked
    //	into m_sun_xform: it also rasterizes rt_smap.

    //	Diagnostic for the cascade-fit stability census (logged by the "VK smap cascade" line): the world point the
    //	final (post-shift, post-snap) cull_xform's clip-space origin maps back to, via one more affine invert
    //	(cull_xform is ortho*view*translate, still affine), so the delta reflects everything that can move the
    //	rendered box, not just the L_pos+lightXZshift term. The delta is against what this cascade held last time
    //	this ran, so the snapshot precedes the overwrite.
    Fmatrix final_inv;
    final_inv.invert(cull_xform);
    Fvector center;
    final_inv.transform(center, Fvector().set(0.f, 0.f, 0.f));
    m_smap_center_delta[cascade] = m_smap_center_prev_valid[cascade]
                                       ? center.distance_to(m_smap_center_prev[cascade])
                                       : 0.f;
    m_smap_center_prev[cascade] = center;
    m_smap_center_prev_valid[cascade] = true;
}

//	The sun cascades' pure-CPU half (cull) is split from their GPU half (replay) so the cull can run
//	concurrently. Shared-state hazards and their handling:
//	 1. TraverseSectors debug globals (g_traverse_dbg_*): moved out of TraverseSectors into R5_TraverseReport;
//	    callers invoke it serially after the join (r5_sectors.cpp).
//	 2. CRender::phase read by rimp_select_sh_static: the cull resolves V->shader->E[SE_R2_SHADOW] directly, which
//	    is what that function returns under PHASE_SMAP, and never reads `phase`.
//	 3. CFrustum::testSAABB/testSphere_dirty take a non-const Fvector&: every call tests a stack copy of
//	    V->vis.sphere.P, never the shared field.
//	 4. r5_vk_demand_touch_pass (non-atomic CTexture::vk_demand_*): runs only in render_scene_smap's serial
//	    replay, never in sun_cascade_collect.
//	 5. render_smap_dynamic (val_pObject, m_smap_tsh, CalculateBones, s_dyn_casters): untouched, stays serial on
//	    the render thread inside each cascade's open scope.
//	 6. g_sun_split_*, s_sun_*_multipass, flora_smap_* and the smap_* totals: the cull accumulates into its own
//	    R5CascadeWork::n and render_scene_smap reduces them serially after the join.
//	 7. build_sun_xform (chains m_sun_rays, m_smap_center_prev, static light_cuboid): sun_prepare_xforms runs it
//	    for c = 0..2 serially before any task is spawned.
//	No RCache or Vulkan call exists on a worker: the cull reads Visuals[], the per-level walk tables,
//	m_sun_frustum/m_sun_xform and Device camera fields, all fixed for the frame, and writes only its own
//	R5CascadeWork.
void CRender::sun_prepare_xforms()
{
    m_sun_redraw_mask = 0;
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
        build_sun_xform(c);
    //	R4's cull_COP, a quantity built for the cascade cull alone (not GetSunPosition()); see render_scene_smap for
    //	why the pullback is 1200 m.
    m_sun_cull_cop = Fvector().mad(Device.vCameraPosition, GetSunDirection(), -1200.f);
    m_sun_xforms_ready = true;
}

bool CRender::walk_tables_ready() const
{
    return m_walk_level == (void*)g_pGameLevel && m_walk_child_begin.size() == Visuals.size() + 1 &&
           m_walk_sector_root.size() == m_sectors.size();
}

void CRender::sun_cull_join()
{
    //	A rain walk nothing claimed ends here too: level unload calls this before it frees Visuals[].
    r5_rain_walk_state.join();
    if (!m_sun_cull_pending)
        return;
    {
        PROF_EVENT("R5::SunCullJoin", PROF_CAT(Wait));
        m_smap_tasks.wait();
    }
    m_sun_cull_pending = false;
    m_sun_cull_collected = true;
}

void CRender::sun_cull_begin()
{
    //	The rain map's walk starts at the same point, sun or no sun: it reads what the cascade culls read, over a
    //	shorter window.
    r5_rain_walk_begin(*this);
    m_sun_cull_pending = false;
    m_sun_cull_collected = false;
    m_sun_xforms_ready = false;
    //	Same gates render_scene_smap opens with: nothing is spawned for a frame that will record no cascade work.
    if (!m_bSUN)
        return;
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
        if (!r5_rt_has_image(Target->rt_smap[c]))
            return; // render_scene_smap terminates on this, nothing to prepare
    sun_prepare_xforms();
    //	A cascade that keeps its map this frame has nothing to collect.
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
    {
        if (m_sun_redraw_mask & (1u << c))
            m_smap_tasks.run([this, c]()
                             {
                                 sun_cascade_collect(c, m_sun_work[c]);
                             });
    }
    //	Nothing was spawned when every cascade keeps its map, so there is nothing to join.
    m_sun_cull_pending = 0 != m_sun_redraw_mask;
}

void CRender::sun_cascade_collect(u32 c, R5CascadeWork& W) const
{
    PROF_EVENT("R5::SunCascadeCollect", PROF_CAT(Visibility));
    W.n = R5CascadeWork::Counters{};
    W.draws.clear();
    W.cand.clear();
    W.sectors_visited_cb = 0;
    W.trav = SectorTraverseStats{};
    W.frustums.reset(m_sectors.size());

    //	Per-cascade sector traversal from pOutdoorSector with clipped frustums (R_sun.cpp's dsgraph.traverse),
    //	options 0; see collect_sun_cascade's comment above its call for the vBase/xform choice.
    struct VisitCount
    {
        u32* count;
        void on_sector(CSector_R5*)
        {
            ++*count;
        }
    } visit_count{&W.sectors_visited_cb};
    TraverseSectors(pOutdoorSector, m_sun_frustum[c], m_sun_cull_cop, m_sun_xform[c],
                    xr_make_delegate(&visit_count, &VisitCount::on_sector), &W.trav, 0, nullptr, &W.frustums);

    const u32 castable_total = u32(m_sun_castable.size());

    //	Hierarchical walk: reached sector roots, per-node frustum with mask propagation, no HOM. Walk order is
    //	enough: the admission loop below only accumulates counters and emits one R5SunDraw per (visual, pass), and
    //	the replay sort at the end of this function is total over that pair, so the draw list is the same for any
    //	candidate order. The per-level tables are rebuilt before the cull starts, so they are unready only for a
    //	level with no visuals. rs_render_statics empties the walk, as R4's gate does for every shadow graph.
    if (walk_tables_ready() && psDeviceFlags.test(rsDrawStatic))
    {
        W.scratch.begin(Visuals.size());
        R5StaticWalk walk{Visuals, m_walk_child_begin, m_walk_children, W.scratch, W.cand, true, nullptr,
                          Device.vCameraPosition};
        walk.run(W.frustums, m_walk_sector_root);

        //	The hierarchical walk prunes whole subtrees, so there is no per-reason reject split: `considered` is every
        //	castable, and everything the walk did not admit reads as frustum-culled.
        W.n.considered = castable_total;
        W.n.frustum_culled = castable_total - _min(castable_total, u32(W.cand.size()));
        for (u32 vi : W.cand)
        {
            const dxRender_Visual* V = Visuals[vi];
            if (MT_TREE_ST == V->Type || MT_TREE_PM == V->Type)
                ++W.n.flora_considered;
        }
    }

    //	Admission resolve over the walk's output (r_dsgraph_insert_static's SSA gate, element select, pass bound), with
    //	the shadow element taken directly.
    for (u32 vi : W.cand)
    {
        dxRender_Visual* V = Visuals[vi];
        const bool is_flora = (MT_TREE_ST == V->Type || MT_TREE_PM == V->Type);
        //	Distance from the camera, not the light: it is what the element selector means by distance, and the shadow
        //	arm ignores it anyway.
        const float distSQ = Device.vCameraPosition.distance_to_sqr(V->vis.sphere.P) + EPS;
        const float ssa = V->vis.sphere.R * V->vis.sphere.R / distSQ;

        if (r5_ssa_discard_static(V, ssa))
        {
            ++W.n.ssa_rejected;
            if (is_flora)
                ++W.n.flora_ssa;
            continue;
        }

        ShaderElement* E = V->shader->E[SE_R2_SHADOW]._get();
        //	R4's shadow graphs admit priority 0 alone (see r5_smap_static_cull's pass contract)
        if (!E || !r5_deferred_priority(*E))
        {
            if (is_flora)
                ++W.n.flora_no_element;
            continue;
        }
        if (is_flora)
            ++W.n.flora_admitted;

        //	R4 renders its priority-0 shadow bucket through the same per-pass graph as the scene, so a multi-pass element
        //	draws every pass; a strict-B2F leaf is the exception: one pass, reached through set_Element's default pass
        //	argument (r_dsgraph_render_sorted). Null passes are skipped at replay: set_Element early-returns and the draw
        //	would go out with stale state. A passless element yields a zero bound.
        const u32 passes = E->passes.empty() ? 0u : (E->flags.bStrictB2F ? 1u : u32(E->passes.size()));
        const float LOD = calcLOD(ssa, V->vis.sphere.R);
        //	One entry per non-null pass (see R5SunDraw). geom only feeds the replay-order comparator below; null for
        //	types the grouped replay never queues.
        const SGeometry* geom = (MT_NORMAL == V->Type || MT_PROGRESSIVE == V->Type) ? r5_mdi_rm_geom(V)._get() : nullptr;
        for (u32 iPass = 0; iPass < passes; ++iPass)
        {
            SPass* pass = E->passes[iPass]._get();
            if (!pass)
                continue;
            W.draws.push_back({V, E, pass, geom, ssa, LOD, iPass, vi});
        }
    }

    //	Replay order, total so the inline cull and a worker produce the same list: by (pass, geometry) so each pair
    //	is one contiguous group; the shadow passes are depth-only and order-independent (see R5MdiReplay).
    std::sort(W.draws.begin(), W.draws.end(),
              [](const R5SunDraw& a, const R5SunDraw& b)
              {
                  if (a.pass != b.pass)
                      return a.pass < b.pass;
                  if (a.geom != b.geom)
                      return a.geom < b.geom;
                  if (a.vi != b.vi)
                      return a.vi < b.vi;
                  return a.iPass < b.iPass;
              });
}

namespace
{
    //	The sun pass's counters that are also reported per cascade: a cascade's share is the difference from the copy
    //	taken as it started.
    struct SunCascadeCounts
    {
        u32 considered = 0;
        u32 frustum_culled = 0;
        u32 ssa_rejected = 0;
        u32 draws = 0;
        u32 dyn_considered = 0;
        u32 detail_cascades = 0;
        u32 tsh_draws = 0;
    };

    //	Everything one render_scene_smap call counts over its cascades.
    struct SunSmapStats
    {
        SunCascadeCounts n;
        //	Static population census, this walk's half (see report_sun_smap's census line for the
        //	rationale). Reset every call like the counters above.
        u32 static_ssa_hist[8] = {};
        u32 static_lod_hist[4] = {};
        //	Sun-cascade flora census (report in report_sun_smap), separate from render_scene_static's own flora_*
        //	counters: this walk is a different admission path (m_sun_castable) that also calls V->Render(LOD) on every
        //	admitted MT_TREE_ST/MT_TREE_PM caster, incrementing the same RCache.stat.shadow.s_flora accumulator the rs_stats
        //	FLORA line reads, once per sun cascade a tree is admitted into. Summed across all cascades one call runs,
        //	not reset per cascade, so the printed totals are this frame's whole-sun-pass flora contribution.
        u32 flora_considered = 0;
        u32 flora_admitted = 0;
        u32 flora_rej_ssa = 0;
        u32 flora_rej_no_element = 0;
    };

    //	The cascades are written back to back and nothing reads any of them until render_scene_smap's loop is over: the
    //	minmax reduction, the sun accumulation, the volumetric pass and the composite all run after that function. So
    //	every redrawn cascade is moved to attachment layout in the barrier of the first cascade's open, none is
    //	handed back between cascades, and one barrier after the last returns them to shader-read. Each is cleared in
    //	full by phase_smap_begin, which lets the incoming barrier discard the old contents. A cascade that keeps its
    //	map is not part of the run and is not touched.
    bool arm_sun_depth_run(CRender& R)
    {
        static_assert(R5_SMAP_CASCADES <= VK_RenderTargets::k_run_max, "sun cascades must fit one depth run");
        const bool depth_run = FrameLoopVK.m_frame_valid && 0 != R.m_sun_redraw_mask;
        if (depth_run)
        {
            VkImageView run[R5_SMAP_CASCADES];
            u32 run_count = 0;
            for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
                if (R.m_sun_redraw_mask & (1u << c))
                    run[run_count++] = (VkImageView)R.Target->rt_smap[c]->pZRT;
            RenderScopeVK.ArmDepthRun(run, run_count);
        }
        return depth_run;
    }

    //	Opens cascade c's scope on its cleared map under the sun's matrices.
    void begin_sun_cascade(CRender& R, u32 c)
    {
        //	Commit the schedule and the xform this map is about to be drawn with.
        R.m_sun_map_xform[c] = R.m_sun_xform[c];
        if (R.o.ssfx_core)
            R.m_sun_frame[c] = u32(Device.dwFrame + ps_ssfx_sun_delay[c]);
        //	Per-cascade depth-clear scope open (armed, not necessarily consumed; see the comment below) plus the three
        //	xform uploads.
        R.Target->phase_smap_begin(c);
        //	Open the scope now, not at the first draw: a cascade whose walks draw nothing (routine for cascade 2 in heavy
        //	scenes) would never consume the staged clear. The composite samples this map unconditionally and would read
        //	the previous frame's depth, and the armed clear flags would survive to whatever scope opened next. The load
        //	op does the work; no draw is required. R4 clears its smap surface unconditionally per cascade for the same
        //	reason.
        RCache.set_RT_apply();
        RCache.set_xform_world(Fidentity);
        RCache.set_xform_view(Fidentity);
        RCache.set_xform_project(R.m_sun_xform[c]);
    }

    //	Cascade c's static casters: the worker's cull when one ran, else culled here. Adds what the cull counted to S.
    const R5CascadeWork& collect_sun_cascade(CRender& R, u32 c, const Fvector& sun_cull_cop, SunSmapStats& S)
    {
        //	Per-cascade portal traversal from pOutdoorSector with clipped frustums (R_sun.cpp's
        //	`dsgraph.traverse(pOutdoorSector, cascade.cull_frustum, cascade.cull_COP, cascade.cull_xform)`) plus
        //	the static caster cull and resolve: all of it is sun_cascade_collect, pure CPU. vBase/mFullXFORM are
        //	sun_cull_cop (not GetSunPosition(); see render_scene_smap)/m_sun_xform[c], R4's cull_COP/cull_xform counterparts;
        //	options=0 as the sun cascade graph is constructed: no HOM/SSA/FADE for the sun walk. A sector reached by the camera's
        //	portal walk is not necessarily reached by the sun's (different seed, different frustum), so each cascade
        //	carries its own R5_SectorFrustums. Either a worker already produced W (spawned at render_scene_static,
        //	joined at the top of render_scene_smap) or it runs inline right here: the same function, so both modes produce
        //	identical caster lists.
        R5CascadeWork& W = R.m_sun_work[c];
        if (!R.m_sun_cull_collected)
            R.sun_cascade_collect(c, W);
        const SectorTraverseStats& sun_walk_stats = W.trav;
        const u32 sun_sectors_reached = W.sectors_visited_cb;

        //	Serial reduction of everything the cull counted.
        S.n.considered += W.n.considered;
        S.n.frustum_culled += W.n.frustum_culled;
        S.n.ssa_rejected += W.n.ssa_rejected;
        S.flora_considered += W.n.flora_considered;
        S.flora_admitted += W.n.flora_admitted;
        S.flora_rej_ssa += W.n.flora_ssa;
        S.flora_rej_no_element += W.n.flora_no_element;
        if (RenderDebug::Enabled())
        {
            R5_TraverseReport(R.pOutdoorSector, sun_cull_cop, 0, sun_walk_stats);
            //	Throttle keyed per cascade: one function-scope static shared by the three cascade iterations of a frame
            //	would let cascade 0 (always first) consume the 10 s window, so cascades 1 and 2 would never print.
            static u32 s_sun_sector_last[R5_SMAP_CASCADES] = {};
            if (RenderDebug::Throttled(s_sun_sector_last[c], 10000))
                RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK sun sectors: cascade %u seed %p reached %u (visitor %u), "
                                                                                                            "portals clipped %u, depth %u",
                            c, R.pOutdoorSector, sun_walk_stats.sectors_visited, sun_sectors_reached,
                            sun_walk_stats.portals_clipped, sun_walk_stats.max_depth);
        }
        return W;
    }

    //	Replays cascade c's static casters into the open scope.
    void draw_sun_cascade_static(CRender& R, const R5CascadeWork& W, SunSmapStats& S)
    {
        //	Serial replay of the cascade's cull output: every RCache/Vulkan call, the demand stamp and each V->Render
        //	stay on the render thread, in the cascade's open scope. Grouped submission (see R5MdiReplay).
        R5MdiReplay replay;
        R5SmapRun run;
        //	W.draws holds one entry per (visual, pass), so every counter below is incremented once per logical draw.
        for (const R5SunDraw& D : W.draws)
        {
            const bool is_flora = (MT_TREE_ST == D.V->Type || MT_TREE_PM == D.V->Type);
            //	Static population census: FTreeVisual_ST/PM::Render (shared FTreeVisual.cpp) increments s_flora, not
            //	s_static, so a flora caster must not count toward the STATIC bucket census.
            if (!is_flora)
            {
                const u32 hist_ssa_b = r5_ssa_bucket(D.ssa, r_ssaDISCARD);
                const u32 hist_lod_b = u32(clampr(D.LOD, 0.f, 0.9999f) * 4.f);
                ++S.static_ssa_hist[hist_ssa_b];
                ++S.static_lod_hist[hist_lod_b];
            }
            //	Sun-cascade static shadow caster: an admitted draw sampling D.pass->T like any other (e.g. an alpha-test
            //	foliage shader's diffuse texture), touched like the colour-pass static walk. Real ssa, no HUD/forced flag.
            //	Stamped once per pass run (R5SmapRun), flushed after the loop.
            run.demand(D.pass, D.ssa, r5_vk_demand_flags_for(D.V, D.E));
            if (!replay.queue(D.V, D.E, D.iPass, D.LOD))
            {
                run.bind_direct(D.E, D.iPass);
                R.set_LOD(D.LOD);
                D.V->Render(RCache, D.LOD, RImplementation.phase);
            }
            else
                run.queued();
            //	The mask publish is at the cascade's tail in render_scene_smap (after the detail draw): a bit must reflect the
            //	whole cascade's completion, not that one draw landed.
            ++S.n.draws;
        }
        run.flush_demand();
        //	Submit the open group before anything else touches RCache (the dynamic walk that follows, the next cascade's
        //	xforms/scope).
        replay.finish();
    }

    //	Strict-B2F dynamic sun casters, drained here as R4 does: R_sun.cpp sets `transluent = TRUE`, calls
    //	phase_smap_direct_tsh, then draws r_dsgraph_render_sorted (the strict-sorted bucket) under the translucent
    //	draw state. Sorted back to front as that call sorts, by the same bounding-sphere-centre distance
    //	render_scene_forward's strict-B2F tail uses, captured as distSQ at collect time in add_Dynamic.
    //	apply_object/apply_lmaterial mirror add_Dynamic's immediate opaque-draw
    //	sequence rather than being skipped as inert for SE_R2_SHADOW's colour-write-disabled aref pass, so this draw
    //	stays structurally identical to its sibling. Drained before the grass/detail draw (as in R4's
    //	R_sun.cpp): the grass gate needs this walk's actual tsh_draws count, not m_smap_tsh's pre-drain
    //	occupancy, because an entry whose every pass is null collects but never draws. The two draws land in the
    //	same depth target and are order-independent.
    void draw_sun_cascade_translucent(CRender& R, u32& tsh_draws)
    {
        if (!R.m_smap_tsh.empty())
        {
            std::sort(R.m_smap_tsh.begin(), R.m_smap_tsh.end(),
                      [](const CRender::SmapTshEntry& a, const CRender::SmapTshEntry& b)
                      {
                          return a.distSQ > b.distSQ;
                      });
            for (const CRender::SmapTshEntry& t : R.m_smap_tsh)
            {
                //	Pass 0 alone, set_Element's default in r_dsgraph_render_sorted
                if (t.e->passes.empty() || t.e->passes[0] == nullptr)
                    continue;
                RCache.set_xform_world(t.xform);
                RCache.set_Element(t.e);
                R.apply_object(RCache, t.robj);
                RCache.apply_lmaterial();
                const float ssa = t.v->vis.sphere.R * t.v->vis.sphere.R / (t.distSQ + EPS);
                const float LOD = calcLOD(ssa, t.v->vis.sphere.R);
                R.set_LOD(LOD);
                //	Translucent sun-cascade shadow caster: same reasoning as draw_sun_cascade_static's opaque loop. Stamped
                //	right before Render() below.
                r5_vk_demand_touch_pass(t.e->passes[0]._get(), ssa,
                                        r5_vk_demand_flags_for(t.v, t.e), EVkDemandPath::SmapCasterTsh);
                t.v->Render(RCache, LOD, RImplementation.phase);
                ++tsh_draws;
            }
        }
        R.m_smap_tsh.clear();
    }

    //	Grass/detail sun-cascade shadows. R4 reference: R_sun.cpp sets fade_distance = dm_fade*dm_fade*
    //	ps_ssfx_grass_shadows.y (the same formula for every cascade), gates on rsGrassShadow and `cascade_ind <
    //	ps_ssfx_grass_shadows.x`, and draws through Details->Render(), but only inside
    //	`if (bDeffered_Shadows || bForward_Shadows)`: R4 never draws grass shadows into a cascade with zero queued
    //	static/dynamic/translucent casters. `cascade_has_casters` reproduces that condition: whether this cascade's
    //	static, dynamic opaque or translucent draw count moved. r2_sun_details is not this gate (it is set but never
    //	read); the real gates are r__enable_grass_shadow (rsGrassShadow) and rs_detail (rsDetails).
    //
    //	This calls Details->hw_Render(nullptr) directly rather than R4's Details->Render() wrapper, as
    //	r5_render_spot_smap_detail does for its PHASE_SMAP draw: Render() folds in the beauty-pass-only wind-swing blend
    //	flag toggle, and hw_Render(nullptr) keeps both PHASE_SMAP call sites identical. Cull state is unaffected: Render()'s
    //	set_CullMode(CULL_NONE)/CULL_CCW bracket (DetailManager.cpp) is redundant with r5_detail_manager_vs.cpp's
    //	hw_Render, which sets both itself. Render()'s `psDeviceFlags.is(rsDetails)` gate is bypassed too, so it is
    //	re-opened explicitly below.
    //
    //	No light_position/light_range: the sun is directional and R4 touches neither for its sun call, only
    //	fade_distance. light_position is never initialised before the first light pass, so the PHASE_SMAP range reject in
    //	r5_detail_manager_vs.cpp (`distance_to_sqr(light_position) >= _sqr(light_range)`) must not run for this call; it
    //	runs only when fade_distance is -1, which every light pass sets and this call does not (the formula below is never
    //	negative: the console clamps ps_ssfx_grass_shadows.y to 0..1). fade_distance is saved/restored around the call,
    //	as in r5_render_spot_smap_detail.
    void draw_sun_cascade_grass(CRender& R, u32 c, bool cascade_has_casters, u32& detail_cascades)
    {
        if (cascade_has_casters && R.has_details() &&
            psDeviceFlags.is(rsDetails) && psDeviceFlags2.test(rsGrassShadow) &&
            c < ps_ssfx_grass_shadows.x)
        {
            const float saved_fade = R.Details->fade_distance;
            R.Details->fade_distance = dm_fade * dm_fade * ps_ssfx_grass_shadows.y;
            R.Details->hw_Render(nullptr);
            R.Details->fade_distance = saved_fade;
            ++detail_cascades;
        }
    }

    //	The per-cascade line itself (-dxdebug only, throttled like every other diagnostic here). It doubles as the
    //	shadow-lag instrument: `centre delta` is build_sun_xform's frame-to-frame movement of this cascade's
    //	texel-snapped box centre (world units). A steady non-zero delta while the camera holds still means the
    //	cascade re-fit is crawling; a delta that moves only when the camera does is the expected texel snap.
    void report_sun_cascade(const CRender& R, u32 c, const SunCascadeCounts& now, const SunCascadeCounts& before,
                            u32 dyn_draws)
    {
        static u32 s_cascade_last[R5_SMAP_CASCADES] = {};
        if (RenderDebug::Enabled() && RenderDebug::Throttled(s_cascade_last[c], 1000))
        {
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK smap cascade %u/%u: %u considered, %u culled, %u ssa-rej, %u draws | "
                                                                                                        "dyn %u considered, %u draws | detail %s | tsh %u draws | "
                                                                                                        "active %s | centre delta %.4f",
                        c, (u32)R5_SMAP_CASCADES - 1,
                        now.considered - before.considered,
                        now.frustum_culled - before.frustum_culled,
                        now.ssa_rejected - before.ssa_rejected,
                        now.draws - before.draws,
                        now.dyn_considered - before.dyn_considered,
                        dyn_draws,
                        (now.detail_cascades != before.detail_cascades) ? "yes" : "no",
                        now.tsh_draws - before.tsh_draws,
                        (R.m_smap_active_mask & (1u << c)) ? "yes" : "no",
                        R.m_smap_center_delta[c]);
        }
    }

    //	Wall-clock throttled like every other diagnostic here. Reports this pass's own cost so its share of the
    //	frame is attributable; the scene-walk instrument times both walks together and cannot separate them.
    void report_sun_smap(const CRender& R, CTimer& smap_t, const SunSmapStats& S)
    {
        static CTimer smap_report;
        static bool smap_report_armed = false;
        if (RenderDebug::Enabled() && (!smap_report_armed || smap_report.GetElapsed_sec() > 1.0f))
        {
            smap_report_armed = true;
            smap_report.Start();
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK smap: %.2f ms | %u cascades | %u considered, %u frustum-culled, %u ssa-rej, %u draws | dyn %u considered, %u draws | detail %u cascades | tsh %u draws | %u/%u/%u",
                        smap_t.GetElapsed_ms_f(), (u32)R5_SMAP_CASCADES, S.n.considered,
                        S.n.frustum_culled, S.n.ssa_rejected, S.n.draws, S.n.dyn_considered, R.m_smap_dyn_draws,
                        S.n.detail_cascades, S.n.tsh_draws, R.Target->SmapCascadeSize(0), R.Target->SmapCascadeSize(1),
                        R.Target->SmapCascadeSize(2));
            //	Sun-cascade flora census, distinct from render_scene_static's 'VK flora:' line: this is one of three
            //	admission paths (the camera walk, the sun cascades, the spot/point/rain walk) that feed the same
            //	s_flora accumulator the rs_stats FLORA line reads (V->Render(LOD), shared FTreeVisual.cpp),
            //	so none is the flora total alone. All cascades this frame are summed into one line.
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK flora sun-smap: %u considered, %u admitted | rejected - %u "
                                                                                                        "ssa-discard, %u no-element (summed over %u cascades)",
                        S.flora_considered, S.flora_admitted, S.flora_rej_ssa,
                        S.flora_rej_no_element, (u32)R5_SMAP_CASCADES);
            //	Same static population census as render_scene_static's 'VK static census:' line (r5_ssa_bucket, same bucket
            //	edges and lod quartiles), for the other of the two independently implemented static-admission paths that
            //	feed rs_stats' STATIC counter (RCache.stat.shadow.s_static): draw_sun_cascade_static's loop, gated by
            //	its own per-cascade frustum+SSA-fade test (r_dsgraph_insert_static), never the G-buffer walk's HOM/portal
            //	machinery. Two separately ported admission tests feeding one counter is the leading candidate for a VK-only
            //	population-mix shift; comparing this line's bucket shape with the G-buffer line's, frame to frame, confirms or
            //	rules it out.
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK static census (sun smap): ssa-buckets(doubling from "
                                                                                                        "r_ssaDISCARD) %u %u %u %u %u %u %u %u | lod-quartiles [0-.25) %u "
                                                                                                        "[.25-.5) %u [.5-.75) %u [.75-1] %u",
                        S.static_ssa_hist[0], S.static_ssa_hist[1], S.static_ssa_hist[2],
                        S.static_ssa_hist[3], S.static_ssa_hist[4], S.static_ssa_hist[5],
                        S.static_ssa_hist[6], S.static_ssa_hist[7], S.static_lod_hist[0],
                        S.static_lod_hist[1], S.static_lod_hist[2], S.static_lod_hist[3]);
        }
    }
} // namespace

//	Depth-only walk from the sun. rimp_select_sh_static returns SE_R2_SHADOW for any phase that is not
//	PHASE_NORMAL, so the only changes are the camera and the target.
void CRender::render_scene_smap()
{
    //	The cascade culls may have been running since render_scene_static (sun_cull_begin). Always joined first,
    //	ahead of every early return, so a worker never outlives the frame that spawned it. The wait (normally zero:
    //	the culls overlap the camera walk) is charged to this pass.
    sun_cull_join();

    //	R2_sun 0 (or any other reason IsSun() reads false this frame) must record no cascade work. The sun accumulation
    //	and phase_volumetric_sun gate on m_bSUN themselves; m_smap_active_mask only feeds log lines and is cleared so they
    //	do not name a stale cascade. The schedule restarts too: when the sun comes back every cascade must redraw,
    //	because the maps held whatever they held before it went off.
    if (!m_bSUN)
    {
        m_smap_active_mask = 0;
        for (u32& f : m_sun_frame)
            f = 0;
        return;
    }
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
    {
        if (!r5_rt_has_image(Target->rt_smap[c]))
            Debug.do_exit(make_string("VK sun shadow cascade %u target unavailable - required map has no recovery path.", c));
    }

    CTimer smap_t;
    if (RenderDebug::Enabled())
        smap_t.Start();
    //	R5P_smap is fed from smap_t, not from an R5_PHASE scope, so the GPU timer is told here.
    VK_GpuPhaseScope gpu_phase(R5P_smap, r5_phase_wname(R5P_smap));
    //	And on the profiler's "Vulkan Graphics" timeline, independently of -dxdebug / gpu_timeline.
    R5ProfPhase prof_phase(R5P_smap);
    if (RenderDebug::MarkersEnabled())
        r5_phase_marker(R5P_smap);
    SunSmapStats stats;
    m_smap_dyn_draws = 0;

    const R5SmapPhaseScope smap_phase(*this);

    //	R4's per-cascade portal walk (R_sun.cpp's `dsgraph.traverse(pOutdoorSector, cascade.cull_frustum,
    //	cascade.cull_COP, cascade.cull_xform)`) seeds vBase with `cull_COP` = `cull_COP.mad(Device.vCameraPosition,
    //	fuckingsun->direction, -tweak_COP_initial_offs)`, tweak_COP_initial_offs = 1200.f: a quantity built for this
    //	cull test alone, computed fresh every render_forward call. It is not GetSunPosition()/L_pos
    //	(`fuckingsun->position`, Light_DB.cpp's AP/OP, pulled back only 500 m for the light's own basis/xform math).
    //	Using GetSunPosition() here would make R5's portal-derived cascade frustums wider than R4's 1200 m cone,
    //	admitting geometry behind portals R4's narrower cone rejects (fail-open, an unforced divergence).
    //	GetSunDirection() reproduces fuckingsun->direction; only the pullback distance differs, hence a separate
    //	mad rather than a shared helper. Computed by sun_prepare_xforms (build_sun_xform for all cascades, serially,
    //	before any cull runs), at render_scene_static's sun_cull_begin or right here when nothing was spawned.
    if (!m_sun_xforms_ready)
        sun_prepare_xforms();
    m_sun_xforms_ready = false;
    const Fvector sun_cull_cop = m_sun_cull_cop;

    //	Assume nothing until a draw has landed, for every cascade that redraws. The scope's clear is consumed by the
    //	first draw, so a pass that draws nothing leaves rt_smap holding undefined depth, and depth reading as 0
    //	shadows every pixel in the world (the trap rt_Distort had). A cascade that keeps its map keeps its published
    //	bit: the map is unchanged.
    m_smap_active_mask &= ~m_sun_redraw_mask;

    const bool depth_run = arm_sun_depth_run(*this);

    //	Near to far. Each cascade is its own square box and its own map, so the near one spends all 2048 texels on
    //	40 m instead of 160; one cascade over the full range is 7.8 cm per texel everywhere, which read as blocky.
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
    {
        //	Keeps its map, saved xform and published bit: no clear, no collect, no draws.
        if (!(m_sun_redraw_mask & (1u << c)))
            continue;
        const u32 cascade_overflow_before = ConstantRingVK.overflows_total;
        begin_sun_cascade(*this, c);

        //	Per-cascade instrumentation base. stats.n accumulates across all three cascades; this cascade's share is its
        //	value in the throttled report line against this copy.
        const SunCascadeCounts before = stats.n;

        const R5CascadeWork& W = collect_sun_cascade(*this, c, sun_cull_cop, stats);
        draw_sun_cascade_static(*this, W, stats);

        //	Actor, NPCs, mutants, physics props. R4 collects them into the same cascade graph the statics go into
        //	(r__dsgraph_render.cpp r_dsgraph_capture_dynamic, called by R_sun.cpp render_sun_cascade's
        //	`dsgraph.r_dsgraph_capture(false, true)`), so this runs inside the cascade's open scope under the
        //	cascade's own matrices, as the static walk above does.
        const u32 dyn_draws_before = m_smap_dyn_draws;
        //	Armed only for this call; see r5.h's m_smap_tsh_collect declaration for why spot/point smap must not inherit it.
        m_smap_tsh_collect = true;
        render_smap_dynamic(c, stats.n.dyn_considered);
        m_smap_tsh_collect = false;

        draw_sun_cascade_translucent(*this, stats.n.tsh_draws);

        const bool cascade_has_casters = (stats.n.draws != before.draws) ||
                                         (m_smap_dyn_draws != dyn_draws_before) || (stats.n.tsh_draws != before.tsh_draws);
        draw_sun_cascade_grass(*this, c, cascade_has_casters, stats.n.detail_cascades);

        //	Every sun caster stage above uses the ring's real primary/spill path. A genuine allocation failure makes this
        //	required cascade unusable; terminate before publishing an active bit for a partial map.
        if (ConstantRingVK.overflows_total != cascade_overflow_before)
            Debug.do_exit(make_string("VK sun shadow cascade %u lost a caster to a genuine constant-ring allocation failure - no recovery path.",
                                      c));
        if (cascade_has_casters)
            m_smap_active_mask |= (1 << c);
        report_sun_cascade(*this, c, stats.n, before, m_smap_dyn_draws - dyn_draws_before);
    }

    //	Closes the last cascade's scope and returns every cascade of the run to shader-read. The raw End bypassed
    //	RCache, so its staged set (the last cascade as depth) is dropped and the next set_RT_apply opens for real.
    if (depth_run)
    {
        RenderScopeVK.FinishDepthRun(FrameLoopVK.current().cmd);
        RCache.invalidate_RT();
    }

    m_sun_cull_collected = false;

    report_sun_smap(*this, smap_t, stats);
}

//	The dynamic half of the sun walk: actor, NPCs, mutants, physics props. R4's shape where R5 has the same part:
//	the caster set is a spatial frustum query with the same type mask R4's cascade graph carries (r_sun_cascades.h
//	builds the sun cascade graph with doptions `STYPE_RENDERABLE + STYPE_RENDERABLESHADOW`, and r_dsgraph_capture_dynamic feeds
//	that as `i_doptions` into `g_SpatialSpace->q_frustum`); the class gate is R4's (r_dsgraph_capture_dynamic wraps
//	the query in `if (psDeviceFlags.test(rsDrawDynamic))`); the per-object test is the cascade frustum against the
//	spatial sphere, R4's `frustum.testSphere_dirty(spatial->spatial.sphere.P,...R)`; the draw goes through
//	renderable_Render, not a private walk, because that call is where the game decides what a dynamic object
//	contributes to a shadow pass. CActor::renderable_Render branches on `DM->get_phase() == IRender_interface::PHASE_NORMAL` and takes
//	the AllowActorShadow arm otherwise, which puts the first-person player's body, active item and attachments in
//	the map; its own gate is `ps_actor_shadow_flags.test(1)` (the `r__actor_shadow` cvar) plus `get_generation()
//	== GENERATION_R2`, and R5 reports R2 and a non-9.0 dx level, so the arm fires here with no renderer-side flag.
//	Nothing about the player is special-cased below. HOM is deliberately not consulted: R4 gates its HOM test on
//	`i_mask[fl_normal]`, and the cascade graph's mask has fl_normal FALSE ({true,false,false,false,true,false,false}
//	in r_sun_cascades.h); an occluder between the camera and a caster says nothing about the sun.
//
//	smap_leak_rebind: see the header declaration. A 3x-shared extraction of the render-scope-leak rebind.
void CRender::smap_leak_rebind(ID3DDepthStencilView* zb, const Fmatrix& xform)
{
    RCache.set_RT(nullptr, 0);
    RCache.set_RT(nullptr, 1);
    RCache.set_RT(nullptr, 2);
    RCache.set_RT(nullptr, 3);
    RCache.set_ZB(zb);
    RCache.set_RT_apply();
    RCache.set_xform_world(Fidentity);
    RCache.set_xform_view(Fidentity);
    RCache.set_xform_project(xform);
}

void CRender::render_smap_dynamic(u32 cascade, u32& considered)
{
    //	R4: `if (psDeviceFlags.test(rsDrawDynamic))` guards the whole dynamic capture (r__dsgraph_render.cpp,
    //	r_dsgraph_capture_dynamic).
    if (!g_SpatialSpace || !psDeviceFlags.test(rsDrawDynamic))
        return;

    //	Retained scratch (m_smap_dyn_casters, r5.h) instead of a fresh local: always empty on entry, since every
    //	return past this point clears it, so only capacity, never a reference, survives across calls.
    g_SpatialSpace->q_frustum(m_smap_dyn_casters, ISpatial_DB::O_ORDERED,
                              STYPE_RENDERABLE | STYPE_RENDERABLESHADOW,
                              m_sun_frustum[cascade]);

    for (ISpatialShared& s : m_smap_dyn_casters)
    {
        ++considered;
        IRenderable* r = s->dcast_Renderable();
        if (!r)
            continue;

        //	Scope-integrity fence. Game code runs inside renderable_Render, and a renderable that switches the render
        //	scope mid-cascade would send every later caster's depth into whatever it bound, under this cascade's sun
        //	matrices. Nothing in the vanilla set does it (the fence has never fired), but the cost is one integer compare
        //	per caster and the failure is silent. Rebinds without the staged clear: a re-begin would wipe the casters
        //	already drawn.
        const u32 gen_before = RenderScopeVK.Generation();
        set_Object(r);
        //	Add_Dynamic draws on the spot and is phase-aware: it returns SE_R2_SHADOW off PHASE_NORMAL
        //	(rimp_select_sh_dynamic) and skips the scene-only bookkeeping while this phase is set.
        r->renderable_Render_safed(this);
        set_Object();
        if (RenderScopeVK.Generation() != gen_before)
        {
            static u32 s_leak_last = 0;
            if (RenderDebug::Throttled(s_leak_last, 1000))
            {
                CObject* obj = s->dcast_CObject();
                RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK smap leak: renderable '%s' switched the render scope inside cascade %u - rebinding",
                            obj ? obj->cName().c_str() : "?", cascade);
            }
            smap_leak_rebind(Target->rt_smap[cascade]->pZRT, m_sun_xform[cascade]);
        }
    }

    //	The spatial share-count is the only lock holding these alive; same release render_scene_dynamic does.
    m_smap_dyn_casters.clear();
}
