// r5_smap_static.cpp : the static casters of the rain and local-light shadow maps: admission, the sector-scoped
// gather, replay order, the local lights' prefetch jobs and their per-light caster cache.

#include "stdafx.h"
#include "r5_smap_internal.h"

//	Sorts one static caster list in place to (SPass*, SGeometry*, old index), the grouped replay's order: total,
//	so a walk gives the same list on a worker and inline. The keys and the permutation go through per-thread
//	scratch (grown to the largest list that thread has sorted, copied back so the list's own buffer is kept), so
//	nothing allocates after warm-up.
struct R5MdiSortKey
{
    SPass* p;
    const SGeometry* g;
    u32 idx;
};
static void r5_static_cache_resort(xr_vector<CachedStaticCasterDraw>& cache)
{
    static thread_local xr_vector<R5MdiSortKey> keys;
    static thread_local xr_vector<CachedStaticCasterDraw> permuted;
    const u32 n = u32(cache.size());
    keys.clear();
    for (u32 i = 0; i < n; ++i)
    {
        const CachedStaticCasterDraw& D = cache[i];
        const u32 t = D.V->Type;
        const SGeometry* g = (MT_NORMAL == t || MT_PROGRESSIVE == t) ? r5_mdi_rm_geom(D.V)._get() : nullptr;
        keys.push_back({D.E->passes[D.iPass]._get(), g, i});
    }
    std::sort(keys.begin(), keys.end(),
              [](const R5MdiSortKey& a, const R5MdiSortKey& b)
              {
                  if (a.p != b.p)
                      return a.p < b.p;
                  if (a.g != b.g)
                      return a.g < b.g;
                  return a.idx < b.idx;
              });
    permuted.clear();
    for (const R5MdiSortKey& k : keys)
        permuted.push_back(cache[k.idx]);
    std::copy(permuted.begin(), permuted.end(), cache.begin());
}

//	The static caster admission of the local lights and the rain shelter map: appends to `items` exactly the
//	(visual, pass) draws a static shadow walk issues, with no RCache/Vulkan call, no globals written, `phase`
//	never read (the shadow element is taken directly) and frustum tests on a stack copy of the sphere centre, so
//	it runs on a worker or inline unchanged. Counts accumulate into the caller's counters; the caller clears
//	`items` and orders them. apply_ssa_discard is R4's static-insert leaf gate (r5_ssa_discard_static).
//	forward_seen is set (never cleared) when an admitted-priority element is bStrictB2F, which
//	r_dsgraph_insert_static (r__dsgraph_build.cpp) routes into mapStaticSorted.Sorted: half of R4's
//	bForward_Shadows (lights_render.cpp). The caller picks its accumulation element with it, and it is reported
//	before the rain drop below, as for every other kind.
//	Pass contract for a static leaf, which differs between the local-light walks and the rain walk
//	(SMAP_SPLIT_RAIN). r_dsgraph_insert_static resolves the leaf's element and routes on two properties:
//	shader_priority (iPriority / 2) both gates admission, through i_mask[shader_priority], and selects the
//	mapStaticPasses[shader_priority][iPass] bucket, while bStrictB2F diverts to mapStaticSorted.Sorted before any
//	per-pass enqueue. Spot and point draw a strict leaf once: their phases call r_dsgraph_render_graph_sorted
//	(r__dsgraph_render.cpp), which reaches it through set_Element's default pass argument, and the sun's inline
//	cascade walk applies the same one-pass bound. A secondary-priority leaf is drawn by none of them: R4's sun,
//	local-light and rain graphs are all constructed with i_mask {deffered, shmap} only (r_sun_cascades.h,
//	light.h, r4.h), so i_mask[fl_forward] is FALSE and the insert rejects it. Rain also draws no strict leaf: its
//	draw is the single r_dsgraph_render_graph(0) call (r4_R_rain.cpp), so mapStaticSorted.Sorted is never
//	drained. (That list is still read by the phase: it feeds the bForward_Shadows test that decides whether to
//	open it.) Nothing else is excluded on any path: a non-strict, priority-0 leaf is enqueued per pass and keeps
//	every pass, rain included.
//	The empty-pass guard keeps the bound from indexing passes[0] on a non-null element that declares no passes.
//	CResourceManager::_CreateElement (ResourceManager.cpp) returns null for an empty pass list, so no such
//	element exists and the guard is defensive; the reachable case is a null entry inside a non-empty list,
//	handled per pass below.
//	The one-pass bound is inert for the current corpus for two reasons, both needed. (1) A C++ strict-sorting
//	model never reaches it: CBlender_deffer_model routes an oStrictSorting material to its forward arm, whose
//	element switch has no SE_R2_SHADOW case, so the shadow element declares zero passes, _CreateElement returns
//	null, and the !E check below drops the leaf. (2) bStrictB2F is per-material data, not a compile-time
//	constant: Shader.cpp initialises it FALSE and CBlender_Compile::SetParams (Blender_Recorder.cpp) overwrites it
//	from the blender's serialised oStrictSorting, which CBlender::Compile passes for every blender. The bound is
//	inert only because the strict materials that exist resolve to a null shadow element. A mounted (Lua) strict
//	shadow element declaring several passes would reach it; whether the mounted corpus contains one is unaudited.
static void r5_smap_static_cull(const xr_vector<dxRender_Visual*>& casters, const CFrustum& F, bool apply_ssa_discard,
                                ESmapSplitKind kind, xr_vector<CachedStaticCasterDraw>& items, u32& considered,
                                u32& ssa_rejected, bool& forward_seen)
{
    if (!psDeviceFlags.test(rsDrawStatic))
        return;
    for (dxRender_Visual* V : casters)
    {
        ++considered;
        if (!V || MT_HIERRARHY == V->Type || MT_LOD == V->Type || !V->shader ||
            V->flags.test(IRenderVisualFlags::eNoShadow))
            continue;
        Fvector centre = V->vis.sphere.P;
        if (!F.testSphere_dirty(centre, V->vis.sphere.R))
            continue;
        const float distSQ = Device.vCameraPosition.distance_to_sqr(V->vis.sphere.P) + EPS;
        const float ssa = V->vis.sphere.R * V->vis.sphere.R / distSQ;
        if (apply_ssa_discard && r5_ssa_discard_static(V, ssa))
        {
            ++ssa_rejected;
            continue;
        }
        ShaderElement* E = V->shader->E[SE_R2_SHADOW]._get();
        if (!E || !r5_deferred_priority(*E))
            continue;
        if (E->flags.bStrictB2F)
            forward_seen = true;
        if (E->passes.empty())
            continue;
        if (SMAP_SPLIT_RAIN == kind && E->flags.bStrictB2F)
            continue;
        //	Spot/point draw a strict-B2F leaf once; see the pass contract above.
        const u32 static_passes = E->flags.bStrictB2F ? 1u : u32(E->passes.size());
        const float LOD = calcLOD(ssa, V->vis.sphere.R);
        for (u32 iPass = 0; iPass < static_passes; ++iPass)
        {
            if (E->passes[iPass] == nullptr)
                continue;
            items.push_back({V, E, iPass, LOD, ssa});
        }
    }
}

//	Sector-scoped caster gather: the hierarchy-flattening half. Recurses through IRenderVisual::get_children()
//	(Include/xrRender/RenderVisual.h: the default answers nullptr; FHierrarhyVisual overrides it to return its own
//	`children`, and FLOD inherits that override) rather than switching on V->Type as shared
//	CDSGraphManager::add_Static does (r__dsgraph_build.cpp): "has children" and "is a container, not a caster" are
//	the same question, asked once through polymorphism. Deliberately does not filter or cull (no shader check, no
//	F.testSphere_dirty, no MT_HIERRARHY/MT_LOD reject); it only flattens: every node reachable from `V`, containers
//	included, lands in `out`, the shape Visuals[] itself has (a flat mix of container and leaf entries; LoadVisuals
//	loads both alike, r5_loader.cpp). r5_smap_static_cull's per-entry loop already does every check for a flat array;
//	duplicating any here would be a second copy to keep in sync and would change what `considered` counts
//	("gathered-set size", not "gathered-and-already-culled-set size"). MT_LOD is walked like MT_HIERRARHY, never
//	stopped at or gated on distance/SSA, because get_children() answers non-null for it too (FLOD: FHierrarhyVisual,
//	no override). This matches R4's shadow-map phase: add_Static's MT_LOD case unconditionally calls
//	add_leafs_Static(pV->children) whenever i_mask[fl_shmap] is set, regardless of the ssa < r_ssaLOD_A impostor
//	branch above it; a shadow caster walk wants an LOD's full-detail children, never its billboard geometry.
namespace
{
    //	Prune with a frustum at every node, as R4 does. R4's static shadow capture is one
    //	add_Static(sector->root(), frustum, mask) call whose every level tests frustum.testSAABB(vis.sphere.P,
    //	vis.sphere.R, vis.box.data(), planes) and returns on fcvNone, recursing only into partially-visible containers
    //	and switching to the untested add_leafs_Static once a node is fcvFully inside. Without the test the
    //	enumeration flattens the whole reachable tree, one xr_set insert per visual, and leaves every check to
    //	r5_smap_static_cull's per-entry loop. That matters: an 8 m muzzle-flash point light moves every frame, so
    //	set_position zeroes m_static_caster_frames (r5_light.h) and the fresh branch re-gathers all six faces every frame; on
    //	an open map the seed is pOutdoorSector, whose subtree is effectively the level's whole static set, so each face
    //	would enumerate ~28k visuals (~341k red-black inserts per frame across six faces and two lights) while the
    //	caster draw loop measures under a millisecond. Pruning a node loses no leaf the same frustum would accept,
    //	because vis.box encloses every descendant (the enclosure property R4's recursion depends on).
    //	r5_smap_static_cull still applies its per-leaf testSphere_dirty against the light's whole frustum, its SSA gate
    //	and its element resolve to everything that survives. For census readers: the 'considered' column counts the
    //	pruned candidate set (R4's own semantic), not the flat reachable-tree size.
    //	A visual enters `out` once, but a container already in it is still descended: the walk that put it there may
    //	have used another sector's or portal's frustum and rejected children this one accepts.
    //	Runs over the dense walk tables (CRender::m_walk_*) with a per-walk stamp for dedup instead of a per-call
    //	xr_set. Thread-safe: it reads the shared visuals strictly read-only, so independent calls with their own
    //	R5_WalkScratch run concurrently (local-light jobs).
    struct R5GatherCtx
    {
        const xr_vector<dxRender_Visual*>& visuals;
        const xr_vector<u32>& child_begin;
        const xr_vector<u32>& children;
        R5_WalkScratch& seen;
        xr_vector<dxRender_Visual*>& out;
        const bool portal_clipped; // the frustums are those of the reached sectors' portals, not the caller's own

        void emit(u32 vi) const
        {
            if (seen.seen(vi))
                return;
            seen.mark(vi);
            out.push_back(visuals[vi]);
        }
    };

    //	Subtree already known fully inside the frustum: no further tests (R4's add_leafs_Static). Candidates only:
    //	r5_smap_static_cull's per-leaf testSphere_dirty still decides admission, so a skipped test cannot add a caster
    //	the exact test would reject.
    void enumerate_visual_subtree(const R5GatherCtx& G, u32 vi)
    {
        G.emit(vi);
        for (u32 k = G.child_begin[vi], e = G.child_begin[vi + 1]; k < e; ++k)
            enumerate_visual_subtree(G, G.children[k]);
    }

    void enumerate_visual_tree(const R5GatherCtx& G, u32 vi, const CFrustum& F, u32 planes)
    {
        dxRender_Visual* V = G.visuals[vi];
        //	Non-const because CFrustum::testSAABB takes its centre by non-const reference and reduces test_mask in
        //	place; a stack copy keeps the shared visual untouched.
        Fvector c = V->vis.sphere.P;
        const EFC_Visible vis = F.testSAABB(c, V->vis.sphere.R, V->vis.box.data(), planes);
        if (fcvNone == vis)
            return;
        //	Test before insert: the stamp is set only for a node that passed the frustum, so a node pruned here stays
        //	reachable through a later frustum or sector.
        G.emit(vi);
        //	R4 takes an LOD's children untested. That matters only under a portal frustum, where a child outside it can
        //	still be inside the light's: under the caller's own frustum a child the test drops cannot reach the map.
        const bool untested = fcvFully == vis || (G.portal_clipped && MT_LOD == V->Type);
        for (u32 k = G.child_begin[vi], e = G.child_begin[vi + 1]; k < e; ++k)
        {
            if (untested)
                enumerate_visual_subtree(G, G.children[k]);
            else
                enumerate_visual_tree(G, G.children[k], F, planes);
        }
    }
}

//	Sector-scoped candidate set of a static shadow walk: the sectors TraverseSectors reaches from `seed` through
//	`F`/`vBase`/`mFullXFORM`, flattened into `out` (every node, container and leaf, reachable from each such
//	sector's root visual and not rejected by the frustums below; no per-entry admission), a smaller stand-in for
//	Visuals[]. It is what makes the uncapped walks affordable. Runs over caller-supplied traversal/dedup scratch, so
//	a worker job and the inline path share one body. `reach_target`/`out_reached` carry R4's
//	is_sector_visible(pOutdoorSector) answer on the same traverse. False (leaving `out` empty and `stats` untouched)
//	when `seed` is null or the per-level walk tables are not built yet (first frame, before render_scene_static's
//	rebuild): the caller then culls the flat Visuals[] list rather than drawing zero casters, since
//	light_visible_from_sectors admits a light whose sector is not resolved. Logs nothing: the caller reports `stats`
//	through R5_TraverseReport on the render thread.
//	With `portal_clipped` each sector is walked with the frustums it was entered through, as R4's
//	r_dsgraph_capture_static does (the seed sector's is `F` itself); without it, every sector with `F`.
bool r5_gather_casters(const CRender& R, CSector_R5* seed, const CFrustum& F, const Fvector& vBase,
                       const Fmatrix& mFullXFORM, xr_vector<dxRender_Visual*>& out,
                       SectorTraverseStats* stats, CSector_R5* reach_target, bool* out_reached,
                       R5_SectorFrustums& frustums, R5_WalkScratch& scratch, bool portal_clipped)
{
    out.clear();
    if (out_reached)
        *out_reached = false;
    if (!seed || !R.walk_tables_ready())
        return false;

    frustums.reset(R.m_sectors.size());
    scratch.begin(R.Visuals.size());
    TraverseSectors(seed, F, vBase, mFullXFORM, SectorVisitor(), stats, 0, nullptr, &frustums);
    if (out_reached)
        *out_reached = frustums.is_reached(reach_target);

    //	After the traverse, so that a sector entered through several portals has all its frustums. One pass per
    //	frustum gives the union R4's add_Static_MultiFrustum builds with a mask per frustum: there too a frustum
    //	goes on below a node only if it accepted that node, and no pass needs a mask array.
    const R5GatherCtx ctx{R.Visuals, R.m_walk_child_begin, R.m_walk_children, scratch, out, portal_clipped};
    for (const u32 sid : frustums.reached_ids)
    {
        const u32 root = R.m_walk_sector_root[sid];
        if (R5_NO_VISUAL == root)
            continue;
        if (!portal_clipped)
        {
            enumerate_visual_tree(ctx, root, F, F.getMask());
            continue;
        }
        for (const CFrustum& entry : frustums.by_sector[sid])
            enumerate_visual_tree(ctx, root, entry, entry.getMask());
    }
    return true;
}

//	The pure-CPU half of a static caster walk: fills `J` with what the walk draws and its counts, through
//	r5_smap_static_cull (which carries the pure-CPU and pass contracts), in replay order.
void CRender::smap_static_collect(const xr_vector<dxRender_Visual*>& casters, const CFrustum& F,
                                  bool apply_ssa_discard, R5LightWalkJob& J) const
{
    J.items.clear();
    J.considered = J.ssa_rejected = 0;
    J.forward_seen = false;
    r5_smap_static_cull(casters, F, apply_ssa_discard, J.kind, J.items, J.considered, J.ssa_rejected, J.forward_seen);
    r5_static_cache_resort(J.items);
}

void CRender::smap_static_join()
{
    if (!m_lightpf_pending)
        return;
    PROF_EVENT("R5::LightCasterJoin", PROF_CAT(Wait));
    m_lightpf_tasks.wait();
    m_lightpf_pending = false;
}

//	Claims the prefetched job for exactly this walk, or nullptr. Every input the walk derives its result from must
//	match what the job was built from: light, slot, kind, seed sector, xform (which fixes the frustum) and apex, all
//	for this Device frame; anything else (a light that moved between the prefetch and the call, a stale job from an
//	earlier Render) falls back to the inline walk.
R5LightWalkJob* CRender::smap_static_claim(CLight_R5* L, u32 slot, CSector_R5* seed, const Fvector& vBase,
                                           const Fmatrix& xform, ESmapSplitKind kind)
{
    if (!m_lightpf_count)
        return nullptr;
    smap_static_join();
    for (u32 i = 0; i < m_lightpf_count; ++i)
    {
        R5LightWalkJob& J = m_lightpf_jobs[i];
        if (J.consumed || J.L != L || J.slot != slot || J.kind != kind || J.seed != seed ||
            J.frame != Device.dwFrame || 0 != memcmp(&J.xform, &xform, sizeof(Fmatrix)) ||
            0 != memcmp(&J.vBase, &vBase, sizeof(Fvector)))
            continue;
        J.consumed = true;
        return &J;
    }
    return nullptr;
}

//	R4 (lights_render.cpp): a light with a live decor object renders only those objects, so it captures no static
//	casters and no grass.
bool r5_light_has_decor(CLight_R5* L)
{
    for (int i = 0; i < 6; ++i)
    {
        CObject* d = L->get_decor_object(i);
        if (d && !d->getDestroy())
            return true;
    }
    return false;
}

//	Builds a job for every unfrozen spot / point-face static walk the light accumulation is about to request and
//	runs their gather + cull on workers. Called from Render() inside the hud_to_world bracket, right before
//	phase_accumulate, so light positions are the ones the walk will see. The candidate set is a cheap superset of
//	what phase_accumulate walks (it also applies the sector-visibility and screen-rect gates, which this does not
//	replicate); a job nothing claims costs worker time only. The serial part is the per-light xform/frustum build
//	and seed resolution, both of which touch shared light state or the CDB ray query.
void CRender::smap_static_prefetch()
{
    smap_static_join();
    m_lightpf_count = 0;
    if (!walk_tables_ready())
        return;
    const CEnvDescriptorMixer* fog_env =
        (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
            ? g_pGamePersistent->Environment().CurrentEnv
            : nullptr;
    if (!fog_env)
        return;
    const R5FullDetail full_detail = r5_full_detail_latch();
    //	The camera frustum phase_accumulate culls point faces against, built the same way (current
    //	Device.mFullTransform, LRTB + far, no near).
    CFrustum point_cull_cam;
    point_cull_cam.CreateFromMatrix(Device.mFullTransform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
    //	Fixed pool: tasks hold pointers into it, so it must never reallocate while they run.
    constexpr u32 kMaxJobs = 48;
    if (m_lightpf_jobs.size() != kMaxJobs)
        m_lightpf_jobs.resize(kMaxJobs);

    for (CLight_R5* L : v_all_lights)
    {
        if (!L->get_active())
            continue;
        const IRender_Light::LT type = L->get_type();
        if (type != IRender_Light::POINT && type != IRender_Light::SPOT)
            continue;
        if (!L->is_shadowing())
            continue;
        if (r5_light_has_decor(L))
            continue;
        if (L->get_shadow() && !g_r5_noshadows && L->get_LOD() <= ps_r2_shadow_lod_min)
            continue;
        {
            Fvector fog_P;
            float fog_R;
            L->registration_sphere(fog_P, fog_R);
            if (Device.vCameraPosition.distance_to_sqr(fog_P) > _sqr(fog_env->fog_distance) ||
                r5_full_detail_reject_light(full_detail, L, fog_P, fog_R))
                continue;
        }
        {
            Fvector posVS;
            Device.mView.transform_tiny(posVS, L->get_position());
            if (posVS.z + L->get_range() * 0.95f < 0.f)
                continue;
        }
        const u32 first = 0;
        const u32 last = (IRender_Light::SPOT == type) ? 1u : 6u;
        CSector_R5* seed = nullptr;
        for (u32 slot = first; slot < last; ++slot)
        {
            //	A face phase_accumulate will camera-cull (same eligibility, same current-frame matrix) never claims its
            //	job, so no worker time is spent on it. A mismatch with the accumulate-side decision is harmless: an
            //	unclaimed job costs worker time, a missing one falls back to the inline walk.
            if (IRender_Light::POINT == type && !L->get_hud_mode() &&
                point_face_camera_culled(L, slot, point_cull_cam))
                continue;
            //	A face (or spot) the occlusion gate will skip never claims its job either. The verdict read here is the one
            //	phase_accumulate reads: it is written only by Begin()'s harvest and CRenderTarget::phase_occq (Render,
            //	before this call), and neither runs between here and the accumulate loop. Same predicate, so no mismatch
            //	within a frame; an unclaimed job would only cost worker time.
            if (!light_occq_visible(L, slot))
                continue;
            //	Same settle test render_smap_static_cached applies, including its generation reset (read here, applied there).
            const u32 frames = (L->m_static_caster_gen != m_sectors_generation) ? 0u : u32(L->m_static_caster_frames[slot]);
            if (frames >= 32u)
                continue;
            if (m_lightpf_count >= kMaxJobs)
                break;
            if (!seed)
            {
                seed = L->resolve_smap_sector();
                if (!seed)
                    break; // the flat fallback path owns this light
            }
            R5LightWalkJob& J = m_lightpf_jobs[m_lightpf_count++];
            J.L = L;
            J.slot = slot;
            J.kind = (IRender_Light::SPOT == type) ? SMAP_SPLIT_SPOT : SMAP_SPLIT_POINT;
            J.frame = Device.dwFrame;
            J.seed = seed;
            J.consumed = false;
            J.vBase = L->get_position();
            if (IRender_Light::SPOT == type)
                build_spot_xform(L, J.xform, J.F);
            else
            {
                Fvector centre;
                float radius;
                build_point_xform(L, slot, J.xform, J.F, centre, radius);
            }
        }
    }
    if (!m_lightpf_count)
        return;
    for (u32 i = 0; i < m_lightpf_count; ++i)
    {
        m_lightpf_tasks.run(
            [this, i]()
            {
                PROF_EVENT("R5::LightCasterPrefetch", PROF_CAT(Visibility));
                R5LightWalkJob& J = m_lightpf_jobs[i];
                r5_gather_casters(*this, J.seed, J.F, J.vBase, J.xform, J.casters, &J.trav, pOutdoorSector,
                                  &J.outdoor_reached, J.frustums, J.scratch, true);
                smap_static_collect(J.casters, J.F, true, J);
            });
    }
    m_lightpf_pending = true;
}

//	R4's light::m_moving_frames static-caster cache; see CLight_R5::m_static_caster_cache's comment (r5_light.h) for the
//	full mechanism. A fresh slot (m_static_caster_frames[slot] < 32u, R4's threshold) gathers the sector-scoped
//	candidate set (the flat Visuals[] list when the light has no resolved seed sector), culls it into this light's
//	cache slot and advances the counter, as R4's m_moving_frames does. A frozen slot (>= 32) skips traversal and
//	cull. Both then replay the slot's resolved (ShaderElement*, pass, LOD) list, with no budget branch.
void CRender::render_smap_static_cached(CLight_R5* L, u32 slot, CSector_R5* seed, const CFrustum& F,
                                        const Fvector& vBase, const Fmatrix& mFullXFORM,
                                        u32& considered, u32& draws,
                                        bool apply_ssa_discard, u32* out_ssa_rejected, ESmapSplitKind kind,
                                        bool* out_forward_seen)
{
    VERIFY(slot < 6);
    //	R4 skips the static capture (and its settle counter) for a decorative light.
    if (r5_light_has_decor(L))
        return;
    if (L->m_static_caster_gen != m_sectors_generation)
    {
        L->m_static_caster_gen = m_sectors_generation;
        for (u8& f : L->m_static_caster_frames)
            f = 0;
    }

    xr_vector<CachedStaticCasterDraw>& cache = L->m_static_caster_cache[slot];
    if (L->m_static_caster_frames[slot] < 32u)
    {
        //	The walk ran on a worker (smap_static_prefetch) or, with nothing claimable, runs here: the same two
        //	functions, so identical caster lists. A null seed or unbuilt walk tables gather nothing, and the flat
        //	Visuals[] list is culled instead. A prefetched job is always a gathered one and applies the SSA discard.
        R5LightWalkJob* job = apply_ssa_discard ? smap_static_claim(L, slot, seed, vBase, mFullXFORM, kind) : nullptr;
        bool gathered = nullptr != job;
        if (!job)
        {
            job = &m_inline_job;
            gathered = r5_gather_casters(*this, seed, F, vBase, mFullXFORM, job->casters, &job->trav, pOutdoorSector,
                                         &job->outdoor_reached, job->frustums, job->scratch, true);
            smap_static_collect(gathered ? job->casters : Visuals, F, apply_ssa_discard, *job);
        }
        //	Render thread: the debug report of the traverse, then what the cull counted.
        if (gathered && RenderDebug::Enabled())
            R5_TraverseReport(seed, vBase, 0, job->trav);
        //	Real portal reachability of pOutdoorSector from this walk's own seed+frustum, piggybacked onto the
        //	gather's traverse; see m_static_caster_sector_visible's comment (r5_light.h) for why it updates only on a fresh
        //	walk (R4-faithful staleness).
        L->m_static_caster_sector_visible[slot] = !pOutdoorSector || (gathered && job->outdoor_reached);
        considered += job->considered;
        if (out_ssa_rejected)
            *out_ssa_rejected += job->ssa_rejected;
        if (out_forward_seen && job->forward_seen)
            *out_forward_seen = true;
        cache.assign(job->items.begin(), job->items.end());
        ++L->m_static_caster_frames[slot];
    }
    else if (out_forward_seen)
    {
        //	Re-derived from the frozen entries: each holds the element its walk resolved.
        for (const CachedStaticCasterDraw& D : cache)
        {
            if (D.E->flags.bStrictB2F)
                *out_forward_seen = true;
        }
    }
    r5_replay_static_casters(*this, cache, draws);
}
