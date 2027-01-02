// r5_internal.h : declarations the CRender translation units share (r5.cpp,
// r5_smap*.cpp, r5_scene*.cpp, r5_loader.cpp). Private to xrRenderPC_R5. Include
// after stdafx.h and r5.h.

#pragma once

#include "r5.h"
#include "r5_vk_demand.h"
#include "../xrRender/flod.h"

//	Defined with Calculate() further down (recomputed per frame); the walker
//	below reads them.
extern float r_ssaDISCARD;

//	LOD impostor thresholds, also recomputed per frame in Calculate(). A is the
//	far bound (below it the billboard stands in for the object), B the near one
//	(above it the children draw at full detail); A > B, so between them R4
//	draws both and so does this walk.
extern float r_ssaLOD_A, r_ssaLOD_B;

//	Fade-band shape, registered by the shared console (xrRender_console.cpp).
extern float ps_r__ssaDISCARD_fade_k;
extern float ps_r__ssaDISCARD_exp;

//	Calculate() derives it per frame; r5.cpp's element selector, the parallax binder
//	and render_scene_static's census read it.
extern float r_dtex_range;

//	Population-census bucket for an admitted static draw's ssa (VK-vs-DX rs_stats STATIC verts/dip):
//	no transcendental call (log2f et al), so it is safe in the per-draw hot loops - a fixed-iteration
//	(<=7) loop of multiplies and compares. Bucket 0 sits at the discard edge; each higher bucket
//	doubles the screen-space area of the one below, so bucket 7 is >=128x the discard threshold (a big,
//	close object). Shared by render_scene_static's G-buffer walk and render_scene_smap's sun-cascade
//	static-caster loop (the two static-admission paths that both feed RCache.stat.scene.s_static), so
//	their census lines use identical edges and stay comparable.
static inline u32 r5_ssa_bucket(float ssa, float ssaDiscard)
{
    if (ssaDiscard <= 0.f || ssa <= ssaDiscard)
        return 0;
    float edge = ssaDiscard;
    u32 b = 0;
    while (b < 7 && ssa >= edge * 2.f)
    {
        edge *= 2.f;
        ++b;
    }
    return b;
}

//	Wanted-controller prerequisite (r5_vk_demand.h/.cpp): the two category checks every
//	admitted-draw call site can make from fields already in scope: V->Type (a plain enum read;
//	MT_SKELETON_GEOMDEF_PM/_ST are the skeleton-child-mesh values a skinned model's recursion lands
//	on, per add_Dynamic's "Type5Visual" comment) and E->flags.isLandscape (the bitfield r5.cpp's
//	HQ/LQ terrain-element selector reads). One bitfield and one enum comparison; no lookup and no
//	recompute of ssa/distance.
static inline u32 r5_vk_demand_flags_for(dxRender_Visual* V, ShaderElement* E)
{
    u32 f = 0;
    if (V && (V->Type == MT_SKELETON_GEOMDEF_PM || V->Type == MT_SKELETON_GEOMDEF_ST))
        f |= vkDemandSkeleton;
    if (E && E->flags.isLandscape)
        f |= vkDemandLandscape;
    return f;
}

//	R4's screen-area discard for static geometry (r_dsgraph_insert_static). eIgnoreOptimization visuals and those whose
//	E[4] element is emissive are exempt; below r_ssaDISCARD the visual is dropped; between it and fade_k times it, the
//	visual survives on a coin hashed from its world position, weighted by how far above the threshold it sits, so
//	geometry thins out with distance instead of dropping as a ring, and stays put from frame to frame. The camera walk
//	and every static shadow walk use this one test, so their caster sets agree. `V->shader` must be set.
static inline bool r5_ssa_discard_static(dxRender_Visual* V, float ssa)
{
    const ShaderElement* sh_d = V->shader->E[4]._get();
    if (V->flags.test(IRenderVisualFlags::eIgnoreOptimization) || (sh_d && sh_d->flags.bEmissive))
        return false;
    if (ssa < r_ssaDISCARD)
        return true;
    const float fade_start = r_ssaDISCARD * ps_r__ssaDISCARD_fade_k;
    if (ssa < fade_start)
    {
        const float survival = (ssa - r_ssaDISCARD) / (fade_start - r_ssaDISCARD);
        const float val = GetFvectorHash(V->vis.sphere.P) * (1.f / 4294967296.f);
        return val > _powf(survival, ps_r__ssaDISCARD_exp);
    }
    return false;
}

//	The priority half picks the bucket: 0 is drawn into the G-buffer, 1 after lighting. R4's dsgraph inserts admit an
//	element by i_mask[iPriority / 2] and file it into the pass list of that index (r_dsgraph_insert_static and
//	r_dsgraph_insert_dynamic, r__dsgraph_build.cpp).
ICF bool r5_deferred_priority(const ShaderElement& E)
{
    return E.flags.iPriority / 2 == 0;
}

//	Where a leaf goes by its selected element, past the 3DSS lens switch and (static walk) the water override, which the
//	callers test themselves. No R5_ROUTE_FORWARD and no R5_ROUTE_WMARK means the G-buffer.
enum : u32
{
    R5_ROUTE_AFTER_UPSCALING = 1u << 0, // alone: drawn once after the upscale and nowhere else
    R5_ROUTE_EMISSIVE = 1u << 1,        // E[4] into the accumulator, beside the element's own draw
    R5_ROUTE_FORWARD = 1u << 2,         // the blended pass after the composite
    R5_ROUTE_WMARK = 1u << 3,           // the wallmark pass
};

//	The one place for that decision: the static walk, add_Dynamic and the pipeline warm-up all call it, and the particle
//	router asks it for the emissive, wallmark and after-upscale bits. The static walk is the hud == false,
//	particle == false, after_upscaling == false case. `after_upscaling` is whether the caller has an afterupscaling
//	queue to file into.
ICF u32 r5_element_route(const ShaderElement& E, bool hud, bool particle, bool after_upscaling)
{
    if (after_upscaling && E.flags.afterUpscaling)
        return R5_ROUTE_AFTER_UPSCALING;
    //	A strict back-to-front element is emissive only under the HUD or on a particle
    const u32 emissive = E.flags.bEmissive && (hud || particle || !E.flags.bStrictB2F) ? R5_ROUTE_EMISSIVE : 0u;
    //	A strict element goes forward, a world particle excepted. Otherwise the priority half decides, for world meshes
    //	only: a HUD element stays in the G-buffer whatever its priority.
    if (E.flags.bStrictB2F ? (hud || !particle) : (!hud && !particle && !r5_deferred_priority(E)))
        return emissive | R5_ROUTE_FORWARD;
    //	HUD geometry is never a wallmark
    return !hud && E.flags.bWmark ? emissive | R5_ROUTE_WMARK : emissive;
}

//	Whether the particle walk hands a particle's element to add_Dynamic inside the scene phase; the rest waits in
//	m_particles_forward. R4's r_dsgraph_insert_dynamic (r__dsgraph_build.cpp) files an afterupscaling or a wallmark
//	element into a list of its own and returns, and any other by its priority half; strict sorting does not apply to a
//	particle. The forward section runs after the wallmark pass and files nothing into the after-upscale queue, so both
//	are taken here whatever their priority.
ICF bool r5_particle_in_scene_phase(const ShaderElement& E, bool after_upscaling)
{
    return r5_deferred_priority(E) ||
           (r5_element_route(E, false, true, after_upscaling) & (R5_ROUTE_AFTER_UPSCALING | R5_ROUTE_WMARK));
}

inline constexpr u32 R5_FULLY_MASK = u32(-1);

//	R4's add_Static / add_Static_MultiFrustum / add_leaf_Static (r__dsgraph_build.cpp) over the
//	dense walk tables (CRender::m_walk_*), producing the set of Visuals[] indices that survive the
//	WALK tests (sector-root reach, per-node frustum with mask propagation, HOM in the camera walk
//	only, MT_LOD child gate), NOT the admission resolve (SSA discard, element select, bucket
//	routing), which the caller keeps.
//
//	Shadow walks (is_smap) take hom == nullptr: CHOM::visible writes vis.hom_frame/hom_tested, so a
//	shadow walk must never call it, and that absence is what lets shadow walks run on worker threads.
//	A shadow walk reads the shared visuals strictly read-only: dedup lives in the per-walk
//	R5_WalkScratch stamp table, never in V->vis.marker.
//
//	Leaf eligibility: a camera-walk leaf is any non-null Visuals[] entry (the admission loop rejects a
//	missing shader); a shadow-walk leaf is what m_sun_castable admits (a shader and no eNoShadow flag;
//	MT_HIERRARHY/MT_LOD never a leaf). eNoShadow is tested on LEAVES only, where R4 also prunes whole
//	nodes carrying it.
//
//	In a camera walk every scratch.mark goes with exactly one out.push_back: render_static_camera_walk reads its result back
//	from the marks and drops `out`'s order. A shadow walk also marks LOD parents that it does not list.
//
//	Single-frustum sectors go through the multi-frustum body with n == 1: R4's add_Static (planes
//	narrowed in place) and add_Static_MultiFrustum (per-frustum masks) admit identically for n == 1,
//	so one body carries both and cannot drift.
struct R5StaticWalk
{
    const xr_vector<dxRender_Visual*>& visuals;
    const xr_vector<u32>& child_begin;
    const xr_vector<u32>& children;
    R5_WalkScratch& scratch;
    xr_vector<u32>& out;
    const bool is_smap;
    CHOM* hom; // camera walk only
    Fvector cam;
    u32 hom_tests = 0, hom_rasters = 0;

    bool hom_visible(dxRender_Visual* V)
    {
        ++hom_tests;
        if (Device.dwFrame >= V->vis.hom_frame)
            ++hom_rasters;
        return hom->visible(V->vis);
    }

    void leaf(u32 vi, dxRender_Visual* V)
    {
        //	Test BEFORE insert: a leaf rejected here (or pruned upstream) must stay admissible through
        //	another sector's frustum.
        if (scratch.seen(vi))
            return;
        if (is_smap && (!V->shader || V->flags.test(IRenderVisualFlags::eNoShadow)))
            return;
        scratch.mark(vi);
        out.push_back(vi);
    }

    void add_children_leafs(u32 vi)
    {
        for (u32 k = child_begin[vi], e = child_begin[vi + 1]; k < e; ++k)
            add_leaf(children[k]);
    }

    //	R4's MT_LOD arm. The camera walk records the LOD parent (the admission loop owns the
    //	billboard-vs-discard-vs-skip decision) and descends only when ssa > r_ssaLOD_B; a shadow walk
    //	never records a billboard and always descends (R4's `|| i_mask[fl_shmap]`), so a caster never
    //	vanishes with its billboard. Descent carries no frustum test, so a LOD reached twice (two
    //	sectors) need only be processed once.
    void lod(u32 vi, dxRender_Visual* V)
    {
        if (scratch.seen(vi))
            return;
        scratch.mark(vi);
        if (is_smap)
        {
            add_children_leafs(vi);
            return;
        }
        //	Marked above: list it before any return below (see the struct comment).
        FLOD* pV = static_cast<FLOD*>(V);
        const float dsq = cam.distance_to_sqr(pV->vis.sphere.P);
        const float ssa = (pV->vis.sphere.R * pV->vis.sphere.R / (dsq + EPS)) * pV->lod_factor;
        out.push_back(vi);
        if (ssa < r_ssaLOD_A && ssa < r_ssaDISCARD)
            return; // R4: below the discard the whole LOD group is dropped
        if (ssa > r_ssaLOD_B)
            add_children_leafs(vi);
    }

    //	add_leaf_Static: the node is already known inside the frustum(s), so no frustum test; the
    //	camera walk keeps its HOM test.
    void add_leaf(u32 vi)
    {
        dxRender_Visual* V = visuals[vi];
        if (hom && !hom_visible(V))
            return;
        switch (V->Type)
        {
        case MT_HIERRARHY:
            add_children_leafs(vi);
            break;
        case MT_LOD:
            lod(vi, V);
            break;
        default:
            leaf(vi, V);
            break;
        }
    }

    void tree(u32 vi, const CFrustum* frs, const u32* masks, u32 n)
    {
        dxRender_Visual* V = visuals[vi];
        //	Stack buffer for the per-frustum child masks; the heap fallback is only for a sector entered
        //	through more than 16 portals.
        u32 child_buf[16];
        xr_vector<u32> child_big;
        u32* cm = child_buf;
        if (n > 16)
        {
            child_big.resize(n);
            cm = child_big.data();
        }
        bool any = false, fully = false;
        for (u32 i = 0; i < n; ++i)
        {
            cm[i] = 0;
            u32 pm = masks[i];
            if (!pm)
                continue;
            if (R5_FULLY_MASK == pm)
            {
                any = fully = true;
                cm[i] = R5_FULLY_MASK;
                continue;
            }
            //	testSAABB takes the centre by non-const reference: test a stack copy, never the shared
            //	visual's own field.
            Fvector c = V->vis.sphere.P;
            const EFC_Visible r = frs[i].testSAABB(c, V->vis.sphere.R, V->vis.box.data(), pm);
            if (fcvNone == r)
                continue;
            any = true;
            if (fcvFully == r)
            {
                fully = true;
                cm[i] = R5_FULLY_MASK;
            }
            else
                cm[i] = pm;
        }
        if (!any)
            return;
        //	Camera walk only: prunes the whole occluded subtree. Never in a shadow walk (CHOM::visible
        //	mutates vis.hom_frame/hom_tested).
        if (hom && !hom_visible(V))
            return;
        switch (V->Type)
        {
        case MT_HIERRARHY:
            if (fully)
                add_children_leafs(vi);
            else
                for (u32 k = child_begin[vi], e = child_begin[vi + 1]; k < e; ++k)
                    tree(children[k], frs, cm, n);
            break;
        case MT_LOD:
            lod(vi, V);
            break;
        default:
            leaf(vi, V);
            break;
        }
    }

    //	One pass over every reached sector's root, R4's r_dsgraph_capture_static.
    void run(const R5_SectorFrustums& sf, const xr_vector<u32>& sector_root)
    {
        for (u32 sid : sf.reached_ids)
        {
            const u32 root = sector_root[sid];
            if (R5_NO_VISUAL == root)
                continue;
            const xr_vector<CFrustum>& frs = sf.by_sector[sid];
            const u32 n = u32(frs.size());
            u32 buf[16];
            xr_vector<u32> big;
            u32* masks = buf;
            if (n > 16)
            {
                big.resize(n);
                masks = big.data();
            }
            for (u32 i = 0; i < n; ++i)
                masks[i] = frs[i].getMask();
            tree(root, frs.data(), masks, n);
        }
    }
};

//	True when the pass's constant table declares the cl_LOD binder (set_LOD would write a per-draw
//	constant), which keeps the pass out of grouped shadow replay (r5_mdi_pass_ok, r5_smap_internal.h). Defined in r5.cpp.
bool r5_mdi_table_has_lod(R_constant_table* t);

//	R4's full-detail range cull (R4FullDetailRejectStatic / R4FullDetailRejectSpatial, r__dsgraph_build.cpp
//	and r__dsgraph_render.cpp), same math. The callers are the camera walks over objects and the light gates
//	of the accumulation, the occlusion queries and the shadow caster prefetch; no walk over shadow casters
//	uses it. The shared helpers are file-local to R4's translation units and compiled out of R5
//	(`RENDER == R_R4`), so this is the R5 copy. Latched once per walk: r4_full_detail_distance_scale >= 1 or
//	no current environment disables the cull outright.
struct R5FullDetail
{
    bool on = false;
    float range = 0.f; // fullDetailDistance
    float far_plane = 0.f;
};

R5FullDetail r5_full_detail_latch(); // r5_scene_static.cpp

//	A sphere wholly beyond the full-detail range.
inline bool r5_full_detail_reject_sphere(const R5FullDetail& fd, const Fvector& P, float R)
{
    return fd.on && Device.vCameraPosition.distance_to_sqr(P) > _sqr(fd.range + R);
}

//	The same for a light, given its registration sphere. A light in HUD mode follows the camera, so it never rejects.
inline bool r5_full_detail_reject_light(const R5FullDetail& fd, CLight_R5* L, const Fvector& P, float R)
{
    return r5_full_detail_reject_sphere(fd, P, R) && !L->get_hud_mode();
}

//	The scope/shader output-layout guard and its staged-RT argument builder (r5_scene_static.cpp).
void r5_report_scope_mismatch(const SPS* ps, u32 scope_attachments, bool forward_class = false);
u32 r5_staged_color_count();

//	Cam-attached visuals deferred to the HUD block, and their drain (r5_scene_forward.cpp).
extern xr_vector<CRender::ForwardEntry> g_r5_cam_deferred;
void r5_render_cam_deferred();
//	r5_detail_manager_vs.cpp: waits for the blades r__vk_detail_async still has workers write. Does nothing when there are
//	none. Has to run before the frame is submitted and before anything changes the grass slots.
void r5_detail_async_join();
