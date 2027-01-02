// r5_rendertarget_accum_internal.h - declarations shared by the light-accumulation translation
// units (r5_rendertarget_{accum,accum_volume,occq,sun,volumetric,ao,rain}.cpp). Private to them: include it after
// stdafx.h and r5_rendertarget.h, never from anywhere else.

#pragma once

#include "r5_rendertarget_internal.h"
#include "r5_internal.h"                  // R5FullDetail
#include "../xrRenderVK/vkRenderTarget.h" // RenderTargetsVK.FormatOf

class CEnvDescriptorMixer;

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

//	R4's first light marker: the sun is the frame's first light, so this is the value the sun mask
//	writes and each cascade tests against.
enum
{
    R5_SUN_MARKER = 5
};

//	The two source lists of the min/max reduction (g_r5_minmax): the near cascade and, for the
//	volumetric sun, the far one.
enum
{
    R5_MINMAX_NEAR,
    R5_MINMAX_FAR
};

//	One pass per R4 shader ELEMENT, never one per light type. R4's unshadowed and
//	normal/fullsize elements are separate mounted files, so each carries its own reflection
//	and MUST own its own constant table: a shared table would resolve one element's names
//	against another's layout.
//	vs   - this pass's own compile of the mounted light-volume vertex shader, never shared
//	       with a sibling pass: a constant upload is dispatched by destination stage, the
//	       volume transform block is read by both stages of the pair, and the vertex
//	       reflection has to resolve inside THIS table. The SPIR-V is identical across
//	       elements, so only the first compile is paid.
//	tex[2] - alternated once per draw. Binding is skipped when the list POINTER is unchanged,
//	       so a list mutated in place between draws would keep the first draw's binding; two
//	       consecutive lights, or two faces of one point light, must never present the same
//	       pointer.
//	slot_* - the reflected sampler slots a draw rewrites per light or face: the projected
//	       cookie and that draw's own shadow depth. R5_ACCUM_NO_SLOT means the compiled body
//	       samples that name on no reachable path (expected for shadow depth in an unshadowed
//	       element) and there is nothing to rebind.
enum
{
    R5_ACCUM_NO_SLOT = 0xffffffffu
};
struct R5AccumPass : R5Pass<STextureList* [2]>
{
    //	Point shadow-sampling elements only: one body per g_r5_smap_bucket_sizes rung, indexed by
    //	r5_smap_bucket_index of the face map the draw binds. ps stays VK_NULL_HANDLE there. The spot
    //	elements sample the one atlas and use ps.
    VkShaderModule ps_bucket[4] = {};
    u32 cur = 0;
    u32 slot_lmap = R5_ACCUM_NO_SLOT;
    u32 slot_smap = R5_ACCUM_NO_SLOT;
    LPCSTR dbg = nullptr;

protected:
    void release_owned() override
    {
        R5Pass::release_owned();
        for (VkShaderModule& m : ps_bucket)
            r5_destroy_module(m);
        cur = 0;
        slot_lmap = R5_ACCUM_NO_SLOT;
        slot_smap = R5_ACCUM_NO_SLOT;
    }
};

//	R4's three light-volume hulls and the light class each serves: point and reflected a sphere,
//	spot a cone, a shadowed point FACE a sphere part. The POSITION-only declaration is what the
//	mounted vertex shader's single float4 input requires; the missing w arrives as 1.0 from
//	Vulkan's attribute component defaults, as D3D does for a FLOAT3 element feeding a float4.
enum
{
    R5_LV_SPHERE = 0,
    R5_LV_CONE = 1,
    R5_LV_SPHERE_PART = 2,
    R5_LV_COUNT = 3
};

//	Defined in r5_rendertarget_accum_volume.cpp.
//	The stencil mask pass and the full-screen marker reset.
extern R5AccumPass g_r5_accum_mask;
extern R5AccumPass g_r5_accum_marker_clear;
//	The light-volume hulls by R5_LV_*, and each one's vertex and face counts.
extern ref_geom g_r5_lv_geom[R5_LV_COUNT];
extern const u32 g_r5_lv_vcount[R5_LV_COUNT];
extern const u32 g_r5_lv_fcount[R5_LV_COUNT];
//	The six point-light face axes, +X,-X,+Y,-Y,+Z,-Z.
extern const Fvector r5_lv_face_axis[6];
//	The physical shadow-map size rungs, and the rung a requested size rounds up to.
extern const u32 g_r5_smap_bucket_sizes[4];
u32 r5_smap_bucket_index(u32 size);
BOOL r5_light_volume_geom_ensure();
void r5_light_volume_geom_destroy();
void r5_light_volume_xform(const Fvector& pos, const Fvector& dir, const Fvector& right,
                           float range, float cone, u32 shape, Fmatrix& out);
void r5_light_spatial_sphere(u32 shape, const Fvector& pos, const Fvector& dir,
                             float range, float cone, Fvector& out_P, float& out_R);
void r5_accum_texgen(const Fmatrix& wvp, Fmatrix& out_screen, Fmatrix& out_jitter);
void r5_accum_volume_xforms(const Fmatrix& volume);
void r5_accum_set_volume_xform(const Fmatrix& xform);
void r5_accum_set_corpus_constants();
void r5_accum_draw_volume(const R5AccumPass& pass, u32 shape, u32 stencil_ref = 0);
void r5_accum_shadow_xform(const Fmatrix& basis, float atlas, const R5SmapRect& tile, Fmatrix& out);
void r5_accum_lmap_xform(const Fmatrix& basis, float smapsize, Fmatrix& out);
R5SmapRect r5_whole_map_tile(u32 edge);
BOOL r5_accum_pass_compile(R5AccumPass& pass, LPCSTR ps_name, LPCSTR debug_name, bool smap_buckets = false);
BOOL r5_accum_mask_init();
void r5_accum_marker_reset(u32& marker_seq);
u32 r5_accum_mask_volume(u32& marker_seq, Irect* light_rect, const Fmatrix& volume_xform, u32 shape);
BOOL r5_light_scissor(const Fvector& cVS, float radius, u32 W, u32 H, Irect& out);

//	Defined in r5_rendertarget_sun.cpp.
//	The min/max reduction pass; its near list is bound to the sun's finest cascade.
extern R5Pass<STextureList* [2]> g_r5_minmax;
void r5_minmax_reduce(ref_rt& minmax, STextureList* src);
void r5_minmax_release_geom();
void r5_sun_shadow_xform(u32 cascade, const Fmatrix& inv_view, const Fvector& sun_dir_view, Fmatrix& out);

//	Defined in r5_rendertarget_ao.cpp.
void r5_ssao_release();

//	SMAP_size for the compiles this thread raises inside the scope, read by r5_build_shader_defines. 0
//	keeps the configured o.smapsize. Per thread: the model prefetch thread can create a shader while the
//	render thread is inside a scope, and must not pick up its size.
extern thread_local u32 g_r5_smap_size_override;
struct R5SmapSizeScope
{
    u32 prev;
    explicit R5SmapSizeScope(u32 size) : prev(g_r5_smap_size_override)
    {
        g_r5_smap_size_override = size;
    }
    ~R5SmapSizeScope()
    {
        g_r5_smap_size_override = prev;
    }
    R5SmapSizeScope(const R5SmapSizeScope&) = delete;
    R5SmapSizeScope& operator=(const R5SmapSizeScope&) = delete;
};

//	Resets RCache's world transform to identity when a light-volume phase ends, on every exit path.
struct R5VolumeXformScope
{
    ~R5VolumeXformScope()
    {
        RCache.set_xform_world(Fidentity);
    }
};

//	One row per spot light rendered this frame, up to R5_SPOT_SMAP_CENSUS_ROWS: the per-light
//	CPU/ring/caster breakdown. It bounds this diagnostic table, NOT rendering: a 9th and later shadowing
//	spot in one frame still renders and accumulates fully, just without a CPU/ring breakdown row.
//	Row index is the 0-based render-order ordinal (census_slot = n_smap_rendered before its increment).
//	The GPU row is per pack: VK_SpotSmapSlotName keys it by the pack ordinal, and its table cap is 8 too.
static constexpr u32 R5_SPOT_SMAP_CENSUS_ROWS = 8;
struct R5_SpotSmapSlotCensus
{
    u64 cpu_ticks = 0;
    u64 ring_bytes = 0;
    u32 pack = 0, tile_x = 0, tile_y = 0, tile_size = 0;
    u32 static_considered = 0, static_draws = 0, static_ssa_rejected = 0;
    u32 dynamic_considered = 0, dynamic_draws = 0;
    BOOL detail_ran = FALSE;
};

//	phase_accumulate's per-frame state: the counters, census tallies and cached
//	values the per-light routines below share. Filled by r5_accum_frame_begin and
//	read back by the stats feed and the periodic census log at the end of the phase.
struct R5AccumFrame
{
    Fmatrix inv_view;
    //	n_behind is the coarse z-reject that predates the scissor bound; n_offscreen is the bound's
    //	own empty-rect skip. They are reported separately so a missing-light report is
    //	attributable to one mechanism. R4's per-light occlusion-query visibility test
    //	(light::vis_prepare()/vis_update(), xrRender/light_vis.cpp) is not a reject counted here:
    //	its port is phase_occq plus the occlusion-query gate in the light loop
    //	(CRender::light_occq_visible), with its own census (g_occq_*). Where R4 runs it, it is
    //	redundant with the per-pixel att<=0 reject the point/spot accumulation shaders carry (see
    //	CLight_R5::m_hom, r5_light.h, for the chain, and why the bleed-through-walls fix is R4's
    //	sector-limited shadow-map content gather, light::export_ in lights_render.cpp).
    u32 n_point = 0, n_spot = 0, n_shadowing = 0, n_behind = 0, n_bounded = 0, n_offscreen = 0;
    CFrustum point_cull_cam;
    //	Debug tracking inside the light loop.
    float dbg_widest_range = 0.f, dbg_widest_cone = 0.f;
    float dbg_nearest_dist = 1e9f, dbg_nearest_range = 0.f, dbg_nearest_cone = 0.f;
    BOOL dbg_widest_spot = FALSE, dbg_nearest_spot = FALSE;
    //	Per-light spot shadow census: how many shadowing spots got a fresh depth pass this frame.
    //	A shadowing spot that survives the n_behind/n_offscreen culls skips it only when the
    //	occlusion gate drops it, or when !m_spot_smap_ok because the accumulation shader does not
    //	declare the map (reported at init; a map without an image ends the game instead).
    u32 n_smap_rendered = 0, n_smap_considered = 0, n_smap_draws = 0;
    //	Spot atlas packing: shadowing spots that took a tile, the packs they needed, and the summed
    //	tile area (fill = tile texels / (packs * atlas^2)).
    u32 n_spot_atlas_lights = 0, n_spot_packs = 0;
    u64 n_spot_tile_texels = 0;
    //	Admission: shadow-requesting lights (spot lights whole, point lights per face) dropped
    //	outright on a confirmed zero-caster capture (see render_spot_smap/render_point_smap's
    //	admission comment for the R4 derivation). There is no "degraded to unshadowed"
    //	counterpart: a required local map's production never self-truncates, and an allocation
    //	failure during one is a Debug.do_exit.
    u32 n_dropped_zero_caster = 0;
    //	Split of the above: n_dropped_zero_caster counts point lights per face (a point light with
    //	a dark face is still accumulated and counted in n_point), so it cannot reconcile n_shadowing
    //	against n_point + n_spot. These count whole lights.
    u32 n_spot_dropped_no_casters = 0, n_spot_dropped_occluded = 0;
    //	Point shadow census for the plots: lights with a captured face, and captured faces.
    u32 n_point_smap_lights = 0, n_point_smap_faces = 0;
    //	Lights the full admission drop below (r__dsgraph_render.cpp's gate, ported) removed from
    //	the frame entirely: a different count from n_shadowing.
    u32 n_lod_dropped = 0;
    //	Per-light census, -dxdebug only, one burst per 5 s: names WHICH lights rendered this frame
    //	(the aggregate cannot single out the torch from a wall lamp). The pointer is the identity
    //	key; position tells a stationary lamp from the moving headlamp across bursts.
    bool rank_census = false;
    R5_SpotSmapSlotCensus spot_smap_census[R5_SPOT_SMAP_CENSUS_ROWS] = {};
    //	Spot lights that drew a volumetric cone this frame (needs 'shadowed', the prerequisite of
    //	the shadow census above, and CLight_R5::draws_volumetric_cone).
    u32 n_vol_spot = 0;
    //	Counted at the same two sites as n_vol_spot, so the two are always equal.
    u32 n_vol_spot_shadowed_draws = 0;
    //	Breakdown of the volumetric-cone gate (L->is_shadowing() && m_vol_spot_ready &&
    //	L->draws_volumetric_cone(), n_vol_capable, then a shadow map this frame, n_vol_shadowed):
    //	n_vol_spot alone says how many cones drew, not which term dropped the rest.
    u32 n_vol_considered = 0, n_vol_shadowed = 0, n_vol_capable = 0;
    //	Point-volumetric shadow parity, shaped like the spot counters with n_vol_point_shadowed in
    //	place of a 'shadowed' term. It counts the same lights as n_vol_point: a point cone is drawn
    //	only from its faces' own shadow maps.
    u32 n_vol_point = 0, n_vol_point_considered = 0, n_vol_point_capable = 0, n_vol_point_shadowed = 0;
    //	Colour-clear consumptions so far this frame. The accumulator and volumetric clears are
    //	already consumed; the light loop must add ZERO. Any additional clear means a clear armed
    //	elsewhere was consumed by a scope reopened inside the loop, discarding every light
    //	accumulated so far, which the light counters (draws issued, not retained) cannot show.
    u32 clears_before_loop = 0;
    //	Light draws that landed somewhere other than rt_Accumulator (checked at the surface
    //	Render() call).
    u32 n_wrong_rt = 0;
    //	Reflected/GI samples drawn this frame: R4's census has no direct counterpart, so a
    //	separate counter with its own line.
    u32 n_gi_reflected = 0;
    //	R4's fog-distance reject (Light_DB.cpp add_light): a light beyond the environment's fog
    //	distance never reaches export_() on R4 and never accumulates. Not folded into
    //	n_lod_dropped: a different gate and reason.
    u32 n_fog_rejected = 0;
    //	Null env alone, separate from n_fog_rejected: exposes the null-env path for a future
    //	fail-open/fail-closed decision without changing the current fail-closed policy (every light
    //	is rejected in r5_accum_admit_light when fog_env is null).
    u32 n_fog_env_null = 0;
    //	Squared, in the units of the compare in r5_accum_admit_light; -1 when the gate saw no
    //	candidate, so the census prints n/a instead of a false 0 m.
    float f_fog_farthest_sq = -1.f;
    //	Lights that REACHED the fog compare, so a zero drop is read against a real denominator.
    u32 n_fog_candidates = 0;
    //	R4 reads CurrentEnv unguarded in that gate and would crash without one; R5 fails CLOSED
    //	(as UpdateStaticLightFeed's identical guard does): no environment means this gate rejects
    //	every light this frame, never admits every distance.
    const CEnvDescriptorMixer* fog_env = nullptr;
    //	R4's r4_full_detail_distance_scale range for this frame, and the lights it dropped after the fog gate.
    R5FullDetail full_detail;
    u32 n_detail_rejected = 0;
    //	R4's other admission-line term (the sector-visibility half beside the get_LOD() gate in
    //	r5_accum_admit_light), counted apart from n_lod_dropped and n_fog_rejected: a different
    //	R4 rejection reason.
    u32 n_sector_rejected = 0;
    //	Population that reached and PASSED the sector gate, so a zero rejection count is read
    //	against a real denominator (as n_fog_candidates).
    u32 n_sector_admitted = 0;
};

//	One local light's state across the per-light routines of phase_accumulate:
//	the view-space placement and screen bound from accum_light_bounds, the
//	shadow outcome the spot/point routines hand to the GI and volumetric steps.
struct R5AccumLight
{
    Fvector posVS;
    float invRangeSq;
    Irect rect{};
    BOOL have_rect = FALSE;
    BOOL is_spot = FALSE;
    //	Set by the surface pass and read again by the volumetric cone that follows it for the same
    //	light.
    BOOL shadowed = FALSE;
    //	Which of the sites that write `shadowed` produced this frame's value, for the flip record.
    //	A string literal set where the decision is made, never re-derived at the record: when every
    //	gate input is identical across a flip, the site is all that can explain it. Ungated (one
    //	pointer store per light); gating on RenderDebug::Enabled() would make the first record after
    //	a console toggle report a stale site.
    LPCSTR shadowed_site = "gate_not_entered";
    //	R4 bForward_Shadows for this spot (render_spot_smap's out_transluent, r5.h): selects
    //	SE_L_TRANSLUENT at the accumulate pass pick.
    BOOL spot_transluent = FALSE;
    //	Spot atlas plan: a shadowing spot that passed the occlusion gate takes a tile (size from
    //	r5_compute_smap_size, position from the packer) in pack `pack`. smap_any_casters is the
    //	admission signal render_spot_smap reports.
    BOOL atlas_candidate = FALSE;
    BOOL smap_any_casters = FALSE;
    R5SmapRect tile;
    u32 pack = ~0u;
    //	Identity, not uninitialized: the unshadowed-no-cookie path never overwrites this but still
    //	uploads it, and the shader gates every read on its own shadow/cookie enables, so the value
    //	is never consumed there. Uploading uninitialized stack bytes would be UB and put garbage
    //	floats in the constant ring.
    Fmatrix light_vp = Fidentity;
    //	The point branch issues its OWN per-face draw for every rendered face, with its own
    //	per-draw rt_Accumulator landing check. This flag tells the shared check after the if/else to
    //	skip itself when that loop already ran one per face.
    BOOL point_faces_checked = FALSE;
    //	Point-volumetric-shadow parity: hoisted out of the point branch like shadowed/light_vp
    //	above, since the shared volumetric draw after the branch needs this SAME light's per-face
    //	point shadow state (which faces rendered this frame, and their build_point_xform matrices)
    //	to shadow its cone, not a zeroed default.
    BOOL point_shadow_active = FALSE;
    Fmatrix face_xform[6];
    BOOL face_rendered[6] = {FALSE, FALSE, FALSE, FALSE, FALSE, FALSE};
    //	Admission: the per-face analogue of the spot admission. R4 admits each OMNIPART sub-light
    //	independently (see render_point_smap). face_admitted FALSE drops this face's draw entirely
    //	(confirmed zero caster, no cone to draw: its wedge goes dark this frame, as R4). There is no
    //	degraded/truncated counterpart: a face's map never self-truncates, and an allocation
    //	failure during its production is a Debug.do_exit (render_point_smap), not a state this
    //	loop observes.
    BOOL face_admitted[6] = {TRUE, TRUE, TRUE, TRUE, TRUE, TRUE};
    //	R4 bForward_Shadows for this face (render_point_smap's out_transluent, r5.h): selects
    //	SE_L_TRANSLUENT at the per-face accumulate draw instead of SE_L_NORMAL/FULLSIZE.
    BOOL face_transluent[6] = {FALSE, FALSE, FALSE, FALSE, FALSE, FALSE};
    //	Set for each face that actually ISSUED its wedge draw. R4 fires render_indirect once per
    //	child it accumulates and never for a dropped child, so this (not face_rendered, which only
    //	says the capture ran) is the per-face GI draw list.
    BOOL face_accumulated[6] = {FALSE, FALSE, FALSE, FALSE, FALSE, FALSE};
    bool point_any_face = false;
    //	Faces the camera cull skipped (never submitted to render_point_smap, so face_rendered stays
    //	FALSE) and the whole-light verdict. Kept apart from failed faces (render_point_smap returned
    //	rendered == FALSE) because the two mean opposite things for the degrade guard.
    BOOL face_cam_culled[6] = {FALSE, FALSE, FALSE, FALSE, FALSE, FALSE};
    BOOL point_light_all_culled = FALSE;
};

//	What one prewarmed pipeline is keyed by besides its pass: the attachment formats of the scope its draw
//	opens.
struct R5AccumWarmScope
{
    u32 count = 0;
    VkFormat color[4] = {VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED,
                         VK_FORMAT_UNDEFINED};
    VkFormat depth = VK_FORMAT_UNDEFINED;
};

inline VkFormat r5_warm_color_format(ref_rt& rt)
{
    return (rt && rt->pRT) ? RenderTargetsVK.FormatOf((VkImageView)rt->pRT) : VK_FORMAT_UNDEFINED;
}

//	r5_set_single_RT(color, rt_Depth): one colour target, the scene depth. An empty scope (count 0)
//	means a target is missing and nothing is emitted.
inline R5AccumWarmScope r5_warm_scope_single(ref_rt& color, ref_rt& depth)
{
    R5AccumWarmScope s;
    const VkFormat c = r5_warm_color_format(color);
    const VkFormat d = (depth && depth->pZRT) ? RenderTargetsVK.FormatOf((VkImageView)depth->pZRT)
                                              : VK_FORMAT_UNDEFINED;
    if (VK_FORMAT_UNDEFINED == c || VK_FORMAT_UNDEFINED == d)
        return s;
    s.count = 1;
    s.color[0] = c;
    s.depth = d;
    return s;
}

//	Offers one pass to the prewarm; does nothing for a pass that did not build or a scope with no target.
struct R5AccumWarmEmitter
{
    R5PrewarmEmitFn emit;
    void* ctx;

    void one(SVS* vs, VkShaderModule ps, const vkState* state, const R_constant_table* table,
             LPCSTR name, const SDeclaration* decl, const R5AccumWarmScope& sc) const
    {
        if (!sc.count || !vs || VK_NULL_HANDLE == ps || !state || !decl)
            return;
        R5PrewarmPassDesc d;
        d.vs = vs;
        d.ps = ps;
        d.state = state;
        d.decl = decl;
        d.ctable = table;
        d.ps_name = name;
        d.color_count = sc.count;
        for (u32 i = 0; i < 4; ++i)
            d.color[i] = sc.color[i];
        d.depth = sc.depth;
        emit(d, ctx);
    }

    //	The same pass over each light-volume hull in `shapes` (bit per R5_LV_*). The three hulls
    //	share one POSITION declaration, so the key is identical and is emitted once.
    void hulls(const R5AccumPass& p, VkShaderModule ps, u32 shapes, const R5AccumWarmScope& sc) const
    {
        const SDeclaration* seen[R5_LV_COUNT] = {};
        u32 n_seen = 0;
        for (u32 k = 0; k < R5_LV_COUNT; ++k)
        {
            if (!(shapes & (1u << k)) || !g_r5_lv_geom[k] || !g_r5_lv_geom[k]->dcl)
                continue;
            const SDeclaration* decl = g_r5_lv_geom[k]->dcl._get();
            bool dup = false;
            for (u32 i = 0; i < n_seen; ++i)
                dup = dup || seen[i] == decl;
            if (dup)
                continue;
            seen[n_seen++] = decl;
            one(p.vs, ps, p.state, &p.table, p.dbg, decl, sc);
        }
    }

    //	Point shadow-sampling elements: one body per shadow-map size rung, and a draw takes the rung of
    //	whatever face map its light renders, so every rung is live.
    void buckets(const R5AccumPass& p, u32 shapes, const R5AccumWarmScope& sc) const
    {
        for (VkShaderModule ps : p.ps_bucket)
            hulls(p, ps, shapes, sc);
    }
};

//	Each subsystem's share of r5_accum_collect_prewarm, defined beside the statics it offers.
void r5_warm_sun_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt);
void r5_warm_vol_sun_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt);
void r5_warm_vol_cone_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt, bool reduced, bool lv_ready);
void r5_warm_sunshafts_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt);
void r5_warm_rain_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt);
