//	r5_scene_static.cpp - the static half of CRender's scene pass: walk tables, camera walk, admission, the
//	state-sorted G-buffer draw and its reports, the LOD impostors and the scope output-layout guard. Every exit of
//	render_static_admit is counted (see the head of r5_scene.cpp).

#include "stdafx.h"
#include "r5.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../../xrEngine/environment.h"
#include "../xrRender/flod.h"
#include "../xrRenderVK/vkLog.h"
#include "../xrRenderVK/vkDrawTimer.h"
#include "r5_internal.h"

R5FullDetail r5_full_detail_latch()
{
    R5FullDetail fd;
    if (ps_r4_full_detail_distance_scale >= 1.f || !g_pGamePersistent || !g_pGamePersistent->Environment().CurrentEnv)
        return fd;
    fd.far_plane = g_pGamePersistent->Environment().CurrentEnv->far_plane;
    fd.range = std::max(100.f, fd.far_plane * ps_r4_full_detail_distance_scale);
    fd.on = true;
    return fd;
}

namespace
{
    //	A visual beyond the full-detail range whose screen area is under the (range-scaled) SSA discard.
    //	MT_LOD parents are exempt so the engine's billboard/children selection stays alive past the range;
    //	eIgnoreOptimization visuals are exempt as everywhere else.
    bool r5_full_detail_reject_static(const R5FullDetail& fd, dxRender_Visual* V)
    {
        if (!fd.on || V->flags.test(IRenderVisualFlags::eIgnoreOptimization) || V->Type == MT_LOD)
            return false;
        const float distSQ = Device.vCameraPosition.distance_to_sqr(V->vis.sphere.P) + EPS;
        const float R = V->vis.sphere.R;
        const float nearest = _sqrt(distSQ) - R;
        if (nearest <= fd.range)
            return false;
        const float ssa = R * R / distSQ;
        const float transition = clampr((nearest - fd.range) / std::max(1.f, fd.far_plane - fd.range), 0.f, 1.f);
        return ssa <= r_ssaDISCARD * (1.f + transition * 11.f);
    }
}

//	Port of R__dsgraph_render_lods.cpp for m_lods: the _setup_zb = true arm only (ascending ssa sort,
//	LMODELS elements); R1's blended arm has no R5 analogue. Entries carry their element resolved at walk
//	time, so redundancy grouping compares those pointers rather than re-indexing shader->E per impostor
//	(same grouping, one less indirection).
void CRender::render_scene_lods()
{
    if (m_lods.empty())
        return;

    std::sort(m_lods.begin(), m_lods.end(),
              [](const LODEntry& a, const LODEntry& b)
              {
                  return a.ssa < b.ssa;
              });

    FLOD* firstV = (FLOD*)m_lods[0].v;
    if (!firstV->geom)
        return;
    ShaderElement* cur_S = m_lods[0].e;
    float ssaRange = r_ssaLOD_A - r_ssaLOD_B;
    if (ssaRange < EPS_S)
        ssaRange = EPS_S;

    const u32 uiVertexPerImposter = 4;
    const u32 uiImpostersFit = RCache.Vertex.GetSize() / (firstV->geom->vb_stride * uiVertexPerImposter);
    if (!uiImpostersFit)
        return;

    static xr_vector<int> lod_groups;

    for (u32 i = 0; i < m_lods.size();)
    {
        const u32 iBatchSize = _min((u32)m_lods.size() - i, uiImpostersFit);
        const u32 batch_first = i;
        int cur_count = 0;
        u32 vOffset;
        FLOD::_hw* V = (FLOD::_hw*)RCache.Vertex.Lock(iBatchSize * uiVertexPerImposter,
                                                      firstV->geom->vb_stride, vOffset);

        for (u32 j = 0; j < iBatchSize; ++j, ++i)
        {
            LODEntry& P = m_lods[i];

            if (P.e == cur_S)
                cur_count++;
            else
            {
                lod_groups.push_back(cur_count);
                cur_S = P.e;
                cur_count = 1;
            }

            //	SSA-band crossfade alpha, as in R4.
            const float ssaDiff = P.ssa - r_ssaLOD_B;
            const float scale = ssaDiff / ssaRange;
            const int iA = iFloor((1 - scale) * 255.f);
            const u32 uA = u32(clampr(iA, 0, 255));

            FLOD* lodV = (FLOD*)P.v;
            Fvector Ldir, shift;
            Ldir.sub(lodV->vis.sphere.P, Device.vCameraPosition).normalize();
            shift.mul(Ldir, -.5f * lodV->vis.sphere.R);

            //	Two best-facing of the eight prebuilt facets.
            FLOD::_face* facets = lodV->facets;
            svector<std::pair<float, u32>, 8> selector;
            for (u32 s = 0; s < 8; s++)
                selector.push_back(mk_pair(Ldir.dotproduct(facets[s].N), s));
            static auto sort_pred = [](const std::pair<float, u32>& _1,
                                       const std::pair<float, u32>& _2)
            {
                return _1.first < _2.first;
            };
            std::sort(selector.begin(), selector.end(), sort_pred);

            const float fA = selector[7].first;
            const float fB = selector[6].first;
            const float fC = selector[5].first;
            const u32 id_best = selector[7].second;
            const u32 id_next = selector[6].second;

            const float alpha = 0.5f + 0.5f * (1 - (fB - fC) / (fA - fC));
            const int iF = iFloor(alpha * 255.5f);
            const u32 uF = u32(clampr(iF, 0, 255));

            FLOD::_face& FA = facets[id_best];
            FLOD::_face& FB = facets[id_next];
            static const int vid[4] = {3, 0, 2, 1};
            for (u32 vit = 0; vit < 4; vit++)
            {
                const int id = vid[vit];
                V->p0.add(FB.v[id].v, shift);
                V->p1.add(FA.v[id].v, shift);
                V->n0 = FB.N;
                V->n1 = FA.N;
                V->sun_af = color_rgba(FB.v[id].c_sun, FA.v[id].c_sun, uA, uF);
                V->t0 = FB.v[id].t;
                V->t1 = FA.v[id].t;
                V->rgbh0 = FB.v[id].c_rgb_hemi;
                V->rgbh1 = FA.v[id].c_rgb_hemi;
                V++;
            }
        }
        lod_groups.push_back(cur_count);
        RCache.Vertex.Unlock(iBatchSize * uiVertexPerImposter, firstV->geom->vb_stride);

        RCache.set_xform_world(Fidentity);
        //	No apply_lmaterial here ON PURPOSE: R4's render_lods draws its impostors the same way, so LOD
        //	pixels inherit the last-applied L_material on both renderers. Parity means the same picture.
        for (u32 uiPass = 0; uiPass < SHADER_PASSES_MAX; ++uiPass)
        {
            u32 current = batch_first;
            u32 vCurOffset = vOffset;
            for (const int p_count : lod_groups)
            {
                ShaderElement* E = m_lods[current].e;
                if (uiPass < E->passes.size())
                {
                    RCache.set_Element(E, uiPass);
                    RCache.set_Geometry(firstV->geom);
                    //	This path draws through a raw batch rather than a per-visual render call, so the demand
                    //	helper (which only instruments per-visual call sites) needs an explicit touch. m_lods is
                    //	sorted ascending by ssa and `lod_groups` groups are contiguous runs within that order,
                    //	so the LAST entry in this run carries the group's max ssa. Impostor billboards, not
                    //	walls/floors, but real textures with a real mip chain.
                    r5_vk_demand_touch_pass(E->passes[uiPass]._get(), m_lods[current + p_count - 1].ssa,
                                            0, EVkDemandPath::Lods);
                    RCache.Render(D3DPT_TRIANGLELIST, vCurOffset, 0, 4 * p_count, 0, 2 * p_count);
                    RCache.stat.scene.s_flora_lods.add(4 * p_count);
                }
                current += p_count;
                vCurOffset += 4 * p_count;
            }
        }
        lod_groups.clear();
    }
}

//	Scope/shader output-layout guard. An element whose pixel shader writes an SV_Target slot past the staged targets
//	silently drops that output (deffer_particle in a 1-attachment scope lost the colour target).
//	N > M is the actionable direction; N < M is legal unless the caller proved the element is forward-class
//	(world non-particle, iPriority/2 != 0) and its pass declares exactly one output, which can only mean a forward shader
//	inside the deferred scope. Callers that have not proven the class pass forward_class=false.
//	Wall-clock throttled, deduped per shader name per window; the dedup set resets on the tick a line prints, or a cap
//	filled during the loading screen would go permanently silent.
static u32 s_scope_report_next = 0;
static LPCSTR s_scope_seen[16];

void r5_report_scope_mismatch(const SPS* ps, u32 scope_attachments, bool forward_class)
{
    if (!ps)
        return;
    const bool over = ps->ps_outputs > scope_attachments;
    const bool under = forward_class && ps->ps_outputs == 1 && scope_attachments > 1;
    if (!over && !under)
        return; // outputs all land in an attachment, or an unproven short-fall: not this class

    const u32 now = Device.dwTimeGlobal;
    if (now >= s_scope_report_next)
    {
        s_scope_report_next = now + 10000; // 10 s window
        for (LPCSTR& e : s_scope_seen)
            e = nullptr; // re-arm the dedup set on the same tick a line may print
    }
    LPCSTR name = ps->cName.c_str();
    bool claimed = false;
    for (LPCSTR& e : s_scope_seen)
    {
        if (e == name)
            return; // already reported this window
        if (!e)
        {
            e = name;
            claimed = true;
            break;
        }
    }
    if (!claimed)
        return; // every slot taken: nothing would stop this name printing on each call
    if (over)
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK scope: '%s' PS declares %u outputs, scope has %u attachments",
                    name, ps->ps_outputs, scope_attachments);
    else
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK scope: '%s' forward-class PS declares 1 output, deferred scope has %u attachments",
                    name, scope_attachments);
}

//	The STAGED render-target bindings are the scope the next draw will open (the draw commits them on its first Render,
//	after this check). The committed scope (RenderScopeVK) is the wrong comparison: phase_scene_begin stages the G-buffer
//	bindings without opening the scope, so the first draw of every frame would be measured against the previous
//	(one-attachment sky) scope and report a mismatch that never happens at rasterization.
u32 r5_staged_color_count()
{
    u32 count = 0;
    for (u32 i = 0; i < 4; ++i)
        if (RCache.get_RT(i))
            ++count;
    return count;
}

//	Clusters passes that share shaders and state (see FlatGroup). High 32 bits = hash of (vs, ps), low 32 = hash of
//	the state. A hash, not an ordering of the pointers: it only has to be equal for equal inputs. A collision at worst
//	interleaves two clusters; it cannot break the order because p still follows it in the comparison.
static u64 r5_flat_pipe_key(const SPass* P)
{
    const auto mix = [](u64 x)
    {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return x;
    };
    const u64 vs = reinterpret_cast<uintptr_t>(P->vs._get());
    const u64 ps = reinterpret_cast<uintptr_t>(P->ps._get());
    const u64 st = reinterpret_cast<uintptr_t>(P->state._get());
    const u64 shader = mix(vs ^ (mix(ps) + 0x9E3779B97F4A7C15ULL));
    return (shader & 0xFFFFFFFF00000000ULL) | (mix(st) >> 32);
}

//	FlatDraw::depth_q, computed once per visual at collect time.
static u16 r5_flat_depth_q(float dist_sq)
{
    float d = _sqrt(dist_sq);
    //	Written so NaN (every comparison false) and +inf both take the clamp.
    if (!(d < 32767.f))
        d = 32767.f;
    if (!(d > 0.f))
        d = 0.f;
    return u16(d * 2.f);
}

//	Flat draw sort (see the draw phase of render_scene_static for the key order and why it is legal). pipe_key,
//	ctable_key and tex_key are pure functions of p, so they are read from the SPass once, when its group is created. A
//	frame has only ~250-330 distinct (pass, p) pairs against thousands of entries, so the pairs are ranked once with the
//	full comparator and entries bucketed by rank; only (depth_q, v) is left to a per-bucket std::sort. The result equals
//	std::sort over (pass, pipe_key, ctable_key, tex_key, p, depth_q, v), a total order on distinct entries ((pass, v) is
//	unique). Scratch is file-static and kept, so a steady-state frame allocates nothing.
namespace
{
    struct FlatGroup
    {
        SPass* p;
        u64 pipe_key; // r5_flat_pipe_key(p)
        //	p->constants and p->T, compared by address only. They rank between pipe_key and p so distinct SPasses that share
        //	a constant table or a texture list land adjacent and set_Constants / set_Textures early-out between them.
        const void* ctable_key;
        const void* tex_key;
        u32 count;
        u32 start;  // first slot of this group's bucket in the sorted array
        u32 cursor; // next free slot while scattering
        u16 pass;
    };

    struct FlatSortStats
    {
        u32 groups;
    };
} // namespace

static xr_vector<FlatGroup> s_flat_groups;
static xr_vector<u32> s_flat_group_order;          // group indices in rank order
static xr_vector<u32> s_flat_group_of;             // per entry: its group index
static xr_vector<u32> s_flat_group_table;          // open addressing over (pass, p): group index + 1, 0 = empty
static xr_vector<CRender::FlatDraw> s_flat_sorted; // swapped with m_flat_draws, both keep their capacity

static FlatSortStats r5_flat_sort(xr_vector<CRender::FlatDraw>& draws)
{
    typedef CRender::FlatDraw FlatDraw;
    const u32 n = u32(draws.size());
    if (n < 2)
        return {n};
    FlatSortStats stats = {0};

    const auto hash = [](const SPass* p, u16 pass) -> u64
    {
        const u64 k = u64(reinterpret_cast<uintptr_t>(p)) ^ (u64(pass) * 0x9E3779B97F4A7C15ULL);
        return k * 0xff51afd7ed558ccdULL;
    };

    xr_vector<FlatGroup>& groups = s_flat_groups;
    groups.clear();
    if (s_flat_group_of.size() < n)
        s_flat_group_of.resize(n);

    //	Table size is a power of two kept across frames (never shrunk), starting at 1024 slots, doubled
    //	whenever the groups pass half of it so probes stay short on a frame with unusually many distinct
    //	passes.
    u32 bits = 10;
    while ((size_t(1) << bits) < s_flat_group_table.size())
        ++bits;
    s_flat_group_table.assign(size_t(1) << bits, 0);

    for (u32 i = 0; i < n; ++i)
    {
        const FlatDraw& d = draws[i];
        const u32 mask = u32((size_t(1) << bits) - 1);
        u32 slot = u32(hash(d.p, d.pass) >> (64 - bits));
        for (;; slot = (slot + 1) & mask)
        {
            const u32 e = s_flat_group_table[slot];
            if (e == 0)
            {
                s_flat_group_table[slot] = u32(groups.size()) + 1;
                s_flat_group_of[i] = u32(groups.size());
                groups.push_back({d.p, r5_flat_pipe_key(d.p), static_cast<const void*>(d.p->constants._get()),
                                  static_cast<const void*>(d.p->T._get()), 1, 0, 0, d.pass});
                break;
            }
            FlatGroup& g = groups[e - 1];
            if (g.p == d.p && g.pass == d.pass)
            {
                ++g.count;
                s_flat_group_of[i] = e - 1;
                break;
            }
        }
        if (groups.size() * 2 > (size_t(1) << bits))
        {
            ++bits;
            s_flat_group_table.assign(size_t(1) << bits, 0);
            const u32 grown_mask = u32((size_t(1) << bits) - 1);
            for (u32 g = 0; g < groups.size(); ++g)
            {
                u32 s = u32(hash(groups[g].p, groups[g].pass) >> (64 - bits));
                while (s_flat_group_table[s])
                    s = (s + 1) & grown_mask;
                s_flat_group_table[s] = g + 1;
            }
        }
    }

    //	Rank the groups with the entry comparator's own first five keys, in its order. Two distinct groups
    //	never tie: the last key is p and (pass, p) is the group identity.
    xr_vector<u32>& order = s_flat_group_order;
    const u32 group_count = u32(groups.size());
    order.resize(group_count);
    for (u32 g = 0; g < group_count; ++g)
        order[g] = g;
    std::sort(order.begin(), order.end(),
              [&groups](u32 ia, u32 ib)
              {
                  const FlatGroup& a = groups[ia];
                  const FlatGroup& b = groups[ib];
                  if (a.pass != b.pass)
                      return a.pass < b.pass;
                  if (a.pipe_key != b.pipe_key)
                      return a.pipe_key < b.pipe_key;
                  if (a.ctable_key != b.ctable_key)
                      return std::less<const void*>()(a.ctable_key, b.ctable_key);
                  if (a.tex_key != b.tex_key)
                      return std::less<const void*>()(a.tex_key, b.tex_key);
                  return std::less<SPass*>()(a.p, b.p);
              });
    u32 running = 0;
    for (u32 r = 0; r < group_count; ++r)
    {
        FlatGroup& g = groups[order[r]];
        g.start = g.cursor = running;
        running += g.count;
    }
    stats.groups = group_count;

    xr_vector<FlatDraw>& out = s_flat_sorted;
    if (out.size() < n)
        out.resize(n);
    for (u32 i = 0; i < n; ++i)
        out[groups[s_flat_group_of[i]].cursor++] = draws[i];
    for (u32 r = 0; r < group_count; ++r)
    {
        const FlatGroup& g = groups[order[r]];
        if (g.count > 1)
            std::sort(out.begin() + g.start, out.begin() + (g.start + g.count),
                      [](const FlatDraw& a, const FlatDraw& b)
                      {
                          if (a.depth_q != b.depth_q)
                              return a.depth_q < b.depth_q;
                          return std::less<dxRender_Visual*>()(a.v, b.v);
                      });
    }
    //	`out` may be longer than n from a bigger earlier frame; the stale tail is dropped, not read.
    draws.swap(out);
    draws.resize(n);
    return stats;
}

//	State render_scene_static's phases share: the walk and draw counters, the nearest-rejection census, the walk
//	timers and the camera sector walk's result. Built once per call, in render_scene_static.
struct R5StaticFrame
{
    R5StaticFrame(xr_set<u64>& tiny_set, xr_set<u64>& lod_set) : seen_tiny(tiny_set), seen_lod(lod_set)
    {
    }

    u32 sectors_reached = 0;
    SectorTraverseStats camera_walk_stats{};

    u32 drawn = 0, skipped = 0, culled = 0, tiny = 0,
        skip_hier = 0, skip_lod = 0, nulls = 0, b2f_forward = 0, water_ssfx = 0,
        wmarks = 0, lods = 0, distort_only = 0, pass_draws = 0,
        hom_tests = 0, hom_rasters = 0;
    u32 by_type[16] = {};
    //	Static population census: local, not `static`, matching by_type's per-frame-then-print convention;
    //	printed in this function's -dxdebug report block.
    u32 static_ssa_hist[8] = {};
    u32 static_lod_hist[4] = {};
    //	Flora-specific census: partitions flora_considered exactly into flora_admitted (>=1 real pass queued) + flora_routed
    //	(queued into the water/forward/wmark/3DSS-scope lists instead of m_flat_draws; diverted, not rejected) plus the
    //	rejection buckets below, scoped to MT_TREE_ST/MT_TREE_PM so a paired VK/DX capture can name the gate behind a flora
    //	gap. flora_drawn counts only THIS walk's sorted draw loop and cannot see flora_routed entries drawn by other passes,
    //	so flora_drawn == flora_admitted holds exactly when flora_routed is 0 (every shipped tree blender,
    //	Blender_tree.cpp); otherwise it undercounts by that amount, and the log line says so.
    u32 flora_considered = 0, flora_admitted = 0, flora_routed = 0, flora_drawn = 0,
        flora_rej_no_shader = 0, flora_rej_ssa = 0, flora_rej_no_element = 0;
    //	The dedup sets are function-scope statics of render_scene_static.
    xr_set<u64>& seen_tiny;
    xr_set<u64>& seen_lod;
    //	Nearest thing each rejection disposition discarded this frame, so a close rejection stands out
    //	against the distant clutter that is meant to be dropped. Reset per frame, not per report window: the
    //	point is where the player is standing right now.
    float near_hier = 1e30f, near_lod = 1e30f;
    dxRender_Visual* near_hier_v = nullptr;
    dxRender_Visual* near_lod_v = nullptr;
    CTimer walk, prof;
    float t_element = 0.f, t_render = 0.f;
};

//	render_scene_static: drops last frame's stashes and rebinds the world/view/projection transforms.
void CRender::render_static_reset()
{
    //	Dropped rather than drained: if a frame collects water, distortion, wallmarks, LOD billboards or
    //	emissive elements and never reaches the pass that draws them, these pointers must not survive into
    //	the next one (a level unload frees the visuals behind them).
    m_emissive.clear();
    m_water.clear();
    m_distort.clear();
    m_forward.clear();
    m_renderable_ui.clear();
    m_wmarks.clear();
    m_lods.clear();
    m_particles_forward.clear();
    m_flat_draws.clear();
    m_faded_portals.clear();
    //	3DSS: dropped for the identical reason, even when scope_3D_fake_enabled is off (a
    //	level-unload/vid_restart edge could otherwise strand a pointer from a frame where the cvar was on).
    m_scope_back.clear();
    g_r5_cam_deferred.clear();
    m_scope_zwrite.clear();
    m_scope_reticle.clear();
    m_hud_mask.clear();
    m_after_upscaling.clear();
    //	Explicit rebind, where R4's scene pass has none (its dsgraph relies on RCache's SetCacheXform cache). Same VALUE:
    //	nothing writes Device.mView between device.cpp's Matrices block and this frame's Render(). Required here because
    //	R5's Vulkan constant upload has no implicit per-draw cache flush: the value must be pushed before the ring is
    //	consumed.
    RCache.set_xform_world(Fidentity);
    RCache.set_xform_view(Device.mView);
    RCache.set_xform_project(Device.mProject);
}

//	render_scene_static: rebuilds the per-level walk tables when the level changed.
void CRender::render_static_level_tables()
{
    //	Per-level walk tables, rebuilt when the level changes. g_pGameLevel is a fresh IGame_Level every load (including a
    //	same-level quickload), so comparing it catches tables pointing at visuals level_Unload already freed. The size check
    //	is not redundant: xr_delete followed by NEW_INSTANCE can return the SAME address, and the pointer compare alone would
    //	keep a table built against the previous level's Visuals[]. level_Unload clears the pair for the same reason it
    //	clears m_distort.
    if ((void*)g_pGameLevel != m_walk_level || m_walk_child_begin.size() != Visuals.size() + 1)
    {
        m_walk_level = (void*)g_pGameLevel;
        xr_unordered_map<dxRender_Visual*, u32> index_of;
        index_of.reserve(Visuals.size());
        for (u32 i = 0; i < Visuals.size(); ++i)
            index_of[Visuals[i]] = i;

        //	Same rebuild, same gate (see m_sun_castable in r5.h): a forward pass over the just-(re)built
        //	Visuals[], pre-evaluating render_scene_smap's sun-loop static gate once per level instead of once
        //	per cascade per frame (3x/frame). Any entry excluded here would have hit that loop's own first
        //	`continue` every time regardless of cascade, sector or frustum, so dropping it from the index is
        //	behaviour-preserving by construction.
        m_sun_castable.clear();
        m_sun_castable.reserve(Visuals.size());
        for (u32 i = 0; i < Visuals.size(); ++i)
        {
            dxRender_Visual* Vi = Visuals[i];
            if (!Vi || MT_HIERRARHY == Vi->Type || MT_LOD == Vi->Type || !Vi->shader ||
                Vi->flags.test(IRenderVisualFlags::eNoShadow))
                continue;
            m_sun_castable.push_back(i);
        }

        //	Dense walk tables (see m_walk_* in r5.h), same rebuild, same index_of. CSR child lists from
        //	get_children() (null and out-of-Visuals[] children dropped) and each sector's root as a Visuals[]
        //	index. Read-only until the next level, so the shadow-cull workers share them lock-free.
        m_walk_child_begin.assign(Visuals.size() + 1, 0);
        m_walk_children.clear();
        for (u32 i = 0; i < Visuals.size(); ++i)
        {
            m_walk_child_begin[i] = u32(m_walk_children.size());
            dxRender_Visual* Vi = Visuals[i];
            xr_vector<IRenderVisual*>* kids = Vi ? Vi->get_children() : nullptr;
            if (!kids)
                continue;
            for (IRenderVisual* c : *kids)
            {
                if (!c)
                    continue;
                auto it = index_of.find(static_cast<dxRender_Visual*>(c));
                if (it != index_of.end())
                    m_walk_children.push_back(it->second);
            }
        }
        m_walk_child_begin[Visuals.size()] = u32(m_walk_children.size());
        m_walk_sector_root.assign(m_sectors.size(), R5_NO_VISUAL);
        for (CSector_R5& sec : m_sectors)
        {
            if (!sec.root)
                continue;
            auto it = index_of.find(sec.root);
            if (it != index_of.end())
                m_walk_sector_root[sec.id] = it->second;
        }
    }
}

//	render_scene_static: the frame's one portal-clipped traverse from the camera's sector.
void CRender::render_static_camera_sectors(R5StaticFrame& ctx)
{
    //	ONE portal-clipped traverse per frame, seeded at the camera's current sector with the camera frustum: R4's
    //	GMBase.traverse(pLastSector, ViewBase, ...), options TQ_HOM|TQ_SSA|TQ_FADE matching VQ_HOM+VQ_SSA+VQ_FADE. The map
    //	feeds BOTH this walk's admission and render_scene_dynamic/particles' (R4's single traverse feeds both captures);
    //	neither re-traverses. `out_faded` -> &m_faded_portals receives every portal r__sector.cpp's fade_portal would stash;
    //	fade_portals_render() (r5_sectors.cpp, R4's fade_render() slot) drains it from render_scene_forward().
    m_camera_sector_frustums.reset(m_sectors.size());
    struct StaticSectorCollector
    {
        u32* count;
        void on_sector(CSector_R5*)
        {
            ++*count;
        }
    } sector_collector{&ctx.sectors_reached};
    TraverseSectors(pLastSector, ViewBase, Device.vCameraPosition, Device.mFullTransform,
                    xr_make_delegate(&sector_collector, &StaticSectorCollector::on_sector),
                    &ctx.camera_walk_stats, TQ_HOM | TQ_SSA | TQ_FADE, &m_faded_portals, &m_camera_sector_frustums);
    R5_TraverseReport(pLastSector, Device.vCameraPosition, TQ_HOM | TQ_SSA | TQ_FADE, ctx.camera_walk_stats);
}

//	render_scene_static: the hierarchical camera walk that yields the Visuals[] indices to admit.
void CRender::render_static_camera_walk(R5StaticFrame& ctx)
{
    if (RenderDebug::Enabled())
        ctx.walk.Start();

    //	Hierarchical camera walk: R4's add_Static recursion from each reached sector's root (per-node
    //	frustum with mask propagation, HOM pruning whole occluded subtrees, MT_LOD child gate) yields the
    //	Visuals[] indices the admission loop processes, in ascending order. The per-level tables are rebuilt
    //	above, so they are unready only for a level with no visuals.
    m_camera_walk_vis.clear();
    if (walk_tables_ready())
    {
        //	rs_render_statics, R4's gate on the walk in r_dsgraph_capture_static; the sector traverse above still runs, for
        //	the dynamics.
        if (psDeviceFlags.test(rsDrawStatic))
        {
            m_camera_walk_scratch.begin(Visuals.size());
            R5StaticWalk cam_walk{Visuals, m_walk_child_begin, m_walk_children, m_camera_walk_scratch,
                                  m_camera_walk_vis, false, &HOM, Device.vCameraPosition};
            cam_walk.run(m_camera_sector_frustums, m_walk_sector_root);
            //	The camera walk marks exactly what it lists, so the marks give its output in ascending order without a sort.
            //	The shadow walks use the list the walk itself fills; here it is overwritten.
            m_camera_walk_scratch.write_marked(m_camera_walk_vis);
            //	HOM tests/rasters feed the census.
            ctx.hom_tests += cam_walk.hom_tests;
            ctx.hom_rasters += cam_walk.hom_rasters;
        }
        //	Every visual the recursion pruned (sector unreached, frustum, HOM, LOD gate) is a named
        //	disposition for the residual check: the loop only accounts for what it is handed.
        ctx.culled += u32(Visuals.size()) - u32(m_camera_walk_vis.size());
    }
}

//	render_scene_static: the admission loop - routes each walked visual to a stash, a reject counter or m_flat_draws.
void CRender::render_static_admit(R5StaticFrame& ctx)
{
    PROF_EVENT("R5::StaticAdmit", PROF_CAT(Visibility));
    const u32 loop_n = u32(m_camera_walk_vis.size());
    const R5FullDetail full_detail = r5_full_detail_latch();
    for (u32 loop_i = 0; loop_i < loop_n; ++loop_i)
    {
        const u32 vi = m_camera_walk_vis[loop_i];
        dxRender_Visual* V = Visuals[vi];
        //	An MT_HIERRARHY parent stands in for children that are separate top-level entries in this list (OGF_CHILDREN_L links
        //	resolved through Render->getVisual), so drawing the parent would draw the same geometry twice; the skip is free. The
        //	MT_LOD parent's billboard-vs-children choice is made below, after the frustum and HOM tests; its CHILD half is the
        //	block just below, ahead of those tests, so a gated-out child never pays for them.
        if (!V)
        {
            ++ctx.nulls;
            continue;
        }
        //	Flora-specific census (the report is RenderDebug::Enabled()-gated): considered is every non-null
        //	MT_TREE_ST/MT_TREE_PM entry reaching this point; the rejection buckets below partition it
        //	exactly, so a capture can name which gate drops flora instead of inferring it from the generic
        //	(type-blind) counters. Cheap unconditional increments; only the PRINT is gated and throttled.
        const bool is_flora = (MT_TREE_ST == V->Type || MT_TREE_PM == V->Type);
        if (is_flora)
            ++ctx.flora_considered;
        //	Nearest-rejected tracking. A distant object being dropped is expected; a CLOSE one being dropped
        //	is the bug, and a bare count cannot tell the two apart (a barbed-wire fence six metres away missing
        //	on R5 and present on R4 appears in no rejection list). So record, per disposition, the closest
        //	thing that disposition threw away.
        const float dsq = Device.vCameraPosition.distance_to_sqr(V->vis.sphere.P);
        if (MT_HIERRARHY == V->Type)
        {
            ++ctx.skip_hier;
            if (dsq < ctx.near_hier)
            {
                ctx.near_hier = dsq;
                ctx.near_hier_v = V;
            }
            continue;
        }

        //	R4 tests this before its HOM probe; here HOM already ran inside the walk, so only the draw-side
        //	cost is saved. Counted with the SSA discard it is an extension of.
        if (r5_full_detail_reject_static(full_detail, V))
        {
            ++ctx.tiny;
            if (is_flora)
                ++ctx.flora_rej_ssa;
            continue;
        }

        //	MT_LOD substitution, R4's case (r__dsgraph_build.cpp): the parent's screen-space area is weighted by lod_factor (the
        //	fraction of the bounding sphere the billboard's box covers, FLOD::Load). Below r_ssaLOD_A the object is replaced by a
        //	camera-facing billboard (mapLOD), unless below the SSA discard outright; above r_ssaLOD_B the children are added at
        //	full detail; between the two BOTH draw (the crossfade band; do not collapse it to an either/or). R5StaticWalk::lod
        //	makes the children half (it recurses into an MT_LOD's children only when `ssa > r_ssaLOD_B`); this arm does the
        //	billboard half and never draws the parent itself.
        if (MT_LOD == V->Type)
        {
            FLOD* pV = static_cast<FLOD*>(V);
            const float ssa = (pV->vis.sphere.R * pV->vis.sphere.R / (dsq + EPS)) * pV->lod_factor;

            if (ssa < r_ssaLOD_A)
            {
                //	R4 returns here outright: below the discard the billboard is not worth a draw. Counted as
                //	`too small` because it IS the same threshold the main arm counts, applied to the LOD-scaled
                //	value: one disposition, one counter.
                if (ssa < r_ssaDISCARD)
                {
                    ++ctx.tiny;
                    continue;
                }
                //	The billboard element is E[SE_R1_LMODELS]: R4's deferred impostor pass is
                //	r_dsgraph_render_lods(true, true), and _setup_zb = true selects SE_R1_LMODELS, the G-buffer
                //	element (SE_R1_NORMAL_LQ is the R1 blended arm, not this one). A shader without the element
                //	cannot billboard: counted as the same fault as a missing selected element, and named once per
                //	shader.
                if (!pV->shader)
                {
                    ++ctx.skipped;
                    ++m_skip_no_shader;
                    continue;
                }
                ShaderElement* E = pV->shader->E[SE_R1_LMODELS]._get();
                if (!E)
                {
                    ++ctx.skipped;
                    ++m_skip_no_element;
                    //	A Shader carries no name at draw time; the level loader holds those strings (n_sh /
                    //	n_tlist) and already reports shaders missing an element by name at load. Deduped on the
                    //	shader pointer so a whole level of the same impostor reports once; cross-reference the
                    //	loader's line for which.
                    const u64 key = u64(size_t(pV->shader._get()));
                    if (RenderDebug::Enabled() && ctx.seen_lod.size() < 24 && ctx.seen_lod.insert(key).second)
                        RendererLog(ELogCategory::Gap, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly, "VK lod: a shader has no LMODELS element at %.0fm - its "
                                                                                                                     "billboard cannot draw (see the level-load shader report "
                                                                                                                     "for the name)",
                                    _sqrt(dsq));
                    continue;
                }
                ++ctx.lods;
                m_lods.push_back({pV, E, ssa});
                continue;
            }
            //	Close: R4 recurses into the children, which in this walk are their own top-level entries and
            //	carry the draw themselves. The parent only has to stay out of the base pass.
            ++ctx.skip_lod;
            if (dsq < ctx.near_lod)
            {
                ctx.near_lod = dsq;
                ctx.near_lod_v = V;
            }
            continue;
        }

        if (!V->shader)
        {
            ++ctx.skipped;
            ++m_skip_no_shader;
            if (is_flora)
                ++ctx.flora_rej_no_shader;
            continue;
        }

        //	Distance decides which element this visual owns; the walk asked for the high-detail one
        //	unconditionally and dropped everything else.
        const float distSQ = dsq + EPS;
        //	Screen-space area, R4's CalcSSA (r__dsgraph_build.cpp): same distSQ, same R*R/distSQ. Reused below
        //	for the SSA-discard fade test and, on every FlatDraw this visual produces, as the calcLOD input the
        //	draw phase feeds to CRender::set_LOD + Visual::Render (item.ssa in r__dsgraph_render.cpp).
        const float ssa = V->vis.sphere.R * V->vis.sphere.R / distSQ;

        //	Screen-area discard. Frustum rejection keeps whatever is in front of the camera, however small: on an open view
        //	that is thousands of visuals each paying a full element switch, descriptor push and draw for a handful of pixels.
        if (r5_ssa_discard_static(V, ssa))
        {
            ++ctx.tiny;
            if (is_flora)
                ++ctx.flora_rej_ssa;
            //	Names what the screen-area discard removed: a count alone cannot answer "is my missing
            //	fence in here". Texture names identify content where visual names are empty; deduped and
            //	capped so a dense frame cannot flood the log.
            const ShaderElement* se = V->shader->E[0]._get();
            SPass* P = (se && !se->passes.empty()) ? se->passes[0]._get() : nullptr;
            CTexture* t0 = (P && P->T._get() && !P->T->empty()) ? (*P->T)[0].second._get() : nullptr;
            const u64 key = u64(size_t(t0)) ^ (u64(V->Type) << 56);
            if (RenderDebug::Enabled() && ctx.seen_tiny.size() < 24 && ctx.seen_tiny.insert(key).second)
                RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssa-drop: type %u dist %.0f ssa %.5f (limit %.5f) tex '%s'",
                            u32(V->Type), _sqrt(distSQ), ssa, r_ssaDISCARD,
                            t0 ? t0->cName.c_str() : "?");
            continue;
        }
        //	Distortion is a separate shader element, not a mode of the visible one: Shader.h assigns E[4] to distortion or
        //	self-illumination, and it writes a screen-space offset biased around the neutral value. The element selected below
        //	writes COLOUR, so pushing it into the distort scope would make the composite read its red channel as a horizontal
        //	offset (red-dot sights would warp the scene behind them). Filed ahead of the select, as R4 does: a shader with no
        //	colour element still distorts. distSQ is threaded explicitly, not the struct's 0.f default (as the water and
        //	wallmark pushes do): defaulted, render_scene_distort's phase-0 std::sort would be a no-op over the whole static
        //	bucket, the majority of distort elements.
        bool distorts = false;
        if (o.distortion_enabled)
        {
            ShaderElement* Ed = V->shader->E[4]._get();
            if (Ed && Ed->flags.bDistort)
            {
                m_distort.push_back({V, Ed, Fidentity, FALSE, nullptr, FALSE, distSQ});
                distorts = true;
            }
        }
        ShaderElement* E = rimp_select_sh_static(V, distSQ);
        if (!E)
        {
            //	Distortion is this visual's whole draw
            if (distorts)
            {
                ++ctx.distort_only;
                if (is_flora)
                    ++ctx.flora_routed;
                continue;
            }
            ++ctx.skipped;
            ++m_skip_no_element;
            if (is_flora)
                ++ctx.flora_rej_no_element;
            continue;
        }
        //	3DSS (3D Shader Scopes) routing, the static-walk counterpart of add_Dynamic's switch (see there for the R4 citation
        //	and why routing is gated on scope_3D_fake_enabled). R4's r_dsgraph_insert_static has no iScopeLense handling, and
        //	every deployed 3DSS lens shader lives on a weapon scope mesh reached only through add_Dynamic, so this arm is inert
        //	on real content; it costs one flag test per static visual and covers a scope-lens material authored onto static
        //	geometry by mistake. No `m_in_hud`/cam gate: every static entry is world geometry (xform Fidentity, robj nullptr).
        if (scope_3D_fake_enabled && E->flags.iScopeLense)
        {
            switch (E->flags.iScopeLense)
            {
            case 1:
                m_scope_back.push_back({V, E, Fidentity, nullptr, EPS, ssa, true});
                if (is_flora)
                    ++ctx.flora_routed;
                continue;
            case 2:
                m_scope_zwrite.push_back({V, E, Fidentity, nullptr, distSQ, ssa});
                if (is_flora)
                    ++ctx.flora_routed;
                continue;
            case 3:
                m_scope_reticle.push_back({V, E, Fidentity, nullptr, distSQ, ssa});
                if (is_flora)
                    ++ctx.flora_routed;
                continue;
            default:
                break;
            }
        }

        //	Gated exactly as r__dsgraph_build gates it, and the gate is the point: R4's water branch returns only when
        //	ssfx_water is on; with the module off, water falls through to the ordinary path and the sorted back-to-front list.
        //	Taking this branch unconditionally would forward-render every water surface through water.ps while DX11 draws them
        //	the normal way (VK water would read pale and transparent against a correct DX11 frame).
        if (E->flags.isWater && (o.ssfx_water || ssfx_ice_on()))
        {
            ++ctx.water_ssfx;
            if (is_flora)
                ++ctx.flora_routed;
            m_water.push_back({V, E, distSQ});
            continue;
        }
        //	Water that declines the gate above goes to the FORWARD list, as on R4: effects_water.s compiles the visible element
        //	with sorting(2, false), so iPriority / 2 = 1 (R4's secondary bucket, drawn by render_forward() into the LDR buffer
        //	after the combine). It does not carry bStrictB2F, but the priority half of the gate below catches it; the forward
        //	pass draws it alpha-blended into the composited image with the scene depth attached. Water never reaches the
        //	deferred base pass.

        //	Self-illumination. R4 files the visual into the Emissive lists when the SELECTED element is flagged and renders the
        //	E[4] element into the light accumulator (DEFER_SELF_ILLUM); the selected element keeps drawing normally, so this arm
        //	only collects. Same placement as R4: after the water return and never for a strict-B2F element, ahead of the
        //	wallmark return and whatever the priority.
        const u32 route = r5_element_route(*E, false, false, false);
        if (route & R5_ROUTE_EMISSIVE)
        {
            ShaderElement* Ee = V->shader->E[4]._get();
            if (Ee)
                m_emissive.push_back({V, Ee, Fidentity, FALSE, FALSE, nullptr, ssa});
        }

        //	Priority decides deferred vs forward, as in R4 (render_forward() draws the SECONDARY priority bucket,
        //	`iPriority / 2` in r__dsgraph_build): priority 0 goes to the G-buffer, priority 1 goes forward after the tonemap.
        //	Water and the metal fences are single-output alpha-blended forward shaders; drawn into the 4-target base pass,
        //	their one SV_Target write would land in slot 0 (rt_Position) as packed position data and nothing would reach
        //	rt_Color. bStrictB2F is NOT the gate; it is a finer back-to-front sort within the forward set.
        if (route & R5_ROUTE_FORWARD)
        {
            ++ctx.b2f_forward;
            if (is_flora)
                ++ctx.flora_routed;
            //	Cam is always FALSE here: cam-attached buckets exist only for eSA_CamAttached script
            //	attachments (CActor::RenderCamAttached), which are dynamic-only; the static walk never reaches
            //	them.
            m_forward.push_back({V, E, Fidentity, FALSE, FALSE, nullptr, ssa, 0, 0.f});
            continue;
        }

        //	Wallmarks. R4 files the visual into mapStaticSorted.Wmark and returns before the per-pass
        //	insertion (r__dsgraph_build.cpp), then draws them in a dedicated phase after the scene. This arm
        //	only collects; CRenderTarget::phase_wallmarks drains m_wmarks at R4's slot. The flag comes off the
        //	selected element, as in R4, and as in R4 the strict-B2F test above outranks this one, so a
        //	wallmark element with bStrictB2F still goes to the forward list.
        if (route & R5_ROUTE_WMARK)
        {
            ++ctx.wmarks;
            if (is_flora)
                ++ctx.flora_routed;
            m_wmarks.push_back({V, E, Fidentity, FALSE, distSQ});
            continue;
        }
        //	R4 files each visual once per pass and renders every pass bucket, so an element with more than one pass (detail
        //	maps, second UV layers) draws once per pass. Null passes are skipped as R4 skips them at build time (set_Element
        //	early-returns on a null pass, and the Render after it would go out with the previous pass's state).
        //	COLLECT ONLY: the draw happens after the walk, in state order, the same split as R4 (build files, render sorts and
        //	draws). See the draw phase below.
        u32 pass_issues = 0;
        //	Bucket indices computed once (ssa/R do not vary per pass) and applied per push_back below (see r5_ssa_bucket),
        //	because the census counts one push_back per real Render() call, matching RCache.stat.scene.s_static.add. Only the
        //	-dxdebug census reads them, so the computations are skipped otherwise; flora is not part of it.
        const bool hist_on = !is_flora && RenderDebug::Enabled();
        u32 hist_ssa_b = 0, hist_lod_b = 0;
        if (hist_on)
        {
            hist_ssa_b = r5_ssa_bucket(ssa, r_ssaDISCARD);
            hist_lod_b = u32(clampr(calcLOD(ssa, V->vis.sphere.R), 0.f, 0.9999f) * 4.f);
        }
        const u16 depth_q = r5_flat_depth_q(distSQ);
        for (u32 iPass = 0; iPass < E->passes.size(); ++iPass)
        {
            SPass* P = E->passes[iPass]._get();
            if (P == nullptr)
                continue;
            m_flat_draws.push_back({E, V, P, u16(iPass), pass_issues == 0, ssa, depth_q});
            if (hist_on)
            {
                ++ctx.static_ssa_hist[hist_ssa_b];
                ++ctx.static_lod_hist[hist_lod_b];
            }
            ++pass_issues;
        }
        if (pass_issues)
        {
            if (is_flora)
                ++ctx.flora_admitted;
            //	Pass-count mix for the throttled report: the per-pass loop only changes a frame when an element
            //	declares 2+ passes.
            if (E->passes.size() > 1)
            {
                ++m_pass2_visuals;
                if (E->passes.size() > m_pass_max)
                    m_pass_max = u32(E->passes.size());
            }
            else
                ++m_pass1_visuals;
        }
        else
        {
            if (is_flora)
                ++ctx.flora_rej_no_element;
            //	An element whose passes are ALL null: nothing to collect, so no entry carries this visual's
            //	accounting and the residual check below would open up by one. Counted as a missing element,
            //	because that is what it is.
            ++ctx.skipped;
            ++m_skip_no_element;
        }
    }
}

//	render_scene_static: state-sorts m_flat_draws and draws them.
void CRender::render_static_draw(R5StaticFrame& ctx)
{
    //	Draw phase: state-sorted. R4's r_dsgraph_render_graph sorts each pass bucket on a state/shader/constants/textures
    //	key and re-binds only what differs from the previous packet; Visuals[] load order would almost never share an
    //	element between adjacent draws.
    //	The sort key here is the resolved SPass*, because on this renderer that ONE pointer is the state: set_Element(E,
    //	iPass) binds P.state, P.vs, P.ps, P.gs/hs/ds/cs, P.constants and P.T out of E->passes[iPass] and reads nothing else.
    //	Keying on the PASS, not (element, pass), matches R4's grouping (CResourceManager::_CreatePass returns an existing
    //	SPass for any proto that compares `equal`). Equal SPass* is sufficient for identical pipeline, descriptors and
    //	constant table but not necessary, so the grouping is conservative.
    //	Legality: this is the deferred, depth-tested base pass and everything order-dependent has already left the list
    //	(forward and strict-B2F by priority, ssfx water, wallmarks, distortion, emissive, in stashes filled at COLLECT time).
    //	Total order with the visual pointer as tiebreak: the pass alone leaves thousands of ties and an unstable sort would
    //	permute them differently frame to frame, making captures unrepeatable. r5_flat_sort builds the order (a counting sort
    //	over the distinct (pass, p) groups, then std::sort of (depth_q, v) per group) and allocates nothing once its scratch
    //	has grown; stable_sort is avoided for its temporary buffer.
    //
    //	Key order is (pass, pipe_key, ctable_key, tex_key, p, depth_q, v). `pass` leads so every element's pass 0 draws
    //	before its pass 1 (a 2-pass shader such as r2_terrain_z_prepass, depth write then ZFUNC EQUAL, must not have pass 1
    //	land in an earlier pipe_key run). pipe_key (hash of VS/PS, then SState), ctable_key (p->constants) and tex_key
    //	(p->T) are pure functions of p, read once per distinct (pass, p), so p-runs stay contiguous (the run boundary is
    //	`d.p != cur_P`) while passes sharing shaders/state cluster, then a constant table, then a texture list, which lets
    //	set_Constants/set_Textures early-out across run boundaries and the apply_lmaterial tracker skip runs. depth_q orders
    //	front-to-back only inside one p-run (identical state), so it never adds a state change. Every key is an integer or
    //	an address: total order by construction, no NaN, no allocation.
    {
        PROF_EVENT("R5::FlatSort");
        [[maybe_unused]] const u32 sort_entries = u32(m_flat_draws.size());
        [[maybe_unused]] const FlatSortStats sort_stats = r5_flat_sort(m_flat_draws);
        //	groups/entries is the sort's premise (a few hundred distinct passes against thousands of entries).
        PROF_TAG("entries", sort_entries);
        PROF_TAG("groups", sort_stats.groups);
        PROF_PLOT("R5/Flat Sort Entries", sort_entries);
        PROF_PLOT("R5/Flat Sort Groups", sort_stats.groups);
    }

    PROF_EVENT("R5::StaticRecord", PROF_CAT(Rendering));

    SPass* cur_P = nullptr;
    //	Fresh per loop: the first run always applies (see apply_lmaterial_tracked).
    CBackend::LmatTrack lmat_track;

    //	Demand stamp, once per p-run instead of once per draw: touch_pass_pixels only raises a texture's max projected size
    //	and ORs flags, so the run's max ssa and OR of flags land the same per-texture state as touching every draw. The
    //	-vkdebug demand-coverage census counts touch calls, so its static count reports touched p-runs, not draws.
    float run_max_ssa = 0.f;
    u32 run_flags = 0;
    const auto flush_demand = [&]()
    {
        if (cur_P)
            r5_vk_demand_touch_pass(cur_P, run_max_ssa, run_flags, EVkDemandPath::Static);
        run_max_ssa = 0.f;
        run_flags = 0;
    };

    for (const FlatDraw& d : m_flat_draws)
    {
        R5_DRAW_SAMPLE(d.p != cur_P ? R5DrawKind::First : R5DrawKind::Repeat);
        //	No constant-ring budget here: a draw that finds the primary slice full takes its constants from
        //	the ring's spill buffer (VK_ConstantRing::Alloc) and the slice grows for the next frame, so no
        //	material is dropped and the passes after this one keep their constants.

        //	Everything below this branch is per-DRAW; only the element bind is per run.
        if (d.p != cur_P)
        {
            flush_demand();
            cur_P = d.p;
            if (RenderDebug::Enabled())
                r5_report_scope_mismatch(d.p->ps._get(), r5_staged_color_count());
            if (RenderDebug::Enabled())
                ctx.prof.Start();
            RCache.set_Element(d.e, d.pass);
            if (RenderDebug::Enabled())
                ctx.t_element += ctx.prof.GetElapsed_ms_f();
            //	R4's dsgraph applies the light-material after every element or texture change (r__dsgraph_render.cpp), a file R5
            //	never runs; without it every static would pack whatever L_material the last dynamic or detail draw left in
            //	RCache.hemi, and materials would change with view angle. Per RUN, not per draw: only set_Element re-running the
            //	constant handlers invalidates it, and Visual::Render only pushes constants and geometry. Elided when the run keeps
            //	the previous run's constant table and resolves to the same (L_material.w, hot, glow), since those bytes are already
            //	in that table's persistent shadow.
            RCache.apply_lmaterial_tracked(lmat_track);
            //	Front-face convention: R5 pairs a negative viewport height with FRONT_FACE_CLOCKWISE. If that
            //	convention were inverted, every world triangle would be back-facing and the scene would be
            //	black with a healthy draw count; nothing else in this loop re-checks it. Per run, like the
            //	element: set_Element is what puts the blender's cull mode back.
        }
        if (RenderDebug::Enabled())
            ctx.prof.Start();
        {
            const float LOD = calcLOD(d.ssa, d.v->vis.sphere.R);
            set_LOD(LOD);
            //	Static-sorted admitted draw, stamped at draw time, not at collect/admission time where this
            //	entry could still be dropped before it draws. d.p is the EXACT resolved pass this draw binds
            //	(see FlatDraw) and d.ssa the screen-space area that feeds calcLOD above; the stamp itself is
            //	flushed per run (flush_demand).
            run_max_ssa = _max(run_max_ssa, d.ssa);
            run_flags |= r5_vk_demand_flags_for(d.v, d.e);
            d.v->Render(RCache, LOD, RImplementation.phase);
        }
        if (RenderDebug::Enabled())
            ctx.t_render += ctx.prof.GetElapsed_ms_f();
        ++ctx.pass_draws;

        //	Per-VISUAL accounting rides the visual's first non-null pass, so it fires exactly once however
        //	the sort scattered the rest. No set_xform_world / apply_object here on purpose: this list is
        //	static geometry, already in world space, and R4 skips both for it too (r_dsgraph_render_graph
        //	guards them with `if (!static_geometry)`).
        if (d.first)
        {
            ++ctx.drawn;
            if (d.v->Type < 16)
                ++ctx.by_type[d.v->Type];
            if (d.v->Type == MT_TREE_ST || d.v->Type == MT_TREE_PM)
                ++ctx.flora_drawn;
        }
    }
    flush_demand();
}

//	render_scene_static: folds the frame into the m_prof_* window and prints the skip-fault and -dxdebug timing reports.
void CRender::render_static_report_profile(R5StaticFrame& ctx)
{
    //	Where the frame actually goes. walk_total minus (element + render) is everything else in the loop:
    //	the frustum test, the type checks and the iteration over ~29k visuals.
    m_prof_element += ctx.t_element;
    m_prof_render += ctx.t_render;
    if (RenderDebug::Enabled())
        m_prof_walk += ctx.walk.GetElapsed_ms_f();
    //	Pass_draws, not drawn: the per-draw figure must divide by the number of set_Element/Render pairs,
    //	and drawn is one per visual.
    m_prof_draws += ctx.pass_draws;
    for (u32 t = 0; t < 16; ++t)
        m_prof_type[t] += ctx.by_type[t];
    //	Wall-clock window, not frame count: a frame gate ties the window to the framerate, so at 1500 fps on
    //	a menu it reports every quarter second and in a heavy scene once a minute. Ten seconds matches the
    //	scene report's own tick, so the two windows align and a short session still prints.
    ++m_prof_frames;

    //	Fault counters, so NOT gated on -dxdebug and not folded into the census block below: a visual whose
    //	selected element (the low-detail arm, terrain's far one, or an MT_LOD parent's billboard element)
    //	did not build is geometry that silently does not draw. Own throttle, and it only speaks when there is
    //	something to say, so in a healthy frame it is one compare.
    {
        static u32 s_skip_last = 0;
        if ((m_skip_no_shader || m_skip_no_element) && RenderDebug::Throttled(s_skip_last, 10000))
        {
            RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK scene: skipped totals - no shader %u, selected element missing %u "
                                                                                                          "(both are faults)",
                        m_skip_no_shader, m_skip_no_element);
            m_skip_no_shader = m_skip_no_element = 0;
        }
    }

    static u32 s_prof_last = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_prof_last, 10000))
    {
        const float f = float(m_prof_frames);
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene: %u frames avg - walk %.2f ms (set_Element %.2f, Render %.2f, "
                                                                                                    "other %.2f), %u draws/frame, %.1f us per draw",
                    m_prof_frames, m_prof_walk / f, m_prof_element / f, m_prof_render / f,
                    (m_prof_walk - m_prof_element - m_prof_render) / f,
                    u32(float(m_prof_draws) / f),
                    m_prof_draws ? (m_prof_element + m_prof_render) * 1000.f / float(m_prof_draws) : 0.f);
        //	MT_LOD is omitted here as in the per-frame line above: the LOD arm `continue`s before m_prof_type
        //	is touched, so the slot can only read zero. `lod billboards` carries the real count.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene: %u frames avg by type - static %u, progressive %u, tree_st %u, "
                                                                                                    "tree_pm %u, skeleton(anim %u rigid %u) (per frame)",
                    m_prof_frames,
                    u32(float(m_prof_type[MT_NORMAL]) / f), u32(float(m_prof_type[MT_PROGRESSIVE]) / f),
                    u32(float(m_prof_type[MT_TREE_ST]) / f), u32(float(m_prof_type[MT_TREE_PM]) / f),
                    u32(float(m_prof_type[MT_SKELETON_ANIM]) / f), u32(float(m_prof_type[MT_SKELETON_RIGID]) / f));
        m_prof_element = m_prof_render = m_prof_walk = 0.f;
        m_prof_frames = m_prof_draws = 0;
        ZeroMemory(m_prof_type, sizeof(m_prof_type));
    }
}

//	render_scene_static: the disposition residual checks and the rs_stats feed.
void CRender::render_static_report_accounting(R5StaticFrame& ctx)
{
    //	Wall-clock throttled, not a first-N-frames gate (frames 1-3 are loading frames). Not gated on -dxdebug: it is a
    //	fault report with its own throttle. The sum must equal `considered`: every `continue` in the walk owns a counter.
    {
        const u32 accounted = ctx.drawn + ctx.culled + ctx.tiny + ctx.skip_hier + ctx.skip_lod +
                              ctx.nulls + ctx.skipped + ctx.b2f_forward + ctx.water_ssfx + ctx.wmarks + ctx.lods + ctx.distort_only;
        static u32 s_accounted_last = 0;
        if (accounted != u32(Visuals.size()) && RenderDebug::Throttled(s_accounted_last, 10000))
            RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK scene: %u visuals unaccounted for - a disposition is missing a "
                                                                                                          "counter and geometry is being dropped without a name",
                        u32(Visuals.size()) - accounted);
    }
    //	Same fault-report shape as the block above, scoped to flora: proves flora_considered equals
    //	flora_admitted + flora_routed plus every named rejection bucket, so a gate added to the walk without
    //	a matching flora_rej_*/flora_routed counter shows up here instead of silently skewing the census.
    //	NOT gated on -dxdebug: this is a fault report, not a stats sample.
    {
        const u32 flora_accounted = ctx.flora_admitted + ctx.flora_routed + ctx.flora_rej_no_shader +
                                    ctx.flora_rej_ssa + ctx.flora_rej_no_element;
        static u32 s_flora_accounted_last = 0;
        if (flora_accounted != ctx.flora_considered && RenderDebug::Throttled(s_flora_accounted_last, 10000))
            RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK flora: %u considered vs %u accounted - a flora "
                                                                                                          "disposition is missing a counter",
                        ctx.flora_considered, flora_accounted);
    }

    //	Feed CRender::Statistics (rs_stats) unconditionally so the overlay works without -vkdebug.
    frame_stats.walk = ctx.camera_walk_stats;
    frame_stats.sectors_reached = ctx.sectors_reached;
    frame_stats.vis_considered = u32(Visuals.size());
    frame_stats.vis_drawn = ctx.drawn;
    frame_stats.vis_culled = ctx.culled;
}

//	render_scene_static: the throttled -dxdebug scene, sector, type, pass-mix, flora and static census report.
void CRender::render_static_report_census(R5StaticFrame& ctx)
{
    static u32 s_scene_last = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_scene_last, 10000))
    {
        //	Re-arm the capped diagnostics so the next window lists what is around the player NOW, not what
        //	was on screen at spawn.
        ctx.seen_tiny.clear();
        ctx.seen_lod.clear();
        //	Resolves a visual to its first texture name at report time, which is the only identity these
        //	level visuals reliably carry.
        auto name_of = [](dxRender_Visual* V) -> LPCSTR
        {
            if (!V || !V->shader)
                return "-";
            const ShaderElement* se = V->shader->E[0]._get();
            SPass* P = (se && !se->passes.empty()) ? se->passes[0]._get() : nullptr;
            CTexture* t = (P && P->T._get() && !P->T->empty()) ? (*P->T)[0].second._get() : nullptr;
            return t ? t->cName.c_str() : "?";
        };
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK nearest-dropped: "
                                                                                                    "hier %.1fm '%s' | lod %.1fm '%s'",
                    ctx.near_hier < 1e29f ? _sqrt(ctx.near_hier) : -1.f, name_of(ctx.near_hier_v),
                    ctx.near_lod < 1e29f ? _sqrt(ctx.near_lod) : -1.f, name_of(ctx.near_lod_v));
        //	Census: the camera-seeded portal walk's breakdown for THIS frame (not the throttled aggregate r5_sectors.cpp
        //	prints): sectors reached, portals clipped, SSA-fade/HOM-reject columns. `sectors_reached` is the visitor's own
        //	tally. hom-tests/hom-rasters are the static walk's
        //	HOM.visible(V->vis) calls; `rasters` << `tests` shows the frame-delay cache skipping most. Dynamic/particle pairs
        //	are on '* VK scene dynamic'/'* VK scene particles' (m_hom_dyn_cache).
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene sectors: seed %p reached %u (visitor %u), portals clipped %u, "
                                                                                                    "depth %u | faded %u ssa-faded %u ssa-rej %u band-rej %u hom-rej %u | %u hom-tests, %u hom-rasters",
                    pLastSector, ctx.camera_walk_stats.sectors_visited, ctx.sectors_reached,
                    ctx.camera_walk_stats.portals_clipped, ctx.camera_walk_stats.max_depth,
                    ctx.camera_walk_stats.portals_fade_full, ctx.camera_walk_stats.portals_ssa_faded,
                    ctx.camera_walk_stats.portals_ssa_rejected, ctx.camera_walk_stats.portals_rejected_ssa_band,
                    ctx.camera_walk_stats.portals_rejected_hom, ctx.hom_tests, ctx.hom_rasters);
        ++m_scene_reports;
        //	Every disposition is printed beside the total, so the line proves its own arithmetic: an unaccounted difference
        //	between `considered` and the sum is a silent drop.
        //	`lod billboards` counts objects substituted by an impostor (render_scene_lods); `lod skipped` the close parents whose
        //	children draw at full detail. The emissive pair is the PREVIOUS frame's
        //	(render_scene_emissive runs after this walk), both from the same earlier frame. The dtex range is this frame's live
        //	HQ/LQ switch distance.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene: frame %u - %u considered, %u drawn, %u frustum-culled, "
                                                                                                    "%u too small, %u hier skipped, %u lod skipped, %u null, %u without a usable shader, "
                                                                                                    "%u pipelines, ring %u/%u KB | %u blended forward, %u ssfx-water, "
                                                                                                    "%u wallmarks, %u lod billboards, %u distort only | "
                                                                                                    "emissive %u/%u drawn | dtex %.1f m",
                    m_scene_reports, u32(Visuals.size()), ctx.drawn, ctx.culled, ctx.tiny,
                    ctx.skip_hier, ctx.skip_lod, ctx.nulls, ctx.skipped,
                    u32(PipelineManagerVK.builds), u32(ConstantRingVK.cursor / 1024),
                    u32(ConstantRingVK.slice_size / 1024), ctx.b2f_forward, ctx.water_ssfx, ctx.wmarks, ctx.lods, ctx.distort_only,
                    m_emissive_drawn, m_emissive_collected, r_dtex_range);
        //	Per-type counts: trees and skinned meshes cost far more per draw than a static mesh, so the mix decides whether the
        //	fix is culling, batching or the flora path. MT_LOD is absent: the LOD arm `continue`s before this array is touched
        //	(see `lod billboards` above).
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene: frame %u by type - static %u, progressive %u, tree_st %u, "
                                                                                                    "tree_pm %u, skeleton(anim %u rigid %u)",
                    m_scene_reports, ctx.by_type[MT_NORMAL], ctx.by_type[MT_PROGRESSIVE],
                    ctx.by_type[MT_TREE_ST], ctx.by_type[MT_TREE_PM], ctx.by_type[MT_SKELETON_ANIM],
                    ctx.by_type[MT_SKELETON_RIGID]);
        //	Pass-count mix: shows whether any drawn element declares more than one pass (if none does, the
        //	per-pass loop is correct but inert).
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene: frame %u pass mix - %u visuals with 1 pass, %u with 2+, "
                                                                                                    "max %u passes on one visual",
                    m_scene_reports, m_pass1_visuals, m_pass2_visuals, m_pass_max);
        m_pass1_visuals = m_pass2_visuals = m_pass_max = 0;
        //	Flora census (same window): considered/admitted/routed/rejected by reason for MT_TREE_ST/MT_TREE_PM, so a paired
        //	VK/DX capture with fewer VK flora draws can be traced to the gate. flora_drawn excludes flora_routed entries (drawn,
        //	if at all, by a different pass); flora_drawn == flora_admitted holds exactly when flora_routed is 0, which every
        //	shipped tree blender guarantees (Blender_tree.cpp sets none of isWater/bWmark/bEmissive-forward/iScopeLense).
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK flora: frame %u - %u considered, %u admitted, %u routed, %u "
                                                                                                    "drawn | rejected - %u no-shader, %u ssa-discard, %u no-element",
                    m_scene_reports, ctx.flora_considered, ctx.flora_admitted, ctx.flora_routed,
                    ctx.flora_drawn, ctx.flora_rej_no_shader, ctx.flora_rej_ssa, ctx.flora_rej_no_element);
        //	Static population census (VK-vs-DX vert/dip comparison): one increment per real Render() this walk's draw loop will
        //	issue for an admitted static visual (the r5_ssa_bucket call site at m_flat_draws.push_back, the granularity
        //	RCache.stat.scene.s_static.add fires at), not per visual. r_ssaDISCARD and calcLOD's [0,1] output are R4-verbatim. A shift
        //	toward the high-ssa/high-lod end between paired captures, with rs_stats STATIC verts/dip rising to match, is the
        //	population-mix signature this census catches. DX has no per-object admission trace, so compare this histogram's
        //	shape across VK runs, not byte-for-byte.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK static census: frame %u ssa-buckets(doubling from "
                                                                                                    "r_ssaDISCARD) %u %u %u %u %u %u %u %u | lod-quartiles [0-.25) %u "
                                                                                                    "[.25-.5) %u [.5-.75) %u [.75-1] %u",
                    m_scene_reports, ctx.static_ssa_hist[0], ctx.static_ssa_hist[1], ctx.static_ssa_hist[2],
                    ctx.static_ssa_hist[3], ctx.static_ssa_hist[4], ctx.static_ssa_hist[5], ctx.static_ssa_hist[6],
                    ctx.static_ssa_hist[7], ctx.static_lod_hist[0], ctx.static_lod_hist[1], ctx.static_lod_hist[2],
                    ctx.static_lod_hist[3]);
    }
}

void CRender::render_scene_static()
{
    render_static_reset();

    render_static_level_tables();

    //	With the per-level tables current, start the sun-cascade culls so they overlap the camera walk
    //	below; render_scene_smap joins them.
    sun_cull_begin();

    //	Dedup sets for the capped diagnostics below. Function-scope statics so a name logged this frame is
    //	not repeated next frame, and CLEARED on the same wall-clock tick as the scene report: otherwise they
    //	fill during the first rendered frames (the spawn view) and go permanently silent, whatever the
    //	player walks past afterwards (the same trap as a first-N-frames gate).
    static xr_set<u64> seen_tiny, seen_lod;
    R5StaticFrame ctx(seen_tiny, seen_lod);

    {
        PROF_EVENT("R5::StaticWalk", PROF_CAT(Visibility));
        render_static_camera_sectors(ctx);
        render_static_camera_walk(ctx);
    }
    render_static_admit(ctx);
    render_static_draw(ctx);
    render_static_report_profile(ctx);
    render_static_report_accounting(ctx);
    render_static_report_census(ctx);
}
