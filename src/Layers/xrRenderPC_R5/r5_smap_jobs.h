// r5_smap_jobs.h : the data the static-caster walks and their workers exchange.
// Part of r5.h, which includes it after what it needs: include r5.h, not this file.

#pragma once

#include <intrin.h> // _BitScanForward64

//
// One resolved static-caster draw command, the unit CLight_R5::m_static_caster_cache
// records (see that field for the R4 settle-window port). It holds what
// r5_smap_static_cull resolves per accepted (visual, pass) before drawing: the
// ShaderElement/pass CBackend::set_Element needs and the LOD V->Render takes,
// frozen at the walk that produced them.
struct CachedStaticCasterDraw
{
    dxRender_Visual* V;
    ShaderElement* E;
    u32 iPass;
    float LOD;
    //	The ssa r5_smap_static_cull computed for this draw (the value that fed
    //	calcLOD into LOD above), kept so a frozen replay can feed the real
    //	demand-estimation conversion instead of a pixel estimate derived from LOD.
    float ssa;
};

//	No Visuals[] entry (sector without a root, child outside Visuals[]).
constexpr u32 R5_NO_VISUAL = u32(-1);

//	Per-walk leaf dedup: one bit per visual replaces the per-walk xr_set and,
//	unlike R4's V->vis.marker, never mutates the shared visual, so concurrent
//	shadow walks each carry their own. One instance per walk context (camera
//	walk, each sun cascade, each local-light job). `touched` lists the words a
//	walk set, so begin() clears O(touched) words and reallocates only when the
//	visual count changes the array size.
struct R5_WalkScratch
{
    xr_vector<u64> bits;
    xr_vector<u32> touched;

    void begin(size_t visual_count)
    {
        const size_t words = (visual_count + 63) / 64;
        if (bits.size() != words)
        {
            bits.assign(words, 0);
            touched.clear();
            return;
        }
        for (u32 w : touched)
            bits[w] = 0;
        touched.clear();
    }
    bool seen(u32 vi) const
    {
        return (bits[vi >> 6] >> (vi & 63)) & 1;
    }
    void mark(u32 vi)
    {
        u64& word = bits[vi >> 6];
        if (!word)
            touched.push_back(vi >> 6);
        word |= u64(1) << (vi & 63);
    }
    //	Replaces `out` with the marked indices, ascending.
    void write_marked(xr_vector<u32>& out) const
    {
        out.clear();
        for (u32 w = 0, words = u32(bits.size()); w < words; ++w)
            for (u64 word = bits[w]; word; word &= word - 1)
            {
                unsigned long bit;
                _BitScanForward64(&bit, word);
                out.push_back(w * 64 + bit);
            }
    }
};

//	One admitted sun-cascade static caster, resolved on the cull worker and
//	replayed serially on the render thread. One entry per (visual, non-null
//	pass): the worker expands the element's passes (all of them, one for a
//	strict-B2F element, none for a passless one) so the replay can group by
//	pass. `pass` is E->passes[iPass]; `geom` is the visual's rm_geom for
//	MT_NORMAL/MT_PROGRESSIVE and nullptr otherwise. Both are read from E/V
//	while the worker still holds them.
struct R5SunDraw
{
    dxRender_Visual* V;
    ShaderElement* E;
    SPass* pass;
    const SGeometry* geom;
    float ssa;
    float LOD;
    u32 iPass;
    u32 vi;
};

//	Everything one sun cascade's cull produces. Persistent per cascade
//	(CRender::m_sun_work): the vectors keep their capacity across frames. The
//	worker owns it while the cull runs; the render thread reads it only after
//	the join, so no field needs synchronisation. Counters are plain u32s reduced
//	serially into the frame totals.
struct R5CascadeWork
{
    R5_SectorFrustums frustums;
    R5_WalkScratch scratch;
    xr_vector<u32> cand; // visual indices the walk admitted, ascending
    xr_vector<R5SunDraw> draws;
    SectorTraverseStats trav;
    u32 sectors_visited_cb = 0; // TraverseSectors' visitor count
    //	Counters, reduced into render_scene_smap's frame totals.
    struct Counters
    {
        u32 considered = 0, frustum_culled = 0, ssa_rejected = 0;
        u32 flora_considered = 0, flora_admitted = 0, flora_ssa = 0, flora_no_element = 0;
    } n;
};

class CLight_R5;

//	One local-light (spot, or one point face) static-caster job: inputs are
//	computed serially, gather + cull + resolve run on a worker, and
//	render_smap_static_cached consumes the result serially. `items` is what the
//	inline path would have drawn and recorded into the light's cache slot, in
//	the same sorted order.
struct R5LightWalkJob
{
    CLight_R5* L = nullptr;
    u32 slot = 0;
    ESmapSplitKind kind = SMAP_SPLIT_COUNT;
    u32 frame = 0; // Device.dwFrame the inputs were built for
    CSector_R5* seed = nullptr;
    CFrustum F;
    Fmatrix xform;
    Fvector vBase;
    bool consumed = false;
    //	Worker output; valid only after the light task group has joined.
    xr_vector<CachedStaticCasterDraw> items;
    xr_vector<dxRender_Visual*> casters; // gather scratch (every node the walk visited)
    R5_SectorFrustums frustums;
    R5_WalkScratch scratch;
    SectorTraverseStats trav;
    bool outdoor_reached = false;
    u32 considered = 0, ssa_rejected = 0;
    bool forward_seen = false;
};
