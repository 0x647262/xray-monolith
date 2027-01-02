// r5_detail_manager_vs.cpp : the detail-object draw path under USE_VK. Counterpart of
// xrRenderDX10/dx10DetailManager_VS.cpp, as vkResourceManager_Resources.cpp is of its dx10
// file. Each model's mesh is built by CDetail (DetailModel.cpp), as for DX11; only what talks
// to the backend lives here.
//
// Behaviour relative to the dx10 file:
//   - Each object draws with its own element; the dx10 file binds the first object's for all
//     of them. A pass that does not read `detail_buffer` is not drawn, and hw_Load_Shaders
//     names its shader.
//   - apply_lmaterial IS called after the element bind, as in the dx10 twin: details pack the
//     G-buffer material word from L_material.w.
//   - The general (non-shadow-pass) is_sector_visible reject dx10 applies to every instance
//     has a counterpart here: GMBase is never populated on R5 (no DSGraphManager walk), so the
//     port reads the camera's TraverseSectors result, m_camera_sector_frustums (the reject
//     render_scene_static's admission test applies to statics), seeded at pLastSector as
//     GMBase.traverse is on dx10. See prepare_detail_dump. The PHASE_SMAP-scoped
//     light_sector_visible reject has one too (see that field in DetailManager.h). The
//     per-slot HOM test in the shared visibility walk is live on R5.
//   - No PHASE_SMAP arm of its own: r5_render_spot_smap_detail (r5_smap_light.cpp) sets
//     fade_distance/light_position/light_range and calls hw_Render(nullptr) from inside
//     render_spot_smap's PHASE_SMAP scope, so this file draws the grass/detail caster for
//     shadowed spot lights. `L` is always null: no light instance is built for R5. The
//     `fade_distance <= -1` branch below is NOT the light-range reject: it shrinks the blade
//     and drops it when the size reaches zero, by a hardcoded 0.005 coefficient against XZ
//     distance only, regardless of the light's range, as dx10 hw_Render_dump's shadow cutoff
//     does. The DX11-equivalent reject (3D distance_to_sqr against the light's range,
//     `continue` per instance; not `#if RENDER==R_R2`-gated in dx10 hw_Render_dump, that ifdef
//     guards only the non-DX10/DX11/VK copy in DetailManager_VS.cpp) is the separate
//     reject in detail_blade_visible, driven off light_position/light_range and applied only
//     to light passes (fade_distance == -1), not the sun cascade.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "../xrRenderVK/vkConstantRing.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRender/DetailManager.h"
#include "r5_console.h"  // r__vk_detail_async
#include "r5_internal.h" // r5_detail_async_join
#include "r5_vk_demand.h"

#include "../../xrEngine/igame_persistent.h"
#include "../../xrEngine/environment.h"

#include <memory>

const int quant = 16384;

namespace
{
    //	One element of the `StructuredBuffer<InstanceData> detail_buffer` the r3 detail shaders read.
    using InstanceData = CDetailManager::InstanceData;
    using VisibleSlot = CDetailManager::VisibleSlot;
    using VisibleSlotList = CDetailManager::VisibleSlotList;

    //	The instanced blades of one dump: one block of the constant ring holding every object's run back to back. Each object
    //	draws its run by first instance, so the buffer the shaders read stays the same from the first object to the last.
    struct DetailInstanceBlock
    {
        VkBuffer buffer = VK_NULL_HANDLE;
        u32 offset = 0;
        u32 count = 0; // blades; zero until the block is allocated
    };

    //	Radial buckets of the scene-pass slot order, and the fewest slots worth a sort: below it the listing order is as good.
    constexpr u32 kSlotBuckets = 64;
    constexpr size_t kSlotSortMinSlots = 16;

    //	Appends the slot runs of one object to `out` nearest first, so the scene pass's early-z rejects the grass behind them.
    //	A stable counting sort on linear eye distance (sqrt of the squared distance recorded with each listed slot), so it is
    //	O(slots) with no comparisons and keeps fine bucket resolution in the near field where grass overdraw is highest. It
    //	reads only the list's own records, never the blades. The buckets span the farthest finite slot actually listed rather
    //	than a fixed radius, so any r__detail_radius gets the full spread. NaN or non-positive distances land in bucket 0;
    //	non-finite large distances clamp to the farthest bucket.
    static void r5_bucket_sort_slots_front_to_back(const VisibleSlotList& vis, xr_vector<VisibleSlot>& out,
                                                   xr_vector<float>& dist)
    {
        const xr_vector<VisibleSlotList::Listed>& listed = vis.listed();

        //	One square root per slot, used by both passes below.
        dist.clear();
        float max_d = 1.f;
        for (const VisibleSlotList::Listed& slot : listed)
        {
            const float dsq = slot.dist_sq;
            const float d = (dsq > 0.f) ? _sqrt(dsq) : 0.f;
            dist.push_back(d);
            if (d > max_d && std::isfinite(d))
                max_d = d;
        }
        const float inv_max_d = 1.f / max_d;

        u32 counts[kSlotBuckets] = {};
        auto bucket_of = [&](float d) -> u32
        {
            if (!(d > 0.f))
                return 0u;
            if (!(d < max_d))
                return kSlotBuckets - 1;
            const u32 b = u32(d * inv_max_d * float(kSlotBuckets - 1));
            return b >= kSlotBuckets ? kSlotBuckets - 1 : b;
        };
        for (const float d : dist)
            ++counts[bucket_of(d)];

        const size_t base = out.size();
        u32 offsets[kSlotBuckets];
        u32 running = u32(base);
        for (u32 b = 0; b < kSlotBuckets; ++b)
        {
            offsets[b] = running;
            running += counts[b];
        }
        out.resize(running);

        size_t i = 0;
        for (const VisibleSlot& slot : vis)
            out[offsets[bucket_of(dist[i++])]++] = slot;
    }
} // namespace

// Every per-draw constant in the dump below is looked up by name, not through a resolved
// handle, deliberately: the draw loop binds a different element on every object and pass, so
// the lookup has to re-resolve against whatever table is bound. An R_constant records an
// offset inside one specific table, so a handle resolved off details\set would write at the
// wrong place once a per-object detail shader is bound. (The hwc_* members are the DX9 path's;
// dx10 resolves them and never uses them in its dump.)
//
// The cost of by-name is that a miss is silent. On R4 those tables come from D3D reflection of
// a shader compiled from the same HLSL, so a miss does not happen. On R5 they come from
// SPIR-V reflection of DXC output, where a constant the compiler folded away, or one in a
// differently-named block, is simply absent, and the failure is grass drawn with a zero
// transform: no grass, no error, nothing from the validation layer. So the first element R5
// binds for details reports every name it did or did not find.
//
// One Msg per constant, with c_str() checked before it is passed anywhere, so the report
// cannot itself be the fault: an empty name is the finding rather than a null handed to a
// string function.
static void report_constant(shared_str& n)
{
    LPCSTR name = n.c_str();
    //	get_c answers null both for "no table bound" and "name not in it", the same outcome for
    //	every setter below, so one word covers both.
    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "[DETAILS] %s = %s", name ? name : "<empty>", (name && RCache.get_c(n)) ? "ok" : "MISSING");
}

//	R4 walks S->E[i]->passes[0]->constants unguarded, safe on DX11 because a shader that failed
//	to compile never gets this far. On R5 an element whose single pass failed to build leaves an
//	empty pass list, so the same three dereferences would take the process down during a level
//	load. The table is optional here (the draw path sets constants by name off the bound
//	element, not through these refs), so a missing one gets a log line, not a crash.
static R_constant_table* detail_ctable(ref_shader& S, u32 element)
{
    if (!S || !S->E[element] || S->E[element]->passes.empty())
        return nullptr;
    return &*S->E[element]->passes[0]->constants;
}

void CDetailManager::hw_Load_Shaders()
{
    // Create shader to access constant storage
    ref_shader S;
    S.create("details\\set");

    R_constant_table* T0 = detail_ctable(S, 0);
    R_constant_table* T1 = detail_ctable(S, 1);
    // Checked at load rather than first draw: if details\set reflects none of these, no detail
    // object's shader will either, and the log says so before missing grass is blamed on the
    // geometry.
    if (!T0 || !T1)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "[DETAILS] details\\set has no usable %s element - "
                    "the detail shader did not build",
                    T0 ? "still (E[1])" : "wave (E[0])");
    }
    if (RenderDebug::Enabled())
    {
        auto state = [](R_constant_table* T, LPCSTR name)
        {
            return T && T->get(name) ? "ok" : "MISSING";
        };
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "[DETAILS] details\\set constants - wave(consts %s, wave %s, dir2D %s), still(consts %s, xform %s)",
                    state(T0, "consts"), state(T0, "wave"), state(T0, "dir2D"), state(T1, "consts"), state(T1, "xform"));
    }

    //	The blades reach a detail shader through `detail_buffer` alone: draw_detail_object draws no pass that does not
    //	declare it, so the vertex shader of each such pass is named here, once.
    xr_vector<const SVS*> unsupported;
    u32 passes = 0, instanced = 0;
    for (const CDetail* D : objects)
    {
        for (u32 lod = 0; D->shader && lod < 2; ++lod)
        {
            const ShaderElement* E = D->shader->E[lod]._get();
            if (!E)
                continue;
            for (u32 iPass = 0; iPass < E->passes.size(); ++iPass)
            {
                ++passes;
                R_constant_table* T = E->passes[iPass]->constants._get();
                if (T && T->get("detail_buffer"))
                {
                    ++instanced;
                    continue;
                }
                const SVS* VS = E->passes[iPass]->vs._get();
                if (std::find(unsupported.begin(), unsupported.end(), VS) != unsupported.end())
                    continue;
                unsupported.push_back(VS);
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "[DETAILS] grass shader '%s' does not declare `detail_buffer`: grass shaders without "
                            "`detail_buffer` are not supported, its grass is not drawn.",
                            VS ? *VS->cName : "none"); // a script that begins no pass leaves one without shaders
            }
        }
    }
    Msg("* [DETAILS] %u of %u detail shader passes instanced", instanced, passes);
}

//	Detail census. Device.Statistic->RenderDUMP_DT_Count (reset in hw_Render; see also
//	hw_Render_dump's PHASE_SMAP early-return) is NOT a per-frame total: it is whatever the LAST
//	hw_Render() episode of the frame left, almost always a per-light PHASE_SMAP shadow pass, not
//	the scene pass (phase_accumulate's per-light loop runs after render_scene_smap). Under
//	PHASE_SMAP the Still dump (var_id 0) early-returns before touching the counter
//	(`if (phase == PHASE_SMAP && var_id == 0) return;`), so only the two wave variants contribute.
//	This census tracks the TRUE per-frame total (every episode, every variant, never reset
//	mid-frame) alongside the phase/variant split, so one log line shows whether a large count is
//	that artifact or a larger admitted list. R4's D3D11 arm never writes the counter, so there is
//	no D3D11 figure to compare with. Fed from
//	submit_detail_draw.
struct SDetailCensusFrame
{
    u32 frame = 0xffffffff;
    u32 episodes = 0;         // hw_Render() calls this frame
    u32 episodes_smap = 0;    // ...of those, called with RImplementation.phase == PHASE_SMAP
    u32 instances[2][3] = {}; // [0]=PHASE_NORMAL,[1]=PHASE_SMAP ; [var_id 0=still,1=wave0,2=wave1]
    u32 batches[2] = {};      // same phase split, summed across variants
};
static SDetailCensusFrame s_detail_census;        // accumulating: the frame in progress
static SDetailCensusFrame s_detail_census_closed; // snapshot: the last fully-closed frame

//	What tells the three dumps of an episode apart.
struct DetailDumpParams
{
    Fvector4 consts, wave, wind, prev_wave, prev_wind;
    u32 var_id, lod_id;
};
static void render_detail_dumps_async(CDetailManager& dm, const DetailDumpParams (&params)[3]);

void CDetailManager::hw_Render(light* L)
{
    PROF_EVENT("CDetailManager::hw_Render");

    //	Census bookkeeping: frame-boundary snapshot + ~1 Hz throttled log (see the census struct
    //	above).
    if (RenderDebug::Enabled())
    {
        if (Device.dwFrame != s_detail_census.frame)
        {
            s_detail_census_closed = s_detail_census;
            s_detail_census = SDetailCensusFrame();
            s_detail_census.frame = Device.dwFrame;

            static u32 s_census_last = 0;
            if (s_detail_census_closed.frame != 0xffffffff && RenderDebug::Throttled(s_census_last, 1000))
            {
                const u32 scene_total = s_detail_census_closed.instances[0][0] +
                                        s_detail_census_closed.instances[0][1] +
                                        s_detail_census_closed.instances[0][2];
                const u32 smap_total = s_detail_census_closed.instances[1][0] +
                                       s_detail_census_closed.instances[1][1] +
                                       s_detail_census_closed.instances[1][2];
                //	Read BEFORE this episode's own reset below touches it: the value an overlay
                //	capture would have shown for the frame that just closed, the "displayed DT_CNT"
                //	this census explains.
                RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                            "VK detail census: frame %u closed - %u episodes (%u smap) | TRUE total %u instances, "
                            "%u batches | scene %u (still %u/wave0 %u/wave1 %u) | smap %u (still %u/wave0 %u/wave1 "
                            "%u) | displayed DT_CNT %u (last episode only - see the census comment above)",
                            s_detail_census_closed.frame, s_detail_census_closed.episodes,
                            s_detail_census_closed.episodes_smap, scene_total + smap_total,
                            s_detail_census_closed.batches[0] + s_detail_census_closed.batches[1],
                            scene_total, s_detail_census_closed.instances[0][0], s_detail_census_closed.instances[0][1],
                            s_detail_census_closed.instances[0][2],
                            smap_total, s_detail_census_closed.instances[1][0], s_detail_census_closed.instances[1][1],
                            s_detail_census_closed.instances[1][2],
                            Device.Statistic->RenderDUMP_DT_Count);
            }
        }
        ++s_detail_census.episodes;
        if (RImplementation.phase == CRender::PHASE_SMAP)
            ++s_detail_census.episodes_smap;
    }

    UpdateWind();

    Fvector4 dir1, dir2;
    dir1.set(_sin(m_time_rot_1), 0, _cos(m_time_rot_1), 0).normalize().mul(swing_current.amp1);
    dir2.set(_sin(m_time_rot_2), 0, _cos(m_time_rot_2), 0).normalize().mul(swing_current.amp2);

    //	Each draw binds its object's own mesh.
    RCache.set_CullMode(CULL_NONE);
    RCache.set_xform_world(Fidentity);

    //	Zeroed once per hw_Render episode, not per dump. hw_Render_dump runs three times
    //	(wave0, wave1, still), so a per-dump reset would discard what the previous two counted and
    //	the DT_Vis/Cnt overlay would show only the still-LOD's instances.
    Device.Statistic->RenderDUMP_DT_Count = 0;

    float scale = 1.f / float(quant);
    Fvector4 wave, prev_wave;
    Fvector4 consts;

    DetailDumpParams params[3];

    // Wave0
    consts.set(scale, scale, ps_r__Detail_l_aniso, ps_r__Detail_l_ambient);
    wave.set(1.f / 5.f, 1.f / 7.f, 1.f / 3.f, m_time_pos);
    prev_wave.set(1.f / 5.f, 1.f / 7.f, 1.f / 3.f, m_detail_prev_time);
    params[0] = {consts, wave.div(PI_MUL_2), dir1, prev_wave.div(PI_MUL_2), m_detail_prev_dir1, 1, 0};

    // Wave1
    wave.set(1.f / 3.f, 1.f / 7.f, 1.f / 5.f, m_time_pos);
    prev_wave.set(1.f / 3.f, 1.f / 7.f, 1.f / 5.f, m_detail_prev_time);
    params[1] = {consts, wave.div(PI_MUL_2), dir2, prev_wave.div(PI_MUL_2), m_detail_prev_dir2, 2, 0};

    // Still
    //	wave and prev_wave are Wave1's, already divided by PI_MUL_2; div works in place, so they are divided a second
    //	time here. Deliberate: the dx10 twin does the same, and the sway has to match.
    consts.set(scale, scale, scale, 1.f);
    params[2] = {consts, wave.div(PI_MUL_2), dir2, prev_wave.div(PI_MUL_2), m_detail_prev_dir2, 0, 1};

    //	r__vk_detail_async is for the scene pass alone. A shadow pass culls most of the blades it is handed, so it needs
    //	their number before it draws.
    //	The join comes first because a shadow pass plans into the scratch the workers of the scene pass still read.
    const bool smap_phase = RImplementation.phase == CRender::PHASE_SMAP;
    r5_detail_async_join();
    if (!smap_phase && r__vk_detail_async)
        render_detail_dumps_async(*this, params);
    else
        for (const DetailDumpParams& p : params)
            hw_Render_dump(p.consts, p.wave, p.wind, p.prev_wave, p.prev_wind, p.var_id, p.lod_id, L);

    //	What this frame drew is the next frame's previous swing; every call of one frame stores the same values. An SVP
    //	frame stores nothing: the next main frame's previous swing is the last main frame's.
    if (!Device.m_SecondViewport.IsSVPFrame())
    {
        m_detail_prev_time = m_time_pos;
        m_detail_prev_dir1.set(dir1);
        m_detail_prev_dir2.set(dir2);
    }

    RCache.set_CullMode(CULL_CCW);
}

//	Dedupe stamp: a (table, dump call) pair per table whose invariant set
//	(dump parameters, xform, grass_align, benders) draw_detail_dump has already
//	written during that call. Eight slots, round-robin; an evicted table only
//	costs a rewrite, never a wrong value.
struct SVkDetailInvariantStamp
{
    const R_constant_table* table;
    u32 call;
};
static SVkDetailInvariantStamp s_invariant_stamp[8];
static u32 s_invariant_next = 0;
static u32 s_dump_call = 0;

#if XR_PROFILER_ENABLED
//	Constant ring bytes taken for instanced blades. Render thread only.
static u64 s_diag_ring_bytes = 0;
u64 r5_detail_take_ring_bytes()
{
    const u64 bytes = s_diag_ring_bytes;
    s_diag_ring_bytes = 0;
    return bytes;
}
#endif

namespace
{
    //	The constant names a dump looks up.
    //	Function-local rather than file-scope: g_pStringContainer is created at runtime by
    //	xrMemory::_initialize, so a file-scope shared_str runs its constructor before the container
    //	exists. _set then stores a null rather than faulting, the object stays permanently empty
    //	and every lookup below misses silently, which draws as grass with no transform, no error,
    //	no validation message. This holds in a DLL as in the exe. A local static initialises on
    //	first call, long after xrCore is up. dx10DetailManager_VS.cpp declares its copies inside
    //	its dump function for the same reason.
    struct DetailDumpNames
    {
        shared_str consts{"consts"};
        shared_str wave{"wave"};
        shared_str dir2D{"dir2D"};
        shared_str xform{"xform"};

        // Vanilla grass/trees wind
        shared_str wave_prev{"wave_prev"};
        shared_str dir2D_prev{"dir2D_prev"};

        // Grass Benders
        shared_str benders_prevpos{"benders_prevpos"};
        shared_str benders_pos{"benders_pos"};
        shared_str benders_setup{"benders_setup"};

        shared_str grass_align{"grass_align"};

        shared_str detail_buffer{"detail_buffer"};
    };

    DetailDumpNames& detail_dump_names()
    {
        static DetailDumpNames names;
        return names;
    }

    //	Where the detail frame goes. DT_RENDER measures the whole of CDetailManager::Render
    //	(shared DetailManager.cpp); this narrows it to the dump and divides by batches. A batch is
    //	one draw: an object's whole run.
    //
    //	No per-batch CTimer pair anywhere in the dump: CTimer::GetElapsed_sec brackets its
    //	arithmetic with FPU::m64r()/m24r() (two pipeline-serialising control-word writes) on top
    //	of two QueryPerformanceCounter calls.
    //	Wall-clock throttled, no switch.
    //
    //	DT_RENDER submit-vs-fill split. Submit ticks bracket ONLY the draw call in
    //	draw_detail_instanced, with two raw CPU::QPC() reads per batch (never CTimer::GetElapsed_sec, see
    //	above). Fill is derived (total dump time minus submit), so the hot per-instance loop
    //	carries no added instrumentation. Gather is read from the shared DetailManager.cpp timers
    //	(RenderDUMP_DT_VIS/DT_Cache; identical cost model on both backends), not re-measured here.
    //	Accumulated across calls and reset by report_detail_dump.
    //	Under r__vk_detail_async, fill and DT_Render leave out the blades the scene pass hands to the workers and the wait for
    //	them in r5_detail_async_join. Blades written before their draw still count: a block that lands in a spill buffer and
    //	every shadow pass.
    struct DetailDumpProbe
    {
        float t_dump = 0.f; // milliseconds in the dumps, preparation included
        u32 last_report_ms = 0;
        u64 submit_ticks = 0;
        u32 items = 0;
        u32 batches = 0;
    };

    //	What decides whether a shadow pass draws a blade and at which size; fixed for one dump.
    struct DetailBladeCull
    {
        bool fade_by_light;
        float light_range_sq;
        float fade_distance;
        Fvector light_position;
    };

    //	Whether a shadow pass draws the blade, and the factor its size is multiplied by: it shrinks a blade with distance and
    //	drops it when the factor reaches zero, as the dx10 twin does. `slot_distance` is VisibleSlot::distance, the squared
    //	eye distance of the blade's slot.
    //	A shadow pass rejects by the light's range only when a light supplied a position, as the
    //	dx10 twin does only with a light pointer. Every light pass sets fade_distance to -1 and the
    //	sun cascade sets it non-negative, so fade_by_light tells them apart; the sun pass leaves
    //	light_position unset and must not read it. Otherwise the pass fades by fade_distance: -1
    //	means by distance to light_position, anything else past fade_distance. The dx10 file's
    //	per-blade sector tests are the same for every blade here and sit in prepare_detail_dump's
    //	skip_batches.
    ICF bool detail_blade_visible(const DetailBladeCull& cull, const Fvector& pos, float slot_distance, float& fade_scale)
    {
        fade_scale = 1.f;
        if (cull.fade_by_light && pos.distance_to_sqr(cull.light_position) >= cull.light_range_sq)
            return false;

        if (cull.fade_by_light)
            fade_scale -= pos.distance_to_xz_sqr(cull.light_position) * 0.005f;
        else if (slot_distance > cull.fade_distance)
            fade_scale -= (slot_distance - cull.fade_distance) * 0.005f;
        return fade_scale > 0.f;
    }

    //	Texture demand of the blades of one listed slot. See prepare_detail_dump for when the stamp is taken.
    float detail_slot_ssa(const CDetail& Object, float dist_sq, float max_scale)
    {
        if (dist_sq <= 0.f)
            return 0.f;
        const float r = Object.bv_sphere.R * max_scale;
        return (r * r) / dist_sq;
    }

    //	Stamps the demand of every listed object, from the slot records alone.
    void stamp_detail_demand(const CDetailManager::DetailVec& objects, const CDetailManager::vis_list& list, u32 lod_id,
                             const shared_str& detail_buffer)
    {
        for (u32 O = 0; O < objects.size(); ++O)
        {
            const CDetail* Object = objects[O];
            const ShaderElement* E = Object && Object->shader ? Object->shader->E[lod_id]._get() : nullptr;
            const VisibleSlotList& vis = list[O];
            if (!E || vis.empty())
                continue;
            float max_ssa = 0.f;
            for (const VisibleSlotList::Listed& slot : vis.listed())
                max_ssa = _max(max_ssa, detail_slot_ssa(*Object, slot.dist_sq, slot.max_scale));
            if (max_ssa <= 0.f)
                continue;
            for (u32 iPass = 0; iPass < E->passes.size(); ++iPass)
            {
                SPass* const pass = E->passes[iPass]._get();
                R_constant_table* T = pass->constants._get();
                //	draw_detail_object draws no other pass.
                if (T && T->get(detail_buffer))
                    r5_vk_demand_touch_pass(pass, max_ssa, 0, EVkDemandPath::Details);
            }
        }
    }

    //	One object's blades in the instance block.
    struct InstanceRun
    {
        u32 first, count; // instances, in the block
    };
    struct GatherChunk
    {
        u32 object;
        u32 slot_begin, slot_end; // indices into gather_slots, inside the object's own stretch of it
        u32 out_offset;           // first element of this chunk's slice of the output
        u32 blades;               // blades of its slots: the size of the slice
        u32 written;              // result of a shadow pass: the blades it kept, from out_offset
    };
    constexpr u32 k_gather_chunk_blades = 2048;
    //	A slot's blades are copied as one run, so extra workers mostly contend for memory and cost CPU time: their number
    //	follows the work, one per started k_gather_blades_per_worker blades, at most k_gather_max_workers and one per chunk.
    constexpr u32 k_gather_blades_per_worker = 65536;
    constexpr u32 k_gather_max_workers = 6;

    u32 detail_worker_count(u32 blades, u32 chunk_count)
    {
        const u32 by_blades = (blades + k_gather_blades_per_worker - 1) / k_gather_blades_per_worker;
        return _min(_min(by_blades, k_gather_max_workers), _min(chunk_count, u32(CPU::ID.n_threads)));
    }

    //	What a gather is planned into, kept between dumps for its capacity.
    struct DetailGatherScratch
    {
        xr_vector<InstanceRun> runs; // per object
        xr_vector<GatherChunk> chunks;
        //	Every instanced object's visible slots, one stretch per object, in the order its blades are gathered: nearest first
        //	in the scene pass, the listing order in a shadow pass. Filled before any worker starts and only read by them.
        xr_vector<VisibleSlot> gather_slots;
        xr_vector<float> slot_dist; // the front-to-back sort's eye distance per slot
    };

    //	Where a shadow pass stages its blades before they are copied to the ring. One for every dump: each is done with it
    //	before the next starts. Grown on demand and never value-initialised: every element a draw reads is written by a chunk
    //	first.
    struct DetailStaging
    {
        std::unique_ptr<InstanceData[]> blades;
        size_t capacity = 0;
    };

    //	Cuts the slots [slot_begin, slot_end) of one object into chunks. Adds their blades to total_blades.
    void cut_detail_chunks(DetailGatherScratch& scratch, u32 object, u32 slot_begin, u32 slot_end, u32& total_blades)
    {
        u32 blades = 0;
        for (u32 slot_index = slot_begin; slot_index < slot_end;)
        {
            blades += scratch.gather_slots[slot_index].count;
            ++slot_index;
            if (blades >= k_gather_chunk_blades || slot_index == slot_end)
            {
                scratch.chunks.push_back(GatherChunk{object, slot_begin, slot_index, total_blades, blades, 0});
                total_blades += blades;
                slot_begin = slot_index;
                blades = 0;
            }
        }
    }

    //	Lists every instanced object's visible slots and cuts them into chunks. Returns the blades listed.
    u32 plan_detail_gather(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                           bool sort_by_distance, shared_str& detail_buffer, DetailGatherScratch& scratch)
    {
        xr_vector<VisibleSlot>& gather_slots = scratch.gather_slots;

        scratch.runs.assign(objects.size(), InstanceRun{0, 0});
        scratch.chunks.clear();
        gather_slots.clear();

        u32 total_blades = 0;
        for (u32 O = 0; O < objects.size(); ++O)
        {
            VisibleSlotList& vis = list[O];
            const ShaderElement* E = objects[O]->shader ? objects[O]->shader->E[lod_id]._get() : nullptr;
            if (vis.empty() || !E)
                continue;

            bool instanced = false;
            for (u32 iPass = 0; !instanced && iPass < E->passes.size(); ++iPass)
            {
                R_constant_table* T = E->passes[iPass]->constants._get();
                instanced = T && T->get(detail_buffer);
            }
            if (!instanced)
                continue;

            const u32 slot_begin = u32(gather_slots.size());
            //	Only the scene pass orders by distance: a shadow pass has no early-z to feed, and its blades are the same set.
            if (sort_by_distance && size_t(vis.end() - vis.begin()) >= kSlotSortMinSlots)
                r5_bucket_sort_slots_front_to_back(vis, gather_slots, scratch.slot_dist);
            else
                gather_slots.insert(gather_slots.end(), vis.begin(), vis.end());
            cut_detail_chunks(scratch, O, slot_begin, u32(gather_slots.size()), total_blades);
        }
        return total_blades;
    }

    //	What a chunk is gathered from and into; read-only while workers run.
    struct DetailGatherJob
    {
        const VisibleSlot* gather_slots = nullptr;
        InstanceData* out = nullptr;
        DetailBladeCull cull{}; // shadow passes only
    };

    //	The scene pass draws every listed blade as it is: each slot's run goes out in one copy, also straight into the ring.
    void copy_detail_chunk(const DetailGatherJob& job, GatherChunk& c)
    {
        InstanceData* out = job.out + c.out_offset;
        for (u32 s = c.slot_begin; s < c.slot_end; ++s)
        {
            const VisibleSlot& slot = job.gather_slots[s];
            memcpy(out, slot.data, size_t(slot.count) * sizeof(InstanceData));
            out += slot.count;
        }
    }

    //	A shadow pass keeps and shrinks blades one by one (detail_blade_visible), into ordinary memory.
    void filter_detail_chunk(const DetailGatherJob& job, GatherChunk& c)
    {
        //	A copy: the loop stores floats, so the compiler would have to read the job's again for every blade.
        const DetailBladeCull cull = job.cull;
        InstanceData* const first = job.out + c.out_offset;
        InstanceData* out = first;
        for (u32 s = c.slot_begin; s < c.slot_end; ++s)
        {
            const VisibleSlot& slot = job.gather_slots[s];
            for (u32 i = 0; i < slot.count; ++i)
            {
                const InstanceData& blade = slot.data[i];
                float fade_scale;
                if (!detail_blade_visible(cull, blade.pos, slot.distance, fade_scale))
                    continue;
                *out = blade;
                out->scale *= fade_scale;
                ++out;
            }
        }
        c.written = u32(out - first);
    }

    //	Gathers every chunk, on the pool's threads as well when there is work for more than one. Returns after all of them are
    //	done.
    void run_detail_gather(const DetailGatherJob& job, xr_vector<GatherChunk>& chunks, u32 total_blades,
                           void (*walk)(const DetailGatherJob&, GatherChunk&))
    {
        const u32 chunk_count = u32(chunks.size());
        const u32 workers = detail_worker_count(total_blades, chunk_count);
        if (workers > 1)
        {
            std::atomic<u32> next_chunk{0};
            auto drain = [&]
            {
                for (;;)
                {
                    const u32 i = next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (i >= chunk_count)
                        return;
                    walk(job, chunks[i]);
                }
            };

            xr_task_group group;
            //	The group is waited on every path out of this block: its tasks hold references into this frame.
            struct Joiner
            {
                xr_task_group& g;
                bool joined = false;
                ~Joiner()
                {
                    if (!joined)
                        g.wait();
                }
                void join()
                {
                    joined = true;
                    g.wait();
                }
            } joiner{group};
            //	This thread is one of the workers.
            for (u32 w = 1; w < workers; ++w)
                group.run([&drain]()
                          {
                              //	xr_task_group::run already registers the pool thread with the profiler.
                              PROF_EVENT("R5::DetailGatherWorker", PROF_CAT(Rendering));
                              drain();
                          });
            {
                PROF_EVENT("R5::DetailGatherMain", PROF_CAT(Rendering));
                drain();
            }
            {
                PROF_EVENT("R5::DetailGatherWait", PROF_CAT(Wait));
                joiner.join();
            }
        }
        else
        {
            for (GatherChunk& c : chunks)
                walk(job, c);
        }
    }

    //	Copies the staged blades into one block of the constant ring and records each object's run. Without a block no
    //	object has a run.
    void upload_detail_instances(DetailGatherScratch& scratch, const InstanceData* staged, u32 total_written,
                                 DetailInstanceBlock& block)
    {
        xr_vector<InstanceRun>& runs = scratch.runs;

        if (total_written)
        {
            PROF_EVENT("R5::DetailUpload", PROF_CAT(Rendering));
            void* rows = ConstantRingVK.Alloc(VkDeviceSize(total_written) * sizeof(InstanceData), block.offset, block.buffer);
            if (rows)
            {
#if XR_PROFILER_ENABLED
                s_diag_ring_bytes += u64(total_written) * sizeof(InstanceData);
#endif
                //	Sequential writes into write-combined memory, each object's blades contiguous in listing order.
                u32 next = 0;
                u32 last_object = u32(-1);
                for (const GatherChunk& c : scratch.chunks)
                {
                    if (c.object != last_object)
                    {
                        last_object = c.object;
                        runs[c.object].first = next;
                    }
                    runs[c.object].count += c.written;
                    if (c.written)
                        memcpy((InstanceData*)rows + next, staged + c.out_offset, size_t(c.written) * sizeof(InstanceData));
                    next += c.written;
                }
                block.count = total_written;
            }
        }

        if (!block.count)
            std::fill(runs.begin(), runs.end(), InstanceRun{0, 0});
    }

    //	Every instanced object's blades are in the block before the first draw. A draw takes its
    //	own uniform block from the same ring, and when that lands on a full spill buffer the buffer
    //	holding the blades is retired and flushed on the spot, so a blade written after the first
    //	draw would never reach the device on a non-coherent heap. One allocation per dump also
    //	means a failed one is reported once, and the dump's objects are skipped.
    //
    //	The gather is split into chunks that worker threads drain. A chunk is a stretch of whole slots of
    //	ONE object, about k_gather_chunk_blades blades, so one very common species still splits
    //	across workers. Each chunk owns a disjoint slice of the output sized by its slots' blades and
    //	writes only that slice plus its own result field. Workers make no Vulkan, RCache, statistics
    //	or demand calls.
    //
    //	A shadow pass culls most of the camera's blades, so its survivors are staged in ordinary
    //	memory first and the ring is asked for exactly their number.
    void filter_detail_instances(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                                 const DetailBladeCull& cull, DetailDumpNames& names, DetailGatherScratch& scratch,
                                 DetailInstanceBlock& block)
    {
        const u32 total_blades = plan_detail_gather(objects, list, lod_id, false, names.detail_buffer, scratch);

        static DetailStaging staging;
        if (total_blades > staging.capacity)
        {
            staging.capacity = size_t(total_blades) + size_t(total_blades) / 4;
            staging.blades.reset(new InstanceData[staging.capacity]);
        }

        const DetailGatherJob job{scratch.gather_slots.data(), staging.blades.get(), cull};
        run_detail_gather(job, scratch.chunks, total_blades, filter_detail_chunk);

        u32 total_written = 0;
        for (const GatherChunk& c : scratch.chunks)
            total_written += c.written;
        upload_detail_instances(scratch, staging.blades.get(), total_written, block);
    }

    //	r__vk_detail_async: the draws are recorded first and the workers copy the blades behind them, until
    //	r5_detail_async_join at the end of CRender::Render, ahead of the only submit that carries the grass draws. Only the
    //	scene pass is copied this way: it drops nothing, so every draw's first instance and count are known at once.
    //	The workers read their dump's scratch and the slot runs named there. The next dump to reuse a scratch is a shadow
    //	pass, which joins first (hw_Render). The runs outlive the join although each list is emptied after its draw (see
    //	CDetailManager::VisibleSlot). Only a block in the ring's primary buffer is written late, because that buffer is
    //	flushed at the end of the frame; a spill buffer can be flushed by any later allocation.
    struct DetailAsyncFill
    {
        struct Dump
        {
            DetailGatherJob job;
            DetailGatherScratch* scratch = nullptr;
            u32 first = 0; // the dump's first index in the shared chunk count
        };
        Dump dumps[3];
        u32 dump_count = 0;
        u32 chunk_count = 0;
        u32 blade_count = 0;
        std::atomic<u32> next_chunk{0};
        xr_task_group group;

        void drain()
        {
            for (;;)
            {
                const u32 i = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (i >= chunk_count)
                    return;
                u32 d = dump_count - 1;
                while (i < dumps[d].first)
                    --d;
                copy_detail_chunk(dumps[d].job, dumps[d].scratch->chunks[i - dumps[d].first]);
            }
        }

        void add(const DetailGatherJob& job, DetailGatherScratch& scratch, u32 blades)
        {
            Dump& d = dumps[dump_count++];
            d.job = job;
            d.scratch = &scratch;
            d.first = chunk_count;
            chunk_count += u32(scratch.chunks.size());
            blade_count += blades;
        }

        //	After the last add: the workers read the dumps from here on.
        void start()
        {
            next_chunk.store(0, std::memory_order_relaxed);
            const u32 workers = detail_worker_count(blade_count, chunk_count);
            for (u32 w = 0; w < workers; ++w)
                group.run([this]()
                          {
                              PROF_EVENT("R5::DetailFillWorker", PROF_CAT(Rendering));
                              drain();
                          });
        }

        void join()
        {
            if (!dump_count)
                return;
            {
                PROF_EVENT("R5::DetailFillMain", PROF_CAT(Rendering));
                drain();
            }
            {
                PROF_EVENT("R5::DetailFillJoin", PROF_CAT(Wait));
                group.wait();
            }
            dump_count = 0;
            chunk_count = 0;
            blade_count = 0;
        }
    };

    DetailAsyncFill& detail_async_fill()
    {
        static DetailAsyncFill fill;
        return fill;
    }

    //	The scene pass drops nothing, so the block and every run are reserved at their exact size and the blades are copied
    //	straight into the ring: now, or with `async` by the workers the caller starts.
    void copy_detail_instances(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                               DetailDumpNames& names, DetailGatherScratch& scratch, DetailInstanceBlock& block, bool async)
    {
        const u32 total_blades = plan_detail_gather(objects, list, lod_id, true, names.detail_buffer, scratch);
        if (!total_blades)
            return;
        void* rows = ConstantRingVK.Alloc(VkDeviceSize(total_blades) * sizeof(InstanceData), block.offset, block.buffer);
        if (!rows)
            return;
#if XR_PROFILER_ENABLED
        s_diag_ring_bytes += u64(total_blades) * sizeof(InstanceData);
#endif
        block.count = total_blades;
        for (const GatherChunk& c : scratch.chunks)
        {
            InstanceRun& run = scratch.runs[c.object];
            if (!run.count)
                run.first = c.out_offset;
            run.count += c.blades;
        }

        const DetailGatherJob job{scratch.gather_slots.data(), (InstanceData*)rows};
        if (async && block.buffer == ConstantRingVK.buffer)
            detail_async_fill().add(job, scratch, total_blades);
        else
            run_detail_gather(job, scratch.chunks, total_blades, copy_detail_chunk);
    }

    //	The shader constants that are the same for every object and pass of one dump.
    struct DetailDumpConstants
    {
        const Fvector4& consts;
        const Fvector4& wave;
        const Fvector4& wind;
        const Fvector4& prev_wave;
        const Fvector4& prev_wind;
    };

    //	What the draw steps of one dump share.
    struct DetailDumpDraw
    {
        const DetailDumpConstants constants;
        DetailDumpNames& names;
        DetailDumpProbe& probe;
        const DetailInstanceBlock& block;
        const u32 var_id;
        const u32 lod_id;
        const u32 dump_call;
        const bool smap_phase;
        const bool skip_batches;
    };

    //	One draw and its bookkeeping. The submit time is two raw QPC reads around the draw, only
    //	under RenderDebug::Enabled(), for the reason given at DetailDumpProbe.
    template <class Draw>
    ICF void submit_detail_draw(DetailDumpDraw& dump, u32 blades, u32 verts_per_blade, Draw&& draw)
    {
        Device.Statistic->RenderDUMP_DT_Count += blades;
        const bool probe = RenderDebug::Enabled();
        const u64 probe_t0 = probe ? CPU::QPC() : 0;
        draw();
        if (probe)
        {
            dump.probe.submit_ticks += CPU::QPC() - probe_t0;
            const u32 cp = dump.smap_phase ? 1u : 0u;
            s_detail_census.instances[cp][dump.var_id] += blades;
            ++s_detail_census.batches[cp];
            dump.probe.items += blades;
            ++dump.probe.batches;
        }
        RCache.stat.geometry(dump.smap_phase).s_details.add(blades * verts_per_blade);
    }

    //	Binds one pass of a detail element.
    void bind_detail_pass(ShaderElement* E, u32 iPass, DetailDumpNames& names)
    {
        RCache.set_Element(E, iPass);
        //	Same call the dx10 detail manager makes after its bind: without it the grass
        //	packs whatever material the previous walker applied.
        RCache.apply_lmaterial();
        //	Probed here rather than at shader load because this is the element the constants
        //	actually go to; details\set reflecting a name says nothing about what a detail
        //	shader reflected. Same diagnostic-first ordering as the reported-count guard
        //	in draw_detail_object: constants_reported is this topic's one-shot budget.
        static bool constants_reported = false;
        if (RenderDebug::Enabled() && !constants_reported)
        {
            constants_reported = true;
            report_constant(names.consts);
            report_constant(names.wave);
            report_constant(names.dir2D);
            report_constant(names.xform);
            report_constant(names.wave_prev);
            report_constant(names.dir2D_prev);
            report_constant(names.benders_prevpos);
            report_constant(names.benders_pos);
            report_constant(names.benders_setup);
            report_constant(names.grass_align);
        }
    }

    //	Writes the dump's constants into the bound table unless this dump already has.
    void write_detail_pass_constants(const DetailDumpDraw& dump)
    {
        //	The dump parameters, xform, grass_align and the benders are
        //	identical for every object and pass of this call, so they are written
        //	once per bound table per call instead of once per pass.
        bool write_invariants = true;
        for (const SVkDetailInvariantStamp& st : s_invariant_stamp)
        {
            if (st.table == RCache.get_ctable() && st.call == dump.dump_call)
            {
                write_invariants = false;
                break;
            }
        }
        if (write_invariants)
        {
            DetailDumpNames& names = dump.names;
            const DetailDumpConstants& k = dump.constants;
            s_invariant_stamp[s_invariant_next] = {RCache.get_ctable(), dump.dump_call};
            s_invariant_next = (s_invariant_next + 1) % 8;

            RCache.set_c(names.consts, k.consts);
            RCache.set_c(names.wave, k.wave);
            RCache.set_c(names.dir2D, k.wind);
            RCache.set_c(names.xform, Device.mFullTransform);
            RCache.set_c(names.grass_align, ps_ssfx_terrain_grass_align);

            RCache.set_c(names.wave_prev, k.prev_wave);
            RCache.set_c(names.dir2D_prev, k.prev_wind);

            const auto& benders = RImplementation.benders;
            if (benders.count)
                RCache.set_c(names.benders_setup, benders.setup);
            upload_benders(RCache, names.benders_pos, benders.count, benders.pos, benders.dir);
            upload_benders(RCache, names.benders_prevpos, benders.count, benders.prev_pos, benders.prev_dir);
        }
    }

    //	The draw of one pass: the object's own mesh, instanced over its run of the block.
    void draw_detail_instanced(DetailDumpDraw& dump, CDetail& Object, const R_constant& C_buffer, const InstanceRun run)
    {
        vk_bind_structured_srv(RCache, C_buffer.samp.index, dump.block.buffer, dump.block.offset,
                               VkDeviceSize(dump.block.count) * sizeof(InstanceData));
        RCache.set_Geometry(Object.hw_Geom);
        submit_detail_draw(dump, run.count, Object.number_vertices, [&]
                           {
                               RCache.RenderInstancedIndexed(D3DPT_TRIANGLELIST, 0, 0, Object.number_vertices, 0,
                                                             Object.number_indices / 3, run.count, run.first);
                           });
    }

    //	Draws every pass of one object's element that reads `detail_buffer`; hw_Load_Shaders names the others.
    void draw_detail_object(CDetailManager& dm, DetailDumpDraw& dump, const DetailGatherScratch& scratch, u32 O)
    {
        CDetail& Object = *dm.objects[O];
        const u32 lod_id = dump.lod_id;
        //	A detail whose shader never produced this LOD element cannot draw. The visible list
        //	is still cleared, so one broken detail shader costs its own grass and nothing else's.
        ShaderElement* E = Object.shader ? Object.shader->E[lod_id]._get() : nullptr;
        //	DX11 dereferences this element unguarded, so a null here is R5 failing to build
        //	something R4 built, and it costs exactly this model's grass everywhere it grows.
        //	Patchy detail that moves with the view looks identical to culling from the outside,
        //	so it is counted rather than inferred.
        if (!E)
        {
            static u32 reported = 0;
            //	The diagnostic gate MUST short-circuit first, as in r5_report_gap (vkLog.cpp):
            //	++reported spends this topic's budget, so evaluating it un-instrumented would
            //	burn all 4 slots on ordinary play before a diagnostic run sees one.
            if (RenderDebug::Enabled() && reported < 4)
            {
                ++reported;
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "[DETAILS] model %u has no element %u - its grass never draws",
                            O, lod_id);
            }
        }
        if (!E || dump.skip_batches || !scratch.runs[O].count)
            return;
        for (u32 iPass = 0; iPass < E->passes.size(); ++iPass)
        {
            R_constant_table* T = E->passes[iPass]->constants._get();
            const R_constant* const C_buffer = T ? T->get(dump.names.detail_buffer) : nullptr;
            if (!C_buffer)
                continue;
            bind_detail_pass(E, iPass, dump.names);
            write_detail_pass_constants(dump);
            draw_detail_instanced(dump, Object, *C_buffer, scratch.runs[O]);
        }
    }

    //	What the SlotItem pool holds. cache_pool is the one array of Slots the cache grid points into
    //	(cache_Initialize), and cache_Decompress is the only place that fills their item lists. A slot
    //	that is pending or empty has no items. One pass over dm_cache_size slots, only from the
    //	throttled report, so it costs nothing in a normal frame.
    void report_detail_pool(const CDetailManager& dm)
    {
        u64 live_items = 0;
        u32 ready_slots = 0;
        for (u32 s = 0; s < u32(dm_cache_size); ++s)
        {
            const CDetailManager::Slot& slot = dm.cache_pool[s];
            if (slot.empty || slot.type != CDetailManager::stReady)
                continue;
            ++ready_slots;
            for (u32 g = 0; g < dm_obj_in_slot; ++g)
                live_items += slot.G[g].items.size();
        }
        constexpr double mb = 1024.0 * 1024.0;
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK detail pool: %llu live items in %u decompressed slots, %.1f MB items",
                    (unsigned long long)live_items, ready_slots,
                    double(live_items) * sizeof(CDetailManager::SlotItem) / mb);
    }

    //	The throttled log of the dump's cost and of the item pool. Restarts the probe's totals.
    void report_detail_dump(const CDetailManager& dm, DetailDumpProbe& probe)
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK details: %u batches in %.2f ms, %.1f us per batch | validation %s",
                    probe.batches, probe.t_dump,
                    probe.batches ? probe.t_dump * 1000.f / float(probe.batches) : 0.f,
                    RenderDebug::ValidationEnabled() ? "ON - figures are void" : "off");

        //	The gather/submit/fill split. 'gather' is the shared UpdateVisibleM+cache_Update walk
        //	(DetailManager.cpp, identical on both backends; printed for context, not a VK cost).
        //	'submit' is measured directly (see DetailDumpProbe). 'fill' is
        //	derived: total dump time minus submit, i.e. element/pass bind, constants, and the
        //	blades copied or filtered before their draw. Read only from a run without -dxgi-dbg
        //	(the validation layers tax every vkCmd call); the diagnostic gate alone does not void
        //	these figures.
        {
            const float submit_ms = float(double(probe.submit_ticks) * 1000.0 / double(CPU::qpc_freq ? CPU::qpc_freq : 1));
            const float fill_ms = probe.t_dump - submit_ms;
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK detail probe: gather %.2f/%.2f ms (vis/cache) | fill %.2f ms%s | submit %.2f ms (%.1f us/batch) | "
                        "%u items, %u batches | validation %s",
                        Device.Statistic->RenderDUMP_DT_VIS.result, Device.Statistic->RenderDUMP_DT_Cache.result,
                        fill_ms, r__vk_detail_async ? " (r__vk_detail_async 1: excludes the blades filled behind the draws)" : "", submit_ms,
                        probe.batches ? submit_ms * 1000.f / float(probe.batches) : 0.f,
                        probe.items, probe.batches,
                        RenderDebug::ValidationEnabled() ? "ON - figures are void" : "off");
        }

        report_detail_pool(dm);

        probe.t_dump = 0.f;
        probe.submit_ticks = 0;
        probe.items = 0;
        probe.batches = 0;
    }

    //	One dump between its gather and its last draw.
    struct DetailDump
    {
        DetailDumpParams params;
        DetailInstanceBlock block;
        DetailGatherScratch* scratch = nullptr;
        bool smap_phase = false;
        bool skip_batches = false;
    };

    DetailDumpProbe& detail_dump_probe()
    {
        static DetailDumpProbe probe;
        return probe;
    }

    //	Decides what the dump draws and gathers it. `async` leaves the blades to the workers the caller starts.
    void prepare_detail_dump(CDetailManager& dm, DetailDump& dump, bool async)
    {
        const u32 var_id = dump.params.var_id;
        const u32 lod_id = dump.params.lod_id;
        CDetailManager::vis_list& list = dm.m_visibles[var_id];

        //	Once per dump: neither operand of the sector-visibility test below, nor
        //	light_sector_visible, is written anywhere reachable from this function during one
        //	dump. pOutdoorSector/pLastSector change only in LoadSectors/UnloadSectors
        //	and once per frame in CRender::Calculate; m_camera_sector_frustums is cleared and refilled
        //	only by render_scene_static (a sibling top-level phase never called from here);
        //	light_sector_visible is a caller-set member written only around the caller's own
        //	hw_Render(...) call sites (saved/restored there). Both are hoisted once per dump/light
        //	instead of once per instance.
        const bool sector_reject = RImplementation.pOutdoorSector != RImplementation.pLastSector &&
                                   !RImplementation.m_camera_sector_frustums.is_reached(RImplementation.pOutdoorSector);
        const bool smap_light_visible = dm.light_sector_visible;
        const bool smap_phase = RImplementation.phase == CRender::PHASE_SMAP;
        dump.smap_phase = smap_phase;
        //	Both reject tests are per-dump constants, so when either holds EVERY instance of every
        //	object would `continue`: skip the gather and the pass loop (binds, constant maps) outright.
        //	The clear in clear_detail_dump still runs: skipping it would leave m_visibles
        //	listing slots next frame.
        dump.skip_batches = sector_reject || (smap_phase && !smap_light_visible);

        //	Detail textures reach the screen only through this function, so their demand is stamped
        //	here: before clear_detail_dump drops the visible list when grass shadows are off, which the
        //	scene pass would otherwise find empty. The three dumps of a frame (wave0, wave1, still)
        //	each see their own (var_id, lod_id) element and list, so every blade is stamped once. The
        //	shadow passes draw the same blades and add no demand. Listed::dist_sq is this frame's
        //	squared distance, so the size proxy has the `radius^2 / distSQ` shape of every other demand site.
        //	The size is taken from every listed blade, drawn or not. The blades of one listed slot share
        //	the distance and (R * s)^2 / d is monotonic in |s|, so the slot's largest |scale|, recorded
        //	with the list, gives the maximum of its blades.
        if (RImplementation.phase == CRender::PHASE_NORMAL && RImplementation.has_details() && psDeviceFlags.is(rsDetails))
            stamp_detail_demand(dm.objects, list, lod_id, detail_dump_names().detail_buffer);

        static DetailGatherScratch s_scratch[3];
        dump.scratch = &s_scratch[var_id];
        if (dump.skip_batches)
            return;
        if (smap_phase)
        {
            const DetailBladeCull cull{dm.fade_distance <= -1, _sqr(dm.light_range), dm.fade_distance, dm.light_position};
            filter_detail_instances(dm.objects, list, lod_id, cull, detail_dump_names(), *dump.scratch, dump.block);
        }
        else
            copy_detail_instances(dm.objects, list, lod_id, detail_dump_names(), *dump.scratch, dump.block, async);
    }

    //	Draws a prepared dump.
    void draw_detail_dump(CDetailManager& dm, const DetailDump& dump)
    {
        const DetailDumpParams& p = dump.params;
        //	Per-call identity for the invariant stamp. Keyed on the call, not on (table, var_id,
        //	frame): hw_Render runs several times a frame, and prev_wave/prev_wind change between those
        //	calls (m_detail_prev_time advances at the end of each frame's first call), so a frame-keyed
        //	stamp would keep the first call's prev values for the rest of the frame.
        const u32 dump_call = ++s_dump_call;
        DetailDumpDraw draw{{p.consts, p.wave, p.wind, p.prev_wave, p.prev_wind}, detail_dump_names(), detail_dump_probe(), dump.block, p.var_id, p.lod_id, dump_call, dump.smap_phase, dump.skip_batches};

        CDetailManager::vis_list& list = dm.m_visibles[p.var_id];
        for (u32 O = 0; O < dm.objects.size(); O++)
        {
            if (!list[O].empty())
                draw_detail_object(dm, draw, *dump.scratch, O);
        }

        if (dump.block.count)
            vk_unbind_structured_srv(RCache);
    }

    //	Empties the dump's visible lists after its last draw. The gather keeps its own copy of the slot records.
    void clear_detail_dump(CDetailManager& dm, const DetailDump& dump)
    {
        //	The lists stay while a later pass may draw shadows from them: with ssfx grass shadows on, and in a shadow pass
        //	with grass shadows enabled.
        if (ps_ssfx_grass_shadows.x > 0)
            return;
        if (psDeviceFlags2.test(rsGrassShadow) && CRender::PHASE_NORMAL != RImplementation.phase)
            return;
        for (VisibleSlotList& vis : dm.m_visibles[dump.params.var_id])
            if (!vis.empty())
                vis.clear_not_free();
    }

    //	Times what is drawn in its scope for report_detail_dump, which it calls when a report is due. The timer runs only under
    //	RenderDebug::Enabled(): Start() is a QPC read.
    struct DetailDumpTimer
    {
        const CDetailManager& dm;
        CTimer timer;
        explicit DetailDumpTimer(const CDetailManager& _dm) : dm(_dm)
        {
            if (RenderDebug::Enabled())
                timer.Start();
        }
        DetailDumpTimer(const DetailDumpTimer&) = delete;
        DetailDumpTimer& operator=(const DetailDumpTimer&) = delete;
        ~DetailDumpTimer()
        {
            if (!RenderDebug::Enabled())
                return;
            DetailDumpProbe& probe = detail_dump_probe();
            //	Accumulated across every call this frame: hw_Render_dump runs once per detail variant and
            //	LOD, so one call's numbers would say nothing. One timer pair per dump, or one for all three
            //	under r__vk_detail_async, never one per batch (see DetailDumpProbe).
            //
            //	Read this ONLY from a run without -dxgi-dbg. Validation cost is per-command and this path
            //	issues a push-descriptor plus a draw per batch, so the layers land almost entirely here
            //	and would frame a validation artefact as a draw-path defect.
            probe.t_dump += timer.GetElapsed_sec() * 1000.f;
            if (RenderDebug::Throttled(probe.last_report_ms, 10000))
                report_detail_dump(dm, probe);
        }
    };
} // namespace

void r5_detail_async_join()
{
    detail_async_fill().join();
}

//	The scene pass under r__vk_detail_async: hw_Render's three dumps, all prepared before the first draw so that the
//	workers start on one list.
static void render_detail_dumps_async(CDetailManager& dm, const DetailDumpParams (&params)[3])
{
    const DetailDumpTimer timer(dm);
    DetailDump dumps[3];
    for (u32 i = 0; i < 3; ++i)
    {
        dumps[i].params = params[i];
        prepare_detail_dump(dm, dumps[i], true);
    }
    detail_async_fill().start();
    for (const DetailDump& dump : dumps)
    {
        draw_detail_dump(dm, dump);
        clear_detail_dump(dm, dump);
    }
}

void CDetailManager::hw_Render_dump(const Fvector4& consts, const Fvector4& wave, const Fvector4& wind,
                                    const Fvector4& prev_wave, const Fvector4& prev_wind, u32 var_id, u32 lod_id,
                                    light* L)
{
    if (RImplementation.phase == CRender::PHASE_SMAP && var_id == 0)
        return;

    const DetailDumpTimer timer(*this);
    DetailDump dump;
    dump.params = {consts, wave, wind, prev_wave, prev_wind, var_id, lod_id};
    prepare_detail_dump(*this, dump, false);
    draw_detail_dump(*this, dump);
    clear_detail_dump(*this, dump);
}
