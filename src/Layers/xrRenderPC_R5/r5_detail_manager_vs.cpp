// r5_detail_manager_vs.cpp : the detail-object draw path under USE_VK. Counterpart of
// xrRenderDX10/dx10DetailManager_VS.cpp, as vkResourceManager_Resources.cpp is of its dx10
// file. The geometry half (hw_Load_Geom / hw_Unload) is shared and stays in
// xrRender/DetailManager_VS.cpp; only what talks to the backend lives here.
//
// Behaviour relative to the dx10 file:
//   - apply_lmaterial IS called after the element bind, as in the dx10 twin: details pack the
//     G-buffer material word from L_material.w.
//   - The general (non-shadow-pass) is_sector_visible reject dx10 applies to every instance
//     has a counterpart here: GMBase is never populated on R5 (no DSGraphManager walk), so the
//     port reads the camera's TraverseSectors result, m_camera_sector_frustums (the reject
//     render_scene_static's admission test applies to statics), seeded at pLastSector as
//     GMBase.traverse is on dx10. See hw_Render_dump. The PHASE_SMAP-scoped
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
//     PHASE_SMAP-gated block next to the fade branch, driven off light_position/light_range
//     and applied only to light passes (fade_distance == -1), not the sun cascade.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "../xrRenderVK/vkConstantRing.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRender/DetailManager.h"
#include "r5_console.h" // r__vk_detail_async
#include "r5_internal.h" // r5_detail_async_join
#include "r5_vk_demand.h"

#include "../../xrEngine/igame_persistent.h"
#include "../../xrEngine/environment.h"

//	_mm_prefetch, for the instance walk in hw_Render_dump (DetailManager.cpp includes the same
//	header for the same reason).
#include <xmmintrin.h>
#include <memory>

// Wind state of the previous frame, for motion vectors (same file-scope shape as the dx10
// path).
static u32 prev_frame = -1;
static float prev_time = 0;
static Fvector4 prev_dir1 = {0, 0, 0}, prev_dir2 = {0, 0, 0};

const int quant = 16384;

//	One element of the `uniform float2x4 array[61]` the r3 detail shaders read when USE_DX11 is not defined: row 0 is
//	{hpb, scale}, row 1 is {pos, hemi}. Same layout as InstanceDataDX10 in dx10DetailManager_VS.cpp. R5 compiles
//	with -Zpr, so a float2x4 element is two consecutive float4 rows.
namespace
{
struct DetailInstanceRows
{
	Fvector hpb;
	float scale;
	Fvector pos;
	float hemi;
};
static_assert(sizeof(DetailInstanceRows) == 32, "a detail instance must occupy two float4 rows");

//	One element of the `StructuredBuffer<InstanceData> detail_buffer` the r3 detail shaders read under USE_DX11. Same
//	layout as InstanceData in dx10DetailManager_VS.cpp.
struct DetailInstance
{
	Fvector hpb;
	float scale;
	Fvector pos;
	float hemi;
	Fvector4 exdata; // terrain normal, alpha
};
static_assert(sizeof(DetailInstance) == 48, "must match InstanceData in the detail shaders");

//	The instanced blades of one dump: one block of the constant ring holding every object's run back to back. Each object
//	draws its run by first instance, so the buffer the shaders read stays the same from the first object to the last.
struct DetailInstanceBlock
{
	VkBuffer buffer = VK_NULL_HANDLE;
	u32 offset = 0;
	u32 count = 0; // blades; zero until the block is allocated
};

//	One slot of an object's run, in the order its blades are gathered. item_count is the one recorded when the slot was
//	listed: the chunk capacities and the walk that fills them both go by it.
struct GatherSlot
{
	const CDetailManager::SlotItemVec* items;
	u32 item_count;
};

//	Radial buckets of the scene-pass slot order, and the fewest slots worth a sort: below it the listing order is as good.
constexpr u32 kSlotBuckets = 64;
constexpr size_t kSlotSortMinSlots = 16;

//	Appends the slots of one object to `out` nearest first, so the scene pass's early-z rejects the grass behind them. A
//	stable counting sort on linear eye distance (sqrt of the squared distance recorded with each listed slot), so it is
//	O(slots) with no comparisons and keeps fine bucket resolution in the near field where grass overdraw is highest. It
//	reads only the list's own arrays, never the scattered slot vectors. The buckets span the farthest finite slot actually
//	listed rather than a fixed radius, so any r__detail_radius gets the full spread. NaN or non-positive distances land in
//	bucket 0; non-finite large distances clamp to the farthest bucket.
static void r5_bucket_sort_slots_front_to_back(const CDetailManager::VisibleSlotList& vis, xr_vector<GatherSlot>& out)
{
	const xr_vector<CDetailManager::VisibleSlotList::Listed>& listed = vis.listed();

	//	One square root per slot, used by both passes below.
	static xr_vector<float> dist;
	dist.clear();
	float max_d = 1.f;
	for (const CDetailManager::VisibleSlotList::Listed& slot : listed)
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
	for (const CDetailManager::SlotItemVec* items : vis)
	{
		out[offsets[bucket_of(dist[i])]++] = {items, listed[i].item_count};
		++i;
	}
}

//	Appends the slots of one object to `out` in the order they were listed.
static void r5_append_slots_in_listing_order(const CDetailManager::VisibleSlotList& vis, xr_vector<GatherSlot>& out)
{
	size_t i = 0;
	for (const CDetailManager::SlotItemVec* items : vis)
		out.push_back({items, vis.listed()[i++].item_count});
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
	if (T0)
	{
		hwc_consts = T0->get("consts");
		hwc_wave = T0->get("wave");
		hwc_wind = T0->get("dir2D");
		hwc_array = T0->get("array");
	}
	if (T1)
	{
		hwc_s_consts = T1->get("consts");
		hwc_s_xform = T1->get("xform");
		hwc_s_array = T1->get("array");
	}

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
		RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
			"[DETAILS] details\\set constants - wave(consts %s, wave %s, dir2D %s, array %s), "
		    "still(consts %s, xform %s, array %s)",
		    hwc_consts ? "ok" : "MISSING", hwc_wave ? "ok" : "MISSING",
		    hwc_wind ? "ok" : "MISSING", hwc_array ? "ok" : "MISSING",
		    hwc_s_consts ? "ok" : "MISSING", hwc_s_xform ? "ok" : "MISSING",
		    hwc_s_array ? "ok" : "MISSING");

	//	How the detail objects' own shaders take their blades (DetailManager.h, hw_batched). The first `array` found sets
	//	the layout the batched buffer is built for; hw_Render_dump skips and names a pass that declares the other one.
	hw_batched = false;
	hw_array_rows = 2;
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
				R_constant_table* T = E->passes[iPass]->constants._get();
				if (!T)
					continue;
				++passes;
				if (T->get("detail_buffer"))
				{
					++instanced;
					continue;
				}
				const ref_constant A = T->get("array");
				if (A && !hw_batched)
				{
					hw_batched = true;
					hw_array_rows = hw_array_rows_of(*A);
				}
			}
		}
	}
	if (hw_batched)
		Msg("* [DETAILS] %u of %u detail shader passes instanced, the rest batched with %u rows per blade", instanced,
		    passes, hw_array_rows);
	else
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
	u32 episodes = 0; // hw_Render() calls this frame
	u32 episodes_smap = 0; // ...of those, called with RImplementation.phase == PHASE_SMAP
	u32 instances[2][3] = {}; // [0]=PHASE_NORMAL,[1]=PHASE_SMAP ; [var_id 0=still,1=wave0,2=wave1]
	u32 batches[2] = {}; // same phase split, summed across variants
};
static SDetailCensusFrame s_detail_census; // accumulating: the frame in progress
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

	// Render-prepare
	//	Update timer
	//	Can't use Device.fTimeDelta since it is smoothed! Don't know why, but smoothed value looks more choppy!
	float fDelta = Device.fTimeGlobal - m_global_time_old;
	if ((fDelta < 0) || (fDelta > 1)) fDelta = 0.03f;
	m_global_time_old = Device.fTimeGlobal;

	m_time_rot_1 += (PI_MUL_2 * fDelta / swing_current.rot1);
	m_time_rot_2 += (PI_MUL_2 * fDelta / swing_current.rot2);
	m_time_pos += fDelta * swing_current.speed;

	float tm_rot1 = m_time_rot_1;
	float tm_rot2 = m_time_rot_2;

	Fvector4 dir1, dir2;
	dir1.set(_sin(tm_rot1), 0, _cos(tm_rot1), 0).normalize().mul(swing_current.amp1);
	dir2.set(_sin(tm_rot2), 0, _cos(tm_rot2), 0).normalize().mul(swing_current.amp2);

	//	Geometry is bound per pass as the dumps draw: the batched buffer or the object's own mesh.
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
	prev_wave.set(1.f / 5.f, 1.f / 7.f, 1.f / 3.f, prev_time);
	params[0] = {consts, wave.div(PI_MUL_2), dir1, prev_wave.div(PI_MUL_2), prev_dir1, 1, 0};

	// Wave1
	wave.set(1.f / 3.f, 1.f / 7.f, 1.f / 5.f, m_time_pos);
	prev_wave.set(1.f / 3.f, 1.f / 7.f, 1.f / 5.f, prev_time);
	params[1] = {consts, wave.div(PI_MUL_2), dir2, prev_wave.div(PI_MUL_2), prev_dir2, 2, 0};

	// Still
	consts.set(scale, scale, scale, 1.f);
	params[2] = {consts, wave.div(PI_MUL_2), dir2, prev_wave.div(PI_MUL_2), prev_dir2, 0, 1};

	//	r__vk_detail_async is for the scene pass alone. A shadow pass culls most of the blades it is handed, so it needs
	//	their number before it draws.
	//	The join comes first because a shadow pass reads what the workers of the scene pass still write.
	const bool smap_phase = RImplementation.phase == CRender::PHASE_SMAP;
	r5_detail_async_join();
	if (!smap_phase && r__vk_detail_async)
		render_detail_dumps_async(*this, params);
	else
		for (const DetailDumpParams& p : params)
			hw_Render_dump(p.consts, p.wave, p.wind, p.prev_wave, p.prev_wind, p.var_id, p.lod_id, L);

	//	An SVP frame stores nothing: the next main frame's previous swing is the last main frame's.
	if (prev_frame != Device.dwFrame && !Device.m_SecondViewport.IsSVPFrame())
	{
		prev_frame = Device.dwFrame;

		// Prev Frame swing time
		prev_time = m_time_pos;

		// Prev frame dir
		prev_dir1.set(dir1);
		prev_dir2.set(dir2);
	}

	RCache.set_CullMode(CULL_CCW);
}

// Returns the vertex shader rows of a bender array and how many the shader declares
static Fvector4* bender_rows(CBackend& cmd_list, shared_str& array, int& rows)
{
	R_constant* C = cmd_list.get_c(array);
	rows = C ? int(C->vs.size / sizeof(Fvector4)) : 0;
	if (!rows)
		return nullptr;

	void* data;
	cmd_list.get_ConstantDirect(C, rows * sizeof(Fvector4), &data, 0, 0);
	return static_cast<Fvector4*>(data);
}

void CRender::GrassBenders::capture()
{
	const auto& grass = g_pGamePersistent->grass_shader_data;
	count = ps_ssfx_grass_interactive.y > 0 ? _min(16, int(ps_ssfx_grass_interactive.y) + 1) : 0;
	setup = ps_ssfx_int_grass_params_1;
	if (!count)
		return;

	pos[0].set(0.f, 0.f, 0.f, 0.f);
	if (ps_ssfx_grass_interactive.x > 0)
		pos[0].set(Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, -1.f);
	dir[0].set(0.f, -99.f, 0.f, 1.f);
	for (int i = 1; i < count; ++i)
	{
		pos[i].set(grass.pos[i].x, grass.pos[i].y, grass.pos[i].z, grass.radius_curr[i]);
		dir[i].set(grass.dir[i].x, grass.dir[i].y, grass.dir[i].z, grass.str[i]);
	}
	for (int i = 0; i < count; ++i)
	{
		prev_pos[i] = grass.prev_pos[i];
		prev_dir[i] = grass.prev_dir[i];
	}
}

void set_benders(CBackend& cmd_list, shared_str& pos, shared_str& prev_pos)
{
	const auto& benders = RImplementation.benders;
	const int count = benders.count;
	int rows;

	if (Fvector4* c_grass = bender_rows(cmd_list, pos, rows))
	{
		for (int Bend = 0; Bend < _min(count, rows); Bend++)
			c_grass[Bend].set(benders.pos[Bend]);

		for (int Bend = 0; Bend < _min(count, rows - 16); Bend++)
			c_grass[Bend + 16].set(benders.dir[Bend]);
	}

	if (Fvector4* c_prev_grass = bender_rows(cmd_list, prev_pos, rows))
	{
		for (int Bend = 0; Bend < _min(count, rows); Bend++)
			c_prev_grass[Bend].set(benders.prev_pos[Bend]);

		for (int Bend = 0; Bend < _min(count, rows - 16); Bend++)
			c_prev_grass[Bend + 16].set(benders.prev_dir[Bend]);
	}
}

void clear_unused_benders(CBackend& cmd_list, shared_str& array)
{
	static int most = 0;
	const int used = RImplementation.benders.count;
	most = _max(most, used);
	if (used == most)
		return;

	R_constant* C = cmd_list.get_c(array);
	if (!C)
		return;

	// Old shaders declare 16 rows and have no directions
	const bool has_directions = C->vs.size > 16 * sizeof(Fvector4);
	for (int Bend = used; Bend < most; Bend++)
	{
		cmd_list.set_ca(C, Bend, 0.f, 0.f, 0.f, 0.f);
		if (has_directions)
			cmd_list.set_ca(C, Bend + 16, 0.f, 0.f, 0.f, 0.f);
	}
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
//	Constant ring bytes taken for instanced blades. Reserved, not drawn: a deferred gather takes its upper bound. Render
//	thread only.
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
using SlotItem = CDetailManager::SlotItem;
using SlotItemVec = CDetailManager::SlotItemVec;
using SlotItemTrig = CDetailManager::SlotItemTrig;
using VisibleSlotList = CDetailManager::VisibleSlotList;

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
	shared_str array{"array"};
	shared_str xform{"xform"};

	// Vanilla grass/trees wind
	shared_str wave_prev{"wave_prev"};
	shared_str dir2D_prev{"dir2D_prev"};

	// Grass Benders
	shared_str benders_prevpos{"benders_prevpos"};
	shared_str benders_pos{"benders_pos"};
	shared_str benders_setup{"benders_setup"};

	shared_str exdata{"exdata"};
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
//	one draw: up to 61 blades for a shader that reads `array`, an object's whole run for one
//	that reads `detail_buffer`.
//
//	No per-batch CTimer pair anywhere in the dump: CTimer::GetElapsed_sec brackets its
//	arithmetic with FPU::m64r()/m24r() (two pipeline-serialising control-word writes) on top
//	of two QueryPerformanceCounter calls, and a grass-heavy view issues thousands of batches a
//	frame, so a per-batch pair costs about a millisecond of the frame it measures.
//	Wall-clock throttled, no switch.
//
//	DT_RENDER submit-vs-fill split. Submit ticks bracket ONLY the two draw calls in
//	draw_detail_instanced and draw_detail_batched, with two raw CPU::QPC() reads per batch (never CTimer::GetElapsed_sec, see
//	above). Fill is derived (total dump time minus submit), so the hot per-instance loop
//	carries no added instrumentation. Gather is read from the shared DetailManager.cpp timers
//	(RenderDUMP_DT_VIS/DT_Cache; identical cost model on both backends), not re-measured here.
//	Accumulated across calls and reset by report_detail_dump.
//	Under r__vk_detail_async, fill and DT_Render leave out the blades the scene pass hands to the workers and the wait for
//	them in r5_detail_async_join. Blades written before their draw still count: a block that lands in a spill buffer, the
//	objects whose shader reads `array`, and every shadow pass.
struct DetailDumpProbe
{
	float t_dump = 0.f; // milliseconds in the dumps, preparation included
	u32 dump_batches = 0;
	u32 last_report_ms = 0;
	u64 submit_ticks = 0;
	u32 items = 0;
	u32 batches = 0;
};

//	What decides whether a blade is drawn and at which size; fixed for one dump.
struct DetailBladeCull
{
	bool smap_phase;
	bool fade_by_light;
	float light_range_sq;
	float fade_distance;
	Fvector light_position;
};

//	Whether this dump draws the blade, and the factor its size is multiplied by. A shadow pass
//	shrinks a blade with distance and drops it when the factor reaches zero, as the dx10 twin
//	does; the scene pass draws it at its own size (factor exactly 1).
//	A shadow pass rejects by the light's range only when a light supplied a position, as the
//	dx10 twin does only with a light pointer. Every light pass sets fade_distance to -1 and the
//	sun cascade sets it non-negative, so fade_by_light tells them apart; the sun pass leaves
//	light_position unset and must not read it. Otherwise the pass fades by fade_distance: -1
//	means by distance to light_position, anything else past fade_distance. The dx10 file's
//	per-blade sector tests are the same for every blade here and sit in prepare_detail_dump's
//	skip_batches. Only the scene pass steps the blade's alpha toward its target, by the frame time and never past it:
//	shadow passes run several times a frame and must not speed the fade up. CDetailManager::FinalizeVisibleDetails does
//	this for the DirectX 9 and 10 renderers. Outside a shadow pass no distance fade applies.
ICF bool detail_blade_visible(const DetailBladeCull& cull, SlotItem& Instance, float& fade_scale)
{
	fade_scale = 1.f;
	if (cull.smap_phase)
	{
		if (cull.fade_by_light && Instance.pos.distance_to_sqr(cull.light_position) >= cull.light_range_sq)
			return false;

		if (cull.fade_by_light)
			fade_scale -= Instance.pos.distance_to_xz_sqr(cull.light_position) * 0.005f;
		else if (Instance.distance > cull.fade_distance)
			fade_scale -= (Instance.distance - cull.fade_distance) * 0.005f;
		if (fade_scale <= 0.f)
			return false;
	}
	//	A blade already at its target would get the same value written back; leave its cache line clean.
	else if (Instance.alpha != Instance.alpha_target)
	{
		const float step = Device.fTimeDelta;
		if (_abs(Instance.alpha - Instance.alpha_target) <= step)
			Instance.alpha = Instance.alpha_target;
		else
			Instance.alpha += Instance.alpha < Instance.alpha_target ? step : -step;
	}
	return Instance.alpha > 0;
}

//	Texture demand of the blades. See prepare_detail_dump for when the stamp is taken.
float detail_vec_ssa(const CDetail& Object, float distance, float max_scale)
{
	if (distance <= 0.f)
		return 0.f;
	const float r = Object.bv_sphere.R * max_scale;
	return (r * r) / distance;
}

void stamp_detail_demand(const ShaderElement& E, float max_ssa)
{
	if (max_ssa <= 0.f)
		return;
	for (u32 iPass = 0; iPass < E.passes.size(); ++iPass)
		r5_vk_demand_touch_pass(E.passes[iPass]._get(), max_ssa, 0, EVkDemandPath::Details);
}

//	The same prefetch the staging and batched loops use: the items are pool pointers the hardware prefetcher cannot follow.
void walk_detail_demand(const CDetail& Object, const ShaderElement& E, const VisibleSlotList& vis)
{
	float max_ssa = 0.f;
	for (const SlotItemVec* items : vis)
	{
		const size_t count = items->size();
		//	A non-positive distance zeroes every blade of the vector, so its scales are not worth reading.
		if (!count || (*items)[0]->distance <= 0.f)
			continue;
		float max_scale = 0.f;
		for (size_t i = 0; i < count; ++i)
		{
			if (count - i > 4)
				_mm_prefetch((const char*)(*items)[i + 4], _MM_HINT_T0);
			max_scale = _max(max_scale, _abs((*items)[i]->scale));
		}
		max_ssa = _max(max_ssa, detail_vec_ssa(Object, (*items)[0]->distance, max_scale));
	}
	stamp_detail_demand(E, max_ssa);
}

//	The dump draws no batch, but the blades it was handed were still in view.
void stamp_skipped_detail_demand(const CDetailManager::DetailVec& objects, const CDetailManager::vis_list& list, u32 lod_id)
{
	for (u32 O = 0; O < objects.size(); ++O)
	{
		const CDetail* Object = objects[O];
		const ShaderElement* E = Object && Object->shader ? Object->shader->E[lod_id]._get() : nullptr;
		if (E && !list[O].empty())
			walk_detail_demand(*Object, *E, list[O]);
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
	u32 slot_begin, slot_end; // indices into sorted_slots, inside the object's own run of it
	u32 out_offset; // first element of this chunk's slice of the output
	u32 out_cap; // size of the slice, the upper bound on what the chunk writes
	u32 written; // result: blades written, from out_offset
	float max_ssa; // result: demand size proxy of the chunk's blades (stamp_demand only)
};
constexpr u32 k_gather_chunk_blades = 2048;
constexpr u32 k_gather_parallel_min_blades = 4096;
constexpr u32 k_gather_max_workers = 6;

//	What a gather is planned into, kept between dumps for its capacity.
struct DetailGatherScratch
{
	xr_vector<InstanceRun> runs; // per object
	xr_vector<GatherChunk> chunks;
	//	Every instanced object's visible slots, one run per object, in the order its blades are gathered: nearest first in the
	//	scene pass, the listing order in a shadow pass. Filled before any worker starts and only read by them.
	xr_vector<GatherSlot> sorted_slots;
	//	Per object: draws from detail_buffer, so draw_detail_batched leaves its demand to the gather.
	xr_vector<u8> object_instanced;
};

//	Where a dump's blades are staged before they are copied to the ring. One for every dump: each is done with it before
//	the next starts. Grown on demand and never value-initialised: every element a draw reads is written by a chunk first.
struct DetailStaging
{
	std::unique_ptr<DetailInstance[]> blades;
	size_t capacity = 0;
};

//	Cuts the slots [slot_begin, slot_end) of one object into chunks. Adds the most blades they can write to total_max_blades.
void cut_detail_chunks(DetailGatherScratch& scratch, u32 object, u32 slot_begin, u32 slot_end, u32& total_max_blades)
{
	u32 cap = 0;
	for (u32 slot_index = slot_begin; slot_index < slot_end;)
	{
		cap += scratch.sorted_slots[slot_index].item_count;
		++slot_index;
		if (cap >= k_gather_chunk_blades || slot_index == slot_end)
		{
			scratch.chunks.push_back(GatherChunk{object, slot_begin, slot_index, total_max_blades, cap, 0, 0.f});
			total_max_blades += cap;
			slot_begin = slot_index;
			cap = 0;
		}
	}
}

//	Lists every instanced object's visible slots and cuts them into chunks. Returns the most blades the chunks can write.
u32 plan_detail_gather(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                       bool smap_phase, shared_str& detail_buffer, DetailGatherScratch& scratch)
{
	xr_vector<GatherSlot>& sorted_slots = scratch.sorted_slots;

	scratch.runs.assign(objects.size(), InstanceRun{0, 0});
	scratch.object_instanced.assign(objects.size(), u8(0));
	scratch.chunks.clear();
	sorted_slots.clear();

	u32 total_max_blades = 0;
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
		scratch.object_instanced[O] = 1;

		const u32 slot_begin = u32(sorted_slots.size());
		//	Only the scene pass orders by distance: a shadow pass has no early-z to feed, and its blades are the same set.
		if (!smap_phase && size_t(vis.end() - vis.begin()) >= kSlotSortMinSlots)
			r5_bucket_sort_slots_front_to_back(vis, sorted_slots);
		else
			r5_append_slots_in_listing_order(vis, sorted_slots);
		cut_detail_chunks(scratch, O, slot_begin, u32(sorted_slots.size()), total_max_blades);
	}
	return total_max_blades;
}

//	What a chunk is gathered from and into; read-only while workers run.
struct DetailGatherJob
{
	const CDetailManager::DetailVec* objects = nullptr;
	const GatherSlot* sorted_slots = nullptr;
	DetailInstance* out = nullptr;
	DetailBladeCull cull{};
	bool stamp_demand = false;
};

//	Hands every blade of the chunk that is drawn to the element `next` returns, and sets the chunk's results.
template <class Next>
ICF void gather_detail_blades(const DetailGatherJob& job, GatherChunk& c, Next&& next)
{
	const CDetail& Object = *(*job.objects)[c.object];
	//	A copy: the loop stores floats, so the compiler would have to read the job's again for every blade.
	const DetailBladeCull cull = job.cull;
	u32 written = 0;
	float max_ssa = 0.f;
	for (u32 s = c.slot_begin; s < c.slot_end; ++s)
	{
		const SlotItemVec* items = job.sorted_slots[s].items;
		//	out_cap is the sum of these same counts over the chunk's slots, so `written` cannot pass it. The vector still has
		//	the length it was listed with: PrepareVisibility empties every list before it refreshes a slot, and no slot
		//	changes between that and the draw. The _min only keeps a wrong count from reading past the vector.
		const size_t count = _min(job.sorted_slots[s].item_count, items->size());
		float max_scale = 0.f;
		for (size_t i = 0; i < count; ++i)
		{
			//	The items are pointers into a pool, so the next ones are fetched by hand (see draw_detail_batched).
			if (count - i > 4)
				_mm_prefetch((const char*)(*items)[i + 4], _MM_HINT_T0);

			SlotItem& Instance = *(*items)[i];
			//	Before the cull: demand counts blades the dump then drops, and Instance is already in cache here.
			if (job.stamp_demand)
				max_scale = _max(max_scale, _abs(Instance.scale));
			float fade_scale;
			if (!detail_blade_visible(cull, Instance, fade_scale))
				continue;

			DetailInstance& d = next();
			++written;
			d.hpb = Instance.hpb;
			d.scale = Instance.scale_calculated * fade_scale;
			d.pos = Instance.pos;
			d.hemi = Instance.c_hemi;
			d.exdata.set(Instance.normal.x, Instance.normal.y, Instance.normal.z, Instance.alpha);
		}
		if (job.stamp_demand && count)
			max_ssa = _max(max_ssa, detail_vec_ssa(Object, (*items)[0]->distance, max_scale));
	}
	VERIFY(written <= c.out_cap);
	c.written = written;
	c.max_ssa = max_ssa;
}

//	Gathers a chunk into ordinary memory.
void gather_detail_chunk(const DetailGatherJob& job, GatherChunk& c)
{
	DetailInstance* out = job.out + c.out_offset;
	gather_detail_blades(job, c, [&]() -> DetailInstance& { return *out++; });
}

//	Gathers a chunk straight into the ring, where the draws count out_cap blades for it. The memory is write-combined and
//	the walk misses the cache all the time, so the blades go through a small buffer to reach it as whole cache lines. The
//	blades the walk dropped become zeroes: a blade of scale 0 has no area.
void fill_detail_chunk(const DetailGatherJob& job, GatherChunk& c)
{
	constexpr u32 k_batch = 64;
	DetailInstance batch[k_batch];
	DetailInstance* out = job.out + c.out_offset;
	u32 used = 0;
	auto flush = [&]
	{
		memcpy(out, batch, used * sizeof(DetailInstance));
		out += used;
		used = 0;
	};
	gather_detail_blades(job, c, [&]() -> DetailInstance&
	{
		if (k_batch == used)
			flush();
		return batch[used++];
	});
	flush();
	memset(out, 0, size_t(c.out_cap - c.written) * sizeof(DetailInstance));
}

//	Gathers every chunk, on the pool's threads when there is enough to split. Returns after all of them are done.
void run_detail_gather(const DetailGatherJob& job, xr_vector<GatherChunk>& chunks, u32 total_max_blades,
                       void (*walk)(const DetailGatherJob&, GatherChunk&))
{
	//	Below the threshold the fork and join cost more than the walk, and a single chunk has nothing to split.
	const u32 chunk_count = u32(chunks.size());
	if (total_max_blades >= k_gather_parallel_min_blades && chunk_count >= 2 && CPU::ID.n_threads > 1)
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

		const u32 threads = _min(k_gather_max_workers, u32(CPU::ID.n_threads));
		const u32 helpers = _min(threads, chunk_count) - 1;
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
		for (u32 w = 0; w < helpers; ++w)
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

//	Totals the chunk results and stamps each instanced object's demand. Returns the blades written. The chunks of one
//	object are adjacent, in the order the slots were sorted.
u32 finish_detail_gather(const CDetailManager::DetailVec& objects, const xr_vector<GatherChunk>& chunks, u32 lod_id,
                         bool stamp_demand)
{
	u32 total_written = 0;
	for (size_t i = 0; i < chunks.size();)
	{
		const u32 O = chunks[i].object;
		float max_ssa = 0.f;
		for (; i < chunks.size() && chunks[i].object == O; ++i)
		{
			total_written += chunks[i].written;
			max_ssa = _max(max_ssa, chunks[i].max_ssa);
		}
		if (stamp_demand)
			stamp_detail_demand(*objects[O]->shader->E[lod_id]._get(), max_ssa);
	}
	return total_written;
}

//	Copies the staged blades into one block of the constant ring and records each object's run. Without a block no
//	object has a run.
void upload_detail_instances(DetailGatherScratch& scratch, const DetailInstance* staged, u32 total_written,
                             DetailInstanceBlock& block)
{
	xr_vector<InstanceRun>& runs = scratch.runs;

	if (total_written)
	{
		PROF_EVENT("R5::DetailUpload", PROF_CAT(Rendering));
		void* rows = ConstantRingVK.Alloc(VkDeviceSize(total_written) * sizeof(DetailInstance), block.offset, block.buffer);
		if (rows)
		{
#if XR_PROFILER_ENABLED
			s_diag_ring_bytes += u64(total_written) * sizeof(DetailInstance);
#endif
			//	Sequential writes into write-combined memory, each object's blades contiguous in sorted slot order.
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
					memcpy((DetailInstance*)rows + next, staged + c.out_offset, size_t(c.written) * sizeof(DetailInstance));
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
	//	means a failed one is reported once, and the dump's instanced objects are skipped; objects
	//	that read `array` do not need the block.
	//
	//	The visible blades are staged in ordinary memory first, so the ring is asked for exactly
	//	the number that draw: a shadow pass culls most of the camera's blades, and a count taken
	//	before culling would reserve all of them. Staging also keeps detail_blade_visible to one call per
	//	blade, which matters because outside the shadow pass it steps the blade's fade alpha.
	//
	//	The gather is the dump's largest CPU cost (a pointer chase over every visible blade), so it
	//	is split into chunks that worker threads drain. A chunk is a run of whole SlotItemVecs of
	//	ONE object, about k_gather_chunk_blades blades, so one very common species still splits
	//	across workers. Each chunk owns a disjoint slice of `staged` sized by its blades' upper
	//	bound (the sum of its slots' recorded item counts) and writes only that slice plus its own result
	//	fields. Blades are disjoint between chunks: a SlotItem is reachable from exactly one
	//	SlotPart::r_items vector and a slot is listed once per frame, in one of the dump's three
	//	variants, so the alpha step in detail_blade_visible also touches memory only one
	//	chunk owns. Workers make no Vulkan, RCache, statistics or demand calls; those stay on this
	//	thread, after the join.
void gather_detail_instances(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                             const DetailBladeCull& cull, bool stamp_demand, DetailDumpNames& names,
                             DetailGatherScratch& scratch, DetailInstanceBlock& block)
{
	const u32 total_max_blades =
		plan_detail_gather(objects, list, lod_id, cull.smap_phase, names.detail_buffer, scratch);

	static DetailStaging staging;
	if (total_max_blades > staging.capacity)
	{
		staging.capacity = size_t(total_max_blades) + size_t(total_max_blades) / 4;
		staging.blades.reset(new DetailInstance[staging.capacity]);
	}

	const DetailGatherJob job{&objects, scratch.sorted_slots.data(), staging.blades.get(), cull, stamp_demand};
	run_detail_gather(job, scratch.chunks, total_max_blades, gather_detail_chunk);

	//	Back on this thread.
	const u32 total_written = finish_detail_gather(objects, scratch.chunks, lod_id, stamp_demand);
	upload_detail_instances(scratch, staging.blades.get(), total_written, block);
}

//	r__vk_detail_async: the draws are recorded first and the workers write the blades behind them, until
//	r5_detail_async_join at the end of CRender::Render, ahead of the only submit that carries the grass draws.
//	A draw needs its first instance and count, so each object's run is reserved at its upper bound and fill_detail_chunk blanks what
//	the walk drops: in the scene pass only blades that have not started to fade in, which a paused frame can still hold.
//	Nothing else touches what the workers use meanwhile. The slots change once a frame, in the task StartUnpack begins and
//	in PrepareVisibility, which MT_CALC or CDetailManager::Render runs, whichever comes first. Render calls it before the
//	workers start, and after it neither changes a slot again in that frame. Unload and reset change them on the main
//	thread between frames, and a shadow pass joins first (hw_Render). Only a block in the ring's primary buffer is written
//	late, because that buffer is flushed at the end of the frame; a spill buffer can be flushed by any later allocation.
struct DetailAsyncFill
{
	struct Dump
	{
		DetailGatherJob job;
		DetailGatherScratch* scratch = nullptr;
		u32 lod_id = 0;
		u32 first = 0; // the dump's first index in the shared chunk count
	};
	Dump dumps[3];
	u32 dump_count = 0;
	u32 chunk_count = 0;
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
			fill_detail_chunk(dumps[d].job, dumps[d].scratch->chunks[i - dumps[d].first]);
		}
	}

	void add(const DetailGatherJob& job, DetailGatherScratch& scratch, u32 lod_id)
	{
		Dump& d = dumps[dump_count++];
		d.job = job;
		d.scratch = &scratch;
		d.lod_id = lod_id;
		d.first = chunk_count;
		chunk_count += u32(scratch.chunks.size());
	}

	//	After the last add: the workers read the dumps from here on.
	void start()
	{
		next_chunk.store(0, std::memory_order_relaxed);
		const u32 workers = _min(k_gather_max_workers, _min(u32(CPU::ID.n_threads), chunk_count));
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
		//	Demand is this thread's alone, so it is stamped once the sizes are in.
		for (u32 d = 0; d < dump_count; ++d)
			if (dumps[d].job.stamp_demand)
				finish_detail_gather(*dumps[d].job.objects, dumps[d].scratch->chunks, dumps[d].lod_id, true);
		dump_count = 0;
		chunk_count = 0;
	}
};

DetailAsyncFill& detail_async_fill()
{
	static DetailAsyncFill fill;
	return fill;
}

//	Reserves the block and every run of it for a gather that is written later. The caller starts the workers.
void defer_detail_instances(const CDetailManager::DetailVec& objects, CDetailManager::vis_list& list, u32 lod_id,
                            const DetailBladeCull& cull, bool stamp_demand, DetailDumpNames& names,
                            DetailGatherScratch& scratch, DetailInstanceBlock& block)
{
	const u32 total_max_blades =
		plan_detail_gather(objects, list, lod_id, cull.smap_phase, names.detail_buffer, scratch);
	if (!total_max_blades)
		return;
	void* rows = ConstantRingVK.Alloc(VkDeviceSize(total_max_blades) * sizeof(DetailInstance), block.offset, block.buffer);
	if (!rows)
	{
		if (stamp_demand)
			stamp_skipped_detail_demand(objects, list, lod_id);
		return;
	}
#if XR_PROFILER_ENABLED
	s_diag_ring_bytes += u64(total_max_blades) * sizeof(DetailInstance);
#endif
	block.count = total_max_blades;
	for (const GatherChunk& c : scratch.chunks)
	{
		InstanceRun& run = scratch.runs[c.object];
		if (!run.count)
			run.first = c.out_offset;
		run.count += c.out_cap;
	}

	const DetailGatherJob job{&objects, scratch.sorted_slots.data(), (DetailInstance*)rows, cull, stamp_demand};
	if (block.buffer == ConstantRingVK.buffer)
	{
		detail_async_fill().add(job, scratch, lod_id);
		return;
	}
	run_detail_gather(job, scratch.chunks, total_max_blades, fill_detail_chunk);
	finish_detail_gather(objects, scratch.chunks, lod_id, stamp_demand);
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
	const DetailBladeCull& cull;
	DetailDumpNames& names;
	DetailDumpProbe& probe;
	const DetailInstanceBlock& block;
	const u32 var_id;
	const u32 lod_id;
	const u32 dump_call;
	const bool skip_batches;
	const bool stamp_demand;
	bool batched_geom_bound = false;
};

//	The demand of an object that reads `array`, taken while its batches are filled.
struct DetailBatchDemand
{
	bool pending;
	float max_ssa = 0.f;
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
		const u32 cp = dump.cull.smap_phase ? 1u : 0u;
		s_detail_census.instances[cp][dump.var_id] += blades;
		++s_detail_census.batches[cp];
		++dump.probe.dump_batches;
		dump.probe.items += blades;
		++dump.probe.batches;
	}
	RCache.stat.geometry(dump.cull.smap_phase).s_details.add(blades * verts_per_blade);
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
		report_constant(names.array);
		report_constant(names.xform);
		report_constant(names.wave_prev);
		report_constant(names.dir2D_prev);
		report_constant(names.benders_prevpos);
		report_constant(names.benders_pos);
		report_constant(names.benders_setup);
		report_constant(names.exdata);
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
		{
			RCache.set_c(names.benders_setup, benders.setup);
			set_benders(RCache, names.benders_pos, names.benders_prevpos);
		}
		clear_unused_benders(RCache, names.benders_pos);
		clear_unused_benders(RCache, names.benders_prevpos);
	}
}

//	The draw of a pass that declares `detail_buffer`: the object's own mesh, instanced over its run of the block.
void draw_detail_instanced(DetailDumpDraw& dump, CDetail& Object, const R_constant& C_buffer, const InstanceRun run)
{
	if (!run.count)
		return;
	vk_bind_structured_srv(RCache, C_buffer.samp.index, dump.block.buffer, dump.block.offset,
	                       VkDeviceSize(dump.block.count) * sizeof(DetailInstance));
	RCache.set_Geometry(Object.hw_Geom);
	dump.batched_geom_bound = false;
	submit_detail_draw(dump, run.count, Object.number_vertices, [&]
	{
		RCache.RenderInstancedIndexed(D3DPT_TRIANGLELIST, 0, 0, Object.number_vertices, 0,
		                              Object.number_indices / 3, run.count, run.first);
	});
}

//	The draw of a pass that reads `array`: the blades go out in batches of up to hw_BatchSize, or fewer when the shader
//	declares shorter arrays, from the batched vertex buffer, from vOffset and iOffset, this object's part of it.
void draw_detail_batched(CDetailManager& dm, DetailDumpDraw& dump, const ShaderElement& E, CDetail& Object,
                         const VisibleSlotList& vis, u32 vOffset, u32 iOffset, DetailBatchDemand& demand)
{
					//	`exdata` is an SSFX addition; the stock r3 detail shader does not declare it, and
					//	then this resolves to null for every batch of every object for the whole level.
					//	Whether it exists is a property of the bound element, not of the batch, so it is
					//	settled once here and the per-batch remap below is skipped when it does not exist
					//	(the vanilla shader set).
					//	The two constants every batch re-arms are resolved ONCE for the table this pass
					//	bound (set_Element in bind_detail_pass), since a by-name lookup per batch returns the same
					//	answer. Only the R_constant* is cached: the data pointers (pVData/pExtraData) are
					//	ring memory that changes at every batch flush and are re-fetched through these.
	R_constant* const C_exdata = RCache.get_c(dump.names.exdata);
	R_constant* const C_array = RCache.get_c(dump.names.array);

	//	The vertex buffer's blade index was built for one `array` layout (hw_Load_Geom, from details\set). A pass
	//	whose shader declares the other one would read its neighbours' rows as its own transform, so it is skipped
	//	and named once.
	if (C_array && CDetailManager::hw_array_rows_of(*C_array) != dm.hw_array_rows)
	{
		static bool reported = false;
		if (!reported)
		{
			reported = true;
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			            "[DETAILS] a detail shader declares `array` as %u bytes, a %u-row layout, but the batched "
			            "buffer is built for %u rows per blade - its grass is not drawn. The detail shaders in the "
			            "game data are from different versions.",
			            u32(C_array->vs.size), CDetailManager::hw_array_rows_of(*C_array), dm.hw_array_rows);
		}
		return;
	}

	//	A shader pack can declare arrays shorter than a full batch, and a request past the declared size is refused.
	const u32 blade_bytes = dm.hw_array_rows * sizeof(Fvector4);
	u32 capacity = dm.hw_BatchSize;
	if (C_array)
		capacity = _min(capacity, C_array->vs.size / blade_bytes);
	if (C_exdata && C_exdata->vs.size)
		capacity = _min(capacity, C_exdata->vs.size / u32(sizeof(Fvector4)));
	if (!capacity)
		return;
	const u32 array_bytes = capacity * blade_bytes;
	const u32 exdata_bytes = capacity * sizeof(Fvector4);

	Fvector4* c_ExData = 0;
	{
		void* pExtraData;
		RCache.get_ConstantDirect(C_exdata, exdata_bytes, &pExtraData, 0, 0);
		c_ExData = (Fvector4*)pExtraData;
	}
	const bool have_exdata = (0 != c_ExData);

					//	The per-instance transform array. A null here means the whole batch would draw at
					//	the origin with a zero matrix, so there is nothing to salvage: skip the pass
					//	instead of filling a null pointer. The report in bind_detail_pass already named it.
	void* c_storage = 0;
	RCache.get_ConstantDirect(C_array, array_bytes, &c_storage, 0, 0);
	if (!c_storage)
		return;

	if (!dump.batched_geom_bound)
	{
		RCache.set_Geometry(dm.hw_Geom);
		dump.batched_geom_bound = true;
	}
	auto flush = [&](u32 blades)
	{
		submit_detail_draw(dump, blades, Object.number_vertices, [&]
		{
			RCache.Render(D3DPT_TRIANGLELIST, vOffset, 0, blades * Object.number_vertices, iOffset,
			              (blades * Object.number_indices) / 3);
		});
	};

	u32 dwBatch = 0;
	const bool track_demand = demand.pending;
	//	A copy: the loop stores floats, so the compiler would have to read the caller's again for every blade.
	const DetailBladeCull cull = dump.cull;

	auto _vI = vis.begin();
	auto _vE = vis.end();
	for (; _vI != _vE; _vI++)
	{
		const SlotItemVec* items = *_vI;
		auto _iI = items->begin();
		auto _iE = items->end();
		float vec_max_scale = 0.f;
		for (; _iI != _iE; _iI++)
		{
									//	The list holds POINTERS into the SlotItem pool, so the hardware prefetcher sees
									//	a linear walk of the pointer array and nothing about the objects it names. Each
									//	iteration reads the blade's transform and hemi and writes alpha, two to three
									//	cache lines at an address the CPU cannot guess.
									//
									//	Prefetch four ahead: at 104 bytes an item that is about 6.5 lines of lookahead,
									//	enough to cover a DRAM hit at this loop's issue rate without evicting what the
									//	current iteration needs. The bound is checked because _mm_prefetch on a wild
									//	address is defined (it never faults) but the pointer load that feeds it is not.
									//	Written as a distance rather than `_iI + 4 < _iE` so a debug-iterator build
									//	does not trip forming the past-the-end iterator.
			if ((_iE - _iI) > 4)
				_mm_prefetch((const char*)_iI[4], _MM_HINT_T0);

			SlotItem& Instance = **_iI;

			//	Before the cull, as in the gather: demand counts blades the dump then drops.
			if (track_demand)
				vec_max_scale = _max(vec_max_scale, _abs(Instance.scale));

			float fade_scale;
			if (!detail_blade_visible(cull, Instance, fade_scale))
				continue;

			if (dm.hw_array_rows == 4)
			{
				//	Three matrix rows and a colour. The rotation is Fmatrix::setHPB's, rebuilt from the sines and
				//	cosines stored at decompression with its exact expressions, and hemi drops the sign that
				//	carries the sun term for the two-row shaders.
				Fvector4* rows = (Fvector4*)c_storage + dwBatch * 4;
				//	Every item is a SlotItemTrig here: hw_array_rows is fixed before the first slot is decompressed
				//	(slot_item_create) and both read it.
				VERIFY(Instance.has_hpb_trig);
				const float* trig = static_cast<const SlotItemTrig&>(Instance).hpb_trig;
				const float _sh = trig[0], _ch = trig[1];
				const float _sp = trig[2], _cp = trig[3];
				const float _sb = trig[4], _cb = trig[5];
				const float _cc = _ch * _cb;
				const float _cs = _ch * _sb;
				const float _sc = _sh * _cb;
				const float _ss = _sh * _sb;
				const float s = Instance.scale_calculated * fade_scale;
				rows[0].set((_cc - _sp * _ss) * s, (_sp * _sc + _cs) * s, (-_cp * _sh) * s, Instance.pos.x);
				rows[1].set((-_cp * _sb) * s, (_cp * _cb) * s, _sp * s, Instance.pos.y);
				rows[2].set((_sp * _cs + _sc) * s, (_ss - _sp * _cc) * s, (_cp * _ch) * s, Instance.pos.z);
				rows[3].set(Instance.c_sun, Instance.c_sun, Instance.c_sun, _abs(Instance.c_hemi));
			}
			else
			{
				//	The shader rebuilds the rotation from hpb and takes the sun term from the sign of hemi.
				((DetailInstanceRows*)c_storage)[dwBatch] = {Instance.hpb, Instance.scale_calculated * fade_scale,
				                                           Instance.pos, Instance.c_hemi};
			}

			if (c_ExData)
				c_ExData[dwBatch].set(Instance.normal.x, Instance.normal.y, Instance.normal.z,
				                      Instance.alpha);

			dwBatch++;
			if (dwBatch == capacity)
			{
				flush(dwBatch);

				// restart
				dwBatch = 0;

											//	Re-arm the constant block after the flush. On D3D this remapped a buffer
											//	the draw had consumed; under VK it sets the dirty flag Access() raises,
											//	without which every batch after the first would draw with the first
											//	batch's transforms. It must not be hoisted out of the loop.
				RCache.get_ConstantDirect(C_array, array_bytes, &c_storage, 0, 0);
				if (!c_storage)
					break;

											//	Only when the bound element declares it (see where c_ExData is first
											//	resolved). Null stays null, so re-asking every batch buys only a failed
											//	name lookup.
				if (have_exdata)
				{
					void* pExtraData;
					RCache.get_ConstantDirect(C_exdata, exdata_bytes, &pExtraData, 0, 0);
					c_ExData = (Fvector4*)pExtraData;
				}
			}
		}

		//	Also reached by the break above, which leaves the tail of this vector unseen; c_storage is
		//	null then and the walk is not counted as complete.
		if (track_demand && !items->empty())
			demand.max_ssa = _max(demand.max_ssa, detail_vec_ssa(Object, (*items)[0]->distance, vec_max_scale));

		if (!c_storage)
			break;
	}
					// flush if necessary
	if (dwBatch && c_storage)
		flush(dwBatch);

	if (track_demand && c_storage)
	{
		stamp_detail_demand(E, demand.max_ssa);
		demand.pending = false;
	}
}

//	Draws every pass of one object's element, and stamps the demand its draws did not.
void draw_detail_object(CDetailManager& dm, DetailDumpDraw& dump, const DetailGatherScratch& scratch, u32 O,
                        const VisibleSlotList& vis, u32 vOffset, u32 iOffset)
{
	CDetail& Object = *dm.objects[O];
	const u32 lod_id = dump.lod_id;
				//	A detail whose shader never produced this LOD element cannot draw. The visible list
				//	is still cleared below and the VB/IB offsets still advance at the bottom of the
				//	loop, so one broken detail shader costs its own grass and nothing else's.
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
	//	An object that reads `array` has no gather to ride on, so its demand is taken by draw_detail_batched while it
	//	fills the first pass's batches. If no pass completes that walk (every pass skipped, or the constant block ran
	//	out partway), walk_detail_demand below stamps it, so the size is never dropped.
	DetailBatchDemand demand{dump.stamp_demand && E && !dump.skip_batches && !scratch.object_instanced[O]};
	for (u32 iPass = 0; E && !dump.skip_batches && iPass < E->passes.size(); ++iPass)
	{
		bind_detail_pass(E, iPass, dump.names);
		write_detail_pass_constants(dump);

		//	A shader that declares `detail_buffer` takes its blades by instance from the block and draws the
		//	object's own mesh. Every other shader takes them from `array`, below.
		if (const R_constant* const C_buffer = RCache.get_c(dump.names.detail_buffer))
			draw_detail_instanced(dump, Object, *C_buffer, scratch.runs[O]);
		else
			draw_detail_batched(dm, dump, *E, Object, vis, vOffset, iOffset, demand);
	}
	if (demand.pending)
		walk_detail_demand(Object, *E, vis);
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
	//	Items carry the cached sines and cosines only under the four-row layout (slot_item_create).
	const bool trig = dm.hw_array_rows == 4;
	RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
	    "VK detail pool: %llu live items in %u decompressed slots, %.1f MB items (%.1f MB of it the cached sines and cosines)",
	    (unsigned long long)live_items, ready_slots,
	    double(live_items) * (trig ? sizeof(SlotItemTrig) : sizeof(SlotItem)) / mb,
	    trig ? double(live_items) * sizeof(SlotItemTrig::hpb_trig) / mb : 0.0);
}

//	The throttled log of the dump's cost and of the item pool. Restarts the probe's totals.
void report_detail_dump(const CDetailManager& dm, DetailDumpProbe& probe)
{
	RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
	    "VK details: %u batches in %.2f ms, %.1f us per batch | validation %s",
	    probe.dump_batches, probe.t_dump,
	    probe.dump_batches ? probe.t_dump * 1000.f / float(probe.dump_batches) : 0.f,
	    RenderDebug::ValidationEnabled() ? "ON - figures are void" : "off");

			//	The gather/submit/fill split. 'gather' is the shared UpdateVisibleM+cache_Update walk
			//	(DetailManager.cpp, identical on both backends; printed for context, not a VK cost).
			//	'submit' is measured directly (see DetailDumpProbe). 'fill' is
			//	derived: total dump time minus submit, i.e. element/pass bind, per-instance
			//	transform+colour build and constant remaps. Read only from a run without -dxgi-dbg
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
	probe.dump_batches = 0;
	probe.submit_ticks = 0;
	probe.items = 0;
	probe.batches = 0;
}

//	One dump between its gather and its last draw.
struct DetailDump
{
	DetailDumpParams params;
	DetailBladeCull cull{};
	DetailInstanceBlock block;
	DetailGatherScratch* scratch = nullptr;
	bool skip_batches = false;
	bool stamp_demand = false;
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
		//	Both reject tests are per-dump constants, so when either holds EVERY instance of every
		//	object would `continue`: skip the pass loop (binds, constant maps, blade loop) outright.
		//	The clear in clear_detail_dump still runs: skipping it would leave m_visibles
		//	pointing into the pool next frame.
	dump.skip_batches = sector_reject || (smap_phase && !smap_light_visible);
	//	Hoisted out of the blade loop: fade_distance is not written by anything
	//	reachable from this dump, so the test is the same for every instance.
	const bool fade_by_light = dm.fade_distance <= -1;

	dump.cull = DetailBladeCull{smap_phase, fade_by_light, _sqr(dm.light_range), dm.fade_distance, dm.light_position};

		//	Detail textures reach the screen only through this function, so their demand is stamped
		//	here: before clear_detail_dump drops the visible list when grass shadows are off, which the
		//	scene pass would otherwise find empty. The three dumps of a frame (wave0, wave1, still)
		//	each see their own (var_id, lod_id) element and list, so every blade is stamped once. The
		//	shadow passes draw the same blades and add no demand. SlotItem::distance is already
		//	squared, so the size proxy has the `radius^2 / distSQ` shape of every other demand site.
		//	The size is taken from every listed blade, drawn or not, so it rides on a walk the dump
		//	makes anyway (the gather for an instanced object, the first completed pass of the batched
		//	loop otherwise). walk_detail_demand is the standalone walk for paths with no such loop.
		//
		//	The size proxy is evaluated once per SlotItemVec, not per blade. Every blade in one
		//	SlotItemVec belongs to one slot of one object, and UpdateVisibleM is the only writer of
		//	SlotItem::distance (the slot's squared eye distance), in the loop that fills that slot's
		//	r_items, so the distance is identical across the vector. Only the scale differs, and
		//	(R * s)^2 / d is monotonic in |s|, so the vector's maximum is the value at its largest
		//	|scale|: bit-identical to the maximum of the per-blade values, minus one division per
		//	blade.
	dump.stamp_demand =
		RImplementation.phase == CRender::PHASE_NORMAL && RImplementation.has_details() && psDeviceFlags.is(rsDetails);

	static DetailGatherScratch s_scratch[3];
	dump.scratch = &s_scratch[var_id];
	if (dump.skip_batches)
	{
		if (dump.stamp_demand)
			stamp_skipped_detail_demand(dm.objects, list, lod_id);
	}
	else
		(async ? defer_detail_instances : gather_detail_instances)(dm.objects, list, lod_id, dump.cull, dump.stamp_demand,
		                                                           detail_dump_names(), *dump.scratch, dump.block);
}

//	Draws a prepared dump.
void draw_detail_dump(CDetailManager& dm, const DetailDump& dump)
{
	const DetailDumpParams& p = dump.params;
		//	Per-call identity for the invariant stamp. Keyed on the call, not on (table, var_id,
		//	frame): hw_Render runs several times a frame, and prev_wave/prev_wind change between those
		//	calls (prev_time advances at the end of each frame's first call), so a frame-keyed stamp
		//	would keep the first call's prev values for the rest of the frame.
	const u32 dump_call = ++s_dump_call;
	DetailDumpDraw draw{{p.consts, p.wave, p.wind, p.prev_wave, p.prev_wind}, dump.cull, detail_dump_names(),
	                    detail_dump_probe(), dump.block, p.var_id, p.lod_id, dump_call, dump.skip_batches, dump.stamp_demand};

	CDetailManager::vis_list& list = dm.m_visibles[p.var_id];
	u32 vOffset = 0;
	u32 iOffset = 0;
	for (u32 O = 0; O < dm.objects.size(); O++)
	{
		const CDetail& Object = *dm.objects[O];
		if (!list[O].empty())
			draw_detail_object(dm, draw, *dump.scratch, O, list[O], vOffset, iOffset);
		vOffset += dm.hw_BatchSize * Object.number_vertices;
		iOffset += dm.hw_BatchSize * Object.number_indices;
	}

	if (dump.block.count)
		vk_unbind_structured_srv(RCache);
}

//	Empties the dump's visible lists after its last draw. The gather keeps its own list of the slots.
void clear_detail_dump(CDetailManager& dm, const DetailDump& dump)
{
	// KD: we must not clear vis on r2 since we want details shadows
	if (ps_ssfx_grass_shadows.x > 0)
		return;
	if (psDeviceFlags2.test(rsGrassShadow) && RImplementation.PHASE_NORMAL != RImplementation.phase)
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
