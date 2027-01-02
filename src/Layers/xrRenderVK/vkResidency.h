// vkResidency.h : manual exact resident top-mip skip for a plain 2D file-backed DDS texture, requested
// through the console, plus the automatic demand-aware residency controller layered on the same
// transition mechanism (the raw-pressure / physical-target / wanted-skip / ranking contract is in
// vkResidencyAuto.cpp).
//
// The controller always runs: the raw-pressure load-time gate (VK_HW::HeapPressureSkip) can only
// increase a new texture's skip, so without the controller a late-loaded texture stays blurred for the
// rest of the run.
//
// Grammar (registered in r5_console.cpp):
//   vk_residency <texture_name> <skip>   - request exact resident top-mip skip
//   vk_residency status <texture_name>   - report requested/wanted/resident/pending/state
//   vk_residency auto                    - report raw budget, physical target, actions and last no-action reason
// Pipeline, end to end:
//   1. r5_vk_residency_request (operator, string lookup) and the automatic controller's own internal
//      pointer-based admission (vkResidency.cpp, never a string lookup: no duplicate worker pipeline)
//      both go through the same admission core: validate the texture (known, loaded, plain 2D, not
//      video/seq/gif/$user$), then, as one atomic admission (a single critical section; see
//      vkResidency.cpp's file header), bump CTexture::vk_residency_generation, mark the texture
//      Building and admit a build task onto this file's PPL pool (residency_tasks), mirroring
//      r5_texture_task_admit_load's strong-ref-capture shape (vkResourceManager_Resources.cpp). Only an
//      operator admission moves SVkResidency::requested_skip; the automatic controller moves
//      wanted_skip/resident_skip/pending_skip toward or away from that floor, never the floor.
//   2. The worker (r5_vk_residency_build, vkResidency.cpp) builds a complete candidate off-thread
//      (VK_TextureRegistry::DemoteMips for a skip increase, a GPU-to-GPU mip copy; a fresh DDS reopen at
//      an explicit skip for a decrease, r5_load_dds_explicit_skip in vkSH_Texture.h) and pushes a
//      completion record. It never touches CTexture::pSurface or CTexture::vk_residency.
//   3. Every successful DDS create (CTexture::Load, or the first-bind materialisation of a parked payload;
//      vkSH_Texture.cpp) calls r5_vk_residency_note_normal_load to record the content-requested skip (texture_lod +
//      reduce_lod_texture_list, never HeapPressureSkip) separately from the skip actually resident
//      (content + HeapPressureSkip + what admission added). A texture whose load-time skip was inflated that way
//      starts eligible for the controller's recovery pass instead of carrying a permanent,
//      load-order-dependent skip. Always runs, auto on or off; O(1) field bookkeeping under this file's
//      lock, never a scan.
//   4. r5_vk_residency_tick, once per frame from the render thread before any texture descriptor
//      assembly (CRenderDeviceRenderR5::EstablishFrame), drains completions: a stale generation (a newer
//      request, or an Unload, ran since admission) releases the candidate untouched; a fresh one
//      publishes through CTexture::surface_set (which AddRefs the candidate and retires the old surface
//      through the timeline-based Release/CollectGarbage path) and releases the worker's creation
//      reference. The same call drives the controller's throttled scan/rank/admit pass: a bounded,
//      render-thread slow tick, never per-draw and never a full census in one call.
//   5. r5_vk_residency_resume/_stop_and_wait bracket the same level-unload, device-destroy/create and
//      vid_restart windows as r5_texture_tasks_resume/_stop_and_wait (call sites in CRender::level_Unload
//      and the CRenderDeviceRenderR5 device paths). stop_and_wait
//      closes admission, drains every admitted worker, then drains and discards the completions that
//      produced, so nothing publishes into a texture the caller is about to unload/destroy. The
//      controller rides the same bracket: dwell lives on SVkResidency (reset with that struct by Unload
//      and the stop_and_wait drain), and stop_and_wait drops the partial sweep so the next level starts a
//      new one.
#pragma once

#include "../xrRender/SH_Texture.h"

// Bit flags for CTexture::vk_demand_flags: facts about the admitted draw(s) that touched a texture this
// frame, OR'd across every touch (a texture drawn once as scene geometry and once on a HUD weapon
// carries both bits). The R5 draw call sites (xrRenderPC_R5/r5_vk_demand.h) write them; the residency
// controller (vkResidencyAuto.cpp) turns them into retention priority. Defined here, in the lower layer both
// sides include, so there is one set of values.
enum EVkDemandFlags : u32
{
    vkDemandLandscape = 1u << 0, // ShaderElement::flags.isLandscape was set at the call site (terrain)
    vkDemandHUD = 1u << 1,       // drawn under the HUD/weapon/3DSS projection (m_in_hud, or a scope-lens/reticle entry)
    vkDemandSkeleton = 1u << 2,  // dxRender_Visual::Type is a skeleton child mesh (MT_SKELETON_GEOMDEF_PM/_ST)
    vkDemandEmissive = 1u << 3,  // drawn through the self-illumination (E[4]) element
};

BOOL r5_vk_residency_request(LPCSTR texture_name, u32 skip);
BOOL r5_vk_residency_status(LPCSTR texture_name, LPSTR out, size_t out_size);

// The guarded per-texture read r5_vk_residency_status performs (name fixup, lookup, Shape(),
// refresh_resident_state, then the whole struct read under r5_vk_residency_guard), delivered as fields
// instead of a formatted line. r5_vk_residency_status is built on it, so the two cannot drift. It lets
// a caller interleave these numbers with backend-neutral texture facts in one record.
//
// `state` points at a static string literal ("idle"/"building"/"failed"/"unloading"), never at caller
// or texture storage.
struct VK_ResidencySnapshot
{
    u32 original_mips = 0;
    u32 requested_skip = 0;
    u32 wanted_skip = 0;
    u32 resident_skip = 0;
    u32 pending_skip = 0;
    u32 generation = 0;
    LPCSTR state = "?";
};

// FALSE with `out` untouched whenever there is no residency record to report: no live CTexture answers
// to this name, or one does but nothing has entered residency bookkeeping for it yet.
//
// A registered texture is not automatically a tracked one, and that case must not answer TRUE:
// original_mips is unknown until a load or an admission records it, and the whole struct reads "unknown"
// for the entire Unload window, so a texture with no resident image would answer every field with the
// struct's defaults (skip 0, gen 0, state idle), indistinguishable from a tracked texture really at skip 0.
//
// original_mips is the record's anchor: every skip field is a distance from it, and it is nonzero for
// every texture this file has bookkept (r5_dds_original_mips floors at 1). So the zero sentinel means
// "no record", never "no skip": a tracked zero-skip Idle texture has a known mip count and reports TRUE.
BOOL r5_vk_residency_snapshot(LPCSTR texture_name, VK_ResidencySnapshot& out);

// Automatic-controller prerequisite (item 3 above). Called only after a successful DDS create
// (vkSH_Texture.cpp), never on failure: a failed load keeps whatever residency state it had (retry/
// backoff state is R5_TextureRetry in vkSH_Texture.cpp). `content_skip`/`resident_skip`/
// `original_mips` are the content-only skip, the skip actually resident (content + pressure + admission)
// and the file's top-level mip count, all taken from the already-parsed DDS blob, so this is O(1)
// bookkeeping and never a second file open under this file's lock.
void r5_vk_residency_note_normal_load(CTexture* t, u32 content_skip, u32 resident_skip, u32 original_mips);

// Render-thread completion tick: drains finished transitions and drives the automatic controller's
// throttled scan/rank/admit pass (vkResidencyAuto.cpp) at most once every several frames; bounded, never
// per-draw.
void r5_vk_residency_tick();

void r5_vk_residency_resume();
void r5_vk_residency_stop_and_wait();

// `vk_residency auto` console status line: the current pressure snapshot ("n/a" terms where the
// allocator/swapchain are not ready) and the last auto-initiated transition. Read-only, guarded like
// r5_vk_residency_status; never called from a draw/tick path.
void r5_vk_residency_auto_status(LPSTR out, size_t out_size);

// CTexture::Unload's hooks (vkSH_Texture.cpp), bracketing Unload's entire body. _begin resets the
// descriptive residency fields to "unknown" (recomputed lazily on the next request/status), bumps
// vk_residency_generation (so no completion captured before this Unload can match again, reload or not;
// the generation lives on the CTexture rather than an erasable sidecar, see SH_Texture.h's SVkResidency
// comment) and marks the texture Unloading, so r5_vk_residency_request refuses any new request for the
// whole window Unload touches pSurface/flags.bLoaded. The generation bump alone invalidates only a
// build admitted before Unload starts, not one whose earlier unguarded eligibility read landed before
// Unload reached those fields. _end clears Unloading back to Idle.
void r5_vk_residency_unload_begin(CTexture* t);
void r5_vk_residency_unload_end(CTexture* t);

// Instantaneous snapshot for the reset-memory record and the profiler plots. Completion and worker bytes
// are candidate-pool subsets, not additive memory totals. The controller's own session counters are
// reported by its log lines and by r5_vk_residency_auto_status, not here.
struct VK_ResidencyTelemetry
{
    u32 completion_count = 0;
    u64 completion_bytes = 0;
    u32 worker_count = 0;
    u64 worker_bytes = 0;
    // Distinct textures with an in-flight (admitted, not finished) residency worker, manual and auto
    // combined.
    u32 pending_worker_textures = 0;
    // Published steps to a larger and to a smaller image since launch, manual and auto combined. One
    // texture counts once per step.
    u32 promotions = 0;
    u32 demotions = 0;
};
void r5_vk_residency_telemetry(VK_ResidencyTelemetry& out);

// True while `t` has a residency build admitted (r5_vk_residency_request) that the worker has not yet
// finished; the same contract as r5_texture_task_pending (vkSH_Texture.h). Cleared by the worker on
// every exit (success or failure), never by the render-thread tick: clearing from the tick would
// deadlock CTexture::Unload's wait if Unload runs on the thread that would reach the next tick().
// CTexture::Unload waits on this as it does on r5_texture_task_pending, so an in-flight worker's
// t->surface_get_raw() read (r5_vk_residency_build) cannot race Unload's pSurface mutations.
bool r5_vk_residency_task_pending(CTexture* t);

// True when `t` is resident below its content floor (resident_skip > requested_skip as recorded by
// r5_vk_residency_note_normal_load), i.e. its last normal load was degraded by the raw-pressure gate or
// the prefetch cold skip. One guarded read; false for a texture with no residency record.
bool r5_vk_residency_below_content(const CTexture* t);

// Emergency cold-eviction guard: no same-tick reload or request (see CTexture::vk_emergency_evicted_frame
// in SH_Texture.h). Guarded read: TRUE only while `t` was emergency-evicted this exact frame
// (r5_vk_residency_auto_scan, render thread). Call it from apply_load (vkSH_Texture.cpp, render thread)
// instead of reading the field bare: the stamp is written under the same lock this takes and cleared
// under it from r5_vk_residency_note_normal_load, which runs on a textures_load_tasks worker thread, so
// a bare read would be a cross-thread race (the one-lock rationale of this file's header applies).
bool r5_vk_residency_emergency_evicted_this_frame(CTexture* t);
