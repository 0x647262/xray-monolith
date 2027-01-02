// vkResidency.cpp : residency transitions: worker build, admission, manual request, load bookkeeping and
// queries. The frame tick, the completion drain and the automatic demand-aware controller are in
// vkResidencyAuto.cpp. The shared pipeline contract is in vkResidency.h.
//
// Locking: r5_vk_residency_guard is the one lock for all residency state, here and in vkResidencyAuto.cpp: every field of
// CTexture::vk_residency (including vk_residency_generation; see SH_Texture.h's SVkResidency comment for
// why a plain u32 under this lock is correct where a lock-free atomic alone is not), whether
// residency_tasks is admitting new work, and the per-texture in-flight-worker count CTexture::Unload's
// wait checks. One lock rather than the admission-vs-state split of textures_load_tasks
// (vkResourceManager_Resources.cpp) is deliberate: the admission decision (generation bump + Building
// state + in-flight-count increment + task enqueue), CTexture::Unload's cancellation (Unloading state +
// generation bump) and its wait (task_pending check) must be atomic with each other. A two-lock design
// leaves a window between "this request committed to a worker" (state == Building) and "that worker is
// visible to Unload's wait" that it cannot close without another handshake. Held for each decision in
// full, it makes "a worker touches pSurface" and "Unload tears pSurface down" strictly ordered. The
// automatic controller's counters and last-action snapshot, which the console's status line reads, ride
// the same lock; its sweep cursor, census and log windows are render-thread state and unguarded.
//
// task_group::run() only schedules a lambda, so holding this lock across the enqueue (admission does)
// costs nothing blocking, as with s_texture_task_guard around r5_texture_task_admit_load's
// textures_load_tasks.run().

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#pragma hdrstop
#include <algorithm>
#include <cstdarg>

#include "vkResidency.h"
#include "vkTexture.h"
#include "vkSH_Texture.h" // r5_load_dds_explicit_skip, r5_dds_original_mips
#include "vkLog.h"
#include "../xrRender/ResourceManager.h"      // CResourceManager::FindTexture
#include "../xrRender/dxRenderDeviceRender.h" // DEV
#include "vkResidency_internal.h"

void fix_texture_name(LPSTR fn); // vkSH_Texture.cpp; forward-declared as in vkResourceManager_Resources.cpp

xrCriticalSection r5_vk_residency_guard;

BOOL r5_vk_residency_tasks_admitted = TRUE;
xr_task_group r5_vk_residency_tasks;
// Textures with one or more residency builds admitted and not yet finished, keyed to an in-flight
// count rather than a bool: a newer request's generation cancels an older build's eventual publish
// (see the freshness check in r5_vk_residency_tick) but does not stop it running, so two workers can
// be in flight for the same texture, and a bool map would have the second worker's PendingGuard erase
// the entry while the first is still reading t->surface_get_raw(). Incremented in the same critical
// section that admits the task (r5_vk_residency_request), decremented (erased at 0) by the worker's
// PendingGuard on every exit, never by the render-thread tick (see r5_vk_residency_task_pending in
// vkResidency.h).
xr_unordered_map<CTexture*, u32> r5_vk_residency_pending;
u32 r5_vk_residency_worker_count = 0;
u64 r5_vk_residency_worker_bytes = 0;
u32 r5_vk_promotion_requests = 0, r5_vk_demotion_requests = 0;
u32 r5_vk_promotion_publishes = 0, r5_vk_demotion_publishes = 0;
u32 r5_vk_residency_stale_discards = 0;

xrCriticalSection r5_vk_residency_completion_guard;
xr_vector<R5ResidencyCompletion> r5_vk_residency_completions;

namespace
{
    // Load-time admission telemetry (contract: r5_vk_residency_note_normal_load). Monotonic session totals
    // under r5_vk_residency_guard: how many textures the load path degraded below their own content skip
    // because of raw heap pressure, versus how many the controller promoted back (r5_vk_promotion_publishes
    // answers the second half).
    u32 s_load_admission_total = 0;
    u32 s_load_admission_degraded = 0;
    u32 s_load_admission_degraded_mips = 0;

    void push_completion(R5ResidencyCompletion&& c)
    {
        xrCriticalSectionGuard g(r5_vk_residency_completion_guard);
        r5_vk_residency_completions.push_back(std::move(c));
    }

    // Recomputes resident_skip for `t` from the mip count of the image it has (one Shape() lookup the caller
    // already did) and its record's original_mips. Caller holds r5_vk_residency_guard.
    void refresh_resident_state(CTexture* t, u32 current_mips)
    {
        const u32 original = t->vk_residency.original_mips;
        t->vk_residency.resident_skip = (original > current_mips) ? (original - current_mips) : 0;
    }

    // Worker body, run on residency_tasks. Never touches t->pSurface or t->vk_residency directly: it
    // reads only cName-derived state captured at admission (debug_name) and t->surface_get_raw() (a raw
    // handle read; CTexture::Unload's r5_vk_residency_task_pending wait keeps it safe against Unload's
    // pSurface mutations, as r5_texture_task_pending does for Load()'s worker). Produces exactly one
    // completion, even on failure, so stop_and_wait's drain accounts for every admitted texture.
    void r5_vk_residency_build(CTexture* t, u32 generation, u32 from_skip, u32 to_skip,
                               const shared_str& debug_name, u64 published_demote_credit_bytes,
                               u64 spent_credit_bytes, u64& worker_bytes)
    {
        PROF_EVENT("VK::ResidencyBuildMips", PROF_CAT(Streaming));
        R5ResidencyCompletion c;
        c.t = ref_texture(t);
        c.generation = generation;
        c.from_skip = from_skip;
        c.to_skip = to_skip;
        c.published_demote_credit_bytes = published_demote_credit_bytes;
        c.spent_credit_bytes = spent_credit_bytes;

        if (to_skip > from_skip)
        {
            // Demotion: GPU-to-GPU copy of the surviving mips out of whatever the texture is resident at
            // now. DemoteMips pins whatever handle is live at copy time, or fails cleanly if gone, so
            // this is safe even if pSurface changed since admission.
            VkImage old_surface = (VkImage)t->surface_get_raw();
            c.candidate = TexturesVK.DemoteMips(old_surface, to_skip - from_skip, *debug_name);
            c.fail_reason = "GPU demote copy failed";
        }
        else
        {
            // Promotion: the surviving image has fewer mips than requested, so the higher-resolution
            // levels come from disk: reopen the original DDS at the explicit skip, bypassing
            // HeapPressureSkip.
            u32 mem = 0;
            c.candidate = (VkImage)r5_load_dds_explicit_skip(*debug_name, to_skip, mem);
            c.mem_usage = mem;
            c.fail_reason = "DDS reopen failed";
        }
        c.ok = (VK_NULL_HANDLE != c.candidate);
        if (c.ok)
        {
            c.fail_reason = nullptr;
            c.candidate_bytes = TexturesVK.MarkCandidate(c.candidate);
            // DemoteMips reports no byte count; the registry's size for the surviving image is the
            // footprint the publish step records.
            if (to_skip > from_skip)
                c.mem_usage = u32(std::min<u64>(c.candidate_bytes, u32(-1)));
            worker_bytes = c.candidate_bytes;
            if (worker_bytes)
            {
                xrCriticalSectionGuard guard(r5_vk_residency_guard);
                r5_vk_residency_worker_bytes += worker_bytes;
            }
        }

        push_completion(std::move(c));
    }
} // namespace

// Shared pointer-based admission core: the atomic generation-bump/Building/enqueue span described in
// the file header, used by the operator's r5_vk_residency_request (string lookup, then this) and the
// controller's scan/rank/admit pass (holds a strong ref, no name lookup). `is_manual` selects which
// half of SVkResidency the caller may move: only an operator command sets requested_skip (the
// content/pressure floor, see SH_Texture.h); the controller moves wanted_skip/pending_skip/state
// toward or away from that floor and stamps auto_last_transition_frame for its dwell timer.
// `wanted_to_record` is written to SVkResidency::wanted_skip: the operator's own `skip` for a manual
// call (wanted mirrors requested), or the controller's full computed ideal (equal to `skip` for its
// demote and promote transitions, which both go straight to the ideal in one build; pending_skip is
// the in-flight transition's target). Rejection reasons are printed (Msg) only for the operator; the
// controller has nobody waiting on a reply.
R5ResidencyAdmitResult r5_vk_residency_admit(CTexture* t, LPCSTR name, u32 skip, u32 wanted_to_record,
                                             BOOL is_manual, u64 published_demote_credit_bytes = 0,
                                             u64 spent_credit_bytes = 0, u32* out_generation = nullptr)
{
    if (t->flags.bUser)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' is a $user$ texture - not eligible", name);
        return R5ResidencyAdmitResult::Rejected;
    }
    //	bNoEvict owners (sky env copy, colour-map LUTs) copy the surface rather than apply it, so
    //	dwLastUsedFrame/demand never move and the texture always looks cold; neither a demotion nor the
    //	emergency Unload may touch it, as for the shared age evictor
    //	(CResourceManager::EvictStalledTextures).
    if (t->bNoEvict)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' is marked no-evict - not eligible", name);
        return R5ResidencyAdmitResult::Rejected;
    }
    if (t->pTheora || t->pAVI || t->is_seq() || t->is_gif())
    {
        if (is_manual)
            Msg("! vk_residency: '%s' is a video/seq/gif texture - not eligible", name);
        return R5ResidencyAdmitResult::Rejected;
    }
    if (!t->flags.bLoaded || t->flags.bLoading)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' is not loaded yet", name);
        return R5ResidencyAdmitResult::Rejected;
    }

    VkImage surface = (VkImage)t->surface_get_raw();
    u32 width = 0, height = 0, mips = 0, layers = 0, depth = 0;
    if (VK_NULL_HANDLE == surface || !TexturesVK.Shape(surface, width, height, mips, layers, depth))
    {
        if (is_manual)
            Msg("! vk_residency: '%s' has no GPU surface", name);
        return R5ResidencyAdmitResult::Rejected;
    }
    if (layers != 1 || depth != 1)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' is not a plain 2D texture (layers %u, depth %u) - not eligible", name, layers, depth);
        return R5ResidencyAdmitResult::Rejected;
    }

    // Read-only snapshot range checks below. The final commit guard also validates generation, load
    // state and surface identity before admitting work.
    //	A record with no mip count yet takes it from the file header. That is a disk read, so the lock is
    //	dropped around it and the state is checked again afterwards.
    u32 original_mips, current_skip = 0, observed_generation;
    {
        xrCriticalSectionGuard guard(r5_vk_residency_guard);
        original_mips = t->vk_residency.original_mips;
        observed_generation = t->vk_residency_generation;
    }
    const u32 file_mips = original_mips ? 0 : r5_dds_original_mips(name);
    bool cancelled_build = false;
    LPCSTR refusal = nullptr; // printed once the lock is released
    {
        xrCriticalSectionGuard guard(r5_vk_residency_guard);
        if (CTexture::SVkResidency::Unloading == t->vk_residency.state)
            refusal = "! vk_residency: '%s' unloading - request refused";
        else if (observed_generation != t->vk_residency_generation)
            refusal = "! vk_residency: '%s' changed during admission - request refused";
        else
        {
            if (0 == t->vk_residency.original_mips)
                t->vk_residency.original_mips = file_mips;
            refresh_resident_state(t, mips);
            original_mips = t->vk_residency.original_mips;
            current_skip = t->vk_residency.resident_skip;
            //	The operator asked for the resident level, so that is the floor. A build still in flight would
            //	publish another level: the generation bump makes the tick discard it.
            if (is_manual && skip == current_skip)
            {
                t->vk_residency.requested_skip = skip;
                t->vk_residency.wanted_skip = wanted_to_record;
                if (CTexture::SVkResidency::Building == t->vk_residency.state)
                {
                    ++t->vk_residency_generation;
                    t->vk_residency.state = CTexture::SVkResidency::Idle;
                    t->vk_residency.pending_skip = 0;
                    cancelled_build = true;
                }
            }
        }
    }
    if (refusal)
    {
        if (is_manual)
            Msg(refusal, name);
        return R5ResidencyAdmitResult::Rejected;
    }

    if (original_mips <= 1)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' has no mip chain to demote/promote", name);
        return R5ResidencyAdmitResult::Rejected;
    }
    if (skip == current_skip)
    {
        if (is_manual)
            Msg("- vk_residency: '%s' already resident at skip %u%s", name, skip,
                cancelled_build ? " (pending build cancelled)" : "");
        return R5ResidencyAdmitResult::NoOpAlready;
    }
    if (skip >= original_mips)
    {
        if (is_manual)
            Msg("! vk_residency: '%s' has %u mips - skip %u would drop them all", name, original_mips, skip);
        return R5ResidencyAdmitResult::Rejected;
    }

    // Single atomic admission: Unloading re-check, admission-open re-check,
    // generation bump, Building state, in-flight-count increment and the
    // task enqueue itself all happen under ONE held r5_vk_residency_guard
    // span - see this file's header comment for why splitting this into
    // separate critical sections (state here, pending-count there) leaves a
    // window CTexture::Unload's wait could slip through. Nothing above this
    // point commits anything, so every early return above is a clean no-op.
    u32 generation;
    {
        xrCriticalSectionGuard guard(r5_vk_residency_guard);
        if (CTexture::SVkResidency::Unloading == t->vk_residency.state)
        {
            if (is_manual)
                Msg("! vk_residency: '%s' is unloading - request refused", name);
            return R5ResidencyAdmitResult::Rejected;
        }
        if (!r5_vk_residency_tasks_admitted)
        {
            if (is_manual)
                Msg("! vk_residency: admission closed (level unloading/device resetting)");
            return R5ResidencyAdmitResult::Rejected;
        }

        if (observed_generation != t->vk_residency_generation ||
            !t->flags.bLoaded || t->flags.bLoading ||
            (VkImage)t->surface_get_raw() != surface)
        {
            if (is_manual)
                Msg("! vk_residency: '%s' changed during admission - request refused", name);
            return R5ResidencyAdmitResult::Rejected;
        }
        generation = ++t->vk_residency_generation;
        if (is_manual)
            t->vk_residency.requested_skip = skip;
        else
            t->vk_residency.auto_last_transition_frame = Device.dwFrame;
        t->vk_residency.wanted_skip = wanted_to_record;
        t->vk_residency.pending_skip = skip;
        t->vk_residency.state = CTexture::SVkResidency::Building;
        ++r5_vk_residency_pending[t];
        ++r5_vk_residency_worker_count;
        if (skip < current_skip)
            ++r5_vk_promotion_requests;
        else
            ++r5_vk_demotion_requests;

        ref_texture keep(t);
        shared_str debug_name = name;
        r5_vk_residency_tasks.run([keep, generation, current_skip, skip, debug_name, published_demote_credit_bytes,
                                   spent_credit_bytes]()
                                  {
                                      struct PendingGuard
                                      {
                                          CTexture* t;
                                          u64 bytes = 0;
                                          ~PendingGuard()
                                          {
                                              xrCriticalSectionGuard g(r5_vk_residency_guard);
                                              auto it = r5_vk_residency_pending.find(t);
                                              if (it != r5_vk_residency_pending.end() && 0 == --it->second)
                                                  r5_vk_residency_pending.erase(it);
                                              --r5_vk_residency_worker_count;
                                              r5_vk_residency_worker_bytes -= bytes;
                                              r5_texture_idle_signal(); // Unload() waits for the erase above
                                          }
                                      } pending_guard{keep._get()};

                                      r5_vk_residency_build(keep._get(), generation, current_skip, skip, debug_name,
                                                            published_demote_credit_bytes, spent_credit_bytes, pending_guard.bytes);
                                  });
        ++r5_vk_residency_admissions_window; // still under r5_vk_residency_guard - see counter's own comment
    }

    if (is_manual)
        Msg("- vk_residency: '%s' skip %u -> %u requested (gen %u)", name, current_skip, skip, generation);
    // Auto-path admission logs nothing here: r5_vk_residency_auto_scan folds each admission into its
    // admission-event window (out_generation lets the bounded sample carry the generation number; see
    // the window's declaration in vkResidencyAuto.cpp). Manual admissions keep the Msg line above: they are operator-paced,
    // never a per-frame automatic source.
    if (out_generation)
        *out_generation = generation;
    return R5ResidencyAdmitResult::Admitted;
}

bool r5_vk_residency_below_content(const CTexture* t)
{
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    return t->vk_residency.resident_skip > t->vk_residency.requested_skip;
}

bool r5_vk_residency_task_pending(CTexture* t)
{
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    return r5_vk_residency_pending.find(t) != r5_vk_residency_pending.end();
}

// Emergency cold-eviction guard (contract: vkResidency.h and CTexture::vk_emergency_evicted_frame in
// SH_Texture.h), including the +1 encoding this comparison matches (0 reserved for "never evicted").
bool r5_vk_residency_emergency_evicted_this_frame(CTexture* t)
{
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    return t->vk_emergency_evicted_frame == Device.dwFrame + 1;
}

BOOL r5_vk_residency_request(LPCSTR texture_name, u32 skip)
{
    string_path name;
    xr_strcpy(name, texture_name);
    fix_texture_name(name);

    const ref_texture t = DEV->_FindTexture(name);
    if (!t)
    {
        Msg("! vk_residency: unknown texture '%s'", name);
        return FALSE;
    }
    // wanted_to_record == skip: a manual request's wanted mirrors its own requested skip, single-shot
    // (see r5_vk_residency_admit for why the automatic controller passes a different value).
    const R5ResidencyAdmitResult r = r5_vk_residency_admit(t._get(), name, skip, skip, /*is_manual*/ TRUE);
    return R5ResidencyAdmitResult::Rejected != r; // TRUE for Admitted or the already-at-skip no-op
}

// Counters the load-admission line prints, copied under r5_vk_residency_guard and logged after release.
struct LoadAdmissionReport
{
    u32 total, degraded, degraded_mips;
    u32 promote_requests, promote_publishes, demote_requests, demote_publishes, stale_discards;
};

// The guarded half of r5_vk_residency_note_normal_load; the caller holds
// r5_vk_residency_guard. Returns TRUE when `report` was filled because a
// load-admission line is due.
static bool r5_note_normal_load_locked(CTexture* t, u32 content_skip, u32 resident_skip, u32 original_mips,
                                       LoadAdmissionReport& report)
{
    bool report_due = false;
    if (0 == t->vk_residency.original_mips)
        t->vk_residency.original_mips = original_mips;
    t->vk_residency.requested_skip = content_skip;
    t->vk_residency.resident_skip = resident_skip;

    // --- Load-time admission telemetry (-dxdebug/-vkdebug gated, wall-clock throttled) ---------------
    // content_skip is what the texture's own LOD/reduce_lod_texture_list wanted; resident_skip also
    // folds in HeapPressureSkip's raw-pressure term (r5_load_dds, vkSH_Texture.cpp). resident_skip >
    // content_skip is therefore a load-time degradation: the texture was admitted blurrier than its
    // content asked because raw heap pressure was high at that instant, the failure mode
    // HeapPressureSkip (vkHW.cpp) targets. Plain statics, not Interlocked: this function runs under
    // r5_vk_residency_guard, which already excludes every textures_load_tasks worker.
    ++s_load_admission_total;
    if (resident_skip > content_skip)
    {
        ++s_load_admission_degraded;
        s_load_admission_degraded_mips += (resident_skip - content_skip);
    }
    if (RenderDebug::Enabled())
    {
        // Device.dwTimeGlobal, not Device.dwFrame: this can run on a textures_load_tasks worker thread, and
        // dwFrame is unsafe to read cross-thread (see the eviction-dwell comment below). dwTimeGlobal is
        // read from a worker elsewhere in this file family already (r5_bump_fallback_note,
        // vkSH_Texture.cpp) to throttle a diagnostic to every few seconds; a torn or slightly stale read
        // only shifts the window by milliseconds. Plain static for the same under-guard reason as the
        // counters above.
        static u32 s_last_report_ms = 0;
        if (RenderDebug::Throttled(s_last_report_ms, 5000))
        {
            report = {s_load_admission_total, s_load_admission_degraded, s_load_admission_degraded_mips,
                      r5_vk_promotion_requests, r5_vk_promotion_publishes, r5_vk_demotion_requests, r5_vk_demotion_publishes,
                      r5_vk_residency_stale_discards};
            report_due = true;
        }
    }
    // Idle default: mirrors requested_skip until an operator command or an auto tick computes a real
    // target (the placeholder contract of wanted_skip in SH_Texture.h).
    t->vk_residency.wanted_skip = content_skip;
    t->vk_residency.pending_skip = 0;
    // A normal load never races a Building/Unloading state: the image was just created for a texture that
    // had none (first load, parked payload, or after Unload() reset the whole struct to Idle), and
    // admission refuses a texture without a loaded surface.
    t->vk_residency.state = CTexture::SVkResidency::Idle;

    // Emergency-eviction oscillation guard: controller dwell applies after a normal reload too. A reload
    // that followed an emergency cold-eviction (vk_emergency_evicted_frame nonzero, stamped under this
    // same lock by r5_vk_residency_auto_scan's emergency step) gets the controller's ordinary dwell
    // timer applied as if this reload were itself an auto transition; otherwise the next scan would see
    // a freshly reloaded texture with no dwell record and could pick it straight back off. One-shot:
    // consumed and cleared the first time a reload lands, so a later unrelated reload does not inherit a
    // stale eviction's dwell.
    //
    // Decodes the +1-encoded eviction-frame stamp instead of reading Device.dwFrame: this runs on a
    // textures_load_tasks worker thread (see vkResidency.h), and Device.dwFrame is a render-thread
    // global with no synchronization against r5_vk_residency_guard, so reading it here would be a real
    // cross-thread race. A reload completes within a handful of frames of the eviction that triggered
    // it, so dwell measured from the eviction serves the same anti-oscillation purpose.
    if (t->vk_emergency_evicted_frame)
    {
        t->vk_residency.auto_last_transition_frame = t->vk_emergency_evicted_frame - 1;
        t->vk_emergency_evicted_frame = 0;
    }
    return report_due;
}

// Automatic-controller prerequisite (contract: vkResidency.h). O(1): `original_mips` is supplied by
// the caller (r5_load_dds's already-open blob), never re-derived, so no filesystem I/O runs under
// r5_vk_residency_guard. The budget query and the log line, which take other locks, run after it is
// released.
void r5_vk_residency_note_normal_load(CTexture* t, u32 content_skip, u32 resident_skip, u32 original_mips)
{
    LoadAdmissionReport report{};
    bool report_due;
    {
        xrCriticalSectionGuard guard(r5_vk_residency_guard);
        report_due = r5_note_normal_load_locked(t, content_skip, resident_skip, original_mips, report);
    }
    if (!report_due)
        return;

    u64 admit_target = 0, admit_usage = 0, admit_raw_budget = 0;
    HWVK.DeviceLocalStreamingBudget(admit_target, admit_usage, &admit_raw_budget);
    const u32 target_percent = admit_target ? u32((admit_usage * 100) / admit_target) : 0;
    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK load admission: %u normal loads, %u degraded at load (%u%%), %u extra mip-instances total "
                "| usage %u MB vs effective target %u MB (%u%% used) "
                "| session promote %u req/%u pub, demote %u req/%u pub, %u stale discard",
                report.total, report.degraded,
                report.total ? u32((u64(report.degraded) * 100) / report.total) : 0,
                report.degraded_mips,
                u32(admit_usage >> 20), u32(admit_target >> 20), target_percent,
                report.promote_requests, report.promote_publishes, report.demote_requests, report.demote_publishes,
                report.stale_discards);
}

// Contract: vkResidency.h (why this exists as a field read).
BOOL r5_vk_residency_snapshot(LPCSTR texture_name, VK_ResidencySnapshot& out)
{
    string_path name;
    xr_strcpy(name, texture_name);
    fix_texture_name(name);

    const ref_texture t = DEV->_FindTexture(name);
    if (!t)
        return FALSE;

    // Residency never admits these categories (see r5_vk_residency_admit), so the snapshot refuses
    // them the same way instead of reading a cached record never legitimately populated for them.
    if (r5_residency_owner_managed(t._get()))
        return FALSE;
    if (t->pTheora || t->pAVI || t->is_seq() || t->is_gif())
        return FALSE;

    VkImage surface = (VkImage)t->surface_get_raw();
    u32 width = 0, height = 0, mips = 0, layers = 0, depth = 0;
    const BOOL has_surface = (VK_NULL_HANDLE != surface) && TexturesVK.Shape(surface, width, height, mips, layers, depth);

    static const LPCSTR state_names[] = {"idle", "building", "failed", "unloading"};
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    // A zero original_mips means no normal load or admission has bookkept this texture: there is no record to
    // report, and this query makes none (see vkResidency.h for why that must not be answered with the struct's
    // all-zero Idle default).
    if (0 == t->vk_residency.original_mips)
        return FALSE;
    if (has_surface && CTexture::SVkResidency::Unloading != t->vk_residency.state)
        refresh_resident_state(t._get(), mips);

    out.original_mips = t->vk_residency.original_mips;
    out.requested_skip = t->vk_residency.requested_skip;
    out.wanted_skip = t->vk_residency.wanted_skip;
    out.resident_skip = t->vk_residency.resident_skip;
    out.pending_skip = t->vk_residency.pending_skip;
    out.generation = t->vk_residency_generation;
    out.state = state_names[t->vk_residency.state];
    return TRUE;
}

BOOL r5_vk_residency_status(LPCSTR texture_name, LPSTR out, size_t out_size)
{
    // Name fixup is repeated only so failure messages name the same fixed-up name a successful line
    // would; the snapshot does its own and is the single place the guarded read lives.
    string_path name;
    xr_strcpy(name, texture_name);
    fix_texture_name(name);

    VK_ResidencySnapshot snap;
    if (!r5_vk_residency_snapshot(name, snap))
    {
        // The snapshot refuses an unknown name, a $user$ texture, a video/seq/gif texture and a
        // registered-but-untracked texture alike; only the message distinguishes them here, using the
        // same admission predicates as r5_vk_residency_snapshot, so this lookup stays local instead of
        // widening the snapshot's return. Message-only and console-only: a name that resolves here but
        // not inside the snapshot (or the reverse) costs only wording. FindTexture is a registry lookup
        // and touches no texture or residency state.
        const ref_texture t = DEV->_FindTexture(name);
        if (!t)
            xr_sprintf(out, out_size, "'%s': unknown texture", name);
        else if (t->flags.bUser)
            xr_sprintf(out, out_size, "'%s': not resident - $user$ texture (ineligible for residency)", name);
        else if (t->bNoEvict)
            xr_sprintf(out, out_size, "'%s': not resident - no-evict texture (ineligible for residency)", name);
        else if (t->pTheora || t->pAVI || t->is_seq() || t->is_gif())
            xr_sprintf(out, out_size,
                       "'%s': not resident - video/seq/gif texture (ineligible for residency)", name);
        else
            xr_sprintf(out, out_size,
                       "'%s': no residency record - not resident (never loaded, still loading, or unloading)", name);
        return FALSE;
    }
    xr_sprintf(out, out_size,
               "'%s': requested=%u wanted=%u resident=%u pending=%u state=%s gen=%u mips=%u",
               name, snap.requested_skip, snap.wanted_skip, snap.resident_skip,
               snap.pending_skip, snap.state, snap.generation, snap.original_mips);
    return TRUE;
}

void r5_vk_residency_unload_begin(CTexture* t)
{
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    t->vk_residency = CTexture::SVkResidency();
    t->vk_residency.state = CTexture::SVkResidency::Unloading;
    ++t->vk_residency_generation;
}

void r5_vk_residency_unload_end(CTexture* t)
{
    xrCriticalSectionGuard guard(r5_vk_residency_guard);
    if (CTexture::SVkResidency::Unloading == t->vk_residency.state)
        t->vk_residency.state = CTexture::SVkResidency::Idle;
}
