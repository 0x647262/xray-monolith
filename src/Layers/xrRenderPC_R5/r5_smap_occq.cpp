// r5_smap_occq.cpp : the local lights' occlusion queries: recording, harvest, its report and the gate predicates.

#include "stdafx.h"
#include "r5_smap_internal.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkDraw.h" // vk_get_viewport_depth

//	Pending table and harvest. Contract: r5.h (CRender::m_occq_pending); primitives: vkHW.h (VK_HW::Occq*). Render
//	thread only.
void CRender::occq_record(u32 idx, CLight_R5* L, u32 face)
{
    if (R5_OCCQ_NONE == idx || idx >= R5_OCCQ_PER_SLOT)
        return;
    //	OccqBegin put the query in FrameLoopVK.frame_index's range, so that is the table row. phase_occq runs between
    //	BeginFrame and EndFrame.
    const u32 slot = FrameLoopVK.frame_index;
    if (slot >= R5_FRAMES_IN_FLIGHT)
        return;
    OccqPending& p = m_occq_pending[slot][idx];
    p.light = L;
    p.face = face;
    p.light_gen = L->occq_generation();
    p.epoch = FrameLoopVK.timeline_epoch;
    if (idx + 1 > m_occq_pending_used[slot])
        m_occq_pending_used[slot] = idx + 1;
    if (RenderDebug::Enabled())
    {
        OccqIssueProbe& probe = m_occq_probe[slot];
        probe.frame = Device.dwFrame;
        vk_get_viewport_depth(RCache, probe.vp_zmin, probe.vp_zmax);
        probe.depth_format = u32(RenderScopeVK.DepthFormat());
        probe.precise = HWVK.has_occlusion_query_precise ? 1 : 0;
    }
}

void CRender::occq_note_scope(const OccqScopeProbe& probe)
{
    const u32 slot = FrameLoopVK.frame_index;
    if (slot < R5_FRAMES_IN_FLIGHT)
        m_occq_scope[slot] = probe;
}

void CRender::occq_forget_light(const CLight_R5* L)
{
    for (u32 s = 0; s < R5_FRAMES_IN_FLIGHT; ++s)
    {
        OccqPending* row = m_occq_pending[s];
        for (u32 i = 0, n = m_occq_pending_used[s]; i < n; ++i)
        {
            if (row[i].light == L)
                row[i].light = nullptr;
        }
    }
}

void CRender::occq_clear_pending()
{
    for (u32 s = 0; s < R5_FRAMES_IN_FLIGHT; ++s)
    {
        if (m_occq_pending_used[s])
            ZeroMemory(m_occq_pending[s], m_occq_pending_used[s] * sizeof(OccqPending));
        m_occq_pending_used[s] = 0;
    }
}

//	R4's cullfragments (xrRender/light_vis.cpp): a light is visible only when MORE samples than this pass. As on R4 it
//	is an absolute count of depth-target samples, so it is not scaled with the render resolution.
static constexpr u64 R5_OCCQ_CULL_FRAGMENTS = 4;

void CRender::occq_apply_harvest()
{
    //	The slot BeginFrame just acquired: its previous use's queries are final (BeginFrame waited on that slot's
    //	timeline value). R5_OCCQ_NONE before the first harvest and after a frame-loop Create().
    const u32 slot = HWVK.OccqHarvestSlot();
    if (slot >= R5_FRAMES_IN_FLIGHT)
        return;
    const u32 used = m_occq_pending_used[slot];
    if (0 == used)
        return; // cvar 0 / nothing issued: the whole cost of the feature is this branch

    EOccqResult res[R5_OCCQ_PER_SLOT];
    const u32 n = HWVK.OccqHarvest(slot, res, R5_OCCQ_PER_SLOT);
    //	Counts are exact only for queries recorded with VK_QUERY_CONTROL_PRECISE_BIT, which OccqBegin sets exactly when
    //	the device has occlusionQueryPrecise; without it a count says no more than zero or non-zero.
    const bool precise = !!HWVK.has_occlusion_query_precise;
    u64 raw[R5_OCCQ_PER_SLOT];
    const u32 n_raw = (precise || RenderDebug::Enabled()) ? HWVK.OccqRawSamples(slot, raw, R5_OCCQ_PER_SLOT) : 0;
    const u32 frame = Device.dwFrame;
    const u64 epoch = FrameLoopVK.timeline_epoch;
    OccqPending* row = m_occq_pending[slot];
    u32 applied_visible = 0, applied_hidden = 0;

    for (u32 i = 0; i < used; ++i)
    {
        const OccqPending& p = row[i];
        CLight_R5* L = p.light;
        //	No result (not submitted, epoch changed, rebuilt device) or an entry that no longer describes a live query:
        //	drop, never apply. L is dereferenced only once non-null: ~CLight_R5 nulls every entry naming it.
        if (i >= n || !L || p.epoch != epoch || p.face >= R5_OCCQ_FACE_SLOTS ||
            p.light_gen != L->occq_generation())
            continue;
        CLight_R5::OccqFace& f = L->occq_face(p.face);
        if (precise && EOccqResult::Visible == res[i] && raw[i] <= R5_OCCQ_CULL_FRAGMENTS)
            res[i] = EOccqResult::Hidden;
        switch (res[i])
        {
        case EOccqResult::Visible:
            f.visible = true;
            f.inv_streak = 0;
            f.last_result_frame = frame;
            f.frame2test = frame + ::Random.randI(10, 20); // R4 delay_large_min/max
            ++applied_visible;
            break;
        case EOccqResult::Hidden:
            if (f.inv_streak < 255)
                ++f.inv_streak;
            if (f.inv_streak >= R5_OCCQ_HYSTERESIS)
                f.visible = false;
            f.last_result_frame = frame;
            //	R4 re-tests a hidden light on the frame after it reads the result. phase_occq runs later in THIS frame.
            f.frame2test = frame;
            ++applied_hidden;
            break;
        default: // Invalid: no usable answer, state untouched
            break;
        }
    }
    //	r__occq_debug, throttled like R4's occq_begin warning (r__occlusion.cpp).
    if (occq_debug && 0 == frame % 40)
        Msg("CRender::occq_stats: slot: %u used: %u results: %u visible: %u hidden: %u", slot, used, n,
            applied_visible, applied_hidden);
    //	Flip probe (see m_occq_probe, r5.h): a harvest of at least 4 results that all agree is decisive; a decisive
    //	harvest that disagrees with the previous decisive one is the moment the whole population changed verdict. That
    //	harvest gets the full report (occq_log_harvest), and any other harvest with results gets its summary once per
    //	10 s as 'VK occq probe:'.
    if (RenderDebug::Enabled())
    {
        bool flip = false, to_visible = false;
        if (applied_visible + applied_hidden >= 4 && (0 == applied_visible || 0 == applied_hidden))
        {
            const u8 regime = applied_visible ? 1 : 2;
            flip = m_occq_regime && m_occq_regime != regime;
            to_visible = 1 == regime;
            m_occq_regime = regime;
        }
        static u32 s_occq_probe_last = 0;
        if (flip || ((applied_visible + applied_hidden) && RenderDebug::Throttled(s_occq_probe_last, 10000)))
            occq_log_harvest(slot, res, raw, n_raw < n ? n_raw : n, applied_visible, applied_hidden, flip, to_visible);
    }
    //	Once-only guarantee: the slot's range is empty from here, so a second call for the same slot
    //	(HWVK.OccqHarvest returns the same cache again) finds used == 0 and returns above.
    ZeroMemory(row, used * sizeof(OccqPending));
    m_occq_pending_used[slot] = 0;
}

//	Report of one harvest, -dxdebug only. A harvest emits one summary line followed by the scope line (grep tokens):
//	  VK light occq flip: ...   (regime, counts, camera, raw min/p50/max).
//	  VK occq probe: ...        same summary for a non-flip harvest, at most once per 10 s.
//	  VK occq scope: ...        slot/frame provenance and the issuing frame's first-hull draw state.
//	Reading `scope`: `depth image == scene depth image` must read match; a depth cleared in the issue frame with
//	`opens earlier` small is normal (the G-buffer clear), one cleared after the scene pass or on another view means
//	the hulls tested the wrong depth. `viewport override` must be 0x0 and `scissor` off for a hull.
void CRender::occq_log_harvest(u32 slot, const EOccqResult* res, const u64* raw, u32 n, u32 applied_visible,
                               u32 applied_hidden, bool flip, bool to_visible)
{
    const OccqIssueProbe& probe = m_occq_probe[slot];
    const OccqScopeProbe& sp = m_occq_scope[slot];
    const VK_OccqHarvestInfo& hi = HWVK.OccqHarvestInfo();
    const u32 frame = Device.dwFrame;
    typedef unsigned long long ull;

    //	Raw counts of the non-Invalid results, for the percentiles.
    u64 sorted[R5_OCCQ_PER_SLOT];
    u32 nv = 0;
    for (u32 i = 0; i < n && i < R5_OCCQ_PER_SLOT; ++i)
        if (EOccqResult::Invalid != res[i])
        {
            sorted[nv] = raw[i];
            ++nv;
        }
    u64 raw_min = 0, raw_p50 = 0, raw_max = 0;
    if (nv)
    {
        std::sort(sorted, sorted + nv);
        raw_min = sorted[0];
        raw_p50 = sorted[nv / 2];
        raw_max = sorted[nv - 1];
    }

    //	Raw counts of this harvest's non-Invalid results: all 1 = driver booleans, small = edge pixels, large =
    //	full-hull counts.
    if (flip)
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK light occq flip: %s | %u results in one harvest at frame %u, issued frame %u | issuing "
                    "frame's last hull ran with viewport depth [%.5f %.5f], scope depth format %u (0 = none) | "
                    "camera (%.2f %.2f %.2f) | raw samples over %u results min %llu p50 %llu max %llu, precise %d",
                    to_visible ? "hidden -> visible" : "visible -> hidden", applied_visible + applied_hidden, frame,
                    probe.frame, probe.vp_zmin, probe.vp_zmax, probe.depth_format, VPUSH(Device.vCameraPosition),
                    nv, ull(raw_min), ull(raw_p50), ull(raw_max), int(probe.precise));
    else
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK occq probe: %u visible %u hidden at frame %u, issued frame %u | issuing "
                    "frame's last hull ran with viewport depth [%.5f %.5f], scope depth format %u (0 = none) | "
                    "camera (%.2f %.2f %.2f) | raw samples over %u results min %llu p50 %llu max %llu, precise %d",
                    applied_visible, applied_hidden, frame, probe.frame, probe.vp_zmin, probe.vp_zmax, probe.depth_format,
                    VPUSH(Device.vCameraPosition), nv, ull(raw_min), ull(raw_p50), ull(raw_max), int(probe.precise));

    RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK occq scope: slot %u | issued frame %u (scope probe frame %u), harvested frame %u, slot reset in frame %u "
                "via %s, results %s rc %d for %u queries | depth image 0x%llx vs scene depth image 0x%llx (%s), scope depth "
                "view 0x%llx format %u, extent %ux%u | scope opens %u, depth last cleared in frame %u (%u opens before this "
                "scope's first hull, armed by %s), this scope opened with a depth clear %d, scope already open at phase entry "
                "%d | viewport override %.0fx%.0f, scissor %s [%d %d %d %d]",
                slot, probe.frame, sp.frame, hi.collect_frame, hi.reset_frame, hi.reset_cmd ? "cmd" : "host",
                hi.read ? "read" : "not read", int(hi.vk_result), hi.used, ull(sp.depth_image), ull(sp.scene_depth_image),
                sp.depth_image == sp.scene_depth_image ? "match" : "DIFFERENT", ull(sp.depth_view), sp.depth_format,
                sp.extent_w, sp.extent_h, sp.opens, sp.depth_clear_frame, sp.opens - sp.depth_clear_opens,
                sp.depth_clear_who ? sp.depth_clear_who : "?", int(sp.open_cleared_depth), int(sp.scope_was_open),
                sp.vp_override_w, sp.vp_override_h, sp.scissor_enabled ? "ON" : "off", sp.scissor.x1, sp.scissor.y1,
                sp.scissor.x2, sp.scissor.y2);
}

//	The stored verdict. The staleness rule is applied here too, not only by phase_occq's write-back: a hidden face
//	with no result for more than R5_OCCQ_STALE_FRAMES frames reads as visible, so the answer never depends on
//	whether phase_occq (which runs earlier in the frame) has reset it yet.
bool CRender::light_occq_state_visible(const CLight_R5* L, u32 face) const
{
    const CLight_R5::OccqFace& f = L->occq_face(face < R5_OCCQ_FACE_SLOTS ? face : 0);
    return f.visible || (Device.dwFrame - f.last_result_frame) > R5_OCCQ_STALE_FRAMES;
}

//	The gate predicate. TRUE = render this face/light. Only a shadowed face whose stored verdict is not visible
//	answers FALSE. Always TRUE for: SVP/scope frames (phase_occq never queries them); lights phase_occq exempts
//	(HUD, player torch, get_occq_mode() cleared: their state is never written, and a light that became
//	exempt keeps an old verdict that must not apply); and every face the state machine has not hidden yet (never
//	queried, generation reset by occq_reset, stale). !m_accum_ready needs no test: phase_occq does not run before
//	it, so no face has left its visible default. m_hud/m_occq are read directly (CRender is a friend):
//	get_hud_mode()/get_occq_mode() are virtual and non-const.
bool CRender::light_occq_visible(const CLight_R5* L, u32 face) const
{
    //	r2_exp_donttest_shad forces the verdict here: an early return in phase_occq would leave hidden faces hidden. Every
    //	face with a stored verdict belongs to a shadowed light.
    if (!o.light_occq || m_svp_frame || ps_r2_ls_flags.test(R2FLAG_EXP_DONT_TEST_SHADOWED))
        return true;
    if (light_occq_state_visible(L, face))
        return true;
    return L->m_hud || L->m_is_playerlight || !L->m_occq;
}
