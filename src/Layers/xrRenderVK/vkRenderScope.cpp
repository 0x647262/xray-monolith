// vkRenderScope.cpp - VK_RenderScope (the one open vkCmdBeginRendering scope). Contracts are in
// vkRenderScope.h.
//
// The invariant that matters: an attachment set is a scope, so changing targets ends one scope and begins
// another, and layout transitions are only legal at that boundary.
//
// - Set() is where a target moves between attachment and shader-read layout. Nothing else may transition
//   a target while a scope is open.
// - ClearNextOpen/ClearDepthNextOpen only arm a load op, consumed by the next Set() that binds something.
//   A pass that draws nothing therefore keeps the previous frame's content; callers that must clear
//   regardless force the scope open with no draw (CBackend::set_RT_apply). D3D11 clears the named view at
//   the call, but the arm cannot name one, so a latch not consumed by the time a Set() binds nothing, or
//   the frame ends, is dropped instead of clearing whatever unrelated target opens next.
// - Every scope open or close bumps Generation(); the draw path memoises command-buffer state and discards
//   the memo when that changes, so any code that ends a scope by hand must go through End()/Set() rather
//   than calling vkCmdEndRendering directly.

#include "stdafx.h"
#include "vkRenderTarget.h"
#include "vkFrameLoop.h"
#include "vkBarrier.h"
#include "vkFormatTraits.h"
#include "vkLog.h"
#include "vkGpuProfiler.h"
#include "../xrRenderVK/vkDebugGate.h"

#include <algorithm>
#include <cstring>

VK_RenderScope RenderScopeVK;

//	Fixed literal names: pass names must outlive the scope (breadcrumbs keep the pointer), which a name
//	built fresh per call would not.
LPCSTR VK_SpotSmapSlotName(u32 slot0based)
{
    static const LPCSTR names[8] = {
        "spot smap begin 0",
        "spot smap begin 1",
        "spot smap begin 2",
        "spot smap begin 3",
        "spot smap begin 4",
        "spot smap begin 5",
        "spot smap begin 6",
        "spot smap begin 7",
    };
    return (slot0based < 8) ? names[slot0based] : "spot smap begin";
}

// ---------------------------------------------------------------------------
BOOL VK_RenderScope::DepthHasStencil() const
{
    return vk_format_has_stencil(m_depth_format) && !m_depth_shadow_map;
}

void VK_RenderScope::End(VkCommandBuffer cmd)
{
    if (!m_open)
        return;

    //	The debug label region BeginPassLabel opened for this scope, closed inside the same rendering scope
    //	that carries it. Driven off m_label_open, never the availability gate: m_label_open is TRUE only if
    //	HWVK.LabelBegin opened one, and an unbalanced region is a validation error, so the close must not be
    //	re-conditioned on anything that could have changed since.
    //	External labels were begun after the pass label (inside), so they end
    //	first and begin again outside the scope below.
    SuspendExternalLabels(cmd);
    if (m_label_open)
    {
        HWVK.LabelEnd(cmd);
        m_label_open = FALSE;
    }

    vkCmdEndRendering(cmd);
    m_open = FALSE;
    ++m_generation;
    ResumeExternalLabels(cmd);

    m_pass_name = nullptr;
}

void VK_RenderScope::PushExternalLabel(VkCommandBuffer cmd, LPCSTR name)
{
    if (m_ext_count >= k_external_labels)
    {
        ++m_ext_overflow;
        return;
    }
    ExternalLabel& e = m_ext[m_ext_count++];
    e.cmd = VK_NULL_HANDLE;
    e.open = FALSE;
    e.name[0] = 0;
    if (!name || VK_NULL_HANDLE == cmd || !RenderDebug::MarkersEnabled() || !HWVK.ext_debug_utils)
        return;

    u32 n = 0;
    for (; name[n] && n + 1 < sizeof(e.name); ++n)
        e.name[n] = name[n];
    e.name[n] = 0;
    //	Opens in whichever state the command buffer is in right now; the
    //	suspend/resume pairs around every scope boundary keep it that way.
    if (HWVK.LabelBegin(cmd, e.name))
    {
        e.cmd = cmd;
        e.open = TRUE;
    }
}

void VK_RenderScope::PopExternalLabel(VkCommandBuffer cmd)
{
    if (m_ext_overflow)
    {
        --m_ext_overflow;
        return;
    }
    if (0 == m_ext_count)
        return;
    ExternalLabel& e = m_ext[--m_ext_count];
    if (e.open && e.cmd == cmd)
        HWVK.LabelEnd(cmd);
    e.cmd = VK_NULL_HANDLE;
    e.open = FALSE;
}

void VK_RenderScope::EndFrame(VkCommandBuffer cmd)
{
    SuspendExternalLabels(cmd);
    for (u32 i = 0; i < m_ext_count; ++i)
    {
        m_ext[i].cmd = VK_NULL_HANDLE;
        m_ext[i].open = FALSE;
    }
    m_ext_count = 0;
    m_ext_overflow = 0;
}

void VK_RenderScope::SuspendExternalLabels(VkCommandBuffer cmd)
{
    for (u32 i = m_ext_count; i-- > 0;)
    {
        ExternalLabel& e = m_ext[i];
        if (e.open && e.cmd == cmd)
        {
            HWVK.LabelEnd(cmd);
            e.open = FALSE;
        }
    }
}

void VK_RenderScope::ResumeExternalLabels(VkCommandBuffer cmd)
{
    for (u32 i = 0; i < m_ext_count; ++i)
    {
        ExternalLabel& e = m_ext[i];
        if (!e.open && e.cmd == cmd && HWVK.LabelBegin(cmd, e.name))
            e.open = TRUE;
    }
}

void VK_RenderScope::ArmDepthRun(const VkImageView* views, u32 count)
{
    R_ASSERT(0 == m_run_count && count <= VK_RenderTargets::k_run_max);
    for (u32 i = 0; i < count; ++i)
        if (views[i])
            m_run[m_run_count++] = views[i];
    m_run_pending = 0 != m_run_count;
}

void VK_RenderScope::FinishDepthRun(VkCommandBuffer cmd)
{
    if (0 == m_run_count)
        return;
    End(cmd);
    VkImageView to_read[VK_RenderTargets::k_scope_slots] = {};
    for (u32 i = 0; i < m_run_count; ++i)
        to_read[i] = m_run[i];
    RenderTargetsVK.TransitionToReadBatch(cmd, to_read);
    m_run_count = 0;
    m_run_pending = FALSE;
}

void VK_RenderScope::BeginPassLabel(VkCommandBuffer cmd)
{
    //	The scope's name: an explicit SetPassName override, else whoever
    //	armed the clear, else the pass an upgrade is reopening.
    LPCSTR name = PassName();
    if (!name)
        name = m_reopen_name;
    //	Draw-time validation attribution: the layer reports the active label region with every message
    //	recorded inside it, so a complaint about a draw names this pass. Both entry points are required before
    //	opening one (closing is not optional), so a loader that resolved only the begin must not open. Closed
    //	by End(), the one site that closes a scope.
    if (name && HWVK.LabelBegin(cmd, name))
        m_label_open = TRUE;
    //	-gpu_breadcrumbs only: pass names are static literals, which is the
    //	lifetime Breadcrumb requires.
    if (name)
        HWVK.Breadcrumb(cmd, name);
}

void VK_RenderScope::NoteArmed(LPCSTR who)
{
    m_clear_armed_by = who;
    m_armed_frame = Device.dwFrame;
}

void VK_RenderScope::NoteDroppedClear(LPCSTR by, LPCSTR why)
{
    static u32 s_last_report_ms = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_last_report_ms, 5000))
        RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                    "VK RT: clear armed by '%s' dropped without opening (%s; now '%s')",
                    m_clear_armed_by ? m_clear_armed_by : "?", why, by ? by : "?");
}

void VK_RenderScope::ResetArmedClears()
{
    m_clear_next = FALSE;
    m_clear_depth_next = FALSE;
    m_clear_depth_value = 1.f;
    m_use_color_mask = FALSE;
    m_color_clear_mask = 0;
    m_clear_value[0] = m_clear_value[1] = m_clear_value[2] = m_clear_value[3] = 0.f;
}

void VK_RenderScope::SetFrameTarget(VkCommandBuffer cmd, VkImageView view, VkExtent2D extent,
                                    float r, float g, float b, BOOL clear)
{
    End(cmd);

    //	This open carries its clear as the `clear` load op below and consumes no armed latch, so one still armed
    //	would clear whatever unrelated target the next Set() opens (the PDA/SVP/screenshot/output-grade reopens
    //	return to the frame target mid-frame). Dropped the way Set() drops one that has nothing to land on.
    if (HasArmedClear())
    {
        NoteDroppedClear("frame target", "frame target opened over it");
        ResetArmedClears();
        m_clear_armed_by = nullptr;
    }

    //	BeginFrame does not open the frame target (see "Lazy frame-target open" in vkFrameLoop.h): the frame's one
    //	clear is deferred to the first open of that view, which is this one if nothing drew into it earlier. It
    //	wins over the caller's own arguments: they describe a mid-frame return, the pending clear the frame
    //	start. A caller that armed DiscardNextOpen has proven its next draw overwrites every pixel, so the
    //	deferred clear would be a full-target store that draw immediately replaces: drop it and open with
    //	DONT_CARE. A caller that asked for a clear itself, or an open with no discard armed, keeps the clear.
    //	The latch is consumed by every real open so it cannot leak to a later, unrelated pass.
    float pr = 0.f, pg = 0.f, pb = 0.f;
    const BOOL discard = FrameLoopVK.TakeDiscardNextOpen();
    if (discard && !clear)
        (void)FrameLoopVK.TakePendingFrameClear(view, pr, pg, pb);
    else if (FrameLoopVK.TakePendingFrameClear(view, pr, pg, pb))
    {
        r = pr;
        g = pg;
        b = pb;
        clear = TRUE;
    }

    //	Incoming transition only, mirroring Set()'s incoming half: the offscreen final-frame target is a
    //	registered VK_RenderTargets record (unlike the swapchain) and rests in the layout its last use left it
    //	in, so it needs the same attachment-layout barrier any other target gets on the way in. A view already
    //	in that layout, and the swapchain view (never registered, so it has no layout to move), get the
    //	attachment-write to attachment-read/write memory barrier instead: this scope may follow an earlier one
    //	on the same image, and nothing else orders the two. It sits after the frame loop's own
    //	UNDEFINED->COLOR_ATTACHMENT_OPTIMAL transition of a freshly acquired image (BeginFrame, recorded before
    //	this call), which only has to precede the frame's first write; the two touch different stage/access
    //	pairs of one execution chain and cannot conflict.
    //
    //	No outgoing colour transition (depth is handled below): every caller either already ran the outgoing
    //	half through Set(nulls) (set_RT_present, via ApplyRTandZB) or reopens the same view it just raw-End()ed
    //	(the PDA/SVP/screenshot/output-grade reopen paths, and BeginFrame's frame-to-frame case, where a
    //	still-suppressed run rebinds the identical offscreen view).
    RenderTargetsVK.Transition(cmd, view, TRUE);

    //	The frame target opens with no depth. A depth view still recorded from the
    //	scope that was just ended (a frame whose last scope kept one attached, e.g.
    //	the full-resolution HUD depth when the post chain was skipped) is handed
    //	back to its readable layout here, outside any scope; Transition no-ops
    //	when it is already there, and a later Set() re-attaches from the tracked
    //	layout either way.
    if (m_zb)
        RenderTargetsVK.Transition(cmd, m_zb, FALSE);

    for (u32 i = 0; i < 4; ++i)
    {
        m_rt[i] = (0 == i) ? view : VK_NULL_HANDLE;
        m_color_formats[i] = (0 == i) ? RenderTargetsVK.FormatOf(view) : VK_FORMAT_UNDEFINED;
    }
    m_zb = VK_NULL_HANDLE;
    m_zb_read = FALSE;
    //	No pass samples the frame target.
    memset(m_bound, 0, sizeof(m_bound));
    m_depth_format = VK_FORMAT_UNDEFINED;
    m_depth_shadow_map = FALSE;
    m_color_count = 1;
    //	Both are single-layer.
    m_layers = 1;
    m_extent = extent;

    VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    color.imageView = view;
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    //	The frame's one clear, as a load op rather than a command: on a tiler that is the difference between
    //	discarding the previous contents and reading them back. Only the frame loop asks for it; a mid-frame
    //	return to the frame target must LOAD, or it wipes everything drawn before the phase that switched away.
    color.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                         : (discard ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD);
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.clearValue.color = {{r, g, b, 1.f}};

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, extent};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color;

    SuspendExternalLabels(cmd);
    vkCmdBeginRendering(cmd, &ri);
    vkGpuProfiler::NoteRenderScope();
    m_open = TRUE;
    ++m_generation;
    ++m_opens;

    //	Same leak guard as Set(): this open consumes no armed latch (its clear is the `clear` load op above, and
    //	none is armed after the drop at the top), so it must not report whoever armed an earlier scope's;
    //	PassName() falls back to m_clear_armed_by while a scope is open. Before BeginPassLabel, which reads the
    //	name.
    m_clear_armed_by = nullptr;

    BeginPassLabel(cmd);
    ResumeExternalLabels(cmd);
}

void VK_RenderScope::Set(VkCommandBuffer cmd, VkImageView const rt[4], VkImageView zb, u32 width, u32 height,
                         u32 layers, VK_DepthUse zb_use)
{
    //	Resolved before the same-set early-out below, so the comparison is against what would be opened rather
    //	than the raw request: otherwise a caller asking every pass for more layers than its target has would
    //	restart the scope every pass. VUID-VkRenderingInfo-viewMask-10859: with no viewMask, every bound
    //	attachment view must cover at least the scope's layer count; clamping to the smallest bound view keeps
    //	a mismatched request legal (it shows as slices never written, not as an invalid vkCmdBeginRendering).
    //	`layers == 1` (every caller but a layered-volume one) is already the floor and costs no lookups.
    u32 use_layers = 1;
    if (layers > 1)
    {
        use_layers = layers;
        for (u32 i = 0; i < 4; ++i)
            if (rt[i])
                use_layers = _min(use_layers, RenderTargetsVK.LayersOf(rt[i]));
        if (zb)
            use_layers = _min(use_layers, RenderTargetsVK.LayersOf(zb));
    }

    //	An armed clear never outlives the frame that armed it: whatever it was
    //	armed for was abandoned, and clearing a later frame's first target
    //	would be a wrong-target clear.
    if (HasArmedClear() && m_armed_frame != Device.dwFrame)
    {
        NoteDroppedClear(nullptr, "outlived its frame");
        ResetArmedClears();
        m_clear_armed_by = nullptr;
    }

    //	What the depth is opened for. Read-only needs the opted-in target, no armed depth clear (a clear load
    //	op is illegal in a read-only layout) and no upgrade of this view earlier in the frame.
    const bool clearing = zb && m_clear_depth_next;
    const bool denied = zb && zb == m_ro_denied_view && m_ro_denied_frame == Device.dwFrame;
    const VK_DepthUse use = vk_depth::Resolve(RenderTargetsVK.DepthReadRest(zb), zb_use, clearing, denied);

    //	Same attachment set as the open scope: nothing to do. The check is worth it: set_RT/set_ZB fire per
    //	pass and most passes rebind what is already there, and a needless scope restart would break every load
    //	op. Armed-clear bypass: any armed clear (uniform colour, depth or the per-slot mask) needs a real
    //	reopen, because a clear is a load op and only a scope open can carry it; binding the set that is
    //	already open would otherwise drop the clear and leave it armed for an unrelated later open, where R4's
    //	immediate clear always lands on the target bound at the call. The effective depth use is part of the
    //	set: a read-only scope cannot take a depth write.
    if (!m_use_color_mask && !m_clear_next && !m_clear_depth_next && m_open && zb == m_zb &&
        use_layers == m_layers && rt[0] == m_rt[0] && rt[1] == m_rt[1] && rt[2] == m_rt[2] &&
        rt[3] == m_rt[3] && (VK_DepthUse::Read == use) == !!m_zb_read)
    {
        //	A discard request cannot apply mid-scope (the contents are live), and
        //	left armed it would wipe the NEXT, unrelated open - drop it.
        (void)FrameLoopVK.TakeDiscardNextOpen();
        return;
    }
    m_layers = use_layers;

    End(cmd);

    //	DiscardNextOpen: taken only here, where a scope really opens,
    //	and applied to colour attachments only - never depth/stencil. An all-null
    //	close opens nothing, so it must leave the latch for the frame-target open
    //	that follows it (set_RT_present). The reopen inside UpgradeDepthToWrite is not the open the latch was
    //	armed for: it keeps every attachment's contents (LOAD) and leaves the latch for the next real open.
    const BOOL discard =
        (!m_reopening && (rt[0] || rt[1] || rt[2] || rt[3] || zb)) ? FrameLoopVK.TakeDiscardNextOpen() : FALSE;

    //	Outgoing targets become readable, incoming ones writable, with no scope open (which is exactly here),
    //	in one registry pass and one vkCmdPipelineBarrier2: retained attachments (in both the outgoing and
    //	incoming set) are excluded from the read-out half, and the same pass returns the format and shadow
    //	flag of every incoming attachment, so nothing below retakes the registry lock.
    //	Slot 4 is the depth view in both arrays.
    VkImageView outgoing[VK_RenderTargets::k_scope_slots] = {};
    for (u32 i = 0; i < 4; ++i)
        if (m_rt[i] && m_rt[i] != rt[0] && m_rt[i] != rt[1] && m_rt[i] != rt[2] && m_rt[i] != rt[3])
            outgoing[i] = m_rt[i];
    //	A depth run's target stays attached when the scope moves on; only
    //	FinishDepthRun hands it back.
    bool held = false;
    for (u32 i = 0; i < m_run_count; ++i)
        held = held || m_zb == m_run[i];
    if (m_zb && m_zb != zb && !held)
        outgoing[4] = m_zb;
    const VkImageView incoming[VK_RenderTargets::k_scope_slots] = {rt[0], rt[1], rt[2], rt[3], zb};
    //	Which bound slots open with a CLEAR load op (bit 4 the depth view), read
    //	by the load ops below.
    u32 clear_mask = 0;
    for (u32 i = 0; i < 4; ++i)
        if (rt[i] && (m_use_color_mask ? (0 != (m_color_clear_mask & (1u << i))) : !!m_clear_next))
            clear_mask |= 1u << i;
    if (zb && m_clear_depth_next)
        clear_mask |= 1u << 4;
    VK_RenderTargets::ScopeAttachment info[VK_RenderTargets::k_scope_slots];
    RenderTargetsVK.TransitionScope(cmd, outgoing, incoming, info, m_run_pending ? m_run : nullptr,
                                    m_run_pending ? m_run_count : 0, use);
    m_run_pending = FALSE;

    for (u32 i = 0; i < 4; ++i)
        m_rt[i] = rt[i];
    m_zb = zb;
    m_zb_read = zb && info[4].depth_read;
    for (u32 i = 0; i < VK_RenderTargets::k_scope_slots; ++i)
        m_bound[i] = info[i].image;

    //	Slot indices are preserved, never compacted: pColorAttachments[X] maps to fragment-shader Location X,
    //	so compacting a null slot 1 would land a shader's SV_Target2 write on physical index 1 and silently
    //	discard it (rain's velocity/mask write, phase_forward_begin, CRenderTarget). A hole is a valid
    //	VkRenderingAttachmentInfo with imageView = VK_NULL_HANDLE, core-legal without
    //	VK_EXT_dynamic_rendering_unused_attachments only because the pipeline side keeps the NULL-ness/format
    //	match exact: m_color_formats[hole] stays VK_FORMAT_UNDEFINED, vkDraw.cpp keys the PSO on all four
    //	per-index formats, and vkPipeline.cpp emits pColorAttachmentFormats[hole] = UNDEFINED (the 08910/08911
    //	family of draw-time VUIDs demands that pairing). The pipeline zeroes the write mask of an attachment
    //	the fragment shader never writes (VK_PipelineManager::Build; per-attachment masks need independentBlend,
    //	enabled at device init when offered), which covers a hole the shader does not export to. A shader that
    //	does declare that Location has an output this scope cannot consume, and the layer says so.
    VkRenderingAttachmentInfo color[4]{};
    m_color_count = 0;
    for (u32 i = 0; i < 4; ++i)
    {
        color[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        m_color_formats[i] = VK_FORMAT_UNDEFINED;
        if (!rt[i])
            continue;
        VkRenderingAttachmentInfo& a = color[i];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = rt[i];
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        //	LOAD by default: X-Ray clears explicitly when it wants to, and a
        //	scope switch mid-pass must never discard what the pass already drew.
        //	ClearNextOpen is how a phase asks for the one clear it does want.
        a.loadOp = (clear_mask & (1u << i))
                       ? VK_ATTACHMENT_LOAD_OP_CLEAR
                       : (discard ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD);
        a.clearValue.color = {{m_clear_value[0], m_clear_value[1], m_clear_value[2], m_clear_value[3]}};
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        m_color_formats[i] = info[i].format;
        m_color_count = i + 1; // highest occupied slot + 1; interior holes stay UNDEFINED/null
    }

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    m_depth_format = VK_FORMAT_UNDEFINED;
    m_depth_shadow_map = FALSE;
    m_open_depth_clear = FALSE;
    if (zb)
    {
        depth.imageView = zb;
        depth.imageLayout = m_zb_read ? info[4].layout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        //	Depth is cleared only when a phase asks for it specifically, never off the colour clear flag: a shared
        //	flag would wipe the depth buffer for a phase that only wanted a colour clear, discarding the scene
        //	depth the post-composite forward pass tests against (silently, since everything drawing there passes a
        //	1.0-cleared test anyway).
        depth.loadOp = (clear_mask & (1u << 4)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        m_open_depth_clear = m_clear_depth_next;
        //	Depth clears to 1.0 against a LESSEQUAL test; stencil starts at 0.
        depth.clearValue.depthStencil = {m_clear_depth_value, 0};
        //	A read-only depth attachment writes nothing, so it stores nothing (and the load is never a clear: a
        //	scope that clears depth opens writable).
        depth.storeOp = m_zb_read ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        m_depth_format = info[4].format;
        m_depth_shadow_map = info[4].shadow_map;
    }

    if (0 == m_color_count && VK_NULL_HANDLE == zb)
    {
        //	End() above already ran, so the scope is closed. An armed clear has
        //	nothing to land on here, and the next open (set_RT_present drives this
        //	shape en route to SetFrameTarget, which consumes no latch) would be an
        //	unrelated target, so drop it.
        if (HasArmedClear())
        {
            NoteDroppedClear(nullptr, "scope closed with nothing bound");
            ResetArmedClears();
            m_clear_armed_by = nullptr;
        }
        return; // nothing bound: leave the scope closed
    }

    m_extent = {width, height};
    //	Count the clear where it is consumed, not where it was armed (see ColorClearOpens in the header). Mask
    //	path: a clear is consumed the same way as the uniform latch: any requested slot fired this call, not
    //	that every slot did.
    if ((m_use_color_mask ? (0 != m_color_clear_mask) : !!m_clear_next) && m_color_count)
    {
        ++m_color_clear_opens;
        m_last_color_clear_view = color[0].imageView;
    }
    //	A scope that consumes no armed clear must not inherit whoever armed an earlier scope's: PassName()
    //	falls back to m_clear_armed_by while a scope is open and nothing else clears it.
    if (!(m_clear_next || m_clear_depth_next || m_use_color_mask))
        m_clear_armed_by = nullptr;

    //	Latch consumption: m_color_clear_mask holds which bound colour slots take a CLEAR load op at the next
    //	real open (bit i = slot i, valid only while m_use_color_mask is TRUE); like m_clear_next,
    //	m_clear_depth_next and the clear value, it is armed by a phase and spent here, at each open that binds
    //	something. The only other ways out are the drops above (nothing bound, frame ended) and a re-arm.
    ResetArmedClears();

    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, m_extent};
    //	VUID-VkRenderingInfo-viewMask-06069 needs this non-zero; the clamp at the top of Set() guarantees it
    //	and bounds it to what the bound views cover.
    ri.layerCount = m_layers;
    ri.colorAttachmentCount = m_color_count;
    ri.pColorAttachments = m_color_count ? color : nullptr;
    //	The stencil attachment reuses the depth one (same view and layout are required to match) except for a
    //	shadow map: its stencil aspect (present only when the device refused a depth-only
    //	format, see r5_d3dfmt_to_vk) is never sampled (the sampled view is depth-only), never tested against a
    //	prior value, and never read after the pass, so it is DONT_CARE both ways, which also drops the stencil
    //	clear a depth clear would carry. A depth-only shadow map (D32_SFLOAT) has no stencil aspect and gets no
    //	stencil attachment.
    const bool has_stencil = zb && vk_format_has_stencil(m_depth_format);
    VkRenderingAttachmentInfo stencil = depth;
    if (has_stencil && info[4].shadow_map)
    {
        stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        stencil.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    else if (m_zb_read)
    {
        //	Read-only depth, stencil still an attachment: the lighting passes write their markers into it.
        stencil.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    }
    ri.pDepthAttachment = zb ? &depth : nullptr;
    ri.pStencilAttachment = has_stencil ? &stencil : nullptr;

    SuspendExternalLabels(cmd);
    vkCmdBeginRendering(cmd, &ri);
    vkGpuProfiler::NoteRenderScope();
    m_open = TRUE;
    ++m_generation;
    ++m_opens;
    if (m_open_depth_clear)
    {
        m_last_depth_clear_frame = Device.dwFrame;
        m_last_depth_clear_opens = m_opens;
        m_last_depth_clear_who = m_clear_armed_by;
    }
    if (zb && !m_depth_shadow_map)
        ++(m_zb_read ? m_ro_read_opens : m_ro_write_opens);

    BeginPassLabel(cmd);
    ResumeExternalLabels(cmd);
    NoteDepthRoCensus();
}

//	The slot counting `label` in `table`, claimed on first use; null when the table is full.
u32* VK_RenderScope::RoSlot(RoPassCount* table, const char* label)
{
    for (u32 i = 0; i < k_ro_pass_slots; ++i)
    {
        if (0 == table[i].name[0])
        {
            strncpy_s(table[i].name, sizeof(table[i].name), label, _TRUNCATE);
            return &table[i].count;
        }
        if (0 == strcmp(table[i].name, label))
            return &table[i].count;
    }
    return nullptr;
}

void VK_RenderScope::LogDepthRoWrite(LPCSTR shader)
{
    if (!RenderDebug::Enabled())
        return;
    //	One line per distinct pass and draw shader, the first time it writes depth in a read-only scope.
    LPCSTR pass = PassName();
    char label[64];
    _snprintf_s(label, sizeof(label), _TRUNCATE, "%s/%s", pass ? pass : "?", shader ? shader : "?");
    u32* seen = RoSlot(m_ro_logged, label);
    if (!seen || *seen)
        return;
    *seen = 1;
    RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                "VK depth_ro: scope '%s' declared depth read-only, draw '%s' writes depth - reopened writable for the rest "
                "of the frame",
                pass ? pass : "?", shader ? shader : "?");
}

BOOL VK_RenderScope::UpgradeDepthToWrite(VkCommandBuffer cmd, LPCSTR shader)
{
    if (!m_open || !m_zb_read)
        return FALSE;
    if (HasArmedClear())
    {
        //	A clear load op cannot reopen into a writable scope without clearing this scope's live contents,
        //	so the scope stays read-only and the draw's depth write cannot be honoured. Throttled like the
        //	other depth_ro diagnostics.
        static u32 s_last_refused_ms = 0;
        if (RenderDebug::Enabled() && RenderDebug::Throttled(s_last_refused_ms, 5000))
        {
            LPCSTR pass = PassName();
            RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                        "VK depth_ro: scope '%s' is read-only and draw '%s' writes depth, but a clear armed by '%s' is "
                        "pending: no reopen, the depth write is lost",
                        pass ? pass : "?", shader ? shader : "?", m_clear_armed_by ? m_clear_armed_by : "?");
        }
        return FALSE;
    }

    LogDepthRoWrite(shader);

    const LPCSTR pass_name = m_pass_name;
    const LPCSTR armed_by = m_clear_armed_by;
    const VkImageView rt[4] = {m_rt[0], m_rt[1], m_rt[2], m_rt[3]};
    m_ro_denied_view = m_zb;
    m_ro_denied_frame = Device.dwFrame;
    //	End() inside Set clears the names; the label of the reopened scope still wants one.
    m_reopen_name = PassName();
    m_reopening = TRUE;
    Set(cmd, rt, m_zb, m_extent.width, m_extent.height, m_layers, VK_DepthUse::Write);
    m_reopening = FALSE;
    m_reopen_name = nullptr;
    m_pass_name = pass_name;
    m_clear_armed_by = armed_by;
    ++m_ro_upgrades;
    return TRUE;
}

void VK_RenderScope::NoteDepthRoCensus()
{
    static u32 s_last_report_ms = 0;
    if (!RenderDebug::Enabled() || !RenderDebug::Throttled(s_last_report_ms, 5000))
        return;

    const u32 frames = _max(1u, Device.dwFrame - m_ro_census_frame);
    const u32 barriers = RenderTargetsVK.DepthLayoutBarriers(TRUE);
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK depth_ro: scene depth opens read %u write %u | upgrades %u | depth layout barriers %.1f/frame",
                m_ro_read_opens, m_ro_write_opens, m_ro_upgrades, double(barriers) / double(frames));
    m_ro_read_opens = m_ro_write_opens = m_ro_upgrades = 0;
    m_ro_census_frame = Device.dwFrame;
}
