// vkRenderScope.h : VK_RenderScope, the one open vkCmdBeginRendering scope. vkRenderTarget.h includes this
// header, so including either one gives both classes.

#pragma once

#include "vkRenderTarget.h"

// ---------------------------------------------------------------------------
// The one open rendering scope. The frame loop's pending frame-target scope opens on the first draw that
// has no scope (FrameLoopVK.OpenPendingFrameScope); u_setrt replaces it and EndFrame closes whatever is
// current.
// ---------------------------------------------------------------------------
class VK_RenderScope
{
public:
    // Ends the open scope (if any), transitions the outgoing targets to shader-read and the incoming ones to
    // attachment, then opens the new scope. Passing all-null closes the scope and leaves none open.
    // `layers` is how many layers of the bound attachments this scope renders into: the depth of a Create3D
    // volume whose slices a geometry shader routes with SV_RenderTargetArrayIndex, 1 for every 2D target. It
    // is clamped to what the bound views cover (VUID-VkRenderingInfo-viewMask-10859) and is part of the
    // same-attachment-set early-out, so changing only the layer count still restarts the scope.
    // `zb_use` is what the scene depth is wanted for; Read takes effect only for the target
    // VK_RenderTargets::EnableDepthReadRest opted in (see vkDepthLayoutPlan.h), only when no depth clear is
    // armed, and not after UpgradeDepthToWrite denied this view for the frame. A change of the effective use
    // restarts the scope, like any other change of the attachment set.
    void Set(VkCommandBuffer cmd, VkImageView const rt[4], VkImageView zb, u32 width, u32 height,
             u32 layers = 1, VK_DepthUse zb_use = VK_DepthUse::Write);

    // TRUE while the open scope binds its depth read-only: a draw there that writes depth must first call
    // UpgradeDepthToWrite, and EmitDynamicState masks the write when that refuses.
    BOOL DepthReadOnly() const
    {
        return m_open && m_zb_read;
    }

    // TRUE when the open scope has `image` bound as a target: D3D11 unbinds a view of a bound target, so a draw
    // sampling it reads zero. Bound depth is sampleable only while the scope really binds it read-only, whatever the
    // pass asked for: after UpgradeDepthToWrite, or for a target without read-only rest, it is a writable
    // attachment and a descriptor would name the wrong layout. Asked for every image binding of every draw.
    BOOL BlocksSampling(VkImage image) const
    {
        if (!m_open || VK_NULL_HANDLE == image)
            return FALSE;
        return image == m_bound[0] || image == m_bound[1] || image == m_bound[2] || image == m_bound[3] ||
               (image == m_bound[4] && !m_zb_read);
    }

    // Reopens the open read-only scope on the same attachments with depth writable, every attachment loaded,
    // and denies read-only depth on that view for the rest of the frame (later Read requests resolve to Write,
    // so a wrong declaration costs one reopen per frame, not one per scope). Pass names and the scope label
    // carry over. `shader` names the draw for the log. FALSE (nothing recorded) when no read-only scope is
    // open or a clear is armed; the write must then be masked.
    BOOL UpgradeDepthToWrite(VkCommandBuffer cmd, LPCSTR shader);

    // The frame's default single-attachment scope: either the acquired swapchain image (presentation mode) or
    // the registered offscreen final-frame target (VK_FrameLoop's suppressed mode). Both go through the same
    // path rather than a WSI branch per consumer, since VK_RenderTargets::FormatOf()/ExtentOf() fall back
    // correctly for an unregistered (swapchain) view and Transition() then records only the attachment-reuse
    // barrier. It goes through here rather than a bare vkCmdBeginRendering in the frame loop so a later
    // u_setrt can End() it: two owners of the scope would nest, which is invalid.
    void SetFrameTarget(VkCommandBuffer cmd, VkImageView view, VkExtent2D extent,
                        float r, float g, float b, BOOL clear = TRUE);

    void End(VkCommandBuffer cmd);

    // A depth run: several depth-only scopes opened back to back, each on its own target and each opened with
    // a CLEAR over the whole image, with no reader of any of those targets until the run is over (the sun
    // cascades). ArmDepthRun names the targets (`count` <= VK_RenderTargets::k_run_max). The next real scope
    // open moves all of them to attachment layout in the same barrier as its own transitions; from then on a
    // scope switch away from one of them records no outgoing transition, so the targets rest in attachment
    // layout between their scopes. FinishDepthRun ends the open scope and moves every run target still
    // attached to shader-read in one barrier (whether or not a scope opened it); the caller must
    // RCache.invalidate_RT() afterwards, since the raw End bypasses RCache (see CopyColor). No run is active
    // before ArmDepthRun or after FinishDepthRun, so everything outside the pair sees the usual per-switch
    // transitions. The caller guarantees no draw between the two samples a run target, and that every target
    // is cleared in full by the first scope that opens it.
    void ArmDepthRun(const VkImageView* views, u32 count);
    void FinishDepthRun(VkCommandBuffer cmd);

    // Makes the next Set open its COLOUR attachments with a clear load op instead of LOAD. One-shot: the
    // scene phase asks for it once a frame, and a scope switch inside that phase must not wipe what the phase
    // already drew. The colour is normally black; a non-zero one is a diagnostic, so "the pass wrote nothing"
    // can be told from "the pass wrote black". Depth is not cleared by this; ask for that explicitly below,
    // since a shared flag would make a phase wanting a colour clear silently discard the depth buffer.
    // `who` names the call site arming the latch: m_clear_armed_by and the dropped-latch report need it, and
    // a caller that omits it fails to compile instead of mis-attributing a leaked clear. Every caller passes
    // a short literal describing its phase, e.g. "scene begin".
    //
    // A latch belongs to the next scope open that binds something, in the frame it was armed: the arm cannot
    // name its views, because callers stage the targets either before or after arming. One that never opens
    // (the pass drew nothing, or the next Set binds nothing) is dropped rather than left to clear an
    // unrelated target later (see Set()).
    void ClearNextOpen(LPCSTR who, float v = 0.f)
    {
        //	A second arm over a still-unconsumed one replaces the first arm's
        //	colour and its intended consumer. A per-slot mask armed earlier is replaced too: the open prefers
        //	the mask, so leaving it would silently override this uniform clear.
        if (m_clear_next || m_use_color_mask)
            NoteDroppedClear(who, "re-armed before it opened");
        m_use_color_mask = FALSE;
        m_color_clear_mask = 0;
        m_clear_next = TRUE;
        NoteArmed(who);
        m_clear_value[0] = m_clear_value[1] = m_clear_value[2] = m_clear_value[3] = v;
    }

    //	Per-channel form: R4's distortion-mask clear is {127/255, 127/255, 0, 127/255}; blue must be 0 or the
    //	haze term in combine_2 (mask.z) lerps the whole frame toward bloom, which the broadcast overload cannot
    //	express.
    void ClearNextOpen(LPCSTR who, float r, float g, float b, float a)
    {
        if (m_clear_next || m_use_color_mask)
            NoteDroppedClear(who, "re-armed before it opened");
        m_use_color_mask = FALSE;
        m_color_clear_mask = 0;
        m_clear_next = TRUE;
        NoteArmed(who);
        m_clear_value[0] = r;
        m_clear_value[1] = g;
        m_clear_value[2] = b;
        m_clear_value[3] = a;
    }

    // Per-slot colour clear override for the next Set(), for a caller whose single scope open must CLEAR some
    // colour slots and LOAD others (the uniform latch above cannot express that split). Depth is untouched;
    // ClearDepthNextOpen governs it separately. One-shot like ClearNextOpen, consumed (or dropped) by the
    // next Set(). Like every armed clear (see HasArmedClear) it forces that Set() past the same-attachment
    // early-out. `mask` bit i set = slot i clears to (0,0,0,0) if bound; clear bit = LOAD.
    void ClearColorSlotsNextOpen(LPCSTR who, u32 mask)
    {
        if (m_clear_next || m_use_color_mask)
            NoteDroppedClear(who, "re-armed before it opened");
        m_use_color_mask = TRUE;
        m_color_clear_mask = mask;
        NoteArmed(who);
        m_clear_value[0] = m_clear_value[1] = m_clear_value[2] = m_clear_value[3] = 0.f;
    }

    // Depth-only counterpart, for a phase that genuinely wants the depth buffer
    // reset at scope open. Separate because the overwhelming majority of phases
    // want their colour target cleared and the scene depth left alone.
    // `value` is the depth the next open clears to; 1.0 (the default) is what every phase wants but
    // the shader bus hidden-object depth, which starts at 0 ("the near plane elsewhere"). One-shot,
    // consumed and reset to 1.0 with the clear itself.
    void ClearDepthNextOpen(LPCSTR who, float value = 1.f)
    {
        m_clear_depth_next = TRUE;
        m_clear_depth_value = value;
        NoteArmed(who);
    }

    //	True while any clear (uniform colour, depth, or per-slot mask) is armed
    //	and not yet consumed by an open. CBackend::ApplyRTandZB reads it: a clear
    //	is a load op, so rebinding the set that is already open must still reach
    //	Set() for the clear to land on the target the caller named.
    BOOL HasArmedClear() const
    {
        return m_clear_next || m_clear_depth_next || m_use_color_mask;
    }

    BOOL IsOpen() const
    {
        return m_open;
    }

    //	Debug accounting: how many times a COLOUR clear has been consumed by a scope open, and which view took
    //	the last one. A clear is armed by name but consumed by whichever scope opens next, so "who armed it"
    //	and "who received it" can differ; that mismatch is the shape of every latch bug seen here, and counting
    //	the consumption is the only way to observe it from outside.
    u32 ColorClearOpens() const
    {
        return m_color_clear_opens;
    }
    VkImageView LastColorClearView() const
    {
        return m_last_color_clear_view;
    }

    //	Which view slot i is currently rendering into. A draw goes wherever the scope is bound when it opens,
    //	not necessarily what the caller last staged, so only this answers "did the draw land in the target the
    //	caller meant".
    VkImageView ColorView(u32 i) const
    {
        return (i < 4) ? m_rt[i] : VK_NULL_HANDLE;
    }

    // What the PSO key needs: the formats the current scope was begun with.
    u32 ColorCount() const
    {
        return m_color_count;
    }
    VkFormat ColorFormat(u32 i) const
    {
        return (i < 4) ? m_color_formats[i] : VK_FORMAT_UNDEFINED;
    }
    VkFormat DepthFormat() const
    {
        return m_depth_format;
    }
    // The open (or last open) scope's depth attachment view, VK_NULL_HANDLE for none.
    VkImageView DepthView() const
    {
        return m_zb;
    }
    // Depth/stencil clear provenance for the debug occlusion flip report (CRender::occq_apply_harvest):
    // whether the current scope opened with a CLEAR depth load op (stencil shares the depth attachment's load
    // op, except for a shadow map), and the last scope open that cleared depth: the engine frame, the opens
    // counter (Opens() - LastDepthClearOpens() = scope opens since, all of which LOADed) and who last armed a
    // clear by then (a later ClearNextOpen can have renamed the armer, so read it as "who armed last", not
    // proof of who armed depth). Plain stores at scope open; nothing reads them in a normal run.
    BOOL OpenedWithDepthClear() const
    {
        return m_open_depth_clear;
    }
    u32 LastDepthClearFrame() const
    {
        return m_last_depth_clear_frame;
    }
    u32 LastDepthClearOpens() const
    {
        return m_last_depth_clear_opens;
    }
    LPCSTR LastDepthClearWho() const
    {
        return m_last_depth_clear_who;
    }
    // TRUE when the scope's depth attachment carries a stencil plane that holds
    // defined contents: false for none, for depth-only formats such as a
    // D32_SFLOAT shadow map, and for a shadow map on the D32_SFLOAT_S8_UINT
    // fallback, whose stencil opens DONT_CARE and must never be tested.
    BOOL DepthHasStencil() const;
    VkExtent2D Extent() const
    {
        return m_extent;
    }

    // The sample count of every scope's attachments, for VK_PipelineKey::samples: this registry creates
    // single-sample targets only.
    VkSampleCountFlagBits Samples() const
    {
        return VK_SAMPLE_COUNT_1_BIT;
    }

    // Forgets the open scope without recording anything, for the frame loop around a device wait-idle and
    // command buffer teardown (RecreateSwapchainBracket). m_label_open is dropped here, not closed, which is
    // why this takes no VkCommandBuffer: the caller then tears down every frame slot's command buffer, and
    // the only route back to a submit is VK_FrameLoop::BeginFrame, whose first act is vkResetCommandPool, so
    // the vkCmdBeginDebugUtilsLabelEXT this flag stands for is discarded and never submitted. Recording the
    // matching end into the fresh buffer would be an end with no begin
    // (VUID-vkCmdEndDebugUtilsLabelEXT-commandBuffer-01912). The external label stack is dropped for the same
    // reason: those labels were recorded into buffers that no longer exist.
    void Invalidate()
    {
        m_open = FALSE;
        m_zb_read = FALSE;
        m_ro_denied_view = VK_NULL_HANDLE;
        //	The targets may be destroyed next, and the allocator may hand their handle values out again.
        for (u32 i = 0; i < 4; ++i)
        {
            m_rt[i] = VK_NULL_HANDLE;
            m_color_formats[i] = VK_FORMAT_UNDEFINED;
        }
        m_zb = VK_NULL_HANDLE;
        m_depth_format = VK_FORMAT_UNDEFINED;
        for (VkImage& image : m_bound)
            image = VK_NULL_HANDLE;
        m_color_count = 0;
        ++m_generation;
        m_label_open = FALSE;
        m_run_count = 0;
        m_run_pending = FALSE;
        m_ext_count = 0;
        m_ext_overflow = 0;
    }

    // A caller-owned debug label region (RENDER_SCOPE) that must stay open across scope opens and closes.
    // Vulkan forbids a label begun outside a rendering scope from ending inside it and vice versa
    // (VUID-vkCmdEndDebugUtilsLabelEXT-commandBuffer-01914), so while the label is live this class ends it
    // right before every vkCmdBeginRendering and vkCmdEndRendering and begins it again on the far side. The
    // result is one region per scope, shown by RenderDoc as a collapsible group on both sides of every pass
    // boundary.
    //
    // Push and Pop must pair LIFO. Push is a no-op for the GPU when markers or VK_EXT_debug_utils are
    // unavailable or `cmd` is null, but still takes a stack slot so Pop stays symmetric. A label must end on
    // the buffer it began on: Pop on another buffer (the frame ended inside the region) only discards the
    // slot.
    void PushExternalLabel(VkCommandBuffer cmd, LPCSTR name);
    void PopExternalLabel(VkCommandBuffer cmd);
    // Frame end, after the last End: closes every external label still open on `cmd` and empties the stack, so
    // a RENDER_SCOPE that was never popped cannot leak into the next frame's command buffer.
    void EndFrame(VkCommandBuffer cmd);

    // Bumped every time a scope opens or closes. The draw path's dynamic-state inputs (R5_DynInputs,
    // vkDraw.cpp) carry it, so a scope switch made anywhere (including the End+SetFrameTarget pair the render
    // target drives for the PDA) re-records the dynamic state on the next draw. The draw memo itself survives
    // a scope change; only a new command buffer drops it.
    u32 Generation() const
    {
        return m_generation;
    }

    // Total scope opens this run - bumped at both
    // vkCmdBeginRendering sites (Set and SetFrameTarget). Never reset.
    u32 Opens() const
    {
        return m_opens;
    }

    // Names the pass about to open a scope, for its debug label and the draw
    // diagnostics. Optional: most call sites already pass a name to
    // ClearNextOpen/ClearDepthNextOpen, which PassName() falls back to.
    void SetPassName(LPCSTR name)
    {
        m_pass_name = name;
    }

    // The identity of the pass currently running, for draw/dispatch-time diagnostics that attribute a fault
    // to one. m_pass_name is live whenever non-null: End() nulls it at every scope close, so a non-null value
    // outside a scope can only have been set by the phase now running. m_clear_armed_by is not: it is reset
    // when a scope opens without an armed clear, not when one closes, so it may only speak for a scope that is
    // open. Outside one it can name an earlier pass, and a compute dispatch reaches
    // this having just closed the graphics scope it interrupted (vk_submit_dispatch), so honouring it there
    // would label every compute fault with the wrong pass. Null means "no live identity".
    LPCSTR PassName() const
    {
        return m_pass_name ? m_pass_name : (m_open ? m_clear_armed_by : nullptr);
    }

private:
    // Opens the debug-utils label region (and the -gpu_breadcrumbs marker) for
    // the scope just begun, named by SetPassName's override or else the
    // clear-armer's name. No name, no region.
    void BeginPassLabel(VkCommandBuffer cmd);

    // Ends every external label open on `cmd`, innermost first / begins them
    // again outermost first. Called around vkCmdBeginRendering and
    // vkCmdEndRendering, the only two places the inside/outside state flips.
    void SuspendExternalLabels(VkCommandBuffer cmd);
    void ResumeExternalLabels(VkCommandBuffer cmd);

    static constexpr u32 k_external_labels = 16;
    struct ExternalLabel
    {
        char name[64];
        // Buffer the label is recorded on; null for a slot that never
        // reached the GPU, which makes every Suspend/Resume/Pop skip it.
        VkCommandBuffer cmd;
        // TRUE exactly while the label is begun on `cmd` and not yet ended.
        BOOL open;
    };
    ExternalLabel m_ext[k_external_labels] = {};
    u32 m_ext_count = 0;
    // Pushes past the capacity: counted so their Pops unwind without
    // touching the slots below.
    u32 m_ext_overflow = 0;

    VkImageView m_rt[4] = {};
    VkImageView m_zb = VK_NULL_HANDLE;
    //	The open scope's depth is bound in the read-only layout (the effective use). Reset by every Set and by
    //	SetFrameTarget.
    BOOL m_zb_read = FALSE;
    //	The open scope's attachment images (slot 4 the depth one). See BlocksSampling.
    VkImage m_bound[VK_RenderTargets::k_scope_slots] = {};
    //	The view UpgradeDepthToWrite denied read-only depth, and the frame it holds for.
    VkImageView m_ro_denied_view = VK_NULL_HANDLE;
    u32 m_ro_denied_frame = 0;
    //	Pass name the reopen inside UpgradeDepthToWrite hands to BeginPassLabel, which End() just cleared.
    LPCSTR m_reopen_name = nullptr;
    //	TRUE while that reopen runs inside Set(): it is not a scope open a DiscardNextOpen latch was armed for.
    BOOL m_reopening = FALSE;
    //	-vkdebug census of the read-only depth rest.
    //	Counts keyed by "pass/shader" labels: a copy, because a shader name does not outlive its shader.
    static constexpr u32 k_ro_pass_slots = 32;
    struct RoPassCount
    {
        char name[64];
        u32 count;
    };
    RoPassCount m_ro_logged[k_ro_pass_slots] = {};
    static u32* RoSlot(RoPassCount* table, const char* label);
    u32 m_ro_read_opens = 0;
    u32 m_ro_write_opens = 0;
    u32 m_ro_upgrades = 0;
    u32 m_ro_census_frame = 0;
    // Prints the census line, at most every few seconds, and starts the next window.
    void NoteDepthRoCensus();
    // -vkdebug: names the first draw of each pass that writes depth in a scope declared read-only.
    void LogDepthRoWrite(LPCSTR shader);
    //	ArmDepthRun's targets; m_run_pending until the open that transitions them.
    VkImageView m_run[VK_RenderTargets::k_run_max] = {};
    u32 m_run_count = 0;
    BOOL m_run_pending = FALSE;
    VkFormat m_color_formats[4] = {};
    VkFormat m_depth_format = VK_FORMAT_UNDEFINED;
    //	TRUE while the open scope's depth target is a shadow map: its stencil
    //	plane (present only on the D32_SFLOAT_S8_UINT fallback) opens
    //	DONT_CARE, so nothing may stencil-test against it - see DepthHasStencil.
    BOOL m_depth_shadow_map = FALSE;
    u32 m_color_count = 0;
    VkExtent2D m_extent{};
    //	The layer count the currently open scope was begun with, after Set's
    //	clamp - part of the same-attachment-set identity, so a caller that
    //	rebinds the same targets with a different layer count still gets a
    //	scope restart. 1 for every scope a 2D-only pass opens.
    u32 m_layers = 1;
    BOOL m_open = FALSE;
    // TRUE exactly while a vkCmdBeginDebugUtilsLabelEXT region recorded at
    // this scope's open is still unclosed. Separate from m_open because the
    // region only exists when VK_EXT_debug_utils resolved, and because its
    // close must never be re-gated on availability - an unbalanced region is
    // a validation error of its own.
    BOOL m_label_open = FALSE;
    BOOL m_clear_next = FALSE;
    u32 m_color_clear_opens = 0;
    VkImageView m_last_color_clear_view = VK_NULL_HANDLE;
    BOOL m_clear_depth_next = FALSE;
    float m_clear_depth_value = 1.f;
    BOOL m_open_depth_clear = FALSE;
    u32 m_last_depth_clear_frame = 0;
    u32 m_last_depth_clear_opens = 0;
    LPCSTR m_last_depth_clear_who = nullptr;
    BOOL m_use_color_mask = FALSE;
    u32 m_color_clear_mask = 0;
    u32 m_generation = 0;
    float m_clear_value[4] = {};

    u32 m_opens = 0;
    LPCSTR m_clear_armed_by = nullptr;
    u32 m_armed_frame = 0; // Device.dwFrame of the last arm; an armed clear never outlives its frame

    // Arm-side bookkeeping shared by the four Clear*NextOpen entry points.
    void NoteArmed(LPCSTR who);
    // -vkdebug report for a latch discarded without opening; `by` is the call
    // that replaced it (or the next scope), m_clear_armed_by still names the arm.
    void NoteDroppedClear(LPCSTR by, LPCSTR why);
    // Clears every armed load op and its value; the latch is spent or dropped.
    void ResetArmedClears();

    LPCSTR m_pass_name = nullptr;
};

extern VK_RenderScope RenderScopeVK;

// The spot shadow atlas pass opens one depth scope per pack of spot lights. This gives each pack its own
// literal scope name so a validation message or breadcrumb inside the scope names the pack:
// CRenderTarget::phase_spot_atlas_begin calls RenderScopeVK.SetPassName(VK_SpotSmapSlotName(pack))
// before opening it. The table is fixed at 8 so it does not need r5.h; a pack past 8 falls back to the
// shared name.
LPCSTR VK_SpotSmapSlotName(u32 slot0based);
