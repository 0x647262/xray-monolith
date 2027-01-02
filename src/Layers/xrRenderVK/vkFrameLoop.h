// vkFrameLoop.h: frame pacing, per-frame command recording, async present and
// the Set-0 fallback descriptor arena. Split from vkHW.h so edits here do not
// rebuild the precompiled header.

#pragma once

#include "vkHW.h"

struct VK_Set0Layout;

// Frame pacing and per-frame command recording. A timeline semaphore paces
// frames in flight (no fences, no queue waits); binary semaphores handle the
// WSI handoff (acquire -> submit -> present). The render backend records into
// cmd between BeginFrame and EndFrame.

class VK_FrameLoop
{
public:
    // Owns the per-slot command pools, semaphores and Set-0 pools of the one
    // process-wide FrameLoopVK, so it is not copyable.
    VK_FrameLoop() = default;
    VK_FrameLoop(const VK_FrameLoop&) = delete;
    VK_FrameLoop& operator=(const VK_FrameLoop&) = delete;

    //	One pool of the slot's set-0 arena, sized for exactly one fallback
    //	layout: descriptorCount = per-set count x max_sets for every type, so a
    //	pool can run out of SETS but never of descriptors of a type. `full` is set
    //	when an allocation failed with out-of-pool-memory and cleared when the
    //	slot is reset, so a full chunk is not probed again within the frame.
    struct Set0Chunk
    {
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE; // identity only; never dereferenced
        u32 max_sets = 0;
        bool full = false;
    };

    struct Frame
    {
        VkCommandPool pool = VK_NULL_HANDLE;
        // The command buffer every caller records into: current().cmd. Allocated once from `pool`; reset together
        // with it at the slot's BeginFrame.
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore acquire = VK_NULL_HANDLE; // binary, WSI image acquire
        u64 timeline_value = 0;               // completion value of this frame's submit
        //	Set-0 fallback pools of this slot. BeginFrame resets them
        //	(vkResetDescriptorPool) right after the slot's timeline wait, where
        //	vkResetCommandPool also runs, and keeps them, so steady state creates
        //	nothing. Empty until a fallback layout first draws.
        xr_vector<Set0Chunk> set0_chunks;
    };

    VkSemaphore timeline = VK_NULL_HANDLE;
    std::atomic<u64> timeline_next{0};  // render thread stores; workers stamp retirements via load
    std::atomic<u64> timeline_epoch{0}; // identity of the current timeline semaphore epoch
    Frame frames[R5_FRAMES_IN_FLIGHT];
    u32 frame_index = 0; // cycles 0..R5_FRAMES_IN_FLIGHT-1
    // Bumped by BeginFrame's vkBeginCommandBuffer.
    // A command buffer HANDLE does not identify a recording: the slot's buffer is
    // reset and re-begun each time it comes round, and Create() can hand back a
    // freed buffer's handle. Memos of "what this command buffer already holds"
    // (VK_DrawStateCache in vkDraw.cpp) key on this.
    u64 record_serial = 0;
    u32 image_index = 0; // acquired swapchain image, valid between Begin/EndFrame
    // Binary, per swapchain image: submit signals, present waits.
    xr_vector<VkSemaphore> render_done;
    // TRUE only between a successful BeginFrame and its EndFrame. EndFrame is a
    // no-op otherwise: image_index and the command buffer are stale.
    BOOL m_frame_valid = FALSE;
    // Armed (ArmRecreate) when the swapchain has to be rebuilt: acquire and
    // present results, a live rs_v_sync toggle, a lost surface, a restart asked
    // for while the window has no pixels, an upscaler or HDR10 setup that failed
    // and needs the targets rebuilt without it, or a failed vkEndCommandBuffer in
    // EndFrame. Destroy() sets it too, so a rebuild that fails after it is
    // retried. After a failed vkEndCommandBuffer the acquired image never got its
    // COLOR_ATTACHMENT->PRESENT_SRC barrier submitted, so nothing can legally
    // present it, and the slot's f.acquire is left signaled with no waiter.
    // Neither is fixable in place (an image is freed only by destroying its
    // swapchain; a binary semaphore is unsignaled only by recreating it). While
    // set, a presenting BeginFrame returns FALSE without touching the slot, and
    // CRenderDeviceRenderR5::EstablishFrame() recreates and retries. Stays set
    // across failed recreate attempts (e.g. a minimized window); only a
    // successful Create() or RebuildSwapchainSync() clears it.
    BOOL m_recreate_pending = FALSE;
    // Meaningful only while m_recreate_pending is set: TRUE when EVERY cause that
    // armed it is benign for the swapchain-only fast path (a live rs_v_sync
    // toggle, or VK_SUBOPTIMAL_KHR after a completed present): no stranded
    // acquire/present, no lost surface, no failed command buffer. Any other arm
    // (ArmRecreate(FALSE)) clears it, Destroy()/Create() reset it, and
    // RecreateSwapchainBracket consults it to decide whether to try
    // VK_HW::RebuildSwapchainSameShape before the full teardown/rebuild.
    BOOL m_recreate_swapchain_only = FALSE;
    // TRUE only from a fully successful Create() until the matching Destroy();
    // guards every slot's pool/cmd/acquire semaphore and the timeline semaphore,
    // as opposed to m_recreate_pending's narrower WSI-only damage. Destroy()
    // clears it unconditionally before tearing anything down, because a torn-down
    // slot is unsafe for an offscreen BeginFrame too. Checked first in
    // BeginFrame, before the m_recreate_pending gate.
    BOOL m_ready = FALSE;
    // Async present (default; -vksyncpresent opts out): vkQueuePresentKHR runs on a dedicated thread instead of at the
    // end of EndFrame (see PostAsyncPresent). The worker's state lives in vkFrameLoop.cpp.
    // Design after DXVK (https://github.com/doitsujin/dxvk, zlib/libpng license): dxvk_queue.cpp presents from its own
    // dxvk-submit thread so the application thread never blocks in vkQueuePresentKHR.
    struct PresentWorker;
    // Blocks until the worker is not running a present job (a finished job's
    // result stays for the render thread). For any thread about to wait the device
    // idle or touch the swapchain: vkQueuePresentKHR must not overlap
    // vkDeviceWaitIdle, vkDestroySwapchainKHR or a swapchain re-creation. No-op
    // without a worker. The caller must hold no lock the worker takes
    // (queue_guard).
    void WaitAsyncPresentIdle();
    // ---- Lazy frame-target open + DiscardNextOpen -------------------
    //
    // The frame target (the acquired swapchain view, or the offscreen final-frame
    // view) is not opened in BeginFrame. BeginFrame records the UNDEFINED ->
    // COLOR_ATTACHMENT_OPTIMAL barrier (swapchain; unconditional) and DEFERS the
    // frame's one clear: m_frame_open_pending stays TRUE until the first scope
    // open on that view, which takes the clear instead of LOAD. A normal frame's
    // first swapchain open is set_RT_present's SetFrameTarget after the
    // scene/combine passes, which avoids a full-screen clear + store pass up
    // front; menu/loading/UI-only frames still clear because their first draw (or,
    // failing that, EndFrame) opens the scope with the clear.
    //
    // Contract for consumers:
    //  - VK_RenderScope::SetFrameTarget MUST call TakePendingFrameClear(view,..)
    //    and, when it returns TRUE, open with CLEAR to that colour (the explicit
    //    `clear` argument is honoured too).
    //  - A draw that finds no scope open (VK_RenderScope::IsOpen() FALSE) must try
    //    OpenPendingFrameScope() before giving up: the pending frame scope is the
    //    scope open at frame start for every draw that never switched targets.
    //  - A reader of the frame image (output grade, screenshot mirror) runs after
    //    the composite pass drew into it, which consumed the pending clear; if it
    //    can run with nothing drawn, it must call OpenPendingFrameScope() (then
    //    RenderScopeVK.End) first.
    //  - EndFrame opens, clears and closes a still-pending frame target so the
    //    image is defined before PRESENT_SRC.
    BOOL FrameOpenPending() const
    {
        return m_frame_open_pending;
    }
    // Consumes the deferred clear when `view` is the frame's active view and
    // writes the clear colour. FALSE (outputs untouched) when nothing is pending
    // or `view` is another target.
    BOOL TakePendingFrameClear(VkImageView view, float& r, float& g, float& b)
    {
        if (!m_frame_open_pending || view != m_active_view)
            return FALSE;
        m_frame_open_pending = FALSE;
        r = m_pending_clear[0];
        g = m_pending_clear[1];
        b = m_pending_clear[2];
        return TRUE;
    }
    // Opens the pending frame scope (clear load op) when one is pending and the
    // frame is valid. TRUE iff it opened one. Render thread only.
    BOOL OpenPendingFrameScope();

    // One-shot: the NEXT scope open of a colour attachment records
    // LOAD_OP_DONT_CARE instead of LOAD_OP_LOAD, saving the read/clear on a pass
    // that overwrites every pixel; the barrier still leaves from the tracked
    // layout so the driver keeps compression metadata. The consumer is
    // VK_RenderScope::Set/SetFrameTarget via TakeDiscardNextOpen(); a latch nobody
    // consumed is dropped at EndFrame.
    // SAFE-USE LIST (misuse silently corrupts the frame): ONLY a pass that is
    // full-viewport (renderArea == the target, no scissor/sub-rect,
    // ScaleFactor == 1), has NO stencil test or dependence on the old contents,
    // is opaque (blend off / the shader replaces the destination) and writes 100%
    // of the pixels (no discard/clip, no coverage holes). Known-safe passes:
    // output grade, ssfx_ssr gloss, ssfx_ao blur 1-4, full-RT ssfx_bloom,
    // ssfx_copy, ssfx_prevpos, and ssfx_ao/il/ssr ONLY at ScaleFactor == 1.
    // NEVER: combine_1 (runs over sky/clouds with a stencil LESSEQUAL 0x01 test),
    // any ScaleFactor > 1 sub-viewport pass (w / ScaleFactor leaves the rest of
    // the target undefined), anything blended or stencilled.
    void DiscardNextOpen()
    {
        m_discard_next_open = TRUE;
    }
    BOOL TakeDiscardNextOpen()
    {
        const BOOL d = m_discard_next_open;
        m_discard_next_open = FALSE;
        return d;
    }

    // The view THIS frame's (lazily opened) frame scope targets: the acquired
    // swapchain view in presentation mode, or the offscreen_target argument in
    // suppressed mode. Consumers (set_RT_present, RenderToTarget, the screenshot
    // mirror, output grade, the menu/degrade reopen paths) read ActiveColorView()
    // rather than HWVK.swapchain_views[image_index], so a suppressed frame's
    // captures and reopens target the image the frame drew into.
    // VK_NULL_HANDLE outside BeginFrame/EndFrame, same validity window as
    // image_index.
    VkImageView m_active_view = VK_NULL_HANDLE;
    // Lazy-open state (see FrameOpenPending/TakePendingFrameClear). Render thread
    // only.
    BOOL m_frame_open_pending = FALSE;
    float m_pending_clear[3] = {0.f, 0.f, 0.f};
    BOOL m_discard_next_open = FALSE;
    // TRUE while m_active_view is the offscreen final-frame target rather than an
    // acquired swapchain image, i.e. this frame's presentation is suppressed
    // (CRenderDeviceRenderR5::EstablishFrame's IsSVPFrame()/isCamReady latch).
    // Gates every WSI-only step in BeginFrame/EndFrame (acquire, the
    // acquire-semaphore wait,
    // the render_done signal, the PRESENT_SRC barrier, vkQueuePresentKHR). An
    // offscreen frame still waits/resets its slot's timeline value, records
    // commands, uploads video, times GPU phases, flushes the constant ring and
    // signals the timeline semaphore like a presenting one.
    BOOL m_offscreen_active = FALSE;

    [[nodiscard]] BOOL Create();
    void Destroy(); // waits device idle; teardown only
    // Arms m_recreate_pending. swapchain_only = TRUE only for causes the
    // swapchain-only fast path may handle; FALSE for everything else. Combines
    // with an already-pending arm: the fast path stays allowed only if every arm
    // since the last Create() allowed it.
    void ArmRecreate(BOOL swapchain_only)
    {
        m_recreate_swapchain_only = swapchain_only && (!m_recreate_pending || m_recreate_swapchain_only);
        m_recreate_pending = TRUE;
    }
    // Swapchain-only counterpart of Destroy()+Create(): keeps the timeline,
    // command pools and timeline_epoch, replaces render_done (sized to the new
    // swapchain's image count) and each slot's acquire semaphore, and clears
    // m_recreate_pending. Preconditions: device idle, no frame open, swapchain
    // just replaced by a same-shape rebuild. FALSE leaves everything unchanged.
    [[nodiscard]] BOOL RebuildSwapchainSync();
    // Waits this slot's previous submit, begins cmd and arms the frame target's
    // DEFERRED open with (r,g,b) as its clear (see the lazy-open block above).
    // offscreen_target == VK_NULL_HANDLE acquires a swapchain image and targets
    // it; a registered view skips acquire and targets that view (see
    // m_offscreen_active for what else that suppresses). Checked against m_ready
    // first: unsafe in either mode while the slot is torn down. FALSE on
    // swapchain out-of-date, or on a pending recreate left by the previous
    // EndFrame's vkEndCommandBuffer failure: recreate the swapchain and retry.
    // m_recreate_pending gates presentation mode only and does not block an
    // offscreen frame from recording and submitting. Most causes are WSI damage
    // such a frame never touches; a rebuild asked for by a setting (see the flag)
    // waits for the next presenting frame too, so an offscreen frame can still
    // render on the old targets first.
    BOOL BeginFrame(float r, float g, float b, VkImageView offscreen_target = VK_NULL_HANDLE);
    // Blocks until the GPU has finished the submit that last used the slot the
    // next BeginFrame takes: the wait BeginFrame would otherwise do after the
    // frame has read its input. Only a head start. BeginFrame still waits, because
    // it resets the slot's pools and not every frame comes through here. Render
    // thread, outside BeginFrame/EndFrame.
    void WaitNextSlot();
    // Closes the rendering scope; submits with sync2 and signals the frame
    // timeline in both modes. Presentation mode additionally waits the acquire
    // semaphore, signals render_done and presents, all skipped in offscreen mode
    // (see m_offscreen_active). With the async present worker (the default) the
    // present is handed to the worker and its result is applied by the next
    // BeginFrame.
    BOOL EndFrame();

    // The view/image this frame's scope is open on (see m_active_view). Guarded
    // on m_frame_valid, not just m_active_view != VK_NULL_HANDLE: the
    // top-of-EndFrame early return (frame never began) and vkQueueSubmit2's
    // r5_wsi_fatal path (terminates the process) never reach the tail that clears
    // m_active_view, so m_frame_valid is the one flag every invalid state clears.
    // ActiveColorImage() is out-of-line (vkFrameLoop.cpp): the offscreen case
    // resolves through RenderTargetsVK, and this header does not include
    // vkRenderTarget.h.
    VkImageView ActiveColorView() const
    {
        return m_frame_valid ? m_active_view : VK_NULL_HANDLE;
    }
    VkImage ActiveColorImage();

    // Allocates one Set-0 descriptor set for the CURRENT frame slot from its
    // per-layout pool chain: tries the slot's non-full chunks for this layout and,
    // when they are out of sets, creates one more (twice the previous size,
    // capped) and keeps it in the slot's list, so a draw is never dropped for
    // exhaustion. VK_NULL_HANDLE only when the driver fails (pool creation or an
    // allocation error other than pool exhaustion): logged once and noted as a
    // hard failure; the caller drops that draw/dispatch. The set is valid until
    // the slot's next BeginFrame: write it fully before binding and never update
    // it afterwards. Render thread only.
    VkDescriptorSet AllocSet0(const VK_Set0Layout& layout);

    // Destroys every slot's Set-0 pools. The caller guarantees the device is idle
    // (VK_PipelineManager::Invalidate: level unload, which also
    // retires the layouts the pools were sized for); DestroyResources does the
    // same. Idempotent.
    void DestroySet0Pools();

    // Monotonic since process start.
    u32 set0_pool_creates = 0; // pools created (first per layout and slot, and every grow)

private:
    void DestroyResources();
    // Forgets the frame in progress: no valid frame or active view, no pending clear, no one-shot discard.
    void ResetFrameState()
    {
        m_frame_valid = FALSE;
        m_active_view = VK_NULL_HANDLE;
        m_offscreen_active = FALSE;
        m_frame_open_pending = FALSE;
        m_discard_next_open = FALSE;
    }
    // Render thread. Waits for the outstanding present job (if any) and applies its VkResult.
    void CompleteAsyncPresent();
    // Render thread. Hands the frame's present to the worker; queue_guard must be released.
    void PostAsyncPresent();
    // Render thread. Classifies one present's VkResult and arms the recovery flags; shared by the synchronous
    // present and the sync point of the asynchronous one. acquire_suboptimal: the frame's acquire reported
    // SUBOPTIMAL.
    void HandlePresentResult(VkResult res, bool acquire_suboptimal);
    // Starts or stops the worker thread. StartPresentWorker starts it unless -vksyncpresent was given, and logs
    // that it stays off.
    void StartPresentWorker();
    void StopPresentWorker();
    // Created in Create(), joined in Destroy(). Replaced only while loader threads are stopped (a recreate or
    // teardown), so WaitAsyncPresentIdle reads it without a lock.
    PresentWorker* m_present = nullptr;
    // A job was posted and its result has not been applied yet. Render thread only.
    bool m_present_outstanding = false;

public:
    Frame& current()
    {
        return frames[frame_index];
    }
};

extern VK_FrameLoop FrameLoopVK;
