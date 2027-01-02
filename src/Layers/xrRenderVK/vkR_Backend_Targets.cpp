// vkR_Backend_Targets.cpp : out-of-line CBackend render-target methods that
// touch FrameLoopVK, kept out of vkR_Backend_Runtime.h so edits to
// vkFrameLoop.h do not rebuild the precompiled header.

#include "stdafx.h"
#include "vkDrawTimer.h"
#include "vkFrameLoop.h"
#include "vkRenderTarget.h"

void CBackend::set_RT_present()
{
    if (!FrameLoopVK.m_frame_valid)
        return;

    //	Drop the target binding first so a later set_RT still sees a change, then let ApplyRTandZB close the
    //	scope: that transitions the targets just written to shader-read, which the composite pass is about
    //	to sample.
    for (u32 i = 0; i < 4; ++i)
        set_RT(nullptr, i);
    set_ZB(nullptr);
    ApplyRTandZB();

    VK_FrameLoop::Frame& f = FrameLoopVK.current();
    //	No clear of its own: whatever already drew this frame stays. The frame's one clear is DEFERRED by
    //	BeginFrame (lazy open) until the first scope open on the frame target; SetFrameTarget resolves that
    //	pending clear against any armed DiscardNextOpen latch, and otherwise reopens LOAD.
    //	ActiveColorView() rather than a direct swapchain read: on a presentation-suppressed (SVP) frame it
    //	is the offscreen final-frame target, and the return to the frame's base target must land on the
    //	image the frame is recording into.
    const VkImageView frame_view = FrameLoopVK.ActiveColorView();
    RenderScopeVK.SetFrameTarget(f.cmd, frame_view, RenderTargetsVK.ExtentOf(frame_view), 0.f, 0.f, 0.f, FALSE);
}

void CBackend::ApplyRTandZB_VK()
{
    if (!FrameLoopVK.m_frame_valid)
        return;
    R5_DRAW_MARK(Front);

    // With dynamic rendering the attachment set *is* the rendering scope, so a target change is a scope
    // restart, and the only legal place to move the outgoing targets to shader-read and the incoming ones
    // to attachment layout. VK_RenderScope::Set does both, and no-ops when the set is unchanged and no
    // clear is armed (passes usually rebind what is already there).
    VkImageView views[4] =
        {
            (VkImageView)pRT[0], (VkImageView)pRT[1], (VkImageView)pRT[2], (VkImageView)pRT[3]};

    //	Extent follows the first bound target, never a hardcoded swapchain size: a shadow map would
    //	otherwise render into the top-left corner of a swapchain-sized area, and a target smaller than the
    //	swapchain would put renderArea outside the image. Colour first, falling back to depth for a pass
    //	that binds none.
    VkImageView extent_src = VK_NULL_HANDLE;
    for (int i = 0; i < 4 && VK_NULL_HANDLE == extent_src; ++i)
        extent_src = views[i];
    if (VK_NULL_HANDLE == extent_src)
        extent_src = (VkImageView)pZB; // depth-only pass binds no colour

    VkExtent2D e = RenderTargetsVK.ExtentOf(extent_src);
    //	renderArea must fit every attachment, not just the first colour (VUID-VkRenderingInfo-pNext-06079
    //	family), so it is clamped to the depth target too. The live mismatch is the no-bloom fallback under
    //	borderless render-scale: swapchain colour at monitor size, rt_Depth at the vid_mode.
    if (pZB && extent_src != (VkImageView)pZB)
    {
        const VkExtent2D ze = RenderTargetsVK.ExtentOf((VkImageView)pZB);
        if (ze.width && ze.height)
        {
            e.width = _min(e.width, ze.width);
            e.height = _min(e.height, ze.height);
        }
    }
    const u32 w = e.width;
    const u32 h = e.height;

    //	The staged layer count travels with the target set, so the scope's same-set early-out sees a
    //	layer-only change and restarts.
    RenderScopeVK.Set(FrameLoopVK.current().cmd, views, (VkImageView)pZB, w, h, m_rt_layers,
                      m_zb_read ? VK_DepthUse::Read : VK_DepthUse::Write);
    R5_DRAW_MARK(State);
}
