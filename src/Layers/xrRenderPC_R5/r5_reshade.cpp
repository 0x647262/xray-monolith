// Contract in r5_reshade.h.

#include "stdafx.h"
#include "r5_reshade.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_rt_ops.h"
#include "../xrRenderVK/vkDraw.h" // vk_draw_state_invalidate
#include "../xrRenderVK/vkReShade.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../../ReShadeCompat/reshade_compat.h"

namespace
{
    //	The scene depth, which ReShade's depth add-on picks for its effects while the render size is above about 54% of the
    //	output. Below that its default size test refuses this image; its "Multiples of resolution" setting accepts it again.
    VkImageView scene_depth()
    {
        const CRenderTarget* const T = RImplementation.Target;
        return T && T->rt_Depth ? (VkImageView)T->rt_Depth->pZRT : VK_NULL_HANDLE;
    }

    class ReShadeHost final : public ReShadeVulkanHost
    {
    public:
        //	Skipped on a frame that is not presented (a scope camera's): ReShade counts frames by presents, so effects
        //	drawn there would use up the next presented frame's turn.
        void render_effects() override
        {
            if (!FrameLoopVK.m_frame_valid || FrameLoopVK.m_offscreen_active)
                return;
            const VkImage image = FrameLoopVK.ActiveColorImage();
            if (!m_pass.Prepare(FrameLoopVK.record_serial, image))
                return;

            R5StagedTargets staged("reshade", "reshade restore");
            staged.mark_touched();
            //	Nothing has been drawn yet in a menu or on the load screen: the image takes its clear first.
            FrameLoopVK.OpenPendingFrameScope();
            if (!r5_rt_close_scope())
                return;
            //	The depth add-on cannot ask for the layout of the image. It copies the depth into a texture of its own,
            //	moving the image to a copy source layout and back from the one ReShade's API gives a target that is both
            //	attached and sampled, which is GENERAL.
            const VkCommandBuffer cmd = FrameLoopVK.current().cmd;
            const VkImageView depth = scene_depth();
            RenderTargetsVK.LendInGeneral(cmd, depth, TRUE);
            m_pass.Execute(cmd, FrameLoopVK.frame_index, FrameLoopVK.record_serial, image, FrameLoopVK.ActiveColorView());
            RenderTargetsVK.LendInGeneral(cmd, depth, FALSE);
            vk_draw_state_invalidate(RCache);
        }

        void release() override
        {
            if (!m_pass.Empty())
                HWVK.WaitIdle("ReShade release");
            m_pass.Destroy();
        }

        void exclusive(void (*change)()) override
        {
            FrameLoopVK.WaitAsyncPresentIdle();
            HWVK.LockUploadRecording();
            change();
            HWVK.UnlockUploadRecording();
        }

    private:
        VK_ReShadePass m_pass;
    };

    ReShadeHost s_host;
}

void r5_reshade_attach()
{
    reshade_set_vulkan_host(&s_host);
}
