// Contract in r5_reshade.h.

#include "stdafx.h"
#include "r5_reshade.h"
#include "r5_rt_ops.h"
#include "../xrRenderVK/vkDraw.h" // vk_draw_state_invalidate
#include "../xrRenderVK/vkReShade.h"
#include "../../ReShadeCompat/reshade_compat.h"

namespace
{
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
		m_pass.Execute(FrameLoopVK.current().cmd, FrameLoopVK.frame_index, FrameLoopVK.record_serial, image,
		               FrameLoopVK.ActiveColorView());
		vk_draw_state_invalidate();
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
