#pragma once
#include <stdint.h>

//	The Vulkan half of the ReShade add-on. The DirectX renderers never set a host and use none of this.
//
//	On DirectX 11 ReShade draws into the immediate context, so calling it between the scene and the UI is enough. On
//	Vulkan the command list ReShade offers is its own, submitted ahead of the game's frame, so the renderer has to
//	supply a command buffer of its own and the swapchain image of the frame it is recording.
//
//	Vulkan handles cross this interface as integers, so neither side needs the other's headers.

struct ReShadeVulkanHost
{
    //	Draws the effects into the frame being recorded, through reshade_vulkan_render. May do nothing, in which case
    //	ReShade applies them itself when the frame is presented.
    virtual void render_effects() = 0;
    //	Waits for the GPU and frees every command buffer ReShade has recorded into.
    virtual void release() = 0;
    //	Runs `change` while no other thread presents or allocates command buffers. ReShade reads its callback lists on
    //	those threads without a lock.
    virtual void exclusive(void (*change)()) = 0;

protected:
    ~ReShadeVulkanHost() = default;
};

//	Set before init_reshade. The host must outlive the add-on's registration.
void reshade_set_vulkan_host(ReShadeVulkanHost* host);

//	TRUE when a live ReShade runtime presents `image`.
bool reshade_vulkan_presents(uint64_t image);

//	The allocation of a command buffer is the only event ahead of its use in which the standard ReShade build names its
//	wrapper of it. Allocate exactly one between the two calls, on one thread. Null when ReShade did not see it.
void reshade_vulkan_capture_begin();
void* reshade_vulkan_capture_end(uint64_t command_buffer);

//	Records the effects into the command buffer `command_list` wraps, which must be recording with no render pass open.
//	`image` is in COLOR_ATTACHMENT_OPTIMAL before and after, `view` is its colour attachment view. Needs external
//	synchronization of the graphics queue, because ReShade may submit work of its own.
void reshade_vulkan_render(void* command_list, uint64_t image, uint64_t view);
