// vkImageTransfer.h : image copies with the barriers around them: a transfer between two images in any
// state, and the mirror image a frame's colour is captured into. Render thread only.

#pragma once

#include "vkHW.h"

// One image's role in r5_pass_transfer: the layout, stage and access it is in
// when the transfer starts and the ones it has to be handed back in. Mip 0 of
// a single-layer colour image.
struct r5_transfer_side
{
    VkImage image;
    u32 w, h;
    VkImageLayout layout_before, layout_after;
    VkPipelineStageFlags2 stage_before, stage_after;
    VkAccessFlags2 access_before, access_after;
};

// Barrier, copy or blit, barrier (vk_barrier::Record; synchronization2 is required
// at device creation, so there is no v1 path). The caller MUST close its rendering
// scope first: layout transitions cannot happen inside an open scope. `use_copy`
// selects vkCmdCopyImage and is only valid when both images have identical format
// and extent (a raw texel copy is wrong across a channel-order change); otherwise
// a linear-filtered blit converts.
//
// When the destination's contents are preserved through the transition (a capture),
// `stage_before`/`access_before` are the producer of what the image currently holds:
// the transfer's write must still order after it even though the layout transition
// discards the data.
void r5_pass_transfer(VkCommandBuffer cmd, const r5_transfer_side& src, const r5_transfer_side& dst, bool use_copy);

// A device-local colour image that a same-sized image is captured into and read back from. It rests in
// TRANSFER_SRC_OPTIMAL between uses. Copying the struct copies the handles, not the image: exactly one of
// the copies releases it, with Destroy or Retire.
struct VK_MirrorImage
{
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkFormat format = VK_FORMAT_UNDEFINED;

    // Only on an empty struct, which FALSE leaves empty.
    bool Create(VkExtent2D size, VkFormat fmt);
    // Frees now: no pending command buffer may name the image.
    void Destroy();
    // For an image submitted work may still name: freed once the frame timeline passes the current
    // frame's submit, by vk_mirror_collect_retired.
    void Retire();

    // Both captures need no rendering scope open. `has_content` is FALSE until a capture has been
    // submitted: the image is then still in UNDEFINED.
    //
    // Of the frame's colour image (vkBarrier.h), which is taken from its resting state and handed back.
    void CaptureFrameColor(VkCommandBuffer cmd, VkImage src, bool has_content) const;
    // Of another mirror that holds a capture.
    void CaptureMirror(VkCommandBuffer cmd, const VK_MirrorImage& src, bool has_content) const;
    // Records the copy of the whole image into `dst`, tightly packed.
    void CopyToBuffer(VkCommandBuffer cmd, VkBuffer dst) const;
};

// Frees the retired mirror images the timeline has passed. force frees all, only legal with the device idle.
void vk_mirror_collect_retired(bool force);
