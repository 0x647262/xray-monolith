// vkImageTransfer.cpp : see vkImageTransfer.h.

#include "stdafx.h"
#include "vkImageTransfer.h"
#include "vkBarrier.h"

namespace
{
    // An image waiting for the timeline to pass the last submit that could name it.
    struct retired_mirror
    {
        VkImage image;
        VmaAllocation alloc;
        VK_RetireStamp stamp;
    };

    xr_vector<retired_mirror> s_retired;

    // mip 0 of a colour image, `extent` texels, both sides
    VkImageCopy color_copy(VkExtent2D extent)
    {
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent = {extent.width, extent.height, 1};
        return region;
    }

    // The first write lands on a freshly created UNDEFINED image; later captures find it in
    // TRANSFER_SRC_OPTIMAL, left there by mirror_to_source.
    VkImageMemoryBarrier2 mirror_to_dest(VkImage image, bool has_content)
    {
        constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        return vk_barrier::Image(image, vk_barrier::ColorRange(0, 1),
                                 has_content ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, transfer, 0, transfer,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }

    VkImageMemoryBarrier2 mirror_to_source(VkImage image)
    {
        constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        return vk_barrier::Image(image, vk_barrier::ColorRange(0, 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, transfer,
                                 VK_ACCESS_2_TRANSFER_READ_BIT);
    }
} // namespace

void r5_pass_transfer(VkCommandBuffer cmd, const r5_transfer_side& src, const r5_transfer_side& dst, bool use_copy)
{
    constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    const VkImageSubresourceRange range = vk_barrier::ColorRange(0, 1);

    const VkImageMemoryBarrier2 to_transfer[2] = {
        vk_barrier::Image(src.image, range, src.layout_before, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          src.stage_before, src.access_before, transfer, VK_ACCESS_2_TRANSFER_READ_BIT),
        vk_barrier::Image(dst.image, range, dst.layout_before, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          dst.stage_before, dst.access_before, transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT)};
    vk_barrier::Record(cmd, to_transfer, 2);

    if (use_copy)
    {
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = region.srcSubresource;
        region.extent = {src.w, src.h, 1};
        vkCmdCopyImage(cmd,
                       src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &region);
    }
    else
    {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int(src.w), int(src.h), 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.dstOffsets[1] = {int(dst.w), int(dst.h), 1};
        vkCmdBlitImage(cmd,
                       src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &blit, VK_FILTER_LINEAR);
    }

    // The source was only read, so an execution dependency is all a later write needs.
    const VkImageMemoryBarrier2 after[2] = {
        vk_barrier::Image(src.image, range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src.layout_after, transfer, 0,
                          src.stage_after, src.access_after),
        vk_barrier::Image(dst.image, range, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dst.layout_after, transfer,
                          VK_ACCESS_2_TRANSFER_WRITE_BIT, dst.stage_after, dst.access_after)};
    vk_barrier::Record(cmd, after, 2);
}

bool VK_MirrorImage::Create(VkExtent2D size, VkFormat fmt)
{
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {size.width, size.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    //	Screen-sized and long-lived: dedicated memory, as for every render target.
    aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    //	Same VK_EXT_memory_priority tier as the main render targets; the default 0.0 would make
    //	this the first allocation the driver demotes.
    aci.priority = 1.0f;

    VkImage new_image = VK_NULL_HANDLE;
    VmaAllocation new_alloc = VK_NULL_HANDLE;
    if (VK_SUCCESS != vmaCreateImage(HWVK.vma_allocator, &ici, &aci, &new_image, &new_alloc, nullptr))
        return false;
    image = new_image;
    alloc = new_alloc;
    extent = size;
    format = fmt;
    return true;
}

void VK_MirrorImage::Destroy()
{
    if (VK_NULL_HANDLE != image)
        vmaDestroyImage(HWVK.vma_allocator, image, alloc);
    *this = VK_MirrorImage();
}

void VK_MirrorImage::Retire()
{
    if (VK_NULL_HANDLE != image)
        s_retired.push_back({image, alloc, VK_RetireStamp::Frame()});
    *this = VK_MirrorImage();
}

void VK_MirrorImage::CaptureFrameColor(VkCommandBuffer cmd, VkImage src, bool has_content) const
{
    VkImageMemoryBarrier2 b[2];
    b[0] = vk_barrier::FrameColorToCopySrc(src);
    b[1] = mirror_to_dest(image, has_content);
    vk_barrier::Record(cmd, b, 2);

    const VkImageCopy region = color_copy(extent);
    vkCmdCopyImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    b[0] = vk_barrier::FrameColorFromCopySrc(src);
    b[1] = mirror_to_source(image);
    vk_barrier::Record(cmd, b, 2);
}

void VK_MirrorImage::CaptureMirror(VkCommandBuffer cmd, const VK_MirrorImage& src, bool has_content) const
{
    vk_barrier::Record(cmd, mirror_to_dest(image, has_content));

    const VkImageCopy region = color_copy(src.extent);
    vkCmdCopyImage(cmd, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    vk_barrier::Record(cmd, mirror_to_source(image));
}

void VK_MirrorImage::CopyToBuffer(VkCommandBuffer cmd, VkBuffer dst) const
{
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {extent.width, extent.height, 1};
    // the image rests in TRANSFER_SRC_OPTIMAL, so no barrier is needed to read it
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &region);
}

void vk_mirror_collect_retired(bool force)
{
    if (!s_retired.empty())
        vk_reap_retired(s_retired, VK_RetireGate(force),
                        [](retired_mirror& r)
                        {
                            vmaDestroyImage(HWVK.vma_allocator, r.image, r.alloc);
                        });
}
