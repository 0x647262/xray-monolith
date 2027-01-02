// Contract in vkReShade.h.

#include "stdafx.h"
#include "vkReShade.h"
#include "vkLog.h"
#include "../../ReShadeCompat/reshade_compat.h"

BOOL VK_ReShadePass::Create()
{
    if (VK_NULL_HANDLE != m_pool)
        return TRUE;
    if (m_failed)
        return FALSE;

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = HWVK.queue_family_graphics;
    if (VK_SUCCESS != vkCreateCommandPool(HWVK.device, &pci, nullptr, &m_pool))
        m_pool = VK_NULL_HANDLE;

    BOOL ok = VK_NULL_HANDLE != m_pool;
    for (u32 i = 0; ok && i < R5_FRAMES_IN_FLIGHT; ++i)
    {
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = m_pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        cai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        reshade_vulkan_capture_begin();
        const VkResult res = vkAllocateCommandBuffers(HWVK.device, &cai, &cmd);
        void* const list = reshade_vulkan_capture_end(u64(uintptr_t(cmd)));
        if (VK_SUCCESS == res)
            m_slots[i] = {cmd, list};
        ok = VK_SUCCESS == res && nullptr != list;
    }
    if (ok)
    {
        RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "ReShade: effects are drawn before the UI");
        return TRUE;
    }

    Destroy();
    m_failed = TRUE;
    RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                "ReShade: no command buffer for the effects, so they are drawn over the UI");
    return FALSE;
}

BOOL VK_ReShadePass::Prepare(u64 serial, VkImage image)
{
    return serial != m_serial && reshade_vulkan_presents(u64(image)) && Create();
}

void VK_ReShadePass::Execute(VkCommandBuffer cmd, u32 slot, u64 serial, VkImage image, VkImageView view)
{
    const Slot& s = m_slots[slot];
    VkCommandBufferInheritanceInfo inherit{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bi.pInheritanceInfo = &inherit;
    if (VK_SUCCESS != vkBeginCommandBuffer(s.cmd, &bi))
        return;
    m_serial = serial;
    {
        // ReShade records resource setup into a list of its own here, which every submit on this queue flushes,
        // a loader thread's included.
        xrCriticalSectionGuard queue_guard(HWVK.queue_guard);
        reshade_vulkan_render(s.list, u64(image), u64(view));
    }
    if (VK_SUCCESS == vkEndCommandBuffer(s.cmd))
        vkCmdExecuteCommands(cmd, 1, &s.cmd);
}

void VK_ReShadePass::Destroy()
{
    if (VK_NULL_HANDLE != m_pool)
    {
        // One by one: ReShade drops its wrapper only for a buffer that is freed, not for one that goes with its pool.
        for (Slot& s : m_slots)
        {
            if (VK_NULL_HANDLE != s.cmd)
                vkFreeCommandBuffers(HWVK.device, m_pool, 1, &s.cmd);
            s = Slot{};
        }
        vkDestroyCommandPool(HWVK.device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
    }
    m_failed = FALSE;
}
