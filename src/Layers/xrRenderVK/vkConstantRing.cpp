// vkConstantRing.cpp : see vkConstantRing.h.

#include "stdafx.h"
#include "vkConstantRing.h"
#include "vkSkinBones.h"
#include "vkLog.h"
#include "../../xrCore/profiler.h"

VK_ConstantRing ConstantRingVK;

BOOL VK_ConstantRing::Create(VkDeviceSize per_frame_bytes)
{
    //	A slice is bound as a uniform block or, for a StructuredBuffer, as a storage buffer.
    const VkPhysicalDeviceLimits& limits = HWVK.physical_device_props.limits;
    alignment = _max(limits.minUniformBufferOffsetAlignment, limits.minStorageBufferOffsetAlignment);
    if (alignment < 16)
        alignment = 16;
    slice_size = (per_frame_bytes + alignment - 1) & ~(alignment - 1);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = slice_size * R5_FRAMES_IN_FLIGHT;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    // VMA_MEMORY_USAGE_CPU_TO_GPU is deprecated and guarantees only HOST_VISIBLE; without
    // HOST_COHERENT the GPU reads stale constants and validation says nothing. AUTO +
    // HOST_ACCESS_SEQUENTIAL_WRITE is the documented replacement and lands on coherent BAR
    // memory on every desktop GPU.
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    // VMA applies aci.priority only to dedicated allocations, so request one when
    // VK_EXT_memory_priority is on. Hottest per-frame GPU-read buffer: 1.0 like the main render
    // targets, not the default 0 that would make it the first thing demoted under VRAM pressure.
    if (HWVK.ext_memory_priority)
    {
        aci.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        aci.priority = 1.0f;
    }

    VmaAllocationInfo ai;
    if (vmaCreateBuffer(HWVK.vma_allocator, &bci, &aci, &buffer, &allocation, &ai) != VK_SUCCESS)
    {
        RendererLog(ELogCategory::Memory, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK_ConstantRing: vmaCreateBuffer failed");
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        return FALSE;
    }
    mapped = (u8*)ai.pMappedData;
    HWVK.SetObjectName(VK_OBJECT_TYPE_BUFFER, u64(uintptr_t(buffer)), "constant ring");

    VkMemoryPropertyFlags props = 0;
    vmaGetAllocationMemoryProperties(HWVK.vma_allocator, allocation, &props);
    coherent = (props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? TRUE : FALSE;
    if (!coherent)
    {
        // Flushed once per frame from VK_FrameLoop::EndFrame, right before
        // submit - see Flush() below.
        RendererLog(ELogCategory::Memory, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK_ConstantRing: heap is not HOST_COHERENT - flushing explicitly before every submit");
    }

    cursor = 0;
    slice_base = 0;
    overflows = 0;
    RendererLog(ELogCategory::Descriptor, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK_ConstantRing: %llu KB per frame, alignment %llu, coherent %d",
                slice_size / 1024, alignment, coherent);
    return TRUE;
}

void VK_ConstantRing::Destroy()
{
    vk_skin_reset();
    grow_failed = false;
    if (buffer)
    {
        vmaDestroyBuffer(HWVK.vma_allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        mapped = nullptr;
    }
    //	Normally already null: OnFrameBegin retires the spill buffer every frame. A direct
    //	destroy (not retire), as for the primary above: Destroy() runs only at full teardown, with
    //	the device idle.
    if (spill_buffer)
    {
        vmaDestroyBuffer(HWVK.vma_allocator, spill_buffer, spill_allocation);
        spill_buffer = VK_NULL_HANDLE;
        spill_allocation = VK_NULL_HANDLE;
        spill_mapped = nullptr;
    }
    //	Per-run state that steers OnFrameBegin's spill/grow decision. Left over,
    //	a recreated ring's first frame would read the old run's spill and grow a
    //	fresh, correctly sized slice. overflows_total stays: it is run-wide by
    //	design.
    cursor = 0;
    slice_base = 0;
    overflows = 0;
    spills = 0;
    spill_size = 0;
    spill_cursor = 0;
    spill_used = 0;
    spill_demand = 0;
    spill_fail_need = VK_WHOLE_SIZE;
}

void VK_ConstantRing::OnFrameBegin(u32 frame_index)
{
    //	Last frame's spill demand, taken before the reset. A frame that did not
    //	spill reads 0 here, so one burst never keeps sizing later spills large:
    //	the demand follows the previous frame only, it is not a high-water mark.
    const VkDeviceSize last_spill_bytes = spill_used;
    spill_demand = last_spill_bytes;
    spill_used = 0;
    spill_fail_need = VK_WHOLE_SIZE;

    // report before clearing: nothing else reads the counters, so zeroing
    // them silently would hide every genuinely lost or recovered allocation
    if (overflows)
    {
        //	The spill allocation itself failed (real out-of-memory), which growing the primary
        //	slice would not directly fix either, but try anyway in case it was transient memory
        //	pressure. Alloc() already logged the first loss of that frame.
        RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK_ConstantRing: %u draws genuinely lost last frame (slice %llu KB; spill allocation failed)",
                    overflows, slice_size / 1024);
        Grow();
    }
    else if (spills)
    {
        //	Nothing lost (Alloc()'s emergency spill buffer covered every one of these), but the
        //	PRIMARY slice was too small this frame. Grow it for next frame so the spill (slower, a
        //	separately allocated buffer paid for with its own vmaCreateBuffer every frame it is
        //	needed) is needed less often.
        RendererLog(ELogCategory::Memory, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                    "VK_ConstantRing: %u allocations spilled last frame (slice %llu KB too small), %llu KB spilled",
                    spills, slice_size / 1024, last_spill_bytes / 1024);
        Grow();
    }

    //	The spill buffer is NOT frame-in-flight sliced (see its field comment in
    //	vkConstantRing.h): retire whatever this frame made, so the next frame that needs one
    //	starts fresh instead of reusing one the GPU may still be reading.
    if (spill_buffer)
    {
        HWVK.RegisterStaticBuffer(spill_buffer, spill_allocation);
        HWVK.DestroyStaticBuffer(spill_buffer);
        spill_buffer = VK_NULL_HANDLE;
        spill_allocation = VK_NULL_HANDLE;
        spill_mapped = nullptr;
        spill_size = 0;
    }
    spill_cursor = 0;

    slice_base = slice_size * (frame_index % R5_FRAMES_IN_FLIGHT);
    cursor = 0;
    overflows = 0;
    spills = 0;
}

void VK_ConstantRing::Grow()
{
    //	Host-visible memory, times every frame in flight, so this cannot grow
    //	without bound. A level that still drops at the ceiling wants fewer
    //	constants per draw, not more buffer.
    const VkDeviceSize ceiling = grow_ceiling();
    if (grow_failed || slice_size >= ceiling)
        return;

    VkDeviceSize want = slice_size * 2;
    if (want > ceiling)
        want = ceiling;

    //	Command buffers already recorded name the old buffer, so it cannot be
    //	freed here. Handing it to the static-buffer registry retires it against
    //	the frame timeline, which frees it once the last frame using it is done.
    VkBuffer old_buffer = buffer;
    VmaAllocation old_alloc = allocation;
    u8* old_mapped = mapped;
    const VkDeviceSize old_slice = slice_size;

    buffer = VK_NULL_HANDLE;
    allocation = VK_NULL_HANDLE;
    mapped = nullptr;

    if (!Create(want))
    {
        //	Keep drawing with what already works: a slice that drops some draws
        //	beats a frame with no constant storage at all.
        buffer = old_buffer;
        allocation = old_alloc;
        mapped = old_mapped;
        slice_size = old_slice;
        grow_failed = true;
        RendererLog(ELogCategory::Memory, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                    "VK_ConstantRing: grow to %llu KB failed - keeping %llu KB, further growth disabled for this device",
                    want / 1024, old_slice / 1024);
        return;
    }

    HWVK.RegisterStaticBuffer(old_buffer, old_alloc);
    HWVK.DestroyStaticBuffer(old_buffer);
#if XR_PROFILER_ENABLED
    if (xrProfiler::IsConnected())
    {
        char msg[256];
        xr_sprintf(msg, "ConstantRing grew %llu KB -> %llu KB per frame",
                   (unsigned long long)(old_slice / 1024), (unsigned long long)(slice_size / 1024));
        PROF_MSG_C(msg, 0xFFA040);
    }
#endif
    RendererLog(ELogCategory::Descriptor, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK_ConstantRing: grew %llu KB -> %llu KB per frame", old_slice / 1024,
                slice_size / 1024);
}

BOOL VK_ConstantRing::EnsureSpill(VkDeviceSize need)
{
    if (spill_buffer && spill_cursor + need <= spill_size)
        return TRUE;
    if (need >= spill_fail_need)
        return FALSE;

    //	Size for headroom, not exactly `need`: once the primary slice is short in a frame, more
    //	than one draw tends to miss it, so a burst of overflow allocations should not create one
    //	buffer per draw. A large request matters most: the draw that consumes it allocates its
    //	own uniform block from this same buffer, and an exact fit would make that allocation
    //	retire the buffer the request lives in. Doubling the previous spill size mirrors Grow()'s
    //	policy for the primary. The first buffer of a frame has no previous size to double, so it
    //	starts from what the last frame spilled: a frame that spills several MB then gets one
    //	buffer instead of a doubling chain of seven.
    constexpr VkDeviceSize headroom = 64ull * 1024;
    const VkDeviceSize least = (need + headroom + alignment - 1) & ~(alignment - 1);
    VkDeviceSize want = spill_buffer ? spill_size * 2 : spill_demand + headroom;
    want = (want + alignment - 1) & ~(alignment - 1);
    if (want < least)
        want = least;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = want;
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    //	The main ring's tier. Counts only when VMA gives the buffer memory of its own.
    aci.priority = 1.0f;

    VkBuffer new_buffer = VK_NULL_HANDLE;
    VmaAllocation new_allocation = VK_NULL_HANDLE;
    VmaAllocationInfo ai;
    while (vmaCreateBuffer(HWVK.vma_allocator, &bci, &aci, &new_buffer, &new_allocation, &ai) != VK_SUCCESS)
    {
        RendererLog(ELogCategory::Memory, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly, "VK_ConstantRing: spill vmaCreateBuffer failed (%llu B requested)", want);
        if (want == least)
        {
            spill_fail_need = need;
            return FALSE;
        }
        want = bci.size = least;
    }

    //	Retire, not free: draws already recorded earlier THIS frame may name the old spill buffer
    //	at their captured offsets (Alloc() gives every caller its own out_buffer, so those stay
    //	valid across this swap). CollectStaticBuffers frees it once the frame that could have
    //	used it has completed, the same mechanism Grow() uses for the primary buffer.
    if (spill_buffer)
    {
        //	Flush first: Flush() covers only the CURRENT spill buffer, and draws recorded earlier
        //	this frame still read the one being retired; on non-coherent memory their CPU writes
        //	would otherwise never become visible to the device. No-op on coherent memory.
        if (spill_cursor)
            vmaFlushAllocation(HWVK.vma_allocator, spill_allocation, 0, spill_cursor);
        HWVK.RegisterStaticBuffer(spill_buffer, spill_allocation);
        HWVK.DestroyStaticBuffer(spill_buffer);
    }

    spill_buffer = new_buffer;
    spill_allocation = new_allocation;
    HWVK.SetObjectName(VK_OBJECT_TYPE_BUFFER, u64(uintptr_t(spill_buffer)), "constant ring spill");
    spill_mapped = (u8*)ai.pMappedData;
    spill_size = want;
#if XR_PROFILER_ENABLED
    if (xrProfiler::IsConnected())
    {
        char msg[256];
        xr_sprintf(msg, "ConstantRing spill buffer %llu KB", (unsigned long long)(spill_size / 1024));
        PROF_MSG_C(msg, 0xFF6040);
    }
#endif
    //	spill_cursor tracks position within `spill_buffer`, which just
    //	became a brand-new, entirely unused buffer, so it restarts at 0.
    spill_cursor = 0;
    RendererLog(ELogCategory::Descriptor, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK_ConstantRing: spill buffer -> %llu KB", spill_size / 1024);
    return TRUE;
}

void* VK_ConstantRing::Alloc(VkDeviceSize bytes, u32& out_offset, VkBuffer& out_buffer)
{
    const VkDeviceSize aligned = (bytes + alignment - 1) & ~(alignment - 1);
    if (cursor + aligned <= slice_size)
    {
        out_buffer = buffer;
        out_offset = u32(slice_base + cursor);
        void* p = mapped + slice_base + cursor;
        cursor += aligned;
        return p;
    }

    //	Primary slice exhausted this frame. R4/D3D11 has no path where a draw's constants do not
    //	exist for lack of buffer space, so spill into a second, frame-lifetime-safe buffer rather
    //	than drop the draw. It is a SEPARATE buffer rather than a mid-frame grow of the primary
    //	because swapping `buffer`/`mapped` would invalidate every offset a shadow already cached
    //	against the old identity this frame (see the spill_buffer field comment in
    //	vkConstantRing.h). OnFrameBegin grows the PRIMARY slice for next frame whenever `spills`
    //	is nonzero, so a level that spills every frame converges toward not needing to.
    if (!EnsureSpill(aligned))
    {
        //	The spill itself could not be allocated (out of device memory); no further recovery
        //	exists, the draw really is lost. The first loss of every frame is logged (not
        //	r5_report_gap, which caps total prints) because a dropped draw must never go quiet;
        //	OnFrameBegin reports the frame's count.
        ++overflows_total;
        if (1 == ++overflows)
            RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK_ConstantRing: draw lost - %llu B requested, primary slice %llu KB full and the spill allocation failed",
                        (unsigned long long)bytes, slice_size / 1024);
        return nullptr;
    }

    out_buffer = spill_buffer;
    out_offset = u32(spill_cursor);
    void* p = spill_mapped + spill_cursor;
    spill_cursor += aligned;
    spill_used += aligned;
    ++spills;
    return p;
}

void VK_ConstantRing::Flush() const
{
    if (!(coherent || !allocation || 0 == cursor))
        vmaFlushAllocation(HWVK.vma_allocator, allocation, slice_base, cursor);
    //	The spill buffer's memory type is a separate VMA decision from the primary's: flush it
    //	explicitly whenever it was used this frame rather than trusting the primary's `coherent`
    //	flag. vmaFlushAllocation on coherent memory is a documented no-op.
    if (spill_allocation && spill_cursor)
        vmaFlushAllocation(HWVK.vma_allocator, spill_allocation, 0, spill_cursor);
}
