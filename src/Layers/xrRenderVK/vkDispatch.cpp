// vkDispatch.cpp : compute submission: vk_submit_dispatch(_indirect), the barriers around a dispatch and the
// compute chain. Contracts are in vkDraw.h; the draw path is vkDraw.cpp.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "vkDraw.h"
#include "vkFrameLoop.h"
#include "../xrRender/ResourceManager.h"
#include "vkBarrier.h"
#include "vkPipeline.h"
#include "vkState.h"
#include "vkConstantRing.h"
#include "vkConstantBuffer.h"
#include "vkSH_Texture.h" // MarkUsedThisFrame
#include "vkConstantTable.h"
#include "vkTexture.h"
#include "vkRenderTarget.h"
#include "vkLog.h"
#include "vkGpuProfiler.h" // push-descriptor / barrier counters
#include "vkDraw_internal.h"

// ---------------------------------------------------------------------------
// Dispatch. No VK_DrawStateCache-style elision: that cache earns its keep
// against the thousands of draws a command buffer records every frame, and a
// compute dispatch is nowhere near that frequent (one or two SSFX passes), so
// assembling and pushing every time is the right amount of machinery here.
// ---------------------------------------------------------------------------
//	Collects the image barriers one dispatch needs into a single vkCmdPipelineBarrier2 instead of one call
//	per image; the final Flush also carries the dispatch's buffer barriers, so a dispatch records one
//	barrier call before and one after. Each Add asks the render-target registry for the barrier(s) it would
//	record (it records nothing, and ignores an image it does not own or that already rests in the wanted
//	layout) and queues them; Flush emits the lot. An image already queued in this batch flushes it first,
//	so two transitions of one image (a kernel that binds the same surface as t# and u#) reach the GPU as
//	separate, ordered barriers.
struct R5_ComputeBarrierBatch
{
    enum
    {
        Cap = 32
    };
    VkImageMemoryBarrier2 barriers[Cap];
    VkImage queued[Cap];
    u32 count = 0;
    u32 queued_count = 0;

    void Flush(VkCommandBuffer cmd, const VkBufferMemoryBarrier2* buffer_barriers = nullptr, u32 buffer_count = 0,
               const VkMemoryBarrier2* memory_barrier = nullptr)
    {
        if (!count && !buffer_count && !memory_barrier)
            return;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = memory_barrier ? 1u : 0u;
        di.pMemoryBarriers = memory_barrier;
        di.bufferMemoryBarrierCount = buffer_count;
        di.pBufferMemoryBarriers = buffer_barriers;
        di.imageMemoryBarrierCount = count;
        di.pImageMemoryBarriers = barriers;
        vk_barrier::Record(cmd, di);
        vkGpuProfiler::NoteUndefinedTransitions(barriers, count);
        count = 0;
        queued_count = 0;
    }

    void Add(VkCommandBuffer cmd, VkImage image, BOOL writing)
    {
        if (VK_NULL_HANDLE == image)
            return;
        for (u32 i = 0; i < queued_count; ++i)
            if (queued[i] == image)
            {
                Flush(cmd);
                break;
            }
        //	The registry appends at most 1 barrier for one image.
        if (count + 1 > u32(Cap))
            Flush(cmd);
        const u32 before = count;
        count += RenderTargetsVK.AppendTransitionForCompute(image, writing, barriers + count);
        if (count != before)
            queued[queued_count++] = image;
    }
};

//	Compute chain (vk_compute_chain_begin/end): the dispatches of one multi-run pass bind the
//	same storage images every run, so they stay in GENERAL between runs instead of bouncing to
//	SHADER_READ_ONLY and back. `images` are the ones left in GENERAL (restored at the end);
//	while any is held, the next dispatch needs an explicit compute-to-compute barrier where
//	the layout round trip would otherwise order the two. `depth_rest_owed`: a run
//	sampled the depth target resting read-only, which left it in SHADER_READ_ONLY_OPTIMAL; the move back
//	to its rest layout waits for the end too, and the later runs find it already in the layout they sample.
static struct R5_ComputeChain
{
    bool active = false;
    bool depth_rest_owed = false;
    u32 count = 0;
    VkImage images[R5_ComputeBarrierBatch::Cap];
} s_compute_chain;

void vk_compute_chain_begin()
{
    VERIFY(!s_compute_chain.active && 0 == s_compute_chain.count && !s_compute_chain.depth_rest_owed);
    s_compute_chain.active = true;
    s_compute_chain.count = 0;
    s_compute_chain.depth_rest_owed = false;
}

void vk_compute_chain_end()
{
    R5_ComputeChain& c = s_compute_chain;
    c.active = false;
    const bool depth_owed = c.depth_rest_owed;
    c.depth_rest_owed = false;
    if (!c.count && !depth_owed)
        return;
    //	No recording frame (device lost / reset between begin and end): the images are being
    //	torn down with it, so there is nothing to restore into; drop the list.
    if (!FrameLoopVK.m_frame_valid)
    {
        c.count = 0;
        return;
    }
    //	Restore every image once after the last run; the source scope is the GENERAL one (compute storage
    //	write|read), which covers every run.
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    if (VK_NULL_HANDLE == cmd)
    {
        c.count = 0;
        return;
    }
    if (c.count)
    {
        R5_ComputeBarrierBatch restore;
        for (u32 i = 0; i < c.count; ++i)
            restore.Add(cmd, c.images[i], FALSE);
        restore.Flush(cmd);
        c.count = 0;
    }
    if (depth_owed)
        RenderTargetsVK.Transition(cmd, RenderTargetsVK.DepthReadRestView(), FALSE);
}

//	One buffer barrier for a live shader bus texel buffer a dispatch binds. `pre` (a buffer the dispatch
//	writes): every earlier reader and writer of any stage (earlier dispatches, draws of this and the
//	previous frames, copies, indirect reads) against this dispatch's reads and writes, covering
//	write-after-read and write-after-write. Not needed for a buffer the dispatch only reads: its writers (a
//	dispatch, an upload, a fill) each end with their own barrier into every consumer stage. `post` (a
//	buffer the dispatch wrote): the storage writes against every consumer: later shader stages, readback
//	copies and indirect reads.
static VkPipelineStageFlags2 r5_texel_buffer_stages()
{
    return HWVK.UploadConsumerStages() | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
}

static void r5_texel_buffer_barrier(VkBufferMemoryBarrier2& b, VkBuffer buffer, BOOL post)
{
    b = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    const VkAccessFlags2 all = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                               VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    if (post)
    {
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        b.dstStageMask = r5_texel_buffer_stages();
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    }
    else
    {
        b.srcStageMask = r5_texel_buffer_stages();
        b.srcAccessMask = all;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    }
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
}

//	The descriptor writes of one dispatch and what its barriers need to know about them. The steps of
//	r5_dispatch_common, in call order. The write structures point into the arrays beside them, so it cannot be
//	copied.
struct R5_DispatchBindings
{
    enum
    {
        MaxWrites = R5_MaxDescriptorWrites
    };

    R5_DispatchBindings() = default;
    R5_DispatchBindings(const R5_DispatchBindings&) = delete;
    R5_DispatchBindings& operator=(const R5_DispatchBindings&) = delete;

    VkDescriptorBufferInfo buffers[MaxWrites];
    VkDescriptorImageInfo images[MaxWrites];
    VkBufferView views[MaxWrites]; // what a live texel-buffer write's pTexelBufferView names
    VkWriteDescriptorSet writes[MaxWrites];
    u32 write_count = 0;

    //	Live shader bus buffers this dispatch binds (the resolver answered), with
    //	whether the binding is a storage one. Barriers around the dispatch are
    //	recorded for them; the dummy needs none.
    VkBuffer live_buffers[MaxWrites];
    BOOL live_written[MaxWrites];
    u32 live_count = 0;

    //	UAVs this dispatch moved to GENERAL, restored to shader-read once it returns (see
    //	VK_RenderTargets::AppendTransitionForCompute). Sized like the write arrays: a dispatch names at most
    //	that many bindings, so at most that many storage images.
    VkImage uav_images[MaxWrites];
    u32 uav_count = 0;
    //	Layout transitions for this dispatch, emitted as one barrier call before the
    //	descriptors are pushed and one after the dispatch (restore).
    R5_ComputeBarrierBatch pre_barriers;
    //	The dispatch samples the depth target resting read-only, which it moved to
    //	SHADER_READ_ONLY_OPTIMAL; graphics descriptors name its rest layout, so it goes back after the dispatch.
    bool ro_rest_sampled = false;
    //	FALSE: a binding or the descriptor set could not be had, so nothing is dispatched. The restores still run.
    //	CollectImages and CollectBuffers only ever clear it.
    BOOL set_ready = TRUE;

    //	FALSE: the constant ring is full, the dispatch is abandoned.
    bool CollectConstants(const R_constant_table* ctable, VK_ConstantBufferShadow* const* compute_constants);
    void CollectImages(VkCommandBuffer cmd, const VK_PipelineManager::Entry& pso, CTexture* const* textures_cs,
                       CTexture* const* uav_cs, const vkState* state, LPCSTR dispatch_pass);
    void CollectBuffers(const VK_PipelineManager::Entry& pso, CTexture* const* textures_cs,
                        CTexture* const* uav_cs);
    void BarriersBefore(VkCommandBuffer cmd, BOOL indirect, VkBuffer args_buf);
    void BindSetAndDispatch(VkCommandBuffer cmd, const VK_PipelineManager::Entry& pso, u32 groupsX, u32 groupsY,
                            u32 groupsZ, BOOL indirect, VkBuffer args_buf, VkDeviceSize args_offset);
    void BarriersAfter(VkCommandBuffer cmd);
};

bool R5_DispatchBindings::CollectConstants(const R_constant_table* ctable,
                                           VK_ConstantBufferShadow* const* compute_constants)
{
    // --- constants -----------------------------------------------------
    if (ctable && ConstantRingVK.buffer)
    {
        for (const R_constant_table::vk_block_record& b : ctable->m_VKBlocks)
        {
            if (write_count >= MaxWrites)
            {
                r5_report_gap("compute cbuffer descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }

            //	A compute constant table only reflects CB_BufferComputeShader blocks (VK_ConstantTable::Parse tags by
            //	the single stage it parsed), but R5_DrawPrep::AssembleDescriptors' switch is what this mirrors, so the
            //	same filter stays rather than assuming the invariant.
            if ((b.key & CB_BufferTypeMask) != CB_BufferComputeShader)
                continue;

            const u32 index = b.key & CB_BufferIndexMask;
            if (index >= CBackend::MaxCBuffers)
                continue;

            const u32 binding = index + r5_vk_b_base(b.key & CB_BufferTypeMask);

            VK_ConstantBufferShadow* shadow_ptr = compute_constants[index];
            if (!shadow_ptr || 0 == shadow_ptr->ActiveSize())
                continue;
            VK_ConstantBufferShadow& shadow = *shadow_ptr;

            u32 offset;
            VkBuffer offset_buffer;
            VkDeviceSize range;
            if (!r5_resolve_block(nullptr, shadow, offset, offset_buffer, range, "constant ring slice full - dispatch skipped"))
                return false;

            //	shadow.RingBuffer() names the buffer the slice was written to; ConstantRingVK.buffer is the ring's
            //	current buffer, which may differ.
            buffers[write_count] = {offset_buffer, offset, range};

            VkWriteDescriptorSet& w = writes[write_count];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &buffers[write_count];
            ++write_count;
        }
    }
    return true;
}

void R5_DispatchBindings::CollectImages(VkCommandBuffer cmd, const VK_PipelineManager::Entry& pso,
                                        CTexture* const* textures_cs, CTexture* const* uav_cs,
                                        const vkState* state, LPCSTR dispatch_pass)
{
    // --- textures, samplers and UAVs ------------------------------------
    if (pso.samplers)
    {
        for (const VK_SamplerBind& s : *pso.samplers)
        {
            if (write_count >= MaxWrites)
            {
                r5_report_gap("compute descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }

            VkDescriptorImageInfo& img = images[write_count];
            img = {};
            if (VK_DESCRIPTOR_TYPE_SAMPLER == s.type)
            {
                img.sampler = (state && s.slot < R5_MAX_SAMPLER_SLOTS)
                                  ? state->samplers[R5_SS_COMPUTE][s.slot]
                                  : VK_NULL_HANDLE;
                if (VK_NULL_HANDLE == img.sampler)
                    img.sampler = TexturesVK.FallbackSampler();
            }
            else if (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE == s.type || VK_DESCRIPTOR_TYPE_STORAGE_IMAGE == s.type)
            {
                //	The class decides which array answers: a kernel that declares both t0 and u0 has two live resources at
                //	slot 0, and one array would let whichever the blender recorded last stand in for the other. The bound
                //	is the same either way: every stage window is R5_VK_SHIFT_SPAN wide under VK, so
                //	mtMaxPixelShaderTextures is the shared width.
                CTexture* const* const from =
                    (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE == s.type) ? uav_cs : textures_cs;
                CTexture* t = (s.slot < CBackend::mtMaxPixelShaderTextures) ? from[s.slot] : nullptr;
                if (!t)
                    t = r5_find_named_texture(s.name.c_str(), VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE == s.type);
                if (t)
                    MarkUsedThisFrame(t); // evaluated for this dispatch's descriptors - see vkSH_Texture.h
                VkImage surface = t ? (VkImage)t->surface_get_for_bind() : VK_NULL_HANDLE;

                if (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE == s.type)
                {
                    //	GENERAL is the only layout VK_DESCRIPTOR_TYPE_STORAGE_IMAGE accepts; the image moves back to
                    //	shader-read after vkCmdDispatch below, because that is the layout the graphics draw path names for
                    //	it (GraphicsSampleLayout). RenderTargetsVK's transition is a no-op on a surface it did not create,
                    //	so the call is safe whichever registry owns the bound image.
                    if (surface != VK_NULL_HANDLE)
                    {
                        pre_barriers.Add(cmd, surface, TRUE);
                        if (uav_count < MaxWrites)
                            uav_images[uav_count++] = surface;
                    }
                    img.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    //	No surface: FallbackViewFor's stand-ins rest at SHADER_READ_ONLY_OPTIMAL forever (every SAMPLED_IMAGE
                    //	push assumes that), so they cannot double as a GENERAL target; a dedicated storage-capable dummy avoids
                    //	the layout clash (VUID-VkWriteDescriptorSet-descriptorType-00339). A render target (a bus UAV target)
                    //	binds through its own level-0 view: the sampled view of a mipped target spans the whole chain, and a
                    //	storage image descriptor names one level.
                    VkImageView rt_storage = surface ? RenderTargetsVK.StorageViewOf(surface) : VK_NULL_HANDLE;
                    img.imageView = rt_storage ? rt_storage
                                               : (surface ? TexturesVK.View(surface) : TexturesVK.FallbackViewForStorage(s.dim));
                }
                else
                {
                    //	A render target sampled here rests in COLOR/DEPTH_ATTACHMENT_OPTIMAL after the scope that rendered it
                    //	(End() does not transition), and nothing else moves it to SHADER_READ_ONLY before this push, so
                    //	RenderTargetsVK transitions it (no-op for a surface it does not own and for a target already at
                    //	shader-read). The caller has closed the graphics scope, so no image here is inside an open render scope.
                    if (surface != VK_NULL_HANDLE)
                    {
                        pre_barriers.Add(cmd, surface, FALSE);
                        if (VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL != RenderTargetsVK.GraphicsSampleLayout(surface))
                            ro_rest_sampled = true;
                    }
                    img.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    //	Same pass/stage/constant attribution the draw path fills, from the identity captured before this
                    //	dispatch closed the graphics scope. No shader name: cs carries none outside DEBUG (CBackend::cs_name),
                    //	so the pass name plus the compute stage identify it.
                    VK_ViewSlot who;
                    who.pass = dispatch_pass;
                    who.resource = s.name.c_str();
                    who.texture = t ? t->cName.c_str() : nullptr;
                    who.slot = s.slot;
                    who.stage = u8(R5_SS_COMPUTE);
                    img.imageView = surface ? TexturesVK.ViewFor(surface, s.dim, &who)
                                            : TexturesVK.FallbackViewFor(s.dim);
                }

                //	A view that could not be created (a stand-in that failed) is a null descriptor, which is only
                //	valid with robustness2 nullDescriptor.
                if (VK_NULL_HANDLE == img.imageView && !HWVK.has_null_descriptor)
                {
                    r5_report_gap("compute image resource has no view - dispatch skipped");
                    set_ready = FALSE;
                }

                //	The same two silent-failure cases the draw path reports, deduped the same way (r5_slot_once), with no
                //	shader name (see above). The class is named because u# and t# read different arrays: a u# miss and a
                //	t# miss at the same slot are separate faults.
                const char* cls = (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE == s.type) ? "u" : "t";
                if (RenderDebug::Enabled() && t && VK_NULL_HANDLE == surface && r5_slot_once(s.name.c_str()))
                    RendererLog(ELogCategory::Descriptor, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                "VK slot: '%s' %s%u is bound to texture '%s' with no surface (compute)",
                                s.name.c_str(), cls, s.slot, t->cName.c_str());
                else if (RenderDebug::Enabled() && !t && r5_slot_once(s.name.c_str()))
                    RendererLog(ELogCategory::Descriptor, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                "VK slot: '%s' %s%u is declared by a compute shader but the blender "
                                "bound nothing there - reads as the %s stand-in",
                                s.name.c_str(), cls, s.slot,
                                r5_dim_name(s.dim));
            }
            else
                continue;

            VkWriteDescriptorSet& w = writes[write_count];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = s.binding;
            w.dstArrayElement = s.element;
            w.descriptorCount = 1;
            w.descriptorType = s.type;
            w.pImageInfo = &img;
            ++write_count;
        }
    }
}

void R5_DispatchBindings::CollectBuffers(const VK_PipelineManager::Entry& pso, CTexture* const* textures_cs,
                                         CTexture* const* uav_cs)
{
    //	Buffer resources. A statically used binding left unwritten is
    //	VUID-vkCmdDispatch-None-08114, so each takes the live shader bus view the
    //	resolver answers - named by the alias CTexture the blender bound at the
    //	binding's slot (t# from textures_cs, u# from uav_cs) or by the declaring
    //	name - or the dummy. A missing dummy drops the dispatch (the UAV restore
    //	still runs).
    if (pso.buffers)
    {
        for (const VK_BufferBind& bb : *pso.buffers)
        {
            if (write_count >= MaxWrites)
            {
                r5_report_gap("compute buffer descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }
            CTexture* const* const from = bb.uav ? uav_cs : textures_cs;
            const CTexture* const bound = (bb.slot < CBackend::mtMaxPixelShaderTextures) ? from[bb.slot] : nullptr;
            VK_TexelBufferBinding live;
            if (!r5_write_buffer_bind(bb, bound, buffers[write_count], views[write_count], writes[write_count], live))
            {
                r5_report_gap("compute buffer resource has no dummy buffer/view - dispatch skipped");
                set_ready = FALSE;
                break;
            }
            if (VK_NULL_HANDLE != live.view && VK_NULL_HANDLE != live.buffer && live_count < MaxWrites)
            {
                live_buffers[live_count] = live.buffer;
                live_written[live_count] = (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER == bb.type);
                ++live_count;
            }
            ++write_count;
        }
    }
}

void R5_DispatchBindings::BarriersBefore(VkCommandBuffer cmd, BOOL indirect, VkBuffer args_buf)
{
    //	Buffer barriers before the dispatch: each written live buffer against
    //	everything that touched it before (see r5_texel_buffer_barrier), and an
    //	indirect args buffer made visible to INDIRECT_COMMAND_READ - a compute
    //	write or a transfer (a CPU row upload) of it is the source.
    VkBufferMemoryBarrier2 pre[MaxWrites + 1];
    u32 pre_count = 0;
    if (set_ready)
    {
        for (u32 i = 0; i < live_count; ++i)
            if (live_written[i])
                r5_texel_buffer_barrier(pre[pre_count++], live_buffers[i], FALSE);
        if (indirect)
        {
            VkBufferMemoryBarrier2& a = pre[pre_count++];
            a = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
            a.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            a.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            a.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            a.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
            a.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            a.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            a.buffer = args_buf;
            a.offset = 0;
            a.size = VK_WHOLE_SIZE;
        }
    }
    //	A later run of a compute chain: the images are still in GENERAL from the run before (their
    //	transitions above were no-ops), so order that run's storage writes and reads against this one's:
    //	compute storage write|read before compute storage read|write, the dependency the layout round trip
    //	gives outside a chain.
    VkMemoryBarrier2 chain_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    chain_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    chain_barrier.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    chain_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    chain_barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    const bool chain_follows = set_ready && s_compute_chain.active && s_compute_chain.count;

    //	Every layout transition CollectImages queued, with those buffer barriers,
    //	in one call before anything reads or writes the resources (the descriptor
    //	push only names them).
    pre_barriers.Flush(cmd, pre, pre_count, chain_follows ? &chain_barrier : nullptr);
}

void R5_DispatchBindings::BindSetAndDispatch(VkCommandBuffer cmd, const VK_PipelineManager::Entry& pso,
                                             u32 groupsX, u32 groupsY, u32 groupsZ, BOOL indirect,
                                             VkBuffer args_buf, VkDeviceSize args_offset)
{
    //	pso.set0: a kernel whose Set 0 exceeds maxPushDescriptors takes
    //	an allocated set (write it, bind it) instead of the push. The UAV
    //	restore below still runs if the set cannot be had, so a dropped
    //	dispatch never leaves a storage image in GENERAL.
    //	A FALSE set_ready here means a binding had no dummy buffer or view: nothing is pushed (a write naming a
    //	null handle is invalid) and the dispatch below is skipped.
    if (set_ready && pso.set0)
    {
        const VkDescriptorSet set0 = FrameLoopVK.AllocSet0(*pso.set0);
        if (VK_NULL_HANDLE == set0)
        {
            r5_report_gap("compute Set 0 fallback descriptor set unavailable - dispatch skipped");
            set_ready = FALSE;
        }
        else
        {
            for (u32 i = 0; i < write_count; ++i)
                writes[i].dstSet = set0;
            if (write_count)
                vkUpdateDescriptorSets(HWVK.device, write_count, writes, 0, nullptr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso.layout, R5_SET_COMPUTE_DRAW, 1,
                                    &set0, 0, nullptr);
        }
    }
    else if (set_ready && write_count)
    {
        HWVK.vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso.layout, R5_SET_COMPUTE_DRAW,
                                    write_count, writes);
        vkGpuProfiler::NotePushDescriptor();
    }

    if (set_ready)
    {
        if (indirect)
            vkCmdDispatchIndirect(cmd, args_buf, args_offset);
        else
            vkCmdDispatch(cmd, groupsX, groupsY, groupsZ);
    }
}

void R5_DispatchBindings::BarriersAfter(VkCommandBuffer cmd)
{
    VkBufferMemoryBarrier2 post[MaxWrites];
    u32 post_count = 0;
    if (set_ready)
    {
        //	The storage writes of this dispatch against every later consumer of
        //	each written live buffer - the next dispatch of a multi-run pass, the
        //	draws that read the lane, a readback copy, an indirect args read.
        for (u32 i = 0; i < live_count; ++i)
            if (live_written[i])
                r5_texel_buffer_barrier(post[post_count++], live_buffers[i], TRUE);
    }

    //	Restore every UAV to the layout the graphics path assumes, so the draw that reads this dispatch's
    //	output needs no special case. The batch adds nothing for a surface RenderTargetsVK did not create. The
    //	buffer barriers above go out in the same call. Inside a compute chain the restore waits for the chain's
    //	end (a full list restores immediately, as outside a chain).
    R5_ComputeBarrierBatch post_barriers;
    for (u32 i = 0; i < uav_count; ++i)
    {
        if (s_compute_chain.active)
        {
            R5_ComputeChain& c = s_compute_chain;
            u32 k = 0;
            while (k < c.count && c.images[k] != uav_images[i])
                ++k;
            if (k < c.count)
                continue;
            if (c.count < u32(R5_ComputeBarrierBatch::Cap))
            {
                c.images[c.count++] = uav_images[i];
                continue;
            }
        }
        post_barriers.Add(cmd, uav_images[i], FALSE);
    }
    post_barriers.Flush(cmd, post, post_count);
    if (ro_rest_sampled)
    {
        //	Same rule as the UAV restore above: a chain restores the depth target once, after its last run.
        if (s_compute_chain.active)
            s_compute_chain.depth_rest_owed = true;
        else
            RenderTargetsVK.Transition(cmd, RenderTargetsVK.DepthReadRestView(), FALSE);
    }
}

//	FALSE: there is nothing to record the dispatch into, or what it names is unusable.
static bool r5_dispatch_valid(VkShaderModule cs, BOOL indirect, VkBuffer args_buf, VkDeviceSize args_offset)
{
    //	No recording command buffer outside a valid frame (skipped or minimized
    //	frame, device loss): the same window every other R5 pass gates on.
    if (!FrameLoopVK.m_frame_valid)
        return false;
    if (VK_NULL_HANDLE == cs)
    {
        r5_report_gap("dispatch reached the backend with no compute shader bound");
        return false;
    }
    if (indirect && (VK_NULL_HANDLE == args_buf || 0 != (args_offset & 3)))
    {
        r5_report_gap("indirect dispatch has no args buffer or an unaligned offset - dispatch skipped");
        return false;
    }
    return true;
}

//	The one dispatch implementation behind vk_submit_dispatch and
//	vk_submit_dispatch_indirect: same close-the-scope, pipeline, descriptor and
//	UAV-restore path; only the final command (and the args barrier) differs.
static void r5_dispatch_common(CBackend& be, VkShaderModule cs, const R_constant_table* ctable,
                               CTexture* const* textures_cs, CTexture* const* uav_cs,
                               const vkState* state,
                               VK_ConstantBufferShadow* const* compute_constants,
                               u32 groupsX, u32 groupsY, u32 groupsZ,
                               BOOL indirect, VkBuffer args_buf, VkDeviceSize args_offset)
{
    //	CBackend cannot name R5_VK_StageOrdinal (shared header), so the UAV
    //	array's stage count is written out there; it has to match the ordinal
    //	the callers index it with.
    static_assert(CBackend::mtMaxUAVStages == R5_VK_STAGE_COUNT,
                  "CBackend::textures_uav must have one row per Vulkan resource stage");
    if (!r5_dispatch_valid(cs, indirect, args_buf, args_offset))
        return;

    //	vkCmdDispatch is illegal inside a vkCmdBeginRendering scope (VUID-vkCmdDispatch-renderpass). A
    //	graphics phase can leave one open when a compute pass runs between its draws, so close it here rather
    //	than assert; the next set_RT/ApplyRTandZB reopens whatever it needs, as set_RT_present does at the
    //	swapchain boundary. The pass identity is read before the close, because closing destroys it (End()
    //	nulls m_pass_name, and the clear-arm fallback stops speaking for a scope that is no longer open;
    //	VK_RenderScope::PassName): read here it names the phase this dispatch runs inside, read after End() it
    //	would name nothing or last frame's leftover latch.
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    const LPCSTR dispatch_pass = RenderScopeVK.PassName();
    if (RenderScopeVK.IsOpen())
    {
        RenderScopeVK.End(cmd);
        be.invalidate_RT();
    }

    VK_PipelineManager::Entry pso = PipelineManagerVK.GetCompute(cs, ctable);
    if (VK_NULL_HANDLE == pso.pipeline)
    {
        r5_report_gap("no compute pipeline for the recorded state - dispatch skipped");
        return;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pso.pipeline);

    R5_DispatchBindings bindings;
    if (!bindings.CollectConstants(ctable, compute_constants))
        return;
    bindings.CollectImages(cmd, pso, textures_cs, uav_cs, state, dispatch_pass);
    bindings.CollectBuffers(pso, textures_cs, uav_cs);
    bindings.BarriersBefore(cmd, indirect, args_buf);
    bindings.BindSetAndDispatch(cmd, pso, groupsX, groupsY, groupsZ, indirect, args_buf, args_offset);
    bindings.BarriersAfter(cmd);
}

void vk_submit_dispatch(CBackend& be, VkShaderModule cs, const R_constant_table* ctable,
                        CTexture* const* textures_cs, CTexture* const* uav_cs,
                        const vkState* state,
                        VK_ConstantBufferShadow* const* compute_constants,
                        u32 groupsX, u32 groupsY, u32 groupsZ)
{
    r5_dispatch_common(be, cs, ctable, textures_cs, uav_cs, state, compute_constants, groupsX, groupsY, groupsZ,
                       FALSE, VK_NULL_HANDLE, 0);
}

void vk_submit_dispatch_indirect(CBackend& be, VkShaderModule cs, const R_constant_table* ctable,
                                 CTexture* const* textures_cs, CTexture* const* uav_cs,
                                 const vkState* state,
                                 VK_ConstantBufferShadow* const* compute_constants,
                                 VkBuffer args_buf, VkDeviceSize args_offset)
{
    r5_dispatch_common(be, cs, ctable, textures_cs, uav_cs, state, compute_constants, 0, 0, 0,
                       TRUE, args_buf, args_offset);
}
