// vkDraw.cpp : draw submission - pipeline bind, descriptor writes, dynamic state.

#include "stdafx.h"

//	_BitScanForward64 / _BitScanReverse64, for the span of a narrowed buffer push, and the draw timer's clock.
#include <intrin.h>

#include "../xrRenderVK/vkDebugGate.h"
#include "vkDraw.h"
#include "vkFrameLoop.h"
//	The injected CResourceManager (VK_SetResourceManager) + FindTexture, for the name-driven
//	unbound-slot resolution below.
#include "../xrRender/ResourceManager.h"
#include "vkBarrier.h"
#include "vkPipeline.h"
#include "vkState.h"
#include "vkConstantRing.h"
#include "vkIndirectRing.h"
#include "vkConstantBuffer.h"
#include "vkSkinBones.h"
#include "vkSH_Texture.h" // MarkUsedThisFrame

// R5_VK_SHIFT_B: the b-register shift the descriptor set layout is built with.
#include "vkConstantTable.h"
#include "vkTexture.h"
#include "vkRenderTarget.h"
#include "vkLog.h"
#include "vkGpuProfiler.h" // push-descriptor / barrier counters
#include "vkDrawTimer.h"
#include "vkDraw_internal.h"

CResourceManager* r5_vk_resource_manager = nullptr;

//	Every texture the name lookup has returned, held until the resource manager changes: cached
//	descriptor ways keep the bare CTexture* across draws, and another thread may drop the last
//	other reference at any time. Render thread only.
xr_vector<ref_texture> r5_vk_named_textures;

// ---------------------------------------------------------------------------
// Per-command-buffer record memo. Consecutive draws are identical in nearly everything PrepareDrawVK
// records (pipeline, dynamic states, vertex/index binding) and R5 is CPU-bound at level scale, so a draw
// skips each command whose value equals the last one recorded. That is safe because dynamic state, the
// bound pipeline and the vertex/index bindings persist in the command buffer until changed or reset, and
// a pipeline bind only clobbers dynamic state the new pipeline declares static: every R5 pipeline is built
// from the single dynamic_states list in VK_PipelineManager::Build, so no bind clobbers any of it.
//
// The memo is dropped (VK_DrawStateCache::Reset) when the command buffer changes: a different handle or
// FrameLoopVK.record_serial (BeginFrame bumps it after every vkBeginCommandBuffer, so a recycled handle
// cannot pass for the same recording). A scope change on the same command buffer keeps it, since that
// state survives vkEndRendering/vkBeginRendering; only scope_generation moves. What a scope can change
// (extent, depth format, attachment formats, depth-has-stencil) is recompared per draw: the pipeline key
// reads the formats and R5_DynInputs carries VK_RenderScope::Generation.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The descriptor set is the one per-draw cost the memo above does not touch: the write list is rebuilt
// and pushed per draw (D3D11 binds a constant buffer once). Two layers cut that.
// VK_DrawStateCache::DescriptorDelta compares the assembled list by value against what the last push
// recorded into this command buffer (pBufferInfo/pImageInfo name storage rebuilt every assembly, so their
// pointers compare equal while naming different contents) and skips the push, or pushes only the span of
// uniform-buffer writes whose values moved. VK_DescAssemblyCache, in front of it, skips the assembly itself
// when a per-entry fingerprint proves none of the shader's declared inputs changed (the struct's comment
// lists them): within a state-sorted run of static draws (CRender::render_scene_static's flat sort)
// nothing is written between draws, so the list and the ring offset repeat. A clean assembly still owes
// the constant shadows their upload bookkeeping once; it gets that from whichever draw last rebuilt the
// list (R5_DrawPrep::RevalidateDescriptorWay's clean-check).
// ---------------------------------------------------------------------------

//	The four values vkCmdSetStencilOp takes, as one unit: one command records
//	them, so one comparison decides whether to record them.
struct VK_StencilOps
{
    VkStencilOp fail, pass, zfail;
    VkCompareOp func;
};

//	The blend constants (r5_set_blend_constants, vkDraw.h). A struct rather than float[4] so the state
//	cache's ChangedBytes can assign it.
struct VK_BlendConstants
{
    float v[4];
};

#if XR_PROFILER_ENABLED
//	Misses of the caches below (vkDrawTimer.h). Render thread only.
static R5_DrawCacheDiag s_diag_cache;

R5_DrawCacheDiag r5_vk_take_draw_cache_diag()
{
    const R5_DrawCacheDiag out = s_diag_cache;
    s_diag_cache = R5_DrawCacheDiag();
    return out;
}
#endif

//	Input signatures of the two per-draw steps that are pure functions of backend state: the pipeline
//	resolve and the dynamic-state record. Each holds by value every input the step reads (the list is the
//	contract; see the Gather functions in R5_DrawPrep). When a draw's gather is bytewise equal to the one
//	the step last completed on this command buffer, the step would compute the same key / dynamic values
//	and every Changed() in it would be false, so it is skipped. A value compare rather than a
//	setter-bumped generation on purpose: a setter nobody remembers to bump (the state block seeds half of
//	these fields directly, R_Backend_Runtime.h set_States) would be a silent rendering bug, while a field
//	missing from the gather is visible in this one place. Zeroed before filling so padding compares equal;
//	floats compare as bits.
struct R5_PipeInputs
{
    const void* vs;
    const void* ps;
    const void* gs;
    const void* hs;
    const void* ds;
    const void* state;
    u64 state_uid; // the pointer alone can be recycled by a freed-and-recreated state
    u64 decl_uid;  // 0 = no declaration (or a procedural VS, which ignores the declaration)
    u32 ps_compile_failed;
    u32 colorwrite_override;
    u32 colorwrite_mask;
    u32 fill_mode;
    u32 topology;
    u32 color_count;
    u32 color[4];
    u32 depth;
    u32 samples;
};

struct R5_DynInputs
{
    //	Render scope: extent, depth format, and (through the generation, which every scope open/close bumps) the
    //	depth-has-stencil answer, which also reads the shadow-map flag.
    u32 scope_generation;
    u32 extent_w, extent_h;
    u32 depth_format;
    //	Viewport
    float depth_min, depth_max;
    float vp_override_x, vp_override_y;
    //	Tile origin and clip flag of CBackend::set_ViewportRectOverride; zero outside one.
    float vp_origin_x, vp_origin_y;
    u32 vp_clip;
    //	Scissor; the rect is zeroed while the scissor is off, when it is not read.
    u32 scissor_enabled;
    s32 sc_x1, sc_y1, sc_x2, sc_y2;
    u32 device_w, device_h; // the rect rescale reads them
    //	Raster / depth
    u32 tessellated; // forces PATCH_LIST
    u32 topology;
    u32 cull_mode;
    u32 z_enable;
    u32 z_func;
    u32 z_write; // off the state block
    //	Stencil; the ops/masks/ref are zeroed while the test is off, when the record never reads them.
    u32 stencil_enable;
    u32 stencil_func, stencil_ref, stencil_mask, stencil_writemask, stencil_fail, stencil_pass, stencil_zfail;
    float blend_const[4]; // the value VK_DrawRecorder::current_blend_constants() answers now
};

struct VK_DrawStateCache
{
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    //	FrameLoopVK.record_serial of the recording the slots below describe. The handle alone cannot tell
    //	recordings apart: BeginFrame resets and re-begins the slot's buffer every round, and a frame loop
    //	rebuilt by a device reset may reuse a freed handle; an equal handle with a stale `primed` would skip
    //	every vkCmdSet* on a buffer that holds none (VUID-vkCmdDraw-None-07831 and friends).
    u64 record_serial = 0;
    u32 scope_generation = 0;
    //	PipelineManagerVK.PurgeEpoch() as last seen by this memo. A change means a module was
    //	destroyed/replaced or the pipelines were dropped, so the key/entry/pipeline/descriptor memos below may
    //	describe gone objects, and a recycled module or pipeline handle would still compare equal. Checked per
    //	draw, independent of the scope/cmd reset.
    u64 purge_epoch = 0;
    //	FALSE until a draw has recorded the whole dynamic-state block into this command buffer; the value
    //	slots mean nothing until then, so nothing may be skipped on their strength. The handle slots need no
    //	flag: VK_NULL_HANDLE never matches a bound handle.
    BOOL primed = FALSE;
    //	Same contract for the four stencil value slots, recorded only while the stencil test is on: `primed`
    //	can be TRUE (an earlier draw had the test off) while this command buffer has never been given a stencil
    //	op/mask/reference, and the slots then hold a previous command buffer's values.
    BOOL stencil_primed = FALSE;

    //	Pipeline lookup memo. VK_PipelineKey is memcmp-comparable by
    //	construction, so an unchanged key skips the FNV hash over its ~100
    //	bytes, the manager's lock and the map probe, not just the bind.
    VK_PipelineKey key;
    VK_PipelineManager::Entry entry;
    BOOL key_valid = FALSE;

    //	Signature memos (see R5_PipeInputs). `pipe_inputs` describes what `key`/`entry`/`pipeline` were
    //	resolved from (valid only while all three still hold that result); `dyn_inputs` what the dynamic-state
    //	slots below were last recorded for. Both die with the command buffer (Reset); the pipeline one also
    //	dies with a purge-epoch move and with any resolve that fails half way (it may have replaced key/entry).
    R5_PipeInputs pipe_inputs;
    R5_DynInputs dyn_inputs;
    BOOL pipe_inputs_valid = FALSE;
    BOOL dyn_inputs_valid = FALSE;
    BOOL pipe_tessellated = FALSE; // the resolve's `tessellated`, which the dynamic record also reads

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkViewport vp{};
    VkRect2D scissor{};
    VkCullModeFlags cull = 0;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    VkBool32 depth_test = VK_FALSE, depth_write = VK_FALSE;
    VkCompareOp depth_op = VK_COMPARE_OP_NEVER;
    VkBool32 stencil_test = VK_FALSE;
    VK_StencilOps stencil_ops{};
    u32 stencil_mask = 0, stencil_writemask = 0, stencil_ref = 0;
    VK_BlendConstants blend_const = {{0.0f, 0.0f, 0.0f, 0.0f}};

    VkBuffer vb = VK_NULL_HANDLE, ib = VK_NULL_HANDLE;
    VkDeviceSize vb_offset = 0, ib_offset = 0;

    //	The write list the last push recorded into this command buffer, by value.
    //	FALSE means the buffer's per-draw set contents are unknown and nothing may be
    //	skipped on the strength of the slots below - same contract as `primed`.
    BOOL desc_valid = FALSE;
    VkPipelineLayout desc_layout = VK_NULL_HANDLE;
    u32 desc_count = 0;
    //	How many of the leading writes are uniform-buffer writes (AssembleDescriptors() walks
    //	the cbuffers before anything else). Part of the shape: a partial push is
    //	only taken when it names the same leading run it recorded.
    u32 desc_buffer_count = 0;
    u32 desc_binding[R5_MaxDescriptorWrites];
    u32 desc_element[R5_MaxDescriptorWrites];
    VkDescriptorType desc_type[R5_MaxDescriptorWrites];
    VkDescriptorBufferInfo desc_buffer[R5_MaxDescriptorWrites];
    VkDescriptorImageInfo desc_image[R5_MaxDescriptorWrites];
    VkBufferView desc_texel[R5_MaxDescriptorWrites]; // the one view of a texel-buffer write

    //	Set 0 (the canonical samplers, SamplerCacheVK.CanonSet()) as this command buffer last bound it, or
    //	VK_NULL_HANDLE when unknown. Every graphics pipeline layout uses the same set-0 VkDescriptorSetLayout
    //	and set 0 is the lowest set, so a pipeline bind or a push/bind of a higher set never disturbs it (binding only
    //	disturbs higher sets): one bind per command buffer suffices. The handle changes when a console
    //	aniso/bias change rebuilds the set. Reset() and the PurgeEpoch reset in PrepareDrawVK clear it, like
    //	desc_valid.
    VkDescriptorSet canon_set = VK_NULL_HANDLE;

    //	Full re-arm for a new command buffer. Only the handles need clearing; `primed` covers every value
    //	slot. A scope switch on the same command buffer does not come here: vkCmdEndRendering/
    //	vkCmdBeginRendering leave pipeline, dynamic state, vertex/index and push descriptor bindings alone, so
    //	only scope_generation moves.
    void Reset(VkCommandBuffer c, u32 generation, u64 serial)
    {
        cmd = c;
        record_serial = serial;
        scope_generation = generation;
        primed = FALSE;
        stencil_primed = FALSE;
        key_valid = FALSE;
        pipe_inputs_valid = FALSE;
        dyn_inputs_valid = FALSE;
        entry = VK_PipelineManager::Entry();
        pipeline = VK_NULL_HANDLE;
        vb = ib = VK_NULL_HANDLE;
        vb_offset = ib_offset = 0;
        desc_valid = FALSE;
        canon_set = VK_NULL_HANDLE;
    }

    //	What a draw has to record so the per-draw set holds the list `w` (n writes, the first `buffers` of them
    //	uniform-buffer writes).
    //	  None    - this command buffer's per-draw set already holds exactly this list.
    //	  Buffers - it holds this list except for some of the leading uniform-buffer values; pushing the
    //	            writes named in `changed` completes it, because a push descriptor set updates
    //	            incrementally and every binding not written keeps its last pushed value. This is the
    //	            per-object constant change (a new ring offset on one or two blocks) with every texture and
    //	            sampler unchanged.
    //	  All     - anything else.
    //	The layout is part of the identity because binding a pipeline whose VkPipelineLayout is not compatible
    //	with the one a push descriptor set was pushed with invalidates the set. PrepareDrawVK drops the memo on
    //	a pipeline bind whose layout handle differs from desc_layout and keeps it when the handle is the same:
    //	layouts are deduplicated by binding signature, so one handle means identically defined set layouts,
    //	i.e. compatible.
    enum DescPush
    {
        DescPush_None,
        DescPush_Buffers,
        DescPush_All
    };

    //	`changed` is written only for DescPush_Buffers: bit i set means write i (i < buffers)
    //	holds a different value than the memo. R5_MaxDescriptorWrites is 64, so one u64 covers
    //	every possible leading run.
    DescPush DescriptorDelta(VkPipelineLayout layout, const VkWriteDescriptorSet* w, u32 n, u32 buffers,
                             u64& changed) const
    {
        static_assert(R5_MaxDescriptorWrites <= 64, "the changed-write mask is a u64");
        if (!desc_valid || desc_layout != layout || desc_count != n || desc_buffer_count != buffers)
            return DescPush_All;
        for (u32 i = buffers; i < n; ++i)
            if (!SameShape(i, w[i]) || !SamePayload(i, w[i]))
                return DescPush_All;
        u64 mask = 0;
        for (u32 i = 0; i < buffers; ++i)
        {
            //	The partial push writes the new list's own bindings, so they must be
            //	the ones the memo holds; only their values may move.
            if (!SameShape(i, w[i]))
                return DescPush_All;
            if (!SamePayload(i, w[i]))
                mask |= u64(1) << i;
        }
        changed = mask;
        return mask ? DescPush_Buffers : DescPush_None;
    }

    //	Called only where the push is actually issued, so the memo always names what the command buffer holds;
    //	a draw that returns early (no pipeline, ring full) leaves it describing the last real push.
    void DescriptorsRecorded(VkPipelineLayout layout, const VkWriteDescriptorSet* w, u32 n, u32 buffers)
    {
        desc_layout = layout;
        desc_count = n;
        desc_buffer_count = buffers;
        for (u32 i = 0; i < n; ++i)
            RecordWrite(i, w[i]);
        desc_valid = TRUE;
    }

    //	The partial push of DescPush_Buffers: only the writes in `changed` moved
    //	under the layout and shape already recorded. Any other write the push
    //	carried was compared equal to its slot, which therefore stays as it is.
    void BuffersRecorded(const VkWriteDescriptorSet* w, u64 changed)
    {
        for (u32 i = 0; changed; ++i, changed >>= 1)
            if (changed & 1)
                RecordWrite(i, w[i]);
    }

    //	Binding and type first: they decide which of the payload arrays is the
    //	live one, so a type change must be seen before any payload is read.
    BOOL SameShape(u32 i, const VkWriteDescriptorSet& w) const
    {
        return desc_binding[i] == w.dstBinding && desc_element[i] == w.dstArrayElement &&
               desc_type[i] == w.descriptorType;
    }

    BOOL SamePayload(u32 i, const VkWriteDescriptorSet& w) const
    {
        if (w.pBufferInfo)
        {
            const VkDescriptorBufferInfo& b = *w.pBufferInfo;
            return desc_buffer[i].buffer == b.buffer && desc_buffer[i].offset == b.offset &&
                   desc_buffer[i].range == b.range;
        }
        if (w.pImageInfo)
        {
            const VkDescriptorImageInfo& m = *w.pImageInfo;
            return desc_image[i].sampler == m.sampler && desc_image[i].imageView == m.imageView &&
                   desc_image[i].imageLayout == m.imageLayout;
        }
        if (w.pTexelBufferView)
            return desc_texel[i] == *w.pTexelBufferView;
        //	Neither payload: a write shape this compare does not model.
        //	Record it rather than guess.
        return FALSE;
    }

    void RecordWrite(u32 i, const VkWriteDescriptorSet& w)
    {
        desc_binding[i] = w.dstBinding;
        desc_element[i] = w.dstArrayElement;
        desc_type[i] = w.descriptorType;
        if (w.pBufferInfo)
            desc_buffer[i] = *w.pBufferInfo;
        else if (w.pImageInfo)
            desc_image[i] = *w.pImageInfo;
        else if (w.pTexelBufferView)
            desc_texel[i] = *w.pTexelBufferView;
    }

    //	TRUE when the command must be recorded - the value differs from the one
    //	recorded last, or nothing has been recorded into this buffer yet.
    template <class T>
    BOOL Changed(T& slot, const T& value)
    {
        return Changed(slot, value, primed);
    }

    //	`armed` is the flag that vouches for this slot: `primed` for the
    //	always-recorded states, `stencil_primed` for the stencil values.
    template <class T>
    BOOL Changed(T& slot, const T& value, BOOL armed)
    {
        if (armed && slot == value)
            return FALSE;
        slot = value;
        return TRUE;
    }

    //	Same, for the C structs Vulkan gives no operator==: all of them are trivially copyable and
    //	padding-free (VkViewport is six floats, VkRect2D four int32, VK_StencilOps four enums), so a byte
    //	compare is the whole comparison. Floats compare bitwise on purpose: each draw recomputes them from the
    //	same inputs, so equal inputs give identical bits.
    template <class T>
    BOOL ChangedBytes(T& slot, const T& value)
    {
        return ChangedBytes(slot, value, primed);
    }

    template <class T>
    BOOL ChangedBytes(T& slot, const T& value, BOOL armed)
    {
        if (armed && 0 == memcmp(&slot, &value, sizeof(T)))
            return FALSE;
        slot = value;
        return TRUE;
    }
};

// Live texel buffers. The shader bus (r5_bus_buffers.cpp, xrRenderPC_R5, which this layer cannot
// include) registers a resolver; the draw and dispatch paths ask it for the VkBufferView behind each
// Buffer<T> / RWBuffer<T> binding before falling back to HWVK's dummy view. The answer is a function of
// the bound alias CTexture's name, the declaring name and the binding's shape; the resolver matches the
// names ($user$busbuf_<id>, $user$busbufu_<id>, bus_<id>), which r5_is_bus_buffer_bind mirrors.
VK_TexelBufferResolver r5_vk_texel_resolver = nullptr;

void vk_set_texel_buffer_resolver(VK_TexelBufferResolver fn)
{
    r5_vk_texel_resolver = fn;
}

// TRUE for a binding the shader bus owns: the lane alias the blender bound
// ($user$busbuf_<id> / $user$busbufu_<id>) or the declaring name bus_<id>, the
// two spellings the resolver (r5_bus_buffers.cpp bus_buffer_resolve) accepts.
// Such a binding that resolves to nothing is an empty lane, not a missing binder.
static bool r5_is_bus_buffer_bind(const VK_BufferBind& bb, const CTexture* bound)
{
    return (bound && 0 == strncmp(bound->cName.c_str(), "$user$busbuf", 12)) ||
           0 == strncmp(bb.name.c_str(), "bus_", 4);
}

// A StructuredBuffer<T> SRV (vk_bind_structured_srv, vkDraw.h).
static bool r5_is_structured_srv(const VK_BufferBind& bb)
{
    return !bb.uav && VK_DESCRIPTOR_TYPE_STORAGE_BUFFER == bb.type;
}

// A view type satisfies a slot's declared dim the way TexturesVK.ViewFor does, which lets the descriptor
// walk use CTexture's resolved-view cache (SH_Texture.h m_vk_view*): each dim needs its own view type.
static bool r5_view_type_fits_dim(u32 view_type, u16 dim)
{
    switch (dim)
    {
    case R_constant::VK_DIM_CUBE:
        return VK_IMAGE_VIEW_TYPE_CUBE == view_type;
    case R_constant::VK_DIM_3D:
        return VK_IMAGE_VIEW_TYPE_3D == view_type;
    case R5_VK_DIM_2D_ARRAY:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY == view_type;
    default:
        return VK_IMAGE_VIEW_TYPE_2D == view_type;
    }
}

// ---------------------------------------------------------------------------
// Descriptor ASSEMBLY cache. VK_DrawStateCache above elides the PUSH when an assembled list matches what
// is already recorded into this command buffer, but only after rebuilding the list to know that. This
// cache sits in front of that: it remembers the list the last walk built (AssembleDescriptors' constants
// block, then its textures-and-samplers block) and, when every input the walk reads is proven unchanged,
// hands it back without re-running either walk (skipping the constant-ring upload decision,
// texture-view/sampler resolution and struct building, not merely the push).
//
// Correctness contract: these are every input the two walks (R5_DrawPrep::AssembleDescriptors) read.
// Nothing may claim "unchanged" without re-checking each of them on every draw.
//   1. ctable->m_VKBlocks: which cbuffer slots the bound shader declares. A pure function of the ctable
//      pointer: CBackend::set_Constants (vkR_Backend_Runtime.h) early-returns when the same ctable
//      rebinds, so this list and each block's ActiveSize() (dep. 2) cannot change while `ctable` holds
//      the same pointer.
//   2. m_aStageConstants[bt][index] .Changed()/.RingFrame()/.RingSize()/.ActiveSize()/.RingBuffer()/
//      .RingOffset(): CBackend's active pointer for one declared cbuffer slot, reseated by
//      set_Constants onto the bound table's own vk_block_record::shadow (r_constants.h), never shared
//      with another table. Dependency 1 proves the pointer cannot move while `ctable` is unchanged, so
//      the clean-check re-tests the shadow's Changed()/RingFrame()/RingSize() triple (a redraw of the
//      same shader can have re-set a constant, or lost its ring slice to a new frame) and compares the
//      live (buffer, offset, size) with the cached VkDescriptorBufferInfo byte for byte.
//   3. pso.samplers (*VK_SamplerBind): which texture/sampler slots the shader declares and their
//      (stage, slot, type) triples. A pure function of the ctable, resolved once in VK_PipelineManager
//      and handed back by pointer; part of the cache key (way.samplers == pso.samplers).
//   4. textures_ps/vs/gs/hs/ds/cs[slot]: the CTexture* each SAMPLED_IMAGE binding resolves to. Written by
//      CBackend::set_Textures (real changes only) and zeroed by CBackend::Invalidate
//      (OnFrameBegin/OnFrameEnd). Neither notifies this cache, so it re-reads the live slot every draw
//      through the walk's own find_texture lookup and compares it with the value the entry was built
//      from: a fingerprint, not a notified generation.
//   5. The texture's surface: the slot's VkImage, re-read every draw even when the CTexture*
//      (4) is unchanged, so a texture mutated in place (stream/resize keeping the same object) still
//      invalidates the entry. The handle alone is not enough: the allocator may hand a recreated target
//      its predecessor's VkImage value, so the entry also keeps the texture's vk_view_token(), which
//      every pSurface write (surface_set, hence every render-target recreate) moves.
//   6. state->samplers[stage][slot]: the VkSampler each SAMPLER binding resolves to (state ==
//      CBackend::state cast to vkState*). Not re-read: `state` is part of the cache key
//      (way.state_uid == draw_state->uid), and a vkState's sampler array is filled once by InitSamplers
//      and rewritten only by VK_RefreshStateSamplers (vkState.cpp) and, for its derived copies of a pass
//      state, by derived_state (r5_bus_mask.cpp), which recopies them once the sweep generation moved.
//      r5_sync_sampler_generation runs the sweep on an r__tf_aniso/r__tf_mipbias change, and the new
//      generation invalidates this whole cache via sampler_generation. An unchanged pointer plus generation
//      proves an unchanged handle.
//   7. pso.layout: the descriptor set layout the writes are pushed against; part of the cache key with
//      ctable and samplers (both imply it, as GetLayoutEntry builds all three from the same ctable). That a
//      pipeline bind drops the push memo is VK_DrawStateCache::desc_valid's rule above; this cache only
//      has to agree with it.
//   8. The name-driven fallback (r5_find_named_texture): when find_texture returns null the walk falls
//      back to a lookup of s.name in the resource manager's registry. A texture
//      can register under a watched name between two draws while the CBackend slot stays null, so the
//      registry carries a generation (CResourceManager::TextureRegistryGen, bumped under creationGuard
//      on every insert and erase). An entry that took this path is marked `name_fallback` with the
//      generation read before its lookup; the cached result (a texture or null) stays valid only while
//      the slot is still null, the generation is unchanged and the resolved texture's surface is
//      unchanged. The object itself stays alive because r5_vk_named_textures holds it.
//   9. The live texel-buffer view a Buffer<T> binding resolves to (vk_set_texel_buffer_resolver) and the
//      slice bound for a StructuredBuffer SRV; see Entry::bind.
//  10. Whether the open scope has the sampled image bound as a target (VK_RenderScope::BlocksSampling): the
//      entry then names no image, and it changes with the scope while every dependency above stands still.
// Not a dependency: dynamic state (VK_DrawStateCache's own slots), vertex/index buffer bindings and the
// pipeline handle itself; none feed a VkWriteDescriptorSet.
//
// Per-part validity: every fingerprint above is still re-checked, but a miss invalidates only its own
// half of the list. Ring offsets (dep. 2) move on most draws (the constant ring restarts every frame), so
// one flag covering both halves would cap the cache at the push-elision rate.
//   - A constant-buffer entry (dep. 2) is refreshed from its live shadow every draw and never
//     fingerprint-compared against a cached value, so it cannot itself force a rebuild. This yields the
//     exact bytes a full AssembleDescriptors() would: the write's pBufferInfo already points at the
//     entry's slot in the persistent `buffers` array, so overwriting that slot (buffer/offset/range read
//     fresh through AssembleDescriptors()'s own upload-or-not branch) equals rebuilding from nothing.
//     Only a binding (shadow pointer, dstBinding, descriptorType) is cached, and dep. 1 proves it cannot
//     change while `same_shader` holds.
//   - A storage-image entry always names the permanent stand-in, so it has nothing to re-check.
//   - Every other entry (deps 3-10) is validated in full. On a `same_shader` draw a miss (a sampled
//     image's texture, surface, view token, bound-target state or name fallback; a restored way's
//     sampler; a Buffer<T> view or StructuredBuffer slice) re-resolves the missed entries in place
//     (AssembleDescriptors()'s partial mode: the same per-entry code as a full walk, so the view lookup
//     and dim check are unchanged, MarkUsedThisFrame still fires and each write keeps pointing at its own
//     slot of the way's arrays). A partial walk also writes every storage-image entry again. A shader
//     change, or a partial walk that does not land on the cached entry count, falls back to a full
//     AssembleDescriptors().
//
// Ways. What is cached is the host-side write list (the VkWriteDescriptorSet array plus the buffer/image
// infos it points into), not a VkDescriptorSet: a shader of <= maxPushDescriptors bindings is pushed
// (vkCmdPushDescriptorSet copies the writes at record time), and a set-0 fallback layout (pso.set0) takes
// a fresh set from FrameLoopVK.AllocSet0 on every push-memo miss and rewrites dstSet in the list in
// place. So no cached object outlives a frame slot's descriptor pool or is read by the GPU while
// rewritten.
// A single slot thrashes when draw order alternates between a few shaders (A B A B ...), so the cache is
// R5_DescWays self-contained ways (VK_DrawRecorder::desc_ways) in R5_DescSets sets, LRU inside a set, each exactly the
// single-slot structure (own arrays, own pBufferInfo/pImageInfo targets, so switching ways moves no data).
// The key picks the set, so a lookup probes R5_DescSetWays headers. A key hit on the most
// recently used way behaves as the single slot did. A key hit on another way (a "restore") runs the same
// per-entry validation on that way's list, so deps 2/4/5/8 are re-read live; two more guards cover what
// a longer-dormant list could miss:
//   - Pointer/handle recycling: entries hold CBackend shadow pointers into the ctable, so the key names
//     the ctable and the state by identity (R_constant_table::vk_uid, vkState::uid), not by address:
//     those are never reused, and the ctable's moves again whenever its blocks are rebuilt, so a freed
//     object's address coming back, or a table cleared and refilled in place, can never match an older
//     list. The key also holds the samplers list pointer and a VkPipelineLayout.
//     PipelineManagerVK.PurgeEpoch() moves when a module is retired or the layout table is cleared (level
//     unload destroys the pipeline layouts and textures); every way is dropped when it moves. A way
//     unused for more than R5_DescWayMaxAgeFrames frames is also dropped, bounding how long a recycled
//     texture/view handle could be compared against an old list.
//   - Dep. 6 on a restore: the VkSampler of every SAMPLER entry is re-read from the live state (a handful
//     of array reads, restores only) instead of trusting pointer identity of `state` across draws that
//     touched other states in between.
// Ring offsets are never cached (refreshed every draw).
//	Way headers, split out of VK_DescAssemblyCache: a lookup probes the key, LRU stamp and age of every way of
//	a set, and with those inside the multi-KB payload each probe landed on another cache line. Here they are one
//	contiguous array (56 bytes a way). VK_DrawRecorder::desc_hdr[k] describes desc_ways[k]; the two are always used
//	together.
struct VK_DescWayHeader
{
    //	Cache key: which shader (and pipeline layout) the list below was built for. A miss on any of the four
    //	is a different shader by construction, and the list is rebuilt from nothing. The table and the state
    //	are named by identity (0 for none); see "Pointer/handle recycling" above.
    u64 ctable_uid = 0;
    const xr_vector<VK_SamplerBind>* samplers = nullptr;
    u64 state_uid = 0;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    //	s_sampler_sweep_gen at build time. A sampler entry is never re-read
    //	(dependency 6), so a sweep that rewrote state->samplers in place has to
    //	invalidate the whole list instead.
    u32 sampler_generation = 0;
    //	FALSE until the first successful assembly - same "nothing may be
    //	trusted yet" contract VK_DrawStateCache::primed/desc_valid use.
    BOOL valid = FALSE;
    //	LRU stamp (VK_DrawRecorder::desc_way_clock): written when this way stops being the most
    //	recently used one.
    u64 stamp = 0;
    //	Age: the frame this way last served a draw.
    u32 last_frame = 0;
};

struct VK_DescAssemblyCache
{
    //	The list itself: storage the cached VkWriteDescriptorSet entries'
    //	pBufferInfo/pImageInfo point into. It has to outlive the draw that
    //	built it, since a later clean draw reuses it untouched.
    u32 write_count = 0;
    VkDescriptorBufferInfo buffers[R5_MaxDescriptorWrites];
    VkDescriptorImageInfo images[R5_MaxDescriptorWrites];
    //	Storage for the VkBufferView a live texel-buffer write names
    //	(pTexelBufferView == &views[i]); set once with the entry, like images.
    VkBufferView views[R5_MaxDescriptorWrites];
    VkWriteDescriptorSet writes[R5_MaxDescriptorWrites];

    //	One fingerprint per entry in writes[0..write_count), same order,
    //	naming exactly the live inputs that produced it - dependencies 2 and
    //	4/5/6/8 above. Re-checked in full every draw before an image/sampler
    //	entry is trusted, or refreshed unconditionally for a buffer entry;
    //	see R5_DrawPrep::RevalidateDescriptorWay's per-part validity block.
    struct Entry
    {
        BOOL is_buffer = FALSE;
        //	Stable for as long as `ctable` (the cache key) is cached: this is the bound table's own
        //	vk_block_record::shadow address (r_constants.h), which does not move while that table stays alive and
        //	bound (m_VKBlocks is only appended to during parse_vk/merge, before a table is handed to set_Constants
        //	for drawing). The record holds one shadow per recorder; this is the one set_Constants seated.
        VK_ConstantBufferShadow* shadow = nullptr;
        //	--- texture/sampler entry (dependencies 3/4/5/6/8) ---
        u8 stage = 0;
        u8 slot = 0;
        VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
        CTexture* texture = nullptr;      // raw find_texture() result at build time; SAMPLED_IMAGE only
        VkImage surface = VK_NULL_HANDLE; // resolved from `texture` at build time; SAMPLED_IMAGE only
        //	CTexture::vk_view_token() as of this entry's build, read BEFORE the surface
        //	(texture non-null only). A recycled VkImage value cannot hide a surface write:
        //	every one moves the token. The token this entry's own view-cache fill produces
        //	is folded in at build time (AssembleDescriptors), so only a later write mismatches.
        u32 view_token = 0;
        bool bound_target = false;  // dependency 10: built while `surface` was a target of the open scope
        BOOL name_fallback = FALSE; // dependency 8 fired for this entry (slot was null at build; see below)
        //	r5_vk_resource_manager->TextureRegistryGen() read BEFORE the name lookup that
        //	produced `texture`/`surface` (only meaningful when name_fallback). The
        //	fallback result stays valid while the CBackend slot is still null AND the
        //	registry generation still matches this AND the resolved texture's surface
        //	is unchanged. A null `texture` is a cached "no such registered texture".
        u64 name_fallback_reg_gen = 0;
        //	--- texel-buffer SRV entry (dependency 9) ---
        //	The VK_BufferBind of a graphics Buffer<T> binding (null for every
        //	other entry), with the view and creation token the resolver answered
        //	at build time. A buffer's create, resize and recreate each move the
        //	token (a recycled VkBufferView handle compares equal otherwise), so
        //	the clean-check re-resolves and compares both every draw; (stage,
        //	slot) above name the CBackend slot whose alias CTexture it reads.
        //	Also set for a StructuredBuffer SRV, which carries no token: its
        //	cached buffer info is compared with the slice bound for it now.
        const VK_BufferBind* bind = nullptr;
        VkBufferView texel_view = VK_NULL_HANDLE;
        u64 texel_token = 0;
    };
    Entry entries[R5_MaxDescriptorWrites];
};
//	Way count. Fewer ways thrash: when the per-frame set of distinct (ctable, samplers, state, layout) keys
//	exceeds the ways, every miss evicts a still-usable way. A way costs ~14 KB of the recorder's storage
//	(~3.6 MB at 256 ways) plus a 56-byte header. The probe loop runs only when the most recently used way did not
//	match and reads one set, so its cost does not grow with the way count. Nothing else depends on the
//	count: the key, LRU stamps, age cut-off and purge-epoch invalidation are per way.
static constexpr u32 R5_DescSets = 64;
static constexpr u32 R5_DescSetWays = 4;
static constexpr u32 R5_DescWays = R5_DescSets * R5_DescSetWays;
static_assert(0 == (R5_DescSets & (R5_DescSets - 1)), "the set index is cut from a hash");
//	First way of the set a key belongs to. The other parts of the key follow from the constant table, so they are
//	compared but not hashed. Both uids are small counters: each goes through a full-avalanche finalizer (splitmix64).
static u32 r5_desc_set_base(u64 ctable_uid, u64 state_uid)
{
    auto mix = [](u64 x)
    {
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    return u32(mix(mix(ctable_uid) ^ state_uid) & (R5_DescSets - 1)) * R5_DescSetWays;
}
//	A way unused for more than this many frames is dropped at lookup. Texture and
//	view retirement is frame-delayed, and a dormant list names handles that were
//	live when it was built: this bounds the window in which a recycled handle
//	could be compared against it. Ways of the working set are touched every frame.
static constexpr u32 R5_DescWayMaxAgeFrames = 2;

//	A console r__tf_aniso / r__tf_mipbias change bumps SamplerCacheVK's generation; the next frame's Begin
//	rewrites every live vkState's samplers against the new values before anything reads them. The
//	superseded VkSamplers are retired against the open frame's timeline value inside
//	VK_RefreshStateSamplers and freed here once the GPU has passed it. Render thread only.
static u32 s_sampler_sweep_gen = 0;
void r5_sync_sampler_generation()
{
    const u32 gen = SamplerCacheVK.Generation();
    if (gen != s_sampler_sweep_gen)
    {
        VK_RefreshStateSamplers(gen);
        s_sampler_sweep_gen = gen;
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK samplers: states re-resolved for aniso %u bias %.2f (generation %u) | live %u",
                    SamplerCacheVK.GetMaxAnisotropy(), SamplerCacheVK.GetMipLodBias(), gen,
                    SamplerCacheVK.LiveCount());
    }
    //	Set 0 follows the same generation the sweep above just consumed: a console
    //	aniso/bias change swaps in a set whose samplers carry the new value, so the
    //	canonical samplers move with every other sampler instead of freezing at the
    //	value they were built with. One compare when nothing changed.
    SamplerCacheVK.SyncCanon(gen);
    if (SamplerCacheVK.HasRetired())
    {
        static u32 s_last_collect_frame = 0xFFFFFFFFu;
        if (Device.dwFrame != s_last_collect_frame)
        {
            s_last_collect_frame = Device.dwFrame;
            SamplerCacheVK.CollectGarbage();
        }
    }
}

//	The generation every live vkState's samplers were last re-resolved at, for copies of a state's samplers.
u32 r5_sampler_sweep_generation()
{
    return s_sampler_sweep_gen;
}

//	Audit of the canonical samplers (smp_nofilter / smp_rtlinear, set 0), under RenderDebug::Enabled(). A
//	shader's canonical sampler comes from the canonical set whatever its blender or R5 pass programmed into
//	the state; this logs once per (state, sampler) every case where that is not a no-op: a state that never
//	programmed the slot, or whose min/mag/mip filter, addresses, comparison, LOD range or border colour
//	differ. W is not compared: both canonical samplers sample 2D images, where it is unobservable and the
//	R5 passes leave it defaulted. mipLodBias and anisotropy are the console-folded values and never part of
//	the comparison. The provenance table in vkSamplerCache.cpp is the static half of this; an empty log is
//	the live half.
static void r5_audit_canon_samplers(const VK_PipelineManager::Entry& pso, const vkState* state,
                                    LPCSTR vs_name, LPCSTR ps_name)
{
    if (!pso.canon_samplers)
        return;
    static struct
    {
        const vkState* state;
        u32 binding;
    } s_seen[96];
    static u32 s_seen_count = 0;
    for (const VK_SamplerBind& s : *pso.canon_samplers)
    {
        const VK_SamplerDesc want = r5_canon_sampler_desc(s.binding);
        const VkSampler held = (state && s.stage < R5_SS_COUNT && s.slot < R5_MAX_SAMPLER_SLOTS)
                                   ? state->samplers[s.stage][s.slot]
                                   : VK_NULL_HANDLE;
        VK_SamplerDesc got;
        LPCSTR why = nullptr;
        if (VK_NULL_HANDLE == held)
            why = "its state never programmed the slot (the per-draw set fed the fallback sampler there)";
        else if (!SamplerCacheVK.Find(held, got))
            why = "its state holds a sampler the cache does not own";
        else if (got.filter != want.filter || got.addressU != want.addressU || got.addressV != want.addressV ||
                 got.comparisonFunc != want.comparisonFunc || got.minLod != want.minLod ||
                 got.maxLod != want.maxLod || got.borderColor != want.borderColor)
            why = "its state differs from the canonical sampler";
        if (!why)
            continue;
        bool seen = false;
        for (u32 i = 0; i < s_seen_count && !seen; ++i)
            seen = s_seen[i].state == state && s_seen[i].binding == s.binding;
        if (seen)
            continue;
        if (s_seen_count < u32(std::size(s_seen)))
            s_seen[s_seen_count++] = {state, s.binding};
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK canon set: '%s' (set 0 binding %u) in shader '%s': %s - the canonical sampler replaces it "
                    "[canonical filter 0x%02X addr %u/%u/%u; state filter 0x%02X addr %u/%u/%u]",
                    s.name.c_str(), s.binding, ps_name ? ps_name : (vs_name ? vs_name : "?"), why,
                    want.filter, want.addressU, want.addressV, want.addressW,
                    held ? got.filter : 0u, held ? got.addressU : 0u, held ? got.addressV : 0u, held ? got.addressW : 0u);
    }
}

//	The recorder's L1 in front of PipelineManagerVK.GetGraphics(). The per-draw memo in PrepareDrawVK holds
//	one key, so a batch alternating between shaders missed it on most switches and took the manager's mutex
//	and hash probe each time. These direct-mapped slots answer those misses locally; there are several per
//	pipeline for a scene's few hundred, so most have one to themselves. All are dropped when the
//	manager's purge epoch moves: a retired module or layout can come back under the same handle, and the
//	key compares equal by value.
struct R5_PsoL1Slot
{
    VK_PipelineKey key;
    VK_PipelineManager::Entry entry;
    BOOL valid = FALSE;
};
static constexpr u32 R5_PsoL1Bits = 10;
static constexpr u32 R5_PsoL1Slots = 1u << R5_PsoL1Bits;

static u32 r5_pso_l1_index(const VK_PipelineKey& k)
{
    //	Module/declaration identities, then the scalar fields that separate
    //	pipelines sharing those. A collision only costs one GetGraphics call; the
    //	full key compare in VK_DrawRecorder::pso_l1_get keeps it correct.
    u64 h = u64(uintptr_t(k.vs));
    h = h * 0x9E3779B97F4A7C15ull + u64(uintptr_t(k.ps));
    h = h * 0x9E3779B97F4A7C15ull + u64(uintptr_t(k.gs));
    h = h * 0x9E3779B97F4A7C15ull + u64(uintptr_t(k.hs));
    h = h * 0x9E3779B97F4A7C15ull + u64(uintptr_t(k.ds));
    h = h * 0x9E3779B97F4A7C15ull + k.decl_uid;
    h = h * 0x9E3779B97F4A7C15ull + (u64(k.blend_sig) | (u64(k.fill_mode) << 32));
    h = h * 0x9E3779B97F4A7C15ull + (u64(k.color_count) | (u64(k.samples) << 8) |
                                     (u64(k.color[0]) << 16) | (u64(k.depth) << 40));
    return u32((h * 0x9E3779B97F4A7C15ull) >> (64 - R5_PsoL1Bits));
}

// ---------------------------------------------------------------------------
// The recorder.
// ---------------------------------------------------------------------------

//	TRUE once DrawRecorderVK's constructor has run. Constant-initialized, so any constructor may read it.
static bool s_draw_recorder_constructed = false;

//	What one backend has recorded into its command buffer, and the caches in front of that recording
//	(CBackend::vk_recorder). The texel resolver, the resource manager and its named textures, the sampler sweep
//	generation and the compute chain serve every backend and are not part of it.
//
//	The constructor is not constexpr, so the recorder is initialized at startup: it and its descriptor ways sit in
//	zero-filled storage and take no room in the executable. The constructor leaves the descriptor arrays alone. Do
//	not add `{}` to desc_ways: that would write all of its ~3.4 MB at startup.
struct VK_DrawRecorder
{
    VK_DrawStateCache draw;

    //	The descriptor assembly cache ("Ways" in VK_DescAssemblyCache's comment). desc_hdr[k] describes desc_ways[k].
    VK_DescAssemblyCache desc_ways[R5_DescWays];
    VK_DescWayHeader desc_hdr[R5_DescWays];
    u32 desc_mru = 0;              // way that served the previous draw
    u64 desc_way_clock = 0;        // LRU clock, ticks on every most-recently-used change
    u64 desc_ways_purge_epoch = 0; // PipelineManagerVK.PurgeEpoch() the ways were built under

    R5_PsoL1Slot pso_l1[R5_PsoL1Slots];
    u64 pso_l1_epoch = 0;

    //	r5_set_blend_constants. blend_constants_frame is the engine frame the value was set in; a value from another
    //	frame reads as zeros, which is the per-frame reset. No per-frame hook in this file runs unconditionally, and
    //	resetting with the draw cache would wipe a live value when a frame splits its command buffer.
    VK_BlendConstants blend_constants = {{0.0f, 0.0f, 0.0f, 0.0f}};
    u32 blend_constants_frame = 0;

    //	vk_bind_structured_srv
    u32 structured_srv_index = 0;
    VkDescriptorBufferInfo structured_srv = {VK_NULL_HANDLE, 0, 0};

    //	Viewport depth range (vk_set_viewport_depth)
    float depth_min = 0.f;
    float depth_max = 1.f;

    u32 draws_submitted = 0; // vk_draws_submitted

    VK_SkinBonesState skin;

    u32 index = 0; // slot in R_constant_table::vk_block_record::shadow

    VK_DrawRecorder()
    {
        skin.recorder = index;
        s_draw_recorder_constructed = true;
    }

    VK_BlendConstants current_blend_constants() const
    {
        static const VK_BlendConstants zero = {{0.0f, 0.0f, 0.0f, 0.0f}};
        return blend_constants_frame == Device.dwFrame ? blend_constants : zero;
    }

    // The slice bound for this structured buffer, or null when it reads the dummy.
    const VkDescriptorBufferInfo* structured_srv_slice(const VK_BufferBind& bb) const
    {
        return (VK_NULL_HANDLE != structured_srv.buffer && structured_srv_index == bb.index) ? &structured_srv : nullptr;
    }

    void invalidate_desc_ways()
    {
        for (VK_DescWayHeader& w : desc_hdr)
            w.valid = FALSE;
    }

    VK_PipelineManager::Entry pso_l1_get(const VK_PipelineKey& key, u64 purge_epoch, const VK_PipelineBuildInfo& info)
    {
        if (pso_l1_epoch != purge_epoch)
        {
            pso_l1_epoch = purge_epoch;
            for (R5_PsoL1Slot& s : pso_l1)
                s.valid = FALSE;
        }
        R5_PsoL1Slot& slot = pso_l1[r5_pso_l1_index(key)];
        if (slot.valid && slot.key == key)
            return slot.entry;
#if XR_PROFILER_ENABLED
        ++s_diag_cache.l1_misses;
#endif
        slot.entry = PipelineManagerVK.GetGraphics(key, info);
        slot.key = key;
        //	A VK_NULL_HANDLE is either a permanent failure, which the manager caches
        //	itself, or a transient OOM that must be retried after its backoff; only
        //	a real pipeline is worth memoising here.
        slot.valid = (VK_NULL_HANDLE != slot.entry.pipeline) ? TRUE : FALSE;
        return slot.entry;
    }
};

VK_DrawRecorder DrawRecorderVK;

void VK_SetResourceManager(CResourceManager* rm)
{
    DrawRecorderVK.invalidate_desc_ways(); // the only recorder
    r5_vk_named_textures.clear();
    r5_vk_resource_manager = rm;
}

void vk_draw_state_invalidate(CBackend& be)
{
    //	No live command buffer is VK_NULL_HANDLE, so the next draw takes the cmd_changed path in PrepareDrawVK.
    be.vk_recorder->draw.cmd = VK_NULL_HANDLE;
}

void r5_set_blend_constants(CBackend& be, const float rgba[4])
{
    VK_DrawRecorder& rec = *be.vk_recorder;
    memcpy(rec.blend_constants.v, rgba, sizeof(rec.blend_constants.v));
    rec.blend_constants_frame = Device.dwFrame;
}

void r5_blend_constants_reset(CBackend& be)
{
    //	The constructor of the global RCache gets here through CBackend::Invalidate, possibly before DrawRecorderVK's
    //	own has run. The recorder is not touched then: it comes up with the constants reset.
    if (!s_draw_recorder_constructed)
        return;
    VK_DrawRecorder& rec = *be.vk_recorder;
    memset(rec.blend_constants.v, 0, sizeof(rec.blend_constants.v));
    rec.blend_constants_frame = Device.dwFrame;
}

void vk_bind_structured_srv(CBackend& be, u32 resource_index, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize range)
{
    VK_DrawRecorder& rec = *be.vk_recorder;
    rec.structured_srv_index = resource_index;
    rec.structured_srv = {buffer, offset, range};
}

void vk_unbind_structured_srv(CBackend& be)
{
    be.vk_recorder->structured_srv.buffer = VK_NULL_HANDLE;
}

void vk_set_viewport_depth(CBackend& be, float depth_min, float depth_max)
{
    VK_DrawRecorder& rec = *be.vk_recorder;
    rec.depth_min = depth_min;
    rec.depth_max = depth_max;
}

void vk_get_viewport_depth(const CBackend& be, float& depth_min, float& depth_max)
{
    const VK_DrawRecorder& rec = *be.vk_recorder;
    depth_min = rec.depth_min;
    depth_max = rec.depth_max;
}

u32 vk_draws_submitted(const CBackend& be)
{
    return be.vk_recorder->draws_submitted;
}

u32 vk_recorder_index(const CBackend& be)
{
    return be.vk_recorder->index;
}

VK_SkinBonesState& vk_skin_state(CBackend& be)
{
    return be.vk_recorder->skin;
}

void vk_skin_reset()
{
    VK_SkinBonesState& st = DrawRecorderVK.skin; // the only recorder
    for (VK_SkinCacheEntry& e : st.table)
        e = VK_SkinCacheEntry();
    vk_skin_clear_pending(st);
}

struct R5_DrawPrep;

//	The descriptor stage of one draw: the cache way SelectDescriptorWay picked, the draw state the way is keyed
//	on, and what the revalidation found, which the commit and the push read afterwards. `dh` and `dc` name
//	storage in the way arrays; the list is never copied.
struct R5_DescDraw
{
    R5_DrawPrep& p;
    const vkState* draw_state;
    BOOL restored;
    VK_DescWayHeader& dh;
    VK_DescAssemblyCache& dc;
    //	True when the whole list must be walked again: the shader changed (RevalidateDescriptorWay), or an entry
    //	could not be re-resolved in place.
    BOOL full_rebuild;
    //	Entries that failed validation this draw (sampled images, samplers, buffer resources): bit i =
    //	dc.entries[i] (R5_MaxDescriptorWrites is 64, so a u64 covers every entry). Each failed entry is re-resolved
    //	on its own (AssembleDescriptors()'s partial mode) instead of the first failure forcing a whole-list rebuild.
    u64 stale_mask = 0;
    u32 stale_count = 0;
    u32 buffer_entry_count = 0;
};

//	The inputs a sampled image entry was resolved from, for its fingerprint (VK_DescAssemblyCache::Entry). A
//	SAMPLER entry keeps the defaults, which the clean-check never reads (dependency 6).
struct R5_SampledInputs
{
    CTexture* texture = nullptr;
    VkImage surface = VK_NULL_HANDLE;
    bool name_fallback = false;
    u64 reg_gen = 0;
    u32 view_token = 0;
    bool bound_target = false;
};

//	One draw's per-step state. PrepareDrawVK builds it on its stack and every step reads and fills it; it is a
//	friend of CBackend (R_Backend.h) so the steps can read the recorded draw state. Nothing in it is a copy of
//	backend or cache data: `be` and `rec` are references, `pso` is the one pipeline entry the draw resolved.
struct R5_DrawPrep
{
    CBackend& be;
    VK_DrawRecorder& rec; // be.vk_recorder
    VkCommandBuffer cmd;
    u64 purge_epoch;
    VK_PipelineManager::Entry pso;
    bool tessellated;

    static void GatherPipeInputs(const CBackend& be, R5_PipeInputs& in);
    static void GatherDynInputs(const CBackend& be, const VK_DrawRecorder& rec, R5_DynInputs& in);
    //	The steps of PrepareDrawVK, in the order it runs them. FALSE = skip the draw.
    static BOOL OpenDraw(R5_DrawPrep& p);
    //	Both steps below are pure functions of the inputs gathered here (R5_PipeInputs / R5_DynInputs). When the
    //	gather equals the one the step last completed on this command buffer the step is skipped: the pipeline is
    //	already resolved, bound and named by c.entry, and every dynamic-state slot already holds what the record
    //	would compute. Per-draw inputs that are NOT in either gather - geometry binding, constant-ring offsets,
    //	textures, the descriptor list - are handled by the steps after these two, every draw.
    static ICF BOOL ResolvePipeline(R5_DrawPrep& p);
    static ICF void RecordDynamicState(R5_DrawPrep& p);
    static R5_DescDraw SelectDescriptorWay(R5_DrawPrep& p);
    static BOOL RefreshDescriptorList(R5_DescDraw& dd);
    static void BindCanonSet(R5_DrawPrep& p);
    static BOOL PushDescriptors(R5_DescDraw& dd);
    static void BindGeometry(R5_DrawPrep& p, BOOL indexed);

    //	Not a step: the submit functions call it for every direct draw, once PrepareDrawVK returned TRUE; a group goes
    //	indirect only when there is nothing to fold. Returns the base vertex (indexed) or first vertex (non-indexed) to
    //	issue the draw with.
    static u32 FoldVertexBase(CBackend& be, VK_DrawStateCache& c, VkCommandBuffer cmd, u32 base);

    //	Pieces of the steps above.
    //	A VS with no vertex inputs (system values only, such as SV_VertexID) fetches nothing through the vertex buffer
    //	and declaration the backend still holds.
    static bool ProceduralVS(const CBackend& be)
    {
        return be.m_pVSSignature && be.m_pVSSignature->empty();
    }
    static ICF VkDeviceSize VertexStreamOffset(CBackend& be);
    static ICF void BindVertexStream(CBackend& be, VK_DrawStateCache& c, VkCommandBuffer cmd, VkDeviceSize offset);
    static BOOL LookupAndBindPipeline(R5_DrawPrep& p);
    static void EmitDynamicState(R5_DrawPrep& p);
    static void RevalidateDescriptorWay(R5_DescDraw& dd);
    static BOOL CommitDescriptorList(R5_DescDraw& dd);
    static BOOL AssembleDescriptors(const R5_DescDraw& dd, u32& out_count, u64 partial_mask,
                                    u32 partial_buffer_count);
    //	The parts of that walk, in list order. Each appends at out_count; FALSE = the draw is dropped. The
    //	last one fills a single image entry for them.
    static ICF BOOL AssembleConstants(const R5_DescDraw& dd, u32& out_count);
    static ICF BOOL AssembleImagesAndSamplers(const R5_DescDraw& dd, u32& out_count, u64 partial_mask);
    static ICF BOOL AssembleBufferResources(const R5_DescDraw& dd, u32& out_count, u64 partial_mask);
    static ICF void ResolveSampledImage(const R5_DescDraw& dd, const VK_SamplerBind& s, VkDescriptorImageInfo& img,
                                        R5_SampledInputs& fp);
    //	Resolves one binding's raw inputs off CBackend - shared by the real
    //	walk below and the clean-check, which is the whole point: both must
    //	read the exact same thing or the cache could trust a value the walk
    //	would not itself have produced.
    static ICF CTexture* FindTexture(const R5_DescDraw& dd, u8 stage, u32 slot)
    {
        const CBackend& be = dd.p.be;
        if (slot >= CBackend::mtMaxPixelShaderTextures)
            return nullptr;
        switch (stage)
        {
        case R5_SS_PIXEL:
            return be.textures_ps[slot];
        case R5_SS_VERTEX:
            return be.textures_vs[slot];
        case R5_SS_GEOMETRY:
            return be.textures_gs[slot];
        case R5_SS_HULL:
            return be.textures_hs[slot];
        case R5_SS_DOMAIN:
            return be.textures_ds[slot];
        default:
            return be.textures_cs[slot];
        }
    }
    static ICF VkSampler FindSampler(const R5_DescDraw& dd, u8 stage, u32 slot)
    {
        if (!dd.draw_state || slot >= R5_MAX_SAMPLER_SLOTS)
            return VK_NULL_HANDLE;
        return dd.draw_state->samplers[stage][slot];
    }
};

//	Every CBackend / scope value LookupAndBindPipeline turns into the pipeline key (and its skip conditions), read in
//	the same terms the key uses. Keep in step with that function: an input read there and not here would let the
//	memo hide a change. What it does NOT read: the constant table (only on a pipeline-cache miss, for the layout; the
//	key never names it, so a table change cannot change which pipeline the key finds), shader names (messages only),
//	r3_depth_clip (a console value, not draw state: a change in the middle of a recording may miss the draws that
//	repeat the current inputs, and the next command buffer starts with the memo empty).
void R5_DrawPrep::GatherPipeInputs(const CBackend& be, R5_PipeInputs& in)
{
    memset(&in, 0, sizeof(in));
    in.vs = (const void*)be.vs;
    in.ps = (const void*)be.ps;
    in.gs = (const void*)be.gs;
    in.hs = (const void*)be.hs;
    in.ds = (const void*)be.ds;
    const vkState* const st = (const vkState*)be.state;
    in.state = st;
    in.state_uid = st ? st->uid : 0;
    //	A procedural VS ignores the declaration (see the key build), so it must not split the memo either.
    in.decl_uid = (ProceduralVS(be) || !be.decl) ? 0 : be.decl->vk_uid;
    in.ps_compile_failed = be.ps_compile_failed ? 1u : 0u;
    in.colorwrite_override = be.colorwrite_override ? 1u : 0u;
    //	SetBlend reads the mask only for an override or a null state; otherwise the state's own mask
    //	applies, so a stale CBackend value must not split the memo.
    in.colorwrite_mask = (be.colorwrite_override || !st) ? be.colorwrite_mask : 0u;
    in.fill_mode = be.fill_mode;
    in.topology = u32(be.m_PrimitiveTopology);
    in.color_count = RenderScopeVK.ColorCount();
    for (u32 i = 0; i < 4; ++i)
        in.color[i] = u32(RenderScopeVK.ColorFormat(i));
    in.depth = u32(RenderScopeVK.DepthFormat());
    in.samples = u32(RenderScopeVK.Samples());
}

//	Every value EmitDynamicState reads, in the terms it reads them. Same contract as GatherPipeInputs.
void R5_DrawPrep::GatherDynInputs(const CBackend& be, const VK_DrawRecorder& rec, R5_DynInputs& in)
{
    memset(&in, 0, sizeof(in));
    const VkExtent2D ext = RenderScopeVK.Extent();
    in.scope_generation = RenderScopeVK.Generation();
    in.extent_w = ext.width;
    in.extent_h = ext.height;
    in.depth_format = u32(RenderScopeVK.DepthFormat());
    in.depth_min = rec.depth_min;
    in.depth_max = rec.depth_max;
    in.vp_override_x = be.m_viewport_size_override.x;
    in.vp_override_y = be.m_viewport_size_override.y;
    in.vp_origin_x = be.m_viewport_origin_override.x;
    in.vp_origin_y = be.m_viewport_origin_override.y;
    in.vp_clip = be.m_viewport_clip_override ? 1u : 0u;
    if (be.m_scissor_enabled)
    {
        in.scissor_enabled = 1;
        in.sc_x1 = be.m_scissor.x1;
        in.sc_y1 = be.m_scissor.y1;
        in.sc_x2 = be.m_scissor.x2;
        in.sc_y2 = be.m_scissor.y2;
        in.device_w = Device.dwWidth;
        in.device_h = Device.dwHeight;
    }
    in.tessellated = (be.hs != nullptr && be.ds != nullptr) ? 1u : 0u;
    in.topology = u32(be.m_PrimitiveTopology);
    in.cull_mode = be.cull_mode;
    in.z_enable = be.z_enable;
    in.z_func = be.z_func;
    const vkState* const st = (const vkState*)be.state;
    in.z_write = (st && st->z_write) ? 1u : 0u;
    in.stencil_enable = be.stencil_enable;
    if (be.stencil_enable)
    {
        in.stencil_func = be.stencil_func;
        in.stencil_ref = be.stencil_ref;
        in.stencil_mask = be.stencil_mask;
        in.stencil_writemask = be.stencil_writemask;
        in.stencil_fail = be.stencil_fail;
        in.stencil_pass = be.stencil_pass;
        in.stencil_zfail = be.stencil_zfail;
    }
    const VK_BlendConstants bc = rec.current_blend_constants();
    memcpy(in.blend_const, bc.v, sizeof(in.blend_const));
}

//	Said once in every mode: with no canonical set nothing can be drawn, and r5_report_gap is silent without -dxdebug / -vkdebug.
static void r5_report_no_canon_set()
{
    if (R5_FIRST_TIME())
        RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK: canonical sampler set unavailable - draws are skipped until it can be built");
}

// Pipeline for the recorded state: L1 / manager lookup, then bind. FALSE = skip the draw.
BOOL R5_DrawPrep::LookupAndBindPipeline(R5_DrawPrep& p)
{
    const CBackend& be = p.be;
    VK_DrawStateCache& c = p.rec.draw;
    const VkCommandBuffer cmd = p.cmd;
    const u64 purge_epoch = p.purge_epoch;
    VK_PipelineManager::Entry& pso = p.pso;
    const bool tessellated = be.hs != nullptr && be.ds != nullptr;
    p.tessellated = tessellated;
    if ((be.hs != nullptr) != (be.ds != nullptr))
    {
        r5_report_gap("draw has only one tessellation stage bound - skipped");
        return FALSE;
    }

    //	A pixel shader the compiler rejected has no module (SPS::vk_compile_failed,
    //	set through set_PS(ref_ps&)). Without this the null module would build a
    //	VS-only depth pipeline and draw into the G-buffer.
    if (be.ps_compile_failed)
    {
        r5_report_gap("bound pixel shader failed to compile - draw skipped");
        return FALSE;
    }

    VK_PipelineKey key;
    key.vs = (VkShaderModule)be.vs;
    key.ps = (VkShaderModule)be.ps;
    key.gs = (VkShaderModule)be.gs;
    key.hs = (VkShaderModule)be.hs;
    key.ds = (VkShaderModule)be.ds;
    const vkState* vk_st = (const vkState*)be.state;
    //	A procedural VS (SV_VertexID, no vertex inputs) reads no vertex buffer, so
    //	leaving CBackend::decl in the key would fragment PSOs by whichever geometry
    //	happened to draw before it and miss the decl=nullptr prewarm key.
    const SDeclaration* const key_decl = ProceduralVS(be) ? nullptr : be.decl;
    key.SetDecl(key_decl);
    //	The state object enters the key only as what a pipeline bakes from it
    //	(blend equation, alpha to coverage, write mask), with the CBackend
    //	write-mask override folded in: an override equal to the state's own mask
    //	is the same signature as none.
    key.SetBlend(vk_st, 0 != be.colorwrite_override, be.colorwrite_mask);
    key.fill_mode = be.fill_mode;

    key.topology_class = r5_topology_class(be.m_PrimitiveTopology, tessellated);
    //	Every tessellated path in the r3 corpus feeds triangle patches, so 3 control points per patch.
    //	patchControlPoints is the input patch size (the hull shader's InputPatch<T, N>), not its
    //	[outputcontrolpoints]; reflection could supply N if a shader ever differed.
    key.patch_control_points = tessellated ? 3 : 0;

    //	Attachment formats come from the scope that is open: a pipeline bakes them and they must match what
    //	vkCmdBeginRendering was given, else the pipeline is valid and the draw is not. Likewise
    //	rasterizationSamples must match the attachments' real sample count; every scope is
    //	VK_SAMPLE_COUNT_1_BIT (see VK_RenderScope::Samples()).
    key.color_count = RenderScopeVK.ColorCount();
    for (u32 i = 0; i < 4; ++i)
        key.color[i] = RenderScopeVK.ColorFormat(i);
    key.depth = RenderScopeVK.DepthFormat();
    key.samples = RenderScopeVK.Samples();
    key.depth_clamp = r5_depth_clamp_key();

    //	A batch's draws all carry the same key and the manager's answer is a pure function of it, so the
    //	previous answer stands. This saves the lookup more than the bind: hashing the key byte by byte and
    //	probing under a lock costs more than the memcmp that replaces it.
    if (c.key_valid && c.key == key)
    {
        pso = c.entry;
    }
    else
    {
        VK_PipelineBuildInfo info;
        info.vs_inputs = be.m_pVSSignature;
        info.d3d_elements = (key_decl && !key_decl->dcl_code.empty()) ? key_decl->dcl_code.data() : nullptr;
        //	ps_name is the shader's file name (SPS::cName) and is available in
        //	release under VK on purpose - see the note in R_Backend.h.
        info.debug_name = be.ps_name ? be.ps_name : be.vs_name;
        info.vs_name = be.vs_name;
        info.ps_name = be.ps_name;
        info.ctable = be.ctable;
        info.stages = VK_SHADER_STAGE_VERTEX_BIT;
        if (be.ps)
            info.stages |= VK_SHADER_STAGE_FRAGMENT_BIT;
        if (be.gs)
            info.stages |= VK_SHADER_STAGE_GEOMETRY_BIT;
        if (be.hs)
            info.stages |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        if (be.ds)
            info.stages |= VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;

        pso = p.rec.pso_l1_get(key, purge_epoch, info);
        //	Same rule as VK_DrawRecorder::pso_l1_get: a failed build is looked up again, so a transient OOM recovers once its
        //	backoff passes.
        c.key = key;
        c.entry = pso;
        c.key_valid = (VK_NULL_HANDLE != pso.pipeline) ? TRUE : FALSE;
    }

    if (VK_NULL_HANDLE == pso.pipeline)
    {
        r5_report_gap("no pipeline for the recorded state - draw skipped");
        return FALSE;
    }

    //	Every graphics pipeline layout names the canonical set at set 0, and a
    //	remapped module reads its canonical samplers from it: with no set to bind
    //	the draw would read unwritten descriptors, so it is dropped (SyncCanon
    //	already logged why).
    if (VK_NULL_HANDLE == SamplerCacheVK.CanonSet())
    {
        r5_report_no_canon_set();
        return FALSE;
    }

    if (c.pipeline != pso.pipeline)
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.pipeline);
        c.pipeline = pso.pipeline;
        if (RenderDebug::Enabled())
            r5_audit_canon_samplers(pso, (const vkState*)be.state, be.vs_name, be.ps_name);
        //	A bound descriptor set (push or allocated) survives a pipeline bind exactly when the new pipeline's
        //	layout is compatible with the layout it was recorded under. Layouts are deduplicated by binding
        //	signature (VK_PipelineManager::GetSigLayout), so an identical VkPipelineLayout handle is the
        //	compatibility proof: the same VkDescriptorSetLayout objects in every set. The memo therefore stays
        //	across a shader change that keeps the layout, and DescriptorDelta still compares the new draw's write
        //	list by value against what was last recorded, so a different shader or resource pushes as usual. It
        //	cannot be stale:
        //	- a push descriptor set is only disturbed by a push/bind through a layout incompatible for that set,
        //	  never by vkCmdBindPipeline itself, and the set binds and the push below drop the memo when they go
        //	  through another layout;
        //	- an allocated set (pso.set0) is written once before it is bound and never rewritten (AllocSet0 hands
        //	  out a fresh set per miss; the pool is reset only after the slot's timeline wait), so what the memo's
        //	  write list names is the set's content;
        //	- a layout this memo does not name, a new command buffer or a PurgeEpoch move clears it (Reset,
        //	  OpenDraw).
        if (c.desc_layout != pso.layout)
            c.desc_valid = FALSE;
    }
    return TRUE;
}

// All dynamic state, recorded only where it differs from what the command buffer holds.
void R5_DrawPrep::EmitDynamicState(R5_DrawPrep& p)
{
    const CBackend& be = p.be;
    VK_DrawStateCache& c = p.rec.draw;
    const VkCommandBuffer cmd = p.cmd;
    const bool tessellated = p.tessellated;
    //	Negative height flips NDC Y to where D3D has it; the origin moves to the
    //	bottom edge to compensate. See R5_FRONT_FACE for the winding half of the
    //	same convention.
    const VkExtent2D scope_extent = RenderScopeVK.Extent();
    //	Depth range set by rmNear/rmFar/rmNormal: HUD weapons draw compressed into the nearest slice so they
    //	cannot z-fight the world geometry the scene pass already wrote (dx10 does this via RSSetViewports'
    //	MinZ/MaxZ, CRender::rmNear in r4.cpp).
    //	Reduced-resolution parity (AO/IL/SSR): a caller that armed CBackend::set_ViewportSizeOverride wants
    //	this draw rasterized into only the top-left override.x x override.y of the bound scope (see that
    //	member's declaration for the contract). (0,0), the default, means the full scope extent.
    const Fvector2& vp_override = be.m_viewport_size_override;
    const bool vp_overridden = vp_override.x > 0.f && vp_override.y > 0.f;
    const float vp_w = vp_overridden ? vp_override.x : float(scope_extent.width);
    const float vp_h = vp_overridden ? vp_override.y : float(scope_extent.height);
    //	A rect override (a tile of an atlas target) also moves the origin: the flipped viewport starts at
    //	the tile's bottom edge so NDC +1 lands on the tile's top row.
    const Fvector2& vp_origin = be.m_viewport_origin_override;
    VkViewport vp{};
    vp.x = vp_origin.x;
    vp.y = vp_origin.y + vp_h;
    vp.width = vp_w;
    vp.height = -vp_h;
    vp.minDepth = p.rec.depth_min;
    vp.maxDepth = p.rec.depth_max;
    if (c.ChangedBytes(c.vp, vp))
        vkCmdSetViewport(cmd, 0, 1, &vp);

    VkRect2D sc{};
    //	The raw rect the producer handed set_Scissor, kept for the clamp report below (the rescale runs before
    //	the clamp, so this and the rescaled corners can disagree about which side is out of range). It is a
    //	direct copy of m_scissor with no arithmetic, so it stays trustworthy whatever the corners hold.
    const Irect scissor_producer_rect = be.m_scissor;
    s32 diag_dw = 0, diag_dh = 0;
    //	Rescaled corners in s64, pre-clamp, for the report. s64 is required: the multiply below would overflow
    //	s32 (undefined behaviour) as soon as a producer rect holds garbage, which is the case this diagnostic
    //	exists to catch.
    s64 raw_x1 = 0, raw_x2 = 0, raw_y1 = 0, raw_y2 = 0;
    bool scissor_out_of_range = false;
    if (be.m_viewport_clip_override)
    {
        //	A tile draw is clipped to its own rect so a guard-band corner case can never write a neighbouring
        //	tile. The rect is in target texels, so the device-pixel rescale below does not apply.
        const s64 sw64 = s64(scope_extent.width);
        const s64 sh64 = s64(scope_extent.height);
        const s64 x1 = std::clamp<s64>(s64(vp_origin.x), 0, sw64);
        const s64 y1 = std::clamp<s64>(s64(vp_origin.y), 0, sh64);
        const s64 x2 = std::clamp<s64>(s64(vp_origin.x + vp_w), 0, sw64);
        const s64 y2 = std::clamp<s64>(s64(vp_origin.y + vp_h), 0, sh64);
        sc.offset = {s32(x1), s32(y1)};
        sc.extent = {u32(_max(x2 - x1, s64(0))), u32(_max(y2 - y1, s64(0)))};
    }
    else if (be.m_scissor_enabled)
    {
        //	Scissor rects arrive in device pixels from both producers: the UI (ui_core::PushScissor ->
        //	dxUIRender::SetScissor, scaled by Device.dwWidth/UI_BASE_WIDTH) and the light bounds
        //	(CRenderTarget::phase_accumulate, off m_width/m_height). The scope is not always Device-sized: under
        //	borderless render-scale the swapchain is the monitor while Device is the vid_mode and the UI stretches
        //	across it, so a raw rect would clip that UI to a Device-sized corner. Every Device-sized scope divides
        //	out to 1, so this is the identity elsewhere.
        const s32 dw = s32(Device.dwWidth ? Device.dwWidth : scope_extent.width);
        const s32 dh = s32(Device.dwHeight ? Device.dwHeight : scope_extent.height);
        diag_dw = dw;
        diag_dh = dh;
        //	m_scissor.x1*width overflows s32 once a producer's rect is garbage (float bits reinterpreted as int32
        //	land around 1e9), and signed overflow is UB, so the multiply must happen in s64. Both corners are then
        //	clamped into [0,extent] in s64 before narrowing to s32: clamping the corners, not a separately computed
        //	extent, keeps a deeply negative x1 from yielding a huge positive (x2-x1).
        const s64 sw64 = s64(scope_extent.width);
        const s64 sh64 = s64(scope_extent.height);
        //	Device-sized scope (the ordinary case): the rescale factor is exactly 1,
        //	so the four s64 multiply+divide pairs are an identity - skip them.
        if (sw64 == s64(dw) && sh64 == s64(dh))
        {
            raw_x1 = s64(be.m_scissor.x1);
            raw_x2 = s64(be.m_scissor.x2);
            raw_y1 = s64(be.m_scissor.y1);
            raw_y2 = s64(be.m_scissor.y2);
        }
        else
        {
            raw_x1 = s64(be.m_scissor.x1) * sw64 / s64(dw);
            raw_x2 = s64(be.m_scissor.x2) * sw64 / s64(dw);
            raw_y1 = s64(be.m_scissor.y1) * sh64 / s64(dh);
            raw_y2 = s64(be.m_scissor.y2) * sh64 / s64(dh);
        }
        //	Defense in depth: every producer is expected to hand back a rect already inside [0,extent)
        //	(r5_light_scissor clamps every side for this reason). A rect out of range means a producer's contract
        //	broke (a numerically unstable projection, an unclamped UI/ImGui clip rect, or uninitialised memory in
        //	an Irect), and VUID-vkCmdSetScissor-x-00595 fails the whole draw, which for a light accumulation pass
        //	is a light missing for that frame, worse than the clamped rect used here. The extent is derived from
        //	the clamped corners.
        const s64 x1 = std::clamp<s64>(raw_x1, 0, sw64);
        const s64 x2 = std::clamp<s64>(raw_x2, 0, sw64);
        const s64 y1 = std::clamp<s64>(raw_y1, 0, sh64);
        const s64 y2 = std::clamp<s64>(raw_y2, 0, sh64);
        if (x1 != raw_x1 || x2 != raw_x2 || y1 != raw_y1 || y2 != raw_y2)
        {
            scissor_out_of_range = true;
        }
        sc.offset = {s32(x1), s32(y1)};
        sc.extent = {u32(_max(x2 - x1, s64(0))), u32(_max(y2 - y1, s64(0)))};
    }
    else
    {
        //	Vulkan has no scissor-off switch; the full render area is what
        //	D3D's SCISSORTESTENABLE FALSE amounts to.
        sc.offset = {0, 0};
        sc.extent = scope_extent;
    }
    //	Attribute the clamp to its producer: `who` names the CBackend::set_Scissor call site that wrote
    //	m_scissor.
    if (RenderDebug::Enabled() && scissor_out_of_range &&
        r5_report_once("VK scissor clamp: rect out of range from producer", 8))
    {
        RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK scissor clamp: producer rect [%d,%d]-[%d,%d] (m_scissor, device px), who=%s, "
                    "scope %ux%u, device %ux%u, rescaled pre-clamp corners (%lld,%lld)-(%lld,%lld), "
                    "post-clamp offset (%d,%d) extent %ux%u",
                    scissor_producer_rect.x1, scissor_producer_rect.y1, scissor_producer_rect.x2,
                    scissor_producer_rect.y2, be.m_scissor_who ? be.m_scissor_who : "?", scope_extent.width,
                    scope_extent.height, diag_dw, diag_dh, s64(raw_x1), s64(raw_y1), s64(raw_x2), s64(raw_y2),
                    sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height);
    }

    if (c.ChangedBytes(c.scissor, sc))
        vkCmdSetScissor(cmd, 0, 1, &sc);

    const VkCullModeFlags cull = r5_cull_mode(be.cull_mode);
    if (c.Changed(c.cull, cull))
        vkCmdSetCullMode(cmd, cull);

    //	vkCmdSetPrimitiveTopology may only move within the topology class the bound pipeline was built with
    //	(VUID-vkCmdDraw-primitiveTopology-03420; dynamicPrimitiveTopologyUnrestricted is not one of R5's
    //	required features). key.topology_class already forces PATCH_LIST into the pipeline for a tessellated
    //	draw, but D3D_PRIMITIVE_TOPOLOGY (vkCommonTypes.h) has no patch member for m_PrimitiveTopology to
    //	hold, so r5_topology() alone never produces it. Mirror the pipeline key's `tessellated` test here
    //	instead of trusting the D3D value.
    const VkPrimitiveTopology topology = tessellated ? VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
                                                     : r5_topology(be.m_PrimitiveTopology);
    if (c.Changed(c.topology, topology))
        vkCmdSetPrimitiveTopology(cmd, topology);

    //	D3D semantics: with no DSV bound, depth test and write silently no-op. Vulkan makes depthTestEnable
    //	against a scope with no depth attachment invalid (drivers drop the draw). A pass such as the sky2 dome
    //	carries z_enable into the depth-less rt_Sky layer scope while the same draw is legal in the
    //	depth-attached rt_Color pass, so state reaching a depth-less scope gets the D3D behaviour.
    const bool scope_has_depth = (VK_FORMAT_UNDEFINED != RenderScopeVK.DepthFormat());
    const VkBool32 depth_test = (be.z_enable && scope_has_depth) ? VK_TRUE : VK_FALSE;
    if (c.Changed(c.depth_test, depth_test))
        vkCmdSetDepthTestEnable(cmd, depth_test);
    //	Depth write is the one depth state CBackend has no override field for -
    //	nothing calls a set_ZWrite - so it comes straight off the state block.
    const vkState* const draw_vk_state = (const vkState*)be.state;
    //	A read-only depth scope takes no write; OpenDraw reopened it writable for a draw that wanted one, so
    //	this only masks when that was refused.
    const VkBool32 depth_write =
        (draw_vk_state && draw_vk_state->z_write && scope_has_depth && !RenderScopeVK.DepthReadOnly()) ? VK_TRUE
                                                                                                       : VK_FALSE;
    if (c.Changed(c.depth_write, depth_write))
        vkCmdSetDepthWriteEnable(cmd, depth_write);
    const VkCompareOp depth_op = r5_compare_op(be.z_func);
    if (c.Changed(c.depth_op, depth_op))
        vkCmdSetDepthCompareOp(cmd, depth_op);

    //	Stencil is treated like depth: D3D no-ops the stencil test with no DSV bound, and every vkState
    //	defaults stencil_enable TRUE (as dx10's ResetDescription), so nearly every draw reaching a depth-less
    //	scope carries it. A depth-only scope (a D32_SFLOAT shadow map) has no stencil aspect either, so the
    //	format must carry one.
    const VkBool32 stencil_test =
        (be.stencil_enable && scope_has_depth && RenderScopeVK.DepthHasStencil()) ? VK_TRUE : VK_FALSE;
    if (c.Changed(c.stencil_test, stencil_test))
        vkCmdSetStencilTestEnable(cmd, stencil_test);
    if (stencil_test)
    {
        //	One set for both faces: the blender records separate CCW ops, but dx10StateManager::SetStencil writes
        //	front and back identically and every r3 blender is written against that. Recorded only while the test
        //	is on (the stencil VUIDs that demand these commands are all conditioned on stencilTestEnable), so a
        //	draw with the test off leaves both the command buffer's stencil state and the cached copy untouched,
        //	and they still agree when the test comes back on.
        const VK_StencilOps ops = {r5_stencil_op(be.stencil_fail), r5_stencil_op(be.stencil_pass),
                                   r5_stencil_op(be.stencil_zfail), r5_compare_op(be.stencil_func)};
        //	Gated on stencil_primed, not primed: an earlier draw in this
        //	command buffer may have run with the test off, leaving the slots
        //	holding values this buffer never recorded.
        if (c.ChangedBytes(c.stencil_ops, ops, c.stencil_primed))
            vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
                              ops.fail, ops.pass, ops.zfail, ops.func);
        if (c.Changed(c.stencil_mask, be.stencil_mask, c.stencil_primed))
            vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, be.stencil_mask);
        if (c.Changed(c.stencil_writemask, be.stencil_writemask, c.stencil_primed))
            vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, be.stencil_writemask);
        if (c.Changed(c.stencil_ref, be.stencil_ref, c.stencil_primed))
            vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, be.stencil_ref);
        c.stencil_primed = TRUE;
    }

    //	Front face is a compile-time constant (R5_FRONT_FACE), recorded once per command buffer. The blend
    //	constants are {0,0,0,0} unless a bus object mask replay set a factor (r5_set_blend_constants);
    //	VK_DYNAMIC_STATE_BLEND_CONSTANTS is in every pipeline, so they are recorded on the first draw of a
    //	command buffer and afterwards only when the value changes. This sits outside `!c.primed` so a mask
    //	draw records its factor mid-buffer, and before `c.primed = TRUE` so ChangedBytes sees the pre-record
    //	flag (unprimed: always issues).
    if (!c.primed)
        vkCmdSetFrontFace(cmd, R5_FRONT_FACE);
    {
        const VK_BlendConstants bc = p.rec.current_blend_constants();
        if (c.ChangedBytes(c.blend_const, bc))
            vkCmdSetBlendConstants(cmd, c.blend_const.v);
    }
    //	Last statement of the block on purpose: every Changed() above has to see
    //	the pre-record value of this flag.
    c.primed = TRUE;
}

//	The byte offset of stream 0. The dynamic streams slice their allocation per frame in flight and hand out offsets
//	relative to the current slice, so the slice base goes on the bind. It cannot be folded into the base-vertex value
//	instead: a byte base is not generally a multiple of the stride.
ICF VkDeviceSize R5_DrawPrep::VertexStreamOffset(CBackend& be)
{
    return (be.vb == be.Vertex.vk.Buffer()) ? be.Vertex.vk.FrameBase() : 0;
}

//	Binds be.vb as stream 0 at `offset` unless the command buffer already holds exactly that: a batch draws out of
//	one buffer at one slice base, so handle and offset repeat.
ICF void R5_DrawPrep::BindVertexStream(CBackend& be, VK_DrawStateCache& c, VkCommandBuffer cmd, VkDeviceSize offset)
{
    VkBuffer buf = (VkBuffer)be.vb->handle;
    if (buf != c.vb || offset != c.vb_offset)
    {
        c.vb = buf;
        c.vb_offset = offset;
        vkCmdBindVertexBuffers(cmd, 0, 1, &buf, &offset);
    }
}

// Vertex and index buffer binds.
void R5_DrawPrep::BindGeometry(R5_DrawPrep& p, BOOL indexed)
{
    CBackend& be = p.be;
    VK_DrawStateCache& c = p.rec.draw;
    const VkCommandBuffer cmd = p.cmd;

    //	A draw with no vertex buffer rebinds nothing and leaves the cache alone: the binding it describes is still what
    //	the command buffer holds.
    if (be.vb)
        BindVertexStream(be, c, cmd, VertexStreamOffset(be));

    if (indexed)
    {
        VkBuffer buf = (VkBuffer)be.ib->handle;
        VkDeviceSize offset = (be.ib == be.Index.vk.Buffer()) ? be.Index.vk.FrameBase() : 0;
        //	16-bit throughout: _IndexStream and every static index buffer the
        //	engine builds are u16 - so the index type is not part of the
        //	identity, the handle and offset are the whole binding.
        if (buf != c.ib || offset != c.ib_offset)
        {
            c.ib = buf;
            c.ib_offset = offset;
            vkCmdBindIndexBuffer(cmd, buf, offset, VK_INDEX_TYPE_UINT16);
        }
    }
}

//	D3D's SV_VertexID is the index value (DrawIndexed) or counts from 0 (Draw); Vulkan's VertexIndex adds
//	vertexOffset or firstVertex. For a vertex shader that reads it, the base moves out of the number and into the
//	stream-0 bind offset, so the shader sees D3D's value and reads the same vertices. That direction always works:
//	vertices times stride is a byte count, and be.vb_stride is the pipeline's binding stride (both are the extent of
//	the declaration's stream-0 elements).
u32 R5_DrawPrep::FoldVertexBase(CBackend& be, VK_DrawStateCache& c, VkCommandBuffer cmd, u32 base)
{
    if (!c.entry.vs_reads_vertex_index)
        return base;
    //	A procedural VS reads no vertices, so only the number changes: the buffer the backend still holds is not this
    //	draw's and need not reach `base`.
    if (!ProceduralVS(be))
        BindVertexStream(be, c, cmd, VertexStreamOffset(be) + VkDeviceSize(base) * be.vb_stride);
    return 0;
}

// The rendering scope and the command-buffer cache for this draw. FALSE = skip the draw.
BOOL R5_DrawPrep::OpenDraw(R5_DrawPrep& p)
{
    const CBackend& be = p.be;
    //	The scope object is the authority, not the frame-loop flag: u_setrt can legitimately leave no scope
    //	open (all targets unbound), and a draw recorded outside one is invalid. BeginFrame does not open the
    //	frame-target scope, so a draw that never switched targets (menu, loading, UI-only frames) opens the
    //	deferred one here.
    if (!RenderScopeVK.IsOpen() && !FrameLoopVK.OpenPendingFrameScope())
    {
        r5_report_gap("draw reached the backend with no rendering scope open - skipped");
        //	Name the draw: a skipped post-process blit is harmless, a skipped light accumulation is a light
        //	missing for that frame. Deduped per shader name, so one line per offender.
        {
            LPCSTR who = be.ps_name ? be.ps_name : (be.vs_name ? be.vs_name : "?");
            if (RenderDebug::Enabled() && r5_slot_once(who))
                RendererLog(ELogCategory::Gap, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                            "VK: skipped-draw shader was '%s'", who);
        }
        return FALSE;
    }

    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    p.cmd = cmd;

    //	A scope bound with read-only depth cannot take a depth write: a draw that would write reopens it
    //	writable. Effective write = test AND write, as the dynamic state sets them. Before the memo below
    //	samples the scope generation, which the reopen bumps.
    if (RenderScopeVK.DepthReadOnly())
    {
        const vkState* const st = (const vkState*)be.state;
        if (be.z_enable && st && st->z_write)
            (void)RenderScopeVK.UpgradeDepthToWrite(cmd, be.ps_name);
    }

    //	Everything below is recorded against what this command buffer already
    //	holds; a different buffer or a scope switch means it holds something
    //	else. See the note on VK_DrawStateCache.
    VK_DrawStateCache& c = p.rec.draw;
    //	cmd changes at most once a frame (FrameLoopVK.current() is keyed by frame_index, bumped once per
    //	frame). The scope only changes on a VK_RenderScope::Set/End/SetFrameTarget that altered the bound
    //	targets (Set guards redundant rebinds; SetFrameTarget does not).
    const u64 record_serial = FrameLoopVK.record_serial;
    const bool cmd_changed = (c.cmd != cmd) || (c.record_serial != record_serial);
    const bool scope_changed = (c.scope_generation != RenderScopeVK.Generation());
    //	A scope switch on the same command buffer keeps everything the cache holds (dynamic rendering does not
    //	touch pipeline, dynamic state, vertex/index or push-descriptor bindings). What the new scope can change
    //	is recomputed per draw from the live scope (extent, depth format, key attachment formats).
    if (cmd_changed)
        c.Reset(cmd, RenderScopeVK.Generation(), record_serial);
    else if (scope_changed)
        c.scope_generation = RenderScopeVK.Generation();
    //	Pipelines/modules retired since this memo last looked: the key, entry,
    //	bound pipeline and pushed descriptors may name freed objects, and a
    //	recycled module or pipeline handle would still compare equal.
    const u64 purge_epoch = PipelineManagerVK.PurgeEpoch();
    p.purge_epoch = purge_epoch;
    if (c.purge_epoch != purge_epoch)
    {
        c.purge_epoch = purge_epoch;
        c.key_valid = FALSE;
        c.pipe_inputs_valid = FALSE;
        c.entry = VK_PipelineManager::Entry();
        c.pipeline = VK_NULL_HANDLE;
        c.desc_valid = FALSE;
        //	Rebinding the canonical set is free insurance across a purge (the
        //	layouts it was bound through may have been destroyed).
        c.canon_set = VK_NULL_HANDLE;
    }
    return TRUE;
}

// Pipeline for the recorded state: skipped when the gathered inputs equal the last completed resolve, else looked
// up and bound. FALSE = skip the draw.
ICF BOOL R5_DrawPrep::ResolvePipeline(R5_DrawPrep& p)
{
    VK_DrawStateCache& c = p.rec.draw;
    R5_PipeInputs pipe_in;
    R5_DrawPrep::GatherPipeInputs(p.be, pipe_in);
    if (c.pipe_inputs_valid && 0 == memcmp(&c.pipe_inputs, &pipe_in, sizeof(pipe_in)))
    {
        p.pso = c.entry;
        p.tessellated = c.pipe_tessellated != FALSE;
        //	The one skip condition of the resolve that is not a function of the gathered inputs.
        if (VK_NULL_HANDLE == SamplerCacheVK.CanonSet())
        {
            r5_report_no_canon_set();
            return FALSE;
        }
    }
    else
    {
        //	A failing resolve can leave key/entry replaced, so the memo may not survive it.
        c.pipe_inputs_valid = FALSE;
        if (!R5_DrawPrep::LookupAndBindPipeline(p))
            return FALSE;
        memcpy(&c.pipe_inputs, &pipe_in, sizeof(pipe_in));
        c.pipe_tessellated = p.tessellated ? TRUE : FALSE;
        c.pipe_inputs_valid = TRUE;
    }
    return TRUE;
}

// Dynamic state: skipped when the gathered inputs equal the last completed record, else recorded.
ICF void R5_DrawPrep::RecordDynamicState(R5_DrawPrep& p)
{
    VK_DrawStateCache& c = p.rec.draw;
    R5_DynInputs dyn_in;
    R5_DrawPrep::GatherDynInputs(p.be, p.rec, dyn_in);
    if (!c.dyn_inputs_valid || 0 != memcmp(&c.dyn_inputs, &dyn_in, sizeof(dyn_in)))
    {
        R5_DrawPrep::EmitDynamicState(p);
        memcpy(&c.dyn_inputs, &dyn_in, sizeof(dyn_in));
        c.dyn_inputs_valid = TRUE;
    }
}

// Way of the descriptor assembly cache this draw reads and rewrites.
R5_DescDraw R5_DrawPrep::SelectDescriptorWay(R5_DrawPrep& p)
{
    const vkState* draw_state = (const vkState*)p.be.state;
    const u32 frame_now = Device.dwFrame;
    const u64 purge_epoch = p.purge_epoch;
    const VK_PipelineManager::Entry& pso = p.pso;
    //	Way selection (see "Ways" in VK_DescAssemblyCache's comment). `mru_hit` is a hit on the most recently
    //	used way; `restored` is a key hit on a different way. Retired pipeline layouts/modules (level unload)
    //	invalidate every way: the key's pointers and handles may be recycled.
    VK_DrawRecorder& rec = p.rec;
    if (rec.desc_ways_purge_epoch != purge_epoch)
    {
        rec.desc_ways_purge_epoch = purge_epoch;
        rec.invalidate_desc_ways();
    }
    auto way_usable = [frame_now](const VK_DescWayHeader& w) -> bool
    {
        return w.valid && (frame_now - w.last_frame) <= R5_DescWayMaxAgeFrames;
    };
    const u64 ctable_uid = p.be.ctable ? p.be.ctable->vk_uid.value : 0;
    const u64 state_uid = draw_state ? draw_state->uid : 0;
    auto way_matches = [&](const VK_DescWayHeader& w) -> bool
    {
        return way_usable(w) && w.ctable_uid == ctable_uid && w.samplers == pso.samplers &&
               w.state_uid == state_uid && w.layout == pso.layout && w.sampler_generation == s_sampler_sweep_gen;
    };
    u32 way_index = rec.desc_mru;
    const BOOL mru_hit = way_matches(rec.desc_hdr[way_index]);
    BOOL restored = FALSE;
    if (!mru_hit)
    {
        //	The way that just stopped being the most recently used one is now the
        //	newest entry of the LRU order; the lowest stamp of the key's set (unusable
        //	ways first, stamp 0 never having been used) is the victim of a miss.
        rec.desc_hdr[way_index].stamp = ++rec.desc_way_clock;
        const u32 set_base = r5_desc_set_base(ctable_uid, state_uid);
        u32 victim = set_base;
        for (u32 k = set_base; k < set_base + R5_DescSetWays; ++k)
        {
            const VK_DescWayHeader& w = rec.desc_hdr[k];
            if (way_matches(w))
            {
                victim = k;
                restored = TRUE;
                break;
            }
            const VK_DescWayHeader& v = rec.desc_hdr[victim];
            const bool w_free = !way_usable(w), v_free = !way_usable(v);
            if ((w_free && !v_free) || (w_free == v_free && w.stamp < v.stamp))
                victim = k;
        }
#if XR_PROFILER_ENABLED
        if (restored)
            ++s_diag_cache.way_switches;
        else
            ++s_diag_cache.way_misses;
#endif
        way_index = victim;
        rec.desc_mru = way_index;
    }
    VK_DescWayHeader& dh = rec.desc_hdr[way_index];
    dh.last_frame = frame_now;
    VK_DescAssemblyCache& dc = rec.desc_ways[way_index];
    const BOOL same_shader = mru_hit || restored;
    return R5_DescDraw{p, draw_state, restored, dh, dc, !same_shader};
}

//	Resolves the view and layout of one sampled image binding into `img`, and returns in `fp` what it was
//	resolved from.
ICF void R5_DrawPrep::ResolveSampledImage(const R5_DescDraw& dd, const VK_SamplerBind& s, VkDescriptorImageInfo& img,
                                          R5_SampledInputs& fp)
{
    const CBackend& be = dd.p.be;

    //	DX11 binds only the pass's compiled texture list and the `bus_` lanes. R5 also resolves a
    //	shader-declared texture name through the resource registry when the pass bound nothing to the slot, an
    //	intentional divergence: a registered $user$ target reaches a shader whose blender predates it.
    //	Find-only: a draw-time miss never triggers a disk load.
    CTexture* t = FindTexture(dd, s.stage, s.slot);
    if (!t)
    {
        fp.name_fallback = true;
        //	Generation FIRST, lookup second: an insert/erase landing between
        //	the two leaves fp.reg_gen behind the live value, so the cached
        //	result fails its next check instead of being trusted.
        if (r5_vk_resource_manager)
            fp.reg_gen = r5_vk_resource_manager->TextureRegistryGen();
        t = r5_find_named_texture(s.name.c_str(), true);
    }
    fp.texture = t;
    //	Token before the surface read: a surface write landing after it leaves
    //	the fingerprint behind the live token, so it can only read as stale.
    fp.view_token = t ? t->vk_view_token() : 0;
    if (t)
        MarkUsedThisFrame(t); // evaluated for this draw's descriptors - see vkSH_Texture.h
    fp.surface = t ? (VkImage)t->surface_get_for_bind() : VK_NULL_HANDLE;
    //	An unbound slot takes the stand-in whose view type matches what the shader declared; a bound one is
    //	checked the same way: ViewFor never returns a wrong-typed view (VUID-vkCmdDrawIndexed-viewType-07752).
    //	It substitutes the dim-correct stand-in, or a cube's first face in a Texture2D slot, and names the pass,
    //	stage, constant and slot when it does.
    //	This walk is the only place all four are in hand at once, so the attribution is filled here.
    //	CTexture's own view cache is tried first, sparing the registry lock and record probe on every rebuilt
    //	slot. vk_view_try_get is a seqlock read (loader workers invalidate the entry concurrently): it fails on
    //	a torn read, a mid-load texture (vk_is_loading) or a surface mismatch, and the registry answers
    //	instead. Every pSurface write invalidates the entry (vkSH_Texture.cpp).
    u64 cached_view = 0;
    u32 cached_type = 0;
    fp.bound_target = 0 != RenderScopeVK.BlocksSampling(fp.surface);
    if (fp.bound_target)
    {
        //	D3D11 has unbound this view, so the shader reads zero.
        img.imageView = HWVK.has_null_descriptor ? VK_NULL_HANDLE : TexturesVK.FallbackViewFor(s.dim);
        //	Keyed one byte into the name: the other slot lines key on the name itself, and sharing that
        //	key would let one of them silence this one.
        if (RenderDebug::Enabled() && r5_slot_once(s.name.c_str() + 1))
            RendererLog(ELogCategory::Descriptor, ELogSeverity::Warning,
                        ERendererLogVisibility::MainAndDedicated,
                        "VK slot: '%s' t%u samples '%s', a target of the open scope - reads zero "
                        "(shader '%s', pass %s)",
                        s.name.c_str(), s.index, t->cName.c_str(),
                        be.ps_name ? be.ps_name : (be.vs_name ? be.vs_name : "?"),
                        RenderScopeVK.PassName() ? RenderScopeVK.PassName() : "?");
    }
    else if (fp.surface && t->vk_view_try_get((ID3DBaseTexture*)fp.surface, cached_view, cached_type) &&
             r5_view_type_fits_dim(cached_type, s.dim))
    {
        img.imageView = (VkImageView)(uintptr_t)cached_view;
    }
    else
    {
        VK_ViewSlot who;
        who.pass = RenderScopeVK.PassName();
        //	Only these two stages carry a name outside DEBUG (see
        //	R_Backend.h); the rest report the stage alone.
        who.shader = (R5_SS_PIXEL == s.stage)    ? be.ps_name
                     : (R5_SS_VERTEX == s.stage) ? be.vs_name
                                                 : nullptr;
        who.resource = s.name.c_str();
        who.texture = t ? t->cName.c_str() : nullptr;
        who.slot = s.slot;
        who.stage = s.stage;
        VkImageViewType resolved_type = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
        //	Token BEFORE the registry resolve: vk_view_publish drops the fill if
        //	anything wrote the entry (invalidate / another fill) since.
        const u32 view_token = fp.surface ? t->vk_view_token() : 0;
        img.imageView = fp.surface ? TexturesVK.ViewFor(fp.surface, s.dim, &who, &resolved_type)
                                   : TexturesVK.FallbackViewFor(s.dim);
        //	Fill only with a view that matches the slot: resolved_type
        //	is MAX_ENUM for an unknown image and for every dim mismatch,
        //	so those keep going through ViewFor and keep logging.
        //	publish re-checks loading and pSurface under the seqlock, so a
        //	Load/Unload/seq repoint that started while the view resolved
        //	never leaves a fill for the old surface behind.
        u32 published_token = 0;
        const bool published = fp.surface && VK_NULL_HANDLE != img.imageView &&
                               VK_IMAGE_VIEW_TYPE_MAX_ENUM != resolved_type &&
                               r5_view_type_fits_dim(resolved_type, s.dim) &&
                               t->vk_view_publish((ID3DBaseTexture*)fp.surface, u32(resolved_type),
                                                  (u64)(uintptr_t)img.imageView, view_token, &published_token);
        //	A winning publish stores exactly the token it reports; fold that in
        //	only when nothing else wrote since the build-time read
        //	(view_token == fp.view_token). Any other write leaves the
        //	fingerprint behind, so the next draw re-resolves.
        if (published && view_token == fp.view_token)
            fp.view_token = published_token;
    }
    //	The scene depth rests in a read-only depth layout, every other image (the stand-in included) in the
    //	sampled one. A pure function of the surface and dependency 10: the assembly cache fingerprints no
    //	layout.
    img.imageLayout = fp.bound_target ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                      : RenderTargetsVK.GraphicsSampleLayout(fp.surface);
    if (VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL != img.imageLayout && RenderDebug::Enabled() && t)
    {
        const VkImageLayout tracked = RenderTargetsVK.TrackedLayoutOf(fp.surface);
        if (tracked != img.imageLayout && r5_slot_once(t->cName.c_str()))
            RendererLog(ELogCategory::Descriptor, ELogSeverity::Error,
                        ERendererLogVisibility::MainAndDedicated,
                        "VK desc audit: depth '%s' pushed layout %d but tracked layout is %d (pass %s)",
                        t->cName.c_str(), int(img.imageLayout), int(tracked),
                        RenderScopeVK.PassName() ? RenderScopeVK.PassName() : "?");
    }

    //	Two different silent failures end in the same stand-in: a slot the blender bound whose texture has no
    //	surface, and a slot the shader declares that the blender never bound. Deduped per slot (r5_slot_once).
    if (RenderDebug::Enabled() && t && VK_NULL_HANDLE == fp.surface && r5_slot_once(s.name.c_str()))
    {
        RendererLog(ELogCategory::Descriptor, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK slot: '%s' t%u is bound to texture '%s' with no surface (shader '%s')",
                    s.name.c_str(), s.index, t->cName.c_str(),
                    be.ps_name ? be.ps_name : (be.vs_name ? be.vs_name : "?"));
    }
    else if (RenderDebug::Enabled() && !t && r5_slot_once(s.name.c_str()))
    {
        RendererLog(ELogCategory::Descriptor, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK slot: '%s' t%u is declared by the shader but the "
                    "blender bound no texture there - reads as the %s stand-in "
                    "(shader '%s')",
                    s.name.c_str(), s.index,
                    r5_dim_name(s.dim),
                    be.ps_name ? be.ps_name : (be.vs_name ? be.vs_name : "?"));
    }
}

//	Every block the bound table declares, whose shadow is seated and not
//	empty, is named by a descriptor write: the ring slice r5_resolve_block
//	gives it, uploaded here when the shadow needs it.
ICF BOOL R5_DrawPrep::AssembleConstants(const R5_DescDraw& dd, u32& out_count)
{
    CBackend& be = dd.p.be;
    VK_DescAssemblyCache& dc = dd.dc;
    VK_SkinBonesState& skin = dd.p.rec.skin;

    if (be.ctable && ConstantRingVK.buffer)
    {
        for (const R_constant_table::vk_block_record& b : be.ctable->m_VKBlocks)
        {
            if (out_count >= R5_MaxDescriptorWrites)
            {
                r5_report_gap("cbuffer descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }

            const u32 index = b.key & CB_BufferIndexMask;
            if (index >= CBackend::MaxCBuffers)
                continue;

            R_constants::BufferType bt;
            switch (b.key & CB_BufferTypeMask)
            {
            case CB_BufferPixelShader:
                bt = R_constants::BT_PixelBuffer;
                break;
            case CB_BufferVertexShader:
                bt = R_constants::BT_VertexBuffer;
                break;
            case CB_BufferGeometryShader:
                bt = R_constants::BT_GeometryBuffer;
                break;
            case CB_BufferHullShader:
                bt = R_constants::BT_HullBuffer;
                break;
            case CB_BufferDomainShader:
                bt = R_constants::BT_DomainBuffer;
                break;
            case CB_BufferComputeShader:
                bt = R_constants::BT_Compute;
                break;
            default:
                continue;
            }

            //	Per-stage window: a VS b0 and a PS b0 are DIFFERENT blocks
            //	with different members, and each has its own binding. The
            //	dedup below stays only as a guard against a genuinely
            //	duplicated record, which would otherwise burn a second
            //	write slot.
            const u32 binding = index + r5_vk_b_base(b.key & CB_BufferTypeMask);
            bool seen = false;
            for (u32 i = 0; i < out_count; ++i)
                if (dc.writes[i].dstBinding == binding)
                {
                    seen = true;
                    break;
                }
            if (seen)
                continue;

            VK_ConstantBufferShadow* shadow_ptr = be.m_aStageConstants[bt][index];
            if (!shadow_ptr || 0 == shadow_ptr->ActiveSize())
                continue;
            VK_ConstantBufferShadow& shadow = *shadow_ptr;

            u32 offset;
            VkBuffer offset_buffer;
            VkDeviceSize range;
            if (!r5_resolve_block(&skin, shadow, offset, offset_buffer, range, "constant ring slice full - draw skipped"))
            {
                out_count = 0;
                return FALSE;
            }

            dc.buffers[out_count] = {offset_buffer, offset, range};

            VkWriteDescriptorSet& w = dc.writes[out_count];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = binding;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &dc.buffers[out_count];

            dc.entries[out_count] = VK_DescAssemblyCache::Entry();
            dc.entries[out_count].is_buffer = TRUE;
            dc.entries[out_count].shadow = &shadow;
            ++out_count;
        }
    }
    return TRUE;
}

//	Every binding the layout has must be written or the shader reads
//	an unwritten push descriptor, so a missing texture becomes the
//	1x1 transparent-black fallback and a missing sampler becomes the
//	registry's null-sampler stand-in, rather than either being skipped.
ICF BOOL R5_DrawPrep::AssembleImagesAndSamplers(const R5_DescDraw& dd, u32& out_count, u64 partial_mask)
{
    VK_DescAssemblyCache& dc = dd.dc;
    const VK_PipelineManager::Entry& pso = dd.p.pso;
    const bool partial = 0 != partial_mask;

    if (pso.samplers)
    {
        for (const VK_SamplerBind& s : *pso.samplers)
        {
            if (out_count >= R5_MaxDescriptorWrites)
            {
                r5_report_gap("descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }

            const u32 binding = s.binding;
            const VkDescriptorType type = s.type;

            if (partial && (VK_DESCRIPTOR_TYPE_SAMPLER == type || VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE == type) &&
                0 == ((partial_mask >> out_count) & 1))
            {
                ++out_count; // untouched cached entry
                continue;
            }

            VkDescriptorImageInfo& img = dc.images[out_count];
            img = {};
            R5_SampledInputs fp;

            if (VK_DESCRIPTOR_TYPE_SAMPLER == type)
            {
                img.sampler = FindSampler(dd, s.stage, s.slot);
                if (VK_NULL_HANDLE == img.sampler)
                    img.sampler = TexturesVK.FallbackSampler();
            }
            else if (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE == type)
            {
                ResolveSampledImage(dd, s, img, fp);
            }
            else if (VK_DESCRIPTOR_TYPE_STORAGE_IMAGE == type)
            {
                //	Storage images belong to the compute path; no graphics shader in the r3 corpus declares one.
                //	CBackend::textures_uav exists per stage, but nothing here performs the GENERAL transition and post-draw
                //	restore a storage-image bind needs (a transition cannot be recorded inside the open scope), so a real
                //	UAV is not bound. The binding is statically used by the shader, so leaving it unwritten is
                //	VUID-vkCmdDraw-None-08114: it takes the storage-capable stand-in (resting in GENERAL permanently),
                //	which keeps the draw legal; writes land in the stand-in, reads see zero.
                r5_report_gap("graphics shader declares a UAV - bound to the storage stand-in");
                img.imageView = TexturesVK.FallbackViewForStorage(s.dim);
                img.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                if (VK_NULL_HANDLE == img.imageView)
                {
                    r5_report_gap("graphics UAV has no storage stand-in - draw skipped");
                    out_count = 0;
                    return FALSE;
                }
            }
            else
                continue;

            VkWriteDescriptorSet& w = dc.writes[out_count];
            w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = binding;
            w.dstArrayElement = s.element;
            w.descriptorCount = 1;
            w.descriptorType = type;
            w.pImageInfo = &img;

            dc.entries[out_count] = VK_DescAssemblyCache::Entry();
            dc.entries[out_count].is_buffer = FALSE;
            dc.entries[out_count].stage = s.stage;
            dc.entries[out_count].slot = s.slot;
            dc.entries[out_count].type = type;
            dc.entries[out_count].texture = fp.texture;
            dc.entries[out_count].surface = fp.surface;
            dc.entries[out_count].view_token = fp.view_token;
            dc.entries[out_count].bound_target = fp.bound_target;
            dc.entries[out_count].name_fallback = fp.name_fallback;
            dc.entries[out_count].name_fallback_reg_gen = fp.reg_gen;
            ++out_count;
        }
    }
    return TRUE;
}

//	StructuredBuffer / RWStructuredBuffer / Buffer<T> / RWBuffer<T> are declared in the layout
//	(pso.buffers). A statically used binding left unwritten is VUID-vkCmdDraw-None-08114, so each takes
//	either the live shader bus view the resolver answers for a Buffer<T> SRV (named by the alias CTexture
//	the blender bound at the binding's slot, or by the declaring name) or an unbound write: a null
//	descriptor when robustness2 nullDescriptor is on, else HWVK's 16-byte zeroed dummy (reads zero, writes
//	land in the dummy). A graphics-stage UAV never takes a live buffer: the bus writes its lanes from
//	compute only, and a pixel-stage write would have no barrier. The list's shape never changes while this
//	way is valid (it is keyed on the layout), but a live SRV's view does, so a partial walk re-resolves
//	exactly the entries whose bit is set in partial_mask and only counts the rest. A missing dummy (no null
//	descriptor support) skips the draw.
ICF BOOL R5_DrawPrep::AssembleBufferResources(const R5_DescDraw& dd, u32& out_count, u64 partial_mask)
{
    VK_DescAssemblyCache& dc = dd.dc;
    const VK_PipelineManager::Entry& pso = dd.p.pso;
    const bool partial = 0 != partial_mask;

    if (pso.buffers)
    {
        for (const VK_BufferBind& bb : *pso.buffers)
        {
            if (out_count >= R5_MaxDescriptorWrites)
            {
                r5_report_gap("buffer descriptor writes exceed storage - walks diverged from GetLayoutEntry");
                break;
            }
            if (partial && 0 == ((partial_mask >> out_count) & 1))
            {
                ++out_count; // untouched cached entry
                continue;
            }

            const bool live_srv = !bb.uav && VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER == bb.type;
            VK_TexelBufferBinding live;
            const BOOL written = live_srv
                                     ? r5_write_buffer_bind(bb, FindTexture(dd, bb.stage, bb.slot), dc.buffers[out_count],
                                                            dc.views[out_count], dc.writes[out_count], live)
                                     : r5_write_unbound_buffer(bb, dc.buffers[out_count], dc.writes[out_count]);
            if (!written)
            {
                r5_report_gap("buffer resource has no dummy buffer/view - draw skipped");
                out_count = 0;
                return FALSE;
            }
            //	A StructuredBuffer SRV reads the slice bound for it; the unbound write above
            //	already names dc.buffers[out_count], so only the info changes.
            const bool structured_srv = r5_is_structured_srv(bb);
            const VkDescriptorBufferInfo* const slice =
                structured_srv ? dd.p.rec.structured_srv_slice(bb) : nullptr;
            if (slice)
                dc.buffers[out_count] = *slice;
            // a bus lane the script has not populated yet (or an optional mod is off) is the normal
            // dummy case; every other unresolved buffer is a missing binder
            else if (VK_NULL_HANDLE == live.view && !(live_srv && r5_is_bus_buffer_bind(bb, FindTexture(dd, bb.stage, bb.slot))))
                r5_report_gap("buffer resource has no draw-path binder - bound to the dummy buffer");

            dc.entries[out_count] = VK_DescAssemblyCache::Entry();
            dc.entries[out_count].is_buffer = FALSE;
            dc.entries[out_count].type = bb.type;
            dc.entries[out_count].stage = bb.stage;
            dc.entries[out_count].slot = bb.slot;
            dc.entries[out_count].bind = (live_srv || structured_srv) ? &bb : nullptr;
            dc.entries[out_count].texel_view = live.view;
            dc.entries[out_count].texel_token = live.token;
            ++out_count;
        }
    }
    return TRUE;
}

// The walk that builds the descriptor write list (constants, textures and samplers, buffer resources) into
// the way `dd.dc`, with one VK_DescAssemblyCache::Entry fingerprint per write. A draw whose cached list
// validates never calls this, which is the entire saving. Returns FALSE when the draw must be dropped:
// the constant ring is full, or a binding has no stand-in.
// Partial mode (partial_mask != 0) walks only the textures, samplers and buffer resources. It re-resolves
// the sampler, sampled-image and buffer-resource entries whose bit is set in partial_mask (bit i =
// write/entry index i), through exactly the code a full walk runs for them (same name fallback, view
// lookup/dim check, MarkUsedThisFrame), and only counts those whose bit is clear. Storage-image entries are
// written again whatever their bit. The first `partial_buffer_count` entries are the constant-buffer entries
// a full walk emitted first; they are left untouched (the refresh handles them). Each rewritten entry points
// back into its own slot of the way's arrays, which are never reallocated or reordered. The caller checks
// that out_count lands on the old write_count, which proves the walk and the cached list still agree.
BOOL R5_DrawPrep::AssembleDescriptors(const R5_DescDraw& dd, u32& out_count, u64 partial_mask,
                                      u32 partial_buffer_count)
{
    const bool partial = 0 != partial_mask;
    out_count = partial ? partial_buffer_count : 0;
    if (!partial && !AssembleConstants(dd, out_count))
        return FALSE;
    return AssembleImagesAndSamplers(dd, out_count, partial_mask) &&
           AssembleBufferResources(dd, out_count, partial_mask);
}

// Checks the way's cached list against the live draw state, re-resolving only what moved. Sets
// full_rebuild when the shader changed or an entry could not be re-resolved in place.
// Per-part validity: a constant-buffer entry is refreshed from its live shadow unconditionally
// (CommitDescriptorList) and can never by itself force `full_rebuild` (see VK_DescAssemblyCache's per-part
// note for why that still keeps the pushed list byte-identical to a full AssembleDescriptors()). A storage-image
// entry always names the permanent stand-in and is not checked. Every other entry is validated here; a failed one
// is re-resolved in place, and only a shader change or a partial walk that does not line up forces the full walk.
void R5_DrawPrep::RevalidateDescriptorWay(R5_DescDraw& dd)
{
    VK_DescAssemblyCache& dc = dd.dc;
    if (!dd.full_rebuild)
    {
        u64 reg_gen = 0;
        bool reg_gen_read = false;
        for (u32 i = 0; i < dc.write_count; ++i)
        {
            const VK_DescAssemblyCache::Entry& e = dc.entries[i];
            if (e.is_buffer)
            {
                ++dd.buffer_entry_count; // buffer entries are always the leading run of the list
                continue;                // refreshed below regardless of validity - never forces a rebuild
            }
            if (e.bind && r5_is_structured_srv(*e.bind))
            {
                //	A StructuredBuffer SRV: the entry holds the slice bound when it was
                //	built, or the dummy. Either can change from one draw to the next.
                const VkDescriptorBufferInfo* const slice = dd.p.rec.structured_srv_slice(*e.bind);
                const VkDescriptorBufferInfo& have = dc.buffers[i];
                const bool same = slice
                                      ? (have.buffer == slice->buffer && have.offset == slice->offset && have.range == slice->range)
                                      : (have.buffer == (HWVK.has_null_descriptor ? VK_NULL_HANDLE : HWVK.dummy_buffer));
                if (!same)
                {
                    dd.stale_mask |= u64(1) << i;
                    ++dd.stale_count;
                }
                continue;
            }
            if (e.bind)
            {
                //	Dependency 9: a graphics Buffer<T> SRV. Re-resolve through the same
                //	call the walk makes; the view and the creation token must both
                //	match what the entry was built from (a buffer recreated under a
                //	recycled VkBufferView handle moves the token).
                VK_TexelBufferBinding lb;
                r5_resolve_texel_bind(*e.bind, FindTexture(dd, e.stage, e.slot), lb);
                if (lb.view != e.texel_view || lb.token != e.texel_token)
                {
                    dd.stale_mask |= u64(1) << i;
                    ++dd.stale_count;
                }
                continue;
            }
            if (VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE != e.type)
            {
                //	VK_DESCRIPTOR_TYPE_SAMPLER: nothing to re-check on the most recently used way (dependency 6). A
                //	restored way re-reads the live VkSampler instead of trusting `state`'s pointer identity across draws
                //	that used other states.
                if (dd.restored && VK_DESCRIPTOR_TYPE_SAMPLER == e.type)
                {
                    VkSampler live = FindSampler(dd, e.stage, e.slot);
                    if (VK_NULL_HANDLE == live)
                        live = TexturesVK.FallbackSampler();
                    if (live != dc.images[i].sampler)
                    {
                        dd.stale_mask |= u64(1) << i;
                        ++dd.stale_count;
                    }
                }
                continue;
            }

            CTexture* slot_t = FindTexture(dd, e.stage, e.slot);
            CTexture* t = nullptr; // the texture this entry's descriptor names, if it is still valid
            bool stale = false;
            if (e.name_fallback)
            {
                //	Dependency 8. The slot was null when this entry was built and the find-only registry lookup resolved
                //	`e.texture` (possibly null). That result stays valid while the slot is still null (a bound slot wins
                //	over the name), the registry generation is unchanged (no texture registered or died since: the only way
                //	the lookup could answer differently) and, below, the resolved texture's surface is unchanged.
                if (!reg_gen_read)
                {
                    reg_gen = r5_vk_resource_manager ? r5_vk_resource_manager->TextureRegistryGen() : 0;
                    reg_gen_read = true;
                }
                if (slot_t || e.name_fallback_reg_gen != reg_gen)
                    stale = true;
                else
                    t = e.texture;
            }
            else if (!slot_t || slot_t != e.texture)
                stale = true;
            else
                t = slot_t;

            if (!stale && t)
            {
                //	The bind accessor only has work to do (a parked payload, an evicted texture's reload, the
                //	failed-load retry) while there is no surface; otherwise it returns this same handle.
                VkImage new_surface = (VkImage)t->surface_get_raw();
                if (VK_NULL_HANDLE == new_surface)
                    new_surface = (VkImage)t->surface_get_for_bind();
                if (new_surface != e.surface || t->vk_view_token() != e.view_token ||
                    e.bound_target != (0 != RenderScopeVK.BlocksSampling(new_surface)))
                    stale = true;
                else
                {
                    //	Entry validated: this exact texture is reused for this draw without a full AssembleDescriptors(); it
                    //	is still evaluated for the descriptor, so it must not read as stale (see MarkUsedThisFrame in
                    //	vkSH_Texture.h).
                    MarkUsedThisFrame(t);
                }
            }
            if (stale)
            {
                dd.stale_mask |= u64(1) << i;
                ++dd.stale_count;
            }
        }

        if (dd.stale_count)
        {
            //	Same shader (ctable/layout/samplers/state/sampler generation), so the write list's shape is unchanged
            //	and only what some entries name has moved: the partial walk re-resolves the failed entries (sampled
            //	images, samplers, buffer resources) in place and writes the storage-image entries again. Anything that
            //	does not line up (the walk ends somewhere other than the cached count) falls back to the full rebuild
            //	(CommitDescriptorList), which rewrites everything.
            u32 walked = 0;
            const BOOL ok = AssembleDescriptors(dd, walked, dd.stale_mask, dd.buffer_entry_count);
            if (!ok || walked != dc.write_count)
                dd.full_rebuild = TRUE;
        }
    }
}

// Rebuilds the list (shader changed or an entry did not validate), or refreshes the constant-buffer entries of the
// reused one. FALSE = the draw is dropped (constant ring full, or the walk failed).
BOOL R5_DrawPrep::CommitDescriptorList(R5_DescDraw& dd)
{
    const CBackend& be = dd.p.be;
    const VK_PipelineManager::Entry& pso = dd.p.pso;
    VK_DescWayHeader& dh = dd.dh;
    VK_DescAssemblyCache& dc = dd.dc;
    if (dd.full_rebuild)
    {
        if (!AssembleDescriptors(dd, dc.write_count, 0, 0))
        {
            dh.valid = FALSE;
            return FALSE;
        }
        dh.ctable_uid = be.ctable ? be.ctable->vk_uid.value : 0;
        dh.samplers = pso.samplers;
        dh.state_uid = dd.draw_state ? dd.draw_state->uid : 0;
        dh.layout = pso.layout;
        dh.sampler_generation = s_sampler_sweep_gen;
        dh.valid = TRUE;
    }
    else
    {
        //	The other entries need no refresh on a hit: each was validated (a stale one was re-resolved or forced
        //	the full rebuild), so only the reused count moves. Every constant-buffer entry is refreshed in place:
        //	dc.writes[i].pBufferInfo already points at dc.buffers[i] (set the draw the entry was first appended)
        //	and the write names the same binding/type (dependency 1: unchanged while `same_shader` holds), so
        //	overwriting the struct's contents suffices. This mirrors AssembleDescriptors()'s constants loop exactly
        //	(same upload-or-not branch), so a refreshed entry is byte-identical to what a full
        //	AssembleDescriptors() of this live state would produce.
        VK_SkinBonesState& skin = dd.p.rec.skin;
        for (u32 i = 0; i < dd.buffer_entry_count; ++i)
        {
            VK_DescAssemblyCache::Entry& e = dc.entries[i];
            //	Ring full is the failure AssembleDescriptors() would hit walking this slot, with the same response: drop
            //	the draw.
            u32 offset;
            VkBuffer offset_buffer;
            VkDeviceSize range;
            if (!r5_resolve_block(&skin, *e.shadow, offset, offset_buffer, range, "constant ring slice full - draw skipped"))
            {
                dh.valid = FALSE;
                return FALSE;
            }
            dc.buffers[i] = {offset_buffer, offset, range};
        }
    }
    return TRUE;
}

// Makes the list current: rebuilt, partially re-resolved or reused as is.
BOOL R5_DrawPrep::RefreshDescriptorList(R5_DescDraw& dd)
{
    //	See VK_DescAssemblyCache for the correctness argument (dependency list, per-part validity). In short:
    //	`dc` remembers the list assembled for whichever shader last built one. A draw whose shader is unchanged
    //	validates each entry independently: a buffer entry is refreshed from its live shadow unconditionally,
    //	an image/sampler entry is reused untouched when its fingerprint still matches; the full walk runs only
    //	when the shader changed or a failed entry could not be re-resolved in place.
    RevalidateDescriptorWay(dd);
    R5_DRAW_MARK(Way);
    return CommitDescriptorList(dd);
}

// Set 0: the canonical samplers.
void R5_DrawPrep::BindCanonSet(R5_DrawPrep& p)
{
    VK_DrawStateCache& c = p.rec.draw;
    const VkCommandBuffer cmd = p.cmd;
    const VK_PipelineManager::Entry& pso = p.pso;
    // --- set 0 (canonical samplers) -----------------------------------------
    //	Set 0 is bound once per command buffer, and again only when the set was rebuilt by a console aniso/bias
    //	change. Every graphics layout names the same VkDescriptorSetLayout at set 0 and set 0 is the lowest
    //	set, so neither a pipeline bind nor a push/bind of a higher set (through any layout) disturbs it, and rebinding it
    //	through the current layout leaves a higher set recorded under another compatible layout valid (the binding
    //	rule only disturbs higher sets bound through an incompatible layout). Nothing is written per draw: the
    //	set is complete when allocated.
    {
        const VkDescriptorSet canon = SamplerCacheVK.CanonSet();
        if (c.canon_set != canon)
        {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.layout, R5_SET_GRAPHICS_CANON, 1,
                                    &canon, 0, nullptr);
            c.canon_set = canon;
        }
    }
}

// The per-draw push (or allocated) set. FALSE = skip the draw.
BOOL R5_DrawPrep::PushDescriptors(R5_DescDraw& dd)
{
    VK_DrawStateCache& c = dd.p.rec.draw;
    const VkCommandBuffer cmd = dd.p.cmd;
    VK_PipelineManager::Entry& pso = dd.p.pso;
    VK_DescAssemblyCache& dc = dd.dc;
    // --- per-draw push set -------------------------------------------------------
    //	The push reads dc.writes/dc.write_count: whether `dc` was just rebuilt or reused unchanged, it names
    //	exactly what this draw's shader needs. VK_DrawStateCache::DescriptorDelta still runs every draw: it
    //	answers a different question (does the command buffer already hold this content), which a clean
    //	assembly does not answer by itself, since a cmd reset or an intervening pipeline bind can drop that
    //	memo while this cache's list stays valid. pso.set0 means the per-draw set is a normal set layout because the
    //	shader declares more bindings than maxPushDescriptors: the same write list is written into a set
    //	allocated from this frame slot's pool and bound instead of pushed. The by-value memo applies unchanged:
    //	an identical list under the same layout means the command buffer already has a set with this content
    //	bound, so neither the allocation nor the bind repeats. Layouts with set0 == nullptr (every shader of
    //	<= maxPushDescriptors bindings) never leave the push branch.
    if (dc.write_count || pso.set0)
    {
        //	The uniform-buffer writes are the leading run of the list: AssembleDescriptors()
        //	walks the cbuffers before the textures, samplers and buffer views, and
        //	only those entries are is_buffer. An allocated set is written whole
        //	into a fresh set per miss, so it reports no leading run and never
        //	takes the partial push.
        u32 buffer_writes = 0;
        if (!pso.set0)
            while (buffer_writes < dc.write_count && dc.entries[buffer_writes].is_buffer)
                ++buffer_writes;
        u64 changed = 0;
        const VK_DrawStateCache::DescPush push =
            c.DescriptorDelta(pso.layout, dc.writes, dc.write_count, buffer_writes, changed);
        vkGpuProfiler::NoteDescriptorPush(u32(push));
        if (VK_DrawStateCache::DescPush_Buffers == push)
        {
            //	Only some per-object constant offsets moved. The per-draw set is still the push set recorded under this layout,
            //	so every binding not written here (unchanged blocks, textures, samplers) keeps its pushed value. Always
            //	one push: each vkCmdPushDescriptorSet has a fixed driver cost, so changed writes that are not adjacent go
            //	out as one span of dc.writes. An unchanged write inside the span is a buffer write that DescriptorDelta
            //	compared equal, so pushing it stores the value the set already holds. `changed` is never 0 here.
            unsigned long first, last;
            _BitScanForward64(&first, changed);
            _BitScanReverse64(&last, changed);
            const u32 push_count = u32(last - first) + 1;
            R5_DRAW_MARK(Push);
            HWVK.vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.layout,
                                        R5_SET_GRAPHICS_DRAW, push_count, dc.writes + first);
            R5_DRAW_MARK(PushCall);
            vkGpuProfiler::NotePushDescriptor();
            c.BuffersRecorded(dc.writes, changed);
        }
        else if (VK_DrawStateCache::DescPush_All == push)
        {
            if (pso.set0)
            {
                const VkDescriptorSet set0 = FrameLoopVK.AllocSet0(*pso.set0);
                if (VK_NULL_HANDLE == set0)
                {
                    //	AllocSet0 already logged it and noted a hard failure.
                    //	Exhaustion of a pool never reaches here - it
                    //	grows a new one - so this is a genuine driver failure.
                    r5_report_gap("per-draw fallback descriptor set unavailable - draw skipped");
                    return FALSE;
                }
                //	dstSet is the only field that differs from the push form; the
                //	cached list is rewritten in place (push ignores it, and the
                //	memo never reads it).
                for (u32 i = 0; i < dc.write_count; ++i)
                    dc.writes[i].dstSet = set0;
                if (dc.write_count)
                    vkUpdateDescriptorSets(HWVK.device, dc.write_count, dc.writes, 0, nullptr);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.layout,
                                        R5_SET_GRAPHICS_DRAW, 1, &set0, 0, nullptr);
            }
            else
            {
                R5_DRAW_MARK(Push);
                HWVK.vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pso.layout,
                                            R5_SET_GRAPHICS_DRAW, dc.write_count, dc.writes);
                R5_DRAW_MARK(PushCall);
                vkGpuProfiler::NotePushDescriptor();
            }
            c.DescriptorsRecorded(pso.layout, dc.writes, dc.write_count, buffer_writes);
        }
    }
    //	A draw that pushes nothing changes nothing, so the memo keeps naming what
    //	the buffer holds and is deliberately left alone here.
    return TRUE;
}

BOOL CBackend::PrepareDrawVK(BOOL indexed)
{
    R5_DRAW_MARK(Front);
    VK_DrawRecorder& rec = *vk_recorder;

    //	A palette set by vk_skin_bones_begin is for this draw only: cleared on every
    //	return path, so it can never reach the draw after this one.
    struct R5_SkinPendingGuard
    {
        VK_SkinBonesState& skin;
        ~R5_SkinPendingGuard()
        {
            vk_skin_clear_pending(skin);
        }
    } skin_pending_guard{rec.skin};

    //	A buffer that failed to create leaves a null binding, and the command buffer would still hold the previous
    //	draw's: skip, as D3D11 draws nothing. A VS without vertex inputs (SV_VertexID) needs no vertex buffer.
    if ((!vb && !R5_DrawPrep::ProceduralVS(*this)) || (indexed && !ib))
    {
        r5_report_gap("draw with a null vertex or index buffer - skipped");
        return FALSE;
    }

    R5_DrawPrep dp{*this, rec, VK_NULL_HANDLE, 0, {}, false};

    // --- rendering scope + command-buffer cache ----------------------------
    if (!R5_DrawPrep::OpenDraw(dp))
        return FALSE;

    // --- pipeline ----------------------------------------------------------
    if (!R5_DrawPrep::ResolvePipeline(dp))
        return FALSE;

    // --- dynamic state -----------------------------------------------------
    R5_DrawPrep::RecordDynamicState(dp);
    R5_DRAW_MARK(State);

    // --- descriptor assembly (constants + textures/samplers) ---------------
    R5_DescDraw dd = R5_DrawPrep::SelectDescriptorWay(dp);
    if (!R5_DrawPrep::RefreshDescriptorList(dd))
        return FALSE;
    R5_DRAW_MARK(Blocks);

    // --- set 0 (canonical samplers) / per-draw push set --------------------------
    R5_DrawPrep::BindCanonSet(dp);
    if (!R5_DrawPrep::PushDescriptors(dd))
        return FALSE;
    R5_DRAW_MARK(Push);

    // --- geometry ----------------------------------------------------------
    R5_DrawPrep::BindGeometry(dp, indexed);

    return TRUE;
}

void vk_submit_draw(CBackend& be, u32 count, u32 first, u32 baseVertex, BOOL indexed)
{
    if (!be.PrepareDrawVK(indexed))
        return;

    VK_DrawRecorder& rec = *be.vk_recorder;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    const u32 base = R5_DrawPrep::FoldVertexBase(be, rec.draw, cmd, indexed ? baseVertex : first);
    if (indexed)
        vkCmdDrawIndexed(cmd, count, 1, first, base, 0);
    else
        vkCmdDraw(cmd, count, 1, base, 0);
    R5_DRAW_ISSUED();

    ++rec.draws_submitted;
}

void vk_submit_draw_instanced(CBackend& be, u32 indexCount, u32 firstIndex, u32 baseVertex, u32 instanceCount,
                              u32 firstInstance)
{
    if (!be.PrepareDrawVK(TRUE))
        return;

    VK_DrawRecorder& rec = *be.vk_recorder;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    const u32 base = R5_DrawPrep::FoldVertexBase(be, rec.draw, cmd, baseVertex);
    vkCmdDrawIndexed(cmd, indexCount, instanceCount, firstIndex, base, firstInstance);
    R5_DRAW_ISSUED();

    ++rec.draws_submitted;
}

// ---------------------------------------------------------------------------
// Grouped submission. See vk_submit_draw_group in vkDraw.h.
// ---------------------------------------------------------------------------
void vk_submit_draw_group(CBackend& be, const VkDrawArgs* a, u32 n)
{
    if (!a || !n)
        return;

    //	One zone per group (r5_smap's only caller), never per draw.
    PROF_EVENT("VK::DrawShadowGroupMDI", PROF_CAT(GPU_Shadows));

    if (!be.PrepareDrawVK(TRUE))
        return;

    VK_DrawRecorder& rec = *be.vk_recorder;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;

    //	The direct-draw loop below also takes whatever the indirect path leaves
    //	over: n < 2, no multi-draw-indirect feature, or the indirect ring full. It takes the whole group for a vertex
    //	shader that reads VertexIndex, because each draw then needs a bind offset of its own (FoldVertexBase).
    u32 done = 0;
    if (n >= 2 && HWVK.has_multi_draw_indirect && !rec.draw.entry.vs_reads_vertex_index)
    {
        const u32 max_k = _max(1u, HWVK.physical_device_props.limits.maxDrawIndirectCount);
        while (done < n)
        {
            const u32 k = _min(n - done, max_k);
            VkDeviceSize offset = 0;
            VkDrawIndexedIndirectCommand* cmds =
                static_cast<VkDrawIndexedIndirectCommand*>(IndirectRingVK.Alloc(k, offset));
            if (!cmds)
            {
                //	Every draw not yet issued falls back to the direct loop below.
                break;
            }
            for (u32 j = 0; j < k; ++j)
            {
                const VkDrawArgs& d = a[done + j];
                VkDrawIndexedIndirectCommand& c = cmds[j];
                c.indexCount = 3 * d.PC;
                c.instanceCount = 1;
                c.firstIndex = d.startI;
                c.vertexOffset = s32(d.baseV);
                c.firstInstance = 0;
            }
            vkCmdDrawIndexedIndirect(cmd, IndirectRingVK.buffer, offset, k, sizeof(VkDrawIndexedIndirectCommand));
            done += k;
        }
    }

    for (u32 i = done; i < n; ++i)
    {
        const u32 base = R5_DrawPrep::FoldVertexBase(be, rec.draw, cmd, a[i].baseV);
        vkCmdDrawIndexed(cmd, 3 * a[i].PC, 1, a[i].startI, s32(base), 0);
    }

    rec.draws_submitted += n;
}

#if XR_PROFILER_ENABLED
// ---------------------------------------------------------------------------
// The draw timer. See vkDrawTimer.h.
// ---------------------------------------------------------------------------
static constexpr u32 R5_DrawKinds = u32(R5DrawKind::Count);
static constexpr u32 R5_DrawParts = u32(R5DrawPart::Count);
//	A prime, so the samples do not lock onto a repeating draw order.
static constexpr u32 R5_DrawSamplePeriod = 17;
//	About 20 us at 4 GHz. A longer sample held a thread switch, a pipeline build or an allocation.
static constexpr u64 R5_DrawSampleMaxTicks = 80000;

struct R5_DrawTicks
{
    u64 ticks[R5_DrawParts];
    u32 marks[R5_DrawParts];
    u32 draws;
};

R5DrawTimer g_r5_draw_timer;
int r__vk_draw_timer = 0;

static struct
{
    bool fenced;
    u32 mode;          // of the frame being recorded: 0 off, 1 plain, 2 off, 3 fenced
    double mark_ticks; // what one mark adds to its part
    u64 last;          // clock at the last mark
    R5DrawKind kind;
    R5_DrawTicks open;               // the sample being taken
    R5_DrawTicks sums[R5_DrawKinds]; // this frame's samples
    u32 dropped;                     // samples without a draw, and samples over the limit
} s_draw_timer;

static ICF u64 r5_draw_clock()
{
    if (s_draw_timer.fenced)
        _mm_lfence();
    return __rdtsc();
}

void R5DrawTimer::begin(R5DrawKind kind)
{
    s_draw_timer.kind = kind;
    s_draw_timer.open = R5_DrawTicks();
    armed = true;
    s_draw_timer.last = r5_draw_clock();
}

void R5DrawTimer::hit(R5DrawPart part)
{
    const u64 now = r5_draw_clock();
    s_draw_timer.open.ticks[u32(part)] += now - s_draw_timer.last;
    ++s_draw_timer.open.marks[u32(part)];
    s_draw_timer.last = now;
}

void R5DrawTimer::issued()
{
    hit(R5DrawPart::DrawCall);
    ++s_draw_timer.open.draws;
}

void R5DrawTimer::end()
{
    hit(R5DrawPart::Front);
    armed = false;
    countdown = R5_DrawSamplePeriod;

    const R5_DrawTicks& open = s_draw_timer.open;
    u64 total = 0;
    for (u64 t : open.ticks)
        total += t;
    if (!open.draws || total > R5_DrawSampleMaxTicks)
    {
        ++s_draw_timer.dropped;
        return;
    }
    R5_DrawTicks& sum = s_draw_timer.sums[u32(s_draw_timer.kind)];
    for (u32 i = 0; i < R5_DrawParts; ++i)
    {
        sum.ticks[i] += open.ticks[i];
        sum.marks[i] += open.marks[i];
    }
    sum.draws += open.draws;
}

#define R5_DRAW_PART_NAMES(Kind)                                                                  \
    {"R5/Draw " Kind " Front (ns)", "R5/Draw " Kind " Const (ns)", "R5/Draw " Kind " State (ns)", \
     "R5/Draw " Kind " Way (ns)", "R5/Draw " Kind " Blocks (ns)", "R5/Draw " Kind " Push (ns)",   \
     "R5/Draw " Kind " PushCall (ns)", "R5/Draw " Kind " DrawCall (ns)"}

void r5_draw_timer_frame(bool connected)
{
    static const char* const part_names[R5_DrawKinds][R5_DrawParts] =
        {R5_DRAW_PART_NAMES("Repeat"), R5_DRAW_PART_NAMES("First"), R5_DRAW_PART_NAMES("Dynamic")};
    static const char* const sample_names[R5_DrawKinds] =
        {"R5/Draw Repeat Samples", "R5/Draw First Samples", "R5/Draw Dynamic Samples"};
    //	The clock's rate is taken over the whole time since the first call.
    static const u64 tsc0 = __rdtsc(), qpc0 = CPU::QPC();

    if (connected)
    {
        PROF_PLOT("R5/Draw Timer Mode", s_draw_timer.mode);
    }
    if (connected && (s_draw_timer.mode & 1))
    {
        const double ns_per_tick =
            1e9 * double(CPU::QPC() - qpc0) / double(CPU::qpc_freq) / double(__rdtsc() - tsc0);
        for (u32 k = 0; k < R5_DrawKinds; ++k)
        {
            const R5_DrawTicks& sum = s_draw_timer.sums[k];
            PROF_PLOT(sample_names[k], sum.draws);
            if (!sum.draws)
                continue;
            for (u32 i = 0; i < R5_DrawParts; ++i)
            {
                const double ticks = double(sum.ticks[i]) - double(sum.marks[i]) * s_draw_timer.mark_ticks;
                PROF_PLOT_F(part_names[k][i], ticks * ns_per_tick / double(sum.draws));
            }
        }
        PROF_PLOT("R5/Draw Samples Dropped", s_draw_timer.dropped);
    }
    memset(s_draw_timer.sums, 0, sizeof(s_draw_timer.sums));
    s_draw_timer.dropped = 0;

    const u32 next_frame = Device.dwFrame + 1;
    const u32 mode = connected && r__vk_draw_timer ? (next_frame >> 6) & 3 : 0;
    if (mode != s_draw_timer.mode && (mode & 1))
    {
        //	The cost of a mark, with the test in front of it: the best of four runs, as an interrupt only adds.
        s_draw_timer.fenced = 3 == mode;
        s_draw_timer.mark_ticks = 1e9;
        constexpr u32 marks = 64;
        for (u32 run = 0; run < 4; ++run)
        {
            g_r5_draw_timer.begin(R5DrawKind::Repeat);
            for (u32 i = 0; i < marks; ++i)
                R5_DRAW_MARK(Front);
            g_r5_draw_timer.armed = false;
            s_draw_timer.mark_ticks = _min(s_draw_timer.mark_ticks,
                                           double(s_draw_timer.open.ticks[u32(R5DrawPart::Front)]) / double(marks));
        }
    }
    s_draw_timer.mode = mode;
    //	The start moves with the frame, so every place in a list that repeats gets its turn.
    g_r5_draw_timer.countdown = (mode & 1) ? 1 + next_frame % R5_DrawSamplePeriod : R5DrawTimer::never;
}
#undef R5_DRAW_PART_NAMES
#endif
