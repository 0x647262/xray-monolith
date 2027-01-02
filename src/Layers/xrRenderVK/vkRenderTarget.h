// vkRenderTarget.h : render-target images and the rendering-scope switcher.
//
// Two jobs that live together.
//
// 1. Storage behind CRT. Like textures, a VkImage carries no view and no format record, so the registry
//    keyed by VkImageView (what the ID3DRenderTargetView alias resolves to) owns all three. The PSO key
//    needs FormatOf() because a pipeline bakes its attachment formats.
//
// 2. The scope. On D3D11 u_setrt is four independent OMSetRenderTargets slots; with dynamic rendering an
//    attachment set is a vkCmdBeginRendering scope, so changing targets means ending one scope and
//    beginning another. Layout transitions are illegal inside a scope, which makes the switch the only
//    correct place to move a target between "attachment" and "sampled". X-Ray's phases are "write A, then
//    read A while writing B", so every transition they need falls out of the switch boundary.

#pragma once

#include "vkHW.h"
#include "vkDepthLayoutPlan.h"

using VK_DepthUse = vk_depth::Use;

// One regeneration of a target's mip levels 1.., captured under the
// registry lock so the blits can be recorded without it. image is
// VK_NULL_HANDLE when there is nothing to regenerate.
struct VK_MipChainJob
{
    VkImage image = VK_NULL_HANDLE;
    VkExtent2D extent{};
    u32 levels = 1;
    VkFilter filter = VK_FILTER_NEAREST;
    VkImageLayout prior_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    // The target's Record::read_stages at the time the chain was claimed.
    VkPipelineStageFlags2 read_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
};

class VK_RenderTargets
{
public:
    // Creates a single-sample attachment image + view. `depth` picks depth-stencil usage and layout handling.
    // Every target is also SAMPLED, because X-Ray reads its G-buffer back as textures.
    //
    // `shadow_map` marks a depth target that is only ever a shadow map: its stencil aspect (present only when
    // the device could not give it a depth-only format) is never read, so VK_RenderScope::Set opens it with
    // DONT_CARE load/store on the stencil plane instead of preserving it. FALSE for every other target;
    // meaningless for a colour one.
    //
    // `mip_levels` > 1 asks for a mip chain (CRT::create's `mips` / `SampleCount == -1` request,
    // vkSH_RT.cpp). Only a colour target can carry one; for a depth target it is ignored (answered with 1)
    // and it is clamped to the full chain for the extent. The attachment view
    // covers mip 0 alone (a render scope needs levelCount 1); the SAMPLED view covers the whole chain.
    // Barriers and the tracked layout always cover the whole chain, so one Record::layout describes every
    // level. Mips 1.. hold no defined contents until GenerateMips() runs: the target is born "mips dirty" and
    // every later write to mip 0 marks it dirty again.
    VkImageView Create(LPCSTR debug_name, u32 width, u32 height, VkFormat format, BOOL depth, BOOL uav,
                       BOOL shadow_map = FALSE, u32 mip_levels = 1);

    // Mip levels the target actually has (1 for an unknown view or any target
    // created without a chain).
    u32 MipsOf(VkImageView view) const;

    // Regenerates levels 1.. of a mip-chained colour target from level 0 with
    // vkCmdBlitImage (LINEAR where the format filters linearly, NEAREST
    // otherwise), leaving the whole image in SHADER_READ_ONLY_OPTIMAL and the
    // target no longer dirty. Returns FALSE with nothing recorded and the
    // record untouched when the view is unknown, has no chain, is already
    // clean, has no defined mip 0 (UNDEFINED layout) or the format cannot be
    // blitted. Same legality as CopyColor: illegal inside a rendering scope,
    // and the caller MUST invalidate its staged RT bindings afterwards
    // (RCache.invalidate_RT()).
    BOOL GenerateMips(VkCommandBuffer cmd, VkImageView view);

    // Fills EVERY level of a single-layer colour target with `rgba`
    // (vkCmdClearColorImage, whole image) and leaves it in SHADER_READ_ONLY_OPTIMAL
    // with a clean mip chain. The old contents are dead (the barrier leaves UNDEFINED),
    // so it is also the way to give a new target defined contents. FALSE with nothing
    // recorded for an unknown view, a depth or layered target. Same
    // legality as CopyColor: illegal inside a rendering scope, and the caller MUST
    // invalidate its staged RT bindings afterwards (RCache.invalidate_RT()).
    BOOL ClearColor(VkCommandBuffer cmd, VkImageView view, const float rgba[4]);

    // A 3D colour-attachment volume: one image reachable both as a layered attachment and as a volume
    // texture. Two views are required: a 2D_ARRAY view cannot back an HLSL Texture3D sample, and a 3D view
    // cannot be a layered attachment.
    //
    // Returns the ATTACHMENT view (2D_ARRAY, one layer per depth slice), which is this target's identity
    // everywhere else in this registry (Destroy, FormatOf, Transition, LayersOf and the render scope all take
    // it, as they take Create's return value). `*out_sample_view` receives the 3D view a Texture3D slot
    // samples through and `*out_image` the image both views alias; this registry owns both, and Destroy frees
    // them: a caller must never destroy either.
    //
    // VK_NULL_HANDLE on any failure, with nothing registered and no GPU object leaked, so a caller that gated
    // its whole resource set on Supports3D first may treat a null as a hard error.
    VkImageView Create3D(LPCSTR debug_name, u32 width, u32 height, u32 depth, VkFormat format,
                         VkImageView* out_sample_view, VkImage* out_image);

    // Whether this device can back a Create3D volume of this exact shape. 3D plus COLOR_ATTACHMENT is legal
    // but uncommon and its extent limits are lower than the 2D ones, so a caller must ask once per format
    // before creating any of its volumes and abandon the feature as a whole on FALSE: giving up part-way
    // leaves a half-built resource set. `need_blend` additionally demands COLOR_ATTACHMENT_BLEND, for formats
    // the caller's passes blend into.
    BOOL Supports3D(VkFormat format, u32 width, u32 height, u32 depth, BOOL need_blend) const;

    // Whether a plain 2D target of this format can be drawn into, blended into and sampled
    // (COLOR_ATTACHMENT, COLOR_ATTACHMENT_BLEND and SAMPLED_IMAGE in optimal tiling). The 2D
    // Create path does not check blending, so a caller whose passes blend into the target asks
    // this once before creating it: the shader bus object masks write R32_SFLOAT through a blend
    // factor and refuse to turn on when this is FALSE.
    BOOL SupportsColorBlend(VkFormat format) const;

    // Not an immediate vkDestroyImage: the record is retired (vkRetire.h) and freed by CollectGarbage(), so a
    // target released mid-frame cannot free an image the still-open frame command buffer already referenced.
    void Destroy(VkImageView view);

    // VK_FORMAT_UNDEFINED for an unknown view. The swapchain views answer with
    // the swapchain format, so the backbuffer works as a target like any other.
    VkFormat FormatOf(VkImageView view) const;
    VkImage ImageOf(VkImageView view) const;
    // Extent and level count of the target whose attachment image this is; FALSE, outputs untouched, for an
    // image this registry did not create.
    BOOL DescOf(VkImage image, u32& width, u32& height, u32& mips) const;
    //	Companion to FormatOf, for the same reason: a scope's renderArea has to
    //	match the target actually bound rather than whatever the swapchain
    //	happens to be. Answers the swapchain extent for views that are not ours.
    VkExtent2D ExtentOf(VkImageView view) const;

    // The view to sample a target through, given the image a CTexture stored.
    // The texture registry asks this before falling back, because a target's
    // image is registered here and not there - without it every G-buffer read
    // silently resolves to the unbound-slot fallback.
    VkImageView SampledViewOf(VkImage image) const;

    // The view to bind a target through as a STORAGE_IMAGE descriptor: the
    // target's own level-0, single-level view. A storage image descriptor names
    // one mip level, and SampledViewOf answers with the whole chain for a
    // target created with mips. VK_NULL_HANDLE for an image this registry did
    // not create and for a depth target, which can never be a storage image.
    VkImageView StorageViewOf(VkImage image) const;

    // How many layers a target's ATTACHMENT view covers: the depth of a
    // Create3D volume, and 1 for every 2D target and every unknown view.
    // VK_RenderScope::Set clamps its scope layer count against this, because
    // with no viewMask every bound attachment view must cover at least as many
    // layers as the scope asks for (VUID-VkRenderingInfo-viewMask-10859).
    u32 LayersOf(VkImageView view) const;

    // The view type SampledViewOf answers with: VK_IMAGE_VIEW_TYPE_3D for a
    // Create3D volume, VK_IMAGE_VIEW_TYPE_2D for every other target, and
    // VK_IMAGE_VIEW_TYPE_MAX_ENUM for an image this registry did not create.
    // The texture layer needs it to decide whether a bound target satisfies a
    // shader slot's declared dimension without duplicating this registry's
    // bookkeeping (vkTextureView.cpp ViewFor).
    VkImageViewType SampledViewTypeOf(VkImage image) const;

    // Opts a depth target into resting between scopes in DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
    // (vkDepthLayoutPlan.h) instead of SHADER_READ_ONLY_OPTIMAL, and makes graphics descriptors that sample
    // it name that layout (GraphicsSampleLayout). One target at a time: the scene depth. Refused (FALSE,
    // logged) for anything but a single-layer, stencil-carrying depth target that is not a
    // shadow map. Moves the image to that layout (one-shot in the upload batch) before publishing it, so a
    // graphics descriptor never names a layout the image is not in. Call it at target creation, before any
    // frame records a use of the image. FALSE (logged) when refused or when the move could not be submitted;
    // the target then keeps its ordinary rest layout.
    BOOL EnableDepthReadRest(VkImageView view);

    // Whether `view` is the target EnableDepthReadRest opted in. Lock-free.
    BOOL DepthReadRest(VkImageView view) const
    {
        return view != VK_NULL_HANDLE && view == m_ro_rest_view.load(std::memory_order_relaxed);
    }

    // The opted-in target's view, VK_NULL_HANDLE when none. Lock-free.
    VkImageView DepthReadRestView() const
    {
        return m_ro_rest_view.load(std::memory_order_relaxed);
    }

    // The layout a graphics descriptor must name for a sampled image: DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
    // for the opted-in depth target, SHADER_READ_ONLY_OPTIMAL for everything else. A pure function of the
    // image, because the descriptor assembly cache does not fingerprint layouts. Compute reads and the
    // upscaler keep SHADER_READ_ONLY_OPTIMAL and move the record there (AppendTransitionForCompute); the
    // opted-in target is only valid to sample from graphics again after Transition(view, FALSE) returns it.
    VkImageLayout GraphicsSampleLayout(VkImage image) const
    {
        return (image != VK_NULL_HANDLE && image == m_ro_rest_image.load(std::memory_order_relaxed))
                   ? VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
                   : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    // The layout this registry tracks for an image, UNDEFINED for an unknown one. For the -vkdebug descriptor
    // audit, which compares it with what a descriptor names.
    VkImageLayout TrackedLayoutOf(VkImage image) const;

    // Layout barriers recorded for scene depth targets (every depth target but a shadow map) since the last
    // call with reset == TRUE. The depth-rest census prints it.
    u32 DepthLayoutBarriers(BOOL reset);

    // Moves a target between attachment and shader-read layouts. Illegal inside a rendering scope; the scope
    // switcher below calls it. The barrier always leaves from the layout this registry tracks (UNDEFINED only
    // for an image never used yet), so the driver keeps the image's compression metadata; a pass that
    // overwrites the whole target says so with its attachment load op (CLEAR or DONT_CARE), not with the
    // layout.
    //
    // Records nothing when the target is already in the requested layout, except entering attachment layout:
    // an attachment that stays attached across two rendering instances still needs its store ordered before
    // the next instance's load or test (dynamic rendering has no implicit dependency between instances), so
    // that case records a memory barrier. A view this registry does not own is a swapchain view, whose layout
    // the frame loop drives; entering attachment layout records that barrier for it too, since the view may
    // already have been drawn this frame.
    void Transition(VkCommandBuffer cmd, VkImageView view, BOOL to_attachment);

    // Attachment slots a scope can bind: four colour plus depth. Index 4 is
    // always the depth view in the arrays TransitionScope takes and fills.
    static constexpr u32 k_scope_slots = 5;
    // Most depth targets one VK_RenderScope depth run (ArmDepthRun) can cover.
    static constexpr u32 k_run_max = 4;

    // What VK_RenderScope::Set needs to know about each incoming attachment,
    // read in the same locked lookup that transitions it. Defaults are what an
    // unbound slot (or a view this registry does not own and that is not a
    // swapchain view) answers - the same answers the one-attribute accessors
    // above give.
    struct ScopeAttachment
    {
        VkFormat format = VK_FORMAT_UNDEFINED;
        BOOL shadow_map = FALSE;
        //	The layout the record was left in, which is the one the attachment info must name. For a depth
        //	attachment `depth_read` says it is the read-only-depth one.
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        BOOL depth_read = FALSE;
        //	Null for an unbound slot and for a view this registry does not own.
        VkImage image = VK_NULL_HANDLE;
    };

    // The whole boundary of one scope switch in one call: one m_guard lock, one registry lookup per view, one
    // vkCmdPipelineBarrier2 carrying every transition (none recorded when every target is already where it
    // needs to be). `to_read[i]` (null = skip) are the outgoing views, moved to the shader-read layout;
    // `to_attach[i]` (null = skip) are the incoming ones, moved to attachment layout, and `out_attach[i]` is
    // filled for each of them. Each barrier keeps exactly the stage/access/layout/range Transition() computes
    // for that image; batching changes only how many vkCmdPipelineBarrier2 calls carry them. Load ops (CLEAR,
    // DONT_CARE) are the caller's: the barriers never leave from UNDEFINED for a tracked image. An incoming
    // attachment that already rests in its attachment layout (it stays attached from the scope before) adds
    // one memory barrier to the same call, see Transition(). Same legality as Transition(): no scope open.
    // `run_attach` (`run_count` <= k_run_max views, default none) are depth targets that several consecutive
    // scopes will each open on and fully CLEAR, with no reader in between: they move to attachment layout
    // inside this call's one barrier, ahead of the incoming slots above, so the scope that later opens on one
    // finds it attached and records no dependency of its own for that first open (nothing has written it
    // since this barrier). The caller owns that every one is opened with a clear over its whole image.
    // `depth_use` is what the incoming depth view (slot 4) is opened for; it only matters for the target
    // EnableDepthReadRest opted in, which takes its read-only layout for Read and the attachment layout for
    // Write. `out_attach[4].depth_read` reports which it got. The caller forces Write for a scope that clears
    // depth.
    void TransitionScope(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots],
                         const VkImageView to_attach[k_scope_slots], ScopeAttachment out_attach[k_scope_slots],
                         const VkImageView* run_attach = nullptr, u32 run_count = 0,
                         VK_DepthUse depth_use = VK_DepthUse::Write);

    // Graphics-only close: each non-null `to_read[i]` moves to its sampled
    // layout exactly as Transition(view, FALSE) would (no COMPUTE read stage is
    // added), under one m_guard lock and in ONE vkCmdPipelineBarrier2. Same
    // legality as Transition(): no scope open.
    void TransitionToReadBatch(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots]);

    // Compute dispatch only: each non-null `to_read[i]` is sampled by the compute work that follows, so it is
    // widened with the COMPUTE read stage like AppendTransitionForCompute(view, FALSE), plus an optional
    // TransitionForCompute(compute_write, TRUE), under one m_guard lock and in one vkCmdPipelineBarrier2.
    // `compute_write` null = no write target; the reads stay compute reads either way. Same legality as
    // Transition(): no scope open.
    void TransitionBatch(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots], VkImage compute_write);

    // Declares extra pipeline stages that sample this target while it rests in SHADER_READ_ONLY_OPTIMAL
    // (FRAGMENT is always covered). Every barrier into the sampled layout then makes the write visible to
    // those stages, and every barrier out of it waits for them, instead of the wide all-consumer set. Sticky:
    // stages are only added. No-op for a null or unknown view. A compute dispatch that samples a target needs
    // no declaration (the compute transition widens the record on demand, see
    // AppendTransitionForComputeLocked); vertex, geometry or tessellation readers do, before their first read.
    void AddReadStages(VkImageView view, VkPipelineStageFlags2 stages);

    // Copies the position colour target and/or the depth target into their
    // snapshot twins with ONE pre barrier, back-to-back copies and ONE post
    // barrier. Each pair (src, dst) is taken only when both views are non-null
    // and registered, single-layer, same format and extent, the
    // source has defined contents, and the kind matches (colour pair / depth
    // pair). A pair that fails is skipped. Afterwards a copied source is back in
    // its attachment layout (no round trip through the sampled layout) and a
    // copied destination rests in SHADER_READ_ONLY_OPTIMAL. A depth pair copies
    // every aspect of the format. Returns TRUE iff at least one copy was
    // recorded; `*out_pos_copied` (when given) is TRUE iff the colour pair was.
    // Same legality as CopyColor: no rendering scope open, and the caller MUST
    // invalidate its staged RT bindings afterwards (RCache.invalidate_RT()).
    BOOL SnapshotGbuffer(VkCommandBuffer cmd, VkImageView pos_src, VkImageView pos_dst, VkImageView depth_src,
                         VkImageView depth_dst, BOOL* out_pos_copied = nullptr);

    // Direct 1:1 colour copy of one target into another (the DX11 CopyResource equivalent): one batched
    // vkCmdPipelineBarrier2 moving src to TRANSFER_SRC_OPTIMAL and dst to TRANSFER_DST_OPTIMAL from their
    // tracked layouts, one vkCmdCopyImage (mip 0, layer 0, full extent), then one batched barrier returning
    // both to SHADER_READ_ONLY_OPTIMAL (both records' tracked layout is updated to match). Returns FALSE with
    // nothing recorded and no record touched when a view is unknown, the two are the same target, either is
    // depth / a Create3D volume, the format or extent differs, or src has no defined contents;
    // the caller then falls back to a draw. Illegal inside a rendering scope: the caller must have closed it
    // (RenderScopeVK.End(cmd)) and must invalidate its staged RT bindings afterwards (RCache.invalidate_RT()),
    // because the raw End bypasses RCache and a same-set set_RT_apply would early-out and never reopen a
    // scope.
    BOOL CopyColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view);

    // CopyColor for two targets of one format whose extents may differ: one vkCmdBlitImage of mip 0
    // scaling the whole source onto the whole destination with `filter`, between the same tracked-layout
    // barriers and with the same rest layout, record updates, refusals (except the extent) and legality
    // as CopyColor. Use VK_FILTER_NEAREST for a target whose texels are packed data rather than colour:
    // interpolating them mixes unrelated values.
    BOOL BlitColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view, VkFilter filter);

    // What CopyColorToBuffer did.
    enum class BufferCopy : u8
    {
        Recorded,    // the copy is in the command buffer
        Unavailable, // unknown view, or no defined contents yet: nothing recorded, try again later
        Refused      // depth, layered or a block outside the image: nothing recorded, will never copy
    };

    // Copies the w x h block at (x, y) of mip 0 of a single-layer colour target into the
    // start of `dst` (tightly packed rows, no row padding), for a host readback: ONE barrier from the
    // TRACKED layout to TRANSFER_SRC_OPTIMAL, one vkCmdCopyImageToBuffer, ONE barrier back to the
    // SAME layout the record held (the record is untouched, unlike CopyColor which rests in
    // SHADER_READ_ONLY_OPTIMAL). `dst` needs TRANSFER_DST usage and w * h * texel bytes of room;
    // ordering the buffer write against the host is the caller's. Same legality as CopyColor:
    // illegal inside a rendering scope, and the caller MUST invalidate its staged RT bindings
    // afterwards (r5_rt_close_scope does both).
    BufferCopy CopyColorToBuffer(VkCommandBuffer cmd, VkImageView view, VkBuffer dst, u32 x, u32 y, u32 w, u32 h);

    // Third layout, for a target a compute shader writes as a storage image: GENERAL is the only layout
    // VK_DESCRIPTOR_TYPE_STORAGE_IMAGE accepts, but the graphics draw path (CBackend::PrepareDrawVK,
    // vkDraw.cpp) names SHADER_READ_ONLY_OPTIMAL for every SAMPLED_IMAGE it pushes (bar the scene depth, see
    // GraphicsSampleLayout), so a UAV target must
    // leave GENERAL as soon as the dispatch that wrote it returns, or the next draw that samples it is a
    // layout mismatch. Illegal inside a rendering scope; compute dispatch itself requires none open
    // (vk_submit_dispatch, vkDispatch.cpp). No-op for an image this registry did not create, or one already where
    // it needs to be.
    void TransitionForCompute(VkCommandBuffer cmd, VkImage image, BOOL writing);
    // Non-recording twin of TransitionForCompute for batching: writes the
    // barrier into `out` (room for 1) instead of recording it, advances the
    // tracked layout exactly as the recording form does, and returns how many
    // were written - 0 for a null or foreign image or one already where it
    // needs to be. TransitionForCompute is a thin wrapper over this, so the two
    // cannot disagree. The caller must record `out` before any later command
    // depends on the new layout.
    u32 AppendTransitionForCompute(VkImage image, BOOL writing, VkImageMemoryBarrier2* out);

    // Lends a target to foreign code that records into the same frame and expects it in GENERAL, and takes it
    // back: `lend` TRUE moves it from its tracked layout to GENERAL, FALSE moves it back. The record keeps the
    // tracked layout throughout, so the two calls bracket the foreign commands and nothing in between may use the
    // target through this registry. No-op for an unknown view and for a target without defined contents. Same
    // legality as Transition(): no scope open.
    void LendInGeneral(VkCommandBuffer cmd, VkImageView view, BOOL lend);

    void DestroyAll();

    // Frees retired targets whose last-use frame the timeline has passed. Called once per frame from where
    // TexturesVK.CollectGarbage() runs (CRenderDeviceRenderR5::EstablishFrame, after BeginFrame), for the
    // same reason: a queued or still-recording frame may reference a target Destroy() retired. force=TRUE
    // (level unload, right after an explicit vkDeviceWaitIdle) frees unconditionally.
    void CollectGarbage(BOOL force = FALSE);

    // Memory attribution and the retirement snapshot for the reset-memory record: retired bytes are captured
    // from VMA at creation and carried with the deferred record, so no close-time VMA walk is needed. Census
    // in one m_guard scope; live and retired bytes overlap VMA heap usage, so callers must not add them to
    // VmaBudget pressure. live sums alloc_bytes over m_records. retire_min/retire_max are the
    // smallest/largest Retired::stamp.frame this call observed - the
    // timeline value each retiree becomes safe to free at, not a byte
    // size. Both are 0 when retired_count == 0; a caller MUST check
    // retired_count before treating 0 as a real timeline value.
    struct MemorySnapshot
    {
        u32 live_count = 0;
        u32 retired_count = 0;
        u64 live_bytes = 0;
        u64 retired_bytes = 0;
        u64 retire_min = 0;
        u64 retire_max = 0;
    };
    MemorySnapshot SnapshotMemory() const;

private:
    // The shared body of CopyColor (scaled FALSE, same extent required) and BlitColor.
    BOOL TransferColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view, BOOL scaled, VkFilter filter);

    struct Record
    {
        VkImage image = VK_NULL_HANDLE;
        //	Equals view for a 2D colour target without a chain; a chained target gets a view over every level, and a
        //	Create3D volume a 3D view of the same image (its attachment view is 2D_ARRAY). A depth target with a
        //	stencil plane gets a second, DEPTH-only view, because the attachment view's DEPTH|STENCIL aspect is
        //	illegal in a sampler descriptor.
        VkImageView sampled_view = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        u64 alloc_bytes = 0;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        u32 width = 0, height = 0;
        BOOL depth = FALSE;
        //	Create()'s shadow_map argument; see there.
        BOOL shadow_map = FALSE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        //	Stages that sample this target while it rests in SHADER_READ_ONLY_OPTIMAL:
        //	the destination of every barrier into that layout and the source of every
        //	one out of it. Grown only through AddReadStages and the compute
        //	transition; fragment is what the draw path samples from by default.
        VkPipelineStageFlags2 read_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        //	TRUE from the barrier that moved this record to attachment layout for
        //	a depth run (TransitionScope's run_attach) until the first scope that
        //	opens on it: nothing has been written to the image since that
        //	barrier, so that open needs no write-to-write dependency.
        BOOL attach_unwritten = FALSE;
        //	EnableDepthReadRest opted this depth target in: it rests in DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
        //	between scopes (vkDepthLayoutPlan.h).
        BOOL ro_rest = FALSE;

        //	Mip chain (Create()'s mip_levels). `mips` is the image's level count: 1 for every target without a
        //	chain and every Create3D volume. `layout` above is one value for the whole chain: barriers always span
        //	all `mips` levels. `mips_dirty` is only TRUE when mips > 1: levels 1.. are stale, never generated or
        //	mip 0 written since. `can_blit` / `blit_linear` are the format's optimal-tiling BLIT_SRC+BLIT_DST
        //	support and whether it also filters linearly, probed once at creation for GenerateMips.
        u32 mips = 1;
        BOOL mips_dirty = FALSE;
        BOOL can_blit = FALSE;
        BOOL blit_linear = FALSE;

        //	Create3D only. `layers` is the volume's depth, which is the layerCount its 2D_ARRAY attachment view
        //	covers, and `sampled_view_type` is VK_IMAGE_VIEW_TYPE_3D because `sampled_view` is then a different
        //	view of the same image rather than an aspect variation of the attachment one. A 2D target keeps the
        //	defaults.
        u32 layers = 1;
        VkImageViewType sampled_view_type = VK_IMAGE_VIEW_TYPE_2D;
    };

    // What Destroy() needs to free later, captured from a Record before that Record is erased: the record
    // cannot survive in m_records/m_by_image (every query, SampledViewOf included, must stop seeing a
    // destroyed target immediately), but the GPU objects must outlive the currently recording frame.
    struct Retired
    {
        VkImage image = VK_NULL_HANDLE;
        VkImageView sampled_view = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        u64 alloc_bytes = 0;
        // With the upload timeline: the target's asynchronous initial transition
        // (InitialTransition, no host wait) may be in flight.
        VK_RetireStamp stamp;
    };

    // Issues vkDestroyImageView/vmaDestroyImage for one retired entry.
    static void FreeRetired(Retired& r);

    // Claims a stale mip chain for regeneration: marks the target clean and
    // resting in SHADER_READ_ONLY_OPTIMAL, which is where the recorded blits
    // leave it. Returns an empty job when GenerateMips has nothing to do.
    VK_MipChainJob TakeDirtyMipChain(VkImageView view);

    // Which attachment kinds a scope open keeps attached from the scope before
    // it, so no layout barrier orders the earlier store against the next
    // load/test. Filled by AppendTransition, consumed by RecordDependency.
    struct Retained
    {
        bool colour = false;
        bool depth = false;
    };

    // Appends this record's attachment<->shader-read barrier to `out` (0 or 1)
    // and advances the record's tracked layout to match. Caller holds m_guard
    // and records the barrier. `kept`, when given with to_attachment, is set for
    // the record's kind if it already rests in attachment layout.
    // `use` and `compute` only matter for a depth record with ro_rest: `use` picks the attachment layout
    // (read-only depth or writable), and a non-attachment move goes to the graphics sampling layout, or to
    // SHADER_READ_ONLY_OPTIMAL when `compute` is set.
    static u32 AppendTransition(Record& rec, BOOL to_attachment, VkImageMemoryBarrier2* out,
                                Retained* kept = nullptr, VK_DepthUse use = VK_DepthUse::Write,
                                BOOL compute = FALSE);

    // Moves a target a compute shader is about to sample into its sampled
    // layout. Widens the record's read stages with COMPUTE first; when the
    // target already rests in SHADER_READ_ONLY_OPTIMAL from a barrier that did
    // not cover compute, records one same-layout barrier from every earlier
    // writer to COMPUTE so a compute reader can never race a write the earlier
    // barrier did not reach. Writes at most one barrier to `out`; the caller
    // holds m_guard.
    static u32 AppendComputeRead(Record& rec, VkImageMemoryBarrier2* out);

    // The body of AppendTransitionForCompute for a caller already holding m_guard.
    u32 AppendTransitionForComputeLocked(VkImage image, BOOL writing, VkImageMemoryBarrier2* out);

    // Records `images` plus, for each kind in `kept`, the attachment-write to
    // attachment-read/write memory barrier that kind needs between two
    // rendering instances, all in one vkCmdPipelineBarrier2. Nothing when both
    // are empty.
    static void RecordDependency(VkCommandBuffer cmd, const VkImageMemoryBarrier2* images, u32 count,
                                 const Retained& kept);

    // Puts a freshly created target into the shader-read resting layout, so it is legal to sample before any
    // phase has rendered into it.
    //
    // `zero_first` additionally clears the image to (0,0,0,0) in the same one-shot submit. Create3D needs it:
    // a volume is sampled by passes that run before the pass filling it, and D3D's 3D render targets start
    // cleared, so undefined contents there are visible garbage rather than the fixed boundary condition a
    // solver reads. A 2D target does not ask: its contents are undefined at creation.
    //
    // `mips` is the image's level count; the barrier and the optional clear cover every level, so the whole
    // chain starts in the resting layout.
    static void InitialTransition(VkImage image, VkFormat format, VkImageLayout& out_layout,
                                  BOOL zero_first = FALSE, u32 mips = 1);

    xr_unordered_map<VkImageView, Record> m_records;
    xr_unordered_map<VkImage, VkImageView> m_by_image;
    xr_vector<Retired> m_retired;
    mutable xrCriticalSection m_guard;

    //	The one depth target EnableDepthReadRest opted in, as view and image. Written under m_guard on the
    //	render thread; read lock-free by the scope switch and the descriptor assembly.
    std::atomic<VkImageView> m_ro_rest_view{VK_NULL_HANDLE};
    std::atomic<VkImage> m_ro_rest_image{VK_NULL_HANDLE};

    //	Teardown-ordering wait latch. R4's CRender::destroy() (r4.cpp) xr_delete()s Target with no explicit
    //	wait, and R5's CRender::destroy() (r5.cpp) keeps that exact order: the ordering contract is "release in
    //	this textual sequence, nothing more". D3D9's Release() only decrements a COM refcount and the driver
    //	defers the GPU free until no submitted work touches the resource; vkDestroyImage has no such deferral
    //	(VUID-vkDestroyImage-image-01000 fires when a destroy races a still-in-flight command buffer).
    //	CRenderTarget::~CRenderTarget() runs Destroy() while CRender::destroy() unwinds, before
    //	CRenderDeviceRenderR5::OnDeviceDestroy's own vkDeviceWaitIdle, so that wait is too late for this call
    //	chain. Reordering the engine-level destroy would itself diverge from R4, so the wait is reproduced here.
    //
    //	Destroy() issues no immediate vkDestroyImage, so the latch does not gate a Destroy() racing a
    //	still-recording frame; retirement covers that. The latch covers the teardown-ordering race against
    //	submitted queue work, which the timeline semaphore alone does not cover for a target created and
    //	destroyed in the same run without a full frame (nothing bumped the timeline for it to wait on).
    //	CollectGarbage(force=TRUE) and DestroyAll() check it, latched: the first of either since the last
    //	Create() blocks for the device to go idle, every later one in the same teardown batch is a free no-op.
    bool m_idle_pending = true;
};

extern VK_RenderTargets RenderTargetsVK;

#include "vkRenderScope.h"
