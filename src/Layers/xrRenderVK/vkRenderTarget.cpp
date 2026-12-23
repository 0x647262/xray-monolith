// vkRenderTarget.cpp - VK_RenderTargets (attachment image storage behind the ID3DRenderTargetView alias)
// and VK_RenderScope (the one open vkCmdBeginRendering scope). Contracts are in vkRenderTarget.h.
//
// The invariant that matters: an attachment set is a scope, so changing targets ends one scope and begins
// another, and layout transitions are only legal at that boundary.
//
// - Set() is where a target moves between attachment and shader-read layout. Nothing else may transition
//   a target while a scope is open.
// - ClearNextOpen/ClearDepthNextOpen only arm a load op, consumed by the next Set() that binds something.
//   A pass that draws nothing therefore keeps the previous frame's content; callers that must clear
//   regardless force the scope open with no draw (CBackend::set_RT_apply). D3D11 clears the named view at
//   the call, but the arm cannot name one, so a latch not consumed by the time a Set() binds nothing, or
//   the frame ends, is dropped instead of clearing whatever unrelated target opens next.
// - Every scope open or close bumps Generation(); the draw path memoises command-buffer state and discards
//   the memo when that changes, so any code that ends a scope by hand must go through End()/Set() rather
//   than calling vkCmdEndRendering directly.

#include "stdafx.h"
#include "vkRenderTarget.h"
#include "vkBarrier.h"
#include "vkDraw.h"
#include "vkFormatTraits.h"
#include "vkLog.h"
#include "vkGpuProfiler.h" // undefined-transition counter
#include "../xrRenderVK/vkDebugGate.h"

#include <algorithm>
#include <cstring>

VK_RenderTargets RenderTargetsVK;
VK_RenderScope RenderScopeVK;

//	Fixed literal names: pass names must outlive the scope (breadcrumbs keep the pointer), which a name
//	built fresh per call would not.
LPCSTR VK_SpotSmapSlotName(u32 slot0based)
{
	static const LPCSTR names[8] = {
		"spot smap begin 0", "spot smap begin 1", "spot smap begin 2", "spot smap begin 3",
		"spot smap begin 4", "spot smap begin 5", "spot smap begin 6", "spot smap begin 7",
	};
	return (slot0based < 8) ? names[slot0based] : "spot smap begin";
}

//	Records the barriers and counts those that leave UNDEFINED: the tracked-layout
//	transitions here should almost never do (see vkGpuProfiler.h).
static void r5_record_barriers(VkCommandBuffer cmd, const VkImageMemoryBarrier2* barriers, u32 count)
{
	vk_barrier::Record(cmd, barriers, count);
	vkGpuProfiler::NoteUndefinedTransitions(barriers, count);
}

// ---------------------------------------------------------------------------
//	Debug names and pass labels go through HWVK.SetObjectName / LabelBegin / LabelEnd (vkRenderDebug.cpp).
//	VK_EXT_debug_utils is enabled whenever markers are wanted (RenderDebug::MarkersEnabled()), not only
//	under validation, so RenderDoc / Nsight see the pass hierarchy without the validation overhead; under
//	validation the layer also copies the active label region and the bound objects' names into every
//	message, so a draw-time complaint names the pass and the target. Objects carry the name their creator
//	already has, so a layer message joins to the create lines by name.
static void r5_debug_object_name(VkObjectType type, u64 handle, LPCSTR name)
{
	HWVK.SetObjectName(type, handle, name);
}
// ---------------------------------------------------------------------------
//	VK_EXT_memory_priority hint for a render-target allocation. VMA honours
//	VmaAllocationCreateInfo::priority only on dedicated allocations and only when the allocator was created
//	with VMA_ALLOCATOR_CREATE_EXT_MEMORY_PRIORITY_BIT (vkDeviceInit.cpp); targets at or above
//	r5_rt_wants_dedicated's threshold are forced dedicated, so they carry it. Smaller ones suballocate from
//	a shared block and inherit its priority; they are a few MB in total, so losing the hint costs nothing
//	next to the fullscreen chain. At the 0.0 default the large ones were the first things the driver
//	demoted under VRAM pressure, below textures at 0.5. Shadow targets are re-rendered every frame and
//	tolerate a short stall better than the main frame chain, so they sit just under it.
static float r5_rt_memory_priority(LPCSTR name)
{
	//	The shadow maps, by registry name: the spot atlas, the point-shadow buckets, the rain shelter map,
	//	the sun cascades and their min/max reduction. By name, not size: bucket sizes vary.
	static const LPCSTR shadow_names[] = {"spot_smap", "point_smap", "rain_smap", "smap_depth", "smap_minmax"};
	if (name)
		for (LPCSTR shadow : shadow_names)
			if (strstr(name, shadow))
				return 0.9f;
	return 1.0f;
}

//	Dedicated allocation only where it pays. Forcing every target dedicated would give each of the dozens
//	of small utility targets (luminance chain, 1x1/64x64 helpers, low-res bloom stages) its own
//	vkAllocateMemory and count against maxMemoryAllocationCount for no benefit. The fullscreen colour/depth
//	chain, the G-buffer and the large shadow maps do gain (the driver can place them contiguously and apply
//	the memory priority); a 4 MiB floor (1024x1024 RGBA8) keeps every full-frame target at 1024x1024 or
//	above dedicated while smaller helper and low-res targets suballocate. An unmapped format (texel size 0)
//	cannot be sized and stays dedicated; anything the driver itself prefers or requires dedicated is still
//	promoted by VMA.
static bool r5_rt_wants_dedicated(u64 texels, VkFormat format)
{
	constexpr u64 k_dedicated_min_bytes = 4ull << 20;
	const u32 texel_size = vk_format_texel_bytes(format);
	if (0 == texel_size)
		return true;
	return texels * texel_size >= k_dedicated_min_bytes;
}

//	Extent of one mip level: halved per level, never below one texel.
static u32 r5_mip_extent(u32 base, u32 level)
{
	const u32 v = base >> level;
	return v ? v : 1;
}

//	The usage every Create3D volume carries, named once so the capability probe and the image it validates
//	cannot disagree. TRANSFER_DST is for the creation-time zero-clear; SAMPLED is for the 3D view.
static constexpr VkImageUsageFlags k_3d_target_usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

VkImageView VK_RenderTargets::Create(LPCSTR debug_name, u32 width, u32 height, VkFormat format,
                                     BOOL depth, BOOL uav, BOOL shadow_map, u32 mip_levels)
{
	if (0 == width || 0 == height || VK_FORMAT_UNDEFINED == format)
	{
		r5_note_hard_failure("VK RT: bad create params");
		static volatile LONG s_reported_bad_params = 0;
		if (0 == ::InterlockedExchange(&s_reported_bad_params, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: bad create params for '%s' (%ux%u fmt %u)", debug_name, width, height, format);
		return VK_NULL_HANDLE;
	}

	//	A UAV target carries VK_IMAGE_USAGE_STORAGE_BIT, which the format must support
	//	(VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, plus shaderStorageImageExtendedFormats for formats outside the
	//	core set: rgb10a2, r11g11b10f, rg16f, r16f ...). Adding the usage anyway makes vkCreateImage fail in the
	//	driver or yields an image no storage descriptor may name, so an unsupported UAV format fails the create
	//	cleanly here and the caller (a bus target, the HDAO path) reports it. Not r5_note_hard_failure: the
	//	device is fine.
	if (uav && !HWVK.FormatSupportsStorageImage(format))
	{
		RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
		    "VK RT: '%s' (%ux%u fmt %u) cannot be a UAV target - the format has no storage-image support "
		    "(extended formats %s)",
		    debug_name, width, height, u32(format), HWVK.has_storage_ext_formats ? "enabled" : "not enabled");
		return VK_NULL_HANDLE;
	}

	//	Mip chain: colour targets only (a depth target stays one level), clamped to the full chain for the
	//	extent: 1 + floor(log2(max(w, h))).
	u32 levels = 1;
	if (mip_levels > 1 && !depth)
	{
		u32 full = 1;
		for (u32 m = (width > height ? width : height); m > 1; m >>= 1)
			++full;
		levels = (mip_levels < full) ? mip_levels : full;
	}

	Record rec;
	rec.format = format;
	rec.width = width;
	rec.height = height;
	rec.depth = depth;
	rec.shadow_map = depth ? shadow_map : FALSE;
	rec.mips = levels;
	rec.mips_dirty = (levels > 1) ? TRUE : FALSE;

	VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent = {width, height, 1};
	ici.mipLevels = levels;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	//	SAMPLED on every target, not just the ones that look like textures: X-Ray's deferred phases read the
	//	whole G-buffer back, including depth. TRANSFER_SRC/DST on every target too: the exposure instrument
	//	reads a target back with vkCmdCopyImageToBuffer and CRender::RenderToTarget blits the backbuffer into
	//	one ($user$ui, the 3D PDA screen); a transfer op on an image without the bit is a usage violation.
	ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		(depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
	if (uav)
		ici.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo aci{};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	//	Attachments are the classic case for a dedicated allocation, and VMA only chooses it for allocations
	//	over its heuristic size, so the large ones ask explicitly (r5_rt_wants_dedicated).
	aci.flags = r5_rt_wants_dedicated(u64(width) * height, format) ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : 0;
	aci.priority = r5_rt_memory_priority(debug_name);

	if (VK_SUCCESS != vmaCreateImage(HWVK.vma_allocator, &ici, &aci, &rec.image, &rec.alloc, nullptr))
	{
		r5_note_hard_failure("VK RT: vmaCreateImage");
		static volatile LONG s_reported_vma_image = 0;
		if (0 == ::InterlockedExchange(&s_reported_vma_image, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: vmaCreateImage failed for '%s' (%ux%u fmt %u)", debug_name, width, height, format);
		return VK_NULL_HANDLE;
	}

	VmaAllocationInfo alloc_info{};
	vmaGetAllocationInfo(HWVK.vma_allocator, rec.alloc, &alloc_info);
	rec.alloc_bytes = alloc_info.size;

	VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
	vci.image = rec.image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = format;
	vci.subresourceRange = {vk_format_aspect(format), 0, 1, 0, 1};
	if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.view))
	{
		r5_note_hard_failure("VK RT: vkCreateImageView");
		static volatile LONG s_reported_image_view = 0;
		if (0 == ::InterlockedExchange(&s_reported_image_view, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: vkCreateImageView failed for '%s'", debug_name);
		vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
		return VK_NULL_HANDLE;
	}

	rec.sampled_view = rec.view;
	if (levels > 1)
	{
		//	The attachment view covers mip 0 only (a render scope needs levelCount 1), so a chained target samples
		//	through a second view spanning every level. Failure degrades to the mip-0 view: the target still
		//	samples, without its chain.
		VkImageViewCreateInfo mci = vci;
		mci.subresourceRange.levelCount = levels;
		VkImageView chain_view = VK_NULL_HANDLE;
		if (VK_SUCCESS == vkCreateImageView(HWVK.device, &mci, nullptr, &chain_view))
			rec.sampled_view = chain_view;
		else
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: mip-chain sampled view failed for '%s', it will sample mip 0 only", debug_name);

		VkFormatProperties fp{};
		vkGetPhysicalDeviceFormatProperties(HWVK.physical_device, format, &fp);
		const VkFormatFeatureFlags blit_need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
		rec.can_blit = (blit_need == (fp.optimalTilingFeatures & blit_need)) ? TRUE : FALSE;
		if (!rec.can_blit)
			RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: format %u of '%s' cannot be blitted, GenerateMips will refuse its chain", format, debug_name);
		rec.blit_linear = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? TRUE : FALSE;
	}
	if (depth && (vk_format_aspect(format) & VK_IMAGE_ASPECT_STENCIL_BIT))
	{
		//	A combined depth/stencil target needs a second view to be sampleable: the attachment view carries
		//	DEPTH|STENCIL, and a combined-image-sampler descriptor rejects a view with more than one aspect
		//	(VUID-VkDescriptorImageInfo-imageView-01976). A depth-only format (shadow maps) skips this: its
		//	attachment view is already single-aspect, so `sampled_view = view` above stands.
		VkImageViewCreateInfo dci = vci;
		dci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
		if (VK_SUCCESS != vkCreateImageView(HWVK.device, &dci, nullptr, &rec.sampled_view))
		{
			if (RenderDebug::Enabled())
				RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
				    "VK RT: depth-only view failed for '%s', it will not be sampleable", debug_name);
			rec.sampled_view = rec.view;
		}
	}

	//	A target is sampleable from the moment it exists, before any phase has rendered into it: r3 binds the
	//	whole G-buffer to shaders that run before the pass filling it, and D3D11 samples an untouched target
	//	happily. An image left at UNDEFINED that a descriptor names as SHADER_READ_ONLY_OPTIMAL is a draw-time
	//	error in Vulkan, so it starts in the resting layout Transition(..., FALSE) returns it to (contents
	//	undefined either way).
	InitialTransition(rec.image, rec.format, rec.layout, FALSE, levels);

	//	Every handle this record owns carries the target's own name, so a layer message prints '<name>' instead
	//	of a handle. The image and its views share the name: the message already says which object type it
	//	means.
	r5_debug_object_name(VK_OBJECT_TYPE_IMAGE, u64(uintptr_t(rec.image)), debug_name);
	r5_debug_object_name(VK_OBJECT_TYPE_IMAGE_VIEW, u64(uintptr_t(rec.view)), debug_name);
	if (rec.sampled_view != rec.view)
		r5_debug_object_name(VK_OBJECT_TYPE_IMAGE_VIEW, u64(uintptr_t(rec.sampled_view)), debug_name);

	xrCriticalSectionGuard guard(m_guard);
	m_records[rec.view] = rec;
	m_by_image[rec.image] = rec.view;
	//	A freshly created target will be bound and drawn into by future frames, so any later
	//	Destroy()/DestroyAll() must re-earn its idle wait rather than trust one spent before this image existed
	//	(see m_idle_pending, vkRenderTarget.h).
	m_idle_pending = true;
	if (RenderDebug::Enabled())
		RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
		    "VK RT: '%s' %ux%u fmt %u%s%s", debug_name, width, height, format, depth ? " (depth)" : "",
		    levels > 1 ? " (mip chain)" : "");
	return rec.view;
}

BOOL VK_RenderTargets::Supports3D(VkFormat format, u32 width, u32 height, u32 depth, BOOL need_blend) const
{
	if (0 == width || 0 == height || 0 == depth || VK_FORMAT_UNDEFINED == format)
		return FALSE;

	//	VUID-VkRenderingInfo-layerCount-07817: a layered scope over this volume asks for `depth` layers. A
	//	device whose framebuffer layer limit is lower could never render every slice, and rendering a prefix of
	//	a simulation volume is worse than none.
	if (depth > HWVK.physical_device_props.limits.maxFramebufferLayers)
		return FALSE;

	VkFormatProperties fp{};
	vkGetPhysicalDeviceFormatProperties(HWVK.physical_device, format, &fp);
	const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
		VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
		VkFormatFeatureFlags(need_blend ? VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT : 0);
	if (need != (fp.optimalTilingFeatures & need))
		return FALSE;

	//	The combination, not just the format: 3D plus COLOR_ATTACHMENT is legal but uncommon, and the extents a
	//	driver allows for it are lower than the 2D ones, so the caller's dimensions are checked here.
	VkImageFormatProperties ifp{};
	if (VK_SUCCESS != vkGetPhysicalDeviceImageFormatProperties(HWVK.physical_device, format,
	        VK_IMAGE_TYPE_3D, VK_IMAGE_TILING_OPTIMAL, k_3d_target_usage,
	        VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT, &ifp))
		return FALSE;

	return (width <= ifp.maxExtent.width && height <= ifp.maxExtent.height && depth <= ifp.maxExtent.depth)
		? TRUE : FALSE;
}

BOOL VK_RenderTargets::SupportsColorBlend(VkFormat format) const
{
	if (VK_FORMAT_UNDEFINED == format)
		return FALSE;
	VkFormatProperties fp{};
	vkGetPhysicalDeviceFormatProperties(HWVK.physical_device, format, &fp);
	const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
		VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
	return need == (fp.optimalTilingFeatures & need) ? TRUE : FALSE;
}

VkImageView VK_RenderTargets::Create3D(LPCSTR debug_name, u32 width, u32 height, u32 depth,
                                       VkFormat format, VkImageView* out_sample_view, VkImage* out_image)
{
	if (!out_sample_view || !out_image)
	{
		r5_note_hard_failure("VK RT: Create3D without both out params");
		return VK_NULL_HANDLE;
	}
	*out_sample_view = VK_NULL_HANDLE;
	*out_image = VK_NULL_HANDLE;

	//	Re-asked even of a caller that already gated its whole set on it: this
	//	is the only place that can promise nothing was registered and nothing
	//	leaked when the answer is no.
	if (!Supports3D(format, width, height, depth, FALSE))
	{
		RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
		    "VK RT: no 3D colour-attachment support for '%s' (%ux%ux%u fmt %u)",
		    debug_name, width, height, depth, format);
		return VK_NULL_HANDLE;
	}

	Record rec;
	rec.format = format;
	rec.width = width;
	rec.height = height;
	rec.layers = depth;
	rec.sampled_view_type = VK_IMAGE_VIEW_TYPE_3D;

	VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
	//	VUID-VkImageViewCreateInfo-image-06723: without this flag a 3D image
	//	cannot carry a 2D_ARRAY view at all, so the layered attachment view
	//	below depends on it entirely.
	ici.flags = VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
	ici.imageType = VK_IMAGE_TYPE_3D;
	ici.format = format;
	ici.extent = {width, height, depth};
	ici.mipLevels = 1;
	//	A 3D image has exactly one array layer; its SLICES are what the
	//	attachment view exposes as layers.
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = k_3d_target_usage;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo aci{};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = r5_rt_wants_dedicated(u64(width) * height * depth, format) ? VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT : 0;
	aci.priority = r5_rt_memory_priority(debug_name);

	if (VK_SUCCESS != vmaCreateImage(HWVK.vma_allocator, &ici, &aci, &rec.image, &rec.alloc, nullptr))
	{
		r5_note_hard_failure("VK RT: vmaCreateImage (3D)");
		static volatile LONG s_reported_vma_image_3d = 0;
		if (0 == ::InterlockedExchange(&s_reported_vma_image_3d, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: vmaCreateImage failed for 3D '%s' (%ux%ux%u fmt %u)",
			    debug_name, width, height, depth, format);
		return VK_NULL_HANDLE;
	}

	VmaAllocationInfo alloc_info{};
	vmaGetAllocationInfo(HWVK.vma_allocator, rec.alloc, &alloc_info);
	rec.alloc_bytes = alloc_info.size;

	//	Attachment view: one layer per depth slice, so a layered scope can address slice N as layer N and a
	//	geometry shader's Layer output routes a primitive there. levelCount must be 1
	//	(VUID-VkImageViewCreateInfo-image-04970), and baseArrayLayer/layerCount are bounded by extent.depth
	//	rather than arrayLayers (VUID-VkImageViewCreateInfo-image-02724, -subresourceRange-02725).
	VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
	vci.image = rec.image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
	vci.format = format;
	vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, depth};
	if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.view))
	{
		r5_note_hard_failure("VK RT: vkCreateImageView (3D attachment)");
		static volatile LONG s_reported_layered_view = 0;
		if (0 == ::InterlockedExchange(&s_reported_layered_view, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: layered attachment view failed for '%s'", debug_name);
		vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
		return VK_NULL_HANDLE;
	}

	//	Sample view: the same image as one volume texture. Required: the 2D_ARRAY view above cannot back a
	//	Texture3D sample.
	VkImageViewCreateInfo sci = vci;
	sci.viewType = VK_IMAGE_VIEW_TYPE_3D;
	sci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	if (VK_SUCCESS != vkCreateImageView(HWVK.device, &sci, nullptr, &rec.sampled_view))
	{
		r5_note_hard_failure("VK RT: vkCreateImageView (3D sample)");
		static volatile LONG s_reported_volume_view = 0;
		if (0 == ::InterlockedExchange(&s_reported_volume_view, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: volume sample view failed for '%s'", debug_name);
		vkDestroyImageView(HWVK.device, rec.view, nullptr);
		vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
		return VK_NULL_HANDLE;
	}

	//	Sampleable and zeroed from the moment it exists: the resting-layout reason of Create(), plus the
	//	defined initial contents a volume needs (see InitialTransition's declaration).
	InitialTransition(rec.image, rec.format, rec.layout, TRUE);

	//	Same naming contract as Create: image plus both views, one name.
	r5_debug_object_name(VK_OBJECT_TYPE_IMAGE, u64(uintptr_t(rec.image)), debug_name);
	r5_debug_object_name(VK_OBJECT_TYPE_IMAGE_VIEW, u64(uintptr_t(rec.view)), debug_name);
	r5_debug_object_name(VK_OBJECT_TYPE_IMAGE_VIEW, u64(uintptr_t(rec.sampled_view)), debug_name);

	xrCriticalSectionGuard guard(m_guard);
	m_records[rec.view] = rec;
	m_by_image[rec.image] = rec.view;
	m_idle_pending = true;
	if (RenderDebug::Enabled())
		RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
		    "VK RT: '%s' %ux%ux%u fmt %u (3D, %u layers)", debug_name, width, height, depth, format, depth);

	*out_sample_view = rec.sampled_view;
	*out_image = rec.image;
	return rec.view;
}

void VK_RenderTargets::InitialTransition(VkImage image, VkFormat format, VkImageLayout& out_layout,
                                         BOOL zero_first, u32 mips)
{
	//	Load-time one-shot joining the shared upload batch. Allocate, record and submit are one span under the
	//	batch's own guard (the pool is externally synchronized for recording too); queue_guard is taken only
	//	inside the batch's submit (see vkHW.h), not here. The transition is never host-waited: every consumer
	//	is a later submit on the same graphics queue, and the barrier below, with UploadConsumerStages() as its
	//	destination scope, orders them after it.
	VK_UploadBatchScope span;
	if (!span.valid())
		return;
	const VkCommandBuffer cmd = span.cmd();

	//	A 3D image's slices are covered by layerCount 1: arrayLayers is 1 for
	//	VK_IMAGE_TYPE_3D and a barrier/clear range counts array layers, not
	//	depth slices. levelCount covers the whole mip chain (1 for every image
	//	but a Create() that asked for one).
	const VkImageSubresourceRange whole = vk_barrier::Range(vk_format_aspect(format), 0, mips, 0, 1);

	//	The final barrier leaves UNDEFINED unless a clear came first, in which case it leaves
	//	TRANSFER_DST and waits on that clear instead of on nothing.
	VkImageLayout rest_from = VK_IMAGE_LAYOUT_UNDEFINED;
	VkPipelineStageFlags2 rest_src_stage = VK_PIPELINE_STAGE_2_NONE;
	VkAccessFlags2 rest_src_access = 0;

	if (zero_first)
	{
		//	UNDEFINED -> TRANSFER_DST, clear, TRANSFER_DST -> shader-read.
		const VkImageMemoryBarrier2 to_dst =
			vk_barrier::Image(image, whole, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			                  VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT,
			                  VK_ACCESS_2_TRANSFER_WRITE_BIT);
		r5_record_barriers(cmd, &to_dst, 1);

		const VkClearColorValue zero{};
		vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &whole);

		rest_from = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		rest_src_stage = VK_PIPELINE_STAGE_2_CLEAR_BIT;
		rest_src_access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	}
	const VkImageMemoryBarrier2 to_rest =
		vk_barrier::Image(image, whole, rest_from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, rest_src_stage,
		                  rest_src_access, HWVK.UploadConsumerStages(),
		                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
	r5_record_barriers(cmd, &to_rest, 1);

	//	Owns cmd from here on, success or failure: a failed end/submit frees it
	//	inside SubmitUploadCmdAsync, and a successful one recycles it once the
	//	upload timeline passes the submit.
	if (span.SubmitAsync(nullptr))
		out_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	else
	{
		r5_note_hard_failure("VK RT: upload submit (initial transition)");
		static volatile LONG s_reported_transition_submit = 0;
		if (0 == ::InterlockedExchange(&s_reported_transition_submit, 1))
			RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
			    "VK RT: initial transition submit failed for image %p fmt %u - initial transition skipped",
			    (void*)image, format);
	}
}

void VK_RenderTargets::Destroy(VkImageView view)
{
	if (VK_NULL_HANDLE == view)
		return;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	if (it == m_records.end())
		return;
	Record& rec = it->second;
	m_by_image.erase(rec.image);
	if (rec.ro_rest && m_ro_rest_view.load(std::memory_order_relaxed) == view)
	{
		m_ro_rest_view.store(VK_NULL_HANDLE, std::memory_order_relaxed);
		m_ro_rest_image.store(VK_NULL_HANDLE, std::memory_order_relaxed);
	}

	//	Retire, never free inline. An immediate vkDestroyImageView/vmaDestroyImage would be guarded only by
	//	m_idle_pending's vkDeviceWaitIdle, which covers a destroy racing submitted queue work and nothing for a
	//	destroy racing the currently recording frame command buffer (not yet submitted, so there is nothing to
	//	wait on). A target released mid-frame may already be bound into the still-open command buffer by an
	//	earlier pass this frame; freeing it corrupts that buffer for every command recorded from here through
	//	vkEndCommandBuffer (VUID-vkEndCommandBuffer-commandBuffer-00059). The rule is in vkRetire.h.
	Retired r;
	r.image = rec.image;
	r.sampled_view = rec.sampled_view;
	r.view = rec.view;
	r.alloc = rec.alloc;
	r.alloc_bytes = rec.alloc_bytes;
	r.stamp = VK_RetireStamp::FrameAndUpload();
	m_retired.push_back(r);

	m_records.erase(it);
}

void VK_RenderTargets::FreeRetired(Retired& r)
{
	if (r.sampled_view != r.view)
		vkDestroyImageView(HWVK.device, r.sampled_view, nullptr);
	vkDestroyImageView(HWVK.device, r.view, nullptr);
	vmaDestroyImage(HWVK.vma_allocator, r.image, r.alloc);
}

void VK_RenderTargets::CollectGarbage(BOOL force)
{
	//	A force collect frees unconditionally (and may vkDeviceWaitIdle first),
	//	and an open upload batch can still name a retired target (its initial
	//	transition): submit it and wait it out.
	if (force)
	{
		//	Takes the retired set and the idle decision under m_guard, then waits with no lock held:
		//	HWVK.WaitIdle waits out the present worker and the upload timeline and takes queue_guard, so it
		//	MUST NOT run under m_guard (see its declaration). Only the entries taken here are freed. One
		//	retired after this point stays queued for a later collect, so a free can never overtake the idle
		//	that covers it.
		//
		//	Every force caller either already waited the device idle (the level-unload path, right before its own
		//	call) or is DestroyAll() below, which makes the identical m_idle_pending check; this is the
		//	belt-and-braces case where a target was retired without either. Latched: the first call since the last
		//	Create() blocks, not every one. The latch is spent when the idle is decided, so a Create() that
		//	lands while the idle runs re-arms it for the next teardown.
		xr_vector<Retired> batch;
		bool idle = false;
		{
			xrCriticalSectionGuard guard(m_guard);
			batch.swap(m_retired);
			idle = !batch.empty() && m_idle_pending;
			if (idle)
				m_idle_pending = false;
		}
		if (idle)
			HWVK.WaitIdle("RT force collect");
		else
			HWVK.DrainUploads();
		for (Retired& r : batch)
			FreeRetired(r);
		return;
	}

	xrCriticalSectionGuard guard(m_guard);
	if (m_retired.empty())
		return;

	//	Regular per-frame path: no device-wide wait, ever - the timeline
	//	semaphore already says exactly which retired entries are safe.
	vk_reap_retired(m_retired, VK_RetireGate(false), [](Retired& r) { FreeRetired(r); });
}

void VK_RenderTargets::Stats(u32& live, u64& live_bytes, u32& retired, u64& retired_bytes) const
{
	xrCriticalSectionGuard guard(m_guard);
	live = u32(m_records.size());
	live_bytes = 0;
	for (const auto& kv : m_records)
		live_bytes += kv.second.alloc_bytes;
	retired = u32(m_retired.size());
	retired_bytes = 0;
	for (const Retired& r : m_retired)
		retired_bytes += r.alloc_bytes;
}

// Retirement snapshot for the reset-memory record: retire_min/retire_max are the smallest/largest
// Retired::stamp.frame observed, not a byte size; see the declaration (vkRenderTarget.h) for the
// zero-vs-no-retiree contract. One m_guard scope covers both walks, the same population Stats() sums.
VK_RenderTargets::MemorySnapshot VK_RenderTargets::SnapshotMemory() const
{
	MemorySnapshot snap;
	xrCriticalSectionGuard guard(m_guard);
	snap.live_count = u32(m_records.size());
	for (const auto& kv : m_records)
		snap.live_bytes += kv.second.alloc_bytes;

	snap.retired_count = u32(m_retired.size());
	bool any_retired = false;
	for (const Retired& r : m_retired)
	{
		snap.retired_bytes += r.alloc_bytes;
		if (!any_retired || r.stamp.frame < snap.retire_min)
			snap.retire_min = r.stamp.frame;
		if (!any_retired || r.stamp.frame > snap.retire_max)
			snap.retire_max = r.stamp.frame;
		any_retired = true;
	}
	return snap;
}

//	Not a registry view: the only other views bound as attachments are the
//	swapchain's, and they all carry the swapchain format. UNDEFINED for
//	anything else.
static VkFormat r5_swapchain_format_of(VkImageView view)
{
	for (VkImageView v : HWVK.swapchain_views)
		if (v == view)
			return HWVK.swapchain_format;
	return VK_FORMAT_UNDEFINED;
}

VkFormat VK_RenderTargets::FormatOf(VkImageView view) const
{
	if (VK_NULL_HANDLE == view)
		return VK_FORMAT_UNDEFINED;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it != m_records.end())
			return it->second.format;
	}
	return r5_swapchain_format_of(view);
}

VkExtent2D VK_RenderTargets::ExtentOf(VkImageView view) const
{
	if (view != VK_NULL_HANDLE)
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it != m_records.end())
			return {it->second.width, it->second.height};
	}
	//	Not ours, or nothing bound: the swapchain is the only other thing that
	//	ends up as an attachment, and it is the right answer for the base RT.
	return HWVK.swapchain_extent;
}

u32 VK_RenderTargets::LayersOf(VkImageView view) const
{
	if (VK_NULL_HANDLE == view)
		return 1;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	//	1 for an unknown view too: a swapchain image is single-layer, and that
	//	is the only other thing bound as an attachment.
	return (it != m_records.end()) ? it->second.layers : 1;
}

VkImageView VK_RenderTargets::SampledViewOf(VkImage image) const
{
	if (VK_NULL_HANDLE == image)
		return VK_NULL_HANDLE;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_by_image.find(image);
	if (it == m_by_image.end())
		return VK_NULL_HANDLE;

	//	The sampled view, which differs from the attachment view for a depth target (see Record::sampled_view).
	auto rec = m_records.find(it->second);
	return (rec != m_records.end()) ? rec->second.sampled_view : it->second;
}

VkImageView VK_RenderTargets::StorageViewOf(VkImage image) const
{
	if (VK_NULL_HANDLE == image)
		return VK_NULL_HANDLE;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_by_image.find(image);
	if (it == m_by_image.end())
		return VK_NULL_HANDLE;
	//	The map's value is the target's own attachment view: mip 0 only, identity
	//	swizzle, the view CRT::pRT hands out.
	auto rec = m_records.find(it->second);
	return (rec != m_records.end() && !rec->second.depth) ? it->second : VK_NULL_HANDLE;
}

VkImageViewType VK_RenderTargets::SampledViewTypeOf(VkImage image) const
{
	if (VK_NULL_HANDLE == image)
		return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_by_image.find(image);
	if (it == m_by_image.end())
		return VK_IMAGE_VIEW_TYPE_MAX_ENUM; // not a target of ours
	auto rec = m_records.find(it->second);
	return (rec != m_records.end()) ? rec->second.sampled_view_type : VK_IMAGE_VIEW_TYPE_2D;
}

VkImage VK_RenderTargets::ImageOf(VkImageView view) const
{
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	return (it != m_records.end()) ? it->second.image : VK_NULL_HANDLE;
}

BOOL VK_RenderTargets::DescOf(VkImage image, u32& width, u32& height, u32& mips) const
{
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_by_image.find(image);
	if (it == m_by_image.end())
		return FALSE;
	auto rec = m_records.find(it->second);
	if (rec == m_records.end())
		return FALSE;
	width = rec->second.width;
	height = rec->second.height;
	mips = rec->second.mips;
	return TRUE;
}

//	Defined with the other layout-move helpers below (its default `mips` is declared there).
static bool r5_transition_barrier(VkImageMemoryBarrier2& b, VkImage image, VkFormat format, VkImageLayout want,
                                  VkImageLayout& layout, VkPipelineStageFlags2 read_stages, u32 mips);

BOOL VK_RenderTargets::EnableDepthReadRest(VkImageView view)
{
	VkImage image = VK_NULL_HANDLE;
	VkFormat format = VK_FORMAT_UNDEFINED;
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkPipelineStageFlags2 read_stages = 0;
	u32 mips = 1;
	const char* refused = nullptr;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it == m_records.end())
			refused = "not a render target";
		else if (!it->second.depth || it->second.shadow_map)
			refused = "not a scene depth target";
		else if (!vk_format_has_stencil(it->second.format))
			refused = "no stencil plane";
		else if (it->second.layers != 1)
			refused = "layered";
		if (!refused)
		{
			image = it->second.image;
			format = it->second.format;
			layout = it->second.layout;
			read_stages = it->second.read_stages;
			mips = it->second.mips;
		}
	}

	//	The target is published as resting read-only, and graphics descriptors then name that layout for it, so
	//	the image has to be there before anything can sample it: a target that has not been used yet still sits
	//	in the layout it was created in. One-shot in the shared upload batch, like InitialTransition (no lock
	//	held at the batch acquire, never host-waited: every consumer is a later submit on the same queue).
	//	Sound only because the caller opts in at target creation, before any frame records a use of the image;
	//	an image mid-use would have to move through a recorded barrier instead.
	if (!refused)
	{
		VK_UploadBatchScope span;
		VkImageLayout moved = layout;
		if (span.valid())
		{
			VkImageMemoryBarrier2 b;
			if (r5_transition_barrier(b, image, format, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL,
			                          moved, read_stages, mips))
				r5_record_barriers(span.cmd(), &b, 1);
			if (!span.SubmitAsync(nullptr))
				refused = "the layout move could not be submitted";
		}
		else
			refused = "no upload command buffer for the layout move";
	}

	xrCriticalSectionGuard guard(m_guard);
	if (!refused)
	{
		auto it = m_records.find(view);
		if (it == m_records.end())
			refused = "destroyed while opting in";
		else
		{
			it->second.layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
			it->second.ro_rest = TRUE;
			m_ro_rest_view.store(view, std::memory_order_relaxed);
			m_ro_rest_image.store(image, std::memory_order_relaxed);
			return TRUE;
		}
	}
	RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
	    "VK depth_ro: target %p refused read-only rest (%s)", (void*)view, refused);
	return FALSE;
}

VkImageLayout VK_RenderTargets::TrackedLayoutOf(VkImage image) const
{
	xrCriticalSectionGuard guard(m_guard);
	auto by_image = m_by_image.find(image);
	if (by_image == m_by_image.end())
		return VK_IMAGE_LAYOUT_UNDEFINED;
	auto it = m_records.find(by_image->second);
	return (it != m_records.end()) ? it->second.layout : VK_IMAGE_LAYOUT_UNDEFINED;
}

//	Scene depth layout barriers recorded since DepthLayoutBarriers last reset it (render thread only).
static u32 s_depth_layout_barriers = 0;

u32 VK_RenderTargets::DepthLayoutBarriers(BOOL reset)
{
	const u32 n = s_depth_layout_barriers;
	if (reset)
		s_depth_layout_barriers = 0;
	return n;
}

//	Source scope for leaving a tracked layout: the stage/access pairs the last writer (or, for the read
//	layouts, the last readers) of an image resting in that layout used. The layouts a record can rest in:
//	SHADER_READ_ONLY (the resting layout; the record's own `read_stages`, an execution dependency only:
//	reads never need their access made available, so a following attachment/compute/transfer write only
//	waits for the readers), COLOR_ATTACHMENT_OPTIMAL / DEPTH_STENCIL_ATTACHMENT_OPTIMAL (a scope wrote it
//	and End() does not transition), DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL (the opted-in depth target's
//	rest layout: the only writes are stencil, and sampling readers need only the execution ordering their
//	stages supply), GENERAL (a compute write, see TransitionForCompute) and the transfer layouts. UNDEFINED
//	has no prior access. Returns false for a layout this table does not understand; a
//	caller that cannot refuse uses r5_src_scope below.
static bool r5_prior_scope(VkImageLayout layout, VkPipelineStageFlags2 read_stages, VkPipelineStageFlags2& stage,
                           VkAccessFlags2& access)
{
	switch (layout)
	{
	case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
		stage = read_stages;
		access = VK_ACCESS_2_NONE;
		return true;
	case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
		stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		return true;
	case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
		stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		return true;
	case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
		stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
		        read_stages;
		access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		return true;
	case VK_IMAGE_LAYOUT_GENERAL:
		stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		return true;
	case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
		stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		access = VK_ACCESS_2_NONE;
		return true;
	case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
		stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		return true;
	case VK_IMAGE_LAYOUT_UNDEFINED:
		stage = VK_PIPELINE_STAGE_2_NONE;
		access = VK_ACCESS_2_NONE;
		return true;
	default:
		return false;
	}
}

//	r5_prior_scope with a conservative answer for a layout it does not know:
//	everything before, every prior access - never a narrower mask than needed.
static void r5_src_scope(VkImageLayout layout, VkPipelineStageFlags2 read_stages, VkPipelineStageFlags2& stage,
                         VkAccessFlags2& access)
{
	if (!r5_prior_scope(layout, read_stages, stage, access))
	{
		stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	}
}

//	Access a barrier that hands an image BACK to `layout` must make visible to
//	its next user. r5_prior_scope answers the opposite question (what to wait
//	for), and for the read layouts that is no access at all.
static VkAccessFlags2 r5_resume_access(VkImageLayout layout, VkAccessFlags2 prior)
{
	switch (layout)
	{
	case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
		return VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
		return VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	case VK_IMAGE_LAYOUT_GENERAL:
		return VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
	default:
		return prior;
	}
}

static VkImageLayout r5_vk_layout(vk_depth::Layout l)
{
	switch (l)
	{
	case vk_depth::Layout::AttachRW: return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	case vk_depth::Layout::ReadStencilAttach: return VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL;
	default: return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}
}

//	The move of one image to the layout `want` (an attachment layout, DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL
//	for the opted-in depth target, or SHADER_READ_ONLY_OPTIMAL), factored out so a scope switch can collect
//	every image's barrier into one vkCmdPipelineBarrier2. Fills `b`, advances `layout` and returns TRUE, or
//	returns FALSE and leaves `b` untouched when the image is already where it needs to be, so a caller
//	owning N slots of storage needs exactly N.
static bool r5_transition_barrier(VkImageMemoryBarrier2& b, VkImage image, VkFormat format, VkImageLayout want,
                                  VkImageLayout& layout, VkPipelineStageFlags2 read_stages, u32 mips = 1)
{
	if (layout == want)
		return false;

	const bool depth = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL != want;
	const bool to_attachment = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL == want ||
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL == want;
	const bool read_only_depth = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL == want;
	VkPipelineStageFlags2 src_stage, dst_stage;
	VkAccessFlags2 src_access, dst_access;
	if (read_only_depth)
	{
		//	Depth is only tested or sampled, stencil may still be written (the lighting passes' markers), so
		//	the destination covers the fragment tests, every sampling stage, and the stencil write.
		r5_src_scope(layout, read_stages, src_stage, src_access);
		dst_stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
			read_stages;
		dst_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	}
	else if (to_attachment)
	{
		//	From UNDEFINED (first use) there is no prior access to wait on: NONE/0 is the precise source scope.
		//	From a real prior layout the source scope is that layout's own (r5_src_scope): for SHADER_READ_ONLY the
		//	record's read stages, since a reader outside them would be a write-after-read hazard against the
		//	attachment write; that is why every non-fragment sampler registers itself (AddReadStages).
		r5_src_scope(layout, read_stages, src_stage, src_access);
		dst_stage = depth
			? (VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
			: VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		dst_access = depth
			? VkAccessFlags2(VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
			: VkAccessFlags2(VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	}
	else
	{
		//	Source from the tracked layout (attachment write for the common case, compute write for GENERAL).
		//	Destination: the stages that sample this target. A transfer or compute shader that later reads it gets
		//	its own barrier at that point (CopyColor, the compute transition), so neither is named here.
		r5_src_scope(layout, read_stages, src_stage, src_access);
		dst_stage = read_stages;
		dst_access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	}
	//	The tracked layout, always. A first-use image still tracks UNDEFINED and
	//	so transitions from it. A steady-state target must not: UNDEFINED tells
	//	the driver its compression metadata (HTILE/CMASK) is dead, and it
	//	re-initialises that metadata with a full-target compute dispatch on every
	//	such transition. A pass that overwrites every pixel gets the same saving
	//	from its attachment load op (CLEAR or DONT_CARE), which fast-clears or
	//	drops the contents without wiping the metadata.
	b = vk_barrier::Image(image, vk_barrier::Range(vk_format_aspect(format), 0, mips), layout, want, src_stage,
	                      src_access, dst_stage, dst_access);

	layout = want;
	return true;
}

u32 VK_RenderTargets::AppendTransition(Record& rec, BOOL to_attachment, VkImageMemoryBarrier2* out, Retained* kept,
                                       VK_DepthUse use, BOOL compute)
{
	const VkImageLayout attach = rec.depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
	                                       : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	//	The layout this move lands in. Only the opted-in depth target has more than the attachment and
	//	shader-read layouts.
	const VkImageLayout want = (rec.depth && rec.ro_rest)
		? r5_vk_layout(vk_depth::LayoutFor(true,
		      to_attachment ? vk_depth::Want::Attach
		                    : (compute ? vk_depth::Want::SampleCompute : vk_depth::Want::SampleGraphics),
		      use))
		: (to_attachment ? attach : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

	//	A record already resting in its attachment layout transitions nowhere below, so nothing orders the
	//	store of the scope that ended before the load or depth test of the one about to open; the caller adds
	//	that dependency. Exception: a depth run's target that nothing has opened on since the barrier that
	//	attached it (Record::attach_unwritten) has no earlier store to order. For the opted-in depth target,
	//	"already in its attachment layout" means the layout this open needs, read-only or writable.
	if (to_attachment && kept)
	{
		if (rec.layout == want && !rec.attach_unwritten)
			(rec.depth ? kept->depth : kept->colour) = true;
	}
	rec.attach_unwritten = FALSE;

	u32 n = 0;
	//	Entering attachment layout means mip 0 is about to be written, which
	//	stales any chain below it. Set even if the transition below no-ops
	//	(already attachment-optimal): the scope that bound it is still writing.
	if (to_attachment && rec.mips > 1)
		rec.mips_dirty = TRUE;
	if (r5_transition_barrier(out[n], rec.image, rec.format, want, rec.layout, rec.read_stages, rec.mips))
	{
		++n;
		if (rec.depth && !rec.shadow_map)
			++s_depth_layout_barriers;
	}
	return n;
}

void VK_RenderTargets::RecordDependency(VkCommandBuffer cmd, const VkImageMemoryBarrier2* images, u32 count,
                                        const Retained& kept)
{
	if (0 == count && !kept.colour && !kept.depth)
		return;

	//	Dynamic rendering has no implicit dependency between one instance and
	//	the next: an attachment kept across the End/Begin pair needs the first
	//	instance's attachment writes made available to the second's load op and
	//	blend or depth test, in the same stage and access classes the attachment
	//	itself is used in. One global barrier covers every image of the kind.
	VkMemoryBarrier2 mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
	if (kept.colour)
	{
		mem.srcStageMask |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		mem.srcAccessMask |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		mem.dstStageMask |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		mem.dstAccessMask |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	}
	if (kept.depth)
	{
		constexpr VkPipelineStageFlags2 tests =
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		mem.srcStageMask |= tests;
		mem.srcAccessMask |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		mem.dstStageMask |= tests;
		mem.dstAccessMask |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	}

	VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
	if (kept.colour || kept.depth)
	{
		di.memoryBarrierCount = 1;
		di.pMemoryBarriers = &mem;
	}
	di.imageMemoryBarrierCount = count;
	di.pImageMemoryBarriers = images;
	vk_barrier::Record(cmd, di);
	vkGpuProfiler::NoteUndefinedTransitions(images, count);
}

void VK_RenderTargets::Transition(VkCommandBuffer cmd, VkImageView view, BOOL to_attachment)
{
	if (VK_NULL_HANDLE == view)
		return;

	VkImageMemoryBarrier2 barriers[1];
	u32 n = 0;
	Retained kept;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it == m_records.end())
		{
			//	A swapchain view: its layout is the frame loop's, but a scope
			//	entered on it mid-frame follows an earlier one on the same image.
			if (!to_attachment)
				return;
			kept.colour = true;
		}
		else
		{
			n = AppendTransition(it->second, to_attachment, barriers, &kept);
		}
	}
	RecordDependency(cmd, barriers, n, kept);
}

void VK_RenderTargets::TransitionToReadBatch(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots])
{
	//	Each view is at most one barrier.
	VkImageMemoryBarrier2 barriers[k_scope_slots];
	u32 n = 0;
	{
		xrCriticalSectionGuard guard(m_guard);
		for (u32 i = 0; i < k_scope_slots; ++i)
		{
			if (VK_NULL_HANDLE == to_read[i])
				continue;
			auto it = m_records.find(to_read[i]);
			if (it != m_records.end())
				n += AppendTransition(it->second, FALSE, barriers + n);
		}
	}
	RecordDependency(cmd, barriers, n, Retained{});
}

void VK_RenderTargets::TransitionBatch(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots],
                                       VkImage compute_write)
{
	//	Each read-bound view is one barrier, the compute-write target one more.
	VkImageMemoryBarrier2 barriers[k_scope_slots + 1];
	u32 n = 0;
	{
		xrCriticalSectionGuard guard(m_guard);
		for (u32 i = 0; i < k_scope_slots; ++i)
		{
			if (VK_NULL_HANDLE == to_read[i])
				continue;
			auto it = m_records.find(to_read[i]);
			if (it != m_records.end())
				n += AppendComputeRead(it->second, barriers + n);
		}
		n += AppendTransitionForComputeLocked(compute_write, TRUE, barriers + n);
	}
	RecordDependency(cmd, barriers, n, Retained{});
}

void VK_RenderTargets::TransitionScope(VkCommandBuffer cmd, const VkImageView to_read[k_scope_slots],
                                       const VkImageView to_attach[k_scope_slots],
                                       ScopeAttachment out_attach[k_scope_slots], const VkImageView* run_attach,
                                       u32 run_count, VK_DepthUse depth_use)
{
	//	Worst case: one barrier per outgoing slot, incoming slot and run target.
	VkImageMemoryBarrier2 barriers[2 * k_scope_slots + k_run_max];
	u32 n = 0;
	Retained kept;
	//	Incoming views this registry does not own: the only other thing a scope
	//	binds is a swapchain view, resolved below outside the lock, exactly as
	//	FormatOf does.
	bool foreign[k_scope_slots] = {};
	{
		xrCriticalSectionGuard guard(m_guard);
		for (u32 i = 0; i < k_scope_slots; ++i)
		{
			if (VK_NULL_HANDLE == to_read[i])
				continue;
			auto it = m_records.find(to_read[i]);
			if (it != m_records.end())
				n += AppendTransition(it->second, FALSE, barriers + n);
		}
		//	Before the incoming slots, so the first of them to open on a run
		//	target finds it freshly attached. The caller clears each of these
		//	in full, so the open needs no earlier contents.
		for (u32 i = 0; i < run_count; ++i)
		{
			auto it = m_records.find(run_attach[i]);
			if (it == m_records.end())
				continue;
			const u32 added = AppendTransition(it->second, TRUE, barriers + n);
			n += added;
			it->second.attach_unwritten = 0 != added;
		}
		for (u32 i = 0; i < k_scope_slots; ++i)
		{
			out_attach[i] = ScopeAttachment{};
			if (VK_NULL_HANDLE == to_attach[i])
				continue;
			auto it = m_records.find(to_attach[i]);
			if (it == m_records.end())
			{
				foreign[i] = true;
				//	A swapchain view may already have been drawn this frame.
				kept.colour = true;
				continue;
			}
			Record& rec = it->second;
			n += AppendTransition(rec, TRUE, barriers + n, &kept, 4 == i ? depth_use : VK_DepthUse::Write);
			out_attach[i].format = rec.format;
			out_attach[i].shadow_map = rec.shadow_map;
			out_attach[i].layout = rec.layout;
			out_attach[i].depth_read = rec.depth && VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL == rec.layout;
			out_attach[i].image = rec.image;
		}
	}
	for (u32 i = 0; i < k_scope_slots; ++i)
		if (foreign[i])
			out_attach[i].format = r5_swapchain_format_of(to_attach[i]);

	RecordDependency(cmd, barriers, n, kept);
}

BOOL VK_RenderTargets::CopyColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view)
{
	return TransferColor(cmd, src_view, dst_view, FALSE, VK_FILTER_NEAREST);
}

BOOL VK_RenderTargets::BlitColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view, VkFilter filter)
{
	return TransferColor(cmd, src_view, dst_view, TRUE, filter);
}

BOOL VK_RenderTargets::TransferColor(VkCommandBuffer cmd, VkImageView src_view, VkImageView dst_view,
                                     BOOL scaled, VkFilter filter)
{
	if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == src_view || VK_NULL_HANDLE == dst_view ||
	    src_view == dst_view)
		return FALSE;

	VkImageMemoryBarrier2 pre[2];
	VkImageMemoryBarrier2 post[2];
	VkImage src_image = VK_NULL_HANDLE;
	VkImage dst_image = VK_NULL_HANDLE;
	VkExtent3D src_extent{};
	VkExtent3D dst_extent{};
	{
		xrCriticalSectionGuard guard(m_guard);
		auto s_it = m_records.find(src_view);
		auto d_it = m_records.find(dst_view);
		if (s_it == m_records.end() || d_it == m_records.end())
			return FALSE;
		Record& s = s_it->second;
		Record& d = d_it->second;
		//	Single-layer colour only (`layers` excludes Create3D volumes, whose image carries no transfer
		//	usage).
		if (s.depth || d.depth || s.layers != 1 || d.layers != 1 || s.image == d.image || s.format != d.format ||
		    (!scaled && (s.width != d.width || s.height != d.height)))
			return FALSE;
		//	A source with no defined contents has nothing to copy; hiding that by transitioning out of UNDEFINED is
		//	not this path's job (the draw fallback would sample garbage too).
		if (VK_IMAGE_LAYOUT_UNDEFINED == s.layout)
			return FALSE;

		VkPipelineStageFlags2 s_stage, d_stage;
		VkAccessFlags2 s_access, d_access;
		if (!r5_prior_scope(s.layout, s.read_stages, s_stage, s_access) ||
		    !r5_prior_scope(d.layout, d.read_stages, d_stage, d_access))
			return FALSE;

		//	The barriers move the WHOLE image (every level of a mip chain), so
		//	the tracked layout stays one value per image; the copy itself
		//	touches mip 0 only.
		const VkImageSubresourceRange s_range = vk_barrier::ColorRange(0, s.mips);
		const VkImageSubresourceRange d_range = vk_barrier::ColorRange(0, d.mips);
		pre[0] = vk_barrier::Image(s.image, s_range, s.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                           s_stage, s_access, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		//	The transfer overwrites every texel of the destination (the copy matched the extent above, a blit
		//	covers it whole), so its prior contents are dead and oldLayout can be UNDEFINED. The source stage and
		//	access stay the prior scope's: a destination last written as a colour attachment still needs that write
		//	ordered before the transfer write (WAW).
		pre[1] = vk_barrier::Image(d.image, d_range, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                           d_stage, d_access, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
		//	The source was only read by the transfer, so nothing needs making
		//	available: a read-to-read dependency needs the execution and layout
		//	ordering alone, no source-side access flush.
		post[0] = vk_barrier::Image(s.image, s_range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
		                            s.read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
		post[1] = vk_barrier::Image(d.image, d_range, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		                            VK_ACCESS_2_TRANSFER_WRITE_BIT, d.read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

		src_image = s.image;
		dst_image = d.image;
		src_extent = {s.width, s.height, 1};
		dst_extent = {d.width, d.height, 1};
		//	Both records end the recorded sequence in the shader-read resting layout. The images are only retired
		//	by Destroy(), stamped past this frame's submit, so the handles stay valid for the commands recorded
		//	below once the lock drops.
		s.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		d.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		//	Mip 0 of the destination was overwritten: its chain is stale.
		if (d.mips > 1)
			d.mips_dirty = TRUE;
	}

	r5_record_barriers(cmd, pre, 2);

	if (scaled)
	{
		VkImageBlit region{};
		region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
		region.dstSubresource = region.srcSubresource;
		region.srcOffsets[1] = {int(src_extent.width), int(src_extent.height), 1};
		region.dstOffsets[1] = {int(dst_extent.width), int(dst_extent.height), 1};
		vkCmdBlitImage(cmd, src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
		               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);
	}
	else
	{
		VkImageCopy region{};
		region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
		region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
		region.extent = src_extent;
		vkCmdCopyImage(cmd, src_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_image,
		               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	}

	r5_record_barriers(cmd, post, 2);
	return TRUE;
}

VK_RenderTargets::BufferCopy VK_RenderTargets::CopyColorToBuffer(VkCommandBuffer cmd, VkImageView view, VkBuffer dst,
                                                                  u32 x, u32 y, u32 w, u32 h)
{
	if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == view || VK_NULL_HANDLE == dst)
		return BufferCopy::Unavailable;

	VkImageMemoryBarrier2 pre;
	VkImageMemoryBarrier2 post;
	VkImage image = VK_NULL_HANDLE;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it == m_records.end())
			return BufferCopy::Unavailable;
		const Record& s = it->second;
		if (s.depth || s.layers != 1 || !w || !h || x > s.width || w > s.width - x || y > s.height ||
		    h > s.height - y)
			return BufferCopy::Refused;
		if (VK_IMAGE_LAYOUT_UNDEFINED == s.layout)
			return BufferCopy::Unavailable;

		VkPipelineStageFlags2 stage;
		VkAccessFlags2 access;
		r5_src_scope(s.layout, s.read_stages, stage, access);

		//	The barriers span every level of a chain so the tracked layout stays one value; the
		//	copy reads mip 0 only.
		const VkImageSubresourceRange range = vk_barrier::ColorRange(0, s.mips);
		pre = vk_barrier::Image(s.image, range, s.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage, access,
		                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

		//	The copy only read the image: no source access to make available, the next user of the
		//	layout it came from gets the access it will use.
		post = vk_barrier::Image(s.image, range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.layout,
		                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0, stage, r5_resume_access(s.layout, access));
		image = s.image;
	}

	r5_record_barriers(cmd, &pre, 1);

	VkBufferImageCopy region{};
	region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
	region.imageOffset = {s32(x), s32(y), 0};
	region.imageExtent = {w, h, 1};
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst, 1, &region);

	r5_record_barriers(cmd, &post, 1);
	return BufferCopy::Recorded;
}

void VK_RenderTargets::AddReadStages(VkImageView view, VkPipelineStageFlags2 stages)
{
	if (VK_NULL_HANDLE == view || 0 == stages)
		return;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	if (it == m_records.end())
	{
		//	A depth target is sampled through its own depth-only view, which a
		//	caller holding the sampled view may pass instead of the attachment one.
		it = std::find_if(m_records.begin(), m_records.end(),
		                  [view](const auto& kv) { return kv.second.sampled_view == view; });
		if (it == m_records.end())
			return;
	}
	it->second.read_stages |= stages;
}

BOOL VK_RenderTargets::SnapshotGbuffer(VkCommandBuffer cmd, VkImageView pos_src, VkImageView pos_dst,
                                       VkImageView depth_src, VkImageView depth_dst, BOOL* out_pos_copied)
{
	if (out_pos_copied)
		*out_pos_copied = FALSE;
	if (VK_NULL_HANDLE == cmd)
		return FALSE;

	struct Copy
	{
		VkImage src = VK_NULL_HANDLE;
		VkImage dst = VK_NULL_HANDLE;
		VkImageAspectFlags aspect = 0;
		VkExtent3D extent{};
	};
	VkImageMemoryBarrier2 pre[4];
	VkImageMemoryBarrier2 post[4];
	Copy copies[2];
	u32 pre_n = 0, post_n = 0, copy_n = 0;
	bool pos_copied = false;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto take = [&](VkImageView src_view, VkImageView dst_view, bool depth) -> bool
		{
			if (VK_NULL_HANDLE == src_view || VK_NULL_HANDLE == dst_view || src_view == dst_view)
				return false;
			auto s_it = m_records.find(src_view);
			auto d_it = m_records.find(dst_view);
			if (s_it == m_records.end() || d_it == m_records.end())
				return false;
			Record& s = s_it->second;
			Record& d = d_it->second;
			if (!!s.depth != depth || !!d.depth != depth || s.layers != 1 || d.layers != 1 || s.image == d.image ||
			    s.format != d.format || s.width != d.width || s.height != d.height)
				return false;
			//	No defined contents to copy.
			if (VK_IMAGE_LAYOUT_UNDEFINED == s.layout)
				return false;

			VkPipelineStageFlags2 s_stage, d_stage;
			VkAccessFlags2 s_access, d_access;
			r5_src_scope(s.layout, s.read_stages, s_stage, s_access);
			r5_src_scope(d.layout, d.read_stages, d_stage, d_access);

			const VkImageAspectFlags aspect = vk_format_aspect(s.format);
			const VkImageSubresourceRange s_range = vk_barrier::Range(aspect, 0, s.mips);
			const VkImageSubresourceRange d_range = vk_barrier::Range(aspect, 0, d.mips);
			constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
			pre[pre_n++] = vk_barrier::Image(s.image, s_range, s.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			                                 s_stage, s_access, transfer, VK_ACCESS_2_TRANSFER_READ_BIT);
			//	The copy overwrites every texel of the destination, so its old contents are dead; the prior scope still
			//	orders an earlier read or write before it. Leaving from UNDEFINED costs RDNA2 a metadata init, yet
			//	leaving from the tracked layout measured slower: a copy into a target that keeps its compressed
			//	contents costs more than the init it saves.
			pre[pre_n++] = vk_barrier::Image(d.image, d_range, VK_IMAGE_LAYOUT_UNDEFINED,
			                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, d_stage, d_access, transfer,
			                                 VK_ACCESS_2_TRANSFER_WRITE_BIT);

			//	The source goes straight back to the layout its next scope opens in: the copy only
			//	read it, so nothing needs making available, and a trip through the sampled layout
			//	would only be undone by that scope's own transition.
			if (depth)
			{
				constexpr VkPipelineStageFlags2 tests =
					VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
				post[post_n++] = vk_barrier::Image(s.image, s_range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, transfer,
				                                   VK_ACCESS_2_NONE, tests,
				                                   VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
				                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
				s.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
			}
			else
			{
				post[post_n++] = vk_barrier::Image(s.image, s_range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				                                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, transfer,
				                                   VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
				                                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
				                                       VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
				s.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
			}
			post[post_n++] = vk_barrier::Image(d.image, d_range, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, transfer,
			                                   VK_ACCESS_2_TRANSFER_WRITE_BIT, d.read_stages,
			                                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
			d.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			//	Mip 0 of the destination was overwritten: its chain is stale.
			if (d.mips > 1)
				d.mips_dirty = TRUE;

			copies[copy_n++] = {s.image, d.image, aspect, {s.width, s.height, 1}};
			return true;
		};
		pos_copied = take(pos_src, pos_dst, false);
		take(depth_src, depth_dst, true);
	}
	if (0 == copy_n)
		return FALSE;

	r5_record_barriers(cmd, pre, pre_n);

	for (u32 i = 0; i < copy_n; ++i)
	{
		VkImageCopy region{};
		region.srcSubresource = {copies[i].aspect, 0, 0, 1};
		region.dstSubresource = {copies[i].aspect, 0, 0, 1};
		region.extent = copies[i].extent;
		vkCmdCopyImage(cmd, copies[i].src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copies[i].dst,
		               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	}

	r5_record_barriers(cmd, post, post_n);

	if (out_pos_copied)
		*out_pos_copied = pos_copied ? TRUE : FALSE;
	return TRUE;
}

u32 VK_RenderTargets::MipsOf(VkImageView view) const
{
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	return (it != m_records.end()) ? it->second.mips : 1;
}

VK_MipChainJob VK_RenderTargets::TakeDirtyMipChain(VkImageView view)
{
	VK_MipChainJob job;
	xrCriticalSectionGuard guard(m_guard);
	auto it = m_records.find(view);
	if (it == m_records.end())
		return job;

	Record& rec = it->second;
	const bool regenerable = rec.mips > 1 && rec.mips_dirty && rec.can_blit &&
		VK_IMAGE_LAYOUT_UNDEFINED != rec.layout;
	if (!regenerable)
		return job;

	job.image = rec.image;
	job.extent = {rec.width, rec.height};
	job.levels = rec.mips;
	job.filter = rec.blit_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
	job.prior_layout = rec.layout;
	job.read_stages = rec.read_stages;

	rec.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	rec.mips_dirty = FALSE;
	return job;
}

static VkImageBlit r5_mip_blit(VkExtent2D base, u32 src_level)
{
	const u32 dst_level = src_level + 1;
	VkImageBlit blit{};
	blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_level, 0, 1};
	blit.srcOffsets[1] = {s32(r5_mip_extent(base.width, src_level)), s32(r5_mip_extent(base.height, src_level)), 1};
	blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_level, 0, 1};
	blit.dstOffsets[1] = {s32(r5_mip_extent(base.width, dst_level)), s32(r5_mip_extent(base.height, dst_level)), 1};
	return blit;
}

//	Level i is written as a blit destination, then becomes the source for
//	level i + 1; the last level is the only one still a destination at the end.
static void r5_record_mip_chain(VkCommandBuffer cmd, const VK_MipChainJob& job)
{
	constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	const VkPipelineStageFlags2 read_stages = job.read_stages;
	const u32 last = job.levels - 1;

	VkPipelineStageFlags2 prior_stage;
	VkAccessFlags2 prior_access;
	r5_src_scope(job.prior_layout, read_stages, prior_stage, prior_access);

	//	Levels 1.. are dead contents about to be overwritten, so they leave UNDEFINED.
	const VkImageMemoryBarrier2 begin[2] = {
		vk_barrier::Image(job.image, vk_barrier::ColorRange(0, 1), job.prior_layout,
		                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prior_stage, prior_access, transfer,
		                  VK_ACCESS_2_TRANSFER_READ_BIT),
		vk_barrier::Image(job.image, vk_barrier::ColorRange(1, last), VK_IMAGE_LAYOUT_UNDEFINED,
		                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, prior_stage, prior_access, transfer,
		                  VK_ACCESS_2_TRANSFER_WRITE_BIT)};
	r5_record_barriers(cmd, begin, 2);

	for (u32 src = 0; src < last; ++src)
	{
		const VkImageBlit blit = r5_mip_blit(job.extent, src);
		vkCmdBlitImage(cmd, job.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, job.image,
		               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, job.filter);
		const bool is_last_blit = (src + 1 == last);
		if (is_last_blit)
			continue;
		const VkImageMemoryBarrier2 next_source = vk_barrier::Image(job.image, vk_barrier::ColorRange(src + 1, 1),
			VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, transfer, VK_ACCESS_2_TRANSFER_READ_BIT);
		r5_record_barriers(cmd, &next_source, 1);
	}

	const VkImageMemoryBarrier2 finish[2] = {
		vk_barrier::Image(job.image, vk_barrier::ColorRange(0, last), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                  transfer, 0, read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
		vk_barrier::Image(job.image, vk_barrier::ColorRange(last, 1), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                  transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT, read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT)};
	r5_record_barriers(cmd, finish, 2);
}

BOOL VK_RenderTargets::GenerateMips(VkCommandBuffer cmd, VkImageView view)
{
	if (VK_NULL_HANDLE == cmd)
		return FALSE;
	const VK_MipChainJob job = TakeDirtyMipChain(view);
	if (VK_NULL_HANDLE == job.image)
		return FALSE;
	r5_record_mip_chain(cmd, job);
	return TRUE;
}

BOOL VK_RenderTargets::ClearColor(VkCommandBuffer cmd, VkImageView view, const float rgba[4])
{
	if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == view)
		return FALSE;

	VkImage image = VK_NULL_HANDLE;
	u32 levels = 1;
	VkImageLayout prior = VK_IMAGE_LAYOUT_UNDEFINED;
	VkPipelineStageFlags2 read_stages = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	{
		xrCriticalSectionGuard guard(m_guard);
		auto it = m_records.find(view);
		if (it == m_records.end())
			return FALSE;
		Record& rec = it->second;
		//	Single-layer colour only, the same set CopyColor takes.
		if (rec.depth || rec.layers != 1)
			return FALSE;
		image = rec.image;
		levels = rec.mips;
		prior = rec.layout;
		read_stages = rec.read_stages;
		//	Every level takes the one value, so a chain is consistent afterwards.
		rec.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		rec.mips_dirty = FALSE;
	}

	constexpr VkPipelineStageFlags2 transfer = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	VkPipelineStageFlags2 prior_stage;
	VkAccessFlags2 prior_access;
	r5_src_scope(prior, read_stages, prior_stage, prior_access);

	//	The old contents are dead, so the image leaves UNDEFINED; the prior scope's
	//	stage and access still order an earlier attachment or sampled use before the write.
	const VkImageMemoryBarrier2 to_dst = vk_barrier::Image(image, vk_barrier::ColorRange(0, levels),
	                                                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                                                       prior_stage, prior_access, transfer,
	                                                       VK_ACCESS_2_TRANSFER_WRITE_BIT);
	r5_record_barriers(cmd, &to_dst, 1);

	VkClearColorValue value{};
	memcpy(value.float32, rgba, sizeof(value.float32));
	const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
	vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &range);

	const VkImageMemoryBarrier2 to_read = vk_barrier::Image(image, vk_barrier::ColorRange(0, levels),
	                                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                                                        transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT,
	                                                        read_stages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	r5_record_barriers(cmd, &to_read, 1);
	return TRUE;
}

void VK_RenderTargets::TransitionForCompute(VkCommandBuffer cmd, VkImage image, BOOL writing)
{
	VkImageMemoryBarrier2 b;
	if (AppendTransitionForCompute(image, writing, &b))
		r5_record_barriers(cmd, &b, 1);
}

u32 VK_RenderTargets::AppendTransitionForCompute(VkImage image, BOOL writing, VkImageMemoryBarrier2* out)
{
	xrCriticalSectionGuard guard(m_guard);
	return AppendTransitionForComputeLocked(image, writing, out);
}

u32 VK_RenderTargets::AppendComputeRead(Record& rec, VkImageMemoryBarrier2* out)
{
	//	Transitions are tight to the stages a record declared, so a compute shader that samples a target nobody
	//	declared compute for would race the write the earlier barrier only made visible to fragment. Widening
	//	the record covers every barrier from here on; a target already resting in the sampled layout gets the
	//	one same-layout barrier below, because no layout change will come to carry the dependency.
	const bool widen = 0 == (rec.read_stages & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
	rec.read_stages |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

	const u32 n = AppendTransition(rec, FALSE, out, nullptr, VK_DepthUse::Write, TRUE);
	if (n || !widen || VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL != rec.layout)
		return n;

	constexpr VkPipelineStageFlags2 writers = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
	const VkAccessFlags2 writes =
		(rec.depth ? VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT) |
		VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
	out[0] = vk_barrier::Image(rec.image, vk_barrier::Range(vk_format_aspect(rec.format), 0, rec.mips),
	                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                           writers, writes, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
	                           VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	return 1;
}

u32 VK_RenderTargets::AppendTransitionForComputeLocked(VkImage image, BOOL writing, VkImageMemoryBarrier2* out)
{
	if (VK_NULL_HANDLE == image)
		return 0;

	auto by_image = m_by_image.find(image);
	if (by_image == m_by_image.end())
		return 0; // not one of ours - a plain loaded texture never gets a UAV binding

	auto it = m_records.find(by_image->second);
	if (it == m_records.end())
		return 0;

	Record& rec = it->second;
	if (!writing)
		return AppendComputeRead(rec, out);
	const VkImageLayout want = VK_IMAGE_LAYOUT_GENERAL;
	if (rec.layout == want)
		return 0;

	//	Source scope comes from the layout the image is actually in, not an assumed sampled-read: a target a
	//	scope just rendered to rests in COLOR_ATTACHMENT_OPTIMAL, a depth one in
	//	DEPTH_STENCIL_ATTACHMENT_OPTIMAL, a sampled one in SHADER_READ_ONLY (FRAGMENT|VERTEX|COMPUTE readers: a
	//	compute dispatch that sampled the target in the fluid/SSFX chains must finish before it is recycled for
	//	a compute write). UNDEFINED has no prior access.
	VkPipelineStageFlags2 src_stage;
	VkAccessFlags2 src_access;
	r5_src_scope(rec.layout, rec.read_stages, src_stage, src_access);
	out[0] = vk_barrier::Image(rec.image, vk_barrier::Range(vk_format_aspect(rec.format), 0, rec.mips), rec.layout,
	                           want, src_stage, src_access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
	                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

	//	A compute write may land on any level; treat the chain as stale.
	if (rec.mips > 1)
		rec.mips_dirty = TRUE;
	rec.layout = want;
	return 1;
}

void VK_RenderTargets::DestroyAll()
{
	//	Same reason as CollectGarbage(force): the teardown below frees every
	//	target unconditionally, and an open upload batch may still reference
	//	one. The wait runs with m_guard released (HWVK.WaitIdle takes queue_guard and waits on the present
	//	worker); teardown has no concurrent Create()/Destroy(), so the set freed below is the set the wait covered.
	//
	//	Same latch as Destroy() (see m_idle_pending). Covers the DestroyHW() call site directly: if every RT
	//	was already retired through Destroy() this is a no-op, otherwise (a caller skipping straight to
	//	DestroyAll) the wait still lands before the first image goes away.
	bool idle = false;
	{
		xrCriticalSectionGuard guard(m_guard);
		idle = m_idle_pending;
		m_idle_pending = false;
	}
	if (idle)
		HWVK.WaitIdle("RT DestroyAll");
	else
		HWVK.DrainUploads();
	xrCriticalSectionGuard guard(m_guard);
	//	Retired-but-not-yet-collected targets first: one resized late in the last frame may never have run
	//	through a regular CollectGarbage() pass. The device is idle above, so unconditional is correct.
	for (Retired& r : m_retired)
		FreeRetired(r);
	m_retired.clear();
	for (auto& kv : m_records)
	{
		Record& rec = kv.second;
		if (rec.sampled_view != rec.view)
			vkDestroyImageView(HWVK.device, rec.sampled_view, nullptr);
		vkDestroyImageView(HWVK.device, rec.view, nullptr);
		vmaDestroyImage(HWVK.vma_allocator, rec.image, rec.alloc);
	}
	m_records.clear();
	m_by_image.clear();
	m_ro_rest_view.store(VK_NULL_HANDLE, std::memory_order_relaxed);
	m_ro_rest_image.store(VK_NULL_HANDLE, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
BOOL VK_RenderScope::DepthHasStencil() const
{
	return vk_format_has_stencil(m_depth_format) && !m_depth_shadow_map;
}

void VK_RenderScope::End(VkCommandBuffer cmd)
{
	if (!m_open)
		return;

	//	The debug label region BeginPassLabel opened for this scope, closed inside the same rendering scope
	//	that carries it. Driven off m_label_open, never the availability gate: m_label_open is TRUE only if
	//	HWVK.LabelBegin opened one, and an unbalanced region is a validation error, so the close must not be
	//	re-conditioned on anything that could have changed since.
	//	External labels were begun after the pass label (inside), so they end
	//	first and begin again outside the scope below.
	SuspendExternalLabels(cmd);
	if (m_label_open)
	{
		HWVK.LabelEnd(cmd);
		m_label_open = FALSE;
	}

	vkCmdEndRendering(cmd);
	m_open = FALSE;
	++m_generation;
	ResumeExternalLabels(cmd);

	m_pass_name = nullptr;
}

void VK_RenderScope::PushExternalLabel(VkCommandBuffer cmd, LPCSTR name)
{
	if (m_ext_count >= k_external_labels)
	{
		++m_ext_overflow;
		return;
	}
	ExternalLabel& e = m_ext[m_ext_count++];
	e.cmd = VK_NULL_HANDLE;
	e.open = FALSE;
	e.name[0] = 0;
	if (!name || VK_NULL_HANDLE == cmd || !RenderDebug::MarkersEnabled() || !HWVK.ext_debug_utils)
		return;

	u32 n = 0;
	for (; name[n] && n + 1 < sizeof(e.name); ++n)
		e.name[n] = name[n];
	e.name[n] = 0;
	//	Opens in whichever state the command buffer is in right now; the
	//	suspend/resume pairs around every scope boundary keep it that way.
	if (HWVK.LabelBegin(cmd, e.name))
	{
		e.cmd = cmd;
		e.open = TRUE;
	}
}

void VK_RenderScope::PopExternalLabel(VkCommandBuffer cmd)
{
	if (m_ext_overflow)
	{
		--m_ext_overflow;
		return;
	}
	if (0 == m_ext_count)
		return;
	ExternalLabel& e = m_ext[--m_ext_count];
	if (e.open && e.cmd == cmd)
		HWVK.LabelEnd(cmd);
	e.cmd = VK_NULL_HANDLE;
	e.open = FALSE;
}

void VK_RenderScope::EndFrame(VkCommandBuffer cmd)
{
	SuspendExternalLabels(cmd);
	for (u32 i = 0; i < m_ext_count; ++i)
	{
		m_ext[i].cmd = VK_NULL_HANDLE;
		m_ext[i].open = FALSE;
	}
	m_ext_count = 0;
	m_ext_overflow = 0;
}

void VK_RenderScope::SuspendExternalLabels(VkCommandBuffer cmd)
{
	for (u32 i = m_ext_count; i-- > 0;)
	{
		ExternalLabel& e = m_ext[i];
		if (e.open && e.cmd == cmd)
		{
			HWVK.LabelEnd(cmd);
			e.open = FALSE;
		}
	}
}

void VK_RenderScope::ResumeExternalLabels(VkCommandBuffer cmd)
{
	for (u32 i = 0; i < m_ext_count; ++i)
	{
		ExternalLabel& e = m_ext[i];
		if (!e.open && e.cmd == cmd && HWVK.LabelBegin(cmd, e.name))
			e.open = TRUE;
	}
}

void VK_RenderScope::ArmDepthRun(const VkImageView* views, u32 count)
{
	R_ASSERT(0 == m_run_count && count <= VK_RenderTargets::k_run_max);
	for (u32 i = 0; i < count; ++i)
		if (views[i])
			m_run[m_run_count++] = views[i];
	m_run_pending = 0 != m_run_count;
}

void VK_RenderScope::FinishDepthRun(VkCommandBuffer cmd)
{
	if (0 == m_run_count)
		return;
	End(cmd);
	VkImageView to_read[VK_RenderTargets::k_scope_slots] = {};
	for (u32 i = 0; i < m_run_count; ++i)
		to_read[i] = m_run[i];
	RenderTargetsVK.TransitionToReadBatch(cmd, to_read);
	m_run_count = 0;
	m_run_pending = FALSE;
}

void VK_RenderScope::BeginPassLabel(VkCommandBuffer cmd)
{
	//	The scope's name: an explicit SetPassName override, else whoever
	//	armed the clear, else the pass an upgrade is reopening.
	LPCSTR name = PassName();
	if (!name)
		name = m_reopen_name;
	//	Draw-time validation attribution: the layer reports the active label region with every message
	//	recorded inside it, so a complaint about a draw names this pass. Both entry points are required before
	//	opening one (closing is not optional), so a loader that resolved only the begin must not open. Closed
	//	by End(), the one site that closes a scope.
	if (name && HWVK.LabelBegin(cmd, name))
		m_label_open = TRUE;
	//	-gpu_breadcrumbs only: pass names are static literals, which is the
	//	lifetime Breadcrumb requires.
	if (name)
		HWVK.Breadcrumb(cmd, name);
}

void VK_RenderScope::NoteArmed(LPCSTR who)
{
	m_clear_armed_by = who;
	m_armed_frame = Device.dwFrame;
}

void VK_RenderScope::NoteDroppedClear(LPCSTR by, LPCSTR why)
{
	static u32 s_last_report_ms = 0;
	if (RenderDebug::Enabled() && RenderDebug::Throttled(s_last_report_ms, 5000))
		RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
		    "VK RT: clear armed by '%s' dropped without opening (%s; now '%s')",
		    m_clear_armed_by ? m_clear_armed_by : "?", why, by ? by : "?");
}

void VK_RenderScope::ResetArmedClears()
{
	m_clear_next = FALSE;
	m_clear_depth_next = FALSE;
	m_clear_depth_value = 1.f;
	m_use_color_mask = FALSE;
	m_color_clear_mask = 0;
	m_clear_value[0] = m_clear_value[1] = m_clear_value[2] = m_clear_value[3] = 0.f;
}

void VK_RenderScope::SetFrameTarget(VkCommandBuffer cmd, VkImageView view, VkExtent2D extent,
                                    float r, float g, float b, BOOL clear)
{
	End(cmd);

	//	This open carries its clear as the `clear` load op below and consumes no armed latch, so one still armed
	//	would clear whatever unrelated target the next Set() opens (the PDA/SVP/screenshot/output-grade reopens
	//	return to the frame target mid-frame). Dropped the way Set() drops one that has nothing to land on.
	if (HasArmedClear())
	{
		NoteDroppedClear("frame target", "frame target opened over it");
		ResetArmedClears();
		m_clear_armed_by = nullptr;
	}

	//	BeginFrame does not open the frame target (see "Lazy frame-target open" in vkHW.h): the frame's one
	//	clear is deferred to the first open of that view, which is this one if nothing drew into it earlier. It
	//	wins over the caller's own arguments: they describe a mid-frame return, the pending clear the frame
	//	start. A caller that armed DiscardNextOpen has proven its next draw overwrites every pixel, so the
	//	deferred clear would be a full-target store that draw immediately replaces: drop it and open with
	//	DONT_CARE. A caller that asked for a clear itself, or an open with no discard armed, keeps the clear.
	//	The latch is consumed by every real open so it cannot leak to a later, unrelated pass.
	float pr = 0.f, pg = 0.f, pb = 0.f;
	const BOOL discard = FrameLoopVK.TakeDiscardNextOpen();
	if (discard && !clear)
		(void)FrameLoopVK.TakePendingFrameClear(view, pr, pg, pb);
	else if (FrameLoopVK.TakePendingFrameClear(view, pr, pg, pb))
	{
		r = pr;
		g = pg;
		b = pb;
		clear = TRUE;
	}

	//	Incoming transition only, mirroring Set()'s incoming half: the offscreen final-frame target is a
	//	registered VK_RenderTargets record (unlike the swapchain) and rests in the layout its last use left it
	//	in, so it needs the same attachment-layout barrier any other target gets on the way in. A view already
	//	in that layout, and the swapchain view (never registered, so it has no layout to move), get the
	//	attachment-write to attachment-read/write memory barrier instead: this scope may follow an earlier one
	//	on the same image, and nothing else orders the two. It sits after the frame loop's own
	//	UNDEFINED->COLOR_ATTACHMENT_OPTIMAL transition of a freshly acquired image (BeginFrame, recorded before
	//	this call), which only has to precede the frame's first write; the two touch different stage/access
	//	pairs of one execution chain and cannot conflict.
	//
	//	No outgoing colour transition (depth is handled below): every caller either already ran the outgoing
	//	half through Set(nulls) (set_RT_present, via ApplyRTandZB) or reopens the same view it just raw-End()ed
	//	(the PDA/SVP/screenshot/output-grade reopen paths, and BeginFrame's frame-to-frame case, where a
	//	still-suppressed run rebinds the identical offscreen view).
	RenderTargetsVK.Transition(cmd, view, TRUE);

	//	The frame target opens with no depth. A depth view still recorded from the
	//	scope that was just ended (a frame whose last scope kept one attached, e.g.
	//	the full-resolution HUD depth when the post chain was skipped) is handed
	//	back to its readable layout here, outside any scope; Transition no-ops
	//	when it is already there, and a later Set() re-attaches from the tracked
	//	layout either way.
	if (m_zb)
		RenderTargetsVK.Transition(cmd, m_zb, FALSE);

	for (u32 i = 0; i < 4; ++i)
	{
		m_rt[i] = (0 == i) ? view : VK_NULL_HANDLE;
		m_color_formats[i] = (0 == i) ? RenderTargetsVK.FormatOf(view) : VK_FORMAT_UNDEFINED;
	}
	m_zb = VK_NULL_HANDLE;
	m_zb_read = FALSE;
	m_zb_audit_read = FALSE;
	m_zb_asked_read = FALSE;
	//	No pass samples the frame target.
	memset(m_bound, 0, sizeof(m_bound));
	m_depth_format = VK_FORMAT_UNDEFINED;
	m_depth_shadow_map = FALSE;
	m_color_count = 1;
	//	Both are single-layer.
	m_layers = 1;
	m_extent = extent;

	VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
	color.imageView = view;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	//	The frame's one clear, as a load op rather than a command: on a tiler that is the difference between
	//	discarding the previous contents and reading them back. Only the frame loop asks for it; a mid-frame
	//	return to the frame target must LOAD, or it wipes everything drawn before the phase that switched away.
	color.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
		: (discard ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD);
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	color.clearValue.color = {{r, g, b, 1.f}};

	VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
	ri.renderArea = {{0, 0}, extent};
	ri.layerCount = 1;
	ri.colorAttachmentCount = 1;
	ri.pColorAttachments = &color;

	SuspendExternalLabels(cmd);
	vkCmdBeginRendering(cmd, &ri);
	vkGpuProfiler::NoteRenderScope();
	m_open = TRUE;
	++m_generation;
	++m_opens;

	//	Same leak guard as Set(): this open consumes no armed latch (its clear is the `clear` load op above, and
	//	none is armed after the drop at the top), so it must not report whoever armed an earlier scope's;
	//	PassName() falls back to m_clear_armed_by while a scope is open. Before BeginPassLabel, which reads the
	//	name.
	m_clear_armed_by = nullptr;

	BeginPassLabel(cmd);
	ResumeExternalLabels(cmd);
}

void VK_RenderScope::Set(VkCommandBuffer cmd, VkImageView const rt[4], VkImageView zb, u32 width, u32 height,
                         u32 layers, VK_DepthUse zb_use)
{
	//	Resolved before the same-set early-out below, so the comparison is against what would be opened rather
	//	than the raw request: otherwise a caller asking every pass for more layers than its target has would
	//	restart the scope every pass. VUID-VkRenderingInfo-viewMask-10859: with no viewMask, every bound
	//	attachment view must cover at least the scope's layer count; clamping to the smallest bound view keeps
	//	a mismatched request legal (it shows as slices never written, not as an invalid vkCmdBeginRendering).
	//	`layers == 1` (every caller but a layered-volume one) is already the floor and costs no lookups.
	u32 use_layers = 1;
	if (layers > 1)
	{
		use_layers = layers;
		for (u32 i = 0; i < 4; ++i)
			if (rt[i])
				use_layers = _min(use_layers, RenderTargetsVK.LayersOf(rt[i]));
		if (zb)
			use_layers = _min(use_layers, RenderTargetsVK.LayersOf(zb));
	}

	//	An armed clear never outlives the frame that armed it: whatever it was
	//	armed for was abandoned, and clearing a later frame's first target
	//	would be a wrong-target clear.
	if (HasArmedClear() && m_armed_frame != Device.dwFrame)
	{
		NoteDroppedClear(nullptr, "outlived its frame");
		ResetArmedClears();
		m_clear_armed_by = nullptr;
	}

	//	What the depth is opened for. Read-only needs the opted-in target, no armed depth clear (a clear load
	//	op is illegal in a read-only layout) and no upgrade of this view earlier in the frame. In audit mode
	//	nothing resolves to Read, `audit_read` records what would have.
	const bool clearing = zb && m_clear_depth_next;
	const bool denied = zb && zb == m_ro_denied_view && m_ro_denied_frame == Device.dwFrame;
	const VK_DepthUse use = vk_depth::Resolve(RenderTargetsVK.DepthReadRest(zb), zb_use, clearing, denied);
	const BOOL audit_read = (2 == m_ro_mode && zb && VK_DepthUse::Read == zb_use && !clearing && !denied);

	//	Same attachment set as the open scope: nothing to do. The check is worth it: set_RT/set_ZB fire per
	//	pass and most passes rebind what is already there, and a needless scope restart would break every load
	//	op. Armed-clear bypass: any armed clear (uniform colour, depth or the per-slot mask) needs a real
	//	reopen, because a clear is a load op and only a scope open can carry it; binding the set that is
	//	already open would otherwise drop the clear and leave it armed for an unrelated later open, where R4's
	//	immediate clear always lands on the target bound at the call. The effective depth use is part of the
	//	set: a read-only scope cannot take a depth write.
	if (!m_use_color_mask && !m_clear_next && !m_clear_depth_next && m_open && zb == m_zb &&
		use_layers == m_layers && rt[0] == m_rt[0] && rt[1] == m_rt[1] && rt[2] == m_rt[2] &&
		rt[3] == m_rt[3] && (VK_DepthUse::Read == use) == !!m_zb_read)
	{
		//	A discard request cannot apply mid-scope (the contents are live), and
		//	left armed it would wipe the NEXT, unrelated open - drop it.
		(void)FrameLoopVK.TakeDiscardNextOpen();
		m_zb_audit_read = audit_read;
		m_zb_asked_read = VK_DepthUse::Read == zb_use;
		return;
	}
	m_layers = use_layers;

	End(cmd);

	//	DiscardNextOpen: taken only here, where a scope really opens,
	//	and applied to colour attachments only - never depth/stencil. An all-null
	//	close opens nothing, so it must leave the latch for the frame-target open
	//	that follows it (set_RT_present). The reopen inside UpgradeDepthToWrite is not the open the latch was
	//	armed for: it keeps every attachment's contents (LOAD) and leaves the latch for the next real open.
	const BOOL discard =
		(!m_reopening && (rt[0] || rt[1] || rt[2] || rt[3] || zb)) ? FrameLoopVK.TakeDiscardNextOpen() : FALSE;

	//	Outgoing targets become readable, incoming ones writable, with no scope open (which is exactly here),
	//	in one registry pass and one vkCmdPipelineBarrier2: retained attachments (in both the outgoing and
	//	incoming set) are excluded from the read-out half, and the same pass returns the format and shadow
	//	flag of every incoming attachment, so nothing below retakes the registry lock.
	//	Slot 4 is the depth view in both arrays.
	VkImageView outgoing[VK_RenderTargets::k_scope_slots] = {};
	for (u32 i = 0; i < 4; ++i)
		if (m_rt[i] && m_rt[i] != rt[0] && m_rt[i] != rt[1] && m_rt[i] != rt[2] && m_rt[i] != rt[3])
			outgoing[i] = m_rt[i];
	//	A depth run's target stays attached when the scope moves on; only
	//	FinishDepthRun hands it back.
	bool held = false;
	for (u32 i = 0; i < m_run_count; ++i)
		held = held || m_zb == m_run[i];
	if (m_zb && m_zb != zb && !held)
		outgoing[4] = m_zb;
	const VkImageView incoming[VK_RenderTargets::k_scope_slots] = {rt[0], rt[1], rt[2], rt[3], zb};
	//	Which bound slots open with a CLEAR load op (bit 4 the depth view), read
	//	by the load ops below.
	u32 clear_mask = 0;
	for (u32 i = 0; i < 4; ++i)
		if (rt[i] && (m_use_color_mask ? (0 != (m_color_clear_mask & (1u << i))) : !!m_clear_next))
			clear_mask |= 1u << i;
	if (zb && m_clear_depth_next)
		clear_mask |= 1u << 4;
	VK_RenderTargets::ScopeAttachment info[VK_RenderTargets::k_scope_slots];
	RenderTargetsVK.TransitionScope(cmd, outgoing, incoming, info, m_run_pending ? m_run : nullptr,
	                                m_run_pending ? m_run_count : 0, use);
	m_run_pending = FALSE;

	for (u32 i = 0; i < 4; ++i)
		m_rt[i] = rt[i];
	m_zb = zb;
	m_zb_read = zb && info[4].depth_read;
	m_zb_audit_read = audit_read;
	m_zb_asked_read = VK_DepthUse::Read == zb_use;
	for (u32 i = 0; i < VK_RenderTargets::k_scope_slots; ++i)
		m_bound[i] = info[i].image;
	m_audit_counted = FALSE;

	//	Slot indices are preserved, never compacted: pColorAttachments[X] maps to fragment-shader Location X,
	//	so compacting a null slot 1 would land a shader's SV_Target2 write on physical index 1 and silently
	//	discard it (rain's velocity/mask write, phase_forward_begin, CRenderTarget). A hole is a valid
	//	VkRenderingAttachmentInfo with imageView = VK_NULL_HANDLE, core-legal without
	//	VK_EXT_dynamic_rendering_unused_attachments only because the pipeline side keeps the NULL-ness/format
	//	match exact: m_color_formats[hole] stays VK_FORMAT_UNDEFINED, vkDraw.cpp keys the PSO on all four
	//	per-index formats, and vkPipeline.cpp emits pColorAttachmentFormats[hole] = UNDEFINED (the 08910/08911
	//	family of draw-time VUIDs demands that pairing). The pipeline zeroes the write mask of an attachment
	//	the fragment shader never writes (VK_PipelineManager::Build; per-attachment masks need independentBlend,
	//	enabled at device init when offered), which covers a hole the shader does not export to. A shader that
	//	does declare that Location has an output this scope cannot consume, and the layer says so.
	VkRenderingAttachmentInfo color[4]{};
	m_color_count = 0;
	for (u32 i = 0; i < 4; ++i)
	{
		color[i] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
		m_color_formats[i] = VK_FORMAT_UNDEFINED;
		if (!rt[i])
			continue;
		VkRenderingAttachmentInfo& a = color[i];
		a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
		a.imageView = rt[i];
		a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		//	LOAD by default: X-Ray clears explicitly when it wants to, and a
		//	scope switch mid-pass must never discard what the pass already drew.
		//	ClearNextOpen is how a phase asks for the one clear it does want.
		a.loadOp = (clear_mask & (1u << i))
		           ? VK_ATTACHMENT_LOAD_OP_CLEAR
		           : (discard ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD);
		a.clearValue.color = {{m_clear_value[0], m_clear_value[1], m_clear_value[2], m_clear_value[3]}};
		a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		m_color_formats[i] = info[i].format;
		m_color_count = i + 1; // highest occupied slot + 1; interior holes stay UNDEFINED/null
	}

	VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
	m_depth_format = VK_FORMAT_UNDEFINED;
	m_depth_shadow_map = FALSE;
	m_open_depth_clear = FALSE;
	if (zb)
	{
		depth.imageView = zb;
		depth.imageLayout = m_zb_read ? info[4].layout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
		//	Depth is cleared only when a phase asks for it specifically, never off the colour clear flag: a shared
		//	flag would wipe the depth buffer for a phase that only wanted a colour clear, discarding the scene
		//	depth the post-composite forward pass tests against (silently, since everything drawing there passes a
		//	1.0-cleared test anyway).
		depth.loadOp = (clear_mask & (1u << 4)) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
		m_open_depth_clear = m_clear_depth_next;
		//	Depth clears to 1.0 against a LESSEQUAL test; stencil starts at 0.
		depth.clearValue.depthStencil = {m_clear_depth_value, 0};
		//	A read-only depth attachment writes nothing, so it stores nothing (and the load is never a clear: a
		//	scope that clears depth opens writable).
		depth.storeOp = m_zb_read ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
		m_depth_format = info[4].format;
		m_depth_shadow_map = info[4].shadow_map;
	}

	if (0 == m_color_count && VK_NULL_HANDLE == zb)
	{
		//	End() above already ran, so the scope is closed. An armed clear has
		//	nothing to land on here, and the next open (set_RT_present drives this
		//	shape en route to SetFrameTarget, which consumes no latch) would be an
		//	unrelated target, so drop it.
		if (HasArmedClear())
		{
			NoteDroppedClear(nullptr, "scope closed with nothing bound");
			ResetArmedClears();
			m_clear_armed_by = nullptr;
		}
		return; // nothing bound: leave the scope closed
	}

	m_extent = {width, height};
	//	Count the clear where it is consumed, not where it was armed (see ColorClearOpens in the header). Mask
	//	path: a clear is consumed the same way as the uniform latch: any requested slot fired this call, not
	//	that every slot did.
	if ((m_use_color_mask ? (0 != m_color_clear_mask) : !!m_clear_next) && m_color_count)
	{
		++m_color_clear_opens;
		m_last_color_clear_view = color[0].imageView;
	}
	//	A scope that consumes no armed clear must not inherit whoever armed an earlier scope's: PassName()
	//	falls back to m_clear_armed_by while a scope is open and nothing else clears it.
	if (!(m_clear_next || m_clear_depth_next || m_use_color_mask))
		m_clear_armed_by = nullptr;

	//	Latch consumption: m_color_clear_mask holds which bound colour slots take a CLEAR load op at the next
	//	real open (bit i = slot i, valid only while m_use_color_mask is TRUE); like m_clear_next,
	//	m_clear_depth_next and the clear value, it is armed by a phase and spent here, at each open that binds
	//	something. The only other ways out are the drops above (nothing bound, frame ended) and a re-arm.
	ResetArmedClears();

	VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
	ri.renderArea = {{0, 0}, m_extent};
	//	VUID-VkRenderingInfo-viewMask-06069 needs this non-zero; the clamp at the top of Set() guarantees it
	//	and bounds it to what the bound views cover.
	ri.layerCount = m_layers;
	ri.colorAttachmentCount = m_color_count;
	ri.pColorAttachments = m_color_count ? color : nullptr;
	//	The stencil attachment reuses the depth one (same view and layout are required to match) except for a
	//	shadow map: its stencil aspect (present only when the device refused a depth-only
	//	format, see r5_d3dfmt_to_vk) is never sampled (the sampled view is depth-only), never tested against a
	//	prior value, and never read after the pass, so it is DONT_CARE both ways, which also drops the stencil
	//	clear a depth clear would carry. A depth-only shadow map (D32_SFLOAT) has no stencil aspect and gets no
	//	stencil attachment.
	const bool has_stencil = zb && vk_format_has_stencil(m_depth_format);
	VkRenderingAttachmentInfo stencil = depth;
	if (has_stencil && info[4].shadow_map)
	{
		stencil.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		stencil.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	}
	else if (m_zb_read)
	{
		//	Read-only depth, stencil still an attachment: the lighting passes write their markers into it.
		stencil.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	ri.pDepthAttachment = zb ? &depth : nullptr;
	ri.pStencilAttachment = has_stencil ? &stencil : nullptr;

	SuspendExternalLabels(cmd);
	vkCmdBeginRendering(cmd, &ri);
	vkGpuProfiler::NoteRenderScope();
	m_open = TRUE;
	++m_generation;
	++m_opens;
	if (m_open_depth_clear)
	{
		m_last_depth_clear_frame = Device.dwFrame;
		m_last_depth_clear_opens = m_opens;
		m_last_depth_clear_who = m_clear_armed_by;
	}
	if (zb && !m_depth_shadow_map)
		++(m_zb_read ? m_ro_read_opens : m_ro_write_opens);

	BeginPassLabel(cmd);
	ResumeExternalLabels(cmd);
	NoteDepthRoCensus();
}

BOOL VK_RenderScope::OnDepthWriteDraw(VkCommandBuffer cmd, LPCSTR shader)
{
	if (m_zb_read)
		return UpgradeDepthToWrite(cmd, shader);

	//	Audit: the upgrade would have happened here. The census counts one per scope open (what a real
	//	upgrade would cost: it leaves the scope writable, so the later draws of that scope never ask), but the
	//	scope stays watched, so every distinct shader that writes depth in it is still listed in the log. The
	//	view is not denied, so every later declaration this frame is listed too.
	if (!m_audit_counted)
	{
		m_audit_counted = TRUE;
		char label[64];
		_snprintf_s(label, sizeof(label), _TRUNCATE, "%s/%s", PassName() ? PassName() : "?", shader ? shader : "?");
		if (u32* n = RoSlot(m_ro_audit, label))
			++*n;
	}
	LogDepthRoWrite(shader, TRUE);
	return TRUE;
}

//	The slot counting `label` in `table`, claimed on first use; null when the table is full.
u32* VK_RenderScope::RoSlot(RoPassCount* table, const char* label)
{
	for (u32 i = 0; i < k_ro_pass_slots; ++i)
	{
		if (0 == table[i].name[0])
		{
			strncpy_s(table[i].name, sizeof(table[i].name), label, _TRUNCATE);
			return &table[i].count;
		}
		if (0 == strcmp(table[i].name, label))
			return &table[i].count;
	}
	return nullptr;
}

void VK_RenderScope::LogDepthRoWrite(LPCSTR shader, BOOL audit)
{
	if (!RenderDebug::Enabled())
		return;
	//	One line per distinct pass and draw shader, the first time it writes depth in a read-only scope.
	LPCSTR pass = PassName();
	char label[64];
	_snprintf_s(label, sizeof(label), _TRUNCATE, "%s/%s", pass ? pass : "?", shader ? shader : "?");
	u32* seen = RoSlot(m_ro_logged, label);
	if (!seen || *seen)
		return;
	*seen = 1;
	RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
	    "VK depth_ro: scope '%s' declared depth read-only, draw '%s' writes depth - %s writable for the rest of "
	    "the frame",
	    pass ? pass : "?", shader ? shader : "?", audit ? "audit only, would reopen" : "reopened");
}

BOOL VK_RenderScope::UpgradeDepthToWrite(VkCommandBuffer cmd, LPCSTR shader)
{
	if (!m_open || !m_zb_read)
		return FALSE;
	if (HasArmedClear())
	{
		//	A clear load op cannot reopen into a writable scope without clearing this scope's live contents,
		//	so the scope stays read-only and the draw's depth write cannot be honoured. Throttled like the
		//	other depth_ro diagnostics.
		static u32 s_last_refused_ms = 0;
		if (RenderDebug::Enabled() && RenderDebug::Throttled(s_last_refused_ms, 5000))
		{
			LPCSTR pass = PassName();
			RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
			    "VK depth_ro: scope '%s' is read-only and draw '%s' writes depth, but a clear armed by '%s' is "
			    "pending: no reopen, the depth write is lost",
			    pass ? pass : "?", shader ? shader : "?", m_clear_armed_by ? m_clear_armed_by : "?");
		}
		return FALSE;
	}

	LogDepthRoWrite(shader, FALSE);

	const LPCSTR pass_name = m_pass_name;
	const LPCSTR armed_by = m_clear_armed_by;
	const VkImageView rt[4] = {m_rt[0], m_rt[1], m_rt[2], m_rt[3]};
	m_ro_denied_view = m_zb;
	m_ro_denied_frame = Device.dwFrame;
	//	End() inside Set clears the names; the label of the reopened scope still wants one.
	m_reopen_name = PassName();
	m_reopening = TRUE;
	Set(cmd, rt, m_zb, m_extent.width, m_extent.height, m_layers, VK_DepthUse::Write);
	//	The pass still asked to read depth: its later draws sample it as they do with r__vk_depth_ro 0.
	m_zb_asked_read = TRUE;
	m_reopening = FALSE;
	m_reopen_name = nullptr;
	m_pass_name = pass_name;
	m_clear_armed_by = armed_by;
	++m_ro_upgrades;
	return TRUE;
}

void VK_RenderScope::NoteDepthRoCensus()
{
	static u32 s_last_report_ms = 0;
	if (!RenderDebug::Enabled() || !RenderDebug::Throttled(s_last_report_ms, 5000))
		return;

	char would[1024];
	would[0] = 0;
	size_t len = 0;
	for (const RoPassCount& e : m_ro_audit)
	{
		if (0 == e.name[0])
			break;
		const int w = _snprintf_s(would + len, sizeof(would) - len, _TRUNCATE, " %s:%u", e.name, e.count);
		if (w < 0)
			break;
		len += size_t(w);
	}
	const u32 frames = _max(1u, Device.dwFrame - m_ro_census_frame);
	const u32 barriers = RenderTargetsVK.DepthLayoutBarriers(TRUE);
	RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
	    "VK depth_ro: mode %d | scene depth opens read %u write %u | upgrades %u | would-upgrade%s | "
	    "depth layout barriers %.1f/frame",
	    m_ro_mode, m_ro_read_opens, m_ro_write_opens, m_ro_upgrades, len ? would : " none",
	    double(barriers) / double(frames));
	m_ro_read_opens = m_ro_write_opens = m_ro_upgrades = 0;
	m_ro_census_frame = Device.dwFrame;
	for (RoPassCount& e : m_ro_audit)
		e = RoPassCount{};
}
