// vkTextureView.cpp : VK_TextureRegistry's handle-to-view resolution: the stand-ins for unbound or mismatched
// slots and the view-dimension report. See vkTexture.h.

#include "stdafx.h"
#include "vkTexture.h"
#include "vkBarrier.h"
#include "vkHash.h"
#include "vkRenderTarget.h"
#include "vkLog.h"

#include <new>
#include <atomic>
#include <algorithm>
#include <cstring>

VkImageView VK_TextureRegistry::SlotView2D(Record& rec, VkImageViewType want)
{
    if (rec.view_type == want)
        return rec.view;
    if (!rec.alt_view)
    {
        //	Layer 0 of an array or a cube for a Texture2D slot, or a plain image as a one-layer Texture2DArray.
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = rec.image;
        vci.viewType = want;
        vci.format = rec.format;
        vci.components = rec.swizzle;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, rec.mips, 0, 1};
        if (VK_SUCCESS != vkCreateImageView(HWVK.device, &vci, nullptr, &rec.alt_view))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK textures: vkCreateImageView failed for the %s view of '%s'",
                        VK_IMAGE_VIEW_TYPE_2D_ARRAY == want ? "array" : "single-layer", rec.name.c_str());
            return VK_NULL_HANDLE;
        }
    }
    return rec.alt_view;
}

VkImageView VK_TextureRegistry::FallbackViewFor(u16 vk_dim) const
{
    //	Cube, 3D and array slots get a dim-matching stand-in; every other dimension uses the flat one.
    if (R5_VK_DIM_2D_ARRAY == vk_dim && m_fallback_array_view)
        return m_fallback_array_view;
    if (R_constant::VK_DIM_CUBE == vk_dim && m_fallback_cube_view)
        return m_fallback_cube_view;
    if (R_constant::VK_DIM_3D == vk_dim && m_fallback_3d_view)
        return m_fallback_3d_view;
    return m_fallback_view;
}

VkImageView VK_TextureRegistry::FallbackViewForStorage(u16 vk_dim) const
{
    if (R5_VK_DIM_2D_ARRAY == vk_dim && m_fallback_storage_array_view)
        return m_fallback_storage_array_view;
    if (R_constant::VK_DIM_CUBE == vk_dim && m_fallback_storage_cube_view)
        return m_fallback_storage_cube_view;
    if (R_constant::VK_DIM_3D == vk_dim && m_fallback_storage_3d_view)
        return m_fallback_storage_3d_view;
    return m_fallback_storage_view;
}

VkImageView VK_TextureRegistry::View(VkImage image)
{
    if (VK_NULL_HANDLE == image)
        return m_fallback_view;
    {
        xrCriticalSectionGuard guard(m_guard);
        auto it = m_records.find(image);
        if (it != m_records.end())
            return it->second.view;
    }
    //	Render targets are textures to the shader but are not in this registry: CRT allocates through
    //	VK_RenderTargets and hands the image to a CTexture. Without this the whole G-buffer would resolve
    //	to the unbound-slot fallback and every deferred read would return transparent black.
    if (VkImageView rt = RenderTargetsVK.SampledViewOf(image))
        return rt;
    //	Neither a registry texture nor a render target, yet something bound it. The flat stand-in is
    //	transparent black, so the draw stays legal and silently contributes nothing: the failure mode that
    //	looks like a renderer bug and is really a freed image still referenced by a CTexture.
    if (!m_probe_unregistered)
    {
        m_probe_unregistered = TRUE;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: bound image %p is in neither the registry nor the "
                    "target pool - it reads as transparent black",
                    (void*)image);
    }
    return m_fallback_view;
}

// A view-dimension fault, as the registry or the target pool sees it. The caller-side half of the record
// (pass, stage, reflected constant, local slot) arrives as VK_ViewSlot, because only the draw path knows
// it.
struct R5ViewDimFault
{
    LPCSTR asset = nullptr; // logical name of the bound texture
    LPCSTR shape = nullptr; // actual shape, as the owner of the image knows it
    VkImage image = VK_NULL_HANDLE;
    u16 wanted_dim = 0;
    VkImageViewType actual = VK_IMAGE_VIEW_TYPE_2D;
    bool first_face = false; // the slot reads the cube's first face, not the stand-in
};

// Deduped per distinct (image, stage, slot, reflected name) and hard-capped: one asset reaching two
// slots is two content faults with two fixes, so keying on the image alone would hide the second. A
// mismatching asset stays bound every frame it draws, hence the dedup; the cap keeps a corpus that
// mismatches everywhere from turning this into per-draw spam. Fixed storage, so nothing grows.
enum
{
    k_dim_mismatch_max = 64
};
static u64 s_dim_mismatch_keys[k_dim_mismatch_max];
static u32 s_dim_mismatch_count = 0;
static BOOL s_dim_mismatch_capped = FALSE;

static BOOL r5_dim_mismatch_once(VkImage image, const VK_ViewSlot* who)
{
    //	FNV-1a over the identifying quadruple. A collision costs one suppressed report, so the mixed
    //	fields are the ones that distinguish two genuinely different faults.
    u64 key = vk_hash::kFnv64Offset;
    auto mix = [&key](u64 v)
    {
        key = vk_hash::Fnv1a64Word(key, v);
    };
    mix(u64(uintptr_t(image)));
    if (who)
    {
        mix((u64(who->stage) << 32) | who->slot);
        for (LPCSTR p = who->resource; p && *p; ++p)
            mix(u64(u8(*p)));
    }

    for (u32 i = 0; i < s_dim_mismatch_count; ++i)
        if (s_dim_mismatch_keys[i] == key)
            return FALSE;

    if (s_dim_mismatch_count >= k_dim_mismatch_max)
    {
        if (s_dim_mismatch_capped)
            return FALSE;
        s_dim_mismatch_capped = TRUE;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: view-dim mismatch reporting capped after %u distinct slots - further "
                    "mismatches are silent",
                    u32(k_dim_mismatch_max));
        return FALSE;
    }

    s_dim_mismatch_keys[s_dim_mismatch_count++] = key;
    return TRUE;
}

static void r5_report_view_dim_mismatch(const R5ViewDimFault& fault, const VK_ViewSlot* who)
{
    if (!r5_dim_mismatch_once(fault.image, who))
        return;

    LPCSTR want_name = (R_constant::VK_DIM_CUBE == fault.wanted_dim) ? "TextureCube"
                       : (R_constant::VK_DIM_3D == fault.wanted_dim) ? "Texture3D"
                       : (R5_VK_DIM_2D_ARRAY == fault.wanted_dim)    ? "Texture2DArray"
                                                                     : "Texture2D";
    LPCSTR have_name = (VK_IMAGE_VIEW_TYPE_CUBE == fault.actual)         ? "cube"
                       : (VK_IMAGE_VIEW_TYPE_CUBE_ARRAY == fault.actual) ? "cube array"
                       : (VK_IMAGE_VIEW_TYPE_3D == fault.actual)         ? "volume"
                                                                         : "flat 2D";

    //	Slot attribution, or its absence for an internal caller that resolved a view without a shader
    //	declaration behind it.
    string256 slot;
    if (who)
        xr_sprintf(slot, "pass '%s' | %s stage | shader '%s' | resource '%s' t%u | list bound '%s'",
                   who->pass ? who->pass : "?", r5_view_stage_name(who->stage),
                   who->shader ? who->shader : "?", who->resource ? who->resource : "?", who->slot,
                   who->texture ? who->texture : "<none>");
    else
        xr_strcpy(slot, "no slot attribution");

    if (fault.first_face)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: view-dim mismatch | %s | declares %s | bound '%s' | actual %s %s - reading its first face",
                    slot, want_name, fault.asset ? fault.asset : "<unnamed>", have_name,
                    fault.shape ? fault.shape : "shape unavailable");
        return;
    }

    RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                "VK textures: view-dim mismatch | %s | declares %s | bound '%s' image %p | actual %s %s - "
                "substituting a stand-in instead of a draw-time "
                "VUID-vkCmdDrawIndexed-viewType-07752 (the bound asset needs re-authoring as a real %s, or "
                "the blender must stop binding it into that slot)",
                slot, want_name, fault.asset ? fault.asset : "<unnamed>", (void*)fault.image, have_name,
                fault.shape ? fault.shape : "shape unavailable", want_name);
}

//	A 2D or 2D-array slot takes 2D and 2D_ARRAY images. A cube (plain or array) or a volume bound to one
//	is a content fault, like a Cube/3D slot's.
static bool r5_is_2d_slot_fault(VkImageViewType t)
{
    return VK_IMAGE_VIEW_TYPE_CUBE == t || VK_IMAGE_VIEW_TYPE_CUBE_ARRAY == t ||
           VK_IMAGE_VIEW_TYPE_3D == t;
}

static LPCSTR r5_rt_shape(VkImage image, string128& out)
{
    u32 w = 0, h = 0, mips = 0;
    if (!RenderTargetsVK.DescOf(image, w, h, mips))
        return nullptr;
    xr_sprintf(out, "%ux%u target", w, h);
    return out;
}

VkImageView VK_TextureRegistry::ViewFor(VkImage image, u16 vk_dim, const VK_ViewSlot* who,
                                        VkImageViewType* out_type)
{
    if (out_type)
        *out_type = VK_IMAGE_VIEW_TYPE_MAX_ENUM;

    //	2D is the overwhelmingly common case. A 2D or 2D_ARRAY image is viewed as the slot declares it. A cube,
    //	cube array or volume is reported, and its own view is never handed to such a slot, where Vulkan rejects
    //	it at draw (VUID-vkCmdDrawIndexed-viewType-07752). The stand-in replaces it, except for a cube in a
    //	Texture2D slot, which shows its first face: D3D11 does not permit that binding, but on an RX 6950 XT it
    //	returned a texel of the cube, and the stock radiation effect (grad\grad_actor_radiation, near-uniform
    //	grey) would blend towards black through the stand-in. The record probe runs on every call (View() makes
    //	it anyway); out_type only decides whether the type is handed back to a caller that caches it.
    const bool array_slot = R5_VK_DIM_2D_ARRAY == vk_dim;

    //	A registry texture whose view type cannot serve the slot; `rec` is read under m_guard.
    const auto report_record = [&](const Record& rec, bool first_face)
    {
        string128 shape;
        xr_sprintf(shape, "%ux%ux%u, %u mips, %u layers", rec.width, rec.height, rec.depth, rec.mips, rec.layers);

        R5ViewDimFault fault;
        fault.asset = rec.name.c_str();
        fault.shape = shape;
        fault.image = image;
        fault.wanted_dim = vk_dim;
        fault.actual = rec.view_type;
        fault.first_face = first_face;
        r5_report_view_dim_mismatch(fault, who);
    };
    //	The same for a render target. No logical name to give: this registry did not create the image and the target
    //	pool is not keyed by name, so the pool plus the extent it was created at is the identity the operator has.
    //	Mip and layer counts are left out of the message.
    const auto report_target = [&](VkImageViewType have)
    {
        string128 shape;
        R5ViewDimFault fault;
        fault.asset = "<render target>";
        fault.shape = r5_rt_shape(image, shape);
        fault.image = image;
        fault.wanted_dim = vk_dim;
        fault.actual = have;
        r5_report_view_dim_mismatch(fault, who);
    };

    if (R_constant::VK_DIM_2D == vk_dim || array_slot)
    {
        const VkImageViewType slot_type = array_slot ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        if (VK_NULL_HANDLE == image)
            return FallbackViewFor(vk_dim);
        {
            xrCriticalSectionGuard guard(m_guard);
            auto it = m_records.find(image);
            if (it != m_records.end())
            {
                Record& rec = it->second;
                const bool fits = !r5_is_2d_slot_fault(rec.view_type);
                if (!fits)
                {
                    const bool first_face = VK_IMAGE_VIEW_TYPE_CUBE == rec.view_type && !array_slot;
                    report_record(rec, first_face);
                    if (!first_face)
                        return FallbackViewFor(vk_dim);
                }
                const VkImageView view = SlotView2D(rec, slot_type);
                if (!view)
                    return FallbackViewFor(vk_dim);
                if (out_type && fits)
                    *out_type = slot_type;
                return view;
            }
        }

        const VkImageViewType have = RenderTargetsVK.SampledViewTypeOf(image);
        const VkImageView v = View(image);
        //	An unknown image comes back as the flat stand-in with no type.
        if (VK_IMAGE_VIEW_TYPE_MAX_ENUM == have || v == m_fallback_view)
            return FallbackViewFor(vk_dim);
        //	A target's sampled view is never an array view.
        if (array_slot || r5_is_2d_slot_fault(have))
        {
            report_target(have);
            return FallbackViewFor(vk_dim);
        }
        if (out_type)
            *out_type = have;
        return v;
    }

    if (VK_NULL_HANDLE == image)
        return FallbackViewFor(vk_dim);

    const VkImageViewType want =
        (R_constant::VK_DIM_CUBE == vk_dim) ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_3D;

    {
        xrCriticalSectionGuard guard(m_guard);
        auto it = m_records.find(image);
        if (it != m_records.end())
        {
            const Record& rec = it->second;
            if (rec.view_type == want)
            {
                if (out_type)
                    *out_type = want;
                return rec.view;
            }

            report_record(rec, false);
            return FallbackViewFor(vk_dim);
        }
    }

    //	A render target satisfies a Cube/3D slot only if its own sampled view is that type:
    //	VK_RenderTargets::Create builds a 2D view, and Create3D builds a genuine 3D one over the volume it
    //	renders into through a separate layered attachment view. Asking the registry that owns the target
    //	keeps the two files from disagreeing about which targets can back a Texture3D.
    const VkImageViewType have = RenderTargetsVK.SampledViewTypeOf(image);
    if (VK_IMAGE_VIEW_TYPE_MAX_ENUM != have)
    {
        if (have == want)
        {
            if (out_type)
                *out_type = want;
            return RenderTargetsVK.SampledViewOf(image);
        }

        report_target(have);
        return FallbackViewFor(vk_dim);
    }

    //	Neither a registry texture nor a render target: unknown handle. View()'s one-shot probe still
    //	fires here for its logging side effect; the flat 2D stand-in it returns is no answer for a Cube/3D
    //	slot, so the result is discarded for the dim-correct fallback.
    View(image);
    return FallbackViewFor(vk_dim);
}
