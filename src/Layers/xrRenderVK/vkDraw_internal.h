// vkDraw_internal.h : the descriptor helpers the draw path (vkDraw.cpp) and the dispatch path (vkDispatch.cpp)
// share. Not part of the interface in vkDraw.h; include it only from those two files, after their other includes.

#pragma once

#include "vkDraw.h"
#include "vkSkinBones.h" // r5_resolve_block

//	Defined in vkDraw.cpp.
extern CResourceManager* r5_vk_resource_manager;
extern xr_vector<ref_texture> r5_vk_named_textures;
extern VK_TexelBufferResolver r5_vk_texel_resolver;

//	Find-only resolution of a shader-declared texture name, then, for a sampled image, of the
//	shader bus alias behind a `bus_<id>` name.
inline CTexture* r5_find_named_texture(LPCSTR name, bool sampled)
{
    ref_texture found;
    if (r5_vk_resource_manager)
        found = r5_vk_resource_manager->_FindTexture(name);
    //	A shader-bus lane declared `Texture2D bus_<id>` that no blender list bound reads its
    //	`$user$bus_<id>` alias.
    if (!found && sampled)
        found = r5_bus_alias_texture(name);
    if (!found)
        return nullptr;
    for (const ref_texture& held : r5_vk_named_textures)
        if (held == found)
            return found._get();
    r5_vk_named_textures.push_back(found);
    return found._get();
}

// Fills `w` (and `info`, for a non-texel type) for one buffer resource the
// draw/dispatch paths have no binder for. With robustness2 nullDescriptor the
// write is a null descriptor (reads return 0 and writes are discarded, like
// DX11's unbound SRV/UAV); otherwise it names HWVK's 16-byte zeroed dummy.
// False when the dummy (or the view that type needs) failed to create.
// pTexelBufferView names a static or an HWVK member, whose address is stable.
// UNIFORM_BUFFER never reaches here: the reflection walk in vkConstantTable.cpp
// skips it, so a null range is only ever VK_WHOLE_SIZE on a storage buffer.
inline bool r5_write_unbound_buffer(const VK_BufferBind& bb, VkDescriptorBufferInfo& info, VkWriteDescriptorSet& w)
{
    w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstBinding = bb.binding;
    w.dstArrayElement = bb.element;
    w.descriptorCount = 1;
    w.descriptorType = bb.type;
    switch (bb.type)
    {
    case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
        if (HWVK.has_null_descriptor)
        {
            static const VkBufferView s_null_view = VK_NULL_HANDLE;
            w.pTexelBufferView = &s_null_view;
            return true;
        }
        //	The view's format numeric type must match the shader's Sampled Type
        //	(bb.elem, from reflection): one float view for Buffer<float*>, an
        //	R32_UINT view for Buffer<uint*>, an R32_SINT one for Buffer<int*>.
        //	The same view serves the uniform and the storage descriptor type -
        //	the buffer carries both usages.
        const VkBufferView* view;
        switch (bb.elem)
        {
        case R5_VK_ELEM_UINT:
            view = &HWVK.dummy_texel_view_uint;
            break;
        case R5_VK_ELEM_SINT:
            view = &HWVK.dummy_texel_view_sint;
            break;
        default:
            view = (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER == bb.type) ? &HWVK.dummy_texel_view_uniform
                                                                        : &HWVK.dummy_texel_view_storage;
            break;
        }
        w.pTexelBufferView = view;
        return VK_NULL_HANDLE != *view;
    }
    default:
        w.pBufferInfo = &info;
        if (HWVK.has_null_descriptor)
        {
            info = {VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
            return true;
        }
        info = {HWVK.dummy_buffer, 0, VK_WHOLE_SIZE};
        return VK_NULL_HANDLE != HWVK.dummy_buffer;
    }
}

// TRUE with `out` filled when the resolver has a live view for this binding.
// `bound` is the CTexture the blender recorded at the binding's slot (null for
// none); a name-only lookup still runs when it is null.
inline bool r5_resolve_texel_bind(const VK_BufferBind& bb, const CTexture* bound, VK_TexelBufferBinding& out)
{
    out = VK_TexelBufferBinding();
    if (!r5_vk_texel_resolver ||
        (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER != bb.type && VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER != bb.type))
        return false;
    if (!r5_vk_texel_resolver(bound ? bound->cName.c_str() : nullptr, bb.name.c_str(), bb.type, bb.elem,
                              bb.components, out) ||
        VK_NULL_HANDLE == out.view)
    {
        out = VK_TexelBufferBinding();
        return false;
    }
    return true;
}

// Fills `w` for one buffer bind with the live view when the resolver has one
// (the view is copied into `view_slot`, whose address the write names), else
// with the unbound write. `live` carries the fingerprint (zero when unbound).
inline bool r5_write_buffer_bind(const VK_BufferBind& bb, const CTexture* bound, VkDescriptorBufferInfo& info,
                                 VkBufferView& view_slot, VkWriteDescriptorSet& w, VK_TexelBufferBinding& live)
{
    if (r5_resolve_texel_bind(bb, bound, live))
    {
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = bb.binding;
        w.dstArrayElement = bb.element;
        w.descriptorCount = 1;
        w.descriptorType = bb.type;
        view_slot = live.view;
        w.pTexelBufferView = &view_slot;
        return true;
    }
    return r5_write_unbound_buffer(bb, info, w);
}

// The shape of a declared image dim, for the unbound-slot messages.
inline LPCSTR r5_dim_name(u16 dim)
{
    switch (dim)
    {
    case R_constant::VK_DIM_CUBE:
        return "cube";
    case R_constant::VK_DIM_3D:
        return "3D";
    case R5_VK_DIM_2D_ARRAY:
        return "2D array";
    default:
        return "2D";
    }
}

// One constant block's ring slice for this draw or dispatch. A palette set for a draw (vkSkinBones.h; `skin_state` is
// the recorder's, null for a dispatch) already sits in its ring slice: that is named as is and the shadow is left
// alone. Any other block is appended to the ring only when its bytes changed or its cached offset does not survive
// into this frame. The shadow remembers only its last slice, so the upload and the write that names it go together: a
// later upload moves the offset to another draw's constants. `range` is what a push write of the block carries.
// FALSE = the ring is full: `ring_full_gap` is reported and the caller drops its draw or dispatch.
inline BOOL r5_resolve_block(VK_SkinBonesState* skin_state, VK_ConstantBufferShadow& shadow, u32& offset,
                             VkBuffer& buffer, VkDeviceSize& range, LPCSTR ring_full_gap)
{
    if (const VK_SkinBind* skin = skin_state ? vk_skin_pending_for(*skin_state, &shadow) : nullptr)
    {
        offset = skin->offset;
        buffer = skin->buffer;
        range = R5_SKIN_BLOCK_BYTES;
        return TRUE;
    }
    offset = shadow.RingOffset();
    buffer = shadow.RingBuffer();
    range = shadow.ActiveSize();
    if (shadow.Changed() || shadow.RingFrame() != Device.dwFrame || shadow.RingSize() < shadow.ActiveSize())
    {
        void* dst = ConstantRingVK.Alloc(shadow.ActiveSize(), offset, buffer);
        if (!dst)
        {
            r5_report_gap(ring_full_gap);
            return FALSE;
        }
        memcpy(dst, shadow.Data(), shadow.ActiveSize());
        shadow.MarkUploaded(buffer, offset, Device.dwFrame, shadow.ActiveSize());
    }
    return TRUE;
}
