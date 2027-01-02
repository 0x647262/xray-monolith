// Shader bus buffer lanes on R5. Contract in r5_bus_buffers.h.
//
// Mirrors dxRenderDeviceRender_bus.cpp (R4) bus_buffers_update / bus_buffer_uav / bus_buffer_args,
// adapted to Vulkan:
//  - a lane's GPU copy is a VMA VkBuffer with texel views instead of a D3D buffer with an SRV and UAVs;
//  - there is no ClearUnorderedAccessView, a new buffer is zeroed with vkCmdFillBuffer, and the CPU rows
//    upload with vkCmdUpdateBuffer, both transfers recorded with no rendering scope open;
//  - a free retires against the frame timeline (the frames in flight still name the buffer), like the
//    render targets do;
//  - a shader reaches a buffer through the resolver registered with vk_set_texel_buffer_resolver, which
//    the descriptor binders call, so no CTexture holds a view.

#include "stdafx.h"
#include "r5_bus_buffers.h"
#include "r5_rt_ops.h"
#include "../xrRender/ResourceManager.h"
#include "../xrRender/dxRenderDeviceRender.h" // DEV
#include "../xrRenderVK/vkHW.h"               // HWVK
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkTexelBuffer.h"
#include "../xrRenderVK/vkDraw.h"          // VK_TexelBufferBinding, vk_set_texel_buffer_resolver
#include "../xrRenderVK/vkConstantTable.h" // R5_VK_ELEM_*
#include "../xrRenderVK/vkLog.h"
#include "../../xrEngine/shader_bus.h"

void bus_alias(LPSTR out, u32 size, LPCSTR id, bool buffer, bool uint_rows);

namespace
{
    // A buffer lane's GPU copy, its alias textures and the spec it was built for.
    struct bus_buffer_slot
    {
        ShaderBus::lane* lane = nullptr;
        // $user$busbuf_<id> or $user$busbufu_<id>, kept so the blender-bound CTexture and the lookup agree
        ref_texture alias;
        // the four wide view is float or uint by kind, the scalar view exists on a uint lane a compute pass writes
        VK_TexelBuffer data;
        // the spec the last build attempt used, so a refused spec is not retried every frame
        bool spec_valid = false;
        u32 spec_rows = 0;
        u8 spec_kind = 0;
        bool spec_gpu = false;
        bool spec_args = false;
        // of the live buffer
        bool gpu = false;
        bool args = false;
        u32 rows = 0;
        u8 kind = 0;
        // the lane's `changes` the CPU rows were last uploaded at
        u32 uploaded = 0;
        u32 creates = 0;
        // moves on every successful create, fingerprints the descriptor cache
        u64 token = 0;
        // created and not yet zeroed on the GPU: not bound until the fill is recorded
        bool needs_fill = false;
    };

    xr_vector<bus_buffer_slot> g_slots;
    u64 g_next_token = 0;
    bool g_resolver_registered = false;

    // Retires the slot's buffer and views: the recording frame may already name them.
    void retire(bus_buffer_slot& s)
    {
        s.data.Retire();
        s.rows = 0;
        s.needs_fill = false;
    }

    void log_refusal(const ShaderBus::lane* l, const char* why)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "VK shader bus: lane '%s' buffer of %u rows could not be created, %s", l->id.c_str(), l->buffer_bound, why);
    }

    // Creates the lane's buffer and views for the slot's current spec. False leaves the slot unbuilt.
    bool create_buffer(bus_buffer_slot& s, const ShaderBus::lane* l)
    {
        if (!r5_bus_buffers_supported())
        {
            log_refusal(l, "the device lacks texel buffer support");
            return false;
        }
        if (l->buffer_gpu && !r5_bus_buffers_gpu_supported())
        {
            log_refusal(l, "the device lacks storage texel buffer support for compute passes");
            return false;
        }
        const u32 rows = l->buffer_bound;
        if (rows > HWVK.physical_device_props.limits.maxTexelBufferElements)
        {
            log_refusal(l, "more rows than maxTexelBufferElements");
            return false;
        }

        // storage usage only for a lane a compute pass writes (buffer_gpu): it needs the features
        // r5_bus_buffers_gpu_supported checks and r5_bus_buffers_supported does not
        string128 name;
        xr_sprintf(name, "bus buffer %s", l->id.c_str());
        if (const char* why = s.data.Create(rows, l->buffer_kind == ShaderBus::kind_uint, l->buffer_gpu, l->buffer_args,
                                            name))
        {
            log_refusal(l, why);
            return false;
        }

        s.rows = rows;
        s.kind = l->buffer_kind;
        s.gpu = l->buffer_gpu;
        s.args = l->buffer_args;
        s.needs_fill = true;
        // forces the first CPU upload of a lane no compute pass writes
        s.uploaded = l->changes - 1;
        s.token = ++g_next_token;
        ++s.creates;
        return true;
    }

    const bus_buffer_slot* find_slot(const shared_str& id)
    {
        for (const bus_buffer_slot& s : g_slots)
            if (s.lane->id.equal(id))
                return &s;
        return nullptr;
    }

    // A slot the shaders can bind: built, zeroed on the GPU.
    bool slot_ready(const bus_buffer_slot* s)
    {
        return s && VK_NULL_HANDLE != s->data.buffer && s->rows && !s->needs_fill;
    }

    // The resolver the descriptor binders call, see vkDraw.h.
    bool bus_buffer_resolve(LPCSTR alias_name, LPCSTR hlsl_name, VkDescriptorType type, u32 elem, u32 components,
                            VK_TexelBufferBinding& out)
    {
        LPCSTR id = nullptr;
        if (alias_name)
        {
            // the names bus_alias builds, the busbufu_ one first, the other is its prefix
            if (0 == strncmp(alias_name, "$user$busbufu_", 14))
                id = alias_name + 14;
            else if (0 == strncmp(alias_name, "$user$busbuf_", 13))
                id = alias_name + 13;
        }
        if (!id && hlsl_name && 0 == strncmp(hlsl_name, "bus_", 4))
            id = hlsl_name + 4;
        if (!id || !*id)
            return false;

        const bus_buffer_slot* s = nullptr;
        for (const bus_buffer_slot& c : g_slots)
            if (0 == xr_strcmp(c.lane->id.c_str(), id))
            {
                s = &c;
                break;
            }
        if (!slot_ready(s))
            return false;

        // the declaration's element class must match the lane's kind: Buffer<float4> reads a float
        // lane, Buffer<uint4> a uint lane, nothing reads an int lane
        const bool uint_lane = s->kind == ShaderBus::kind_uint;
        if (elem != (uint_lane ? u32(R5_VK_ELEM_UINT) : u32(R5_VK_ELEM_FLOAT)))
            return false;

        // a lane no compute pass writes has no storage texel usage, so no storage view
        if (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER == type && !s->gpu)
            return false;

        VkBufferView view = s->data.view;
        if (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER == type && 1 == components)
        {
            // RWBuffer<uint>: one uint an element, only the uint lane has the view
            view = uint_lane ? s->data.view_scalar : VK_NULL_HANDLE;
        }
        else if (VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER != type && VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER != type)
            return false;
        if (VK_NULL_HANDLE == view)
            return false;

        out.view = view;
        out.buffer = s->data.buffer;
        out.token = s->token;
        return true;
    }
} // namespace

bool r5_bus_buffers_supported()
{
    return HWVK.has_bus_texel_srv != FALSE;
}

bool r5_bus_buffers_gpu_supported()
{
    return HWVK.has_bus_texel_srv && HWVK.has_bus_texel_uav && HWVK.has_bus_texel_atomic;
}

void r5_bus_buffers_update()
{
    vk_texel_buffer_collect_retired(false);
    if (!g_resolver_registered)
    {
        vk_set_texel_buffer_resolver(&bus_buffer_resolve);
        g_resolver_registered = true;
    }

    const xr_vector<ShaderBus::lane*>& lanes = ShaderBus::buffers();
    if (lanes.empty())
        return;

    // the scope closes once, and only when a fill or an upload needs the command buffer
    bool scope_tried = false;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    for (ShaderBus::lane* l : lanes)
    {
        bus_buffer_slot* slot = nullptr;
        for (bus_buffer_slot& s : g_slots)
            if (s.lane == l)
            {
                slot = &s;
                break;
            }
        if (!slot)
        {
            g_slots.push_back(bus_buffer_slot());
            slot = &g_slots.back();
            slot->lane = l;
        }

        const bool same_spec = slot->spec_valid && slot->spec_rows == l->buffer_bound && slot->spec_kind == l->buffer_kind &&
                               slot->spec_gpu == l->buffer_gpu && slot->spec_args == l->buffer_args;
        if (!same_spec)
        {
            retire(*slot);
            slot->spec_valid = true;
            slot->spec_rows = l->buffer_bound;
            slot->spec_kind = l->buffer_kind;
            slot->spec_gpu = l->buffer_gpu;
            slot->spec_args = l->buffer_args;

            // the alias name follows the kind, the old alias is dropped with the assignment
            string_path alias;
            bus_alias(alias, sizeof(alias), l->id.c_str(), true, l->buffer_kind == ShaderBus::kind_uint);
            slot->alias.create(alias);

            if (l->buffer_bound)
                create_buffer(*slot, l);
        }

        if (!slot->data.buffer)
            continue;

        // rows of the lane a compute pass does not write go up whenever it changed, the rest of the
        // buffer holds zero bits
        const u32 upload_rows = (!slot->gpu && slot->uploaded != l->changes && !l->rows_bound.empty())
                                    ? std::min(u32(l->rows_bound.size()), u32(l->buffer_bound))
                                    : 0;
        if (!slot->needs_fill && !upload_rows)
            continue;

        if (!scope_tried)
        {
            scope_tried = true;
            if (r5_rt_close_scope())
                cmd = FrameLoopVK.current().cmd;
        }
        // no frame is being recorded: the buffer stays unbound and the work waits for the next frame
        if (VK_NULL_HANDLE == cmd)
            continue;

        slot->data.Write(cmd, slot->needs_fill, slot->needs_fill && upload_rows < slot->rows,
                         upload_rows ? &l->rows_bound[0] : nullptr, u64(upload_rows) * VK_TexelBuffer::k_row_bytes);
        if (upload_rows)
            slot->uploaded = l->changes;
        slot->needs_fill = false;
    }
}

void r5_bus_buffers_release()
{
    for (bus_buffer_slot& s : g_slots)
    {
        retire(s);
        s.spec_valid = false;
    }
    vk_texel_buffer_collect_retired(false);
}

void r5_bus_buffers_destroy()
{
    r5_bus_buffers_release();
    vk_texel_buffer_collect_retired(true);
    g_slots.clear();
    if (g_resolver_registered)
    {
        vk_set_texel_buffer_resolver(nullptr);
        g_resolver_registered = false;
    }
}

bool r5_bus_buffer_uav(const shared_str& id, bool scalar, u32& rows)
{
    const bus_buffer_slot* s = find_slot(id);
    if (!slot_ready(s) || !s->gpu || (scalar ? VK_NULL_HANDLE == s->data.view_scalar : VK_NULL_HANDLE == s->data.view))
        return false;
    rows = s->rows;
    return true;
}

VkBuffer r5_bus_buffer_args(const shared_str& id, const shared_str& owner, u32 row)
{
    const bus_buffer_slot* s = find_slot(id);
    if (!slot_ready(s))
        return VK_NULL_HANDLE;
    return s->args && row < s->rows && s->kind == ShaderBus::kind_uint && s->lane->owner.equal(owner) ? s->data.buffer
                                                                                                      : VK_NULL_HANDLE;
}

u32 r5_bus_buffer_creates(const shared_str& id)
{
    const bus_buffer_slot* s = find_slot(id);
    return s ? s->creates : 0;
}

bool r5_bus_buffer_info(const shared_str& id, u32& rows, u8& kind)
{
    const bus_buffer_slot* s = find_slot(id);
    if (!slot_ready(s))
        return false;
    rows = s->rows;
    kind = s->kind;
    return true;
}

bool r5_bus_buffer_copy_rows(VkCommandBuffer cmd, const shared_str& id, u32 first, u32 count, VkBuffer dst)
{
    const bus_buffer_slot* s = find_slot(id);
    if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == dst || !slot_ready(s) || !count || first >= s->rows ||
        count > s->rows - first)
        return false;

    s->data.CopyTo(cmd, VkDeviceSize(first) * VK_TexelBuffer::k_row_bytes,
                   VkDeviceSize(count) * VK_TexelBuffer::k_row_bytes, dst);
    return true;
}
