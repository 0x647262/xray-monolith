// vkPipeline.h : the PSO cache, and the D3D9-token to Vulkan-enum converters.
//
// D3D11 lets the engine set a shader, then a blend state, then a vertex buffer, each independently. Vulkan bakes shaders,
// blend, depth, raster, vertex input and attachment formats into one immutable VkPipeline, so the whole set must be known at
// once, which is only true at the draw. This cache turns CBackend's recorded state into that object without rebuilding it per
// draw.
//
// Not in the key, because it is dynamic pipeline state (Vulkan 1.3 core, no extension needed): viewport, scissor, cull mode,
// front face, primitive topology (within its class), depth test/write/compare, stencil test/op/masks/reference. These are the
// states CBackend overrides per draw on top of the blender's state block (set_CullMode, set_Z, set_ZFunc, set_Stencil, ...), so
// leaving them dynamic keeps the pipeline count proportional to the shader set rather than to the override combinations, and
// lets an override apply without a cache lookup.
//
// Blend, polygon mode and colour write mask are not dynamic in core 1.3 (VK_EXT_extended_dynamic_state3 covers them but is not
// universal), so they stay in the key.

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <type_traits>

#include "vkHash.h"
#include "vkHW.h"
#include "vkSpvSetRemap.h"
#include "vkVertexInput.h"

class vkState;
class R_constant_table;
struct SDeclaration;

// ---------------------------------------------------------------------------
// One resource slot a constant table declares, resolved once. The binding, descriptor type and stage/slot pair are a pure
// function of the R_constant_table, so they are resolved with the table's descriptor set layout and the draw path iterates
// this list instead of re-walking every cbuffer member per draw. The list keeps the order and admission test of that walk, so
// the pushed descriptor writes are identical either way.
// ---------------------------------------------------------------------------
struct VK_SamplerBind
{
    shared_str name; // diagnostics, and the name-driven texture fallback
    u32 binding = 0; // shifted SPIR-V binding, as reflection numbered it
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_SAMPLER;
    u16 index = u16(-1); // engine resource index, as the blender bound it
    u16 dim = 0;         // R_constant::VK_DIM_* or R5_VK_DIM_2D_ARRAY, for the view type
    u8 stage = 0;        // R5_SamplerStage (vkState.h)
    //	Class-local: (stage, slot) is unique only together with `type`, which picks the backend array. A SAMPLED_IMAGE and a
    //	STORAGE_IMAGE in one stage may share a slot number and must not share state.
    u8 slot = 0;    // always < R5_VK_SHIFT_SPAN
    u8 element = 0; // descriptor of `binding` the write names, non-zero only inside a resource array
};

// One buffer resource (StructuredBuffer / RWStructuredBuffer / Buffer<T> / RWBuffer<T>) a constant table declares, resolved
// once. Every declared buffer binding must be written (VUID-vkCmdDraw-None-08114), so the draw/dispatch path writes either a
// live shader bus texel buffer view (vk_set_texel_buffer_resolver, vkDraw.h) or HWVK's dummy zeroed buffer. The engine
// resource index is kept (index, stage, slot, uav) so the resolver can find the CTexture alias a blender bound at that slot
// ($user$busbuf_<id> / $user$busbufu_<id>) as well as the declaring name. One entry per distinct Set-0 binding.
struct VK_BufferBind
{
    shared_str name;     // diagnostics, and the name-driven bus lane lookup (bus_<id>)
    u16 index = u16(-1); // engine resource index, as the blender bound it (R_constant::samp.index)
    u8 stage = 0;        // R5_SamplerStage of that index (vkState.h)
    u8 slot = 0;         // slot within the stage window, < R5_VK_SHIFT_SPAN
    u8 element = 0;      // descriptor of `binding` the write names, non-zero only inside a resource array
    bool uav = false;    // the index sits in the u# window (RWBuffer / RWStructuredBuffer)
    //	Channels the declaration names (R_constant::components): 1 for a RWBuffer<uint>/<float>, 4 for the 4-wide types; a
    //	structured buffer reports 1.
    u8 components = 0;
    u32 binding = 0; // shifted SPIR-V binding, as reflection numbered it
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    //	Texel buffers only: the element's numeric class as reflected (R5_VK_TexelElem, vkConstantTable.h: 0 float, 1 uint, 2 sint);
    //	0 for a structured buffer. Decides which dummy view is written (a Buffer<uint> needs an integer-format view).
    u8 elem = 0;
};

// ---------------------------------------------------------------------------
// Token converters. D3D9 tokens in, Vulkan enums out. Several D3D9 enums number identically to their D3D11 counterparts,
// which is why dx10StateUtils can look like a cast in places. None of them match Vulkan, so every one of these is a real
// mapping.
// ---------------------------------------------------------------------------

// D3D's front face is clockwise in screen space (R4 leaves FrontCounterClockwise FALSE). R5 draws with a negative viewport
// height to put NDC Y where D3D has it, and that flip also reverses screen-space winding, so preserving D3D's face sense means
// naming CLOCKWISE here, not the COUNTER_CLOCKWISE a straight reading of the D3D flag suggests. Getting this backwards renders
// the world inside-out and produces no validation message.
constexpr VkFrontFace R5_FRONT_FACE = VK_FRONT_FACE_CLOCKWISE;

IC VkCullModeFlags r5_cull_mode(u32 d3d_cull)
{
    switch (d3d_cull)
    {
    case D3DCULL_NONE:
        return VK_CULL_MODE_NONE;
    case D3DCULL_CW:
        return VK_CULL_MODE_FRONT_BIT;
    case D3DCULL_CCW:
        return VK_CULL_MODE_BACK_BIT;
    default:
        return VK_CULL_MODE_BACK_BIT;
    }
}

IC VkPolygonMode r5_polygon_mode(u32 d3d_fill)
{
    return (d3d_fill == D3DFILL_WIREFRAME) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
}

IC VkCompareOp r5_compare_op(u32 d3d_cmp)
{
    switch (d3d_cmp)
    {
    case D3DCMP_NEVER:
        return VK_COMPARE_OP_NEVER;
    case D3DCMP_LESS:
        return VK_COMPARE_OP_LESS;
    case D3DCMP_EQUAL:
        return VK_COMPARE_OP_EQUAL;
    case D3DCMP_LESSEQUAL:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case D3DCMP_GREATER:
        return VK_COMPARE_OP_GREATER;
    case D3DCMP_NOTEQUAL:
        return VK_COMPARE_OP_NOT_EQUAL;
    case D3DCMP_GREATEREQUAL:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case D3DCMP_ALWAYS:
        return VK_COMPARE_OP_ALWAYS;
    default:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    }
}

IC VkStencilOp r5_stencil_op(u32 d3d_op)
{
    switch (d3d_op)
    {
    case D3DSTENCILOP_KEEP:
        return VK_STENCIL_OP_KEEP;
    case D3DSTENCILOP_ZERO:
        return VK_STENCIL_OP_ZERO;
    case D3DSTENCILOP_REPLACE:
        return VK_STENCIL_OP_REPLACE;
    case D3DSTENCILOP_INCRSAT:
        return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case D3DSTENCILOP_DECRSAT:
        return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case D3DSTENCILOP_INVERT:
        return VK_STENCIL_OP_INVERT;
    case D3DSTENCILOP_INCR:
        return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case D3DSTENCILOP_DECR:
        return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default:
        return VK_STENCIL_OP_KEEP;
    }
}

IC VkBlendFactor r5_blend_factor(u32 d3d_blend)
{
    switch (d3d_blend)
    {
    case D3DBLEND_ZERO:
        return VK_BLEND_FACTOR_ZERO;
    case D3DBLEND_ONE:
        return VK_BLEND_FACTOR_ONE;
    case D3DBLEND_SRCCOLOR:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case D3DBLEND_INVSRCCOLOR:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case D3DBLEND_SRCALPHA:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case D3DBLEND_INVSRCALPHA:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case D3DBLEND_DESTALPHA:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case D3DBLEND_INVDESTALPHA:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case D3DBLEND_DESTCOLOR:
        return VK_BLEND_FACTOR_DST_COLOR;
    case D3DBLEND_INVDESTCOLOR:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case D3DBLEND_SRCALPHASAT:
        return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case D3DBLEND_BLENDFACTOR:
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case D3DBLEND_INVBLENDFACTOR:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    default:
        return VK_BLEND_FACTOR_ONE;
    }
}

// D3D parity: dx10StateUtils::ValidateState runs on every blend state before it becomes the D3D object and rewrites the alpha
// blend factor whenever the blender authored a *_COLOR term there (a colour term has no meaning in the single-channel alpha
// slot): SRC_COLOR -> SRC_ALPHA, INV_SRC_COLOR -> INV_SRC_ALPHA, DEST_COLOR -> DEST_ALPHA, INV_DEST_COLOR -> INV_DEST_ALPHA.
// (D3D11 also rewrites SRC1_COLOR/INV_SRC1_COLOR; this portable D3DBLEND_* enum has no dual-source terms.) Vulkan has no such
// substitution (VK_BLEND_FACTOR_SRC_COLOR is legal, and silently wrong, in the alpha slot), so every
// srcAlphaBlendFactor/dstAlphaBlendFactor call site MUST route through this rather than r5_blend_factor.
IC VkBlendFactor r5_blend_factor_alpha(u32 d3d_blend)
{
    switch (d3d_blend)
    {
    case D3DBLEND_SRCCOLOR:
        return r5_blend_factor(D3DBLEND_SRCALPHA);
    case D3DBLEND_INVSRCCOLOR:
        return r5_blend_factor(D3DBLEND_INVSRCALPHA);
    case D3DBLEND_DESTCOLOR:
        return r5_blend_factor(D3DBLEND_DESTALPHA);
    case D3DBLEND_INVDESTCOLOR:
        return r5_blend_factor(D3DBLEND_INVDESTALPHA);
    default:
        return r5_blend_factor(d3d_blend);
    }
}

IC VkBlendOp r5_blend_op(u32 d3d_op)
{
    switch (d3d_op)
    {
    case D3DBLENDOP_ADD:
        return VK_BLEND_OP_ADD;
    case D3DBLENDOP_SUBTRACT:
        return VK_BLEND_OP_SUBTRACT;
    case D3DBLENDOP_REVSUBTRACT:
        return VK_BLEND_OP_REVERSE_SUBTRACT;
    case D3DBLENDOP_MIN:
        return VK_BLEND_OP_MIN;
    case D3DBLENDOP_MAX:
        return VK_BLEND_OP_MAX;
    default:
        return VK_BLEND_OP_ADD;
    }
}

IC VkColorComponentFlags r5_color_components(u32 d3d_mask)
{
    VkColorComponentFlags f = 0;
    if (d3d_mask & D3DCOLORWRITEENABLE_RED)
        f |= VK_COLOR_COMPONENT_R_BIT;
    if (d3d_mask & D3DCOLORWRITEENABLE_GREEN)
        f |= VK_COLOR_COMPONENT_G_BIT;
    if (d3d_mask & D3DCOLORWRITEENABLE_BLUE)
        f |= VK_COLOR_COMPONENT_B_BIT;
    if (d3d_mask & D3DCOLORWRITEENABLE_ALPHA)
        f |= VK_COLOR_COMPONENT_A_BIT;
    return f;
}

// D3D_PRIMITIVE_TOPOLOGY (vkCommonTypes.h) to VkPrimitiveTopology.
IC VkPrimitiveTopology r5_topology(u32 topo)
{
    switch (topo)
    {
    case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
        return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
        return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
        return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    default:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

// vkCmdSetPrimitiveTopology may only move within the topology class the pipeline was built with
// (dynamicPrimitiveTopologyUnrestricted is optional and not required here), so the key holds the class, not the topology.
enum R5_TopologyClass
{
    R5_TOPO_POINT = 0,
    R5_TOPO_LINE,
    R5_TOPO_TRIANGLE,
    R5_TOPO_PATCH,
};

IC u32 r5_topology_class(u32 topo, bool tessellated)
{
    if (tessellated)
        return R5_TOPO_PATCH;
    switch (topo)
    {
    case D3D_PRIMITIVE_TOPOLOGY_POINTLIST:
        return R5_TOPO_POINT;
    case D3D_PRIMITIVE_TOPOLOGY_LINELIST:
    case D3D_PRIMITIVE_TOPOLOGY_LINESTRIP:
        return R5_TOPO_LINE;
    default:
        return R5_TOPO_TRIANGLE;
    }
}

// ---------------------------------------------------------------------------
// Pipeline identity
//
// POD, compared by memcmp, so every instance must be zero-filled before its fields are written or padding bytes decide cache
// hits. The VK_PipelineKey constructor does that; do not add a member with a non-trivial constructor.
//
// The vertex declaration enters as a monotonic 64-bit uid (SDeclaration::vk_uid, minted by r5_next_object_uid and never
// reused), not as a pointer and not by value. Declarations are deduped while alive (_CreateDecl compares the declaration and
// returns the existing object), so for two equal live objects the uid is as canonical as the address, and keeps the key small.
// A pointer cannot outlive its object: a freed SDeclaration (device reset, evicted declaration) hands its address to the next
// allocation, which would then hit the old object's cached pipeline (ABA). A uid is never handed out twice, so a cached
// pipeline of a dead object becomes unreachable until Invalidate() drops it. Callers fill it with SetDecl; the declaration's
// contents, which only a miss needs, travel in VK_PipelineBuildInfo::d3d_elements.
//
// The vkState object does not enter the key: a pipeline bakes only its alpha-to-coverage bit, blend equation and colour write
// mask (everything else in vkState - samplers, depth, stencil, cull - is dynamic state or a descriptor), so the key carries
// exactly those as one packed word, blend_sig. States that differ only in the rest share one pipeline.
// ---------------------------------------------------------------------------

// Packed blend signature: the VkPipelineColorBlendAttachmentState and alpha-to-coverage bit a pipeline is built with,
// already translated to Vulkan values (two D3D spellings of one Vulkan state are one signature, and
// VK_PipelineManager::Build decodes it without a table).
//   bit  0     alpha to coverage
//   bit  1     blend enable
//   bits 2-5   colour write mask (VkColorComponentFlags)
//   bits 6-9   src colour factor      bits 10-13  dst colour factor
//   bits 14-16 colour op              bits 17-20  src alpha factor
//   bits 21-24 dst alpha factor       bits 25-27  alpha op
//   bit  31    set by every signature built here; a key whose word lacks it was never given one, which Build refuses
static_assert(VK_BLEND_FACTOR_SRC_ALPHA_SATURATE < 16 && VK_BLEND_OP_MAX < 8,
              "blend signature fields are 4 / 3 bits wide");
enum : u32
{
    R5_BLEND_SIG_PRESENT = 0x80000000u
};

IC u32 r5_blend_sig_pack(bool a2c, bool blend_enable, VkColorComponentFlags write_mask,
                         VkBlendFactor src, VkBlendFactor dst, VkBlendOp op,
                         VkBlendFactor src_a, VkBlendFactor dst_a, VkBlendOp op_a)
{
    return R5_BLEND_SIG_PRESENT | (a2c ? 1u : 0u) | (blend_enable ? 2u : 0u) | (u32(write_mask) << 2) |
           (u32(src) << 6) | (u32(dst) << 10) | (u32(op) << 14) |
           (u32(src_a) << 17) | (u32(dst_a) << 21) | (u32(op_a) << 25);
}

IC bool r5_blend_sig_a2c(u32 sig)
{
    return 0 != (sig & 1u);
}

IC VkPipelineColorBlendAttachmentState r5_blend_sig_attachment(u32 sig)
{
    VkPipelineColorBlendAttachmentState a{};
    a.blendEnable = (sig & 2u) ? VK_TRUE : VK_FALSE;
    a.colorWriteMask = VkColorComponentFlags((sig >> 2) & 0xFu);
    a.srcColorBlendFactor = VkBlendFactor((sig >> 6) & 0xFu);
    a.dstColorBlendFactor = VkBlendFactor((sig >> 10) & 0xFu);
    a.colorBlendOp = VkBlendOp((sig >> 14) & 0x7u);
    a.srcAlphaBlendFactor = VkBlendFactor((sig >> 17) & 0xFu);
    a.dstAlphaBlendFactor = VkBlendFactor((sig >> 21) & 0xFu);
    a.alphaBlendOp = VkBlendOp((sig >> 25) & 0x7u);
    return a;
}

//	VK_PipelineKey::depth_clamp for the current r3_depth_clip: 1 when it is 0 and the device has depthClamp, else 0. Every
//	key builder sets it. GetGraphics cannot stamp it like the module identities: the caller-side memos (vkDraw.cpp) compare
//	the unstamped key and would keep returning the pipeline of the old setting.
u32 r5_depth_clamp_key();

struct VK_PipelineKey
{
    VkShaderModule vs, ps, gs, hs, ds;
    //	Monotonic module identities (VK_HW::ModuleUid) of the five handles above. Callers leave them 0: GetGraphics stamps them
    //	from the handles before the cache lookup, so the cache is keyed on identity the driver cannot recycle (a destroyed module's
    //	handle value handed out again by vkCreateShaderModule must never hit the old module's pipeline). The handles stay in the
    //	key because Build needs them and because a caller-side memo (VK_DrawStateCache in vkDraw.cpp) compares keys before any
    //	stamping happens.
    u64 vs_id, ps_id, gs_id, hs_id, ds_id;
    u64 decl_uid;             // SDeclaration::vk_uid, 0 = no declaration
    u32 blend_sig;            // r5_blend_sig_pack, set by SetBlend
    u32 fill_mode;            // D3DFILLMODE, CBackend override
    u32 topology_class;       // R5_TopologyClass
    u32 patch_control_points; // tessellation only, 0 otherwise
    u32 color_count;
    u32 samples;     // VkSampleCountFlagBits
    u32 depth_clamp; // r5_depth_clamp_key, 0 = clip at the near/far planes
    VkFormat color[4];
    VkFormat depth;

    VK_PipelineKey()
    {
        ZeroMemory(this, sizeof(*this));
    }

    //	Templates so this header needs neither type complete; the caller has it.
    //	Sets the state's blend equation, alpha-to-coverage bit and colour write mask. `cw_mask` is CBackend's colour-write value:
    //	it replaces the state's own write_mask while `cw_override` is set (set_ColorWriteEnable since the last set_States), and
    //	stands in for it when there is no state. With no state every other field is the pass-through blend (ONE, ZERO, ADD, off).
    template <class S>
    void SetBlend(const S* s, bool cw_override, u32 cw_mask)
    {
        const VkColorComponentFlags wm = r5_color_components((cw_override || !s) ? cw_mask : s->write_mask);
        if (!s)
        {
            blend_sig = r5_blend_sig_pack(false, false, wm, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
                                          VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO,
                                          VK_BLEND_OP_ADD);
            return;
        }
        blend_sig = r5_blend_sig_pack(0 != s->a2c, 0 != s->blend_enable, wm,
                                      r5_blend_factor(s->blend_src), r5_blend_factor(s->blend_dst),
                                      r5_blend_op(s->blend_op),
                                      r5_blend_factor_alpha(s->blend_src_a), r5_blend_factor_alpha(s->blend_dst_a),
                                      r5_blend_op(s->blend_op_a));
    }
    template <class D>
    void SetDecl(const D* d)
    {
        decl_uid = d ? d->vk_uid : 0;
    }

    bool operator==(const VK_PipelineKey& o) const
    {
        return 0 == memcmp(this, &o, sizeof(VK_PipelineKey));
    }
};

// The key is hashed and compared as raw bytes, so it must have no padding and no member whose equal values can differ in
// representation.
static_assert(std::has_unique_object_representations_v<VK_PipelineKey>,
              "VK_PipelineKey must be padding-free: it is memcmp-compared and byte-hashed");

struct VK_PipelineKeyHash
{
    size_t operator()(const VK_PipelineKey& k) const noexcept
    {
        // FNV-1a over the raw bytes. Safe only because the key is zero-filled on construction.
        return size_t(vk_hash::Fnv1a64(&k, sizeof(VK_PipelineKey)));
    }
};

// ---------------------------------------------------------------------------
// Everything a build needs that is not part of the identity: the reflected VS inputs (the module handle in the key cannot be
// queried for them, the reflection module is destroyed at load) and the pass constant table, where the descriptor set layout
// comes from.
// ---------------------------------------------------------------------------
struct VK_PipelineBuildInfo
{
    const xr_vector<VK_VertexInput>* vs_inputs = nullptr;
    //	The declaration's elements, which the key carries only as an identity uid. Kept apart so the builder never dereferences a
    //	key field: the key answers "same pipeline?", and only the miss path needs the contents.
    const D3DVERTEXELEMENT9* d3d_elements = nullptr;
    //	Only for messages: an unfed vertex input or a rebuilt pipeline is unactionable without knowing which shader it was, and
    //	these failures produce no validation message to cross-reference.
    LPCSTR debug_name = nullptr;
    //	The VS and PS file names separately: debug_name keeps only one of them, and a stage-interface VUID (e.g. 08743) is a
    //	property of the pair.
    LPCSTR vs_name = nullptr;
    LPCSTR ps_name = nullptr;
    const R_constant_table* ctable = nullptr;
    VkShaderStageFlags stages = 0;
    //	True on a build issued by the prewarm (level load or per-model), which the post-prewarm census excludes: those builds
    //	are the ones the prewarm exists to take off the render thread.
    bool warm = false;
};

// Allocated-set fallback for the per-draw set. The "Set0" names mean the
// per-draw set, which is set 1 of a graphics pipeline layout (set 0 holds the
// canonical samplers) and set 0 of a compute one (vkConstantTable.h, R5_SET_*).
// A shader whose per-draw descriptor count exceeds maxPushDescriptors cannot use a
// push descriptor layout, so its set is a normal layout and each draw/dispatch
// takes a set from the current frame slot's resettable pools
// (VK_FrameLoop::AllocSet0). This is the per-layout description those pools are
// sized from: the layout and how many descriptors of each type ONE set needs
// (non-zero types only). Owned by the pipeline manager's layout cache; the
// pointer in VK_PipelineManager::Entry is weak with the layout's lifetime. Never
// built for a push layout.
constexpr u32 R5_SET0_MAX_DESC_TYPES = 11; // VK_DESCRIPTOR_TYPE_SAMPLER..INPUT_ATTACHMENT
struct VK_Set0Layout
{
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorPoolSize per_set[R5_SET0_MAX_DESC_TYPES] = {};
    u32 per_set_count = 0;
};

//	C4324: the counters below are cache-line aligned on purpose, which pads the class.
#pragma warning(push)
#pragma warning(disable : 4324)
class VK_PipelineManager
{
public:
    struct Entry
    {
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE; // weak: owned by m_sig_layouts
        //	The constant table's resolved resource slots, weak like the layout and with the same lifetime. They live in m_layouts,
        //	whose element addresses are stable (node-based map) until Invalidate clears it, which only happens with the device idle.
        const xr_vector<VK_SamplerBind>* samplers = nullptr;
        //	The table's buffer resources, same lifetime as `samplers`. Never null for a built entry (graphics or compute); empty when
        //	the table declares none. Declared in the layout, so every one needs a descriptor written at draw/dispatch.
        const xr_vector<VK_BufferBind>* buffers = nullptr;
        //	The sampler names this graphics layout serves from the canonical set 0 instead of the per-draw set (binding = the canonical
        //	binding), same lifetime as `samplers`. Never null for a graphics entry, always null for a compute one. Not read to draw (the
        //	canonical set carries no per-draw writes), only by the debug audit that compares each against the state's sampler.
        const xr_vector<VK_SamplerBind>* canon_samplers = nullptr;
        //	Non-null only when this layout's per-draw set (R5_SET_GRAPHICS_DRAW on a graphics layout, R5_SET_COMPUTE_DRAW on a compute
        //	one; "Set 0" in the names below) is a normal (non-push) set layout, i.e. the shader declares more per-draw bindings than
        //	HWVK.max_push_descriptors: the draw/dispatch must take a set from VK_FrameLoop::AllocSet0(*set0), write it with
        //	vkUpdateDescriptorSets and bind it at that set index with vkCmdBindDescriptorSets instead of vkCmdPushDescriptorSet. Null =
        //	push layout, the zero-allocation path. Weak, same lifetime as `samplers`.
        const VK_Set0Layout* set0 = nullptr;
        //	The vertex shader reads VertexIndex (HLSL SV_VertexID), which the draw path then has to number as D3D does
        //	(R5_DrawPrep::FoldVertexBase). FALSE for a compute entry.
        bool vs_reads_vertex_index = false;
    };

    //	Cached lookup; builds on miss. VK_NULL_HANDLE on build failure, which is logged once per key. Thread-safe and single-flight
    //	per key: a thread that misses a key another thread is building waits for that build and takes its result instead of
    //	compiling a second copy. The wait holds no manager lock (only the shared side of the build gate, like the build it waits
    //	for). If that build was discarded (a module of the key was purged or the layout table cleared meanwhile) the waiter looks
    //	the key up again from scratch, so it never sees the stale result.
    Entry GetGraphics(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info);

    // Compute has no rasterizer/blend/vertex-input state and no attachment formats to key on, so the module's identity
    // (VK_HW::ModuleUid, never the recyclable handle) alone keys it. Same disk cache, same miss/build/insert shape as GetGraphics.
    Entry GetCompute(VkShaderModule cs, const R_constant_table* ctable);

    // Retires every cached pipeline built from the module with this VK_HW::ModuleUid, so nothing keeps naming a destroyed module.
    // Called by VK_HW when a module is destroyed or its handle value is handed out again. The VkPipelines are not destroyed here
    // (the module may be destroyed while frames that bind its pipelines are in flight) but parked and freed by
    // Invalidate()/OnDeviceReset()/Destroy(), which run with the device idle.
    void PurgeModule(u64 module_uid);

    // Bumped by every path that retires pipelines or the objects they name: PurgeModule (a module destroyed, or its handle value
    // handed out again), Invalidate (level unload), OnDeviceReset and Destroy. A caller-side memo that holds a VK_PipelineKey, an
    // Entry or a raw VkPipeline compares this against the value it last saw and drops all three on a mismatch: the raw
    // VkShaderModule handles in the key are recyclable, so a key match alone does not prove the entry still describes live objects.
    u64 PurgeEpoch() const
    {
        return m_purge_epoch.load(std::memory_order_acquire);
    }

    // Exclusive side of the build gate. A pipeline create (GetGraphics / GetCompute, from the module-identity read through the
    // driver call) runs without m_guard and holds the shared side, because a VkShaderModule may not be destroyed while a create
    // that names it executes (VUID-vkDestroyShaderModule-module-00697). With `wait`, the returned lock owns the gate once every
    // create in flight has returned; without it, owns_lock() is false while one runs and the caller retries at its next safe
    // point. VK_HW::FlushRetiredShaderModules is the only caller.
    std::unique_lock<std::shared_mutex> LockBuildGate(bool wait);

    void Destroy();

    // Drop every pipeline and layout but keep the VkPipelineCache. For level unload: the level's shader modules and constant
    // tables are going.
    void Invalidate();

    // Device reset: the device, the layouts and the surviving shader modules stay, and a key holds the attachment formats and
    // the declaration's identity, so the cached pipelines stay right. Saves the VkPipelineCache, destroys the pipelines of the
    // modules purged so far and moves the purge epoch, so caller-side memos are dropped as after Invalidate(). The device is
    // idle.
    void OnDeviceReset();

    // VkPipelineCache disk round-trip: the Vulkan warm start. The file name carries vendor / device / pipelineCacheUUID. The size,
    // version and UUID in the blob's header are checked before vkCreatePipelineCache, so a stale or foreign blob is a cold start.
    // The file read runs outside m_guard.
    void LoadDiskCache();
    // Writes the cache file through a temp file and an atomic rename, so a kill mid-write keeps the previous file. A no-op when
    // the file already holds everything the cache does (m_cache_changes). Called from Destroy(), Invalidate() (level unload),
    // OnDeviceReset() and by CRender::PrewarmPipelines' caller once the warm-up is done.
    void SaveDiskCache();

    //	The counters below are bumped by whichever thread takes a lookup (prewarm workers included).
    alignas(64) std::atomic<u32> builds{0};
    std::atomic<u32> hits{0};
    std::atomic<u32> failures{0};
    //	Every GetGraphics call that found neither the key in the cache nor a build of it in flight, counted before its build
    //	attempt. Only a thread that goes on to build counts a miss: one that finds the key being built waits, then counts a hit (or
    //	re-misses if that build was discarded), so every miss ends in exactly one of builds / failures, an OOM-backoff failure, or a
    //	discarded (purged) build.
    //	`builds`/`failures` are also written by GetCompute (its own Build call, same two counters), so the sum compares against
    //	misses only in a window with no concurrent GetCompute caller. Read directly, like builds/hits/failures.
    std::atomic<u32> misses{0};

    //	VkPipelineCreationFeedback telemetry (core 1.3; counted only on a 1.3+ device, graphics and compute creates alike): creates
    //	for which the driver returned a valid feedback, and how many of those the VkPipelineCache served
    //	(APPLICATION_PIPELINE_CACHE_HIT). Cache reuse is feedback_cache_hits / feedback_valid; a zero feedback_valid means "no
    //	signal", not "no hits".
    std::atomic<u32> feedback_valid{0};
    std::atomic<u32> feedback_cache_hits{0};
    //	PSO-miss classification of graphics builds that succeeded: a state miss is a pipeline whose stage set (modules, layout,
    //	patched or not) was already built under other fixed-function state; a new stage set is the first build of its shaders. Both
    //	are cumulative and printed by Invalidate().
    std::atomic<u32> pso_state_misses{0};
    std::atomic<u32> pso_new_stage_sets{0};

    //	Census of the pipeline builds that reach the render thread after the prewarm: what a draw builds when it misses.
    //	Counted only while armed (level prewarm done, see ArmCensus), on the engine thread, for builds that are not
    //	VK_PipelineBuildInfo::warm. A sample is the whole miss path: first-touch disk-cache load and layout creation, plus
    //	Build (fragment patching, vertex layout, the driver compile). Cumulative; Invalidate() prints it. Relaxed atomics, bumped
    //	once per miss, never per draw.
    struct PsoCensus
    {
        //	<1, <2, <4, <8, <16, >=16 ms of the whole miss path.
        static constexpr u32 kBuckets = 6;
        //	[state miss (stage set built before) / new stage set][driver cache miss / hit][duration bucket]. A create with no
        //	valid VkPipelineCreationFeedback counts as a cache miss.
        std::atomic<u32> n[2][2][kBuckets]{};
        //	Microseconds summed over the counted builds: the whole miss path, then its three parts. `driver_us` is the driver's
        //	own creation-feedback duration (the measured create call when the driver gave none); `patch_us` is Build up to the
        //	driver call (fragment patching, vertex layout, create-info assembly); `layout_us` includes the first-touch disk-cache load.
        std::atomic<u64> sum_us{0};
        std::atomic<u64> layout_us{0};
        std::atomic<u64> patch_us{0};
        std::atomic<u64> driver_us{0};
        std::atomic<u64> max_us{0};
        //	Builds that were not counted: off the engine thread or `warm` (worker_builds), and engine-thread non-warm builds
        //	before ArmCensus(true) or after it was disarmed (unarmed_builds).
        std::atomic<u32> worker_builds{0};
        std::atomic<u32> unarmed_builds{0};
        //	Spike lines printed (capped).
        std::atomic<u32> spike_lines{0};
        //	Draws that waited for a build a worker had already started, and for how long in total and at most. Not part of the
        //	counts above: the draw built nothing.
        std::atomic<u32> waits{0};
        std::atomic<u64> wait_us{0};
        std::atomic<u64> wait_max_us{0};
    };
    PsoCensus census;
    //	Starts / stops counting into `census`. The loader arms it once the level's prewarm has run and disarms it at level unload.
    void ArmCensus(bool on)
    {
        m_census_armed.store(on, std::memory_order_relaxed);
    }

    //	Layout dedupe telemetry: constant-table layout entries built vs distinct descriptor signatures (VkDescriptorSetLayout +
    //	VkPipelineLayout pairs) they collapsed to. tables >> sigs means the dedupe works: every table with an equal binding
    //	signature shares one pipeline layout, so a pipeline switch between them does not change layout.
    std::atomic<u32> layout_tables{0};
    std::atomic<u32> layout_sigs{0};

private:
    //	Canonical identity of one descriptor-set layout: exactly what Vulkan's "identically defined" compatibility rule looks at,
    //	and nothing about the constant table it was derived from. No binding has immutable samplers and all carry the same stage
    //	mask (ALL_GRAPHICS for a graphics layout, COMPUTE for a compute one), so (binding, count, type) per binding plus the
    //	graphics/compute split is the whole definition. `bindings` is sorted ascending, each element
    //	(binding << 32) | (descriptorCount << 16) | VkDescriptorType.
    struct SigKey
    {
        bool graphics = false;
        xr_vector<u64> bindings;
        bool operator==(const SigKey& o) const
        {
            return graphics == o.graphics && bindings == o.bindings;
        }
    };
    struct SigKeyHash
    {
        size_t operator()(const SigKey& k) const noexcept
        {
            u64 h = k.graphics ? 0x9E3779B97F4A7C15ull : 0xC2B2AE3D27D4EB4Full;
            for (u64 b : k.bindings)
                h = vk_hash::Fnv1a64Word(h, b + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2));
            return size_t(h);
        }
    };
    //	The Vulkan objects of one signature, shared by every constant table that reduces to it. Owned by m_sig_layouts (node-based:
    //	addresses stable until Invalidate, same lifetime rule as m_layouts).
    struct SigLayout
    {
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
        //	Set-0 allocation shape; set_layout is its `layout`. Only filled for a non-push Set 0 (see Entry::set0), else empty.
        VK_Set0Layout set0;
        bool set0_allocated = false;
    };

    struct LayoutEntry
    {
        //	The shared layout objects for this table's binding signature. Never null for an entry GetLayoutEntry returns.
        const SigLayout* sig = nullptr;
        //	Built by the same walk that builds the set layout: the draw path needs the slots the layout declares, and the two must agree.
        xr_vector<VK_SamplerBind> samplers;
        //	Buffer resources, one per distinct binding; see VK_BufferBind.
        xr_vector<VK_BufferBind> buffer_binds;
        //	The canonical sampler names this table declares, resolved by the same walk; graphics layouts only (Entry::canon_samplers).
        xr_vector<VK_SamplerBind> canon_samplers;
    };

    //	Everything derived once per constant table, the descriptor set layout wrapped in a pipeline layout included. The per-draw
    //	set (vkSpvSetRemap.h, R5_SET_*) is VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR (unless the table declares more
    //	than HWVK.max_push_descriptors bindings: then a normal layout, see Entry::set0), with bindings taken from reflection by name
    //	(register-shift numbering in vkConstantTable.h), minus the canonical samplers of a graphics layout. Every graphics layout
    //	carries SamplerCacheVK.CanonLayout() as set 0 and the per-draw set at R5_SET_GRAPHICS_DRAW (set 1); a compute layout is the
    //	per-draw set alone, at 0. Layouts are shared by binding signature (GetSigLayout). The draw path reaches the sampler list
    //	through the Entry GetGraphics returns. nullptr if the layout could not be built, with the refusing create's result in
    //	`out_result` (left alone otherwise). Takes m_guard.
    const LayoutEntry* GetLayoutEntry(const R_constant_table* ctable, VkShaderStageFlags stages, VkResult& out_result);

    //	Everything one graphics create reads, assembled by Prepare and then consumed by CreateMonolithic: the stage list (with the
    //	patched fragment words or module), the vertex input, every fixed-function struct and the dynamic-state list. The create
    //	infos point into this object, so it is pinned: neither copied nor moved.
    struct PsoPlan
    {
        PsoPlan() = default;
        PsoPlan(const PsoPlan&) = delete;
        PsoPlan& operator=(const PsoPlan&) = delete;
        ~PsoPlan();

        //	The steps of Prepare, in call order. Each fills its own members; the pointers they set target this object,
        //	the key or static data. FALSE: the key cannot be built, already reported.
        void AddStage(VkShaderModule m, VkShaderStageFlagBits s, const void* next = nullptr);
        void AddPreRasterStages(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info);
        void AddFragmentStage(const VK_PipelineKey& key);
        bool SetVertexInput(const VK_PipelineBuildInfo& info);
        bool SetTopology(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info);
        void SetRasterAndDepthState(const VK_PipelineKey& key);
        void SetBlendState(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info);
        void SetDynamicState();
        void SetRenderingFormats(const VK_PipelineKey& key);
        void SetCreateInfo(const VK_PipelineKey& key, VkPipelineLayout layout);

        //	CPU::QPC() at Prepare entry: the census' "patch" part is this to the driver call.
        u64 t_start = 0;
        VkPipelineShaderStageCreateInfo stages[5]{};
        u32 stage_count = 0;
        //	Index of the fragment stage in `stages`; stage_count when there is none.
        u32 ps_stage_index = 0;
        //	The patched fragment stage, as inline words (maintenance5) or as a throwaway module this plan owns.
        xr_vector<u32> ps_inline_words;
        VkShaderModuleCreateInfo ps_inline_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        VkShaderModule ps_filled = VK_NULL_HANDLE;
        bool ps_inline = false;
        bool ps_patched = false;
        bool depth_only_no_discard = false;
        bool producer_is_ds_gs = false;
        bool rate_writes = false;
        const char* producer_stage = "VS";
        //	Locations the patched stage zero-fills, and a digest of the Locations it moved (0 = none).
        u32 ps_filled_locations = 0;
        u64 ps_retarget_digest = 0;

        xr_vector<VkVertexInputBindingDescription> vi_bindings;
        xr_vector<VkVertexInputAttributeDescription> vi_attribs;
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        VkPipelineTessellationStateCreateInfo tess{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        VkPipelineColorBlendAttachmentState blend[4]{};
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        VkPipelineFragmentShadingRateStateCreateInfoKHR shading_rate{
            VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};

        //	Core 1.3 creation feedback of the monolithic create (chained only when want_feedback).
        bool want_feedback = false;
        VkPipelineCreationFeedback feedback{};
        VkPipelineCreationFeedback stage_feedback[5]{};
        VkPipelineCreationFeedbackCreateInfo feedback_ci{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
        //	The monolithic create info.
        VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    };

    //	What Build measured and classified, for the census. Meaningful only when Build returned a pipeline.
    struct BuildReport
    {
        u64 prep_ticks = 0;      // Build entry to the driver call: patching, vertex layout, create-info assembly
        u64 create_ticks = 0;    // wall time of the driver create call(s)
        u64 driver_us = 0;       // creation-feedback duration, else create_ticks in microseconds
        bool cache_hit = false;  // the driver reported a VkPipelineCache hit
        bool state_miss = false; // the stage set was built before under other state
        bool ps_patched = false;
        u32 filled_locations = 0;
    };
    //	out_result, when given, receives the vkCreate*Pipelines result (VK_SUCCESS for a failure that never reached the driver), so
    //	a caller can tell an out-of-memory null pipeline, which is worth retrying, from a permanent one. out_report, when given,
    //	receives the census measurements.
    VkPipeline Build(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info,
                     VkPipelineLayout layout, VkResult* out_result = nullptr, BuildReport* out_report = nullptr);
    //	The two halves of Build. Prepare assembles `plan` (false = the key cannot be built, already reported); CreateMonolithic
    //	creates the pipeline from it with m_pipeline_cache and files the stage set (NoteBuilt).
    bool Prepare(PsoPlan& plan, const VK_PipelineKey& key, const VK_PipelineBuildInfo& info, VkPipelineLayout layout);
    VkPipeline CreateMonolithic(PsoPlan& plan, const VK_PipelineKey& key, const VK_PipelineBuildInfo& info,
                                VkPipelineLayout layout, VkResult* out_result, BuildReport* out_report);
    //	Files the stage set of a pipeline that just built and logs its interface patching; true = state miss.
    bool NoteBuilt(const PsoPlan& plan, const VK_PipelineKey& key, const VK_PipelineBuildInfo& info, VkPipelineLayout layout);
    //	Files one miss under `census` (counted, or tallied as a worker / unarmed build) and prints a spike line for a slow counted
    //	one. Called by GetGraphics once its Build returned a pipeline; the tick counts are CPU::QPC() deltas.
    void NoteCensus(const VK_PipelineKey& key, const VK_PipelineBuildInfo& info, const BuildReport& report,
                    u64 layout_ticks, u64 total_ticks);
    std::atomic<bool> m_census_armed{false};
    VkPipeline BuildCompute(VkShaderModule cs, VkPipelineLayout layout, VkResult* out_result = nullptr);
    //	Folds one successful create's VkPipelineCreationFeedback into the counters above and into m_cache_changes; true when it was
    //	valid and reported a pipeline-cache hit. Called for every successful create into m_pipeline_cache. A create without
    //	feedback passes a zeroed one, which reads as "not valid".
    bool NoteCreationFeedback(const VkPipelineCreationFeedback& fb);

    //	True when a pipeline built without m_guard from the module identities `ids` (zeros ignored) may still be published:
    //	nothing cleared the layout table meanwhile (m_reset_epoch) and none of those modules was purged since the miss
    //	(m_recent_purges). `purge_epoch`/`reset_epoch` are the values read before the module identities were. Caller holds m_guard.
    bool BuildStillValid(const u64* ids, u32 count, u64 purge_epoch, u64 reset_epoch) const;

    //	Decides what becomes of a finished build (`result` is the failed create's, layouts included). True: publish `entry`. False:
    //	cache nothing and hand `entry` back, emptied (its pipeline destroyed) when the build went stale, or with its null pipeline
    //	after an out-of-memory failure, which arms the retry backoff. Caller holds m_guard.
    bool SettleBuild(Entry& entry, VkResult result, const u64* ids, u32 count, u64 purge_epoch, u64 reset_epoch);

    //	Layout cache identity. The table pointer alone is not an identity: a table lives inside its SVS/SPS/... or is a pass-merged
    //	heap object, and a freed one's address is reused by the next table, which would then get the previous table's descriptor
    //	set layout and sampler list. `generation` is a 64-bit content fingerprint of exactly what GetLayoutEntry reads from the
    //	table (r5_ctable_generation, vkPipeline.cpp): two parses of the same address that differ in any binding differ in it.
    //	`stages` separates entries per stage mask. The set layout itself depends only on whether the mask is compute (every binding
    //	carries the full stage class), so two graphics masks of one table get two entries that share one SigLayout. Push vs normal
    //	Set 0 needs no field of its own: it is a pure function of the descriptor count against the fixed device limit
    //	(SigLayout::set0_allocated).
    struct LayoutKey
    {
        const R_constant_table* table;
        u64 generation;
        VkShaderStageFlags stages;
        bool operator==(const LayoutKey& o) const
        {
            return table == o.table && generation == o.generation && stages == o.stages;
        }
    };
    struct LayoutKeyHash
    {
        size_t operator()(const LayoutKey& k) const noexcept
        {
            u64 h = u64(uintptr_t(k.table)) * 0x9E3779B97F4A7C15ull;
            h ^= k.generation + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
            h ^= u64(k.stages) * 0xC2B2AE3D27D4EB4Full;
            return size_t(h);
        }
    };

    //	Inserts under m_guard (caller holds it) and records the key under each module identity it names, so PurgeModule can find it
    //	without a scan.
    void CacheInsert(const VK_PipelineKey& key, const Entry& entry);

    xr_unordered_map<VK_PipelineKey, Entry, VK_PipelineKeyHash> m_cache;
    //	Keys a GetGraphics call is building right now (stamped keys, same identity as m_cache). Guarded by m_guard; the builder
    //	erases its key and wakes m_inflight_cv on every way out of the build, publishing or not. Teardown needs no special case:
    //	Invalidate/Destroy take m_build_gate exclusively, and every builder and waiter holds its shared side until it returns, so
    //	the set is empty whenever the gate is held.
    xr_unordered_set<VK_PipelineKey, VK_PipelineKeyHash> m_inflight;
    std::condition_variable_any m_inflight_cv;
    //	module uid -> the m_cache keys that name it. May hold a key a sibling module's purge already erased; erasing an absent key
    //	is a no-op. A purged key is not re-inserted by a build that ran across the purge: GetGraphics checks BuildStillValid before
    //	CacheInsert and destroys that pipeline.
    xr_unordered_map<u64, xr_vector<VK_PipelineKey>> m_keys_by_module;
    xr_unordered_map<u64, Entry> m_compute_cache; // key: module uid (VK_HW::ModuleUid, never 0)
    //	Stage-set hashes of every graphics pipeline built since the last Invalidate (r5_stage_set_hash). m_stage_set_guard is a
    //	leaf: nothing is acquired while it is held, so it takes no place in the m_build_gate order. Cleared with m_cache.
    xr_unordered_set<u64> m_stage_sets;
    xrCriticalSection m_stage_set_guard;
    //	Inserts a built pipeline's stage-set hash; true = already present (state miss). Bumps the matching pso_* counter.
    bool NoteStageSet(u64 stage_set_hash);
    //	Pipelines of purged modules, destroyed by Invalidate() or OnDeviceReset() (device idle).
    xr_vector<VkPipeline> m_retired_pipelines;
    //	Both with m_guard held. DestroyRetired needs the device idle.
    void DestroyRetired();
    //	`module_uid` is the one module the bump retired, 0 when it retired no single one.
    void BumpPurgeEpoch(u64 module_uid);

    //	See PurgeEpoch(). Written under m_guard, read lock-free on the draw path.
    std::atomic<u64> m_purge_epoch{0};
    //	See LockBuildGate(). Shared-held by BuildScope for one create (GetGraphics also holds it while it waits for another
    //	thread's create of the same key).
    //	Lock order (outermost first):
    //	  m_build_gate -> { VK_HW::m_module_records_guard,
    //	                    m_guard (-> VK_SamplerCache::m_canon_guard),
    //	                    VK_HW::m_retired_modules_guard }
    //	The gate is shared for every build. It is held exclusively by Invalidate() (level unload, Destroy) and by
    //	the flush of retired shader modules (LockBuildGate: it waits when forced, else try-locks). The braced locks are
    //	siblings: none is held while another is taken. m_cache_rw, where used, precedes m_guard.
    std::shared_mutex m_build_gate;
    //	Bumped (under m_guard) only by Invalidate/Destroy: unlike m_purge_epoch it says "m_layouts was cleared", which makes a build
    //	that straddled it unpublishable (its Entry would point into the cleared layout table).
    std::atomic<u64> m_reset_epoch{0};
    //	The module uid retired by purge-epoch bump number N (slot N % size), 0 for a bump that retired no single module
    //	(Invalidate). Lets a build that straddled bumps tell "some other module died" from "mine did" without calling into VK_HW
    //	(see the lock order at m_build_gate). Written and read under m_guard only.
    enum
    {
        k_recent_purges = 64
    };
    u64 m_recent_purges[k_recent_purges] = {};
    //	Shared hold on m_build_gate for one create: from the module-identity read through the driver call. Only Invalidate() and a
    //	forced module flush wait for it.
    struct BuildScope
    {
        std::shared_lock<std::shared_mutex> hold;
        explicit BuildScope(std::shared_mutex& gate) : hold(gate)
        {
        }
        BuildScope(const BuildScope&) = delete;
        BuildScope& operator=(const BuildScope&) = delete;
    };
    xr_unordered_map<LayoutKey, LayoutEntry, LayoutKeyHash> m_layouts;
    //	Descriptor signature -> shared layout objects (SigKey). Cleared with m_layouts by Invalidate (device idle).
    xr_unordered_map<SigKey, SigLayout, SigKeyHash> m_sig_layouts;
    //	Finds or creates the layouts for one signature. `bindings` is the table's binding list, already sorted and carrying the
    //	layout's stage flags. nullptr when the set layout or pipeline layout cannot be built, or the allocated-set fallback cannot
    //	hold the signature (logged). `out_result` receives the result of a refusing driver create. Caller holds m_guard.
    const SigLayout* GetSigLayout(const xr_vector<VkDescriptorSetLayoutBinding>& bindings, bool graphics,
                                  VkResult& out_result);
    //	Created once by LoadDiskCache() (serialised by its own mutex, not m_guard) and destroyed by Destroy(); read lock-free by
    //	worker-thread builds and the first-touch null checks, hence atomic.
    std::atomic<VkPipelineCache> m_pipeline_cache{VK_NULL_HANDLE};
    //	Keeps m_pipeline_cache alive for SaveDiskCache's vkGetPipelineCacheData, which runs outside m_guard: shared there, unique in
    //	Destroy() around vkDestroyPipelineCache.
    std::shared_mutex m_cache_rw;
    //	What m_pipeline_cache may hold and the cache file does not: raised once per successful create that did not report a
    //	pipeline-cache hit, and once when the cache was created without a usable file. Not derived from `builds` and
    //	`feedback_cache_hits`: a pipeline discarded after its create counts as a hit but never as a build. Raised after the create
    //	with release and read with acquire, so a value read before the blob counts only creates the blob contains.
    std::atomic<u32> m_cache_changes{0};
    //	m_cache_changes at the last successful pipeline.cache write; SaveDiskCache skips the write while it is unchanged. Under
    //	m_guard.
    u32 m_saved_cache_changes = 0;
    //	GetTickCount64() before which a miss is not built: an OOM failure is not memoised, and retrying a driver compile on every
    //	draw of the same pipeline would turn memory pressure into a stall.
    ULONGLONG m_oom_retry_after_ms = 0;
    xrCriticalSection m_guard;
};
#pragma warning(pop)

extern VK_PipelineManager PipelineManagerVK;
