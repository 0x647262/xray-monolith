// vkSpvSetRemap.h : the graphics descriptor-set numbering and the SPIR-V word pass that applies it.
//
// Pure word functions with no engine, Vulkan or xrCore dependency: the engine (VK_ConstantTable::RemapGraphicsSets)
// and the offline shader validator (--selftest) include the same code, so the layout builder and the module remap
// cannot disagree about which resources a set holds.
//
// Not hashed into the shader-cache key: the cached SPIR-V is the compiler's output, and this pass only rewrites the
// copy handed to vkCreateShaderModule.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

// Descriptor set numbering of a pipeline layout.
//   graphics: set 0 = the canonical samplers (bound once per command buffer, identical in every graphics layout);
//             set 1 = the per-draw set: everything else (a push descriptor set, or an allocated one past
//                     maxPushDescriptors bindings).
//   compute:  set 0 = the per-draw set; no canonical samplers, no remap.
// DXC's -fvk-*-shift flags cannot produce this numbering ("N M" shifts registers of HLSL space M, and no X-Ray shader
// declares a space, so M = 1 matches nothing), so the module is rewritten after the compiler.
static constexpr uint32_t R5_SET_GRAPHICS_CANON = 0;
static constexpr uint32_t R5_SET_GRAPHICS_DRAW = 1;
static constexpr uint32_t R5_SET_COMPUTE_DRAW = 0;

//	Storage for one draw's / dispatch's per-draw set writes. 64 slots for at most maxPushDescriptors (32 on the desktop
//	vendors) actual writes on the push path. It is also the hard ceiling of the allocated-set fallback: the draw path
//	assembles into arrays this size, so a wider layout could never be fully written and GetSigLayout refuses to build it.
static constexpr uint32_t R5_MaxDescriptorWrites = 64;

// The samplers whose state no shader path can change: smp_nofilter / smp_rtlinear, CLAMP on every axis. They keep
// (set 0, binding = index here). Every other sampler is pushed per draw. vkSamplerCache.cpp builds the matching state.
static constexpr uint32_t R5_SPV_CANON_SAMPLER_COUNT = 2;
static constexpr const char* const R5_SPV_CANON_SAMPLER_NAMES[R5_SPV_CANON_SAMPLER_COUNT] = {"smp_nofilter",
                                                                                             "smp_rtlinear"};

// Outcome of r5_spv_remap_graphics_sets.
enum R5_SetRemap
{
    R5_SETREMAP_NONE,   // nothing to move (no resources, or a compute module): use the input as is
    R5_SETREMAP_DONE,   // the rewritten module is in `out`
    R5_SETREMAP_FAILED, // the module could not be rewritten and must not be created
};

namespace r5_spv
{
    constexpr uint32_t k_magic = 0x07230203u;
    constexpr size_t k_header_words = 5; // magic, version, generator, bound, schema
    constexpr uint32_t k_op_name = 5, k_op_entry_point = 15, k_op_decorate = 71;
    constexpr uint32_t k_dec_binding = 33, k_dec_descriptor_set = 34;
    constexpr uint32_t k_model_compute = 5;
} // namespace r5_spv

// Rewrites a graphics-stage module to the graphics set numbering above, on a copy of the words in `out`: a sampler
// variable whose name is in the canonical table keeps set 0 and takes its table index as binding; every other
// (set 0, register-window binding) resource becomes (R5_SET_GRAPHICS_DRAW, same binding).
//
// Pure word patching, no reflection parse: every X-Ray resource DXC emits is a global OpVariable decorated
// `DescriptorSet 0` and `Binding b` (the stage windows in vkBindingLayout.h), named by an OpName. Decorations are
// patched in place (same word count, so the id bound and every other instruction stay valid); a decoration naming
// another set (HLSL `space N`, which no corpus shader declares) is left alone. Compute modules are never touched: a
// compute pipeline layout has one set.
//
// `Vec` is any vector of uint32_t (std::vector, xr_vector).
template <class Vec>
R5_SetRemap r5_spv_remap_graphics_sets(const void* spvData, size_t spvSize, Vec& out)
{
    using namespace r5_spv;

    if (!spvData || spvSize < 20)
        return R5_SETREMAP_NONE;
    const uint32_t* words = static_cast<const uint32_t*>(spvData);
    const size_t count = spvSize / sizeof(uint32_t);
    if (k_magic != words[0])
        return R5_SETREMAP_FAILED;

    //	Pass 1: the execution model (compute never takes part: the layout builder gives a compute layout its one set
    //	at 0) and the ids of the canonical samplers. The passes are independent walks, so the OpName / OpDecorate
    //	order is not relied on.
    uint32_t canon_ids[R5_SPV_CANON_SAMPLER_COUNT] = {};
    for (size_t i = k_header_words; i < count;)
    {
        const uint32_t op = words[i] & 0xFFFFu;
        const uint32_t n = words[i] >> 16;
        if (0 == n || n > count - i)
            return R5_SETREMAP_FAILED; // malformed stream: refuse rather than guess
        if (k_op_entry_point == op && n >= 2)
        {
            if (k_model_compute == words[i + 1])
                return R5_SETREMAP_NONE;
        }
        else if (k_op_name == op && n >= 3)
        {
            //	OpName <target> <literal string>: NUL-terminated, word padded.
            const char* str = reinterpret_cast<const char*>(words + i + 2);
            const size_t max_len = size_t(n - 2) * sizeof(uint32_t);
            for (uint32_t c = 0; c < R5_SPV_CANON_SAMPLER_COUNT; ++c)
            {
                const char* name = R5_SPV_CANON_SAMPLER_NAMES[c];
                const size_t len = strlen(name);
                if (len < max_len && 0 == memcmp(str, name, len + 1))
                    canon_ids[c] = words[i + 1];
            }
        }
        i += n;
    }

    //	Pass 2: patch a copy.
    bool patched = false;
    for (size_t i = k_header_words; i < count;)
    {
        const uint32_t op = words[i] & 0xFFFFu;
        const uint32_t n = words[i] >> 16;
        if (k_op_decorate == op && n >= 4)
        {
            const uint32_t target = words[i + 1];
            const uint32_t decoration = words[i + 2];
            int canon = -1;
            for (uint32_t c = 0; c < R5_SPV_CANON_SAMPLER_COUNT; ++c)
                if (canon_ids[c] && canon_ids[c] == target)
                    canon = int(c);

            if (k_dec_descriptor_set == decoration && 0 == words[i + 3])
            {
                if (canon < 0)
                {
                    if (!patched)
                        out.assign(words, words + count);
                    out[i + 3] = R5_SET_GRAPHICS_DRAW;
                    patched = true;
                }
            }
            else if (k_dec_binding == decoration && canon >= 0 && uint32_t(canon) != words[i + 3])
            {
                if (!patched)
                    out.assign(words, words + count);
                out[i + 3] = uint32_t(canon);
                patched = true;
            }
        }
        i += n;
    }
    return patched ? R5_SETREMAP_DONE : R5_SETREMAP_NONE;
}
