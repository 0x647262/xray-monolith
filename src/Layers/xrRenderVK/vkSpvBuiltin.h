// vkSpvBuiltin.h : which built-ins a SPIR-V module declares.
//
// Pure word functions with no engine, Vulkan or xrCore dependency: the engine (VK_HW::CreateShaderModule) and the
// offline shader validator (--selftest) include the same code.
//
// Not hashed into the shader-cache key: nothing here changes a module.

#pragma once

#include <cstddef>
#include <cstdint>

namespace r5_spv_builtin
{
    constexpr size_t k_header_words = 5; // magic, version, generator, bound, schema
    constexpr uint32_t k_op_decorate = 71, k_op_member_decorate = 72;
    constexpr uint32_t k_decoration_builtin = 11;
    constexpr uint32_t k_none = ~0u;
    constexpr uint32_t k_vertex_index = 42; // HLSL SV_VertexID
} // namespace r5_spv_builtin

// The built-in that the instruction at `w` decorates a variable or a struct member with, else k_none. `available` is
// the number of words the module holds from `w` on (at least 1): a truncated instruction is not read past.
inline uint32_t r5_spirv_decorated_builtin(const uint32_t* w, size_t available)
{
    using namespace r5_spv_builtin;
    const uint32_t op = w[0] & 0xFFFFu;
    // OpDecorate <target> BuiltIn <builtin>; OpMemberDecorate <struct> <member> BuiltIn <builtin>, which is what DXC
    // emits for a built-in inside a stage-output struct
    const size_t decoration = (k_op_decorate == op) ? 2 : (k_op_member_decorate == op) ? 3
                                                                                       : 0;
    const size_t length = w[0] >> 16;
    const size_t end = length < available ? length : available;
    if (0 == decoration || decoration + 1 >= end || k_decoration_builtin != w[decoration])
        return k_none;
    return w[decoration + 1];
}

inline bool r5_spirv_declares_builtin(const uint32_t* words, size_t count, uint32_t builtin)
{
    for (size_t i = r5_spv_builtin::k_header_words; i < count;)
    {
        const uint32_t length = words[i] >> 16;
        if (0 == length)
            break; // malformed stream: stop rather than loop forever
        if (builtin == r5_spirv_decorated_builtin(words + i, count - i))
            return true;
        i += length;
    }
    return false;
}
