// vkSpvTablePad.h : keeps small constant lookup tables away from a driver bug in AMD's LLPC shader compiler.
//
// `static const float t[4]` read with a computed index becomes a constant the compiler places in memory. LLVM gives a
// constant of 4, 8, 16 or 32 bytes a section for its size (.rodata.cst16), an integer array whose only zero is its last
// element a string section (.rodata.str4.16), and the rest .rodata. A pipeline LLPC compiles whole is correct. When it
// already has one or both halves in its cache, it merges two ELFs, gives every section symbol of the pixel shader the
// name "_cached" and looks them up by name. A shader with constants in two sections then addresses both from the same
// one, so a table reads another table's values. Seen on an RX 9070 XT with driver 26.11.2.
//
// Unused elements at the end move either kind of table to .rodata. That cures a shader whose other constants are there
// too, not one that keeps a second section from a shape this pass does not reach.
//
// Pure word functions with no engine, Vulkan or xrCore dependency: the engine (VK_HW::CreateShaderModule) and the
// offline shader validator (--selftest) include the same code.
//
// Not hashed into the shader-cache key: the cached SPIR-V is the compiler's output, and this pass only rewrites the
// copy handed to vkCreateShaderModule.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace r5_spv_table
{
    constexpr uint32_t k_magic = 0x07230203u;
    constexpr size_t k_header_words = 5; // magic, version, generator, bound, schema
    constexpr uint32_t k_op_type_int = 21, k_op_type_float = 22, k_op_type_vector = 23, k_op_type_array = 28;
    constexpr uint32_t k_op_type_pointer = 32, k_op_constant = 43, k_op_constant_composite = 44, k_op_constant_null = 46;
    constexpr uint32_t k_op_function = 54, k_op_function_call = 57, k_op_variable = 59, k_op_load = 61, k_op_store = 62;
    constexpr uint32_t k_op_copy_memory = 63, k_op_copy_memory_sized = 64, k_op_access_chain = 65;
    constexpr uint32_t k_op_in_bounds_access_chain = 66, k_op_copy_object = 83;
    constexpr uint32_t k_storage_function = 7;
    constexpr uint32_t k_small_bytes = 32;         // the largest constant that gets a section for its size
    constexpr uint32_t k_max_members = 0xFFFF - 3; // the most an OpConstantComposite has room for

    struct Numeric
    {
        uint32_t id, components;
        bool integer;
    }; // a 32-bit scalar or a vector of them
    struct Constant
    {
        uint32_t id, type, value;
    }; // a one-word OpConstant, or a null scalar
    struct Array
    {
        uint32_t id, element, length_type, padded_length;
        bool string_only; // too long for a size section: a table only if it is a string
    };
    struct Pointer
    {
        uint32_t id;
        size_t array;
    };
    struct Table
    {
        uint32_t id;
        size_t array, at;
    }; // an OpConstantComposite at word `at`
    struct Local
    {
        uint32_t id;
        size_t array, at;       // the OpVariable at word `at`
        size_t store_at, table; // its only OpStore and what that writes; store_at 0 = none yet
        bool other_use;
    };

    template <class T>
    const T* find(const std::vector<T>& items, uint32_t id)
    {
        for (const T& item : items)
            if (item.id == id)
                return &item;
        return nullptr;
    }

    // What LLVM puts in a string section: the last member of the OpConstantComposite is zero and no other is.
    inline bool is_string(const std::vector<Constant>& constants, const uint32_t* composite)
    {
        const uint32_t last = (composite[0] >> 16) - 1;
        for (uint32_t k = 3; k <= last; ++k)
        {
            const Constant* c = find(constants, composite[k]);
            if ((c && 0 == c->value) != (k == last))
                return false;
        }
        return true;
    }
} // namespace r5_spv_table

// Rewrites `words` into `out`. It looks at function-local arrays of 32-bit scalars or vectors that one OpStore fills with
// a constant and that are never otherwise used as a whole; single elements may still be written. One that LLVM lays out
// in at most 32 bytes (a float3 takes 16) gets an array type longer than that, with its last element repeated. A longer
// integer array whose only zero is its last element gets one more zero, so it is no string. An index inside the original
// array reads what it read before. Four ids per table are added to the bound.
//
// Not reached: arrays filled element by element or by an initializer (DXC writes a store), matrices, structs, nested
// arrays, and arrays of bool, 16-bit or 64-bit elements.
// FALSE (out untouched) when there is no such table, the magic is wrong or an instruction length is broken.
//
// `Vec` is any vector of uint32_t (std::vector, xr_vector).
template <class Vec>
bool r5_spv_pad_small_tables(const uint32_t* words, size_t count, Vec& out)
{
    using namespace r5_spv_table;

    if (!words || count < k_header_words || k_magic != words[0])
        return false;

    std::vector<Numeric> numerics;
    std::vector<Constant> constants;
    std::vector<Array> arrays;
    std::vector<Pointer> pointers;
    std::vector<Table> tables;
    std::vector<Local> locals;
    size_t first_function = 0;

    for (size_t i = k_header_words; i < count;)
    {
        const uint32_t op = words[i] & 0xFFFFu;
        const uint32_t n = words[i] >> 16;
        if (0 == n || n > count - i)
            return false;
        const uint32_t* w = words + i;
        if (!first_function)
        {
            if (k_op_function == op)
            {
                if (pointers.empty() || tables.empty())
                    return false;
                first_function = i;
            }
            else if ((k_op_type_int == op || k_op_type_float == op) && n >= 3 && 32 == w[2])
                numerics.push_back({w[1], 1, k_op_type_int == op});
            else if (k_op_type_vector == op && 4 == n && w[3] >= 2 && w[3] <= 4 && find(numerics, w[2]))
                numerics.push_back({w[1], w[3], false});
            else if (k_op_constant == op && 4 == n)
                constants.push_back({w[2], w[1], w[3]});
            else if (k_op_constant_null == op && 3 == n && find(numerics, w[1]))
                constants.push_back({w[2], w[1], 0});
            else if (k_op_type_array == op && 4 == n)
            {
                const Numeric* element = find(numerics, w[2]);
                const Constant* length = find(constants, w[3]);
                if (element && length && length->value)
                {
                    const uint32_t in_small = k_small_bytes / 4 / element->components;
                    if (length->value <= in_small)
                        arrays.push_back({w[1], w[2], length->type, in_small + 1, false});
                    else if (element->integer && length->value < k_max_members)
                        arrays.push_back({w[1], w[2], length->type, length->value + 1, true});
                }
            }
            else if (k_op_type_pointer == op && 4 == n && k_storage_function == w[2])
            {
                if (const Array* a = find(arrays, w[3]))
                    pointers.push_back({w[1], size_t(a - arrays.data())});
            }
            else if (k_op_constant_composite == op && n >= 4)
            {
                const Array* a = find(arrays, w[1]);
                if (a && (!a->string_only || is_string(constants, w)))
                    tables.push_back({w[2], size_t(a - arrays.data()), i});
            }
        }
        else if (k_op_variable == op && 4 == n)
        {
            if (const Pointer* p = find(pointers, w[1]))
                locals.push_back({w[2], p->array, i, 0, 0, false});
        }
        else if (k_op_store == op && n >= 3)
        {
            if (const Local* found = find(locals, w[1]))
            {
                Local& local = locals[size_t(found - locals.data())];
                const Table* table = find(tables, w[2]);
                if (local.store_at || !table || table->array != local.array)
                    local.other_use = true;
                else
                {
                    local.store_at = i;
                    local.table = size_t(table - tables.data());
                }
            }
        }
        else if (k_op_load == op || k_op_function_call == op || k_op_copy_memory == op || k_op_copy_memory_sized == op ||
                 k_op_copy_object == op ||
                 ((k_op_access_chain == op || k_op_in_bounds_access_chain == op) && 4 == n))
        {
            //	The whole array is read or passed on, so its type is part of another instruction. An access chain
            //	without an index is a pointer to all of it.
            const uint32_t first = (k_op_copy_memory == op || k_op_copy_memory_sized == op) ? 1 : 3;
            const uint32_t last = k_op_load == op ? 4 : (k_op_copy_memory == op || k_op_copy_memory_sized == op) ? 3
                                                                                                                 : n;
            for (uint32_t k = first; k < last && k < n; ++k)
                for (Local& local : locals)
                    if (local.id == w[k])
                        local.other_use = true;
        }
        i += n;
    }

    uint32_t bound = words[3];
    std::vector<uint32_t> added;
    Vec patched;
    for (const Local& local : locals)
    {
        if (local.other_use || !local.store_at)
            continue;
        if (patched.empty())
            patched.assign(words, words + count);
        const Array& array = arrays[local.array];
        const uint32_t* table = words + tables[local.table].at;
        const uint32_t members = (table[0] >> 16) - 3;
        const uint32_t length = bound++, type = bound++, pointer = bound++, value = bound++;
        added.insert(added.end(), {4u << 16 | k_op_constant, array.length_type, length, array.padded_length});
        added.insert(added.end(), {4u << 16 | k_op_type_array, type, array.element, length});
        added.insert(added.end(), {4u << 16 | k_op_type_pointer, pointer, k_storage_function, type});
        added.insert(added.end(), {(3 + array.padded_length) << 16 | k_op_constant_composite, type, value});
        for (uint32_t k = 0; k < array.padded_length; ++k)
            added.push_back(table[3 + (k < members ? k : members - 1)]);
        patched[local.at + 1] = pointer;
        patched[local.store_at + 2] = value;
    }
    if (added.empty())
        return false;
    patched[3] = bound;
    patched.insert(patched.begin() + first_function, added.begin(), added.end());
    out.swap(patched);
    return true;
}
