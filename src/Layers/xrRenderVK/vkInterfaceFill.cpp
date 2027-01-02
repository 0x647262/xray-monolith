// vkInterfaceFill.cpp : see vkInterfaceFill.h.
//
// Also compiled by src/utils/r5_shader_validator (R5_STANDALONE_VALIDATOR): its stdafx.h stands in for the
// engine's, so this file needs no conditional.

#include "stdafx.h"
#include "vkInterfaceFill.h"
#include "vkInterfaceFill_internal.h"

#include <algorithm>

namespace
{
    constexpr u32 k_spv_magic = 0x07230203u;
    constexpr size_t k_header_words = 5; // magic, version, generator, bound, schema
    constexpr u32 k_version_1_4 = 0x00010400u;
    constexpr u32 k_max_bound = 1u << 22; // sanity cap on the id bound of a module we allocate tables for

    constexpr u32 k_op_ext_inst = 12;
    constexpr u32 k_op_entry_point = 15;
    constexpr u32 k_op_type_bool = 20, k_op_type_int = 21, k_op_type_float = 22, k_op_type_vector = 23;
    constexpr u32 k_op_type_pointer = 32;
    constexpr u32 k_op_constant_null = 46;
    constexpr u32 k_op_function = 54;
    constexpr u32 k_op_variable = 59;
    constexpr u32 k_op_load = 61, k_op_store = 62;
    constexpr u32 k_op_decorate = 71;
    constexpr u32 k_op_composite_construct = 80;
    constexpr u32 k_op_decorate_string = 5632;

    constexpr u32 k_dec_builtin = 11;
    constexpr u32 k_dec_no_perspective = 13, k_dec_flat = 14, k_dec_patch = 15, k_dec_centroid = 16, k_dec_sample = 17;
    constexpr u32 k_dec_location = 30, k_dec_component = 31, k_dec_index = 32;

    constexpr u32 k_sc_input = 1, k_sc_output = 3, k_sc_private = 6;
    constexpr u32 k_model_vertex = 0, k_model_tess_eval = 2, k_model_geometry = 3, k_model_fragment = 4;

    constexpr u32 k_no_location = ~0u;
    constexpr u8 k_comps_unknown = 0xFF;

    struct Variable
    {
        size_t at; // word index of the OpVariable
        u32 type;  // result type id (a pointer type)
        u32 id;
        u32 storage;
    };

    struct VectorType
    {
        size_t at; // word index of the OpTypeVector
        u32 id;
        u32 elem;
        u32 count;
    };

    // What the rewriting and the interface queries need from one pass over the stream. Id-indexed tables are
    // sized by the module's bound; every id read from the stream is range-checked before it indexes one.
    struct Scan
    {
        u32 bound = 0;
        u32 version = 0;
        u32 exec_model = ~0u; // first OpEntryPoint's execution model
        size_t first_function = 0;
        xr_vector<unsigned char> scalar_or_vector; // [type id]
        xr_vector<u32> pointee;                    // [pointer type id] -> pointee type id (0 = not a pointer)
        xr_vector<u32> location;                   // [id] -> Location decoration, k_no_location when none
        xr_vector<u32> component;                  // [id] -> Component decoration, k_no_location when none
        xr_vector<unsigned char> builtin;          // [id] -> BuiltIn-decorated
        xr_vector<unsigned char> comps;            // [type id] -> 1 scalar, 2..4 vector, 0 neither
        xr_vector<unsigned char> not32;            // [type id] -> a component is not 32 bits wide (takes more than one slot)
        xr_vector<u32> vec_elem;                   // [type id] -> element type of an OpTypeVector, 0 otherwise
        xr_vector<VectorType> vectors;             // every OpTypeVector with a 2..4 count, in stream order
        xr_vector<Variable> variables;

        bool IsScalarVectorPointer(u32 ptr_type) const
        {
            if (ptr_type >= bound)
                return false;
            const u32 p = pointee[ptr_type];
            return p && p < bound && scalar_or_vector[p];
        }
    };

    // One pass over the module. FALSE for a malformed stream.
    bool ScanModule(const u32* words, size_t count, Scan& s)
    {
        if (!words || count < k_header_words || k_spv_magic != words[0])
            return false;
        s.version = words[1];
        s.bound = words[3];
        if (0 == s.bound || s.bound > k_max_bound)
            return false;
        s.first_function = count;
        s.scalar_or_vector.assign(s.bound, 0);
        s.pointee.assign(s.bound, 0);
        s.location.assign(s.bound, k_no_location);
        s.component.assign(s.bound, k_no_location);
        s.builtin.assign(s.bound, 0);
        s.comps.assign(s.bound, 0);
        s.not32.assign(s.bound, 0);
        s.vec_elem.assign(s.bound, 0);

        for (size_t i = k_header_words; i < count;)
        {
            const u32 op = words[i] & 0xFFFFu;
            const u32 n = words[i] >> 16;
            if (0 == n || n > count - i)
                return false;
            switch (op)
            {
            case k_op_entry_point:
                if (n >= 2 && ~0u == s.exec_model)
                    s.exec_model = words[i + 1];
                break;
            case k_op_type_bool:
            case k_op_type_int:
            case k_op_type_float:
            case k_op_type_vector:
                if (n >= 2 && words[i + 1] < s.bound)
                {
                    const u32 id = words[i + 1];
                    s.scalar_or_vector[id] = 1;
                    if (k_op_type_vector == op)
                    {
                        // OpTypeVector <id> <element> <count>
                        if (n >= 4 && words[i + 2] < s.bound && s.comps[words[i + 2]] == 1 && words[i + 3] >= 2 &&
                            words[i + 3] <= 4)
                        {
                            s.comps[id] = unsigned char(words[i + 3]);
                            s.not32[id] = s.not32[words[i + 2]];
                            s.vec_elem[id] = words[i + 2];
                            s.vectors.push_back(VectorType{i, id, words[i + 2], words[i + 3]});
                        }
                    }
                    else
                    {
                        // OpTypeInt/OpTypeFloat <id> <width> ...; a bool has no width and no interface use.
                        s.comps[id] = 1;
                        s.not32[id] = (k_op_type_bool == op || n < 3 || 32 != words[i + 2]) ? 1 : 0;
                    }
                }
                break;
            case k_op_type_pointer:
                if (n >= 4 && words[i + 1] < s.bound)
                    s.pointee[words[i + 1]] = words[i + 3];
                break;
            case k_op_decorate:
                if (n >= 3 && words[i + 1] < s.bound)
                {
                    if (k_dec_location == words[i + 2] && n >= 4)
                        s.location[words[i + 1]] = words[i + 3];
                    else if (k_dec_component == words[i + 2] && n >= 4)
                        s.component[words[i + 1]] = words[i + 3];
                    else if (k_dec_builtin == words[i + 2])
                        s.builtin[words[i + 1]] = 1;
                }
                break;
            case k_op_variable:
                if (n >= 4 && s.first_function == count)
                    s.variables.push_back(Variable{i, words[i + 1], words[i + 2], words[i + 3]});
                break;
            case k_op_function:
                if (s.first_function == count)
                    s.first_function = i;
                break;
            default:
                break;
            }
            i += n;
        }
        return true;
    }

    // TRUE for an opcode none of whose operands is a pointer id, so an id equal to an Input variable's can
    // only be a coincidence of a literal (a shuffle index, an image-operand mask, an extended-instruction
    // number...) and is not a use. Taken from the SPIR-V instruction list (spirv.core.grammar.json); the
    // ranges skip the opcode numbers the grammar leaves unassigned (153, 192, 193, 206), so a SPIR-V revision
    // that assigns one cannot silently join the list. The pointer-taking ops are deliberately absent:
    // OpExtInst (InterpolateAt*), OpCopyMemory*, OpAccessChain and the other pointer derivations (65-70, 83),
    // OpFunctionCall, OpSelect, OpPhi, OpStore, OpImageTexelPointer, the pointer conversions (117, 120-124),
    // OpReturnValue, atomics, OpSpecConstantOp, decoration groups, and every opcode this list does not know.
    // An op outside the list is scanned operand by operand, so an unknown op can only cost a fill, never
    // break one.
    bool IsPointerFreeOp(u32 op)
    {
        return op <= 8 || op == 10 || op == 11 || (op >= 14 && op <= 17) || (op >= 19 && op <= 39) ||
               (op >= 41 && op <= 46) || (op >= 48 && op <= 51) || (op >= 54 && op <= 56) || op == 71 || op == 72 ||
               (op >= 77 && op <= 82) || op == 84 || (op >= 86 && op <= 107) || (op >= 109 && op <= 116) || op == 118 ||
               op == 119 || (op >= 126 && op <= 152) || (op >= 154 && op <= 168) || (op >= 170 && op <= 191) ||
               (op >= 194 && op <= 205) || (op >= 207 && op <= 215) || op == 224 || op == 225 ||
               (op >= 246 && op <= 253) || op == 255 || op == 317 || op == 5632 || op == 5633;
    }

    // Clears is_candidate[id] for every variable the stream uses in a way that retargeting its storage class
    // would break. A candidate may be the pointer of an OpLoad (and of an OpStore when allow_store) and be
    // named by decorations, names and the entry point's interface; nothing else. Any other use (an OpExtInst
    // InterpolateAt* interpolant, which must stay Input storage class; an access chain, copy, select, phi or
    // call, whose result or operand type names the storage class) is not rewritable. Rather than list the
    // offending ops, every instruction that is neither an allowed load/store nor IsPointerFreeOp has its
    // operand words matched against the candidates; operand words only, so the literal words of the ops that
    // carry some (OpExtInst's instruction number, OpVariable's storage class) are skipped.
    void ClearUnsupportedUses(const u32* words, size_t count, const Scan& s, xr_vector<unsigned char>& is_candidate,
                              bool allow_store)
    {
        for (size_t i = k_header_words; i < count;)
        {
            const u32 op = words[i] & 0xFFFFu;
            const u32 n = words[i] >> 16;
            if (k_op_load != op && !(allow_store && k_op_store == op) && !IsPointerFreeOp(op))
            {
                // OpExtInst <type> <result> <set> <instruction> operands...;
                // OpVariable <type> <result> <storage> [initialiser].
                const u32 first = k_op_ext_inst == op ? 5 : (k_op_variable == op ? 4 : 1);
                for (u32 k = first; k < n; ++k)
                    if (words[i + k] < s.bound)
                        is_candidate[words[i + k]] = 0;
            }
            i += n;
        }
    }

    // Location -> candidate for the zero-fill: fills cand_ids[id] = location for
    // every rewritable Input variable. Returns the location bitmask.
    u32 FillCandidates(const u32* words, size_t count, const Scan& s, xr_vector<u32>& cand_ids)
    {
        xr_vector<unsigned char> is_candidate(s.bound, 0);
        for (const Variable& v : s.variables)
        {
            if (k_sc_input != v.storage || v.id >= s.bound)
                continue;
            const u32 loc = s.location[v.id];
            if (k_no_location == loc || loc >= 32 || !s.IsScalarVectorPointer(v.type))
                continue;
            is_candidate[v.id] = 1;
        }
        ClearUnsupportedUses(words, count, s, is_candidate, false);

        u32 mask = 0;
        for (const Variable& v : s.variables)
            if (k_sc_input == v.storage && v.id < s.bound && is_candidate[v.id])
            {
                const u32 loc = s.location[v.id];
                mask |= 1u << loc;
                cand_ids[v.id] = loc;
            }
        return mask;
    }

    bool IsInterfaceOnlyDecoration(u32 d)
    {
        return k_dec_location == d || k_dec_component == d || k_dec_flat == d || k_dec_no_perspective == d ||
               k_dec_centroid == d || k_dec_sample == d || k_dec_patch == d || k_dec_index == d;
    }

    // Component count a Location of this type carries, k_comps_unknown when the
    // type is not a 32-bit scalar/vector (a 64-bit component takes two slots).
    u8 TypeComponents(const Scan& s, u32 type)
    {
        return type < s.bound && s.comps[type] && !s.not32[type] ? s.comps[type] : k_comps_unknown;
    }

    // The stages whose Output variables feed the rasteriser, hence the fragment stage's inputs: the last of
    // vertex, tessellation evaluation and geometry in the pipeline.
    bool IsProducerModel(u32 exec_model)
    {
        return k_model_vertex == exec_model || k_model_tess_eval == exec_model || k_model_geometry == exec_model;
    }

    // Writes the OpEntryPoint at words[i..i+n) into `result` without the ids flagged in target[]. Below
    // SPIR-V 1.4 the interface lists Input and Output variables only, so a variable that becomes Private has
    // to leave it; from 1.4 the list names every global the entry point references and nothing is removed.
    // FALSE for a malformed name literal.
    bool AppendEntryPoint(const u32* words, size_t i, u32 n, const Scan& s, const xr_vector<unsigned char>& target,
                          xr_vector<u32>& result)
    {
        if (s.version >= k_version_1_4)
        {
            result.insert(result.end(), words + i, words + i + n);
            return true;
        }
        // OpEntryPoint <model> <id> <name...> <interface ids...>
        size_t j = i + 3;
        bool terminated = false;
        while (j < i + n && !terminated)
        {
            const u32 w = words[j++];
            terminated = 0 == (w & 0x000000FFu) || 0 == (w & 0x0000FF00u) || 0 == (w & 0x00FF0000u) ||
                         0 == (w & 0xFF000000u);
        }
        if (!terminated)
            return false;
        const size_t head = result.size();
        result.insert(result.end(), words + i, words + j);
        for (size_t k = j; k < i + n; ++k)
            if (!(words[k] < s.bound && target[words[k]]))
                result.push_back(words[k]);
        result[head] = (u32(result.size() - head) << 16) | k_op_entry_point;
        return true;
    }

    // Per-Location component counts of the Input variables, from the candidate
    // table of FillCandidates. 0 = no Input at the Location; k_comps_unknown = an
    // Input the pad cannot model (not a candidate, a 64-bit or non-vector/scalar
    // type, a non-zero Component, or a second variable at the same Location).
    void InputComponents(const Scan& s, const xr_vector<u32>& cand, u8 comps[32])
    {
        memset(comps, 0, 32);
        for (const Variable& v : s.variables)
        {
            if (k_sc_input != v.storage || v.id >= s.bound)
                continue;
            const u32 loc = s.location[v.id];
            if (k_no_location == loc || loc >= 32)
                continue;
            if (k_no_location == cand[v.id])
            {
                comps[loc] = k_comps_unknown;
                continue;
            }
            u8 tc = TypeComponents(s, s.pointee[v.type]);
            if (k_no_location != s.component[v.id] && 0 != s.component[v.id])
                tc = k_comps_unknown;
            comps[loc] = comps[loc] ? k_comps_unknown : tc;
        }
    }
} // namespace

u32 r5_spirv_vertex_output_locations(const u32* words, size_t count)
{
    Scan s;
    if (!ScanModule(words, count, s) || !IsProducerModel(s.exec_model))
        return R5_IFACE_UNKNOWN;

    u32 mask = 0;
    for (const Variable& v : s.variables)
    {
        if (k_sc_output != v.storage)
            continue;
        if (v.id >= s.bound)
            return R5_IFACE_UNKNOWN;
        if (s.builtin[v.id])
            continue;
        const u32 loc = s.location[v.id];
        if (k_no_location == loc || loc >= 32 || !s.IsScalarVectorPointer(v.type))
            return R5_IFACE_UNKNOWN;
        mask |= 1u << loc;
    }
    return mask;
}

bool r5_spirv_vertex_output_components(const u32* words, size_t count, u8 comps[32])
{
    memset(comps, k_comps_unknown, 32);
    Scan s;
    if (!ScanModule(words, count, s) || !IsProducerModel(s.exec_model))
        return false;

    u8 found[32] = {};
    for (const Variable& v : s.variables)
    {
        if (k_sc_output != v.storage)
            continue;
        if (v.id >= s.bound)
            return false;
        if (s.builtin[v.id])
            continue;
        const u32 loc = s.location[v.id];
        if (k_no_location == loc || loc >= 32 || !s.IsScalarVectorPointer(v.type))
            return false;
        u8 tc = TypeComponents(s, s.pointee[v.type]);
        if (k_no_location != s.component[v.id] && 0 != s.component[v.id])
            tc = k_comps_unknown;
        found[loc] = found[loc] ? k_comps_unknown : tc;
    }
    memcpy(comps, found, 32);
    return true;
}

u32 r5_spirv_fragment_fill_candidates(const u32* words, size_t count)
{
    Scan s;
    if (!ScanModule(words, count, s) || k_model_fragment != s.exec_model)
        return 0;
    xr_vector<u32> ids(s.bound, k_no_location);
    return FillCandidates(words, count, s, ids);
}

u32 r5_spirv_fragment_input_components(const u32* words, size_t count, u8 comps[32])
{
    memset(comps, 0, 32);
    Scan s;
    if (!ScanModule(words, count, s) || k_model_fragment != s.exec_model)
        return 0;
    xr_vector<u32> cand(s.bound, k_no_location);
    const u32 mask = FillCandidates(words, count, s, cand);
    InputComponents(s, cand, comps);
    return mask;
}

bool r5_spirv_zero_fill_inputs(const u32* words, size_t count, u32 fill_mask, xr_vector<u32>& out)
{
    Scan s;
    if (0 == fill_mask || !ScanModule(words, count, s) || k_model_fragment != s.exec_model)
        return false;

    // target[id] = 1 for every Input variable that is rewritten.
    xr_vector<u32> cand(s.bound, k_no_location);
    FillCandidates(words, count, s, cand);
    xr_vector<unsigned char> target(s.bound, 0);
    u32 targets = 0;
    for (u32 id = 0; id < s.bound; ++id)
        if (k_no_location != cand[id] && ((fill_mask >> cand[id]) & 1u))
        {
            target[id] = 1;
            ++targets;
        }
    if (0 == targets)
        return false;

    xr_vector<u32> result;
    result.reserve(count + size_t(targets) * 8 + 8);
    result.insert(result.end(), words, words + k_header_words);
    u32 next_id = s.bound;

    for (size_t i = k_header_words; i < count;)
    {
        const u32 op = words[i] & 0xFFFFu;
        const u32 n = words[i] >> 16;

        if (k_op_decorate == op && n >= 3 && words[i + 1] < s.bound && target[words[i + 1]] &&
            IsInterfaceOnlyDecoration(words[i + 2]))
        {
            // dropped: Private variables carry no interface decorations
        }
        else if (k_op_entry_point == op)
        {
            if (!AppendEntryPoint(words, i, n, s, target, result))
                return false;
        }
        else if (k_op_variable == op && n >= 4 && i < s.first_function && words[i + 2] < s.bound &&
                 target[words[i + 2]] && k_sc_input == words[i + 3])
        {
            const u32 pointee = s.pointee[words[i + 1]];
            const u32 ptr_id = next_id++;
            const u32 null_id = next_id++;
            // OpTypePointer Private <T>; OpConstantNull <T>; the variable with that constant as its
            // initialiser. T is declared before the Input pointer type that named it, so all three are in
            // order here.
            result.push_back((4u << 16) | k_op_type_pointer);
            result.push_back(ptr_id);
            result.push_back(k_sc_private);
            result.push_back(pointee);
            result.push_back((3u << 16) | k_op_constant_null);
            result.push_back(pointee);
            result.push_back(null_id);
            result.push_back((5u << 16) | k_op_variable);
            result.push_back(ptr_id);
            result.push_back(words[i + 2]);
            result.push_back(k_sc_private);
            result.push_back(null_id);
        }
        else
            result.insert(result.end(), words + i, words + i + n);
        i += n;
    }

    result[3] = next_id;
    out.swap(result);
    return true;
}

bool r5_spirv_pad_narrow_inputs(const u32* words, size_t count, const u8 vs_comps[32], xr_vector<u32>& out)
{
    Scan s;
    if (!vs_comps || !ScanModule(words, count, s) || k_model_fragment != s.exec_model)
        return false;

    xr_vector<u32> cand(s.bound, k_no_location);
    if (0 == FillCandidates(words, count, s, cand))
        return false;
    u8 ps_comps[32];
    InputComponents(s, cand, ps_comps);

    // vs_width[id] = components the VS writes at the variable's Location (0 = leave alone).
    xr_vector<unsigned char> vs_width(s.bound, 0);
    u32 targets = 0;
    for (const Variable& v : s.variables)
    {
        if (k_sc_input != v.storage || v.id >= s.bound || k_no_location == cand[v.id])
            continue;
        const u32 loc = cand[v.id];
        const u32 pc = ps_comps[loc];
        const u32 vc = vs_comps[loc];
        if (pc < 2 || pc > 4 || vc < 1 || vc >= pc)
            continue;
        const u32 pointee = s.pointee[v.type];
        if (0 == s.vec_elem[pointee] || s.comps[pointee] != pc)
            continue;
        vs_width[v.id] = unsigned char(vc);
        ++targets;
    }
    if (0 == targets)
        return false;

    xr_vector<u32> result;
    result.reserve(count + size_t(targets) * 12 + 16);
    result.insert(result.end(), words, words + k_header_words);
    u32 next_id = s.bound;

    // Per rewritten variable: the narrow type and the zero of its element type.
    xr_vector<u32> narrow_type(s.bound, 0), zero_id(s.bound, 0);
    // Vector types this pass declared: (element, count) -> id.
    struct MadeVector
    {
        u32 elem, count, id;
    };
    xr_vector<MadeVector> made;
    u32 padded = 0;

    for (size_t i = k_header_words; i < count;)
    {
        const u32 op = words[i] & 0xFFFFu;
        const u32 n = words[i] >> 16;

        if (k_op_variable == op && n >= 4 && i < s.first_function && words[i + 2] < s.bound &&
            vs_width[words[i + 2]] && k_sc_input == words[i + 3])
        {
            const u32 var_id = words[i + 2];
            const u32 pointee = s.pointee[words[i + 1]];
            const u32 elem = s.vec_elem[pointee];
            const u32 vc = vs_width[var_id];

            // A vector type may be declared once, so the narrow one is reused when the module already has
            // it above this variable, declared here when it has none anywhere, and the variable is left as
            // it is when the module declares it further down (it cannot be named yet).
            u32 narrow = 0;
            bool declare = false;
            bool blocked = false;
            if (1 == vc)
                narrow = elem;
            else
            {
                for (const VectorType& t : s.vectors)
                    if (t.elem == elem && t.count == vc)
                    {
                        if (t.at < i)
                            narrow = t.id;
                        else
                            blocked = true;
                        break;
                    }
                if (!narrow && !blocked)
                {
                    for (const MadeVector& m : made)
                        if (m.elem == elem && m.count == vc)
                            narrow = m.id;
                    if (!narrow)
                        declare = true;
                }
            }
            if (blocked)
            {
                vs_width[var_id] = 0;
                result.insert(result.end(), words + i, words + i + n);
                i += n;
                continue;
            }
            if (declare)
            {
                narrow = next_id++;
                made.push_back(MadeVector{elem, vc, narrow});
                result.push_back((4u << 16) | k_op_type_vector);
                result.push_back(narrow);
                result.push_back(elem);
                result.push_back(vc);
            }
            const u32 ptr_id = next_id++;
            const u32 zero = next_id++;
            result.push_back((4u << 16) | k_op_type_pointer);
            result.push_back(ptr_id);
            result.push_back(k_sc_input);
            result.push_back(narrow);
            result.push_back((3u << 16) | k_op_constant_null);
            result.push_back(elem);
            result.push_back(zero);
            result.push_back(words[i]);
            result.push_back(ptr_id);
            result.insert(result.end(), words + i + 2, words + i + n);
            narrow_type[var_id] = narrow;
            zero_id[var_id] = zero;
            ++padded;
        }
        else if (k_op_load == op && n >= 4 && i >= s.first_function && words[i + 1] < s.bound &&
                 words[i + 3] < s.bound && narrow_type[words[i + 3]] && s.comps[words[i + 1]] > vs_width[words[i + 3]])
        {
            const u32 var_id = words[i + 3];
            const u32 ps_vec = words[i + 1];
            const u32 missing = s.comps[ps_vec] - vs_width[var_id];
            const u32 tmp = next_id++;
            result.push_back(words[i]);
            result.push_back(narrow_type[var_id]);
            result.push_back(tmp);
            result.insert(result.end(), words + i + 3, words + i + n); // pointer and any memory operands
            result.push_back(((4u + missing) << 16) | k_op_composite_construct);
            result.push_back(ps_vec);
            result.push_back(words[i + 2]);
            result.push_back(tmp);
            for (u32 k = 0; k < missing; ++k)
                result.push_back(zero_id[var_id]);
        }
        else
            result.insert(result.end(), words + i, words + i + n);
        i += n;
    }
    if (0 == padded)
        return false;

    result[3] = next_id;
    out.swap(result);
    return true;
}

bool r5_spirv_strip_fragment_outputs(const u32* words, size_t count, xr_vector<u32>& out)
{
    Scan s;
    if (!ScanModule(words, count, s) || k_model_fragment != s.exec_model)
        return false;

    // Colour outputs only: a BuiltIn Output (FragDepth, SampleMask) is a real result of the draw and
    // stays, as does anything without a Location.
    xr_vector<unsigned char> target(s.bound, 0);
    for (const Variable& v : s.variables)
    {
        if (k_sc_output != v.storage || v.id >= s.bound || s.builtin[v.id] || k_no_location == s.location[v.id] ||
            v.type >= s.bound)
            continue;
        const u32 pointee = s.pointee[v.type];
        if (0 == pointee || pointee >= s.bound)
            continue;
        target[v.id] = 1;
    }
    ClearUnsupportedUses(words, count, s, target, true);

    u32 targets = 0;
    for (const unsigned char t : target)
        targets += t;
    if (0 == targets)
        return false;

    xr_vector<u32> result;
    result.reserve(count + size_t(targets) * 4 + 8);
    result.insert(result.end(), words, words + k_header_words);
    u32 next_id = s.bound;

    for (size_t i = k_header_words; i < count;)
    {
        const u32 op = words[i] & 0xFFFFu;
        const u32 n = words[i] >> 16;

        if (k_op_decorate == op && n >= 3 && words[i + 1] < s.bound && target[words[i + 1]] &&
            IsInterfaceOnlyDecoration(words[i + 2]))
        {
            // dropped: Private variables carry no interface decorations
        }
        else if (k_op_entry_point == op)
        {
            if (!AppendEntryPoint(words, i, n, s, target, result))
                return false;
        }
        else if (k_op_variable == op && n >= 4 && i < s.first_function && words[i + 2] < s.bound &&
                 target[words[i + 2]] && k_sc_output == words[i + 3])
        {
            const u32 ptr_id = next_id++;
            result.push_back((4u << 16) | k_op_type_pointer);
            result.push_back(ptr_id);
            result.push_back(k_sc_private);
            result.push_back(s.pointee[words[i + 1]]);
            result.push_back(words[i]);
            result.push_back(ptr_id);
            result.push_back(words[i + 2]);
            result.push_back(k_sc_private);
            result.insert(result.end(), words + i + 4, words + i + n); // initialiser, if any
        }
        else
            result.insert(result.end(), words + i, words + i + n);
        i += n;
    }

    result[3] = next_id;
    out.swap(result);
    return true;
}

namespace
{
    constexpr u32 k_op_constant = 43;
    constexpr u32 k_op_type_matrix = 24, k_op_type_array = 28;
    constexpr u32 k_dec_user_semantic = 5635; // HlslSemanticGOOGLE / UserSemantic

    enum TypeKind : u8
    {
        TK_NONE = 0,
        TK_FLOAT32,
        TK_SINT32,
        TK_UINT32,
        TK_OTHER_SCALAR, // bool, 8/16/64-bit
        TK_VECTOR,       // of a 32-bit scalar
        TK_ARRAY,
        TK_MATRIX,
        TK_OTHER, // struct, pointer, image...
    };

    // Literal string operand starting at words[first] up to words[end).
    xr_string DecodeLiteralString(const u32* words, size_t first, size_t end)
    {
        xr_string s;
        for (size_t i = first; i < end; ++i)
            for (u32 b = 0; b < 4; ++b)
            {
                const char ch = char((words[i] >> (8 * b)) & 0xFFu);
                if (0 == ch)
                    return s;
                s.push_back(ch);
            }
        return s;
    }

    // "TEXCOORD12" -> ("TEXCOORD", 12), upper-cased. A name with no trailing digits
    // has index 0.
    void SplitSemantic(const xr_string& full, xr_string& name, u32& index)
    {
        size_t digits = full.size();
        while (digits > 0 && full[digits - 1] >= '0' && full[digits - 1] <= '9')
            --digits;
        name.assign(full, 0, digits);
        for (char& c : name)
            if (c >= 'a' && c <= 'z')
                c = char(c - 'a' + 'A');
        index = 0;
        for (size_t i = digits; i < full.size() && index < 100000; ++i)
            index = index * 10 + u32(full[i] - '0');
    }

    // BuiltIns FXC gives a signature register of their own: SV_Position (Position on a producer, FragCoord on
    // a pixel stage), SV_ClipDistance, SV_CullDistance, SV_PrimitiveID, SV_RenderTargetArrayIndex,
    // SV_ViewportArrayIndex, SV_IsFrontFace and SV_SampleIndex. Coverage and the depth outputs do not sit in
    // the interface registers.
    bool BuiltinTakesRegister(u32 builtin)
    {
        switch (builtin)
        {
        case 0:  // Position
        case 3:  // ClipDistance
        case 4:  // CullDistance
        case 7:  // PrimitiveId
        case 9:  // Layer
        case 10: // ViewportIndex
        case 15: // FragCoord
        case 17: // FrontFacing
        case 18: // SampleId
            return true;
        default:
            return false;
        }
    }
} // namespace

// location -> R5IfaceSlot over every slot of every variable. FALSE when two variables
// overlap (the interface is then not reasoned about).
bool r5_build_iface_slots(const R5StageIface& iface, xr_vector<R5IfaceSlot>& slots)
{
    u32 top = 0;
    for (const R5IfaceVar& v : iface.vars)
        top = std::max(top, v.location + v.slots);
    if (top > 4096)
        return false;
    slots.assign(top, R5IfaceSlot());
    for (const R5IfaceVar& v : iface.vars)
        for (u32 r = 0; r < v.slots; ++r)
        {
            R5IfaceSlot& s = slots[v.location + r];
            if (s.var)
                return false;
            s.var = &v;
            s.offset = r;
        }
    return true;
}

bool r5_spirv_stage_interface(const u32* words, size_t count, bool outputs, R5StageIface& out)
{
    out = R5StageIface();
    if (!words || count < k_header_words || k_spv_magic != words[0])
        return false;
    const u32 bound = words[3];
    if (0 == bound || bound > k_max_bound)
        return false;

    xr_vector<u8> kind(bound, TK_NONE), vwidth(bound, 0), vbase(bound, 0);
    xr_vector<u32> elem(bound, 0), length_id(bound, 0), constant(bound, 0), pointee(bound, 0);
    xr_vector<u32> location(bound, k_no_location), component(bound, k_no_location);
    xr_vector<u32> builtin(bound, k_no_location); // [id] -> BuiltIn value, k_no_location when not BuiltIn-decorated
    xr_vector<u8> interp(bound, 0);
    xr_vector<int> semantic_of(bound, -1);
    xr_vector<xr_string> semantics;
    xr_vector<Variable> variables;
    const u32 wanted = outputs ? k_sc_output : k_sc_input;

    for (size_t i = k_header_words; i < count;)
    {
        const u32 op = words[i] & 0xFFFFu;
        const u32 n = words[i] >> 16;
        if (0 == n || n > count - i)
            return false;
        if (k_op_function == op)
            break; // every global precedes the first function
        switch (op)
        {
        case k_op_entry_point:
            if (n >= 2 && ~0u == out.model)
                out.model = words[i + 1];
            break;
        case k_op_type_bool:
            if (n >= 2 && words[i + 1] < bound)
                kind[words[i + 1]] = TK_OTHER_SCALAR;
            break;
        case k_op_type_int:
            // OpTypeInt <id> <width> <signedness>
            if (n >= 4 && words[i + 1] < bound)
                kind[words[i + 1]] = 32 != words[i + 2] ? TK_OTHER_SCALAR : (words[i + 3] ? TK_SINT32 : TK_UINT32);
            break;
        case k_op_type_float:
            if (n >= 3 && words[i + 1] < bound)
                kind[words[i + 1]] = 32 != words[i + 2] ? TK_OTHER_SCALAR : TK_FLOAT32;
            break;
        case k_op_type_vector:
            // OpTypeVector <id> <element> <count>
            if (n >= 4 && words[i + 1] < bound && words[i + 2] < bound)
            {
                const u8 ek = kind[words[i + 2]];
                const bool ok = ek >= TK_FLOAT32 && ek <= TK_UINT32 && words[i + 3] >= 2 && words[i + 3] <= 4;
                kind[words[i + 1]] = ok ? TK_VECTOR : TK_OTHER;
                if (ok)
                {
                    vwidth[words[i + 1]] = u8(words[i + 3]);
                    vbase[words[i + 1]] = u8(ek - TK_FLOAT32);
                    elem[words[i + 1]] = words[i + 2];
                }
            }
            break;
        case k_op_type_matrix:
            // OpTypeMatrix <id> <column type> <columns>
            if (n >= 4 && words[i + 1] < bound && words[i + 2] < bound)
            {
                kind[words[i + 1]] = TK_MATRIX;
                elem[words[i + 1]] = words[i + 2];
                constant[words[i + 1]] = words[i + 3];
            }
            break;
        case k_op_type_array:
            // OpTypeArray <id> <element> <length id>
            if (n >= 4 && words[i + 1] < bound && words[i + 2] < bound && words[i + 3] < bound)
            {
                kind[words[i + 1]] = TK_ARRAY;
                elem[words[i + 1]] = words[i + 2];
                length_id[words[i + 1]] = words[i + 3];
            }
            break;
        case k_op_constant:
            if (n >= 4 && words[i + 2] < bound)
                constant[words[i + 2]] = words[i + 3];
            break;
        case k_op_type_pointer:
            if (n >= 4 && words[i + 1] < bound)
                pointee[words[i + 1]] = words[i + 3];
            break;
        case k_op_decorate:
            if (n >= 3 && words[i + 1] < bound)
            {
                if (k_dec_location == words[i + 2] && n >= 4)
                    location[words[i + 1]] = words[i + 3];
                else if (k_dec_component == words[i + 2] && n >= 4)
                    component[words[i + 1]] = words[i + 3];
                else if (k_dec_builtin == words[i + 2] && n >= 4)
                    builtin[words[i + 1]] = words[i + 3];
                else if (k_dec_flat == words[i + 2])
                    interp[words[i + 1]] |= 1;
                else if (k_dec_no_perspective == words[i + 2])
                    interp[words[i + 1]] |= 2;
                else if (k_dec_centroid == words[i + 2])
                    interp[words[i + 1]] |= 4;
                else if (k_dec_sample == words[i + 2])
                    interp[words[i + 1]] |= 8;
            }
            break;
        case k_op_decorate_string:
            if (n >= 4 && words[i + 1] < bound && k_dec_user_semantic == words[i + 2])
            {
                semantic_of[words[i + 1]] = int(semantics.size());
                semantics.push_back(DecodeLiteralString(words, i + 3, i + n));
            }
            break;
        case k_op_variable:
            if (n >= 4)
                variables.push_back(Variable{i, words[i + 1], words[i + 2], words[i + 3]});
            break;
        default:
            break;
        }
        i += n;
    }
    if (~0u == out.model)
        return false;

    out.modelled = true;
    u32 builtins_seen = 0;
    for (const Variable& v : variables)
    {
        if (v.storage != wanted || v.id >= bound)
            continue;
        if (k_no_location != builtin[v.id])
        {
            if (BuiltinTakesRegister(builtin[v.id]))
                ++builtins_seen;
            continue;
        }
        if (v.type >= bound || 0 == pointee[v.type] || pointee[v.type] >= bound || k_no_location == location[v.id])
        {
            out.modelled = false;
            continue;
        }
        R5IfaceVar var;
        var.id = v.id;
        var.location = location[v.id];
        var.component = k_no_location == component[v.id] ? 0 : component[v.id];
        var.interp = interp[v.id];
        var.builtins_before = builtins_seen;
        if (semantic_of[v.id] >= 0)
            SplitSemantic(semantics[size_t(semantic_of[v.id])], var.semantic, var.sem_index);

        const u32 type = pointee[v.type];
        const u8 tk = kind[type];
        if (tk >= TK_FLOAT32 && tk <= TK_UINT32)
        {
            var.width = 1;
            var.base = u8(tk - TK_FLOAT32);
        }
        else if (TK_VECTOR == tk)
        {
            var.width = vwidth[type];
            var.base = vbase[type];
        }
        else if (TK_ARRAY == tk || TK_MATRIX == tk)
        {
            // An array of (or a matrix made of) 32-bit scalar/vector Locations.
            const u32 e = elem[type];
            const u8 ek = kind[e];
            const u32 n_slots = TK_ARRAY == tk ? constant[length_id[type]] : constant[type];
            if (ek >= TK_FLOAT32 && ek <= TK_UINT32 && n_slots >= 1 && n_slots <= 64)
            {
                var.width = 1;
                var.base = u8(ek - TK_FLOAT32);
                var.slots = n_slots;
                var.aggregate = true;
            }
            else if (TK_VECTOR == ek && n_slots >= 1 && n_slots <= 64)
            {
                var.width = vwidth[e];
                var.base = vbase[e];
                var.slots = n_slots;
                var.aggregate = true;
            }
            else
                out.modelled = false;
        }
        else
            out.modelled = false;
        out.vars.push_back(std::move(var));
    }

    xr_vector<R5IfaceSlot> slots;
    if (out.modelled && !r5_build_iface_slots(out, slots))
        out.modelled = false;

    // The inputs the zero-fill can rewrite, so a plan can park one of them.
    if (!outputs && !out.vars.empty())
    {
        Scan s;
        if (ScanModule(words, count, s) && k_model_fragment == s.exec_model)
        {
            xr_vector<u32> candidate(s.bound, k_no_location);
            FillCandidates(words, count, s, candidate);
            for (R5IfaceVar& var : out.vars)
                var.fillable = var.id < s.bound && k_no_location != candidate[var.id];
        }
    }
    return true;
}

bool r5_spirv_retarget_inputs(const u32* words, size_t count, const xr_vector<R5LocationRewrite>& rewrites,
                              xr_vector<u32>& out)
{
    if (rewrites.empty() || !words || count < k_header_words || k_spv_magic != words[0])
        return false;
    xr_vector<u32> result;
    result.assign(words, words + count);
    size_t applied = 0;
    for (size_t i = k_header_words; i < count;)
    {
        const u32 op = words[i] & 0xFFFFu;
        const u32 n = words[i] >> 16;
        if (0 == n || n > count - i)
            return false;
        if (k_op_function == op)
            break;
        if (k_op_decorate == op && n >= 4 && k_dec_location == words[i + 2])
            for (const R5LocationRewrite& rw : rewrites)
                if (rw.id == words[i + 1])
                {
                    if (words[i + 3] != rw.from)
                        return false;
                    result[i + 3] = rw.to;
                    ++applied;
                }
        i += n;
    }
    if (applied != rewrites.size())
        return false;
    out.swap(result);
    return true;
}
