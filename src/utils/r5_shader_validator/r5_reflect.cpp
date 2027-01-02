// r5_reflect.cpp : spirv-reflect checks for the offline validator.
//
// Per stage it asks the questions VK_ConstantTable::Parse answers at load time
// (vkConstantTable.cpp): is every uniform block and resource inside the stage's
// binding window, would a storage buffer land in the right class window, is a
// dimension substituted, is a storage image unformatted. Anything the engine
// would silently drop is a FAIL here. Across the two stages of a pass it
// checks what the pipeline creation validates: every pixel-shader input has a
// producer output at its location (VUID-...-Input-08743).

#include "r5_validator.h"

#include "vkInterfaceFill.h"
#include "vkSpvSetRemap.h"

#include <spirv_reflect.h>

#include <cstdarg>

static_assert(r5v::MAX_DRAW_DESCRIPTORS == R5_MaxDescriptorWrites, "validator and engine descriptor caps differ");

namespace r5v
{

    std::string Fmt(const char* format, ...)
    {
        char buf[1024];
        va_list args;
        va_start(args, format);
        vsnprintf(buf, sizeof(buf), format, args);
        va_end(args);
        buf[sizeof(buf) - 1] = 0;
        return std::string(buf);
    }

    static void AddIssue(StageInfo& s, Severity sev, const std::string& text)
    {
        Issue i;
        i.sev = sev;
        i.text = text;
        s.issues.push_back(i);
    }

    // Upper case with an explicit index: "texcoord" -> "TEXCOORD0".
    static std::string NormalizeSemantic(const char* semantic)
    {
        std::string s;
        if (!semantic)
            return s;
        for (const char* p = semantic; *p; ++p)
            s.push_back(char(std::toupper((unsigned char)*p)));
        if (!s.empty() && !(s.back() >= '0' && s.back() <= '9'))
            s.push_back('0');
        return s;
    }

    static uint32_t BaseOf(const SpvReflectInterfaceVariable& v)
    {
        const SpvReflectTypeFlags f = v.type_description ? v.type_description->type_flags : 0;
        if (f & SPV_REFLECT_TYPE_FLAG_FLOAT)
            return IO_FLOAT;
        if (f & SPV_REFLECT_TYPE_FLAG_INT)
            return v.numeric.scalar.signedness ? IO_SINT : IO_UINT;
        return IO_OTHER;
    }

    // Non-builtin interface variables, one entry per location they occupy (an
    // array or a matrix takes consecutive locations).
    static void CollectIo(const std::vector<SpvReflectInterfaceVariable*>& vars, std::vector<IoVar>& out)
    {
        for (const SpvReflectInterfaceVariable* v : vars)
        {
            if (!v || v->built_in != -1 || v->location == 0xFFFFFFFFu)
                continue;

            uint32_t arrayCount = 1;
            for (uint32_t d = 0; d < v->array.dims_count; ++d)
                arrayCount *= std::max<uint32_t>(v->array.dims[d], 1u);
            const uint32_t columns = v->numeric.matrix.column_count ? v->numeric.matrix.column_count : 1u;
            const uint32_t comps = v->numeric.matrix.row_count         ? v->numeric.matrix.row_count
                                   : v->numeric.vector.component_count ? v->numeric.vector.component_count
                                                                       : 1u;
            const uint32_t slots = std::max<uint32_t>(arrayCount * columns, 1u);
            for (uint32_t s = 0; s < slots; ++s)
            {
                IoVar io;
                io.location = v->location + s;
                io.base = BaseOf(*v);
                io.comps = comps;
                io.semantic = NormalizeSemantic(v->semantic);
                io.arraySize = v->array.dims_count ? arrayCount : 0u;
                io.slots = slots;
                io.slot = s;
                out.push_back(io);
            }
        }
        std::sort(out.begin(), out.end(), [](const IoVar& a, const IoVar& b)
                  {
                      return a.location < b.location;
                  });
    }

    static const char* ClassName(R5_VK_ResourceClass c)
    {
        return c == R5_VK_RESOURCE_TEXTURE ? "t" : c == R5_VK_RESOURCE_SAMPLER ? "s"
                                                                               : "u";
    }

    // Which class window (if any) `binding` falls in for this stage.
    static bool WindowOf(uint32_t binding, R5_VK_StageOrdinal stage, R5_VK_ResourceClass& outClass)
    {
        static const R5_VK_ResourceClass classes[] = {R5_VK_RESOURCE_TEXTURE, R5_VK_RESOURCE_SAMPLER,
                                                      R5_VK_RESOURCE_UAV};
        for (R5_VK_ResourceClass c : classes)
        {
            const uint32_t base = r5_vk_resource_binding_base(c, stage);
            if (binding >= base && binding < base + R5_VK_RESOURCE_SLOT_COUNT)
            {
                outClass = c;
                return true;
            }
        }
        return false;
    }

    // Matches k_max_block_bytes in vkConstantTable.cpp (u16 member offsets; 64 KiB UBO limit).
    static constexpr uint32_t MAX_CBUFFER_BYTES = 65536;

    bool ReflectSpirv(const std::vector<uint8_t>& spv, R5_VK_StageOrdinal stage, StageInfo& out, std::string& err)
    {
        SpvReflectShaderModule module;
        const SpvReflectResult sr = spvReflectCreateShaderModule(spv.size(), spv.data(), &module);
        if (sr != SPV_REFLECT_RESULT_SUCCESS)
        {
            err = Fmt("spvReflectCreateShaderModule failed (%d)", int(sr));
            return false;
        }

        // ---- descriptor bindings
        uint32_t bindingCount = 0;
        spvReflectEnumerateDescriptorBindings(&module, &bindingCount, nullptr);
        std::vector<SpvReflectDescriptorBinding*> bindings(bindingCount);
        if (bindingCount)
            spvReflectEnumerateDescriptorBindings(&module, &bindingCount, bindings.data());

        const uint32_t bBase = r5_vk_b_binding_base(stage);
        for (const SpvReflectDescriptorBinding* b : bindings)
        {
            if (!b)
                continue;
            const char* name = b->name ? b->name : "<unnamed>";

            if (b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
            {
                if (b->block.member_count == 0)
                    continue; // the engine skips an empty block too
                ++out.drawDescriptors;
                if (b->binding < bBase || b->binding >= bBase + R5_VK_SHIFT_B_STRIDE)
                {
                    ++out.drops;
                    AddIssue(out, SEV_FAIL,
                             Fmt("reflection drops uniform block '%s': binding %u outside the stage window %u..%u "
                                 "(check the register / -fvk-b-shift)",
                                 name, b->binding, bBase, bBase + R5_VK_SHIFT_B_STRIDE - 1));
                }
                else if (b->block.padded_size > MAX_CBUFFER_BYTES)
                {
                    AddIssue(out, SEV_FAIL,
                             Fmt("uniform block '%s' is %u bytes, over the %u byte limit the engine accepts "
                                 "(k_max_block_bytes, vkConstantTable.cpp)",
                                 name, b->block.padded_size, MAX_CBUFFER_BYTES));
                }
                continue;
            }

            // class the engine files this binding under (ParseResources)
            R5_VK_ResourceClass cls;
            switch (b->descriptor_type)
            {
            case SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLER:
                cls = R5_VK_RESOURCE_SAMPLER;
                break;
            case SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                cls = R5_VK_RESOURCE_TEXTURE;
                break;
            case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                cls = R5_VK_RESOURCE_UAV;
                break;
            case SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                // StructuredBuffer (SRV, t#) and RWStructuredBuffer (UAV, u#) are
                // both STORAGE_BUFFER; NonWritable tells them apart
                cls = (b->resource_type & SPV_REFLECT_RESOURCE_FLAG_SRV) ? R5_VK_RESOURCE_TEXTURE
                                                                         : R5_VK_RESOURCE_UAV;
                break;
            default:
                continue;
            }
            if (!b->name)
                continue; // the engine skips unnamed resources

            // a graphics pipeline binds its canonical samplers from their own set
            bool canon = false;
            if (cls == R5_VK_RESOURCE_SAMPLER && stage != R5_VK_STAGE_COMPUTE)
                for (const char* n : R5_SPV_CANON_SAMPLER_NAMES)
                    canon = canon || 0 == strcmp(b->name, n);

            // dimension substitutions (r5_map_image_dim)
            if (b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            {
                const bool arrayed = b->image.arrayed != 0;
                if (b->image.dim == SpvDim1D)
                    AddIssue(out, SEV_WARN,
                             Fmt("'%s' is a %s - the engine has no 1D view type, an unbound slot gets a 2D stand-in",
                                 name, arrayed ? "Texture1DArray" : "Texture1D"));
                else if (b->image.dim == SpvDimCube && arrayed)
                    AddIssue(out, SEV_WARN,
                             Fmt("'%s' is a TextureCubeArray - bound as a cube, the array is not backed", name));
                else if (b->image.dim != SpvDim2D && b->image.dim != SpvDim3D && b->image.dim != SpvDimCube)
                    AddIssue(out, SEV_WARN, Fmt("'%s' has image dim %d the engine does not map", name, int(b->image.dim)));
            }

            // storage image / RWBuffer with no declared format
            if ((b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                 b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) &&
                b->image.image_format == SpvImageFormatUnknown)
                AddIssue(out, SEV_WARN,
                         Fmt("'%s' is a storage image/buffer with no format: needs "
                             "shaderStorageImageRead/WriteWithoutFormat on the device",
                             name));

            // binding window
            const uint32_t base = r5_vk_resource_binding_base(cls, stage);
            if (b->binding < base || b->binding >= base + R5_VK_RESOURCE_SLOT_COUNT)
            {
                ++out.drops;
                R5_VK_ResourceClass actual;
                if (WindowOf(b->binding, stage, actual))
                {
                    const bool storage = b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                         b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    AddIssue(out, SEV_FAIL,
                             Fmt("reflection drops '%s': %s is filed as a %s# resource but bound in the %s# window "
                                 "(binding %u)%s",
                                 name, storage ? "storage resource" : "resource", ClassName(cls), ClassName(actual),
                                 b->binding,
                                 b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                     ? " - StructuredBuffer/RWStructuredBuffer class mismatch"
                                     : ""));
                }
                else
                    AddIssue(out, SEV_FAIL,
                             Fmt("reflection drops '%s': binding %u outside its %s# stage window [%u,%u)", name,
                                 b->binding, ClassName(cls), base, base + R5_VK_RESOURCE_SLOT_COUNT));
            }
            else
            {
                // DXC gives a whole array one binding and numbers the next resource right after it, while the engine gives
                // element i the slot i places past that binding. An array whose element slots hold another resource, or
                // leave the stage window, is refused at reflection, as is an unsized one (r5_array_fits_slots,
                // vkConstantTable.cpp).
                if (b->array.dims_count && 0 == b->count)
                    AddIssue(out, SEV_FAIL, Fmt("resource array '%s' has no size: the engine refuses the shader", name));
                else if (b->array.dims_count)
                {
                    const uint64_t end = uint64_t(b->binding) + b->count;
                    const SpvReflectDescriptorBinding* other = nullptr;
                    for (const SpvReflectDescriptorBinding* o : bindings)
                        if (o && o != b && o->binding >= b->binding && o->binding < end)
                        {
                            other = o;
                            break;
                        }
                    if (other)
                        AddIssue(out, SEV_FAIL,
                                 Fmt("resource array '%s' needs bindings [%u,%llu) and resource '%s' is on binding %u: the "
                                     "engine refuses the shader",
                                     name, b->binding, end, other->name ? other->name : "<unnamed>", other->binding));
                    else if (end > base + R5_VK_RESOURCE_SLOT_COUNT)
                        AddIssue(out, SEV_FAIL,
                                 Fmt("resource array '%s' needs bindings [%u,%llu), past its stage window's end %u: the "
                                     "engine refuses the shader",
                                     name, b->binding, end, base + R5_VK_RESOURCE_SLOT_COUNT));
                }
                // one per array element, as the pipeline layout counts them (vkPipeline.cpp)
                if (!canon)
                    out.drawDescriptors += b->array.dims_count ? b->count : 1u;
            }
        }

        // ---- stage interface
        uint32_t inCount = 0, outCount = 0;
        std::vector<SpvReflectInterfaceVariable*> ins, outs;
        if (spvReflectEnumerateInputVariables(&module, &inCount, nullptr) == SPV_REFLECT_RESULT_SUCCESS && inCount)
        {
            ins.resize(inCount);
            spvReflectEnumerateInputVariables(&module, &inCount, ins.data());
        }
        if (spvReflectEnumerateOutputVariables(&module, &outCount, nullptr) == SPV_REFLECT_RESULT_SUCCESS && outCount)
        {
            outs.resize(outCount);
            spvReflectEnumerateOutputVariables(&module, &outCount, outs.data());
        }
        CollectIo(ins, out.inputs);
        CollectIo(outs, out.outputs);

        if (stage == R5_VK_STAGE_PIXEL)
        {
            for (const IoVar& o : out.outputs)
                out.svTargets = std::max<uint32_t>(out.svTargets, o.location + 1);
            if (out.svTargets > 4)
                AddIssue(out, SEV_WARN,
                         Fmt("writes SV_Target%u - a scope has 4 colour attachments at most", out.svTargets - 1));
        }

        if (out.drawDescriptors > MAX_DRAW_DESCRIPTORS)
            AddIssue(out, SEV_FAIL,
                     Fmt("%u per-draw descriptors in one stage, over the %u the engine can write", out.drawDescriptors,
                         MAX_DRAW_DESCRIPTORS));

        spvReflectDestroyShaderModule(&module);
        return true;
    }

    void CrossStageCheck(const StageInfo& producer, const StageInfo& ps, std::vector<Issue>& out, const StageInfo* compiled)
    {
        auto add = [&](Severity sev, const std::string& text)
        {
            Issue i;
            i.sev = sev;
            i.text = text;
            out.push_back(i);
        };

        auto aggregate = [](const IoVar& v)
        {
            return v.arraySize || v.slots > 1;
        };

        // The producer's plain output (neither an array nor a matrix) carrying `semantic` at a Location other than
        // `location`. The retarget can also move a plain input onto one slot of an aggregate output, but that pair still
        // breaks Vulkan's rule that both sides declare the same shape, so it is not offered as a way out.
        auto writtenElsewhere = [&](const std::string& semantic, uint32_t location) -> const IoVar*
        {
            for (const IoVar& o : producer.outputs)
                if (o.location != location && !aggregate(o) && !semantic.empty() && o.semantic == semantic)
                    return &o;
            return nullptr;
        };

        // An input the zero-fill replaced is gone from `ps`. It reads zero in game unless the retarget, which runs before
        // the fill, moves it to the output that carries its semantic.
        if (compiled)
        {
            for (const IoVar& in : compiled->inputs)
            {
                if (std::any_of(ps.inputs.begin(), ps.inputs.end(),
                                [&](const IoVar& kept)
                                {
                                    return kept.location == in.location;
                                }))
                    continue;
                if (const IoVar* o = writtenElsewhere(in.semantic, in.location))
                    add(SEV_WARN, Fmt("location %u (%s): no producer output at that location, so the PS reads zero; the "
                                      "semantic is written at location %u, which the engine's retarget may resolve "
                                      "(--fxc-link decides)",
                                      in.location, in.semantic.c_str(), o->location));
            }
        }

        for (const IoVar& in : ps.inputs)
        {
            // an array or a matrix takes consecutive Locations of one type; the first stands for the variable, and the
            // shape test below covers the others
            if (in.slot)
                continue;
            const IoVar* match = nullptr;
            for (const IoVar& o : producer.outputs)
                if (o.location == in.location)
                    match = &o;
            // D3D11 links by register, and the engine moves a pixel input to the Location that feeds it there. Whether
            // it does for this pair takes FXC (--fxc-link). The retarget, the zero-fill and the padding all leave an
            // array or matrix input alone.
            const bool aggregated = aggregate(in) || (match && aggregate(*match));
            const bool movable = !aggregated && writtenElsewhere(in.semantic, in.location);
            const Severity broken = movable ? SEV_WARN : SEV_FAIL;
            const char* note = movable      ? " - the semantic is written at another Location, which the engine's retarget "
                                              "may resolve (--fxc-link decides)"
                               : aggregated ? " - the engine cannot repair an array or matrix interface"
                                            : "";

            if (!match)
            {
                add(broken, Fmt("VUID-08743: PS input at location %u (%s) has no producer output at that location%s",
                                in.location, in.semantic.empty() ? "no semantic" : in.semantic.c_str(), note));
                continue;
            }
            // Vulkan matches an array or a matrix only with one of the same shape at the same Location.
            if (match->arraySize != in.arraySize || match->slots != in.slots || match->slot != in.slot)
            {
                add(SEV_FAIL, Fmt("VUID-08743: location %u (%s): the producer and the PS declare different shapes "
                                  "(%u elements over %u locations against %u over %u, 0 = not an array)%s",
                                  in.location, in.semantic.c_str(), match->arraySize, match->slots, in.arraySize, in.slots,
                                  note));
                continue;
            }
            if (match->base != in.base)
                add(broken, Fmt("location %u: the producer writes a different scalar type than the PS reads (%s)%s",
                                in.location, in.semantic.c_str(), note));
            else if (in.comps > match->comps)
                add(broken, Fmt("location %u (%s): PS reads %u components, the producer writes %u%s", in.location,
                                in.semantic.c_str(), in.comps, match->comps, note));
            if (!in.semantic.empty() && !match->semantic.empty() && in.semantic != match->semantic)
                add(SEV_WARN, Fmt("location %u: the producer writes %s, PS reads %s - D3D links by semantic, Vulkan by "
                                  "location",
                                  in.location, match->semantic.c_str(), in.semantic.c_str()));
        }
    }

    bool RepairPixelInputs(const std::vector<uint8_t>& producer, const std::vector<uint8_t>& ps, StageInfo& repaired)
    {
        const u32* vsWords = reinterpret_cast<const u32*>(producer.data());
        const size_t vsCount = producer.size() / 4;
        const u32* psWords = reinterpret_cast<const u32*>(ps.data());
        size_t psCount = ps.size() / 4;

        u8 psComps[32], vsComps[32];
        const u32 fill = r5_spirv_fragment_input_components(psWords, psCount, psComps) &
                         ~r5_spirv_vertex_output_locations(vsWords, vsCount);
        r5_spirv_vertex_output_components(vsWords, vsCount, vsComps);

        xr_vector<u32> filled, padded;
        const xr_vector<u32>* patched = nullptr;
        if (fill && r5_spirv_zero_fill_inputs(psWords, psCount, fill, filled))
        {
            patched = &filled;
            psWords = filled.data();
            psCount = filled.size();
        }
        if (r5_spirv_pad_narrow_inputs(psWords, psCount, vsComps, padded))
            patched = &padded;
        if (!patched)
            return false;

        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(patched->data());
        std::string err;
        return ReflectSpirv(std::vector<uint8_t>(bytes, bytes + patched->size() * sizeof(u32)), R5_VK_STAGE_PIXEL,
                            repaired, err);
    }

} // namespace r5v
