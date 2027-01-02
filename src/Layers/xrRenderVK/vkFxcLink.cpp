// vkFxcLink.cpp : the FXC register linkage of vkInterfaceFill.h (FXC signatures, gate, link plan, compare).
//
// Also compiled by src/utils/r5_shader_validator, so it needs no conditional.

#include "stdafx.h"
#include "vkInterfaceFill.h"
#include "vkInterfaceFill_internal.h"

#include <unknwn.h> // IUnknown, the base of the compiler's blob interface
#include <algorithm>
#include <map>
#include <mutex>

// ---------------------------------------------------------------------------
// FXC register linkage (see vkInterfaceFill.h)
// ---------------------------------------------------------------------------
namespace
{
    bool StartsWithSV(const xr_string& s)
    {
        return s.size() >= 3 && (s[0] == 'S' || s[0] == 's') && (s[1] == 'V' || s[1] == 'v') && s[2] == '_';
    }

    xr_string UpperCase(const char* s)
    {
        xr_string r = s ? s : "";
        for (char& c : r)
            if (c >= 'a' && c <= 'z')
                c = char(c - 'a' + 'A');
        return r;
    }

    xr_string KeyName(const xr_string& sem, u32 index)
    {
        char buf[16];
        snprintf(buf, sizeof(buf), "%u", index);
        return sem + buf;
    }

    bool SameSemanticSlot(const R5IfaceSlot& a, const R5IfaceSlot& b)
    {
        return a.var->semantic == b.var->semantic && a.var->sem_index + a.offset == b.var->sem_index + b.offset &&
               a.var->width == b.var->width && a.var->base == b.var->base;
    }

    void BitsOf(u8 mask, u32 bits[4], u32& n)
    {
        n = 0;
        for (u32 c = 0; c < 4; ++c)
            if ((mask >> c) & 1u)
                bits[n++] = c;
    }

    // DX11 source of a (register, component): the FXC producer output element
    // covering it and whether the producer writes it.
    struct FxcSource
    {
        enum State : u8
        {
            None = 0,
            Written,
            Unwritten,
            SystemValue
        };
        State state = None;
        const R5FxcElement* element = nullptr;
        u32 k = 0; // component index inside the element's declared mask
    };

    class FxcRegisterMap
    {
    public:
        explicit FxcRegisterMap(const R5FxcSignature& sig)
        {
            u32 top = 0;
            for (const R5FxcElement& e : sig.out)
                if (0 == e.stream)
                    top = std::max(top, e.reg + 1);
            if (top > 64)
                return;
            m_map.assign(size_t(top) * 4, FxcSource());
            for (const R5FxcElement& e : sig.out)
            {
                if (e.stream != 0)
                    continue;
                const u32 written = e.mask & ~e.rw & 15u;
                u32 bits[4], n;
                BitsOf(e.mask, bits, n);
                for (u32 k = 0; k < n; ++k)
                {
                    FxcSource& s = m_map[size_t(e.reg) * 4 + bits[k]];
                    s.element = &e;
                    s.k = k;
                    s.state = (e.sysval && StartsWithSV(e.semantic)) ? FxcSource::SystemValue
                              : ((written >> bits[k]) & 1u)          ? FxcSource::Written
                                                                     : FxcSource::Unwritten;
                }
            }
        }
        FxcSource Get(u32 reg, u32 comp) const
        {
            const size_t i = size_t(reg) * 4 + comp;
            return i < m_map.size() ? m_map[i] : FxcSource();
        }

    private:
        xr_vector<FxcSource> m_map;
    };

    const R5FxcElement* FindFxc(const xr_vector<R5FxcElement>& list, const xr_string& sem, u32 index)
    {
        for (const R5FxcElement& e : list)
            if (0 == e.stream && e.index == index && e.semantic == sem)
                return &e;
        return nullptr;
    }
} // namespace

bool r5_fxc_skips_define(const char* name)
{
    return 0 == strcmp(name, "R5_SHADING_RATE");
}

uint64_t r5_fxc_hash(uint64_t seed, const void* data, size_t size)
{
    return vk_hash::Fnv1a64(data, size, seed);
}

// ---- DXBC signature chunks

bool r5_fxc_parse_signature(const void* dxbc, size_t size, R5FxcSignature& out)
{
    out = R5FxcSignature();
    const u8* b = static_cast<const u8*>(dxbc);
    auto rd32 = [&](size_t at, u32& v)
    {
        if (at + 4 > size)
            return false;
        memcpy(&v, b + at, 4);
        return true;
    };
    u32 chunks = 0;
    if (!b || size < 36 || 0 != memcmp(b, "DXBC", 4) || !rd32(28, chunks) || chunks > 64)
        return false;
    for (u32 ci = 0; ci < chunks; ++ci)
    {
        u32 off = 0, csize = 0;
        if (!rd32(32 + size_t(ci) * 4, off) || !rd32(size_t(off) + 4, csize) || size_t(off) + 8 + csize > size)
            return false;
        const char* tag = reinterpret_cast<const char*>(b + off);
        const u8* c = b + off + 8;
        bool is_in = false;
        size_t stride = 24;
        bool has_stream = false;
        if (0 == memcmp(tag, "ISGN", 4))
            is_in = true;
        else if (0 == memcmp(tag, "OSGN", 4))
            is_in = false;
        else if (0 == memcmp(tag, "ISG1", 4))
        {
            is_in = true;
            stride = 32;
            has_stream = true;
        }
        else if (0 == memcmp(tag, "OSG1", 4))
        {
            stride = 32;
            has_stream = true;
        }
        else if (0 == memcmp(tag, "OSG5", 4))
        {
            stride = 28;
            has_stream = true;
        }
        else
            continue;
        if (csize < 8)
            return false;
        u32 n = 0;
        memcpy(&n, c, 4);
        if (n > 256 || 8 + size_t(n) * stride > csize)
            return false;
        for (u32 i = 0; i < n; ++i)
        {
            const u8* e = c + 8 + size_t(i) * stride;
            u32 f[6] = {};
            const size_t words_read = has_stream ? 6 : 5;
            memcpy(f, e, words_read * 4);
            R5FxcElement el;
            u32 name_off;
            if (has_stream)
            {
                el.stream = f[0];
                name_off = f[1];
                el.index = f[2];
                el.sysval = f[3];
                el.reg = f[5];
            }
            else
            {
                name_off = f[0];
                el.index = f[1];
                el.sysval = f[2];
                el.reg = f[4];
            }
            el.mask = e[words_read * 4];
            el.rw = e[words_read * 4 + 1];
            if (name_off >= csize)
                return false;
            const char* name = reinterpret_cast<const char*>(c + name_off);
            size_t len = 0;
            while (name_off + len < csize && name[len])
                ++len;
            if (name_off + len >= csize)
                return false;
            el.semantic = UpperCase(name);
            (is_in ? out.in : out.out).push_back(std::move(el));
        }
    }
    return true; // a stage with no inputs or no outputs has empty chunks or none
}

void r5_fxc_serialise_signature(const R5FxcSignature& sig, xr_vector<u8>& out)
{
    out.clear();
    auto put32 = [&](u32 v)
    {
        const u8* p = reinterpret_cast<const u8*>(&v);
        out.insert(out.end(), p, p + 4);
    };
    auto put_list = [&](const xr_vector<R5FxcElement>& l)
    {
        put32(u32(l.size()));
        for (const R5FxcElement& e : l)
        {
            put32(u32(e.semantic.size()));
            out.insert(out.end(), e.semantic.begin(), e.semantic.end());
            put32(e.index);
            put32(e.reg);
            put32(e.sysval);
            put32(e.stream);
            put32(u32(e.mask) | (u32(e.rw) << 8));
        }
    };
    put_list(sig.in);
    put_list(sig.out);
}

bool r5_fxc_deserialise_signature(const u8* data, size_t size, R5FxcSignature& out)
{
    out = R5FxcSignature();
    size_t at = 0;
    auto get32 = [&](u32& v)
    {
        if (at + 4 > size)
            return false;
        memcpy(&v, data + at, 4);
        at += 4;
        return true;
    };
    auto get_list = [&](xr_vector<R5FxcElement>& l)
    {
        u32 n;
        if (!get32(n) || n > 256)
            return false;
        for (u32 i = 0; i < n; ++i)
        {
            R5FxcElement e;
            u32 len, rwm;
            if (!get32(len) || len > 64 || at + len > size)
                return false;
            e.semantic.assign(reinterpret_cast<const char*>(data + at), len);
            at += len;
            if (!get32(e.index) || !get32(e.reg) || !get32(e.sysval) || !get32(e.stream) || !get32(rwm))
                return false;
            e.mask = u8(rwm & 0xFF);
            e.rw = u8((rwm >> 8) & 0xFF);
            l.push_back(std::move(e));
        }
        return true;
    };
    return get_list(out.in) && get_list(out.out) && at == size;
}

// ---- d3dcompiler_47

namespace
{
    // d3dcommon.h's ID3DInclude / D3D_SHADER_MACRO / ID3DBlob by layout. The header is not included: the
    // engine's own D3D alias headers (xrD3DDefs.h) name some of the same enums, and nothing here links against
    // d3dcompiler.
    struct R5FxcMacro
    {
        LPCSTR Name;
        LPCSTR Definition;
    };

    struct R5FxcIncludeIface
    {
        virtual HRESULT STDMETHODCALLTYPE Open(int include_type, LPCSTR name, LPCVOID parent, LPCVOID* data,
                                               UINT* bytes) = 0;
        virtual HRESULT STDMETHODCALLTYPE Close(LPCVOID data) = 0;
    };

    struct R5FxcBlob : public IUnknown
    {
        virtual LPVOID STDMETHODCALLTYPE GetBufferPointer() = 0;
        virtual SIZE_T STDMETHODCALLTYPE GetBufferSize() = 0;
    };

    typedef HRESULT(WINAPI* PFN_R5_D3DCOMPILE)(LPCVOID, SIZE_T, LPCSTR, const R5FxcMacro*, R5FxcIncludeIface*, LPCSTR,
                                               LPCSTR, UINT, UINT, R5FxcBlob**, R5FxcBlob**);
    PFN_R5_D3DCOMPILE s_d3dcompile = nullptr;
    uint64_t s_fxc_identity = 0;
    std::once_flag s_fxc_once;

    void LoadFxc()
    {
        HMODULE m = ::LoadLibraryW(L"d3dcompiler_47.dll");
        if (!m)
            return;
        PFN_R5_D3DCOMPILE fn = reinterpret_cast<PFN_R5_D3DCOMPILE>(::GetProcAddress(m, "D3DCompile"));
        if (!fn)
        {
            ::FreeLibrary(m);
            return;
        }
        // The compiler's build identity from its PE headers. The headers sit in the first region of the mapped
        // image: read them only when e_lfanew leaves the NT headers inside that region, else the identity
        // stays 1.
        uint64_t id = 1;
        MEMORY_BASIC_INFORMATION mbi;
        const IMAGE_DOS_HEADER* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(m);
        if (::VirtualQuery(m, &mbi, sizeof(mbi)) && IMAGE_DOS_SIGNATURE == dos->e_magic &&
            dos->e_lfanew >= LONG(sizeof(IMAGE_DOS_HEADER)) &&
            size_t(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS) <= mbi.RegionSize)
        {
            const IMAGE_NT_HEADERS* nt =
                reinterpret_cast<const IMAGE_NT_HEADERS*>(reinterpret_cast<const u8*>(m) + dos->e_lfanew);
            if (IMAGE_NT_SIGNATURE == nt->Signature)
                id = (uint64_t(nt->FileHeader.TimeDateStamp) << 32) | uint64_t(nt->OptionalHeader.SizeOfImage);
        }
        s_fxc_identity = id;
        s_d3dcompile = fn;
    }

    // What the includer resolves an include name by: the same file whatever the case or slash direction, and
    // (as in R4's `includer` class, r4.cpp) whatever file included it.
    xr_string NormalizeIncludeName(const char* name)
    {
        xr_string key = name ? name : "";
        for (char& c : key)
        {
            if ('\\' == c)
                c = '/';
            else if (c >= 'A' && c <= 'Z')
                c = char(c - 'A' + 'a');
        }
        return key;
    }

    // R4's includer (class `includer` in r4.cpp), over a caller-supplied file source. A header included from
    // several places is read and hashed once per compile and recorded in the closure once; every later Open
    // hands FXC the same buffer, which lives until the includer does.
    class FxcIncluder final : public R5FxcIncludeIface
    {
    public:
        FxcIncluder(R5FxcIncludeSource& src, xr_vector<std::pair<xr_string, uint64_t>>& closure)
            : m_src(src), m_closure(closure)
        {
        }

        HRESULT STDMETHODCALLTYPE Open(int, LPCSTR name, LPCVOID, LPCVOID* data, UINT* bytes) override
        {
            const xr_string key = NormalizeIncludeName(name);
            auto it = m_files.find(key);
            if (it == m_files.end())
            {
                xr_vector<char> file;
                if (!m_src.Read(name, file))
                    return E_FAIL;
                const uint64_t hash = r5_fxc_hash(R5_FXC_HASH_SEED, file.data(), file.size());
                file.push_back(0); // NUL-terminated, as every buffer handed to FXC has been
                m_closure.emplace_back(xr_string(name), hash);
                it = m_files.emplace(key, std::move(file)).first;
            }
            *data = it->second.data();
            *bytes = UINT(it->second.size() - 1);
            return S_OK;
        }
        HRESULT STDMETHODCALLTYPE Close(LPCVOID) override
        {
            return S_OK;
        }

    private:
        R5FxcIncludeSource& m_src;
        xr_vector<std::pair<xr_string, uint64_t>>& m_closure;
        std::map<xr_string, xr_vector<char>> m_files; // node-based: the buffers FXC holds never move
    };
} // namespace

bool r5_fxc_available()
{
    std::call_once(s_fxc_once, LoadFxc);
    return nullptr != s_d3dcompile;
}

uint64_t r5_fxc_compiler_identity()
{
    return r5_fxc_available() ? s_fxc_identity : 0;
}

bool r5_fxc_compile_signature(const char* source, size_t source_len, const char* entry, const char* profile,
                              const R5FxcDefines& defines, R5FxcIncludeSource& includes, R5FxcSignature& sig,
                              xr_vector<std::pair<xr_string, uint64_t>>& closure, xr_string& err)
{
    sig = R5FxcSignature();
    closure.clear();
    err.clear();
    if (!r5_fxc_available())
    {
        err = "d3dcompiler_47.dll is not available";
        return false;
    }
    xr_vector<R5FxcMacro> macros;
    macros.reserve(defines.size() + 1);
    for (const auto& d : defines)
    {
        R5FxcMacro m;
        m.Name = d.first.c_str();
        m.Definition = d.second.c_str();
        macros.push_back(m);
    }
    macros.push_back(R5FxcMacro{nullptr, nullptr});

    FxcIncluder includer(includes, closure);
    R5FxcBlob* code = nullptr;
    R5FxcBlob* errors = nullptr;
    constexpr UINT k_pack_matrix_row_major = 1u << 3; // D3DCOMPILE_PACK_MATRIX_ROW_MAJOR, what the D3D11 renderer passes
    const HRESULT hr = s_d3dcompile(source, source_len, "", macros.data(), &includer, entry, profile,
                                    k_pack_matrix_row_major, 0, &code, &errors);
    if (errors)
    {
        if (FAILED(hr))
            err.assign(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
        errors->Release();
    }
    if (FAILED(hr) || !code)
    {
        if (code)
            code->Release();
        if (err.empty())
        {
            char buf[48];
            snprintf(buf, sizeof(buf), "D3DCompile failed 0x%08X", unsigned(hr));
            err = buf;
        }
        return false;
    }
    const bool parsed = r5_fxc_parse_signature(code->GetBufferPointer(), code->GetBufferSize(), sig);
    code->Release();
    if (!parsed)
        err = "FXC blob has no readable signature";
    return parsed;
}

// ---- the link itself

u32 r5_iface_fxc_gate(const R5StageIface& producer, const R5StageIface& ps)
{
    if (!producer.modelled || !ps.modelled || ps.vars.empty())
        return 0;
    xr_vector<R5IfaceSlot> pslots, vslots;
    if (!r5_build_iface_slots(producer, vslots) || !r5_build_iface_slots(ps, pslots))
        return 0;
    for (const R5IfaceVar& v : producer.vars)
        if (v.semantic.empty())
            return 0;

    // Only inputs narrower than a register can share one with a neighbour.
    u32 narrow = 0;
    for (const R5IfaceVar& v : ps.vars)
        if (v.width >= 1 && v.width <= 3 && !v.aggregate)
            ++narrow;

    u32 gate = 0;
    for (const R5IfaceVar& v : ps.vars)
    {
        if (v.semantic.empty())
            return (gate & R5_GATE_SLOT) ? gate : 0;
        bool matched = true;
        for (u32 r = 0; r < v.slots; ++r)
        {
            const u32 loc = v.location + r;
            if (loc >= vslots.size() || !vslots[loc].var || !SameSemanticSlot(pslots[loc], vslots[loc]))
            {
                gate |= R5_GATE_SLOT;
                matched = false;
            }
        }
        if (!matched)
            continue;
        // Same element on both sides: do the two compilers still count the
        // registers in front of it, and pack it beside its neighbours, alike?
        const R5IfaceVar& pv = *vslots[v.location].var;
        if (pv.builtins_before != v.builtins_before)
            gate |= R5_GATE_BUILTIN;
        if (pv.interp != v.interp && narrow >= 2 && v.width >= 1 && v.width <= 3 && !v.aggregate)
            gate |= R5_GATE_INTERP;
    }
    return gate;
}

xr_string r5_iface_gate_describe(u32 gate)
{
    xr_string text;
    auto add = [&](u32 bit, const char* name)
    {
        if (!(gate & bit))
            return;
        if (!text.empty())
            text += '+';
        text += name;
    };
    add(R5_GATE_SLOT, "slot");
    add(R5_GATE_BUILTIN, "builtin-order");
    add(R5_GATE_INTERP, "interpolation");
    return text;
}

void r5_fxc_plan_link(const R5StageIface& producer, const R5StageIface& ps, const R5FxcSignature& producer_sig,
                      const R5FxcSignature& ps_sig, R5LinkPlan& plan)
{
    plan = R5LinkPlan();
    if (!producer.modelled || !ps.modelled)
        return;
    plan.gate = r5_iface_fxc_gate(producer, ps);
    xr_vector<R5IfaceSlot> vslots;
    if (!r5_build_iface_slots(producer, vslots))
        return;
    const FxcRegisterMap regs(producer_sig);

    struct Tentative
    {
        const R5IfaceVar* var;
        u32 to;
        xr_string source;
        bool alive;
    };
    xr_vector<Tentative> tent;

    // An input that has no producer Location to move to (nothing FXC links it to is a producer user
    // output) or that FXC never reads. It stays put and blocks any move that wants its Location, unless it
    // is parked: given a Location no producer output uses, where the zero-fill makes it read 0. Only a
    // zero-fill candidate can be parked, and only when the producer's outputs are all plain Locations
    // below 32 (else the module is never zero-filled and a parked input would read an unwritten
    // Location).
    struct Parkable
    {
        const R5IfaceVar* var;
        xr_string source;     // what the rewrite lists as the element it reads
        xr_string unresolved; // reported when it is not parked; empty = nothing to report
        u32 to;
        bool parked;
    };
    xr_vector<Parkable> parkable;
    bool producer_fillable = true;
    for (const R5IfaceVar& v : producer.vars)
        if (v.aggregate || v.location >= 32)
            producer_fillable = false;

    auto note = [&](const R5IfaceVar& v, const char* why)
    {
        char buf[192];
        snprintf(buf, sizeof(buf), "%s Location %u: %s", KeyName(v.semantic, v.sem_index).c_str(), v.location, why);
        plan.unresolved.push_back(buf);
    };

    for (const R5IfaceVar& v : ps.vars)
    {
        if (0 == v.width || v.aggregate || v.semantic.empty() || 0 != v.component)
            continue;
        const R5FxcElement* x = FindFxc(ps_sig.in, v.semantic, v.sem_index);
        if (!x || x->sysval || StartsWithSV(x->semantic))
            continue;
        const u32 consumed = x->mask & x->rw & 15u;
        if (!consumed)
        {
            if (v.fillable && producer_fillable)
                parkable.push_back(Parkable{&v, "(parked: FXC never reads it)", xr_string(), 0, false});
            continue;
        }
        u32 bits[4], nbits;
        BitsOf(x->mask, bits, nbits);
        if (nbits != v.width)
        {
            note(v, "FXC and DXC disagree on the input width");
            continue;
        }

        const R5FxcElement* source = nullptr;
        const R5FxcElement* system_value = nullptr; // the producer SV_* element FXC feeds a component from
        u32 highest = 0;
        bool consistent = true;
        for (u32 k = 0; k < nbits; ++k)
        {
            if (!((consumed >> bits[k]) & 1u))
                continue;
            const FxcSource s = regs.Get(x->reg, bits[k]);
            // A register no producer element covers, or the position slot, is DX11 reading nothing
            // meaningful. An element the producer declares but never writes is followed anyway: its data
            // is undefined on D3D11 too, but the input still has to sit on that element's Location, or it
            // would take a neighbour's (the GAMMA tree branch pair shifts VEL_CURRENT, VEL_PREVIOUS and
            // SSS_EXTRA together).
            if (FxcSource::SystemValue == s.state && !system_value)
                system_value = s.element;
            if (FxcSource::Written != s.state && FxcSource::Unwritten != s.state)
                continue;
            if (s.k != k || (source && source != s.element))
            {
                consistent = false;
                break;
            }
            source = s.element;
            highest = std::max(highest, k + 1);
        }
        if (!consistent)
        {
            note(v, "components come from more than one producer element or from shifted components");
            continue;
        }
        if (!source)
        {
            // Every consumed component comes from a producer system value (the PS omits or reorders
            // SV_Position, so its first register is the producer's position register): no Location
            // carries that.
            if (system_value)
            {
                char text[96];
                snprintf(text, sizeof(text), "FXC feeds it from the producer's %s, which has no Location",
                         KeyName(system_value->semantic, system_value->index).c_str());
                if (v.fillable && producer_fillable)
                    parkable.push_back(Parkable{&v, "(parked: " + KeyName(system_value->semantic, system_value->index) + " has no Location)",
                                                xr_string(text), 0, false});
                else
                    note(v, text);
            }
            continue;
        }

        // The producer's DXC Location for that element.
        const R5IfaceSlot* hit = nullptr;
        u32 hit_loc = 0;
        for (u32 loc = 0; loc < vslots.size(); ++loc)
        {
            const R5IfaceSlot& s = vslots[loc];
            if (s.var && s.var->semantic == source->semantic && s.var->sem_index + s.offset == source->index)
            {
                hit = &s;
                hit_loc = loc;
                break;
            }
        }
        if (!hit)
        {
            note(v, "the producing element is not in the DXC module");
            continue;
        }
        if (0 == hit->var->width || hit->var->base != v.base || hit->var->width < highest || 0 != hit->var->component)
        {
            note(v, "the producing element is not a compatible 32-bit scalar/vector");
            continue;
        }
        if (hit_loc == v.location)
            continue;
        tent.push_back(Tentative{&v, hit_loc, KeyName(source->semantic, source->index), true});
    }

    // Final Locations must be unique. Where a move lands on an input that has nowhere to go itself, that
    // input is parked at a free Location (below 32, none of the producer's); every other collision drops
    // the moves that take part in it, until none does.

    auto mover_of = [&](const R5IfaceVar* v) -> Tentative*
    {
        for (Tentative& t : tent)
            if (t.alive && t.var == v)
                return &t;
        return nullptr;
    };
    auto parkable_of = [&](const R5IfaceVar* v) -> Parkable*
    {
        for (Parkable& p : parkable)
            if (!p.parked && p.var == v)
                return &p;
        return nullptr;
    };
    for (bool changed = true; changed;)
    {
        changed = false;
        xr_vector<std::pair<u32, const R5IfaceVar*>> occupied;
        u32 taken = 0; // Locations below 32 some pixel input holds or the producer writes
        for (const R5IfaceVar& v : ps.vars)
        {
            u32 loc = v.location;
            for (const Tentative& t : tent)
                if (t.alive && t.var == &v)
                    loc = t.to;
            for (const Parkable& p : parkable)
                if (p.parked && p.var == &v)
                    loc = p.to;
            for (u32 r = 0; r < v.slots; ++r)
            {
                occupied.emplace_back(loc + r, &v);
                if (loc + r < 32)
                    taken |= 1u << (loc + r);
            }
        }
        for (u32 loc = 0; loc < 32 && loc < vslots.size(); ++loc)
            if (vslots[loc].var)
                taken |= 1u << loc;
        std::sort(occupied.begin(), occupied.end(),
                  [](const std::pair<u32, const R5IfaceVar*>& a, const std::pair<u32, const R5IfaceVar*>& b)
                  {
                      return a.first < b.first;
                  });
        for (size_t i = 1; i < occupied.size(); ++i)
        {
            if (occupied[i].first != occupied[i - 1].first || occupied[i].second == occupied[i - 1].second)
                continue;
            const R5IfaceVar* a = occupied[i - 1].second;
            const R5IfaceVar* b = occupied[i].second;
            Parkable* yields = nullptr; // the stationary input a mover is landing on
            if (mover_of(a) && !mover_of(b))
                yields = parkable_of(b);
            else if (mover_of(b) && !mover_of(a))
                yields = parkable_of(a);
            bool no_free_location = false;
            if (yields)
            {
                u32 free_loc = 0;
                while (free_loc < 32 && ((taken >> free_loc) & 1u))
                    ++free_loc;
                if (free_loc < 32)
                {
                    yields->to = free_loc;
                    yields->parked = true;
                    changed = true;
                    break; // the occupancy is stale now
                }
                no_free_location = true;
            }
            for (Tentative& t : tent)
                if (t.alive && (t.var == a || t.var == b))
                {
                    t.alive = false;
                    note(*t.var, no_free_location ? "moving it would put two inputs on one Location and no free "
                                                    "Location below 32 is left to park the other"
                                                  : "moving it would put two inputs on one Location");
                    changed = true;
                }
        }
    }

    // What stayed unresolved and unparked is reported.
    for (const Parkable& p : parkable)
        if (!p.parked && !p.unresolved.empty())
            note(*p.var, p.unresolved.c_str());

    uint64_t digest = R5_FXC_HASH_SEED;
    auto add_rewrite = [&](const R5IfaceVar& v, u32 to, const xr_string& source)
    {
        R5LocationRewrite rw;
        rw.id = v.id;
        rw.from = v.location;
        rw.to = to;
        rw.semantic = KeyName(v.semantic, v.sem_index);
        rw.source = source;
        const u32 pair[2] = {rw.id, rw.to};
        digest = r5_fxc_hash(digest, pair, sizeof(pair));
        plan.rewrites.push_back(std::move(rw));
    };
    for (const Tentative& t : tent)
        if (t.alive)
            add_rewrite(*t.var, t.to, t.source);
    for (const Parkable& p : parkable)
        if (p.parked)
            add_rewrite(*p.var, p.to, p.source);
    plan.digest = plan.rewrites.empty() ? 0 : digest;
}

void r5_fxc_compare(const R5StageIface& producer, const R5StageIface& ps, const R5FxcSignature& producer_sig,
                    const R5FxcSignature& ps_sig, const xr_vector<R5LocationRewrite>* rewrites, R5LinkStats& stats,
                    xr_vector<xr_string>* detail)
{
    stats = R5LinkStats();
    xr_vector<R5IfaceSlot> vslots;
    if (!r5_build_iface_slots(producer, vslots))
        return;
    const FxcRegisterMap regs(producer_sig);

    for (const R5FxcElement& x : ps_sig.in)
    {
        if (0 != x.stream || x.sysval || StartsWithSV(x.semantic))
            continue;
        const u32 consumed = x.mask & x.rw & 15u;
        if (!consumed)
            continue;
        // The DXC variable that carries this element (an array variable carries
        // several consecutive indices).
        const R5IfaceVar* pv = nullptr;
        u32 offset = 0;
        for (const R5IfaceVar& v : ps.vars)
            if (v.semantic == x.semantic && x.index >= v.sem_index && x.index < v.sem_index + v.slots)
            {
                pv = &v;
                offset = x.index - v.sem_index;
                break;
            }
        if (!pv)
            continue; // not in the DXC module (optimised away): nothing to compare
        u32 location = pv->location;
        if (rewrites)
            for (const R5LocationRewrite& rw : *rewrites)
                if (rw.id == pv->id)
                    location = rw.to;
        location += offset;
        const bool simple = 0 != pv->width && !pv->aggregate;

        u32 bits[4], nbits;
        BitsOf(x.mask, bits, nbits);
        for (u32 k = 0; k < nbits; ++k)
        {
            if (!((consumed >> bits[k]) & 1u))
                continue;
            const FxcSource dx = regs.Get(x.reg, bits[k]);

            // R5's source: the producer variable at the Location, or the zero
            // the fill/pad rules put there, or nothing (spec-invalid).
            enum
            {
                R5_Value,
                R5_Zero,
                R5_Invalid
            } r5 = R5_Invalid;
            const R5IfaceSlot* up = location < vslots.size() && vslots[location].var ? &vslots[location] : nullptr;
            bool r5_unwritten = false;
            xr_string r5_sem;
            u32 r5_index = 0;
            if (!up)
                r5 = simple ? R5_Zero : R5_Invalid;
            else if (k >= up->var->width)
                r5 = (simple && 0 != up->var->width && !up->var->aggregate) ? R5_Zero : R5_Invalid;
            else
            {
                r5 = R5_Value;
                r5_sem = up->var->semantic;
                r5_index = up->var->sem_index + up->offset;
                const R5FxcElement* pe = FindFxc(producer_sig.out, r5_sem, r5_index);
                if (pe)
                {
                    u32 pbits[4], pn;
                    BitsOf(pe->mask, pbits, pn);
                    if (k < pn && 0 == (((pe->mask & ~pe->rw & 15u) >> pbits[k]) & 1u))
                        r5_unwritten = true;
                }
            }

            // FxcLinkage's classes
            const char* cls;
            if (R5_Invalid == r5)
            {
                cls = "c";
                ++stats.c;
            }
            else if (FxcSource::Written != dx.state)
            {
                cls = "b";
                ++stats.b;
            }
            else if (R5_Value == r5 && dx.element->semantic == r5_sem && dx.element->index == r5_index && dx.k == k)
            {
                cls = "ok";
                ++stats.ok;
            }
            else if (R5_Zero == r5)
            {
                cls = "a2";
                ++stats.a2;
            }
            else if (r5_unwritten)
            {
                cls = "a1u";
                ++stats.a1u;
            }
            else
            {
                cls = "a1";
                ++stats.a1;
            }
            if (detail && 'o' != cls[0] && 'b' != cls[0])
            {
                xr_string line = cls;
                line += " ";
                line += KeyName(x.semantic, x.index);
                line += ".";
                line += "xyzw"[bits[k]];
                line += ": DX11 ";
                if (FxcSource::Written == dx.state)
                    line += KeyName(dx.element->semantic, dx.element->index) + "." + "xyzw"[dx.k];
                else
                    line += "unwritten";
                line += ", R5 ";
                if (R5_Value == r5)
                    line += KeyName(r5_sem, r5_index) + "." + "xyzw"[k];
                else
                    line += R5_Zero == r5 ? "zero" : "nothing";
                detail->push_back(line);
            }
        }
    }
}
