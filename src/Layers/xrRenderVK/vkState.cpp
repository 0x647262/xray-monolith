// vkState.cpp : blender state code to vkState. See vkState.h for why the
// values stay in D3D9 token form.

#include "stdafx.h"
#include "vkState.h"
#include "vkConstantTable.h"
#include "../xrRender/tss_def.h"
//	XRDX10SAMP_* / XRDX10RS_*: states the blender records that D3D9 has no token
//	for. tss.h defines them for USE_VK too.
#include "../xrRender/tss.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>

u64 r5_next_object_uid()
{
    static std::atomic<u64> s_next{1};
    return s_next.fetch_add(1, std::memory_order_relaxed);
}

// The description every non-null sampler of a live state was resolved from,
// so a console change of r__tf_aniso / r__tf_mipbias can resolve it again.
// Kept beside the state rather than in it: vkState.h is deliberately plain
// values and the registry is only touched at create/release and on a change.
namespace
{
    struct SamplerSlotRecord
    {
        u8 stage;
        u8 slot;
        VK_SamplerDesc desc;
    };

    struct StateSamplerRecord
    {
        xr_vector<SamplerSlotRecord> slots;
        u32 generation = 0; // SamplerCacheVK.Generation() the handles were resolved at
    };

    // Heap-allocated and never destroyed: a UniqueVkState that is a namespace-scope
    // static in another translation unit releases its state at DLL unload, in an
    // order unspecified relative to this file's statics. A registry that is gone
    // by then would make that release touch freed memory.
    struct SamplerRegistry
    {
        xrCriticalSection guard;
        xr_unordered_map<vkState*, StateSamplerRecord> map;
    };

    SamplerRegistry& r5_sampler_registry()
    {
        static SamplerRegistry* s_registry = xr_new<SamplerRegistry>();
        return *s_registry;
    }

    // Filled by InitSamplers for the state Create() is building on this thread.
    thread_local xr_vector<SamplerSlotRecord>* t_sampler_recording = nullptr;

    // Re-resolves one state's slots at `generation`. A handle the state stops
    // using lands in `replaced`; a failed create keeps the old handle, which then
    // stays current. `unpublished` is a state not yet in the registry: a sweep
    // could not see it, so its old handle may already be retired, and a failed
    // create clears the slot instead (the draw then binds the fallback sampler).
    void ResolveSlots(vkState& state, StateSamplerRecord& record, u32 generation,
                      xr_vector<VkSampler>& replaced, bool unpublished)
    {
        for (const SamplerSlotRecord& s : record.slots)
        {
            VkSampler& held = state.samplers[s.stage][s.slot];
            const VkSampler fresh = SamplerCacheVK.GetOrCreate(s.desc);
            if (VK_NULL_HANDLE != fresh && fresh != held)
            {
                if (VK_NULL_HANDLE != held)
                    replaced.push_back(held);
                held = fresh;
            }
            else if (VK_NULL_HANDLE == fresh && unpublished && VK_NULL_HANDLE != held)
            {
                replaced.push_back(held);
                held = VK_NULL_HANDLE;
            }
        }
        record.generation = generation;
    }

    // Retires the handles in `replaced` that no registered state still holds. Only
    // the difference is retired: two descs that differed solely in the folded
    // aniso/bias values can resolve to one sampler, so a handle replaced in one
    // state may still be current in another. Caller holds reg.guard.
    void RetireReplaced(xr_vector<VkSampler>& replaced, const SamplerRegistry& reg)
    {
        if (replaced.empty())
            return;
        std::sort(replaced.begin(), replaced.end());
        replaced.erase(std::unique(replaced.begin(), replaced.end()), replaced.end());
        xr_vector<VkSampler> current;
        for (const auto& kv : reg.map)
            for (const SamplerSlotRecord& s : kv.second.slots)
                current.push_back(kv.first->samplers[s.stage][s.slot]);
        std::sort(current.begin(), current.end());
        xr_vector<VkSampler> superseded;
        std::set_difference(replaced.begin(), replaced.end(), current.begin(), current.end(),
                            std::back_inserter(superseded));
        SamplerCacheVK.RetireSuperseded(superseded.data(), u32(superseded.size()));
    }
}

vkState::vkState()
{
    // Defaults mirror dx10StateUtils::ResetDescription (dx10StateUtils.cpp),
    // translated back into D3D9 tokens. A blender that never emits a given token
    // has to land on the same state it would on R4, or the two renderers
    // disagree on every shader that leaves something unset.
    fill_mode = D3DFILL_SOLID;
    cull_mode = D3DCULL_CCW; // == D3D11 CULL_BACK

    z_enable = TRUE;
    z_write = TRUE;
    z_func = D3DCMP_LESS;
    stencil_enable = TRUE;
    stencil_mask = 0xFF;
    stencil_writemask = 0xFF;
    stencil_fail = D3DSTENCILOP_KEEP;
    stencil_zfail = D3DSTENCILOP_KEEP;
    stencil_pass = D3DSTENCILOP_KEEP;
    stencil_func = D3DCMP_ALWAYS;
    stencil_ref = u32(-1);
    alpha_ref = 0;

    a2c = FALSE;
    blend_enable = FALSE;
    blend_src = D3DBLEND_ONE;
    blend_dst = D3DBLEND_ZERO;
    blend_op = D3DBLENDOP_ADD;
    blend_src_a = D3DBLEND_ONE;
    blend_dst_a = D3DBLEND_ZERO;
    blend_op_a = D3DBLENDOP_ADD;
    write_mask = D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN |
                 D3DCOLORWRITEENABLE_BLUE | D3DCOLORWRITEENABLE_ALPHA;

    ZeroMemory(samplers, sizeof(samplers));
}

vkState* vkState::Create(SimulatorStates& state_code)
{
    vkState* state = xr_new<vkState>();

    state_code.UpdateVK(*state);

    // Read BEFORE resolving: a console change landing mid-Create leaves this
    // state one generation behind, so the next sweep re-resolves it.
    StateSamplerRecord record;
    record.generation = SamplerCacheVK.Generation();
    t_sampler_recording = &record.slots;

    InitSamplers(*state, state_code, R5_SS_PIXEL, R5_RST_PIXEL);
    InitSamplers(*state, state_code, R5_SS_VERTEX, R5_RST_VERTEX);
    InitSamplers(*state, state_code, R5_SS_GEOMETRY, R5_RST_GEOMETRY);
    InitSamplers(*state, state_code, R5_SS_HULL, R5_RST_HULL);
    InitSamplers(*state, state_code, R5_SS_DOMAIN, R5_RST_DOMAIN);
    InitSamplers(*state, state_code, R5_SS_COMPUTE, R5_RST_COMPUTE);

    t_sampler_recording = nullptr;
    if (!record.slots.empty())
    {
        SamplerRegistry& reg = r5_sampler_registry();
        xrCriticalSectionGuard guard(reg.guard);
        // A sweep cannot see this state until it is published below. A
        // generation bump that landed during the resolve above has already
        // swept past, so catch up here under the lock that publishes it;
        // otherwise the state stays one generation stale until the next bump.
        xr_vector<VkSampler> replaced;
        for (u32 gen = SamplerCacheVK.Generation(); gen != record.generation; gen = SamplerCacheVK.Generation())
            ResolveSlots(*state, record, gen, replaced, true);
        reg.map[state] = std::move(record);
        RetireReplaced(replaced, reg);
    }

    return state;
}

void vkState::Release()
{
    // The samplers are weak links into SamplerCacheVK, which owns them; only
    // the holder goes. It must leave the registry first, or a later sweep
    // would write into freed memory.
    {
        SamplerRegistry& reg = r5_sampler_registry();
        xrCriticalSectionGuard guard(reg.guard);
        reg.map.erase(this);
    }
    vkState* self = this;
    xr_delete<vkState>(self);
}

void VK_RefreshStateSamplers(u32 generation)
{
    SamplerRegistry& reg = r5_sampler_registry();
    xrCriticalSectionGuard guard(reg.guard);
    xr_vector<VkSampler> replaced;
    for (auto& kv : reg.map)
        if (kv.second.generation != generation)
            ResolveSlots(*kv.first, kv.second, generation, replaced, false);
    RetireReplaced(replaced, reg);
}

void vkState::InitSamplers(vkState& state, SimulatorStates& state_code,
                           R5_SamplerStage stage, int base_slot)
{
    VK_SamplerDesc descs[R5_MAX_SAMPLER_SLOTS];
    bool used[R5_MAX_SAMPLER_SLOTS];
    for (u32 i = 0; i < R5_MAX_SAMPLER_SLOTS; ++i)
        used[i] = false;

    state_code.UpdateDesc(descs, used, base_slot);

    for (u32 i = 0; i < R5_MAX_SAMPLER_SLOTS; ++i)
    {
        if (!used[i])
            continue;
        state.samplers[stage][i] = SamplerCacheVK.GetOrCreate(descs[i]);
        if (t_sampler_recording)
            t_sampler_recording->push_back({u8(stage), u8(i), descs[i]});
    }
}

void SimulatorStates::UpdateVK(vkState& state) const
{
    for (u32 it = 0; it < States.size(); it++)
    {
        const State& S = States[it];
        //	Texture stage states (type 1) died with the fixed-function pipeline;
        //	samplers (type 2) are handled by the UpdateDesc overload below.
        if (S.type != 0)
            continue;

        switch (S.v1)
        {
        //	rasterizer
        case D3DRS_FILLMODE:
            state.fill_mode = S.v2;
            break;
        case D3DRS_CULLMODE:
            state.cull_mode = S.v2;
            break;

        //	depth
        case D3DRS_ZENABLE:
            state.z_enable = S.v2 ? TRUE : FALSE;
            break;
        case D3DRS_ZWRITEENABLE:
            state.z_write = S.v2 ? TRUE : FALSE;
            break;
        case D3DRS_ZFUNC:
            state.z_func = S.v2;
            break;

        //	stencil
        case D3DRS_STENCILENABLE:
            state.stencil_enable = S.v2 ? TRUE : FALSE;
            break;
        case D3DRS_STENCILMASK:
            state.stencil_mask = S.v2 & 0xFF;
            break;
        case D3DRS_STENCILWRITEMASK:
            state.stencil_writemask = S.v2 & 0xFF;
            break;
        case D3DRS_STENCILFAIL:
            state.stencil_fail = S.v2;
            break;
        case D3DRS_STENCILZFAIL:
            state.stencil_zfail = S.v2;
            break;
        case D3DRS_STENCILPASS:
            state.stencil_pass = S.v2;
            break;
        case D3DRS_STENCILFUNC:
            state.stencil_func = S.v2;
            break;

        //	refs, which D3D11 keeps on the state object rather than in a desc
        case D3DRS_STENCILREF:
            state.stencil_ref = S.v2;
            break;
        case D3DRS_ALPHAREF:
            state.alpha_ref = S.v2;
            break;

        //	blend
        case XRDX10RS_ALPHATOCOVERAGE:
            state.a2c = S.v2 ? TRUE : FALSE;
            break;
        case D3DRS_ALPHABLENDENABLE:
            state.blend_enable = S.v2 ? TRUE : FALSE;
            break;
        case D3DRS_SRCBLEND:
            state.blend_src = S.v2;
            break;
        case D3DRS_DESTBLEND:
            state.blend_dst = S.v2;
            break;
        case D3DRS_BLENDOP:
            state.blend_op = S.v2;
            break;
        case D3DRS_SRCBLENDALPHA:
            state.blend_src_a = S.v2;
            break;
        case D3DRS_DESTBLENDALPHA:
            state.blend_dst_a = S.v2;
            break;
        case D3DRS_BLENDOPALPHA:
            state.blend_op_a = S.v2;
            break;
        case D3DRS_COLORWRITEENABLE:
            state.write_mask = S.v2;
            break;
        }
    }
}

void SimulatorStates::UpdateDesc(VK_SamplerDesc descArray[16], bool SamplerUsed[16],
                                 int iBaseSamplerIndex) const
{
    //	Bit layout of D3D11_FILTER, which is what VK_SamplerDesc::filter carries
    //	and vkSamplerCache.cpp:9-30 decodes. Same constants as R4's UpdateDesc
    //	(tss_def.cpp), for the same reason: the blender sets min/mag/mip filters as three
    //	independent tokens, and D3D11 packs them into one enum value.
    const int MipfilterLinear = 0x01;
    const int MagfilterLinear = 0x04;
    const int MinfilterLinear = 0x10;
    const int AllfilterLinear = 0x15;
    const int FilterAnisotropic = 0x40;
    const int FilterComparison = 0x80;

    for (u32 it = 0; it < States.size(); it++)
    {
        const State& S = States[it];
        if (S.type != 2)
            continue;

        int iSamplerIndex = int(S.v1) - iBaseSamplerIndex;
        if (iSamplerIndex < 0 || iSamplerIndex >= 16)
            continue;

        SamplerUsed[iSamplerIndex] = true;
        VK_SamplerDesc& desc = descArray[iSamplerIndex];

        switch (S.v2)
        {
        case D3DSAMP_MAGFILTER:
            if (S.v3 == D3DTEXF_LINEAR)
                desc.filter |= MagfilterLinear;
            else
                desc.filter &= ~MagfilterLinear;
            break;

        case D3DSAMP_MINFILTER:
            if (S.v3 == D3DTEXF_LINEAR)
                desc.filter |= MinfilterLinear;
            else
                desc.filter &= ~MinfilterLinear;
            break;

        case D3DSAMP_MIPFILTER:
            if (S.v3 == D3DTEXF_LINEAR)
                desc.filter |= MipfilterLinear;
            else
                desc.filter &= ~MipfilterLinear;
            break;

        case XRDX10SAMP_ANISOTROPICFILTER:
            if (S.v3)
                desc.filter |= FilterAnisotropic;
            else
                desc.filter &= ~FilterAnisotropic;
            break;

        case XRDX10SAMP_COMPARISONFILTER:
            if (S.v3)
                desc.filter |= FilterComparison;
            else
                desc.filter &= ~FilterComparison;
            break;

        //	D3DTEXTUREADDRESS and D3D11_TEXTURE_ADDRESS_MODE number identically
        //	(WRAP 1 .. MIRROR_ONCE 5), so the token passes straight through to
        //	the value vkSamplerCache::r5_map_address expects. Same for
        //	D3DCMPFUNC and D3D11_COMPARISON_FUNC below.
        case D3DSAMP_ADDRESSU:
            desc.addressU = S.v3;
            break;
        case D3DSAMP_ADDRESSV:
            desc.addressV = S.v3;
            break;
        case D3DSAMP_ADDRESSW:
            desc.addressW = S.v3;
            break;

        case D3DSAMP_MIPMAPLODBIAS:
            memcpy(&desc.mipLodBias, &S.v3, sizeof(float));
            break;
        case D3DSAMP_MAXANISOTROPY:
            desc.maxAnisotropy = S.v3;
            break;
        case XRDX10SAMP_COMPARISONFUNC:
            desc.comparisonFunc = S.v3;
            break;
        case XRDX10SAMP_MINLOD:
            desc.minLod = float(S.v3);
            break;
        case D3DSAMP_MAXMIPLEVEL:
            desc.maxLod = float(S.v3);
            break;

        //	D3DSAMP_BORDERCOLOR: packed 0xAARRGGBB, same encoding R4's UpdateDesc
        //	(tss_def.cpp) decodes at case D3DSAMP_BORDERCOLOR (BorderColor[0..3]).
        //	vkSamplerCache::r5_map_border_color maps it to the nearest
        //	VkBorderColor built-in at sampler-create time; this arm just
        //	carries the raw value through so it becomes part of the cache key.
        case D3DSAMP_BORDERCOLOR:
            desc.borderColor = S.v3;
            break;
        }
    }

    //	Same two fixups as R4's UpdateDesc (tss_def.cpp): anisotropy implies linear on all
    //	three filters, and an inverted LOD range is clamped rather than passed
    //	on. Vulkan rejects minLod > maxLod outright.
    for (u32 i = 0; i < 16; ++i)
    {
        VK_SamplerDesc& desc = descArray[i];
        if (desc.filter & FilterAnisotropic)
            desc.filter |= AllfilterLinear;
        if (desc.minLod > desc.maxLod)
            desc.maxLod = desc.minLod;
    }
}
