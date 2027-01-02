// r5_fluid_internal.h : what r5_fluid.cpp (the draw) and r5_fluid_sim.cpp (the simulation) share.
// Private to them.
#pragma once

#include "r5_fluid.h"              // r5_fluid_corpus_compile
#include "r5_create_shader.h"      // r5_release_placed_vs
#include "../xrRender/tss_def.h"   // SimulatorStates
#include "../xrRender/SH_Atomic.h" // SVS

// Cells along each axis of the simulation grid, R4's FluidManager.Initialize(70, 70, 70). It is not
// derived from level data.
constexpr u32 R5_FLUID_DIM = 70;
constexpr float R5_FLUID_DIMF = float(R5_FLUID_DIM);

// One mounted vertex shader and its reflected table, shared by every pass that names the same .vs. The
// SVS exists because set_VS needs the reflected input signature to build a vertex layout. It is built in
// place and marked unmanaged: the resource manager has no entry for it.
struct R5FluidVS
{
    alignas(SVS) char storage[sizeof(SVS)];
    SVS* svs = nullptr;
    R_constant_table table;

    BOOL load(LPCSTR name)
    {
        VK_StageReflection stage;
        VkShaderModule m = r5_fluid_corpus_compile(name, ".vs", "vs_5_0", RC_dest_vertex, stage, table, name);
        if (VK_NULL_HANDLE == m)
            return FALSE;
        svs = new (storage) SVS();
        svs->unmanaged = true;
        svs->vs = (ID3DVertexShader*)m;
        svs->signature = std::move(stage.inputs);
        svs->set_name(name);
        return TRUE;
    }

    void release()
    {
        r5_release_placed_vs(svs);
        table.clear();
    }
};

// The four samplers R4's fluid blenders declare; a name `table` does not reflect is skipped. All three axes
// are set, as on R4: W is what a Texture3D adds, and its default is clamp.
inline void r5_fluid_set_samplers(SimulatorStates& code, R_constant_table& table)
{
    auto samp = [&](LPCSTR name, u32 filter, u32 addr)
    {
        const R_constant* c = table.get(name);
        if (!c)
            return;
        const u32 slot = u32(c->samp.index);
        code.set_SAMP(slot, D3DSAMP_MINFILTER, filter);
        code.set_SAMP(slot, D3DSAMP_MAGFILTER, filter);
        code.set_SAMP(slot, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
        code.set_SAMP(slot, D3DSAMP_ADDRESSU, addr);
        code.set_SAMP(slot, D3DSAMP_ADDRESSV, addr);
        code.set_SAMP(slot, D3DSAMP_ADDRESSW, addr);
    };
    samp("samPointClamp", D3DTEXF_POINT, D3DTADDRESS_CLAMP);
    samp("samLinear", D3DTEXF_LINEAR, D3DTADDRESS_CLAMP);
    samp("samLinearClamp", D3DTEXF_LINEAR, D3DTADDRESS_CLAMP);
    samp("samRepeat", D3DTEXF_LINEAR, D3DTADDRESS_WRAP);
}

// Up to two colour targets and no depth: no fluid pass wants depth, and none has more than two.
inline void r5_fluid_set_rt(ID3DRenderTargetView* rt0, ID3DRenderTargetView* rt1 = nullptr)
{
    RCache.set_RT(rt0, 0);
    RCache.set_RT(rt1, 1);
    RCache.set_RT(nullptr, 2);
    RCache.set_RT(nullptr, 3);
    RCache.set_ZB(nullptr);
}
