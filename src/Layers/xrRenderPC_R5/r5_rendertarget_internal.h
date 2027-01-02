// r5_rendertarget_internal.h - declarations shared by the r5_rendertarget*.cpp translation units.
// Private to them: include it after stdafx.h and r5_rendertarget.h, never from anywhere else.
//
// Full-screen passes are R5Pass objects (r5_pass.h), released together by R5PassBase::release_all()
// from CRenderTarget::Destroy().
// Other objects with constructors or destructors (ref_texture, ref_geom, R_constant_table) stay file-static in the one translation unit that owns them and are
// reached through the accessors below. Their teardown stays in the owner's own release function,
// reached from CRenderTarget::Destroy() or r5_composite_shutdown().

#pragma once

#include "r5_pass.h"      // R5Pass, r5_destroy_module, r5_release_state
#include "r5_pass_util.h" // r5_transfer_side
#include "../xrRenderVK/vkLog.h"

//	Lazy one-shot setup of a pass's mounted resources. `init` runs the first time the pass is
//	reached; the outcome is latched in the pass's own `ready`/`failed` pair, so a failing setup is
//	neither retried nor reported every frame. `on_fail` runs once, on the attempt that failed,
//	after `failed` is set. Returns whether the stage is ready.
template <class Init, class OnFail>
inline bool r5_stage_ensure(BOOL& ready, BOOL& failed, Init&& init, OnFail&& on_fail)
{
    if (!ready && !failed)
    {
        ready = init();
        if (!ready)
        {
            failed = TRUE;
            on_fail();
        }
    }
    return ready != FALSE;
}

template <class Init>
inline bool r5_stage_ensure(BOOL& ready, BOOL& failed, Init&& init)
{
    return r5_stage_ensure(ready, failed, static_cast<Init&&>(init), []
                           {
                           });
}

//	As r5_stage_ensure, but a failed attempt is not latched: the next call retries. For a
//	prewarm that only stands the stage up early and must leave the first real use free to decide
//	whether to give up.
template <class Init>
inline bool r5_stage_ensure_unlatched(BOOL& ready, const BOOL& failed, Init&& init)
{
    if (!ready && !failed)
        ready = init();
    return ready != FALSE;
}

//	One image's side of r5_transfer_blit.
using r5_blit_side = r5_transfer_side;

//	Appends `tex` to `list` at the slot of the reflected constant `c`.
inline void r5_bind_tex(STextureList& list, const R_constant& c, const ref_texture& tex)
{
    list.push_back(std::make_pair(u32(c.samp.index), tex));
}

//	As above for an optional input: appends only when `table` declares `name`.
inline void r5_bind_tex(STextureList& list, R_constant_table& table, LPCSTR name, const ref_texture& tex)
{
    if (const R_constant* c = table.get(name))
        r5_bind_tex(list, *c, tex);
}

//	The same for a render target, which is dereferenced only when the name is declared.
inline void r5_bind_rt(STextureList& list, R_constant_table& table, LPCSTR name, const ref_rt& rt)
{
    if (const R_constant* c = table.get(name))
        r5_bind_tex(list, *c, rt->pTexture);
}

//	Appends `tex` to `list` when the handle is set and `table` declares `name`.
inline void r5_bind_loaded_tex(STextureList& list, R_constant_table& table, LPCSTR name, const ref_texture& tex)
{
    if (tex)
        r5_bind_tex(list, table, name, tex);
}

//	Appends a texture that is required only if the mounted shader reads it: a name `table` lacks is skipped. FALSE,
//	after logging, when `table` has it and `tex` is null; `pass_name` names the pass in that line.
inline BOOL r5_bind_declared_tex(STextureList& list, R_constant_table& table, LPCSTR pass_name, LPCSTR name,
                                 const ref_texture& tex)
{
    const R_constant* C = table.get(name);
    if (!C)
        return TRUE;
    if (!tex)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK %s: '%s' declared but its source is unavailable", pass_name, name);
        return FALSE;
    }
    r5_bind_tex(list, *C, tex);
    return TRUE;
}

//	Appends a render target the pass cannot run without, creating `list` on first use. FALSE, after
//	logging, when `table` lacks `name`; `pass_name` names the pass in that line.
inline BOOL r5_bind_required_rt(R_constant_table& table, STextureList*& list, LPCSTR pass_name,
                                LPCSTR name, const ref_rt& rt)
{
    const R_constant* C = table.get(name);
    if (!C)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK %s: '%s' missing from reflection", pass_name, name);
        return FALSE;
    }
    if (!list)
        list = xr_new<STextureList>();
    r5_bind_tex(*list, *C, rt->pTexture);
    return TRUE;
}

//	The constant a pass cannot run without: null, after logging `missing`, when `table` lacks `name`.
inline const R_constant* r5_require_constant(R_constant_table& table, LPCSTR name, LPCSTR missing)
{
    const R_constant* c = table.get(name);
    if (!c)
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "%s", missing);
    return c;
}

//	Defined in r5_rendertarget.cpp.
extern SVS* g_comp_vs;

//	Defined in r5_rendertarget.cpp.
//	The sunshafts stream: the screen quad's positions with no vertex colour.
ref_geom& r5_shared_screen_geom_kd();
ref_texture& r5_shared_env0();
ref_texture& r5_shared_env1();

//	Defined in r5_rendertarget.cpp.
//	`depth_read` binds `zb` for depth tests only (RCache.set_ZB_Read): the scope may keep it in a read-only depth
//	layout, and a draw that writes depth there reopens it writable. Pass it only for a scope whose draws do not
//	write the scene depth.
void r5_set_single_RT(ID3DRenderTargetView* rt, ID3DDepthStencilView* zb, bool depth_read = false);
void r5_set_dual_RT(ID3DRenderTargetView* rt0, ID3DRenderTargetView* rt1, ID3DDepthStencilView* zb,
                    bool depth_read = false);
void r5_screen_quad_draw_kd(float w, float h, const Fvector2& p0, const Fvector2& p1);
void r5_set_pass(ID3DState* state, VkShaderModule ps, LPCSTR name,
                 R_constant_table* table, STextureList* tex);
void r5_set_accum_recon_constants(const Fmatrix& inv_view);
void r5_set_sampler(SimulatorStates& code, u32 slot, u32 filter,
                    u32 addr = D3DTADDRESS_CLAMP);
//	One named sampler of a pass's bank: the filter for min and mag, the mip filter, the address mode of U and V.
struct R5SampSpec
{
    LPCSTR name;
    u32 min_mag;
    u32 mip;
    u32 addr;
};
//	Programs each sampler of `bank` that `table` reflects, at its reflected slot. Returns how many it programmed.
u32 r5_prog_sampler_bank(const R_constant_table& table, SimulatorStates& code, const R5SampSpec* bank, u32 count);
VkShaderModule r5_comp_compile(LPCSTR src, LPCSTR target, u32 stage,
                               VK_StageReflection& out, R_constant_table& table,
                               LPCSTR debug_name,
                               const xr_vector<std::pair<shared_str, shared_str>>* defines = nullptr);
SVS* r5_fullscreen_vs();
const ref_texture& r5_white_texture();
const ref_texture& r5_black_texture();
void r5_transfer_blit(VkCommandBuffer cmd, const r5_blit_side& src, const r5_blit_side& dst);
SVS* r5_corpus_vs(LPCSTR vs_name, LPCSTR debug_name, R_constant_table& table,
                  SVS* reuse = nullptr);

//	Defined in r5_rendertarget_ssfx.cpp.
STextureList* r5_ssfx_copy_list(const ref_texture& src);
void r5_ssfx_copy_blit(STextureList* src);
BOOL r5_ssfx_copy_direct(const ref_rt& src, const ref_rt& dst);
void r5_ssfxbloom_shutdown();
void r5_ssfxssr_shutdown();
void r5_ssfxsssext_shutdown();
s8 r5_ssfxsssext_slot_of(CLight_R5* light);
void r5_ssfxwater_shutdown();

//	Defined in r5_rendertarget_pp.cpp.
VkShaderModule r5_pp_corpus_compile(LPCSTR ps_name, R_constant_table& table, LPCSTR debug_name);
void r5_ppchain_shutdown();
BOOL r5_table_declares_sampler(const R_constant_table& table);
BOOL r5_pp_prog_samplers(R_constant_table& table, SimulatorStates& code, LPCSTR required);
BOOL r5_pp_fixed_function_state(R_constant_table& table, LPCSTR sampler_req, vkState*& out);

//	Defined in r5_smap_light.cpp: per-frame shadow-map admission counters, reset and
//	filled by the spot/point shadow passes and read by phase_accumulate.
extern u32 g_spot_smap_static_considered;
extern u32 g_spot_smap_static_draws;
extern u32 g_spot_smap_static_ssa_rejected;
extern u32 g_spot_smap_dynamic_considered;
extern u32 g_spot_smap_dynamic_draws;
extern bool g_spot_smap_detail_ran;
extern u32 g_point_smap_static_considered;
extern u32 g_point_smap_static_draws;
extern u32 g_point_smap_static_ssa_rejected;
extern bool g_point_smap_detail_ran;
//	Ends one light's use of its moving casters, gathered by its first render_point_smap call.
void r5_point_casters_release();

//	Defined in r5_sectors.cpp: sector admission branch counters.
extern u32 g_sector_admission_trivial;
extern u32 g_sector_admission_seed_unresolved;
extern u32 g_sector_admission_walk_empty;
extern u32 g_sector_admission_visible;
extern u32 g_sector_admission_not_visible;

//	Defined in xrRender_console.cpp; the console header does not declare it.
extern Fvector4 ps_ssfx_fog;

//	Defined in r5_rendertarget_volumetric.cpp.
extern R5Pass<> g_ssfxvolcombine;

//	Defined in r5_rendertarget_accum_volume.cpp.
ref_texture& r5_shared_material_lut();
BOOL r5_material_lut_ensure();
void r5_prog_smp_material(R_constant_table& table, SimulatorStates& code);
BOOL r5_prog_smp_smap(R_constant_table& table, SimulatorStates& code, u32 addr = D3DTADDRESS_CLAMP);

//	Defined in r5_rendertarget_ao.cpp.
ref_texture& r5_shared_ssao_jitter(u32 index);
ref_texture& r5_shared_ssao_jitter_mipped();
BOOL r5_ssao_jitter_ensure();

//	Defined in r5_rendertarget_sun.cpp.
ref_texture& r5_shared_sunmask();
ref_texture& r5_shared_sun_jitter();
BOOL r5_sun_jitter_ensure();
const Fmatrix& r5_sun_clouds_xform(bool advance);
void r5_sun_accum_shutdown();

//	Defined in r5_rendertarget_volumetric.cpp.
void r5_vol_spot_shutdown();
void r5_vol_lv_shutdown();
void r5_volsun_shutdown();

// Teardown chunks of r5_composite_shutdown (r5_rendertarget.cpp), called from it in order.
// Defined in r5_rendertarget_pp.cpp.
void r5_pp_release_final();

// Teardown chunks of r5_composite_shutdown (r5_rendertarget.cpp), called from it in order.
// Defined in r5_rendertarget_accum.cpp and, for the rain, r5_rendertarget_rain.cpp.
void r5_accum_release_textures();
void r5_accum_release_lights();
void r5_accum_release_rain();

//	The format a prewarmed pass draws into, VK_FORMAT_UNDEFINED for a target with no image. Defined in r5_rendertarget.cpp.
VkFormat r5_prewarm_format(const ref_rt& rt);

//	Built-in internal pass collectors for CRenderTarget::CollectPrewarmPasses.
void r5_accum_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx);
void r5_ssfx_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx);
void r5_pp_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx);
