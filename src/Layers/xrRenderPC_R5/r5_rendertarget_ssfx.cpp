//	r5_rendertarget_ssfx.cpp - CRenderTarget's SSFX passes: copy/scratch infrastructure,
//	AO, IL, bloom, volumetric blur/combine, SSR, SSS, water, ice, fog, motion blur, rain,
//	TAA, and the 3DSS/upscale hooks. Each pass keeps its shader/state/table statics here.
//	Declarations shared with the other r5_rendertarget*.cpp files are in
//	r5_rendertarget_internal.h.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "../xrRender/FBasicVisual.h"
#include "r5_rendertarget.h"
#include "r5_rt_ops.h"
#include "r5_bus_passes.h"
#include "r5_hdr10.h"
#include "r5_ssfx_scope.h"
#include "r5_upscaler.h"
#include "r5_ssfx_special_pos.h"
#include "r5_ssfx_terrain.h"
#include "r5_ssfx_water_data.h"
#include "r5_ui3d_atlas.h"
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRender/ResourceManager.h"
#include "../xrRender/dxRenderDeviceRender.h" // DEV
#include "../../xrEngine/xrLevel.h"
#include "../../xrCDB/xrCDB.h"
#include "../xrRender/tss.h" // XRDX10SAMP_COMPARISONFILTER/COMPARISONFUNC
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkConstantTable.h"
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderVK/vkUpscaler.h"
#include "../xrRenderVK/vkLog.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "r5_fluid.h"
#include "r5_engine_interface.h" // r5_build_shader_defines
#include "r5_corpus_shader.h"
#include "r5_clamp.h"     // r5_clamp_finite - NaN-safe scale clamps (AO / IL / SSR build)
#include "r5_pass_util.h" // r5_fullscreen_vs_hlsl
//	R4's light-volume mesh tables (draw_volume)
#include "../xrRender/du_sphere.h"
#include "../xrRender/du_cone.h"
#include "../xrRender/du_sphere_part.h"
#include "../xrRenderDX10/dx10BufferUtils.h"
#include "r5_rendertarget_internal.h"

#include "../xrRenderVK/vkGpuProfiler.h" // R5_GPU_SUBZONE
extern Fvector4 ps_ssfx_ao_setup1;
extern int ps_ssfx_is_underground;

//////////////////////////////////////////////////////////////////////////
//	R4's screen-space ambient occlusion arm. The AO option is the gate this port shares
//	with R4's own probe.
//
//	Two shaders: the build pass, and one blur pass reused four times with different
//	source and setup pairs. The two blur source lists are the two-list alternation every
//	ping-pong stage here uses, so the texture bind's pointer-equality skip never
//	swallows a real source change.
//
//	R4's reduced-viewport build is reproduced: the scale factor shrinks both the
//	rasterized viewport and the quad's coordinate range, and the mounted vertex body
//	multiplies the range back out. Both halves are required; shrinking one alone changes
//	what the shader reads. R4 resets the range before the first blur, as does this.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxao_build;
//	Lists: [0] reads rt_ssfx_temp, [1] reads rt_ssfx_temp3.
static R5Pass<STextureList* [2]> g_ssfxao_blur;

//	Shared copy stage: a one-line passthrough draw that backs the history saves and
//	scratch refreshes of AO, IL, SSR, SSS, fog scattering, the scene/generic_temp pair and
//	rt_ssfx_prevPos. R4 does these with CopyResource. Callers try r5_ssfx_copy_direct
//	(vkCmdCopyImage) first and fall back to this draw, which also serves a pair that
//	transfer declines.
//	The copy stage's source lists.
enum R5CopySource : u32
{
    R5_COPY_TEMP,
    R5_COPY_POSITION,
    //	IL's history-save source (rt_ssfx_temp2).
    R5_COPY_TEMP2,
    //	SSR's history-save source (rt_ssfx).
    R5_COPY_SSFX,
    //	R4's rt_Generic_temp<-rt_Generic_0 copy: the composited scene, source for
    //	phase_ssfx_ssr's "s_rimage" read via ssfx_generic_temp_update().
    R5_COPY_SCENE,
    //	Fog scattering's dest_rt ping-pong copy-back source (rt_ssfx_generic_temp).
    R5_COPY_GENERIC_TEMP,
    //	SSS ext arm's history-save source (rt_ssfx_sss_tmp, the ext producer's shared build
    //	scratch). Used twice per frame (slot 0 -> rt_ssfx_sss_ext, slot 1 ->
    //	rt_ssfx_sss_ext2); only the destination differs.
    R5_COPY_SSS_TMP,
    R5_COPY_SOURCES,
};
static R5Pass<STextureList* [R5_COPY_SOURCES]> g_ssfx_copy;
static LPCSTR g_SsfxCopyPS =
    "Texture2D s_image;\n"
    "sampler smp_nofilter;\n"
    "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
    "float4 main(VSOut i) : SV_Target\n"
    "{\n"
    "    return s_image.Sample(smp_nofilter, i.uv);\n"
    "}\n";

//	Fixed-function tail + sampler bank shared by every SSFX AO/IL corpus draw: the common
//	bank (r5_pp_prog_samplers: smp_nofilter/smp_rtlinear/smp_linear/smp_base) plus
//	smp_jitter (POINT/WRAP), R4's r_dx10Sampler("smp_jitter") on ssfx_ao.ps/
//	ssfx_ao_blur.ps. ssao_init programs the same POINT/WRAP pair for the same
//	tiling-noise reason.
static BOOL r5_ssfx_ao_il_state(R_constant_table& table, LPCSTR required, vkState*& out)
{
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    if (!r5_pp_prog_samplers(table, code, required))
        return FALSE;
    if (const R_constant* J = table.get("smp_jitter"))
        r5_set_sampler(code, u32(J->samp.index), D3DTEXF_POINT, D3DTADDRESS_WRAP);
    out = vkState::Create(code);
    return TRUE;
}

BOOL CRenderTarget::ssfx_copy_init()
{
    if (!r5_fullscreen_vs())
        return FALSE;
    VK_StageReflection ps_stage;
    g_ssfx_copy.ps = r5_comp_compile(g_SsfxCopyPS, "ps_5_0", RC_dest_pixel, ps_stage,
                                     g_ssfx_copy.table, "r5_ssfx_copy");
    if (VK_NULL_HANDLE == g_ssfx_copy.ps)
        return FALSE;

    if (!r5_pp_fixed_function_state(g_ssfx_copy.table, "smp_nofilter", g_ssfx_copy.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_ssfx_copy.table, "s_image", "VK ssfx: 's_image' missing from ssfx copy reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfx_copy.tex[R5_COPY_TEMP]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_POSITION]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_TEMP2]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_SSFX]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_SCENE]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP]);
    xr_delete(g_ssfx_copy.tex[R5_COPY_SSS_TMP]);
    g_ssfx_copy.tex[R5_COPY_TEMP] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_TEMP], *c_img, rt_ssfx_temp->pTexture);
    g_ssfx_copy.tex[R5_COPY_POSITION] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_POSITION], *c_img, rt_Position->pTexture);
    if (r5_rt_has_image(rt_ssfx_temp2))
    {
        g_ssfx_copy.tex[R5_COPY_TEMP2] = xr_new<STextureList>();
        r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_TEMP2], *c_img, rt_ssfx_temp2->pTexture);
    }
    if (r5_rt_has_image(rt_ssfx))
    {
        g_ssfx_copy.tex[R5_COPY_SSFX] = xr_new<STextureList>();
        r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_SSFX], *c_img, rt_ssfx->pTexture);
    }
    if (r5_rt_has_image(rt_scene))
    {
        g_ssfx_copy.tex[R5_COPY_SCENE] = xr_new<STextureList>();
        r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_SCENE], *c_img, rt_scene->pTexture);
    }
    if (r5_rt_has_image(rt_ssfx_generic_temp))
    {
        g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP] = xr_new<STextureList>();
        r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP], *c_img, rt_ssfx_generic_temp->pTexture);
    }
    if (r5_rt_has_image(rt_ssfx_sss_tmp))
    {
        g_ssfx_copy.tex[R5_COPY_SSS_TMP] = xr_new<STextureList>();
        r5_bind_tex(*g_ssfx_copy.tex[R5_COPY_SSS_TMP], *c_img, rt_ssfx_sss_tmp->pTexture);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx: copy stage ready");
    return TRUE;
}

//	The shared copy stage for the other r5_rendertarget*.cpp files: a source list for a
//	texture, and the draw. The caller owns the destination target and the render scope;
//	this owns the pass, the reflection and the draw.
STextureList* r5_ssfx_copy_list(const ref_texture& src)
{
    const R_constant* C = g_ssfx_copy.table.get("s_image");
    if (!C || !src)
        return nullptr;
    STextureList* list = xr_new<STextureList>();
    r5_bind_tex(*list, *C, src);
    return list;
}

void r5_ssfx_copy_blit(STextureList* src)
{
    //	The stage owns its vertex binding rather than inheriting the caller's, so a
    //	mounted pass ahead of it cannot leave its own vertex body in force.
    RCache.set_VS(g_comp_vs);
    r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table, src);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
}

//	Direct vkCmdCopyImage form of the same 1:1 copy, for same-format, same-extent,
//	single-sample colour targets (e.g. rt_Position -> rt_ssfx_prevPos, rt_scene ->
//	rt_ssfx_generic_temp). g_SsfxCopyPS is a raw point sample at 1:1 uv, so the transfer
//	yields identical pixels without a render scope, pipeline or descriptor update.
//	Returns FALSE with nothing recorded when VK_RenderTargets::CopyColor declines
//	(unknown view, format/extent mismatch, depth, volume); the caller then runs the
//	draw path above. The raw End + invalidate_RT pair is mandatory: End bypasses RCache,
//	so without the dirty flag the next set_RT_apply early-outs on its unchanged staged
//	bindings, never reopens a scope, and every following draw is dropped for having no
//	open scope (see gbuffer_prehud_snapshot). CopyColor leaves both targets in
//	SHADER_READ_ONLY_OPTIMAL with their records updated, the layout the draw path's next
//	scope switch would have returned them to.
BOOL r5_ssfx_copy_direct(const ref_rt& src, const ref_rt& dst)
{
    if (!src || !dst || !src->pRT || !dst->pRT || !FrameLoopVK.m_frame_valid)
        return FALSE;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    if (VK_NULL_HANDLE == cmd)
        return FALSE;
    RenderScopeVK.End(cmd);
    RCache.invalidate_RT();
    return RenderTargetsVK.CopyColor(cmd, (VkImageView)src->pRT, (VkImageView)dst->pRT);
}

//	R4's ssfx_PrevPos_Requiered copy: called once per frame from CRender::Render, after
//	every SSFX consumer of last frame's rt_ssfx_prevPos has run.
void CRenderTarget::ssfx_prevpos_update()
{
    if (!r5_rt_has_image(rt_ssfx_prevPos))
        return;
    if (r5_ssfx_copy_direct(rt_Position, rt_ssfx_prevPos))
        return;
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx: copy stage setup failed, rt_ssfx_prevPos will not refresh");
                    });
    if (!m_ssfx_copy_ready)
        return;
    r5_set_single_RT(rt_ssfx_prevPos->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_prevPos, "ssfx prevpos update");
    RCache.set_VS(g_comp_vs);
    r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                g_ssfx_copy.tex[R5_COPY_POSITION]);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
}

// Post-chain trace for SSR/TAA/resource-order parity: four passes can write
// rt_ssfx_generic_temp. By TAA sharpen the writer must be taa_resolve in the current
// frame; the throttled traces below tie that writer to the pp-chain source consumed by
// the final combine.
static LPCSTR g_generic_temp_last_writer = "none";
static u32 g_generic_temp_last_writer_frame = 0xFFFFFFFFu;

//	R4's CopyResource(rt_Generic_temp<-rt_Generic_0): called from CRender::Render right
//	after phase_composite (unconditionally, before phase_ssfx_ssr reads the result as
//	"s_rimage"), and again after the water+rain draws when o.ssfx_glass, as R4 does.
void CRenderTarget::ssfx_generic_temp_update()
{
    if (!r5_rt_has_image(rt_ssfx_generic_temp))
        return;
    if (!r5_ssfx_copy_direct(rt_scene, rt_ssfx_generic_temp))
    {
        r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                        {
                            return ssfx_copy_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx: copy stage setup failed, rt_ssfx_generic_temp will not refresh");
                        });
        if (!m_ssfx_copy_ready || !g_ssfx_copy.tex[R5_COPY_SCENE])
            return;
        r5_set_single_RT(rt_ssfx_generic_temp->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_generic_temp, "ssfx generic_temp update");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_SCENE]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    }
    //	Chain trace: stamp rt_ssfx_generic_temp's last writer (see
    //	g_generic_temp_last_writer* above).
    g_generic_temp_last_writer = "generic_temp_update";
    g_generic_temp_last_writer_frame = Device.dwFrame;
}

//	R4's phase_ssfx_upscale_pos (SSFX_POS_UPSCALE), o.ssfx_core only: refreshes
//	$user$upscaled_pos/$user$upscaled_heat ahead of the 3DSS reticle that samples them and
//	the night vision, heat vision and fake scope stages that bind them as s_position/s_heat.
//	The work lives in the SSS scope module (r5_ssfx_scope.h); a no-op when the install ships
//	no ssfx_upscale_pos pair or while nothing reads the targets. May close the open scope, so
//	the next pass stages its own targets.
void CRenderTarget::phase_ssfx_upscale_pos()
{
    if (!RImplementation.o.ssfx_core || !Valid())
        return;
    const bool reticle = scope_3D_fake_enabled && !RImplementation.m_scope_reticle.empty();
    r5_ssfx_upscale_frame(m_hudfull_done != FALSE, reticle || vision_stages_read_position());
}

//////////////////////////////////////////////////////////////////////////
//	3DSS (3D Shader Scopes) reticle phase, R4's phase_3DSSReticle, called from
//	CRender::Render between phase_ssfx_motion_blur and phase_pp_chain (R4's own slot).
//	Steps, as R4: 1. CopyResource(rt_Generic_2, rt_Position) - Position into
//	"$user$generic2". 2. CopyResource(rt_Generic_temp, rt_Generic_0) - the composited
//	scene into "$user$generic_temp". 3. u_setrt(rt_Generic_0, rt_Position, 0,
//	HW.pBaseZB). 4. CullMode CCW, Stencil off, all four ColorWriteEnable channels.
//	5. render_Reticle() - the strict-sorted drain.
//	R5's rt_vol_spot is R4's "$user$generic2" (r2_RT_generic2, r2_types.h), the same
//	registry alias; R4 reuses Generic2 serially too. R5's per-light volumetric spot
//	accumulation (phase_accumulate's spot branch) is this frame's first writer of
//	rt_vol_spot, and phase_volumetric_spot's combine draw is its last reader (R5P_vol_combine
//	precedes R5P_3dss_reticle in eR5Phase), so step 1 cannot clobber a pending
//	volumetric read. rt_scene is R5's rt_Generic_0; rt_Depth is R5's base ZB
//	(phase_forward_begin's alias).
void CRenderTarget::phase_3DSSReticle()
{
    if (!Valid() || !rt_Position || !r5_rt_has_image(rt_scene) || !rt_Depth)
        return;
    //	Steps 1-4 only prepare step 5's reticle drain. R4 runs them unconditionally, but its
    //	empty render_Reticle() has no observable output; here the same empty case would
    //	issue fullscreen copies and stage RT/state for no consumer. The queue is filled by
    //	g_hud->Render_Last() before CRender::Render calls this phase, so an empty queue
    //	proves there is no reticle to draw. Skip only that case; a queued reticle keeps the
    //	exact five steps and order.
    if (RImplementation.m_scope_reticle.empty())
        return;

    //	SSS24 packs only: SSS23 packs also set o.ssfx_core but their reticle shaders still
    //	sample generic2/generic_temp, which the classic steps below refresh.
    if (RImplementation.o.ssfx_core && r5_ssfx_scope_has_scene_final())
    {
        phase_3DSSReticle_sss();
        return;
    }

    //	The steps below stage the render-sized Position and scene copies and draw into rt_scene, which an
    //	upscaled frame has already resolved. R4 has no SSS-path equivalent, so these packs get no reticle.
    if (upscaling())
    {
        static bool s_logged = false;
        if (!s_logged)
        {
            s_logged = true;
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "VK 3dss: this scope shader set needs the pre-SSS24 reticle path, which cannot run on an upscaled frame; no reticle is drawn");
        }
        return;
    }

    //	Only the classic steps below copy into rt_vol_spot.
    if (!r5_rt_has_image(rt_vol_spot))
        return;

    //	Step 1: Position -> rt_vol_spot ("$user$generic2"), through the shared copy stage
    //	(g_ssfx_copy.state/g_ssfx_copy.ps/g_ssfx_copy.table, g_ssfx_copy.tex[R5_COPY_POSITION])
    //	with a different destination.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_ssfx_copy_direct(rt_Position, rt_vol_spot))
    {
        if (m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_POSITION])
        {
            r5_set_single_RT(rt_vol_spot->pRT, nullptr);
            r5_open_overwrite(rt_vol_spot, "3dss generic2 update");
            RCache.set_VS(g_comp_vs);
            r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                        g_ssfx_copy.tex[R5_COPY_POSITION]);
            RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
        }
        else if (RenderDebug::Enabled())
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                        "VK 3dss: Position->generic2 copy unavailable, reticle will sample stale position data");
        }
    }

    //	Step 2: the composited scene -> rt_ssfx_generic_temp ("$user$generic_temp") via
    //	ssfx_generic_temp_update(): a second, later refresh than its post-composite call,
    //	since fog scattering and motion blur have written rt_scene since; R4's reticle
    //	phase re-copies for the same reason.
    ssfx_generic_temp_update();

    //	Step 3: Generic0 + Position + base depth.
    r5_set_dual_RT(rt_scene->pRT, rt_Position->pRT, rt_Depth->pZRT);

    //	Step 4: R4's exact override state.
    RCache.set_CullMode(CULL_CCW);
    RCache.set_Stencil(FALSE);
    RCache.set_ColorWriteEnable();

    //	Step 5: strict back-to-front drain under HUD projection.
    RImplementation.render_ScopeSorted();
}

//	Resolves the two 3DSS gap-fix materials (R4: s_ssfx_3dss_mask.create("ssfx_3dss_mask"),
//	s_ssfx_3dss_edge.create("ssfx_3dss_border")). Same two-probe shape as
//	ssfxwater_final_init: the .s must be on disk AND its name in the loaded script
//	library, because CResourceManager::Create substitutes stub_default for an unknown
//	name and the scope would silently be masked with the stub.
BOOL CRenderTarget::ssfx_3dss_fix_init()
{
    if (!rt_ssfx_3dssmask || !rt_ssfx_3dssmask->pRT)
        return FALSE;

    auto resolve = [](ref_shader& out, LPCSTR name, LPCSTR file) -> BOOL
    {
        string_path fn;
        if (!FS.exist(fn, "$game_shaders$", file, ".s"))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK 3dss fix: %s.s not in this install, the scope gap fix stays off", file);
            return FALSE;
        }
        if (!DEV->_lua_HasShader(name))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK 3dss fix: %s.s present but '%s' is not in the shader script library (script failed to load), "
                        "the scope gap fix stays off",
                        file, name);
            return FALSE;
        }
        out.create(name);
        if (!out._get() || !out->E[0]._get() || out->E[0]->passes.empty())
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK 3dss fix: '%s' shader resolved no usable element, the scope gap fix stays off", name);
            out.destroy();
            return FALSE;
        }
        return TRUE;
    };
    if (!resolve(s_ssfx_3dss_mask, "ssfx_3dss_mask", "r3\\ssfx_3dss_mask") ||
        !resolve(s_ssfx_3dss_edge, "ssfx_3dss_border", "r3\\ssfx_3dss_border"))
    {
        s_ssfx_3dss_mask.destroy();
        s_ssfx_3dss_edge.destroy();
        return FALSE;
    }
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK 3dss fix: ready");
    return TRUE;
}

//	R4's SSFX_FULLRES_STENCIL block (r4_rendertarget_phase_combine.cpp, o.ssfx_core, every
//	frame, right after TAA): "Full res HUD stencil & Depth without jitter". rt_ssfx_taa
//	(R4's rt_ssfx_taa_data, "Repurpose the 16b TAA data buffer") is cleared to 0 and
//	rt_hud_zb to depth 1, then the HUD geometry's G-buffer output is redrawn into them
//	without jitter and, with 3DSS on, the reticle meshes' silhouette under the mask shader.
//	The upscaled-position pass reads the colour as s_fullres_hud (z > 0.05 = HUD pixel,
//	position and depth replaced with the HUD's own); the 3DSS reticle and afterupscaling
//	draws depth-test against the depth. TAA's E[0] has already read rt_ssfx_taa this frame;
//	next frame's E[0] reads this pass's output as its history, as on R4.
//	The scope is opened here with both clears even when nothing is queued - the target must
//	be defined for the passes below.
BOOL CRenderTarget::phase_ssfx_hudfull()
{
    m_hudfull_done = FALSE;
    if (!Valid() || !rt_ssfx_taa || !rt_ssfx_taa->pRT || !rt_hud_zb || !rt_hud_zb->pZRT ||
        !FrameLoopVK.m_frame_valid)
        return FALSE;

    //	The silhouette draw needs the fix materials; resolve them only once a reticle is
    //	actually queued so a scopeless session never compiles them.
    if (scope_3D_fake_enabled && !RImplementation.m_scope_reticle.empty())
        ssfx_3dss_fix_ensure();

    R5_GPU_SUBZONE("3dss/hudfull");
    //	The clear is the scope's load op, so this zone is the previous scope's close, the barrier into the
    //	attachments and the render-pass begin with both clears. R4 times its two Clear calls here.
    {
        R5_GPU_SUBZONE("3dss/hudfull clear");
        r5_set_single_RT(rt_ssfx_taa->pRT, rt_hud_zb->pZRT);
        RenderScopeVK.ClearNextOpen("ssfx hudfull", 0.f);
        RenderScopeVK.ClearDepthNextOpen("ssfx hudfull", 1.f);
        RCache.set_RT_apply();
    }
    {
        R5_GPU_SUBZONE("3dss/hudfull draw");
        RImplementation.render_hudfull(scope_3D_fake_enabled != FALSE);
    }
    m_hudfull_done = TRUE;
    return TRUE;
}

BOOL CRenderTarget::ssfx_3dss_fix_ensure()
{
    if (!rt_ssfx_3dssmask)
        return FALSE;
    if (!m_ssfx_3dss_fix_tried)
    {
        m_ssfx_3dss_fix_tried = TRUE;
        m_ssfx_3dss_fix_ready = ssfx_3dss_fix_init();
    }
    return m_ssfx_3dss_fix_ready;
}

//	R4's body of phase_3DSSReticle under o.ssfx_core, with the "Fix gap" block that wraps it
//	(r4_rendertarget_phase_combine.cpp), gated on a reticle being queued (R4's
//	!mapScopeHUDFix.empty(); the two lists are filled together):
//	  1. scope mask: rt_ssfx_3dssmask cleared to 0, the reticle meshes drawn under the mask
//	     shader depth-tested against rt_hud_zb (the HUD depth, so a HUD part in front of the
//	     lens leaves its pixels out of the mask);
//	  2. border fix: the same meshes scaled 1.1x drawn into the scene under the border shader,
//	     which fills only the ring around the mask;
//	  3. the reticle itself: $user$scene_final refreshed from the scene (so the lens samples the
//	     scene as it was before the lens is drawn, gap fix included), then the strict-sorted
//	     reticle entries drawn into the scene with rt_hud_zb as depth - single colour target, no
//	     rt_Position write and no generic2/generic_temp copies, as R4.
//	"The scene" is post_scene(): the upscaled frame while an upscaler is active.
//	When the HUD pass did not run, the gap fix is skipped and the reticle takes the scene's own
//	depth, the nearest valid buffer; an upscaled frame has no such buffer (post_scene_depth()),
//	so there the reticle is skipped.
void CRenderTarget::phase_3DSSReticle_sss()
{
    if (post_draw_blocked())
        return;

    if (m_hudfull_done && rt_hud_zb && rt_hud_zb->pZRT && ssfx_3dss_fix_ensure())
    {
        r5_set_single_RT(rt_ssfx_3dssmask->pRT, rt_hud_zb->pZRT);
        RenderScopeVK.ClearNextOpen("3dss scope mask", 0.f);
        RCache.set_RT_apply();
        RImplementation.render_scope_fix(0);

        r5_set_single_RT(post_scene()->pRT, nullptr);
        RCache.set_RT_apply();
        RImplementation.render_scope_fix(1);
    }

    r5_ssfx_scope_prepare(m_hudfull_done != FALSE);

    r5_set_single_RT(post_scene()->pRT, post_scene_depth());
    RCache.set_CullMode(CULL_CCW);
    RCache.set_Stencil(FALSE);
    RCache.set_ColorWriteEnable();
    RImplementation.render_ScopeSorted();
}

//	R4's "Render stuff after upscaling" block: the afterupscaling(true) entries drawn into the
//	resolved scene (post_scene(): the pp chain has not started) with rt_hud_zb as depth, so
//	they sit behind the HUD parts the HUD pass drew. rt_hud_zb is attached as a depth target
//	by the HUD pass, the gap fix and this draw; the next scope switch (the pp chain's first
//	pass) hands it back to its sampled resting layout, which gbuffer_prehud_snapshot's
//	barrier next frame and the 3DSS lens shaders rely on (without an upscaler rt_hud_zb is
//	rt_tempzb itself).
void CRenderTarget::phase_ssfx_afterupscaling()
{
    if (!Valid() || RImplementation.m_after_upscaling.empty() || post_draw_blocked())
        return;
    R5_GPU_SUBZONE("3dss/afterupscaling");
    r5_set_single_RT(post_scene()->pRT, post_scene_depth());
    RImplementation.render_afterupscaling();
}

//	With an upscaler the colour is output-sized and rt_Depth is render-sized: the pair would
//	crop the render area. Only the HUD pass's depth fits.
BOOL CRenderTarget::post_draw_blocked() const
{
    return upscaling() && !m_hudfull_done;
}

ID3DDepthStencilView* CRenderTarget::post_scene_depth()
{
    if (m_hudfull_done && rt_hud_zb && rt_hud_zb->pZRT)
        return rt_hud_zb->pZRT;
    return rt_Depth ? rt_Depth->pZRT : nullptr;
}

//	Binds $user$ssfx_pos_special (SSS24 special-position buffer, r5_ssfx_special_pos.h) on
//	a build list whose shader declares s_pos_special (ssfx_ao, ssfx_sss, ssfx_sss_ext).
//	Nothing is pushed when the shader does not reflect the slot or the module is gated off
//	(the slot then reads the logged transparent-black stand-in).
static void r5_bind_pos_special(STextureList* list, R_constant_table& table)
{
    CRT* rt = r5_ssfx_pos_special();
    if (!rt || !rt->pTexture)
        return;
    r5_bind_tex(*list, table, "s_pos_special", rt->pTexture);
}

BOOL CRenderTarget::ssfxao_init()
{
    if (!r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_temp3) || !r5_rt_has_image(rt_ssfx_ao))
        return FALSE;
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	Build - r3\ssfx_ao.ps (CBlender_ssfx_ao E[0], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ao", "r5_ssfx_ao", g_ssfxao_build.table, g_ssfxao_build.ps, g_ssfxao_build.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxao_build.table, "smp_nofilter", g_ssfxao_build.state))
        return FALSE;

    //	Blur - r3\ssfx_ao_blur.ps, ONE shader, reused four times (E[1]/E[2]
    //	both compile "ssfx_ao_blur" - blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ao_blur", "r5_ssfx_ao_blur", g_ssfxao_blur.table, g_ssfxao_blur.ps, g_ssfxao_blur.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxao_blur.table, "smp_nofilter", g_ssfxao_blur.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxao_build.table, "s_position",
                                                  "VK ssfx_ao: 's_position' missing from ssfx_ao reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxao_build.tex);
    g_ssfxao_build.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxao_build.tex, *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxao_build.tex, g_ssfxao_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxao_build.tex, g_ssfxao_build.table, "ssfx_ao", rt_ssfx_ao);
    r5_bind_rt(*g_ssfxao_build.tex, g_ssfxao_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_pos_special(g_ssfxao_build.tex, g_ssfxao_build.table);
    r5_bind_tex(*g_ssfxao_build.tex, g_ssfxao_build.table, "jitter0", r5_shared_ssao_jitter(0));

    R_constant* c_pos_b = g_ssfxao_blur.table.get("s_position");
    R_constant* c_img_b = g_ssfxao_blur.table.get("ao_image");
    if (!c_pos_b || !c_img_b)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ao: 's_position'/'ao_image' missing from ssfx_ao_blur reflection");
        return FALSE;
    }
    xr_delete(g_ssfxao_blur.tex[0]);
    xr_delete(g_ssfxao_blur.tex[1]);
    g_ssfxao_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxao_blur.tex[0], *c_img_b, rt_ssfx_temp->pTexture);
    r5_bind_tex(*g_ssfxao_blur.tex[0], *c_pos_b, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxao_blur.tex[0], g_ssfxao_blur.table, "s_motion_vectors", rt_MotionVectors);
    g_ssfxao_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxao_blur.tex[1], *c_img_b, rt_ssfx_temp3->pTexture);
    r5_bind_tex(*g_ssfxao_blur.tex[1], *c_pos_b, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxao_blur.tex[1], g_ssfxao_blur.table, "s_motion_vectors", rt_MotionVectors);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_ao: ready");
    return TRUE;
}

//	Clear-only scope(s) over the AO/IL result targets no arm wrote this frame.
//	ClearNextOpen's four-float form carries R4's alpha of 1 (the one-float form
//	would clear alpha to 0); set_RT_apply opens the scope immediately, so the
//	latch is consumed here and cannot leak onto the next phase's open. The
//	render scope owns every layout transition, so no explicit barrier is needed.
void CRenderTarget::ssfx_aoil_seed_black(BOOL temp, BOOL temp2)
{
    if (!Valid() || !r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_temp2))
        return;
    if (temp && temp2)
    {
        r5_set_dual_RT(rt_ssfx_temp->pRT, rt_ssfx_temp2->pRT, nullptr);
        RenderScopeVK.ClearNextOpen("ssfx aoil seed", 0.f, 0.f, 0.f, 1.f);
        RCache.set_RT_apply();
    }
    else if (temp || temp2)
    {
        r5_set_single_RT((temp ? rt_ssfx_temp : rt_ssfx_temp2)->pRT, nullptr);
        RenderScopeVK.ClearNextOpen("ssfx aoil seed", 0.f, 0.f, 0.f, 1.f);
        RCache.set_RT_apply();
    }
}

//	R4's phase_ssfx_ao, called from the CRender::Render call site under R4's exact gate
//	(r4_rendertarget_phase_combine.cpp: `if (o.ssfx_ao && ps_ssfx_ao.y > 0)`).
//	Returns TRUE iff it drew, so the caller knows to refresh rt_ssfx_prevPos
//	this frame.
BOOL CRenderTarget::phase_ssfx_ao()
{
    r5_stage_ensure(m_ssfxao_ready, m_ssfxao_failed, [&]
                    {
                        return ssfxao_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ao: setup failed, SSFX AO disabled");
                    });
    if (!m_ssfxao_ready)
        return FALSE;

    //	Build and history save. The blur scope below nests in this one, so the two are reported apart.
    R5_PHASE(R5P_ssfx_ao);
    RCache.set_VS(g_ssfxao_build.vs);

    //	R4's reduced-viewport build: the scale factor (clamped to [1,8]) shrinks both the
    //	rasterized viewport and the quad's coordinate range; the mounted body multiplies the
    //	pre-divided coordinates back out by ao_setup.x. Both must move together.
    const float ScaleFactor = r5_clamp_finite(ps_ssfx_ao.x, 1.0f, 8.0f);
    const float scale_X = float(Device.dwWidth) / ScaleFactor;
    const float scale_Y = float(Device.dwHeight) / ScaleFactor;
    r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
    //	Overwrites the whole target only at ScaleFactor == 1: above that the
    //	reduced viewport rasterizes a corner and the rest must stay cleared.
    r5_open_overwrite(rt_ssfx_temp, "ssfx_ao build", ScaleFactor == 1.0f, scale_X, scale_Y);
    r5_set_pass(g_ssfxao_build.state, g_ssfxao_build.ps, "r5_ssfx_ao", &g_ssfxao_build.table,
                g_ssfxao_build.tex);
    RCache.set_ViewportSizeOverride(scale_X, scale_Y);
    RCache.set_c("ao_setup", ps_ssfx_ao.x, ps_ssfx_ao.y, ps_ssfx_ao.z, ps_ssfx_ao.w);
    // The same value the standard binder for this name uploads.
    if (g_ssfxao_build.table.get("ssfx_ao_setup2"))
        RCache.set_c("ssfx_ao_setup2", ps_ssfx_ao_setup1.x, ps_ssfx_ao_setup1.y,
                     ps_ssfx_ao_setup1.z, ps_ssfx_ao_setup1.w);
    RCache.set_c("m_current", Device.mProject);
    {
        //	R4's Matrix_previous.mul(m_saved_viewproj, Device.mInvView) (Matrix_previous/
        //	Matrix_current in r4_rendertarget_phase_ssao.cpp, captured once per frame in
        //	r4_R_render.cpp). RImplementation.m_prev_full (CaptureFrameHistory, r5.h) is the
        //	equivalent, as phase_combine_final's motion-blur upload uses.
        Fmatrix m_previous_ao;
        m_previous_ao.mul(RImplementation.m_prev_full, Device.mInvView);
        RCache.set_c("m_previous", m_previous_ao);
        RCache.set_c("m_prev_to_curr", RImplementation.m_prev_to_curr);
    }
    //	R4's build quad: full device positions with the coordinate range
    //	PRE-DIVIDED by the scale factor, which the mounted body multiplies back
    //	out. The shrunk viewport rasterizes only the reduced sub-rect.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f),
                        Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));
    //	R4's own reset back to full viewport before the blur passes.
    RCache.reset_ViewportSizeOverride();

    //	Save this frame's raw (pre-blur) AO into the history buffer for next
    //	frame's temporal blend - R4's CopyResource(rt_ssfx_ao<- rt_ssfx_temp).
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_ssfx_copy_direct(rt_ssfx_temp, rt_ssfx_ao) && m_ssfx_copy_ready)
    {
        r5_set_single_RT(rt_ssfx_ao->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_ao, "ssfx_ao history save");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_TEMP]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    }

    //	Four blur passes, R4's exact target/constant sequence: temp -> temp3 -> temp ->
    //	temp3 -> temp, ending on rt_ssfx_temp, the buffer the final combine reads as
    //	"ssfx_ao" (blender_combine.cpp: r_dx10Texture("ssfx_ao", r2_RT_ssfx_temp)), NOT
    //	rt_ssfx_ao (the history copy above). All four run at the FULL viewport (R4 resets to
    //	w,h before blur phase 1 too, r4_rendertarget_phase_ssao.cpp). ssfx_ao_blur.ps's
    //	blur_setup.x differs from the build's ao_setup.x: it divides tc to re-locate the
    //	build's reduced-size result inside the full-size target (`tc = I.tc0 /
    //	blur_setup.x`), so it carries the SAME ScaleFactor the build rasterized at on phase
    //	1 only (ps_ssfx_ao.x there, a literal 1 on phases 2-4 once the output fills the
    //	texture), as R4. blur_setup.zw carries scale_X/scale_Y, the REDUCED dimensions, on
    //	every phase (R4's literal too): the kernel step is sized to the content's actual
    //	resolution.
    auto blur_pass = [&](ref_rt& dst, STextureList* tex, float blur_x, float y)
    {
        r5_set_single_RT(dst->pRT, nullptr);
        //	Full viewport on all four phases (the build's override was reset above).
        r5_open_overwrite(dst, "ssfx_ao blur");
        RCache.set_VS(g_ssfxao_blur.vs);
        r5_set_pass(g_ssfxao_blur.state, g_ssfxao_blur.ps, "r5_ssfx_ao_blur", &g_ssfxao_blur.table, tex);
        RCache.set_c("blur_setup", blur_x, y, scale_X, scale_Y);
        RCache.set_c("ao_setup", ps_ssfx_ao.x, ps_ssfx_ao.y, ps_ssfx_ao.z, ps_ssfx_ao.w);
        //	R4 resets the coordinate range to the full [0,1] before blur 1, so the
        //	blur family's quad carries R4's unscaled coordinates.
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
    };
    {
        R5_PHASE(R5P_ssfx_ao_blur);
        blur_pass(rt_ssfx_temp3, g_ssfxao_blur.tex[0], ScaleFactor, 0.25f);
        blur_pass(rt_ssfx_temp, g_ssfxao_blur.tex[1], 1.f, 0.5f);
        blur_pass(rt_ssfx_temp3, g_ssfxao_blur.tex[0], 1.f, 0.75f);
        blur_pass(rt_ssfx_temp, g_ssfxao_blur.tex[1], 1.f, 1.f);
    }

    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	R4's screen-space indirect-light arm: same shape as the AO section (two shaders,
//	two-list blur alternation, the same reduced-viewport scale). This arm's own scale
//	ships far from the no-op value, so it is live at the shipped default.
//
//	The body's distance/HUD/flora setup vector (ssfx_il_setup2) comes from the standard
//	constant binder (ps_ssfx_il_setup1) that the table's reflection attaches, as in R4.
//	It must NOT be overwritten here: zeroing it turns the body's distance gate into
//	"nothing is in range" and the bounce output goes black.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxil_build;
//	Lists: [0] reads rt_ssfx_temp2, [1] reads rt_ssfx_temp3.
static R5Pass<STextureList* [2]> g_ssfxil_blur;

BOOL CRenderTarget::ssfxil_init()
{
    if (!r5_rt_has_image(rt_ssfx_temp2) || !r5_rt_has_image(rt_ssfx_temp3) || !r5_rt_has_image(rt_ssfx_il))
        return FALSE;
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	Build - r3\ssfx_il.ps (CBlender_ssfx_ao E[3], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_il", "r5_ssfx_il", g_ssfxil_build.table, g_ssfxil_build.ps, g_ssfxil_build.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxil_build.table, "smp_nofilter", g_ssfxil_build.state))
        return FALSE;

    //	Blur - r3\ssfx_il_blur.ps, ONE shader, reused four times (E[4]/E[5]
    //	both compile "ssfx_il_blur" - blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_il_blur", "r5_ssfx_il_blur", g_ssfxil_blur.table, g_ssfxil_blur.ps, g_ssfxil_blur.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxil_blur.table, "smp_nofilter", g_ssfxil_blur.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxil_build.table, "s_position",
                                                  "VK ssfx_il: 's_position' missing from ssfx_il reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxil_build.tex);
    g_ssfxil_build.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxil_build.tex, *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxil_build.tex, g_ssfxil_build.table, "s_accumulator", rt_Accumulator);
    r5_bind_rt(*g_ssfxil_build.tex, g_ssfxil_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxil_build.tex, g_ssfxil_build.table, "ssfx_ao", rt_ssfx_il);
    r5_bind_rt(*g_ssfxil_build.tex, g_ssfxil_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_tex(*g_ssfxil_build.tex, g_ssfxil_build.table, "jitter0", r5_shared_ssao_jitter(0));

    const R_constant* c_img_b = r5_require_constant(g_ssfxil_blur.table, "ao_image",
                                                    "VK ssfx_il: 'ao_image' missing from ssfx_il_blur reflection");
    if (!c_img_b)
        return FALSE;
    xr_delete(g_ssfxil_blur.tex[0]);
    xr_delete(g_ssfxil_blur.tex[1]);
    g_ssfxil_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxil_blur.tex[0], *c_img_b, rt_ssfx_temp2->pTexture);
    r5_bind_rt(*g_ssfxil_blur.tex[0], g_ssfxil_blur.table, "s_motion_vectors", rt_MotionVectors);
    g_ssfxil_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxil_blur.tex[1], *c_img_b, rt_ssfx_temp3->pTexture);
    r5_bind_rt(*g_ssfxil_blur.tex[1], g_ssfxil_blur.table, "s_motion_vectors", rt_MotionVectors);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_il: ready");
    return TRUE;
}

//	R4's phase_ssfx_il, called from the CRender::Render call site under R4's exact gate
//	(r4_rendertarget_phase_combine.cpp: `if (o.ssfx_il && ps_ssfx_il.y > 0)`).
//	Returns TRUE iff it drew.
BOOL CRenderTarget::phase_ssfx_il()
{
    r5_stage_ensure(m_ssfxil_ready, m_ssfxil_failed, [&]
                    {
                        return ssfxil_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_il: setup failed, SSFX IL disabled");
                    });
    if (!m_ssfxil_ready)
        return FALSE;

    R5_PHASE(R5P_ssfx_il);
    RCache.set_VS(g_ssfxil_build.vs);

    //	Same reduced-viewport build as the AO arm above.
    const float ScaleFactor = r5_clamp_finite(ps_ssfx_il.x, 1.0f, 8.0f);
    const float scale_X = float(Device.dwWidth) / ScaleFactor;
    const float scale_Y = float(Device.dwHeight) / ScaleFactor;
    r5_set_single_RT(rt_ssfx_temp2->pRT, nullptr);
    //	ScaleFactor == 1 only, as for AO's build above.
    r5_open_overwrite(rt_ssfx_temp2, "ssfx_il build", ScaleFactor == 1.0f, scale_X, scale_Y);
    r5_set_pass(g_ssfxil_build.state, g_ssfxil_build.ps, "r5_ssfx_il", &g_ssfxil_build.table,
                g_ssfxil_build.tex);
    RCache.set_ViewportSizeOverride(scale_X, scale_Y);
    RCache.set_c("ao_setup", ps_ssfx_il.x, ps_ssfx_il.y, ps_ssfx_il.z, ps_ssfx_il.w);
    RCache.set_c("m_current", Device.mProject);
    {
        Fmatrix m_previous_il;
        m_previous_il.mul(RImplementation.m_prev_full, Device.mInvView);
        RCache.set_c("m_previous", m_previous_il);
    }
    //	R4's build quad: full device positions, coordinate range pre-divided by
    //	the scale factor, which the mounted body multiplies back out.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f),
                        Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));

    //	Save this frame's raw (pre-blur) IL into the history buffer (R4's
    //	CopyResource(rt_ssfx_il<-rt_ssfx_temp2)). R4's resource copy cannot be clipped by a
    //	viewport; R5's stand-in is a real draw, so the reduced viewport must not be in force
    //	for it or the history buffer receives only the sub-rect. It is restored right after
    //	because the blurs below still need it.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_ssfx_copy_direct(rt_ssfx_temp2, rt_ssfx_il) && m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_TEMP2])
    {
        RCache.reset_ViewportSizeOverride();
        r5_set_single_RT(rt_ssfx_il->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_il, "ssfx_il history save");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_TEMP2]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
        RCache.set_ViewportSizeOverride(scale_X, scale_Y);
    }

    //	Four blur passes over the pair, ending on rt_ssfx_temp2, the buffer the final combine
    //	reads as this arm's result, NOT the history copy above. Unlike AO, R4 holds the
    //	REDUCED viewport across all four and resets only at the end, so the coordinate range
    //	stays pre-divided and the re-locate divisor is a literal 1 throughout. blur_setup.zw
    //	carries the reduced extent on every phase: the kernel step is sized to the content's
    //	actual resolution.
    auto blur_pass = [&](ref_rt& dst, STextureList* tex, float y)
    {
        r5_set_single_RT(dst->pRT, nullptr);
        //	The build's reduced viewport is still in force here (and read live by
        //	the helper), so only ScaleFactor == 1 is a whole-target write.
        r5_open_overwrite(dst, "ssfx_il blur", ScaleFactor == 1.0f);
        RCache.set_VS(g_ssfxil_blur.vs);
        r5_set_pass(g_ssfxil_blur.state, g_ssfxil_blur.ps, "r5_ssfx_il_blur", &g_ssfxil_blur.table, tex);
        //	R4's own literal: the re-locate divisor is 1 on every phase, because
        //	the quad above already carries the reduced range.
        RCache.set_c("blur_setup", 1.f, y, scale_X, scale_Y);
        RCache.set_c("ao_setup", ps_ssfx_il.x, ps_ssfx_il.y, ps_ssfx_il.z, ps_ssfx_il.w);
        //	R4 never resets the coordinate range between build and blur here, so
        //	all four carry the same pre-divided range the build used.
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f),
                            Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));
    };
    blur_pass(rt_ssfx_temp3, g_ssfxil_blur.tex[0], 0.25f);
    blur_pass(rt_ssfx_temp2, g_ssfxil_blur.tex[1], 0.5f);
    blur_pass(rt_ssfx_temp3, g_ssfxil_blur.tex[0], 0.75f);
    blur_pass(rt_ssfx_temp2, g_ssfxil_blur.tex[1], 1.f);

    //	R4 resets only here, after the last blur: the reduced viewport is held
    //	across all four.
    RCache.reset_ViewportSizeOverride();

    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	R4's bloom arm, the exclusive counterpart of phase_pp_chain's pp_bloom arm (see that
//	block's gate for the pairing this call site completes).
//
//	Five shaders: the build blender compiles two pass names (a build shader and a combine
//	shader). The upsample name is shared by two blender objects, so it is compiled once and
//	drives seven texture lists.
//
//	Every target is created at its OWN mip resolution, not full screen. R4's per-draw
//	viewport calls here match the viewport to each target's size (unlike the AO/IL build
//	passes, which shrink a full-size target's raster extent), so binding a smaller target
//	already gives the correct viewport.
//
//	The emissive source has a producer: the emissive scene pass redraws its collected list
//	into that target earlier in the frame, gated on the same option. The final result is
//	OFFERED to the final combine under R4's registered name, but whether anything reads it
//	is the CORPUS's decision: the mounted body picks between the SSFX and core bloom inputs
//	on a define this install leaves unset, so the bind is reflection-optional and lands
//	when a mod flips it. pp_bloom's own output is a parity-correct dead output: R4 still
//	schedules that pass in its non-SSFX arm, and its registrations are dropped when no
//	active body reads them.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxbloom_build;
static R5Pass<> g_ssfxbloom_combine;
static R5Pass<> g_ssfxbloom_flares;
//	R4's rt_Down[6]/case0-5 - blender_bloom_build.cpp.
static R5Pass<STextureList* [6]> g_ssfxbloom_downsample;
//	R4's rt_Up[5]/case0-4 - blender_bloom_build.cpp.
static R5Pass<STextureList* [5]> g_ssfxbloom_upsample;
//	R4's rt_LensBlur[2]/CBlender_ssfx_bloom_lens E[1]/E[2] -
//	blender_bloom_build.cpp. Source lists only: the upsample pass draws them.
static R5Pass<STextureList* [2]> g_ssfxbloom_lensblur;

//	Shared static file assets both ssfx_bloom_combine.ps ("s_starburst"/
//	"s_lenscolors"/"s_ssfx_lensdirt") and ssfx_bloom_flares.ps ("s_lenscolors")
//	sample - R4's own "fx\lens_colors" bind is the SAME path in both blenders,
//	so one shared load, not two independent ones.
static const struct
{
    LPCSTR cname;
    LPCSTR path;
} g_ssfxbloom_assets[3] = {
    {"s_starburst", "fx\\starburst"},
    {"s_lenscolors", "fx\\lens_colors"},
    {"s_ssfx_lensdirt", "fx\\lens_dirt"},
};
static ref_texture g_ssfxbloom_asset_tex[3];

//	FS.exist before .create(): a CTexture handle is truthy even for a missing asset (same
//	reason as the gasmask normal maps, ppgasmask_dudv_init). Binds every name from
//	g_ssfxbloom_assets that `table` reflects; a name the shader does not declare (flares
//	has no "s_starburst"/"s_ssfx_lensdirt") is skipped, not an error.
static u32 r5_ssfxbloom_bind_assets(STextureList* list, R_constant_table& table)
{
    u32 missing = 0;
    for (u32 i = 0; i < 3; ++i)
    {
        R_constant* c = table.get(g_ssfxbloom_assets[i].cname);
        if (!c)
            continue;
        string_path fn;
        if (!FS.exist(fn, "$game_textures$", g_ssfxbloom_assets[i].path, ".dds"))
        {
            ++missing;
            continue;
        }
        if (!g_ssfxbloom_asset_tex[i])
            g_ssfxbloom_asset_tex[i].create(g_ssfxbloom_assets[i].path);
        r5_bind_tex(*list, *c, g_ssfxbloom_asset_tex[i]);
    }
    return missing;
}

void r5_ssfxbloom_shutdown()
{
    for (ref_texture& t : g_ssfxbloom_asset_tex)
        t.destroy();
}

BOOL CRenderTarget::ssfxbloom_init()
{
    for (const ref_rt* rt : {&rt_ssfx_bloom1, &rt_ssfx_bloom_emissive, &rt_ssfx_bloom_lens, &rt_ssfx_bloom_tmp2,
                             &rt_ssfx_bloom_tmp4, &rt_ssfx_bloom_tmp8, &rt_ssfx_bloom_tmp16, &rt_ssfx_bloom_tmp32,
                             &rt_ssfx_bloom_tmp64, &rt_ssfx_bloom_tmp32_2, &rt_ssfx_bloom_tmp16_2,
                             &rt_ssfx_bloom_tmp8_2, &rt_ssfx_bloom_tmp4_2})
        if (!r5_rt_has_image(*rt))
            return FALSE;

    if (!pp_stage_init("stub_screen_space", "ssfx_bloom", "r5_ssfx_bloom", g_ssfxbloom_build.table, g_ssfxbloom_build.ps, g_ssfxbloom_build.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxbloom_build.table, "smp_linear", g_ssfxbloom_build.state))
        return FALSE;
    if (!pp_stage_init("stub_screen_space", "ssfx_bloom_combine", "r5_ssfx_bloom_combine", g_ssfxbloom_combine.table, g_ssfxbloom_combine.ps, g_ssfxbloom_combine.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxbloom_combine.table, "smp_rtlinear", g_ssfxbloom_combine.state))
        return FALSE;
    if (!pp_stage_init("stub_screen_space", "ssfx_bloom_flares", "r5_ssfx_bloom_flares", g_ssfxbloom_flares.table, g_ssfxbloom_flares.ps, g_ssfxbloom_flares.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxbloom_flares.table, "smp_rtlinear", g_ssfxbloom_flares.state))
        return FALSE;
    if (!pp_stage_init("stub_screen_space", "ssfx_bloom_downsample", "r5_ssfx_bloom_downsample", g_ssfxbloom_downsample.table, g_ssfxbloom_downsample.ps, g_ssfxbloom_downsample.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxbloom_downsample.table, "smp_rtlinear", g_ssfxbloom_downsample.state))
        return FALSE;
    if (!pp_stage_init("stub_screen_space", "ssfx_bloom_upsample", "r5_ssfx_bloom_upsample", g_ssfxbloom_upsample.table, g_ssfxbloom_upsample.ps, g_ssfxbloom_upsample.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxbloom_upsample.table, "smp_rtlinear", g_ssfxbloom_upsample.state))
        return FALSE;

    //	Build: CBlender_ssfx_bloom_build E[0].
    xr_delete(g_ssfxbloom_build.tex);
    g_ssfxbloom_build.tex = xr_new<STextureList>();
    r5_bind_rt(*g_ssfxbloom_build.tex, g_ssfxbloom_build.table, "s_position", rt_Position);
    r5_bind_rt(*g_ssfxbloom_build.tex, g_ssfxbloom_build.table, "s_scene", rt_blur_2);
    r5_bind_rt(*g_ssfxbloom_build.tex, g_ssfxbloom_build.table, "s_emissive", rt_ssfx_bloom_emissive);
    r5_bind_rt(*g_ssfxbloom_build.tex, g_ssfxbloom_build.table, "s_hud_mask", rt_MotionVectors);

    //	Combine: E[1]. R4's blender names the completed pyramid s_bloom, while the GAMMA SSS24 and Atmospherics
    //	ssfx_bloom_combine.ps declare s_ssfx_bloom, so both names are bound and the one the body lacks is skipped.
    //	s_starburst/s_lenscolors/s_ssfx_lensdirt are R4 static fx\ assets bound via r5_ssfxbloom_bind_assets
    //	(FS.exist-checked; absence degrades only that slot). s_emissive is offered as R4 registers it on E[1], but
    //	the GAMMA body does not declare it: the emissive contribution reaches this pass in the alpha of the bloom
    //	pyramid.
    xr_delete(g_ssfxbloom_combine.tex);
    g_ssfxbloom_combine.tex = xr_new<STextureList>();
    r5_bind_rt(*g_ssfxbloom_combine.tex, g_ssfxbloom_combine.table, "s_bloom", rt_ssfx_bloom_tmp2);
    r5_bind_rt(*g_ssfxbloom_combine.tex, g_ssfxbloom_combine.table, "s_ssfx_bloom", rt_ssfx_bloom_tmp2);
    r5_bind_rt(*g_ssfxbloom_combine.tex, g_ssfxbloom_combine.table, "s_bloom_lens", rt_ssfx_bloom_lens);
    r5_bind_rt(*g_ssfxbloom_combine.tex, g_ssfxbloom_combine.table, "s_emissive", rt_ssfx_bloom_emissive);
    {
        const u32 missing = r5_ssfxbloom_bind_assets(g_ssfxbloom_combine.tex, g_ssfxbloom_combine.table);
        if (missing)
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK ssfx_bloom: %u/3 lens assets (starburst/lens_colors/lens_dirt) not found under "
                                                                                                                 "$game_textures$\\fx, those slots read the stand-in",
                        missing);
    }

    //	Flares: CBlender_ssfx_bloom_lens E[0]. s_lenscolors is the same "fx\lens_colors" asset
    //	as combine above (shared g_ssfxbloom_asset_tex via r5_ssfxbloom_bind_assets).
    xr_delete(g_ssfxbloom_flares.tex);
    g_ssfxbloom_flares.tex = xr_new<STextureList>();
    r5_bind_rt(*g_ssfxbloom_flares.tex, g_ssfxbloom_flares.table, "s_emissive", rt_ssfx_bloom_emissive);
    r5_ssfxbloom_bind_assets(g_ssfxbloom_flares.tex, g_ssfxbloom_flares.table);

    //	Downsample, R4's six sources: bloom1, tmp2, tmp4, tmp8, tmp16, tmp32.
    ref_rt* down_src[6] = {&rt_ssfx_bloom1, &rt_ssfx_bloom_tmp2, &rt_ssfx_bloom_tmp4,
                           &rt_ssfx_bloom_tmp8, &rt_ssfx_bloom_tmp16, &rt_ssfx_bloom_tmp32};
    for (u32 i = 0; i < 6; ++i)
    {
        xr_delete(g_ssfxbloom_downsample.tex[i]);
        g_ssfxbloom_downsample.tex[i] = xr_new<STextureList>();
        r5_bind_rt(*g_ssfxbloom_downsample.tex[i], g_ssfxbloom_downsample.table, "s_bloom", *down_src[i]);
    }

    //	Upsample, R4's five (s_downsample, s_bloom) pairs.
    ref_rt* up_ds[5] = {&rt_ssfx_bloom_tmp64, &rt_ssfx_bloom_tmp32, &rt_ssfx_bloom_tmp16,
                        &rt_ssfx_bloom_tmp8, &rt_ssfx_bloom_tmp4};
    ref_rt* up_bl[5] = {&rt_ssfx_bloom_tmp64, &rt_ssfx_bloom_tmp32_2, &rt_ssfx_bloom_tmp16_2,
                        &rt_ssfx_bloom_tmp8_2, &rt_ssfx_bloom_tmp4_2};
    for (u32 i = 0; i < 5; ++i)
    {
        xr_delete(g_ssfxbloom_upsample.tex[i]);
        g_ssfxbloom_upsample.tex[i] = xr_new<STextureList>();
        r5_bind_rt(*g_ssfxbloom_upsample.tex[i], g_ssfxbloom_upsample.table, "s_downsample", *up_ds[i]);
        r5_bind_rt(*g_ssfxbloom_upsample.tex[i], g_ssfxbloom_upsample.table, "s_bloom", *up_bl[i]);
    }

    //	Lens blur, R4's two (s_downsample==s_bloom) self-blur phases: tmp4 then
    //	tmp4_2, both self-referential.
    ref_rt* lens_src[2] = {&rt_ssfx_bloom_tmp4, &rt_ssfx_bloom_tmp4_2};
    for (u32 i = 0; i < 2; ++i)
    {
        xr_delete(g_ssfxbloom_lensblur.tex[i]);
        g_ssfxbloom_lensblur.tex[i] = xr_new<STextureList>();
        r5_bind_rt(*g_ssfxbloom_lensblur.tex[i], g_ssfxbloom_upsample.table, "s_downsample", *lens_src[i]);
        r5_bind_rt(*g_ssfxbloom_lensblur.tex[i], g_ssfxbloom_upsample.table, "s_bloom", *lens_src[i]);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_bloom: ready");
    return TRUE;
}

//	R4's phase_ssfx_bloom, called from phase_pp_chain (declared in r5.h). Every draw
//	targets a correctly sized ref_rt, which alone reproduces R4's per-draw
//	set_viewport_size calls (see the section header).
void CRenderTarget::phase_ssfx_bloom()
{
    r5_stage_ensure(m_ssfxbloom_ready, m_ssfxbloom_failed, [&]
                    {
                        return ssfxbloom_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_bloom: setup failed, SSFX bloom disabled");
                    });
    if (!m_ssfxbloom_ready)
        return;

    const float w = float(Device.dwWidth);
    const float h = float(Device.dwHeight);
    RCache.set_VS(g_ssfxbloom_build.vs);

    //	The emissive source has a producer: CRender::render_scene_emissive redraws its
    //	collected list into rt_ssfx_bloom_emissive earlier this frame (R5P_emissive), under
    //	the same o.ssfx_bloom gate as this function's call site (phase_pp_chain). No re-clear
    //	here: that would wipe the content the BUILD pass below samples as s_emissive. The
    //	target is read-only in this function.

    //	BUILD - CBlender_ssfx_bloom_build E[0].
    r5_set_single_RT(rt_ssfx_bloom1->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_bloom1, "ssfx_bloom build");
    r5_set_pass(g_ssfxbloom_build.state, g_ssfxbloom_build.ps, "r5_ssfx_bloom", &g_ssfxbloom_build.table,
                g_ssfxbloom_build.tex);
    r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(0, 0, 0, 0));

    //	LENS - CBlender_ssfx_bloom_lens, gated on ps_r2_mask_control.x > 0 as R4. E[0] "Lens
    //	Build" writes rt_ssfx_bloom_tmp4 (u_setrt before the E[0] draw in
    //	r4_rendertarget_phase_bloom.cpp; NOT rt_ssfx_bloom_lens, which only the two-phase blur
    //	below targets), then the self-blur reads that and writes tmp4_2 then
    //	rt_ssfx_bloom_lens, the combine pass's "s_bloom_lens" input. When the gate is closed
    //	rt_ssfx_bloom_lens keeps its last-drawn content, as in R4 (no clear on the closed
    //	path).
    if (ps_r2_mask_control.x > 0.f)
    {
        RCache.set_VS(g_ssfxbloom_flares.vs);
        r5_set_single_RT(rt_ssfx_bloom_tmp4->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_bloom_tmp4, "ssfx_bloom flares");
        r5_set_pass(g_ssfxbloom_flares.state, g_ssfxbloom_flares.ps, "r5_ssfx_bloom_flares",
                    &g_ssfxbloom_flares.table, g_ssfxbloom_flares.tex);
        r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                            color_rgba(0, 0, 0, 0));

        ref_rt* lens_dst[2] = {&rt_ssfx_bloom_tmp4_2, &rt_ssfx_bloom_lens};
        RCache.set_VS(g_ssfxbloom_upsample.vs);
        for (u32 lensblur = 0; lensblur < 2; ++lensblur)
        {
            r5_set_single_RT((*lens_dst[lensblur])->pRT, nullptr);
            r5_open_overwrite(*lens_dst[lensblur], "ssfx_bloom lens blur");
            r5_set_pass(g_ssfxbloom_upsample.state, g_ssfxbloom_upsample.ps, "r5_ssfx_bloom_upsample",
                        &g_ssfxbloom_upsample.table, g_ssfxbloom_lensblur.tex[lensblur]);
            RCache.set_c("blur_setup", w / 4.f, h / 4.f, 0.f, 2.f + 3.f * float(lensblur));
            r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                                color_rgba(0, 0, 0, 0));
        }
    }

    //	DOWNSAMPLE - CBlender_ssfx_bloom_downsample E[0-5].
    ref_rt* down_dst[6] = {&rt_ssfx_bloom_tmp2, &rt_ssfx_bloom_tmp4, &rt_ssfx_bloom_tmp8,
                           &rt_ssfx_bloom_tmp16, &rt_ssfx_bloom_tmp32, &rt_ssfx_bloom_tmp64};
    RCache.set_VS(g_ssfxbloom_downsample.vs);
    for (u32 i = 0; i < 6; ++i)
    {
        const float scale = float(1u << (i + 1));
        r5_set_single_RT((*down_dst[i])->pRT, nullptr);
        r5_open_overwrite(*down_dst[i], "ssfx_bloom downsample");
        r5_set_pass(g_ssfxbloom_downsample.state, g_ssfxbloom_downsample.ps, "r5_ssfx_bloom_downsample",
                    &g_ssfxbloom_downsample.table, g_ssfxbloom_downsample.tex[i]);
        RCache.set_c("blur_setup", w / scale, h / scale, 0.f, ps_ssfx_bloom_2.x);
        r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                            color_rgba(0, 0, 0, 0));
    }

    //	UPSAMPLE - CBlender_ssfx_bloom_upsample E[0-4]. Ends on rt_ssfx_bloom_tmp2,
    //	overwriting the downsample cascade's own tmp2 (already consumed as this loop's
    //	source), R4's reuse (rt_Up[4] = &rt_ssfx_bloom_tmp2).
    ref_rt* up_dst[5] = {&rt_ssfx_bloom_tmp32_2, &rt_ssfx_bloom_tmp16_2, &rt_ssfx_bloom_tmp8_2,
                         &rt_ssfx_bloom_tmp4_2, &rt_ssfx_bloom_tmp2};
    RCache.set_VS(g_ssfxbloom_upsample.vs);
    for (u32 i = 0; i < 5; ++i)
    {
        const float scale = float(1u << (5 - i));
        r5_set_single_RT((*up_dst[i])->pRT, nullptr);
        r5_open_overwrite(*up_dst[i], "ssfx_bloom upsample");
        r5_set_pass(g_ssfxbloom_upsample.state, g_ssfxbloom_upsample.ps, "r5_ssfx_bloom_upsample",
                    &g_ssfxbloom_upsample.table, g_ssfxbloom_upsample.tex[i]);
        RCache.set_c("blur_setup", w / scale, h / scale, 0.f, ps_ssfx_bloom_2.x);
        r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                            color_rgba(0, 0, 0, 0));
    }

    //	COMBINE - CBlender_ssfx_bloom_build E[1]. Overwrites rt_ssfx_bloom1, whose build
    //	content the downsample cascade has fully consumed (iteration 0's source).
    RCache.set_VS(g_ssfxbloom_combine.vs);
    r5_set_single_RT(rt_ssfx_bloom1->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_bloom1, "ssfx_bloom combine");
    r5_set_pass(g_ssfxbloom_combine.state, g_ssfxbloom_combine.ps, "r5_ssfx_bloom_combine",
                &g_ssfxbloom_combine.table, g_ssfxbloom_combine.tex);
    if (g_ssfxbloom_combine.table.get("ssfx_bloom_2"))
        RCache.set_c("ssfx_bloom_2", ps_ssfx_bloom_2.x, ps_ssfx_bloom_2.y, ps_ssfx_bloom_2.z, ps_ssfx_bloom_2.w);
    RCache.set_c("mask_control", ps_r2_mask_control.x, ps_r2_mask_control.y, ps_r2_mask_control.z,
                 ps_r2_mask_control.w);
    r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(0, 0, 0, 0));

    //	The pyramid rt_ssfx_bloom1 now holds this frame's content. phase_combine_final's
    //	bloom-source record reads this stamp to tell a live SSFX pick from one that selects a
    //	pyramid this frame never wrote (SVP clear, pre-first-run).
    m_ssfxbloom_frame = Device.dwFrame;
}

//////////////////////////////////////////////////////////////////////////
//	R4's SSFX chain keeps the sun term in rt_Generic_2 and the local-light term in
//	rt_ssfx_volumetric until its mounted combine element runs. The local cones accumulate
//	straight into rt_ssfx_volumetric at o.volsize resolution (1/8 by default) and take the
//	four blur passes there. When the mounted
//	combine body is available, the blurred local term stays reduced and the sun is rendered
//	to rt_ssfx_accum; phase_volumetric_spot combines those inputs back into rt_vol_spot.
//	Otherwise the resize shader provides the local-only upsample path.
//////////////////////////////////////////////////////////////////////////

//	Lists: [0] reads rt_ssfx_volumetric, [1] reads rt_ssfx_volumetric_tmp.
static R5Pass<STextureList* [2]> g_ssfxvolblur;

//	Filtered upsample for installs without the mounted combine. smp_rtlinear, unlike
//	g_SsfxCopyPS's smp_nofilter (AO/IL's same-resolution history copy, where point vs
//	linear makes no difference at a whole-texel offset).
static LPCSTR g_SsfxResizePS =
    "Texture2D s_image;\n"
    "sampler smp_rtlinear;\n"
    "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
    "float4 main(VSOut i) : SV_Target\n"
    "{\n"
    "    return s_image.Sample(smp_rtlinear, i.uv);\n"
    "}\n";
static R5Pass<> g_ssfxresize;

//	Every failure here is MainAndDedicated: a silent latch drops the frame to the
//	local-only upsample path, which is unclamped and visibly different, and a later paired
//	R4/R5 volumetric comparison would blame the march or the blur maths. Each return says
//	which one fired, and the ready line is what a "combine mounted" claim stands on.
BOOL CRenderTarget::ssfxvolcombine_init()
{
    const bool accum_ok = r5_rt_has_image(rt_ssfx_accum), local_ok = r5_rt_has_image(rt_ssfx_volumetric);
    if (!accum_ok || !local_ok)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volcombine: scratch targets unavailable (accum=%s local=%s), mounted combine disabled", accum_ok ? "ok" : "null", local_ok ? "ok" : "null");
        return FALSE;
    }
    if (!pp_stage_init("stub_screen_space", "ssfx_volumetric_combine",
                       "r5_ssfx_volumetric_combine", g_ssfxvolcombine.table,
                       g_ssfxvolcombine.ps, g_ssfxvolcombine.vs))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volcombine: ssfx_volumetric_combine body unavailable, mounted combine disabled");
        return FALSE;
    }
    if (!r5_pp_fixed_function_state(g_ssfxvolcombine.table, "smp_rtlinear",
                                    g_ssfxvolcombine.state))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volcombine: fixed-function state creation failed, mounted combine disabled");
        return FALSE;
    }
    R_constant* c_buffer = g_ssfxvolcombine.table.get("vol_buffer");
    R_constant* c_point = g_ssfxvolcombine.table.get("vol_point");
    if (!c_buffer || !c_point)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volcombine: 'vol_buffer'/'vol_point' missing from ssfx_volumetric_combine reflection, mounted combine disabled");
        return FALSE;
    }
    xr_delete(g_ssfxvolcombine.tex);
    g_ssfxvolcombine.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxvolcombine.tex, *c_buffer, rt_ssfx_accum->pTexture);
    r5_bind_tex(*g_ssfxvolcombine.tex, *c_point, rt_ssfx_volumetric->pTexture);
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_volcombine: ready");
    return TRUE;
}

BOOL CRenderTarget::ssfxvolblur_init()
{
    if (!r5_rt_has_image(rt_ssfx_volumetric) || !r5_rt_has_image(rt_ssfx_volumetric_tmp) ||
        !r5_rt_has_image(rt_vol_spot))
        return FALSE;

    if (!pp_stage_init("stub_screen_space", "ssfx_volumetric_blur", "r5_ssfx_volumetric_blur", g_ssfxvolblur.table, g_ssfxvolblur.ps, g_ssfxvolblur.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxvolblur.table, "smp_rtlinear", g_ssfxvolblur.state))
        return FALSE;
    const R_constant* c_vol = r5_require_constant(g_ssfxvolblur.table, "vol_buffer",
                                                  "VK ssfx_volblur: 'vol_buffer' missing from ssfx_volumetric_blur reflection");
    if (!c_vol)
        return FALSE;
    xr_delete(g_ssfxvolblur.tex[0]);
    xr_delete(g_ssfxvolblur.tex[1]);
    g_ssfxvolblur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxvolblur.tex[0], *c_vol, rt_ssfx_volumetric->pTexture);
    g_ssfxvolblur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxvolblur.tex[1], *c_vol, rt_ssfx_volumetric_tmp->pTexture);

    if (!r5_fullscreen_vs())
        return FALSE;
    VK_StageReflection resize_stage;
    g_ssfxresize.ps = r5_comp_compile(g_SsfxResizePS, "ps_5_0", RC_dest_pixel, resize_stage,
                                      g_ssfxresize.table, "r5_ssfx_resize");
    if (VK_NULL_HANDLE == g_ssfxresize.ps)
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxresize.table, "smp_rtlinear", g_ssfxresize.state))
        return FALSE;
    R_constant* c_img = g_ssfxresize.table.get("s_image");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfxresize.tex);
    g_ssfxresize.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxresize.tex, *c_img, rt_ssfx_volumetric->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_volblur: ready");
    return TRUE;
}

//	R4's phase_ssfx_volumetric_blur, called from CRender::Render right after
//	phase_accumulate (R4's call-site position).
void CRenderTarget::phase_ssfx_volumetric_blur()
{
    r5_stage_ensure(m_ssfxvolblur_ready, m_ssfxvolblur_failed, [&]
                    {
                        return ssfxvolblur_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volblur: setup failed, SSFX volumetric blur disabled");
                    });
    const bool active_local = m_ssfxvolblur_ready && m_ssfxvol_active_frame == Device.dwFrame;
    if (!active_local)
    {
        //	Readers (the rain pass) sample the blurred local term every frame, so
        //	it must read as empty here. Only an active frame rewrites it, so the
        //	clear is needed once per run of inactive frames, not per frame. A failed
        //	setup also lands here: the cones accumulated before the failure would
        //	otherwise stay in the target.
        if (m_vol_blur_dirty && r5_rt_has_image(rt_ssfx_volumetric))
        {
            r5_set_single_RT(rt_ssfx_volumetric->pRT, nullptr);
            RenderScopeVK.ClearNextOpen("ssfx_volblur no local", 0.f);
            RCache.set_RT_apply();
            m_vol_blur_dirty = FALSE;
        }
        return;
    }
    R5_PHASE(R5P_vol_blur);
    m_vol_blur_dirty = TRUE;
    m_vol_sun_written_this_frame = FALSE;
    r5_stage_ensure(m_ssfxvolcombine_ready, m_ssfxvolcombine_failed, [&]
                    {
                        return ssfxvolcombine_init();
                    });
    const bool mounted_combine = m_ssfxvolcombine_ready;

    //	Four-tap blur, R4's element/pixelsize/pixelscale sequence: tmp<-vol, vol<-tmp,
    //	tmp<-vol, vol<-tmp, ending on rt_ssfx_volumetric. blur_setup.xy are the target's OWN
    //	dims (rt_ssfx_volumetric/_tmp are created at m_width/m_height / o.volsize), so
    //	re-deriving from Device.dwWidth/Height by the same divisor tracks whichever
    //	-volumetric1/2/4 switch was passed (default 8).
    const float vw = float(Device.dwWidth) / float(RImplementation.o.volsize);
    const float vh = float(Device.dwHeight) / float(RImplementation.o.volsize);
    const int pixelsize[4] = {0, 1, 1, 2};
    const float pixelscale[4] = {2.f, 0.5f, 2.f, 0.5f};
    for (u32 b = 0; b < 4; ++b)
    {
        ref_rt& dst = (b % 2) ? rt_ssfx_volumetric : rt_ssfx_volumetric_tmp;
        STextureList* src = (b % 2) ? g_ssfxvolblur.tex[1] : g_ssfxvolblur.tex[0];
        r5_set_single_RT(dst->pRT, nullptr);
        r5_open_overwrite(dst, "ssfx_volblur blur");
        RCache.set_VS(g_ssfxvolblur.vs);
        r5_set_pass(g_ssfxvolblur.state, g_ssfxvolblur.ps, "r5_ssfx_volumetric_blur", &g_ssfxvolblur.table, src);
        RCache.set_c("blur_setup", vw, vh, float(pixelsize[b]), pixelscale[b]);
        //	R4's own screen quad in device pixels: the mounted vertex body maps
        //	them to clip space through the extent uploaded with them.
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
    }

    //	With the mounted combine the two completed terms stay separate until
    //	phase_volumetric_spot sums them. rt_ssfx_accum (shared with SSFX TAA)
    //	is cleared by the sun producer, or by the spot pass on a sunless frame,
    //	and rt_vol_spot is overwritten whole by that sum, so neither needs a
    //	pass here.
    if (!mounted_combine)
    {
        //	Installs without the mounted combine body use R5's local-only upsample path.
        r5_set_single_RT(rt_vol_spot->pRT, nullptr);
        r5_open_overwrite(rt_vol_spot, "ssfx_volblur upsample");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfxresize.state, g_ssfxresize.ps, "r5_ssfx_resize", &g_ssfxresize.table,
                    g_ssfxresize.tex);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
        m_vol_spot_written_this_frame = TRUE;
    }
}

//////////////////////////////////////////////////////////////////////////
//	R4's screen-space reflection arm, gated on the SSR option at the CRender::Render call
//	site as R4 gates it.
//
//	One element the blender declares is never referenced by the phase and so is not
//	compiled (as in the AO and IL sections).
//
//	REDUCED-RESOLUTION ARM: when this arm's console var exceeds 1, R4 rasterizes the build
//	and both blurs at 1/scale and restores full resolution only for combine. Both halves
//	are reproduced and both are required: the shrunk viewport decides which pixels
//	rasterize, and the pre-divided coordinate range decides what they sample. The blur
//	body samples the build's output with a raw coordinate and carries no compensating
//	scale constant (unlike the AO and IL blur bodies), so shrinking the viewport alone
//	would leave blur reading a full range across a target whose top-left corner alone
//	holds data.
//
//	Two of the gloss body's uniforms are not set by R4's phase: they are R4 standard-
//	binding globals. The corpus table carries the same binders; the uploads below repeat
//	them from the same cvars.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxssr_build;
//	Lists: [0] reads rt_ssfx, [1] reads rt_ssfx_temp.
static R5Pass<STextureList* [2]> g_ssfxssr_blur;
static R5Pass<> g_ssfxssr_combine;
static R5Pass<> g_ssfxssr_gloss;
//	Gloss.ps's env/sky cubemap pairs. env_s0/env_s1 reuse the composite's g_env0/g_env1
//	(refreshed per frame by dxEnvironmentRender.cpp's OnFrame, shared xrRender);
//	sky_s0/sky_s1 are this section's handles onto r2_T_sky0/r2_T_sky1, the registry names
//	dxEnvironmentRender.cpp already refreshes every frame into $user$sky0/$user$sky1
//	("Water samples these through $user$sky0/1").
static ref_texture g_ssfxssr_sky0, g_ssfxssr_sky1;
static ref_texture g_ssfxssr_blue_noise;

void r5_ssfxssr_shutdown()
{
    g_ssfxssr_sky0.destroy();
    g_ssfxssr_sky1.destroy();
    g_ssfxssr_blue_noise.destroy();
}

//	R4's element registers smp_nofilter alone. Every other sampler of the body, smp_base on the sky cubes among them,
//	runs on the unbound slot's linear, clamped, unbiased default, so the common bank is not used here.
static vkState* r5_ssfxssr_gloss_state(R_constant_table& table)
{
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    if (const R_constant* C = table.get("smp_nofilter"))
        r5_set_sampler(code, u32(C->samp.index), D3DTEXF_POINT, D3DTADDRESS_CLAMP);
    return vkState::Create(code);
}

BOOL CRenderTarget::ssfxssr_init()
{
    if (!r5_rt_has_image(rt_ssfx) || !r5_rt_has_image(rt_ssfx_ssr) || !r5_rt_has_image(rt_ssfx_generic_temp) ||
        !r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_temp2) || !r5_rt_has_image(rt_ssfx_temp3))
        return FALSE;

    //	Build - r3\ssfx_ssr.ps (E[0], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ssr", "r5_ssfx_ssr", g_ssfxssr_build.table, g_ssfxssr_build.ps, g_ssfxssr_build.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxssr_build.table, "smp_nofilter", g_ssfxssr_build.state))
        return FALSE;

    //	Blur - r3\ssfx_ssr_blur.ps, ONE shader, reused twice (E[1]/E[2],
    //	blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ssr_blur", "r5_ssfx_ssr_blur", g_ssfxssr_blur.table, g_ssfxssr_blur.ps, g_ssfxssr_blur.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxssr_blur.table, "smp_nofilter", g_ssfxssr_blur.state))
        return FALSE;

    //	Combine - r3\ssfx_ssr_combine.ps (E[3], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ssr_combine", "r5_ssfx_ssr_combine", g_ssfxssr_combine.table, g_ssfxssr_combine.ps, g_ssfxssr_combine.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxssr_combine.table, "smp_linear", g_ssfxssr_combine.state))
        return FALSE;

    //	Gloss - r3\ssfx_ssr_gloss.ps (E[5], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_ssr_gloss", "r5_ssfx_ssr_gloss", g_ssfxssr_gloss.table, g_ssfxssr_gloss.ps, g_ssfxssr_gloss.vs))
        return FALSE;
    g_ssfxssr_gloss.state = r5_ssfxssr_gloss_state(g_ssfxssr_gloss.table);

    if (!r5_shared_env0())
        r5_shared_env0().create(r2_T_envs0);
    if (!r5_shared_env1())
        r5_shared_env1().create(r2_T_envs1);
    if (!g_ssfxssr_sky0)
        g_ssfxssr_sky0.create(r2_T_sky0);
    if (!g_ssfxssr_sky1)
        g_ssfxssr_sky1.create(r2_T_sky1);
    if (!g_ssfxssr_blue_noise)
        g_ssfxssr_blue_noise.create("fx\\blue_noise");

    const R_constant* c_pos = r5_require_constant(g_ssfxssr_build.table, "s_position",
                                                  "VK ssfx_ssr: 's_position' missing from ssfx_ssr reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxssr_build.tex);
    g_ssfxssr_build.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxssr_build.tex, *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "ssr_image", rt_ssfx_ssr);
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "s_rimage", rt_ssfx_generic_temp);
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "s_gloss_data", rt_ssfx_temp3);
    //	R4's blender does not name s_diffuse here, but DX11 still feeds it when this shader reads it, as Glossy Puddles'
    //	reflection include does: the gloss pass before it binds the albedo, FXC puts s_diffuse on t1 in both, and R4's
    //	set_Textures leaves a skipped register below the list's highest as it was. R5 clears such a slot, so it is bound by
    //	name. The mod finds the puddles on non-PBR terrain by the albedo's alpha.
    r5_bind_rt(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "s_diffuse", rt_Color);
    if (g_ssfxssr_blue_noise)
        r5_bind_tex(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "blue_noise", g_ssfxssr_blue_noise);
    //	The sky cubes the BUILD pass declares (also bound on the gloss table below). Unbound,
    //	r5_ssfx_ssr would draw with sky_s0/t36 and sky_s1/t37 declared and nothing bound, and
    //	the draw-time diagnostic (vkDraw.cpp) reports both as reading the cube stand-in, a flat
    //	substitute for the sky the reflection falls back to when the ray leaves the screen.
    //	r5_bind_tex no-ops when the reflected table lacks the name, so this is inert for
    //	corpora whose build body does not declare them.
    if (g_ssfxssr_sky0)
        r5_bind_tex(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "sky_s0", g_ssfxssr_sky0);
    if (g_ssfxssr_sky1)
        r5_bind_tex(*g_ssfxssr_build.tex, g_ssfxssr_build.table, "sky_s1", g_ssfxssr_sky1);

    //	The blur needs 'ssr_image'. Its other inputs depend on the mounted shader: SSS 24's samples the albedo
    //	as 's_diffuse', the Atmospherics rewrite samples 's_position' and no albedo. R4's blender names ssr_image
    //	and s_diffuse for both blur passes, and DX11 ignores a name the shader does not declare. It never names
    //	s_position, so that one gets the position buffer the build pass reads.
    const R_constant* c_img = r5_require_constant(g_ssfxssr_blur.table, "ssr_image",
                                                  "VK ssfx_ssr: 'ssr_image' missing from ssfx_ssr_blur reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfxssr_blur.tex[0]);
    xr_delete(g_ssfxssr_blur.tex[1]);
    g_ssfxssr_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxssr_blur.tex[0], *c_img, rt_ssfx->pTexture);
    g_ssfxssr_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxssr_blur.tex[1], *c_img, rt_ssfx_temp->pTexture);
    for (STextureList* blur_inputs : {g_ssfxssr_blur.tex[0], g_ssfxssr_blur.tex[1]})
    {
        r5_bind_rt(*blur_inputs, g_ssfxssr_blur.table, "s_diffuse", rt_Color);
        r5_bind_rt(*blur_inputs, g_ssfxssr_blur.table, "s_position", rt_Position);
    }

    //	R3\ssfx_ssr_combine.ps (deployed corpus) declares 'ssr_image'/'s_gloss_data' itself
    //	and samples both unconditionally in main(); it also calls SSFX_get_image()
    //	unconditionally, which samples the include-mediated 's_rimage' global (Sample under
    //	!USE_MSAA, Load under USE_MSAA; either permutation references it). All three are
    //	hard-required, matching R4 blender_blur.cpp (s_rimage->"$user$generic_temp",
    //	ssr_image->r2_RT_ssfx_temp2, s_gloss_data->r2_RT_ssfx_temp3, all bound
    //	unconditionally). 's_position' reaches the shader only via the shared
    //	screenspace_common.h SSFX_get_position/get_depth/get_scene helpers, none of which the
    //	combine body calls, so DXC strips it from reflection; bind it only if present (R4
    //	binds s_position->r2_RT_P unconditionally, for corpus variants that use it).
    R_constant* c_img_c = g_ssfxssr_combine.table.get("ssr_image");
    R_constant* c_gloss_c = g_ssfxssr_combine.table.get("s_gloss_data");
    R_constant* c_rimage_c = g_ssfxssr_combine.table.get("s_rimage");
    if (!c_img_c || !c_gloss_c || !c_rimage_c)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ssr: 'ssr_image'/'s_gloss_data'/'s_rimage' missing from ssfx_ssr_combine reflection");
        return FALSE;
    }
    xr_delete(g_ssfxssr_combine.tex);
    g_ssfxssr_combine.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxssr_combine.tex, *c_img_c, rt_ssfx_temp2->pTexture);
    r5_bind_tex(*g_ssfxssr_combine.tex, *c_gloss_c, rt_ssfx_temp3->pTexture);
    r5_bind_tex(*g_ssfxssr_combine.tex, *c_rimage_c, rt_ssfx_generic_temp->pTexture);
    r5_bind_rt(*g_ssfxssr_combine.tex, g_ssfxssr_combine.table, "s_position", rt_Position);

    xr_delete(g_ssfxssr_gloss.tex);
    g_ssfxssr_gloss.tex = xr_new<STextureList>();
    r5_bind_rt(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "s_position", rt_Position);
    r5_bind_rt(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "s_diffuse", rt_Color);
    r5_bind_rt(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "s_motion_vectors", rt_MotionVectors);
    if (r5_shared_env0())
        r5_bind_tex(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "env_s0", r5_shared_env0());
    if (r5_shared_env1())
        r5_bind_tex(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "env_s1", r5_shared_env1());
    if (g_ssfxssr_sky0)
        r5_bind_tex(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "sky_s0", g_ssfxssr_sky0);
    if (g_ssfxssr_sky1)
        r5_bind_tex(*g_ssfxssr_gloss.tex, g_ssfxssr_gloss.table, "sky_s1", g_ssfxssr_sky1);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_ssr: ready");
    return TRUE;
}

void CRenderTarget::phase_ssfx_ssr()
{
    r5_stage_ensure(m_ssfxssr_ready, m_ssfxssr_failed, [&]
                    {
                        return ssfxssr_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ssr: setup failed, SSFX SSR disabled");
                    });
    if (!m_ssfxssr_ready)
        return;

    //	R4's scale for this arm, clamped as R4 clamps it. Armed unconditionally: at the
    //	shipped default of 1 the override is the device extent and changes nothing.
    const float ScaleFactor = r5_clamp_finite(ps_ssfx_ssr.x, 1.0f, 2.0f);
    const float scale_X = float(Device.dwWidth) / ScaleFactor;
    const float scale_Y = float(Device.dwHeight) / ScaleFactor;

    RCache.set_VS(g_ssfxssr_gloss.vs);

    //	GLOSS - R4's first step, fed to the build and combine passes as "s_gloss_data".
    r5_set_single_RT(rt_ssfx_temp3->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_temp3, "ssfx_ssr gloss");
    r5_set_pass(g_ssfxssr_gloss.state, g_ssfxssr_gloss.ps, "r5_ssfx_ssr_gloss", &g_ssfxssr_gloss.table,
                g_ssfxssr_gloss.tex);
    RCache.set_c("ssfx_ssr_2", ps_ssfx_ssr_2);
    RCache.set_c("ssfx_is_underground", float(ps_ssfx_is_underground), 0.f, 0.f, 0.f);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));

    //	Build. R4 rasterizes this and both blurs at 1/scale when the console var
    //	exceeds 1, restoring full resolution only for combine.
    RCache.set_VS(g_ssfxssr_build.vs);
    r5_set_single_RT(rt_ssfx->pRT, nullptr);
    //	ScaleFactor == 1 only, as for AO's build.
    r5_open_overwrite(rt_ssfx, "ssfx_ssr build", ScaleFactor == 1.0f, scale_X, scale_Y);
    r5_set_pass(g_ssfxssr_build.state, g_ssfxssr_build.ps, "r5_ssfx_ssr", &g_ssfxssr_build.table,
                g_ssfxssr_build.tex);
    RCache.set_ViewportSizeOverride(scale_X, scale_Y);
    RCache.set_c("ssr_setup", ps_ssfx_ssr);
    RCache.set_c("m_current", Device.mProject);
    {
        //	R4's Matrix_previous.mul(m_saved_viewproj, Device.mInvView), the mblur recipe as
        //	phase_ssfx_ao's "m_previous".
        Fmatrix m_previous_ssr;
        m_previous_ssr.mul(RImplementation.m_prev_full, Device.mInvView);
        RCache.set_c("m_previous", m_previous_ssr);
    }
    RCache.set_c("cam_pos", ::Random.randF(-1.f, 1.f), ::Random.randF(-1.f, 1.f), 0.f, 0.f);
    //	R4's build quad: full device positions, coordinate range pre-divided by
    //	the scale factor the shrunk viewport rasterizes at.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));

    //	Save this frame's raw SSR into the persistent reflection history for next frame's
    //	temporal blend (R4's CopyResource(rt_ssfx_ssr<-rt_ssfx)).
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    //	R4's resource copy cannot be clipped by a viewport; R5's stand-in is a real draw, so
    //	the reduced viewport is lifted for it and restored immediately: the blurs below still
    //	need it.
    if (!r5_ssfx_copy_direct(rt_ssfx, rt_ssfx_ssr) && m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_SSFX])
    {
        RCache.reset_ViewportSizeOverride();
        r5_set_single_RT(rt_ssfx_ssr->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_ssr, "ssfx_ssr history save");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_SSFX]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
        RCache.set_ViewportSizeOverride(scale_X, scale_Y);
    }

    //	Blur phase 1/2: rt_ssfx -> rt_ssfx_temp -> rt_ssfx_temp2. Both hold the build's reduced
    //	viewport and carry its pre-divided coordinate range: this body samples the build's
    //	output with a RAW coordinate and no compensating scale, so the range must arrive from
    //	the vertex data, as R4 supplies it. blur_params.zw is the reduced extent on phase 1
    //	and the full buffer size on phase 2, as R4 uploads them.
    RCache.set_VS(g_ssfxssr_blur.vs);
    r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
    //	Both blurs hold the build's reduced viewport: whole-target only at scale 1.
    r5_open_overwrite(rt_ssfx_temp, "ssfx_ssr blur 1", ScaleFactor == 1.0f);
    r5_set_pass(g_ssfxssr_blur.state, g_ssfxssr_blur.ps, "r5_ssfx_ssr_blur", &g_ssfxssr_blur.table,
                g_ssfxssr_blur.tex[0]);
    RCache.set_c("blur_params", 1.f, 0.f, scale_X, scale_Y);
    RCache.set_c("ssr_setup", ps_ssfx_ssr);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));

    r5_set_single_RT(rt_ssfx_temp2->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_temp2, "ssfx_ssr blur 2", ScaleFactor == 1.0f);
    r5_set_pass(g_ssfxssr_blur.state, g_ssfxssr_blur.ps, "r5_ssfx_ssr_blur", &g_ssfxssr_blur.table,
                g_ssfxssr_blur.tex[1]);
    RCache.set_c("blur_params", 0.f, 1.f, float(Device.dwWidth), float(Device.dwHeight));
    RCache.set_c("ssr_setup", ps_ssfx_ssr);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f / ScaleFactor, 1.f / ScaleFactor), color_rgba(0, 0, 0, 255));

    //	Combine (E[3], rendertarget_phase_blur.cpp): writes rt_scene (R4's rt_Generic_0)
    //	directly, the same target the forward pass binds right after this call. R4 restores
    //	the full viewport before combine, which writes the full frame.
    RCache.reset_ViewportSizeOverride();
    RCache.set_VS(g_ssfxssr_combine.vs);
    r5_set_single_RT(rt_scene->pRT, nullptr);
    r5_open_overwrite(rt_scene, "ssfx_ssr combine");
    r5_set_pass(g_ssfxssr_combine.state, g_ssfxssr_combine.ps, "r5_ssfx_ssr_combine", &g_ssfxssr_combine.table,
                g_ssfxssr_combine.tex);
    RCache.set_c("ssr_setup", ps_ssfx_ssr);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

//////////////////////////////////////////////////////////////////////////
//	R4's screen-space directional-shadow arm, gated on the SSS option and its own quality
//	value at the CRender::Render call site (R4's condition). R4's other SSS arm, the
//	local-light producer, is the next section (see phase_ssfx_sss_ext's declaration for
//	the seam).
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxsss_build;
//	Lists: [0] reads rt_ssfx, [1] reads rt_ssfx_temp.
static R5Pass<STextureList* [2]> g_ssfxsss_blur;

BOOL CRenderTarget::ssfxsss_init()
{
    if (!r5_rt_has_image(rt_ssfx_sss) || !r5_rt_has_image(rt_ssfx) || !r5_rt_has_image(rt_ssfx_temp))
        return FALSE;
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	Build - r3\ssfx_sss.ps (E[0], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_sss", "r5_ssfx_sss", g_ssfxsss_build.table, g_ssfxsss_build.ps, g_ssfxsss_build.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxsss_build.table, "smp_nofilter", g_ssfxsss_build.state))
        return FALSE;

    //	Blur - r3\ssfx_sss_blur.ps, ONE shader, reused twice (E[1]/E[2],
    //	blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_sss_blur", "r5_ssfx_sss_blur", g_ssfxsss_blur.table, g_ssfxsss_blur.ps, g_ssfxsss_blur.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxsss_blur.table, "smp_nofilter", g_ssfxsss_blur.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxsss_build.table, "s_position",
                                                  "VK ssfx_sss: 's_position' missing from ssfx_sss reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxsss_build.tex);
    g_ssfxsss_build.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsss_build.tex, *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxsss_build.tex, g_ssfxsss_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxsss_build.tex, g_ssfxsss_build.table, "sss_image", rt_ssfx_sss);
    r5_bind_rt(*g_ssfxsss_build.tex, g_ssfxsss_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_pos_special(g_ssfxsss_build.tex, g_ssfxsss_build.table);
    r5_bind_tex(*g_ssfxsss_build.tex, g_ssfxsss_build.table, "jitter0", r5_shared_ssao_jitter(0));

    const R_constant* c_img = r5_require_constant(g_ssfxsss_blur.table, "sss_image",
                                                  "VK ssfx_sss: 'sss_image' missing from ssfx_sss_blur reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfxsss_blur.tex[0]);
    xr_delete(g_ssfxsss_blur.tex[1]);
    g_ssfxsss_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsss_blur.tex[0], *c_img, rt_ssfx->pTexture);
    g_ssfxsss_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsss_blur.tex[1], *c_img, rt_ssfx_temp->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_sss: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_sss()
{
    r5_stage_ensure(m_ssfxsss_ready, m_ssfxsss_failed, [&]
                    {
                        return ssfxsss_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_sss: setup failed, SSFX SSS disabled");
                    });
    if (!m_ssfxsss_ready)
        return FALSE;

    RCache.set_VS(g_ssfxsss_build.vs);

    //	Build (E[0], rendertarget_phase_blur.cpp).
    r5_set_single_RT(rt_ssfx->pRT, nullptr);
    r5_open_overwrite(rt_ssfx, "ssfx_sss build");
    r5_set_pass(g_ssfxsss_build.state, g_ssfxsss_build.ps, "r5_ssfx_sss", &g_ssfxsss_build.table,
                g_ssfxsss_build.tex);
    RCache.set_c("m_current", Device.mProject);
    {
        //	Same mblur/AO/SSR recipe as phase_ssfx_ao's "m_previous".
        Fmatrix m_previous_sss;
        m_previous_sss.mul(RImplementation.m_prev_full, Device.mInvView);
        RCache.set_c("m_previous", m_previous_sss);
        RCache.set_c("m_prev_to_curr", RImplementation.m_prev_to_curr);
    }
    RCache.set_c("ssfx_sss", ps_ssfx_sss);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    //	Blur phase 1/2 (E[1]/E[2], rendertarget_phase_blur.cpp): rt_ssfx -> rt_ssfx_temp ->
    //	rt_ssfx_sss, blur_setup (0,1,0,0) then (1,0,2,0). With a third component of 2 a mounted
    //	body copies its input, so the first pass is the one that filters. R4 leaves its upload
    //	commented out and most likely reads the second pass's values there, which filters
    //	nothing; R5 keeps the filter. rt_ssfx_sss is also the build's history input, which the
    //	build has finished reading by now.
    r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_temp, "ssfx_sss blur 1");
    RCache.set_VS(g_ssfxsss_blur.vs);
    r5_set_pass(g_ssfxsss_blur.state, g_ssfxsss_blur.ps, "r5_ssfx_sss_blur", &g_ssfxsss_blur.table,
                g_ssfxsss_blur.tex[0]);
    RCache.set_c("blur_setup", 0.f, 1.f, 0.f, 0.f);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    r5_set_single_RT(rt_ssfx_sss->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_sss, "ssfx_sss blur 2");
    RCache.set_VS(g_ssfxsss_blur.vs);
    r5_set_pass(g_ssfxsss_blur.state, g_ssfxsss_blur.ps, "r5_ssfx_sss_blur", &g_ssfxsss_blur.table,
                g_ssfxsss_blur.tex[1]);
    RCache.set_c("blur_setup", 1.f, 0.f, 2.f, 0.f);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    return TRUE;
}

//	R4's "else clear buffer" branch (see this method's declaration).
void CRenderTarget::ssfx_sss_clear()
{
    if (!r5_rt_has_image(rt_ssfx_sss))
        return;
    r5_set_single_RT(rt_ssfx_sss->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("ssfx_sss clear", 1.f, 1.f, 1.f, 1.f);
    RCache.set_RT_apply();
}

//////////////////////////////////////////////////////////////////////////
//	The local-light SSFX shadow producer, gated on the SSS option and its own quality value
//	at the CRender::Render call site (R4's condition).
//
//	R4 tracks its eight per-light slot occupants on the shared light class and dedups a
//	shadowed point light's six faces back to one slot. This renderer has neither seam (its
//	light class already represents a point light's six faces as one instance), so the
//	occupant table is a static side table keyed by light pointer. It is re-validated
//	against the live light list's membership on every call, by pointer VALUE and never by
//	dereference, so a slot whose address is no longer in that list is dropped without
//	touching freed memory. R4 caches two camera distances on the light (distance and
//	distance_lpos); here each walk computes them into its candidate list. The sort is R4's
//	SortLights: priority first, then distance.
//
//	Writes the buffer the local-light accumulation bodies sample: accum_init binds this
//	target to their reflections and phase_accumulate uploads each light's slot by name.
//////////////////////////////////////////////////////////////////////////

//	Lists: [0] builds against rt_ssfx_sss_ext, [1] against rt_ssfx_sss_ext2.
static R5Pass<STextureList* [2]> g_ssfxsssext_build;
static R5Pass<> g_ssfxsssext_combine;

//	Eight-slot occupant table (see the section header for why it lives here rather than on
//	CLight_R5). The frame mirrors R4's sss_currentframe (slot admission is re-evaluated only
//	every third frame).
static CLight_R5* g_ssfxsssext_slot[8] = {};
static u32 g_ssfxsssext_frame = 0;
//	True while the target's contents may differ from a white (unshadowed) image: set
//	whenever a build/combine writes it, cleared by the one-shot white clear. Starts true so
//	freshly created (zero-initialised) targets are cleared before the first consumer reads
//	them. A bank is the history target of one four-slot build (0: rt_ssfx_sss_ext, 1:
//	rt_ssfx_sss_ext2); tmp is the combined mask the light bodies sample.
static bool g_ssfxsssext_bank_dirty[2] = {true, true};
static bool g_ssfxsssext_tmp_dirty = true;

struct SSSExtCandidate
{
    CLight_R5* light;
    float distance;
    //	Linear camera-to-light-position distance (R4's distance_lpos); `distance`
    //	above is the squared registration-sphere metric the sort and the 800
    //	admission test use.
    float distance_lpos;
    s8 priority;
};

//	R4's light::vis.visible for the local-light SSS producer. A point light's
//	six faces are one instance here, so it is visible when any face is - R4's
//	omni-part check. Spot lights have face 0 only. Always TRUE on an SVP
//	frame (light_occq_visible's own contract).
static bool r5_ssfxsssext_visible(CLight_R5* L)
{
    if (L->get_type() != IRender_Light::POINT)
        return RImplementation.light_occq_visible(L, 0);
    for (u32 face = 0; face < 6; face++)
        if (RImplementation.light_occq_visible(L, face))
            return true;
    return false;
}

//	R4's SortLights.
static bool r5_ssfxsssext_sort(const SSSExtCandidate& a, const SSSExtCandidate& b)
{
    if (a.priority != b.priority)
        return a.priority < b.priority;
    return a.distance < b.distance;
}

//	Colour clear to white (1 = unshadowed) of one target. The scope is opened
//	here so the clear lands now, not on whichever pass next touches the target.
static void r5_clear_rt_white(const ref_rt& rt, LPCSTR label)
{
    if (!r5_rt_has_image(rt))
        return;
    r5_set_single_RT(rt->pRT, nullptr);
    RenderScopeVK.ClearNextOpen(label, 1.f, 1.f, 1.f, 1.f);
    RCache.set_RT_apply();
}

void r5_ssfxsssext_shutdown()
{
    for (int slot = 0; slot < 8; slot++)
        g_ssfxsssext_slot[slot] = nullptr;
    g_ssfxsssext_frame = 0;
    g_ssfxsssext_bank_dirty[0] = g_ssfxsssext_bank_dirty[1] = true;
    g_ssfxsssext_tmp_dirty = true;
}

BOOL CRenderTarget::ssfxsssext_init()
{
    if (!r5_rt_has_image(rt_ssfx_sss_ext) || !r5_rt_has_image(rt_ssfx_sss_ext2) || !r5_rt_has_image(rt_ssfx_sss_tmp))
        return FALSE;
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	Missing-asset preflight: local-light SSS is optional GAMMA content, absent on a vanilla
    //	install far more often than broken. Checked directly (same probe shape as
    //	r5_setup_shader_options' o.ssfx_sss install check) so an absent corpus returns FALSE
    //	silently, leaving phase_ssfx_sss_ext's one-time DedicatedOnly line as the only record,
    //	instead of the MainAndDedicated errors the corpus loader raises for every other stage
    //	(which have no install-optional distinction). pp_stage_init below still logs for a
    //	genuine compile/reflection failure on a corpus that exists: that is a real bug and
    //	stays loud.
    string_path ssfxsssext_fn;
    if (!FS.exist(ssfxsssext_fn, "$game_shaders$", "r3\\ssfx_sss_ext", ".ps") ||
        !FS.exist(ssfxsssext_fn, "$game_shaders$", "r3\\ssfx_sss_ext_combine", ".ps"))
        return FALSE;
    //	Build - r3\ssfx_sss_ext.ps (E[0]/E[1], blender_blur.cpp; same pass name/shader for
    //	both, only the "sss_image" texture and the "id_offset" constant differ).
    if (!pp_stage_init("stub_screen_space", "ssfx_sss_ext", "r5_ssfx_sss_ext", g_ssfxsssext_build.table, g_ssfxsssext_build.ps, g_ssfxsssext_build.vs))
        return FALSE;
    if (!r5_ssfx_ao_il_state(g_ssfxsssext_build.table, "smp_nofilter", g_ssfxsssext_build.state))
        return FALSE;

    //	Combine - r3\ssfx_sss_ext_combine.ps (E[2], blender_blur.cpp). No smp_jitter on this
    //	element (R4 declares only smp_nofilter/smp_linear here): plain fixed-function state,
    //	not the AO/IL/SSS jitter variant.
    if (!pp_stage_init("stub_screen_space", "ssfx_sss_ext_combine", "r5_ssfx_sss_ext_combine", g_ssfxsssext_combine.table, g_ssfxsssext_combine.ps, g_ssfxsssext_combine.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxsssext_combine.table, "smp_nofilter", g_ssfxsssext_combine.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxsssext_build.table, "s_position",
                                                  "VK ssfx_sss_ext: 's_position' missing from ssfx_sss_ext reflection");
    if (!c_pos)
        return FALSE;
    //	The per-light payload this producer exists to deliver: a build shader missing either
    //	would still draw (and copy out a history frame) with every light's contribution
    //	silently dropped. Required, not optional, because that is "runs but wrong", not the
    //	logged no-op the guard is for.
    if (!g_ssfxsssext_build.table.get("lights_data") || !g_ssfxsssext_build.table.get("id_offset"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_sss_ext: 'lights_data'/'id_offset' missing from ssfx_sss_ext reflection");
        return FALSE;
    }
    xr_delete(g_ssfxsssext_build.tex[0]);
    xr_delete(g_ssfxsssext_build.tex[1]);
    g_ssfxsssext_build.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsssext_build.tex[0], *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxsssext_build.tex[0], g_ssfxsssext_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxsssext_build.tex[0], g_ssfxsssext_build.table, "sss_image", rt_ssfx_sss_ext);
    r5_bind_rt(*g_ssfxsssext_build.tex[0], g_ssfxsssext_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_pos_special(g_ssfxsssext_build.tex[0], g_ssfxsssext_build.table);
    r5_bind_tex(*g_ssfxsssext_build.tex[0], g_ssfxsssext_build.table, "jitter0", r5_shared_ssao_jitter(0));

    g_ssfxsssext_build.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsssext_build.tex[1], *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxsssext_build.tex[1], g_ssfxsssext_build.table, "s_motion_vectors", rt_MotionVectors);
    r5_bind_rt(*g_ssfxsssext_build.tex[1], g_ssfxsssext_build.table, "sss_image", rt_ssfx_sss_ext2);
    r5_bind_rt(*g_ssfxsssext_build.tex[1], g_ssfxsssext_build.table, "s_prev_pos", rt_ssfx_prevPos);
    r5_bind_pos_special(g_ssfxsssext_build.tex[1], g_ssfxsssext_build.table);
    r5_bind_tex(*g_ssfxsssext_build.tex[1], g_ssfxsssext_build.table, "jitter0", r5_shared_ssao_jitter(0));

    //	Both halves of the combine are required: a combine element missing either input would
    //	still draw with the other treated as absent (an unbound optional slot reads transparent
    //	black), producing a wrong-looking mask instead of the logged no-op the guard asks for.
    R_constant* c_img1 = g_ssfxsssext_combine.table.get("sss_image_1");
    R_constant* c_img2 = g_ssfxsssext_combine.table.get("sss_image_2");
    if (!c_img1 || !c_img2)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_sss_ext: 'sss_image_1'/'sss_image_2' missing from ssfx_sss_ext_combine reflection");
        return FALSE;
    }
    xr_delete(g_ssfxsssext_combine.tex);
    g_ssfxsssext_combine.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxsssext_combine.tex, *c_img1, rt_ssfx_sss_ext->pTexture);
    r5_bind_tex(*g_ssfxsssext_combine.tex, *c_img2, rt_ssfx_sss_ext2->pTexture);

    //	Targets are zero-initialised on creation: force the white clear before any read.
    g_ssfxsssext_bank_dirty[0] = g_ssfxsssext_bank_dirty[1] = true;
    g_ssfxsssext_tmp_dirty = true;

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_sss_ext: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_sss_ext()
{
    r5_stage_ensure(m_ssfxsssext_ready, m_ssfxsssext_failed, [&]
                    {
                        return ssfxsssext_init();
                    },
                    [&]
                    {
                        //	Missing-asset guard: degrade to a logged no-op, never a crash. rt_ssfx_sss_tmp keeps
                        //	whatever it last held (or its create-time zero seed).
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_sss_ext: setup failed, local-light SSS stays idle");
                    });
    if (!m_ssfxsssext_ready)
        return FALSE;

    //	Slot admission/eviction: R4's LightSlot[8] reconciliation loop, adapted per the section
    //	header. Re-evaluated every third frame, R4's sss_currentframe throttle.
    static xr_vector<SSSExtCandidate> candidates;
    //	Census: considered/candidates/admitted are refreshed only on a check_membership walk
    //	(the throttle above), so the printed numbers reflect the last real evaluation. They
    //	are different populations, like the fog census (phase_accumulate): considered is every
    //	light that reached the distance compare (before the 800 m^2 cutoff below), a
    //	denominator proving the gate fired; candidates is the post-cutoff survivor list this
    //	walk sorts and admits from; admitted counts only slots newly assigned this walk.
    //	Occupied count and farthest occupied distance are computed after the reconciliation
    //	loop by scanning every final non-null g_ssfxsssext_slot[] entry, never against the
    //	pre-cutoff gather population, which includes lights nowhere near a slot and would
    //	mislabel a farthest REJECT as a farthest occupied one.
    static u32 g_ssfxsssext_considered = 0;
    static u32 g_ssfxsssext_candidates_seen = 0;
    static u32 g_ssfxsssext_admitted = 0;
    //	R4's FadeOut: the range multiplier within which a light still counts
    //	(and the divisor of its fade band). ssfx_sss.w is console-clamped to
    //	[0, 2], so this is in [1, 3] and never zero.
    const float FadeOut = 1.0f + ps_ssfx_sss.w;
    bool check_membership = false;
    if (Device.dwFrame > g_ssfxsssext_frame)
    {
        check_membership = true;
        g_ssfxsssext_frame = Device.dwFrame + 2;

        candidates.clear();
        g_ssfxsssext_considered = 0;
        for (CLight_R5* L : RImplementation.v_all_lights)
        {
            if (!L || !L->get_active() || !L->is_shadowing())
                continue;
            const IRender_Light::LT type = L->get_type();
            if (type != IRender_Light::POINT && type != IRender_Light::SPOT)
                continue;
            if (L->get_range() <= 1.5f)
                continue;
            if (!r5_ssfxsssext_visible(L))
                continue;
            //	R4's light::distance is SQUARED and metered from the light's registration-sphere
            //	centre (light::get_LOD()); the 800 admission test and SortLights' compare both
            //	read it, not the linear raw-position distance R4 keeps as distance_lpos for the
            //	range-relative priority test just below.
            Fvector sss_sphere_P;
            float sss_sphere_R;
            L->registration_sphere(sss_sphere_P, sss_sphere_R);
            //	R4 slots only lights of LP.v_shadowed, which passed the view-frustum and sector tests. A HUD
            //	light is exempt: registration_sphere() is still HUD-space here and the light rides the camera.
            if (!L->get_hud_mode() && (!RImplementation.ViewBase.testSphere_dirty(sss_sphere_P, sss_sphere_R) ||
                                       !RImplementation.light_visible_from_sectors(L)))
                continue;
            ++g_ssfxsssext_considered;
            const float dist_sq = Device.vCameraPosition.distance_to_sqr(sss_sphere_P);
            if (dist_sq >= 800.f)
                continue;
            const float dist = Device.vCameraPosition.distance_to(L->get_world_position());
            if (dist > L->get_range() * FadeOut)
                continue;
            SSSExtCandidate c;
            c.light = L;
            c.distance = dist_sq;
            c.distance_lpos = dist;
            //	Inside its own range: high priority; in the fade band: low.
            c.priority = (dist <= L->get_range()) ? 0 : 1;
            candidates.push_back(c);
        }
        std::sort(candidates.begin(), candidates.end(), r5_ssfxsssext_sort);
        g_ssfxsssext_candidates_seen = u32(candidates.size());
        g_ssfxsssext_admitted = 0;

        for (const SSSExtCandidate& c : candidates)
        {
            bool add = true;
            int free_slot = -1;
            for (int slot = 0; slot < 8; slot++)
            {
                if (g_ssfxsssext_slot[slot])
                {
                    if (g_ssfxsssext_slot[slot] == c.light)
                    {
                        add = false;
                        break;
                    }
                }
                else if (free_slot < 0)
                    free_slot = slot;
            }
            if (add && free_slot >= 0)
            {
                g_ssfxsssext_slot[free_slot] = c.light;
                ++g_ssfxsssext_admitted;
            }
            else if (add && c.priority <= 0)
            {
                //	All slots full: a high-priority light takes over the low-priority occupant
                //	farthest from the camera. Occupants are read through this walk's candidate
                //	list, never dereferenced (a slot's light may have been destroyed since it was
                //	assigned). An occupant not on the list is released by the reconciliation below,
                //	so it is not a steal target.
                int steal_slot = -1;
                float steal_far = 0.f;
                for (int slot = 0; slot < 8; slot++)
                {
                    for (const SSSExtCandidate& occ : candidates)
                    {
                        if (occ.light != g_ssfxsssext_slot[slot])
                            continue;
                        if (occ.priority >= 1 && occ.distance_lpos > steal_far)
                        {
                            steal_far = occ.distance_lpos;
                            steal_slot = slot;
                        }
                        break;
                    }
                }
                if (steal_slot >= 0)
                {
                    g_ssfxsssext_slot[steal_slot] = c.light;
                    ++g_ssfxsssext_admitted;
                }
            }
        }
    }

    //	alpha 1 is the shader's "unshadowed" early-out (ld.a >= 1): an empty slot
    //	costs no raymarch and cannot shadow from a view-space origin position.
    Fvector4 lights_arr[8];
    for (int slot = 0; slot < 8; slot++)
        lights_arr[slot].set(0.f, 0.f, 0.f, 1.f);

    for (int slot = 0; slot < 8; slot++)
    {
        CLight_R5* L = g_ssfxsssext_slot[slot];
        if (!L)
            continue;

        //	Liveness check BEFORE any dereference: a slot whose address is no longer in the light
        //	list is dropped by pointer-value comparison alone. O(lights) per occupied slot, at
        //	most 8 slots: negligible next to the light-gather walk above.
        bool live = false;
        for (CLight_R5* candidate_live : RImplementation.v_all_lights)
        {
            if (candidate_live == L)
            {
                live = true;
                break;
            }
        }
        if (!live)
        {
            g_ssfxsssext_slot[slot] = nullptr;
            continue;
        }

        //	On an admission frame an occupant that is no longer a candidate leaves too.
        bool remove = check_membership;
        if (check_membership)
        {
            for (const SSSExtCandidate& c : candidates)
            {
                if (c.light == L)
                {
                    remove = false;
                    break;
                }
            }
        }

        const Fvector world_pos = L->get_world_position();
        const float dist = Device.vCameraPosition.distance_to(world_pos);
        if (dist > L->get_range() * FadeOut)
            remove = true;
        //	R4's last-check visibility gate.
        if (!r5_ssfxsssext_visible(L))
            remove = true;

        //	R4 frees the slot on the frame a light fails; lights_arr[slot] stays (0, 0, 0, 1).
        if (!L->get_active() || remove)
            g_ssfxsssext_slot[slot] = nullptr;
        else
        {
            Fvector l_pos;
            Device.mView.transform_tiny(l_pos, world_pos);
            //	R4's MaxAtte reads LightSlot[slot]->distance, the same squared, sphere-metered
            //	quantity the admission test uses (R4 refreshes it with get_LOD() elsewhere; R5 has
            //	no such member, so it is recomputed here). It differs from the linear
            //	raw-position `dist` above (R4's distance_lpos), which only the range-relative
            //	Atte term below reads.
            Fvector sss_slot_sphere_P;
            float sss_slot_sphere_R;
            L->registration_sphere(sss_slot_sphere_P, sss_slot_sphere_R);
            const float dist_sq = Device.vCameraPosition.distance_to_sqr(sss_slot_sphere_P);
            const float max_atte = 1.f - clampr((dist_sq - 780.f) / -100.f, 0.f, 1.f);
            const float atte = 1.f - clampr((dist - L->get_range() * (FadeOut * 0.95f)) / -(L->get_range() / FadeOut), 0.f, 1.f);
            lights_arr[slot].set(l_pos.x, l_pos.y, l_pos.z, std::max(max_atte, atte));
        }
    }

    //	Census (see the declaration for considered/candidates/admitted): occupied and farthest
    //	are both computed here against the final g_ssfxsssext_slot[] state after the
    //	reconciliation loop, not the gather loop's pre-cutoff population, so "farthest" is how
    //	far out the admission radius actually places an occupied slot, never a farthest
    //	REJECT. Same registration-sphere metric as the admission gate, converted to metres.
    if (check_membership)
    {
        u32 occupied = 0;
        float farthest_occupied_sq = -1.f;
        for (int slot = 0; slot < 8; slot++)
        {
            CLight_R5* L = g_ssfxsssext_slot[slot];
            if (!L)
                continue;
            ++occupied;
            Fvector occ_sphere_P;
            float occ_sphere_R;
            L->registration_sphere(occ_sphere_P, occ_sphere_R);
            const float occ_dist_sq = Device.vCameraPosition.distance_to_sqr(occ_sphere_P);
            if (occ_dist_sq > farthest_occupied_sq)
                farthest_occupied_sq = occ_dist_sq;
        }
        string32 farthest_txt;
        if (farthest_occupied_sq < 0.f)
            xr_strcpy(farthest_txt, "n/a");
        else
            xr_sprintf(farthest_txt, sizeof(farthest_txt), "%.1fm", _sqrt(farthest_occupied_sq));
        //	One line per second of device time: this runs every frame.
        static u32 s_last_admission_log_ms = 0;
        const u32 now_ms = Device.dwTimeGlobal;
        if (now_ms - s_last_admission_log_ms >= 1000)
        {
            s_last_admission_log_ms = now_ms;
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_sss_ext admission: %u considered, %u within 28.3m (candidates), %u newly admitted | %u/8 occupied | farthest occupied %s",
                        g_ssfxsssext_considered, g_ssfxsssext_candidates_seen, g_ssfxsssext_admitted,
                        occupied, farthest_txt);
        }
    }

    //	A bank is live only while one of its four slots holds a light the shader would march
    //	(a < 1). An idle bank costs no GPU work; it is whited out once on the occupied ->
    //	empty transition (and on cold start), so Combine reads "unshadowed" from it and a
    //	light re-entering the bank blends against a white history rather than a stale one.
    //	Both targets persist across frames, so the dirty latches follow their contents, not
    //	the frame count.
    bool bank_active[2] = {false, false};
    for (int slot = 0; slot < 8; ++slot)
        if (lights_arr[slot].w < 1.f)
            bank_active[slot >> 2] = true;

    if (!bank_active[0] && g_ssfxsssext_bank_dirty[0])
    {
        r5_clear_rt_white(rt_ssfx_sss_ext, "ssfx_sss_ext clear 0");
        g_ssfxsssext_bank_dirty[0] = false;
    }
    if (!bank_active[1] && g_ssfxsssext_bank_dirty[1])
    {
        r5_clear_rt_white(rt_ssfx_sss_ext2, "ssfx_sss_ext clear 1");
        g_ssfxsssext_bank_dirty[1] = false;
    }

    if (!bank_active[0] && !bank_active[1])
    {
        if (g_ssfxsssext_tmp_dirty)
        {
            ssfx_sss_ext_clear();
            g_ssfxsssext_tmp_dirty = false;
        }
        return TRUE;
    }

    Fmatrix m_previous_sssext;
    m_previous_sssext.mul(RImplementation.m_prev_full, Device.mInvView);

    //	R4's CopyResource(history <- rt_ssfx_sss_tmp). The shared copy stage is initialised
    //	here, not inside the first bank's build: with bank 0 idle, bank 1 is the first to save
    //	and would find it uninitialised and silently drop its history.
    auto save_history = [this](const ref_rt& dst, LPCSTR label)
    {
        r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                        {
                            return ssfx_copy_init();
                        });
        if (r5_ssfx_copy_direct(rt_ssfx_sss_tmp, dst))
            return;
        if (!m_ssfx_copy_ready || !g_ssfx_copy.tex[R5_COPY_SSS_TMP])
            return;
        r5_set_single_RT(dst->pRT, nullptr);
        r5_open_overwrite(dst, label);
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_SSS_TMP]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    };

    //	Build (E[0]/E[1], rendertarget_phase_blur.cpp): same shader, id_offset
    //	picks the four-slot half; writes rt_ssfx_sss_tmp, reading last frame's
    //	history for temporal continuity (same mblur/AO/SSR/SSS "m_previous"
    //	recipe as phase_ssfx_sss above), then saves it into that half's history.
    auto build_bank = [&](int id, STextureList* tex, const ref_rt& history, LPCSTR build_label, LPCSTR save_label)
    {
        r5_set_single_RT(rt_ssfx_sss_tmp->pRT, nullptr);
        RenderScopeVK.ClearNextOpen(build_label, 0.f);
        RCache.set_VS(g_ssfxsssext_build.vs);
        r5_set_pass(g_ssfxsssext_build.state, g_ssfxsssext_build.ps, "r5_ssfx_sss_ext", &g_ssfxsssext_build.table, tex);
        RCache.set_c("m_current", Device.mProject);
        RCache.set_c("m_previous", m_previous_sssext);
        RCache.set_c("m_prev_to_curr", RImplementation.m_prev_to_curr);
        RCache.set_c("ssfx_sss", ps_ssfx_sss);
        RCache.set_c("id_offset", id);
        for (int slot = 0; slot < 8; slot++)
            RCache.set_ca("lights_data", slot, lights_arr[slot]);
        //	R4's own screen quad in device pixels: the mounted vertex body maps
        //	them to clip space through the extent uploaded with them.
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));
        save_history(history, save_label);
    };
    if (bank_active[0])
    {
        build_bank(0, g_ssfxsssext_build.tex[0], rt_ssfx_sss_ext, "ssfx_sss_ext build 0", "ssfx_sss_ext history save 0");
        g_ssfxsssext_bank_dirty[0] = true;
    }
    if (bank_active[1])
    {
        build_bank(1, g_ssfxsssext_build.tex[1], rt_ssfx_sss_ext2, "ssfx_sss_ext build 1", "ssfx_sss_ext history save 1");
        g_ssfxsssext_bank_dirty[1] = true;
    }

    //	Combine (E[2], rendertarget_phase_blur.cpp): reads the two just-saved
    //	histories, writes the final per-light mask back into rt_ssfx_sss_tmp -
    //	no constants, R4's own draw has none either.
    r5_set_single_RT(rt_ssfx_sss_tmp->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("ssfx_sss_ext combine", 0.f);
    RCache.set_VS(g_ssfxsssext_combine.vs);
    r5_set_pass(g_ssfxsssext_combine.state, g_ssfxsssext_combine.ps, "r5_ssfx_sss_ext_combine",
                &g_ssfxsssext_combine.table, g_ssfxsssext_combine.tex);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));
    g_ssfxsssext_tmp_dirty = true;

    return TRUE;
}

//	R4's "else clear buffer" branch (see this method's declaration).
void CRenderTarget::ssfx_sss_ext_clear()
{
    r5_clear_rt_white(rt_ssfx_sss_tmp, "ssfx_sss_ext clear");
}

//////////////////////////////////////////////////////////////////////////
//	Local-light SSFX SSS consumer-side lookup: which of the eight-slot occupant table's
//	entries (g_ssfxsssext_slot) THIS light currently holds, if any. phase_accumulate's
//	per-light constant upload uses it to feed the point/spot accumulation shaders' "sss_id"
//	(R4's light::sss_id, read by blender_light_point.cpp/blender_light_spot.cpp's shader
//	body). A linear 8-slot scan by pointer-value compare, never a dereference of `light`.
//	Gated on the same o.ssfx_sss/ps_ssfx_sss_quality.w>0 condition the CRender::Render call
//	site gates phase_ssfx_sss_ext on (r5_scene.cpp): when that is false the producer never
//	runs, so nothing re-validates the table and its entries may name destroyed lights.
//	While it runs, a new light at a destroyed light's address can still inherit that
//	light's slot without passing the admission filters. That lasts at most two producer
//	calls, until the next admission walk, and only while the new light is active, in range
//	and visible. It is no memory hazard: the producer dereferences an entry only after
//	finding its address in v_all_lights, and traces the slot's shadow towards the new
//	light's own position.
//////////////////////////////////////////////////////////////////////////
s8 r5_ssfxsssext_slot_of(CLight_R5* light)
{
    if (!light || !RImplementation.o.ssfx_sss || ps_ssfx_sss_quality.w <= 0.f)
        return -1;
    for (int slot = 0; slot < 8; slot++)
        if (g_ssfxsssext_slot[slot] == light)
            return s8(slot);
    return -1;
}

//////////////////////////////////////////////////////////////////////////
//	R4's water arm: the blur and waves passes, plus the reflection-BUILD half that
//	phase_ssfx_water_ssr owns below. Both gated on the water option at the CRender::Render
//	call site (R4's condition); see phase_ssfx_water_ssr's declaration for the seam.
//////////////////////////////////////////////////////////////////////////

//	See phase_ssfx_water_ssr's declaration (r5_rendertarget.h) for the full citation.
//	Probes for r3\ssfx_water_ssr.ps independently of the o.ssfx_water flag's own
//	r3\ssfx_water.ps probe (r5_setup_shader_options), a different shader name/file, so a
//	corpus shipping the post-process trio without ssfx_water_ssr degrades cleanly
//	(m_ssfxwaterssr_ready stays FALSE; phase_ssfx_water_ssr clears only).
//
//	Two probes, because they answer about different artefacts: the file probe says whether
//	this install ships the r3\ssfx_water_ssr.ps pixel body; the script-library probe says
//	whether the .s that registers the shader NAME "ssfx_water_ssr" loaded. Neither implies
//	the other, and create() below needs the .s. An unknown shader name is not fatal:
//	CResourceManager::Create (ResourceManager.cpp) substitutes stub_default under USE_VK as
//	under USE_DX10/USE_DX11, so create() on a name the library lacks would silently hand
//	back the stub. The probes refuse that: a wrong shader drawing without a log is worse
//	than a skipped pass.
BOOL CRenderTarget::ssfxwaterssr_init()
{
    //	Every FALSE return leaves s_ssfx_water_ssr null: that is the state
    //	phase_ssfx_water_ssr and Destroy() both read as "no override".
    if (!r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_temp2))
    {
        s_ssfx_water_ssr.destroy();
        return FALSE;
    }

    string_path fn;
    if (!FS.exist(fn, "$game_shaders$", "r3\\ssfx_water_ssr", ".ps"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water_ssr: r3\\ssfx_water_ssr.ps not in this install, water SSR build stays black-seeded");
        s_ssfx_water_ssr.destroy();
        return FALSE;
    }

    if (!DEV->_lua_HasShader("ssfx_water_ssr"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water_ssr: r3\\ssfx_water_ssr.ps present but 'ssfx_water_ssr' is not in the shader script library (script failed to load), water SSR build stays black-seeded");
        s_ssfx_water_ssr.destroy();
        return FALSE;
    }

    //	r4_rendertarget.cpp's CRenderTarget::CRenderTarget creates this shader by name too;
    //	the mesh-material shader/pipeline system (the one every level water/glass/model shader
    //	resolves through, and WaterEntry::e/render_scene_water use) does the rest, with no
    //	manual VS/PS/reflection wiring unlike this file's raw pp_stage_init() stages.
    s_ssfx_water_ssr.create("ssfx_water_ssr");
    if (!s_ssfx_water_ssr._get() || !s_ssfx_water_ssr->E[0]._get() || s_ssfx_water_ssr->E[0]->passes.empty())
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water_ssr: 'ssfx_water_ssr' shader resolved no usable element");
        s_ssfx_water_ssr.destroy();
        return FALSE;
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_water_ssr: ready");
    return TRUE;
}

//	See s_ssfx_water's declaration (r5_rendertarget.h) for R4's citation. Probes the shader
//	SCRIPT, not the pixel shader: o.ssfx_water already answers for r3\ssfx_water.ps at the
//	call site, and the .s decides whether the name "ssfx_water" resolves.
//
//	A miss must not reach create(): the resource manager substitutes stub_default for an
//	unknown name under USE_VK as under USE_DX10/USE_DX11, so an unprobed miss would silently
//	draw water with the stub. Two probes: the file probe says whether the install ships the
//	script, the library probe whether it LOADED (a .s that exists but fails to parse is
//	skipped during LS_Load with a Log line and no shader registered, so the file probe
//	passes and create() would substitute stub_default on the first water frame). Both
//	misses leave s_ssfx_water null, which render_scene_water reads as "keep each visual's
//	own element".
BOOL CRenderTarget::ssfxwater_final_init()
{
    string_path fn;
    if (!FS.exist(fn, "$game_shaders$", "r3\\ssfx_water", ".s"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: r3\\ssfx_water.s not in this install, final water keeps each visual's own element");
        s_ssfx_water.destroy();
        return FALSE;
    }

    if (!DEV->_lua_HasShader("ssfx_water"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: r3\\ssfx_water.s present but 'ssfx_water' is not in the shader script library (script failed to load), final water keeps each visual's own element");
        s_ssfx_water.destroy();
        return FALSE;
    }

    //	R4's line (r4_rendertarget.cpp, `s_ssfx_water.create("ssfx_water")`): the same
    //	mesh-material shader system that resolves every per-visual water element, as
    //	s_ssfx_water_ssr above. No textures argument, as in R4: the script declares its whole
    //	texture/sampler/state set itself.
    s_ssfx_water.create("ssfx_water");
    if (!s_ssfx_water._get() || !s_ssfx_water->E[0]._get() || s_ssfx_water->E[0]->passes.empty())
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: 'ssfx_water' shader resolved no usable element, final water keeps each visual's own element");
        s_ssfx_water.destroy();
        return FALSE;
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_water: ready");
    return TRUE;
}

//	See s_ssfx_ice's own header declaration (r5_rendertarget.h). Same two probes as
//	ssfxwater_final_init and for the same reason (a missing or unloadable script would
//	make CResourceManager::Create hand back stub_default and the water would draw with
//	the stub): r3\ssfx_ice.s on disk AND "ssfx_ice" in the loaded script library. Either
//	miss leaves s_ssfx_ice null, which CRender::ssfx_ice_on() reads as "ordinary water".
BOOL CRenderTarget::ssfx_ice_init()
{
    string_path fn;
    if (!FS.exist(fn, "$game_shaders$", "r3\\ssfx_ice", ".s"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ice: r3\\ssfx_ice.s not in this install, water keeps the ordinary path");
        s_ssfx_ice.destroy();
        return FALSE;
    }

    if (!DEV->_lua_HasShader("ssfx_ice"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ice: r3\\ssfx_ice.s present but 'ssfx_ice' is not in the shader script library (script failed to load), water keeps the ordinary path");
        s_ssfx_ice.destroy();
        return FALSE;
    }

    s_ssfx_ice.create("ssfx_ice");
    if (!s_ssfx_ice._get() || !s_ssfx_ice->E[0]._get() || s_ssfx_ice->E[0]->passes.empty())
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ice: 'ssfx_ice' shader resolved no usable element, water keeps the ordinary path");
        s_ssfx_ice.destroy();
        return FALSE;
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_ice: ready");
    return TRUE;
}

void CRenderTarget::ssfx_ice_ensure()
{
    if (!RImplementation.o.ssfx_ice || m_ssfx_ice_tried)
        return;
    m_ssfx_ice_tried = TRUE;
    ssfx_ice_init();
}

BOOL CRenderTarget::ssfx_ice_snapshot()
{
    if (!Valid() || !FrameLoopVK.m_frame_valid || !rt_Color || !rt_Position || !rt_Heat || !rt_MotionVectors ||
        !rt_Depth || !r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_accum))
        return FALSE;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    if (VK_NULL_HANDLE == cmd)
        return FALSE;

    //	CopyColor is legal mid-G-buffer once the scope is closed; it declines (format or extent
    //	mismatch) with nothing recorded, which leaves the previous frame's content in the
    //	destination - said once, because the ice shader then fades against stale data.
    RenderScopeVK.End(cmd);
    const BOOL color_copied =
        RenderTargetsVK.CopyColor(cmd, (VkImageView)rt_Color->pRT, (VkImageView)rt_ssfx_temp->pRT);
    const BOOL pos_copied =
        RenderTargetsVK.CopyColor(cmd, (VkImageView)rt_Position->pRT, (VkImageView)rt_ssfx_accum->pRT);
    static bool s_ice_copy_declined_logged = false;
    if (!(color_copied && pos_copied) && !s_ice_copy_declined_logged)
    {
        s_ice_copy_declined_logged = true;
        RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "VK ssfx_ice: scene copy declined (colour %u, position %u), the ice water reads stale scene data",
                    u32(color_copied), u32(pos_copied));
    }

    //	Reopen the SAME G-buffer set phase_scene_begin established, LOAD not CLEAR, so what the
    //	scope held survives into the water draw; invalidate_RT is load-bearing for the reason
    //	gbuffer_prehud_snapshot documents (the raw End bypassed RCache, so an unchanged staged
    //	set would otherwise never reopen).
    RCache.invalidate_RT();
    RCache.set_RT(rt_Position->pRT, 0);
    RCache.set_RT(rt_Color->pRT, 1);
    RCache.set_RT(rt_Heat->pRT, 2);
    RCache.set_RT(rt_MotionVectors->pRT, 3);
    RCache.set_ZB(rt_Depth->pZRT);
    RCache.set_RT_apply();
    return color_copied && pos_copied;
}

static bool r5_ui_icons_variant_usable(const ref_shader& shader)
{
    return shader._get() && shader->E[0]._get() && !shader->E[0]->passes.empty() && shader->E[0]->passes[0]._get();
}

BOOL CRenderTarget::ui_icons_init()
{
    if (!DEV->_lua_HasShader("ui_icons"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ui_icons: 'ui_icons' is not in the shader script library, 3D UI icons are not drawn");
        return FALSE;
    }

    const s32 saved_skinning = Engine.External.GetSkinningMode();
    BOOL usable = TRUE;
    for (s32 skinning = -1; skinning <= 4; ++skinning)
    {
        Engine.External.SetSkinningMode(skinning);
        s_ui_icons[skinning + 1].create("ui_icons");
        usable = usable && r5_ui_icons_variant_usable(s_ui_icons[skinning + 1]);
    }
    Engine.External.SetSkinningMode(saved_skinning);

    if (!usable)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ui_icons: a skinning variant resolved no usable element, 3D UI icons are not drawn");
        for (ref_shader& variant : s_ui_icons)
            variant.destroy();
    }
    return usable;
}

Shader* CRenderTarget::ui_icons_shader(s32 skinning)
{
    if (!m_ui_icons_tried)
    {
        m_ui_icons_tried = TRUE;
        m_ui_icons_ready = ui_icons_init();
    }
    return m_ui_icons_ready ? s_ui_icons[skinning + 1]._get() : nullptr;
}

static bool r5_ui3d_nothing_bound(const CRenderTarget::Ui3dBindings& bound)
{
    for (ID3DRenderTargetView* rt : bound.rt)
        if (rt)
            return false;
    return !bound.zb;
}

CRenderTarget::Ui3dBindings CRenderTarget::ui3d_begin()
{
    Ui3dBindings previous;
    for (u32 slot = 0; slot < 4; ++slot)
        previous.rt[slot] = RCache.get_RT(slot);
    previous.zb = RCache.get_ZB();

    //	Slot 0 null means the frame's own scope is the one open.
    ID3DRenderTargetView* const color =
        previous.rt[0] ? previous.rt[0] : (ID3DRenderTargetView*)FrameLoopVK.ActiveColorView();

    //	A frame nothing has drawn into yet still owes its deferred clear. Opening
    //	that scope first takes it here; left pending, the open below would LOAD an
    //	undefined image and ui3d_end's return to the frame target would then take
    //	the clear and wipe the icons.
    if (!previous.rt[0])
        FrameLoopVK.OpenPendingFrameScope();

    //	The depth clear is a load op of the scope open. Opening the colour-only
    //	set first makes the depth-carrying set below a real attachment change,
    //	so the clear lands on that open whatever was bound before.
    r5_set_single_RT(color, nullptr);
    RCache.set_RT_apply();
    RenderScopeVK.ClearDepthNextOpen("ui3d icons");
    r5_set_single_RT(color, rt_Depth->pZRT);
    RCache.set_RT_apply();
    return previous;
}

void CRenderTarget::ui3d_end(const Ui3dBindings& previous)
{
    if (r5_ui3d_nothing_bound(previous))
    {
        RCache.set_RT_present();
        return;
    }
    for (u32 slot = 0; slot < 4; ++slot)
        RCache.set_RT(previous.rt[slot], slot);
    RCache.set_ZB(previous.zb);
}

//	See this method's declaration (r5_rendertarget.h) for the full R4 citation and the
//	world/object/material/camera-constant derivation. Owns R4's shared build + "Save Frame"
//	copy; phase_ssfx_water_blur repeats neither.
BOOL CRenderTarget::phase_ssfx_water_ssr()
{
    r5_stage_ensure(m_ssfxwaterssr_ready, m_ssfxwaterssr_failed, [&]
                    {
                        return ssfxwaterssr_init();
                    });

    //	Dry frame: the only consumer of the saved reflection is the ssfx_water material, drawn
    //	from m_water later this frame, so a frame with no water only needs rt_ssfx_water to
    //	read as R4's black seed. phase_ssfx_water_blur returns before touching
    //	rt_ssfx_temp/temp2 on such a frame, and every other reader of those scratch targets
    //	rewrites them first (the AO/IL seed, the SSR/SSS chains), so they are left alone. The
    //	black stays valid until a wet frame saves a real reflection, so it is written once per
    //	run of dry frames.
    if (RImplementation.m_water.empty())
    {
        if (m_water_ssr_dirty)
        {
            r5_set_single_RT(rt_ssfx_water->pRT, nullptr);
            RenderScopeVK.ClearNextOpen("ssfx_water_ssr dry clear", 0.f, 0.f, 0.f, 1.f);
            RCache.set_RT_apply();
            m_water_ssr_dirty = FALSE;
        }
        return m_ssfxwaterssr_ready;
    }

    m_water_ssr_dirty = TRUE;
    //	R4's clear-then-build on rt_ssfx_temp as ONE scope: always seeded black on
    //	a wet frame even when the SSR material did not resolve (phase_ssfx_water_blur
    //	still runs on !m_water.empty() and samples rt_ssfx_temp), and set_RT_apply
    //	opens it now so the latch is consumed even if no node draws.
    //	set_ViewportSizeOverride limits the draws only, never the clear.
    r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("ssfx_water_ssr", 0.f, 0.f, 0.f, 1.f);
    RCache.set_RT_apply();

    if (m_ssfxwaterssr_ready)
    {
        //	R4's std::sort(mapWater), ascending by distSQ (mapWater's sortKey); WmarkEntry's
        //	by_distSQ_asc lambda (wallmark section) is the same idiom.
        auto by_distSQ_asc = [](const CRender::WaterEntry& a, const CRender::WaterEntry& b)
        {
            return a.distSQ < b.distSQ;
        };
        std::sort(RImplementation.m_water.begin(), RImplementation.m_water.end(), by_distSQ_asc);

        RCache.set_ViewportSizeOverride(float(Device.dwWidth) / ps_ssfx_water.x, float(Device.dwHeight) / ps_ssfx_water.x);

        //	R4's RCache.set_xform_world(Fidentity) before the drain: every node below also
        //	carries an identity world (WaterEntry has no per-node matrix; see the declaration
        //	for why that matches R4's static-water push).
        RCache.set_xform_world(Fidentity);
        for (CRender::WaterEntry& N : RImplementation.m_water)
        {
            if (!N.v)
                continue;
            RCache.set_Shader(s_ssfx_water_ssr);
            RImplementation.apply_object(RCache, nullptr);
            RCache.apply_lmaterial();
            RCache.set_c("cam_pos", RImplementation.m_prev_cam_pos.x, RImplementation.m_prev_cam_pos.y,
                         RImplementation.m_prev_cam_pos.z, 0.f);
            RCache.set_c("m_current", Device.mProject);
            {
                Fmatrix m_previous_wssr;
                m_previous_wssr.mul(RImplementation.m_prev_full, Device.mInvView);
                RCache.set_c("m_previous", m_previous_wssr);
            }
            const float R = N.v->vis.sphere.R;
            N.v->Render(RCache, calcLOD(R * R / (N.distSQ + EPS), R), RImplementation.phase);
        }
        RCache.reset_ViewportSizeOverride();
    }

    //	"Save Frame": copies the reflection the build above left in rt_ssfx_temp into
    //	rt_ssfx_water, R4's persistent slot for the final water material's later read.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_ssfx_copy_direct(rt_ssfx_temp, rt_ssfx_water) && m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_TEMP])
    {
        r5_set_single_RT(rt_ssfx_water->pRT, nullptr);
        r5_open_overwrite(rt_ssfx_water, "ssfx_water_ssr save frame");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table, g_ssfx_copy.tex[R5_COPY_TEMP]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    }

    return m_ssfxwaterssr_ready;
}

//	Lists: [0] reads rt_ssfx_temp, [1] reads rt_ssfx_temp2.
static R5Pass<STextureList* [2]> g_ssfxwater_blur;
static R5Pass<> g_ssfxwater_noblur;
static R5Pass<> g_ssfxwater_waves;
//	R4's "fx\\water_height" - a plain registry asset, not a $user$ render
//	target.
static ref_texture g_ssfxwater_height;

void r5_ssfxwater_shutdown()
{
    g_ssfxwater_height.destroy();
}

BOOL CRenderTarget::ssfxwater_init()
{
    //	The waves target is the SSS24 module's when it owns the two-pass waves.
    const bool waves_owned = r5_ssfx_water_waves_owned();
    if (!r5_rt_has_image(rt_ssfx_water) || (!waves_owned && !r5_rt_has_image(rt_ssfx_water_waves)) ||
        !r5_rt_has_image(rt_ssfx_temp) || !r5_rt_has_image(rt_ssfx_temp2))
        return FALSE;

    //	Blur - r3\ssfx_water_blur.ps, ONE shader, reused twice (E[0]/E[1],
    //	blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_water_blur", "r5_ssfx_water_blur", g_ssfxwater_blur.table, g_ssfxwater_blur.ps, g_ssfxwater_blur.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxwater_blur.table, "smp_linear", g_ssfxwater_blur.state))
        return FALSE;

    //	No blur - r3\ssfx_water_noblur.ps (E[2], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_water_noblur", "r5_ssfx_water_noblur", g_ssfxwater_noblur.table, g_ssfxwater_noblur.ps, g_ssfxwater_noblur.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxwater_noblur.table, "smp_linear", g_ssfxwater_noblur.state))
        return FALSE;

    //	Waves - r3\ssfx_water_waves.ps (E[5], blender_blur.cpp). Single-pass SSS23 path only;
    //	the SSS24 module draws its own two passes.
    if (!waves_owned)
    {
        if (!pp_stage_init("stub_screen_space", "ssfx_water_waves", "r5_ssfx_water_waves", g_ssfxwater_waves.table, g_ssfxwater_waves.ps, g_ssfxwater_waves.vs))
            return FALSE;
        if (!r5_pp_fixed_function_state(g_ssfxwater_waves.table, "smp_linear", g_ssfxwater_waves.state))
            return FALSE;
    }

    if (!g_ssfxwater_height)
        g_ssfxwater_height.create("fx\\water_height");

    const R_constant* c_blur = r5_require_constant(g_ssfxwater_blur.table, "water_buffer",
                                                   "VK ssfx_water: 'water_buffer' missing from ssfx_water_blur reflection");
    if (!c_blur)
        return FALSE;
    xr_delete(g_ssfxwater_blur.tex[0]);
    xr_delete(g_ssfxwater_blur.tex[1]);
    g_ssfxwater_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxwater_blur.tex[0], *c_blur, rt_ssfx_temp->pTexture);
    g_ssfxwater_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxwater_blur.tex[1], *c_blur, rt_ssfx_temp2->pTexture);

    const R_constant* c_noblur = r5_require_constant(g_ssfxwater_noblur.table, "water_buffer",
                                                     "VK ssfx_water: 'water_buffer' missing from ssfx_water_noblur reflection");
    if (!c_noblur)
        return FALSE;
    xr_delete(g_ssfxwater_noblur.tex);
    g_ssfxwater_noblur.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxwater_noblur.tex, *c_noblur, rt_ssfx_temp2->pTexture);

    //	The waves list is what phase_ssfx_water_waves gates its draw on. A body that generates
    //	the waves procedurally (SSS24's Voronoi ssfx_water_waves.ps reflects no resource) has
    //	nothing to bind, so its list is empty but present; a body that reads 'water_waves'
    //	needs the height texture and is not drawn without it. With the module owning the waves
    //	no list is built: phase_ssfx_water_waves forwards to it before it looks at one.
    xr_delete(g_ssfxwater_waves.tex);
    if (!waves_owned)
    {
        const R_constant* c_waves = g_ssfxwater_waves.table.get("water_waves");
        if (!c_waves)
            g_ssfxwater_waves.tex = xr_new<STextureList>();
        else if (g_ssfxwater_height)
        {
            g_ssfxwater_waves.tex = xr_new<STextureList>();
            r5_bind_tex(*g_ssfxwater_waves.tex, *c_waves, g_ssfxwater_height);
        }
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_water: ready");
    return TRUE;
}

//	Post-process half of the water arm. See phase_ssfx_water_ssr's declaration
//	(r5_rendertarget.h) for the build half and for which phase clears which target. Reads
//	whatever phase_ssfx_water_ssr left in rt_ssfx_temp: a real reflection when its corpus
//	resolved, the R4-matching black seed when not. Returns TRUE iff it ran (the lazy-ready
//	convention of this file's phases).
BOOL CRenderTarget::phase_ssfx_water_blur()
{
    r5_stage_ensure(m_ssfxwater_ready, m_ssfxwater_failed, [&]
                    {
                        return ssfxwater_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: setup failed, SSFX water blur disabled");
                    });
    if (!m_ssfxwater_ready)
        return FALSE;

    //	Dry frame: nothing reads the blur result. The only consumer of rt_ssfx_temp's blurred
    //	reflection ($user$ssfx_temp, s_water_ssr) is the ssfx_water material, which
    //	render_scene_water draws exclusively from m_water (the list phase_ssfx_water_ssr gates
    //	its build on) later this frame, after this phase. Gated AFTER the lazy init above so
    //	shader/state creation stays at its first-frame moment instead of becoming a
    //	first-water-view hitch. On a dry frame phase_ssfx_water_ssr has already left
    //	rt_ssfx_water black, and nothing samples rt_ssfx_temp/temp2 without writing them
    //	first.
    if (RImplementation.m_water.empty())
        return FALSE;

    //	R4's halved viewport, held around BOTH branches below: the pass writes only a quarter
    //	of the target and the quad's coordinate range is halved to match, so the mounted body
    //	reads the same texels as R4's. The two move together. Outside that quarter temp2 holds
    //	alpha 1 (no water) when blurring, from R4's clear, and a copy of the reflection build
    //	when not. temp keeps the build either way, so the draws into temp load it.
    const float half_w = float(Device.dwWidth) / 2.f;
    const float half_h = float(Device.dwHeight) / 2.f;
    RCache.set_ViewportSizeOverride(half_w, half_h);
    if (ps_ssfx_water.y > 0.f)
    {
        RCache.set_VS(g_ssfxwater_blur.vs);
        r5_set_single_RT(rt_ssfx_temp2->pRT, nullptr);
        RenderScopeVK.ClearNextOpen("ssfx_water blur 1", 0.f, 0.f, 0.f, 1.f);
        r5_set_pass(g_ssfxwater_blur.state, g_ssfxwater_blur.ps, "r5_ssfx_water_blur", &g_ssfxwater_blur.table,
                    g_ssfxwater_blur.tex[0]);
        RCache.set_c("blur_setup", 1.f, 0.f, 0.f, 2.f / ps_ssfx_water.x);
        RCache.set_c("ssfx_water", ps_ssfx_water);
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(0.5f, 0.5f), color_rgba(0, 0, 0, 255));

        r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
        r5_set_pass(g_ssfxwater_blur.state, g_ssfxwater_blur.ps, "r5_ssfx_water_blur", &g_ssfxwater_blur.table,
                    g_ssfxwater_blur.tex[1]);
        RCache.set_c("blur_setup", 0.f, 1.f, 0.f, 1.f);
        RCache.set_c("ssfx_water", ps_ssfx_water);
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(0.5f, 0.5f), color_rgba(0, 0, 0, 255));
    }
    else
    {
        r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                        {
                            return ssfx_copy_init();
                        });
        //	R4 copies the resource here, which no viewport clips. R5 draws it, so
        //	the halved viewport is lifted for this blit and restored after.
        if (!r5_ssfx_copy_direct(rt_ssfx_temp, rt_ssfx_temp2))
        {
            if (m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_TEMP])
            {
                RCache.reset_ViewportSizeOverride();
                r5_set_single_RT(rt_ssfx_temp2->pRT, nullptr);
                r5_open_overwrite(rt_ssfx_temp2, "ssfx_water copy temp2<-temp");
                RCache.set_VS(g_comp_vs);
                r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                            g_ssfx_copy.tex[R5_COPY_TEMP]);
                RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
                RCache.set_ViewportSizeOverride(half_w, half_h);
            }
            else
            {
                r5_set_single_RT(rt_ssfx_temp2->pRT, nullptr);
                RenderScopeVK.ClearNextOpen("ssfx_water noblur seed temp2", 0.f, 0.f, 0.f, 1.f);
                RCache.set_RT_apply();
            }
        }

        RCache.set_VS(g_ssfxwater_noblur.vs);
        r5_set_single_RT(rt_ssfx_temp->pRT, nullptr);
        r5_set_pass(g_ssfxwater_noblur.state, g_ssfxwater_noblur.ps, "r5_ssfx_water_noblur",
                    &g_ssfxwater_noblur.table, g_ssfxwater_noblur.tex);
        RCache.set_c("blur_setup", 0.f, 0.f, 0.f, 2.f / ps_ssfx_water.x);
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(0.5f, 0.5f), color_rgba(0, 0, 0, 255));
    }

    //	R4 holds the halved viewport across whichever branch ran and restores it
    //	here.
    RCache.reset_ViewportSizeOverride();

    return TRUE;
}

//	Fully self-contained (see this method's declaration).
void CRenderTarget::phase_ssfx_water_waves()
{
    //	SSS24: the module draws the two-pass waves (height into _tmp, normals + mips into the
    //	256x256 target); this class's single-pass path is untouched. Dry frame:
    //	$user$ssfx_water_waves is sampled only by the ssfx_water material (s_water_height),
    //	drawn from m_water later this frame (rain ripples have their own target,
    //	$user$ssfx_rain_ripples), so skip the rebuild. The SSS24 module's targets are
    //	zero-filled once by r5_ssfx_water_data_prime at frame start, so they are never sampled
    //	uninitialised.
    if (r5_ssfx_water_waves_owned())
    {
        if (!RImplementation.m_water.empty())
            r5_ssfx_water_waves();
        return;
    }
    r5_stage_ensure(m_ssfxwater_ready, m_ssfxwater_failed, [&]
                    {
                        return ssfxwater_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: setup failed, SSFX water waves disabled");
                    });
    if (!m_ssfxwater_ready || !g_ssfxwater_waves.tex || RImplementation.m_water.empty())
        return;

    //	rt_ssfx_water_waves is 512x512 on this path and r5_set_single_RT takes the viewport
    //	from it (the policy stated in the bloom section). R4 draws its waves at 256x256.
    RCache.set_VS(g_ssfxwater_waves.vs);
    r5_set_single_RT(rt_ssfx_water_waves->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_water_waves, "ssfx_water waves");
    r5_set_pass(g_ssfxwater_waves.state, g_ssfxwater_waves.ps, "r5_ssfx_water_waves", &g_ssfxwater_waves.table,
                g_ssfxwater_waves.tex);
    RCache.set_c("wind_setup", g_pGamePersistent->Environment().wind_anim.w,
                 g_pGamePersistent->Environment().CurrentEnv->wind_velocity, 0.f, 0.f);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
    r5_rt_mips(rt_ssfx_water_waves._get());
}

//////////////////////////////////////////////////////////////////////////
//	R4's fog-scattering arm, gated on the fog option and its own scattering value at the
//	CRender::Render call site (R4's condition and position). Fully self-contained (see
//	phase_ssfx_fog_scattering's declaration).
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxfog_main;
//	Lists: [0] reads rt_scene, [1] reads rt_blur_4.
static R5Pass<STextureList* [2]> g_ssfxfog_blur;

BOOL CRenderTarget::ssfxfog_init()
{
    if (!r5_rt_has_image(rt_blur_2) || !r5_rt_has_image(rt_blur_4) || !r5_rt_has_image(rt_ssfx_generic_temp))
        return FALSE;

    //	Main - r3\ssfx_fog_scattering.ps (E[0], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_fog_scattering", "r5_ssfx_fog", g_ssfxfog_main.table, g_ssfxfog_main.ps, g_ssfxfog_main.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxfog_main.table, "smp_nofilter", g_ssfxfog_main.state))
        return FALSE;

    //	Blur - r3\ssfx_fog_scattering_blur.ps, ONE shader, reused twice
    //	(E[2]/E[3], blender_blur.cpp).
    if (!pp_stage_init("stub_screen_space", "ssfx_fog_scattering_blur", "r5_ssfx_fog_blur", g_ssfxfog_blur.table, g_ssfxfog_blur.ps, g_ssfxfog_blur.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxfog_blur.table, "smp_rtlinear", g_ssfxfog_blur.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxfog_main.table, "s_position",
                                                  "VK ssfx_fog: 's_position' missing from ssfx_fog_scattering reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxfog_main.tex);
    g_ssfxfog_main.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxfog_main.tex, *c_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxfog_main.tex, g_ssfxfog_main.table, "s_image", rt_scene);
    r5_bind_rt(*g_ssfxfog_main.tex, g_ssfxfog_main.table, "s_blur_2", rt_blur_2);

    const R_constant* c_img = r5_require_constant(g_ssfxfog_blur.table, "s_image",
                                                  "VK ssfx_fog: 's_image' missing from ssfx_fog_scattering_blur reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfxfog_blur.tex[0]);
    xr_delete(g_ssfxfog_blur.tex[1]);
    g_ssfxfog_blur.tex[0] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxfog_blur.tex[0], *c_img, rt_scene->pTexture);
    g_ssfxfog_blur.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxfog_blur.tex[1], *c_img, rt_blur_4->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_fog: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_fog_scattering()
{
    r5_stage_ensure(m_ssfxfog_ready, m_ssfxfog_failed, [&]
                    {
                        return ssfxfog_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_fog: setup failed, SSFX fog scattering disabled");
                    });
    if (!m_ssfxfog_ready)
        return FALSE;

    RCache.set_VS(g_ssfxfog_blur.vs);

    //	Blur pyramid (E[2]/E[3], rendertarget_phase_blur.cpp): rt_scene -> rt_blur_4 (1/4 res)
    //	-> rt_blur_2 (1/2 res). Both targets are created at their own size in Create(), so
    //	r5_set_single_RT gives the right viewport.
    r5_set_single_RT(rt_blur_4->pRT, nullptr);
    r5_open_overwrite(rt_blur_4, "ssfx_fog blur 4");
    r5_set_pass(g_ssfxfog_blur.state, g_ssfxfog_blur.ps, "r5_ssfx_fog_blur", &g_ssfxfog_blur.table,
                g_ssfxfog_blur.tex[0]);
    RCache.set_c("blur_setup", float(rt_blur_4->dwWidth), float(rt_blur_4->dwHeight), 0.f, 0.f);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    r5_set_single_RT(rt_blur_2->pRT, nullptr);
    r5_open_overwrite(rt_blur_2, "ssfx_fog blur 2");
    r5_set_pass(g_ssfxfog_blur.state, g_ssfxfog_blur.ps, "r5_ssfx_fog_blur", &g_ssfxfog_blur.table,
                g_ssfxfog_blur.tex[1]);
    RCache.set_c("blur_setup", float(rt_blur_2->dwWidth), float(rt_blur_2->dwHeight), 0.f, 0.f);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    //	Main (E[0], rendertarget_phase_blur.cpp): writes rt_ssfx_generic_temp (R5's dest_rt
    //	substitute; SSR's scratch, free by this point in the frame), then copies back into
    //	rt_scene (R4's CopyResource(rt_Generic_0<-dest_rt)).
    r5_set_single_RT(rt_ssfx_generic_temp->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_generic_temp, "ssfx_fog main");
    RCache.set_VS(g_ssfxfog_main.vs);
    r5_set_pass(g_ssfxfog_main.state, g_ssfxfog_main.ps, "r5_ssfx_fog", &g_ssfxfog_main.table, g_ssfxfog_main.tex);
    RCache.set_c("ssfx_scattering_setup", ps_ssfx_fog_scattering, 0.f, 0.f, 0.f);
    //	"ssfx_fog" (screenspace_fog.h's SSFX_CALC_FOG: height/density/sun colour) is R4's
    //	standard-binding global (Blender_Recorder_StandartBinding.cpp, `r_Constant("ssfx_fog",
    //	&ssfx_fog)`), not set by phase_ssfx_fog_scattering itself; it is bound explicitly here
    //	with the same value (ps_ssfx_fog), as SSR does for ssfx_ssr_2/ssfx_is_underground.
    RCache.set_c("ssfx_fog", ps_ssfx_fog);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));
    //	VK chain trace instrument (see g_generic_temp_last_writer*): fog scattering's E[0]
    //	write.
    g_generic_temp_last_writer = "fog_main";
    g_generic_temp_last_writer_frame = Device.dwFrame;

    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_ssfx_copy_direct(rt_ssfx_generic_temp, rt_scene) && m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP])
    {
        r5_set_single_RT(rt_scene->pRT, nullptr);
        r5_open_overwrite(rt_scene, "ssfx_fog copy back");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    }

    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	R4's SSFX motion blur arm. One pixel body, two elements; R4's call site always selects
//	the first and the second is dead in R4 itself. Gated on the motion-blur option and its
//	own intensity at the CRender::Render call site, in R4's position (after fog scattering,
//	before the blur-pyramid rebuild).
//
//	Nothing arbitrates between this pass and the legacy motion blur compiled into the final
//	combine, on either renderer: the legacy arm is a compile-time define gated solely by its
//	own flag. This pass runs early and writes its result back into the scene target; the
//	legacy one runs inside the final combine and reads whatever that target holds by then,
//	so with both enabled they compound. Both default their intensity to a no-op, so a fresh
//	install runs neither. R4's position and gate are the contract; inventing an arbitration
//	R4 lacks would be the parity bug.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxmblur;

BOOL CRenderTarget::ssfxmblur_init()
{
    if (!r5_rt_has_image(rt_ssfx_generic_temp))
        return FALSE;

    //	R4's E[0], the only element R4's call site selects.
    if (!pp_stage_init("stub_screen_space", "ssfx_motion_blur", "r5_ssfx_mblur", g_ssfxmblur.table, g_ssfxmblur.ps, g_ssfxmblur.vs))
        return FALSE;
    //	The shader body samples s_position/s_image/ssfx_motion_vectors with smp_nofilter only.
    //	It also declares an unreferenced local `sampler smp_point` that R4's blender never
    //	binds either (blender_blur.cpp declares only smp_nofilter/smp_linear); left unbound
    //	here too.
    if (!r5_pp_fixed_function_state(g_ssfxmblur.table, "smp_nofilter", g_ssfxmblur.state))
        return FALSE;

    const R_constant* c_pos = r5_require_constant(g_ssfxmblur.table, "s_position",
                                                  "VK ssfx_mblur: 's_position' missing from ssfx_motion_blur reflection");
    if (!c_pos)
        return FALSE;
    xr_delete(g_ssfxmblur.tex);
    g_ssfxmblur.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxmblur.tex, *c_pos, rt_Position->pTexture);
    //	R4's r2_RT_generic0 is R5's rt_scene (the substitute used in the fog section too).
    r5_bind_rt(*g_ssfxmblur.tex, g_ssfxmblur.table, "s_image", rt_scene);
    //	R4's r2_RT_ssfx_motion_vectors is R5's rt_MotionVectors.
    r5_bind_rt(*g_ssfxmblur.tex, g_ssfxmblur.table, "ssfx_motion_vectors", rt_MotionVectors);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_mblur: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_motion_blur()
{
    r5_stage_ensure(m_ssfxmblur_ready, m_ssfxmblur_failed, [&]
                    {
                        return ssfxmblur_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_mblur: setup failed, SSFX motion blur disabled");
                    });
    if (!m_ssfxmblur_ready)
        return FALSE;

    //	The frame-start criterion ("first frame contains no garbage"): R4 has NO such guard
    //	here, its previous view-projection being a function static, initialised once per
    //	process: empty on the first frame, and after a level load the last frame of the
    //	previous level. R5 gates on CaptureFrameHistory's m_history_valid, as
    //	phase_combine_final's motion blur does.
    if (!RImplementation.m_history_valid)
        return FALSE;

    RCache.set_VS(g_ssfxmblur.vs);

    r5_set_single_RT(rt_ssfx_generic_temp->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_generic_temp, "ssfx_mblur");
    r5_set_pass(g_ssfxmblur.state, g_ssfxmblur.ps, "r5_ssfx_mblur", &g_ssfxmblur.table, g_ssfxmblur.tex);

    //	R4's Matrix_current/Matrix_previous: THIS frame's projection alone, and last frame's
    //	full transform composed with THIS frame's inverse view, as in phase_combine_final.
    Fmatrix m_previous_mblur;
    m_previous_mblur.mul(RImplementation.m_prev_full, Device.mInvView);
    RCache.set_c("m_current", Device.mProject);
    RCache.set_c("m_previous", m_previous_mblur);

    //	"ssfx_motionblur" is an R4 standard-binding global, not set by R4's
    //	phase_ssfx_motion_blur; bound explicitly here over the standard binder, as fog
    //	scattering does for "ssfx_fog". "ssfx_timedelta" is left to its binder, which also
    //	supplies the frame index in .y.
    //	After an SVP frame the vectors span two engine frames and ssfx_timedelta one, so the length is halved.
    Fvector4 mblur = ps_ssfx_motionblur;
    if (RImplementation.m_prev_replaced)
        mblur.y *= 0.5f;
    RCache.set_c("ssfx_motionblur", mblur);

    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));
    //	VK chain trace instrument (see g_generic_temp_last_writer*): motion blur's single
    //	draw.
    g_generic_temp_last_writer = "mblur";
    g_generic_temp_last_writer_frame = Device.dwFrame;

    //	R4's HW.pContext->CopyResource(rt_Generic_0<-dest_rt) (rendertarget_phase_blur.cpp):
    //	the shared "ssfx copy back" utility from the fog section, reused; its
    //	rt_ssfx_generic_temp source list already exists.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    //	The blur reaches the frame only through this copy into rt_scene. FALSE, with a throttled
    //	note so a persistent failure is diagnosable, when neither copy path is available.
    if (r5_ssfx_copy_direct(rt_ssfx_generic_temp, rt_scene))
        return TRUE;
    if (m_ssfx_copy_ready && g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP])
    {
        r5_set_single_RT(rt_scene->pRT, nullptr);
        r5_open_overwrite(rt_scene, "ssfx_mblur copy back");
        RCache.set_VS(g_comp_vs);
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfx_copy.tex[R5_COPY_GENERIC_TEMP]);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
        return TRUE;
    }

    static u32 s_mblur_copyfail_last = 0;
    if (RenderDebug::Throttled(s_mblur_copyfail_last, 5000))
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_mblur: copy-back unavailable (%s), this frame's blur never reached "
                                                                                                           "rt_scene - skipping cleanly",
                    m_ssfx_copy_failed ? "ssfx_copy setup failed" : "no texture list");
    return FALSE;
}

//////////////////////////////////////////////////////////////////////////
//	R4's SSFX rain arm, gated on the SSFX rain option ALONE (R4's gate has no intensity or
//	vector check, unlike fog and motion blur above) at the CRender::Render call site, in
//	R4's position.
//
//	This does NOT compete with the vanilla wet-surface rain path and is not arbitrated
//	against it. That path runs unconditionally and wets every surface's shading; this one
//	is a separate additive precompute, a small reduced-resolution refraction buffer that
//	only the rain-splash particle materials sample when drawing splash decals. R4 runs both
//	simultaneously and independently, and so does this.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxrain;

BOOL CRenderTarget::ssfxrain_init()
{
    if (!r5_rt_has_image(rt_ssfx_rain))
        return FALSE;

    //	R4's E[0] - R5's non-MSAA shape.
    if (!pp_stage_init("stub_screen_space", "ssfx_rain", "r5_ssfx_rain", g_ssfxrain.table, g_ssfxrain.ps, g_ssfxrain.vs))
        return FALSE;
    //	The deployed corpus shader samples only through smp_rtlinear; smp_nofilter is declared
    //	by R4's blender but unreferenced by this shader version.
    if (!r5_pp_fixed_function_state(g_ssfxrain.table, "smp_rtlinear", g_ssfxrain.state))
        return FALSE;

    //	Ssfx_color_buffer is the one input the shader body definitely samples -
    //	the required check anchor.
    const R_constant* c_img = r5_require_constant(g_ssfxrain.table, "ssfx_color_buffer",
                                                  "VK ssfx_rain: 'ssfx_color_buffer' missing from ssfx_rain reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ssfxrain.tex);
    g_ssfxrain.tex = xr_new<STextureList>();
    //	R4's r2_RT_generic0 is R5's rt_scene (substitute as in the fog/motion-blur sections).
    r5_bind_tex(*g_ssfxrain.tex, *c_img, rt_scene->pTexture);
    //	s_position: declared by R4's blender for every element but, in this shader version,
    //	sampled only through screenspace_common.h's included helpers, if at all. Optional,
    //	not a hard requirement.
    r5_bind_rt(*g_ssfxrain.tex, g_ssfxrain.table, "s_position", rt_Position);
    //	R4's r2_RT_ssfx_volumetric is R5's rt_ssfx_volumetric, populated earlier this frame by
    //	phase_ssfx_volumetric_blur's CRender::Render call site (R4's ordering: r4_R_render.cpp
    //	runs volumetric blur well before phase_combine's rain slot).
    r5_bind_rt(*g_ssfxrain.tex, g_ssfxrain.table, "volumetric_buffer", rt_ssfx_volumetric);
    //	R4's r2_RT_ssfx_bloom1: exists only when o.ssfx_bloom created it; declared by R4's
    //	blender but unreferenced by the deployed ssfx_rain.ps either way, so the
    //	missing-reflection skip covers the common case. This guard only avoids dereferencing an
    //	uncreated ref_rt on an install with SSFX rain but not SSFX bloom.
    if (rt_ssfx_bloom1)
        r5_bind_rt(*g_ssfxrain.tex, g_ssfxrain.table, "bloom_buffer", rt_ssfx_bloom1);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_rain: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_rain()
{
    r5_stage_ensure(m_ssfxrain_ready, m_ssfxrain_failed, [&]
                    {
                        return ssfxrain_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_rain: setup failed, SSFX rain refraction buffer disabled");
                    });
    if (!m_ssfxrain_ready)
        return FALSE;

    RCache.set_VS(g_ssfxrain.vs);

    //	R4's set_viewport_size(w/8, h/8) + u_setrt(rt_ssfx_rain): r5_set_single_RT derives the
    //	same 1/8 viewport from rt_ssfx_rain's create-time dims. R4 restores the full-res
    //	viewport right after this draw; R5 does not need to, since its next draw
    //	(phase_forward_begin, at this pass's CRender::Render call site) binds its own target
    //	and viewport unconditionally.
    r5_set_single_RT(rt_ssfx_rain->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_rain, "ssfx_rain");
    r5_set_pass(g_ssfxrain.state, g_ssfxrain.ps, "r5_ssfx_rain", &g_ssfxrain.table, g_ssfxrain.tex);
    //	R4's own screen quad in device pixels: the mounted vertex body maps
    //	them to clip space through the extent uploaded with them.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));

    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	R4's SSFX TAA arm, gated on the TAA option and its own quality value at the
//	CRender::Render call site (R4's condition and position): the first stage of the
//	o.ssfx_core post-combine path, reading the scene before the blur pyramid, bloom and
//	grading run. See phase_ssfx_taa's declaration for the history-reuse rationale and the
//	motion-vector input.
//////////////////////////////////////////////////////////////////////////

static R5Pass<> g_ssfxtaa_prep;
//	The resolve always reads rt_scene: TAA is the first stage after the
//	combine and runs before the pp chain and SMAA, so neither ping-pong flag
//	has moved yet.
static R5Pass<> g_ssfxtaa_resolve;
static R5Pass<> g_ssfxtaa_sharp;
//	Source list only, drawn by the shared copy stage: refreshes rt_prev_color
//	from the PRE-sharpen resolve, between E[1] and E[2] (see phase_ssfx_taa at
//	that copy).
static R5Pass<> g_ssfxtaa_copy;

BOOL CRenderTarget::ssfxtaa_init()
{
    if (!r5_rt_has_image(rt_ssfx_taa) || !r5_rt_has_image(rt_ssfx_accum) || !r5_rt_has_image(rt_ssfx_generic_temp) ||
        !r5_rt_has_image(rt_prev_color))
        return FALSE;

    //	E[0] "ssfx_taa_prepare": reads last frame's rt_ssfx_taa + this frame's
    //	rt_Position/rt_MotionVectors, writes a refined MV+depth+smoothed-
    //	magnitude buffer.
    if (!pp_stage_init("stub_screen_space", "ssfx_taa_prepare", "r5_ssfx_taa_prep", g_ssfxtaa_prep.table, g_ssfxtaa_prep.ps, g_ssfxtaa_prep.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxtaa_prep.table, "smp_linear", g_ssfxtaa_prep.state))
        return FALSE;
    const R_constant* c_prep_pos = r5_require_constant(g_ssfxtaa_prep.table, "s_position",
                                                       "VK ssfx_taa: 's_position' missing from ssfx_taa_prepare reflection");
    if (!c_prep_pos)
        return FALSE;
    xr_delete(g_ssfxtaa_prep.tex);
    g_ssfxtaa_prep.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxtaa_prep.tex, *c_prep_pos, rt_Position->pTexture);
    r5_bind_rt(*g_ssfxtaa_prep.tex, g_ssfxtaa_prep.table, "s_ssfx_taa", rt_ssfx_taa);
    r5_bind_rt(*g_ssfxtaa_prep.tex, g_ssfxtaa_prep.table, "s_motion_vectors", rt_MotionVectors);

    //	E[1] "ssfx_taa": the resolve. smp_point is REQUIRED here (unlike motion blur's dead
    //	declaration): ssfx_taa.ps samples through it throughout (find_closest_fragment_ 3x3's
    //	Gather calls, s_current's unjittered sample, s_mv's mask read); see
    //	r5_pp_prog_samplers for the sampler-table extension this needs.
    if (!pp_stage_init("stub_screen_space", "ssfx_taa", "r5_ssfx_taa_resolve", g_ssfxtaa_resolve.table, g_ssfxtaa_resolve.ps, g_ssfxtaa_resolve.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxtaa_resolve.table, "smp_point", g_ssfxtaa_resolve.state))
        return FALSE;
    const R_constant* c_cur = r5_require_constant(g_ssfxtaa_resolve.table, "s_current",
                                                  "VK ssfx_taa: 's_current' missing from ssfx_taa reflection");
    if (!c_cur)
        return FALSE;
    xr_delete(g_ssfxtaa_resolve.tex);
    g_ssfxtaa_resolve.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxtaa_resolve.tex, *c_cur, rt_scene->pTexture);
    //	R4's r2_RT_ssfx_taa_pv_frame: R5 reuses the same registry-named buffer, rt_prev_color,
    //	for E[1]'s "s_previous" read. Correct only because phase_ssfx_taa also writes
    //	rt_prev_color itself between E[1] and E[2] (see that copy); otherwise this read would
    //	see whatever CaptureFrameHistory last blitted in, which by then holds THIS frame's
    //	SHARPENED output.
    {
        STextureList& list = *g_ssfxtaa_resolve.tex;
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_previous", rt_prev_color);
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_motion_vectors", rt_ssfx_accum);
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_mv", rt_MotionVectors);
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_depth", rt_Position);
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_previous_depth", rt_ssfx_prevPos);
        //	3D-scope mask: declared by R4's blender, unreferenced in the deployed ssfx_taa.ps
        //	body; optional either way.
        r5_bind_rt(list, g_ssfxtaa_resolve.table, "s_ssfx_temp", rt_ssfx_temp);
    }

    //	E[2] "ssfx_taa_sharp": reads E[1]'s output back (R4's rt_ssfx_taa_pv_frame post-copy;
    //	R5's rt_ssfx_generic_temp, E[1]'s actual draw destination below).
    if (!pp_stage_init("stub_screen_space", "ssfx_taa_sharp", "r5_ssfx_taa_sharp", g_ssfxtaa_sharp.table, g_ssfxtaa_sharp.ps, g_ssfxtaa_sharp.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_ssfxtaa_sharp.table, "smp_point", g_ssfxtaa_sharp.state))
        return FALSE;
    const R_constant* c_sharp_cur = r5_require_constant(g_ssfxtaa_sharp.table, "s_current",
                                                        "VK ssfx_taa: 's_current' missing from ssfx_taa_sharp reflection");
    if (!c_sharp_cur)
        return FALSE;
    xr_delete(g_ssfxtaa_sharp.tex);
    g_ssfxtaa_sharp.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ssfxtaa_sharp.tex, *c_sharp_cur, rt_ssfx_generic_temp->pTexture);
    //	"Debug" in R4's blender: dead in the deployed ssfx_taa_sharp.ps body; bound if present.
    r5_bind_rt(*g_ssfxtaa_sharp.tex, g_ssfxtaa_sharp.table, "s_motion_vectors", rt_MotionVectors);

    //	The draw fallback of the resolve->history copy: the shared "ssfx copy"
    //	shader/state/table with a source list bound to rt_ssfx_generic_temp.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (m_ssfx_copy_ready)
    {
        R_constant* c_copy_img = g_ssfx_copy.table.get("s_image");
        if (c_copy_img)
        {
            xr_delete(g_ssfxtaa_copy.tex);
            g_ssfxtaa_copy.tex = xr_new<STextureList>();
            r5_bind_tex(*g_ssfxtaa_copy.tex, *c_copy_img, rt_ssfx_generic_temp->pTexture);
        }
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_taa: ready");
    return TRUE;
}

BOOL CRenderTarget::phase_ssfx_taa()
{
    r5_stage_ensure(m_ssfxtaa_ready, m_ssfxtaa_failed, [&]
                    {
                        return ssfxtaa_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_taa: setup failed, SSFX TAA disabled");
                    });
    if (!m_ssfxtaa_ready)
        return FALSE;

    //	Frame-start contract ("first frame contains no garbage", "reset... clear[s] history
    //	correctly"): the same gate every temporal consumer here uses. Skipping the pass leaves
    //	rt_scene as the combine stages left it: no TAA that frame, rather than a blend against
    //	invalid rt_prev_color/rt_ssfx_taa. The scene was still drawn with the camera jitter: a
    //	sub-pixel offset for the one frame after a load, a menu or a reset.
    if (!RImplementation.m_history_valid)
        return FALSE;

    RCache.set_VS(g_ssfxtaa_prep.vs);

    //	E[0]: prepare -> rt_ssfx_accum, which E[1] samples. R4 copies it into its
    //	rt_ssfx_taa_data first and samples the copy; the pixels are the same. It cannot go
    //	straight into rt_ssfx_taa, which this draw reads (s_ssfx_taa, LAST frame's value).
    //	All three full-resolution draws of this pass write every pixel opaque through a
    //	blend-off, depth-off state with no discard in the mounted bodies, so each opens
    //	through r5_open_overwrite (discard) instead of a zero clear.
    r5_set_single_RT(rt_ssfx_accum->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_accum, "ssfx_taa prepare");
    r5_set_pass(g_ssfxtaa_prep.state, g_ssfxtaa_prep.ps, "r5_ssfx_taa_prep", &g_ssfxtaa_prep.table,
                g_ssfxtaa_prep.tex);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    //	E[1]: resolve. taa_src is the current-image pointer the later stages read: this pass
    //	runs before the pp chain and SMAA, so it is always rt_scene, and E[2] sharpens straight
    //	back into it for the pp chain to read.
    ref_rt& taa_src = rt_scene;
    RCache.set_VS(g_ssfxtaa_resolve.vs);
    r5_set_single_RT(rt_ssfx_generic_temp->pRT, nullptr);
    r5_open_overwrite(rt_ssfx_generic_temp, "ssfx_taa resolve");
    r5_set_pass(g_ssfxtaa_resolve.state, g_ssfxtaa_resolve.ps, "r5_ssfx_taa_resolve", &g_ssfxtaa_resolve.table,
                g_ssfxtaa_resolve.tex);
    //	"ssfx_jitter" needs no manual upload: r5_corpus_shader_load's
    //	r5_attach_standard_binders wires this name to the standard binder
    //	(Blender_Recorder_StandartBinding.cpp's ssfx_jitter class, R4's verbatim formula) on
    //	g_ssfxtaa_resolve.table too, and set_Constants above already dispatched it for this
    //	draw; a manual set_c would overwrite that value with a stale duplicate.
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    g_generic_temp_last_writer = "taa_resolve";
    g_generic_temp_last_writer_frame = Device.dwFrame;

    //	VK chain trace instrument: taa_src is always rt_scene here, so the
    //	line ties the TAA destination to the later pp-chain-end/final-combine
    //	trace lines by handle; last_writer is always taa_resolve@this frame.
    static u32 s_chaintrace_taa_last = 0;
    if (RenderDebug::Throttled(s_chaintrace_taa_last, 1000))
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK chain trace: taa resolve chain=scene taa_src=%p generic_temp=%p last_writer=%s@%u frame=%u",
                    (void*)(VkImage)taa_src->pTexture->surface_get_raw(),
                    (void*)(VkImage)rt_ssfx_generic_temp->pTexture->surface_get_raw(),
                    g_generic_temp_last_writer, g_generic_temp_last_writer_frame, Device.dwFrame);
    }

    //	R4's accumulate copy, same position: `HW.pContext->CopyResource(rt_ssfx_taa_pv_frame,
    //	dest_rt)` runs BEFORE the sharpen pass below, so next frame's E[1] resolve blends
    //	against the UN-sharpened result. R5 reuses rt_prev_color both for that role (E[1]'s
    //	"s_previous") and as the previous-composited-frame image any shader can sample by that
    //	registry name. CaptureFrameHistory is the only other writer and runs once at
    //	end-of-frame, when FinalCompositeSource() already holds THIS frame's SHARPENED output
    //	(E[2] below writes in place). Without this copy every resolve would blend against an
    //	already-sharpened history and re-sharpen it, compounding ringing/over-contrast, so
    //	rt_prev_color is refreshed here from the pre-sharpen resolve and CaptureFrameHistory
    //	is told not to overwrite it this frame.
    if (!r5_ssfx_copy_direct(rt_ssfx_generic_temp, rt_prev_color))
    {
        //	Not latched as a failed stage: the two targets share size and format, so the direct
        //	copy only declines when there is no frame to draw into.
        if (!g_ssfxtaa_copy.tex)
            return FALSE;
        RCache.set_VS(g_comp_vs);
        r5_set_single_RT(rt_prev_color->pRT, nullptr);
        r5_open_overwrite(rt_prev_color, "ssfx_taa resolve->history copy");
        r5_set_pass(g_ssfx_copy.state, g_ssfx_copy.ps, "r5_ssfx_copy", &g_ssfx_copy.table,
                    g_ssfxtaa_copy.tex);
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    }
    RImplementation.m_taa_history_fresh = TRUE;

    //	E[2]: sharpen, straight into rt_scene - the pp chain reads it from
    //	there, and rt_prev_color already holds the pre-sharpen resolve.
    RCache.set_VS(g_ssfxtaa_sharp.vs);
    r5_set_single_RT(taa_src->pRT, nullptr);
    r5_open_overwrite(taa_src, "ssfx_taa sharpen");
    r5_set_pass(g_ssfxtaa_sharp.state, g_ssfxtaa_sharp.ps, "r5_ssfx_taa_sharp", &g_ssfxtaa_sharp.table,
                g_ssfxtaa_sharp.tex);
    RCache.set_c("taa_setup", ps_ssfx_taa);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));

    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	The resolve while an upscaler is active (r5_upscaler.h), in the slot where R4 runs
//	its upscaler branch in place of TAA (r4_rendertarget_phase_combine.cpp), followed by
//	R4's phase_ssfx_dlss_sharp. rt_scene, drawn at render size, goes through the temporal
//	upscaler into rt_upscale_out and is sharpened into rt_sceneAA at output size; every
//	later phase reads post_scene().
//
//	The adapter (vkUpscaler.h) records compute work on the frame command buffer. The
//	open scope is closed and the images moved to the layouts its contract names before
//	the dispatch, and the draw path's cached bindings are dropped after it.
//////////////////////////////////////////////////////////////////////////

//	A bilinear copy that scales one image into another, and the sharpen pass.
//	Scaling copy lists: [0] reads rt_scene, [1] reads rt_upscale_out.
static R5Pass<STextureList* [2]> g_upscale_scale;
static R5Pass<> g_upscale_sharp;

static LPCSTR g_UpscaleScalePS =
    "Texture2D s_image;\n"
    "sampler smp_rtlinear;\n"
    "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
    "float4 main(VSOut i) : SV_Target\n"
    "{\n"
    "    return s_image.Sample(smp_rtlinear, i.uv);\n"
    "}\n";

static STextureList* upscale_source_list(const R_constant& slot, const ref_texture& source)
{
    STextureList* list = xr_new<STextureList>();
    r5_bind_tex(*list, slot, source);
    return list;
}

BOOL CRenderTarget::ssfx_upscale_sharp_init()
{
    if (!pp_stage_init("stub_screen_space", "ssfx_taa_sharp", "r5_ssfx_upscale_sharp", g_upscale_sharp.table,
                       g_upscale_sharp.ps, g_upscale_sharp.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_upscale_sharp.table, "smp_point", g_upscale_sharp.state))
        return FALSE;
    const R_constant* c_current = r5_require_constant(g_upscale_sharp.table, "s_current",
                                                      "VK upscale: 's_current' missing from ssfx_taa_sharp reflection");
    if (!c_current)
        return FALSE;
    xr_delete(g_upscale_sharp.tex);
    g_upscale_sharp.tex = upscale_source_list(*c_current, rt_upscale_out->pTexture);
    //	Declared by the shader and unread by its body, as in the TAA sharpen.
    r5_bind_rt(*g_upscale_sharp.tex, g_upscale_sharp.table, "s_motion_vectors", rt_MotionVectors);
    return TRUE;
}

BOOL CRenderTarget::ssfx_upscale_init()
{
    if (!r5_fullscreen_vs())
        return FALSE;
    VK_StageReflection ps_stage;
    g_upscale_scale.ps = r5_comp_compile(g_UpscaleScalePS, "ps_5_0", RC_dest_pixel, ps_stage,
                                         g_upscale_scale.table, "r5_upscale_scale");
    if (VK_NULL_HANDLE == g_upscale_scale.ps)
        return FALSE;
    if (!r5_pp_fixed_function_state(g_upscale_scale.table, "smp_rtlinear", g_upscale_scale.state))
        return FALSE;
    const R_constant* c_image = r5_require_constant(g_upscale_scale.table, "s_image",
                                                    "VK upscale: 's_image' missing from the scaling copy reflection");
    if (!c_image)
        return FALSE;
    xr_delete(g_upscale_scale.tex[0]);
    xr_delete(g_upscale_scale.tex[1]);
    g_upscale_scale.tex[0] = upscale_source_list(*c_image, rt_scene->pTexture);
    g_upscale_scale.tex[1] = upscale_source_list(*c_image, rt_upscale_out->pTexture);

    m_ssfx_upscale_sharp_ready = ssfx_upscale_sharp_init();
    RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                "VK upscale: resolve ready, %ux%u to %ux%u, sharpen %s", m_width, m_height, m_out_width, m_out_height,
                m_ssfx_upscale_sharp_ready ? "on" : "unavailable");
    return TRUE;
}

BOOL CRenderTarget::upscale_stages_ready()
{
    r5_stage_ensure(m_ssfx_upscale_ready, m_ssfx_upscale_failed, [&]
                    {
                        return ssfx_upscale_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                    "VK upscale: scaling copy setup failed, the upscaled frame will be empty");
                    });
    return m_ssfx_upscale_ready;
}

//	Opaque full-screen draws into rt_sceneAA, which they cover entirely.
static void upscale_draw_scaled(STextureList* source, const ref_rt& dst, LPCSTR who)
{
    //	VK-only: R4 has no copy here. Reached by the bilinear resolve fallback and by the no-sharpen resolve.
    R5_GPU_SUBZONE("upscale/copy");
    RCache.set_VS(g_comp_vs);
    r5_set_single_RT(dst->pRT, nullptr);
    r5_open_overwrite(dst, who);
    r5_set_pass(g_upscale_scale.state, g_upscale_scale.ps, "r5_upscale_scale", &g_upscale_scale.table, source);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
}

//	R4's phase_ssfx_dlss_sharp: ssfx_taa_sharp reads the upscaled image, taa_setup.z is the strength.
static void upscale_draw_sharpened(const ref_rt& dst)
{
    R5_GPU_SUBZONE("upscale/sharpen");
    RCache.set_VS(g_upscale_sharp.vs);
    r5_set_single_RT(dst->pRT, nullptr);
    r5_open_overwrite(dst, "upscale sharpen");
    r5_set_pass(g_upscale_sharp.state, g_upscale_sharp.ps, "r5_upscale_sharp", &g_upscale_sharp.table,
                g_upscale_sharp.tex);
    RCache.set_c("taa_setup", 0.f, 0.f, ps_ssfx_upscaler_sharp, 0.f);
    r5_screen_quad_draw(float(dst->dwWidth), float(dst->dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(255, 255, 255, 255));
}

//	The sampled view is the attachment view for a colour target and the depth-only view for a depth target,
//	which is what an adapter that tags the image as a resource needs. An image the registry does not know
//	keeps the view it was given.
static VK_UpscaleImage upscale_image(VkImageView view)
{
    VK_UpscaleImage image;
    image.image = RenderTargetsVK.ImageOf(view);
    const VkImageView sampled = RenderTargetsVK.SampledViewOf(image.image);
    image.view = sampled != VK_NULL_HANDLE ? sampled : view;
    image.format = RenderTargetsVK.FormatOf(view);
    image.extent = RenderTargetsVK.ExtentOf(view);
    return image;
}

struct UpscaleCamera
{
    float near_z;
    float far_z;
    float fov_y;
};

//	Taken from the live projection matrix (D3D form: _33 = f/(f-n), _43 = -n*f/(f-n), _22 = 1/tan(fov/2)) so
//	they follow the scope and zoom cameras, with the engine's values as the fallback.
static UpscaleCamera upscale_camera()
{
    UpscaleCamera cam;
    cam.near_z = VIEWPORT_NEAR;
    cam.far_z = (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
                    ? g_pGamePersistent->Environment().CurrentEnv->far_plane
                    : 300.f;
    cam.fov_y = deg2rad(Device.fFOV);
    const float p33 = Device.mProject._33, p43 = Device.mProject._43;
    if (p33 > 1.f && p43 < 0.f)
    {
        cam.near_z = -p43 / p33;
        cam.far_z = p43 / (1.f - p33);
    }
    if (Device.mProject._22 > 0.f)
        cam.fov_y = 2.f * atanf(1.f / Device.mProject._22);
    return cam;
}

BOOL CRenderTarget::upscale_inputs_valid() const
{
    return FrameLoopVK.m_frame_valid && rt_scene && rt_scene->pRT && rt_Depth && rt_Depth->pZRT && rt_MotionVectors &&
           rt_MotionVectors->pRT && rt_upscale_out && rt_upscale_out->pRT && rt_sceneAA && rt_sceneAA->pRT;
}

//	An SVP frame is the scope camera's own: it never resolves, so it is no step of the main camera's history.
//	Device.dwFrame counts it, which would index the Halton table by every second entry while a scope is up.
void CRenderTarget::upscale_step_frame()
{
    if (!Device.m_SecondViewport.IsSVPFrame())
        ++m_upscale_main_seq;
}

//	The jitter of the main frame `frames_back` frames ago, the one the ssfx_jitter binder and the upscaler dispatch both
//	read. An SVP frame is drawn unjittered because nothing resolves it.
Fvector2 CRenderTarget::upscale_jitter(u32 frames_back) const
{
    Fvector2 j;
    if (Device.m_SecondViewport.IsSVPFrame())
        j.set(0.f, 0.f);
    else
        j = Device.HaltonJittering[(m_upscale_main_seq - frames_back) % 72];
    return j;
}

//	The shared ssfx_jitter binder shifts the scene by Halton * 2 / render size in clip space, y up. In render
//	pixels with y down that is (+x, -y), which is what the frame description carries.
VK_UpscaleFrame CRenderTarget::upscale_frame(VkCommandBuffer cmd) const
{
    const UpscaleCamera cam = upscale_camera();
    const Fvector2 halton = upscale_jitter(0);

    VK_UpscaleFrame f;
    f.cmd = cmd;
    f.color = upscale_image((VkImageView)rt_scene->pRT);
    f.depth = upscale_image((VkImageView)rt_Depth->pZRT);
    f.motion = upscale_image((VkImageView)rt_MotionVectors->pRT);
    f.output = upscale_image((VkImageView)rt_upscale_out->pRT);
    f.render_size = {m_width, m_height};
    f.jitter_x = halton.x;
    f.jitter_y = -halton.y;
    f.frame_time_ms = Device.fTimeDelta * 1000.f;
    f.near_z = cam.near_z;
    f.far_z = cam.far_z;
    f.fov_y = cam.fov_y;
    //	History carries over only between consecutive main-camera frames: a frame that did not dispatch, a menu gap
    //	or a level change between two upscaled frames breaks it. A second-viewport frame does not, it is no step.
    f.reset = !m_upscale_have_history || m_upscale_last_seq + 1u != m_upscale_main_seq || !RImplementation.m_history_valid;
    return f;
}

BOOL CRenderTarget::upscale_dispatch(VkCommandBuffer cmd)
{
    //	The zone covers the scope close, the layout batch, the adapter dispatch and the return transition,
    //	which is everything R4's UPSCALER_FSR zone has no counterpart for.
    R5_GPU_SUBZONE("upscale/dispatch");
    const VK_UpscaleFrame f = upscale_frame(cmd);

    //	The raw End bypasses RCache, hence the invalidate: without it the next set_RT_apply would early-out on its
    //	unchanged staged bindings and never reopen a scope.
    RenderScopeVK.End(cmd);
    RCache.invalidate_RT();
    //	The three inputs go to their sampled layout and the output to GENERAL in one barrier call.
    const VkImageView inputs[VK_RenderTargets::k_scope_slots] = {
        (VkImageView)rt_scene->pRT, (VkImageView)rt_Depth->pZRT, (VkImageView)rt_MotionVectors->pRT};
    RenderTargetsVK.TransitionBatch(cmd, inputs, f.output.image);

    const BOOL dispatched = r5_upscaler_dispatch(f);

    //	The adapter leaves the output in GENERAL; sampling it needs its resting layout back. The dispatch rebound
    //	pipelines and descriptors behind the draw path's back.
    RenderTargetsVK.TransitionForCompute(cmd, f.output.image, FALSE);
    //	The batch above left the scene depth in SHADER_READ_ONLY_OPTIMAL for the adapter. A depth target opted
    //	into read-only rest is sampled by graphics descriptors that name that rest layout, so it goes back to it
    //	here; any other depth target already rests where the batch put it and has nothing to restore.
    if (RenderTargetsVK.DepthReadRest((VkImageView)rt_Depth->pZRT))
        RenderTargetsVK.Transition(cmd, (VkImageView)rt_Depth->pZRT, FALSE);
    vk_draw_state_invalidate(RCache);
    return dispatched;
}

//	Sharpened when a strength is set and the stage exists, otherwise a plain copy: rt_sceneAA is the scene's own
//	format (BGRA8 in SDR) while rt_upscale_out is RGBA8 in SDR, or FP16 with HDR10 or on fallback. The
//	formats or channel order differ, so the copy is a draw, not a transfer.
void CRenderTarget::upscale_finish_into_scene_aa()
{
    if (m_ssfx_upscale_sharp_ready && ps_ssfx_upscaler_sharp > 0.f)
        upscale_draw_sharpened(rt_sceneAA);
    else
        upscale_draw_scaled(g_upscale_scale.tex[1], rt_sceneAA, "upscale copy");
}

void CRenderTarget::phase_ssfx_upscale_blit()
{
    if (!r5_rt_has_image(rt_scene) || !r5_rt_has_image(rt_sceneAA) || !upscale_stages_ready())
        return;
    upscale_draw_scaled(g_upscale_scale.tex[0], rt_sceneAA, "upscale scene copy");
}

void CRenderTarget::phase_ssfx_upscale()
{
    if (!upscale_stages_ready())
        return;
    if (!upscale_inputs_valid() || VK_NULL_HANDLE == FrameLoopVK.current().cmd)
    {
        m_upscale_have_history = FALSE;
        phase_ssfx_upscale_blit();
        return;
    }

    if (!upscale_dispatch(FrameLoopVK.current().cmd))
    {
        m_upscale_have_history = FALSE;
        if (!m_upscale_dispatch_logged)
        {
            m_upscale_dispatch_logged = TRUE;
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK upscale: the upscaler failed, frames are scaled with a bilinear copy until it recovers");
        }
        phase_ssfx_upscale_blit();
        return;
    }

    m_upscale_have_history = TRUE;
    m_upscale_last_seq = m_upscale_main_seq;
    upscale_finish_into_scene_aa();
}

//////////////////////////////////////////////////////////////////////////
//	Pipeline prewarm for the SSFX passes that only first draw mid-gameplay:
//	local-light SSS, the volumetric blur/combine, water, motion blur and rain.
//	Each block is guarded by the option that gates its live call site and runs
//	the same lazy init, with the same ready/failed latch, so an install that
//	lacks a pass's shaders takes the path it takes at runtime and a vanilla
//	install (every option off) touches nothing here. A pass is emitted once per
//	colour format it actually draws into; every pass here is one colour
//	attachment and no depth, the shape of r5_set_single_RT(rt, nullptr).
//////////////////////////////////////////////////////////////////////////

static void r5_ssfx_prewarm_emit(R5PrewarmEmitFn emit, void* ctx, SVS* vs, VkShaderModule ps, const vkState* state,
                                 const SDeclaration* decl, const R_constant_table* table, LPCSTR name,
                                 const ref_rt& dst)
{
    r5_prewarm_emit_pass(emit, ctx, vs, ps, state, decl, table, name, r5_prewarm_format(dst));
}

void r5_ssfx_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx)
{
    const auto& o = RImplementation.o;
    if (!o.ssfx_sss && !o.ssfx_volumetric && !o.ssfx_water && !o.ssfx_motionblur && !o.ssfx_rain && !o.ssfx_bloom &&
        !o.ssfx_ao && !o.ssfx_il && !o.ssfx_ssr && !o.ssfx_fog && !o.ssfx_taa)
        return;
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return;
    if (!r5_screen_geom_ensure())
        return;
    ref_geom& screen_geom = r5_shared_screen_geom();
    const SDeclaration* screen_decl = screen_geom ? screen_geom->dcl._get() : nullptr;
    if (!screen_decl)
        return;

    //	The shared copy stage is the fallback of every history save below
    //	(r5_ssfx_copy_direct declines only on a format or extent mismatch), but its
    //	lazy init is a first-use shader compile, so it is brought up here whenever
    //	one of the users is. ssfx_copy_init reads rt_ssfx_temp and rt_Position
    //	unguarded, hence the check.
    const bool copy_user = o.ssfx_sss || o.ssfx_water || o.ssfx_motionblur;
    if (copy_user && r5_rt_has_image(rt.rt_ssfx_temp) && rt.rt_Position)
    {
        r5_stage_ensure(rt.m_ssfx_copy_ready, rt.m_ssfx_copy_failed, [&]
                        {
                            return rt.ssfx_copy_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx: copy stage setup failed, SSFX history saves are skipped");
                        });
    }
    VkFormat copy_done[8] = {};
    u32 copy_done_count = 0;
    auto emit_copy = [&](const ref_rt& dst)
    {
        if (!rt.m_ssfx_copy_ready || !g_comp_vs)
            return;
        const VkFormat format = r5_prewarm_format(dst);
        if (VK_FORMAT_UNDEFINED == format)
            return;
        for (u32 i = 0; i < copy_done_count; ++i)
            if (copy_done[i] == format)
                return;
        if (copy_done_count < 8)
            copy_done[copy_done_count++] = format;
        r5_ssfx_prewarm_emit(emit, ctx, g_comp_vs, g_ssfx_copy.ps, g_ssfx_copy.state, nullptr,
                             &g_ssfx_copy.table, "r5_ssfx_copy", dst);
    };

    //	The per-frame screen-space passes. Each draws every frame its option is on, so their first draw
    //	would otherwise build the pipelines inside the first level frame. Targets and order are the live
    //	phases': AO builds into rt_ssfx_temp and blurs temp3 <-> temp, IL builds into temp2 and blurs
    //	temp3 <-> temp2, SSR writes temp3 (gloss), rt_ssfx (build), temp and temp2 (blurs) and combines
    //	into rt_scene, the SSS contact shadow builds into rt_ssfx and blurs into temp then rt_ssfx_sss,
    //	fog blurs into the two blur targets and draws into rt_ssfx_generic_temp, TAA prepares into
    //	rt_ssfx_accum and resolves into rt_ssfx_generic_temp.
    if (o.ssfx_ao)
    {
        r5_stage_ensure(rt.m_ssfxao_ready, rt.m_ssfxao_failed, [&]
                        {
                            return rt.ssfxao_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ao: setup failed, SSFX AO disabled");
                        });
        if (rt.m_ssfxao_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxao_build.vs, g_ssfxao_build.ps, g_ssfxao_build.state, screen_decl,
                                 &g_ssfxao_build.table, "r5_ssfx_ao", rt.rt_ssfx_temp);
            for (const ref_rt* dst : {&rt.rt_ssfx_temp3, &rt.rt_ssfx_temp})
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxao_blur.vs, g_ssfxao_blur.ps, g_ssfxao_blur.state, screen_decl,
                                     &g_ssfxao_blur.table, "r5_ssfx_ao_blur", *dst);
        }
    }
    if (o.ssfx_il)
    {
        r5_stage_ensure(rt.m_ssfxil_ready, rt.m_ssfxil_failed, [&]
                        {
                            return rt.ssfxil_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_il: setup failed, SSFX IL disabled");
                        });
        if (rt.m_ssfxil_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxil_build.vs, g_ssfxil_build.ps, g_ssfxil_build.state, screen_decl,
                                 &g_ssfxil_build.table, "r5_ssfx_il", rt.rt_ssfx_temp2);
            for (const ref_rt* dst : {&rt.rt_ssfx_temp3, &rt.rt_ssfx_temp2})
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxil_blur.vs, g_ssfxil_blur.ps, g_ssfxil_blur.state, screen_decl,
                                     &g_ssfxil_blur.table, "r5_ssfx_il_blur", *dst);
        }
    }
    if (o.ssfx_ssr && r5_rt_has_image(rt.rt_scene))
    {
        r5_stage_ensure(rt.m_ssfxssr_ready, rt.m_ssfxssr_failed, [&]
                        {
                            return rt.ssfxssr_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_ssr: setup failed, SSFX SSR disabled");
                        });
        if (rt.m_ssfxssr_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxssr_gloss.vs, g_ssfxssr_gloss.ps, g_ssfxssr_gloss.state,
                                 screen_decl, &g_ssfxssr_gloss.table, "r5_ssfx_ssr_gloss", rt.rt_ssfx_temp3);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxssr_build.vs, g_ssfxssr_build.ps, g_ssfxssr_build.state,
                                 screen_decl, &g_ssfxssr_build.table, "r5_ssfx_ssr", rt.rt_ssfx);
            for (const ref_rt* dst : {&rt.rt_ssfx_temp, &rt.rt_ssfx_temp2})
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxssr_blur.vs, g_ssfxssr_blur.ps, g_ssfxssr_blur.state,
                                     screen_decl, &g_ssfxssr_blur.table, "r5_ssfx_ssr_blur", *dst);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxssr_combine.vs, g_ssfxssr_combine.ps, g_ssfxssr_combine.state,
                                 screen_decl, &g_ssfxssr_combine.table, "r5_ssfx_ssr_combine", rt.rt_scene);
        }
    }
    if (o.ssfx_sss)
    {
        r5_stage_ensure(rt.m_ssfxsss_ready, rt.m_ssfxsss_failed, [&]
                        {
                            return rt.ssfxsss_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_sss: setup failed, SSFX SSS disabled");
                        });
        if (rt.m_ssfxsss_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxsss_build.vs, g_ssfxsss_build.ps, g_ssfxsss_build.state, screen_decl,
                                 &g_ssfxsss_build.table, "r5_ssfx_sss", rt.rt_ssfx);
            for (const ref_rt* dst : {&rt.rt_ssfx_temp, &rt.rt_ssfx_sss})
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxsss_blur.vs, g_ssfxsss_blur.ps, g_ssfxsss_blur.state,
                                     screen_decl, &g_ssfxsss_blur.table, "r5_ssfx_sss_blur", *dst);
        }
    }
    if (o.ssfx_fog)
    {
        r5_stage_ensure(rt.m_ssfxfog_ready, rt.m_ssfxfog_failed, [&]
                        {
                            return rt.ssfxfog_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_fog: setup failed, SSFX fog scattering disabled");
                        });
        if (rt.m_ssfxfog_ready)
        {
            for (const ref_rt* dst : {&rt.rt_blur_4, &rt.rt_blur_2})
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxfog_blur.vs, g_ssfxfog_blur.ps, g_ssfxfog_blur.state,
                                     screen_decl, &g_ssfxfog_blur.table, "r5_ssfx_fog_blur", *dst);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxfog_main.vs, g_ssfxfog_main.ps, g_ssfxfog_main.state, screen_decl,
                                 &g_ssfxfog_main.table, "r5_ssfx_fog", rt.rt_ssfx_generic_temp);
        }
    }
    //	TAA runs only on the SSFX core path and never alongside an upscaler, which owns the resolve.
    if (o.ssfx_core && o.ssfx_taa && !rt.upscaling())
    {
        r5_stage_ensure(rt.m_ssfxtaa_ready, rt.m_ssfxtaa_failed, [&]
                        {
                            return rt.ssfxtaa_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_taa: setup failed, SSFX TAA disabled");
                        });
        if (rt.m_ssfxtaa_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxtaa_prep.vs, g_ssfxtaa_prep.ps, g_ssfxtaa_prep.state, screen_decl,
                                 &g_ssfxtaa_prep.table, "r5_ssfx_taa_prep", rt.rt_ssfx_accum);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxtaa_resolve.vs, g_ssfxtaa_resolve.ps, g_ssfxtaa_resolve.state,
                                 screen_decl, &g_ssfxtaa_resolve.table, "r5_ssfx_taa_resolve",
                                 rt.rt_ssfx_generic_temp);
        }
    }

    //	Local-light SSS (phase_ssfx_sss_ext): build and combine into rt_ssfx_sss_tmp,
    //	history saves into the two banks. Live gate: o.ssfx_sss (plus a quality
    //	cvar the user can raise later, so it is not part of this gate).
    if (o.ssfx_sss && rt.rt_Position && rt.rt_MotionVectors && r5_rt_has_image(rt.rt_ssfx_prevPos))
    {
        r5_stage_ensure(rt.m_ssfxsssext_ready, rt.m_ssfxsssext_failed, [&]
                        {
                            return rt.ssfxsssext_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK ssfx_sss_ext: setup failed, local-light SSS stays idle");
                        });
        if (rt.m_ssfxsssext_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxsssext_build.vs, g_ssfxsssext_build.ps, g_ssfxsssext_build.state,
                                 screen_decl, &g_ssfxsssext_build.table, "r5_ssfx_sss_ext", rt.rt_ssfx_sss_tmp);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxsssext_combine.vs, g_ssfxsssext_combine.ps,
                                 g_ssfxsssext_combine.state, screen_decl, &g_ssfxsssext_combine.table,
                                 "r5_ssfx_sss_ext_combine", rt.rt_ssfx_sss_tmp);
            emit_copy(rt.rt_ssfx_sss_ext);
            emit_copy(rt.rt_ssfx_sss_ext2);
        }
    }

    //	Volumetric blur: phase_ssfx_volumetric_blur runs every frame under
    //	o.ssfx_volumetric and inits the blur and resize stages on its first call;
    //	the mounted combine inits on the first frame a cone was written, so it is
    //	probed for its body first and a partial install keeps the legacy path
    //	without a load-time error.
    if (o.ssfx_volumetric)
    {
        r5_stage_ensure(rt.m_ssfxvolblur_ready, rt.m_ssfxvolblur_failed, [&]
                        {
                            return rt.ssfxvolblur_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_volblur: setup failed, SSFX volumetric blur disabled");
                        });
        if (rt.m_ssfxvolblur_ready)
        {
            string_path combine_fn;
            if (FS.exist(combine_fn, "$game_shaders$", "r3\\ssfx_volumetric_combine", ".ps"))
                r5_stage_ensure(rt.m_ssfxvolcombine_ready, rt.m_ssfxvolcombine_failed,
                                [&]
                                {
                                    return rt.ssfxvolcombine_init();
                                });
            //	Four blur draws alternate between the tmp and the result target.
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxvolblur.vs, g_ssfxvolblur.ps, g_ssfxvolblur.state, screen_decl,
                                 &g_ssfxvolblur.table, "r5_ssfx_volumetric_blur", rt.rt_ssfx_volumetric_tmp);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxvolblur.vs, g_ssfxvolblur.ps, g_ssfxvolblur.state, screen_decl,
                                 &g_ssfxvolblur.table, "r5_ssfx_volumetric_blur", rt.rt_ssfx_volumetric);
            if (rt.m_ssfxvolcombine_ready)
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxvolcombine.vs, g_ssfxvolcombine.ps, g_ssfxvolcombine.state,
                                     screen_decl, &g_ssfxvolcombine.table, "r5_ssfx_volumetric_combine",
                                     rt.rt_vol_spot);
            else
                //	Legacy local-only upsample back into rt_vol_spot.
                r5_ssfx_prewarm_emit(emit, ctx, g_comp_vs, g_ssfxresize.ps, g_ssfxresize.state, nullptr,
                                     &g_ssfxresize.table, "r5_ssfx_resize", rt.rt_vol_spot);
        }
    }

    //	Water post-process half. phase_ssfx_water_blur inits on the first frame under
    //	o.ssfx_water, but its passes first draw when water enters view.
    if (o.ssfx_water)
    {
        r5_stage_ensure(rt.m_ssfxwater_ready, rt.m_ssfxwater_failed, [&]
                        {
                            return rt.ssfxwater_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_water: setup failed, SSFX water blur disabled");
                        });
        if (rt.m_ssfxwater_ready)
        {
            //	Two blur draws (temp -> temp2 -> temp) when ssfx_water.y > 0, one no-blur draw otherwise.
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxwater_blur.vs, g_ssfxwater_blur.ps, g_ssfxwater_blur.state,
                                 screen_decl, &g_ssfxwater_blur.table, "r5_ssfx_water_blur", rt.rt_ssfx_temp2);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxwater_blur.vs, g_ssfxwater_blur.ps, g_ssfxwater_blur.state,
                                 screen_decl, &g_ssfxwater_blur.table, "r5_ssfx_water_blur", rt.rt_ssfx_temp);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxwater_noblur.vs, g_ssfxwater_noblur.ps, g_ssfxwater_noblur.state,
                                 screen_decl, &g_ssfxwater_noblur.table, "r5_ssfx_water_noblur", rt.rt_ssfx_temp);
            //	Single-pass waves exist only while the SSS24 module does not own them
            //	(g_ssfxwater_waves.ps stays null then) and only when a source list resolved.
            if (g_ssfxwater_waves.tex)
                r5_ssfx_prewarm_emit(emit, ctx, g_ssfxwater_waves.vs, g_ssfxwater_waves.ps, g_ssfxwater_waves.state,
                                     screen_decl, &g_ssfxwater_waves.table, "r5_ssfx_water_waves",
                                     rt.rt_ssfx_water_waves);
            emit_copy(rt.rt_ssfx_temp2);
            emit_copy(rt.rt_ssfx_water);
        }
    }

    //	Motion blur: init on first use, which is whenever the intensity cvar
    //	first goes above zero (the cvar is a user toggle, not part of this gate).
    if (o.ssfx_motionblur && r5_rt_has_image(rt.rt_scene) && rt.rt_Position && rt.rt_MotionVectors)
    {
        r5_stage_ensure(rt.m_ssfxmblur_ready, rt.m_ssfxmblur_failed, [&]
                        {
                            return rt.ssfxmblur_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_mblur: setup failed, SSFX motion blur disabled");
                        });
        if (rt.m_ssfxmblur_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxmblur.vs, g_ssfxmblur.ps, g_ssfxmblur.state, screen_decl,
                                 &g_ssfxmblur.table, "r5_ssfx_mblur", rt.rt_ssfx_generic_temp);
            //	Copy-back of the blurred result into the scene target.
            emit_copy(rt.rt_scene);
        }
    }

    //	Rain refraction buffer: R4 gates it on the option alone, and it first
    //	draws when rain starts. ssfxrain_init dereferences the three targets it binds.
    if (o.ssfx_rain && r5_rt_has_image(rt.rt_scene) && rt.rt_Position && r5_rt_has_image(rt.rt_ssfx_volumetric))
    {
        r5_stage_ensure(rt.m_ssfxrain_ready, rt.m_ssfxrain_failed, [&]
                        {
                            return rt.ssfxrain_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_rain: setup failed, SSFX rain refraction buffer disabled");
                        });
        if (rt.m_ssfxrain_ready)
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxrain.vs, g_ssfxrain.ps, g_ssfxrain.state, screen_decl,
                                 &g_ssfxrain.table, "r5_ssfx_rain", rt.rt_ssfx_rain);
    }

    //	SSFX bloom pyramid (phase_ssfx_bloom): runs every frame under o.ssfx_bloom, but
    //	the lens flare passes only after mask_control goes above zero. ssfxbloom_init
    //	dereferences rt_Position, rt_blur_2 and rt_MotionVectors when it binds the build
    //	pass and checks the thirteen bloom targets itself.
    if (o.ssfx_bloom && rt.rt_Position && r5_rt_has_image(rt.rt_blur_2) && rt.rt_MotionVectors)
    {
        r5_stage_ensure(rt.m_ssfxbloom_ready, rt.m_ssfxbloom_failed, [&]
                        {
                            return rt.ssfxbloom_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK ssfx_bloom: setup failed, SSFX bloom disabled");
                        });
        if (rt.m_ssfxbloom_ready)
        {
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_build.vs, g_ssfxbloom_build.ps, g_ssfxbloom_build.state,
                                 screen_decl, &g_ssfxbloom_build.table, "r5_ssfx_bloom", rt.rt_ssfx_bloom1);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_flares.vs, g_ssfxbloom_flares.ps, g_ssfxbloom_flares.state,
                                 screen_decl, &g_ssfxbloom_flares.table, "r5_ssfx_bloom_flares", rt.rt_ssfx_bloom_tmp4);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_downsample.vs, g_ssfxbloom_downsample.ps,
                                 g_ssfxbloom_downsample.state, screen_decl, &g_ssfxbloom_downsample.table,
                                 "r5_ssfx_bloom_downsample", rt.rt_ssfx_bloom_tmp2);
            //	Upsample serves both the A16F pyramid (tmp2) and the A8R8G8B8 lens target.
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_upsample.vs, g_ssfxbloom_upsample.ps,
                                 g_ssfxbloom_upsample.state, screen_decl, &g_ssfxbloom_upsample.table,
                                 "r5_ssfx_bloom_upsample", rt.rt_ssfx_bloom_tmp2);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_upsample.vs, g_ssfxbloom_upsample.ps,
                                 g_ssfxbloom_upsample.state, screen_decl, &g_ssfxbloom_upsample.table,
                                 "r5_ssfx_bloom_upsample", rt.rt_ssfx_bloom_lens);
            r5_ssfx_prewarm_emit(emit, ctx, g_ssfxbloom_combine.vs, g_ssfxbloom_combine.ps,
                                 g_ssfxbloom_combine.state, screen_decl, &g_ssfxbloom_combine.table,
                                 "r5_ssfx_bloom_combine", rt.rt_ssfx_bloom1);
        }
    }

    //	Upscaler resolve into rt_sceneAA. With sharpening on, the first draw of the scaling copy is the first
    //	second-viewport frame, i.e. the moment the player aims through such a scope.
    if (rt.upscaling() && r5_rt_has_image(rt.rt_scene) && rt.upscale_stages_ready())
    {
        r5_ssfx_prewarm_emit(emit, ctx, g_comp_vs, g_upscale_scale.ps, g_upscale_scale.state, nullptr,
                             &g_upscale_scale.table, "r5_upscale_scale", rt.rt_sceneAA);
        if (rt.m_ssfx_upscale_sharp_ready)
            r5_ssfx_prewarm_emit(emit, ctx, g_upscale_sharp.vs, g_upscale_sharp.ps, g_upscale_sharp.state, screen_decl,
                                 &g_upscale_sharp.table, "r5_upscale_sharp", rt.rt_sceneAA);
    }
}
