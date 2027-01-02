//	r5_rendertarget_rain.cpp - the wet-surface passes of rain and the rain shelter map's scope.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "r5_ssfx_water_data.h"
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "r5_rendertarget_accum_internal.h"

//	The rain twin: same depth-only shape, its own target.
void CRenderTarget::phase_rain_smap_begin()
{
    if (!rt_rain_smap)
        return;
    r5_set_single_RT(nullptr, rt_rain_smap->pZRT);
    RenderScopeVK.ClearNextOpen("rain smap begin", 0.f);
    RenderScopeVK.ClearDepthNextOpen("rain smap begin");
}

//////////////////////////////////////////////////////////////////////////
//	The DEFER_RAIN set: compile the three passes, program their states, and resolve the
//	flowing-water map. Fails as a unit; failure costs wetness alone (the latch pattern every other
//	pass uses).

//	Rain pass state: one mounted pixel module, one mounted vertex module, one reflection, one state
//	and one resource list per element. Separate tables are required (see rain_init: one shared
//	vertex handle would starve two of the three).
static R5Pass<> g_rain_patch;
static R5Pass<> g_rain_applyn;
static R5Pass<> g_rain_applyg;
//	R4's quad stream for this family, shared by the three elements.
static ref_geom g_rain_geom;
//	Registry assets under their own logical names, created once and never repointed; their
//	presence steers nothing.
static ref_texture g_waterfall;
static ref_texture g_watervol;
//	The 2D stand-in for s_water on packs whose rain patch declares it Texture2D without the ripple target.
static ref_texture g_waterbump2d;

//	The rain shelter map at R4's size, `_min(o.smapsize, ps_r3_dyn_wet_surf_sm_res)` (r4_R_rain.cpp): never above
//	the configured shadow-map size however high the console value (64-2048) goes. R4 reads the console value every
//	frame, so a change has to show without a restart. Compared with the size last asked for, not the size that
//	exists: a failed creation is retried on the next change, not on every frame.
//	The three passes go with the map, because their pixel shaders compile its size in and their texture lists
//	hold its texture; rain_init rebuilds them at the next wet frame. Clearing the failed latch lets a size whose
//	setup failed be escaped by picking another. The old image is retired, not freed, so a frame still in flight
//	keeps it.
void CRenderTarget::update_rain_smap()
{
    const u32 size = _min(RImplementation.o.smapsize, u32(ps_r3_dyn_wet_surf_sm_res));
    if (size == m_rain_smap_request)
        return;
    m_rain_smap_request = size;

    g_rain_patch.release_keep_vs();
    g_rain_applyn.release_keep_vs();
    g_rain_applyg.release_keep_vs();
    m_rain_ready = FALSE;
    m_rain_failed = FALSE;

    //	The registry hands back a live target of the same name, so the old one goes first.
    rt_rain_smap.destroy();
    rt_rain_smap.create("$user$rain_smap", size, size, D3DFMT_D32F_LOCKABLE);
    m_rain_smap_size = size;
    if (!r5_rt_has_image(rt_rain_smap))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK targets: rain shelter map %ux%u failed, shelter disabled", size, size);
        m_rain_smap_size = 0;
    }
}

//	Depth, stencil and cull are identical for all three elements: depth TESTED with an inverted
//	compare and NOT written, stencil comparing bit 0 against 1 and writing nothing, no culling.
//	That state selects live G-buffer pixels, so no body needs a coverage test of its own.
static void r5_rain_base_state(SimulatorStates& code)
{
    code.set_RS(D3DRS_ZENABLE, TRUE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_ZFUNC, D3DCMP_GREATER);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHATESTENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, TRUE);
    code.set_RS(D3DRS_STENCILFUNC, D3DCMP_EQUAL);
    code.set_RS(D3DRS_STENCILREF, 0x01);
    code.set_RS(D3DRS_STENCILMASK, 0x01);
    code.set_RS(D3DRS_STENCILWRITEMASK, 0x00);
}

//	Every reflected standard sampler, each at its own reflected slot; which an element declares is
//	its business. The shadow comparison sampler additionally needs its compare mode, which the
//	generic bank cannot express.
static BOOL r5_rain_prog_samplers(R_constant_table& table, SimulatorStates& code)
{
    if (!r5_pp_prog_samplers(table, code, nullptr))
        return FALSE;
    //	The generic bank has no material recipe, and this sampler's W must wrap where its U and V
    //	clamp, so the shared helper programs it.
    r5_prog_smp_material(table, code);
    //	The generic recipe supplies this sampler's filtering and U/V wrap. The third coordinate
    //	addresses animated volume time, so it must wrap rather than clamp or the animation freezes
    //	at the end of the volume.
    if (const R_constant* B = table.get("smp_base"))
        code.set_SAMP(u32(B->samp.index), D3DSAMP_ADDRESSW, D3DTADDRESS_WRAP);
    if (const R_constant* J = table.get("smp_jitter"))
        r5_set_sampler(code, u32(J->samp.index), D3DTEXF_POINT, D3DTADDRESS_WRAP);
    r5_prog_smp_smap(table, code);
    return TRUE;
}

//	One state object per element, from that element's own reflected samplers.
static BOOL r5_rain_build_states()
{
    //	The patch element writes the scratch with no blending.
    {
        SimulatorStates code;
        r5_rain_base_state(code);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        if (!r5_rain_prog_samplers(g_rain_patch.table, code))
            return FALSE;
        g_rain_patch.state = vkState::Create(code);
    }
    //	The normal element writes RED and GREEN only (the two channels the position target carries a
    //	normal in) and does not blend.
    {
        SimulatorStates code;
        r5_rain_base_state(code);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        code.set_RS(D3DRS_COLORWRITEENABLE, D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN);
        if (!r5_rain_prog_samplers(g_rain_applyn.table, code))
            return FALSE;
        g_rain_applyn.state = vkState::Create(code);
    }
    //	The gloss element multiplies the destination by its own output on RGB and leaves alpha summed,
    //	writing every channel. The factors are the contract; no renderer-side clamp or formula belongs
    //	here.
    {
        SimulatorStates code;
        r5_rain_base_state(code);
        code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
        code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ZERO);
        code.set_RS(D3DRS_DESTBLEND, D3DBLEND_SRCCOLOR);
        code.set_RS(D3DRS_SRCBLENDALPHA, D3DBLEND_ONE);
        code.set_RS(D3DRS_DESTBLENDALPHA, D3DBLEND_ONE);
        if (!r5_rain_prog_samplers(g_rain_applyg.table, code))
            return FALSE;
        g_rain_applyg.state = vkState::Create(code);
    }
    if (!g_rain_patch.state || !g_rain_applyn.state || !g_rain_applyg.state)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK rain: pipeline state creation failed");
        return FALSE;
    }
    return TRUE;
}

//	One resource alias a rain element may declare.
struct R5RainAlias
{
    LPCSTR name;
    CTexture* tex;
};

//	s_water is a different resource per shader family, told apart by the dimension the body
//	declared (R4, dx10RainBlender.cpp, binds $user$ssfx_rain_ripples for it on SSS24): a 2D slot
//	takes the ripple target when the water-data module owns it, else the 2D bump map; any other
//	dimension takes the bump volume.
static CTexture* r5_rain_water_for(const R_constant& C)
{
    if (C.vk_dim != R_constant::VK_DIM_2D)
        return g_watervol._get();
    if (CTexture* ripples = r5_ssfx_rain_ripples_texture())
        return ripples;
    return g_waterbump2d._get();
}

//	Builds one element's resource list from its reflection. `skip_alias` names one alias this element
//	must NOT receive though it declares it. Two elements need it. Apply-gloss writes rt_Color, the image
//	behind s_diffuse, and dx10RainBlender's case 3 does not bind s_diffuse either. Apply-normal WRITES
//	rt_Position while its closure declares s_position against the same image. R4 is in that state too
//	(dx10RainBlender's case 2 declares s_position and draw_rain binds rt_Position as the render target)
//	and D3D unbinds the view, so R4's apply-normal body reads zero. Leaving the slot unbound lands the
//	same zero through the descriptor fallback and avoids sampling an image that is also a colour
//	attachment (undefined without an explicit feedback-loop layout). The other two elements read a real
//	position: patch-normal writes rt_rain_patch and apply-gloss writes rt_Color.
template <u32 N>
static BOOL r5_rain_bind_table(const R5RainAlias (&aliases)[N], R_constant_table& table, STextureList*& list,
                               LPCSTR skip_alias = nullptr)
{
    xr_delete(list);
    list = xr_new<STextureList>();
    for (const R5RainAlias& a : aliases)
    {
        const R_constant* C = table.get(a.name);
        if (!C)
            continue;
        if (skip_alias && 0 == xr_strcmp(a.name, skip_alias))
            continue;
        CTexture* const tex = 0 == xr_strcmp(a.name, "s_water") ? r5_rain_water_for(*C) : a.tex;
        if (!tex)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK rain: '%s' is declared but its source is unavailable", a.name);
            return FALSE;
        }
        r5_bind_tex(*list, *C, ref_texture(tex));
    }
    //	The numbered noise slots, by the same rule: only what is declared.
    for (u32 j = 0; j < TEX_jitter_count; ++j)
    {
        string32 jname;
        xr_sprintf(jname, sizeof(jname), "jitter%d", j);
        const R_constant* C = table.get(jname);
        if (!C || !r5_shared_ssao_jitter(j))
            continue;
        r5_bind_tex(*list, *C, r5_shared_ssao_jitter(j));
    }
    return TRUE;
}

//	Resource aliases, bound BY REFLECTION: an element gets a binding for a name only if it
//	declares one, so an arbitrary override can read a different subset without renderer knowledge
//	of which body resolved. A name absent from a table is skipped, never defaulted.
static BOOL r5_rain_bind_resources(CRenderTarget& rt)
{
    const R5RainAlias aliases[] = {
        {"s_position", rt.rt_Position ? rt.rt_Position->pTexture._get() : nullptr},
        {"s_diffuse", rt.rt_Color ? rt.rt_Color->pTexture._get() : nullptr},
        {"s_accumulator", rt.rt_rain_patch ? rt.rt_rain_patch->pTexture._get() : nullptr},
        {"s_patched_normal", rt.rt_rain_patch ? rt.rt_rain_patch->pTexture._get() : nullptr},
        {"s_material", r5_shared_material_lut()._get()},
        {"s_lmap", r5_shared_sunmask()._get()},
        {"s_smap", rt.rt_rain_smap ? rt.rt_rain_smap->pTexture._get() : nullptr},
        {"s_water", nullptr}, // per table: see r5_rain_water_for()
        {"s_waterFall", g_waterfall._get()},
        {"s_hud_mask", rt.rt_MotionVectors ? rt.rt_MotionVectors->pTexture._get() : nullptr},
        {"jitterMipped", r5_shared_ssao_jitter_mipped()._get()},
    };
    return r5_rain_bind_table(aliases, g_rain_patch.table, g_rain_patch.tex) &&
           r5_rain_bind_table(aliases, g_rain_applyn.table, g_rain_applyn.tex, "s_position") &&
           r5_rain_bind_table(aliases, g_rain_applyg.table, g_rain_applyg.tex, "s_diffuse");
}

BOOL CRenderTarget::rain_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    //	The noise table the mounted bodies may sample, built before the binds so an element declaring
    //	a jitter slot has real content.
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	The sunmask provider is created HERE, not relied on from another pass's init, so a first rainy
    //	frame arriving before that pass ran does not latch rain off for the session.
    ref_texture& sunmask = r5_shared_sunmask();
    if (!sunmask)
        sunmask.create(r2_sunmask);

    //	One mounted vertex module PER element though all three compile the same stub: the compile
    //	merges that stub's vertex constants into the consumer's own table, so one shared handle would
    //	leave two of the three tables without them. An override that adds a vertex constant must reach
    //	its own element.
    g_rain_patch.vs = r5_corpus_vs("stub_notransform_2uv", "r5_rain_patch_vs",
                                   g_rain_patch.table, g_rain_patch.vs);
    g_rain_applyn.vs = r5_corpus_vs("stub_notransform_2uv", "r5_rain_apply_n_vs",
                                    g_rain_applyn.table, g_rain_applyn.vs);
    g_rain_applyg.vs = r5_corpus_vs("stub_notransform_2uv", "r5_rain_apply_g_vs",
                                    g_rain_applyg.table, g_rain_applyg.vs);
    if (!g_rain_patch.vs || !g_rain_applyn.vs || !g_rain_applyg.vs)
        return FALSE;
    //	SMAP_size is the rain shelter map's own grid (s_smap). With no shelter map (m_rain_smap_size
    //	0) the scope is a no-op and the configured size stands, which nothing samples.
    {
        R5SmapSizeScope smap(m_rain_smap_size);
        g_rain_patch.ps = r5_pp_corpus_compile("rain_patch_normal_nomsaa", g_rain_patch.table,
                                               "r5_rain_patch");
        g_rain_applyn.ps = r5_pp_corpus_compile("rain_apply_normal_nomsaa", g_rain_applyn.table,
                                                "r5_rain_apply_n");
        g_rain_applyg.ps = r5_pp_corpus_compile("rain_apply_gloss_nomsaa", g_rain_applyg.table,
                                                "r5_rain_apply_g");
    }
    if (VK_NULL_HANDLE == g_rain_patch.ps || VK_NULL_HANDLE == g_rain_applyn.ps ||
        VK_NULL_HANDLE == g_rain_applyg.ps)
        return FALSE;

    //	The material LUT, created only if one of the three elements reflects it, so it is demanded
    //	after the compiles above whose reflection answers the question. A closure that never samples
    //	the table costs nothing.
    if (g_rain_patch.table.get("s_material") || g_rain_applyn.table.get("s_material") ||
        g_rain_applyg.table.get("s_material"))
    {
        if (!r5_material_lut_ensure())
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK rain: material LUT unavailable");
            return FALSE;
        }
    }

    //	R4's stream for this family, shared by all three elements (identical declaration and stride).
    g_rain_geom.create(FVF::F_TL2uv, RCache.Vertex.Buffer(), RCache.QuadIB);
    if (!g_rain_geom)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK rain: quad geometry creation failed");
        return FALSE;
    }

    //	Registry assets under their own logical names, resolved by the VFS like any asset. Created
    //	unconditionally and never inspected: whether a body samples either is the body's business, and
    //	their presence must not steer any renderer decision.
    if (!g_waterfall)
        g_waterfall.create("water\\water_flowing_nmap");
    if (!g_watervol)
        g_watervol.create("water\\water_SBumpVolume");
    if (!g_waterbump2d)
        g_waterbump2d.create("fx\\water_sbumpvolume");

    if (!r5_rain_build_states() || !r5_rain_bind_resources(*this))
        return FALSE;

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK rain: mounted wet-surface set ready");
    return TRUE;
}

//	R4's deferred wet-surface block, gated the same way and run at the same point in the frame:
//	after the scene phase's last G-buffer writer and before sky, distort and accumulate, so occlusion
//	and lighting consume the wet normals and gloss.
//
//	Three mounted elements in a fixed order (patch into the scratch, apply the normal, apply the
//	gloss), each an indexed quad with scene depth attached. Coverage is the depth and stencil state,
//	not a shader test: an inverted depth compare plus stencil bit 0 selects exactly the G-buffer
//	pixels R4 selects.
void CRenderTarget::phase_rain()
{
    if (!Valid() || !r5_rt_has_image(rt_rain_patch) || !rt_Depth)
        return;
    if (!ps_r2_ls_flags.test(R3FLAG_DYN_WET_SURF))
        return;
    //	R4's selector: rain density when the gloss method is the base one, otherwise the accumulated
    //	wetness. Drives the gate only; the bodies read the environment's rain density either way
    //	(draw_rain).
    const float density = (ps_ssfx_gloss_method == 0)
                              ? g_pGamePersistent->Environment().CurrentEnv->rain_density
                              : g_pGamePersistent->Environment().wetness_factor;
    if (density < EPS_L)
        return;
    const float env_rain_density = g_pGamePersistent->Environment().CurrentEnv->rain_density;
    if (!r5_stage_ensure(m_rain_ready, m_rain_failed, [&]
                         {
                             return rain_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK rain: setup failed, wet surfaces disabled");
                         }))
        return;

    //	R4's per-frame constants for this family. The light direction and the two world axes arrive in
    //	VIEW space; the shadow transform is texture-space and applied to a view-space position, so the
    //	inverse view is folded into it here rather than in a body.
    //	The rain direction MUST be the axis the rain depth target was rendered along, or the shadow
    //	transform below and the direction the body shades with describe different lights. That target
    //	is a straight-down ortho over the wet range, so the direction is straight down; there is no
    //	separate authored rain vector.
    Fvector L_dir, W_dirX, W_dirZ;
    Device.mView.transform_dir(L_dir, Fvector().set(0.f, -1.f, 0.f));
    L_dir.normalize_safe();
    Device.mView.transform_dir(W_dirX, Fvector().set(1.f, 0.f, 0.f));
    W_dirX.normalize_safe();
    Device.mView.transform_dir(W_dirZ, Fvector().set(0.f, 0.f, 1.f));
    W_dirZ.normalize_safe();

    const float smapsize = float(m_rain_smap_size ? m_rain_smap_size : 1);
    const float texel_offset = .5f / smapsize;
    //	R4's receiver bias is -0.0001 of clip depth over a 3000 m ortho depth span (three times
    //	r4_R_rain.cpp's 1000 m offset), 0.3 m in the world. The rain map here spans far less, so the
    //	same world bias is a larger clip fraction: the span comes from the rain transform itself (the
    //	rain axis is straight down), not from the constant that built it.
    Fvector rain_axis;
    RImplementation.m_rain_xform.transform_dir(rain_axis, Fvector().set(0.f, -1.f, 0.f));
    const float rain_span = 1.f / _max(_abs(rain_axis.z), EPS_S);
    const float rain_bias = -0.0001f * 3000.f / rain_span;
    const Fmatrix texel_adjust = {
        .5f, 0.f, 0.f, 0.f,
        0.f, -.5f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        .5f + texel_offset, .5f + texel_offset, rain_bias, 1.f};
    Fmatrix m_shadow;
    m_shadow.mul(texel_adjust, RImplementation.m_rain_xform);
    //	R4 order: (adjust*rain)*InvView, not InvView*(adjust*rain): mulB_44 post-multiplies the CURRENT
    //	m_shadow (adjust*rain) by InvView, where mulA_44 would pre-multiply it.
    m_shadow.mulB_44(Device.mInvView);

    //	R4's quad: clip-space corners, the depth of a point the rain range out along the view axis (so
    //	the inverted depth compare keeps the near field), and the noise tiling factor on the second
    //	coordinate set.
    const float rain_far = (ps_ssfx_gloss_method == 0) ? ps_r3_dyn_wet_surf_far : 250.f;
    Fvector center_pt;
    center_pt.mad(Device.vCameraPosition, Device.vCameraDirection, rain_far);
    Device.mFullTransform.transform(center_pt);
    const float d_Z = center_pt.z;
    const float d_W = 1.f;
    const u32 C = color_rgba(255, 255, 255, 255);
    const float scale_X = float(Device.dwWidth) / float(TEX_jitter);

    u32 offset = 0;
    FVF::TL2uv* pv = (FVF::TL2uv*)RCache.Vertex.Lock(4, g_rain_geom.stride(), offset);
    pv->set(-1.f, -1.f, d_Z, d_W, C, 0.f, 1.f, 0.f, scale_X);
    pv++;
    pv->set(-1.f, 1.f, d_Z, d_W, C, 0.f, 0.f, 0.f, 0.f);
    pv++;
    pv->set(1.f, -1.f, d_Z, d_W, C, 1.f, 1.f, scale_X, scale_X);
    pv++;
    pv->set(1.f, 1.f, d_Z, d_W, C, 1.f, 0.f, scale_X, 0.f);
    pv++;
    RCache.Vertex.Unlock(4, g_rain_geom.stride());

    //	Uploaded per element: each owns its own table and an upload reaches only the currently bound
    //	one. A name a body does not declare is a no-op, which is the point of binding by name: an
    //	override decides what it reads.
    auto common_constants = [&]()
    {
        RCache.set_c("Ldynamic_dir", L_dir.x, L_dir.y, L_dir.z, 0.f);
        RCache.set_c("WorldX", W_dirX.x, W_dirX.y, W_dirX.z, 0.f);
        RCache.set_c("WorldZ", W_dirZ.x, W_dirZ.y, W_dirZ.z, 0.f);
        RCache.set_c("m_shadow", m_shadow);
        RCache.set_c("m_sunmask", Device.mInvView);
        RCache.set_c("RainDensity", env_rain_density, 0.f, 0.f, 0.f);
        RCache.set_c("RainFallof", ps_r3_dyn_wet_surf_near, ps_r3_dyn_wet_surf_far, 0.f, 0.f);
    };

    //	Geometry before the vertex shader: a mounted stub has a real input signature and the pipeline
    //	is built against the bound declaration.
    auto draw_element = [&](ref_rt& target, vkState* state, SVS* vs, VkShaderModule ps,
                            LPCSTR dbg, R_constant_table& table, STextureList* tex)
    {
        r5_set_single_RT(target->pRT, rt_Depth->pZRT, true);
        RCache.set_States(state);
        RCache.set_Geometry(g_rain_geom);
        RCache.set_VS(vs);
        RCache.set_PS((ID3DPixelShader*)ps, dbg);
        RCache.clear_GS_HS_DS();
        RCache.set_Constants(&table);
        RCache.set_Textures(tex);
        common_constants();
        RCache.Render(D3DPT_TRIANGLELIST, offset, 0, 4, 0, 2);
    };

    draw_element(rt_rain_patch, g_rain_patch.state, g_rain_patch.vs, g_rain_patch.ps,
                 "r5_rain_patch", g_rain_patch.table, g_rain_patch.tex);
    draw_element(rt_Position, g_rain_applyn.state, g_rain_applyn.vs, g_rain_applyn.ps,
                 "r5_rain_apply_n", g_rain_applyn.table, g_rain_applyn.tex);
    draw_element(rt_Color, g_rain_applyg.state, g_rain_applyg.vs, g_rain_applyg.ps,
                 "r5_rain_apply_g", g_rain_applyg.table, g_rain_applyg.tex);
}

//	Wet surfaces: the three elements in draw_element's order and targets.
void r5_warm_rain_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt)
{
    if (!g_rain_geom || !g_rain_geom->dcl)
        return;
    const SDeclaration* decl = g_rain_geom->dcl._get();
    out.one(g_rain_patch.vs, g_rain_patch.ps, g_rain_patch.state, &g_rain_patch.table,
            "r5_rain_patch", decl, r5_warm_scope_single(rt.rt_rain_patch, rt.rt_Depth));
    out.one(g_rain_applyn.vs, g_rain_applyn.ps, g_rain_applyn.state, &g_rain_applyn.table,
            "r5_rain_apply_n", decl, r5_warm_scope_single(rt.rt_Position, rt.rt_Depth));
    out.one(g_rain_applyg.vs, g_rain_applyg.ps, g_rain_applyg.state, &g_rain_applyg.table,
            "r5_rain_apply_g", decl, r5_warm_scope_single(rt.rt_Color, rt.rt_Depth));
}

//	Chunk of r5_composite_shutdown, called from it at the same point in the order.
void r5_accum_release_rain()
{
    g_waterfall = 0;
    g_watervol = 0;
    g_waterbump2d = 0;
    g_rain_geom.destroy();
}
