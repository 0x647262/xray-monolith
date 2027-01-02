//	r5_rendertarget_pp.cpp - CRenderTarget's post-process chain: final combine, pp stage compile helpers,
//	blur/bloom/DOF/LUT/vision/gas-mask stages, menu compositor, SMAA, combine_final and phase_pp. Each pass is a
//	file-static R5Pass here. Declarations shared with the other r5_rendertarget*.cpp files are in
//	r5_rendertarget_internal.h.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "../xrRender/FBasicVisual.h"
#include "r5_rendertarget.h"
#include "r5_rt_ops.h"
#include "r5_console.h"
#include "r5_hdr10.h"
#include "r5_ssfx_scope.h"
#include "r5_upscaler.h" // R5RenderSizeScope
#include "r5_ssfx_special_pos.h"
#include "r5_ssfx_terrain.h"
#include "r5_ssfx_water_data.h"
#include "r5_ui3d_atlas.h"
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRender/ResourceManager.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../../xrEngine/xrLevel.h"
#include "../../xrCDB/xrCDB.h"
#include "../xrRender/tss.h" // XRDX10SAMP_COMPARISONFILTER/COMPARISONFUNC
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkConstantTable.h"
#include "../xrRenderVK/vkBarrier.h"
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkDraw.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderVK/vkSH_Texture.h" // r5_texture_admit_reload_if_due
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

// R5_GPU_SUBZONE timings in this file include the previous pass's deferred RenderScopeVK.End: the
// vkCmdEndRendering and outgoing barrier of a pass are recorded when the next pass binds its render target,
// which lands inside the next zone. Read the pp/* zones as a sum rather than one by one.
#include "../xrRenderVK/vkGpuProfiler.h" // R5_GPU_SUBZONE

//////////////////////////////////////////////////////////////////////////
//	SMAA 1x. Pixel and vertex shaders are both mounted, so no SMAA formula and no SMAA interpolant layout is
//	expressed in this file.
//	One mounted vertex module per pass rather than one shared: the three interpolant structs differ, and each
//	pass's vertex reflection has to land in that pass's own table. Handles into the shared pool, so a preset
//	rebuild hands them back for reuse and spends no new slot; only the full teardown nulls them.
//	One table per pass carrying both stages' reflection: the screen extent is read by the vertex transform and the
//	pixel body, and a merged table lets one upload feed both.
//	The edge and neighbourhood passes sample whatever the post chain currently holds, so each is two immutable
//	lists keyed by the chain parity, never one mutated in place (the texture bind early-outs on list-pointer
//	equality). The blend pass has no such dependency and stays a single list.
static R5Pass<STextureList* [2]> g_smaa_ed;
static R5Pass<> g_smaa_bc;
static R5Pass<STextureList* [2]> g_smaa_nb;
//	The precomputed area and search tables the weights are looked up in: installed textures under their own
//	names, never baked-in headers.
static ref_texture g_smaa_area;
static ref_texture g_smaa_search;

//	Retires the three pixel modules and everything reflected out of them, for a rebuild: a changed preset is a
//	changed quality define, hence a changed pixel shader, and must rebuild mid-session without disturbing anything
//	else. The mounted vertex handles and the quad are not cleared here: they are preset-invariant, and keeping the
//	handles lets the rebuild re-reflect into the freshly cleared tables through the same pool slots.
static void r5_smaa_shutdown()
{
    g_smaa_ed.release_keep_vs();
    g_smaa_bc.release_keep_vs();
    g_smaa_nb.release_keep_vs();
}

//	Uploaded by name in phase_combine_final, from the globals R4's standard binders read. Local externs: they are
//	plain globals in xrRender_console.cpp, not ECORE_API.
extern Fvector4 ps_dev_param_7;
extern Fvector4 ps_dev_param_8;
extern Fvector4 ps_ssfx_lut;

//	R4's combine quad. Must be bound before the mounted draw: that vertex body declares a real input, so an unset
//	declaration is a pipeline-build gap. Bound on the mounted arms only; the visualiser arm draws the vertex-id
//	triangle and must not bind it.
static ref_geom g_final_geom;
//	The G-buffer visualiser arm: its own module, table and state so the mounted body needs no debug branch.
//	Its lists come out of its own reflection: the image alone, with no bloom twin because that arm samples none.
static R5Pass<STextureList* [2][2]> g_final_copy;
//	Both mounted final combines (edge-AA and non-AA) are two elements each, plain and distorted, as R4's pairs. Each
//	owns its vertex handle, module, reflection, state and lists: the two bodies differ by a compile define, so
//	their reflected locations may differ and a shared table would bind one element's slots to the other's. The
//	vertex and pixel bodies of one element share one table, because both stages read the screen extent and a merged
//	reflection lets a single upload reach both. The texture lists are indexed [post-chain parity][edge-AA on], never
//	one list mutated in place (a texture list is rebound only when its pointer changes). The _nb variants drop the
//	bloom source alone.
enum R5FinalElement : u32
{
    FinalPlain,
    FinalDistort,
    FinalElementCount,
};

struct R5FinalPass : R5Pass<STextureList* [2][2]>
{
    STextureList* tex_nb[2][2] = {};

protected:
    void release_owned() override
    {
        R5Pass::release_owned();
        r5_delete_lists(tex_nb);
    }
};
static R5FinalPass g_final_aa[FinalElementCount];
static R5FinalPass g_final_naa[FinalElementCount];
//	Textures the combine element registers by file name. The grade lookup is a live consumer; the other two exist
//	so an override that reflects them still resolves to real content.
static ref_texture g_final_lut_atlas;
static ref_texture g_final_lens_dirt;
static ref_texture g_final_noise_1;

//	The s_image texture for one [chain][smaa] slot of the final-combine lists: the chain source, or the SMAA output
//	on the smaa=1 slots. The lists are built once, when final_init/final_aa_init first run, but rt_smaa_out exists
//	only once r2_smaa has been on. The smaa=1 slots therefore take the texture by its registry name, the object
//	rt_smaa_out's own create later attaches its image to, so the lists need no rebuild when the target appears.
//	Nothing selects a smaa=1 slot before phase_smaa has drawn.
static ref_texture r5_final_image_texture(u32 smaa, const ref_rt& chain_img, const ref_rt& smaa_out)
{
    if (!smaa)
        return chain_img->pTexture;
    if (smaa_out)
        return smaa_out->pTexture;
    ref_texture by_name;
    by_name.create("$user$smaa_out");
    return by_name;
}

//	The final combine init. Once the composite renders offscreen, this pass is the only road to the swapchain.
//
//	Two pipelines, not one shader with a debug branch: the mounted r3\stub_notransform_aa_AA.vs +
//	r3\combine_2_naa.ps / combine_2_naa_d.ps pairs over R4's dynamic quad for every real frame (the distorted one
//	only while distortion work exists, as R4 picks its E[2]/E[4]), and g_FinalCopyPS + g_comp_vs for the G-buffer
//	visualiser. Both are built here so a visualiser toggle mid-session costs no compile. See g_FinalCopyPS for why
//	the debug arm is a separate pass.
BOOL CRenderTarget::final_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    //	The visualiser arm's VS. The mounted arm drives each element's own handle instead.
    if (!r5_fullscreen_vs())
        return FALSE;

    //	Both mounted halves of R4's combine_2_NAA and combine_2_NAA_D elements, each pair reflected into one table:
    //	stub_notransform_aa_AA.vs reads screen_res out of the corpus static_globals block and the pixel body reads the
    //	same name, and parse_vk merges the two stages' views of one name into a single R_constant with a per-stage
    //	offset each, so they must share a table (r5_accum_pass_compile pairs for the same reason). Both helpers log
    //	their corpus-side failure reason themselves.
    //
    //	The distorted final element's pixel body is a stock file rather than a mod override, and carries nothing but a
    //	distortion define and an include of the undistorted body, so the formulas still come from whichever override of
    //	that body the compiler's include handler resolves. Its vertex body is stock and unoverridden too. R4 compiles
    //	both pairs, which proves all the names resolve.
    static LPCSTR const naa_ps_name[FinalElementCount] = {
        "combine_2_naa",
        "combine_2_naa_d",
    };
    for (u32 element = FinalPlain; element < FinalElementCount; ++element)
    {
        R5FinalPass& pass = g_final_naa[element];
        pass.vs = r5_corpus_vs("stub_notransform_aa_AA", "r5_combine_final_vs", pass.table, pass.vs);
        if (!pass.vs)
            return FALSE;
        pass.ps = r5_pp_corpus_compile(naa_ps_name[element], pass.table, "r5_combine_final");
        if (VK_NULL_HANDLE == pass.ps)
            return FALSE;
    }

    //	R4's g_aa_AA, fvf and streams: XYZRHW + seven texcoord sets, 2D for 0-4 and 4D for 5-6, over the shared dynamic
    //	vertex stream and RCache.QuadIB. r5_decl_from_fvf turns that into v_aa_AA's input signature, so the declaration
    //	this pipeline is built against is the corpus struct itself (see the g_final_geom declaration). Created here
    //	rather than in Create because it is meaningful only once the mounted VS that consumes it compiled.
    const u32 fvf_aa_AA = D3DFVF_XYZRHW | D3DFVF_TEX7 | D3DFVF_TEXCOORDSIZE2(0) |
                          D3DFVF_TEXCOORDSIZE2(1) | D3DFVF_TEXCOORDSIZE2(2) | D3DFVF_TEXCOORDSIZE2(3) |
                          D3DFVF_TEXCOORDSIZE2(4) | D3DFVF_TEXCOORDSIZE4(5) | D3DFVF_TEXCOORDSIZE4(6);
    g_final_geom.create(fvf_aa_AA, RCache.Vertex.Buffer(), RCache.QuadIB);
    if (!g_final_geom)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK combine_2: v_aa_AA geometry creation failed");
        return FALSE;
    }

    //	Every sampler common_samplers.h declares that reflects, each with its R4 semantics: the mounted body reaches
    //	s_distort/s_position through smp_nofilter (point/clamp), s_image and s_bloom through smp_rtlinear
    //	(linear/clamp), and s_lut_atlas plus screenspace_debanding.h's taps through smp_linear (linear/wrap).
    //	smp_nofilter is the `required` name because gbuffer_load_data's non-MSAA arm samples exclusively through it;
    //	see r5_pp_prog_samplers for why that stays advisory.
    for (R5FinalPass& pass : g_final_naa)
        if (!r5_pp_fixed_function_state(pass.table, "smp_nofilter", pass.state))
            return FALSE;

    VK_StageReflection copy_stage;
    //	The G-buffer visualiser arm and only that arm, never a fallback for the mounted body. It puts buffer values on
    //	screen with no tonemap, grade, bloom, displacement, motion blur or dither, and pairs with the vertex-id triangle
    //	rather than the mounted vertex shader and its quad.
    static LPCSTR g_FinalCopyPS =
        "Texture2D s_image;\n"
        "sampler smp_rtlinear;\n"
        "struct VSOut { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };\n"
        "float4 main(VSOut i) : SV_Target\n"
        "{\n"
        "    return float4(s_image.Sample(smp_rtlinear, i.uv).rgb, 1.0);\n"
        "}\n";

    g_final_copy.ps = r5_comp_compile(g_FinalCopyPS, "ps_5_0", RC_dest_pixel, copy_stage,
                                      g_final_copy.table, "r5_combine_final_copy");
    if (VK_NULL_HANDLE == g_final_copy.ps)
        return FALSE;
    if (!r5_pp_fixed_function_state(g_final_copy.table, "smp_rtlinear", g_final_copy.state))
        return FALSE;

    //	Only s_image is required: a final body that does not read the scene cannot show it. Every other input is bound
    //	when the body reflects it and skipped when it does not, as R4's r_dx10Texture does. The stock body reads
    //	s_position for motion blur alone, so it does not reflect with motion blur off; with SSFX_BLOOM on the body
    //	reads s_ssfx_bloom in place of s_bloom.
    const R_constant* c_copy_img = r5_require_constant(g_final_copy.table, "s_image",
                                                       "VK combine_2: s_image missing from the visualiser copy reflection");
    if (!c_copy_img)
        return FALSE;
    for (u32 element = FinalPlain; element < FinalElementCount; ++element)
    {
        if (!g_final_naa[element].table.get("s_image"))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK combine_2: s_image missing from the %s reflection", naa_ps_name[element]);
            return FALSE;
        }
    }

    //	Optional set, bound iff the compiled body reflects the name and R5 owns the target. This is
    //	blender_combine.cpp's case-2/4 registration list minus what R5 has no producer for, and it is reflection-driven
    //	for R4's own reason (r_dx10Texture's `if (!C) return;`, Blender_Recorder_R3.cpp): a declared name the body never
    //	samples is absent from the constant table and never reaches a slot. On this corpus every entry is expected to
    //	be absent:
    //	 - s_diffuse: gbuffer_load_data samples it, but the mounted body reads only gbd.P, so DXC eliminates the albedo
    //	   tap;
    //	 - s_bloom_new: no r3 body in this install references it;
    //	 - s_ssfx_bloom: SSFX_BLOOM is commented out (see above);
    //	 - s_blur_2/4/8 and s_motion_vectors: night_vision.h declares taps on them, but combine_2_naa.ps calls only
    //	   compute_lens_mask / aspect_ratio_correction(), so nvg_process/luma_sharpen/glitchEffect/bokeh_pass are
    //	   unreachable.
    //	Registering them costs one table lookup each at init and binds the moment a corpus variant does read one. An
    //	unbound reflected slot reads R5's 1x1 transparent-black stand-in, this file's idiom for a missing optional input.
    struct FinalOptTex
    {
        LPCSTR name;
        ref_rt* rt;
    };
    const FinalOptTex opt[] = {
        {"s_diffuse", &rt_Color},
        {"s_bloom_new", &rt_pp_bloom},
        {"s_ssfx_bloom", &rt_ssfx_bloom1},
        {"s_ssfx_sss", &rt_ssfx_sss},
        {"s_blur_2", &rt_blur_2},
        {"s_blur_4", &rt_blur_4},
        {"s_blur_8", &rt_blur_8},
        {"s_motion_vectors", &rt_MotionVectors},
    };

    //	Corpus textures, R4's registry paths. Filesystem first, then .create: CResourceManager::_CreateTexture always
    //	allocates and registers a CTexture before Preload/Load run, so a ref_texture handle is truthy even for a name
    //	with no backing file (see ppgasmask_dudv_init). A missing lut_atlas.dds leaves that slot on the stand-in, and
    //	ssfx_lut.x (ps_ssfx_lut, default all-zero) makes ssfx_lut_pp's closing lerp the identity, so the LUT degrades as
    //	the LUT and never as the frame.
    struct FinalCorpusTex
    {
        LPCSTR name;
        LPCSTR path;
        ref_texture* tex;
    };
    const FinalCorpusTex corpus_tex[] = {
        {"s_lut_atlas", "shaders\\lut_atlas", &g_final_lut_atlas},
        {"s_lens_dirt", "shaders\\lens_dirt", &g_final_lens_dirt},
        {"s_noise_1", "shaders\\noise\\noise_tex", &g_final_noise_1},
    };

    //	[chain][smaa]: smaa=1 is the SMAA variant, identical but for s_image, which reads rt_smaa_out instead of the chain
    //	source (see R5FinalPass's texture-list comment for why smaa=1 is built twice, once per chain value, rather than
    //	shared). Built even when the SMAA/chain targets are absent; phase_smaa/phase_pp_chain decide which entry the
    //	frame uses, and neither reports work it did not do.
    for (u32 chain = 0; chain < 2; ++chain)
    {
        ref_rt& chain_img = (1 == chain && r5_rt_has_image(rt_pp_scratch)) ? rt_pp_scratch : post_scene();
        for (u32 aa = 0; aa < 2; ++aa)
        {
            g_final_copy.tex[chain][aa] = xr_new<STextureList>();
            r5_bind_tex(*g_final_copy.tex[chain][aa], *c_copy_img,
                        r5_final_image_texture(aa, chain_img, rt_smaa_out));
        }
    }
    for (u32 element = FinalPlain; element < FinalElementCount; ++element)
    {
        R5FinalPass& pass = g_final_naa[element];
        R_constant* c_img = pass.table.get("s_image");
        R_constant* c_blm = pass.table.get("s_bloom");
        R_constant* c_dst = pass.table.get("s_distort");
        R_constant* c_pos = pass.table.get("s_position");
        for (u32 chain = 0; chain < 2; ++chain)
        {
            ref_rt& chain_img = (1 == chain && r5_rt_has_image(rt_pp_scratch)) ? rt_pp_scratch : post_scene();
            for (u32 aa = 0; aa < 2; ++aa)
            {
                const ref_texture img_tex = r5_final_image_texture(aa, chain_img, rt_smaa_out);
                pass.tex[chain][aa] = xr_new<STextureList>();
                pass.tex_nb[chain][aa] = xr_new<STextureList>();
                //	The chainless list drops s_bloom and nothing else: rt_bloom_1 is undefined image memory until
                //	composite_bloom_init has run, and blend_soft(img, 0) (an sRGB inverse-tonemap add in the mounted closure) is
                //	the identity for a zero addend, so bloom fails as bloom, never as the frame. Every other input is orthogonal
                //	to whether the chain came up.
                STextureList* both[2] = {pass.tex[chain][aa], pass.tex_nb[chain][aa]};
                for (STextureList* list : both)
                {
                    r5_bind_tex(*list, *c_img, img_tex);
                    if (c_dst)
                        r5_bind_tex(*list, *c_dst, rt_Distort->pTexture);
                    if (c_pos)
                        r5_bind_tex(*list, *c_pos, rt_Position->pTexture);
                    for (const FinalOptTex& o : opt)
                        if (*o.rt)
                            r5_bind_rt(*list, pass.table, o.name, *o.rt);
                    for (const FinalCorpusTex& t : corpus_tex)
                    {
                        R_constant* c = pass.table.get(t.name);
                        if (!c)
                            continue;
                        string_path fn;
                        if (!*t.tex && !FS.exist(fn, "$game_textures$", t.path, ".dds"))
                            continue;
                        if (!*t.tex)
                            t.tex->create(t.path);
                        r5_bind_tex(*list, *c, *t.tex);
                    }
                }
                if (c_blm)
                    r5_bind_tex(*pass.tex[chain][aa], *c_blm, rt_bloom_1->pTexture);
            }
        }

        //	One line per reflected optional, so a corpus swap that switches one on is visible in the log rather than only in
        //	the picture.
        if (RenderDebug::Enabled())
        {
            for (const FinalOptTex& o : opt)
                RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                            "VK %s: %-18s %s", naa_ps_name[element], o.name,
                            !pass.table.get(o.name) ? "not reflected (no consumer in this body)"
                            : *o.rt                 ? "bound"
                                                    : "reflected but no R5 target - reads the stand-in");
            for (const FinalCorpusTex& t : corpus_tex)
                RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                            "VK %s: %-18s %s", naa_ps_name[element], t.name,
                            !pass.table.get(t.name) ? "not reflected (no consumer in this body)"
                            : *t.tex                ? "bound"
                                                    : "reflected but $game_textures$ has no file - reads the stand-in");
        }
    }
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK combine_2: ready (mounted plain + distorted elements)");
    return TRUE;
}

//	The edge-AA family: R4's pair of mounted elements, plain and distorted, both over the same mounted vertex body.
//	Lazily invoked from phase_combine_final() only when the AA flag is set, and latched independently: a compile
//	failure degrades to the always-available non-AA pipeline rather than taking down the swapchain combine.
BOOL CRenderTarget::final_aa_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	R4's two elements differ only by the distortion define, which the second body supplies itself before including
    //	the first.
    static LPCSTR const aa_ps_name[FinalElementCount] = {
        "combine_2_aa",
        "combine_2_aa_d",
    };
    for (u32 element = FinalPlain; element < FinalElementCount; ++element)
    {
        R5FinalPass& pass = g_final_aa[element];
        //	Both stages share this element's table: the mounted vertex body and the pixel closure both consume screen_res,
        //	and a merged table lets one texture list carry both stages' bindings. The handle is passed back as `reuse` so a
        //	re-init recycles this element's pool slot.
        pass.vs = r5_corpus_vs("stub_notransform_aa_AA", "r5_combine_final_aa_vs",
                               pass.table, pass.vs);
        if (!pass.vs)
            return FALSE;
        pass.ps = r5_pp_corpus_compile(aa_ps_name[element], pass.table,
                                       "r5_combine_final_aa");
        if (VK_NULL_HANDLE == pass.ps)
            return FALSE;
        if (!r5_pp_fixed_function_state(pass.table, "smp_nofilter", pass.state))
            return FALSE;

        //	Only s_image is required, the same rule as final_init above.
        R_constant* c_img = pass.table.get("s_image");
        R_constant* c_blm = pass.table.get("s_bloom");
        R_constant* c_dst = pass.table.get("s_distort");
        R_constant* c_pos = pass.table.get("s_position");
        if (!c_img)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK combine_2 aa: s_image missing from the %s reflection", aa_ps_name[element]);
            return FALSE;
        }

        //	Everything else R4's element registers: bound when this closure reflects it and this renderer owns the source,
        //	never required. An include closure that turns a dead resource live gets its binding without any renderer change.
        struct AAOptTex
        {
            LPCSTR name;
            ref_rt* rt;
        };
        const AAOptTex opt[] = {
            {"s_diffuse", &rt_Color},
            {"s_bloom_new", &rt_pp_bloom},
            {"s_ssfx_bloom", &rt_ssfx_bloom1},
            {"s_ssfx_sss", &rt_ssfx_sss},
            {"s_blur_2", &rt_blur_2},
            {"s_blur_4", &rt_blur_4},
            {"s_blur_8", &rt_blur_8},
            {"s_motion_vectors", &rt_MotionVectors},
        };
        struct AACorpusTex
        {
            LPCSTR name;
            ref_texture* tex;
        };
        const AACorpusTex corpus_tex[] = {
            {"s_lut_atlas", &g_final_lut_atlas},
            {"s_lens_dirt", &g_final_lens_dirt},
            {"s_noise_1", &g_final_noise_1},
        };
        for (u32 chain = 0; chain < 2; ++chain)
        {
            ref_rt& chain_img = (1 == chain && r5_rt_has_image(rt_pp_scratch)) ? rt_pp_scratch : post_scene();
            for (u32 aa = 0; aa < 2; ++aa)
            {
                const ref_texture img_tex = r5_final_image_texture(aa, chain_img, rt_smaa_out);
                //	Two lists per slot, differing only in the bloom source: set_Textures rebinds on list pointer change, so the
                //	with-bloom and no-bloom shapes must be separate objects rather than one list mutated per frame.
                auto build = [&](STextureList*& list, BOOL with_bloom)
                {
                    list = xr_new<STextureList>();
                    r5_bind_tex(*list, *c_img, img_tex);
                    if (with_bloom && c_blm)
                        r5_bind_tex(*list, *c_blm, rt_bloom_1->pTexture);
                    if (c_pos)
                        r5_bind_tex(*list, *c_pos, rt_Position->pTexture);
                    if (c_dst && rt_Distort)
                        r5_bind_tex(*list, *c_dst, rt_Distort->pTexture);
                    for (const AAOptTex& o : opt)
                        if (*o.rt)
                            r5_bind_rt(*list, pass.table, o.name, *o.rt);
                    for (const AACorpusTex& t : corpus_tex)
                        if (*t.tex)
                            r5_bind_tex(*list, pass.table, t.name, *t.tex);
                };
                build(pass.tex[chain][aa], TRUE);
                build(pass.tex_nb[chain][aa], FALSE);
            }
        }
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK combine_2 aa: ready (mounted plain + distorted elements)");
    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	The corpus-PS compile helper: loads the deployed r3\<ps_name>.ps off $game_shaders$ (the mod-authoring surface)
//	through r5_corpus_shader_load with the r5_build_shader_defines set, reflecting into the caller's table. Not
//	CResourceManager::_CreatePS, which substitutes stub_default.ps for a missing file.
VkShaderModule r5_pp_corpus_compile(LPCSTR ps_name, R_constant_table& table, LPCSTR debug_name)
{
    xr_vector<std::pair<shared_str, shared_str>> defines;
    r5_build_shader_defines(defines);

    VkShaderModule module = VK_NULL_HANDLE;
    VK_StageReflection stage;
    if (!r5_corpus_shader_load(ps_name, ".ps", "ps_5_0", RC_dest_pixel, defines, module, table, stage))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK corpus pass: %s.ps unavailable for %s", ps_name, debug_name);
        return VK_NULL_HANDLE;
    }
    return module;
}

//	One mounted pass: R4's vertex body and R4's pixel body, both reflected into this pass's single table. The vertex
//	reflection has to land in this table because a constant upload is dispatched by its destination stage, so the
//	vertex handle is per pass and never shared between passes. The handle goes in and comes back out, so a re-init
//	recycles its pool slot. Order is load bearing: the vertex stage must be reflected into the table before the
//	caller builds its state from that same table.
BOOL CRenderTarget::pp_stage_init(LPCSTR vs_name, LPCSTR ps_name, LPCSTR debug_name,
                                  R_constant_table& table, VkShaderModule& out_ps,
                                  SVS*& out_vs)
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    if (!r5_screen_geom_ensure())
        return FALSE;
    out_vs = r5_corpus_vs(vs_name, debug_name, table, out_vs);
    if (!out_vs)
        return FALSE;
    out_ps = r5_pp_corpus_compile(ps_name, table, debug_name);
    return VK_NULL_HANDLE != out_ps;
}

//	R4's phase_pp_bloom constants (shared code already compiled into R5).
extern Fvector4 ps_pp_bloom_thresh;
extern Fvector4 ps_pp_bloom_weight;

//	Four immutable lists, one per blur draw's source, never mutated in place: CBackend::set_Textures early-outs on
//	pointer equality (vkR_Backend_Runtime.cpp, `if (T == _T) return`), so reusing one list object across draws whose
//	source differs would leave the second draw sampling the first draw's texture. The three horizontal draws share
//	g_ppblur.tex[R5_PPBLUR_SRC] (all read the same post_scene() image; see phase_pp_chain); each vertical draw gets its own,
//	since each reads a different octave's horizontal scratch.
enum R5PPBlurSource : u32
{
    R5_PPBLUR_SRC,
    R5_PPBLUR_H2,
    R5_PPBLUR_H4,
    R5_PPBLUR_H8,
    R5_PPBLUR_SOURCES,
};
static R5Pass<STextureList* [R5_PPBLUR_SOURCES]> g_ppblur;
static R5Pass<> g_ppbloom;

//	DoF's two elements (blender_dof.cpp case 0/1), independent shader/state/table pairs: E[0] depth_of_field writes
//	rt_dof, E[1] post_processing reads it back into the chain.
//	E[0]'s s_image source varies with pp_chain_src() (0 = post_scene(), 1 = rt_pp_scratch): two lists indexed by
//	m_pp_chain, never one mutated in place (same trap as g_final_naa[].tex[2]/g_ppblur.tex). E[1]'s
//	samplero_pepero is always rt_dof, so one fixed list suffices.
static R5Pass<STextureList* [2]> g_ppdof;
static R5Pass<> g_ppdofcopy;

//	LUT stage globals; see lut_init's header (r5_rendertarget.h) for the R4 citation. Chain-indexed like DoF/gasmask
//	(0=post_scene(), 1=rt_pp_scratch), for the same set_Textures pointer-equality reason.
static R5Pass<STextureList* [2]> g_lut;
//	The LUT stage sits between DoF and gasmask in R4's order. See lut_init's header (r5_rendertarget.h) for the R4
//	citation and why this stage is functionally identity on the deployed corpus.
BOOL CRenderTarget::lut_init()
{
    if (!pp_stage_init("stub_screen_space", "pp_lut", "r5_pp_lut", g_lut.table, g_lut.ps, g_lut.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_lut.table, "smp_nofilter", g_lut.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_lut.table, "s_image", "VK pp_chain: 's_image' missing from lut reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_lut.tex[0]);
    xr_delete(g_lut.tex[1]);
    g_lut.tex[0] = xr_new<STextureList>();
    g_lut.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_lut.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_lut.tex[1], *c_img, rt_pp_scratch->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: lut ready");
    return TRUE;
}

//	The gasmask dudv stage, R4's blender_gasmask_dudv.cpp. Owns no dedicated render target: it reads pp_chain_src()
//	and writes pp_chain_dst() directly (R5's ping-pong standing in for R4's u_setrt/CopyResource pair), the shape of
//	DoF's E[1]. Droplets (blender_gasmask_drops.cpp) are a separate, independently gated stage nested inside the same
//	mask_control.x gate at the draw site, as R4 nests them (r4_rendertarget_phase_combine.cpp: droplets without a mask
//	is not reachable).
//	Indexed by m_pp_chain (0=post_scene(), 1=rt_pp_scratch), for the same set_Textures pointer-equality reason as
//	g_ppdof.tex.
static R5Pass<STextureList* [2]> g_ppgasmask_dudv;
static R5Pass<STextureList* [2]> g_ppgasmask_drops;
//	Content textures, R4's registry paths: loaded once behind a guard. r5_ppchain_shutdown releases them, since a
//	file static would otherwise outlive the device it was created against.
static ref_texture g_mask_nm[10];
static ref_texture g_mask_droplets;
static ref_texture g_mask_noise;

//	Night vision / heat vision / fake scope globals; see their init functions' headers (r5_rendertarget.h) for the
//	R4 citations. Chain-indexed like DoF/gasmask/LUT (0=post_scene(), 1=rt_pp_scratch).
static R5Pass<STextureList* [2]> g_nightvision[3];
static R5Pass<STextureList* [2]> g_heatvision;
static R5Pass<STextureList* [2]> g_fakescope;
//	s_scope's registry alias: a $user$ name, not a file asset, lazily created and released by r5_ppchain_shutdown,
//	because r2_RT_scopert has no R5 writer. Create() allocates rt_ScopeRT under that name (R4's rt_fakescope), so the
//	handle resolves to a real target holding whatever its initial transition left, as R4's undefined-until-written one
//	does; the 1x1 stand-in covers only a failed allocation.
static ref_texture g_fakescope_scope;

//	The menu compositor. Single fixed list, not chain-indexed like the pp-chain stages above: rt_menu_color/
//	rt_menu_mask are dedicated targets whose pointer never changes frame to frame (unlike post_scene()/
//	rt_pp_scratch's ping-pong), so one STextureList built once at init avoids the set_Textures pointer-equality trap;
//	only a list that changes which texture it names between draws needs the two-list alternation.
static R5Pass<> g_menu_distort;

void r5_ppchain_shutdown()
{
    //	Assets held in file statics; the chain's texture lists are already released, so these drop the last
    //	references before the device goes.
    for (ref_texture& t : g_mask_nm)
        t.destroy();
    g_mask_droplets.destroy();
    g_mask_noise.destroy();
    g_fakescope_scope.destroy();
}

//	True when the reflected body declares at least one sampler of any name. ParseResources files every reflected
//	standalone sampler as an RC_sampler constant, so this separates a texel-fetch-only body (nothing to program) from
//	one whose samplers the bank does not know (a real failure).
BOOL r5_table_declares_sampler(const R_constant_table& table)
{
    for (const ref_constant& c : table.table)
        if (RC_sampler == c->type)
            return TRUE;
    return FALSE;
}

//	Programs every sampler common_samplers.h declares that a corpus stage is known to need, each by its reflected
//	slot and only when the compiled module's reflection carries it (an unused declaration never reflects out of a
//	given .ps). States are common_samplers.h's inline comments, R4's real semantics:
//	  smp_nofilter: CLAMP, POINT/NONE/POINT
//	  smp_rtlinear: CLAMP, LINEAR/NONE/LINEAR
//	  smp_linear:   WRAP, LINEAR/LINEAR/LINEAR (gasmask_drops needs this one, blender_gasmask_drops.cpp)
//	  smp_base:     WRAP, LINEAR/LINEAR/LINEAR. R4 registers it anisotropic, but its phase_scene_end lowers the
//	                maximum anisotropy to 1 before these passes run. No D3DTEXF_ANISOTROPIC here: the state decoder
//	                (vkState.cpp) takes any min/mag token but LINEAR as point
//	'required' is the caller's expected sampler (a diagnostic, not a contract; see the note below); every name is
//	bound only if present. Sets every SAMP state directly rather than through r5_set_sampler: that helper hardcodes
//	MIPFILTER=NONE, which smp_linear/smp_base's R4 semantics both contradict (MIPFILTER=LINEAR).
BOOL r5_pp_prog_samplers(R_constant_table& table, SimulatorStates& code, LPCSTR required)
{
    static const R5SampSpec samplers[] = {
        {"smp_nofilter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
        {"smp_rtlinear", D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
        {"smp_linear", D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTADDRESS_WRAP},
        {"smp_base", D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTADDRESS_WRAP},
        //	Sampled through a locally declared "smp_point" by ssfx_taa.ps/ssfx_taa_sharp.ps (motion blur's own smp_point
        //	declaration is dead in that shader's body and deliberately left unbound). R4 wraps this one, so its TAA and
        //	sharpening read the opposite edge of the screen along the border. Clamped here, as smp_nofilter is.
        {"smp_point", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
    };
    const BOOL found_any = 0 != r5_prog_sampler_bank(table, code, samplers, u32(std::size(samplers)));
    BOOL found_required = FALSE;
    for (const R5SampSpec& s : samplers)
        if (required && 0 == xr_strcmp(s.name, required) && table.get(s.name))
            found_required = TRUE;
    //	`required` is the caller's expected sampler, not a hard contract: corpus versions legitimately swap which bank
    //	sampler a body uses (deployed ssfx_rain.ps samples smp_rtlinear where R4's blender declares smp_nofilter; the
    //	IL/SSR/blur/gasmask/sss_ext bodies do the same). DXC reflection keeps only sampled names, so requiring one
    //	exact name would hard-fail whole features over a filtering-neutral corpus difference. Every reflected bank
    //	sampler above is programmed with its correct per-name state regardless; the one genuine failure is a body
    //	reflecting samplers of which none is in the bank (it would draw through the pipeline defaults).
    if (required && !found_required && found_any)
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK pp_chain: '%s' not reflected (corpus samples through another bank sampler) - continuing", required);
    //	A body that fetches only by texel (Load / operator[]) declares no sampler, because DXC drops every unused one
    //	(the mounted SSFX SSS/IL blur and wave bodies). There is no sampler state to get wrong, so it is a success, not
    //	the "draws through defaults" failure below.
    if (!found_any && !r5_table_declares_sampler(table))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK pp_chain: body declares no sampler ('%s' expected) - nothing to program", required ? required : "none");
        return TRUE;
    }
    if (!found_any)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: no known sampler ('%s' expected) in reflection", required ? required : "none");
        return FALSE;
    }
    return TRUE;
}

//	Collapses the fixed-function tail every pp-chain stage repeats right after pp_stage_init()'s shader-compile and
//	reflection step: depth test and write, stencil and blend all off, culling none, then the sampler programming and
//	the state create. Output-parameter shape so each call site's failure behaviour is that of the inlined code: a
//	sampler-bind failure returns FALSE without touching `out`, leaving the caller's global as it was, and only a
//	successful bind reaches the state create, whose result is assigned unconditionally, a null one included.
BOOL r5_pp_fixed_function_state(R_constant_table& table, LPCSTR sampler_req, vkState*& out)
{
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    if (!r5_pp_prog_samplers(table, code, sampler_req))
        return FALSE;
    out = vkState::Create(code);
    return TRUE;
}

//	Independent of ppbloom_init below: each corpus stage degrades on its own rather than one compile failure taking
//	down the sibling that does not depend on it on this install (the vanilla pp_bloom.ps stub never samples
//	s_blur_2/4/8; see phase_pp_chain). A GAMMA pp_bloom.ps that does sample the blur octaves also degrades gracefully
//	if blur alone failed: the unbound optional s_blur_2/4/8 slots read the 1x1 transparent-black stand-in, this
//	file's idiom for a missing optional input (rt_Distort/s_occ and siblings). Bloom fails as bloom, never as the frame.
BOOL CRenderTarget::ppblur_init()
{
    if (!pp_stage_init("stub_screen_space", "pp_blur", "r5_pp_blur", g_ppblur.table, g_ppblur.ps, g_ppblur.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_ppblur.table, "smp_nofilter", g_ppblur.state))
        return FALSE;

    const R_constant* c_img_blur = r5_require_constant(g_ppblur.table, "s_image", "VK pp_chain: 's_image' missing from pp_blur reflection");
    if (!c_img_blur)
        return FALSE;
    g_ppblur.tex[R5_PPBLUR_SRC] = xr_new<STextureList>();
    r5_bind_tex(*g_ppblur.tex[R5_PPBLUR_SRC], *c_img_blur, post_scene()->pTexture);
    g_ppblur.tex[R5_PPBLUR_H2] = xr_new<STextureList>();
    r5_bind_tex(*g_ppblur.tex[R5_PPBLUR_H2], *c_img_blur, rt_blur_h_2->pTexture);
    g_ppblur.tex[R5_PPBLUR_H4] = xr_new<STextureList>();
    r5_bind_tex(*g_ppblur.tex[R5_PPBLUR_H4], *c_img_blur, rt_blur_h_4->pTexture);
    g_ppblur.tex[R5_PPBLUR_H8] = xr_new<STextureList>();
    r5_bind_tex(*g_ppblur.tex[R5_PPBLUR_H8], *c_img_blur, rt_blur_h_8->pTexture);

    //	s_position, bind-if-reflected: the mounted pp_blur.ps's NVG-branch half-res DOF passes read
    //	`s_position.Load(...).z` (centre tap and every ring sample) to weight the blur by scene depth so it does not
    //	blur across a depth discontinuity (divided by farthest_depth, compared with a 0.04 threshold). Left unbound, the
    //	1x1 transparent-black stand-in's .z reads 0 for every tap, collapsing every comparison to one constant and
    //	degrading the NVG DOF blur to a plain non-depth-aware blur: narrow (NVG-only) but real. Bound to all four lists:
    //	the NVG branch is reached regardless of which blur_params.z tier is running, as s_image is across all four.
    if (rt_Position)
        for (STextureList* list : {g_ppblur.tex[R5_PPBLUR_SRC], g_ppblur.tex[R5_PPBLUR_H2], g_ppblur.tex[R5_PPBLUR_H4], g_ppblur.tex[R5_PPBLUR_H8]})
            r5_bind_rt(*list, g_ppblur.table, "s_position", rt_Position);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: blur ready");
    return TRUE;
}

//	Independent of ppblur_init above; see its comment.
BOOL CRenderTarget::ppbloom_init()
{
    if (!pp_stage_init("stub_screen_space", "pp_bloom", "r5_pp_bloom", g_ppbloom.table, g_ppbloom.ps, g_ppbloom.vs))
        return FALSE;

    //	Every name this helper knows is bound if present: smp_nofilter is the only one this install's stub reflects, but
    //	a GAMMA body declaring smp_rtlinear/smp_linear/smp_base too (all four are global declarations,
    //	common_samplers.h) gets each one's R4 state rather than the pipeline defaults.
    if (!r5_pp_fixed_function_state(g_ppbloom.table, "smp_nofilter", g_ppbloom.state))
        return FALSE;

    const R_constant* c_img_bloom = r5_require_constant(g_ppbloom.table, "s_image", "VK pp_chain: 's_image' missing from pp_bloom reflection");
    if (!c_img_bloom)
        return FALSE;
    g_ppbloom.tex = xr_new<STextureList>();
    r5_bind_tex(*g_ppbloom.tex, *c_img_bloom, post_scene()->pTexture);
    //	R4's blender binds these unconditionally, but the compiled module carries only what its body samples: absent on
    //	this install's identity stub, present the moment a real body reads them. Blur may have failed independently (see
    //	this function's header), but an absent rt_blur_2/4/8 read is impossible here: m_ppchain_ok (Create's
    //	all-or-nothing target latch) gates both stages on every target existing, blur's compiled state notwithstanding.
    r5_bind_rt(*g_ppbloom.tex, g_ppbloom.table, "s_blur_2", rt_blur_2);
    r5_bind_rt(*g_ppbloom.tex, g_ppbloom.table, "s_blur_4", rt_blur_4);
    r5_bind_rt(*g_ppbloom.tex, g_ppbloom.table, "s_blur_8", rt_blur_8);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: pp_bloom ready%s",
                g_ppbloom.table.get("s_blur_2") ? "" : " (identity stub on this install)");
    return TRUE;
}

//	DoF's two elements, R4's blender_dof.cpp: E[0] "depth_of_field" (s_position=r2_RT_P, s_image=r2_RT_generic0,
//	s_blur_2=r2_RT_blur_2, writes r2_RT_dof), E[1] "post_processing" (samplero_pepero=r2_RT_dof, writes back into the
//	scene image). Both corpus files exist in the deployed install (r3/depth_of_field.ps, r3/post_processing.ps), so
//	R4's two-element shape is used rather than a single-stage fallback. Independent of ppblur_init/ppbloom_init for
//	the reason they are independent of each other; E[0]'s draw additionally requires m_ppblur_ready (see this
//	function's header declaration).
BOOL CRenderTarget::ppdof_init()
{
    if (!pp_stage_init("stub_screen_space", "depth_of_field", "r5_depth_of_field", g_ppdof.table, g_ppdof.ps, g_ppdof.vs))
        return FALSE;

    //	Depth_of_field.ps samples exclusively through smp_nofilter (as pp_blur/pp_bloom do).
    if (!r5_pp_fixed_function_state(g_ppdof.table, "smp_nofilter", g_ppdof.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_ppdof.table, "s_image", "VK pp_chain: 's_image' missing from depth_of_field reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ppdof.tex[0]);
    xr_delete(g_ppdof.tex[1]);
    g_ppdof.tex[0] = xr_new<STextureList>();
    g_ppdof.tex[1] = xr_new<STextureList>();
    //	E[0]'s source is pp_chain_src(): index 0 reads post_scene(), index 1 reads rt_pp_scratch. Two lists, never one
    //	mutated in place (the set_Textures pointer-equality trap, vkR_Backend_Runtime.cpp).
    r5_bind_tex(*g_ppdof.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_ppdof.tex[1], *c_img, rt_pp_scratch->pTexture);
    //	s_position and s_blur_2 do not vary with the chain index, so both lists carry the same fixed binding for each.
    //	Blur may have failed independently (m_ppblur_ready, checked at the call site); an absent rt_blur_2 read is
    //	impossible regardless, since m_ppchain_ok gates every target existing.
    for (STextureList* list : g_ppdof.tex)
    {
        r5_bind_rt(*list, g_ppdof.table, "s_position", rt_Position);
        r5_bind_rt(*list, g_ppdof.table, "s_blur_2", rt_blur_2);
    }

    if (!pp_stage_init("stub_screen_space", "post_processing", "r5_post_processing", g_ppdofcopy.table, g_ppdofcopy.ps, g_ppdofcopy.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_ppdofcopy.table, "smp_nofilter", g_ppdofcopy.state))
        return FALSE;

    const R_constant* c_pepero = r5_require_constant(g_ppdofcopy.table, "samplero_pepero",
                                                     "VK pp_chain: 'samplero_pepero' missing from post_processing reflection");
    if (!c_pepero)
        return FALSE;
    xr_delete(g_ppdofcopy.tex);
    g_ppdofcopy.tex = xr_new<STextureList>();
    //	Always rt_dof: E[1] never reads the chain, only E[0]'s own output.
    r5_bind_tex(*g_ppdofcopy.tex, *c_pepero, rt_dof->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: dof ready");
    return TRUE;
}

//	R4's blender_gasmask_dudv.cpp: s_image=r2_RT_generic0, s_mask_droplets="shaders\gasmasks\mask_droplets",
//	s_mask_nm_1..10="shaders\gasmasks\mask_nm_1..10". gasmask_dudv.ps selects among the ten normal maps by mask_control.x
//	(1..10; the deployed .ps body reads .x, not .y); the constant is passed through unchanged, so the shader's own
//	branch is authoritative and R5 does not reproduce the selection CPU-side. The shader also gates its glass
//	reflection arm on mask_control.z == 1 (visor_reflection, SampleLevel through smp_rtlinear), reflected and
//	programmed whenever present, as smp_nofilter's ten Sample() taps are.
BOOL CRenderTarget::ppgasmask_dudv_init()
{
    if (!pp_stage_init("stub_screen_space", "gasmask_dudv", "r5_gasmask_dudv", g_ppgasmask_dudv.table, g_ppgasmask_dudv.ps, g_ppgasmask_dudv.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_ppgasmask_dudv.table, "smp_nofilter", g_ppgasmask_dudv.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_ppgasmask_dudv.table, "s_image", "VK pp_chain: 's_image' missing from gasmask_dudv reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ppgasmask_dudv.tex[0]);
    xr_delete(g_ppgasmask_dudv.tex[1]);
    g_ppgasmask_dudv.tex[0] = xr_new<STextureList>();
    g_ppgasmask_dudv.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ppgasmask_dudv.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_ppgasmask_dudv.tex[1], *c_img, rt_pp_scratch->pTexture);

    //	Ten normal maps, R4's registry paths. `CResourceManager::_CreateTexture` always allocates and registers a
    //	CTexture before Preload/Load run, so a `ref_texture` handle is truthy even for a name with no backing file;
    //	checking `!g_mask_nm[i]` after `.create()` can never detect a missing asset. The filesystem is checked first, as
    //	r5_pp_corpus_compile does for a missing corpus .ps: a name with no file under $game_textures$ never calls
    //	.create() and never gets a binding, so that reflected slot falls to R5's 1x1 transparent-black stand-in (the
    //	fallback rt_secondVP's absence leaves the scope lens reading), degrading that texture, not the stage. Present
    //	files are loaded once (guarded) until r5_ppchain_shutdown releases them.
    static LPCSTR nm_path[10] = {
        "shaders\\gasmasks\\mask_nm_1", "shaders\\gasmasks\\mask_nm_2",
        "shaders\\gasmasks\\mask_nm_3", "shaders\\gasmasks\\mask_nm_4",
        "shaders\\gasmasks\\mask_nm_5", "shaders\\gasmasks\\mask_nm_6",
        "shaders\\gasmasks\\mask_nm_7", "shaders\\gasmasks\\mask_nm_8",
        "shaders\\gasmasks\\mask_nm_9", "shaders\\gasmasks\\mask_nm_10"};
    u32 nm_missing = 0;
    for (u32 i = 0; i < 10; ++i)
    {
        string32 nm_name;
        xr_sprintf(nm_name, "s_mask_nm_%u", i + 1);
        R_constant* c = g_ppgasmask_dudv.table.get(nm_name);
        if (!c)
            continue;
        string_path fn;
        if (!FS.exist(fn, "$game_textures$", nm_path[i], ".dds"))
        {
            ++nm_missing;
            continue;
        }
        if (!g_mask_nm[i])
            g_mask_nm[i].create(nm_path[i]);
        r5_bind_tex(*g_ppgasmask_dudv.tex[0], *c, g_mask_nm[i]);
        r5_bind_tex(*g_ppgasmask_dudv.tex[1], *c, g_mask_nm[i]);
    }
    if (nm_missing)
        RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask dudv - %u/10 normal maps not found under "
                                                                                                             "$game_textures$\\shaders\\gasmasks, those slots read the stand-in",
                    nm_missing);

    {
        string_path fn;
        R_constant* c = g_ppgasmask_dudv.table.get("s_mask_droplets");
        if (c && FS.exist(fn, "$game_textures$", "shaders\\gasmasks\\mask_droplets", ".dds"))
        {
            if (!g_mask_droplets)
                g_mask_droplets.create("shaders\\gasmasks\\mask_droplets");
            r5_bind_tex(*g_ppgasmask_dudv.tex[0], *c, g_mask_droplets);
            r5_bind_tex(*g_ppgasmask_dudv.tex[1], *c, g_mask_droplets);
        }
        else if (c)
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask dudv - mask_droplets not found under "
                                                                                                                 "$game_textures$\\shaders\\gasmasks, that slot reads the stand-in");
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: gasmask dudv ready");
    return TRUE;
}

//	R4's blender_gasmask_drops.cpp: s_image=r2_RT_generic0, s_noise="shaders\gasmasks\mask_noise" (precomputed
//	noise). gasmask_drops.ps is entirely stateless: its droplet field is a pure function of drops_control,
//	mask_control and the engine's `timers` global (drops_control.z*(timers.x + rainAmount*2.0) drives every layer; no
//	texture or buffer carries frame-to-frame accumulation), so "reset without stale state" holds by construction: the
//	instant the gate closes the draw stops, and no accumulator is left behind. The draw call site sets `timers` by
//	name, packed as the standard binder cl_times packs it: (t, t*10, t/10, sin(t)).
BOOL CRenderTarget::ppgasmask_drops_init()
{
    if (!pp_stage_init("stub_screen_space", "gasmask_drops", "r5_gasmask_drops", g_ppgasmask_drops.table, g_ppgasmask_drops.ps, g_ppgasmask_drops.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_ppgasmask_drops.table, "smp_nofilter", g_ppgasmask_drops.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_ppgasmask_drops.table, "s_image", "VK pp_chain: 's_image' missing from gasmask_drops reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_ppgasmask_drops.tex[0]);
    xr_delete(g_ppgasmask_drops.tex[1]);
    g_ppgasmask_drops.tex[0] = xr_new<STextureList>();
    g_ppgasmask_drops.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_ppgasmask_drops.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_ppgasmask_drops.tex[1], *c_img, rt_pp_scratch->pTexture);

    //	Same FS.exist-before-.create() discipline as the ten normal maps above (a CTexture handle is truthy even for a
    //	missing asset): a missing noise texture degrades that slot to the stand-in and logs once rather than failing the
    //	stage.
    if (R_constant* c = g_ppgasmask_drops.table.get("s_noise"))
    {
        string_path fn;
        if (FS.exist(fn, "$game_textures$", "shaders\\gasmasks\\mask_noise", ".dds"))
        {
            if (!g_mask_noise)
                g_mask_noise.create("shaders\\gasmasks\\mask_noise");
            r5_bind_tex(*g_ppgasmask_drops.tex[0], *c, g_mask_noise);
            r5_bind_tex(*g_ppgasmask_drops.tex[1], *c, g_mask_noise);
        }
        else
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask drops - mask_noise not found under "
                                                                                                                 "$game_textures$\\shaders\\gasmasks, that slot reads the stand-in");
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: gasmask drops ready");
    return TRUE;
}

//	See this method's header (r5_rendertarget.h) for the R4 citation. Fails as a unit: any of the three gens
//	missing/failing to compile fails the whole stage, as SMAA's three-shader group does; there is no sane single-gen
//	degrade when r__nightvision could select any of the three at draw time.
BOOL CRenderTarget::nightvision_init()
{
    static const LPCSTR gens[3] = {"nightvision_gen_1", "nightvision_gen_2", "nightvision_gen_3"};
    static const LPCSTR dbg[3] = {"r5_nightvision_gen_1", "r5_nightvision_gen_2", "r5_nightvision_gen_3"};
    for (u32 g = 0; g < 3; ++g)
    {
        if (!pp_stage_init("stub_screen_space", gens[g], dbg[g], g_nightvision[g].table,
                           g_nightvision[g].ps, g_nightvision[g].vs))
            return FALSE;
        if (!r5_pp_fixed_function_state(g_nightvision[g].table, "smp_nofilter", g_nightvision[g].state))
            return FALSE;

        R_constant* c_img = g_nightvision[g].table.get("s_image");
        if (!c_img)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: 's_image' missing from %s reflection", gens[g]);
            return FALSE;
        }
        xr_delete(g_nightvision[g].tex[0]);
        xr_delete(g_nightvision[g].tex[1]);
        g_nightvision[g].tex[0] = xr_new<STextureList>();
        g_nightvision[g].tex[1] = xr_new<STextureList>();
        r5_bind_tex(*g_nightvision[g].tex[0], *c_img, post_scene()->pTexture);
        r5_bind_tex(*g_nightvision[g].tex[1], *c_img, rt_pp_scratch->pTexture);

        //	R4's remaining registration: s_position/s_bloom_new/s_blur_2/4/8/s_heat. Dead on the vanilla gen shaders (the
        //	identity body only samples s_image; see this method's header) but bound anyway, reflection-gated, so a GAMMA gen
        //	shader that uses them picks them up with no further R5 work, as R4's own registration set.
        //	Under o.ssfx_core R4 binds $user$upscaled_pos as s_position in all three generations (blender_nightvision.cpp),
        //	falling back to the G-buffer position when the SSS upscale producer is not running; s_heat stays the plain heat
        //	buffer here, as in R4.
        CRT* pos_src = r5_ssfx_upscaled_pos();
        if (!pos_src)
            pos_src = rt_Position._get();
        for (STextureList* list : g_nightvision[g].tex)
        {
            r5_bind_tex(*list, g_nightvision[g].table, "s_position", pos_src->pTexture);
            r5_bind_rt(*list, g_nightvision[g].table, "s_bloom_new", rt_pp_bloom);
            r5_bind_rt(*list, g_nightvision[g].table, "s_blur_2", rt_blur_2);
            r5_bind_rt(*list, g_nightvision[g].table, "s_blur_4", rt_blur_4);
            r5_bind_rt(*list, g_nightvision[g].table, "s_blur_8", rt_blur_8);
            r5_bind_rt(*list, g_nightvision[g].table, "s_heat", rt_Heat);
        }
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: nightvision ready (3 generations)");
    return TRUE;
}

//	See this method's header (r5_rendertarget.h) for the R4 citation, including why a clean failure to compile here on
//	this install is the same inert result as R4's rather than a gap.
BOOL CRenderTarget::heatvision_init()
{
    if (!pp_stage_init("stub_screen_space", "heatvision", "r5_heatvision", g_heatvision.table, g_heatvision.ps, g_heatvision.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_heatvision.table, "smp_nofilter", g_heatvision.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_heatvision.table, "s_image", "VK pp_chain: 's_image' missing from heatvision reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_heatvision.tex[0]);
    xr_delete(g_heatvision.tex[1]);
    g_heatvision.tex[0] = xr_new<STextureList>();
    g_heatvision.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_heatvision.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_heatvision.tex[1], *c_img, rt_pp_scratch->pTexture);

    //	R4's remaining registration, reflection-gated like nightvision's above.
    //	Under o.ssfx_core R4 binds $user$upscaled_pos / $user$upscaled_heat here (blender_nightvision.cpp, heatvision
    //	element), falling back to the G-buffer position and heat buffers when the SSS upscale producer is not running.
    CRT* pos_src = r5_ssfx_upscaled_pos();
    if (!pos_src)
        pos_src = rt_Position._get();
    CRT* heat_src = r5_ssfx_upscaled_heat();
    if (!heat_src)
        heat_src = rt_Heat._get();
    for (STextureList* list : g_heatvision.tex)
    {
        r5_bind_tex(*list, g_heatvision.table, "s_position", pos_src->pTexture);
        r5_bind_rt(*list, g_heatvision.table, "s_bloom_new", rt_pp_bloom);
        r5_bind_rt(*list, g_heatvision.table, "s_blur_2", rt_blur_2);
        r5_bind_rt(*list, g_heatvision.table, "s_blur_4", rt_blur_4);
        r5_bind_rt(*list, g_heatvision.table, "s_blur_8", rt_blur_8);
        r5_bind_tex(*list, g_heatvision.table, "s_heat", heat_src->pTexture);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: heatvision ready");
    return TRUE;
}

//	See this method's header (r5_rendertarget.h) for the R4 citation and the same corpus-absence reasoning as heat
//	vision above.
BOOL CRenderTarget::fakescope_init()
{
    if (!pp_stage_init("stub_screen_space", "fakescope", "r5_fakescope", g_fakescope.table, g_fakescope.ps, g_fakescope.vs))
        return FALSE;
    if (!r5_pp_fixed_function_state(g_fakescope.table, "smp_nofilter", g_fakescope.state))
        return FALSE;

    const R_constant* c_img = r5_require_constant(g_fakescope.table, "s_image", "VK pp_chain: 's_image' missing from fakescope reflection");
    if (!c_img)
        return FALSE;
    xr_delete(g_fakescope.tex[0]);
    xr_delete(g_fakescope.tex[1]);
    g_fakescope.tex[0] = xr_new<STextureList>();
    g_fakescope.tex[1] = xr_new<STextureList>();
    r5_bind_tex(*g_fakescope.tex[0], *c_img, post_scene()->pTexture);
    r5_bind_tex(*g_fakescope.tex[1], *c_img, rt_pp_scratch->pTexture);

    //	R4's remaining registration: s_scope bound to r2_RT_scopert by registry name, the $user$ alias Create()
    //	allocates as rt_ScopeRT. fakescope.ps declares s_scope, so the slot must be bound.
    if (!g_fakescope_scope)
        g_fakescope_scope.create(r2_RT_scopert);
    //	Under o.ssfx_core R4 binds $user$upscaled_pos as s_position here (CBlender_fakescope), falling back to the
    //	G-buffer position when the SSS upscale producer is not running.
    CRT* pos_src = r5_ssfx_upscaled_pos();
    if (!pos_src)
        pos_src = rt_Position._get();
    for (STextureList* list : g_fakescope.tex)
    {
        r5_bind_tex(*list, g_fakescope.table, "s_position", pos_src->pTexture);
        r5_bind_rt(*list, g_fakescope.table, "s_bloom_new", rt_pp_bloom);
        r5_bind_rt(*list, g_fakescope.table, "s_blur_2", rt_blur_2);
        r5_bind_rt(*list, g_fakescope.table, "s_blur_4", rt_blur_4);
        r5_bind_rt(*list, g_fakescope.table, "s_blur_8", rt_blur_8);
        r5_bind_tex(*list, g_fakescope.table, "s_scope", g_fakescope_scope);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp_chain: fakescope ready");
    return TRUE;
}

//	The menu compositor's corpus stage: R4's s_menu blender (r4_rendertarget.cpp's .create("distort")), distort.ps/.s
//	in the deployed r3 corpus. A 6-line PS: `Texture2D s_distort;` declared locally, `s_base` reflecting in from
//	common_samplers.h (common.h's include), both sampled through smp_rtlinear explicitly (not the smp_base its
//	declaration comments; distort.ps samples it with its own named sampler), offset = (distort.xy-.5h)*def_distort,
//	where def_distort is a compile-time #define (common_defines.h) with no CPU-side constant to wire.
BOOL CRenderTarget::menu_distort_init()
{
    if (!pp_stage_init("stub_notransform_t", "distort", "r5_menu_distort", g_menu_distort.table, g_menu_distort.ps, g_menu_distort.vs))
        return FALSE;

    if (!r5_pp_fixed_function_state(g_menu_distort.table, "smp_rtlinear", g_menu_distort.state))
        return FALSE;

    R_constant* c_base = g_menu_distort.table.get("s_base");
    R_constant* c_dst = g_menu_distort.table.get("s_distort");
    if (!c_base || !c_dst)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK menu: 's_base'/'s_distort' missing from distort reflection");
        return FALSE;
    }
    xr_delete(g_menu_distort.tex);
    g_menu_distort.tex = xr_new<STextureList>();
    //	Fixed pair, not chain-indexed; see the static declarations' comment for why this is not the set_Textures
    //	pointer-equality trap.
    r5_bind_tex(*g_menu_distort.tex, *c_base, rt_menu_color->pTexture);
    r5_bind_tex(*g_menu_distort.tex, *c_dst, rt_menu_mask->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK menu: distort compositor ready");
    return TRUE;
}

//	Step 1 of R4's render_menu(): bind rt_menu_color. Target-only check, deliberately not gated on the compositor
//	shader: a missing shader must not cost the menu draw itself (menu_distort_composite's degrade covers that), only a
//	missing target does (see this method's header declaration for the two-tier contract). No clear: R4's step 1 does
//	not clear rt_Generic_0 either; OnRenderPPUI_main's dialog draws are expected to cover what the compositor reads,
//	and LOAD preserves whatever this target held the last time this path ran, as an uncleared rt_Generic_0 would on R4.
BOOL CRenderTarget::menu_color_begin()
{
    if (!r5_rt_has_image(rt_menu_color) || !r5_rt_has_image(rt_menu_mask))
        return FALSE;
    r5_set_single_RT(rt_menu_color->pRT, nullptr);
    return TRUE;
}

//	Step 2: bind rt_menu_mask and clear it to R4's 127/127/0/127 neutral (r4_R_render.cpp's render_menu, step 2's
//	ClearRenderTargetView call), the value phase_distort_begin's rt_Distort clear carries for the same reason:
//	distort.ps decodes distort.xy-.5h as the no-offset value, and 127/255 is the shader's quantised approximation of
//	.5, not an R5 rounding choice. Reachable only after menu_color_begin returned TRUE: both targets are validated
//	together there.
void CRenderTarget::menu_mask_begin()
{
    r5_set_single_RT(rt_menu_mask->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("menu mask begin", 127.0f / 255.0f, 127.0f / 255.0f, 0.0f, 127.0f / 255.0f);
    //	OnRenderPPUI_PP draws m_pp_draw_wnds, which is legitimately empty (no pp-graded window registered); a pass that
    //	draws nothing leaves the armed clear unopened (rule 1, this file's header comment) and the compositor would then
    //	sample whatever rt_menu_mask held two frames ago instead of R4's neutral. The mask, unlike rt_menu_color, must be
    //	reliably neutral every frame the compositor runs (a stale non-neutral texel is a wrong distortion offset, not
    //	just stale menu art), so apply unconditionally, as phase_frame_begin's exposure-pool prime and phase_accumulate
    //	do for the same "must clear regardless" case.
    RCache.set_RT_apply();
}

//	Step 3: R4's s_menu draw, to the swapchain. Lazy-inits the compositor on first use, as every other corpus stage's
//	ready/failed pair in this file. On shader-compile failure (the corpus distort.ps missing or failing to compile) the
//	menu content already drew into rt_menu_color at step 1, so the degrade is a raw copy of it onto the swapchain
//	rather than losing the menu: a missing shader costs the warp, never the menu.
void CRenderTarget::menu_distort_composite()
{
    r5_stage_ensure(m_menu_distort_ready, m_menu_distort_failed, [&]
                    {
                        return menu_distort_init();
                    });

    if (m_menu_distort_ready)
    {
        RCache.set_RT_present();
        RCache.set_States(g_menu_distort.state);
        RCache.set_VS(g_menu_distort.vs);
        RCache.set_PS((ID3DPixelShader*)g_menu_distort.ps, "r5_menu_distort");
        RCache.clear_GS_HS_DS();
        RCache.set_Constants(&g_menu_distort.table);
        RCache.set_Textures(g_menu_distort.tex);
        //	stub_notransform_t moves every position by half a pixel, so the coordinates carry the same shift (R4's
        //	render_menu). distort.ps still offsets them by the neutral value of the mask, as on R4.
        const float w = float(Device.dwWidth);
        const float h = float(Device.dwHeight);
        r5_screen_quad_draw(w, h, Fvector2().set(0.5f / w, 0.5f / h),
                            Fvector2().set((w + 0.5f) / w, (h + 0.5f) / h), color_rgba(255, 255, 255, 255));
        return;
    }

    //	Degrade: raw copy of rt_menu_color onto this frame's active target, R4's rtPDA/rtSVP blit shape
    //	(r5_transfer_blit). FrameLoopVK.ActiveColorView()/ActiveColorImage() rather than
    //	a raw HWVK.swapchain_views/images[image_index] read, as every other frame-target consumer in this file: the menu
    //	compositor runs only with no level loaded, never on a presentation-suppressed frame, but the active-target
    //	accessors resolve correctly in both modes. The active target is always COLOR_ATTACHMENT_OPTIMAL here regardless
    //	of which PPUI path got us to this call: VK_FrameLoop::BeginFrame opens its scope (and the
    //	UNDEFINED->COLOR_ATTACHMENT_OPTIMAL transition, or LOAD on a registered offscreen view) before CRender::Render
    //	runs, so "no level loaded" changes what drew into it, never its tracked layout. rt_menu_color's source barrier
    //	follows the "real layout, real last access" contract: the source rests in SHADER_READ_ONLY_OPTIMAL
    //	(menu_mask_begin's scope switch away from it already transitioned it there, vkRenderTarget.cpp's Transition),
    //	but nothing has sampled it yet, so the access the barrier must make visible is the COLOR_ATTACHMENT_WRITE of
    //	step 1's draw; declaring SHADER_SAMPLED_READ as the source would describe a read that never happened and leave
    //	the real write unsynchronized against this transfer read.
    if (!FrameLoopVK.m_frame_valid || !rt_menu_color || !rt_menu_color->pRT)
        return;
    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    //	Back to the frame target first, as the compositor does: RCache still stages the mask, and a later draw that
    //	re-applies the staged set would land there. This also opens a frame target nothing has drawn into yet, whose
    //	image is still UNDEFINED while the transfer below declares COLOR_ATTACHMENT_OPTIMAL.
    RCache.set_RT_present();
    const VkImageView active_view = FrameLoopVK.ActiveColorView();
    VkImage active_img = FrameLoopVK.ActiveColorImage();
    VkImage mc_img = RenderTargetsVK.ImageOf((VkImageView)rt_menu_color->pRT);
    if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == active_img || VK_NULL_HANDLE == mc_img)
        return;
    const VkExtent2D active_extent = RenderTargetsVK.ExtentOf(active_view);

    RenderScopeVK.End(cmd);
    const r5_blit_side active_side{active_img, active_extent.width, active_extent.height,
                                   vk_barrier::k_frame_color_layout, vk_barrier::k_frame_color_layout,
                                   vk_barrier::k_frame_color_stage, vk_barrier::k_frame_color_stage,
                                   vk_barrier::k_frame_color_write, vk_barrier::k_frame_color_resume};
    r5_transfer_blit(cmd,
                     {mc_img, rt_menu_color->dwWidth, rt_menu_color->dwHeight,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                     active_side);
    RenderScopeVK.SetFrameTarget(cmd, active_view, active_extent, 0.f, 0.f, 0.f, FALSE);

    static u32 s_degrade_last = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_degrade_last, 5000))
        RendererLog(ELogCategory::Debug, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly, "VK menu: distort compositor unavailable, showing rt_menu_color unwarped");
}

//	The effects of phase_pp_chain, one function each, in the order it runs them. Gates, lazy setup and the
//	ping-pong flip stay with the caller; a stage that moves the chain reads index `chain` and writes `dst`.

//	Blur, R4's element order: h -> rt_blur_h_2, v -> rt_blur_2, h -> rt_blur_h_4, v -> rt_blur_4, h -> rt_blur_h_8,
//	v -> rt_blur_8. blur_params = (dirX, dirY, target_w, target_h), the target's dimensions, not the screen's:
//	vanilla's pp_blur.ps steps by 1/blur_params.z or .w, so screen dims would give a quarter-strength blur at 1/4 res. Every
//	horizontal element reads the same source, r2_RT_generic0, not a cascade off the previous octave's vertical output
//	(blender_blur.cpp cases 0/2/4 all bind r2_RT_generic0). The blur chain does not take part in the ping-pong (the
//	index is not flipped for it): nothing downstream reads its output as the scene image, so its source is always
//	post_scene(): it comes first in R4's fixed order, before any stage can flip m_pp_chain.
static void r5_phase_blur(CRenderTarget& rt)
{
    //	The pyramids are render-sized, so the blur draws at render size like R4's bracket around phase_blur
    //	(r4_rendertarget_phase_combine.cpp). The source image is output-sized and is read by UV, which does not care.
    //	The last octave's scope closes inside the next stage's zone, not this one.
    R5_GPU_SUBZONE("pp/blur");
    R5RenderSizeScope at_render_size;
    const float rw = float(Device.dwWidth);
    const float rh = float(Device.dwHeight);
    auto blur_pass = [&](ref_rt& dst, STextureList* tex, float w_dst, float h_dst, BOOL horizontal)
    {
        r5_set_single_RT(dst->pRT, nullptr);
        //	Every octave pixel is rewritten by the opaque quad below, so the old contents are dead (a discard when the draw
        //	provably covers the whole target, the zero clear otherwise).
        r5_open_overwrite(dst, "pp_chain blur");
        RCache.set_VS(g_ppblur.vs);
        r5_set_pass(g_ppblur.state, g_ppblur.ps, "r5_pp_blur", &g_ppblur.table, tex);
        RCache.set_c("blur_params", horizontal ? 1.f : 0.f, horizontal ? 0.f : 1.f, w_dst, h_dst);
        //	The pixel body gets the device extent: a mounted pp_blur.ps steps by its texel and tells the octaves apart
        //	by comparing blur_params.z with it.
        //	Where a side of the render size does not divide evenly, w_dst or h_dst is fractional and the target is a
        //	fraction of a texel smaller on that side. R4's quad overhangs the target there, so texel n reads
        //	(n + 0.5) / h_dst. The quad here ends at the target's edge and carries the coordinate R4 has at that place.
        //	Coordinates stretched over the target instead drift against the pixel grid, and a body that seeds its
        //	radius from them (SSFX_Blur, the night vision's IGN_calc) drops it to zero at each row or column where the
        //	noise wraps.
        const float tw = float(dst->dwWidth);
        const float th = float(dst->dwHeight);
        r5_screen_quad_draw(tw, th,
                            Fvector2().set(0.f, 0.f), Fvector2().set(tw / w_dst, th / h_dst), color_rgba(0, 0, 0, 255));
    };
    blur_pass(rt.rt_blur_h_2, g_ppblur.tex[R5_PPBLUR_SRC], rw * 0.5f, rh * 0.5f, TRUE);
    blur_pass(rt.rt_blur_2, g_ppblur.tex[R5_PPBLUR_H2], rw * 0.5f, rh * 0.5f, FALSE);
    blur_pass(rt.rt_blur_h_4, g_ppblur.tex[R5_PPBLUR_SRC], rw * 0.25f, rh * 0.25f, TRUE);
    blur_pass(rt.rt_blur_4, g_ppblur.tex[R5_PPBLUR_H4], rw * 0.25f, rh * 0.25f, FALSE);
    blur_pass(rt.rt_blur_h_8, g_ppblur.tex[R5_PPBLUR_SRC], rw * 0.125f, rh * 0.125f, TRUE);
    blur_pass(rt.rt_blur_8, g_ppblur.tex[R5_PPBLUR_H8], rw * 0.125f, rh * 0.125f, FALSE);
}

static void r5_phase_pp_bloom(const ref_rt& rt_pp_bloom)
{
    //	Vanilla note: pp_bloom.ps is a 7-line identity stub on stock 1.5.3, so this draw is identity there and becomes
    //	visible bloom once a mod supplies a real body; the arm runs R4's schedule either way.
    //	rt_pp_bloom is render-sized, so it draws at render size like the blur pyramids above. The scope
    //	closes at the end of this function, ahead of the stages that draw at output size.
    R5_GPU_SUBZONE("pp/bloom");
    R5RenderSizeScope at_render_size;
    r5_set_single_RT(rt_pp_bloom->pRT, nullptr);
    r5_open_overwrite(rt_pp_bloom, "pp_chain bloom");
    RCache.set_VS(g_ppbloom.vs);
    r5_set_pass(g_ppbloom.state, g_ppbloom.ps, "r5_pp_bloom", &g_ppbloom.table, g_ppbloom.tex);
    RCache.set_c("pp_bloom_thresh", ps_pp_bloom_thresh.x, ps_pp_bloom_thresh.y,
                 ps_pp_bloom_thresh.z, ps_pp_bloom_thresh.w);
    RCache.set_c("pp_bloom_weight", ps_pp_bloom_weight.x, ps_pp_bloom_weight.y,
                 ps_pp_bloom_weight.z, ps_pp_bloom_weight.w);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

//	R4's o.ssfx_core bloom arm, in place of pp_bloom.
static void r5_phase_ssfx_bloom(CRenderTarget& rt, BOOL svp)
{
    //	An SVP frame clears rt_ssfx_bloom1 to zero instead of running the build, so a reader on that frame sees an
    //	empty pyramid. This differs from R4, whose clear sits inside its own !IsSVPFrame() block and never runs: R4
    //	leaves the last main-camera pyramid in place.
    if (!svp)
    {
        //	Render-size pyramid, same bracket as the blur above.
        R5_GPU_SUBZONE("pp/ssfx bloom");
        R5RenderSizeScope at_render_size;
        rt.phase_ssfx_bloom();
    }
    else if (r5_rt_has_image(rt.rt_ssfx_bloom1))
    {
        r5_set_single_RT(rt.rt_ssfx_bloom1->pRT, nullptr);
        RenderScopeVK.ClearNextOpen("pp_chain ssfx_bloom SVP clear", 0.f);
        RCache.set_RT_apply();
    }
}

static void r5_phase_dof(const ref_rt& rt_dof, const ref_rt& dst, u32 chain, float w, float h)
{
    //	E[0] depth_of_field (blender_dof.cpp case 0): reads chain image `chain` (always post_scene() here: DoF is the
    //	first stage in R4's fixed order that flips the chain, so `chain` is 0), writes rt_dof. Constants in R4's
    //	packing: dof_params = (near, focus, far, sky), dof_kernel = (0.5/W*k, 0.5/H*k, k, 0).
    Fvector3 dof;
    g_pGamePersistent->GetCurrentDof(dof);
    const float kx = (0.5f / w) * ps_r2_dof_kernel_size;
    const float ky = (0.5f / h) * ps_r2_dof_kernel_size;

    r5_set_single_RT(rt_dof->pRT, nullptr);
    R5_GPU_SUBZONE("pp/dof");
    r5_open_overwrite(rt_dof, "pp_chain dof");
    RCache.set_VS(g_ppdof.vs);
    r5_set_pass(g_ppdof.state, g_ppdof.ps, "r5_depth_of_field", &g_ppdof.table,
                g_ppdof.tex[chain]);
    RCache.set_c("dof_params", dof.x, dof.y, dof.z, ps_r2_dof_sky);
    RCache.set_c("dof_kernel", kx, ky, ps_r2_dof_kernel_size, 0.f);
    //	The deployed body declares no dof_params/dof_kernel, so the two uploads above are no-ops against its
    //	reflection. It declares a near/focus threshold pair and a strength, and its enable gate is depth-based rather
    //	than weapon-state-based. Leaving those thresholds unset degenerates the depth smoothstep for every on-screen
    //	depth, so the blur weight becomes whatever the slot held and the whole frame blurs instead of the near field.
    //	Uploaded here by name, over any standard binder the table carries.
    extern Fvector4 ps_ssfx_wpn_dof_1;
    extern float ps_ssfx_wpn_dof_2;
    RCache.set_c("ssfx_wpn_dof_1", ps_ssfx_wpn_dof_1.x, ps_ssfx_wpn_dof_1.y, ps_ssfx_wpn_dof_1.z,
                 ps_ssfx_wpn_dof_1.w);
    //	Mounted E0 declares this as a scalar (RC_1x1): upload it with the scalar setter, as R4's typed binder does.
    RCache.set_c(g_ppdof.table.get("ssfx_wpn_dof_2"), ps_ssfx_wpn_dof_2);
    //	The mounted screenspace_dof.h reads screen_res for CA and aspect-correct blur taps. The same value the
    //	standard binder uploads.
    RCache.set_c("screen_res", float(Device.dwWidth), float(Device.dwHeight),
                 1.f / float(Device.dwWidth), 1.f / float(Device.dwHeight));
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));

    //	E[1] post_processing (blender_dof.cpp case 1): samplero_pepero=rt_dof, writes into the chain's destination,
    //	which the caller then flips to (R5's ping-pong standing in for R4's u_setrt/CopyResource pair). Downstream stages
    //	(gasmask/nightvision/smaa/combine_final) read pp_chain_src() and see DoF's output from there on.
    r5_set_single_RT(dst->pRT, nullptr);
    r5_open_overwrite(dst, "pp_chain dof copy");
    RCache.set_VS(g_ppdofcopy.vs);
    r5_set_pass(g_ppdofcopy.state, g_ppdofcopy.ps, "r5_post_processing",
                &g_ppdofcopy.table, g_ppdofcopy.tex);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

//	Blur/DoF per-frame enable state log: the stages' "ready"/"failed" logs fire once, at first shader compile, and say
//	nothing about whether a given frame draws, so a missing ssfx_wpn_dof_1/2 upload would go unnoticed (nothing else
//	correlates "blur turned on" with "player just drew a 3DSS weapon"). Edge-triggered against last frame's state and
//	DedicatedOnly: this is per-frame-adjacent render state, not main-log material.
static void r5_log_blur_dof_state(BOOL blur_active_now, BOOL dof_active_now)
{
    static BOOL s_blur_active_last = FALSE;
    static BOOL s_dof_active_last = FALSE;
    if (blur_active_now != s_blur_active_last || dof_active_now != s_dof_active_last)
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK pp_chain: blur %s -> %s | dof %s -> %s", s_blur_active_last ? "on" : "off",
                    blur_active_now ? "on" : "off", s_dof_active_last ? "on" : "off", dof_active_now ? "on" : "off");
        s_blur_active_last = blur_active_now;
        s_dof_active_last = dof_active_now;
    }
    //	Value telemetry for full-frame-blur diagnosis: the mounted DoF pair (depth_of_field.ps + screenspace_dof.h) has
    //	three blur arms driven by ssfx_wpn_dof_1/_2, script-set per weapon/UI state (ssfx_weapons_dof.script). Which arm
    //	fires, and with what values, cannot be inferred from screenshots, so the values are logged on change
    //	(edge-triggered: the script writes them via console at state transitions) while dof is active.
    if (dof_active_now)
    {
        extern Fvector4 ps_ssfx_wpn_dof_1;
        extern float ps_ssfx_wpn_dof_2;
        static Fvector4 s_dof1_last = {-1.f, -1.f, -1.f, -1.f};
        static float s_dof2_last = -1.f;
        if (!s_dof1_last.similar(ps_ssfx_wpn_dof_1) || _abs(s_dof2_last - ps_ssfx_wpn_dof_2) > EPS)
        {
            s_dof1_last = ps_ssfx_wpn_dof_1;
            s_dof2_last = ps_ssfx_wpn_dof_2;
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK pp_chain: wpn_dof_1 (%.3f %.3f %.3f %.3f) wpn_dof_2 %.3f",
                        ps_ssfx_wpn_dof_1.x, ps_ssfx_wpn_dof_1.y, ps_ssfx_wpn_dof_1.z, ps_ssfx_wpn_dof_1.w,
                        ps_ssfx_wpn_dof_2);
        }
    }
}

static void r5_phase_lut(const ref_rt& dst, u32 chain)
{
    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/lut");
    r5_open_overwrite(dst, "pp_chain lut");
    RCache.set_VS(g_lut.vs);
    r5_set_pass(g_lut.state, g_lut.ps, "r5_pp_lut", &g_lut.table, g_lut.tex[chain]);
    //	R4's screen quad in device pixels (the mounted vertex body maps it to clip space through the uploaded extent).
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

static void r5_phase_gasmask_dudv(const ref_rt& dst, u32 chain)
{
    //	Blender_gasmask_dudv.cpp's single element: reads the chain's current image and writes dst, which the caller
    //	then flips to (R5's ping-pong for R4's u_setrt/CopyResource pair).
    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/gasmask dudv");
    r5_open_overwrite(dst, "pp_chain gasmask dudv");
    RCache.set_VS(g_ppgasmask_dudv.vs);
    r5_set_pass(g_ppgasmask_dudv.state, g_ppgasmask_dudv.ps, "r5_gasmask_dudv",
                &g_ppgasmask_dudv.table, g_ppgasmask_dudv.tex[chain]);
    RCache.set_c("mask_control", ps_r2_mask_control.x, ps_r2_mask_control.y,
                 ps_r2_mask_control.z, ps_r2_mask_control.w);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

static void r5_phase_gasmask_drops(const ref_rt& dst, u32 chain)
{
    //	Blender_gasmask_drops.cpp's single element: reads the chain's current image and writes dst, the ping-pong
    //	shape of dudv above.
    const float t = Device.fTimeGlobal;

    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/gasmask drops");
    r5_open_overwrite(dst, "pp_chain gasmask drops");
    RCache.set_VS(g_ppgasmask_drops.vs);
    r5_set_pass(g_ppgasmask_drops.state, g_ppgasmask_drops.ps, "r5_gasmask_drops",
                &g_ppgasmask_drops.table, g_ppgasmask_drops.tex[chain]);
    RCache.set_c("drops_control", ps_r2_drops_control.x, ps_r2_drops_control.y,
                 ps_r2_drops_control.z, 0.f);
    RCache.set_c("mask_control", ps_r2_mask_control.x, ps_r2_mask_control.y,
                 ps_r2_mask_control.z, ps_r2_mask_control.w);
    //	R4's cl_times::setup (see ppgasmask_drops_init).
    RCache.set_c("timers", t, t * 10.f, t / 10.f, _sin(t));
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

static void r5_phase_nightvision(const ref_rt& dst, u32 chain, int generation)
{
    const u32 gen = u32(clampr(generation, 1, 3)) - 1;
    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/nightvision");
    r5_open_overwrite(dst, "pp_chain nightvision");
    RCache.set_VS(g_nightvision[gen].vs);
    r5_set_pass(g_nightvision[gen].state, g_nightvision[gen].ps, "r5_nightvision",
                &g_nightvision[gen].table, g_nightvision[gen].tex[chain]);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

static void r5_phase_heatvision(const ref_rt& dst, u32 chain)
{
    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/heatvision");
    r5_open_overwrite(dst, "pp_chain heatvision");
    RCache.set_VS(g_heatvision.vs);
    r5_set_pass(g_heatvision.state, g_heatvision.ps, "r5_heatvision", &g_heatvision.table,
                g_heatvision.tex[chain]);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

static void r5_phase_fakescope(const ref_rt& dst, u32 chain, float w, float h)
{
    r5_set_single_RT(dst->pRT, nullptr);
    R5_GPU_SUBZONE("pp/fakescope");
    r5_open_overwrite(dst, "pp_chain fakescope");
    RCache.set_VS(g_fakescope.vs);
    r5_set_pass(g_fakescope.state, g_fakescope.ps, "r5_fakescope", &g_fakescope.table,
                g_fakescope.tex[chain]);
    //	Every constant fakescope.ps declares is uploaded here by name, over any standard binder the table carries. Read
    //	per frame from the same cvar/engine state those binders read: these globals are game-owned, never cached across
    //	frames.
    extern float scope_scrollpower, scope_innerblur, scope_outerblur, scope_brightness;
    //	Binder_fakescope_params, Blender_Recorder_StandartBinding.cpp
    RCache.set_c("fakescope_params1", scope_scrollpower, scope_innerblur, scope_outerblur,
                 scope_brightness);
    extern float scope_ca, scope_fog_attack, scope_fog_mattack, scope_fog_travel;
    //	Binder_fakescope_ca, Blender_Recorder_StandartBinding.cpp
    RCache.set_c("fakescope_params2", scope_ca, scope_fog_attack, scope_fog_mattack,
                 scope_fog_travel);
    extern float scope_radius, scope_fog_radius, scope_fog_sharp;
    //	Binder_fakescope_params3, Blender_Recorder_StandartBinding.cpp: w is a literal 0.f in R4 too (scope_drift_amount,
    //	commented out there), not a gap of this port.
    RCache.set_c("fakescope_params3", scope_radius, scope_fog_radius, scope_fog_sharp, 0.f);
    //	Binder_hud_params, Blender_Recorder_StandartBinding.cpp: the same ShadersExternalData field R5 reads elsewhere.
    RCache.set_c("m_hud_params", g_pGamePersistent->m_pGShaderConstants->hud_params);
    //	eye_position_lerp/eye_direction_lerp: R4's per-frame exponential smoothing towards the live camera (cl_eye_PL/
    //	cl_eye_DL, Blender_Recorder_StandartBinding.cpp). Each binder instance owns one persistent Fvector and re-lerps
    //	it every setup() call, so the smoothing rate is per frame, not per second (R4's quirk, kept). Function-local
    //	statics stand in for the binders' persistent members.
    extern float scope_fog_interp;
    static Fvector s_fakescope_eye_pos_lerp, s_fakescope_eye_dir_lerp;
    s_fakescope_eye_pos_lerp.lerp(s_fakescope_eye_pos_lerp, Device.vCameraPosition,
                                  scope_fog_interp);
    s_fakescope_eye_dir_lerp.lerp(s_fakescope_eye_dir_lerp, Device.vCameraDirection,
                                  scope_fog_interp);
    RCache.set_c("eye_position_lerp", s_fakescope_eye_pos_lerp.x, s_fakescope_eye_pos_lerp.y,
                 s_fakescope_eye_pos_lerp.z, 1.f);
    RCache.set_c("eye_direction_lerp", s_fakescope_eye_dir_lerp.x, s_fakescope_eye_dir_lerp.y,
                 s_fakescope_eye_dir_lerp.z, 0.f);
    //	screen_res and m_VP are two more fakescope.ps constants (night_vision.h's aspect_ratio_correction() and the
    //	eye_velocity mul(m_VP, ...) pair). The standard binders (Blender_Recorder_StandartBinding.cpp) upload the same
    //	values: binder_screen_res (dwWidth, dwHeight, 1/dwWidth, 1/dwHeight);
    //	binder_vp xforms.m_vp = mul(m_p, m_v), the same value as Device.mFullTransform (xrEngine/device.cpp:
    //	mul(mProject, mView)), the
    //	set_c("m_VP", Device.mFullTransform) idiom phase_sunshafts's set_common lambda uses.
    RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
    RCache.set_c("m_VP", Device.mFullTransform);
    //	R4's screen quad in device pixels (the mounted vertex body maps it to clip space through the uploaded extent).
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255));
}

void CRenderTarget::latch_vision_stages()
{
    m_vision.night = ps_r2_nightvision;
    m_vision.heat = ps_r2_heatvision > 0;
    m_vision.fake_scope = scope_fake_enabled != 0;
}

bool CRenderTarget::vision_stages_read_position() const
{
    //	The fake scope is on by default, and the shader it ships with declares no s_position. Its table is empty until
    //	the stage is set up, so until then it counts as a reader.
    const bool fake_scope_reads = !m_fakescope_ready || g_fakescope.table.get("s_position");
    //	a stage whose setup failed never draws again
    return m_ppchain_ok && ((m_vision.night > 0 && !m_nightvision_failed) || (m_vision.heat && !m_heatvision_failed) ||
                            (m_vision.fake_scope && !m_fakescope_failed && fake_scope_reads));
}

//	Blur octave chain + pp-bloom source. R4's slot: after phase_bloom(), before phase_smaa() (see this function's
//	header declaration for the call-site line).
void CRenderTarget::phase_pp_chain()
{
    //	Reset first and unconditionally: every early return below has to leave phase_smaa/phase_combine_final reading
    //	post_scene() (see the m_pp_chain header comment).
    m_pp_chain = 0;
    if (!Valid() || !m_ppchain_ok || r__vkdebug_gbuffer)
        return;

    //	The second-viewport (SVP) gate is per stage, and R4's differs by path (r4_rendertarget_phase_combine.cpp): with
    //	o.ssfx_core it skips the blur and both blooms on an SVP frame, without it the blur and pp_bloom run on every
    //	frame. DoF, LUT and gas mask run on every frame on both. One difference: an SVP frame clears the SSFX bloom
    //	target here (r5_phase_ssfx_bloom).
    const BOOL svp = Device.m_SecondViewport.IsSVPFrame();
    const BOOL skip_svp = svp && RImplementation.o.ssfx_core;

    const float w = float(Device.dwWidth);
    const float h = float(Device.dwHeight);

    //	Blur. Independent latch (see ppblur_init): a blur compile failure costs blur alone, not pp_bloom below.
    //	skip_svp: see the SVP comment above.
    if (!skip_svp)
    {
        r5_stage_ensure(m_ppblur_ready, m_ppblur_failed, [&]
                        {
                            return ppblur_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: blur setup failed, blur disabled");
                        });
        //	m_ppblur_ready stays true: this is a draw bypass, never a latch change.
        if (m_ppblur_ready)
            r5_phase_blur(*this);
    }

    //	Pp-bloom runs only without the SSFX bloom option, as R4's o.ssfx_core path does; R4's other path runs it
    //	regardless. o.ssfx_bloom is probed once at boot (FALSE on stock 1.5.3, so this arm runs there). Independent
    //	latch, as blur's: a pp_bloom compile failure (or blur's) never gates the other.
    if (!RImplementation.o.ssfx_bloom)
    {
        r5_stage_ensure(m_ppbloom_ready, m_ppbloom_failed, [&]
                        {
                            return ppbloom_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: pp_bloom setup failed, pp_bloom disabled");
                        });
        if (m_ppbloom_ready && !skip_svp)
            r5_phase_pp_bloom(rt_pp_bloom);
    }
    else
        r5_phase_ssfx_bloom(*this, svp);

    //	R4's exact gate, ps_r2_ls_flags.test(R2FLAG_DOF). R2FLAG_DOF ships cleared, so r2_dof_enable 0 is the default and
    //	the block below never runs: no shader compiles, rt_dof is never bound, m_pp_chain never flips, and the frame is
    //	byte-identical to a build without this stage. rt_dof's creation latch and m_ppblur_ready (DoF's body samples
    //	s_blur_2 unconditionally; see ppdof_init's header) both gate the draw, not just init.
    if (ps_r2_ls_flags.test(R2FLAG_DOF) && r5_rt_has_image(rt_dof) && m_ppblur_ready)
    {
        r5_stage_ensure(m_ppdof_ready, m_ppdof_failed, [&]
                        {
                            return ppdof_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: dof setup failed, depth of field disabled");
                        });
        if (m_ppdof_ready)
        {
            r5_phase_dof(rt_dof, pp_chain_dst(), m_pp_chain, w, h);
            pp_chain_flip();
        }
    }

    r5_log_blur_dof_state(!skip_svp && m_ppblur_ready,
                          ps_r2_ls_flags.test(R2FLAG_DOF) && r5_rt_has_image(rt_dof) && m_ppblur_ready && m_ppdof_ready);

    //	The LUT stage: R4's phase_lut, unconditional (r4_rendertarget_phase_combine.cpp: `phase_lut();`, no gate), in R4's
    //	position after DoF and before gasmask. See lut_init's header for why this reads as identity on this corpus.
    //	Independent latch, as every other stage above: a LUT compile failure costs LUT alone.
    r5_stage_ensure(m_lut_ready, m_lut_failed, [&]
                    {
                        return lut_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: lut setup failed, LUT stage disabled");
                    });
    if (m_lut_ready)
    {
        r5_phase_lut(pp_chain_dst(), m_pp_chain);
        pp_chain_flip();
    }

    //	Mask displacement, R4's exact gate ps_r2_mask_control.x > 0. ps_r2_mask_control ships all-zero (the feature is off
    //	until gameplay writes it by equipping a gas mask), so this block never runs by default: no shader compiles,
    //	m_pp_chain never flips, byte-identical to a build without this stage, the disabled-path shape DoF has. Droplets
    //	are nested inside this same gate, as in R4 (r4_rendertarget_phase_combine.cpp: droplets without a mask is not
    //	reachable); their own gate, ps_r2_drops_control.x > 0, is checked after dudv draws.
    if (ps_r2_mask_control.x > 0.f)
    {
        r5_stage_ensure(m_ppgasmask_dudv_ready, m_ppgasmask_dudv_failed, [&]
                        {
                            return ppgasmask_dudv_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask dudv setup failed, mask displacement disabled");
                        });
        if (m_ppgasmask_dudv_ready)
        {
            r5_phase_gasmask_dudv(pp_chain_dst(), m_pp_chain);
            pp_chain_flip();
        }

        //	Droplets, R4's nested gate ps_r2_drops_control.x > 0, unreachable unless the mask gate above passed.
        //	ps_r2_drops_control ships {0, 1.15, 0}, so .x is 0 (off) by default even with a mask armed. Stateless (see
        //	ppgasmask_drops_init): there is no accumulator to clear.
        if (ps_r2_drops_control.x > 0.f)
        {
            r5_stage_ensure(m_ppgasmask_drops_ready, m_ppgasmask_drops_failed, [&]
                            {
                                return ppgasmask_drops_init();
                            },
                            [&]
                            {
                                RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask drops setup failed, droplets disabled");
                            });
            if (m_ppgasmask_drops_ready)
            {
                r5_phase_gasmask_drops(pp_chain_dst(), m_pp_chain);
                pp_chain_flip();
            }
        }
    }

    //	Night vision. R4's exact gate ps_r2_nightvision > 0, in R4's position after gasmask and before heat vision. See
    //	nightvision_init's header for the unit-latch reasoning and the element-selection-by-value citation.
    if (m_vision.night > 0)
    {
        r5_stage_ensure(m_nightvision_ready, m_nightvision_failed, [&]
                        {
                            return nightvision_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: nightvision setup failed, night vision disabled");
                        });
        if (m_nightvision_ready)
        {
            r5_phase_nightvision(pp_chain_dst(), m_pp_chain, m_vision.night);
            pp_chain_flip();
        }
    }

    //	Heat vision. R4's exact gate ps_r2_heatvision > 0, in R4's position after night vision and before fake scope. See
    //	heatvision_init's header for why a clean fail-to-compile here is the same inert result as R4's on this corpus.
    if (m_vision.heat)
    {
        r5_stage_ensure(m_heatvision_ready, m_heatvision_failed, [&]
                        {
                            return heatvision_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: heatvision setup failed (heatvision.ps not in this "
                                                                                                                               "install), heat vision disabled");
                        });
        if (m_heatvision_ready)
        {
            r5_phase_heatvision(pp_chain_dst(), m_pp_chain);
            pp_chain_flip();
        }
    }

    //	Fake scope. R4's exact gate scope_fake_enabled, in R4's position after heat vision and before SMAA. See
    //	fakescope_init's header for the same corpus-absence reasoning as heat vision.
    if (m_vision.fake_scope)
    {
        r5_stage_ensure(m_fakescope_ready, m_fakescope_failed, [&]
                        {
                            return fakescope_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: fakescope setup failed (fakescope.ps not in this "
                                                                                                                               "install), fake scope disabled");
                        });
        if (m_fakescope_ready)
        {
            r5_phase_fakescope(pp_chain_dst(), m_pp_chain, w, h);
            pp_chain_flip();
        }
    }

    //	Blur and pp_bloom write only their own targets and never call pp_chain_flip (see the blur comment above). DoF,
    //	LUT, gasmask dudv/drops, night vision, heat vision and fake scope are the stages that can move m_pp_chain, each
    //	only when its own gate is live (LUT's is "always": R4 gates it on nothing). This is every stage phase_pp_chain
    //	runs; SMAA and combine_final are separate functions with their own call sites.

    //	Chain trace: m_pp_chain's final value for this frame (the fact every downstream [m_pp_chain]-indexed list
    //	selection keys off) plus both physical ping-pong images, so a log diff shows whether this frame landed on
    //	post_scene() or rt_pp_scratch without counting flips. Expected: with DoF active m_pp_chain==0 (scene); without
    //	DoF, m_pp_chain==1 (pp_scratch).
    static u32 s_chaintrace_ppchain_last = 0;
    if (RenderDebug::Throttled(s_chaintrace_ppchain_last, 1000))
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK chain trace: pp_chain end m_pp_chain=%u scene=%p pp_scratch=%p",
                    m_pp_chain,
                    (void*)(post_scene() ? (VkImage)post_scene()->pTexture->surface_get_raw() : VK_NULL_HANDLE),
                    (void*)(rt_pp_scratch ? (VkImage)rt_pp_scratch->pTexture->surface_get_raw() : VK_NULL_HANDLE));
}

//////////////////////////////////////////////////////////////////////////
//	SMAA setup: the three mounted r3 pass pairs (each its own vertex body and pixel body reflected into one table),
//	their states and their lists. Fails as a unit (a half-built chain would blend against an unwritten weight map), and
//	the failure costs antialiasing alone: phase_smaa reports no draw and phase_combine_final keeps reading
//	post_scene(), which is the r2_smaa-off frame.
BOOL CRenderTarget::smaa_init()
{
    //	The preset the mounted bodies are compiled at, latched so phase_smaa can spot an r2_smaa change and rebuild. It
    //	is not applied here: SMAA_QUALITY is part of the engine define set r5_build_shader_defines emits from
    //	ps_smaa_quality and r5_pp_corpus_compile passes through, and pp_smaa_*.ps map it onto smaa.h's SMAA_PRESET_*
    //	themselves. 0 never reaches this function (phase_smaa gates on it), and any other value falls to LOW inside the
    //	shipped `#if !defined(SMAA_QUALITY)` chain.
    m_smaa_quality = ps_smaa_quality;

    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	The shared screen-space quad, built once, before the shaders: a mounted .vs that reflects a POSITIONT input is
    //	unbindable without it.
    if (!r5_screen_geom_ensure())
        return FALSE;

    //	One mounted .vs + one mounted .ps per pass, both reflected into that pass's single table (screen_res is read by
    //	both stages). The VS handles go in and come back out so a preset rebuild recycles its three pool slots.
    auto pass_init = [](LPCSTR name, LPCSTR debug_name, R_constant_table& table,
                        SVS*& out_vs, VkShaderModule& out_ps) -> BOOL
    {
        SVS* vs = r5_corpus_vs(name, debug_name, table, out_vs);
        if (!vs)
            return FALSE;
        out_vs = vs;
        out_ps = r5_pp_corpus_compile(name, table, debug_name);
        return VK_NULL_HANDLE != out_ps;
    };
    if (!pass_init("pp_smaa_ed", "r5_smaa_ed", g_smaa_ed.table, g_smaa_ed.vs, g_smaa_ed.ps) ||
        !pass_init("pp_smaa_bc", "r5_smaa_bc", g_smaa_bc.table, g_smaa_bc.vs, g_smaa_bc.ps) ||
        !pass_init("pp_smaa_nb", "r5_smaa_nb", g_smaa_nb.table, g_smaa_nb.vs, g_smaa_nb.ps))
        return FALSE;

    //	One state recipe per pass, and not r5_pp_fixed_function_state, which every other corpus stage in this file uses:
    //	that helper programs common_samplers.h's smp_* bank and hard-fails when none reflects. These three bodies sample
    //	exclusively through the LinearSampler/PointSampler smaa.h declares for itself, so no smp_* name survives their
    //	reflection. Everything else in the recipe is that helper's.
    //
    //	DXC keeps only the sampler a pass uses (edge detection samples through SMAASamplePoint alone, the other two
    //	through SMAASample/SMAASampleLevelZero alone), so each table carries exactly one of the names and both are
    //	programmed when present. The filters are those smaa.h's own (ignored) state blocks ask for, not R4's:
    //	r_dx10Sampler resolves by name against the reflection (Blender_Recorder_R3.cpp), and blender_smaa.cpp names
    //	smp_nofilter/smp_rtlinear, which these shaders do not declare, so on DX11 both slots keep whatever D3D last left
    //	there. Bilinear on areaTex/searchTex is load-bearing (SMAAArea and SMAASearchLength both index between texels).
    auto make_state = [](R_constant_table& table) -> vkState*
    {
        const R_constant* lin = table.get("LinearSampler");
        const R_constant* pnt = table.get("PointSampler");
        if (!lin && !pnt)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK SMAA: neither LinearSampler nor PointSampler in reflection");
            return nullptr;
        }
        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, FALSE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        //	R4 stencils these passes (write 1 on edges, test EQUAL in the weight pass) purely to skip non-edge pixels. R5 has
        //	no stencil attachment in the post chain and both passes write every pixel anyway (the weight shader returns zero
        //	where no edge was found), so dropping it changes the picture not at all.
        //	shortcut: full-screen weight pass instead of R4's stencil-masked
        //	one. Attach a stencil aspect to the SMAA scope if the pass ever
        //	shows up in a frame capture as a real cost.
        code.set_RS(D3DRS_STENCILENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        if (lin)
        {
            const u32 slot = u32(lin->samp.index);
            r5_set_sampler(code, slot, D3DTEXF_LINEAR);
        }
        if (pnt)
        {
            const u32 slot = u32(pnt->samp.index);
            r5_set_sampler(code, slot, D3DTEXF_POINT);
        }
        return vkState::Create(code);
    };
    g_smaa_ed.state = make_state(g_smaa_ed.table);
    g_smaa_bc.state = make_state(g_smaa_bc.table);
    g_smaa_nb.state = make_state(g_smaa_nb.table);
    if (!g_smaa_ed.state || !g_smaa_bc.state || !g_smaa_nb.state)
        return FALSE;

    //	The two lookup tables, by the names R4's blender uses (blender_smaa.cpp). They ship as install textures, not a
    //	baked AreaTex.h/SearchTex.h, so the ordinary registry resolves them.
    if (!g_smaa_area)
        g_smaa_area.create("shaders\\smaa\\area_tex_dx11");
    if (!g_smaa_search)
        g_smaa_search.create("shaders\\smaa\\search_tex");

    auto bind = [](R_constant_table& table, STextureList*& list, LPCSTR name, CTexture* tex) -> BOOL
    {
        R_constant* C = table.get(name);
        if (!C)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK SMAA: '%s' missing from reflection", name);
            return FALSE;
        }
        if (!list)
            list = xr_new<STextureList>();
        r5_bind_tex(*list, *C, ref_texture(tex));
        return TRUE;
    };
    //	Two immutable s_image sources, chain index 0/1 (see g_smaa_ed.tex for why not one list mutated in place).
    //	rt_pp_scratch may not exist (m_ppchain_ok false); slot 1 degrades to post_scene() too, as final_init's identical
    //	guard does. m_pp_chain can only become 1 when m_ppchain_ok is true (phase_pp_chain's gate), so this is defensive.
    CTexture* chain_src[2] = {
        post_scene()->pTexture._get(),
        r5_rt_has_image(rt_pp_scratch) ? rt_pp_scratch->pTexture._get() : post_scene()->pTexture._get(),
    };
    for (u32 c = 0; c < 2; ++c)
        if (!bind(g_smaa_ed.table, g_smaa_ed.tex[c], "s_image", chain_src[c]))
            return FALSE;
    if (!bind(g_smaa_bc.table, g_smaa_bc.tex, "s_edgetex", rt_smaa_edge->pTexture._get()) ||
        !bind(g_smaa_bc.table, g_smaa_bc.tex, "s_areatex", g_smaa_area._get()) ||
        !bind(g_smaa_bc.table, g_smaa_bc.tex, "s_searchtex", g_smaa_search._get()))
        return FALSE;
    for (u32 c = 0; c < 2; ++c)
        if (!bind(g_smaa_nb.table, g_smaa_nb.tex[c], "s_image", chain_src[c]) ||
            !bind(g_smaa_nb.table, g_smaa_nb.tex[c], "s_blendtex", rt_smaa_blend->pTexture._get()))
            return FALSE;

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK SMAA: ready, preset %u", m_smaa_quality);
    return TRUE;
}

//	R4's phase_smaa (rendertarget_phase_smaa.cpp), pass for pass, in R4's slot: after bloom has read the high image,
//	before combine_2 grades the LDR. R4 runs these three on rt_Generic_0 and copies the result back over it; R5 writes
//	rt_smaa_out and re-points phase_combine_final's s_image, the same thing minus a full-screen CopyResource.
//
//	Everything here is at the output resolution (post_scene()'s, equal to the render resolution unless an upscaler is
//	active), never the swapchain's: under borderless render-scale phase_combine_final is still the only pass that
//	stretches, so SMAA sees the image at the resolution the aliasing is in and the upscale semantics are untouched.
void CRenderTarget::phase_smaa()
{
    //	Cleared first and unconditionally: every early return below has to leave combine_final on post_scene().
    m_smaa_drew = FALSE;
    //	R4's gate: `if (ps_smaa_quality)`. Off means off: no pass runs, no target is bound, nothing is cleared.
    //	m_bloom_ok is re-tested rather than trusted from Create: a failed final_init demotes it mid-session and sends the
    //	composite back to the swapchain, and rt_smaa_out has no consumer on that path.
    if (!Valid() || !m_bloom_ok || 0 == ps_smaa_quality)
        return;
    //	The visualiser must reach the screen as buffer values; antialiasing an instrument misreports which texel a value
    //	came from (as phase_bloom's debug skip).
    if (r__vkdebug_gbuffer)
        return;
    //	First frame with r2_smaa on since the targets were last built (Create left them out). Allocated before anything
    //	below binds them and kept for the session, so toggling r2_smaa costs nothing.
    if (!m_smaa_targets_made)
        smaa_targets_create();
    if (!m_smaa_ok)
        return;

    //	A changed r2_smaa preset is a changed SMAA_QUALITY define, which changes thresholds and loop bounds inside
    //	smaa.h, so the mounted pixel shaders are recompiled. Clearing the failed latch with them lets a preset that
    //	failed to compile be escaped by picking another. The mounted VS are preset-invariant but re-resolved anyway:
    //	r5_smaa_shutdown clears their tables, whose reflection has to be restored; this is free after the first time
    //	(VK_ShaderCache) and slot-neutral (see r5_corpus_vs's `reuse`).
    if (m_smaa_ready && m_smaa_quality != ps_smaa_quality)
    {
        r5_smaa_shutdown();
        m_smaa_ready = FALSE;
        m_smaa_failed = FALSE;
    }
    if (!r5_stage_ensure(m_smaa_ready, m_smaa_failed, [&]
                         {
                             return smaa_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK SMAA: setup failed, antialiasing disabled");
                         }))
        return;

    const float w = float(Device.dwWidth);
    const float h = float(Device.dwHeight);
    //	Each pass drives its own mounted r3.vs, not the engine's fullscreen triangle: the three p_smaa interpolant layouts
    //	differ from one another and none is that VS's p_screen shape. The shared screen quad supplies the FVF::TL
    //	vertices they consume.
    auto begin_pass = [&](ref_rt& dest, BOOL clear, SVS* vs)
    {
        r5_set_single_RT(dest->pRT, nullptr);
        if (clear)
            RenderScopeVK.ClearNextOpen("smaa begin", 0.f);
        RCache.set_VS(vs);
    };

    //	1: colour edge detection. R4 clears this target before drawing; both clears are kept even though every pixel is
    //	written, because a CLEAR load op costs less than the LOAD it replaces. s_image reads whatever the chain currently
    //	holds: g_smaa_ed.tex[m_pp_chain], not a hardcoded post_scene() (m_pp_chain is 0 until a stage inside
    //	phase_pp_chain() calls pp_chain_flip()).
    begin_pass(rt_smaa_edge, TRUE, g_smaa_ed.vs);
    r5_set_pass(g_smaa_ed.state, g_smaa_ed.ps, "r5_smaa_ed",
                &g_smaa_ed.table, g_smaa_ed.tex[m_pp_chain]);
    RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
    r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(0, 0, 0, 255));

    //	2: blending weight calculation, against the area and search tables.
    begin_pass(rt_smaa_blend, TRUE, g_smaa_bc.vs);
    r5_set_pass(g_smaa_bc.state, g_smaa_bc.ps, "r5_smaa_bc",
                &g_smaa_bc.table, g_smaa_bc.tex);
    RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
    r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(0, 0, 0, 255));

    //	3: neighbourhood blending. Writes every pixel, so no clear. Same chain-indexed s_image as the edge pass: both read
    //	the pre-antialiasing image, not just the edge/weight intermediates.
    begin_pass(rt_smaa_out, FALSE, g_smaa_nb.vs);
    r5_set_pass(g_smaa_nb.state, g_smaa_nb.ps, "r5_smaa_nb",
                &g_smaa_nb.table, g_smaa_nb.tex[m_pp_chain]);
    RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
    r5_screen_quad_draw(w, h, Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(0, 0, 0, 255));

    m_smaa_drew = TRUE;
}

//	The steps of phase_combine_final that need no private state of CRenderTarget, in the order it runs them.

//	Binds the destination of the final combine.
static void r5_bind_combine_target(CRenderTarget& rt)
{
    //	PP hand-off, R4's path: this pass writes an offscreen LDR image and phase_pp carries it to the swapchain.
    //	pp_begin answers FALSE when it cannot guarantee that hand-off (no rt_pp, failed setup, the visualiser), and
    //	then this pass writes the swapchain itself. Both arms draw one opaque fullscreen quad (no blend, depth, stencil
    //	or discard) that never samples its own target, so the destination's old contents are dead. The swapchain latch
    //	is armed only for full coverage and always dropped right after, so it
    //	cannot outlive a set_RT_present that opened nothing.
    if (rt.pp_begin())
    {
        r5_set_single_RT(rt.rt_pp->pRT, nullptr);
        r5_open_overwrite(rt.rt_pp, "combine_2 pp");
    }
    else
    {
        const Fvector2 ov = RCache.get_ViewportSizeOverride();
        if (!RCache.m_scissor_enabled && !(ov.x > 0.f && ov.y > 0.f))
            FrameLoopVK.DiscardNextOpen();
        RCache.set_RT_present();
        (void)FrameLoopVK.TakeDiscardNextOpen();
    }
}

//	Streams R4's quad for the mounted combine and returns its base-vertex index.
static u32 r5_fill_final_quad()
{
    u32 quad_offset = 0;
    //	R4's dynamic quad, r4_rendertarget_phase_combine.cpp: four transformed-position vertices spanning pixel
    //	[EPS, w+EPS] x [EPS, h+EPS], uv0 running p0 to p1, and the six star taps at a constant per-axis texel delta off
    //	uv0. Nothing here pre-transforms or pre-offsets anything: the mounted stub_notransform_aa_AA.vs does its own
    //	`I.P.xy += 0.5` and screen_res.zw NDC map, as under R4. Streamed per frame because R4 streams it per frame and
    //	because p0/p1/ddw/ddh are functions of the current back-buffer extent; a cached buffer would need its own resize
    //	invalidation for no gain at four vertices.
    struct v_aa
    {
        Fvector4 p;
        Fvector2 uv0;
        Fvector2 uv1;
        Fvector2 uv2;
        Fvector2 uv3;
        Fvector2 uv4;
        Fvector4 uv5;
        Fvector4 uv6;
    };
    //	R4's own assertion: the struct above and the FVF final_init declared must agree, or every vertex past the first reads
    //	shifted.
    VERIFY(sizeof(v_aa) == g_final_geom->vb_stride);
    const float qw = float(Device.dwWidth), qh = float(Device.dwHeight);
    const float ddw = 1.f / qw, ddh = 1.f / qh;
    Fvector2 q0, q1;
    q0.set(.5f / qw, .5f / qh);
    q1.set((qw + .5f) / qw, (qh + .5f) / qh);
    v_aa* pv = (v_aa*)RCache.Vertex.Lock(4, g_final_geom->vb_stride, quad_offset);
    //	One writer for all four corners: R4 spells out the identical uv1..uv6 arithmetic four times, each line the same
    //	function of that corner's (u, v).
    auto corner = [&](float px, float py, float u, float v)
    {
        pv->p.set(px, py, EPS, 1.f);
        pv->uv0.set(u, v);
        pv->uv1.set(u - ddw, v - ddh);
        pv->uv2.set(u + ddw, v + ddh);
        pv->uv3.set(u + ddw, v - ddh);
        pv->uv4.set(u - ddw, v + ddh);
        pv->uv5.set(u - ddw, v, v, u + ddw);
        pv->uv6.set(u, v - ddh, v + ddh, u);
        ++pv;
    };
    corner(EPS, qh + EPS, q0.x, q1.y);
    corner(EPS, EPS, q0.x, q0.y);
    corner(qw + EPS, qh + EPS, q1.x, q1.y);
    corner(qw + EPS, EPS, q1.x, q0.y);
    RCache.Vertex.Unlock(4, g_final_geom->vb_stride);
    return quad_offset;
}

//	Binds the mounted element of this frame: its pipeline, texture list and the quad's geometry.
static void r5_bind_final_element(bool use_aa, BOOL bloomchain_ready, u32 chain, u32 aa)
{
    //	R4 picks between two already-compiled elements every frame. The distorted one is chosen only when distortion
    //	work exists this frame, not merely because the target does.
    const u32 final_element = RImplementation.m_distort_active ? FinalDistort : FinalPlain;
    R5FinalPass& aa_pass = g_final_aa[final_element];
    R5FinalPass& naa_pass = g_final_naa[final_element];
    if (use_aa)
    {
        RCache.set_States(aa_pass.state);
        RCache.set_VS(aa_pass.vs);
        RCache.set_PS((ID3DPixelShader*)aa_pass.ps, "r5_combine_final_aa");
        RCache.clear_GS_HS_DS();
        RCache.set_Constants(&aa_pass.table);
        RCache.set_Textures(bloomchain_ready ? aa_pass.tex[chain][aa]
                                             : aa_pass.tex_nb[chain][aa]);
    }
    else
    {
        RCache.set_States(naa_pass.state);
        //	The mounted VS declares a real vertex input, so this arm must bind geometry: an unset declaration is a
        //	pipeline-build gap, not an implicit fullscreen triangle.
        RCache.set_VS(naa_pass.vs);
        RCache.set_PS((ID3DPixelShader*)naa_pass.ps, "r5_combine_final");
        RCache.clear_GS_HS_DS();
        RCache.set_Constants(&naa_pass.table);
        RCache.set_Textures(bloomchain_ready ? naa_pass.tex[chain][aa]
                                             : naa_pass.tex_nb[chain][aa]);
    }
    RCache.set_Geometry(g_final_geom);
}

static void r5_set_final_closure_constants(bool use_aa)
{
    //	Constants the mounted closure reads, by their corpus names; these uploads override any standard binder
    //	set_Constants already ran for the same name. screen_res feeds both mounted stages off one name: the .vs reads it
    //	out of common.h's static_globals for its `I.P.xy * screen_res.zw` NDC map, and the .ps reads the same name.
    //	parse_vk merges them into one R_constant carrying a per-stage offset each, so a single set_c feeds both stages
    //	(this file's cross-stage idiom). Pixel-side consumers: s_image's Load(int3(center * screen_res.xy, 0)),
    //	apply_smart_clarity's pixel step, screenspace_common.h's ssfx_pixel_size and night_vision.h's
    //	aspect_ratio_correction().
    const float w = float(Device.dwWidth), h = float(Device.dwHeight);
    RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
    //	Gbuffer_stage.h's gbuffer_load_data view-space reconstruction: the formula of R4's
    //	binder_pos_decompress_params.
    const float vert_tan = -1.f * tanf(deg2rad(Device.fFOV / 2.f));
    const float horz_tan = -vert_tan / Device.fASPECT;
    RCache.set_c("pos_decompression_params", horz_tan, vert_tan,
                 (2.f * horz_tan) / w, (2.f * vert_tan) / h);
    //	"ssfx_jitter" needs no manual upload, unlike the globals above: r5_corpus_shader_load's
    //	r5_attach_standard_binders wires this name to the standard binder (Blender_Recorder_StandartBinding.cpp's
    //	ssfx_jitter class) on this table, and set_Constants already dispatched it before this call; a manual set_c would
    //	overwrite that real value with a stale one.
    //	timers: Common_functions.h's noise, reached through screenspace_debanding.h's per-pixel direction hash. Same
    //	packing cl_times uses and the same call gasmask_drops makes.
    const float t = Device.fTimeGlobal;
    RCache.set_c("timers", t, t * 10.f, t / 10.f, _sin(t));
    //	Img_corrections.h: R4's auto-binder values, sourced from the same cvars.
    RCache.set_c("pp_img_corrections", ps_r2_img_exposure, ps_r2_img_gamma,
                 ps_r2_img_saturation, 1.f);
    RCache.set_c("pp_img_cg", ps_r2_img_cg.x, ps_r2_img_cg.y, ps_r2_img_cg.z, 1.f);
    //	Screenspace_lut.h's strength/group selector, all-zero by default, which makes ssfx_lut_pp's closing lerp the
    //	identity, so a missing lut_atlas.dds costs nothing.
    RCache.set_c("ssfx_lut", ps_ssfx_lut);
    //	Night_vision.h's MCM-driven packing, read by compute_lens_mask (tube count, tube radius, flip-down scale), the one
    //	thing combine_2_naa.ps uses that header for: bloom is suppressed inside the NVG tubes. Both all-zero by default,
    //	which resolves to no tube shape and the plain blend_soft path.
    RCache.set_c("shader_param_7", ps_dev_param_7);
    RCache.set_c("shader_param_8", ps_dev_param_8);

    //	R4's edge-AA globals, uploaded against the selected element's table only: the non-AA closure declares none.
    if (use_aa)
    {
        RCache.set_c("e_barrier", ps_r2_aa_barier.x, ps_r2_aa_barier.y, ps_r2_aa_barier.z, 0.f);
        RCache.set_c("e_weights", ps_r2_aa_weight.x, ps_r2_aa_weight.y, ps_r2_aa_weight.z, 0.f);
        RCache.set_c("e_kernel", ps_r2_aa_kernel, ps_r2_aa_kernel, ps_r2_aa_kernel, 0.f);
    }
}

static void r5_set_final_mblur_constants()
{
    //	Mblur's runtime half; see below for the full gate. Off in a second-viewport frame: m_prev_full is the main
    //	camera's, so the change of zoom would count as motion.
    const bool mblur_on = ps_r2_anomaly_flags.test(R2_AN_FLAG_MBLUR) && RImplementation.m_history_valid &&
                          !RImplementation.m_svp_frame;
    //	Mblur.h's three globals, shared by the AA and mounted arms (the copy arm reflects none of them, and set_c by name
    //	is a no-op for a name the bound table does not carry). The compile-time half of the gate is R4's:
    //	r5_build_shader_defines emits USE_MBLUR from R2_AN_FLAG_MBLUR, so with the flag off at init mblur.h compiles its
    //	`#ifndef USE_MBLUR` identity stub and these names do not reflect at all; toggling the flag mid-session needs the
    //	same restart R4's compile-time variant needs. The run-time half is m_history_valid, which R4 has no equivalent of
    //	(its m_saved_viewproj is a function static: empty on the first frame of the process, and after a level load the
    //	last frame of the previous level); R5 has CaptureFrameHistory's contract, and because the mounted body has no runtime branch to skip
    //	mblur, the off state is m_previous == m_current (an exactly zero texture-coordinate delta) plus a zero m_blur.
    //	m_previous is not left holding an unvalidated m_prev_full with only m_blur zeroed: a NaN in that matrix would
    //	survive the multiply, and NaN * 0 is NaN.
    Fmatrix mblur_prev = Device.mProject;
    if (mblur_on)
    {
        //	R4's Matrix_previous.mul(m_saved_viewproj, Device.mInvView): m_saved_viewproj there is a static local holding
        //	last frame's Device.mFullTransform, which CaptureFrameHistory latches into m_prev_full (r5.h/this file) one
        //	frame lagged. Device.mInvView is this frame's live, shared xrEngine state; R4 reads it live too.
        mblur_prev.mul(RImplementation.m_prev_full, Device.mInvView);
    }
    RCache.set_c("m_current", Device.mProject);
    RCache.set_c("m_previous", mblur_prev);
    //	R4_rendertarget_phase_combine.cpp: scale halves ps_r2_mblur to convert an NDC-space (span 2) delta into a UV-space
    //	(span 1) one, then divides by MBLUR_SAMPLES so the shader's per-step loop walks evenly spaced UV offsets from 0 to
    //	the full velocity. Y is negated for the NDC-up/UV-down flip.
    const float mblur_scale = mblur_on ? ps_r2_mblur / 2.f : 0.f;
    RCache.set_c("m_blur", mblur_scale / 12.f, -mblur_scale / 12.f, 0.f, 0.f);
}

static void r5_set_final_mask_and_tonemap_constants()
{
    //	R4's "lvutner" upload, straight after m_blur as in R4: the combine_2 closures read mask_control
    //	(mask-displacement/glass-reflection arms), and with no upload here the name keeps whatever an earlier pass left in
    //	the constant ring. set_c by name is a no-op for a closure that does not declare it.
    RCache.set_c("mask_control", ps_r2_mask_control.x, ps_r2_mask_control.y, ps_r2_mask_control.z,
                 ps_r2_mask_control.w);

    //	Tonemap (tnmp_*) globals, R4_rendertarget_phase_combine.cpp. ps_r2_tnmp_onoff defaults to 0, and set_c by name is a
    //	no-op for a name the bound table does not carry, so default visuals are unchanged.
    RCache.set_c("tnmp_a", ps_r2_tnmp_a);
    RCache.set_c("tnmp_b", ps_r2_tnmp_b);
    RCache.set_c("tnmp_c", ps_r2_tnmp_c);
    RCache.set_c("tnmp_d", ps_r2_tnmp_d);
    RCache.set_c("tnmp_e", ps_r2_tnmp_e);
    RCache.set_c("tnmp_f", ps_r2_tnmp_f);
    RCache.set_c("tnmp_w", ps_r2_tnmp_w);
    RCache.set_c("tnmp_exposure", ps_r2_tnmp_exposure);
    RCache.set_c("tnmp_gamma", ps_r2_tnmp_gamma);
    RCache.set_c("tnmp_onoff", ps_r2_tnmp_onoff);
}

//	The bloom-source capture gate, emitted from phase_combine_final at the frame's own source pick, because every
//	earlier site can only prove the SSFX shader file exists (the o.ssfx_* FS.exist probes in r5_setup_shader_options)
//	or that its targets allocated (ssfxbloom_init); neither says which pyramid the composite samples. `owner` is what
//	this draw reads. The
//	mounted body's source pick is compile-time, so ssfx_selected reads the reflection rather than the producer's
//	readiness latch. The edge-AA bodies carry no such pick and always read core bloom. `produced` is the pyramid's own
//	write stamp, not the session latch. Named "bloom source", not "bloom": "VK bloom:" belongs to the core chain's
//	own setup lines (composite_bloom_init's reflection failures and "chain ready", phase_bloom's "setup failed"), a
//	different record family, and one grep must not return both shapes. On-change only, rate-limited to 1 Hz: a steady
//	frame says nothing, a flapping one cannot outrun the throttle, and no change is lost (the cached word advances only
//	on an emit).
static void r5_log_bloom_source(const ref_rt& ssfx_bloom1, BOOL dbg, bool use_aa, bool core_bound,
                                BOOL ssfx_ready, BOOL ssfx_failed, u32 ssfx_frame)
{
    //	Reason codes rather than string compares: the change detector below needs an exact identity, and a code is that.
    //	The table is the operator-facing wording, nothing else reads it.
    enum
    {
        reason_clean = 0,
        reason_visualiser,
        reason_svp_cleared,
        reason_producer_idle,
        reason_shader_absent,
        reason_aa_arm,
        reason_setup_failed,
        reason_pre_first_run,
        reason_chain_unavailable,
        reason_define_off,
    };
    static LPCSTR const reason_text[] = {
        "",
        "gbuffer visualiser - bloom bypassed",
        "svp frame cleared the pyramid",
        "producer idle this frame",
        "SSFX bloom option off - core producer owns bloom",
        "edge-AA reads core bloom",
        "ssfx producer setup failed",
        "ssfx producer pre-first-run",
        "bloom chain unavailable - composite blends nothing",
        "mounted shader does not reflect SSFX bloom - core producer owns bloom",
    };

    //	Two independent facts, deliberately not conflated. Reflection decides whether the SSFX pyramid is this draw's
    //	source at all: a ready pyramid the compiled body cannot see is not the source. The list predicate decides whether
    //	core bloom rides the bound list, because s_bloom is carried only by the with-bloom variant.
    const bool ssfx_bound = ssfx_bloom1 &&
                            ((use_aa ? g_final_aa : g_final_naa)[RImplementation.m_distort_active ? FinalDistort : FinalPlain]
                                 .table.get("s_ssfx_bloom") != nullptr);
    //	Reflection, not m_ssfxbloom_ready (see this function's header).
    const bool ssfx_selected = !dbg && !use_aa && ssfx_bound;
    const bool produced = ssfx_frame == Device.dwFrame;

    LPCSTR owner = "none";
    u32 reason = reason_clean;
    if (dbg)
        reason = reason_visualiser;
    else if (ssfx_selected)
    {
        owner = "ssfx";
        if (!produced)
            reason = RImplementation.m_svp_frame ? reason_svp_cleared : reason_producer_idle;
    }
    else if (!core_bound)
        reason = reason_chain_unavailable;
    else
    {
        owner = "core";
        reason = !RImplementation.o.ssfx_bloom ? reason_shader_absent
                 : use_aa                      ? reason_aa_arm
                 : !ssfx_bound                 ? reason_define_off
                 : ssfx_failed                 ? reason_setup_failed
                                               : reason_pre_first_run;
    }

    const u32 state = (reason << 5) | (use_aa ? 1u : 0u) | (ssfx_ready ? 2u : 0u) |
                      (ssfx_bound ? 4u : 0u) | (produced ? 8u : 0u) | (core_bound ? 16u : 0u);
    static u32 s_bloom_state = 0xFFFFFFFFu;
    static u32 s_bloom_last = 0;
    if (state != s_bloom_state && RenderDebug::Throttled(s_bloom_last, 1000))
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK bloom source: owner=%s%s%s", owner,
                    reason_text[reason][0] ? " - " : "", reason_text[reason]);
        s_bloom_state = state;
    }
}

//	R4's combine_2: scene + bloom into rt_pp for phase_pp, or straight onto the swapchain when the post-process is
//	unavailable, with Anomaly's optional Uncharted2 curve and img_corrections. A failed init demotes the whole bloom
//	path back to the direct-swapchain composite rather than latching quietly.
void CRenderTarget::phase_combine_final()
{
    if (!Valid() || !m_bloom_ok)
        return;
    if (!r5_stage_ensure(m_final_ready, m_final_failed, [&]
                         {
                             return final_init();
                         },
                         [&]
                         {
                             //	Demote: next frame the composite recompiles single-target and owns the swapchain again. The scene is lost to
                             //	black for this one frame (the cost composite_init's own failure carries), but the swapchain scope is reopened so
                             //	everything after this call (flares, HUD 3D-UI, the game UI, the console) still lands on screen instead of
                             //	recording into whatever offscreen scope bloom or SMAA left open.
                             m_bloom_ok = FALSE;
                             m_composite_ready = FALSE;
                             RCache.set_RT_present();
                             //	Targets built for an upscaler hold a render-size and an output-size set, and the direct-swapchain composite
                             //	cannot serve that mix. The mode is refused and the whole set rebuilt at the next presenting BeginFrame, as
                             //	pp_begin does when HDR10 setup fails. Nothing left in this frame reads the render size.
                             if (upscaling())
                             {
                                 r5_upscaler_refuse("the final combine could not be set up");
                                 FrameLoopVK.ArmRecreate(FALSE);
                             }
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK combine_2: setup failed, composite returns to the swapchain");
                         }))
        return;

    //	R4 re-tests the AA flag every frame and picks between two already-compiled elements; mirrored here as a lazily
    //	stood-up, independently latched pair. A compile failure degrades to the non-AA pipeline, logged once, rather than
    //	failing the whole combine as final_init()'s failure does: the AA flag is a user-toggleable cvar, not a boot-time
    //	capability, so a setup failure must not cost the swapchain.
    const bool r2_aa_requested = ps_r2_ls_flags.test(R2FLAG_AA);
    if (r2_aa_requested)
    {
        r5_stage_ensure(m_final_aa_ready, m_final_aa_failed, [&]
                        {
                            return final_aa_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK combine_2 aa: setup failed, r2_aa falls back to the non-AA combine");
                        });
    }
    const bool use_aa = r2_aa_requested && m_final_aa_ready;

    const BOOL dbg = r__vkdebug_gbuffer ? TRUE : FALSE;
    r5_bind_combine_target(*this);
    //	The chainless list doubles as the visualiser's: either way s_bloom must not be read (not ready = undefined
    //	memory, visualiser = residue). m_smaa_drew picks the s_image source: rt_smaa_out on frames phase_smaa ran;
    //	otherwise m_pp_chain picks between post_scene() and rt_pp_scratch.
    const u32 aa = m_smaa_drew ? 1 : 0;
    //	Chain trace: the [chain][aa] indices this frame's final combine selects, plus the raw handle of the s_image it
    //	lands on; cross-reference against the pp_chain-end and taa-resolve trace lines (same 1 Hz window) to confirm the
    //	sampled image is post_scene() and not a selection bug.
    static u32 s_chaintrace_final_last = 0;
    if (RenderDebug::Throttled(s_chaintrace_final_last, 1000))
    {
        ref_rt& img_for_log = (aa && rt_smaa_out) ? rt_smaa_out : pp_chain_src();
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK chain trace: final combine chain=%u aa=%u s_image=%p",
                    m_pp_chain, aa,
                    (void*)(img_for_log ? (VkImage)img_for_log->pTexture->surface_get_raw() : VK_NULL_HANDLE));
    }
    //	Base-vertex index of the mounted quad inside the shared dynamic stream, handed back by RCache.Vertex.Lock and
    //	consumed by the Render at the tail of this function. Stays zero on the visualiser arm, which draws the vertex-id
    //	fullscreen triangle and never touches the stream.
    u32 quad_offset = 0;
    //	The visualiser takes precedence: it is a pure copy with no AA, grading or bloom, and the only arm that draws the
    //	fullscreen triangle. Both mounted arms below share R4's dynamic quad and the same closure uploads; they differ
    //	only in which element they bind.
    if (dbg)
    {
        //	Buffer values to the screen, nothing applied.
        RCache.set_States(g_final_copy.state);
        RCache.set_VS(g_comp_vs);
        RCache.set_PS((ID3DPixelShader*)g_final_copy.ps, "r5_combine_final_copy");
        RCache.clear_GS_HS_DS();
        RCache.set_Constants(&g_final_copy.table);
        RCache.set_Textures(g_final_copy.tex[m_pp_chain][aa]);
    }
    else
    {
        quad_offset = r5_fill_final_quad();
        r5_bind_final_element(use_aa, m_bloomchain_ready, m_pp_chain, aa);
        r5_set_final_closure_constants(use_aa);
    }
    r5_set_final_mblur_constants();
    r5_set_final_mask_and_tonemap_constants();

    if (RenderDebug::Enabled())
        r5_log_bloom_source(rt_ssfx_bloom1, dbg, use_aa, m_bloomchain_ready, m_ssfxbloom_ready, m_ssfxbloom_failed,
                            m_ssfxbloom_frame);

    //	Gamma/brightness/contrast grading is not applied here: r5_output_grade_apply() grades the swapchain after the UI,
    //	once per frame. Two draw conventions, one per geometry: both mounted arms issue R4's indexed call (base vertex
    //	quad_offset, min-index 0, four vertices, start-index 0, two triangles out of RCache.QuadIB). The visualiser keeps
    //	the vertex-id fullscreen triangle: no vertex buffer, no index buffer, one primitive.
    if (dbg)
        RCache.Render(D3DPT_TRIANGLELIST, 0, 1);
    else
        RCache.Render(D3DPT_TRIANGLELIST, quad_offset, 0, 4, 0, 2);
}

//////////////////////////////////////////////////////////////////////////
//	The actor/camera post-process. R4's r4_rendertarget_phase_PP.cpp: the two mounted elements, the mounted
//	r3\stub_notransform_postpr.vs both use, and R4's TL_2c3uv quad through the shared dynamic vertex stream.

//	R4's postprocess vertex stream, matching what the mounted postprocess vertex stub declares: a transformed position,
//	two packed colours and three texture coordinate pairs. Declared locally because the shared vertex structures carry
//	no specular-bearing transformed-literal variant. Stride is 48 bytes and must stay so: a mismatch shows up as shifted
//	geometry rather than as an error.
struct R5_TL_2c3uv
{
    Fvector4 p;
    u32 color0;
    u32 color1;
    Fvector2 uv[3];
    IC void set(float x, float y, u32 c0, u32 c1, float u0, float v0, float u1, float v1,
                float u2, float v2)
    {
        p.set(x, y, EPS_S, 1.f);
        color0 = c0;
        color1 = c1;
        uv[0].set(u0, v0);
        uv[1].set(u1, v1);
        uv[2].set(u2, v2);
    }
};

//	The actor post-process, as two elements rather than one shader with a branch: the colour-mapped body is not a
//	superset of the plain one (it maps colour before the grain tail and feeds its gradient lookup from the pre-grain
//	image), so the two cannot share a pipeline.
//
//	Both pair with the mounted post-process vertex stub, one instance each because a vertex reflection must resolve
//	inside its own element's table. That stub declares a real vertex stream, so both elements draw R4's geometry; one
//	reference suffices since declaration and stride match.
//
//	The colour-mapped element is optional: an install without that body keeps the plain arm and never colour-maps. A
//	null module is the "no colour map" state and the draw gates on it. Everything else here fails as a unit.
static R5Pass<> g_pp_plain;
static ref_geom g_pp_geom;
//	Two alternating colour-map lists, never one mutated in place: a texture list is rebound only when its pointer
//	changes, so an effector repointing the gradients while the colour map stays armed would keep the previous frame's
//	gradients if only content changed. The plain list is exempt: its content never changes after init.
static R5Pass<STextureList* [2]> g_ppcm;
static u32 g_ppcm_cur = 0;
static u32 g_ppcm_grad0_slot = 0, g_ppcm_grad1_slot = 0;
static ref_texture g_pp_noise;
//	Grain frame state: the noise tile re-shifts at its own configured rate, not once per frame.
static float g_pp_noise_time = 0.f;
static u32 g_pp_noise_shift_w = 0;
static u32 g_pp_noise_shift_h = 0;

BOOL CRenderTarget::pp_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	Postprocess.ps (R4's E[0], the plain element) paired with the mounted r3\stub_notransform_postpr.vs, the .vs
    //	postprocess.s names. Hard requirement.
    g_pp_plain.vs = r5_corpus_vs("stub_notransform_postpr", "r5_pp_vs", g_pp_plain.table, g_pp_plain.vs);
    if (!g_pp_plain.vs)
        return FALSE;
    g_pp_plain.ps = r5_pp_corpus_compile("postprocess", g_pp_plain.table, "r5_pp");
    if (VK_NULL_HANDLE == g_pp_plain.ps)
        return FALSE;
    //	Smp_rtlinear: clamped bilinear on the LDR image. Bilinear is what makes set_blur a blur at all: the blur term in
    //	R4's r0/r1 pair lands the read between texels, so the filter averages the 2x2 (postprocess.s asks for clamp +
    //	f_linear on s_base0/s_base1). It also absorbs the render-scale upscale combine_2 would otherwise have done into the
    //	swapchain. smp_linear wraps and keeps its mips: the noise tc spans screen_w/tile_w tiles, so clamping it would smear
    //	one row of fx\fx_noise2 across the frame, and that texture (unlike this file's ~30 render-target fetches) carries a
    //	mip chain; R4's common_samplers.h declares it MIN/MAG/MIP all LINEAR. r5_pp_prog_samplers programs those two
    //	recipes by name.
    if (!r5_pp_fixed_function_state(g_pp_plain.table, "smp_rtlinear", g_pp_plain.state))
        return FALSE;

    //	Postprocess.s's texture, through the ordinary registry.
    if (!g_pp_noise)
        g_pp_noise.create("fx\\fx_noise2");
    if (!g_pp_noise)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp: fx\\fx_noise2 missing");
        return FALSE;
    }

    //	Both elements read the same three inputs, at their own reflected slots. s_base0 and s_base1 both resolve to rt_pp:
    //	SSS24's postprocess.s points both at $user$scene_final (SSS23: $user$albedo); neither name is looked up here, this
    //	list binds rt_pp explicitly, so the mounted body's two reads are two reads of one target (the duality offset between
    //	them is in the tc, not the source). s_base1 is bind-if-present, as every other optional slot in this file: DXC
    //	reflection keeps only names a body samples.
    auto bind_base = [this](R_constant_table& table, STextureList* list) -> BOOL
    {
        R_constant* c_b0 = table.get("s_base0");
        R_constant* c_nse = table.get("s_noise");
        if (!c_b0 || !c_nse)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp: 's_base0'/'s_noise' missing from reflection");
            return FALSE;
        }
        r5_bind_tex(*list, *c_b0, rt_pp->pTexture);
        r5_bind_rt(*list, table, "s_base1", rt_pp);
        r5_bind_tex(*list, *c_nse, g_pp_noise);
        return TRUE;
    };

    g_pp_plain.tex = xr_new<STextureList>();
    if (!bind_base(g_pp_plain.table, g_pp_plain.tex))
        return FALSE;

    //	R4's g_postprocess: the exact FVF code, the shared dynamic vertex stream and the shared quad index buffer.
    //	D3DFVF_SPECULAR carries v_postpr's second D3DCOLOR (Gray), and r5_decl_from_fvf handles it, so there is no
    //	hand-written element array. Shared by both elements: same stub, same declaration, same stride.
    g_pp_geom.create(D3DFVF_XYZRHW | D3DFVF_DIFFUSE | D3DFVF_SPECULAR | D3DFVF_TEX3,
                     RCache.Vertex.Buffer(), RCache.QuadIB);
    if (!g_pp_geom)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp: geometry creation failed");
        return FALSE;
    }

    //	Postprocess_cm.ps (R4's E[4]): its own table/state and its own instance of the same mounted stub, because a different
    //	body reflects different slots and the vertex stage's reflection has to land in that element's own table; optional,
    //	per the globals' header.
    g_ppcm.vs = r5_corpus_vs("stub_notransform_postpr", "r5_pp_cm_vs", g_ppcm.table, g_ppcm.vs);
    bool cm_ok = nullptr != g_ppcm.vs;
    if (cm_ok)
    {
        g_ppcm.ps = r5_pp_corpus_compile("postprocess_cm", g_ppcm.table, "r5_pp_cm");
        cm_ok = VK_NULL_HANDLE != g_ppcm.ps;
    }
    cm_ok = cm_ok && !!r5_pp_fixed_function_state(g_ppcm.table, "smp_rtlinear", g_ppcm.state);
    if (cm_ok)
    {
        R_constant* c_g0 = g_ppcm.table.get("s_grad0");
        R_constant* c_g1 = g_ppcm.table.get("s_grad1");
        cm_ok = c_g0 && c_g1;
        if (cm_ok)
        {
            //	Two lists, never one mutated in place (see the globals' comment). Seeded from whatever cm_tex0/cm_tex1 currently
            //	resolve to (possibly null, which reads as the 1x1 transparent-black stand-in); phase_pp refreshes both entries
            //	every frame the CM arm is live.
            g_ppcm_grad0_slot = u32(c_g0->samp.index);
            g_ppcm_grad1_slot = u32(c_g1->samp.index);
            for (STextureList*& list : g_ppcm.tex)
            {
                list = xr_new<STextureList>();
                cm_ok = bind_base(g_ppcm.table, list) && cm_ok;
                r5_bind_tex(*list, *c_g0, r5_pp.get_cm_tex0());
                r5_bind_tex(*list, *c_g1, r5_pp.get_cm_tex1());
            }
        }
    }
    if (!cm_ok)
    {
        //	Retired rather than half-live: phase_pp gates the CM arm on g_ppcm.ps, so a null module is the "no colour map"
        //	state.
        r5_destroy_module(g_ppcm.ps);
        for (STextureList*& list : g_ppcm.tex)
            xr_delete(list);
        g_ppcm.table.clear();
        r5_release_state(g_ppcm.state);
        g_ppcm.vs = nullptr;
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK pp: colour-map element unavailable - postprocess runs without it");
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK pp: ready");
    return TRUE;
}

BOOL CRenderTarget::pp_begin()
{
    m_pp_active = FALSE;
    //	R4 sends every frame through phase_pp (PP_Complex is forced TRUE), identity parameters included: the pass rescales
    //	by 256/255, carries whatever always-on term a mounted postprocess.ps adds and is the only place HDR10 is PQ-encoded.
    //	Suppressed under the visualiser, as every grading pass is: an instrument frame must reach the screen as buffer
    //	values.
    if (!r5_rt_has_image(rt_pp) || r__vkdebug_gbuffer)
        return FALSE;
    if (!r5_stage_ensure(m_pp_ready, m_pp_failed, [&]
                         {
                             return pp_init();
                         },
                         [&]
                         {
                             if (RImplementation.o.dx11_hdr10)
                             {
                                 //	postprocess.ps is the only place HDR10 is PQ-encoded, so without it the PQ swapchain would receive unencoded scene
                                 //	values. HDR10 is decided at swapchain creation and by every target format, so the only clean exit is a full
                                 //	rebuild with the request off: a full rebuild re-reads the request, and reset_end re-derives o.dx11_hdr10 from the
                                 //	swapchain that comes back. The rebuild runs at the next presenting BeginFrame.
                                 //	The saved r4_hdr10_on setting is left alone (a transient failure must not rewrite user.ltx); the suppression
                                 //	lasts until the device is recreated.
                                 HWVK.hdr10_suppressed = TRUE;
                                 FrameLoopVK.ArmRecreate(FALSE);
                                 RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                             "VK pp: setup failed under HDR10 - HDR10 is suppressed for this session and the swapchain is rebuilt as SDR");
                             }
                             else
                                 RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp: setup failed, actor post-process disabled");
                         }))
        return FALSE;
    m_pp_active = TRUE;
    return TRUE;
}

//	Whether a colour map has an image to sample. Makes the image of a map still held in RAM, as a bind does. The pass
//	that would bind a map may not run without it, so a missing one is asked for here.
static bool r5_cm_has_image(const ref_texture& map)
{
    if (!map)
        return false;
    if (map->surface_get_for_bind())
        return true;
    r5_texture_admit_reload_if_due(map._get());
    return false;
}

void CRenderTarget::phase_pp()
{
    if (!m_pp_active)
        return;
    m_pp_active = FALSE;

    //	R4's u_calc_tc_duality_ss, down to the r0/r1 and l0/l1 endpoint pairs the vertex fill below writes to the quad's
    //	four corners as R4 does. R4's `if (dwHeight != Device.dwHeight) param_blur = 1.f` is here too: off-native render
    //	scale forces the full one-texel blur, which turns this pass into the upscale filter at the same time. The test
    //	compares the source image (rt_pp, output sized) with the size this pass draws at (Device.dwWidth, the output size
    //	from the resolve on), so an upscaler's render size never trips it.
    const float rt_w = float(m_out_width);
    const float rt_h = float(m_out_height);
    const float blur = (m_out_height != Device.dwHeight) ? 1.f : r5_pp.blur;
    const float dual_u = r5_pp.duality_h * 0.5f;
    const float dual_v = r5_pp.duality_v * 0.5f;
    const Fvector2 shift = {0.5f / rt_w * blur, 0.5f / rt_h * blur};
    const Fvector2 p0 = {0.5f / rt_w + shift.x, 0.5f / rt_h + shift.y};
    const Fvector2 p1 = {(rt_w + 0.5f) / rt_w + shift.x, (rt_h + 0.5f) / rt_h + shift.y};
    const Fvector2 r0 = p0;
    const Fvector2 r1 = {p1.x - dual_u, p1.y - dual_v};
    const Fvector2 l0 = {p0.x + dual_u, p0.y + dual_v};
    const Fvector2 l1 = p1;

    //	R4's u_calc_tc_noise, state and all. The tile is re-shifted at param_noise_fps rather than per frame, which gives
    //	the grain its low frame rate instead of a shimmer.
    u32 tw = 1, th = 1;
    if (g_pp_noise)
    {
        const u32 nw = g_pp_noise->get_Width();
        const u32 nh = g_pp_noise->get_Height();
        if (nw && nh)
        {
            tw = u32(iCeil(float(nw) * r5_pp.noise_scale + EPS_S));
            th = u32(iCeil(float(nh) * r5_pp.noise_scale + EPS_S));
        }
    }
    if (!tw)
        tw = 1;
    if (!th)
        th = 1;
    g_pp_noise_time -= Device.fTimeDelta;
    if (g_pp_noise_time < 0.f)
    {
        g_pp_noise_shift_w = u32(::Random.randI(s32(tw)));
        g_pp_noise_shift_h = u32(::Random.randI(s32(th)));
        const float fps_time = 1.f / r5_pp.noise_fps;
        while (g_pp_noise_time < 0.f)
            g_pp_noise_time += fps_time;
    }
    const float n_u = (float(g_pp_noise_shift_w) + 0.5f) / float(tw);
    const float n_v = (float(g_pp_noise_shift_h) + 0.5f) / float(th);
    //	Integer division, as R4: cnt is whole tiles across the screen.
    const float n_span_u = float(Device.dwWidth / tw) + 1.f;
    const float n_span_v = float(Device.dwHeight / th) + 1.f;

    //	R4's draw order: the presented target and the fixed-function state first, then the vertex stream, then the
    //	declaration-bearing binds.

    //	Pick R4's E[4] element only when armed (its u_need_CM threshold) and refresh its two
    //	grad entries from whatever cm_tex0/cm_tex1 currently resolve to: ping-ponging the pointer is what makes
    //	CBackend::set_Textures see a real change (see g_ppcm.tex). A null g_ppcm.ps means the element never compiled, so
    //	the plain arm runs and the colour map is absent, as it does while neither map has an image.
    const bool cm_wanted = r5_pp.cm_influence > 0.001f && VK_NULL_HANDLE != g_ppcm.ps;
    const bool cm0 = cm_wanted && r5_cm_has_image(r5_pp.get_cm_tex0());
    const bool cm1 = cm_wanted && r5_cm_has_image(r5_pp.get_cm_tex1());
    const bool cm_armed = cm0 || cm1;
    STextureList* pp_tex = g_pp_plain.tex;
    if (cm_armed)
    {
        STextureList* list = g_ppcm.tex[g_ppcm_cur];
        g_ppcm_cur ^= 1;
        for (auto& kv : *list)
        {
            if (kv.first == g_ppcm_grad0_slot)
                kv.second = r5_pp.get_cm_tex0();
            else if (kv.first == g_ppcm_grad1_slot)
                kv.second = r5_pp.get_cm_tex1();
        }
        pp_tex = list;
    }
    RCache.set_RT_present();
    RCache.set_States(cm_armed ? g_ppcm.state : g_pp_plain.state);
    //	R4's TL_2c3uv fill. The quad is in pixel space of the presented target and the mounted stub maps it through
    //	screen_res (the +0.5 bias and the y flip are the stub's own). gblend/nblend are R4's 8-bit alpha packing, and
    //	subst_alpha puts them in the two D3DCOLORs the stub swizzles .bgra on the way in.
    const int gblend = clampr(iFloor((1.f - r5_pp.gray) * 255.f), 0, 255);
    const int nblend = clampr(iFloor((1.f - r5_pp.noise) * 255.f), 0, 255);
    const u32 p_color = subst_alpha(r5_pp.color_base, u32(nblend));
    const u32 p_gray = subst_alpha(r5_pp.color_gray, u32(gblend));
    const float _w = float(Device.dwWidth);
    const float _h = float(Device.dwHeight);
    const float du = ps_r1_pps_u, dv = ps_r1_pps_v;
    //	R4's n0/n1 (u_calc_tc_noise): n1 = n0 + (whole tiles across + 1).
    const float n1_u = n_u + n_span_u;
    const float n1_v = n_v + n_span_v;

    u32 Offset = 0;
    R5_TL_2c3uv* pv = (R5_TL_2c3uv*)RCache.Vertex.Lock(4, g_pp_geom.stride(), Offset);
    pv->set(du + 0.f, dv + _h, p_color, p_gray, r0.x, r1.y, l0.x, l1.y, n_u, n1_v);
    pv++;
    pv->set(du + 0.f, dv + 0.f, p_color, p_gray, r0.x, r0.y, l0.x, l0.y, n_u, n_v);
    pv++;
    pv->set(du + _w, dv + _h, p_color, p_gray, r1.x, r1.y, l1.x, l1.y, n1_u, n1_v);
    pv++;
    pv->set(du + _w, dv + 0.f, p_color, p_gray, r1.x, r0.y, l1.x, l0.y, n1_u, n_v);
    pv++;
    RCache.Vertex.Unlock(4, g_pp_geom.stride());

    //	Set_Geometry before set_VS, for the reason r5_corpus_vs's header gives: a mounted VS has a non-empty input
    //	signature and the pipeline pairs it against the bound declaration.
    RCache.set_Geometry(g_pp_geom);
    RCache.set_VS(cm_armed ? g_ppcm.vs : g_pp_plain.vs);
    RCache.set_PS((ID3DPixelShader*)(cm_armed ? g_ppcm.ps : g_pp_plain.ps), cm_armed ? "r5_pp_cm" : "r5_pp");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(cm_armed ? &g_ppcm.table : &g_pp_plain.table);
    RCache.set_Textures(pp_tex);
    //	The mounted stub reads screen_res.zw to reach clip space. R4 feeds it from Device.dwWidth/dwHeight (cl_screen_res,
    //	Blender_Recorder_StandartBinding.cpp), also the extent this pass's target has: phase_pp draws into the presented RT.
    RCache.set_c("screen_res", _w, _h, 1.f / _w, 1.f / _h);
    //	R4 uploads both unconditionally; c_colormap does not exist in the plain element's table, where set_c is a no-op.
    RCache.set_c("c_brightness", r5_pp.color_add.x, r5_pp.color_add.y, r5_pp.color_add.z, 0.f);
    //	A map without an image samples black, so the other one takes the whole weight.
    const float cm_interpolate = (cm0 && cm1) ? r5_pp.cm_interpolate : (cm1 ? 1.f : 0.f);
    RCache.set_c("c_colormap", r5_pp.cm_influence, cm_interpolate, 0.f, 0.f);
    RCache.Render(D3DPT_TRIANGLELIST, Offset, 0, 4, 0, 2);
}

//	Chunk of r5_composite_shutdown: the quads and textures the post chain holds beside its passes.
void r5_pp_release_final()
{
    g_final_geom = 0;
    g_final_lut_atlas = 0;
    g_final_lens_dirt = 0;
    g_final_noise_1 = 0;
    g_smaa_area = 0;
    g_smaa_search = 0;
    g_pp_geom.destroy();
    g_pp_noise = 0;
    r5_pp.release_cm_textures();
}

//////////////////////////////////////////////////////////////////////////
//	Pipeline prewarm for the post-process passes whose first draw lands mid-gameplay: the actor post-process, the final
//	combine (plain and distorted, edge-AA or not, into the swapchain or the post-process hand-off buffer) and the effect
//	stages of the pp chain. Every block runs the lazy init its live call site runs, behind the same gate where the gate
//	is a startup fact; the stages a gameplay event arms (gas mask, night vision, heat vision, fake scope) are gated on
//	their shader and content files instead, so an install without them compiles nothing and logs nothing. A failed init
//	here is never latched where the live path has recovery of its own (pp_begin's HDR10 fallback, phase_combine_final's
//	demotion): the live call site retries and handles it.

static bool r5_pp_prewarm_shader_exists(LPCSTR r3_name)
{
    string_path fn;
    return FS.exist(fn, "$game_shaders$", r3_name, ".ps") ? true : false;
}

static bool r5_pp_prewarm_texture_exists(LPCSTR path)
{
    string_path fn;
    return FS.exist(fn, "$game_textures$", path, ".dds") ? true : false;
}

void r5_pp_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx)
{
    if (!rt.Valid())
        return;
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return;
    //	A failure leaves screen_decl null, which every screen-quad stage below checks; the post-process and final combine
    //	use their own geometry.
    r5_screen_geom_ensure();
    ref_geom& screen_geom = r5_shared_screen_geom();
    const SDeclaration* screen_decl = screen_geom ? screen_geom->dcl._get() : nullptr;

    const VkFormat swap_format = HWVK.swapchain_format;
    const VkFormat pp_format = r5_prewarm_format(rt.rt_pp);

    //	Actor post-process: phase_pp draws into the presented target through the mounted post-process stub and R4's
    //	TL_2c3uv quad. pp_begin inits it on the first frame.
    if (r5_rt_has_image(rt.rt_pp))
        r5_stage_ensure_unlatched(rt.m_pp_ready, rt.m_pp_failed, [&]
                                  {
                                      return rt.pp_init();
                                  });
    if (rt.m_pp_ready)
    {
        const SDeclaration* pp_decl = g_pp_geom ? g_pp_geom->dcl._get() : nullptr;
        r5_prewarm_emit_pass(emit, ctx, g_pp_plain.vs, g_pp_plain.ps, g_pp_plain.state, pp_decl, &g_pp_plain.table, "r5_pp", swap_format);
        //	Null module = the colour-map element never compiled (pp_init retired it).
        if (VK_NULL_HANDLE != g_ppcm.ps)
            r5_prewarm_emit_pass(emit, ctx, g_ppcm.vs, g_ppcm.ps, g_ppcm.state, pp_decl, &g_ppcm.table, "r5_pp_cm",
                                 swap_format);
    }

    //	Final combine. phase_combine_final picks edge-AA or not from the r2_aa flag, plain or distorted from
    //	m_distort_active, and the destination from pp_begin: rt_pp, or the swapchain when the post-process is
    //	unavailable. Under HDR10 a failed post-process rebuilds as SDR, so the swapchain arm is unreachable there.
    if (rt.m_bloom_ok && rt.rt_Distort && rt.rt_Position)
    {
        r5_stage_ensure_unlatched(rt.m_final_ready, rt.m_final_failed, [&]
                                  {
                                      return rt.final_init();
                                  });
        if (rt.m_final_ready)
        {
            if (ps_r2_ls_flags.test(R2FLAG_AA))
            {
                r5_stage_ensure(rt.m_final_aa_ready, rt.m_final_aa_failed, [&]
                                {
                                    return rt.final_aa_init();
                                },
                                [&]
                                {
                                    RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated, "VK combine_2 aa: setup failed, r2_aa falls back to the non-AA combine");
                                });
            }
            const bool use_aa = ps_r2_ls_flags.test(R2FLAG_AA) && rt.m_final_aa_ready;
            const SDeclaration* final_decl = g_final_geom ? g_final_geom->dcl._get() : nullptr;
            const bool hdr10_owns_frame = RImplementation.o.dx11_hdr10 && VK_FORMAT_UNDEFINED != pp_format;
            R5FinalPass* const family = use_aa ? g_final_aa : g_final_naa;
            LPCSTR const final_name = use_aa ? "r5_combine_final_aa" : "r5_combine_final";
            for (u32 element = FinalPlain; element < FinalElementCount; ++element)
            {
                R5FinalPass& pass = family[element];
                if (!hdr10_owns_frame)
                    r5_prewarm_emit_pass(emit, ctx, pass.vs, pass.ps, pass.state, final_decl, &pass.table,
                                         final_name, swap_format);
                r5_prewarm_emit_pass(emit, ctx, pass.vs, pass.ps, pass.state, final_decl, &pass.table, final_name,
                                     pp_format);
            }
            //	G-buffer visualiser arm: vertex-id triangle, no declaration; pp_begin refuses the frame under it, so it draws only to
            //	the swapchain.
            r5_prewarm_emit_pass(emit, ctx, g_comp_vs, g_final_copy.ps, g_final_copy.state, nullptr,
                                 &g_final_copy.table, "r5_combine_final_copy", swap_format);
        }
    }

    //	pp-chain effect stages. Each one's init needs the whole chain target set and the ping-pong partner; a stage draws
    //	into whichever of post_scene() and rt_pp_scratch is the chain's destination, so both formats are emitted
    //	(identical in practice, deduplicated here).
    if (!rt.m_ppchain_ok || !rt.rt_pp_scratch || !rt.post_scene() || !rt.rt_Position)
        return;
    const VkFormat chain_format[2] = {r5_prewarm_format(rt.post_scene()), r5_prewarm_format(rt.rt_pp_scratch)};
    auto emit_chain = [&](SVS* vs, VkShaderModule ps, const vkState* state, const R_constant_table* table,
                          LPCSTR name)
    {
        for (u32 i = 0; i < 2; ++i)
        {
            if (1 == i && chain_format[1] == chain_format[0])
                break;
            r5_prewarm_emit_pass(emit, ctx, vs, ps, state, screen_decl, table, name, chain_format[i]);
        }
    };

    //	Blur octaves (every frame but a second-viewport one): the horizontal pass of each octave writes its h target
    //	and the vertical pass the octave's own target, all one colour attachment. The pp-bloom source follows when SSFX
    //	bloom does not own the effect.
    if (screen_decl)
    {
        r5_stage_ensure(rt.m_ppblur_ready, rt.m_ppblur_failed, [&]
                        {
                            return rt.ppblur_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: blur setup failed, blur disabled");
                        });
        if (rt.m_ppblur_ready)
            for (const ref_rt* dst : {&rt.rt_blur_h_2, &rt.rt_blur_2, &rt.rt_blur_h_4, &rt.rt_blur_4, &rt.rt_blur_h_8,
                                      &rt.rt_blur_8})
                r5_prewarm_emit_pass(emit, ctx, g_ppblur.vs, g_ppblur.ps, g_ppblur.state, screen_decl, &g_ppblur.table,
                                     "r5_pp_blur", r5_prewarm_format(*dst));
        if (!RImplementation.o.ssfx_bloom && rt.rt_pp_bloom)
        {
            r5_stage_ensure(rt.m_ppbloom_ready, rt.m_ppbloom_failed, [&]
                            {
                                return rt.ppbloom_init();
                            },
                            [&]
                            {
                                RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: pp_bloom setup failed, pp_bloom disabled");
                            });
            if (rt.m_ppbloom_ready)
                r5_prewarm_emit_pass(emit, ctx, g_ppbloom.vs, g_ppbloom.ps, g_ppbloom.state, screen_decl,
                                     &g_ppbloom.table, "r5_pp_bloom", r5_prewarm_format(rt.rt_pp_bloom));
        }
    }

    //	Depth of field: R2FLAG_DOF is a settings toggle, so a flag that is on runs the stage from the first frame and a flag
    //	that is off compiles nothing. E[0] writes rt_dof, E[1] writes the chain destination.
    if (screen_decl && ps_r2_ls_flags.test(R2FLAG_DOF) && r5_rt_has_image(rt.rt_dof) &&
        r5_pp_prewarm_shader_exists("r3\\depth_of_field") && r5_pp_prewarm_shader_exists("r3\\post_processing"))
    {
        r5_stage_ensure(rt.m_ppdof_ready, rt.m_ppdof_failed, [&]
                        {
                            return rt.ppdof_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: dof setup failed, depth of field disabled");
                        });
        if (rt.m_ppdof_ready)
        {
            r5_prewarm_emit_pass(emit, ctx, g_ppdof.vs, g_ppdof.ps, g_ppdof.state, screen_decl, &g_ppdof.table,
                                 "r5_depth_of_field", r5_prewarm_format(rt.rt_dof));
            emit_chain(g_ppdofcopy.vs, g_ppdofcopy.ps, g_ppdofcopy.state, &g_ppdofcopy.table, "r5_post_processing");
        }
    }

    //	Gas mask displacement and droplets: armed by equipping a mask, content-gated on the mask textures the stages sample
    //	(the init warns for each one that is missing).
    if (screen_decl && r5_pp_prewarm_shader_exists("r3\\gasmask_dudv") &&
        r5_pp_prewarm_texture_exists("shaders\\gasmasks\\mask_nm_1") &&
        r5_pp_prewarm_texture_exists("shaders\\gasmasks\\mask_droplets"))
    {
        r5_stage_ensure(rt.m_ppgasmask_dudv_ready, rt.m_ppgasmask_dudv_failed, [&]
                        {
                            return rt.ppgasmask_dudv_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask dudv setup failed, mask displacement disabled");
                        });
        if (rt.m_ppgasmask_dudv_ready)
            emit_chain(g_ppgasmask_dudv.vs, g_ppgasmask_dudv.ps, g_ppgasmask_dudv.state, &g_ppgasmask_dudv.table,
                       "r5_gasmask_dudv");
    }
    if (screen_decl && r5_pp_prewarm_shader_exists("r3\\gasmask_drops") &&
        r5_pp_prewarm_texture_exists("shaders\\gasmasks\\mask_noise"))
    {
        r5_stage_ensure(rt.m_ppgasmask_drops_ready, rt.m_ppgasmask_drops_failed, [&]
                        {
                            return rt.ppgasmask_drops_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: gasmask drops setup failed, droplets disabled");
                        });
        if (rt.m_ppgasmask_drops_ready)
            emit_chain(g_ppgasmask_drops.vs, g_ppgasmask_drops.ps, g_ppgasmask_drops.state, &g_ppgasmask_drops.table,
                       "r5_gasmask_drops");
    }

    //	Night vision: all three generations or none, as nightvision_init itself requires.
    if (screen_decl && r5_pp_prewarm_shader_exists("r3\\nightvision_gen_1") &&
        r5_pp_prewarm_shader_exists("r3\\nightvision_gen_2") && r5_pp_prewarm_shader_exists("r3\\nightvision_gen_3"))
    {
        r5_stage_ensure(rt.m_nightvision_ready, rt.m_nightvision_failed, [&]
                        {
                            return rt.nightvision_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: nightvision setup failed, night vision disabled");
                        });
        if (rt.m_nightvision_ready)
            for (u32 gen = 0; gen < 3; ++gen)
                emit_chain(g_nightvision[gen].vs, g_nightvision[gen].ps, g_nightvision[gen].state,
                           &g_nightvision[gen].table, "r5_nightvision");
    }

    if (screen_decl && r5_pp_prewarm_shader_exists("r3\\heatvision"))
    {
        r5_stage_ensure(rt.m_heatvision_ready, rt.m_heatvision_failed, [&]
                        {
                            return rt.heatvision_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: heatvision setup failed (heatvision.ps not in this "
                                                                                                                               "install), heat vision disabled");
                        });
        if (rt.m_heatvision_ready)
            emit_chain(g_heatvision.vs, g_heatvision.ps, g_heatvision.state, &g_heatvision.table, "r5_heatvision");
    }

    if (screen_decl && r5_pp_prewarm_shader_exists("r3\\fakescope"))
    {
        r5_stage_ensure(rt.m_fakescope_ready, rt.m_fakescope_failed, [&]
                        {
                            return rt.fakescope_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK pp_chain: fakescope setup failed (fakescope.ps not in this "
                                                                                                                               "install), fake scope disabled");
                        });
        if (rt.m_fakescope_ready)
            emit_chain(g_fakescope.vs, g_fakescope.ps, g_fakescope.state, &g_fakescope.table, "r5_fakescope");
    }
}
