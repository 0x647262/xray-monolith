//	r5_rendertarget_sun.cpp - the directional sun: its mounted accumulation elements and cascades, the min/max
//	shadow reduction, the sun jitter table and the cloud-shadow projection.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkFrameLoop.h" // R5_GPU_SUBZONE
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../xrRenderDX10/dx10BufferUtils.h"
#include "r5_rendertarget_accum_internal.h"

//	The moving cloud/dust mask: a plain registry asset, created once and never repointed.
static ref_texture g_sunmask;

//	The sun shadow pass's own jitter table, separate from the AO and screen-space families (same
//	generation shape, own registry name) so one pass regenerating its noise cannot disturb another's.
static ref_texture g_sun_jitter;

//	The set is per call and small: one spanning a whole texture cannot satisfy the separation bound
//	at this density, so its rejection loop would never terminate. The attempt cap keeps a
//	pathological RNG from spinning; an unseparated sample costs noise quality, never the frame.
bool r5_generate_jitter(u32* dest, u32 elem_count)
{
    const int cmax = 8;
    svector<Ivector2, cmax> samples;
    bool separated = true;
    u32 guarded = 0;
    while (samples.size() < elem_count * 2)
    {
        Ivector2 test;
        test.x = ::Random.randI(0, 256);
        test.y = ::Random.randI(0, 256);
        BOOL valid = TRUE;
        for (u32 t = 0; t < samples.size(); t++)
        {
            const int dist = _abs(test.x - samples[t].x) + _abs(test.y - samples[t].y);
            if (dist < 32)
            {
                valid = FALSE;
                break;
            }
        }
        if (valid || ++guarded >= 1024)
        {
            separated &= !!valid;
            samples.push_back(test);
            guarded = 0;
        }
    }
    for (u32 it = 0; it < elem_count; ++it, ++dest)
        *dest = color_rgba(samples[2 * it].x, samples[2 * it].y,
                           samples[2 * it + 1].y, samples[2 * it + 1].x);
    return separated;
}

BOOL r5_sun_jitter_ensure()
{
    if (g_sun_jitter)
        return TRUE;
    //	R4_rendertarget.cpp verbatim, including the color_rgba(sA.x, sA.y, sB.y, sB.x) byte
    //	order: shadow.h's J0.xy / J0.wz swizzle recovers the two 2D offset vectors only if the
    //	R8G8B8A8 view of this packing matches R4's bit-for-bit.
    const u32 size = 64;
    xr_vector<u32> data;
    data.resize(size * size);
    for (u32 base = 0; base < size * size; base += 4)
    {
        const u32 count = (size * size - base < 4) ? (size * size - base) : 4;
        r5_generate_jitter(&data[base], count);
    }
    const void* mips[1] = {&data[0]};
    VkImage img = TexturesVK.Create2D("$user$sun_jitter_0", size, size,
                                      VK_FORMAT_R8G8B8A8_SNORM, 1, mips);
    if (VK_NULL_HANDLE == img)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK sun: jitter texture creation failed");
        return FALSE;
    }
    g_sun_jitter.create("$user$sun_jitter_0");
    g_sun_jitter->surface_set((ID3DBaseTexture*)img);
    TexturesVK.Release(img);
    return TRUE;
}

//	R4's moving cloud projection for the sun term, from the frame's wind direction and velocity.
//	R4 keeps one wind-drift accumulator per accumulation site (accum_direct /
//	accum_direct_cascade) and advances it by 0.005*w_speed*dt per call; the cascade site is called
//	once per cascade, so clouds drift at the full authored rate. This is R5's only such builder:
//	`advance=true` (once per cascade call) advances the accumulator and rebuilds the projection;
//	`advance=false` returns what the cascade loop built this frame, unadvanced, so the scene
//	combine samples the same clouds in the same frame.
const Fmatrix& r5_sun_clouds_xform(bool advance)
{
    static Fmatrix s_xform = Fidentity;
    static float s_shift = 0.f;
    if (!advance)
        return s_xform;
    if (!g_pGamePersistent || !g_pGamePersistent->Environment().CurrentEnv)
        return s_xform;

    const CEnvDescriptorMixer& E = *g_pGamePersistent->Environment().CurrentEnv;
    Fmatrix inv_view;
    inv_view.invert(Device.mView);
    Fmatrix m_xform;
    //	R4 builds this from the adapted sun direction, not the environment vector: the cloud
    //	shadow must travel along the sun the lighting and cascades use.
    Fvector direction = RImplementation.GetSunDirection();
    const float w_dir = E.wind_direction;
    float w_speed = E.wind_velocity * 0.001f;
    clamp(w_speed, 0.1f, 1.0f);
    Fvector normal;
    normal.setHP(-w_dir, 0.f);
    s_shift -= 0.005f * w_speed * Device.fTimeDelta;
    Fvector position;
    position.set(0.f, 0.f, 0.f);
    m_xform.build_camera_dir(position, direction, normal);
    Fvector localnormal;
    m_xform.transform_dir(localnormal, normal);
    localnormal.normalize();
    s_xform.mul(m_xform, inv_view);
    m_xform.scale(0.002f, 0.002f, 1.f);
    s_xform.mulA_44(m_xform);
    m_xform.translate(localnormal.mul(s_shift));
    s_xform.mulA_44(m_xform);
    return s_xform;
}

//	The min/max shadow reduction pass: its own pipeline, reflection, resource list and lifecycle.
//	List [R5_MINMAX_FAR] is the same reduction's input bound to the far cascade, for the volumetric
//	sun, which marches that map (see phase_volumetric_sun).
R5Pass<STextureList* [2]> g_r5_minmax;
//	The mounted two-coordinate vertex stub this element pairs with declares a real vertex
//	stream (36-byte stride), so the pass needs R4's quad geometry beside it.
static ref_geom g_minmax_geom;

//	The min/max quad stream wraps the shared dynamic buffers, which device teardown frees.
void r5_minmax_release_geom()
{
    g_minmax_geom.destroy();
}

//	Whether the min/max reduction is used THIS frame: gated on the mode, on shafts being enabled
//	with a non-trivial intensity, and for the autodetect mode on screen area against a vendor threshold.
static bool r5_use_minmax_sm_this_frame(u32 mode)
{
    //	R4 drives both consumers (the near-cascade minmax sun accumulation and
    //	phase_volumetric_sun's g_vol_sun_minmax variant) off one per-frame
    //	use_minmax_sm_this_frame() decision, so this stays a single shared gate. `mode` resolves
    //	the same MMSM_ON/AUTO/AUTODETECT option R4's decision reads.

    const bool need_shafts = g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv &&
                             (0 != ps_sunshafts_mode) && (g_pGamePersistent->Environment().CurrentEnv->m_fSunShaftsIntensity > 0.0001f);
    switch (mode)
    {
    case CRender::MMSM_ON:
        return true;
    case CRender::MMSM_AUTO:
        return need_shafts;
    case CRender::MMSM_AUTODETECT: {
        const u32 vendor = HWVK.physical_device_props.vendorID;
        const u32 threshold = (0x1002 == vendor) ? (1600u * 1200u) : (1280u * 1024u);
        const u32 area = Device.dwWidth * Device.dwHeight;
        return (area >= threshold) && need_shafts;
    }
    default:
        return false;
    }
}

//////////////////////////////////////////////////////////////////////////
//	Pairs the mounted min/max reduction body with the mounted two-coordinate vertex stub and builds
//	one input list each for the near and the far cascade's raw depth, lazily on first use.
//
//	The body reduces that depth to one value per quarter-resolution texel: a fitted-plane depth
//	when every gathered quad agrees on one plane, else a negative sentinel the cheap-reject
//	consumer reads directly. It addresses the map through the shadow-map size define, so that
//	define must be emitted for this compile like any other.
BOOL CRenderTarget::minmax_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	The mounted stub, not a synthetic triangle: its passthrough and colour swizzle are the corpus's own.
    g_r5_minmax.vs = r5_corpus_vs("stub_notransform_2uv", "r5_smap_minmax_vs", g_r5_minmax.table,
                                  g_r5_minmax.vs);
    if (!g_r5_minmax.vs)
        return FALSE;
    g_r5_minmax.ps = r5_pp_corpus_compile("create_minmax_sm", g_r5_minmax.table, "r5_smap_minmax");
    if (VK_NULL_HANDLE == g_r5_minmax.ps)
        return FALSE;

    //	Point sampling is required: the mounted body's gather arithmetic assumes raw, unfiltered depth.
    if (!r5_pp_fixed_function_state(g_r5_minmax.table, "smp_nofilter", g_r5_minmax.state))
        return FALSE;
    if (!g_r5_minmax.state)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK minmax SM: pipeline state creation failed");
        return FALSE;
    }

    //	The stream the mounted stub's input declares, plus the shared quad index
    //	buffer its indexed draw walks.
    g_minmax_geom.create(FVF::F_TL2uv, RCache.Vertex.Buffer(), RCache.QuadIB);
    if (!g_minmax_geom)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK minmax SM: geometry creation failed");
        return FALSE;
    }

    const R_constant* C = r5_require_constant(g_r5_minmax.table, "s_smap", "VK minmax SM: 's_smap' missing from reflection");
    if (!C)
        return FALSE;
    g_r5_minmax.tex[R5_MINMAX_NEAR] = xr_new<STextureList>();
    r5_bind_tex(*g_r5_minmax.tex[R5_MINMAX_NEAR], *C, rt_smap[0]->pTexture);
    g_r5_minmax.tex[R5_MINMAX_FAR] = xr_new<STextureList>();
    r5_bind_tex(*g_r5_minmax.tex[R5_MINMAX_FAR], *C, rt_smap[R5_SMAP_CASCADES - 1]->pTexture);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK minmax SM: ready (%ux%u)",
                rt_smap_minmax->dwWidth, rt_smap_minmax->dwHeight);
    return TRUE;
}

//	Reduces the shadow map bound in `src` into `minmax`. Opens its own RT scope and does not
//	restore the previous attachments; the caller's next pass sets its own.
void r5_minmax_reduce(ref_rt& minmax, STextureList* src)
{
    //	R4's vertex fill for this pass: the first vertex's literal zero (the others carry the
    //	depth epsilon) and opaque white, which the body never reads but the stub swizzles.
    u32 Offset = 0;
    const float d_Z = EPS_S, d_W = 1.f;
    const u32 C = color_rgba(255, 255, 255, 255);
    Fvector2 t0, t1;
    t1.set(0.f, 0.f);
    FVF::TL2uv* pv = (FVF::TL2uv*)RCache.Vertex.Lock(4, g_minmax_geom.stride(), Offset);
    t0.set(0.f, 1.f);
    pv->set(-1.f, -1.f, 0.f, d_W, C, t0, t1);
    pv++;
    t0.set(0.f, 0.f);
    pv->set(-1.f, 1.f, d_Z, d_W, C, t0, t1);
    pv++;
    t0.set(1.f, 1.f);
    pv->set(1.f, -1.f, d_Z, d_W, C, t0, t1);
    pv++;
    t0.set(1.f, 0.f);
    pv->set(1.f, 1.f, d_Z, d_W, C, t0, t1);
    pv++;
    RCache.Vertex.Unlock(4, g_minmax_geom.stride());

    r5_set_single_RT(minmax->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("smap minmax build", 0.f);

    RCache.set_States(g_r5_minmax.state);
    //	Geometry BEFORE the vertex shader: the mounted stub has a non-empty input signature that
    //	the pipeline pairs against the bound declaration.
    RCache.set_Geometry(g_minmax_geom);
    RCache.set_VS(g_r5_minmax.vs);
    RCache.set_PS((ID3DPixelShader*)g_r5_minmax.ps, "r5_smap_minmax");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&g_r5_minmax.table);
    RCache.set_Textures(src);
    RCache.Render(D3DPT_TRIANGLELIST, Offset, 0, 4, 0, 2);
}

//	Builds this frame's min/max reduction immediately before the pass that samples it: the near
//	cascade's depth must already be rendered, and the reduction must exist before the shadow
//	lookup reads it. Runs only when the reduction is enabled for this frame.
void CRenderTarget::phase_smap_minmax_build()
{
    m_smap_minmax_generated = FALSE;
    if (!r5_rt_has_image(rt_smap_minmax) || !r5_rt_has_image(rt_smap[0]))
        return;
    if (!r5_use_minmax_sm_this_frame(r5_minmax_sm_mode()))
        return;
    //	One texel of the quarter-o.smapsize target reads six map texels across, so a map wider than
    //	1.5 times o.smapsize is left with unread gaps. The volumetric march reduces the far map into
    //	the same target and follows this decision.
    const u32 widest = _max(SmapCascadeSize(0), SmapCascadeSize(R5_SMAP_CASCADES - 1));
    if (widest * 2 > RImplementation.o.smapsize * 3)
        return;
    if (!r5_stage_ensure(m_minmax_ready, m_minmax_failed, [&]
                         {
                             return minmax_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK minmax SM: setup failed, near cascade and shafts stay on their plain variants");
                         }))
        return;

    R5_GPU_SUBZONE("smap/minmax");
    r5_minmax_reduce(rt_smap_minmax, g_r5_minmax.tex[R5_MINMAX_NEAR]);
    m_smap_minmax_generated = TRUE;
}

//////////////////////////////////////////////////////////////////////////
void CRenderTarget::phase_smap_begin(u32 cascade)
{
    if (cascade >= R5_SMAP_CASCADES || !rt_smap[cascade])
        return;

    //	Zero colour attachments: the shadow elements write only depth, and unbound slots are a
    //	validation error unless every shader in the pipeline writes no colour. Four explicit nulls
    //	make the PSO key carry that count so the pipeline built here matches.
    r5_set_single_RT(nullptr, rt_smap[cascade]->pZRT);
    RenderScopeVK.ClearNextOpen("smap begin", 0.f);
    //	A depth-only pass: the shadow map IS the depth attachment, so it must start clear on every open.
    RenderScopeVK.ClearDepthNextOpen("smap begin");
}

//////////////////////////////////////////////////////////////////////////
//	MOUNTED DIRECT SUN ACCUMULATION.
//
//	R4's cascade sun as R4 runs it: one mounted vertex body over a per-cascade frustum hull, one
//	mounted pixel body per cascade class, and a stencil mask that admits the geometry pixels the sun
//	may light.
//
//	The cascade partition is STENCIL, not shader: the mask writes a marker on admitted pixels, each
//	cascade tests for it, and finer cascades retire it on pass, so no pixel is lit twice and each is
//	lit by the finest cascade covering it. Cascade order is therefore load bearing. The mounted
//	element has NO blend: the sun REPLACES the accumulator, so it must be the frame's first writer.
//	One list per cascade this pass serves: a list is rebound only when its POINTER changes, so
//	two cascades drawn back to back through one module need pointer-distinct lists or the
//	second keeps the first cascade's shadow image.
struct R5SunPass : R5Pass<STextureList* [R5_SMAP_CASCADES]>
{
    LPCSTR dbg = nullptr;
};
//	Serves the two finest cascades (R4 shares one element between them).
static R5SunPass g_sun_near;
//	Finest cascade only, and optional: an install whose corpus has no min/max body takes the
//	plain one every frame (a coarser shadow test, not a missing one).
static R5SunPass g_sun_near_minmax;
//	The coarsest cascade: its own body, and the only one sampling its shadow map through a white
//	border so everything outside that map reads lit.
static R5SunPass g_sun_far;
//	The stencil mask: without it every cascade's test rejects every pixel and the sun adds nothing.
static R5SunPass g_sun_mask;

//	The cascade hull: POSITION-only float4, the mounted vertex entry's signature. Vertices are
//	per-cascade through the shared dynamic stream; the index content is invariant, so it lives in an
//	IMMUTABLE buffer (the dynamic index stream returns slice-relative offsets that cannot be
//	addressed from index zero).
static ref_geom g_sun_hull_geom;
static ID3DIndexBuffer* g_sun_hull_ib = nullptr;
//	The mask quad, over the shared dynamic stream and the shared quad indices.
static ref_geom g_sun_mask_geom;

//	R4's frustum-box corners and face table. The last four triangles are degenerate and rasterise
//	nothing; they are kept so the drawn primitive count matches.
static const Fvector3 g_sun_hull_corners[8] = {
    {-1.f, -1.f, 0.7f},
    {-1.f, -1.f, 1.f},
    {-1.f, 1.f, 1.f},
    {-1.f, 1.f, 0.7f},
    {1.f, 1.f, 1.f},
    {1.f, 1.f, 0.7f},
    {1.f, -1.f, 1.f},
    {1.f, -1.f, 0.7f},
};
static const u16 g_sun_hull_faces[16][3] = {
    {3, 2, 1},
    {3, 1, 0},
    {7, 6, 5},
    {5, 6, 4},
    {3, 5, 2},
    {4, 2, 5},
    {1, 6, 7},
    {7, 0, 1},
    {5, 3, 0},
    {7, 5, 0},
    {1, 4, 6},
    {2, 4, 1},
    {0, 0, 0},
    {0, 0, 0},
    {0, 0, 0},
    {0, 0, 0},
};

//	R4's cascade extent, read live from the shared cvar so a retuned size reaches the bias next frame.
static float r5_sun_cascade_size(u32 cascade)
{
    return (0 == cascade)   ? ps_ssfx_shadow_cascades.x
           : (1 == cascade) ? ps_ssfx_shadow_cascades.y
                            : ps_ssfx_shadow_cascades.z;
}

//	The matrix a mounted sun body samples its cascade with: view space, through world, into that
//	cascade's shadow UV and compare depth. The UV half-scale and half-offset belong to THIS matrix
//	because the mounted lookup divides by w and samples directly; the partial compare transform
//	the scene shadow term uses is not interchangeable (it would apply the depth scale and bias twice).
//
//	The coarsest cascade's receiver nudge is prepended, moving the compare point before the
//	projection rather than moving the projection.
void r5_sun_shadow_xform(u32 cascade, const Fmatrix& inv_view,
                         const Fvector& sun_dir_view, Fmatrix& out)
{
    const float range = (0 == cascade) ? ps_r2_sun_depth_near_scale
                                       : ps_r2_sun_depth_far_scale;
    const float bias = r5_sun_cascade_size(cascade) * -0.0000025f;
    const Fmatrix adjust = {
        0.5f, 0.f, 0.f, 0.f,
        0.f, -0.5f, 0.f, 0.f,
        0.f, 0.f, range, 0.f,
        0.5f, 0.5f, bias, 1.f};
    //	The xform the cascade's map was last drawn with, not this frame's fit: a cascade that
    //	skips its redraw is sampled with its saved matrix.
    Fmatrix project;
    project.mul(adjust, RImplementation.m_sun_map_xform[cascade]);
    out.mul(project, inv_view);
    if (R5_SMAP_CASCADES - 1 == cascade)
    {
        Fvector offset;
        offset.mul(sun_dir_view, ps_r2_sun_tsm_bias);
        Fmatrix translate;
        translate.translate(offset);
        out.mulB_44(translate);
    }
}

//	Stands up one mounted sun variant. `required` is FALSE for the min/max twin. `border_smap`
//	selects the coarsest cascade's lit-outside-the-map border rule; finer cascades clamp, since
//	their edge is covered by the next one out.
static BOOL r5_sun_variant(R5SunPass& pass, LPCSTR ps_name, LPCSTR dbg,
                           BOOL border_smap, BOOL required)
{
    pass.dbg = dbg;
    pass.vs = r5_corpus_vs("accum_sun", dbg, pass.table, pass.vs);
    if (!pass.vs)
        return r5_drop_variant(pass, required);
    pass.ps = r5_pp_corpus_compile(ps_name, pass.table, dbg);
    if (VK_NULL_HANDLE == pass.ps)
        return r5_drop_variant(pass, required);

    //	Depth tested with no write, stencil driving the cascade partition, NO blending. Cull, depth
    //	function and every stencil field are overridden per draw, so only the enables and the blend
    //	decision are recorded.
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, TRUE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, TRUE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_CCW);
    if (!r5_pp_prog_samplers(pass.table, code, "smp_nofilter"))
        return r5_drop_variant(pass, required);
    r5_prog_smp_material(pass.table, code);
    if (const R_constant* c = pass.table.get("smp_jitter"))
        r5_set_sampler(code, u32(c->samp.index), D3DTEXF_POINT, D3DTADDRESS_WRAP);
    //	The depth comparison sampler is required: without it the body has nothing to test its map against.
    if (!r5_prog_smp_smap(pass.table, code, border_smap ? D3DTADDRESS_BORDER : D3DTADDRESS_CLAMP))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK sun accum: 'smp_smap' missing from %s reflection", dbg);
        return r5_drop_variant(pass, required);
    }
    pass.state = vkState::Create(code);
    return pass.state ? TRUE : r5_drop_variant(pass, required);
}

//	This pass's per-cascade resource lists. `first`/`count` name the cascades it serves; each gets
//	its own list so a rebind cannot be elided between two cascades drawn through one module.
static BOOL r5_sun_bind(R5SunPass& pass, u32 first, u32 count, ref_rt* smap,
                        ref_rt& smap_minmax, ref_rt& position, ref_rt& albedo,
                        ref_rt& sss)
{
    for (u32 c = first; c < first + count; ++c)
    {
        xr_delete(pass.tex[c]);
        pass.tex[c] = xr_new<STextureList>();
        STextureList* list = pass.tex[c];
        //	Safe to read the G-buffer: this pass renders into the accumulator.
        if (!r5_bind_declared_tex(*list, pass.table, pass.dbg, "s_position", position->pTexture) ||
            !r5_bind_declared_tex(*list, pass.table, pass.dbg, "s_diffuse", albedo->pTexture) ||
            !r5_bind_declared_tex(*list, pass.table, pass.dbg, "s_smap", smap[c] ? smap[c]->pTexture : ref_texture()))
            return FALSE;
        //	Declared by some closures and not others; the material table is created on demand only.
        if (pass.table.get("s_material") && r5_material_lut_ensure())
            r5_bind_loaded_tex(*list, pass.table, "s_material", r5_shared_material_lut());
        r5_bind_loaded_tex(*list, pass.table, "s_lmap", g_sunmask);
        if (sss)
            r5_bind_loaded_tex(*list, pass.table, "s_ssfx_sss", sss->pTexture);
        if (smap_minmax)
            r5_bind_loaded_tex(*list, pass.table, "s_smap_minmax", smap_minmax->pTexture);
        //	Slot 0 is the sun's own noise table; the rest are the shared set.
        r5_bind_loaded_tex(*list, pass.table, "jitter0", g_sun_jitter);
        for (u32 j = 1; j < TEX_jitter_count; ++j)
        {
            string32 nm;
            xr_sprintf(nm, sizeof(nm), "jitter%u", j);
            r5_bind_loaded_tex(*list, pass.table, nm, r5_shared_ssao_jitter(j));
        }
        r5_bind_loaded_tex(*list, pass.table, "jitterMipped", r5_shared_ssao_jitter_mipped());
        //	The target this pass WRITES: a closure sampling it would read its own colour attachment,
        //	so the reflected slot gets a neutral stand-in and the frame keeps drawing.
        if (pass.table.get("s_accumulator"))
            r5_bind_loaded_tex(*list, pass.table, "s_accumulator", r5_white_texture());
    }
    return TRUE;
}

BOOL CRenderTarget::sun_accum_init()
{
    if (m_sun_accum_ready)
        return TRUE;
    if (!rt_Accumulator || !rt_Depth || !r5_rt_has_image(rt_smap[R5_SMAP_CASCADES - 1]) ||
        !rt_Position || !rt_Color)
        return FALSE;
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    r5_sun_jitter_ensure();
    r5_ssao_jitter_ensure();
    if (!g_sunmask)
        g_sunmask.create(r2_sunmask);

    if (!g_sun_hull_geom)
    {
        static D3DVERTEXELEMENT9 layout[] = {
            {0, 0, D3DDECLTYPE_FLOAT4, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
            D3DDECL_END(),
        };
        if (FAILED(dx10BufferUtils::CreateIndexBuffer(&g_sun_hull_ib, &g_sun_hull_faces,
                                                      u32(sizeof(g_sun_hull_faces)))))
            return FALSE;
        g_sun_hull_geom.create(layout, RCache.Vertex.Buffer(), g_sun_hull_ib);
        if (!g_sun_hull_geom)
            return FALSE;
    }
    if (!g_sun_mask_geom)
    {
        g_sun_mask_geom.create(FVF::F_TL, RCache.Vertex.Buffer(), RCache.QuadIB);
        if (!g_sun_mask_geom)
            return FALSE;
    }

    if (!r5_sun_variant(g_sun_near, "accum_sun_near_nomsaa_nominmax",
                        "r5_accum_sun_near", FALSE, TRUE) ||
        !r5_sun_variant(g_sun_far, "accum_sun_far_nomsaa",
                        "r5_accum_sun_far", TRUE, TRUE))
        return FALSE;
    //	Best effort, and silent when the corpus has no such body.
    r5_sun_variant(g_sun_near_minmax, "accum_sun_near_nomsaa_minmax",
                   "r5_accum_sun_near_minmax", FALSE, FALSE);

    //	The mask element: its own mounted pair, no depth test, stencil write only.
    g_sun_mask.dbg = "r5_accum_sun_mask";
    g_sun_mask.vs = r5_corpus_vs("stub_notransform_t", g_sun_mask.dbg,
                                 g_sun_mask.table, g_sun_mask.vs);
    if (!g_sun_mask.vs)
        return FALSE;
    g_sun_mask.ps = r5_pp_corpus_compile("accum_sun_mask_nomsaa", g_sun_mask.table,
                                         g_sun_mask.dbg);
    if (VK_NULL_HANDLE == g_sun_mask.ps)
        return FALSE;
    {
        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, FALSE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        code.set_RS(D3DRS_STENCILENABLE, TRUE);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
        //	Stencil only: the mask decides which pixels the cascades may light and writes no colour.
        code.set_RS(D3DRS_COLORWRITEENABLE, 0);
        if (!r5_pp_prog_samplers(g_sun_mask.table, code, "smp_nofilter"))
            return FALSE;
        g_sun_mask.state = vkState::Create(code);
        if (!g_sun_mask.state)
            return FALSE;
    }
    xr_delete(g_sun_mask.tex[0]);
    g_sun_mask.tex[0] = xr_new<STextureList>();
    if (!r5_bind_declared_tex(*g_sun_mask.tex[0], g_sun_mask.table, g_sun_mask.dbg, "s_position", rt_Position->pTexture) ||
        !r5_bind_declared_tex(*g_sun_mask.tex[0], g_sun_mask.table, g_sun_mask.dbg, "s_diffuse", rt_Color->pTexture))
        return FALSE;

    //	The two finest cascades share one module, so one list each.
    if (!r5_sun_bind(g_sun_near, 0, 2, rt_smap, rt_smap_minmax,
                     rt_Position, rt_Color, rt_ssfx_sss) ||
        !r5_sun_bind(g_sun_far, R5_SMAP_CASCADES - 1, 1, rt_smap, rt_smap_minmax,
                     rt_Position, rt_Color, rt_ssfx_sss))
        return FALSE;
    if (VK_NULL_HANDLE != g_sun_near_minmax.ps &&
        !r5_sun_bind(g_sun_near_minmax, 0, 1, rt_smap, rt_smap_minmax,
                     rt_Position, rt_Color, rt_ssfx_sss))
        return FALSE;

    m_sun_accum_ready = TRUE;
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK sun accum: ready (minmax variant %s)",
                (VK_NULL_HANDLE != g_sun_near_minmax.ps) ? "present" : "absent");
    return TRUE;
}

//	R4's stencil mask for the sun: marks the geometry pixels the mounted body does not clip, so each
//	cascade's test admits only marked pixels and the partition can retire them cascade by cascade.
//	Once per frame, before the finest cascade.
void CRenderTarget::sun_accum_mask(const Fvector& sun_dir_view, const Fvector& sun_color)
{
    const float w = float(Device.dwWidth), h = float(Device.dwHeight);
    const u32 C = color_rgba(255, 255, 255, 255);
    const float p0x = 0.5f / w, p0y = 0.5f / h;
    const float p1x = (w + 0.5f) / w, p1y = (h + 0.5f) / h;

    //	R4's quad in SCREEN PIXELS: the mounted stub maps them to clip space through screen_res.
    u32 offset = 0;
    FVF::TL* pv = (FVF::TL*)RCache.Vertex.Lock(4, g_sun_mask_geom.stride(), offset);
    pv->set(EPS, h + EPS, EPS_S, 1.f, C, p0x, p1y);
    pv++;
    pv->set(EPS, EPS, EPS_S, 1.f, C, p0x, p0y);
    pv++;
    pv->set(w + EPS, h + EPS, EPS_S, 1.f, C, p1x, p1y);
    pv++;
    pv->set(w + EPS, EPS, EPS_S, 1.f, C, p1x, p0y);
    pv++;
    RCache.Vertex.Unlock(4, g_sun_mask_geom.stride());

    r5_set_pass(g_sun_mask.state, g_sun_mask.ps, g_sun_mask.dbg,
                &g_sun_mask.table, g_sun_mask.tex[0]);
    RCache.set_c(m_const_names.screen_res, w, h, 1.f / w, 1.f / h);
    //	The mask's light term: the sun direction scaled by the negative root of its perceived
    //	intensity, so the body's own clip threshold rejects back-facing and unlit pixels together.
    const float intensity = 0.3f * sun_color.x + 0.48f * sun_color.y + 0.22f * sun_color.z;
    Fvector dir = sun_dir_view;
    dir.normalize_safe();
    dir.mul(-_sqrt(_max(intensity, 0.f) + EPS));
    RCache.set_c(m_const_names.Ldynamic_dir, dir.x, dir.y, dir.z, 0.f);

    RCache.set_CullMode(CULL_NONE);
    RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, R5_SUN_MARKER, 0x01, 0xff,
                       D3DSTENCILOP_KEEP, D3DSTENCILOP_REPLACE, D3DSTENCILOP_KEEP);
    RCache.set_Geometry(g_sun_mask_geom);
    RCache.set_VS(g_sun_mask.vs);
    RCache.Render(D3DPT_TRIANGLELIST, offset, 0, 4, 0, 2);
}

//	One cascade of the mounted sun. The hull is that cascade's own clip-space frustum box, except
//	on the coarsest cascade, which draws the PREVIOUS cascade's box and shades what lies beyond it:
//	that is how it reaches everything the finer ones do not cover.
void CRenderTarget::sun_accum_cascade(u32 cascade, const Fmatrix& inv_view,
                                      const Fvector& sun_dir_view, const Fvector& sun_color,
                                      const Fmatrix& clouds_xform)
{
    const BOOL coarsest = (R5_SMAP_CASCADES - 1 == cascade);
    R5SunPass& pass = (0 == cascade && m_smap_minmax_generated &&
                       VK_NULL_HANDLE != g_sun_near_minmax.ps)
                          ? g_sun_near_minmax
                          : (coarsest ? g_sun_far : g_sun_near);
    if (VK_NULL_HANDLE == pass.ps || !pass.tex[cascade])
        return;

    //	The hull in world space: the box of the cascade whose footprint bounds this draw, pulled back
    //	through that cascade's own transform. It uses this frame's fit (m_sun_xform) even for a cascade
    //	that keeps its map: the hull bounds what the sun lights, not what the map holds (R4's
    //	cascade.xform).
    const u32 hull_from = coarsest ? (cascade - 1) : cascade;
    Fmatrix hull_inv;
    hull_inv.invert(RImplementation.m_sun_xform[hull_from]);
    u32 offset = 0;
    Fvector4* pv = (Fvector4*)RCache.Vertex.Lock(8, g_sun_hull_geom.stride(), offset);
    for (const Fvector3& corner : g_sun_hull_corners)
    {
        Fvector wp;
        hull_inv.transform(wp, Fvector().set(corner.x, corner.y, corner.z));
        pv->set(wp.x, wp.y, wp.z, 1.f);
        pv++;
    }
    RCache.Vertex.Unlock(8, g_sun_hull_geom.stride());

    r5_set_pass(pass.state, pass.ps, pass.dbg, &pass.table, pass.tex[cascade]);
    r5_accum_set_corpus_constants();
    r5_set_accum_recon_constants(inv_view);

    //	The hull is already in world space, so the frame's own transform carries it to clip space, and
    //	the screen texgen must come off that same product or the body samples the G-buffer somewhere
    //	other than the pixel it is shading.
    RCache.set_c(m_const_names.m_WVP, Device.mFullTransform);
    Fmatrix texgen, texgen_j;
    r5_accum_texgen(Device.mFullTransform, texgen, texgen_j);
    RCache.set_c(m_const_names.m_texgen, texgen);
    RCache.set_c(m_const_names.m_texgen_J, texgen_j);

    //	The sun as a light: the VIEW-space direction the light TRAVELS (what the mounted light model
    //	takes), and the perceived intensity in alpha, from which the closure derives its roughness terms.
    RCache.set_c(m_const_names.Ldynamic_dir, sun_dir_view.x, sun_dir_view.y, sun_dir_view.z, 0.f);
    RCache.set_c(m_const_names.Ldynamic_color, sun_color.x, sun_color.y, sun_color.z,
                 u_diffuse2s(sun_color.x, sun_color.y, sun_color.z));
    Fmatrix m_shadow;
    r5_sun_shadow_xform(cascade, inv_view, sun_dir_view, m_shadow);
    RCache.set_c(m_const_names.m_shadow, m_shadow);
    RCache.set_c("m_sunmask", clouds_xform);
    //	Each cascade's own map edge when the cascades are sized individually, as R4 does; without
    //	ssfx_core every map has the base size the body's SMAP_size carries. R4's cascade index is
    //	1-based (sub_phase + 1), in R4's near/middle/far order.
    if (RImplementation.o.ssfx_core)
        RCache.set_c("m_SMAP_res", float(SmapCascadeSize(cascade)), 0.f, 0.f, 0.f);
    RCache.set_c("m_cascade_id", float(cascade + 1), 0.f, 0.f, 0.f);
    if (coarsest)
    {
        //	The in-map direction the coarsest cascade fades towards, so its edge fade only softens the
        //	boundary it owns.
        Fvector view_dir;
        view_dir.set(0.f, 0.f, 1.f);
        m_shadow.transform_dir(view_dir);
        Fvector4 proj;
        proj.set(view_dir.x, view_dir.y, 0.f, 0.f);
        proj.normalize();
        RCache.set_c("view_shadow_proj", proj);
    }

    //	The finer cascades depth-clip so their hull shades only what lies inside their slab; the
    //	coarsest is bounded by stencil alone unless depth culling is on, where it shades only what
    //	lies beyond the previous cascade's box.
    if (!coarsest)
        RCache.set_ZFunc(D3DCMP_GREATEREQUAL);
    else if (!ps_r2_ls_flags_ext.is(R2FLAGEXT_SUN_ZCULLING))
        RCache.set_ZFunc(D3DCMP_ALWAYS);
    else
        RCache.set_ZFunc(D3DCMP_LESS);

    //	A finer cascade retires the marker of every pixel it lights; the coarsest runs last and writes nothing.
    const u32 write_mask = coarsest ? 0x00u : 0xFEu;
    const u32 on_pass = coarsest ? D3DSTENCILOP_KEEP : D3DSTENCILOP_ZERO;
    RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, R5_SUN_MARKER, 0xff, write_mask,
                       D3DSTENCILOP_KEEP, on_pass, D3DSTENCILOP_KEEP);
    RCache.set_CullMode(CULL_CCW);
    RCache.set_ColorWriteEnable();
    RCache.set_Geometry(g_sun_hull_geom);
    RCache.set_VS(pass.vs);
    RCache.Render(D3DPT_TRIANGLELIST, offset, 0, 8, 0, 16);
}

//	The whole sun contribution, inside the accumulator scope its caller opened and cleared. Runs
//	before any local light: the mounted element has no blend and REPLACES what it finds.
void CRenderTarget::sun_accum()
{
    if (!RImplementation.m_bSUN || !rt_Accumulator || !rt_Depth)
        return;
    if (!r5_stage_ensure(m_sun_accum_ready, m_sun_accum_failed, [&]
                         {
                             return sun_accum_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                         "VK sun accum: setup failed, direct sun lighting disabled");
                         }))
        return;
    if (!g_pGamePersistent || !g_pGamePersistent->Environment().CurrentEnv)
        return;

    const CEnvDescriptorMixer& E = *g_pGamePersistent->Environment().CurrentEnv;
    Fvector sun_dir_view;
    //	The ADAPTED direction, the vector build_sun_xform produced this frame's cascades from: a
    //	static sun biases the environment direction toward straight down before the shadow maps are
    //	rendered, so the raw direction would test every receiver against a map built for a different sun.
    Device.mView.transform_dir(sun_dir_view, RImplementation.GetSunDirection());
    sun_dir_view.normalize_safe();
    Fvector sun_color;
    sun_color.set(E.sun_color.x * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.x,
                  E.sun_color.y * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.y,
                  E.sun_color.z * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.z);
    Fmatrix inv_view;
    inv_view.invert(Device.mView);

    //	Splits the sun from the local lights, which share the accumulator phase
    R5_GPU_SUBZONE("accum/sun");
    sun_accum_mask(sun_dir_view, sun_color);
    for (u32 c = 0; c < R5_SMAP_CASCADES; ++c)
        sun_accum_cascade(c, inv_view, sun_dir_view, sun_color, r5_sun_clouds_xform(true));
}

//	Retires the hull and mask geometry of the four mounted sun elements.
void r5_sun_accum_shutdown()
{
    g_sun_hull_geom.destroy();
    _RELEASE(g_sun_hull_ib);
    g_sun_mask_geom.destroy();
}

//	The sun: the stencil mask and one hull body per cascade element, in the accumulator scope under
//	the scene depth (the mask and the hull share that scope's formats).
void r5_warm_sun_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt)
{
    if (!g_sun_mask_geom || !g_sun_mask_geom->dcl || !g_sun_hull_geom || !g_sun_hull_geom->dcl)
        return;
    const R5AccumWarmScope acc = r5_warm_scope_single(rt.rt_Accumulator, rt.rt_Depth);
    out.one(g_sun_mask.vs, g_sun_mask.ps, g_sun_mask.state, &g_sun_mask.table, g_sun_mask.dbg,
            g_sun_mask_geom->dcl._get(), acc);
    //	The near-cascade min/max body is drawn only on a frame whose reduction was built, which needs the
    //	reduction target.
    for (R5SunPass* pass : {&g_sun_near, &g_sun_far, &g_sun_near_minmax})
        if (pass != &g_sun_near_minmax || rt.rt_smap_minmax)
            out.one(pass->vs, pass->ps, pass->state, &pass->table, pass->dbg, g_sun_hull_geom->dcl._get(), acc);
}

ref_texture& r5_shared_sunmask()
{
    return g_sunmask;
}

ref_texture& r5_shared_sun_jitter()
{
    return g_sun_jitter;
}
