//	r5_rendertarget_accum.cpp - CRenderTarget's local lights: the mounted accumulation elements, the per-frame
//	light loop (spot atlas, point faces, reflected/GI samples, its census) and the pipeline prewarm and teardown
//	entry points of the accumulation stage. Light-volume geometry, the stencil marker mask and the shared helpers
//	are in r5_rendertarget_accum_volume.cpp; occlusion queries, sun, volumetrics, AO and rain each have their own
//	file. Each file keeps its shader/state/table statics; what they share is in r5_rendertarget_accum_internal.h.

#include "stdafx.h"

#include <optional>

#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_rt_ops.h"
#include "r5_console.h"
#include "../../xrEngine/xrLevel.h"
#include "../../xrCDB/xrCDB.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../xrRenderPC_R4/SMAP_Allocator.h" // R4's first-fit atlas packer, used verbatim for the spot atlas
#include "r5_rendertarget_accum_internal.h"

//	The cookie every spot light without its own texture projects. File scope so
//	r5_accum_release_textures can drop it: a function-local static would keep the registry
//	texture alive past device teardown and never re-create it after a device rebuild.
static ref_texture g_default_spot_cookie;
static bool g_default_spot_cookie_dirty = true;
static R5AccumPass g_accum_pt_unshadowed;
static R5AccumPass g_accum_pt_shadowed;
static R5AccumPass g_accum_sp_unshadowed;
static R5AccumPass g_accum_sp_shadowed;
//	R4's SE_L_NORMAL for spot (an atlas tile smaller than the atlas): a different mounted PS from
//	g_accum_sp_shadowed's SE_L_FULLSIZE ("accum_spot_normal_nomsaa" vs "_fullsize_nomsaa",
//	blender_light_spot.cpp). Point has no such slot: R4's SE_L_NORMAL and SE_L_FULLSIZE compile
//	the same "accum_omni_normal_nomsaa" pass (blender_light_point.cpp), so g_accum_pt_shadowed
//	serves both.
static R5AccumPass g_accum_sp_normal;
//	R4's SE_L_TRANSLUENT for point: "accum_omni_transluent_nomsaa", distinct from point's
//	NORMAL/FULLSIZE (blender_light_point.cpp). Spot has no such slot: its SE_L_TRANSLUENT compiles
//	the same "accum_spot_fullsize_nomsaa" pass as SE_L_FULLSIZE, so g_accum_sp_shadowed serves both.
static R5AccumPass g_accum_pt_transluent;
//	The reflected/indirect element; the paired list lets reflection bind every alias an override resolves.
static R5AccumPass g_accum_reflected;

//	Which slot of the local-light SSFX SSS atlas the body reads for this light, -1 for none. None on a
//	second-viewport (scope) frame, as R4 uploads it.
static int r5_accum_sss_id(CLight_R5* L)
{
    return Device.m_SecondViewport.IsSVPFrame() ? -1 : int(r5_ssfxsssext_slot_of(L));
}

//////////////////////////////////////////////////////////////////////////
//	Dynamic light accumulation - MOUNTED CORPUS. Point and spot surface lighting compiles the
//	DEPLOYED R4 closure off $game_shaders$ as R4 selects it: vertex r3\accum_volume.vs (all four
//	families); point r3\accum_omni_unshadowed_nomsaa.ps (SE_L_UNSHADOWED) and
//	r3\accum_omni_normal_nomsaa.ps (SE_L_NORMAL / SE_L_FULLSIZE); spot
//	r3\accum_spot_unshadowed_nomsaa.ps and r3\accum_spot_fullsize_nomsaa.ps (blender_light_point.cpp
//	and blender_light_spot.cpp hold the C.r_Pass calls). The *_nomsaa.ps files wrap
//	accum_omni_*/accum_spot_*.ps, which are USE_SHADOW/USE_LMAP permutations of accum_base.ps, so
//	every local-light formula comes from the install's accum_base.ps + lmodel.h + shadow.h, never
//	from a copy here.
//
//	WHY THE LIGHT VOLUME IS DRAWN, NOT A FULL-SCREEN TRIANGLE: accum_base.ps's entry takes
//	p_volume and starts with `I.tc.xy / I.tc.w`, a PROJECTIVE screen coordinate that
//	accum_volume.vs produces from m_texgen applied to the volume's own clip position. An
//	SV_VertexID triangle cannot supply that interpolant without moving the corpus' transform into
//	engine code. R5 therefore draws R4's du_sphere / du_cone / du_sphere_part hulls under the
//	light's xform_calc world matrix (r5_light_volume_geom_ensure). Three engine-owned inputs reach
//	the corpus, uploaded by reflected NAME: m_WVP
//	(world*view*projection for this volume), m_texgen (u_compute_texgen_screen: the
//	0.5/-0.5/+0.5 texel-adjust matrix times m_WVP) and m_texgen_J (u_compute_texgen_jitter, read
//	only when USE_SJITTER compiles in).

//	Re-points rt_point_smap[face] at the cached physical bucket target for `size`: one independent
//	set of four buckets (768/1024/1280/1536, created on first use, never destroyed) PER FACE, since
//	up to six point-light faces of different sizes can each want a different bucket in one frame.
//	The size snaps UP to a rung, so a bucket switch is a pointer swap, never a reallocation. No
//	texture-table re-point is needed (see r5_rendertarget.h).
void CRenderTarget::ensure_point_smap_size(u32 face, u32 size)
{
    if (face >= 6 || !rt_point_smap[face])
        return;
    const u32 bucket = r5_smap_bucket_index(size);
    ref_rt& cached = rt_point_smap_bucket[face][bucket];
    if (!cached)
    {
        const u32 bsize = g_r5_smap_bucket_sizes[bucket];
        string64 nm;
        xr_sprintf(nm, "$user$point_smap_%u_%u", face, bsize);
        cached.create(nm, bsize, bsize, D3DFMT_D32F_LOCKABLE);
        if (r5_rt_has_image(cached))
            ++g_r5_smap_resizes;
        else
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK targets: point shadow map[%u] bucket %ux%u failed; retaining current %ux%u map",
                        face, bsize, bsize, rt_point_smap[face]->dwWidth, rt_point_smap[face]->dwHeight);
    }
    //	A bucket that failed stays requested without an image: keep the current map.
    if (!r5_rt_has_image(cached))
        return;
    if (rt_point_smap[face]._get() != cached._get())
        rt_point_smap[face] = cached;
}

//	Opens the depth-only scope on the whole spot atlas for one pack and clears it. The scope opens
//	here, not at the first caster draw: a pack whose lights all draw nothing must still consume the
//	clear, or a volumetric light with zero casters would march the previous pack's depth. Later
//	lights of the pack find the same attachment set open and never re-arm the clear.
void CRenderTarget::phase_spot_atlas_begin(u32 pack_ordinal)
{
    if (!rt_spot_smap)
        return;
    if (RenderDebug::Enabled())
        RenderScopeVK.SetPassName(VK_SpotSmapSlotName(pack_ordinal));
    r5_set_single_RT(nullptr, rt_spot_smap->pZRT);
    //	DEPTH clear only. This scope binds NO colour attachment, and an armed colour clear must
    //	never reach the next scope that has one: phase_accumulate reopens rt_Accumulator as soon as
    //	the pack's depth is rendered, and a clear there would wipe every light accumulated so far.
    //	VK_RenderScope::Set drops every armed latch at a non-null open, so the open below consumes
    //	only this depth clear.
    RenderScopeVK.ClearDepthNextOpen("spot atlas begin");
    RCache.set_Scissor(nullptr, "r5_light_scissor(smap pack)");
    RCache.set_RT_apply();
}

//	Point twin of phase_spot_atlas_begin: depth-only, clear on every call, for the same reason.
//	'face' is a face index 0..5 into rt_point_smap[]; this opens once per face per shadowing
//	point light this frame.
void CRenderTarget::phase_point_smap_begin(u32 face)
{
    if (face >= 6 || !rt_point_smap[face])
        return;
    r5_set_single_RT(nullptr, rt_point_smap[face]->pZRT);
    RenderScopeVK.ClearDepthNextOpen("point smap begin");
}

//	The four elements R4 selects between (by light type and whether the light shadows this
//	frame), and the mounted logical name each resolves to. The draw sites must reproduce that
//	choice exactly: these are independent compiles that do not agree on a slot layout.
//
//	A shadowing spot takes R4's FULLSIZE element when its tile is the whole atlas, its NORMAL
//	element otherwise (the sub-rect lightmap transform corrects the cookie for a tile), and the
//	FULLSIZE body again for a translucent light: R4's SE_L_TRANSLUENT compiles the same pass.
//	The mounted reflected element follows as an independent VS/PS reflection pair.
static BOOL r5_accum_compile_elements()
{
    if (!r5_accum_pass_compile(g_accum_pt_unshadowed, "accum_omni_unshadowed_nomsaa",
                               "r5_accum_point_unshadowed"))
        return FALSE;
    if (!r5_accum_pass_compile(g_accum_pt_shadowed, "accum_omni_normal_nomsaa",
                               "r5_accum_point_shadowed", true))
        return FALSE;
    if (!r5_accum_pass_compile(g_accum_pt_transluent, "accum_omni_transluent_nomsaa",
                               "r5_accum_point_transluent", true))
        return FALSE;
    if (!r5_accum_pass_compile(g_accum_sp_unshadowed, "accum_spot_unshadowed_nomsaa",
                               "r5_accum_spot_unshadowed"))
        return FALSE;
    if (!r5_accum_pass_compile(g_accum_sp_shadowed, "accum_spot_fullsize_nomsaa",
                               "r5_accum_spot_shadowed"))
        return FALSE;
    if (!r5_accum_pass_compile(g_accum_sp_normal, "accum_spot_normal_nomsaa",
                               "r5_accum_spot_normal"))
        return FALSE;
    return r5_accum_pass_compile(g_accum_reflected, "accum_indirect_nomsaa", "r5_accum_reflected");
}

//	One recipe, but a SEPARATE state object per pass: sampler slots come from each element's own
//	reflection and elements do not agree on them.
//
//	Back-face culling is required: rasterising the BACK faces keeps the draw alive when the
//	camera is inside the volume (front faces would be near-clipped), while culling nothing
//	would shade every covered pixel twice.
//
//	Depth test off, depth never written, as R4's accumulation elements (blender_light_point /
//	blender_light_spot record ztest FALSE, zwrite FALSE). The light is confined by the STENCIL
//	marker r5_accum_mask_volume wrote over the receivers between the hull's two surfaces; the
//	draw site programs the EQUAL test against it AFTER this state is bound, so the recorded
//	state leaves the stencil test off (a draw that never gates falls back to hull coverage, not
//	to an uninitialised stencil program).
//
//	Additive on RGB and alpha. The bodies return alpha 0, so summing adds zeros, but alpha is set
//	explicitly because the API default is ONE/ZERO, which would make the accumulator's alpha mean
//	"last light drawn". `dest` exists for the one element whose destination factor depends on
//	the accumulator's format.
//
//	Each sampler is programmed only when THIS element's reflection carries it: a declaration no
//	reachable path samples is dropped by the compiler (a comparison sampler is absent from an
//	unshadowed element, a cookie sampler from a point one).
static BOOL r5_accum_build_state(R5AccumPass& pass, D3DBLEND dest = D3DBLEND_ONE)
{
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_CW);
    code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
    code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
    code.set_RS(D3DRS_DESTBLEND, dest);
    code.set_RS(D3DRS_SRCBLENDALPHA, D3DBLEND_ONE);
    code.set_RS(D3DRS_DESTBLENDALPHA, D3DBLEND_ONE);

    struct SampSpec
    {
        LPCSTR name;
        u32 filter;
        u32 mip;
        u32 addr;
    };
    static const SampSpec bank[] = {
        {"smp_nofilter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
        {"smp_rtlinear", D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
        {"smp_linear", D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTADDRESS_WRAP},
        //	No smp_base: R4's light elements register none, and an unprogrammed slot gets D3D11's default state.
        //	smp_jitter, R4's semantics: point min/mag, NO mip filter, wrapped because the table
        //	tiles across the screen. The noise is a sample table; filtering would blend unrelated
        //	offset pairs into one tap.
        {"smp_jitter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_WRAP},
    };
    for (const SampSpec& s : bank)
    {
        const R_constant* c = pass.table.get(s.name);
        if (!c)
            continue;
        const u32 slot = u32(c->samp.index);
        code.set_SAMP(slot, D3DSAMP_MINFILTER, s.filter);
        code.set_SAMP(slot, D3DSAMP_MAGFILTER, s.filter);
        code.set_SAMP(slot, D3DSAMP_MIPFILTER, s.mip);
        code.set_SAMP(slot, D3DSAMP_ADDRESSU, s.addr);
        code.set_SAMP(slot, D3DSAMP_ADDRESSV, s.addr);
        code.set_SAMP(slot, D3DSAMP_ADDRESSW, s.addr);
    }
    //	smp_material is not in the bank above: that loop programs all three address modes from
    //	one field, and this sampler's W must wrap while U and V clamp.
    r5_prog_smp_material(pass.table, code);
    //	shadow.h's SamplerComparisonState: the recipe composite_init programs for the sun cascades.
    r5_prog_smp_smap(pass.table, code);
    pass.state = vkState::Create(code);
    if (!pass.state)
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK accum: state creation failed for %s", pass.dbg);
    return nullptr != pass.state;
}

//	Binds `tex` into both of an element's lists and records the slot, only when the element reflects
//	the name. A missing name is never an error, as in R4's r_dx10Texture: the compiler drops a texture
//	whose value the lighting model does not use, and the stock lmodel.h ignores the albedo, so no stock
//	element reflects s_diffuse.
static void r5_accum_bind(R5AccumPass& pass, LPCSTR name, const ref_texture& tex, u32& out_slot)
{
    R_constant* C = pass.table.get(name);
    if (!C)
        return;
    out_slot = u32(C->samp.index);
    for (STextureList* list : pass.tex)
        r5_bind_tex(*list, *C, tex);
}

//////////////////////////////////////////////////////////////////////////
//	Stands up the mounted R4 accumulation pipelines, including reflected/GI.
//	Called lazily on the first frame that asks for accumulation; idempotent.
BOOL CRenderTarget::accum_init()
{
    if (m_accum_ready)
        return TRUE;

    if (!r5_rt_has_image(rt_Accumulator))
        return FALSE;

    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	The mounted light-volume vertex shader draws real hulls, so these buffers are a hard
    //	requirement, not a degrade.
    if (!r5_light_volume_geom_ensure())
        return FALSE;

    if (!r5_accum_compile_elements())
        return FALSE;

    //	R4's stencil volume mask and marker reset, which confine every local light below. Required:
    //	without them a light shades whatever its hull rasterises.
    if (!r5_accum_mask_init())
        return FALSE;

    //	rt_ssfx_sss_tmp exists only when o.ssfx_sss; the placeholder's content is irrelevant
    //	(sss_id stays -1 for every light when the producer never ran), Vulkan only needs SOME valid
    //	binding for a statically-referenced slot.
    const ref_texture& sss_tex = rt_ssfx_sss_tmp ? rt_ssfx_sss_tmp->pTexture : rt_Position->pTexture;
    u32 sink = R5_ACCUM_NO_SLOT;
    //	The material LUT is a volume created on reflection demand: a closure whose lighting model does
    //	not sample it declares no slot and must not pay for it. Asked once, ahead of the per-element
    //	binds, so every element that declares it gets the same image. Not a gate: the helper logs its
    //	own failure and each bind is guarded on the texture, so a failed LUT costs the material
    //	response (the slot falls to the black stand-in), never every local light. sun_accum_init
    //	makes the same decision for the same resource.
    if (g_accum_pt_unshadowed.table.get("s_material") ||
        g_accum_pt_shadowed.table.get("s_material") ||
        g_accum_pt_transluent.table.get("s_material") ||
        g_accum_sp_unshadowed.table.get("s_material") ||
        g_accum_sp_shadowed.table.get("s_material") ||
        g_accum_sp_normal.table.get("s_material") ||
        g_accum_reflected.table.get("s_material"))
        r5_material_lut_ensure();
    //	R4's noise table, which jitter(C) binds into every shadowed point and spot element. Built
    //	before the binds so a declared jitter slot has real content; a failure costs jitter quality,
    //	not the light, so it is not a gate.
    r5_ssao_jitter_ensure();
    for (R5AccumPass* p : {&g_accum_pt_unshadowed, &g_accum_pt_shadowed, &g_accum_pt_transluent,
                           &g_accum_sp_unshadowed, &g_accum_sp_shadowed, &g_accum_sp_normal})
    {
        R5AccumPass& pass = *p;
        pass.tex[0] = xr_new<STextureList>();
        pass.tex[1] = xr_new<STextureList>();
        //	Safe to read rt_Color: phase_accumulate renders into rt_Accumulator, so the G-buffer is a
        //	plain shader resource for the whole pass.
        r5_accum_bind(pass, "s_position", rt_Position->pTexture, sink);
        r5_accum_bind(pass, "s_diffuse", rt_Color->pTexture, sink);
        if (!r5_accum_build_state(pass))
            return FALSE;
        //	s_lmap: the projected spot cookie (USE_LMAP); a placeholder here, repointed per light by
        //	phase_accumulate. Absent from the point elements.
        r5_accum_bind(pass, "s_lmap", rt_Position->pTexture, pass.slot_lmap);
        //	s_ssfx_sss: SSFX_SSS's per-light mask atlas, R4's r2_RT_ssfx_sss_tmp under the same name
        //	(blender_light_point.cpp / blender_light_spot.cpp).
        r5_accum_bind(pass, "s_ssfx_sss", sss_tex, sink);
        //	s_material: R4 registers its LUT on every accumulation element; bound only when this
        //	element's closure reflects the name (the LUT was created on that demand above).
        if (r5_shared_material_lut())
            r5_accum_bind(pass, "s_material", r5_shared_material_lut(), sink);
        //	R4's jitter(C) list: the numbered table plus the mipped slot. Which a body samples
        //	depends on its include closure, so each is bound only when this element reflects it and
        //	the table exists (an empty reference would bind the black stand-in under a name the
        //	shader believes carries real offsets).
        for (u32 j = 0; j < TEX_jitter_count; ++j)
        {
            if (!r5_shared_ssao_jitter(j))
                continue;
            string32 jname;
            xr_sprintf(jname, sizeof(jname), "jitter%u", j);
            r5_accum_bind(pass, jname, r5_shared_ssao_jitter(j), sink);
        }
        if (r5_shared_ssao_jitter_mipped())
            r5_accum_bind(pass, "jitterMipped", r5_shared_ssao_jitter_mipped(), sink);
    }

    //	s_smap: shadow.h's depth map. Spot reads the rt_spot_smap atlas; a point light's per-face draw
    //	reads its own rt_point_smap[face] target, so face 0 is the placeholder and
    //	phase_accumulate repoints it per face. Absent from the unshadowed elements, so only the
    //	shadowed pair is queried; a miss degrades that light type to unshadowed rather than failing
    //	the frame.
    if (r5_rt_has_image(rt_spot_smap))
    {
        r5_accum_bind(g_accum_sp_shadowed, "s_smap", rt_spot_smap->pTexture,
                      g_accum_sp_shadowed.slot_smap);
        r5_accum_bind(g_accum_sp_normal, "s_smap", rt_spot_smap->pTexture,
                      g_accum_sp_normal.slot_smap);
        m_spot_smap_ok = (R5_ACCUM_NO_SLOT != g_accum_sp_shadowed.slot_smap) &&
                         (R5_ACCUM_NO_SLOT != g_accum_sp_normal.slot_smap);
        if (!m_spot_smap_ok)
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: 's_smap' missing from the shadowed spot reflection, spot lights stay unshadowed");
    }
    else
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK accum: spot shadow target unavailable, the game exits when a shadowing spot light needs it");

    if (r5_rt_has_image(rt_point_smap[0]))
    {
        r5_accum_bind(g_accum_pt_shadowed, "s_smap", rt_point_smap[0]->pTexture,
                      g_accum_pt_shadowed.slot_smap);
        r5_accum_bind(g_accum_pt_transluent, "s_smap", rt_point_smap[0]->pTexture,
                      g_accum_pt_transluent.slot_smap);
        m_point_smap_ok = (R5_ACCUM_NO_SLOT != g_accum_pt_shadowed.slot_smap) &&
                          (R5_ACCUM_NO_SLOT != g_accum_pt_transluent.slot_smap);
        if (!m_point_smap_ok)
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: 's_smap' missing from the shadowed point reflection, point lights stay unshadowed");
    }
    else
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK accum: point shadow target unavailable, the game exits when a shadowing point light needs it");

    //	Bind every reflected R4 alias; placeholders keep unavailable aliases valid without selecting
    //	or emulating a shader body.
    g_accum_reflected.tex[0] = xr_new<STextureList>();
    g_accum_reflected.tex[1] = xr_new<STextureList>();
    if (!r5_accum_build_state(g_accum_reflected, RImplementation.o.fp16_blend ? D3DBLEND_ONE : D3DBLEND_ZERO))
        return FALSE;
    r5_accum_bind(g_accum_reflected, "s_position", rt_Position->pTexture, sink);
    r5_accum_bind(g_accum_reflected, "s_diffuse", rt_Color->pTexture, sink);
    if (r5_shared_material_lut())
        r5_accum_bind(g_accum_reflected, "s_material", r5_shared_material_lut(), sink);
    r5_accum_bind(g_accum_reflected, "s_accumulator", r5_white_texture(), sink);

    m_accum_ready = TRUE;
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK accum: ready, mounted point+spot over R4 light volumes%s%s",
                m_spot_smap_ok ? ", spot shadows" : "", m_point_smap_ok ? ", point shadows" : "");
    return TRUE;
}

//	Reflected GI is generated lazily for admitted point and spot lights; each qualifying bounce
//	sample is rendered through the mounted reflected volume pass.
void CLight_R5::gi_generate(u32 slot) const
{
    VERIFY(slot < INDIRECT_SLOTS);
    xr_vector<Indirect>& out = m_indirect[slot];
    out.clear();
    //	ps_r2_ls_flags (R2FLAG_GI), ps_r2_GI_photons, ps_r2_GI_clip and ps_r2_GI_refl are the live r2_gi*
    //	console commands registered in xrRender_console.cpp, not new cvars.
    const int photons = ps_r2_ls_flags.test(R2FLAG_GI) ? ps_r2_GI_photons : 0;
    if (photons <= 0 || !g_pGameLevel)
        return;

    //	thread_local scratch query object, as r5_sectors.cpp's sector_detect_xrc.
    thread_local xrXRC gi_xrc;
    gi_xrc.ray_options(CDB::OPT_CULL | CDB::OPT_ONLYNEAREST);

    CRandom random;
    random.seed(0x12071980);

    CDB::MODEL* model = g_pGameLevel->ObjectSpace.GetStaticModel();
    CDB::TRI* tris = g_pGameLevel->ObjectSpace.GetStaticTris();
    Fvector* verts = g_pGameLevel->ObjectSpace.GetStaticVerts();

    //	R4's three arms, selected by which set this is. A face slot is R4's OMNIPART arm: that face's
    //	axis as the cone axis and the PI_DIV_2 an omnipart child carries. Its cone term is numerically
    //	inert (float PI_DIV_2 lands just above pi/2, so tanf is -2.29e7 and randF(tanf) swamps the unit
    //	axis, leaving a uniform full-sphere direction), so the six sets agree to ~0.02 deg. The arm is
    //	still reproduced exactly: it consumes a third randF per sample and negates the sample, which
    //	the POINT arm does not, so substituting POINT would yield a different photon set.
    for (int it = 0; it < photons * 8; ++it)
    {
        Fvector dir;
        if (INDIRECT_WHOLE != slot)
            dir.random_dir(r5_lv_face_axis[slot], PI_DIV_2, random);
        else if (SPOT == m_type)
            dir.random_dir(stored_direction, stored_cone, random);
        else
            dir.random_dir(random);
        dir.normalize();

        gi_xrc.ray_query(model, stored_position, dir, stored_range);
        if (!gi_xrc.r_count())
            continue;

        CDB::RESULT* R = gi_xrc.r_begin();
        CDB::TRI& T = tris[R->id];
        Fvector Tv[3] = {verts[T.verts[0]], verts[T.verts[1]], verts[T.verts[2]]};
        Fvector TN;
        TN.mknormal(Tv[0], Tv[1], Tv[2]);
        Fvector neg_dir;
        neg_dir.invert(dir);
        const float dot = TN.dotproduct(neg_dir);

        Indirect LI;
        LI.P.mad(stored_position, dir, R->range);
        LI.D.reflect(dir, TN);
        LI.E = dot * (1.f - R->range / stored_range);
        if (LI.E < ps_r2_GI_clip)
            continue;

        out.push_back(LI);
    }

    std::sort(out.begin(), out.end(),
              [](const Indirect& a, const Indirect& b)
              {
                  return a.E > b.E;
              });
    if (int(out.size()) > photons)
        out.erase(out.begin() + photons, out.end());

    if (!out.empty())
    {
        float total_E = 0.f;
        for (const Indirect& li : out)
            total_E += li.E;
        const float scale_E = ps_r2_GI_refl / total_E;
        for (Indirect& li : out)
            li.E *= scale_E;
    }
}

const xr_vector<CLight_R5::Indirect>& CLight_R5::gi_resolve_indirect(u32 slot) const
{
    VERIFY(slot < INDIRECT_SLOTS);
    const int photons = ps_r2_ls_flags.test(R2FLAG_GI) ? ps_r2_GI_photons : 0;
    //	A live r2_gi_photons edit invalidates every slot at once (R4 regenerates per light, not per set).
    if (m_indirect_photon_budget != photons)
    {
        m_indirect_photon_budget = photons;
        m_indirect_built = 0;
    }
    const u32 bit = 1u << slot;
    if (0 == (m_indirect_built & bit))
    {
        gi_generate(slot);
        m_indirect_built |= bit;
    }
    return m_indirect[slot];
}

//	CRenderTarget::accum_reflected(light*) (r4_rendertarget_accum_reflected.cpp): the draw for ONE
//	already-generated sample. posWS/dirWS/color/range are LIGEN's fields at the point R4 calls
//	accum_reflected(&LIGEN); r5_render_indirect computes them the same way as R4's render_indirect.
static void r5_accum_reflected(const Fmatrix& inv_view, u32 width, u32 height, const Fvector& posWS,
                               const Fvector& dirWS, const Fvector& color, float range, u32& n_gi_reflected)
{
    if (VK_NULL_HANDLE == g_accum_reflected.ps)
        return;

    Fvector posVS, dirVS;
    Device.mView.transform_tiny(posVS, posWS);
    Device.mView.transform_dir(dirVS, dirWS);
    dirVS.normalize();
    if (posVS.z + range < 0.f)
        return;

    Irect rect{};
    const BOOL have_rect = r5_light_scissor(posVS, range, width, height, rect);
    if (have_rect)
    {
        if (rect.x2 <= rect.x1 || rect.y2 <= rect.y1)
            return;
        RCache.set_Scissor(&rect, "r5_light_scissor(reflected)");
    }
    else
        RCache.set_Scissor(nullptr, "r5_light_scissor(reflected,none)");

    // Near-plane intersection selects the R4 volume face winding.
    Fvector4 plane;
    plane.set(-(Device.mFullTransform._14 + Device.mFullTransform._13),
              -(Device.mFullTransform._24 + Device.mFullTransform._23),
              -(Device.mFullTransform._34 + Device.mFullTransform._33),
              -(Device.mFullTransform._44 + Device.mFullTransform._43));
    plane.mul(-1.f / _sqrt(_sqr(plane.x) + _sqr(plane.y) + _sqr(plane.z)));
    const BOOL near_intersect =
        (plane.x * posWS.x + plane.y * posWS.y + plane.z * posWS.z + plane.w - range) <= 0.f;

    R5LightConstNames& N = RImplementation.Target->m_const_names;
    r5_set_pass(g_accum_reflected.state, g_accum_reflected.ps, g_accum_reflected.dbg,
                &g_accum_reflected.table, g_accum_reflected.tex[0]);
    r5_set_accum_recon_constants(inv_view);
    r5_accum_set_corpus_constants();
    RCache.set_c(N.Ldynamic_pos, posVS.x, posVS.y, posVS.z, 1.f / (range * range));
    RCache.set_c(N.Ldynamic_color, color.x, color.y, color.z, u_diffuse2s(color.x, color.y, color.z));
    RCache.set_c(N.direction, dirVS.x, dirVS.y, dirVS.z, 0.f);

    //	A full sphere is invariant under the basis rotation: no roll reference, so the fallback is taken on purpose.
    const Fvector axis = {0.f, 0.f, 1.f};
    const Fvector no_roll = {0.f, 0.f, 0.f};
    Fmatrix volume;
    r5_light_volume_xform(posWS, axis, no_roll, range, 0.f, R5_LV_SPHERE, volume);
    r5_accum_set_volume_xform(volume);
    RCache.set_CullMode(near_intersect ? CULL_CW : CULL_CCW);
    //	R4's gate for this pass, not the containment helper's: admit every pixel the base pass
    //	marked as a surface (bit 0 set, stencil >= 1) and reject sky (0). It must be LESSEQUAL
    //	against 0x01, not EQUAL against a marker: a receiver may already hold an earlier light's
    //	marker and still owes this indirect sample its term. Write mask 0x00: the pass reads the
    //	stencil and never writes it. Left programmed on exit, as R4 does; the next pass's
    //	set_States reseeds the whole stencil program from its own state block.
    RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, 0x01, 0xff, 0x00);
    r5_accum_draw_volume(g_accum_reflected, R5_LV_SPHERE);
    ++n_gi_reflected;
}

//	CRender::render_indirect(light*), the per-sample consumer. R4 calls it once per light it
//	ACCUMULATES, and a shadowed point light accumulates as six OMNIPART children, so it runs once
//	per admitted face with that face's own set (see the caller).
static void r5_render_indirect(CLight_R5* L, u32 slot, const Fmatrix& inv_view, u32 width,
                               u32 height, u32& n_gi_reflected)
{
    if (!ps_r2_ls_flags.test(R2FLAG_GI))
        return;

    const xr_vector<CLight_R5::Indirect>& samples = L->gi_resolve_indirect(slot);
    if (samples.empty())
        return;

    const Fcolor& Lclr = L->get_color();
    const float LE = Lclr.intensity();
    for (const CLight_R5::Indirect& LI : samples)
    {
        const float LIE = LE * LI.E;
        if (LIE < ps_r2_GI_clip)
            continue;

        Fvector T;
        T.set(Lclr.r, Lclr.g, Lclr.b).mul(LI.E);

        //	R4's linear-falloff pseudo-range (lights_render.cpp: "approximate energy by linear
        //	falloff Emax/(1+x) = Emin"): x = (Emax-Emin)/Emin.
        const float Emax = LIE;
        const float Emin = 1.f / 255.f;
        const float x = (Emax - Emin) / Emin;
        if (x < 0.1f)
            continue;

        r5_accum_reflected(inv_view, width, height, LI.P, LI.D, T, x, n_gi_reflected);
    }
}

//	Per-frame setup of phase_accumulate's light loop: the camera-derived values the per-light
//	routines read, and the frame-scoped counters other translation units own.
static void r5_accum_frame_begin(R5AccumFrame& af)
{
    //	Device.mView/mProject read here are the bytes R4 reads at its accum entry (accum_spot /
    //	accum_point / accum_reflected, `RCache.set_xform_view(Device.mView)`): both renderers read them
    //	after CCameraManager::ApplyDevice and device.cpp's once-per-frame Matrices block, and nothing
    //	writes Device.mView again during the frame's render phases. There is no camera-frame split between
    //	scene and lights. Per-light view-space transforms (posVS/dirVS) use Device.mView directly; the
    //	spot/point cookie and shadow projection (build_spot_xform) comes from the LIGHT's live
    //	position/direction, never Device.mView, as R4's always-current unshadowed arm does.
    //	c_proj/m_inv_view are TABLE-RELATIVE constants: RCache.set_c resolves the name
    //	against whichever ctable is CURRENTLY BOUND and otherwise no-ops or writes a foreign table.
    //	No accumulation table is bound yet here, so an upload would stage into whatever table the
    //	previous frame's last r5_set_pass left bound. r5_set_accum_recon_constants uploads both from
    //	the local computed below, after each of the loop's own r5_set_pass calls (as R4:
    //	RCache.set_Element binds the table first, per-light constants follow). Device.mView does not
    //	change across the loop, so one inverse is correct for every light.
    af.inv_view.invert(Device.mView);
    //	Camera frustum the six-face loop tests each point-light face's wedge box against
    //	(CRender::point_face_camera_culled). Built from the current frame's Device.mFullTransform (the
    //	matrix r5_accum_set_volume_xform projects every wedge hull with), not the once-per-frame
    //	ViewBase, with LRTB + far and NO near plane so a light straddling or behind the camera never pops.
    af.point_cull_cam.CreateFromMatrix(Device.mFullTransform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
    //	There is no ranking or single-owner pre-pass for the shadow maps: every shadowing spot and
    //	point light gets its own fresh render this frame (spots into tiles of the rt_spot_smap atlas,
    //	points into rt_point_smap[6] reused serially per light), so there is nothing to rank, grant or
    //	evict. The collect pass's n_behind/n_offscreen culls gate every light before it reaches the
    //	shadow render.
    static u32 rank_census_logged = 0;
    af.rank_census = RenderDebug::Enabled() && RenderDebug::Throttled(rank_census_logged, 5000);
    af.clears_before_loop = RenderScopeVK.ColorClearOpens();
    af.fog_env =
        (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
            ? g_pGamePersistent->Environment().CurrentEnv
            : nullptr;
    af.full_detail = r5_full_detail_latch();
    //	The five-branch census (r5_sectors.cpp) is frame-scoped like the counters above but lives in
    //	another translation unit, so it is reset here explicitly.
    g_sector_admission_trivial = 0;
    g_sector_admission_seed_unresolved = 0;
    g_sector_admission_walk_empty = 0;
    g_sector_admission_visible = 0;
    g_sector_admission_not_visible = 0;
}

//	The light-admission gates ahead of any per-light work: R4's progressive-LOD drop, its
//	sector-visibility term, its fog-distance reject and its full-detail range. false drops the light.
static bool r5_accum_admit_light(R5AccumFrame& af, CLight_R5* L)
{
    //	R4's admission gate (r__dsgraph_render.cpp, `L->get_LOD() > ps_r2_shadow_lod_min &&
    //	L->has_light_visible_from_sectors(*this)`) drops a rejected light from RImplementation.Lights
    //	ENTIRELY, before it is classified shadowed/unshadowed: it casts no shadow AND adds no
    //	unshadowed light (see is_shadowing() in r5_light.h). This block is the get_LOD() half; the
    //	sector half is CRender::light_visible_from_sectors below, counted separately.
    //	get_LOD() returns 1.f for a non-shadow-casting light (r5_light.h, as R4's light::get_LOD) and
    //	ps_r2_shadow_lod_min is in [0,1] (default 0.02), so this test can only reject a light with its
    //	own shadow flag set, as R4. It reads get_shadow(), not is_shadowing(): is_shadowing() also
    //	folds g_r5_noshadows, but R4's -noshadows/-r4_dev suppression clears flags.bShadow on every
    //	light it adds (CLight_DB::add_light), making get_LOD() return 1, so this gate is a no-op
    //	under -noshadows too. Folding g_r5_noshadows into the term keeps that no-op instead of
    //	dropping lights R4 would not.
    if (L->get_shadow() && !g_r5_noshadows && L->get_LOD() <= ps_r2_shadow_lod_min)
    {
        ++af.n_lod_dropped;
        return false;
    }

    //	R4's has_light_visible_from_sectors half of the same admission line, ported as
    //	CRender::light_visible_from_sectors (r5_sectors.cpp; see its fail-open rules).
    if (!RImplementation.light_visible_from_sectors(L))
    {
        ++af.n_sector_rejected;
        return false;
    }
    ++af.n_sector_admitted;

    //	R4's fog-distance reject (Light_DB.cpp add_light), metered from this light's registration-
    //	sphere centre as that gate is: a cone's enclosing sphere can sit a whole radius down the beam
    //	from the light, so metering from the raw position rejects a spot dozens of metres too early
    //	or too late.
    if (!af.fog_env)
    {
        ++af.n_fog_rejected;
        ++af.n_fog_env_null;
        return false;
    }
    {
        Fvector fog_sphere_P;
        float fog_sphere_R;
        L->registration_sphere(fog_sphere_P, fog_sphere_R);
        const float fog_dist_sq = Device.vCameraPosition.distance_to_sqr(fog_sphere_P);
        ++af.n_fog_candidates;
        //	Farthest candidate the gate SAW, admitted or not, so a zero rejection count can be told
        //	apart from a gate that never fires (a farthest light well inside fog_distance proves
        //	nothing about the comparison).
        if (fog_dist_sq > af.f_fog_farthest_sq)
            af.f_fog_farthest_sq = fog_dist_sq;
        if (fog_dist_sq > _sqr(af.fog_env->fog_distance))
        {
            ++af.n_fog_rejected;
            return false;
        }
        if (r5_full_detail_reject_light(af.full_detail, L, fog_sphere_P, fog_sphere_R))
        {
            ++af.n_detail_rejected;
            return false;
        }
    }
    return true;
}

//	View-space placement of one light and its screen bound: the coarse behind-camera
//	reject and the scissor rect. false drops the light (counted in af).
bool CRenderTarget::accum_light_bounds(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	Transform position and direction into view space, exactly
    //	as R4 does in accum_point (r4_rendertarget_accum_point.cpp)
    //	and accum_spot. The shader works in view-space coordinates.
    Device.mView.transform_tiny(al.posVS, L->get_position());
    const float effectiveRange = L->get_range() * 0.95f;
    al.invRangeSq = 1.f / (effectiveRange * effectiveRange);

    //	Widest and nearest light of the frame, for the census. A light that floods the screen has an
    //	enormous range (att = saturate(1 - distSq*invRangeSq) never falls off) or, for a spot, a cone
    //	wide enough that cone_falloff saturates; the counters only say a light was DRAWN. Tracked here
    //	because both values are in hand before any reject runs.
    if (effectiveRange > af.dbg_widest_range)
    {
        af.dbg_widest_range = effectiveRange;
        af.dbg_widest_spot = (al.is_spot);
        af.dbg_widest_cone = L->get_cone();
    }
    //	The torch rides the camera, so 'nearest' finds it without identifying it.
    const float dbg_d = al.posVS.magnitude();
    if (dbg_d < af.dbg_nearest_dist)
    {
        af.dbg_nearest_dist = dbg_d;
        af.dbg_nearest_range = effectiveRange;
        af.dbg_nearest_spot = (al.is_spot);
        af.dbg_nearest_cone = L->get_cone();
    }

    //	Is the light sphere visible at all? If its centre is behind the camera and farther than its
    //	radius, no pixel is lit. A coarse reject (the shader still range-checks every fragment) that
    //	catches most offscreen lights cheaply; R5 has no equivalent of R4's dsgraph Bounds check (r4.h).
    if (al.posVS.z + effectiveRange < 0.f)
    {
        ++af.n_behind;
        return false;
    }

    //	Bound the draw to the light's screen rect. R4 gets this from a stencil volume; here one
    //	dynamic-state call gives the same saving (the scissor is dynamic on every pipeline). An empty
    //	rect means the sphere projected to nothing on screen: the fine half of the coarse z-reject.
    //	`rect` is zero-initialised and `have_rect` records whether r5_light_scissor populated it: it
    //	leaves `rect` unwritten on its early returns (eye inside the sphere, silhouette crossing the
    //	near plane, an unbounded axis). Downstream reads (the smap-walk and vol-spot RT restores)
    //	must test have_rect, not the rect's fields, which on an unwritten rect hold stale stack
    //	memory that decodes as plausible small floats; whether it happened to pass would decide if
    //	the next draw got vkCmdSetScissor'd with float bits reinterpreted as a device-pixel rect.
    //	The headlamp (get_is_playerlight()) is usually closest to the eye and so the likeliest to
    //	take the eye-inside-sphere early-out, making the symptom state-dependent.
    al.have_rect = r5_light_scissor(al.posVS, effectiveRange, m_width, m_height, al.rect);
    if (al.have_rect)
    {
        if (al.rect.x2 <= al.rect.x1 || al.rect.y2 <= al.rect.y1)
        {
            ++af.n_offscreen;
            return false;
        }
        RCache.set_Scissor(&al.rect, "r5_light_scissor");
        ++af.n_bounded;
    }
    else
        RCache.set_Scissor(nullptr, "r5_light_scissor(none)");
    return true;
}

//	Collect-pass half of a spot light's shadow: whether it takes an atlas tile, the occlusion gate
//	and the tile size. false drops the light for this frame. Runs exactly once per light per
//	frame, because r5_compute_smap_size carries R4's size hysteresis on the light.
bool CRenderTarget::accum_spot_plan(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	Every shadowing spot renders (no slot-ranking gate), so a spot can never lose its map and
    //	have its volumetric beam appear and vanish with what else is in view.
    if (L->is_shadowing() && !r5_rt_has_image(rt_spot_smap))
        Debug.do_exit("VK: required spot shadow map is unavailable.");
    al.atlas_candidate = (m_spot_smap_ok && L->is_shadowing()) ? TRUE : FALSE;
    if (!al.atlas_candidate)
        return true;
    //	Occlusion gate: a shadowed spot whose stored occlusion verdict is not visible renders neither
    //	its shadow map, its accumulation nor its volumetric cone (R4 drops it from v_shadowed), one
    //	step before the zero-caster admission so no caster walk is spent. phase_occq keeps querying
    //	this spot, which is how it un-hides.
    if (!RImplementation.light_occq_visible(L, 0))
    {
        ++af.n_spot_dropped_occluded;
        return false;
    }
    //	R4's optimize_smap_size reads the light's spatial sphere, which for a spot is the cone's
    //	minimal enclosing sphere (spatial_move's SPOT arm), not its position/range.
    Fvector reg_P;
    float reg_R;
    L->registration_sphere(reg_P, reg_R);
    al.tile.size = r5_compute_smap_size(L, reg_P, reg_R, L->get_direction(), L->get_cone(), 0);
    return true;
}

//	Depth pass of one planned spot light into its atlas tile. Runs between phase_spot_atlas_begin
//	and the pack's accumulator restore; it sets al.shadowed, light_vp, spot_transluent and the
//	caster-admission signal the accumulate step reads.
void CRenderTarget::accum_spot_shadow_render(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    u32 c = 0, d = 0;
    BOOL any_casters = FALSE, transluent = FALSE;
    //	This light's render-order ordinal, 0-based, captured BEFORE n_smap_rendered's increment:
    //	the key of every per-light number here. All -vkdebug-gated, so a release frame pays none of
    //	it (not even the QPC/ring reads).
    const u32 census_slot = af.n_smap_rendered;
    u64 census_t0 = 0, census_ring0 = 0;
    if (RenderDebug::Enabled())
    {
        census_t0 = CPU::QPC();
        census_ring0 = u64(ConstantRingVK.cursor);
    }
    RImplementation.render_spot_smap(L, al.tile, al.light_vp, c, d, any_casters, transluent);
    al.spot_transluent = transluent;
    al.smap_any_casters = any_casters;
    af.n_smap_considered += c;
    af.n_smap_draws += d;
    al.shadowed = TRUE;
    al.shadowed_site = "smap_rendered";
    ++af.n_smap_rendered;
    if (af.rank_census)
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK spot rank: L=%p pos=(%.1f,%.1f,%.1f) vol=%d RENDERED (uncapped)",
                    L, VPUSH(L->get_position()), L->get_volumetric() ? 1 : 0);

    //	This slot's row. The static/dynamic/detail figures come from the g_spot_smap_* externs, which
    //	render_spot_smap resets and refills every call, so they are THIS light's breakdown, not a
    //	running total.
    if (RenderDebug::Enabled() && census_slot < R5_SPOT_SMAP_CENSUS_ROWS)
    {
        R5_SpotSmapSlotCensus& census = af.spot_smap_census[census_slot];
        census.cpu_ticks = CPU::QPC() - census_t0;
        census.ring_bytes = u64(ConstantRingVK.cursor) - census_ring0;
        census.pack = al.pack;
        census.tile_x = al.tile.x;
        census.tile_y = al.tile.y;
        census.tile_size = al.tile.size;
        census.static_considered = g_spot_smap_static_considered;
        census.static_draws = g_spot_smap_static_draws;
        census.static_ssa_rejected = g_spot_smap_static_ssa_rejected;
        census.dynamic_considered = g_spot_smap_dynamic_considered;
        census.dynamic_draws = g_spot_smap_dynamic_draws;
        census.detail_ran = g_spot_smap_detail_ran ? TRUE : FALSE;
    }
}

//	Admission, as R4 (xrRender/lights_render.cpp; see render_spot_smap): a shadowed light
//	whose capture (static OR dynamic, grass/detail excluded, since R4 decides admission
//	BEFORE its grass draw) came back genuinely empty is never pushed into L_spot_s, never
//	reaches accum_spot() that frame, and is dropped rather than accumulated unshadowed. The
//	volumetric exception is R4's else-if: a light that draws a cone still joins L_spot_s (and
//	marches it) with zero casters, so it falls through to the normal shadowed path
//	with its empty (cleared-to-far) tile. render_spot_smap's map never self-truncates, so
//	`shadowed` already reflects a complete capture when this gate runs. false drops the light.
static bool r5_spot_shadow_admit(R5AccumFrame& af, const R5AccumLight& al, CLight_R5* L)
{
    if (!al.smap_any_casters && !L->draws_volumetric_cone())
    {
        ++af.n_dropped_zero_caster;
        ++af.n_spot_dropped_no_casters;
        return false;
    }
    return true;
}

//	Per-light cookie episode record, keyed on the light and emitted only when THAT light's episode
//	tuple changes, so a steady beam costs one line per transition and no light is shadowed out by a
//	neighbour's record.
//
//	bound: which surface reached s_lmap on this draw: 'surface' for lmap_source, 'white_standin' for
//	  r5_white_texture(). cookie names the asset lmap_source resolved to, which is the DEFAULT cookie
//	  whenever this light's own is not resident, so cookie and requested=custom can disagree.
//	surface_source: the PROVENANCE of those bytes as recorded by the loader itself (vkSH_Texture.cpp
//	  stores it on the created image through VK_TextureRegistry::SetSourceProvenance), never
//	  re-derived here: the renderer's white-stand-in decision is a different claim from the loader's
//	  file substitution. 'requested_asset': the bytes came from the cookie name this light asked for.
//	  'loader_standin': the loader read a file of its own choosing (the editor's red-text
//	  not-existing texture, or a neutral dummy bump). 'unknown': nothing to ask; on a white_standin
//	  frame that is structural (no surface bound, so no provenance record), and it also covers a bound
//	  surface no file resolution produced.
//	first_standin_bind / first_requested_asset_bind: Device.dwFrame of this light's FIRST observation
//	  of each bind kind, 'n/a' until it happens. Frame stamps that date a transition, not counters.
//	pass: the element selected for this light, which decides whether s_lmap is sampled with a shadow
//	  term at all.
void CRenderTarget::accum_spot_cookie_census(CLight_R5* L, const ref_texture& lmap_source, bool lmap_bound,
                                             bool has_custom_texture, const R5AccumPass& pass,
                                             BOOL shadowed, LPCSTR shadowed_site)
{
    struct R5CookieEpisode
    {
        u32 last_seen = 0;
        u32 first_standin = 0;
        u32 first_asset = 0;
        LPCSTR pass = nullptr;      // nullptr == nothing recorded yet
        LPCSTR requested = nullptr; // shared_str body of the requested cookie name
        bool standin = false;
        //	Last observed value of the accumulate site's `shadowed`, of every input it derives from,
        //	and of the site that produced it: the PREVIOUS half of the flip record's
        //	previous->current pairs. Lifetime is the R5_COOKIE_EPISODE_STALE sweep below, which erases
        //	a dead light's row with the rest of its episode. shadowed_valid false == nothing observed
        //	yet (a first sighting is not a flip).
        bool shadowed = false;
        bool shadowed_valid = false;
        LPCSTR shadowed_site = nullptr; // nullptr == nothing recorded yet
        bool gate_shadow = false;
        bool gate_noshadows = false;
        bool gate_smap_ok = false;
        float gate_lod = 0.f;
        float gate_lod_min = 0.f;
    };
    //	Render-thread only, like every census in this file. Entries are dropped once a light has been
    //	absent for R5_COOKIE_EPISODE_STALE frames, so a level change cannot leave one row per light of
    //	every level ever loaded; the sweep runs only when a new light is inserted.
    static const u32 R5_COOKIE_EPISODE_STALE = 600;
    static xr_map<const CLight_R5*, R5CookieEpisode> s_cookie_episodes;
    const bool standin = !lmap_bound;
    //	shared_str dedups by content, so this pointer identifies WHICH asset the light asked for: a
    //	light swapped from one custom cookie to another is a transition, and comparing a
    //	custom/default flag would miss it.
    LPCSTR requested = lmap_source ? lmap_source->cName.c_str() : "none";
    auto found = s_cookie_episodes.find(L);
    if (found == s_cookie_episodes.end())
    {
        for (auto it = s_cookie_episodes.begin(); it != s_cookie_episodes.end();)
        {
            if (it->second.last_seen + R5_COOKIE_EPISODE_STALE < Device.dwFrame)
                it = s_cookie_episodes.erase(it);
            else
                ++it;
        }
        found = s_cookie_episodes.insert(std::make_pair((const CLight_R5*)L, R5CookieEpisode())).first;
    }
    R5CookieEpisode& ep = found->second;
    ep.last_seen = Device.dwFrame;
    if (standin)
    {
        if (!ep.first_standin)
            ep.first_standin = Device.dwFrame;
    }
    else if (!ep.first_asset)
        ep.first_asset = Device.dwFrame;
    if (!ep.pass || ep.pass != pass.dbg || ep.standin != standin ||
        ep.requested != requested)
    {
        ep.pass = pass.dbg;
        ep.standin = standin;
        ep.requested = requested;
        string32 first_standin_txt, first_asset_txt;
        if (ep.first_standin)
            xr_sprintf(first_standin_txt, sizeof(first_standin_txt), "%u", ep.first_standin);
        else
            xr_strcpy(first_standin_txt, "n/a");
        if (ep.first_asset)
            xr_sprintf(first_asset_txt, sizeof(first_asset_txt), "%u", ep.first_asset);
        else
            xr_strcpy(first_asset_txt, "n/a");
        //	Resolved only on an emitted line, off the surface lmap_bound already proved, so a steady
        //	beam pays nothing. The registry answers Unknown for a handle it holds no live record for,
        //	so a lookup miss cannot read as a positive provenance claim.
        LPCSTR surface_source = "unknown";
        if (lmap_bound)
        {
            switch (TexturesVK.SourceProvenance((VkImage)lmap_source->surface_get_raw()))
            {
            case VK_TextureRegistry::ESourceProvenance::RequestedAsset:
                surface_source = "requested_asset";
                break;
            case VK_TextureRegistry::ESourceProvenance::LoaderStandIn:
                surface_source = "loader_standin";
                break;
            default:
                break;
            }
        }
        RendererLog(ELogCategory::Resource,
                    standin ? ELogSeverity::Warning : ELogSeverity::Info,
                    ERendererLogVisibility::DedicatedOnly,
                    "VK spot cookie: light=%p frame=%u bound=%s surface_source=%s "
                    "cookie='%s' requested=%s pass=%s first_standin_bind=%s "
                    "first_requested_asset_bind=%s",
                    (const void*)L, Device.dwFrame,
                    standin ? "white_standin" : "surface",
                    surface_source,
                    requested,
                    has_custom_texture ? "custom" : "default",
                    pass.dbg ? pass.dbg : "n/a",
                    first_standin_txt, first_asset_txt);
    }
    //	A cookie stand-in frame and a change of accumulate element are independent causes of a
    //	one-frame artefact, and the record above reports only the first. This line names the CHANGED
    //	input, not just the flipped outcome: every term `shadowed` derives from is printed as
    //	previous->current. CLight_R5::is_shadowing() (r5_light.h) is m_shadow && !g_r5_noshadows &&
    //	get_LOD() > ps_r2_shadow_lod_min; this site ANDs it with m_spot_smap_ok and drops the light on
    //	a genuinely empty non-volumetric capture, so `shadowed` here is the FINAL value this draw used.
    //	site is the load-bearing field when the inputs do not move: several are configuration-time
    //	constants, so a flip with an unchanged input set is a change of CODE PATH, and only the site
    //	names it. pos identifies WHICH lamp (one value: get_position() returns stored_position
    //	itself, so a previous/current pair would print it twice). On change only, and only for a
    //	light that reached this site: one the caster-admission gate dropped is absent from the log that
    //	frame, not reported as flipped.
    const bool spot_shadowed = !!shadowed;
    const bool gate_shadow = !!L->get_shadow();
    const bool gate_noshadows = !!g_r5_noshadows;
    const bool gate_smap_ok = !!m_spot_smap_ok;
    const float gate_lod = L->get_LOD();
    if (ep.shadowed_valid && ep.shadowed != spot_shadowed)
        RendererLog(ELogCategory::Stats, ELogSeverity::Info,
                    ERendererLogVisibility::DedicatedOnly,
                    "VK spot shadowed flip: light=%p frame=%u shadowed=%d->%d site=%s->%s "
                    "m_shadow=%d->%d noshadows=%d->%d lod=%.4f->%.4f "
                    "lod_min=%.4f->%.4f spot_smap_ok=%d->%d pos=(%.2f,%.2f,%.2f)",
                    (const void*)L, Device.dwFrame,
                    ep.shadowed ? 1 : 0, spot_shadowed ? 1 : 0,
                    ep.shadowed_site ? ep.shadowed_site : "n/a", shadowed_site,
                    ep.gate_shadow ? 1 : 0, gate_shadow ? 1 : 0,
                    ep.gate_noshadows ? 1 : 0, gate_noshadows ? 1 : 0,
                    ep.gate_lod, gate_lod,
                    ep.gate_lod_min, ps_r2_shadow_lod_min,
                    ep.gate_smap_ok ? 1 : 0, gate_smap_ok ? 1 : 0,
                    L->get_position().x, L->get_position().y, L->get_position().z);
    ep.shadowed = spot_shadowed;
    ep.shadowed_site = shadowed_site;
    ep.gate_shadow = gate_shadow;
    ep.gate_noshadows = gate_noshadows;
    ep.gate_smap_ok = gate_smap_ok;
    ep.gate_lod = gate_lod;
    ep.gate_lod_min = ps_r2_shadow_lod_min;
    ep.shadowed_valid = true;
}

//	One spot light's accumulation: the zero-caster admission, the cookie and element pick, and
//	the cone-bounded accumulate draw. The light's tile was rendered by its pack beforehand.
//	false drops the light for this frame.
bool CRenderTarget::accum_spot_light(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    if (al.atlas_candidate && !r5_spot_shadow_admit(af, al, L))
        return false;

    //	Pick and mutate this light's texture-list slot BEFORE binding it. r5_set_pass ->
    //	RCache.set_Textures pointer-compares against the LAST bound list (vkR_Backend_Runtime.cpp) and
    //	skips the rebind when it is the same pointer; mutating a shared list's s_lmap entry AFTER that
    //	call would leave consecutive textured spots all showing the FIRST one's texture. Two lists,
    //	alternated per light, keep consecutive pairs pointer-distinct (see R5AccumPass::tex).
    //	R4's default cookie: a spot with no CUSTOM texture draws through s_accum_spot (light::
    //	set_texture("") destroys L->s_spot back to nullptr, so accum_spot falls to
    //	s_accum_spot/s_accum_point), which r4_rendertarget.cpp creates WITH a texture parameter
    //	(`s_accum_spot.create(b_accum_spot, "r2\\accum_spot_s", "lights\\lights_spot01")`). So R4 samples a
    //	projected cookie for EVERY spot, custom-textured or not; only a genuine resource failure
    //	lacks one. A file-scope ref is created on first use (released with the other textures):
    //	every spot shares the ONE default, unlike the per-light m_texture CLight_R5 owns.
    if (g_default_spot_cookie_dirty)
    {
        g_default_spot_cookie.create("lights\\lights_spot01");
        g_default_spot_cookie_dirty = false;
    }
    //	Cookie source: this light's own cookie when it has one, else the default above. R4's bind
    //	path waits for the load (SH_Texture.h wait_for_loading), which is unacceptable mid-accumulate
    //	here, and R4 never substitutes one light's cookie for another's, so a custom cookie not yet
    //	resident falls to white, the multiplicative identity for the mounted USE_LMAP fetch, leaving
    //	the beam shaped by the du_cone volume alone. Eager creation in CLight_R5::set_texture keeps
    //	that frame from arising; this is the floor. Binding the unresident ref itself must never
    //	happen: it reaches the 1x1 transparent-black fallback SRV (vkDraw.cpp descriptor path), which
    //	multiplies the whole [0,1] cookie window to zero, a straight-edged dark quad no shadow bias
    //	can lift, sitting inside the omni-lit pool.
    //	Read the cookie pointer once so a concurrent set_texture cannot clear it between the test and use.
    CTexture* const cookie = L->get_texture()._get();
    const bool has_custom_texture = cookie != nullptr;
    const ref_texture lmap_source = has_custom_texture ? ref_texture(cookie, true) : g_default_spot_cookie;
    const bool lmap_bound = lmap_source && lmap_source->surface_get_for_bind();
    //	R4 samples the projected cookie for EVERY textured spot, shadowed AND unshadowed: the deployed
    //	accum_spot_unshadowed.ps is '#define USE_LMAP' + accum_base.ps (no USE_SHADOW), and R4's CPU
    //	side aliases m_Shadow=m_Lmap for its unshadowed arm (r4_rendertarget_accum_spot.cpp), which
    //	rebuilds both matrices from the light's live transform every draw, so 'm_shadow' always carries
    //	a valid, CURRENT lightmap projection. has_custom_texture/lmap_source do not require 'shadowed',
    //	so a light that reaches here with shadowed FALSE (not shadowing this frame, or dropped by the
    //	caster-admission gate) has no valid light_vp from render_spot_smap's out-param: build one from
    //	the light's CURRENT transform so the cookie UV is never garbage. Gated on lmap_bound so an
    //	untextured-and-defaultless or unresident-texture spot never pays for an unused transform.
    if (lmap_bound && !al.shadowed)
    {
        CFrustum unused_frustum;
        RImplementation.build_spot_xform(L, al.light_vp, unused_frustum);
    }
    //	The mounted element R4 would select: SE_L_TRANSLUENT first (spot's R4 shader is identical to
    //	SE_L_FULLSIZE's, see g_accum_sp_shadowed), then FULLSIZE for a tile that is the whole atlas
    //	(`L->X.S.size == o.smapsize`) and NORMAL for any smaller tile. A translucent light therefore
    //	reads its cookie through the tile-relative m_shadow, exactly as R4 does.
    const bool spot_fullsize = al.tile.size == RImplementation.o.smapsize;
    R5AccumPass& pass = !al.shadowed                            ? g_accum_sp_unshadowed
                        : (al.spot_transluent || spot_fullsize) ? g_accum_sp_shadowed
                                                                : g_accum_sp_normal;
    STextureList* sp_tex = pass.tex[pass.cur];
    pass.cur ^= 1;
    //	s_lmap: the projected cookie, read unconditionally by both mounted spot elements (USE_LMAP).
    //	An unresident cookie lands on white, not on the rt_Position placeholder accum_init binds (see
    //	r5_white_texture).
    if (R5_ACCUM_NO_SLOT != pass.slot_lmap)
    {
        for (auto& kv : *sp_tex)
        {
            if (kv.first != pass.slot_lmap)
                continue;
            kv.second = lmap_bound ? lmap_source : r5_white_texture();
            break;
        }
    }
    if (RenderDebug::Enabled())
        accum_spot_cookie_census(L, lmap_source, lmap_bound, has_custom_texture, pass, al.shadowed, al.shadowed_site);
    //	No per-light s_smap rebind: rt_spot_smap is the one atlas, bound once at accum_init.
    //	R4's world/view/project triple for this light's cone, then draw_volume's SPOT arm. The light's
    //	roll goes in so the hull and the shadow projection share one basis (a cone lit through a
    //	rolled cookie must be rolled the same way). Built ahead of the element bind so R4's stencil
    //	volume mask can draw this same cone first through its own pass and table; the accumulate draw
    //	below is admitted only where that mask left this light's marker.
    Fmatrix volume;
    r5_light_volume_xform(L->get_position(), L->get_direction(), L->get_right(),
                          L->get_range(), L->get_cone(), R5_LV_CONE, volume);
    const u32 marker = r5_accum_mask_volume(m_light_marker,
                                            al.have_rect ? &al.rect : nullptr,
                                            volume, R5_LV_CONE);
    r5_set_pass(pass.state, pass.ps, pass.dbg, &pass.table, sp_tex);
    r5_set_accum_recon_constants(af.inv_view);
    r5_accum_set_corpus_constants();
    RCache.set_c(m_const_names.Ldynamic_pos, al.posVS.x, al.posVS.y, al.posVS.z, al.invRangeSq);
    const Fcolor& clr = L->get_color();
    //	R4's distance-fade colour multiply (r4_rendertarget_accum_spot.cpp: `L_clr.mul(L->get_LOD())`),
    //	applied before the specular drive is derived, as R4 computes L_spec from the ALREADY-faded
    //	L_clr.
    const float lod = L->get_LOD();
    const float fr = clr.r * lod, fg = clr.g * lod, fb = clr.b * lod;
    //	R4's Ldynamic_color.w, u_diffuse2s of this light's colour, still load-bearing in the mounted
    //	closure: every calc_rough variant builds its exponent as
    //	roughpow = 0.5 / max(0.001, 1 - Ldynamic_color.w).
    RCache.set_c(m_const_names.Ldynamic_color, fr, fg, fb, u_diffuse2s(fr, fg, fb));
    //	Ldynamic_dir/Ldynamic_cone are not uploaded: accum_base.ps has no cone term. A spot's cone is
    //	the du_cone volume the rasterizer bounds this draw to, times the projected cookie, as in R4.
    //	Local-light SSFX SSS consumer, R4's light::sss_id (blender_light_spot.cpp binds the atlas this
    //	slot selects into); -1 when the producer assigned this light none.
    RCache.set_c(m_const_names.sss_id, r5_accum_sss_id(L));
    //	m_shadow (this tile's inset compare) and m_lmap (R4's configured atlas size, full range, no
    //	inset) are separate reflected entries; a mounted body under USE_LMAPXFORM reads both.
    //	Unshadowed element: R4 aliases m_Shadow=m_Lmap because that light's atlas slot was never
    //	populated for a real compare, so the full-range cookie matrix stands in for both names. The
    //	shadowed element keeps the real inset compare.
    {
        const float spot_atlas = float(RImplementation.o.smapsize);
        Fmatrix basis;
        basis.mul(al.light_vp, af.inv_view);
        Fmatrix m_lmap;
        r5_accum_lmap_xform(basis, spot_atlas, m_lmap);
        Fmatrix m_shadow = m_lmap;
        if (al.shadowed)
            r5_accum_shadow_xform(basis, spot_atlas, al.tile, m_shadow);
        RCache.set_c(m_const_names.m_shadow, m_shadow);
        RCache.set_ca(m_const_names.m_lmap, 0, m_lmap._11, m_lmap._21, m_lmap._31, m_lmap._41);
        RCache.set_ca(m_const_names.m_lmap, 1, m_lmap._12, m_lmap._22, m_lmap._32, m_lmap._42);
    }
    r5_accum_set_volume_xform(volume);
    r5_accum_draw_volume(pass, R5_LV_CONE, marker);
    ++af.n_spot;
    return true;
}

//	Shadow-map half of a point light's accumulation: the six-face caster walk, with the
//	camera and occlusion culls, and the per-face admission. Records its outcome in al.
void CRenderTarget::accum_point_shadow_walk(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    u32 point_faces_considered = 0, point_faces_drawn = 0, point_faces_culled = 0;
    //	Static-only subtotals: not the same numbers as point_faces_considered/_drawn, which fold the
    //	dynamic walk's delta in too (see the extern globals above).
    u32 point_faces_static_considered = 0, point_faces_static_draws = 0;
    //	Per-face SSA-discard reject subtotal, summed the same way.
    u32 point_faces_static_ssa_rejected = 0;
    //	Census: how many of this light's six faces landed in each of the four fixed bucket sizes
    //	(g_r5_smap_bucket_sizes/r5_smap_bucket_index), read from the ACTUAL bound target's dwWidth right
    //	after each face's ensure_point_smap_size call, so a hysteresis-held size reads as its real
    //	physical bucket.
    u32 point_bucket_hist[4] = {0, 0, 0, 0};
    //	Faces that issued a grass/detail draw for this light, summed from g_point_smap_detail_ran in
    //	the per-face loop.
    u32 point_faces_detail_drawn = 0;
    //	Opened at the first face that draws: a light whose faces are all culled or gated times nothing.
    std::optional<R5PhaseScope> gpu_phase;
    //	No scissor during the shadow walk, as for spot: it is a light-space depth pass over the whole
    //	target.
    RCache.set_Scissor(nullptr, "r5_light_scissor(point smap walk)");
    //	HUD lights are never camera-culled: their position is only valid inside their bracket. The
    //	bound holds a volumetric light's slices as well (point_face_camera_culled).
    const bool cull_eligible = !L->get_hud_mode();
    u32 point_faces_cam_culled = 0, point_faces_failed = 0;
    //	Faces the occlusion gate skipped, kept apart from point_faces_cam_culled so the camera-cull
    //	census keeps its meaning; the all-skipped verdict sums both.
    u32 point_faces_gated = 0;
    for (u32 f = 0; f < 6; ++f)
    {
        u32 c = 0, d = 0;
        BOOL any_casters = FALSE, transluent = FALSE;
        if (cull_eligible)
        {
            if (RImplementation.point_face_camera_culled(L, f, af.point_cull_cam))
            {
                //	Not submitted at all: no target bound, no scope opened, no caster walk.
                //	face_rendered[f] stays FALSE, so the accumulate and volumetric loops skip this face as
                //	any unrendered one, and the per-light census counts it in point_faces_culled.
                al.face_cam_culled[f] = TRUE;
                ++point_faces_cam_culled;
                ++point_faces_culled;
                continue;
            }
        }
        //	Occlusion gate: a face whose stored occlusion verdict is not visible is treated EXACTLY like
        //	the camera-culled face above (same flags and counters), so the accumulate loop, the GI
        //	per-face list, the volumetric loop and the all-skipped verdict see an unrendered, unfailed
        //	face (never `failed`, which would route an all-hidden light to the unshadowed degrade
        //	draw). Checked AFTER the camera cull so a camera-culled face is not also counted as gated.
        //	phase_occq keeps querying this face, which is how it un-hides.
        if (!RImplementation.light_occq_visible(L, f))
        {
            al.face_cam_culled[f] = TRUE;
            ++point_faces_gated;
            ++point_faces_culled;
            continue;
        }
        if (!gpu_phase)
            gpu_phase.emplace(R5P_smap_point);
        RImplementation.render_point_smap(L, f, al.face_xform[f], c, d, al.face_rendered[f], any_casters,
                                          transluent);
        al.face_transluent[f] = transluent;
        //	face_rendered says only that the capture ran, whatever it drew. A culled or gated face never
        //	gets here, so FALSE means the capture failed. Whether the face is accumulated also depends on
        //	face_admitted, set below: a face with no casters is dropped unless the light has a volumetric
        //	cone.
        if (!al.face_rendered[f])
        {
            ++point_faces_culled;
            ++point_faces_failed;
        }
        point_faces_considered += c;
        point_faces_drawn += d;
        point_faces_static_considered += g_point_smap_static_considered;
        point_faces_static_draws += g_point_smap_static_draws;
        point_faces_static_ssa_rejected += g_point_smap_static_ssa_rejected;
        //	Bucket histogram, only when this face's render_point_smap call actually ran
        //	(face_rendered[f]), as the static/dynamic subtotals above implicitly rely on: an early-out
        //	call leaves ensure_point_smap_size uncalled, so rt_point_smap[f]->dwWidth would read last
        //	frame's bucket.
        if (al.face_rendered[f] && rt_point_smap[f])
            ++point_bucket_hist[r5_smap_bucket_index(rt_point_smap[f]->dwWidth)];
        //	This face's detail-draw signal, captured right after render_point_smap before the next
        //	face's call overwrites the global.
        if (g_point_smap_detail_ran)
            ++point_faces_detail_drawn;

        //	Admission: see face_admitted's declaration. A face's map never self-truncates.
        if (!any_casters && !L->draws_volumetric_cone())
        {
            al.face_admitted[f] = FALSE;
            ++af.n_dropped_zero_caster;
        }
    }
    r5_point_casters_release();

    //	render_point_smap's scope(s) replaced this one: reopened ONCE for all six faces, not per face,
    //	since nothing draws into rt_Accumulator between faces. The same load-not-clear / VS-restore /
    //	scissor-restore trio as the spot pack's reopen (see phase_accumulate), the scene depth-stencil
    //	included: every face's mask pass tests that depth and writes its marker into that stencil.
    r5_set_single_RT(rt_Accumulator->pRT, rt_Depth->pZRT, true);
    RCache.set_RT_apply();
    if (al.have_rect)
        RCache.set_Scissor(&al.rect, "r5_light_scissor(point smap restore)");

    //	Every one of the six faces was camera-culled and none failed, so nothing is left to
    //	accumulate. This is NOT the degrade case below (zero rendered faces from a budget drop or
    //	missing target, where the on-screen light owes an unshadowed draw): the whole sphere is out of
    //	view and owes nothing. With each face culled, rendered or failed, "none rendered, none failed"
    //	can only mean all six culled, so the cam_culled == 6 test is a consistency check on that
    //	arithmetic, not a second condition. Faces the occlusion gate skipped count as culled.
    if (point_faces_cam_culled + point_faces_gated == 6 && point_faces_failed == 0)
        al.point_light_all_culled = TRUE;

    if (RenderDebug::Enabled())
    {
        static u32 last_face_probe = 0;
        if (RenderDebug::Throttled(last_face_probe, 1000))
            //	Static/dynamic split mirrors the per-slot spot census line's "static %u/%u | dynamic %u/%u"
            //	format (VK smap slot); dynamic here is the delta left after the static subtotal, as
            //	g_spot_smap_dynamic_considered derives it. "ssa-rej" (g_point_smap_static_ssa_rejected) and
            //	"buckets" (how many of this light's six faces landed in each of the four physical sizes,
            //	g_r5_smap_bucket_sizes) show which term moved, without guessing from smapP alone.
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK point smap: %u/6 faces camera-culled | static %u/%u (ssa-rej %u) | dynamic %u/%u | "
                                                                                                        "total %u/%u | detail %u/6 | buckets 768:%u 1024:%u 1280:%u 1536:%u",
                        point_faces_culled, point_faces_static_considered, point_faces_static_draws,
                        point_faces_static_ssa_rejected, point_faces_considered - point_faces_static_considered,
                        point_faces_drawn - point_faces_static_draws, point_faces_considered,
                        point_faces_drawn, point_faces_detail_drawn, point_bucket_hist[0], point_bucket_hist[1],
                        point_bucket_hist[2], point_bucket_hist[3]);
    }
}

//	The six per-face wedge draws of a shadowed point light (R4's OMNIPART children), each
//	sampling its own face map.
void CRenderTarget::accum_point_faces(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L,
                                      const Fcolor& clr, const Fvector& posWS)
{
    //	R4 does not shade a shadowed point light as one sphere with a per-pixel face select:
    //	lights_render.cpp splits it into six OMNIPART sub-lights (its vis-update loop walks
    //	L->m_parent->omnipart[0..5], pushing each into LP.v_shadowed), and accum_spot draws each as
    //	du_sphere_part (r4_rendertarget_draw_volume.cpp's OMNIPART arm) with s_accum_point selected.
    //	So the wedge partition is GEOMETRY: the rasteriser never hands a pixel to a face whose hull
    //	does not cover it. No per-face mask or shadow constant is uploaded because the mounted body
    //	reads a SINGLE shadow transform and samples a SINGLE shadow map per draw, as the spot arm does.
    //	Six draws sum to one sphere's worth of light because the six hulls are disjoint; a
    //	blend-order hazard would need two DIFFERENT lights under a non-commutative op.
    for (u32 f = 0; f < 6; ++f)
    {
        //	rt_point_smap[f] is non-null whenever face_rendered[f] is set (render_point_smap sets it
        //	after its own ensure_point_smap_size), but this loop dereferences the target and reads its
        //	bound size, so the guard is stated, as in the bucket histogram above.
        if (!al.face_rendered[f] || !al.face_admitted[f] || !rt_point_smap[f])
            continue;
        //	Every admitted face is a complete capture (render_point_smap's map never self-truncates),
        //	so there is no degraded case to route through an unshadowed element.
        //	R4 SE_L_TRANSLUENT (blender_light_point.cpp) is a real, distinct mounted PS for point (see
        //	face_transluent). NORMAL/FULLSIZE stay folded into g_accum_pt_shadowed: R4 compiles the
        //	identical "accum_omni_normal_nomsaa" pass for both, so there is no slot to pick between.
        R5AccumPass& pass = al.face_transluent[f] ? g_accum_pt_transluent : g_accum_pt_shadowed;
        //	The same pointer-equality rebind trap as spot's cookie (CBackend::set_Textures early-outs
        //	on T == _T): alternate lists so each consecutive draw rebinds s_smap to ITS OWN face
        //	instead of reusing face 0's texture.
        STextureList* pt_tex = pass.tex[pass.cur];
        pass.cur ^= 1;
        //	NO_SLOT on the unshadowed element: accum_omni_unshadowed_nomsaa never samples s_smap, so
        //	there is nothing to repoint.
        if (R5_ACCUM_NO_SLOT != pass.slot_smap)
        {
            for (auto& kv : *pt_tex)
            {
                if (kv.first != pass.slot_smap)
                    continue;
                kv.second = rt_point_smap[f]->pTexture;
                break;
            }
        }
        //	This face's light volume: light::xform_calc's OMNIPART arm, oriented on the face axis R4's
        //	omnipart[f]->set_rotation feeds it. PI_DIV_2 is that line's set_cone: unread for a
        //	sphere-part hull, passed to state R4's value. The parent's roll is deliberately NOT passed:
        //	this hull is a sphere wedge about a FIXED face axis, and rolling it would twist the face
        //	away from the shadow map built for that axis. Built ahead of the element bind so R4's
        //	stencil volume mask draws this same wedge first through its own pass and table. One marker
        //	per FACE, as R4: a shadowed point light is six OMNIPART children, each accumulated by its
        //	own accum_spot call, each ending in increment_light_marker.
        Fmatrix volume;
        {
            const Fvector no_roll = {0.f, 0.f, 0.f};
            r5_light_volume_xform(posWS, r5_lv_face_axis[f], no_roll,
                                  L->get_range(), PI_DIV_2, R5_LV_SPHERE_PART, volume);
        }
        const u32 marker = r5_accum_mask_volume(m_light_marker,
                                                al.have_rect ? &al.rect : nullptr,
                                                volume, R5_LV_SPHERE_PART);
        r5_set_pass(pass.state, pass.ps_bucket[r5_smap_bucket_index(rt_point_smap[f]->dwWidth)],
                    pass.dbg, &pass.table, pt_tex);
        r5_set_accum_recon_constants(af.inv_view);
        r5_accum_set_corpus_constants();
        RCache.set_c(m_const_names.Ldynamic_pos, al.posVS.x, al.posVS.y, al.posVS.z, al.invRangeSq);
        //	This face's own distance fade. R4 evaluates get_LOD on the OMNIPART CHILD that draws this
        //	wedge, whose registration sphere is face_sphere (radius range*M_SQRT1_2, centred that far
        //	along the face axis), not the parent's position/range sphere. A child always carries
        //	set_shadow(true), so get_LOD's !bShadow short-circuit never applies to a face.
        Fvector face_sphere_P;
        float face_sphere_R;
        r5_light_spatial_sphere(R5_LV_SPHERE_PART, posWS, r5_lv_face_axis[f],
                                L->get_range(), PI_DIV_2, face_sphere_P, face_sphere_R);
        const float face_lod = CLight_R5::lod_from_sphere(face_sphere_P, face_sphere_R);
        const float ffr = clr.r * face_lod, ffg = clr.g * face_lod,
                    ffb = clr.b * face_lod;
        //	R4's Ldynamic_color.w, u_diffuse2s of the ALREADY-faded colour (R4 derives L_spec from the
        //	faded L_clr the same way): the roughpow drive every calc_rough variant reads, not an alpha
        //	specular output.
        RCache.set_c(m_const_names.Ldynamic_color, ffr, ffg, ffb, u_diffuse2s(ffr, ffg, ffb));
        //	Local-light SSFX SSS consumer (see the spot arm). Reuploaded per face like
        //	Ldynamic_pos/_color: the slot does not change, but this keeps the upload shape uniform.
        RCache.set_c(m_const_names.sss_id, r5_accum_sss_id(L));
        //	shadow.h's m_shadow for THIS face: the view -> world -> light-view -> light-projection ->
        //	texel-adjust chain of the spot arm, over this face's build_point_xform product. R4 bakes
        //	fRange/fBias into that matrix for OMNIPARTs through the same accum_spot() path, so depth
        //	bias and scale live inside r5_accum_shadow_xform. Uploaded unconditionally: set_c by name
        //	is a no-op against the unshadowed element's table, which does not carry it.
        {
            Fmatrix basis;
            basis.mul(al.face_xform[f], af.inv_view);
            Fmatrix m_shadow;
            r5_accum_shadow_xform(basis, float(rt_point_smap[f]->dwWidth),
                                  r5_whole_map_tile(rt_point_smap[f]->dwWidth), m_shadow);
            RCache.set_c(m_const_names.m_shadow, m_shadow);
            //	The filter's texel. The standard binder uploads the atlas size, right for a spot and for R4,
            //	whose faces are atlas tiles. This face is a map of its own.
            RCache.set_c(m_const_names.m_SMAP_res, float(rt_point_smap[f]->dwWidth), 0.f, 0.f, 0.f);
        }
        r5_accum_set_volume_xform(volume);
        r5_accum_draw_volume(pass, R5_LV_SPHERE_PART, marker);
        al.face_accumulated[f] = TRUE;
        if (RenderDebug::Enabled() && rt_Accumulator && RenderScopeVK.ColorView(0) != rt_Accumulator->pRT)
            ++af.n_wrong_rt;
    }
}

//	The single unshadowed sphere draw of a point light (R4's accum_point).
void CRenderTarget::accum_point_unshadowed(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L,
                                           const Fvector& posWS, float fr, float fg, float fb)
{
    //	R4's accum_point (r4_rendertarget_accum_point.cpp): ONE du_sphere draw through
    //	SE_L_UNSHADOWED. Reached when the light never shadows (the common case), there is no
    //	point-shadow target, or every face was culled or dropped this frame (the degrade guard).
    R5AccumPass& pass = g_accum_pt_unshadowed;
    //	One list, not the alternating pair of the other arms: nothing mutates this element's bindings
    //	per light (no cookie or shadow map, only the fixed G-buffer pair and the SSS atlas), so two
    //	consecutive unshadowed point lights want the same descriptor set. The mask pass drawn between
    //	two lights binds its own list, so set_Textures' pointer early-out does not fire and this
    //	costs one rebind per light; still correct, and never the trap it is for spot's cookie and
    //	point's per-face map.
    //	R4's world/view/project triple for this light's sphere (light::xform_calc's POINT arm, the
    //	plain range scale), then draw_volume's POINT arm. Axis and roll are immaterial for a full
    //	sphere (r5_light_volume_xform only ROTATES the hull); both are passed explicitly rather than
    //	leaning on its degenerate-input fallbacks. Built ahead of the element bind because R4's
    //	stencil volume mask draws this same hull FIRST through its own pass and constant table; the
    //	accumulate draw is then admitted only where that mask left this light's marker.
    Fmatrix volume;
    {
        const Fvector axis = {0.f, 0.f, 1.f};
        const Fvector no_roll = {0.f, 0.f, 0.f};
        r5_light_volume_xform(posWS, axis, no_roll, L->get_range(), 0.f,
                              R5_LV_SPHERE, volume);
    }
    const u32 marker = r5_accum_mask_volume(m_light_marker,
                                            al.have_rect ? &al.rect : nullptr,
                                            volume, R5_LV_SPHERE);
    r5_set_pass(pass.state, pass.ps, pass.dbg, &pass.table, pass.tex[0]);
    r5_set_accum_recon_constants(af.inv_view);
    r5_accum_set_corpus_constants();
    RCache.set_c(m_const_names.Ldynamic_pos, al.posVS.x, al.posVS.y, al.posVS.z, al.invRangeSq);
    //	R4's Ldynamic_color.w, u_diffuse2s of this light's colour: not an alpha specular output,
    //	but load-bearing, as every calc_rough variant in the corpus builds its exponent as
    //	roughpow = 0.5 / max(0.001, 1 - Ldynamic_color.w).
    RCache.set_c(m_const_names.Ldynamic_color, fr, fg, fb, u_diffuse2s(fr, fg, fb));
    //	Local-light SSFX SSS consumer (see the spot arm).
    RCache.set_c(m_const_names.sss_id, r5_accum_sss_id(L));
    r5_accum_set_volume_xform(volume);
    r5_accum_draw_volume(pass, R5_LV_SPHERE, marker);
}

//	One point light's accumulation: the shadow walk, then the six-face draws, nothing at
//	all for a light whose faces were all culled, or the single unshadowed draw.
void CRenderTarget::accum_point_light(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	Every shadowing POINT light gets its own caster walk (no single-owner pick), depth pass FIRST
    //	for the reason given at the spot branch: render_point_smap draws through a different pipeline
    //	and RT scope, so anything set before it would be overwritten before this light's own
    //	RCache.Render(). point_shadow_active mirrors the condition the walk runs under and later picks
    //	six per-face accumulate draws instead of one.
    if (L->is_shadowing() && !r5_rt_has_image(rt_point_smap[0]))
        Debug.do_exit("VK: required point shadow map is unavailable.");
    al.point_shadow_active = (m_point_smap_ok && L->is_shadowing());
    if (al.point_shadow_active)
        accum_point_shadow_walk(af, al, L);

    const Fcolor& clr = L->get_color();
    const Fvector& posWS = L->get_position();
    //	R4's distance-fade colour multiply for the SINGLE-draw arm only (accum_point never calls
    //	get_LOD, and light::get_LOD returns 1 for a !bShadow light, so it is an exact no-op for an
    //	unshadowed point light and a whole-light fade for the degrade path, which R4 has no analogue
    //	for). The six-face arm derives its own per-face value: R4 fades each OMNIPART child by ITS
    //	OWN sphere.
    const float lod = L->get_LOD();
    const float fr = clr.r * lod, fg = clr.g * lod, fb = clr.b * lod;
    //	Degrade-to-unshadowed guard (also covers the six-face path): if the light is nominally
    //	shadowed but ZERO faces rendered this frame (budget drop, missing target), fall through to the
    //	single unshadowed draw instead of contributing nothing. R4's fail-open occlusion machinery
    //	never drops a visible light's whole contribution; neither may R5.
    al.point_any_face = false;
    u32 point_faces_rendered = 0;
    for (u32 f = 0; f < 6; ++f)
    {
        al.point_any_face |= !!al.face_rendered[f];
        point_faces_rendered += al.face_rendered[f] ? 1u : 0u;
    }
    af.n_point_smap_faces += point_faces_rendered;
    af.n_point_smap_lights += al.point_any_face ? 1u : 0u;
    if (al.point_shadow_active && al.point_any_face)
    {
        accum_point_faces(af, al, L, clr, posWS);
        al.point_faces_checked = TRUE;
    }
    else if (al.point_light_all_culled)
    {
        //	Nothing to draw (see the verdict above). Specifically NOT the unshadowed single-sphere draw
        //	below, which would light through walls the skipped shadow maps exist to block. No draw was
        //	issued, so the landing check after this branch has nothing to verify.
        al.point_faces_checked = TRUE;
    }
    else
    {
        accum_point_unshadowed(af, al, L, posWS, fr, fg, fb);
    }
    ++af.n_point;
}

//	R4's render_indirect(L) call for this light - once per accumulated or camera-culled
//	face of a point light, once for any other light.
void CRenderTarget::accum_light_indirect(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	R4's render_indirect(L) call, fired right after the accumulate draw for every light it
    //	accumulates (lights_render.cpp's shadowed-spot, unshadowed-point and unshadowed-spot arms).
    //	Its shadowed queue holds the six OMNIPART children of a shadowed point light, not the parent,
    //	so such a light gets one call per ADMITTED child, each reading that child's own photon set;
    //	every other light gets one call with its own set. Called after the whole branch, not
    //	interleaved into the face loop: the reflected draw sets its own scissor rect per sample, which
    //	would clobber this light's rect for faces still to draw. The draws are additive into
    //	rt_Accumulator and nothing reads it here, so their order is immaterial. Gated inside
    //	r5_render_indirect on R2FLAG_GI, so it costs nothing when GI is off (the default).
    //	A camera-culled face keeps its indirect call: GI photons are looked up per face slot and need
    //	no shadow map, and the face would have been accumulated (and so called) before the cull existed.
    bool point_gi_per_face = false;
    for (u32 f = 0; f < 6; ++f)
        point_gi_per_face |= (!!al.face_accumulated[f] || !!al.face_cam_culled[f]);
    if (point_gi_per_face)
    {
        for (u32 f = 0; f < 6; ++f)
            if (al.face_accumulated[f] || al.face_cam_culled[f])
                r5_render_indirect(L, f, af.inv_view, m_width, m_height, af.n_gi_reflected);
    }
    else
        r5_render_indirect(L, CLight_R5::INDIRECT_WHOLE, af.inv_view, m_width, m_height,
                           af.n_gi_reflected);
    //	Each reflected sample leaves its own rect set, which would clip what this light draws next.
    if (ps_r2_ls_flags.test(R2FLAG_GI))
        RCache.set_Scissor(al.have_rect ? &al.rect : nullptr, "r5_light_scissor(gi restore)");
}

//	The periodic -vkdebug census of the light loop: admission counts, shadow-map rows, the
//	clear/landing checks and the volumetric breakdown, throttled to once a second.
void CRenderTarget::accum_log_census(const R5AccumFrame& af)
{
    //	Wall-clock throttled to at most once per second so it reflects in-game values, not the menu.
    //	Format mirrors R4's line (r4_R_render.cpp) for A/B diffs.
    static u32 accum_logged = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(accum_logged, 1000))
    {
        //	The two lights that can flood the screen, with the values that decide whether they do: a
        //	light lights everything when its range is large enough that saturate(1 - distSq*invRangeSq)
        //	never falls off or, for a spot, its cone is wide enough that cone_falloff saturates (a point
        //	light has no cone test, so range is the whole story). The counters say a light was drawn,
        //	not how far it reached.
        //	Then what the renderer was HANDED versus what it kept: the counters below only see lights
        //	that cleared the get_active() and POINT/SPOT filters, so a short list and an over-eager
        //	filter look the same from them. This line decides which: either lights never reach R5, or R5
        //	discards them.
        {
            u32 held = 0, inactive = 0, othertype = 0;
            for (CLight_R5* L : RImplementation.v_all_lights)
            {
                if (!L)
                    continue;
                ++held;
                if (!L->get_active())
                    ++inactive;
                else if (IRender_Light::POINT != L->get_type() && IRender_Light::SPOT != L->get_type())
                    ++othertype;
            }
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light list: %u held | %u inactive | %u neither point nor spot | %u reached the loop",
                        held, inactive, othertype, held - inactive - othertype);
        }

        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light extents: widest %s range %.1fm cone %.0fdeg | nearest %s dist %.2fm range %.1fm cone %.0fdeg",
                    af.dbg_widest_spot ? "spot" : "point", af.dbg_widest_range,
                    rad2deg(af.dbg_widest_cone),
                    af.dbg_nearest_spot ? "spot" : "point", af.dbg_nearest_dist,
                    af.dbg_nearest_range, rad2deg(af.dbg_nearest_cone));

        //	"total" mirrors the field in R4's census so the two lines close the same accounting and
        //	abdiff.py can pair them. "casters" is the static+dynamic sum (render_spot_smap folds the
        //	dynamic caster walk into these same n_smap_considered/n_smap_draws totals, so a
        //	"statics" label would mislead), matching casters_considered/casters_drawn elsewhere in this
        //	file. The static/dynamic SPLIT is reported PER SLOT on the line below via the
        //	g_spot_smap_* externs, so no counter pair is threaded through render_spot_smap's signature
        //	(r5.h) to reach frame-wide totals.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK lights: %u point, %u spot | %u shadowing | %u behind | %u offscreen | %u bounded | %u total | accum %s | smap %u shadowed (uncapped), %u casters, %u draws | vol %u spot + %u point",
                    af.n_point, af.n_spot, af.n_shadowing, af.n_behind, af.n_offscreen, af.n_bounded,
                    af.n_point + af.n_spot + af.n_behind + af.n_offscreen,
                    (!(m_accum_ready && g_accum_pt_unshadowed.ps != VK_NULL_HANDLE))
                        ? "OFF"
                        : "scissored",
                    af.n_smap_rendered, af.n_smap_considered, af.n_smap_draws,
                    af.n_vol_spot, af.n_vol_point);

        //	Admission: dropped-zero-caster counts whole spot lights AND individual point-light faces
        //	whose capture confirmed no static/dynamic caster and that draw no cone, excluded from
        //	accumulation this frame as in R4's lights_render.cpp. There is no degraded-truncated
        //	counterpart: a required local map never self-truncates on its own ring budget.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light admission: %u dropped-zero-caster",
                    af.n_dropped_zero_caster);

        //	Lights the admission drop in r5_accum_admit_light removed before any shadow/unshadowed
        //	classification: a different count from n_shadowing (which tallies only lights that survived
        //	to accumulate).
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light LOD admission: %u dropped (get_LOD() <= r2_shadow_lod_min)",
                    af.n_lod_dropped);

        //	The fog-distance gate's rejection count (see n_fog_rejected), a separate R4 reason from the
        //	LOD drop above. The cutoff and the farthest candidate the gate SAW are printed beside it
        //	because the count alone cannot tell a working gate with nothing to reject from a gate that
        //	never compares: only a farthest candidate BEYOND the cutoff makes a zero meaningful. Both
        //	read n/a when no environment or candidate existed, never a false 0 m.
        string32 fog_far_txt, fog_cut_txt;
        if (af.f_fog_farthest_sq < 0.f)
            xr_strcpy(fog_far_txt, "n/a");
        else
            xr_sprintf(fog_far_txt, sizeof(fog_far_txt), "%.1fm", _sqrt(af.f_fog_farthest_sq));
        if (af.fog_env)
            xr_sprintf(fog_cut_txt, sizeof(fog_cut_txt), "%.1fm", af.fog_env->fog_distance);
        else
            xr_strcpy(fog_cut_txt, "n/a (no env)");
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light fog admission: %u dropped of %u candidates (%u null-env) | fog_distance %s | farthest candidate %s | %u beyond full detail",
                    af.n_fog_rejected, af.n_fog_candidates, af.n_fog_env_null, fog_cut_txt, fog_far_txt, af.n_detail_rejected);

        //	The sector-visibility gate's count (see n_sector_rejected): R4's OTHER AND term on the LOD
        //	gate's admission line, not the fog gate above. admitted+rejected should sum to the
        //	population that reached this point (the LOD gate's denominator minus n_lod_dropped), the
        //	same cross-check as n_fog_candidates for the fog line.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light sector admission: %u admitted, %u rejected (owner sector unreached this frame)",
                    af.n_sector_admitted, af.n_sector_rejected);

        //	The five-branch census (see r5_sectors.cpp's declaration). The sum must equal every call
        //	the gate received this frame (n_sector_admitted+n_sector_rejected, the population the line
        //	above counts), so a zero in any one branch is decidable; "recon" prints OK only when the two
        //	sides agree.
        const u32 sector_branch_sum = g_sector_admission_trivial + g_sector_admission_seed_unresolved +
                                      g_sector_admission_walk_empty + g_sector_admission_visible + g_sector_admission_not_visible;
        const u32 sector_calls_total = af.n_sector_admitted + af.n_sector_rejected;
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK light sector census: %u trivial, %u seed-unresolved, %u walk-empty, %u visible, %u not-visible | recon %s (%u vs %u)",
                    g_sector_admission_trivial, g_sector_admission_seed_unresolved, g_sector_admission_walk_empty,
                    g_sector_admission_visible, g_sector_admission_not_visible,
                    (sector_branch_sum == sector_calls_total) ? "OK" : "MISMATCH", sector_branch_sum, sector_calls_total);

        //	Reflected/GI bounce-light draws this frame. Zero whenever r2_gi is off (the default), which is
        //	correct, not a missing feature; the suffix says which.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK GI: %u reflected lights accumulated%s", af.n_gi_reflected,
                    ps_r2_ls_flags.test(R2FLAG_GI) ? "" : " (r2_gi off)");

        //	One row per spot light rendered this frame, up to R5_SPOT_SMAP_CENSUS_ROWS, the per-light
        //	CPU/ring/caster breakdown. This loop is the periodic RenderDebug::Enabled() heartbeat; every
        //	row IS a light that rendered.
        for (u32 i = 0; i < af.n_smap_rendered && i < R5_SPOT_SMAP_CENSUS_ROWS; ++i)
        {
            const R5_SpotSmapSlotCensus& e = af.spot_smap_census[i];
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK smap slot %u: rendered | pack %u tile %u,%u %ux%u | cpu %.3fms | ring %u B | static %u/%u (ssa-rej %u) | dynamic %u/%u | "
                                                                                                        "detail %s",
                        i, e.pack, e.tile_x, e.tile_y, e.tile_size, e.tile_size,
                        double(e.cpu_ticks) * 1000.0 / double(CPU::qpc_freq), (u32)e.ring_bytes,
                        e.static_considered, e.static_draws, e.static_ssa_rejected, e.dynamic_considered, e.dynamic_draws,
                        e.detail_ran ? "yes" : "no");
        }

        //	The spot atlas plan: how many shadowing spots shared how many clears of the atlas, and how
        //	full the packs were.
        if (af.n_spot_packs)
        {
            const double atlas = double(RImplementation.o.smapsize);
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK spot atlas: %u lights in %u packs | edge %u | fill %.0f%%",
                        af.n_spot_atlas_lights, af.n_spot_packs, RImplementation.o.smapsize,
                        100.0 * double(af.n_spot_tile_texels) / (double(af.n_spot_packs) * atlas * atlas));
        }

        //	See clears_before_loop. Zero is correct; a non-zero value is a wipe inside the loop, and
        //	"last=accum" names rt_Accumulator as the target that received it. The first volumetric cone
        //	opens its target with a lazy clear inside this loop; that is not a wipe.
        const u32 lazy_vol_clear =
            (m_ssfxvol_cones_written || (m_vol_spot_written_this_frame && 11 != r__vkdebug_gbuffer)) ? 1u : 0u;
        const u32 clears_total = RenderScopeVK.ColorClearOpens() - af.clears_before_loop;
        const u32 clears_in_loop = clears_total >= lazy_vol_clear ? clears_total - lazy_vol_clear : 0u;
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK accum clears: %u in loop (0 expected) | last=%s | %u draws off-target",
                    clears_in_loop,
                    (rt_Accumulator && RenderScopeVK.LastColorClearView() == rt_Accumulator->pRT)
                        ? "accum"
                        : "other",
                    af.n_wrong_rt);

        //	Per-term breakdown of the volumetric-cone gate (L->is_shadowing() && m_vol_spot_ready &&
        //	L->draws_volumetric_cone(); see accum_light_volumetric):
        //	"VK lights:" gives n_vol_spot (cones drawn) but not which other term dropped the rest.
        //	n_vol_capable is draws_volumetric_cone(), so it reads 0 while the flag reads CLEAR.
        //	n_vol_shadowed is the last term: a spot draws a cone only with a shadow map this FRAME, a
        //	subset of is_shadowing()==true.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol: %u spot | %u shadowed | %u cone-capable | ready=%s | R2FLAG_VOLUMETRIC_LIGHTS=%s | %u cones drawn",
                    af.n_vol_considered, af.n_vol_shadowed, af.n_vol_capable,
                    m_vol_spot_ready ? "yes" : "no",
                    ps_r2_ls_flags.test(R2FLAG_VOLUMETRIC_LIGHTS) ? "set" : "CLEAR",
                    af.n_vol_spot);
        //	POINT's own breakdown, shaped like the spot line with a count taken after the draw instead
        //	of the 'shadowed' term:
        //	n_vol_point_shadowed counts cones that issued their per-face point-shadow draws
        //	(point_shadow_active && at least one face rendered). There is no degraded-skipped count: a
        //	face's map never self-truncates.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol point: %u considered | %u cone-capable | %u cones drawn (%u shadowed)",
                    af.n_vol_point_considered, af.n_vol_point_capable, af.n_vol_point, af.n_vol_point_shadowed);

        //	Local point/spot volumetric record. Field order: spot then point, each
        //	considered/admitted/drawn/shadowed/degraded. considered = reached the volumetric gate;
        //	admitted = draws_volumetric_cone() TRUE, whether or not the light shadows. Only real draws are
        //	counted and drawn and shadowed print the same counter. Both degraded fields stay n/a: there is no
        //	unshadowed fallback draw to count, and a point face's map never self-truncates.
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol local: spot considered=%u admitted=%u drawn=%u shadowed=%u degraded=n/a | "
                                                                                                    "point considered=%u admitted=%u drawn=%u shadowed=%u degraded=n/a",
                    af.n_vol_considered, af.n_vol_capable, af.n_vol_spot_shadowed_draws, af.n_vol_spot_shadowed_draws,
                    af.n_vol_point_considered, af.n_vol_point_capable, af.n_vol_point_shadowed, af.n_vol_point_shadowed);
    }
}

//	Opens the accumulate scope (cleared, depth attached) and builds the accumulation and
//	volumetric elements on first use. false when accumulation is unavailable.
bool CRenderTarget::accum_begin()
{
    //	Bind the accumulator as the sole colour target WITH the scene depth-stencil (rt_Depth). Not
    //	every draw in this phase is stencil-gated: the sun cascades, the local-light containment mask
    //	and the reflected/GI draw call set_Stencil, while without ssfx_volumetric the local cones draw
    //	with STENCILENABLE FALSE (vol_spot_init's state) and rely on the depth TEST alone. A scope is its
    //	attachment set, so rt_Depth must be attached at every draw in it or one group loses its gate
    //	and the other its occlusion. Every site in the phase that redirects colour elsewhere (the spot
    //	and point shadow walks, the volumetric cones) re-binds rt_Accumulator WITH rt_Depth
    //	afterwards; a colour-only restore silently turns off every stencil and depth test for the rest
    //	of the phase. The accumulate bodies never SAMPLE depth; they unpack view position from
    //	rt_Position via s_position.
    //
    //	Done ahead of the readiness gate below, and the scope opened immediately rather than left for
    //	the first light draw. The clear is a load op that happens only when the scope opens, which
    //	would otherwise need a light to survive the culls: a frame with no dynamic lights, or one returning
    //	early because accumulation is disabled, would keep the PREVIOUS frame's lighting in
    //	rt_Accumulator, and scene_lit in phase_composite samples s_accumulator unconditionally
    //	(composite_init binds it whenever rt_Accumulator exists), painting stale light onto unlit
    //	surfaces. R4's CRenderTarget::phase_accumulator clears rt_Accumulator once per frame under its
    //	dwAccumulatorClearMark gate from a call site that runs regardless of light count
    //	(r4_R_render.cpp, DEFER_SELF_ILLUM); this is that contract: whenever the composite samples the
    //	accumulator, its content starts at zero.
    //	The scene depth-stencil is attached for the whole phase: the sun's cascade partition is a
    //	stencil test against the markers the G-buffer pass and sun mask wrote, its finer cascades
    //	depth-clip against scene depth, and the local lights' containment mask tests this depth and
    //	writes its marker into this stencil; a depth-less scope silently forces all of it off. Only
    //	the colour clear is armed, so depth and stencil LOAD (the markers the base pass and sun left
    //	are exactly what the mask compares against).
    //	Unlike rt_Accumulator, rt_vol_spot is NOT cleared here: its writers clear it on first use
    //	(ensure_vol_spot_ready_for_write) and phase_volumetric_spot skips the combine on a frame none
    //	ran. The buffer visualiser's raw view (mode 11) is the one ungated reader: it shows rt_vol_spot,
    //	or rt_ssfx_volumetric when the cones are reduced. The generic2 alias is overwritten by the 3DSS
    //	reticle later in a frame, so that mode keeps the clear-every-frame contract. It is opened ahead
    //	of the accumulate scope so the phase does not open rt_Accumulator, bounce to this target and
    //	reopen rt_Accumulator with the depth set.
    if (rt_vol_spot && 11 == r__vkdebug_gbuffer)
        ensure_vol_spot_ready_for_write(nullptr);

    r5_set_single_RT(rt_Accumulator->pRT, rt_Depth->pZRT, true);
    RenderScopeVK.ClearNextOpen("accumulate", 0.f);
    RCache.set_RT_apply();
    m_accum_cleared_frame = TRUE; // R4's dwAccumulatorClearMark: this frame's clear is armed
    //	As R4's phase_accumulator: the stencil was cleared with the depth buffer at frame start, so
    //	the per-light marker sequence restarts from its first value here.
    r5_accum_marker_reset(m_light_marker);

    //	Latched like SSAO and metering: a failed init must not retry (each retry recreated both
    //	accumulation shaders, once per frame). The scope above is already open and cleared by the
    //	time either return happens, which is why it is done first.
    if (!r5_stage_ensure(m_accum_ready, m_accum_failed, [&]
                         {
                             return accum_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK accum: setup failed, dynamic lights disabled");
                         }))
        return false;

    //	Volumetric cones are best-effort: unlike m_accum_failed above, a setup failure here does not
    //	return; surface lighting keeps working and only the cones are missing (see vol_spot_init).
    r5_stage_ensure(m_vol_spot_ready, m_vol_spot_failed, [&]
                    {
                        return vol_spot_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK vol spot: setup failed, volumetric cones disabled");
                    });
    //	pfx_volumetric_mode can change live, so it is asked for every frame and built the first time
    //	it is 1. Best-effort like the cones: the mode is a cvar the .peak volumetrics mod sets and its
    //	pixel pair ships with that mod, so a missing pair is a reported fallback to the slice pass.
    if (1 == ps_pfx_volumetric_mode && m_vol_spot_ready)
    {
        r5_stage_ensure(m_vol_lv_ready, m_vol_lv_failed, [&]
                        {
                            return vol_lv_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                                        "pfx_volumetric_mode 1 requested - r3\\pfx_volumetric_light is unavailable or failed to "
                                        "build (the .peak volumetrics mod provides it), lights keep accumulating through the "
                                        "standard volumetric path");
                        });
    }
    return true;
}

//	The tail every accumulated light shares: the render-target landing check, the GI call and the
//	volumetric cone.
void CRenderTarget::accum_light_finish(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	Every arm draws its OWN light volume (spot's du_cone, point's du_sphere, or one
    //	du_sphere_part per admitted face), so no shared fullscreen draw follows the arm.
    //
    //	Its landing check stays: the counters say a draw was ISSUED, not where it went. If the
    //	scope opened on another target (anything a shadow sub-pass left staged), the light is fully
    //	accounted for in the census and contributes nothing to the image, a state no other counter
    //	can distinguish. The six-face loop runs its own copy per draw, hence the flag.
    if (!al.point_faces_checked && RenderDebug::Enabled() && rt_Accumulator &&
        RenderScopeVK.ColorView(0) != rt_Accumulator->pRT)
        ++af.n_wrong_rt;

    accum_light_indirect(af, al, L);

    accum_light_volumetric(af, al, L);
}

//	One local light of phase_accumulate's collect pass: the admitted light with its screen bound
//	(and, for a shadowing spot, its atlas size), kept until the execute pass reaches it.
struct R5AccumEntry
{
    CLight_R5* L = nullptr;
    R5AccumLight al;
};

//	Retained scratch of one phase_accumulate call, render thread only (like every file-static
//	here): the collected lights in registration order, the shadowing spots' entry indices in
//	pack-then-placement order, and each pack's span of that order.
struct R5SpotPack
{
    u32 first, count;
};
static xr_vector<R5AccumEntry> s_accum_entries;
static xr_vector<u32> s_spot_order;
static xr_vector<R5SpotPack> s_spot_packs;

//	R4's atlas packing for the shadowing spots (lights_render.cpp, "PHASE_CALC_POOLS"): sort by
//	size descending, then per pack a fresh SMAP_Allocator first-fit pass over what is left, until
//	every tile is placed. A pack's lights render into one clear of the atlas.
//	Fills each candidate's tile position and pack and the plan s_spot_order/s_spot_packs.
static void r5_spot_atlas_pack(R5AccumFrame& af)
{
    s_spot_order.clear();
    s_spot_packs.clear();
    static xr_vector<u32> pending, rest;
    pending.clear();
    for (u32 i = 0; i < s_accum_entries.size(); ++i)
        if (s_accum_entries[i].al.atlas_candidate)
            pending.push_back(i);
    if (pending.empty())
        return;
    //	Stable only so the plan is deterministic across frames; R4's std::sort leaves ties unspecified.
    std::stable_sort(pending.begin(), pending.end(), [](u32 a, u32 b)
                     {
                         return s_accum_entries[a].al.tile.size > s_accum_entries[b].al.tile.size;
                     });
    const u32 atlas = RImplementation.o.smapsize;
    static SMAP_Allocator pool;
    for (u32 pack = 0; !pending.empty(); ++pack)
    {
        pool.initialize(atlas);
        R5SpotPack span = {u32(s_spot_order.size()), 0};
        rest.clear();
        for (u32 i : pending)
        {
            R5AccumLight& al = s_accum_entries[i].al;
            SMAP_Rect R;
            //	R4's first push of a pool is unconditional, so every pack places at least one tile and
            //	the loop terminates.
            if (pool.push(R, al.tile.size))
            {
                al.tile.x = u32(R.min.x);
                al.tile.y = u32(R.min.y);
                al.pack = pack;
                s_spot_order.push_back(i);
                ++span.count;
                af.n_spot_tile_texels += u64(al.tile.size) * al.tile.size;
            }
            else
                rest.push_back(i);
        }
        s_spot_packs.push_back(span);
        pending.swap(rest);
    }
    af.n_spot_atlas_lights = u32(s_spot_order.size());
    af.n_spot_packs = u32(s_spot_packs.size());
    if (RenderDebug::Enabled())
    {
        //	Every tile inside the atlas and no two tiles of a pack overlapping.
        for (const R5SpotPack& sp : s_spot_packs)
            for (u32 a = sp.first; a < sp.first + sp.count; ++a)
            {
                const R5SmapRect& ta = s_accum_entries[s_spot_order[a]].al.tile;
                bool ok = ta.x + ta.size <= atlas && ta.y + ta.size <= atlas;
                for (u32 b = sp.first; ok && b < a; ++b)
                {
                    const R5SmapRect& tb = s_accum_entries[s_spot_order[b]].al.tile;
                    ok = ta.x + ta.size <= tb.x || tb.x + tb.size <= ta.x ||
                         ta.y + ta.size <= tb.y || tb.y + tb.size <= ta.y;
                }
                if (!ok)
                {
                    RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                "VK spot atlas: tile %u,%u %ux%u overlaps or leaves the %u atlas",
                                ta.x, ta.y, ta.size, ta.size, atlas);
                    VERIFY(ok);
                }
            }
    }
}

//	Re-applies a collected light's screen rect, which accum_light_bounds left in RCache while the
//	collect pass walked on to other lights.
static void r5_accum_apply_light_scissor(R5AccumLight& al)
{
    if (al.have_rect)
        RCache.set_Scissor(&al.rect, "r5_light_scissor");
    else
        RCache.set_Scissor(nullptr, "r5_light_scissor(none)");
}

void CRenderTarget::phase_accumulate()
{
    m_vol_spot_written_this_frame = FALSE;
    m_ssfxvol_cones_written = FALSE;
    if (!Valid() || !rt_Accumulator)
        return;
    R5VolumeXformScope restore_world;

    if (!accum_begin())
        return;

    //	FIRST writer into the freshly cleared accumulator: the mounted sun element has no blend and
    //	replaces what it finds, so every local light below must come after it.
    sun_accum();

    //	Self-illumination after the sun and ahead of every local light (R4's DEFER_SELF_ILLUM slot): it
    //	replaces what it covers too. It leaves its own target or a read-only depth bound, so the
    //	accumulator scope is reopened, loading.
    RImplementation.render_scene_emissive();
    r5_set_single_RT(rt_Accumulator->pRT, rt_Depth->pZRT, true);
    RCache.set_RT_apply();

    R5AccumFrame af;
    r5_accum_frame_begin(af);

    //	Collect pass: admission, screen bound and, for a shadowing spot, occlusion gate and tile size,
    //	for every light, before any depth is rendered. The shared atlas needs every tile of a pack
    //	known before its first caster draw.
    s_accum_entries.clear();
    for (CLight_R5* L : RImplementation.v_all_lights)
    {
        if (!L->get_active())
            continue;

        const IRender_Light::LT type = L->get_type();
        if (type != IRender_Light::POINT && type != IRender_Light::SPOT)
            continue;

        if (!r5_accum_admit_light(af, L))
            continue;

        s_accum_entries.emplace_back();
        R5AccumEntry& entry = s_accum_entries.back();
        entry.L = L;
        R5AccumLight& al = entry.al;
        al.is_spot = (type == IRender_Light::SPOT);
        if (!accum_light_bounds(af, al, L))
        {
            s_accum_entries.pop_back();
            continue;
        }

        //	Shadowing lights still accumulate (unshadowed on the degrade path); the log reports the gap.
        if (L->is_shadowing())
            ++af.n_shadowing;

        if (al.is_spot && !accum_spot_plan(af, al, L))
            s_accum_entries.pop_back();
    }

    r5_spot_atlas_pack(af);

    //	Execute pass, shadowed spots first as R4 orders them: per pack, one clear of the atlas, every
    //	member's depth into its tile, then the members' accumulation, GI and volumetric cone. The atlas
    //	stays untouched until the next pack's clear, which is after the last cone that samples it.
    for (u32 pack = 0; pack < s_spot_packs.size(); ++pack)
    {
        //	Members read one by one into size_t, not the 8-byte struct copied whole: MSVC 14.52 /O2 kept
        //	such a copy in one 64-bit register and indexed the second loop below with all of it, `count`
        //	in the upper half (an access violation on the first shadowed spot pack).
        const size_t first = s_spot_packs[pack].first;
        const size_t end = first + s_spot_packs[pack].count;
        {
            R5_PHASE(R5P_smap_spot);
            phase_spot_atlas_begin(pack);
            for (size_t k = first; k < end; ++k)
            {
                R5AccumEntry& entry = s_accum_entries[s_spot_order[k]];
                accum_spot_shadow_render(af, entry.al, entry.L);
            }
            //	render_spot_smap's scope replaced the accumulator's: reopen it, LOADING rather than
            //	clearing (every later switch inside a phase loads), so every light accumulated earlier
            //	survives. The scene depth-stencil comes back with it: the mask passes that confine each
            //	light read that depth and write their marker into that stencil.
            r5_set_single_RT(rt_Accumulator->pRT, rt_Depth->pZRT, true);
            RCache.set_RT_apply();
        }
        for (size_t k = first; k < end; ++k)
        {
            R5AccumEntry& entry = s_accum_entries[s_spot_order[k]];
            r5_accum_apply_light_scissor(entry.al);
            if (!accum_spot_light(af, entry.al, entry.L))
                continue;
            accum_light_finish(af, entry.al, entry.L);
        }
    }

    //	Everything without a tile: points, unshadowed spots and spots whose shadow map is unavailable.
    for (R5AccumEntry& entry : s_accum_entries)
    {
        if (entry.al.pack != ~0u)
            continue;
        R5AccumLight& al = entry.al;
        r5_accum_apply_light_scissor(al);
        if (al.is_spot)
        {
            if (!accum_spot_light(af, al, entry.L))
                continue;
        }
        else
            accum_point_light(af, al, entry.L);
        accum_light_finish(af, al, entry.L);
    }

    //	Leave scissoring off: a stale light rect would clip whichever pass ran next.
    RCache.set_Scissor(nullptr, "r5_light_scissor(loop end)");
    //	R4's SSFX combine runs only when at least one local volumetric light produced a cone this
    //	frame; sun-only frames skip it.
    m_ssfxvol_active_frame = (af.n_vol_spot || af.n_vol_point) ? Device.dwFrame : u32(-1);

    //	Feed CRender::Statistics (rs_stats) unconditionally so the overlay works without -vkdebug.
    RImplementation.frame_stats.l_point = af.n_point;
    RImplementation.frame_stats.l_spot = af.n_spot;
    RImplementation.frame_stats.l_shadowing = af.n_shadowing;
    RImplementation.frame_stats.l_behind = af.n_behind;
    RImplementation.frame_stats.l_offscreen = af.n_offscreen;
    RImplementation.frame_stats.l_smap_rendered = af.n_smap_rendered;
    RImplementation.frame_stats.l_point_smap_lights = af.n_point_smap_lights;
    RImplementation.frame_stats.l_point_smap_faces = af.n_point_smap_faces;
    RImplementation.frame_stats.l_spot_dropped_no_casters = af.n_spot_dropped_no_casters;
    RImplementation.frame_stats.l_spot_dropped_occluded = af.n_spot_dropped_occluded;
    RImplementation.frame_stats.l_smap_casters = af.n_smap_considered;
    RImplementation.frame_stats.l_smap_draws = af.n_smap_draws;
    RImplementation.frame_stats.l_vol_spot = af.n_vol_spot;
    RImplementation.frame_stats.l_vol_point = af.n_vol_point;

    accum_log_census(af);
}

//	LEVEL-LOAD PIPELINE PREWARM for the lighting, volumetric and rain passes. Each is conditional
//	on gameplay (a shadowed campfire, a volumetric spot, rain), so without this each would compile
//	its pipelines on the frame the player first meets it. The collector runs the same lazy init
//	phase_accumulate / phase_rain run, under the same latches and gates, then offers every pipeline
//	those draw sites can bind.
//
//	A pipeline key is (vs, ps, declaration, blend signature, fill mode, topology class, attachment
//	formats). Cull, depth, stencil and scissor are dynamic state and not part of it, so the per-draw
//	stencil programs of the mask and accumulate draws need no variants. None of these draws raise a
//	set_ColorWriteEnable override (only the sun cascades do), so every descriptor leaves cw_override
//	false and the state's own write mask (already in the blend signature) applies.

enum
{
    R5_WARM_ALL_HULLS = (1u << R5_LV_SPHERE) | (1u << R5_LV_CONE) | (1u << R5_LV_SPHERE_PART)
};

//	The local lights' surface passes: every one phase_accumulate draws with the accumulator as the sole
//	colour target and the scene depth attached, plus phase_occq's hull draw into the G-buffer scope.
//	`point_shadows`/`spot_shadows` are the live m_point_smap_ok/m_spot_smap_ok gates.
static void r5_warm_local_light_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt, bool point_shadows,
                                       bool spot_shadows)
{
    const R5AccumWarmScope acc = r5_warm_scope_single(rt.rt_Accumulator, rt.rt_Depth);

    //	Stencil mask: colour-less, drawn over the spot cone, the point sphere and each point
    //	face's sphere part.
    out.hulls(g_r5_accum_mask, g_r5_accum_mask.ps, R5_WARM_ALL_HULLS, acc);
    //	phase_occq issues the same mask draw inside the G-buffer scope (four colour targets) over a
    //	spot cone or a point face's sphere part.
    if (RImplementation.o.light_occq && rt.rt_Position && rt.rt_Color && rt.rt_Heat && rt.rt_MotionVectors &&
        rt.rt_Depth && rt.rt_Depth->pZRT)
    {
        R5AccumWarmScope gb;
        gb.count = 4;
        gb.color[0] = r5_warm_color_format(rt.rt_Position);
        gb.color[1] = r5_warm_color_format(rt.rt_Color);
        gb.color[2] = r5_warm_color_format(rt.rt_Heat);
        gb.color[3] = r5_warm_color_format(rt.rt_MotionVectors);
        gb.depth = RenderTargetsVK.FormatOf((VkImageView)rt.rt_Depth->pZRT);
        bool formats_ok = VK_FORMAT_UNDEFINED != gb.depth;
        for (VkFormat f : gb.color)
            formats_ok = formats_ok && VK_FORMAT_UNDEFINED != f;
        if (!formats_ok)
            gb.count = 0;
        out.hulls(g_r5_accum_mask, g_r5_accum_mask.ps, (1u << R5_LV_CONE) | (1u << R5_LV_SPHERE_PART), gb);
    }

    //	Marker reset: full-screen quad over the shared screen stream.
    if (g_r5_accum_marker_clear.vs && r5_shared_screen_geom() && r5_shared_screen_geom()->dcl)
        out.one(g_r5_accum_marker_clear.vs, g_r5_accum_marker_clear.ps, g_r5_accum_marker_clear.state,
                &g_r5_accum_marker_clear.table, g_r5_accum_marker_clear.dbg,
                r5_shared_screen_geom()->dcl._get(), acc);

    //	Point: the single sphere for an unshadowed light; a shadowed one draws one sphere part per
    //	face (translucent faces use their own body).
    out.hulls(g_accum_pt_unshadowed, g_accum_pt_unshadowed.ps, 1u << R5_LV_SPHERE, acc);
    if (point_shadows)
    {
        out.buckets(g_accum_pt_shadowed, 1u << R5_LV_SPHERE_PART, acc);
        out.buckets(g_accum_pt_transluent, 1u << R5_LV_SPHERE_PART, acc);
    }
    //	Spot: always the cone.
    out.hulls(g_accum_sp_unshadowed, g_accum_sp_unshadowed.ps, 1u << R5_LV_CONE, acc);
    if (spot_shadows)
    {
        out.hulls(g_accum_sp_shadowed, g_accum_sp_shadowed.ps, 1u << R5_LV_CONE, acc);
        out.hulls(g_accum_sp_normal, g_accum_sp_normal.ps, 1u << R5_LV_CONE, acc);
    }
    //	GI reflected sample: only drawn while r2_gi is on.
    if (ps_r2_ls_flags.test(R2FLAG_GI))
        out.hulls(g_accum_reflected, g_accum_reflected.ps, 1u << R5_LV_SPHERE, acc);
}

//	The passes the lighting phases draw (this file's and those of the other sources that include
//	r5_rendertarget_accum_internal.h), under each gate its live draw has. The half-depth, SSAO and shadow min/max
//	passes are not among them: those build at their first draw, and so does the volumetric combine when only sun
//	shafts need it. Each init is the phase's own, so a failed one is latched and reported as the live call would.
void r5_accum_collect_prewarm(CRenderTarget& rt, R5PrewarmEmitFn emit, void* ctx)
{
    //	phase_accumulate's own entry condition.
    if (!emit || !rt.Valid() || !rt.rt_Accumulator)
        return;
    const R5AccumWarmEmitter out{emit, ctx};

    //	The sun, first: its two cascade bodies are the most expensive pipelines of the lighting phase and
    //	it draws every frame the sun is up. The init is phase_accumulate's own sun_accum(), which latches
    //	the same way; it needs the sun cascades and the G-buffer, so a render-target set without them
    //	leaves it failed exactly as the live call would.
    if (rt.rt_Depth)
    {
        r5_stage_ensure(rt.m_sun_accum_ready, rt.m_sun_accum_failed, [&]
                        {
                            return rt.sun_accum_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                        "VK sun accum: setup failed, direct sun lighting disabled");
                        });
        if (rt.m_sun_accum_ready)
            r5_warm_sun_passes(out, rt);
    }

    //	Volumetric sun shafts (R2SS_VOLUMETRIC, or the combined mode).
    if ((u32(R2SS_VOLUMETRIC) == ps_sunshafts_mode || u32(R2SS_COMBINE_SUNSHAFTS) == ps_sunshafts_mode) &&
        0 != ps_r_sun_shafts && rt.rt_vol_spot && rt.rt_Position && rt.rt_smap[2])
    {
        r5_stage_ensure(rt.m_volsun_ready, rt.m_volsun_failed, [&]
                        {
                            return rt.volumetric_sun_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK volumetric shafts: setup failed, volumetric mode disabled");
                        });
        if (rt.m_volsun_ready)
            r5_warm_vol_sun_passes(out, rt);
    }

    //	Screen-space sun shafts.
    if (rt.m_sunshafts_ok && (u32(R2SS_SCREEN_SPACE) == ps_sunshafts_mode || u32(R2SS_COMBINE_SUNSHAFTS) == ps_sunshafts_mode))
    {
        r5_stage_ensure(rt.m_sunshafts_ready, rt.m_sunshafts_failed, [&]
                        {
                            return rt.sunshafts_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK sunshafts: setup failed, sun shafts disabled");
                        });
        if (rt.m_sunshafts_ready)
            r5_warm_sunshafts_passes(out, rt);
    }

    //	Local lights. Same latch as phase_accumulate: a failed init is never retried and reports the
    //	same line.
    r5_stage_ensure(rt.m_accum_ready, rt.m_accum_failed, [&]
                    {
                        return rt.accum_init();
                    },
                    [&]
                    {
                        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                    "VK accum: setup failed, dynamic lights disabled");
                    });

    if (rt.m_accum_ready)
    {
        r5_warm_local_light_passes(out, rt, !!rt.m_point_smap_ok, !!rt.m_spot_smap_ok);

        //	Volumetric cones. Init is phase_accumulate's, unconditional and best effort; only the
        //	emission follows the live draw gates.
        r5_stage_ensure(rt.m_vol_spot_ready, rt.m_vol_spot_failed, [&]
                        {
                            return rt.vol_spot_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error,
                                        ERendererLogVisibility::MainAndDedicated,
                                        "VK vol spot: setup failed, volumetric cones disabled");
                        });
        //	r3\pfx_volumetric_light ships with the .peak volumetrics mod, so it is built only when
        //	pfx_volumetric_mode already asks for it, as phase_accumulate does.
        if (1 == ps_pfx_volumetric_mode && rt.m_vol_spot_ready)
        {
            r5_stage_ensure(rt.m_vol_lv_ready, rt.m_vol_lv_failed, [&]
                            {
                                return rt.vol_lv_init();
                            },
                            [&]
                            {
                                RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning,
                                            ERendererLogVisibility::MainAndDedicated,
                                            "pfx_volumetric_mode 1 requested - r3\\pfx_volumetric_light is unavailable or failed "
                                            "to build (the .peak volumetrics mod provides it), lights keep accumulating through "
                                            "the standard volumetric path");
                            });
        }
        if (rt.m_vol_spot_ready && ps_r2_ls_flags.test(R2FLAG_VOLUMETRIC_LIGHTS))
            r5_warm_vol_cone_passes(out, rt, rt.vol_cones_reduced(), !!rt.m_vol_lv_ready);
    }

    //	Wet surfaces: phase_rain's own entry gates. Rain density is a runtime value, so the flag and
    //	the target are all that can be asked at load.
    if (rt.rt_rain_patch && rt.rt_Depth && ps_r2_ls_flags.test(R3FLAG_DYN_WET_SURF))
    {
        r5_stage_ensure(rt.m_rain_ready, rt.m_rain_failed, [&]
                        {
                            return rt.rain_init();
                        },
                        [&]
                        {
                            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error,
                                        ERendererLogVisibility::MainAndDedicated,
                                        "VK rain: setup failed, wet surfaces disabled");
                        });
        if (rt.m_rain_ready)
            r5_warm_rain_passes(out, rt);
    }
}

//	Chunk of r5_composite_shutdown, called from it at the same point in the order.
void r5_accum_release_textures()
{
    r5_shared_sunmask() = 0;
    r5_shared_sun_jitter() = 0;
    r5_shared_material_lut() = 0;
    g_default_spot_cookie = 0;
    g_default_spot_cookie_dirty = true;
}

//	Chunk of r5_composite_shutdown, called from it at the same point in the order.
void r5_accum_release_lights()
{
    //	The light-volume hulls the accumulation elements draw.
    r5_light_volume_geom_destroy();

    r5_ssao_release();
    r5_minmax_release_geom();
}
