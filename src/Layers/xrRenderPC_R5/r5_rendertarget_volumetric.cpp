//	r5_rendertarget_volumetric.cpp - volumetric light: the local lights' slice and hull marches, their combine,
//	and the volumetric sun shafts.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "r5_rt_ops.h" // r5_open_overwrite
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkFrameLoop.h" // R5_GPU_SUBZONE
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../xrRenderDX10/dx10BufferUtils.h"
#include "r5_rendertarget_accum_internal.h"

//	The slice volume the mounted vertex body consumes, and its capacity. The normalised slice
//	ordinate is a contract with that body: changing the base count alone changes slice spacing and
//	the weight every slice carries. Capacity is deliberately larger, so no selected count is ever
//	clamped or renormalised.
enum
{
    R5_VOLUMETRIC_SLICES = 100
};
enum
{
    R5_VOLUMETRIC_SLICE_BUDGET = 120
};
enum
{
    R5_VOLUMETRIC_SLICE_CAPACITY = R5_VOLUMETRIC_SLICE_BUDGET
};
static ID3DVertexBuffer* g_vol_slice_vb = nullptr;
static ID3DIndexBuffer* g_vol_slice_ib = nullptr;
static ref_geom g_vol_slice_geom;
static BOOL g_vol_slice_ready = FALSE, g_vol_slice_tried = FALSE;

//	One body per bucket size for point faces, and a fifth (R5_VOL_ATLAS_PS) compiled at the atlas
//	edge for the spot atlas.
enum
{
    R5_VOL_ATLAS_PS = 4
};
//	A volumetric pass: ps stays VK_NULL_HANDLE and ps_bucket holds the bodies.
struct R5VolPass : R5Pass<STextureList* [2]>
{
    VkShaderModule ps_bucket[R5_VOL_ATLAS_PS + 1] = {};

protected:
    void release_owned() override
    {
        R5Pass::release_owned();
        for (VkShaderModule& m : ps_bucket)
            r5_destroy_module(m);
    }
};
//	Volumetric cone pass. One mounted pair, one reflection, one state:
//	vertex and pixel stages share the table because they share names.
static R5VolPass g_vol_spot;
//	The projected cookie the cone is modulated by: the pass's own fixed texture, not the
//	per-light one the surface pass takes (the volumetric shader is created with a single cookie).
static ref_texture g_vol_spot_lmap;
//	The cone's drifting grain, bound only when the mounted accum_volumetric.ps reads s_noise (the
//	base game's does, SSS's does not). The name fx\fx_noise is the one the base-game
//	accum_volumetric.s binds.
static ref_texture g_vol_spot_noise;
//	The pass has two lists, alternated per draw: a list is rebound only when its POINTER changes,
//	so one mutated in place between consecutive draws leaves the second on the first's binding.
//	Every draw that repoints the shadow image (each sub-volume of a point light) needs a
//	pointer-distinct list.
static u32 g_vol_spot_tex_cur = 0;
static u32 g_vol_spot_smap_slot = 0;

//	pfx_volumetric_mode 1 - R4's accum_volumetric_lv pass (the .peak volumetric-light variant):
//	the shadowed light's own hull drawn once with an eight-tap march in the pixel body, instead
//	of the slice stack above. One mounted pair (r3\pfx_volumetric_light.vs/.ps, R4's combine
//	element 5), one reflection, one state, and the same two-list alternation as the cone pass.
//	The pair ships with the mod that selects this mode, so an install without it keeps the slice pass.
static R5VolPass g_vol_lv;
static u32 g_vol_lv_tex_cur = 0;
static u32 g_vol_lv_smap_slot = 0;

//	Everything one cone draw needs that only the renderer can know, then the draw. Call after
//	the pass is bound.
//
//	`light_vp` is THIS volume's world -> light-clip transform: the spot's own, or the face's for
//	one sub-volume of a point light. `sphere_*` is that volume's registration sphere,
//	`vol_distance` shortens it along the light's reach, `quality` is the slice-count fraction the
//	caller normalised intensity by, and `slices` is the count drawn. `L_dir_vs` is the volume's own
//	axis in view space (spot aim, or face axis) and must agree with `light_vp`; the body reads it
//	as Ldynamic_dir for the cone falloff along each slice.
//
//	Invariant: the shadow compare transform, the cookie projection and the clip planes all derive
//	from the SAME light_vp, and the caller binds the matching depth image, so they never describe
//	different frusta; that is what makes a point light's sub-volumes tile rather than overlap.
//	`atlas`/`tile` locate the light's map in the bound depth image (see r5_accum_shadow_xform).
static void r5_vol_draw_slices(const Fmatrix& light_vp, const Fmatrix& inv_view, float atlas,
                               const R5SmapRect& tile, const Fvector& lpos, const Fvector& sphere_P, float sphere_R,
                               float vol_distance, float quality, int slices,
                               const Fvector& L_pos_vs, const Fvector& L_dir_vs, float att_factor,
                               const Fvector& L_clr, float L_spec)
{
    R5LightConstNames& N = RImplementation.Target->m_const_names;
    //	Shadow compare (this light's map) and cookie (R4's configured atlas size) are
    //	separate transforms. Both callers reach this from an already-shadowed arm, so no
    //	unshadowed alias is needed.
    Fmatrix basis;
    basis.mul(light_vp, inv_view);
    Fmatrix m_shadow;
    r5_accum_shadow_xform(basis, atlas, tile, m_shadow);
    RCache.set_c(N.m_shadow, m_shadow);
    RCache.set_c(N.m_SMAP_res, atlas, 0.f, 0.f, 0.f);
    Fmatrix m_lmap;
    r5_accum_lmap_xform(basis, float(RImplementation.o.smapsize), m_lmap);
    RCache.set_ca(N.m_lmap, 0, m_lmap._11, m_lmap._21, m_lmap._31, m_lmap._41);
    RCache.set_ca(N.m_lmap, 1, m_lmap._12, m_lmap._22, m_lmap._32, m_lmap._42);

    //	Camera-space bounds of the shortened volume. The far z is stretched by 1/quality so a
    //	reduced slice count still spans the whole volume (fewer, thicker slices, not a
    //	truncated cone).
    const float scaled_R = sphere_R * vol_distance;
    Fvector pt = sphere_P;
    pt.sub(lpos);
    pt.mul(vol_distance);
    pt.add(lpos);
    Device.mView.transform_tiny(pt);
    Fbox aabb;
    aabb.setb(pt, Fvector().set(scaled_R, scaled_R, scaled_R));
    RCache.set_c(N.vMinBounds, aabb.x1, aabb.y1, aabb.z1, 0.f);
    RCache.set_c(N.vMaxBounds, aabb.x2, aabb.y2, aabb.z1 + (aabb.z2 - aabb.z1) / quality, 0.f);

    //	This volume's clip frustum, in clip space and inward-facing, for the vertex body to emit
    //	as clip distances. The far plane is pulled in by the factor the bounds were shortened by,
    //	so the clipped and sliced volumes keep the same shape.
    Fmatrix frustum_src = light_vp;
    CFrustum clip;
    clip.CreateFromMatrix(frustum_src, FRUSTUM_P_ALL);
    clip.planes[4].d -= (clip.planes[4].d + clip.planes[5].d) * (1.f - vol_distance);
    Fmatrix plane_xform;
    plane_xform.transpose(Device.mInvFullTransform);
    for (int i = 0; i < 6; ++i)
    {
        Fvector4 plane;
        plane_xform.transform(plane, *(Fvector4*)&clip.planes[i].n.x);
        plane.mul(-1.f);
        RCache.set_ca(N.FrustumClipPlane, i, plane);
    }

    RCache.set_c(N.Ldynamic_pos, L_pos_vs.x, L_pos_vs.y, L_pos_vs.z, att_factor);
    //	View-space TRAVEL direction of this volume's axis, in the space Ldynamic_pos is in; the
    //	body negates it itself, as the surface accumulation arm does.
    RCache.set_c(N.Ldynamic_dir, L_dir_vs.x, L_dir_vs.y, L_dir_vs.z, 0.f);
    RCache.set_c(N.Ldynamic_color, L_clr.x, L_clr.y, L_clr.z, L_spec);
    //	The vertex body builds slices in camera space, so the projection alone reaches clip space.
    RCache.set_c(N.m_P, Device.mProject);
    const float sw = float(Device.dwWidth), sh = float(Device.dwHeight);
    RCache.set_c(N.screen_res, sw, sh, 1.f / sw, 1.f / sh);

    RCache.set_VS(g_vol_spot.vs);
    RCache.set_Geometry(g_vol_slice_geom);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 0, u32(slices) * 4, 0, u32(slices) * 2);
}

//	One accum_volumetric_lv draw, with R4's constants in R4's spaces: position and axis in WORLD
//	space, and the shadow transform taking a world position (the light-clip transform goes straight
//	under the texel adjust with no inv_view; the body rebuilds the world position through m_inv_V
//	and eye_position). `shape`/`axis`/`right`/`cone` pick the hull as the surface pass does: the
//	spot's cone, or one sphere part for a face of a point light (cone PI/2).
//	Ldynamic_color.w carries the light's LOD fade, which the body reads as an early-out. Call after
//	the pass is bound, and last: it issues the draw.
static void r5_vol_lv_draw(const Fmatrix& light_vp, float atlas, const R5SmapRect& tile, u32 shape, const Fvector& pos,
                           const Fvector& axis, const Fvector& right, float range, float cone,
                           float att_factor, const Fvector& L_clr, float lod)
{
    R5LightConstNames& N = RImplementation.Target->m_const_names;
    Fmatrix volume;
    r5_light_volume_xform(pos, axis, right, range, cone, shape, volume);
    r5_accum_volume_xforms(volume);
    Fmatrix wvp;
    wvp.mul(Device.mFullTransform, volume);
    RCache.set_c(N.m_WVP, wvp);

    Fmatrix m_shadow;
    r5_accum_shadow_xform(light_vp, atlas, tile, m_shadow);
    RCache.set_c(N.m_shadow, m_shadow);
    RCache.set_c(N.m_SMAP_res, atlas, 0.f, 0.f, 0.f);

    Fvector dir = axis;
    dir.normalize_safe();
    RCache.set_c(N.Ldynamic_pos, pos.x, pos.y, pos.z, att_factor);
    RCache.set_c(N.Ldynamic_dir, dir.x, dir.y, dir.z, -_cos(cone * 0.5f));
    RCache.set_c(N.Ldynamic_color, L_clr.x, L_clr.y, L_clr.z, lod);

    //	The body's globals. A table built by direct reflection has no handler for names the
    //	standard mapping does not own, so each is uploaded by name; names the body does not
    //	declare are skipped.
    RCache.set_c(N.m_inv_V, Device.mInvView);
    RCache.set_c(N.eye_position, Device.vCameraPosition.x, Device.vCameraPosition.y, Device.vCameraPosition.z, 1.f);
    r5_accum_set_corpus_constants();

    RCache.set_VS(g_vol_lv.vs);
    RCache.set_Geometry(g_r5_lv_geom[shape]);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 0, g_r5_lv_vcount[shape], 0, g_r5_lv_fcount[shape]);
}
//	VOLUMETRIC LIGHT CONE. The pass draws the corpus pair "accum_volumetric" (vertex and pixel),
//	resolved through the shader VFS. The renderer supplies only what it owes that pair (slice
//	geometry, per-light constants, resource aliases, sampler semantics, render state); no lighting,
//	shadow or attenuation formula is expressed here, and overrides that read a different set of
//	names are authoritative. Everything is bound by reflected NAME and skipped when absent.
//	Invariants:
//	 - The volume is positioned AT THE LIGHT: slice corners land inside the light's own
//	   camera-space bounds, so a distant light still has a cone (a camera-anchored substitute
//	   loses every light further than its radius).
//	 - The SUM is tonemapped, not each light: the pass writes raw additive HDR into the volumetric
//	   accumulator and the combine applies the curve once, since tonemap(a)+tonemap(b) !=
//	   tonemap(a+b).
//	 - Without ssfx_volumetric scene depth is attached and tested, never written, so a body that
//	   resolves occlusion by the depth test alone is still occluded by the world. With it the cones
//	   march at 1/volsize with no depth, and the body reads s_position itself.
//	 - A light contributes exactly once per sample: a point light's sub-volumes are separated by
//	   their own light frusta, passed to the vertex body as clip planes.
//	 - The image bound under s_smap is the one the uploaded m_shadow transform was built from; a
//	   mismatch is a wrong shadow, not a missing one.

//	The slice volume the vertex body consumes: one quad per slice over the unit cube, corners
//	(0,0,t) (0,1,t) (1,0,t) (1,1,t) with t stepping 0..1 across the slice count, six indices per
//	quad in the order 0,1,2,2,1,3. Declared POSITION/FLOAT3 (the body's input); the unit cube is
//	the whole stream and the light's bounds arrive as a constant, so the buffer is built once.
//
//	t is a NORMALISED ordinate over R5_VOLUMETRIC_SLICES, the denominator the light's
//	authored-quality arm normalises intensity by; changing it alone changes slice spacing and the
//	weight every slice carries. Capacity is larger, since the distance-faded arm selects its count
//	against a higher budget: the buffer holds the largest count either arm can select, so the draw
//	uses the count and fraction exactly as chosen.

//	Built on first use: the shader compiler may not be up at device creation, and a failure must
//	degrade this pass alone, never the device.
static BOOL r5_vol_slice_geom_ensure()
{
    if (g_vol_slice_tried)
        return g_vol_slice_ready;
    g_vol_slice_tried = TRUE;

    static D3DVERTEXELEMENT9 layout[] = {
        {0, 0, D3DDECLTYPE_FLOAT3, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
        D3DDECL_END(),
    };
    //	t spans 0..1 across R5_VOLUMETRIC_SLICES; slices beyond that continue the same spacing
    //	rather than rescaling it, so a draw with a larger budget gets a longer run of the same
    //	ordinate.
    Fvector verts[R5_VOLUMETRIC_SLICE_CAPACITY * 4];
    const float dt = 1.f / float(R5_VOLUMETRIC_SLICES - 1);
    for (u32 i = 0; i < R5_VOLUMETRIC_SLICE_CAPACITY; ++i)
    {
        const float t = float(i) * dt;
        verts[i * 4 + 0].set(0.f, 0.f, t);
        verts[i * 4 + 1].set(0.f, 1.f, t);
        verts[i * 4 + 2].set(1.f, 0.f, t);
        verts[i * 4 + 3].set(1.f, 1.f, t);
    }
    u16 idx[R5_VOLUMETRIC_SLICE_CAPACITY * 6];
    for (u32 i = 0; i < R5_VOLUMETRIC_SLICE_CAPACITY; ++i)
    {
        const u16 base = u16(i * 4);
        idx[i * 6 + 0] = base;
        idx[i * 6 + 1] = u16(base + 1);
        idx[i * 6 + 2] = u16(base + 2);
        idx[i * 6 + 3] = u16(base + 2);
        idx[i * 6 + 4] = u16(base + 1);
        idx[i * 6 + 5] = u16(base + 3);
    }
    if (FAILED(dx10BufferUtils::CreateVertexBuffer(&g_vol_slice_vb, verts, u32(sizeof(verts)))) ||
        FAILED(dx10BufferUtils::CreateIndexBuffer(&g_vol_slice_ib, idx, u32(sizeof(idx)))))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK vol spot: volumetric slice buffer creation failed");
        return FALSE;
    }
    g_vol_slice_geom.create(layout, g_vol_slice_vb, g_vol_slice_ib);
    if (!g_vol_slice_geom)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK vol spot: volumetric slice geometry creation failed");
        return FALSE;
    }
    g_vol_slice_ready = TRUE;
    return TRUE;
}

static void r5_vol_slice_geom_destroy()
{
    g_vol_slice_geom.destroy();
    _RELEASE(g_vol_slice_vb);
    _RELEASE(g_vol_slice_ib);
    g_vol_slice_ready = FALSE;
    g_vol_slice_tried = FALSE;
}

//	First writer of rt_vol_spot this frame clears it; later writers load. The
//	scope is opened here (with the caller's depth attachment, so the writer's
//	own bind reuses it) because the clear is a load op that only happens when
//	the scope opens.
void CRenderTarget::ensure_vol_spot_ready_for_write(ID3DDepthStencilView* zb)
{
    if (m_vol_spot_written_this_frame)
        return;
    m_vol_spot_written_this_frame = TRUE;
    r5_set_single_RT(rt_vol_spot->pRT, zb, zb != nullptr);
    RenderScopeVK.ClearNextOpen("vol spot", 0.f);
    RCache.set_RT_apply();
}

//	R4 marches the cones at 1/volsize into rt_ssfx_volumetric under ssfx_volumetric, where the blur
//	picks them up. Without a working blur nothing would read that target, so they then go to the
//	full-resolution accumulator, which is composited directly.
bool CRenderTarget::vol_cones_reduced() const
{
    return RImplementation.o.ssfx_volumetric && !m_ssfxvolblur_failed;
}

//	Binds the cone target; the frame's first cone clears it.
void CRenderTarget::vol_cones_bind()
{
    if (!vol_cones_reduced())
    {
        ensure_vol_spot_ready_for_write(rt_Depth->pZRT);
        r5_set_single_RT(rt_vol_spot->pRT, rt_Depth->pZRT, true);
        RCache.set_RT_apply();
        return;
    }
    //	As R4: no depth, since a reduced viewport against full-size depth would test the wrong
    //	pixels, and no light scissor.
    r5_set_single_RT(rt_ssfx_volumetric->pRT, nullptr);
    if (!m_ssfxvol_cones_written)
    {
        m_ssfxvol_cones_written = TRUE;
        m_vol_blur_dirty = TRUE;
        RenderScopeVK.ClearNextOpen("ssfx vol cones", 0.f);
    }
    RCache.set_RT_apply();
    RCache.set_Scissor(nullptr, "r5_light_scissor(vol cones)");
}

//	Tonemap-and-add: R4's phase_combine_volumetric, drawing the MOUNTED r3\combine_volumetric.ps,
//	the second half of the two-stage pipeline the volumetric cone pass documents above. It reads the
//	raw HDR sum every volumetric spot light wrote into rt_vol_spot this frame, applies
//	common_functions.h's tonemap ONCE against the sum (not per light), and the ONE/ONE blend
//	combine_volumetric.s asks for adds the result into rt_scene (R4's rt_Generic_0, SV_Target0/`low`)
//	and rt_bloom_src (rt_Generic_1, SV_Target1/`high`).
//	The mounted body is MRT-ONLY (its `_out` declares both targets, no define collapses it), so the
//	!m_bloom_ok arm binds one attachment and SV_Target1 lands nowhere, as D3D discards R4's second
//	output with fewer RTVs bound. That arm is reached only when the bloom target set failed to
//	allocate (Create's m_bloom_ok), a frame already degraded to the direct-swapchain composite.
//	Both halves are mounted: r3\combine_volumetric.s pairs combine_1.vs with combine_volumetric.ps and
//	this pass compiles that pair through r5_corpus_vs / r5_pp_corpus_compile into one table; no
//	engine-owned interpolant.
//	THE TONEMAP SCALE IS A VERTEX-STAGE TEXTURE READ, R4's own: combine_1.vs does
//	s_tonemap.Load(int3(0,0,0)).x and passes it as tc0.w to combine_volumetric.ps. s_tonemap binds at
//	its NATIVE reflected local t0 (no register pin), which is correct only because the per-stage
//	resource windows separate it from the pixel stage's own t0 (s_vollight): binding = base(class) +
//	128 * stage_ordinal + local, so this VS t0 is 640 and that PS t0 is 512. Without the windows
//	both would reflect to binding 0, the layout would dedupe them, and the two push-descriptor writes
//	would last-one-wins (GetLayoutEntry, vkPipeline.cpp): the cones would read the exposure texel as
//	their HDR sum or the exposure would read the HDR image. R4 has no metering-off fallback scale:
//	$user$tonemap IS rt_LUM_pool, and an unmetered frame reads the 127/255 value phase_frame_begin
//	primes it with.
//	Its vertex module is the MOUNTED r3\combine_1.vs: one handle into the r5_corpus_vs/r5_adapter_vs
//	pool, whose rule is that the vertex reflection lands in THIS pass's table, so no module is shared
//	with another pass. Two lists, one per exposure-pool parity, as the composite uses: only s_tonemap
//	differs, and here it is a VERTEX-stage texture (its reflected index carries R5_RST_VERTEX, which
//	set_Textures routes on).
static R5Pass<STextureList* [2]> g_vol_spot_combine;
//	combine_volumetric.ps's own optional reads, s_position (sky-discard depth tap) and noise_tex
//	(dither), which the vertex/pixel pair does not declare as required. Bound if present, as
//	for r5_rendertarget_pp.cpp's g_final_noise_1: an absent slot leaves the read on
//	R5's 1x1 transparent-black stand-in and costs only that term, never the pass.
static ref_texture g_vol_spot_combine_noise;

//	The tonemap-and-add pass over the volumetric accumulator owns its own readiness, not either
//	producer's: the accumulator is shared by the light cones and the sun march, and whichever is
//	available on an install must be composited. Tying it to one producer's latch would discard the
//	other's output.
static BOOL g_vol_combine_ready = FALSE;
static BOOL g_vol_combine_failed = FALSE;

//	Retires what the cone accumulate pass and the shared combine pass hold beside themselves (slice
//	geometry, noise and cookie textures) plus the combine's latches.
void r5_vol_spot_shutdown()
{
    r5_vol_slice_geom_destroy();
    g_vol_spot_combine_noise = 0;
    //	Latches, not resources: cleared so a device rebuild stands the combine back up instead of
    //	inheriting the old device's verdict.
    g_vol_combine_ready = FALSE;
    g_vol_combine_failed = FALSE;
    //	The texture lists that held them are already released, so this drops the last refs.
    g_vol_spot_lmap.destroy();
    g_vol_spot_noise.destroy();
}

//	Retires the accum_volumetric_lv pass and resets its per-draw selectors. Also the failure path of
//	vol_lv_init, so a half-built pass never lingers.
void r5_vol_lv_shutdown()
{
    g_vol_lv.release();
    g_vol_lv_tex_cur = 0;
    g_vol_lv_smap_slot = 0;
}

//	`position` is passed in because this is a file-static helper, not a CRenderTarget member, so the
//	owning target arrives as an argument like `scene`/`vol`/`lum`.
static BOOL r5_vol_combine_init(ref_rt& scene, ref_rt& vol, ref_rt (&lum)[2], ref_rt& position)
{
    if (g_vol_combine_ready)
        return TRUE;
    //	A hard failure latches so the compile is not retried every frame; a merely absent target does
    //	not, because Create may yet supply it.
    if (g_vol_combine_failed)
        return FALSE;
    if (!scene || !vol)
        return FALSE;
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    auto build = [&scene, &vol, &lum, &position]() -> BOOL
    {
        //	The MOUNTED pair combine_volumetric.s names, reflected into one table: the vertex stage's
        //	s_tonemap and the pixel stage's s_vollight must share it (parse_vk merges the two stages'
        //	views of a name). The previous handle is passed back so a re-init recycles the pool slot.
        g_vol_spot_combine.vs = r5_corpus_vs("combine_1", "r5_combine_vol_spot_vs",
                                             g_vol_spot_combine.table, g_vol_spot_combine.vs);
        if (!g_vol_spot_combine.vs)
            return FALSE;
        g_vol_spot_combine.ps = r5_pp_corpus_compile("combine_volumetric", g_vol_spot_combine.table,
                                                     "r5_combine_vol_spot");
        if (VK_NULL_HANDLE == g_vol_spot_combine.ps)
            return FALSE;
        //	The shared screen-space quad, ensured here (as g_final_geom is) because it only matters
        //	once the mounted VS that consumes it compiled.
        if (!r5_screen_geom_ensure())
            return FALSE;
        SimulatorStates combine_code;
        combine_code.set_RS(D3DRS_ZENABLE, FALSE);
        combine_code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        combine_code.set_RS(D3DRS_STENCILENABLE, FALSE);
        combine_code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
        combine_code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
        //	combine_volumetric.s: `blend (true,blend.one,blend.one)`.
        combine_code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
        combine_code.set_RS(D3DRS_DESTBLEND, D3DBLEND_ONE);
        combine_code.set_RS(D3DRS_SRCBLENDALPHA, D3DBLEND_ZERO);
        combine_code.set_RS(D3DRS_DESTBLENDALPHA, D3DBLEND_ONE);
        //	The stock body reads s_vollight through .Load alone and reflects no sampler. The SSFX body
        //	samples through smp_nofilter and smp_linear, whose wrap tiles its noise texture. The result is
        //	ignored: a body with only unknown samplers still draws, through the unbound-slot sampler.
        r5_pp_prog_samplers(g_vol_spot_combine.table, combine_code, nullptr);
        g_vol_spot_combine.state = vkState::Create(combine_code);
        if (!g_vol_spot_combine.state)
            return FALSE;
        //	Two lists, one per exposure-pool parity, as volumetric_sun_init does.
        for (u32 parity = 0; parity < 2; ++parity)
        {
            //	s_vollight is combine_volumetric.ps's name for $user$generic2, which IS the accumulator
            //	(r2_RT_generic2).
            if (!r5_bind_required_rt(g_vol_spot_combine.table, g_vol_spot_combine.tex[parity], "vol combine",
                                     "s_vollight", vol))
                return FALSE;
            //	VERTEX-stage bind at combine_1.vs's native local t0: the reflected index carries
            //	R5_RST_VERTEX, which routes it to textures_vs[] and keeps it clear of s_vollight's
            //	pixel-stage t0 under the per-stage binding windows. It is the one source of the tonemap
            //	scale, bind-if-present: a missing pool leaves the engine stand-in and costs the exposure,
            //	not the frame.
            if (lum[parity] && !r5_bind_required_rt(g_vol_spot_combine.table, g_vol_spot_combine.tex[parity],
                                                    "vol combine", "s_tonemap", lum[parity]))
                return FALSE;
            //	s_position, bind-if-present: combine_volumetric.ps's optional sky-discard read
            //	`s_position.Sample(...).z`. Absent, the transparent-black stand-in reads z = 0, so
            //	`_depth < 0.001` is true for EVERY pixel and the discard multiplier is always 1.0: sky
            //	pixels never drop out of the volumetric-fog additive term (the SURFACE colour is unaffected).
            //	The required s_vollight bind above created this parity's list.
            if (position)
                r5_bind_rt(*g_vol_spot_combine.tex[parity], g_vol_spot_combine.table, "s_position", position);
            //	noise_tex: the SSFX body dithers the volumetric term with it, and SSFX's
            //	combine_volumetric.s binds it to fx\blue_noise. The stock body does not declare it. Without
            //	the asset the slot gets an explicit black stand-in, so the dither term is 0.
            if (const R_constant* C = g_vol_spot_combine.table.get("noise_tex"))
            {
                string_path fn;
                const bool real_asset = !!g_vol_spot_combine_noise ||
                                        FS.exist(fn, "$game_textures$", "fx\\blue_noise", ".dds");
                if (real_asset && !g_vol_spot_combine_noise)
                    g_vol_spot_combine_noise.create("fx\\blue_noise");
                if (!g_vol_spot_combine.tex[parity])
                    g_vol_spot_combine.tex[parity] = xr_new<STextureList>();
                const ref_texture& bound = real_asset ? g_vol_spot_combine_noise : r5_black_texture();
                r5_bind_tex(*g_vol_spot_combine.tex[parity], *C, bound);
                if (RenderDebug::Enabled() && 0 == parity)
                {
                    static bool s_noise_tex_logged = false;
                    if (!s_noise_tex_logged)
                    {
                        s_noise_tex_logged = true;
                        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                                    "VK vol combine: noise_tex %s",
                                    real_asset ? "bound to fx\\blue_noise"
                                               : "fx\\blue_noise.dds not found in $game_textures$ - bound to black, no dither");
                    }
                }
            }
        }
        return TRUE;
    };
    if (!build())
    {
        g_vol_combine_failed = TRUE;
        return FALSE;
    }

    g_vol_combine_ready = TRUE;
    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol combine: ready");
    return TRUE;
}

BOOL CRenderTarget::vol_spot_init()
{
    if (m_vol_spot_ready)
        return TRUE;

    if (!r5_rt_has_image(rt_vol_spot) || !r5_rt_has_image(rt_spot_smap))
        return FALSE;

    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	The mounted pair, reflected into one table: the vertex stage's volume bounds and clip planes
    //	and the pixel stage's light constants are addressed by the same names from one call site.
    //	The previous handle is passed back so a re-init recycles the pool slot.
    g_vol_spot.vs = r5_corpus_vs("accum_volumetric", "r5_vol_spot_vs", g_vol_spot.table,
                                 g_vol_spot.vs);
    if (!g_vol_spot.vs)
        return FALSE;
    for (u32 b = 0; b < 4; ++b)
    {
        R5SmapSizeScope smap(g_r5_smap_bucket_sizes[b]);
        g_vol_spot.ps_bucket[b] = r5_pp_corpus_compile("accum_volumetric", g_vol_spot.table, "r5_vol_spot");
        if (VK_NULL_HANDLE == g_vol_spot.ps_bucket[b])
            return FALSE;
    }
    //	The spot atlas variant: SMAP_size stays the configured atlas edge.
    g_vol_spot.ps_bucket[R5_VOL_ATLAS_PS] =
        r5_pp_corpus_compile("accum_volumetric", g_vol_spot.table, "r5_vol_spot");
    if (VK_NULL_HANDLE == g_vol_spot.ps_bucket[R5_VOL_ATLAS_PS])
        return FALSE;
    if (!r5_vol_slice_geom_ensure())
        return FALSE;

    //	Depth TESTED but not written, additive, unculled: the slices are camera-facing quads drawn in
    //	arbitrary order, and a body that resolves occlusion by depth test alone needs the test live.
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, TRUE);
    code.set_RS(D3DRS_ZFUNC, D3DCMP_LESSEQUAL);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
    code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
    code.set_RS(D3DRS_DESTBLEND, D3DBLEND_ONE);
    //	Colour only: the accumulator's alpha belongs to whoever else writes it.
    code.set_RS(D3DRS_COLORWRITEENABLE,
                D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN | D3DCOLORWRITEENABLE_BLUE);
    //	Bank samplers by name, each at its own reflected slot. Which a body declares is the body's
    //	business (an override may reach the position target through a point sampler, the cookie
    //	through a tiling one, or neither).
    if (!r5_pp_prog_samplers(g_vol_spot.table, code, nullptr))
        return FALSE;
    if (const R_constant* J = g_vol_spot.table.get("smp_jitter"))
        r5_set_sampler(code, u32(J->samp.index), D3DTEXF_POINT, D3DTADDRESS_WRAP);
    //	The shadow comparison sampler is required: a body with no depth compare has no shadow term,
    //	and this pass is reached only for lights that cast one.
    if (!r5_prog_smp_smap(g_vol_spot.table, code))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK vol spot: 'smp_smap' missing from reflection");
        return FALSE;
    }
    g_vol_spot.state = vkState::Create(code);
    if (!g_vol_spot.state)
        return FALSE;

    g_vol_spot.tex[0] = xr_new<STextureList>();
    g_vol_spot.tex[1] = xr_new<STextureList>();
    //	Bound only when the resolved body declares the name: a body that resolves occlusion by depth
    //	test alone never samples the position target, and one without a cookie term never samples
    //	s_lmap; neither absence is an error.
    r5_bind_pair(g_vol_spot.tex, g_vol_spot.table, "s_position", rt_Position->pTexture);
    //	The pass's fixed cookie, resolved through the texture registry so an override is honoured.
    if (!g_vol_spot_lmap)
        g_vol_spot_lmap.create("lights\\lights_spot01");
    r5_bind_pair(g_vol_spot.tex, g_vol_spot.table, "s_lmap", g_vol_spot_lmap);
    //	Unbound, both reads of the noise return black and the noise factor is a flat 0.5: no grain, and
    //	dimmer cones than DX11's. A body that does not read it (SSS) loads and binds nothing.
    if (g_vol_spot.table.get("s_noise"))
    {
        if (!g_vol_spot_noise)
            g_vol_spot_noise.create("fx\\fx_noise");
        r5_bind_pair(g_vol_spot.tex, g_vol_spot.table, "s_noise", g_vol_spot_noise);
    }
    //	Required: the shadow image the per-draw m_shadow matrix is built against. Its slot is kept
    //	because the draw site repoints it (spot map, or the map of the sub-volume being drawn).
    {
        const R_constant* C =
            r5_require_constant(g_vol_spot.table, "s_smap", "VK vol spot: 's_smap' missing from reflection");
        if (!C)
            return FALSE;
        g_vol_spot_smap_slot = u32(C->samp.index);
        r5_bind_tex(*g_vol_spot.tex[0], *C, rt_spot_smap->pTexture);
        r5_bind_tex(*g_vol_spot.tex[1], *C, rt_spot_smap->pTexture);
    }

    //	The cone needs the combine too, so it is stood up in the same call.
    if (!r5_vol_combine_init(rt_scene, rt_vol_spot, rt_LUM_pool, rt_Position))
        return FALSE;

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol spot: ready");
    return TRUE;
}

//	Sets up the accum_volumetric_lv pass (see g_vol_lv.table). Called lazily from phase_accumulate
//	the first frame pfx_volumetric_mode is 1, after vol_spot_init (it accumulates into the same
//	target and is combined by the same phase_volumetric_spot), and latched on failure like every
//	best-effort pass here: FALSE leaves the slice pass in charge.
//
//	R4 binds only s_position, s_smap and three samplers for this element and renders with no depth
//	test, no stencil, additive ONE/ONE, CULL_CW (the hull's back faces, so the march ends at the far
//	side of the volume when the scene is deeper than it).
BOOL CRenderTarget::vol_lv_init()
{
    if (m_vol_lv_ready)
        return TRUE;
    if (!m_vol_spot_ready || !r5_rt_has_image(rt_vol_spot) || !r5_rt_has_image(rt_spot_smap) || !rt_Position)
        return FALSE;
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    auto build = [this]() -> BOOL
    {
        g_vol_lv.vs = r5_corpus_vs("pfx_volumetric_light", "r5_vol_lv_vs", g_vol_lv.table, g_vol_lv.vs);
        if (!g_vol_lv.vs)
            return FALSE;
        for (u32 b = 0; b < 4; ++b)
        {
            R5SmapSizeScope smap(g_r5_smap_bucket_sizes[b]);
            g_vol_lv.ps_bucket[b] = r5_pp_corpus_compile("pfx_volumetric_light", g_vol_lv.table, "r5_vol_lv");
            if (VK_NULL_HANDLE == g_vol_lv.ps_bucket[b])
                return FALSE;
        }
        g_vol_lv.ps_bucket[R5_VOL_ATLAS_PS] =
            r5_pp_corpus_compile("pfx_volumetric_light", g_vol_lv.table, "r5_vol_lv");
        if (VK_NULL_HANDLE == g_vol_lv.ps_bucket[R5_VOL_ATLAS_PS])
            return FALSE;

        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, FALSE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        code.set_RS(D3DRS_STENCILENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_CW);
        code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
        code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
        code.set_RS(D3DRS_DESTBLEND, D3DBLEND_ONE);
        code.set_RS(D3DRS_COLORWRITEENABLE,
                    D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN | D3DCOLORWRITEENABLE_BLUE);
        if (!r5_pp_prog_samplers(g_vol_lv.table, code, nullptr))
            return FALSE;
        //	R4's smp_smap: the depth comparison the eight taps rely on.
        if (!r5_prog_smp_smap(g_vol_lv.table, code))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK vol lv: 'smp_smap' missing from reflection");
            return FALSE;
        }
        g_vol_lv.state = vkState::Create(code);
        if (!g_vol_lv.state)
            return FALSE;

        g_vol_lv.tex[0] = xr_new<STextureList>();
        g_vol_lv.tex[1] = xr_new<STextureList>();
        if (const R_constant* C = g_vol_lv.table.get("s_position"))
            for (STextureList* list : g_vol_lv.tex)
                r5_bind_tex(*list, *C, rt_Position->pTexture);
        const R_constant* C =
            r5_require_constant(g_vol_lv.table, "s_smap", "VK vol lv: 's_smap' missing from reflection");
        if (!C)
            return FALSE;
        g_vol_lv_smap_slot = u32(C->samp.index);
        r5_bind_tex(*g_vol_lv.tex[0], *C, rt_spot_smap->pTexture);
        r5_bind_tex(*g_vol_lv.tex[1], *C, rt_spot_smap->pTexture);
        return TRUE;
    };
    if (!build())
    {
        r5_vol_lv_shutdown();
        return FALSE;
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol lv: ready");
    return TRUE;
}

//	Hands the render target back to the light loop after a volumetric draw, loading rather than
//	clearing (as the pack restore after the shadow pass) so earlier lights' contributions survive. The
//	scene depth-stencil comes back with it, unconditionally: the mask passes that confine the next
//	light test depth and write the stencil marker, and a colour-only rebind silently disables both.
static void r5_vol_restore_accumulator(R5AccumLight& al, const ref_rt& accumulator, const ref_rt& depth)
{
    r5_set_single_RT(accumulator->pRT, depth->pZRT, true);
    RCache.set_RT_apply();
    if (al.have_rect)
        RCache.set_Scissor(&al.rect, "r5_light_scissor(vol restore)");
}

//	Colour, quality and slice count of one light's slice march, composed in the order the light's own
//	volumetric settings apply. Two arms (the distance-faded one and the light's authored quality), each
//	with its own slice budget and normalising denominator, so slice count trades resolution for cost
//	without changing how bright the volume reads.
struct R5VolBudget
{
    Fvector clr; // without the LOD fade: each volume applies its own
    int slices;
    float quality;
};

static R5VolBudget r5_vol_slice_budget(CLight_R5* L, BOOL is_spot, float intensity)
{
    const Fcolor& vclr = L->get_color();
    Fvector L_clr;
    L_clr.set(vclr.r, vclr.g, vclr.b);
    L_clr.mul(L->get_volumetric_distance());

    int slices = 0;
    float quality = 0.f;
    if (ps_ssfx_volumetric.x <= 0.f)
    {
        quality = L->get_volumetric_quality();
        slices = int(float(R5_VOLUMETRIC_SLICES) * quality);
        slices = _max(10, slices);
        quality = float(slices) / float(R5_VOLUMETRIC_SLICES);
        L_clr.mul(intensity);
        L_clr.mul(1.f / quality);
    }
    else
    {
        //	The dim applies to a light whose volume is tiled by sub-volumes and to the player's lamp,
        //	which is modelled far brighter than its in-cone contribution should read at eye distance.
        const float dim = (!is_spot || L->get_is_playerlight()) ? 0.2f : 1.f;
        quality = ps_ssfx_volumetric.z;
        slices = int(24.f * quality);
        L_clr.mul(intensity * dim);
        L_clr.mul(1.f / quality);
        quality = float(slices) / float(R5_VOLUMETRIC_SLICE_BUDGET);
    }
    //	Buffer bound only: the slice geometry is sized to the largest count either arm can select, so
    //	this never fires for an in-range setting; it stops an out-of-range console value indexing past
    //	the buffer. The count and the fraction the colour was normalised by stay as selected.
    slices = _min(slices, int(R5_VOLUMETRIC_SLICE_CAPACITY));
    return {L_clr, slices, quality};
}

#if XR_PROFILER_ENABLED
//	Point light faces drawn as cones, by either volumetric mode. Their cost scales with faces, not lights. Render thread
//	only.
static u32 s_diag_point_cone_faces = 0;
u32 r5_vol_take_point_cone_faces()
{
    const u32 faces = s_diag_point_cone_faces;
    s_diag_point_cone_faces = 0;
    return faces;
}
#endif

//	One slice march per rendered face of a shadowed point light, each sampling its own face map and
//	clipped to that face's frustum. Returns the number of sub-volumes drawn.
static u32 r5_vol_draw_point_faces(CRenderTarget& rt, R5AccumFrame& af, R5AccumLight& al, CLight_R5* L,
                                   const R5VolBudget& budget, float att_factor)
{
    const float vol_distance = L->get_volumetric_distance();
    const Fvector& posWS = L->get_position();
    u32 point_face_draws = 0;
    for (u32 f = 0; f < 6; ++f)
    {
        if (!al.face_rendered[f] || !rt.rt_point_smap[f])
            continue;
        //	Each sub-volume samples its OWN depth image, so each draw needs a pointer-distinct list.
        g_vol_spot_tex_cur ^= 1;
        STextureList* vol_pt_tex = g_vol_spot.tex[g_vol_spot_tex_cur];
        for (auto& kv : *vol_pt_tex)
        {
            if (kv.first != g_vol_spot_smap_slot)
                continue;
            kv.second = rt.rt_point_smap[f]->pTexture;
            break;
        }
        r5_set_pass(g_vol_spot.state,
                    g_vol_spot.ps_bucket[r5_smap_bucket_index(rt.rt_point_smap[f]->dwWidth)],
                    "r5_vol_spot", &g_vol_spot.table, vol_pt_tex);
        Fvector sphere_P;
        float sphere_R;
        r5_light_spatial_sphere(R5_LV_SPHERE_PART, posWS, r5_lv_face_axis[f],
                                L->get_range(), PI_DIV_2, sphere_P, sphere_R);
        //	This sub-volume's own fade: R4 evaluates get_LOD on the OMNIPART child that draws this
        //	wedge, whose registration sphere is the face sphere derived just above for the slice march,
        //	so one sphere drives both. Ldynamic_color.w stays u_diffuse2s of the ALREADY-faded colour,
        //	the roughpow drive the mounted closure reads (see the surface arm).
        const float face_vol_lod =
            CLight_R5::lod_from_sphere(sphere_P, sphere_R);
        Fvector face_L_clr = budget.clr;
        face_L_clr.mul(face_vol_lod);
        const float face_L_spec = u_diffuse2s(face_L_clr);
        //	This wedge's OWN axis in the view space posVS is in, matching the face_xform[f] handed in
        //	beside it, not the parent light's aim, which would fall the whole decomposition off
        //	against one face's direction.
        Fvector face_dir_vs;
        Device.mView.transform_dir(face_dir_vs, r5_lv_face_axis[f]);
        face_dir_vs.normalize_safe();
        r5_vol_draw_slices(al.face_xform[f], af.inv_view,
                           float(rt.rt_point_smap[f]->dwWidth),
                           r5_whole_map_tile(rt.rt_point_smap[f]->dwWidth), posWS, sphere_P,
                           sphere_R, vol_distance, budget.quality, budget.slices, al.posVS,
                           face_dir_vs, att_factor, face_L_clr, face_L_spec);
        ++point_face_draws;
    }
    //	Both lists go back to the spot map immediately: the next light through this pass alternates
    //	onto one of them and must not inherit a sub-volume's image.
    for (u32 list_i = 0; list_i < 2; ++list_i)
        for (auto& kv : *g_vol_spot.tex[list_i])
            if (kv.first == g_vol_spot_smap_slot)
            {
                kv.second = rt.rt_spot_smap->pTexture;
                break;
            }
#if XR_PROFILER_ENABLED
    s_diag_point_cone_faces += point_face_draws;
#endif
    return point_face_draws;
}

//	pfx_volumetric_mode 1: R4's accum_volumetric_lv in place of the slice stack, for a
//	spot with its shadow map or the faces of a point light that rendered one.
void CRenderTarget::accum_volumetric_lv(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L, float intensity)
{
    const Fcolor& lvc = L->get_color();
    const float lv_range = L->get_range();
    const float lv_dist = L->get_volumetric_distance();
    const float lv_att_R = lv_dist * lv_range * .95f;
    const float lv_att = (lv_att_R > EPS_S) ? 1.f / (lv_att_R * lv_att_R) : 0.f;
    const Fvector& lv_pos = L->get_position();
    Fvector lv_base;
    lv_base.set(lvc.r, lvc.g, lvc.b);
    lv_base.mul(intensity * lv_dist * 0.33f);
    u32 lv_draws = 0;
    if (al.is_spot)
    {
        STextureList* lv_tex = g_vol_lv.tex[g_vol_lv_tex_cur];
        g_vol_lv_tex_cur ^= 1;
        r5_set_pass(g_vol_lv.state, g_vol_lv.ps_bucket[R5_VOL_ATLAS_PS],
                    "r5_vol_lv", &g_vol_lv.table, lv_tex);
        const float lv_lod = L->get_LOD();
        Fvector lv_clr = lv_base;
        lv_clr.mul(lv_lod);
        r5_vol_lv_draw(al.light_vp, float(rt_spot_smap->dwWidth), al.tile, R5_LV_CONE, lv_pos,
                       L->get_direction(), L->get_right(), lv_range, L->get_cone(),
                       lv_att, lv_clr, lv_lod);
        ++lv_draws;
    }
    else
    {
        const Fvector lv_no_roll = {0.f, 0.f, 0.f};
        for (u32 f = 0; f < 6; ++f)
        {
            if (!al.face_rendered[f] || !rt_point_smap[f])
                continue;
            //	Each face samples its OWN depth image, so each draw takes a pointer-distinct list (see
            //	g_vol_spot.tex).
            g_vol_lv_tex_cur ^= 1;
            STextureList* lv_tex = g_vol_lv.tex[g_vol_lv_tex_cur];
            for (auto& kv : *lv_tex)
            {
                if (kv.first != g_vol_lv_smap_slot)
                    continue;
                kv.second = rt_point_smap[f]->pTexture;
                break;
            }
            r5_set_pass(g_vol_lv.state,
                        g_vol_lv.ps_bucket[r5_smap_bucket_index(rt_point_smap[f]->dwWidth)],
                        "r5_vol_lv", &g_vol_lv.table, lv_tex);
            Fvector lv_sphere_P;
            float lv_sphere_R;
            r5_light_spatial_sphere(R5_LV_SPHERE_PART, lv_pos, r5_lv_face_axis[f], lv_range,
                                    PI_DIV_2, lv_sphere_P, lv_sphere_R);
            const float lv_lod = CLight_R5::lod_from_sphere(lv_sphere_P, lv_sphere_R);
            Fvector lv_clr = lv_base;
            lv_clr.mul(lv_lod);
            r5_vol_lv_draw(al.face_xform[f], float(rt_point_smap[f]->dwWidth),
                           r5_whole_map_tile(rt_point_smap[f]->dwWidth), R5_LV_SPHERE_PART,
                           lv_pos, r5_lv_face_axis[f], lv_no_roll, lv_range, PI_DIV_2,
                           lv_att, lv_clr, lv_lod);
            ++lv_draws;
        }
        //	Both lists go back to the spot map: the next light through this pass alternates onto one of
        //	them and must not inherit a face's image.
        for (u32 list_i = 0; list_i < 2; ++list_i)
            for (auto& kv : *g_vol_lv.tex[list_i])
                if (kv.first == g_vol_lv_smap_slot)
                {
                    kv.second = rt_spot_smap->pTexture;
                    break;
                }
    }
    //	The same restore and counting the slice path ends with; the SSFX combine's "a local cone drew
    //	this frame" latch reads these counters.
    r5_vol_restore_accumulator(al, rt_Accumulator, rt_Depth);
    if (lv_draws > 0)
    {
        if (al.is_spot)
        {
            ++af.n_vol_spot;
            ++af.n_vol_spot_shadowed_draws;
        }
        else
        {
            ++af.n_vol_point;
            ++af.n_vol_point_shadowed;
#if XR_PROFILER_ENABLED
            s_diag_point_cone_faces += lv_draws;
#endif
        }
    }
}

//	One light's volumetric cone: the census tallies, the admission gate, then either the lv
//	pass or the slice march, ending with the light accumulator and scissor restored.
void CRenderTarget::accum_light_volumetric(R5AccumFrame& af, R5AccumLight& al, CLight_R5* L)
{
    //	Volumetric cone, for both light types.
    //
    //	The draw MUST happen here, not in the combine phase: rt_spot_smap still holds THIS light's
    //	tile at this point in the loop, and the next pack's atlas clear overwrites it.
    if (al.is_spot)
    {
        ++af.n_vol_considered;
        if (al.shadowed)
            ++af.n_vol_shadowed;
        if (L->draws_volumetric_cone())
            ++af.n_vol_capable;
    }
    else
    {
        ++af.n_vol_point_considered;
        if (L->draws_volumetric_cone())
            ++af.n_vol_point_capable;
    }
    //	Admission, as R4: R4 reaches its volumetric cone from exactly one place, the shadowed-spot
    //	block, so a light it never flagged shadowing gets no cone however its volumetric flag is set.
    //	is_shadowing() is that term, a per-light configuration flag.
    if (!(L->is_shadowing() && m_vol_spot_ready && L->draws_volumetric_cone()))
        return;
    //	Every arm below samples a depth map of this frame: the spot's own tile, or a point light's
    //	rendered faces. A light without one draws nothing, so it must not bind (and clear) the cone
    //	target.
    if (al.is_spot ? !al.shadowed : !(al.point_shadow_active && al.point_any_face))
        return;
    R5_PHASE(R5P_vol_spot); // doubles as the point-cone timer - see r5_phase.h's R5P_vol_spot comment
    //	R4's legacy distance fade (accum_spot, both SSFX arms), live whenever ps_ssfx_volumetric.x is
    //	positive. R4's input is L->vis.distance, which light::vis_update sets to the camera's distance
    //	to the light's REGISTRATION-SPHERE CENTRE, not its position: for a cone that centre sits up to
    //	a whole enclosing-sphere radius down the beam, so metering from the position fades a spot by
    //	tens of metres of the wrong distance. These lights carry no spatial node;
    //	CLight_R5::registration_sphere (r5_light.h) rebuilds the sphere light::spatial_move would have
    //	registered. The falloff has no is_spot term; it serves both types.
    float intensity = ps_ssfx_volumetric.y;
    BOOL volumetric = TRUE;
    if (ps_ssfx_volumetric.x > 0.f)
    {
        Fvector vis_sphere_P;
        float vis_sphere_R;
        L->registration_sphere(vis_sphere_P, vis_sphere_R);
        const float dist = Device.vCameraPosition.distance_to(vis_sphere_P);
        const float falloff = ps_ssfx_volumetric.y -
                              std::min(std::max((dist - 20.f) * 0.01f, 0.f), 1.f) * ps_ssfx_volumetric.y;
        intensity = falloff;
        volumetric = falloff > 0.f;
    }
    if (!volumetric)
        return;

    //	pfx_volumetric_mode 1: R4's accum_volumetric_lv in place of the slice stack, for the same
    //	lights. The colour composes as R4's lv body does (colour * intensity * distance * LOD * 0.33,
    //	the 0.33 being its comparability scale against the SSFX volumetric, with no slice-quality or
    //	dim term), and the LOD fade rides in Ldynamic_color.w, where the body reads it. A face's LOD is
    //	its own sphere's, as in the slice pass.
    if (1 == ps_pfx_volumetric_mode && m_vol_lv_ready)
    {
        R5_GPU_SUBZONE_W(al.is_spot ? L"vol/cone spot" : L"vol/cone point");
        vol_cones_bind();
        accum_volumetric_lv(af, al, L, intensity);
        return;
    }

    const R5VolBudget budget = r5_vol_slice_budget(L, al.is_spot, intensity);
    if (budget.slices <= 0)
        return;
    //	Below every early return, so a light that draws no cone leaves no empty zone
    R5_GPU_SUBZONE_W(al.is_spot ? L"vol/cone spot" : L"vol/cone point");
    vol_cones_bind();
    //	The light's distance fade for the single-volume spot arm below. A shadowed point light's
    //	sub-volumes do NOT use it: R4 runs accum_volumetric once per OMNIPART child, so each wedge
    //	fades by its own face sphere (r5_vol_draw_point_faces).
    Fvector L_clr = budget.clr;
    L_clr.mul(L->get_LOD());
    const float L_spec = u_diffuse2s(L_clr);
    const float vol_distance = L->get_volumetric_distance();

    //	Attenuation reach: the light's own range, shortened by its volumetric distance and by the same
    //	margin the surface pass applies.
    const float att_R = vol_distance * L->get_range() * .95f;
    const float att_factor = (att_R > EPS_S) ? 1.f / (att_R * att_R) : 0.f;
    const Fvector& posWS = L->get_position();

    if (!al.is_spot)
    {
        //	Counted only when at least one face issued a real r5_vol_draw_slices call: point_any_face
        //	says a face's capture ran, not that its sub-volume draw fired.
        if (r5_vol_draw_point_faces(*this, af, al, L, budget, att_factor) > 0)
        {
            ++af.n_vol_point;
            ++af.n_vol_point_shadowed;
        }
    }
    else
    {
        STextureList* vol_sp_tex = g_vol_spot.tex[g_vol_spot_tex_cur];
        g_vol_spot_tex_cur ^= 1;
        r5_set_pass(g_vol_spot.state, g_vol_spot.ps_bucket[R5_VOL_ATLAS_PS],
                    "r5_vol_spot", &g_vol_spot.table, vol_sp_tex);
        Fvector sphere_P;
        float sphere_R;
        r5_light_spatial_sphere(R5_LV_CONE, posWS, L->get_direction(),
                                L->get_range(), L->get_cone(), sphere_P, sphere_R);
        //	The spot's own aim in view space, the space posVS is in.
        Fvector spot_dir_vs;
        Device.mView.transform_dir(spot_dir_vs, L->get_direction());
        spot_dir_vs.normalize_safe();
        r5_vol_draw_slices(al.light_vp, af.inv_view,
                           float(rt_spot_smap->dwWidth), al.tile,
                           posWS, sphere_P, sphere_R, vol_distance, budget.quality, budget.slices,
                           al.posVS, spot_dir_vs, att_factor, L_clr, L_spec);
        ++af.n_vol_spot;
        ++af.n_vol_spot_shadowed_draws;
    }

    r5_vol_restore_accumulator(al, rt_Accumulator, rt_Depth);
}

//	VOLUMETRIC SUN SHAFTS. The pass draws the corpus pass pair R4 selects for volumetric sun shafts
//	(the mounted sun vertex body with the volumetric-sun pixel body or its min/max twin), resolved
//	through the shader VFS. The renderer supplies the screen quad, constants, resource aliases,
//	sampler semantics and state; the resolved bodies own every formula (ray count, jitter, saturation
//	remap, fog fade), none reproduced here.
//	Invariants:
//	 - The quad reaches the rasteriser as CLIP-SPACE geometry: corners at +-1, z a clip-space depth,
//	   so the transform the vertex body applies must be identity. The same body derives the pass's
//	   screen texgen from that product, so the identity must be uploaded to both.
//	 - The march samples the COARSEST sun cascade: the ray runs the full view distance, and a near
//	   cascade would leave most of it off the map.
//	 - The shadow transform maps VIEW space, the space the corpus hands its body after
//	   reconstructing position from the G-buffer.
//	 - Output is raw additive radiance into the volumetric accumulator, not a tonemapped colour: the
//	   volumetric combine applies the curve once over the sum of every volumetric producer, so this
//	   pass MUST run before that combine.
//	 - Variant selection is per frame, never per install: the min/max body is used exactly on frames
//	   that reduction was built, the plain body otherwise; an install where the min/max body does not
//	   resolve keeps the plain one every frame.

//	One variant. Vertex and pixel stages share a table because they share names; each variant
//	compiles its own vertex module so its vertex reflection lands in its own table.
using R5VolSunPass = R5Pass<>;
static R5VolSunPass g_vol_sun;
//	Optional. When it fails to stand up the pass runs the plain variant every frame. The stock file
//	defines USE_MINMAX_SM and includes the plain one.
static R5VolSunPass g_vol_sun_minmax;
//	The screen quad, over the shared dynamic vertex stream and quad index buffer. Declared POSITION
//	rather than a transformed-position usage: that is the input the corpus vertex body takes, and the
//	layout builder matches declarations to shader inputs by semantic name.
static ref_geom g_vol_sun_geom;
//	The mounted ssfx_volumetric_combine stage. Stood up by the SSFX volumetric blur section of
//	r5_rendertarget_ssfx.cpp (ssfxvolcombine_init); defined here because phase_volumetric_spot,
//	later in this file, consumes it.
R5Pass<> g_ssfxvolcombine;

//	The geometry wraps the shared dynamic stream and index buffer, which device teardown frees, so
//	the reference must not outlive it.
void r5_volsun_shutdown()
{
    g_vol_sun_geom.destroy();
}

//	Stands up one variant. `required` is FALSE for the min/max twin: an install whose corpus has no
//	such body is not broken, it just always takes the plain path.
static BOOL r5_vol_sun_variant(R5VolSunPass& pass, LPCSTR ps_name, LPCSTR dbg,
                               ref_rt& smap_far, ref_rt& smap_minmax, ref_rt& position,
                               const ref_texture& jitter, BOOL required)
{
    pass.vs = r5_corpus_vs("accum_sun", dbg, pass.table, pass.vs);
    if (!pass.vs)
        return r5_drop_variant(pass, required);
    pass.ps = r5_pp_corpus_compile(ps_name, pass.table, dbg);
    if (VK_NULL_HANDLE == pass.ps)
        return r5_drop_variant(pass, required);

    //	No depth attachment and no depth test: the march resolves its own occlusion from the position
    //	target. Additive, as one contributor to a sum. Back-face culled, as R4 asks for this draw.
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_CCW);
    code.set_RS(D3DRS_ALPHABLENDENABLE, TRUE);
    code.set_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
    code.set_RS(D3DRS_DESTBLEND, D3DBLEND_ONE);
    //	Bank samplers at their own reflected slots; which the resolved body declares is its business.
    if (!r5_pp_prog_samplers(pass.table, code, nullptr))
        return r5_drop_variant(pass, required);
    if (const R_constant* J = pass.table.get("smp_jitter"))
        r5_set_sampler(code, u32(J->samp.index), D3DTEXF_POINT, D3DTADDRESS_WRAP);
    //	The shadow comparison sampler, programmed when the body kept it. A body that resolves its own
    //	depth compare (the mounted atmospherics march Gathers s_smap through smp_nofilter and reaches
    //	SampleCmp only in an edge-tap branch its defines compile out) never reflects smp_smap, and DXC
    //	drops the name: absent is a legitimate body, not a broken install. The s_smap check below is
    //	the real gate on a depth source.
    r5_prog_smp_smap(pass.table, code);
    pass.state = vkState::Create(code);
    if (!pass.state)
        return r5_drop_variant(pass, required);

    xr_delete(pass.tex);
    pass.tex = xr_new<STextureList>();
    //	The shadow image is the one input this pass cannot do without.
    R_constant* C_smap = pass.table.get("s_smap");
    if (!C_smap || !smap_far)
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK volumetric shafts: 's_smap' unavailable for %s", dbg);
        return r5_drop_variant(pass, required);
    }
    r5_bind_tex(*pass.tex, *C_smap, smap_far->pTexture);
    //	The rest are declared by some bodies and not others.
    if (position)
        r5_bind_loaded_tex(*pass.tex, pass.table, "s_position", position->pTexture);
    if (smap_minmax)
        r5_bind_loaded_tex(*pass.tex, pass.table, "s_smap_minmax", smap_minmax->pTexture);
    r5_bind_loaded_tex(*pass.tex, pass.table, "jitter0", jitter);
    return TRUE;
}

BOOL CRenderTarget::volumetric_sun_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    if (!r5_rt_has_image(rt_smap[2]) || !r5_rt_has_image(rt_vol_spot))
        return FALSE;

    //	The quad this pass draws. Position is four floats because the corpus vertex entry takes a
    //	float4; the two texture coordinate sets and the colour are declared because the shared vertex
    //	struct carries them, and a body that ignores one never reflects it.
    if (!g_vol_sun_geom)
    {
        static D3DVERTEXELEMENT9 layout[] = {
            {0, 0, D3DDECLTYPE_FLOAT4, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
            {0, 16, D3DDECLTYPE_D3DCOLOR, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_COLOR, 0},
            {0, 20, D3DDECLTYPE_FLOAT2, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_TEXCOORD, 0},
            {0, 28, D3DDECLTYPE_FLOAT2, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_TEXCOORD, 1},
            D3DDECL_END(),
        };
        g_vol_sun_geom.create(layout, RCache.Vertex.Buffer(), RCache.QuadIB);
        if (!g_vol_sun_geom)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK volumetric shafts: quad geometry creation failed");
            return FALSE;
        }
    }

    r5_sun_jitter_ensure();
    if (!r5_vol_sun_variant(g_vol_sun, "accum_volumetric_sun_nomsaa", "r5_volumetric_sun",
                            rt_smap[2], rt_smap_minmax, rt_Position, r5_shared_sun_jitter(), TRUE))
        return FALSE;
    //	Best effort, silent when absent, and never attempted when the mode resolves OFF for this
    //	session: rt_smap_minmax is never created then (its own Create()-time gate), so a compiled but
    //	unusable minmax body would be dead weight. MMSM_OFF is a session-level verdict, the one
    //	rt_smap_minmax's Create() gate reads, NOT the per-frame r5_use_minmax_sm_this_frame() decision,
    //	which still runs every frame.
    if (CRender::MMSM_OFF != r5_minmax_sm_mode())
        r5_vol_sun_variant(g_vol_sun_minmax, "accum_volumetric_sun_minmax",
                           "r5_volumetric_sun_minmax", rt_smap[2], rt_smap_minmax, rt_Position,
                           r5_shared_sun_jitter(), FALSE);

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK volumetric shafts: ready (minmax variant %s)",
                (VK_NULL_HANDLE != g_vol_sun_minmax.ps) ? "present" : "absent");
    return TRUE;
}

//	R4's own gate: the mode must be one of the two that select a marched shaft, the quality knob
//	non-zero, the far cascade present and the sun enabled. Zero intensity integrates to black over
//	every sample, so it is skipped for cost alone.
void CRenderTarget::phase_volumetric_sun()
{
    if (!Valid() || !rt_vol_spot || !rt_Position || r__vkdebug_gbuffer)
        return;
    if (u32(R2SS_VOLUMETRIC) != ps_sunshafts_mode && u32(R2SS_COMBINE_SUNSHAFTS) != ps_sunshafts_mode)
        return;
    if (0 == ps_r_sun_shafts)
        return;
    if (!rt_smap[2] || !RImplementation.m_bSUN)
        return;
    const auto& env = *g_pGamePersistent->Environment().CurrentEnv;
    if (env.m_fSunShaftsIntensity <= 0.001f)
        return;

    if (!r5_stage_ensure(m_volsun_ready, m_volsun_failed, [&]
                         {
                             return volumetric_sun_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK volumetric shafts: setup failed, volumetric mode disabled");
                         }))
        return;

    //	The march samples the far map, so its min/max body needs a reduction of that map. The target
    //	holds the near cascade's, whose readers have all run, and is rebuilt from the far one here.
    //	Only a frame whose near reduction was built has the pipeline ready and a far map the target
    //	can cover (phase_smap_minmax_build).
    const bool minmax = m_smap_minmax_generated && VK_NULL_HANDLE != g_vol_sun_minmax.ps;
    if (minmax)
        r5_minmax_reduce(rt_smap_minmax, g_r5_minmax.tex[R5_MINMAX_FAR]);
    R5VolSunPass& pass = minmax ? g_vol_sun_minmax : g_vol_sun;
    const bool mounted_combine =
        m_ssfxvolcombine_ready && m_ssfxvol_active_frame == Device.dwFrame;
    //	One selection, used by both the bind here and the evidence lane's target_rt field below, so
    //	the log cannot name a target this frame never bound. The mounted combine arm produces the sun
    //	term into the dedicated scratch (opened here with the zero clear the additive march needs,
    //	since the scratch is shared with SSFX TAA) and leaves the loaded accumulator for its own later
    //	sum; sun-only and body-absent frames march into that accumulator directly.
    ref_rt& sun_target = mounted_combine ? rt_ssfx_accum : rt_vol_spot;
    if (!mounted_combine)
        ensure_vol_spot_ready_for_write(nullptr);
    r5_set_single_RT(sun_target->pRT, nullptr);
    if (mounted_combine)
    {
        RenderScopeVK.ClearNextOpen("volumetric sun", 0.f);
        m_vol_sun_written_this_frame = TRUE;
    }
    RCache.set_RT_apply();

    //	The quad, in clip space. The jitter tiling factor rides the second texture coordinate set,
    //	where the shared vertex struct puts it and a body that tiles noise across the screen looks.
    u32 offset = 0;
    const u32 C = color_rgba(255, 255, 255, 255);
    const float scale_X = float(Device.dwWidth) / float(TEX_jitter);
    const float d_Z = EPS_S, d_W = 1.f;
    FVF::TL2uv* pv = (FVF::TL2uv*)RCache.Vertex.Lock(4, g_vol_sun_geom->vb_stride, offset);
    pv->set(-1.f, -1.f, d_Z, d_W, C, 0.f, 1.f, 0.f, scale_X);
    pv++;
    pv->set(-1.f, 1.f, d_Z, d_W, C, 0.f, 0.f, 0.f, 0.f);
    pv++;
    pv->set(1.f, -1.f, d_Z, d_W, C, 1.f, 1.f, scale_X, scale_X);
    pv++;
    pv->set(1.f, 1.f, d_Z, d_W, C, 1.f, 0.f, scale_X, 0.f);
    pv++;
    RCache.Vertex.Unlock(4, g_vol_sun_geom->vb_stride);

    RCache.set_States(pass.state);
    RCache.set_VS(pass.vs);
    RCache.set_PS((ID3DPixelShader*)pass.ps, "r5_volumetric_sun");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&pass.table);
    RCache.set_Textures(pass.tex);
    RCache.set_Geometry(g_vol_sun_geom);

    //	Identity transform and the screen texgen derived from it: the quad is already in clip space,
    //	so anything else would rasterise it as a patch of world geometry, and the texgen must come
    //	off the same product or the body samples the G-buffer somewhere other than the pixel it shades.
    RCache.set_c("m_WVP", Fidentity);
    const Fmatrix texgen = {
        0.5f, 0.0f, 0.0f, 0.0f,
        0.0f, -0.5f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.5f, 0.5f, 0.0f, 1.0f};
    RCache.set_c("m_texgen", texgen);

    //	VIEW space to the FAR CASCADE's shadow UV + compare depth: the SAME matrix the far hull samples
    //	rt_smap[2] with. R4 passes accum_direct's mShadow straight into accum_direct_volumetric
    //	(r4_rendertarget_accum_direct.cpp), one matrix for both consumers of one map. A transform
    //	without r5_sun_shadow_xform's clip->UV half-scale/half-offset would sample the cascade at 2x
    //	stretched, vertically mirrored UVs (the 0.5 offset and the v column at 2x with its sign
    //	flipped): occluders would land on the wrong view-ray depths and the shafts would detach from
    //	the sun.
    Fmatrix inv_view, m_shadow;
    inv_view.invert(Device.mView);
    Fvector sun_dir_view_for_xform;
    Device.mView.transform_dir(sun_dir_view_for_xform, RImplementation.GetSunDirection());
    sun_dir_view_for_xform.normalize_safe();
    r5_sun_shadow_xform(R5_SMAP_CASCADES - 1, inv_view, sun_dir_view_for_xform, m_shadow);
    RCache.set_c("m_shadow", m_shadow);

    //	The sun as a light: view-space travel direction, and the adapted colour the rest of the
    //	frame's sun terms use.
    Fvector sun_v;
    Device.mView.transform_dir(sun_v, RImplementation.GetSunDirection());
    sun_v.normalize_safe();
    RCache.set_c("Ldynamic_dir", sun_v.x, sun_v.y, sun_v.z, 0.f);
    //	The adapted sun colour, the lumscale chain Light_DB.cpp applies to Lights.sun_adapted. Held in
    //	a local because the log record below reports the value that is UPLOADED.
    const Fvector sun_c_adapted = {
        env.sun_color.x * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.x,
        env.sun_color.y * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.y,
        env.sun_color.z * ps_r2_sun_lumscale * ps_r2_sun_lumscale_color.z};
    RCache.set_c("Ldynamic_color", sun_c_adapted.x, sun_c_adapted.y, sun_c_adapted.z, 0.f);
    RCache.set_c("sun_shafts_intensity", env.m_fSunShaftsIntensity, env.m_fSunShaftsIntensity,
                 env.m_fSunShaftsIntensity, 0.f);

    //	The span the marched cascade covers, from the eye to the sun's far limit. Declared by some
    //	bodies and read by others.
    {
        extern float OLES_SUN_LIMIT_27_01_07;
        RCache.set_c("volume_range", 0.f, OLES_SUN_LIMIT_27_01_07, 0.f, 0.f);
    }

    //	Distance fog in the packing the shared binder uses, so the body's own fade reaches the same
    //	answer as the rest of the frame.
    {
        const float n = env.fog_near, f = env.fog_far;
        const float r = (f > n) ? 1.f / (f - n) : 0.f;
        RCache.set_c("fog_params", -n * r, n, f, r);
    }

    //	Screen size, position decompression and the jitter offset the G-buffer reconstruction needs.
    r5_accum_set_corpus_constants();

    //	Volumetric-sun record: fog + SSFX scattering gate, then sun
    //	active/variant/slices/target/src/intensity/dir/color. slices=n/a: this is a full-screen
    //	raymarched quad (2 tris), not the sliced-geometry local-light path. The r5_only tail names the
    //	target: the pass alternates between two full-resolution targets with identical dims, so the
    //	name is the only field that tells them apart.
    if (RenderDebug::Enabled())
    {
        static u32 s_volsun_last = 0;
        if (RenderDebug::Throttled(s_volsun_last, 1000))
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol sun: fog_near=%.1f fog_far=%.1f fog_density=%.3f ssfx_fog=%s ssfx_fog_height=%.1f "
                                                                                                        "scattering=%.3f height_fog_gate=n/a | active=1 variant=%s slices=n/a target=%ux%u src=%ux%u "
                                                                                                        "intensity=%.3f sundir=(%.3f %.3f %.3f) suncolor=(%.3f %.3f %.3f) | "
                                                                                                        "r5_only: target_rt=%s",
                        env.fog_near, env.fog_far, env.fog_density, RImplementation.o.ssfx_fog ? "on" : "off",
                        ps_ssfx_fog.x, ps_ssfx_fog_scattering,
                        (&pass == &g_vol_sun_minmax) ? "minmax" : "normal",
                        sun_target ? sun_target->dwWidth : 0, sun_target ? sun_target->dwHeight : 0,
                        rt_smap[2] ? rt_smap[2]->dwWidth : 0, rt_smap[2] ? rt_smap[2]->dwHeight : 0,
                        env.m_fSunShaftsIntensity, sun_v.x, sun_v.y, sun_v.z,
                        env.sun_color.x, env.sun_color.y, env.sun_color.z,
                        (&sun_target == &rt_ssfx_accum) ? "rt_ssfx_accum" : "rt_vol_spot");
    }

    RCache.Render(D3DPT_TRIANGLELIST, offset, 0, 4, 0, 2);
}

//	Tonemaps the completed volumetric sum once and adds it to the scene. The mounted SSFX path first
//	sums the sun scratch and blurred local term into rt_vol_spot; the legacy path has both producers
//	write that target directly. The curve is not linear, so the SUM must be tonemapped, not each
//	producer's share.
void CRenderTarget::phase_volumetric_spot()
{
    if (!Valid() || r__vkdebug_gbuffer)
        return;

    const bool mounted_combine =
        m_ssfxvolcombine_ready && m_ssfxvol_active_frame == Device.dwFrame;
    if (mounted_combine)
    {
        //	The combine reads the sun scratch, so it must hold this frame's term or zeros: a frame
        //	whose sun march did not run would otherwise hand it whatever SSFX TAA left there. Consumed
        //	here so a stale TRUE cannot survive into a later frame that skips the blur's reset.
        if (!m_vol_sun_written_this_frame)
        {
            r5_set_single_RT(rt_ssfx_accum->pRT, nullptr);
            RenderScopeVK.ClearNextOpen("ssfx_volblur sun zero", 0.f);
            RCache.set_RT_apply();
        }
        m_vol_sun_written_this_frame = FALSE;
        //	The sum rewrites every pixel of rt_vol_spot, so nothing in it needs loading.
        r5_set_single_RT(rt_vol_spot->pRT, nullptr);
        r5_open_overwrite(rt_vol_spot, "ssfx_volumetric_combine");
        RCache.set_VS(g_ssfxvolcombine.vs);
        r5_set_pass(g_ssfxvolcombine.state, g_ssfxvolcombine.ps,
                    "r5_ssfx_volumetric_combine", &g_ssfxvolcombine.table,
                    g_ssfxvolcombine.tex);
        r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                            Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                            color_rgba(0, 0, 0, 255));
        m_vol_spot_written_this_frame = TRUE;
    }

    //	Nothing wrote the accumulator this frame, so there is nothing to add, and it holds a previous
    //	frame's contents, not zeros.
    if (!m_vol_spot_written_this_frame)
        return;
    if (!r5_vol_combine_init(rt_scene, rt_vol_spot, rt_LUM_pool, rt_Position))
        return;

    if (VK_NULL_HANDLE == g_vol_spot_combine.ps || !g_vol_spot_combine.vs ||
        !r5_shared_screen_geom())
        return;

    //	MRT low+high, R4's unconditional pairing. The mounted body always writes both, so the
    //	!m_bloom_ok arm loses `high` to a missing attachment rather than a second compiled shape.
    if (m_bloom_ok)
        r5_set_dual_RT(rt_scene->pRT, rt_bloom_src->pRT, nullptr);
    else
        r5_set_single_RT(rt_scene->pRT, nullptr);
    //	The MOUNTED r3\combine_1.vs, not g_comp_vs: it consumes a real POSITIONT/TEXCOORD0 vertex
    //	stream and reads s_tonemap itself.
    RCache.set_VS(g_vol_spot_combine.vs);
    RCache.set_States(g_vol_spot_combine.state);
    RCache.set_PS((ID3DPixelShader*)g_vol_spot_combine.ps, "r5_combine_vol_spot");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&g_vol_spot_combine.table);
    //	[m_lum_cur ^ 1], the SAME entry phase_composite reads. The flip happens in phase_luminance,
    //	nested inside phase_bloom, which runs AFTER this pass, so here m_lum_cur still names the entry
    //	phase_luminance overwrites later this frame: a scale two frames old, racing its own write. The
    //	shaft would be exposed with a different scale than the frame it is added to and, since only the
    //	shaft takes this second lookup, would flicker while the scene stayed steady.
    //	The list carries BOTH stages' textures: s_vollight (pixel t0) and s_tonemap (vertex t0).
    RCache.set_Textures(g_vol_spot_combine.tex[m_lum_cur ^ 1]);
    //	The stock pixel body Loads s_vollight at int3(tc0.xy * screen_res.xy, 0); the SSFX one also
    //	builds its noise UV from screen_res. (w, h, 1/w, 1/h), as every pass here uploads; rt_vol_spot is
    //	created at exactly m_width/m_height == Device's. combine_1.vs reads no constant (its transform is
    //	pure P).
    RCache.set_c("screen_res", float(Device.dwWidth), float(Device.dwHeight),
                 1.f / float(Device.dwWidth), 1.f / float(Device.dwHeight));

    //	R4's four vertices (r4_rendertarget_phase_combine.cpp): FVF::TL::set(x, y, z, w, color, u, v),
    //	so P.xy is ALREADY clip space (combine_1.vs only flips y) and P.zw carries tc0, which is why
    //	the numbers repeat in the uv slot: combine_1.vs writes tc0 = P.zw and tcJ = uv, and this
    //	pass's PS declares only tc0. Colour is 0 and read by nothing (combine_volumetric.ps's `_input`
    //	declares no COLOR) but stays in the declaration as on R4.
    u32 Offset = 0;
    FVF::TL* pv = (FVF::TL*)RCache.Vertex.Lock(4, r5_shared_screen_geom().stride(), Offset);
    pv->set(-1.f, 1.f, 0.f, 1.f, 0u, 0.f, 1.f);
    pv++;
    pv->set(-1.f, -1.f, 0.f, 0.f, 0u, 0.f, 0.f);
    pv++;
    pv->set(1.f, 1.f, 1.f, 1.f, 0u, 1.f, 1.f);
    pv++;
    pv->set(1.f, -1.f, 1.f, 0.f, 0u, 1.f, 0.f);
    pv++;
    RCache.Vertex.Unlock(4, r5_shared_screen_geom().stride());

    //	R4 wraps this draw in set_ColorWriteEnable(RED|GREEN|BLUE) so the destination alpha survives a
    //	body that writes alpha 0 to both targets. The state this pass creates expresses it in the
    //	blend instead (SRCBLENDALPHA ZERO / DESTBLENDALPHA ONE, i.e. dest*1 + src*0), so no mask is set.
    RCache.set_Geometry(r5_shared_screen_geom());
    RCache.Render(D3DPT_TRIANGLELIST, Offset, 0, 4, 0, 2);

    //	combine_ran answers what the target's image cannot: whether the mounted SSFX combine draw
    //	issued, or the frame simply had nothing to combine. Both halves of the ratio are counted HERE,
    //	at the report, so numerator and denominator cover the same population (frames that got past
    //	the accumulator-empty and combine-state early returns above), and the window resets on emit,
    //	so the pair is per-window, not whole-run.
    static u32 s_volspot_mrt_last = 0;
    static u32 s_combine_frames = 0;
    static u32 s_combine_ran = 0;
    if (RenderDebug::Enabled())
    {
        ++s_combine_frames;
        if (mounted_combine)
            ++s_combine_ran;
        if (RenderDebug::Throttled(s_volspot_mrt_last, 5000))
        {
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK vol-spot combine: MRT high %s (m_bloom_ok %s) | combine_ran %u/%u frames reaching this census",
                        m_bloom_ok ? "active -> rt_bloom_src" : "SKIPPED",
                        m_bloom_ok ? "yes" : "no", s_combine_ran, s_combine_frames);
            s_combine_frames = 0;
            s_combine_ran = 0;
        }
    }
}

//	Volumetric sun shafts: one quad into rt_vol_spot, or into rt_ssfx_accum on the frames the mounted
//	SSFX combine consumes the sun term. No depth attached.
void r5_warm_vol_sun_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt)
{
    if (!g_vol_sun_geom || !g_vol_sun_geom->dcl)
        return;
    const SDeclaration* const decl = g_vol_sun_geom->dcl._get();
    for (ref_rt* dst : {&rt.rt_vol_spot, &rt.rt_ssfx_accum})
    {
        if (dst == &rt.rt_ssfx_accum && !RImplementation.o.ssfx_volumetric)
            continue;
        R5AccumWarmScope sc;
        sc.count = 1;
        sc.color[0] = r5_warm_color_format(*dst);
        if (VK_FORMAT_UNDEFINED == sc.color[0])
            continue;
        for (R5VolSunPass* pass : {&g_vol_sun, &g_vol_sun_minmax})
            if (pass == &g_vol_sun || rt.rt_smap_minmax)
                out.one(pass->vs, pass->ps, pass->state, &pass->table, "r5_volumetric_sun", decl, sc);
    }
}

//	The volumetric cones and their combine. `reduced` is vol_cones_reduced(), `lv_ready` the
//	pfx_volumetric_mode 1 pass.
void r5_warm_vol_cone_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt, bool reduced, bool lv_ready)
{
    //	The formats vol_cones_bind() binds: the reduced target alone, or rt_vol_spot with depth.
    R5AccumWarmScope vol;
    if (reduced)
    {
        vol.color[0] = r5_warm_color_format(rt.rt_ssfx_volumetric);
        vol.count = VK_FORMAT_UNDEFINED != vol.color[0] ? 1 : 0;
    }
    else
        vol = r5_warm_scope_single(rt.rt_vol_spot, rt.rt_Depth);
    if (g_vol_slice_geom && g_vol_slice_geom->dcl)
    {
        const SDeclaration* decl = g_vol_slice_geom->dcl._get();
        for (VkShaderModule ps : g_vol_spot.ps_bucket)
            out.one(g_vol_spot.vs, ps, g_vol_spot.state, &g_vol_spot.table, "r5_vol_spot",
                    decl, vol);
    }
    //	pfx_volumetric_mode 1 draws the light's own hull instead: the spot cone or one sphere part
    //	per point face.
    if (lv_ready)
    {
        const SDeclaration* seen[R5_LV_COUNT] = {};
        u32 n_seen = 0;
        for (u32 k : {u32(R5_LV_CONE), u32(R5_LV_SPHERE_PART)})
        {
            if (!g_r5_lv_geom[k] || !g_r5_lv_geom[k]->dcl)
                continue;
            const SDeclaration* decl = g_r5_lv_geom[k]->dcl._get();
            bool dup = false;
            for (u32 i = 0; i < n_seen; ++i)
                dup = dup || seen[i] == decl;
            if (dup)
                continue;
            seen[n_seen++] = decl;
            for (VkShaderModule ps : g_vol_lv.ps_bucket)
                out.one(g_vol_lv.vs, ps, g_vol_lv.state, &g_vol_lv.table, "r5_vol_lv", decl,
                        vol);
        }
    }
    //	phase_volumetric_spot's tonemap-and-add: MRT rt_scene + rt_bloom_src (or rt_scene alone
    //	without the bloom set), no depth, over the shared screen stream. Built by vol_spot_init.
    if (g_vol_combine_ready && rt.rt_scene && r5_shared_screen_geom() &&
        r5_shared_screen_geom()->dcl)
    {
        R5AccumWarmScope comb;
        comb.color[0] = r5_warm_color_format(rt.rt_scene);
        comb.count = 1;
        if (rt.BloomActive())
        {
            comb.color[1] = r5_warm_color_format(rt.rt_bloom_src);
            comb.count = 2;
        }
        bool formats_ok = true;
        for (u32 i = 0; i < comb.count; ++i)
            formats_ok = formats_ok && VK_FORMAT_UNDEFINED != comb.color[i];
        if (!formats_ok)
            comb.count = 0;
        out.one(g_vol_spot_combine.vs, g_vol_spot_combine.ps, g_vol_spot_combine.state,
                &g_vol_spot_combine.table, "r5_combine_vol_spot",
                r5_shared_screen_geom()->dcl._get(), comb);
    }
}
