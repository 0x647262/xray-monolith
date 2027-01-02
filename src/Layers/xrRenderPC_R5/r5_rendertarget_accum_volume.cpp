//	r5_rendertarget_accum_volume.cpp - what the light passes share: R4's light-volume hulls and their transforms,
//	the stencil marker mask, the light scissor, the material response table and the shadow-map size buckets.

#include "stdafx.h"

#include "r5.h"
#include "r5_rendertarget.h"
#include "../xrRender/tss.h" // XRDX10SAMP_COMPARISONFILTER/COMPARISONFUNC
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderPC_R4/r2_types.h"
//	R4's light-volume mesh tables (draw_volume)
#include "../xrRender/du_sphere.h"
#include "../xrRender/du_cone.h"
#include "../xrRender/du_sphere_part.h"
#include "../xrRenderDX10/dx10BufferUtils.h"
#include "r5_rendertarget_accum_internal.h"

//	R4's stencil volume mask (blender_light_mask.cpp, SE_MASK_POINT and SE_MASK_SPOT): the
//	colour-less, depth-tested pass that marks the receivers a local light contains, so the
//	accumulate draw is gated on that marker instead of hull coverage alone. Both R4 slots compile
//	the same accum_mask/dumb pass, so one object serves point, spot and every face of a
//	decomposed point light (r5_accum_mask_init).
R5AccumPass g_r5_accum_mask;
//	R4's out-of-markers reset (blender_light_occq.cpp element 2, reset_light_marker): the
//	full-screen quad that zeroes every stencil bit but bit 0 so one frame's marker sequence can restart.
R5AccumPass g_r5_accum_marker_clear;
static ID3DVertexBuffer* g_lv_vb[R5_LV_COUNT] = {nullptr, nullptr, nullptr};
static ID3DIndexBuffer* g_lv_ib[R5_LV_COUNT] = {nullptr, nullptr, nullptr};
ref_geom g_r5_lv_geom[R5_LV_COUNT];
static BOOL g_lv_ready = FALSE, g_lv_tried = FALSE;
//	Indexed like the arrays above, so a draw site names one constant per shape.
const u32 g_r5_lv_vcount[R5_LV_COUNT] = {DU_SPHERE_NUMVERTEX, DU_CONE_NUMVERTEX,
                                         DU_SPHERE_PART_NUMVERTEX};
const u32 g_r5_lv_fcount[R5_LV_COUNT] = {DU_SPHERE_NUMFACES, DU_CONE_NUMFACES,
                                         DU_SPHERE_PART_NUMFACES};

//	Built on the first frame that accumulates and torn down with the accumulation shaders. It
//	must stay lazy: target creation runs before the shader compiler is guaranteed up, and a
//	failure here has to degrade the pass, not the device.
BOOL r5_light_volume_geom_ensure()
{
    if (g_lv_tried)
        return g_lv_ready;
    g_lv_tried = TRUE;

    //	POSITION-only, FLOAT3 - the hull vertices are plain Fvector tables.
    static D3DVERTEXELEMENT9 layout[] = {
        {0, 0, D3DDECLTYPE_FLOAT3, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
        D3DDECL_END(),
    };
    struct Src
    {
        const Fvector* v;
        u32 vcount;
        const u16* i;
        u32 icount;
        LPCSTR name;
    };
    const Src src[R5_LV_COUNT] = {
        {du_sphere_vertices, DU_SPHERE_NUMVERTEX, du_sphere_faces, DU_SPHERE_NUMFACES * 3, "sphere"},
        {du_cone_vertices, DU_CONE_NUMVERTEX, du_cone_faces, DU_CONE_NUMFACES * 3, "cone"},
        {du_sphere_part_vertices, DU_SPHERE_PART_NUMVERTEX, du_sphere_part_faces,
         DU_SPHERE_PART_NUMFACES * 3, "sphere_part"},
    };
    for (u32 k = 0; k < R5_LV_COUNT; ++k)
    {
        if (FAILED(dx10BufferUtils::CreateVertexBuffer(&g_lv_vb[k], src[k].v,
                                                       src[k].vcount * u32(sizeof(Fvector)))) ||
            FAILED(dx10BufferUtils::CreateIndexBuffer(&g_lv_ib[k], src[k].i,
                                                      src[k].icount * u32(sizeof(u16)))))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: light-volume '%s' buffer creation failed", src[k].name);
            return FALSE;
        }
        g_r5_lv_geom[k].create(layout, g_lv_vb[k], g_lv_ib[k]);
        if (!g_r5_lv_geom[k])
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: light-volume '%s' geometry creation failed", src[k].name);
            return FALSE;
        }
    }
    g_lv_ready = TRUE;
    return TRUE;
}

void r5_light_volume_geom_destroy()
{
    for (u32 k = 0; k < R5_LV_COUNT; ++k)
    {
        g_r5_lv_geom[k].destroy();
        _RELEASE(g_lv_vb[k]);
        _RELEASE(g_lv_ib[k]);
    }
    g_lv_ready = FALSE;
    g_lv_tried = FALSE;
}

//	The six point-light face axes in the +X,-X,+Y,-Y,+Z,-Z order every per-face structure uses
//	(per-face shadow targets, capture transforms, per-face hulls). They must all agree, or a draw
//	lights the wrong wedge. The capture side keeps its own copy, so this side states its own.
const Fvector r5_lv_face_axis[6] = {
    {1.f, 0.f, 0.f},
    {-1.f, 0.f, 0.f},
    {0.f, 1.f, 0.f},
    {0.f, -1.f, 0.f},
    {0.f, 0.f, 1.f},
    {0.f, 0.f, -1.f},
};

//	The two texgen matrices a mounted accumulation body projects its clip position with. The
//	screen form maps the volume's clip position into the [0,1] space the body divides by w; the
//	jitter twin also tiles by screen extent over jitter extent and is read only by the jittered
//	variant. `wvp` must be world*view*projection for THIS light's volume.
void r5_accum_texgen(const Fmatrix& wvp, Fmatrix& out_screen, Fmatrix& out_jitter)
{
    const Fmatrix adjust = {
        0.5f, 0.0f, 0.0f, 0.0f,
        0.0f, -0.5f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.5f, 0.5f, 0.0f, 1.0f};
    out_screen.mul(adjust, wvp);
    out_jitter.mul(adjust, wvp);
    //	Scale OVERWRITES into a pure scale matrix, so the tile term is built in its own local.
    Fmatrix tile;
    tile.scale(float(Device.dwWidth) / float(TEX_jitter),
               float(Device.dwHeight) / float(TEX_jitter), 1.f);
    out_jitter.mulA_44(tile);
}

//	World, view and projection for a light-volume draw, set on RCache's xform state. The mounted
//	accum_mask.vs / accum_volume.vs transform the hull through atmos_light_volume(), which reads
//	m_WV and m_P as well as m_WVP, all fed by the standard binders out of RCache.xforms (as R4
//	sets all three before every volume draw). With m_WVP alone, m_WV keeps whatever the last
//	scene or shadow draw left (a smap pass leaves world = identity), the shader's
//	near-uniform-scale branch draws every hull as a unit sphere at the world origin, and no
//	local light lights a pixel. Call AFTER the pass bind that makes this pass's table current.
void r5_accum_volume_xforms(const Fmatrix& volume)
{
    RCache.set_xform_world(volume);
    RCache.set_xform_view(Device.mView);
    RCache.set_xform_project(Device.mProject);
}

//	The volume-transform half of a light's per-draw constants: the world*view*projection the
//	mounted vertex shader consumes plus the texgens derived from it, uploaded by reflected name over
//	any standard binder. Call this AFTER the pass bind that makes this pass's table current, or the
//	upload lands in a foreign table.
//
//	`xform` is the volume's WORLD matrix; mFullTransform is view*projection (X-Ray applies B
//	then A), so multiplying by `xform` applies the light transform first.
void r5_accum_set_volume_xform(const Fmatrix& xform)
{
    r5_accum_volume_xforms(xform);
    R5LightConstNames& N = RImplementation.Target->m_const_names;
    Fmatrix wvp;
    wvp.mul(Device.mFullTransform, xform);
    RCache.set_c(N.m_WVP, wvp);
    Fmatrix texgen, texgen_j;
    r5_accum_texgen(wvp, texgen, texgen_j);
    RCache.set_c(N.m_texgen, texgen);
    //	Present only in the jittered variant; an upload by name is a no-op against a table without it.
    RCache.set_c(N.m_texgen_J, texgen_j);
}

//	The mounted closure's remaining globals, uploaded by reflected name over any standard binder:
//	  screen_res / pos_decompression_params - rebuild a VIEW-space position from the G-buffer;
//	    a body reading them unset shades against a collapsed depth reconstruction.
//	  ssfx_shadow_bias - the normal-offset term of the shadow tap, packed x, y, 0, 0.
//	"ssfx_jitter" is not set here: r5_attach_standard_binders (via r5_corpus_shader_load) wires it to
//	the standard binder (Blender_Recorder_StandartBinding.cpp) and set_Constants dispatches it
//	before this call; a manual set_c would overwrite the real value with a stale one.
void r5_accum_set_corpus_constants()
{
    R5LightConstNames& N = RImplementation.Target->m_const_names;
    const float w = float(Device.dwWidth), h = float(Device.dwHeight);
    RCache.set_c(N.screen_res, w, h, 1.f / w, 1.f / h);
    //	R4's binder_pos_decompress_params formula (cl_pos_decompress_params), NOT
    //	1.f/Device.mProject._22: build_projection_HAT sets _22 = +cot(fovY/2), the exact
    //	negation of R4's VertTan = -tan(fovY/2), so reciprocating it flips BOTH
    //	pos_decompression_params.xy and .zw. They cancel to leave gbd.P.xy
    //	(gbuffer_stage.h) mirrored for every accumulation draw that uses it, corrupting
    //	light-to-surface direction and cone/cookie tests for every LOCAL light (the sun, being
    //	direction-only, is unaffected; the player's headlamp is not).
    const float vert_tan = -1.f * tanf(deg2rad(Device.fFOV / 2.f));
    const float horz_tan = -vert_tan / Device.fASPECT;
    RCache.set_c(N.pos_decompression_params, horz_tan, vert_tan,
                 (2.f * horz_tan) / w, (2.f * vert_tan) / h);
    //	Debug-gated 1 Hz tripwire for the sign regression above: vert_tan is always negative
    //	and horz_tan always positive for a positive aspect, so a bad value is vert_tan >= 0 or
    //	horz_tan <= 0 (both components flipping together).
    static u32 pdp_logged = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(pdp_logged, 1000))
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK accum recon: pos_decompression_params horz %.4f vert %.4f (expect horz > 0, vert < 0) | fov %.2f aspect %.3f | screen %.0fx%.0f",
                    horz_tan, vert_tan, Device.fFOV, Device.fASPECT, w, h);
    extern Fvector3 ps_ssfx_shadow_bias;
    RCache.set_c(N.ssfx_shadow_bias, ps_ssfx_shadow_bias.x, ps_ssfx_shadow_bias.y, 0.f, 0.f);
}

//	The geometry decision for one accumulation draw: an indexed triangle list over the named
//	hull's full vertex and face count through this pass's own volume vertex shader. Call LAST,
//	after the per-light constants it consumes.
//
//	`stencil_ref` is the marker r5_accum_mask_volume left on the receivers this hull contains:
//	the draw is admitted only where the stencil still holds it (R4's gate for a local light,
//	D3DCMP_EQUAL against dwLightMarkerID). Zero programs no gate: the caller either wants the
//	state block's own stencil program (test off) or issued its own set_Stencil, as the
//	reflected/GI draw does (R4 gates that one LESSEQUAL against 0x01 to admit any surface and
//	reject sky). R4's spot arm uses LESSEQUAL; EQUAL admits the same pixels because the marker
//	sequence only increases between wraps and r5_accum_mask_volume's wrap retires every marker
//	(r5_accum_marker_clear, bits 1-7) before restarting, so no stencil value above the one
//	being drawn exists.
void r5_accum_draw_volume(const R5AccumPass& pass, u32 shape, u32 stencil_ref)
{
    if (stencil_ref)
        RCache.set_Stencil(TRUE, D3DCMP_EQUAL, stencil_ref, 0xff, 0x00);
    RCache.set_VS(pass.vs);
    RCache.set_Geometry(g_r5_lv_geom[shape]);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 0, g_r5_lv_vcount[shape], 0, g_r5_lv_fcount[shape]);
}

//	The light volume's world transform: an orthonormal basis from the volume's axis, then the
//	per-shape scale. `dir` is the axis (a spot's direction, or the FACE axis for one wedge of a
//	point light); `cone` is read only by the cone shape. A sphere is invariant under rotation, so
//	its axis only has to be non-degenerate.
//
//	`right` is the light's roll reference, so a cone hull is oriented as its shadow projection
//	is. Roll-invariant hulls (a full sphere, one wedge of a point light) pass a zero vector to
//	select the world-up fallback.
void r5_light_volume_xform(const Fvector& pos, const Fvector& dir, const Fvector& right,
                           float range, float cone, u32 shape, Fmatrix& out)
{
    Fvector L_dir = dir;
    if (L_dir.square_magnitude() < EPS_S)
        L_dir.set(0.f, 0.f, 1.f);
    L_dir.normalize();
    const Fvector L_up = r5_light_basis_up(L_dir, right);
    Fvector L_right;
    L_right.crossproduct(L_up, L_dir);
    L_right.normalize();

    Fmatrix mR;
    mR.i = L_right;
    mR._14 = 0.f;
    mR.j = L_up;
    mR._24 = 0.f;
    mR.k = L_dir;
    mR._34 = 0.f;
    mR.c = pos;
    mR._44 = 1.f;

    Fmatrix mScale;
    switch (shape)
    {
    case R5_LV_CONE:
        //	Radius must span the full cone aperture at `range`.
        mScale.scale(2.f * range * tanf(cone / 2.f), 2.f * range * tanf(cone / 2.f), range);
        break;
    case R5_LV_SPHERE_PART:
        //	The sphere-part hull is authored at half radius, hence 2*range.
        mScale.scale(2.f * range, 2.f * range, 2.f * range);
        break;
    default:
        //	A full sphere spans exactly the light's range.
        mScale.scale(range, range, range);
        break;
    }
    out.mul_43(mR, mScale);
}

//	Shadow-compare texel adjust over a caller-supplied light-clip*inv_view basis. A one-texel
//	inset (size-2 scale, pos+1 origin) keeps a PCF tap at the cone edge inside the caster
//	pass's render; fTexelOffs is the separate half-texel centre. `atlas` is the edge of the
//	texture the compare samples and `tile` the light's rectangle in it (a whole-target map
//	passes {0, 0, edge}).
void r5_accum_shadow_xform(const Fmatrix& basis, float atlas, const R5SmapRect& tile, Fmatrix& out)
{
    const float view_dim = (float(tile.size) - 2.f) / atlas;
    const float view_sx = float(tile.x + 1u) / atlas;
    const float view_sy = float(tile.y + 1u) / atlas;
    const float fTexelOffs = 0.5f / atlas;
    const Fmatrix adjust = {
        view_dim / 2.f, 0.0f, 0.0f, 0.0f,
        0.0f, -view_dim / 2.f, 0.0f, 0.0f,
        0.0f, 0.0f, ps_r2_ls_depth_scale, 0.0f,
        view_dim / 2.f + view_sx + fTexelOffs, view_dim / 2.f + view_sy + fTexelOffs, ps_r2_ls_depth_bias, 1.0f};
    out.mul(adjust, basis);
}

//	The tile of a map that is a whole target of `edge` texels (a point face): the xform then
//	reduces to the whole-target compare.
R5SmapRect r5_whole_map_tile(u32 edge)
{
    R5SmapRect tile;
    tile.size = edge;
    return tile;
}

//	Cookie (m_lmap) full-range projection: the same basis and depth scale/bias as the compare
//	above but no atlas inset (view_dim=1, no origin term). `smapsize` is R4's CONFIGURED atlas
//	resolution (RImplementation.o.smapsize), not the light's shadow target: the cookie is a
//	separate fixed asset, so its half-texel sizes against the value R4 uses for this term.
void r5_accum_lmap_xform(const Fmatrix& basis, float smapsize, Fmatrix& out)
{
    const float fTexelOffs = 0.5f / smapsize;
    const float view_t = 0.5f + fTexelOffs;
    const Fmatrix adjust = {
        0.5f, 0.0f, 0.0f, 0.0f,
        0.0f, -0.5f, 0.0f, 0.0f,
        0.0f, 0.0f, ps_r2_ls_depth_scale, 0.0f,
        view_t, view_t, ps_r2_ls_depth_bias, 1.0f};
    out.mul(adjust, basis);
}

//	The light's registration sphere, from which the camera-space volume bounds derive. These
//	lights have no spatial-database node, so it is recomputed from the stored light state.
//
//	`dir` is the light's direction for a cone, and the sub-volume AXIS for one face of a point
//	light. `shape` is the selector the volume hull is chosen by, so a draw cannot combine one
//	sphere rule with a different hull.
void r5_light_spatial_sphere(u32 shape, const Fvector& pos, const Fvector& dir,
                             float range, float cone, Fvector& out_P, float& out_R)
{
    switch (shape)
    {
    case R5_LV_CONE:
        //	Minimal enclosing sphere of the cone; which of the two forms is
        //	minimal flips at a right-angled cone.
        if (cone >= PI_DIV_2)
        {
            out_P.mad(pos, dir, range);
            out_R = range * tanf(cone / 2.f);
        }
        else
        {
            out_R = range / (2.f * _sqr(_cos(cone / 2.f)));
            out_P.mad(pos, dir, out_R);
        }
        break;
    case R5_LV_SPHERE_PART:
        CLight_R5::face_sphere(pos, dir, range, out_P, out_R);
        break;
    default:
        out_P = pos;
        out_R = range;
        break;
    }
}

//	R4's material response table: diffuse in R against dot(L,N), specular in G against dot(H,N),
//	one slice per material index. A pure function of the index, generated on the CPU under R4's
//	registry alias and extents.
//
//	It MUST be a volume: the corpus declares Texture3D s_material, and a flat view bound to that
//	slot is rejected and replaced by the transparent-black stand-in, zeroing the WHOLE table
//	(diffuse response included).
static ref_texture g_material_lut;

//	Idempotent. Callers invoke it only when their mounted table reflects s_material, so a closure
//	that never samples the table never allocates it.
BOOL r5_material_lut_ensure()
{
    if (g_material_lut)
        return TRUE;

    const u32 w = TEX_material_LdotN, h = TEX_material_LdotH, d = TEX_material_Count;
    xr_vector<u8> data;
    data.resize(size_t(w) * h * d * 2);
    for (u32 slice = 0; slice < d; ++slice)
    {
        for (u32 y = 0; y < h; ++y)
        {
            for (u32 x = 0; x < w; ++x)
            {
                const float ld = float(x) / float(w - 1);
                float ls = (float(y) / float(h - 1) + EPS_S) * powf(ld, 1.f / 32.f);
                float fd = 0.f, fs = 0.f;
                switch (slice)
                {
                case 0:
                    fd = powf(ld, 0.75f);
                    fs = powf(ls, 16.f) * 0.5f;
                    break;
                case 1:
                    fd = powf(ld, 0.90f);
                    fs = powf(ls, 24.f);
                    break;
                case 2:
                    fd = ld;
                    fs = powf(ls * 1.01f, 128.f);
                    break;
                default: {
                    const float s0 = _abs(1.f - _abs(0.05f * _sin(33.f * ld) + ld - ls));
                    const float s1 = _abs(1.f - _abs(0.05f * _cos(33.f * ld * ls) + ld - ls));
                    const float s2 = _abs(1.f - _abs(ld - ls));
                    fd = ld;
                    fs = powf(_max(_max(s0, s1), s2), 24.f) * powf(ld, 1.f / 7.f);
                }
                break;
                }
                s32 _d = clampr(iFloor(fd * 255.5f), 0, 255);
                s32 _s = clampr(iFloor(fs * 255.5f), 0, 255);
                //	The saturated corner texel every slice carries (deliberate).
                if (y == h - 1 && x == w - 1)
                {
                    _d = 255;
                    _s = 255;
                }
                //	Slice-major; R is diffuse, G is specular, the order the corpus swizzle expects.
                u8* p = &data[(size_t(slice) * h * w + size_t(y) * w + x) * 2];
                p[0] = u8(_d);
                p[1] = u8(_s);
            }
        }
    }

    VK_TextureRegistry::Desc desc;
    desc.width = w;
    desc.height = h;
    desc.depth = d;
    desc.mips = 1;
    desc.layers = 1;
    desc.format = VK_FORMAT_R8G8_UNORM;
    VkImage img = TexturesVK.Create(r2_material, desc, &data[0], data.size());
    if (VK_NULL_HANDLE == img)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK material: %ux%ux%u LUT creation failed, every lit pass that samples "
                    "s_material reads the black stand-in",
                    w, h, d);
        return FALSE;
    }
    g_material_lut.create(r2_material);
    g_material_lut->surface_set((ID3DBaseTexture*)img);
    //	surface_set took its own reference; drop the creation one so teardown retires the image.
    TexturesVK.Release(img);
    return TRUE;
}

//	R4's smp_material state: linear min/mag, no mip filter, clamped U and V, WRAPPED W. W
//	addresses the material index and the flora index lies outside the four slices, so the wrap
//	lands it back on slice 0 (a clamped W would pin it to the metal slice).
void r5_prog_smp_material(R_constant_table& table, SimulatorStates& code)
{
    const R_constant* M = table.get("smp_material");
    if (!M)
        return;
    const u32 slot = u32(M->samp.index);
    code.set_SAMP(slot, D3DSAMP_MINFILTER, D3DTEXF_LINEAR);
    code.set_SAMP(slot, D3DSAMP_MAGFILTER, D3DTEXF_LINEAR);
    code.set_SAMP(slot, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
    code.set_SAMP(slot, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
    code.set_SAMP(slot, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
    code.set_SAMP(slot, D3DSAMP_ADDRESSW, D3DTADDRESS_WRAP);
}

//	The depth comparison sampler smp_smap: linear, no mip filter, LESS_EQUAL, `addr` on all three coordinates, with a
//	white border under D3DTADDRESS_BORDER. FALSE when the table does not reflect it.
BOOL r5_prog_smp_smap(R_constant_table& table, SimulatorStates& code, u32 addr)
{
    const R_constant* S = table.get("smp_smap");
    if (!S)
        return FALSE;
    const u32 slot = u32(S->samp.index);
    code.set_SAMP(slot, D3DSAMP_MINFILTER, D3DTEXF_LINEAR);
    code.set_SAMP(slot, D3DSAMP_MAGFILTER, D3DTEXF_LINEAR);
    code.set_SAMP(slot, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
    code.set_SAMP(slot, D3DSAMP_ADDRESSU, addr);
    code.set_SAMP(slot, D3DSAMP_ADDRESSV, addr);
    code.set_SAMP(slot, D3DSAMP_ADDRESSW, addr);
    if (D3DTADDRESS_BORDER == addr)
        code.set_SAMP(slot, D3DSAMP_BORDERCOLOR, 0xFFFFFFFFu);
    code.set_SAMP(slot, XRDX10SAMP_COMPARISONFILTER, TRUE);
    code.set_SAMP(slot, XRDX10SAMP_COMPARISONFUNC, D3D_COMPARISON_LESS_EQUAL);
    return TRUE;
}

//	Four fixed physical shadow-map sizes; a requested size rounds UP to a rung, which never
//	coarsens the requested density and lets a bucket switch be a pointer repoint instead of a
//	reallocation.
const u32 g_r5_smap_bucket_sizes[4] = {768, 1024, 1280, 1536};

u32 r5_smap_bucket_index(u32 size)
{
    for (u32 i = 0; i < 3; ++i)
        if (size <= g_r5_smap_bucket_sizes[i])
            return i;
    return 3;
}

//	One mounted accumulation ELEMENT: the shared light-volume vertex shader plus that element's own
//	mounted pixel body, reflected into the pass's SINGLE table. They must share it: the vertex
//	stage's transform block and the pixel stage's material read resolve the same names, and a
//	merged table lets one upload reach both stages.
//	smap_buckets: the point-face shadow-sampling form. SMAP_size is the texel grid the body samples
//	the map on, so each element is compiled once per bucket size and a draw takes the variant
//	matching the face map it binds (a 768 map read through a 2048 define is addressed on the wrong
//	grid). The spot elements compile once at the atlas edge (o.smapsize). The
//	variants reflect the same names into the one table; re-merging a present name is idempotent
//	(vkConstantTable.cpp), so the slots every variant shares hold.
BOOL r5_accum_pass_compile(R5AccumPass& pass, LPCSTR ps_name, LPCSTR debug_name,
                           bool smap_buckets)
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    pass.dbg = debug_name;
    pass.vs = r5_corpus_vs("accum_volume", debug_name, pass.table, pass.vs);
    if (!pass.vs)
        return FALSE;
    if (!smap_buckets)
    {
        pass.ps = r5_pp_corpus_compile(ps_name, pass.table, debug_name);
        return VK_NULL_HANDLE != pass.ps;
    }
    for (u32 b = 0; b < 4; ++b)
    {
        R5SmapSizeScope smap(g_r5_smap_bucket_sizes[b]);
        pass.ps_bucket[b] = r5_pp_corpus_compile(ps_name, pass.table, debug_name);
        if (VK_NULL_HANDLE == pass.ps_bucket[b])
            return FALSE;
    }
    return TRUE;
}

//	R4's two containment elements, both mounted, both required.
//
//	The mask is blender_light_mask.cpp's SE_MASK_POINT / SE_MASK_SPOT: both compile the same pass
//	(accum_mask.vs over dumb.ps, every colour channel masked off), so ONE pass object serves point,
//	spot and every face of a decomposed point light. The two R4 slots differ only in the cull and
//	stencil program their draw site sets, which lives in r5_accum_mask_volume.
//
//	The marker reset is blender_light_occq.cpp's element 2, drawn by R4's reset_light_marker when a
//	frame runs out of marker values.
//
//	Neither is best effort: a missing mask makes every local light shade whatever its hull
//	rasterises, and a missing reset stops the marker sequence restarting inside a frame, both silent
//	wrong lighting. So failure fails accum_init and takes the local-light path down with a logged reason.
BOOL r5_accum_mask_init()
{
    g_r5_accum_mask.dbg = "r5_accum_mask";
    g_r5_accum_mask.vs = r5_corpus_vs("accum_mask", g_r5_accum_mask.dbg, g_r5_accum_mask.table,
                                      g_r5_accum_mask.vs);
    if (!g_r5_accum_mask.vs)
        return FALSE;
    g_r5_accum_mask.ps = r5_pp_corpus_compile("dumb", g_r5_accum_mask.table, g_r5_accum_mask.dbg);
    if (VK_NULL_HANDLE == g_r5_accum_mask.ps)
        return FALSE;
    {
        //	Depth TESTED, never written: the mask decides containment from the depth the base
        //	pass left, LESSEQUAL as R4's r_Pass(..., ztest TRUE, zwrite FALSE) records. Colour
        //	off is R4's r_ColorWriteEnable(false x4): the pass writes stencil only. Func, ref,
        //	both masks and the ops are programmed per draw, since the two passes over one hull
        //	differ in exactly those fields.
        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, TRUE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        code.set_RS(D3DRS_ZFUNC, D3DCMP_LESSEQUAL);
        code.set_RS(D3DRS_STENCILENABLE, TRUE);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_CW);
        code.set_RS(D3DRS_COLORWRITEENABLE, 0);
        g_r5_accum_mask.state = vkState::Create(code);
        if (!g_r5_accum_mask.state)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: state creation failed for %s", g_r5_accum_mask.dbg);
            return FALSE;
        }
    }
    //	dumb.ps samples nothing, but the bind wants a list of this pass's own: an empty one retires
    //	the previous pass's slots instead of leaving them live under this pipeline.
    xr_delete(g_r5_accum_mask.tex[0]);
    g_r5_accum_mask.tex[0] = xr_new<STextureList>();

    //	The reset draws R4's full-screen quad, so it needs the screen stream the other
    //	stub_notransform_t passes use.
    if (!r5_screen_geom_ensure())
        return FALSE;
    g_r5_accum_marker_clear.dbg = "r5_accum_marker_clear";
    g_r5_accum_marker_clear.vs = r5_corpus_vs("stub_notransform_t", g_r5_accum_marker_clear.dbg,
                                              g_r5_accum_marker_clear.table, g_r5_accum_marker_clear.vs);
    if (!g_r5_accum_marker_clear.vs)
        return FALSE;
    g_r5_accum_marker_clear.ps = r5_pp_corpus_compile("dumb", g_r5_accum_marker_clear.table,
                                                      g_r5_accum_marker_clear.dbg);
    if (VK_NULL_HANDLE == g_r5_accum_marker_clear.ps)
        return FALSE;
    {
        //	R4's element-2 state (CBlender_light_occq case 2): no depth test, no cull, no colour,
        //	stencil ALWAYS with ZERO on every outcome. R4 programs write mask 0x7E when
        //	o.dx10_msaa is set and 0xFE otherwise; R5 has no MSAA
        //	(r5_setup_shader_options: no multisample attachment or per-sample pipeline variants),
        //	so 0xFE is reproduced: every bit but bit 0 goes to zero, geometry keeps its "this is a
        //	surface" bit, and every marker is retired. An MSAA implementation must follow R4 back
        //	to 0x7E, which also spares bit 7. Recorded in the state, as R4 records it in the blender.
        //	Deliberately NO D3DRS_STENCILREF: R4's blender emits none, and set_States overwrites
        //	the backend's reference only when the state records one, so omission reproduces R4's
        //	inherited reference. Recording 0x00 would force the backend to zero for every later pass
        //	whose blender records none. Nothing reads the reference here anyway: the compare is
        //	ALWAYS, and the mask pass that runs next sets its own.
        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, FALSE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        code.set_RS(D3DRS_STENCILENABLE, TRUE);
        code.set_RS(D3DRS_STENCILFUNC, D3DCMP_ALWAYS);
        code.set_RS(D3DRS_STENCILMASK, 0x00);
        code.set_RS(D3DRS_STENCILWRITEMASK, 0xFE);
        code.set_RS(D3DRS_STENCILFAIL, D3DSTENCILOP_ZERO);
        code.set_RS(D3DRS_STENCILPASS, D3DSTENCILOP_ZERO);
        code.set_RS(D3DRS_STENCILZFAIL, D3DSTENCILOP_ZERO);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
        code.set_RS(D3DRS_COLORWRITEENABLE, 0);
        g_r5_accum_marker_clear.state = vkState::Create(code);
        if (!g_r5_accum_marker_clear.state)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK accum: state creation failed for %s", g_r5_accum_marker_clear.dbg);
            return FALSE;
        }
    }
    xr_delete(g_r5_accum_marker_clear.tex[0]);
    g_r5_accum_marker_clear.tex[0] = xr_new<STextureList>();
    return TRUE;
}

//////////////////////////////////////////////////////////////////////////
//	R4'S LOCAL-LIGHT VOLUME CONTAINMENT.
//
//	R4 does not let a light hull's rasterisation decide which receivers a local light may shade: it
//	MARKS the contained ones in the stencil first (r4_rendertarget_accum_point.cpp / _accum_spot.cpp,
//	"similar to Carmack's reverse, but assumes convex, non intersecting objects"), then admits the
//	accumulate draw only where the mark survived. Without it a receiver the hull merely covers on
//	screen (the wall behind the volume, the floor in front, the sky) takes accumulator writes R4 rejects.
//
//	One marker value per accumulated VOLUME (a spot's cone, an unshadowed point's sphere, or one
//	OMNIPART face of a shadowed point, R4's unit of accumulation); no stencil clear is needed between
//	them because the second mask pass puts every pixel it does not own back to 0x01. Markers are always
//	ODD: bit 0 is the G-buffer's "this pixel is a surface" bit and the first mask pass compares through
//	mask 0x01 alone, so sky, which never carries bit 0, can never be marked.
//
//	R4 seeds dwLightMarkerID at 5 (reset_light_marker, r4_rendertarget.cpp), steps it by 2 per
//	increment_light_marker and wraps to the seed past 255 (127 under dx10_msaa). The SUN spends two
//	steps (in CRender::Render between render_sun_cascades and accum_direct_blend, and at the tail of
//	accum_direct_blend), both gated by bSUN, so R4's first local marker is 9 on a sun frame and 5
//	otherwise. R5_LIGHT_MARKER_FIRST is 7 unconditionally, equal to neither, which is fine: what must
//	hold is the ordering. Every issued value sits above R5_SUN_MARKER, so no local volume matches the
//	sun's. Markers do NOT only increase within a frame: r5_accum_mask_volume wraps the sequence to
//	R5_LIGHT_MARKER_FIRST once the range is spent, and r5_accum_marker_clear retires every marker in
//	the buffer before each wrap so a restarted value cannot match a live one. One step is consumed per
//	volume (R4 increments in accum_point/accum_spot too). Nothing may key off an absolute marker value.
//	The sequence lives on the render target (CRenderTarget::m_light_marker), being per-frame mutable
//	state of one target; every helper below takes it by reference.
enum
{
    R5_LIGHT_MARKER_STEP = 2,
    R5_LIGHT_MARKER_MAX = 255,
    R5_LIGHT_MARKER_FIRST = R5_SUN_MARKER + R5_LIGHT_MARKER_STEP
};

//	R4's reset_light_marker(true) and its element: blender_light_occq's element 2 over a
//	full-screen quad, zeroing every stencil bit but bit 0. Reached only when one frame's lights
//	have consumed the whole marker range; it retires every marker so the sequence can restart without
//	a stale value matching a later light's gate.
//
//	`light_rect` is the caller's per-light scissor, or null when unscissored. It must come OFF for
//	this draw and back on after: the clear retires markers across the WHOLE target, and every marker
//	outside the current light's rect is exactly what a clipped clear would leave behind. R4's
//	per-light scissor path is dead code, so its own clear is always full-screen.
static void r5_accum_marker_clear(Irect* light_rect)
{
    RCache.set_Scissor(nullptr, "r5_accum_marker_clear");
    r5_set_pass(g_r5_accum_marker_clear.state, g_r5_accum_marker_clear.ps, g_r5_accum_marker_clear.dbg,
                &g_r5_accum_marker_clear.table, g_r5_accum_marker_clear.tex[0]);
    RCache.set_VS(g_r5_accum_marker_clear.vs);
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f),
                        color_rgba(255, 255, 255, 255));
    RCache.set_Scissor(light_rect, "r5_accum_marker_clear(restore)");
}

//	Once per frame, where R4's phase_accumulator resets it.
void r5_accum_marker_reset(u32& marker_seq)
{
    marker_seq = R5_LIGHT_MARKER_FIRST;
}

//	R4's two-pass stencil mask for ONE light volume, returning the marker value the caller must
//	gate its accumulate draw with.
//
//	Both passes draw the SAME hull with colour off and the depth test on:
//	  back faces  - the hull's FAR surface. Where it fails the depth test the receiver lies in
//	                front of it, so is not behind the volume: zfail REPLACE writes this light's
//	                marker, and compare mask 0x01 admits only surfaces.
//	  front faces - the hull's NEAR surface. Where it fails the depth test the receiver lies in
//	                front of the volume: zfail REPLACE puts 0x01 back.
//	What still holds the marker is exactly the receivers BETWEEN the two hull surfaces, the ones
//	inside the volume along the view ray.
//
//	One marker per accumulated volume, as R4: a shadowed point light is six OMNIPART children in
//	R4's light package (xrRender/lights_render.cpp), each accumulated by its own accum_spot call,
//	and every accum_point / accum_spot ends in increment_light_marker. `light_rect` is forwarded
//	only to the marker reset, whose draw must escape the caller's scissor.
u32 r5_accum_mask_volume(u32& marker_seq, Irect* light_rect,
                         const Fmatrix& volume_xform, u32 shape)
{
    if (marker_seq > R5_LIGHT_MARKER_MAX)
    {
        r5_accum_marker_clear(light_rect);
        r5_accum_marker_reset(marker_seq);
    }
    const u32 marker = marker_seq;
    marker_seq += R5_LIGHT_MARKER_STEP;

    r5_set_pass(g_r5_accum_mask.state, g_r5_accum_mask.ps, g_r5_accum_mask.dbg,
                &g_r5_accum_mask.table, g_r5_accum_mask.tex[0]);
    //	accum_mask.vs transforms the hull and reads nothing else. The upload must follow the bind
    //	above: set_c resolves the name against the currently bound table.
    r5_accum_volume_xforms(volume_xform);
    Fmatrix wvp;
    wvp.mul(Device.mFullTransform, volume_xform);
    RCache.set_c(RImplementation.Target->m_const_names.m_WVP, wvp);

    RCache.set_CullMode(CULL_CW); // back faces
    RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, marker, 0x01, 0xff, D3DSTENCILOP_KEEP,
                       D3DSTENCILOP_KEEP, D3DSTENCILOP_REPLACE);
    r5_accum_draw_volume(g_r5_accum_mask, shape);

    RCache.set_CullMode(CULL_CCW); // front faces
    RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, 0x01, 0xff, 0xff, D3DSTENCILOP_KEEP,
                       D3DSTENCILOP_KEEP, D3DSTENCILOP_REPLACE);
    r5_accum_draw_volume(g_r5_accum_mask, shape);
    //	Cull and the stencil program are left as the second pass set them; the accumulate draw's own
    //	set_States reseeds both from its state block before r5_accum_draw_volume programs the gate.
    return marker;
}

//////////////////////////////////////////////////////////////////////////
//	Projects a view-space sphere onto the framebuffer and returns its pixel rect. FALSE means the
//	sphere cannot be bounded (the eye is inside it, or it crosses the near plane, where one tangent
//	falls behind the eye and the perspective divide stops bounding) and the caller must draw the
//	light fullscreen.
//	The scissor complements the stencil volume mask (r5_accum_mask_volume): the accumulation
//	shader already rejects out-of-range fragments per pixel, so the rect only stops rasterising
//	fragments it would reject. It must never
//	be SMALLER than the lit region (too large costs time, too small clips light off the pool).
BOOL r5_light_scissor(const Fvector& cVS, float radius, u32 W, u32 H, Irect& out)
{
    if (cVS.square_magnitude() <= radius * radius)
        return FALSE; // the eye is inside the sphere: every pixel is a candidate
    if (cVS.z - radius <= VIEWPORT_NEAR)
        return FALSE; // the silhouette crosses the near plane

    //	One axis at a time. The silhouette's extremes are where the two tangent lines from the eye
    //	touch the sphere: the eye->centre vector rotated by +-asin(r/d) and scaled to the tangent
    //	length t. Both tangent points lie ON the sphere, whose nearest z cleared the near plane above,
    //	so neither divisor can vanish. Returns FALSE when this axis has no finite bound.
    auto axis = [radius](float c, float z, float scale, float& lo, float& hi)
    {
        const float t = _sqrt(c * c + z * z - radius * radius);
        //	The divisors are the tangent lines' z components and either can be zero: although the nearest
        //	z clears the near plane, as the light moves to the side |c| grows against z and one divisor
        //	passes through zero and changes sign (that tangent is parallel to the view axis and its
        //	silhouette edge runs to infinity in projection). Past the flip the interval is wrong, not
        //	merely swapped, so it would clamp to an empty rect and the caller would drop the light
        //	ENTIRELY (a campfire that switches off when the player turns far enough that it sits near
        //	the edge of view).
        const float dena = z * t + c * radius;
        const float denb = z * t - c * radius;
        if (dena <= EPS_S || denb <= EPS_S)
            return false;
        const float a = (c * t - z * radius) / dena;
        const float b = (c * t + z * radius) / denb;
        lo = _min(a, b) * scale;
        hi = _max(a, b) * scale;
        return true;
    };

    float x0, x1, y0, y1;
    //	An unbounded axis means "no useful bound", NOT "no pixels": the light still lights whatever is
    //	on screen. Fall back to no scissor, the conservative answer of the two early-outs above.
    if (!axis(cVS.x, cVS.z, Device.mProject._11, x0, x1))
        return FALSE;
    if (!axis(cVS.y, cVS.z, Device.mProject._22, y0, y1))
        return FALSE;

    //	NDC to framebuffer pixels. The scissor rect is framebuffer space with y down from the top edge
    //	(the negative-height viewport flips the rasteriser, not this), so the rect's TOP comes from the
    //	LARGER ndc y. Outward rounding keeps the bound conservative.
    const int px0 = iFloor((x0 * 0.5f + 0.5f) * float(W));
    const int px1 = iCeil((x1 * 0.5f + 0.5f) * float(W));
    const int py0 = iFloor((0.5f - y1 * 0.5f) * float(H));
    const int py1 = iCeil((0.5f - y0 * 0.5f) * float(H));

    //	Every side gets BOTH bounds, not one per side: a tangent's pixel coordinate can run off the
    //	screen on EITHER side. Near the sign flip in dena/denb (see axis()) the tangent is numerically
    //	unstable and a/b can spike to an arbitrary magnitude before the EPS_S guard trips. An unclamped
    //	x1 (or y1) would reach RCache.set_Scissor still spiked, survive the device-pixel rescale in
    //	vkDraw.cpp, and land at vkCmdSetScissor as an offset thousands of pixels outside the target
    //	(negative when the rescale overflows s32), a VUID-vkCmdSetScissor-x-00595 violation. Clamping
    //	every side to [0,W]/[0,H] is the same conservative answer as the early-outs above: a rect that
    //	saturates to the whole target is never smaller than the lit region.
    out.x1 = _max(_min(px0, int(W)), 0);
    out.x2 = _max(_min(px1, int(W)), 0);
    out.y1 = _max(_min(py0, int(H)), 0);
    out.y2 = _max(_min(py1, int(H)), 0);
    return TRUE;
}

ref_texture& r5_shared_material_lut()
{
    return g_material_lut;
}
