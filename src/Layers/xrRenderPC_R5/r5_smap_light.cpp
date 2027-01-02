// r5_smap_light.cpp : the local lights' shadow maps: spot and point-face transforms and adaptive sizes, the
// per-light draws, their dynamic and grass/detail casters.

#include "stdafx.h"
#include "r5_smap_internal.h"

//	One spot light's world->shadow-clip transform. Same shape as build_sun_xform (build_camera_dir for the view, a
//	projection for the light) but a real perspective frustum: R4's light_render_spot builds its shadow frustum from
//	the same fFOV/near/far triple (r4_light_render_spot.cpp). get_cone() is the full cone angle (accum_spot's
//	half_cone = get_cone()*0.5f), which is what build_projection wants for fFOV, as CameraManager.cpp passes
//	deg2rad(Device.fFOV).
void CRender::build_spot_xform(CLight_R5* L, Fmatrix& xform, CFrustum& frustum)
{
    const Fvector& pos = L->get_position();
    Fvector dir = L->get_direction();
    if (dir.square_magnitude() < EPS_S)
        dir.set(0.f, -1.f, 0.f);
    dir.normalize();

    //	The light's own roll when its owner supplied one, so the shadow frustum is oriented as the cookie and the
    //	light volume are; world up unconditionally would roll the shadow map against the beam it belongs to.
    const Fvector up = r5_light_basis_up(dir, L->get_right());

    Fmatrix V, P;
    V.build_camera_dir(pos, dir, up);
    //	R4's line (light.cpp light::export_): build_projection(cone + tan_shift, 1.f, virtual_size, range + EPS_S).
    //	The near plane is the light's own virtual_size (default 0.1), not a hardcoded 0.05: a 500 far/near ratio pushes
    //	almost all depth precision into the first few centimetres (a point 0.3 m out lands at NDC depth 0.836 with the
    //	far probe at 0.998), so surfaces metres apart differ by thousandths, the flat 0.0015 bias swamps them, and the
    //	light shadows itself. tan_shift widens the shadow frustum past the lit cone so casters at the cone edge are
    //	captured. R4 uses 11.5 deg for POINT and 3.5 deg otherwise; R5 has no OMNIPART type, so the SPOT value applies.
    const float tan_shift = 0.0610865f; // deg2rad(3.5f), R4's non-point value
    const float far_plane = _max(L->get_range(), 1.f) + EPS_S;
    const float near_plane = _max(L->get_virtual_size(), 0.01f);
    const float fov = _max(L->get_cone(), deg2rad(1.f)) + tan_shift;
    //	R4 light::export_: an ortho light gets build_projection_ortho(cone+shift, cone+shift, near, far) instead of
    //	the perspective frustum.
    if (L->m_ortho)
        P.build_projection_ortho(fov, fov, near_plane, far_plane);
    else
        P.build_projection(fov, 1.f, near_plane, far_plane);
    xform.mul(P, V);
    //	No near plane, as R4 (light.cpp xform_calc). The sector traverse clips portal polygons with this frustum: a
    //	near plane would cut away the part of a portal closer to the light than virtual_size, and with it every caster
    //	seen through that part. The rasteriser still clips what lies before the near plane, unless r3_depth_clip is 0.
    frustum.CreateFromMatrix(xform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);
}

//	Face bases, +X,-X,+Y,-Y,+Z,-Z: the same six directions as R4's static cmDir[6], with cmNorm[6] folded in. R4
//	derives each face's up vector at runtime as cross(cmNorm[f], cmDir[f]) then re-orthogonalises inside
//	light::xform_calc's generic SPOT/OMNIPART path; the six vectors are that result (checked against R4's D3D
//	cube-face convention), tabulated instead of recomputed every frame for every point light.
static const Fvector r5_point_face_dir[6] = {
    {1.f, 0.f, 0.f},
    {-1.f, 0.f, 0.f},
    {0.f, 1.f, 0.f},
    {0.f, -1.f, 0.f},
    {0.f, 0.f, 1.f},
    {0.f, 0.f, -1.f},
};
static const Fvector r5_point_face_up[6] = {
    {0.f, 1.f, 0.f},
    {0.f, 1.f, 0.f},
    {0.f, 0.f, -1.f},
    {0.f, 0.f, 1.f},
    {0.f, 1.f, 0.f},
    {0.f, 1.f, 0.f},
};

//	One face of a point light's six-face shadow decomposition (see the r5.h declaration for what this ports and
//	why). Same shape as build_spot_xform (view + perspective projection + frustum), with a fixed face axis instead
//	of the light's own direction and cone = PI_DIV_2 (R4's omnipart[f]->set_cone, light.cpp: a face covers a 90
//	degree wedge).
//
//	Margin: R4's OMNIPART tan_shift of 0.3f (light.cpp xform_calc, "enlarge the shadow map frustum to include also
//	displaced pixels and the pixels neighbor to the examining one"), applied as is. A 1 degree float-precision
//	allowance is not enough, even though the wedge partition is exact geometry (du_sphere_part hulls tile the
//	sphere with no overlap): the consumer, accum_base.ps, pushes the receiver along its normal (SSFX_SHADOWS bias,
//	0.025 + ssfx_shadow_bias scaled) before projecting through m_shadow, then shadow.h's shadow_pcss searches a
//	PCSS_PIXEL-texel neighbourhood around that point. Both move the tap past the wedge plane for receivers near it;
//	with a 1 degree margin those taps leave this face's map (each face is its own rt_point_smap[f]) and smp_smap's
//	CLAMP returns its edge texel (the depth at the wedge plane, not the occluder on the receiver's ray) along every
//	wedge boundary: dark/bright rays converging on every shadowed point light, worst while the light moves. Both
//	renderers mount the same corpus, so R4's calibrated 0.3f applies. The camera-cull frustum below is built from
//	the same widened matrix, so the caster set widens with the map.
static constexpr float r5_point_wedge_margin = 0.3f;
static float r5_point_far_plane(const CLight_R5* L)
{
    return _max(L->get_range(), 1.f) + EPS_S;
}

void CRender::build_point_xform(CLight_R5* L, u32 face, Fmatrix& xform, CFrustum& frustum,
                                Fvector& out_center, float& out_radius)
{
    VERIFY(face < 6);
    const Fvector& pos = L->get_position();
    const Fvector& dir = r5_point_face_dir[face];
    const Fvector& up = r5_point_face_up[face];

    Fmatrix V, P;
    V.build_camera_dir(pos, dir, up);
    //	R4's OMNIPART tan_shift (light.cpp xform_calc); see the comment above for why the margin is a sampling
    //	requirement, not a float-precision allowance.
    const float far_plane = r5_point_far_plane(L);
    const float near_plane = _max(L->get_virtual_size(), 0.01f); // see build_spot_xform's own note above
    P.build_projection(PI_DIV_2 + r5_point_wedge_margin, 1.f, near_plane, far_plane);
    xform.mul(P, V);
    frustum.CreateFromMatrix(xform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR); // no near plane: see build_spot_xform

    //	Camera-cull bound for this face. It must contain every pixel this face can light, because point_face_mask
    //	hard-partitions the sphere by dominant axis: if this face is culled, no other face's draw covers its wedge and
    //	those pixels stay black. R4's OMNIPART spatial sphere is not that bound: it is a registration sphere for the
    //	spatial DB, and R4 never camera-culls a face with it (its per-omnipart check is an occlusion query on
    //	draw_volume, the full cube of side 2*range, strictly larger). Using it here under-bounds the wedge: the
    //	dominant-axis corner direction (1,1,1)/sqrt(3) at distance range lies 0.827*range from that centre, outside its
    //	0.707*range radius. Minimising the enclosing radius over centres pos + t*dir: the axis extreme is (R - t), the
    //	corner extreme is sqrt(R^2 + t^2 - 2*R*t*cos(54.7deg)); equating gives -2Rt = -1.1547Rt, so t = 0. The minimal
    //	bounding sphere of the lit wedge is centred on the light with radius = range.
    out_radius = _max(L->get_range(), 1.f) + EPS_S;
    out_center = pos;
}

//	Is everything this face can add to the image outside the camera frustum `cam`?
//
//	`cam` must be built by the caller from the current frame's Device.mFullTransform with FRUSTUM_P_LRTB |
//	FRUSTUM_P_FAR and no near plane: the matrix phase_accumulate's accumulate draws project the wedge hull with
//	(r5_accum_set_volume_xform: wvp = Device.mFullTransform * hull world), not the once-per-frame ViewBase a
//	whole-light cull would use.
//
//	What it culls: the face's accumulate draw and, on a volumetric light, its volumetric draw. Face f's shadow map is
//	sampled only by those two. The accumulate draw and the pfx_volumetric_mode 1 draw rasterise the
//	R5_LV_SPHERE_PART hull. The slice draw fills the face's shadow frustum, which is wider than the hull, but
//	accum_volumetric.ps fades it to zero at 0.95 * range * volumetric_distance from the light (Ldynamic_pos.w), and
//	that distance is always 1 (CLight_R5::set_volumetric_distance). If neither the hull nor that lit part reaches
//	inside the camera clip volume, face f's depth map and draws cannot change the image.
//
//	Bound: a box that contains the hull for any orientation of its lateral frame. Every hull vertex
//	(du_sphere_part_vertices, scaled by 2*range) satisfies (a) its offset from the light has length <=
//	range*(1 + 1.6e-6) and (b) its coordinate along the face axis is >= 0. A ball of radius R around the light is
//	inside the cube of half-width R on every world axis, so the hull lies in [pos-m, pos+m] on the two lateral axes
//	and [pos, pos+m] on the face axis (+ face; mirrored for - faces), where R = max(range,1)+EPS_S >= range
//	(build_point_xform's far/radius value) and m = 1.05*R is the 5% margin. The face axis gets kApexSlack behind the
//	light so a camera sitting exactly on the light cannot be rejected by float noise in the plane test. Deliberately
//	not the shadow frustum: the map's widened (tan_shift 0.3) pyramid reaches 1.36*R laterally, but pixels outside
//	the hull are never shaded from this face, so widening the bound would only cull less. The lit part of the slices
//	is in the same ball and, like the hull, on the face's side of the light, so the box holds it too.
//
//	Mask: testAABB reads/clears test_mask bit i for planes[i]; the mask starts as cam.getMask() = (1<<p_count)-1,
//	the convention every other frustum caller in this renderer uses (e.g. the walk's `u32 mask = fr.getMask()`). Only
//	fcvNone rejects; fcvPartial and fcvFully both keep the face.
bool CRender::point_face_camera_culled(const CLight_R5* L, u32 face, const CFrustum& cam) const
{
    VERIFY(face < 6);
    const Fvector& pos = L->get_position();
    const Fvector& dir = r5_point_face_dir[face];
    const float R = _max(L->get_range(), 1.f) + EPS_S;
    const float m = R * 1.05f;
    constexpr float kApexSlack = 0.05f;
    const float p[3] = {pos.x, pos.y, pos.z};
    const float d[3] = {dir.x, dir.y, dir.z};
    //	Layout testAABB expects: min xyz, then max xyz.
    float bb[6];
    for (u32 i = 0; i < 3; ++i)
    {
        bb[i] = p[i] - m;
        bb[3 + i] = p[i] + m;
        if (d[i] > 0.f)
            bb[i] = p[i] - kApexSlack;
        else if (d[i] < 0.f)
            bb[3 + i] = p[i] + kApexSlack;
    }
    u32 mask = cam.getMask();
    return fcvNone == cam.testAABB(bb, mask);
}

//	R4's light::optimize_smap_size. `sphere_P`/`sphere_R` are the registration sphere R4 reads out of
//	SpatialComponent->spatial.sphere, which differs per caller: a spot registers on the minimal sphere enclosing its
//	cone (CLight_R5::registration_sphere), while one face of a shadowed point light registers as an OMNIPART child
//	(radius range*M_SQRT1_2, centred that far along the face axis; CLight_R5::face_sphere). The ssa numerator stays
//	_sqr(range), the light's own range, for both, as R4 writes it: only the distance and the radius come from the
//	sphere. `direction`/`cone` are the light's own
//	aim/FOV for a spot (get_direction()/get_cone()), or this face's fixed axis/PI_DIV_2 for a point face (light.cpp's
//	omnipart set_cone(PI_DIV_2), not this file's wedge_margin-padded projection FOV). `slot` indexes
//	L->m_smap_size[] for R4's hysteresis: spot uses slot 0 only, point one independent slot per face.
//	SMAP_adapt_min/optimal/max below are R4's literals (R5 shares no header with R4). Non-static: external linkage
//	is required to match the CLight_R5 friend declaration (r5_light.h) that grants m_smap_size access.
u32 r5_compute_smap_size(CLight_R5* L, const Fvector& sphere_P, float sphere_R,
                         const Fvector& direction, float cone, u32 slot)
{
    constexpr u32 SMAP_adapt_min = 768;
    constexpr u32 SMAP_adapt_optimal = 768;
    constexpr u32 SMAP_adapt_max = R5_SMAP_ADAPT_MAX;

    //	R4's optimize_smap_size returns before touching anything for a HUD-mode light (light.cpp), so X.S.size keeps
    //	whatever it held. "Whatever it held" is the contract, not a shortcut to the ceiling: set_hud_mode is live state (a
    //	script can flip it on a light that has been adapting for minutes), and R4's skip preserves that light's last
    //	adapted bucket rather than upsizing it. m_smap_size[slot] is R5's X.S.size, with 0 meaning "never computed",
    //	the state R4's constructor leaves X.S.size = SMAP_adapt_max in, so a cold slot resolves to the same ceiling.
    //	The slot is not written, as R4 does not write X.S.size on this path.
    if (L->get_hud_mode())
    {
        const u32 held = L->m_smap_size[slot];
        return held ? held : SMAP_adapt_max;
    }

    const float range = L->get_range();
    const float R_sqr = sphere_R * sphere_R;
    const float dist_sqr = Device.vCameraPosition.distance_to_sqr(sphere_P);
    const float ssa = dist_sqr < R_sqr ? 1.f : clampr(_sqr(range) / (1.f + (dist_sqr - R_sqr)), 0.f, 1.f);

    const float duel_dot = 1.f - 0.5f * Device.vCameraDirection.dotproduct(direction);
    const float sizefactor = range / 8.f;
    const float widefactor = cone / deg2rad(90.f);

    const float factor0 = powf(ssa, 0.5f);
    const float factor2 = powf(duel_dot, 0.25f);
    const float factor3 = powf(sizefactor, 0.25f);
    const float factor4 = powf(widefactor, 0.5f);
    const float factor = ps_r2_ls_squality * factor0 * factor2 * factor3 * factor4;

    u32 size = u32(iFloor(factor * float(SMAP_adapt_optimal)));
    if (size < SMAP_adapt_min)
        size = SMAP_adapt_min;
    if (size > SMAP_adapt_max)
        size = SMAP_adapt_max;

    //	R4's hysteresis: a cached size of 0 means "never computed for this slot" and always adopts the fresh value,
    //	matching R4's cold start (see the field's comment in r5_light.h) without a separate initialised flag.
    const u32 cached = L->m_smap_size[slot];
    const int epsilon = iCeil(float(size) * 0.01f);
    const int diff = _abs(int(size) - int(cached));
    const u32 final_size = (cached != 0 && diff < epsilon) ? cached : size;
    L->m_smap_size[slot] = final_size;
    return final_size;
}

// File-local dynamic caster walk shared by spot and point shadow maps. The target is rebound after a
// render-scope leak; `who` identifies the light class in that diagnostic. Both local-light callers run uncapped.
static void r5_render_smap_dynamic(CLight_R5* L, const CFrustum& F,
                                   const Fmatrix& out_xform, u32& considered,
                                   u32& draws, ref_rt& zb_target, LPCSTR who, bool point, const R5SmapRect* tile);

//	The moving objects near one point light, searched at its first rendered face and shared by the others: each face
//	still tests every sphere against its own frustum. The spheres are copies, so an object that moves meanwhile lies
//	on the same side of a seam for both of its faces. Objects are destroyed only between frames, on the thread that
//	renders, so the list may outlive one face. accum_point_shadow_walk releases it after the light's last face.
struct R5PointCaster
{
    ISpatialShared spatial;
    Fvector P;
    float R;
};
static xr_vector<R5PointCaster> s_point_casters;
static bool s_point_casters_gathered = false;

//	The box holds all six face frusta: a face reaches the far plane along its axis and, being wider than 90 degrees,
//	farther than that to its sides.
static void r5_gather_point_casters(const CLight_R5* L)
{
    static xr_vector<ISpatialShared> s_found;
    const float reach = r5_point_far_plane(L) * tanf(0.5f * (PI_DIV_2 + r5_point_wedge_margin));
    g_SpatialSpace->q_sphere(s_found, ISpatial_DB::O_ORDERED, STYPE_RENDERABLE | STYPE_RENDERABLESHADOW,
                             L->get_position(), reach);
    for (ISpatialShared& s : s_found)
        s_point_casters.push_back({s, s->spatial.sphere.P, s->spatial.sphere.R});
    s_found.clear();
    s_point_casters_gathered = true;
}

void r5_point_casters_release()
{
    s_point_casters.clear();
    s_point_casters_gathered = false;
}

// File-local grass/detail shadow arms. Their gates are independent of the dynamic caster walk and their callers
// run uncapped.
static void r5_render_spot_smap_detail(CLight_R5* L);
static void r5_render_point_smap_detail(CLight_R5* L, u32 face);

//	Per-light caster-count split (static/dynamic/detail), read by phase_accumulate's light loop
//	(r5_rendertarget_accum.cpp) to build the per-slot smap census. render_spot_smap's considered/draws out-params are
//	a per-light total (reset at the top of every call) that folds static+dynamic together; the static subtotal is
//	captured here, before the dynamic walk adds to the same counters, so the out-param signature (declared in r5.h)
//	stays unchanged. Plain externs rather than a new struct/header.
u32 g_spot_smap_static_considered = 0;
u32 g_spot_smap_static_draws = 0;
u32 g_spot_smap_dynamic_considered = 0;
u32 g_spot_smap_dynamic_draws = 0;
bool g_spot_smap_detail_ran = false;
//	SSA-discard reject count for render_smap_static_cached's slot-0 (spot) call, reset and captured where
//	g_spot_smap_static_draws is (render_spot_smap zeroes it, then copies it right after the
//	render_smap_static_cached call). Counts casters r5_smap_static_cull rejected via the apply_ssa_discard gate
//	(SSA<r_ssaDISCARD or the gradient/hash fade band), which render_spot_smap passes as true, as R4's static-insert
//	leaf gate does for spot shadows.
u32 g_spot_smap_static_ssa_rejected = 0;

//	Same shape as the spot globals above, for render_point_smap: a per-face static subtotal, not a per-round one.
//	render_point_smap runs once per face and resets these at its own top (before its early-out guards, as
//	g_spot_smap_static_considered does); the caller (phase_accumulate, r5_rendertarget_accum.cpp, which sums
//	considered/draws across all six faces into point_faces_considered/point_faces_drawn) accumulates these two into
//	point_faces_static_considered/_draws after each of its six calls. They do not carry the dynamic walk's delta, as
//	the combined per-face considered/draws out-params do.
u32 g_point_smap_static_considered = 0;
u32 g_point_smap_static_draws = 0;
//	Per-face SSA-discard reject counter, same shape as g_point_smap_static_draws: reset at render_point_smap's
//	top, summed by phase_accumulate's six-face loop into point_faces_static_ssa_rejected. Counts casters rejected by
//	the apply_ssa_discard gate render_point_smap's render_smap_static_cached call passes as true (r5.h's declaration).
u32 g_point_smap_static_ssa_rejected = 0;
//	Per-face grass/detail census: set TRUE by r5_render_point_smap_detail when it issues a draw for the face just
//	rendered, reset at the top of every render_point_smap call (with the static subtotal pair above), read once by
//	phase_accumulate right after that call before the next face overwrites it.
bool g_point_smap_detail_ran = false;

//	R4's translucent-shadow draw for a local light: lights_render.cpp sets X.S.transluent=TRUE, calls
//	phase_smap_spot_tsh, then draws the strict-sorted bucket, in a static and a dynamic half (the forward-priority
//	bucket it also draws is empty under a light's i_mask). add_Dynamic collects the dynamic half into m_smap_tsh and
//	this drains it back to front (as render_scene_smap's cascade drain does for the sun). The static half is bounded
//	at its own draw site: r_dsgraph_insert_static (r__dsgraph_build.cpp) files a strict-B2F static leaf into
//	mapStaticSorted.Sorted and returns, and the only drain of that list, r_dsgraph_render_graph_sorted
//	(r__dsgraph_render.cpp), calls set_Element with its default pass argument, so one pass is R4's count for such a
//	leaf under a local light; r5_smap_static_cull matches it for spot and point (rain has a different R4 count),
//	and m_static_caster_cache holds nothing but its output. Why the bound is inert for a C++ blender (a
//	strict-sorting model has no shadow element, so the !E check drops the leaf first), why the empty-pass guard is
//	defensive, and that a mounted (Lua) strict element declaring several passes would reach it: see the pass
//	contract at r5_smap_static_cull.
//
//	No phase call precedes the drain, deliberately. R4's tsh phase is not a one-state change: it re-enables colour
//	writes, then for a real spot binds the light's own SE_L_FILL element, fills a four-vertex quad covering the whole
//	smap and draws it, and for an OMNIPART clears the bound render target instead. All of that touches the colour
//	half only. R5's local-light smap scope binds no colour attachment (phase_spot_atlas_begin/phase_point_smap_begin),
//	so there is no surface for that quad or clear to land in, and the transluent accumulation element R5 selects
//	samples depth alone. set_ColorWriteEnable would be worse than inert: CBackend latches colorwrite_override until
//	the next set_States, so the call would leak an override into the accumulation draws that follow. Depth, blend
//	and cull come from each element's own state block through set_Element, as in R4 (its tsh pass binds the light's
//	SE_L_FILL element, r4_rendertarget_phase_smap_S.cpp, which installs that element's whole state block for the
//	quad), and the per-caster set_Element in the drain below reprograms all three from the caster's own block.
//	Casters reaching the depth map is the whole of the parity this drain can deliver; coloured translucent shadows
//	need that surface first.
void CRender::drain_smap_tsh(u32& draws)
{
    if (m_smap_tsh.empty())
        return;
    // Back to front, R4's r_dsgraph_render_sorted order, on the same bounding-sphere-centre distance add_Dynamic
    // captured at collect time.
    std::sort(m_smap_tsh.begin(), m_smap_tsh.end(),
              [](const SmapTshEntry& a, const SmapTshEntry& b)
              {
                  return a.distSQ > b.distSQ;
              });
    for (const SmapTshEntry& t : m_smap_tsh)
    {
        //	Pass 0 alone, set_Element's default in r_dsgraph_render_sorted
        if (t.e->passes.empty() || t.e->passes[0] == nullptr)
            continue;
        RCache.set_xform_world(t.xform);
        RCache.set_Element(t.e);
        apply_object(RCache, t.robj);
        RCache.apply_lmaterial();
        const float ssa = t.v->vis.sphere.R * t.v->vis.sphere.R / (t.distSQ + EPS);
        const float LOD = calcLOD(ssa, t.v->vis.sphere.R);
        set_LOD(LOD);
        //	Translucent local-light shadow caster: the same demand stamp the sun's tsh drain places, right before Render().
        r5_vk_demand_touch_pass(t.e->passes[0]._get(), ssa,
                                r5_vk_demand_flags_for(t.v, t.e), EVkDemandPath::SmapCasterTsh);
        t.v->Render(RCache, LOD, RImplementation.phase);
        //	Counted per draw, not per entry: render_spot_smap and render_point_smap turn this count into
        //	out_any_casters (`draws > 0`), the admission gate: phase_accumulate drops a non-volumetric light, or a
        //	single point face, whose casters came back clear. An entry whose pass is null must not admit a light that
        //	drew nothing. Which accumulation element gets selected is a separate signal (out_transluent, the OR of the
        //	static and dynamic forward-flag observations).
        ++draws;
    }
    m_smap_tsh.clear();
}

//	Admission, re-derived from xrRender/lights_render.cpp: R4 pushes a shadowed light into L_spot_s (the batch that
//	later gets accum_spot() + render_indirect()) only when its RGraph capture found at least one static or dynamic
//	caster (bDeffered_Shadows || bForward_Shadows); a shadowed light whose capture came back empty and is not
//	volumetric hits neither branch and is never accumulated that frame (not drawn unshadowed either). The else-if is
//	the exception: a volumetric light with zero casters still joins L_spot_s so its cone still marches (R4 draws it
//	through the same shadowed accum_spot() path, against a target that never received a caster: depth stays at the
//	far-plane clear, so the shadow compare reads "nothing occludes"). out_any_casters lets the caller
//	(phase_accumulate) apply this admission. The local-light stages impose no separate ring-window cutoff; a genuine
//	allocation failure is handled at this function's end, so the required map is never published as partial.
void CRender::render_spot_smap(CLight_R5* L, const R5SmapRect& tile, Fmatrix& out_xform, u32& considered, u32& draws,
                               BOOL& out_any_casters, BOOL& out_transluent)
{
    considered = 0;
    draws = 0;
    g_spot_smap_static_considered = 0;
    g_spot_smap_static_draws = 0;
    g_spot_smap_static_ssa_rejected = 0;
    g_spot_smap_dynamic_considered = 0;
    g_spot_smap_dynamic_draws = 0;
    g_spot_smap_detail_ran = false;
    out_any_casters = FALSE;
    out_transluent = FALSE;
    if (!L)
        return;
    //	The caller only sends a shadowing light here when the atlas has an image: accum_spot_plan has already ended the
    //	game otherwise. Checked again where the map is drawn, because carrying on without it would accumulate the light, and
    //	march its cone, against a missing map. A target image has no smaller fallback, so there is nothing to recover to.
    if (!r5_rt_has_image(Target->rt_spot_smap))
        Debug.do_exit(make_string("VK spot shadow: light %p is shadowing but rt_spot_smap has no "
                                  "target - required map unavailable, no recovery path.",
                                  (const void*)L));

    //	Producer-boundary allocation-failure gate: sampled after the early-outs above (an untouched ring is not this
    //	call's problem) and compared once every stage below has run; see the check near this function's end.
    const u32 overflow_before = ConstantRingVK.overflows_total;

    CFrustum F;
    build_spot_xform(L, out_xform, F);

    const R5SmapPhaseScope smap_phase(*this);
    //	The caller (phase_spot_atlas_begin) opened the atlas scope with its whole-atlas depth clear; this walk
    //	only restricts the viewport, and the scissor with it, to the light's tile. The apply is a no-op while that
    //	scope is open and reopens it (LOAD, no clear) after a leak.
    RCache.set_RT_apply();
    RCache.set_ViewportRectOverride(float(tile.x), float(tile.y), float(tile.size), float(tile.size));
    RCache.set_xform_world(Fidentity);
    RCache.set_xform_view(Fidentity);
    RCache.set_xform_project(out_xform);

    //	No local cap: a shadowing spot's required map uses the ring's real primary/spill allocation path. A genuine
    //	allocation failure is handled by the overflow check at this function's end.

    //	R4's m_moving_frames static-caster cache; see render_smap_static_cached's comment (r5_smap_static.cpp) and
    //	CLight_R5::m_static_caster_cache's (r5_light.h) for the mechanism. Slot 0: a spot light has one walk, unlike
    //	render_point_smap's six per-face slots. apply_ssa_discard=true: R4's r_dsgraph_insert_static
    //	SSA-discard/gradient-fade gate applies to every R4 static-shadow capture, spot included; the census is
    //	g_spot_smap_static_ssa_rejected, read by the '* VK smap slot N' line's "(ssa-rej N)" column
    //	(r5_rendertarget_accum.cpp).
    bool static_forward_seen = false;
    render_smap_static_cached(L, 0, L->resolve_smap_sector(), F, L->get_position(), out_xform,
                              considered, draws, true, &g_spot_smap_static_ssa_rejected,
                              SMAP_SPLIT_SPOT, &static_forward_seen);

    //	Static subtotal, captured before the dynamic walk below folds its own counts into the same considered/draws
    //	out-params.
    g_spot_smap_static_considered = considered;
    g_spot_smap_static_draws = draws;

    //	The dynamic walk and translucent drain are also uncapped local-light stages.
    m_smap_dyn_forward_seen = false;
    //	R4's transluent=TRUE half (lights_render.cpp) begins here: armed for this walk only, so add_Dynamic routes the
    //	strict-B2F casters it would otherwise merely observe into m_smap_tsh instead of dropping
    //	them. Disarmed when the walk returns: nothing after it may collect, and the drain below empties the list
    //	either way.
    m_smap_tsh_collect = true;
    r5_render_smap_dynamic(L, F, out_xform, considered, draws,
                           Target->rt_spot_smap, "spot", false, &tile);
    m_smap_tsh_collect = false;
    //	R4's sorted drain, in R4's own slot. These casters are the dynamic walk's output, so their draws fold into the
    //	dynamic subtotal below rather than a third category.
    drain_smap_tsh(draws);

    //	Dynamic subtotal is the delta left after the static one above.
    g_spot_smap_dynamic_considered = considered - g_spot_smap_static_considered;
    g_spot_smap_dynamic_draws = draws - g_spot_smap_static_draws;

    //	Admission signal for the caller, captured before the detail/grass draw below, as at R4's own admission point:
    //	grass/detail casters never factor into whether R4 admits a light, only static+dynamic do, and R4 draws them
    //	only for a light those two admitted. The tsh drain is inside that set: R4 admits on bDeffered_Shadows ||
    //	bForward_Shadows, and bForward_Shadows is the OR of a static and a dynamic half, of which this bucket is the
    //	dynamic one (the static half is drawn inline by the static walk above and reported through
    //	static_forward_seen), so these draws count toward out_any_casters.
    out_any_casters = draws > 0;
    //	R4 bForward_Shadows (lights_render.cpp), the OR of the static and dynamic halves observed above: selects
    //	SE_L_TRANSLUENT at accumulation (phase_accumulate, r5_rendertarget_accum.cpp) instead of SE_L_FULLSIZE.
    out_transluent = static_forward_seen || m_smap_dyn_forward_seen;

    //	Grass/detail casters have their own gate, independent of the dynamic walk above (grass/detail and translucent
    //	are separate subfeatures). Sun cascade grass shadows are the sun path and are untouched: this runs only from
    //	this spot-light depth pass. Not for a volumetric light without casters: R4 keeps that light for its cone alone,
    //	against an empty map.
    if (out_any_casters)
        r5_render_spot_smap_detail(L);

    //	A real allocation failure inside this required map's own production: VK_ConstantRing::Alloc's primary slice
    //	was full and its spill buffer also failed to grow (out of device memory) somewhere in the static, dynamic, tsh
    //	or detail stage above. That stage's draw lost its constants (Alloc's contract: "the caller MUST skip the
    //	draw; there is no further recovery"), so rt_spot_smap holds an incomplete map for a light whose shadow is
    //	required. Neither sampling it as a real shadow nor degrading to unshadowed is a defensible stand-in for the
    //	missing caster: the same "no recovery path" class r5_wsi_fatal terminates on, rather than papering over a
    //	corrupted local shadow map.
    if (ConstantRingVK.overflows_total != overflow_before)
        Debug.do_exit(make_string("VK spot shadow map for light %p lost a caster to a genuine "
                                  "constant-ring allocation failure mid-capture - no recovery path.",
                                  (const void*)L));

    RCache.reset_ViewportRectOverride();
}

//	The dynamic half of a shadowed spot's caster walk: actors, NPCs, mutants, physics props.
//	The local lights' sibling of render_smap_dynamic (the sun cascade's dynamic walk, r5_smap.cpp): same rsDrawDynamic
//	gate, same STYPE_RENDERABLE|STYPE_RENDERABLESHADOW query mask, same draw path through
//	set_Object/renderable_Render (that call is where the game decides what a dynamic renderable contributes to a
//	shadow pass), and the same scope-integrity fence rebinding without the staged clear if a renderable switches
//	scope mid-walk. Substituted: the light's own frustum/xform for the cascade's, and rt_spot_smap's ZB for
//	rt_smap[cascade]'s in the fence's rebind. The HOM omission carries over for the reason render_smap_dynamic gives.
//	ignore_object: R4 passes L->ignore_object into r_dsgraph_capture_dynamic so a light attached to an object (the
//	player's torch) does not shadow the hand carrying it. CLight_R5::set_ignore_object stores the value in m_ignore
//	(unlike set_volumetric and its neighbours, which discard theirs for R4 parity), so get_ignore_object() holds the
//	real object and is honoured below. Decorative override: R4 renders only L->decor_object[0..5] when any is alive,
//	skipping the spatial capture. CLight_R5::set_decor_object stores into m_decor[6], so the override is mirrored
//	below through the same set_Object/renderable_Render path (CObject is an IRenderable, xr_object.h), not R4's
//	direct decor_object->renderable_Render(&GMLight).
//	This local-light walk uses the ring's real primary/spill capacity rather than a per-pass allowance. The caller's
//	draw counters remain the admission signal; the considered/draws render_spot_smap threads through fold dynamic
//	work into the same totals, so the caller's 'VK lights:... %u statics, %u draws' fields (phase_accumulate,
//	r5_rendertarget_accum.cpp) read static+dynamic combined. R4's m_moving_frames-cached statics do not apply here:
//	this is the dynamic walk (r_dsgraph_capture_dynamic, lights_render.cpp), which R4 re-walks fresh for every
//	shadowed light every frame (it sits outside the `if (m_moving_frames<32u)` branch that gates the static walk).
//	The static half of the same considered/draws pair is cached in render_smap_static_cached. `zb_target` lets this
//	shared walk serve spot and point maps; `who` is used only by the scope-leak diagnostic. `point` takes the casters
//	from the light's one search (r5_gather_point_casters) instead of searching this frustum. `tile` is the spot's atlas
//	rect (null for a point face, which has no viewport override): a renderable that leaked a scope may also have
//	cleared the viewport override, so the rect is re-applied after each rebind.
static void r5_render_smap_dynamic(CLight_R5* L, const CFrustum& F,
                                   const Fmatrix& out_xform, u32& considered,
                                   u32& draws, ref_rt& zb_target, LPCSTR who, bool point, const R5SmapRect* tile)
{
    if (!g_SpatialSpace || !psDeviceFlags.test(rsDrawDynamic))
        return;

    //	Decorative override: if any decor object is alive, R4 renders only those and never falls through to the
    //	general capture for this light this frame, so the two branches below are mutually exclusive (R4's if/else).
    CObject* decor[6];
    u32 n_decor = 0;
    for (int i = 0; i < 6; ++i)
    {
        CObject* d = L->get_decor_object(i);
        if (d && !d->getDestroy())
            decor[n_decor++] = d;
    }

    if (n_decor > 0)
    {
        for (u32 i = 0; i < n_decor; ++i)
        {
            ++considered;
            IRenderable* r = decor[i];
            const u32 gen_before = RenderScopeVK.Generation();
            RImplementation.set_Object(r);
            r->renderable_Render_safed(&RImplementation);
            RImplementation.set_Object();
            ++draws;
            if (RenderScopeVK.Generation() != gen_before)
            {
                static u32 s_leak_last = 0;
                if (RenderDebug::Throttled(s_leak_last, 1000))
                    RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK %s smap leak: decor renderable '%s' switched the render scope - rebinding",
                                who, decor[i]->cName().c_str());
                RImplementation.smap_leak_rebind(zb_target->pZRT, out_xform);
                if (tile)
                    RCache.set_ViewportRectOverride(float(tile->x), float(tile->y), float(tile->size), float(tile->size));
            }
        }
        return;
    }

    //	Retained scratch, function-static: this free function has no `this` to hold a member on, and its two call
    //	sites (spot, point) never run concurrently or reenter each other (a single render-thread walk, one light/face
    //	fully processed before the next). Always empty on entry: every return past this point clears it explicitly.
    static xr_vector<ISpatialShared> s_dyn_casters;
    if (point)
    {
        if (!s_point_casters_gathered)
            r5_gather_point_casters(L);
        for (R5PointCaster& c : s_point_casters)
            if (F.testSphere_dirty(c.P, c.R))
                s_dyn_casters.push_back(c.spatial);
    }
    else
        g_SpatialSpace->q_frustum(s_dyn_casters, ISpatial_DB::O_ORDERED,
                                  STYPE_RENDERABLE | STYPE_RENDERABLESHADOW, F);

    CObject* ignore = L->get_ignore_object();
    for (ISpatialShared& s : s_dyn_casters)
    {
        ++considered;
        CObject* obj = s->dcast_CObject();
        if (ignore && obj == ignore)
            continue;
        IRenderable* r = s->dcast_Renderable();
        if (!r)
            continue;

        const u32 gen_before = RenderScopeVK.Generation();
        RImplementation.set_Object(r);
        r->renderable_Render_safed(&RImplementation);
        RImplementation.set_Object();
        ++draws;
        if (RenderScopeVK.Generation() != gen_before)
        {
            static u32 s_leak_last = 0;
            if (RenderDebug::Throttled(s_leak_last, 1000))
            {
                RendererLog(ELogCategory::Gap, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK %s smap leak: renderable '%s' switched the render scope inside a %s shadow walk - rebinding",
                            who, obj ? obj->cName().c_str() : "?", who);
            }
            RImplementation.smap_leak_rebind(zb_target->pZRT, out_xform);
            if (tile)
                RCache.set_ViewportRectOverride(float(tile->x), float(tile->y), float(tile->size), float(tile->size));
        }
    }
    //	The spatial share-count is the only lock holding these alive; same release render_smap_dynamic carries.
    s_dyn_casters.clear();
    return;
}
//	Grass/detail casters into a shadowed spot's depth map. R4 reference: check_grass_shadow(light*, CFrustum) gates on
//	ps_ssfx_grass_shadows.x >= 1, rsGrassShadow, r2_lights_details, L->vis.distance vs ps_ssfx_grass_shadows.z, and
//	ViewBase.testSphere(L->position, L->range*0.6f): the view frustum, not the light's own shadow frustum, because a
//	light can light grass that is itself off-camera and R4 does not pay for that. vis.distance is the camera's distance
//	to the light's registration-sphere centre (light.cpp spatial_move), not the raw light position, and R4 leaves it
//	stale and uninitialised for !bOccq || bHudMode lights; metering from the same sphere centre below is parity with
//	R4's basis, not a frame-exact match. The draw site adds has_details(), L->flags.bShadow and !decorative_light,
//	then sets fade_distance = -1 (the sentinel hw_Render_dump reads as "use light_position for fade") and
//	light_position, and calls Details->hw_Render(L); the call here passes nullptr.
//
//	fade_distance, light_position and light_range are plain CDetailManager members, so this drives them directly and
//	passes nullptr for the light (no light instance, no light.h include; DetailManager.h's USE_VK arm forward-declares
//	`class light;` so the pointer is passed through unresolved and never dereferenced). fade_distance is restored
//	after the draw rather than left dirty as in R4: CDetailManager::details_clear() resets it to 99999 at frame end,
//	but multiple shadowed spots can each run this function before that, and an unrestored -1 would make the second
//	light reuse the first light's light_position through its own fade branch.
//
//	The per-instance range reject: DetailManager_VS.cpp's `distance_to_sqr(Instance.position) >= _sqr(L->range)` is
//	R2-only there and never compiles for R4; R4's DX11 build takes hw_Render_dump from dx10DetailManager_VS.cpp, whose
//	reject is live but written against a dereferenced `light*`. The fade_distance/light_position branch in
//	r5_detail_manager_vs.cpp is not that reject (it fades by a hardcoded coefficient on XZ distance and ignores the
//	light's range). The real range cutoff needs the range without dereferencing `light*`, hence light_range, set here
//	from L->get_range() and read in r5_detail_manager_vs.cpp by its shadow-pass per-instance reject. This arm has no
//	per-instance budget (the caller's required map uses the ring's real primary/spill path) and is not used by the sun
//	cascade path.
static void r5_render_spot_smap_detail(CLight_R5* L)
{
    CDetailManager* Details = RImplementation.Details;
    if (!RImplementation.has_details() || !L->is_shadowing())
        return;

    //	check_grass_shadow's conditions, R4 order preserved.
    if (ps_ssfx_grass_shadows.x < 1)
        return;
    if (!psDeviceFlags2.test(rsGrassShadow) || !ps_r2_ls_flags.test(R2FLAG_LIGHTS_DETAILS))
        return;

    //	R4's vis.distance meters to the light's registration-sphere centre (light.cpp spatial_move), not the raw light
    //	position; see the header comment above for the stale-by-design caveat.
    Fvector sphere_P;
    float sphere_R;
    L->registration_sphere(sphere_P, sphere_R);
    const float distance = Device.vCameraPosition.distance_to(sphere_P);
    if (distance > ps_ssfx_grass_shadows.z)
        return;

    Fvector lpos = L->get_position();
    u32 mask = 0xff;
    if (!RImplementation.ViewBase.testSphere(lpos, L->get_range() * 0.6f, mask))
        return;

    //	Decorative override: a light restricted to specific decor objects does not cast a general grass shadow.
    if (r5_light_has_decor(L))
        return;

    const float saved_fade = Details->fade_distance;
    const float saved_range = Details->light_range;
    const bool saved_sector_visible = Details->light_sector_visible;
    Details->fade_distance = -1.f;
    Details->light_position = lpos;
    Details->light_range = L->get_range();
    //	R4-faithful is_sector_visible(pOutdoorSector): true if pOutdoorSector is portal-reachable from this light's
    //	own seed sector, not merely equal to it. render_smap_static_cached (r5_smap_static.cpp) already runs a TraverseSectors walk
    //	from this seed+frustum to gather static casters (slot 0 for a spot) and records whether it reached
    //	pOutdoorSector into m_static_caster_sector_visible[0] (r5_light.h): no second walk, and stale-on-freeze as R4's
    //	GMLight.traverse runs only on a fresh (m_moving_frames<32u) frame. A lamp seeded one portal inside a doorway
    //	keeps its grass shadow here, as in R4.
    Details->light_sector_visible = L->static_caster_sector_visible(0);
    //	Reached only past every early-out above, so "ran" means this light issued a grass/detail draw, not just that
    //	the gate was open.
    g_spot_smap_detail_ran = true;
    Details->hw_Render(nullptr);
    Details->fade_distance = saved_fade;
    Details->light_range = saved_range;
    Details->light_sector_visible = saved_sector_visible;
}

//	Render_point_smap's per-face grass/detail arm, derived from xrRender/lights_render.cpp and check_grass_shadow.
//	R4 can invoke check_grass_shadow/Details->hw_Render once per surviving shadowed entry that also has queued shadow
//	geometry; a shadowed point light supplies up to six omnipart entries, so up to six invocations, once per face.
//
//	check_grass_shadow's distance gate reads the light's own tracked distance, metered to its registered spatial
//	sphere (for an OMNIPART sub-light the face_sphere offset CLight_R5::face_sphere reproduces), so that gate can
//	differ per face. Its visibility gate (a frustum test against the light's raw shared position/range) reads the same
//	inputs for every omnipart child, never an offset sphere, so in isolation it returns one answer for all six faces;
//	see the visibility-gate call site below for the cvar dependency on R4's side and what this port reproduces of it.
//	Both gates reproduce R4's actual shape; visual parity outranks any per-face draw-skip optimization a different
//	sphere shape might buy.
static void r5_render_point_smap_detail(CLight_R5* L, u32 face)
{
    CDetailManager* Details = RImplementation.Details;
    if (!RImplementation.has_details() || !L->is_shadowing())
        return;

    //	check_grass_shadow's conditions, R4 order preserved; the same gate r5_render_spot_smap_detail applies.
    if (ps_ssfx_grass_shadows.x < 1)
        return;
    if (!psDeviceFlags2.test(rsGrassShadow) || !ps_r2_ls_flags.test(R2FLAG_LIGHTS_DETAILS))
        return;

    Fvector lpos = L->get_position();
    const float range = L->get_range();

    //	R4's tracked distance meters from the light's registered spatial sphere; for an OMNIPART sub-light that is the
    //	face_sphere offset CLight_R5::face_sphere reproduces, never the raw shared position every omnipart child mirrors
    //	from its parent. check_grass_shadow's distance gate reads that tracked value, so it is metered the same way.
    Fvector face_center;
    float face_radius;
    CLight_R5::face_sphere(lpos, r5_point_face_dir[face], range, face_center, face_radius);
    (void)face_radius; // face_sphere's shared signature; only the center is metered here
    const float distance = Device.vCameraPosition.distance_to(face_center);
    if (distance > ps_ssfx_grass_shadows.z)
        return;

    //	check_grass_shadow's visibility test reads the light's raw shared position/range against the camera frustum,
    //	deliberately not the per-face offset sphere the distance gate above uses. R4 draws every omnipart child off that
    //	shared position, so using face_center here would be a divergence, not a port.
    //
    //	There is no cvar branch at this call site: both gates run unconditionally every frame. On R4's side,
    //	r2_shadow_omnipart_vischeck selects which upstream occlusion-query state feeds an omnipart entry before it can
    //	reach check_grass_shadow: at 1 (the default) each omnipart child runs its own query, independently updating its
    //	visibility and its tracked distance; at 0 only the parent's query runs, and only its visibility (never its
    //	distance) is copied onto all six children.
    //
    //	This port's distance gate is source-proven to match R4's per-face metering only under vischeck=1; under
    //	vischeck=0 R4's per-child distance is never refreshed, what its compare sees was not traced, and this port's
    //	behaviour there is unverified.
    //
    //	Matching R4's gate shape (0.6 of the raw range about the raw position, not an offset/radius sphere) can admit
    //	faces a wider offset sphere would reject, raising grass-shadow draw cost on point lights whose camera-visible
    //	face now passes; no visual magnitude is claimed without a paired capture.
    u32 mask = 0xff;
    if (!RImplementation.ViewBase.testSphere(lpos, range * 0.6f, mask))
        return;

    //	Decorative override: a decorative light casts no grass shadow.
    if (r5_light_has_decor(L))
        return;

    const float saved_fade = Details->fade_distance;
    const float saved_range = Details->light_range;
    const bool saved_sector_visible = Details->light_sector_visible;
    Details->fade_distance = -1.f;
    Details->light_position = lpos;
    Details->light_range = range;
    //	R4-faithful is_sector_visible(pOutdoorSector) per this face's own slot; see r5_render_spot_smap_detail for the
    //	mechanism (piggybacked onto render_smap_static_cached's TraverseSectors walk, stale-on-freeze as R4). `face` is
    //	also the slot index for render_smap_static_cached's caster cache (one independent walk/answer per omnipart face).
    Details->light_sector_visible = L->static_caster_sector_visible(face);
    g_point_smap_detail_ran = true;
    Details->hw_Render(nullptr);
    Details->fade_distance = saved_fade;
    Details->light_range = saved_range;
    Details->light_sector_visible = saved_sector_visible;
}

//	One face of a shadowed point light's caster walk; see r5.h's declaration for the two-tier cull
//	(camera-visibility precheck, then per-caster frustum cull) and r5_render_point_smap_detail for the per-face
//	grass/detail arm. It combines the spot path's static, dynamic and grass/detail stages for one point face. R4
//	queues the omnipart[f] children as separate entries, never one unit, so each face carries its own admission
//	signal; no local budget window is introduced. out_any_casters carries this face's admission signal back to the
//	caller (the R4 derivation is in render_spot_smap's comment, shared by both callers).
void CRender::render_point_smap(CLight_R5* L, u32 face, Fmatrix& out_xform, u32& considered, u32& draws,
                                BOOL& rendered, BOOL& out_any_casters, BOOL& out_transluent)
{
    considered = 0;
    draws = 0;
    g_point_smap_static_considered = 0;
    g_point_smap_static_draws = 0;
    g_point_smap_static_ssa_rejected = 0;
    g_point_smap_detail_ran = false;
    rendered = FALSE;
    out_any_casters = FALSE;
    out_transluent = FALSE;
    if (face >= 6 || !L)
        return;
    //	Reached only when m_point_smap_ok gated us in (phase_accumulate) and L->is_shadowing(). That flag is set from
    //	face 0's target and the shader reflection alone, so faces 1 to 5 can still lack an image here. A missing one
    //	is a Debug.do_exit: a silent early return would leave this face's `shadowed`/`rendered` signals implying a map
    //	that does not exist.
    if (!r5_rt_has_image(Target->rt_point_smap[face]))
        Debug.do_exit(make_string("VK point shadow: light %p face %u is shadowing but "
                                  "rt_point_smap[%u] has no target - required map unavailable, "
                                  "no recovery path.",
                                  (const void*)L, face, face));

    //	Producer-boundary allocation-failure gate, same contract as render_spot_smap's: sampled after the early-outs
    //	above, compared once every stage below has run.
    const u32 overflow_before = ConstantRingVK.overflows_total;

    CFrustum F;
    Fvector out_center;
    float out_radius;
    build_point_xform(L, face, out_xform, F, out_center, out_radius);

    //	No whole-face camera cull here. A whole-light gate tests one sphere (light position + full range, identical
    //	for all six faces) against ViewBase, which is built once per frame from Device.mFullTransform and is one frame
    //	stale during camera motion: all six faces would cull together on pan frames and phase_accumulate would draw zero
    //	of the light's six wedges (whole-light dropout: black at night, gray by day). R4 has no such gate: its OMNIPART
    //	parts are individually captured with the current-frame frustum, HOM, and a fail-open pending occlusion query
    //	(light_vis.cpp: an in-flight query retains the old verdict, never blanket-invisible). So every requested face
    //	renders: receivers index a cube face by light-to-pixel direction, not by camera visibility, so any face can be
    //	sampled by on-screen pixels.
    rendered = TRUE;

    //	R4's point-light shadow visibility gate (r2_shadow_omnipart_vischeck, light.cpp + lights_render.cpp): its real
    //	consumer is light::vis_prepare()/vis_update() (light_vis.cpp), a D3D occlusion query (`ID3DQuery* Q`, light.h).
    //	R5's query-based gate is the separate light_occq_visible path (applied in phase_accumulate, not here); see
    //	CLight_R5::m_hom/m_occq's comment (r5_light.h). R4's query only gates a draw call, never a pixel, because every
    //	fragment it could reject is already rejected inline by the accumulate shader's att<=0 discard. The cvar's ON/OFF
    //	split (independent per-face query vs one shared query copied to all six children) is therefore a pure
    //	draw-count optimisation; keeping `rendered` unconditionally TRUE matches both R4 modes image for image, and an
    //	ad hoc HOM/frustum stand-in here would risk the whole-light dropout above for no R4-observable behaviour. The
    //	cvar is consumed here as a census only, RenderDebug::Enabled()-gated.
    if (RenderDebug::Enabled())
    {
        static u32 s_vischeck_last = 0;
        if (RenderDebug::Throttled(s_vischeck_last, 10000))
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK point smap: r2_shadow_omnipart_vischeck=%d (R4's per-face occlusion-query mode "
                        "select; image-invariant in R4 itself, see r5.h - every face still renders here "
                        "either way)",
                        ps_r2_shadow_omnipart_vischeck);
    }

    //	This face's own R4-policy size (fixed PI_DIV_2 cone, matching light.cpp's omnipart set_cone, not the
    //	wedge_margin-padded FOV build_point_xform used for its projection) before the depth-clear scope below opens.
    //	The face's own registration sphere is R4's spatial_move OMNIPART arm: optimize_smap_size runs per child in R4's
    //	vis pass and reads the child's sphere, so faces bucket by their own distance instead of the parent's.
    Fvector face_sphere_P;
    float face_sphere_R;
    CLight_R5::face_sphere(L->get_position(), r5_point_face_dir[face], L->get_range(),
                           face_sphere_P, face_sphere_R);
    const u32 point_smap_size = r5_compute_smap_size(L, face_sphere_P, face_sphere_R,
                                                     r5_point_face_dir[face], PI_DIV_2, face);
    Target->ensure_point_smap_size(face, point_smap_size);

    const R5SmapPhaseScope smap_phase(*this);
    //	Depth scope open (clear-armed) + eager apply + the three xform uploads.
    Target->phase_point_smap_begin(face);
    //	Same reasoning as render_spot_smap's eager set_RT_apply(): the walk below is routinely empty and an unconsumed
    //	scope would leave rt_point_smap[face] holding stale depth under a light still flagged shadowed.
    RCache.set_RT_apply();
    RCache.set_xform_world(Fidentity);
    RCache.set_xform_view(Fidentity);
    RCache.set_xform_project(out_xform);

    //	Per-caster cull against the face's own shadow frustum (F.testSphere_dirty), as render_spot_smap's static walk.
    //	No local cap: this face's required map uses the ring's real primary/spill allocation path; a genuine allocation
    //	failure is handled by the overflow check at this function's end.
    //	R4's m_moving_frames static-caster cache; see render_smap_static_cached's comment and
    //	CLight_R5::m_static_caster_cache's (r5_light.h) for the mechanism. `face` doubles as the slot index: one independent
    //	settle counter per face, mirroring R4's six independent omnipart[f] sublights each carrying their own
    //	m_moving_frames. apply_ssa_discard=true: R4's point-light static-shadow capture (light::export_'s six omnipart[f]
    //	children, light.cpp, each walked through CDSGraphManager::r_dsgraph_capture_static -> add_Static ->
    //	r_dsgraph_insert_static, lights_render.cpp) applies the SSA<r_ssaDISCARD hard reject + hash-weighted gradient
    //	fade to every leaf it captures, the same gate r5_smap_static_cull ports (r5_ssa_discard_static). Without it a
    //	single settled point light replays hundreds of static draws per frame across six faces with no distance/SSA
    //	reduction, multiplying what R4 would already have discarded before a face's m_static_caster_cache slot.
    //	Independent per face, as R4's per-omnipart capture. Census: g_point_smap_static_ssa_rejected, read by
    //	phase_accumulate's point-face loop into point_faces_static_ssa_rejected and printed as '* VK point smap:...
    //	(ssa-rej N)' (r5_rendertarget_accum.cpp).
    bool static_forward_seen = false;
    render_smap_static_cached(L, face, L->resolve_smap_sector(), F, L->get_position(), out_xform,
                              considered, draws, true, &g_point_smap_static_ssa_rejected,
                              SMAP_SPLIT_POINT, &static_forward_seen);
    //	Static subtotal, captured before the dynamic walk folds its own counts into the same considered/draws
    //	out-params (the capture point of render_spot_smap's g_spot_smap_static_considered/draws).
    g_point_smap_static_considered = considered;
    g_point_smap_static_draws = draws;

    //	The shared dynamic walk targets this face's map and remains uncapped.
    m_smap_dyn_forward_seen = false;
    m_smap_tsh_collect = true;
    r5_render_smap_dynamic(L, F, out_xform, considered, draws,
                           Target->rt_point_smap[face], "point", true, nullptr);
    m_smap_tsh_collect = false;
    drain_smap_tsh(draws);

    //	Admission signal for this face alone, captured before the grass draw as in render_spot_smap. The caller drops or
    //	keeps each face by its own signal, as R4 does its six omnipart entries.
    out_any_casters = draws > 0;
    //	R4 bForward_Shadows (lights_render.cpp) for this face; see render_spot_smap for the shared derivation.
    out_transluent = static_forward_seen || m_smap_dyn_forward_seen;

    //	Per-face grass/detail arm; see its header comment for its gates. R4 captures and tests each omnipart entry by
    //	itself, so a face without casters gets no grass even when another face of the light has some.
    if (out_any_casters)
        r5_render_point_smap_detail(L, face);

    //	A real allocation failure inside this face's own required map production; see render_spot_smap's end-of-function
    //	comment for the contract, which applies per face.
    if (ConstantRingVK.overflows_total != overflow_before)
        Debug.do_exit(make_string("VK point shadow map for light %p face %u lost a caster to a "
                                  "genuine constant-ring allocation failure mid-capture - no "
                                  "recovery path.",
                                  (const void*)L, face));
}
