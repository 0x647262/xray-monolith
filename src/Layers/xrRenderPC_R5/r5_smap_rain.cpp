// r5_smap_rain.cpp : the rain shelter map: its box fit, the static caster walk job and CRender::render_rain_smap.

#include "stdafx.h"
#include "r5_smap_internal.h"

R5RainWalk r5_rain_walk_state;

//	R4's shelter box radius (r4_R_rain.cpp, fBoundingSphereRadius): the sphere through the apex and the far corners
//	of a view pyramid of height `range`, with R4's own half-angles.
static float r5_rain_box_radius(float range)
{
    const float a = tanf(deg2rad(Device.fFOV) * 0.5f);
    const float c = tanf(deg2rad(Device.fFOV * Device.fASPECT) * 0.5f);
    return range * (1.f + a * a + c * c) * 0.5f;
}

//	The rain shelter map's box for this frame (apex `eye`, world->clip `xform`); false when no map is drawn.
//	R4's render_rain smap half (r4_R_rain.cpp): a square looking straight down, r5_rain_box_radius to each side and
//	centred that far ahead of the camera. R4 rents a sub-rect of the sun's map and re-renders the sun afterwards; the
//	dedicated target here and the depth range below are the differences. The texel snap is R4's: without it the
//	shelter mask crawls when the camera strafes.
static bool r5_rain_fit(const CRenderTarget& T, Fvector& eye, Fmatrix& xform)
{
    if (!r5_rt_has_image(T.rt_rain_smap))
        return false;
    if (!ps_r2_ls_flags.test(R3FLAG_DYN_WET_SURF))
        return false;
    //	R4's selector (r4_R_rain.cpp): method 0 drives the shelter off rain density, any other method off the
    //	accumulated wetness_factor.
    const float rain_factor = (ps_ssfx_gloss_method == 0)
                                  ? g_pGamePersistent->Environment().CurrentEnv->rain_density
                                  : g_pGamePersistent->Environment().wetness_factor;
    if (rain_factor < EPS_L)
        return false;

    //	R4's far (r4_R_rain.cpp): this caster pass's far plane is ps_r3_dyn_wet_surf_far, unconditional; the
    //	gloss-method-gated fallback to a fixed 250 belongs only to the receiver pass (r4_rendertarget_draw_rain.cpp),
    //	which never feeds this shelter map. No floor: the cvar is CCC_Float-clamped to [30,100]
    //	(xrRender_console.cpp).
    const float radius = r5_rain_box_radius(ps_r3_dyn_wet_surf_far);
    Fvector center = Device.vCameraPosition;
    center.x += Device.vCameraDirection.x * radius;
    center.z += Device.vCameraDirection.z * radius;
    const float texel = (2.f * radius) / float(T.m_rain_smap_size ? T.m_rain_smap_size : 1);
    center.x = floorf(center.x / texel) * texel;
    center.z = floorf(center.z / texel) * texel;

    //	+200/600 rather than R4's kilometre offsets: the depth bias is a clip fraction, so the world bias is that
    //	fraction times the depth span, and a span near R4's 3000 m would reopen the deck gap the shelter exists to
    //	close. 200 up / 600 total keeps every plausible structure; phase_rain derives its receiver bias from this
    //	span so it lands on R4's 0.3 m.
    eye.set(center.x, Device.vCameraPosition.y + 200.f, center.z);
    Fvector dir;
    dir.set(0.f, -1.f, 0.f);
    Fvector up;
    up.set(0.f, 0.f, 1.f);
    Fmatrix V, P;
    V.build_camera_dir(eye, dir, up);
    P.build_projection_ortho(radius * 2.f, radius * 2.f, 0.1f, 600.f);
    xform.mul(P, V);
    return true;
}

static void r5_rain_walk_setup(CSector_R5* seed, const Fvector& eye, const Fmatrix& xform)
{
    R5LightWalkJob& J = r5_rain_walk_state.job;
    J.kind = SMAP_SPLIT_RAIN;
    J.frame = Device.dwFrame;
    J.seed = seed;
    J.vBase = eye;
    J.xform = xform;
    J.F.CreateFromMatrix(J.xform, FRUSTUM_P_ALL);
}

//	Worker or render thread. apply_ssa_discard=true as for spot/point. The sector-scoped candidate set (~28k on an
//	open-exterior map) is essentially the full Visuals[] walk (pOutdoorSector's root subtree covers virtually the
//	whole level outdoors), so without the SSA discard this pass's only admission filter would be the ortho-frustum
//	sphere test, unlike R4, whose shelter capture goes through the same
//	r_dsgraph_capture_static->add_Static->r_dsgraph_insert_static path as every other R4 static-shadow walk and
//	rejects sub-pixel casters via r_ssaDISCARD + its gradient fade. Rain's ortho box (r5_rain_fit) is wide enough
//	for that gap to matter far more than for a spot/point light's narrow cone.
static void r5_rain_walk_collect(const CRender& R)
{
    PROF_EVENT("R5::RainWalk", PROF_CAT(Visibility));
    R5LightWalkJob& J = r5_rain_walk_state.job;
    r5_rain_walk_state.gathered = r5_gather_casters(R, J.seed, J.F, J.vBase, J.xform, J.casters, &J.trav, nullptr, nullptr,
                                                    J.frustums, J.scratch, false);
    R.smap_static_collect(r5_rain_walk_state.gathered ? J.casters : R.Visuals, J.F, true, J);
}

void r5_rain_walk_begin(const CRender& R)
{
    r5_rain_walk_state.join();
    Fvector eye;
    Fmatrix xform;
    if (!R.walk_tables_ready() || !r5_rain_fit(*R.Target, eye, xform))
        return;
    r5_rain_walk_setup(R.pOutdoorSector, eye, xform);
    r5_rain_walk_state.task.run([&R]()
                                {
                                    r5_rain_walk_collect(R);
                                });
    r5_rain_walk_state.pending = true;
}

//	The rain shelter map: the casters of r5_rain_fit's box, drawn with their shadow element.
void CRender::render_rain_smap()
{
    //	Always joined first, ahead of the early return, so the worker never outlives the frame that spawned it.
    r5_rain_walk_state.join();
    Fvector eye;
    if (!r5_rain_fit(*Target, eye, m_rain_xform))
        return;

    const R5SmapPhaseScope smap_phase(*this);
    Target->phase_rain_smap_begin();
    RCache.set_xform_world(Fidentity);
    RCache.set_xform_view(Fidentity);
    RCache.set_xform_project(m_rain_xform);

    //	phase_rain_smap_begin armed a colour and a depth clear for the scope the first caster draw opens. With no
    //	caster nothing opens it, and the latch would stay armed until some unrelated later scope (the first shader bus
    //	stage target or phase_rain's own quads) took it and wiped what it holds. The sun, spot and point smaps open
    //	their scope eagerly for the same reason; do it here too, ahead of the grouped replay below, which reads the
    //	open scope's attachments when it starts.
    RCache.set_RT_apply();

    //	Sector-scoped admission, R4 parity (r4_R_rain.cpp's `GMRainWet.traverse(pOutdoorSector, rainwet_cull_frustum,
    //	rainwet_cull_COP, rainwet_cull_xform)`) through the gather spot/point shadows use (r5_gather_casters):
    //	without it this walk would sphere-test and draw every static visual of the level each rainy frame regardless
    //	of sector reachability. Unlike theirs, a reached sector is walked with the whole box and not with its portals'
    //	frustums: seen from straight above, an indoor sector's own roof lies outside the frustum of the door it is
    //	entered through, and losing it would wet the floor below. R4 clips here too and can lose that roof; R5 keeps
    //	it on purpose. Seeded at pOutdoorSector (R4 seeds the same way,
    //	never the visible camera sector: rain shelter is outdoor-only); `eye` is vBase, this pass's shadow-view anchor,
    //	as render_spot_smap/render_point_smap pass L->get_position(). The worker's job is used when it was built for
    //	exactly this box; otherwise the same function runs here, so both give the same list.
    R5LightWalkJob& J = r5_rain_walk_state.job;
    if (J.frame != Device.dwFrame || J.seed != pOutdoorSector || 0 != memcmp(&J.vBase, &eye, sizeof(Fvector)) ||
        0 != memcmp(&J.xform, &m_rain_xform, sizeof(Fmatrix)))
    {
        r5_rain_walk_setup(pOutdoorSector, eye, m_rain_xform);
        r5_rain_walk_collect(*this);
    }
    if (r5_rain_walk_state.gathered)
        R5_TraverseReport(J.seed, J.vBase, 0, J.trav);

    //	The grouped replay the frozen and fresh local lights use; shadow passes are depth-only and order-independent
    //	(see R5MdiReplay).
    u32 draws = 0;
    r5_replay_static_casters(*this, J.items, draws);

    if (RenderDebug::Enabled())
    {
        static u32 s_rain_census_last = 0;
        if (RenderDebug::Throttled(s_rain_census_last, 2000))
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK rain smap: seed %s | candidates %u | considered %u, ssa-rejected %u, draws %u",
                        r5_rain_walk_state.gathered ? "sector" : "flat-fallback",
                        r5_rain_walk_state.gathered ? u32(J.casters.size()) : u32(Visuals.size()), J.considered, J.ssa_rejected, draws);
    }
}
