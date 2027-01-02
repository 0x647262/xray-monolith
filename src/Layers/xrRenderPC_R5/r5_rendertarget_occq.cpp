//	r5_rendertarget_occq.cpp - the occlusion queries of the shadowed local lights' hulls.

#include "stdafx.h"

#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkDraw.h" // vk_draws_submitted, phase_occq's skipped-draw check
#include "r5_rendertarget_accum_internal.h"

//	phase_occq's cheap rejects, phase_accumulate's own in its order: sector visibility, fog distance and the
//	full-detail range from the registration sphere, behind the camera, and an empty screen rectangle. LOD is
//	implied by is_shadowing(), which the caller has already tested.
static bool r5_occq_light_in_view(CLight_R5* L, const CEnvDescriptorMixer* fog_env, const R5FullDetail& full_detail,
                                  u32 width, u32 height)
{
    if (!RImplementation.light_visible_from_sectors(L))
        return false;
    if (!fog_env)
        return false; // phase_accumulate fails closed without an environment
    {
        Fvector fog_sphere_P;
        float fog_sphere_R;
        L->registration_sphere(fog_sphere_P, fog_sphere_R);
        if (Device.vCameraPosition.distance_to_sqr(fog_sphere_P) > _sqr(fog_env->fog_distance) ||
            r5_full_detail_reject_light(full_detail, L, fog_sphere_P, fog_sphere_R))
            return false;
    }
    Fvector posVS;
    Device.mView.transform_tiny(posVS, L->get_position());
    const float effectiveRange = L->get_range() * 0.95f;
    if (posVS.z + effectiveRange < 0.f)
        return false;
    Irect rect{};
    if (r5_light_scissor(posVS, effectiveRange, width, height, rect) &&
        (rect.x2 <= rect.x1 || rect.y2 <= rect.y1))
        return false; // phase_accumulate's n_offscreen
    return true;
}

//	Re-applies the G-buffer set ahead of phase_occq's first hull draw. false when no rendering scope
//	opened: a hull drawn outside one is dropped and would read as hidden. With `occq_dbg` it also records
//	the draw state the frame's first hull sees.
static bool r5_occq_open_scope(CRenderTarget& rt, u32 frame, bool occq_dbg)
{
    //	The scope normally still holds the G-buffer set and this is a no-op re-bind. If a
    //	dispatch closed it, RCache's RT cache was invalidated; the explicit invalidate here
    //	makes the reopen unconditional even if that stops being true.
    const bool scope_was_open = RenderScopeVK.IsOpen();
    if (!scope_was_open)
        RCache.invalidate_RT();
    RCache.set_RT(rt.rt_Position->pRT, 0);
    RCache.set_RT(rt.rt_Color->pRT, 1);
    RCache.set_RT(rt.rt_Heat->pRT, 2);
    RCache.set_RT(rt.rt_MotionVectors->pRT, 3);
    RCache.set_ZB(rt.rt_Depth->pZRT);
    RCache.set_RT_apply();
    RCache.set_Scissor(nullptr, "r5_occq");
    if (!RenderScopeVK.IsOpen())
        return false;
    if (occq_dbg)
    {
        //	First-hull draw state: is the depth the hulls test the scene's own, when was it
        //	last cleared, and what viewport/scissor the hull draws see.
        CRender::OccqScopeProbe sp{};
        sp.frame = frame;
        sp.depth_view = u64((uintptr_t)RenderScopeVK.DepthView());
        sp.depth_image = u64((uintptr_t)RenderTargetsVK.ImageOf(RenderScopeVK.DepthView()));
        sp.scene_depth_image = u64((uintptr_t)RenderTargetsVK.ImageOf((VkImageView)rt.rt_Depth->pZRT));
        sp.extent_w = RenderScopeVK.Extent().width;
        sp.extent_h = RenderScopeVK.Extent().height;
        sp.opens = RenderScopeVK.Opens();
        sp.depth_clear_frame = RenderScopeVK.LastDepthClearFrame();
        sp.depth_clear_opens = RenderScopeVK.LastDepthClearOpens();
        sp.depth_clear_who = RenderScopeVK.LastDepthClearWho();
        sp.open_cleared_depth = RenderScopeVK.OpenedWithDepthClear() ? true : false;
        sp.scope_was_open = scope_was_open;
        sp.scissor_enabled = RCache.m_scissor_enabled;
        sp.scissor = RCache.m_scissor;
        sp.vp_override_w = RCache.get_ViewportSizeOverride().x;
        sp.vp_override_h = RCache.get_ViewportSizeOverride().y;
        sp.depth_format = u32(RenderScopeVK.DepthFormat());
        RImplementation.occq_note_scope(sp);
    }
    return true;
}

//	R4's light::vis_prepare() occlusion test, ported to async Vulkan occlusion queries. Modes 1 and 2
//	issue queries and keep state identically; the mode-1 GATE lives in phase_accumulate /
//	smap_static_prefetch (CRender::light_occq_visible), which read this function's verdicts. This
//	function never consults the gate: a face the gate skips is still queried every frame (a hidden
//	face re-arms to frame + 1), the only way it can become visible again.
//
//	WHERE: CRender::render_gbuffer_geometry calls it after render_scene_particles_gbuffer() (the last
//	opaque scene draw) and before gbuffer_prehud_snapshot() and the HUD, so the hulls test against the whole world
//	and the weapon never occludes a light. It is a CRenderTarget member because it draws with the
//	accumulation stage's mask pass and light-volume hulls.
//
//	WHAT: for every face phase_accumulate would render a SHADOWED map for, draw the face's bounding
//	hull with the accum_mask.vs + dumb.ps pass (colour write 0, Z test on, Z write off, LESSEQUAL;
//	its own state block) between a Begin/End occlusion query. Results are harvested two frames later
//	by CRender::occq_apply_harvest.
//
//	ELIGIBILITY mirrors phase_accumulate, so a face that would not be rendered is never queried (a
//	would-hide count then means 'would hide AFTER the other culls'), with the same rejects in the
//	same order: active; POINT or SPOT; shadowed as the point/spot branches decide it (m_*_smap_ok &&
//	is_shadowing(), which already contains the LOD admission gate); light_visible_from_sectors; fog
//	distance from the registration sphere (fail closed without an environment); the full-detail range from
//	the same sphere; behind-camera z; the off-screen scissor rect; and point_face_camera_culled. That last
//	test uses a box around the hull, so a face just past the screen edge can be queried with its hull off
//	screen. It then reads hidden, and its light returns about two frames after the hull comes into view, as
//	on R4, which queries every face.
//	Exempt (always visible, never queried): HUD-mode lights (their position is in HUD space until the
//	accumulate bracket's hud_to_world_apply, so they are skipped before ANY position-dependent test),
//	lights whose owner cleared get_occq_mode() (R4's flags.bOccq), and the player torch.
//	Volumetric lights are queried, as on R4. A visible cone is not culled, because the hull drawn is
//	the light's own volume (R4's draw_volume: the cone of a spot, the sphere part of a point face),
//	not the lamp's origin: the hull is convex and the camera outside it, so any point inside it that is
//	in front of the scene lies behind a front face that is also in front, and that pixel passes (R4's
//	four-sample minimum aside). The march is clipped to the light's frustum, which reaches a little past the
//	hull; what it adds out there goes with the verdict, as on R4.
//
//	SCHEDULE and STATE are R4's, per face: a face tests when Device.dwFrame >= frame2test. The
//	camera-inside rule is light::vis_prepare's (distance to the registration sphere <= R*1.01 +
//	safe_area + R*0.1, safe_area as computed in that function): such a face is visible, not queried,
//	re-checked in 1..3 frames. The sphere is the face sphere for point faces and the cone's enclosing
//	sphere for spots (r5_light_spatial_sphere). Stencil is R4's: off for a shadowed volumetric spot, so
//	a shaft seen only against the sky counts, else LESSEQUAL 0x01 0xff 0x00 (a point face seen only
//	against the sky is therefore hidden). Cull CCW (camera outside the volume by construction). A face is re-armed
//	at issue time so the 2-frame latency does not re-query it: visible faces wait 3 frames (the
//	harvest overwrites it with R4's 10..20), a face with a hidden streak is re-tested every frame.
//
//	STALENESS: a not-visible face with no result for more than R5_OCCQ_STALE_FRAMES frames is reset
//	to visible and may test at once: its hull was off-screen or culled and never re-queried, so the
//	old verdict is untrustworthy. Done for every shadowed active face before any cull can skip it.
//
//	FAIL OPEN: no pool / no frame / slot full (R5_OCCQ_NONE) = no query. A hull draw PrepareDrawVK
//	refused (vk_draws_submitted did not move) reads 0 samples for a draw that never happened, so its
//	query is cancelled (HWVK.OccqCancel) and harvests as Invalid, leaving the face's state untouched.
//
//	BINDING: the four G-buffer colour targets plus rt_Depth are re-applied before the first hull draw
//	(VK_RenderScope::Set early-outs on an identical set, so it is free while the scope is open;
//	vk_submit_dispatch from the fluid sim can have closed it and invalidated RCache's RT cache, which
//	this reopens with LOAD). Bound lazily: frames with nothing to query touch no render state.
void CRenderTarget::phase_occq()
{
    //	SVP/scope frames never issue or flip state (the caller already skips them; restated so the
    //	function is safe on its own). m_accum_ready: accum_init, which builds g_r5_accum_mask and the hull
    //	buffers, runs lazily inside phase_accumulate AFTER this, so until it has run every light stays visible.
    if (!RImplementation.o.light_occq || !Valid() || !m_accum_ready || RImplementation.m_svp_frame)
        return;
    R5VolumeXformScope restore_world;
    if (!HWVK.OccqAvailable() || !FrameLoopVK.m_frame_valid)
        return;
    const VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    if (VK_NULL_HANDLE == cmd || !rt_Depth || !rt_Position || !rt_Color || !rt_Heat || !rt_MotionVectors)
        return;

    R5_GPU_SUBZONE("occq/hulls");
    const u32 frame = Device.dwFrame;
    //	One overflow line per call: every remaining face of a full slot would repeat it.
    bool warned_overflow = false;
    const CEnvDescriptorMixer* fog_env =
        (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
            ? g_pGamePersistent->Environment().CurrentEnv
            : nullptr;
    const R5FullDetail full_detail = r5_full_detail_latch();

    //	light::vis_prepare's safe_area.
    float safe_area = VIEWPORT_NEAR;
    {
        const float a0 = deg2rad(Device.fFOV * Device.fASPECT * 0.5f);
        const float a1 = deg2rad(Device.fFOV * 0.5f);
        const float x0 = VIEWPORT_NEAR / _cos(a0);
        const float x1 = VIEWPORT_NEAR / _cos(a1);
        const float c = _sqrt(x0 * x0 + x1 * x1);
        safe_area = _max(_max(VIEWPORT_NEAR, _max(x0, x1)), c);
    }

    //	Point-face camera frustum, built exactly as phase_accumulate builds it.
    CFrustum point_cull_cam;
    point_cull_cam.CreateFromMatrix(Device.mFullTransform, FRUSTUM_P_LRTB | FRUSTUM_P_FAR);

    bool bound = false;
    bool scope_ok = true;
    const Fvector no_roll = {0.f, 0.f, 0.f};
    //	Diagnostics (-dxdebug only, CRender::occq_log_harvest): the first hull's draw state. Pure
    //	reads of CPU state; nothing below changes a draw or a decision.
    const bool occq_dbg = RenderDebug::Enabled();

    for (CLight_R5* L : RImplementation.v_all_lights)
    {
        if (!L->get_active())
            continue;
        const IRender_Light::LT type = L->get_type();
        if (type != IRender_Light::POINT && type != IRender_Light::SPOT)
            continue;
        //	HUD lights: position still in HUD space here. R4 also keeps them visible unconditionally.
        //	No counter: nothing of theirs is tested.
        if (L->get_hud_mode() || !L->get_occq_mode())
            continue;

        const bool is_spot = IRender_Light::SPOT == type;
        //	The exact shadowed condition of phase_accumulate's two branches.
        const bool shadowed = is_spot ? (m_spot_smap_ok && L->is_shadowing())
                                      : (m_point_smap_ok && L->is_shadowing());
        if (!shadowed)
            continue; // R4 R2FLAG_EXP_DONT_TEST_UNSHADOWED: unshadowed lights are never tested
        const u32 nfaces = is_spot ? 1u : 6u;

        //	Staleness reset, before any cull below can make this light skip testing.
        //	R4 R2FLAG_EXP_DONT_TEST_SHADOWED (light::vis_prepare): the light counts as visible and is
        //	not queried, so every face is reset here rather than left on its last verdict.
        const bool skip_test = !!ps_r2_ls_flags.test(R2FLAG_EXP_DONT_TEST_SHADOWED);
        for (u32 f = 0; f < nfaces; ++f)
        {
            CLight_R5::OccqFace& st = L->occq_face(f);
            if (skip_test || (!st.visible && frame - st.last_result_frame > R5_OCCQ_STALE_FRAMES))
            {
                st.visible = true;
                st.inv_streak = 0;
                st.frame2test = frame;
                //	A reset face has no result: 0 keeps it out of the statistics screen's tested count.
                st.last_result_frame = 0;
            }
        }
        if (skip_test)
            continue;

        if (!r5_occq_light_in_view(L, fog_env, full_detail, m_width, m_height))
            continue;

        //	Exempt: always visible, never queried.
        if (L->get_is_playerlight())
            continue;

        const Fvector& posWS = L->get_position();
        for (u32 f = 0; f < nfaces && scope_ok; ++f)
        {
            //	An off-screen face is not queried: its verdict goes stale and reads visible.
            if (!is_spot && RImplementation.point_face_camera_culled(L, f, point_cull_cam))
                continue;

            CLight_R5::OccqFace& st = L->occq_face(f);
            if (frame < st.frame2test)
                continue; // a test is scheduled for later: keep the old verdict

            Fvector sphere_P;
            float sphere_R;
            if (is_spot)
                r5_light_spatial_sphere(R5_LV_CONE, posWS, L->get_direction(), L->get_range(), L->get_cone(),
                                        sphere_P, sphere_R);
            else
                r5_light_spatial_sphere(R5_LV_SPHERE_PART, posWS, r5_lv_face_axis[f], L->get_range(), PI_DIV_2,
                                        sphere_P, sphere_R);
            //	light::vis_prepare's camera-inside rule.
            if (Device.vCameraPosition.distance_to(sphere_P) <= sphere_R * 1.01f + safe_area + sphere_R * 0.1f)
            {
                st.visible = true;
                st.inv_streak = 0;
                st.last_result_frame = frame;
                st.frame2test = frame + ::Random.randI(1, 3); // R4 delay_small_min/max
                continue;
            }

            if (!bound)
            {
                bound = true;
                scope_ok = r5_occq_open_scope(*this, frame, occq_dbg);
                if (!scope_ok)
                    break;
            }

            Fmatrix volume;
            u32 shape;
            if (is_spot)
            {
                shape = R5_LV_CONE;
                r5_light_volume_xform(posWS, L->get_direction(), L->get_right(), L->get_range(), L->get_cone(),
                                      R5_LV_CONE, volume);
            }
            else
            {
                shape = R5_LV_SPHERE_PART;
                r5_light_volume_xform(posWS, r5_lv_face_axis[f], no_roll, L->get_range(), PI_DIV_2,
                                      R5_LV_SPHERE_PART, volume);
            }

            const u32 idx = HWVK.OccqBegin(cmd);
            if (R5_OCCQ_NONE == idx)
            {
                //	Slot full (frame validity and the pool were checked at entry): no information, fail open.
                if (occq_debug && !warned_overflow && 0 == frame % 40)
                {
                    warned_overflow = true;
                    Msg(" RENDER [Warning]: Too many occlusion queries were issued(>%u)!!!", R5_OCCQ_PER_SLOT);
                }
                continue;
            }
            r5_set_pass(g_r5_accum_mask.state, g_r5_accum_mask.ps, g_r5_accum_mask.dbg, &g_r5_accum_mask.table,
                        g_r5_accum_mask.tex[0]);
            r5_accum_volume_xforms(volume);
            Fmatrix wvp;
            wvp.mul(Device.mFullTransform, volume);
            RCache.set_c(m_const_names.m_WVP, wvp);
            RCache.set_CullMode(CULL_CCW);
            //	light::vis_prepare's arm for a shadowed volumetric spot (every light here is shadowed).
            if (is_spot && L->get_volumetric())
                RCache.set_Stencil(FALSE);
            else
                RCache.set_Stencil(TRUE, D3DCMP_LESSEQUAL, 0x01, 0xff, 0x00);
            const u32 draws0 = vk_draws_submitted(RCache);
            r5_accum_draw_volume(g_r5_accum_mask, shape);
            HWVK.OccqEnd(cmd, idx);
            if (vk_draws_submitted(RCache) == draws0)
                HWVK.OccqCancel(idx); // PrepareDrawVK refused the draw: 0 samples would be a lie
            RImplementation.occq_record(idx, L, f);
            //	Re-arm now so the harvest latency does not re-query this face meanwhile.
            st.frame2test = (st.visible && 0 == st.inv_streak) ? frame + 3 : frame + 1;
        }
    }
}
