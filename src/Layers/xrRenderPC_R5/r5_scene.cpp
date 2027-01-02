//	r5_scene.cpp - CRender::Render, the Vulkan renderer's frame, and its phases. The scene walks and passes it calls
//	are in r5_scene_static.cpp, r5_scene_dynamic.cpp and r5_scene_forward.cpp. Declarations live in r5.h; shadow maps
//	are in r5_smap*.cpp, the rest of CRender in r5.cpp, shared pieces in r5_internal.h.
//	1. The phase order in CRender::Render is R4's and is load-bearing: game code called from these passes has
//	ORDER-DEPENDENT SIDE EFFECTS (renderable_Render decides what an object contributes from the phase it is called
//	in; CActor's shadow arm un-hides head bones that the first-person body draw then re-hides). Moving a call can
//	change the picture in a way no draw-state census sees.
//	2. Every `continue` in render_static_admit owns a counter (bar the static 3DSS arm, which no real content reaches),
//	and the throttled report checks that the dispositions sum to the visual count. An uncounted exit is geometry dropped
//	without a name.
//	There is no dsgraph: the static walk collects and state-sorts its draws, the dynamic walk draws immediately, and work
//	a later scope must own (distortion, emissive, forward-blended, wallmarks, LOD impostors) is stashed in a member list
//	and drained by the pass holding the right render scope. Under PHASE_SMAP those stashes are suppressed (see
//	add_Dynamic).

#include "stdafx.h"
#include "r5.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "../xrRender/DetailManager.h"
#include "../xrRender/DetailModel.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "r5_upscaler.h"
#include "r5_fluid.h"        // r5_fluid_update/r5_fluid_volumes
#include "r5_bus_passes.h"   // r5_bus_phase - the shader bus pass slots
#include "r5_hdr10.h"        // r5_hdr10_phase_bloom/_lens_flare
#include "r5_bus_mask.h"     // r5_bus_mask_* - the shader bus object masks: tag stamp, draw capture and replay
#include "r5_bus_readback.h" // r5_bus_readback_capture - the shader bus readback taps
#include "r5_ssfx_special_pos.h"
#include "r5_ssfx_terrain.h"
#include "r5_ssfx_water_data.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "../../xrEngine/environment.h"
#include "r5_create_shader.h"
#include "../xrRender/FVisual.h" // Fvisual::rm_geom (static run census)
#include "../xrRender/CHudInitializer.h"
#include "../../xrEngine/renderdoc_integration.h" // renderdoc_api_live / renderdoc_annotate_frame
#include "../../xrEngine/renderdoc_app.h"         // RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE
//	g_hud, and CCustomHUD::Render_Last for the first-person weapon
#include "../../xrEngine/CustomHUD.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkState.h" // vkState::z_enable/z_write/z_func (pass legality)
#include "../xrRenderVK/vkLog.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "r5_internal.h"

//	The 'VK lmat elide:' line and its counters (vkLightMaterial.cpp).
void r5_report_lmat_elide(u32 frames);

//	Shader debug parameters, defined in the shared xrRender_console.cpp.
extern Fvector4 ps_dev_param_1;
extern Fvector4 ps_dev_param_2;
extern Fvector4 ps_dev_param_3;
extern Fvector4 ps_dev_param_4;
extern Fvector4 ps_dev_param_5;
extern Fvector4 ps_dev_param_6;
extern Fvector4 ps_dev_param_7;
extern Fvector4 ps_dev_param_8;

namespace
{
    //	Keeps a CStatTimer Begin/End pair balanced on every exit of the scope it guards.
    struct R5StatScope
    {
        CStatTimer& timer;
        explicit R5StatScope(CStatTimer& t) : timer(t)
        {
            timer.Begin();
        }
        ~R5StatScope()
        {
            timer.End();
        }
        R5StatScope(const R5StatScope&) = delete;
        R5StatScope& operator=(const R5StatScope&) = delete;
    };

    //	Names the frame's shader debug parameters in the live RenderDoc capture, as dx10_annotate_frame does for D3D11.
    void r5_annotate_frame()
    {
        if (!FrameLoopVK.m_frame_valid || !renderdoc_api_live())
            return;
        const Fvector4 shader_params[] = {ps_dev_param_1, ps_dev_param_2, ps_dev_param_3, ps_dev_param_4,
                                          ps_dev_param_5, ps_dev_param_6, ps_dev_param_7, ps_dev_param_8};
        renderdoc_annotate_frame(shader_params, u32(std::size(shader_params)),
                                 RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE(HWVK.instance), FrameLoopVK.current().cmd);
    }
}

//	CRender::Render draws the scene at the render size and everything else at the output size
//	(r5_upscaler.h). In Render and RenderMenu the output size is in force on entry and again on every way out,
//	the early returns included, because the UI, the console and the scissor rescale read Device.dwWidth after
//	they return.
struct R5FrameSizeGuard
{
    R5FrameSizeGuard()
    {
        r5_frame_size_use_output();
    }
    ~R5FrameSizeGuard()
    {
        r5_frame_size_use_output();
    }
};

//	State CRender::Render's phases share: three flags a later phase reads back.
struct R5RenderFrame
{
    //	Set by the forward block's OnRenderPPUI_main call, read by the tail. The scene block is conditional,
    //	so the tail has to know whether the UI already went out.
    BOOL ppui_drawn = FALSE;
    //	Set by the pre-HUD snapshot, read by the special-position draw after the HUD.
    BOOL prehud_pos = FALSE;
    //	Set by AO/IL/SSR, read by the post chain's rt_ssfx_prevPos refresh.
    bool ssfx_prevpos_required = false;
};

namespace
{
    //	R4's _menu_pp condition (r4_rendertarget_phase_combine.cpp): the post-processed menu is up, so its compositor
    //	opaquely overwrites the frame and drawing a scene under it is pure cost. An SVP frame composites no menu; with
    //	the menu up it ends at render_frame_gate's CanSkipSceneRendering() test instead.
    bool r5_menu_only(bool svp_frame)
    {
        return g_pGamePersistent && g_pGamePersistent->OnRenderPPUI_query() && !svp_frame;
    }
}

//	The start of every frame, the menu's included: capture annotation, view frustum, SVP latch and bus mask latch.
void CRender::render_frame_latch()
{
    r5_annotate_frame();

    //	The frustum every visibility test reads, built where R4 builds it (r4_R_render.cpp): top of the render entry, ahead
    //	of the scene phase. It must be written before render_scene_static reads ViewBase: a default-constructed CFrustum
    //	carries zero planes, so testSphere_dirty returns TRUE for every sphere, the walk rejects nothing, offers every
    //	visible-list entry to the backend each frame and starves the constant ring.
    //	This is NOT a camera-frame split between scene and light rendering: Device.mView/mProject/mFullTransform are written
    //	once per frame by CCameraManager::ApplyDevice, before device.cpp's CommitCameraFrame() computes mFullTransform, and
    //	nothing writes them again before or during CRender::Render(), so every read in this frame's render, cached or
    //	direct, observes the same bytes. R4's light passes rebind mView/mProject at their own entry (R5's phase_accumulate
    //	too); the rebind is redundant in both renderers. A cookie one-frame lag or campfire shadow wedge is therefore not
    //	this mechanism: see CascadeAnchor (sun/cascade fit) and torch_inertion (Torch.cpp, intentional direction smoothing,
    //	default on; disable to isolate).
    ViewBase.CreateFromMatrix(Device.mFullTransform, FRUSTUM_P_LRTB + FRUSTUM_P_FAR);
    //	Latched HERE, not read fresh at End() time, because Device.mFullTransform above already carries
    //	CCameraManager::ApplyDevice's SVP projection swap when Device.m_SecondViewport.IsSVPFrame() is true.
    //	IsSVPFrame() is stable for the rest of this frame (it depends only on Device.dwFrame and the
    //	weapon-driven isActive/frameDelay state, neither of which this renderer changes), so one latch here
    //	gives CRenderDeviceRenderR5::End() (r5_device_render.cpp) a single source of truth instead of a
    //	second direct Device read.
    m_svp_frame = Device.m_SecondViewport.IsSVPFrame();

    //	Shader bus object masks: this Render's latch of the live bits (R4's top of Render()).
    r5_bus_mask_frame(m_svp_frame);
}

//	Render: R4's early-outs; false when Render must return.
bool CRender::render_frame_gate()
{
    //	R4's second early-out (r4_R_render.cpp): `if (!(g_pGameLevel && g_hud) || bMenu) { u_setrt(...); return; }` with
    //	bMenu = CanSkipSceneRendering() = IsActive() && !flGameSaveScreenshot, true wherever OnRenderPPUI_query() is
    //	(which also needs b_shniaganeed_pp). When it fires R4 draws NOTHING through Render(): CMainMenu::OnRender draws
    //	the menu's 2D dialogs itself via DoRenderDialogs(). R5 returns outright: Begin() (r5_device_render.cpp) has
    //	already opened and cleared the swapchain scope, so there is nothing for this function to bind (R4's u_setrt has no
    //	VK equivalent). Ahead of the sun gate/UpdateStaticLightFeed/HOM, which R4 does not reach in this branch either.
    IMainMenu* pMainMenu = g_pGamePersistent ? g_pGamePersistent->m_pMainMenu : nullptr;
    const bool bMenu = pMainMenu ? pMainMenu->CanSkipSceneRendering() : false;
    //	No scene is drawn, so nothing is remembered: the first frame back must not reproject against a pre-menu capture.
    if (!(g_pGameLevel && g_hud) || bMenu)
    {
        m_history_valid = false;
        return false;
    }

    //	R4's early-out after a reset (r4_R_render.cpp), reached only once the test above is false, at the
    //	same relative position (right after its own g_pGameLevel/g_hud/bMenu check, ahead of everything
    //	else). See m_bFirstFrameAfterReset in r5.h for the full mechanism.
    if (m_bFirstFrameAfterReset)
    {
        for (CLight_R5* L : v_all_lights)
            for (u8& f : L->m_static_caster_frames)
                f = 0;
        m_bFirstFrameAfterReset = false;
        m_history_valid = false;
        return false;
    }

    //	R4's fourth gate in this chain (r4_R_render.cpp; bMenu and m_bFirstFrameAfterReset tested false above,
    //	as R4's own early-outs ahead of its call). EvictStalledTextures (ResourceManager.cpp, shared) is itself
    //	gated on ps_r__tex_evict_enabled (default OFF, xrRender_console.cpp), so this tick costs nothing beyond
    //	the modulo test until an operator turns it on. DEV resolves to r5_resources() on this build
    //	(dxRenderDeviceRender.h), the same CResourceManager r5_loader.cpp reaches through DEV for
    //	UnloadAllTexturesOnLevelUnload.
    if ((Device.dwFrame % (u32)ps_r__tex_evict_interval) == 0)
    {
        DEV->EvictStalledTextures();
    }

    return true;
}

//	The frame's sun decision and light feed, for scene and menu frames.
void CRender::render_frame_prepare()
{
    //	One sun enable decision for the whole frame, read by both the cascade walk (render_scene_smap) and
    //	the composite's sun term (phase_composite). IsSun() carries R4's full three-term bSUN, -r4_dev
    //	included.
    m_bSUN = IsSun() ? TRUE : FALSE;

    //	Grows/shrinks v_static_feed against r2_allow_r1_lights and this frame's camera distance before
    //	Target->phase_accumulate() (below) walks v_all_lights; same relative position as the sun gate above,
    //	the frame's one other "is this light-ish thing on" decision.
    UpdateStaticLightFeed();
    //	After the feed, which creates lights, and before the frame's first loop over v_all_lights. A light created earlier in
    //	this frame, a muzzle flash for one, still draws in it.
    admit_new_lights();
}

//	Render: switch to the render size, previous-to-current matrix, upscaler step, frame-begin plumbing, bus 'frame'.
void CRender::render_frame_start()
{
    //	R4's switch to the render size, once the early-outs are behind it (r4_R_render.cpp). The scene, the
    //	lights, the forward pass, fog and motion blur are all drawn at it; the resolve switches back.
    r5_frame_size_use_render();
    //	R4's Matrix_Prev_to_Cur (r4_R_render.cpp, non-SVP frames only), ahead of the SSFX AO/SSS/SSS-ext
    //	passes that upload it: this frame's view composed with the inverse of the last main-camera frame's
    //	view. Identity on the first frame after any history reset, where m_prev_view holds nothing valid to
    //	invert.
    if (!m_svp_frame)
    {
        if (m_history_valid)
        {
            Fmatrix inv_prev;
            inv_prev.invert(m_prev_view);
            m_prev_to_curr.mul_43(Device.mView, inv_prev);
        }
        else
            m_prev_to_curr.identity();
    }
    //	The engine's previous matrices and wind are those of the frame before this one. After an SVP frame that is the
    //	scope camera, while the history buffers hold the last main-camera frame, so that frame's values replace them.
    if (m_svp_frame)
        m_scope_since_capture = true;
    m_prev_replaced = !m_svp_frame && m_history_valid && m_scope_since_capture;
    if (m_prev_replaced)
    {
        Device.mView_prev = m_prev_view;
        //	First-person models follow the camera, so their previous view must be of the frame that last drew them. SVP
        //	frames always draw the camera-attached ones, for which the engine's mViewCam_prev is right, and rarely the HUD.
        if (!m_scope_drew_hud)
            Device.mViewHud_prev = m_prev_view;
        Device.mProject_prev = m_prev_proj;
        Device.mFullTransform_prev = m_prev_full;
        Device.wind_anim_prev = m_prev_wind;
        RCache.set_xform_view_prev(m_prev_view);
        RCache.set_xform_project_prev(m_prev_proj);
    }
    //	The main-frame sequence the upscaler's history and jitter are indexed by steps before the frame's
    //	first draw.
    Target->upscale_step_frame();
    //	Frame-start plumbing before any phase reads the exposure pool: the one-time primes and the repoint
    //	of the tonemap alias at the completed pool entry. The LIT sky draws immediately before the combine,
    //	into the combine's own destination; the velocity-only sky pass below is a separate draw of the same
    //	dome into the motion-vector buffer.
    Target->phase_frame_begin();
    //	Shader bus stage 'frame': before the frame's first draw (R4: top of Render()).
    r5_bus_phase(ShaderBus::stage_frame);
}

//	Render: the velocity-only sky pass into rt_MotionVectors.
void CRender::render_sky_motion_vectors()
{
    //	R4's sky-velocity producer, same position in the frame (CRender::Render, r4_R_render.cpp): skybox_2t's E[1]
    //	(ssfx_sky_mv, the OnlyMV arm of dxEnvironmentRender::RenderSky) writes the dome's screen-space velocity from m_WVP
    //	against m_wvp_prev; without it the sky reprojects as static and smears against geometry in front of it. R4's
    //	consumer is CBlender_ssfx_taa (binds it as s_mv); R5's TAA resolve binds the same target under the same name.
    //
    //	Slot 2 alone with no depth-stencil, R4's bind: ssfx_sky_mv.ps declares its one output as SV_Target2, and
    //	VK_RenderScope::Set never compacts slot indices, so location 2 lands in this attachment and slots 0/1/3 stay legal
    //	holes. Do not "simplify" this to r5_set_single_RT: that binds slot 0 and the velocity write would be discarded.
    //
    //	Mask-form clear plus a forced apply, not a bare draw: the mask clears only the one bound slot (the null rest stay
    //	LOAD), and the apply makes the buffer zero even on a frame this element draws nothing, so a consumer never samples
    //	undefined content (R4's explicit ClearRenderTargetView as a load op).
    //
    //	R4's RCache.Index/Vertex.Flush() pair is deliberately NOT ported: Flush() parks mPosition at mSize, the frame-begin
    //	sentinel _VertexStream::Lock/_IndexStream::Lock test for (vkDStreams.cpp), so the next Lock takes the wrap branch
    //	and overwrites the sky's own vertices and indices in place, silently (the mid-frame-wrap report only fires when
    //	mPosition != mSize). This backend executes the draw at submit, so those bytes must survive the whole frame; R4's
    //	driver keeps the discarded pages alive for queued draws.
    if (o.ssfx_motionvectors && Target->rt_MotionVectors)
    {
        R5_PHASE(R5P_sky_mv);
        RenderScopeVK.ClearColorSlotsNextOpen("sky motion vectors", 1u << 2);
        RCache.set_RT(nullptr, 0);
        RCache.set_RT(nullptr, 1);
        RCache.set_RT(Target->rt_MotionVectors->pRT, 2);
        RCache.set_RT(nullptr, 3);
        RCache.set_ZB(nullptr);
        RCache.set_RT_apply();

        RCache.set_Stencil(FALSE);
        //	RenderSky pairs the previous view with the dome as last drawn, and an SVP frame may have drawn it at a later
        //	camera position. The dome is centred on the camera, so the previous view is centred there for this draw.
        if (m_prev_replaced)
        {
            Fmatrix sky_view = m_prev_view;
            Fvector3 offset;
            m_prev_view.transform_dir(offset, m_sky_mv_cam_pos);
            sky_view.c.invert(offset);
            RCache.set_xform_view_prev(sky_view);
        }
        g_pGamePersistent->Environment().RenderSky(true);
        if (m_prev_replaced)
            RCache.set_xform_view_prev(m_prev_view);
        m_sky_mv_cam_pos = Device.vCameraPosition;

        RCache.set_xform_world(Fidentity);
        //	Read by phase_scene_begin (r5_rendertarget.cpp) to drop slot 3 from its clear mask, so this
        //	velocity survives into the G-buffer pass as on R4.
        Target->m_sky_mv_drawn = TRUE;
    }
}

//	Render: scene begin, static/dynamic/particle G-buffer draws, ice water, light occlusion queries and details.
void CRender::render_gbuffer_geometry()
{
    {
        R5_PHASE(R5P_scene_begin);
        Target->phase_scene_begin();
    }
    //	The Winter ice material decides how the walk routes water, so it is resolved before the walk
    //	(latched; a no-op without o.ssfx_ice).
    if (Target)
        Target->ssfx_ice_ensure();
    {
        R5_PHASE(R5P_flat);
        const R5StatScope calc_scope(Device.Statistic->RenderCALC);
        render_scene_static();
    }
    //	(fluid-gate parity) R4's dx103DFluidVolume::Render() calls BOTH FluidManager.Update() and RenderFluid(), and that
    //	visual is a plain hierarchy child of its sector's root, so Render() only runs when the static-hierarchy walk reaches
    //	it (only reached sectors/nodes, only leaves passing the per-object frustum test). An off-screen volume's sim state
    //	therefore freezes until the walk reaches it again. r5_fluid_visible() (r5_fluid.h) is the R5-native equivalent
    //	(world-space bounding sphere vs ViewBase AND sector_id reachable via TraverseSectors), the identical gate
    //	r5_fluid_sorted() applies later this frame, cached per Device.dwFrame so both agree. Gated like R4's FluidManager
    //	Initialize/Update (o.volumetricfog).
    {
        R5_PHASE(R5P_fluid);
        if (RImplementation.o.volumetricfog && psDeviceFlags.test(rsDrawStatic))
        {
            const xr_vector<R5FluidVolume>& fluid_volumes = r5_fluid_volumes();
            for (u32 fi = 0, fn = u32(fluid_volumes.size()); fi < fn; ++fi)
            {
                if (r5_fluid_visible(fi))
                    r5_fluid_update(fluid_volumes[fi], fi);
            }
        }
    }
    {
        R5_PHASE(R5P_dynamic);
        const R5StatScope calc_scope(Device.Statistic->RenderCALC);
        render_scene_dynamic();
    }
    //	Particles that r5_particle_in_scene_phase takes (the SET blend mode's deffer_particle among them) go to
    //	add_Dynamic here, inside the G-buffer scope, where R4 renders its priority-0 bucket. The rest are stashed and
    //	drawn in the forward section below.
    {
        R5_PHASE(R5P_part_gb);
        render_scene_particles_gbuffer();
    }

    //	R4's Part-0 ice block (r4_R_render.cpp: `if (o.ssfx_ice) { CopyResource(rt_ssfx_temp <- rt_Color);
    //	CopyResource(rt_ssfx_accum <- rt_Position); r_dsgraph_render_water(); }`), right after the opaque
    //	dynamics and before the 3DSS depth snapshot: the water is drawn with the ice material into the
    //	G-buffer, against copies of the scene colour and position it sits in front of. Only when the
    //	s_ssfx_ice material resolved (ssfx_ice_on); a stock or GAMMA install has no ssfx_ice.ps and never
    //	gets here. R4 copies every frame; the copies only feed the water draw, so a frame without water
    //	skips them.
    if (ssfx_ice_on() && Target && !m_water.empty())
    {
        PROF_EVENT("R5::IceWater", PROF_CAT(Rendering));
        Target->ssfx_ice_snapshot();
        render_scene_water(true);
    }

    //	Per-light occlusion queries (they gate shadow and accumulation work, see light_occq_visible) are
    //	issued HERE: after every opaque scene draw that writes the depth the hulls test against (static
    //	walk, dynamics, particle G-buffer draws; the order is render_scene_dynamic ->
    //	render_scene_particles_gbuffer -> THIS -> Details -> gbuffer_prehud_snapshot -> HUD -> lods), still
    //	inside the G-buffer scope, strictly BEFORE the 3DSS depth snapshot and the HUD pass (the weapon
    //	never occludes a light) and well before phase_accumulate. SVP/scope frames never issue: the second
    //	camera's narrow FOV would read zero samples for lights outside it and write false verdicts.
    //	-no_occq costs this one branch.
    if (o.light_occq && !m_svp_frame && Target)
        Target->phase_occq();

    //	R4's slot (r4_R_render.cpp: `if (Details) Details->Render();` right after phase_scene_begin of its
    //	second G-buffer part, ahead of the rt_Position -> rt_Accumulator copy, the HUD and the lods), so the
    //	details land in the G-buffer with the depth already written by the terrain under them AND in the
    //	pre-HUD position snapshot taken just below, without any HUD geometry in it. CDetailManager::Render
    //	calls PrepareVisibility itself as its synchronization point, so there is no separate calculate call to place;
    //	the parallel hook is installed by Load() and drained by the engine's seqParallelRender.
    if (Details)
    {
        R5_PHASE(R5P_details);
        Details->Render();
    }
}

//	Render: 3DSS/special-position snapshot, the HUD weapon and the impostor pass.
void CRender::render_gbuffer_hud_lods(R5RenderFrame& ctx)
{
    //	3DSS (3D Shader Scopes) producer 1 of 2, R4's own depth snapshot, taken after the main scene draws and
    //	before the HUD block below. R4 copies before it draws the grass (r4_R_render.cpp); here the copy comes after
    //	it, so the lens sees the depth of what is really there and the scene's G-buffer scope breaks once, shared
    //	with the Position snapshot. See CRenderTarget::gbuffer_prehud_snapshot() (r5_rendertarget.cpp) for the
    //	Vulkan barrier/copy mechanics and why that scope has to close and reopen around it. Gated on
    //	scope_3D_fake_enabled exactly as R4 gates its own copy.
    //	The same scope break also takes the SSS24 pre-HUD Position snapshot (rt_Position -> rt_Accumulator)
    //	when the special-position module is active. prehud_pos pairs the snapshot with the special-position
    //	draw below: the accumulator holds last frame's lighting until a snapshot overwrites it.
    ctx.prehud_pos = FALSE;
    if ((scope_3D_fake_enabled || r5_ssfx_special_pos_active()) && Target)
    {
        R5_PHASE(R5P_prehud_snap);
        ctx.prehud_pos = Target->gbuffer_prehud_snapshot(scope_3D_fake_enabled);
    }

    //	The weapon in the player's hands. It is not in the spatial database (the HUD manager hands its
    //	visuals straight to the graph manager), so nothing above reaches it. R4 does this inside the scene
    //	phase too (r4_R_render.cpp), which puts the weapon in the same G-buffer and gets it lit.
    //
    //	R4 splits capture from render because its dsgraph enqueues; R5's add_Dynamic draws on the spot, so
    //	the one call covers both. set_HUD is handled by CHUDManager either side of the draw.
    //
    //	CHudInitializer is what makes it visible at all: HUD geometry sits centimetres from the camera and
    //	needs the much nearer HUD near plane, so the ctor swaps in mViewHud/mProjectHud and the dtor puts
    //	the world pair back (r__dsgraph_render.cpp does the same).
    if (g_hud)
    {
        R5_PHASE(R5P_hud);
        const R5StatScope hud_scope(Device.Statistic->RenderDUMP_HUD);
        CHudInitializer hud_xform(RCache, true);
        rmNear();
        m_in_hud = TRUE;
        g_hud->Render_Last(this);
        m_in_hud = FALSE;
        if (m_svp_frame)
            m_scope_drew_hud = !m_hud_mask.empty();
        //	3DSS types 1/2 (see render_scope_hud()): called here, still inside the CHudInitializer bracket
        //	this block opened above, ahead of the rmNormal() below.
        render_scope_hud();
        //	Deferred cam-attached visuals: R4's mapCamAttached drain, still in the G-buffer scope and after the HUD list.
        r5_render_cam_deferred();
        //	Shader bus HUD mask: redrawn into the mask target under the HUD projection and the
        //	near depth range, which render_scope_hud's own rmNormal() may have left. Empty when
        //	render_scope_hud has already redrawn it.
        rmNear();
        r5_bus_mask_replay_hud();
        rmNormal();
        set_Object();
    }

    //	The impostor pass, R4's slot (r4_R_render.cpp: Details, then the HUD walk, then the impostors).
    //	Deferred output: the LMODELS element writes the same G-buffer the full-detail children write, so
    //	distant trees pick up the whole lighting chain.
    {
        R5_PHASE(R5P_lods);
        render_scene_lods();
    }
}

//	Render: shader-bus world masks, wallmarks, SSS24 data passes, rain and the 'gbuffer' bus stage.
void CRender::render_gbuffer_finish(const R5RenderFrame& ctx)
{
    //	Shader bus object masks, world records: the scene depth is complete here (dynamics, impostors,
    //	details), still in the G-buffer scope. R4 redraws them right after the scene phase
    //	(r4_R_render.cpp). The HUD's own redraw is inside its bracket above.
    r5_bus_mask_replay_world();

    //	Wall marks: R4's slot (r4_R_render.cpp), after the scene phase, before the rain pass.
    //	phase_wallmarks binds rt_Color with the scene depth and sets R4's stencil/cull/colour-write state;
    //	it draws nothing itself. CWallmarksEngine::Render then draws the bullet and blood marks and, last,
    //	the level wallmarks collected in m_wmarks (R5's substitute for r_dsgraph_render_wmarks) through
    //	CRenderTarget::phase_wallmarks_level, under the shifted view and projection, in R4's order:
    //	wallmarks take priority over normal geometry, as R4's comment says.
    if (Wallmarks)
    {
        R5_PHASE(R5P_wmarks);
        Target->phase_wallmarks();
        Wallmarks->Render();
    }

    //	SSS24 data passes, R4's slot (r4_R_render.cpp): after wallmarks and before rain.
    //	$user$ssfx_pos_special (packed normal, no-HUD depth, material id) for SSS/AO, then the terrain
    //	height map (one-shot, waits for its textures). Both close the open scope and restore the staged
    //	targets; phase_rain below binds its own. Each is a cheap no-op when its module is gated off.
    {
        R5_PHASE(R5P_ssfx_data);
        if (ctx.prehud_pos)
            r5_ssfx_special_pos_draw();
        r5_ssfx_terrain_update();
    }

    //	R4's DEFER_RAIN slot: the G-buffer is complete, sky and the accumulator have not run. Wet normals
    //	and gloss land before AO and every lighting consumer.
    {
        R5_PHASE(R5P_rain);
        render_rain_smap();
        Target->phase_rain();
    }
    //	A mask target nothing drew into holds last frame's content: clear it before the first pass that can
    //	read it.
    r5_bus_mask_flush();
    //	Shader bus stage 'gbuffer': after the G-buffer and the rain (R4: after DEFER_RAIN).
    r5_bus_phase(ShaderBus::stage_gbuffer);
}

//	Render: SSFX SSS and extended-SSS producers.
void CRender::render_ssfx_sss()
{
    //	R4's SSFX SSS arm (CRenderTarget::phase_ssfx_sss, rendertarget_phase_blur.cpp), at R4's position and
    //	gate: right after rain, well before the light loop, NOT inside phase_combine's AO/IL/SSAO block.
    //	`static bool sss_rendered` mirrors R4's function-local static of the same name and purpose. The
    //	local-light (point/spot) counterpart, phase_ssfx_sss_ext, is wired into the SAME block right after
    //	it: R4's position (r4_R_render.cpp, CRender::Render, immediately following the sun arm inside the
    //	same `if (o.ssfx_sss...)` guard) and its own quality threshold (ps_ssfx_sss_quality.w rather than
    //	.z). `static bool sss_extended_rendered` mirrors R4's second function-local static.
    {
        R5_PHASE(R5P_ssfx_sss);
        static bool sss_rendered = false;
        static bool sss_extended_rendered = false;
        if (RImplementation.o.ssfx_sss && !Device.m_SecondViewport.IsSVPFrame())
        {
            if (ps_ssfx_sss_quality.z > 0.f)
            {
                Target->phase_ssfx_sss();
                sss_rendered = true;
            }
            else if (sss_rendered)
            {
                sss_rendered = false;
                Target->ssfx_sss_clear();
            }

            //	The extended-SSS producer runs only while quality.w > 0; the consumer side (accum's sss_id
            //	upload) is cut off by the SAME condition in r5_ssfxsssext_slot_of, so no stale mask is ever
            //	applied. The else-arm's clear whites the mask out on the frame quality.w drops to 0.
            if (ps_ssfx_sss_quality.w > 0.f)
            {
                Target->phase_ssfx_sss_ext();
                sss_extended_rendered = true;
            }
            else if (sss_extended_rendered)
            {
                sss_extended_rendered = false;
                Target->ssfx_sss_ext_clear();
            }
        }
    }
}

//	Render: sun cascades, the near-cascade minmax and the colour/depth rebind for the lighting phases.
void CRender::render_sun_shadows()
{
    //	Sun shadow maps in R4's slot: after the scene walks, after rain and the SSS producers, immediately ahead of the
    //	lighting work (rain and SSS neither write nor read anything the cascades produce, so this is a submission-order
    //	match). Staying BEHIND the scene walks is load-bearing beyond parity: renderable_Render has GAME-SIDE state
    //	effects. CActor's shadow arm calls m_legs_controller.update(this, true), which UN-HIDES the head bones for shadow
    //	correctness (Actor.cpp), and the first-person body render that follows re-hides them; with the smap walk ahead of
    //	the scene the un-hide would land before the g_legs body draw and the player would see their own head. Only the
    //	composite and the exposure meter sample these maps, and both run later. The restore of the scene xforms when
    //	render_scene_smap returns still matters for every later draw, and the explicit set_RT/set_ZB block below keeps
    //	the next scope from inheriting a cascade's shadow map as its depth buffer.
    render_scene_smap();

    //	The near cascade (rt_smap[0]) render_scene_smap just produced is already this frame's real depth
    //	here, satisfying the reduction's one producer-side requirement. Built ahead of phase_accumulate's
    //	sun_accum (which selects the minmax shader variant per cascade) and ahead of
    //	phase_volumetric_sun (which rebuilds the target from the far map), so every same-frame consumer of
    //	m_smap_minmax_generated sees THIS frame's decision. phase_smap_minmax_build opens its own RT scope
    //	(rt_smap_minmax, via r5_set_single_RT) and does not restore the previous attachments itself, so the
    //	explicit rt_Color/rt_Depth set_RT/set_ZB block below is what replaces that scope with the real
    //	destination for everything that follows.
    Target->phase_smap_minmax_build();

    //	Hand the following passes rt_Color alone at slot 0, not the G-buffer set: the other three attachments
    //	would only make pipelines advertise outputs no shader fills.
    RCache.set_RT(Target->rt_Color->pRT, 0);
    RCache.set_RT(nullptr, 1);
    RCache.set_RT(nullptr, 2);
    RCache.set_RT(nullptr, 3);
    //	EXPLICIT, never inherited: the sun cascade walk above leaves CASCADE 2'S SHADOW MAP as the bound
    //	ZB, so a later draw that inherits it depth-tests against the sun's view of the level. Every
    //	scope-opening block owns ALL its attachments.
    RCache.set_ZB_Read(Target->rt_Depth->pZRT);
}

//	Render: the early distortion mask for the bloom-less path.
void CRender::render_distort_no_bloom()
{
    //	Particles and rain are drawn in the post-composite forward section below, joining the reticles: R4
    //	draws its whole sorted/forward set AFTER phase_combine (r4_R_render.cpp), so those elements never
    //	pass through the tonemap. Drawing them before it would send an additive quad through t(dst + src)
    //	instead of R4's t(dst) + src: against a bright sky the curve's knee swallows the contribution and
    //	against dark geometry it amplifies it, so every billboard's rectangle lights up exactly where the
    //	background luminance changes ("blocky smoke", washed fire glow). Ordinary (non-SSFX) water also
    //	draws at R4's actual slot, after the SSR/blur/waves block below, never before the composite.

    //	Writes rt_Distort only. Without the bloom set phase_combine_final, which applies the mask, does not
    //	run; this call only keeps rt_Distort current for the visualiser's mode 8.
    if (!Target->BloomActive())
    {
        R5_PHASE(R5P_distort);
        render_scene_distort();
    }
}

//	Render: light accumulation, emissives, volumetric blur and the 'lighting' bus stage.
void CRender::render_lighting()
{
    //	Dynamic light accumulation. Reads the G-buffer (rt_Position, rt_Color) and writes every visible point and spot light
    //	into rt_Accumulator, additive. Runs before the composite so scene_lit() consumes it in the same frame.
    //
    //	A HUD-mode light's owner authors position/direction in the HUD projection, while the accumulation constants, volume
    //	hull, shadow frustum, scissor sphere, volumetric march, shadow LOD and sector seed read them as world space. R4
    //	converts in the light's setters, so everything it reads later is world space. R5 converts around phase_accumulate,
    //	which is its whole light walk. Readers outside the bracket (the fluid light gather, phase_ssfx_sss_ext) take
    //	CLight_R5::get_world_position(). The distance and LOD tests of phase_ssfx_sss_ext still use registration_sphere(),
    //	which is in HUD space for such a light.
    {
        R5_PHASE(R5P_accum);
        const R5StatScope lights_scope(Device.Statistic->RenderDUMP_Lights);
        for (CLight_R5* L : v_all_lights)
            L->hud_to_world_apply();
        //	Start the unfrozen local lights' static-caster culls on workers, with positions already in the
        //	walk's own (post-hud_to_world) space; render_smap_static_cached claims them as the accumulate
        //	loop reaches each light. Joined right after, so no task outlives the bracket (the restore below
        //	and any level unload see no worker).
        smap_static_prefetch();
        Target->phase_accumulate();
        smap_static_join();
        for (CLight_R5* L : v_all_lights)
            L->hud_to_world_restore();
    }

    //	Self-illumination belongs between the sun and the local lights (R4's DEFER_SELF_ILLUM), so phase_accumulate draws
    //	it there; this call covers a frame whose accumulate did not get that far and is a no-op otherwise.
    render_scene_emissive();

    //	R4's phase_ssfx_volumetric_blur (`if (o.ssfx_volumetric)`), at R4's position: after the per-light loop and the
    //	emissive block, well before phase_volumetric_spot()'s combine-time slot. It blurs rt_ssfx_volumetric through
    //	rt_ssfx_volumetric_tmp, and upsamples it into rt_vol_spot when the shader set has no combine for it. It shares no
    //	target with the emissive pass, so their order is submission parity, not a data dependency.
    if (RImplementation.o.ssfx_volumetric)
        Target->phase_ssfx_volumetric_blur();

    //	Shader bus stage 'lighting': R4 runs it first thing in phase_combine, after the lights and
    //	volumetrics and before phase_ssao / the SSFX AO and IL passes, which read the light accumulator.
    //	R5's accumulate and volumetric blur are done here.
    r5_bus_readback_capture(ShaderBus::readback_light, Target->rt_Accumulator._get());
    r5_bus_phase(ShaderBus::stage_lighting);
}

//	Render: downsample, SSAO and the SSFX AO/IL arms.
void CRender::render_ambient_occlusion(R5RenderFrame& ctx)
{
    //	Ambient occlusion into rt_ssao. The G-buffer is complete and untouched by the accumulator, so AO can
    //	read it here; it must run before the composite, whose scene_lit consumes the result. The meter needs
    //	no ordering against it: it reads the composed image, which already carries the occlusion.
    ctx.ssfx_prevpos_required = false;
    {
        R5_PHASE(R5P_ssao);
        //	The downsampled depth first: the AO body in this same slot and the scene combine later in the
        //	frame both read it, so it has to be written before either. Accounted to this slot, as R4 does.
        Target->phase_downsamp();
        Target->phase_ssao();

        //	R4's SSFX AO/IL arms, beside (not instead of) phase_ssao: R4 runs its vanilla/HDAO SSAO regardless of o.ssfx_ao. R4
        //	wraps BOTH arms in a single `if (!Device.m_SecondViewport.IsSVPFrame())` (no `m_bAdvancedPP` guard); R5 applies the
        //	same predicate to SSR below and to water/rain further down. Without it a scope-camera (SVP) frame writes AO/IL's
        //	persistent history targets and the next main-camera frame blends against scope-frame data. o.ssfx_ao/o.ssfx_il are
        //	FALSE on vanilla/stock 1.5.3 (r5_shader_options.cpp, FS.exist on r3\ssfx_ao.ps / ssfx_il.ps), so this block is a
        //	no-op there, as in R4.
        if (!Device.m_SecondViewport.IsSVPFrame())
        {
            BOOL ao_drawn = FALSE, il_drawn = FALSE;
            if (RImplementation.o.ssfx_ao && ps_ssfx_ao.y > 0.f)
            {
                ao_drawn = Target->phase_ssfx_ao();
                ctx.ssfx_prevpos_required = ao_drawn || ctx.ssfx_prevpos_required;
            }
            //	The IL stage's result is consumed by the combine, which binds rt_ssfx_temp2 as ssfx_il.
            if (RImplementation.o.ssfx_il && ps_ssfx_il.y > 0.f)
            {
                il_drawn = Target->phase_ssfx_il();
                ctx.ssfx_prevpos_required = il_drawn || ctx.ssfx_prevpos_required;
            }
            //	R4 clears rt_ssfx_temp/rt_ssfx_temp2 to {0,0,0,1} on every non-SVP frame BEFORE the AO/IL arms
            //	(r4_rendertarget_phase_combine.cpp), so a disabled arm reads black-opaque in the combine. Here
            //	those two targets are scratch for SSR/SSS/water/TAA later in the frame, so a skipped arm would
            //	hand the combine last frame's leftovers; seed exactly the ones no arm wrote. Both targets are
            //	only read by the SSFX AO/IL combine inputs, which exist only when r3\ssfx_ao.ps / ssfx_il.ps do.
            if (RImplementation.o.ssfx_ao || RImplementation.o.ssfx_il)
                Target->ssfx_aoil_seed_black(!ao_drawn, !il_drawn);
        }
        //	The rt_ssfx_prevPos refresh is past the composite/SSR block below: R4's single end-of-
        //	phase_combine flush, not one per consumer. Refreshing here would feed phase_ssfx_ssr's
        //	"s_prev_pos" read THIS frame's position instead of last frame's.
    }
}

//	Render: sky layer, composite, SSR, water SSR/blur/waves, ordinary water and SSFX rain.
void CRender::render_composite(R5RenderFrame& ctx)
{
    //	The sky and the clouds, once, straight into the combine destination the staging below clears (R4's
    //	order). The combine blends the lit scene over them by source alpha, so a fully fogged pixel
    //	converges onto the actual sky pixel rather than onto a fog colour.
    {
        R5_PHASE(R5P_sky_layer);
        Target->phase_scene_combine_begin();
        g_pGamePersistent->Environment().RenderSky();
        g_pGamePersistent->Environment().RenderClouds();
    }

    {
        R5_PHASE(R5P_composite);
        Target->phase_composite();
    }

    //	R4's SSFX SSR arm (CRenderTarget::phase_ssfx_ssr) at R4's position and gate: the composited-scene copy into
    //	rt_Generic_temp right after combine_1, then `if (o.ssfx_ssr && !IsSVPFrame()) { ssfx_PrevPos_Requiered = true;
    //	phase_ssfx_ssr(); }`. The copy is UNCONDITIONAL in R4: the water-SSR/blur/waves arms and the glass shader all read
    //	"$user$generic_temp" with SSR off, so a refresh gated on SSR would leave them a stale scene. Skipped only under the
    //	G-buffer visualiser, where nothing is composited to copy.
    {
        R5_PHASE(R5P_ssfx_ssr);
        if (!r__vkdebug_gbuffer)
            Target->ssfx_generic_temp_update();
        //	SSR's combine writes rt_scene in place, so skipping it leaves the un-reflected composite;
        //	intermediates (rt_ssfx_temp*) have no other consumer this frame.
        if (RImplementation.o.ssfx_ssr && !Device.m_SecondViewport.IsSVPFrame() && !r__vkdebug_gbuffer)
        {
            ctx.ssfx_prevpos_required = true;
            Target->phase_ssfx_ssr();
        }
    }

    //	The water-SSR half: R4's SSFX water-SSR arm, both halves (phase_ssfx_water_ssr builds the reflection, then
    //	phase_ssfx_water_blur/phase_ssfx_water_waves post-process it), in R4's order (build, "Save Frame", blur, waves),
    //	position (after the SSR block, before the final water render) and gate (`o.ssfx_water && !IsSVPFrame()`). Does not
    //	touch ssfx_prevpos_required: R4's water block never sets ssfx_PrevPos_Requiered.
    {
        R5_PHASE(R5P_ssfx_water);
        if (RImplementation.o.ssfx_water && !Device.m_SecondViewport.IsSVPFrame())
        {
            Target->phase_ssfx_water_ssr();
            //	SSS24 rain ripple simulation, R4's slot: right after the water-SSR save, before the blur. A
            //	no-op without rain or when gated off.
            r5_ssfx_rain_ripples();
            //	R4 skips the waves phase under o.ssfx_ice ("Disable waves phase"): the ice water was already
            //	drawn in Part 0 and the queue is empty.
            if (!ssfx_ice_on())
            {
                Target->phase_ssfx_water_blur();
                Target->phase_ssfx_water_waves();
            }
        }
    }

    //	Water ownership: R4's forward-water slot (r4_rendertarget_phase_combine.cpp: `u_setrt(rt_Generic_0, 0, 0,
    //	HW.pBaseZB); ... r_dsgraph_render_water();`), after the water-SSR/blur/waves block and before
    //	phase_ssfx_rain/RenderLast/the forward section; R4 never draws ordinary water before the composite. R4 rebinds
    //	rt_Generic_0+pBaseZB right before the draw and so must this port: render_scene_water binds nothing itself, so without
    //	the rebind it inherits whatever the blocks above left bound (phase_composite's dual-MRT rt_scene+rt_bloom_src with no
    //	depth, or phase_ssfx_water_waves's 512x512 target). phase_forward_begin() is the rt_scene/swapchain + rt_Depth stage
    //	(the R4 u_setrt equivalent, used again before render_scene_forward).
    {
        R5_PHASE(R5P_water);
        Target->phase_forward_begin(FALSE);
        render_scene_water();
    }

    //	R4's SSFX rain arm (CRenderTarget::phase_ssfx_rain, rendertarget_phase_rain.cpp), at R4's position
    //	and gate (r4_rendertarget_phase_combine.cpp: `if (o.ssfx_rain) { phase_ssfx_rain(); u_setrt(...); }
    //	RenderLast();`): right before the Environment().RenderLast() call below, R4's slot for it. No
    //	intensity/vector gate, as R4. See phase_ssfx_rain (r5_rendertarget_ssfx.cpp) for its relation to
    //	the vanilla wet-surface path (phase_rain): orthogonal, not arbitrated; R4 runs both independently.
    {
        R5_PHASE(R5P_ssfx_rain);
        if (RImplementation.o.ssfx_rain)
            Target->phase_ssfx_rain();
    }
}

//	Render: the post-tonemap forward pass, RenderLast and the in-level post-process UI.
void CRender::render_forward_section(R5RenderFrame& ctx)
{
    //	When the G-buffer visualiser is active, the composite writes raw buffer values rather than the lit
    //	frame. The forward pass draws alpha-blended geometry (water, glass, reticles) on top of the
    //	composite's output, contaminating the debug view, so it is suppressed and each mode shows the buffer
    //	and nothing else.
    if (!r__vkdebug_gbuffer)
    {
        R5_PHASE(R5P_forward);
        //	The forward pass draws AFTER the tonemap, as in R4 (its "Forward rendering" block runs inside phase_combine once the
        //	combine has written the LDR buffer, bound at slot 0 with the scene depth attached). R5's LDR buffer is rt_scene when
        //	the bloom set is alive (the swapchain otherwise); phase_forward_begin binds it with rt_Depth attached. Drawing these
        //	elements into rt_Color before the composite would send them through its tonemap curve, exposure and fog, which R4
        //	never applies to them (reticles would come out paler than DX11's), and would hit the s_position layout VUID (the
        //	G-buffer is already shader-read when this scope opens).
        //
        //	R4 draws RenderLast exactly once per frame, from phase_combine right after binding rt_Generic_0 (no heat target),
        //	before its forward set (the call in render_forward is commented out). This call is that single slot;
        //	phase_forward_begin(FALSE) is the same heat-less binding, and the heat-bound forward set opens after it.
        Target->phase_forward_begin(FALSE);
        g_pGamePersistent->Environment().RenderLast();

        //	R4's "Update rt_Generic_temp (rain and water)" refresh (`if (o.ssfx_glass) CopyResource(rt_Generic_temp,
        //	rt_Generic_0)`), right after RenderLast and before its forward block: the glass shader reads the scene INCLUDING the
        //	water, rain streaks, splashes and lightning drawn above, not the pre-water composite copy. Only meaningful while
        //	rt_scene is the image those draws landed on (BloomActive). Skipped when m_forward is empty: glass, and water without
        //	ssfx_water, are the only readers in the forward pass. The 3DSS see-through sight (models_transparent_hud.s) reads the
        //	image later, and phase_3DSSReticle_sss does not refresh it: it shows what shafts, fog, motion blur or TAA last left
        //	there, or the last copy when none of them ran, while DX11 shows the scene from this point. That is intended: the
        //	blurred sight matches the picture around it.
        if (RImplementation.o.ssfx_glass && Target->BloomActive() && !m_forward.empty())
            Target->ssfx_generic_temp_update();
        Target->phase_forward_begin(TRUE);

        //	The HUD item / cam-attached 3D UI is drawn inside this call, at its R4 slot before the sorted HUD
        //	glass (see r5_render_hud_ui3d).
        render_scene_forward();

        //	The forward-class particles drew inside render_scene_forward, in R4's priority-1 dynamic slot
        //	ahead of the strict-sorted glass and the HUD. LDR, no tonemap, no exposure, no
        //	composite fog: identical treatment to DX11's. RenderLast (rain, lightning) already ran once above,
        //	R4's only slot for it.

        //	The post-process UI belongs HERE, inside the forward block, not in the tail. R4 fires it from the forward section of
        //	r4_rendertarget_phase_combine.cpp the moment CRender::render_forward returns, with rt_Generic_0 still bound and
        //	combine_2's tonemap/AA ahead of it, so the overlay is GRADED with the scene (on the swapchain after
        //	phase_combine_final it would be ungraded over a graded scene). Safe as a plain move: rt_scene and the swapchain carry
        //	the same VkFormat in SDR (r5_d3dfmt_to_vk maps both to B8G8R8A8_UNORM; under HDR10 they differ, which the pipeline
        //	cache absorbs because it keys on the bound colour format), and the extra depth attachment only costs one more
        //	VK_PipelineKey permutation on first use.
        //	OnRenderPPUI_PP is never called from this in-level path; render_ppui() is the only place it runs. ppui_drawn,
        //	NOT an unconditional call: this block is inside `if (b_loaded && Target && Target->Valid())`, so in the main menu
        //	(no level) it never runs, and a call placed only here would leave the menu undrawn. R4 has two call sites for this
        //	reason (phase_combine in level, render_menu() for the menu); the tail call is R5's second. NOT while the pause menu
        //	is up: OnRenderPPUI_query() is true then, and drawing the menu here would composite it over a live scene inside
        //	rt_scene so the world bleeds through; R4's render_menu() draws against a FROZEN buffer, R5 has no equivalent, so
        //	the menu stays on the tail call over the finished frame. The in-game PP-UI still passes through combine_final's
        //	grading.
        if (g_pGamePersistent && !g_pGamePersistent->OnRenderPPUI_query())
        {
            R5_PHASE(R5P_ppui);
            g_pGamePersistent->OnRenderPPUI_main();
            ctx.ppui_drawn = true;
        }
    }
}

//	Render: volumetric sun/spot, bloom, distortion mask, sun shafts, fog scattering and motion blur.
void CRender::render_volumetrics_bloom()
{
    //	The volumetric arm goes first, as in R4's phase_combine (phase_combine_volumetric above phase_sunshafts). Both run in
    //	"combined" mode and the screen-space blend is ONE/INVSRCCOLOR: it reads the destination, so what it reads must
    //	already include the march. The sun march PRODUCES into the volumetric accumulator and the spot combine CONSUMES it,
    //	tonemapping the sum once, so the producer must run first. The accumulator is cleared by the lighting phase.
    {
        R5_PHASE(R5P_volsun);
        Target->phase_volumetric_sun();
    }
    {
        //	R4's phase_combine_volumetric, the OTHER volumetric arm (spot lights rather than the sun
        //	cascade).
        R5_PHASE(R5P_vol_combine);
        Target->phase_volumetric_spot();
    }

    //	Shader bus stage 'scene': the combined scene before the bloom (R4: after the MSAA resolve, before
    //	phase_bloom). rt_scene is that scene here.
    r5_bus_phase(ShaderBus::stage_scene);
    r5_bus_readback_capture(ShaderBus::readback_scene, Target->rt_scene._get());

    //	R4's tail after its forward block: phase_bloom builds the 256x256 chain off the high image the composite wrote
    //	alongside the LDR scene (forward, particles and rain live in the LDR only), and combine_2 puts scene + bloom on the
    //	swapchain with Anomaly's image corrections (combine_2_naa.ps). Both run outside the visualiser gate: phase_bloom
    //	skips itself in debug, and phase_combine_final carries the debug image (and every real frame) to the swapchain.
    //	Without the bloom set both no-op and the composite owns the swapchain directly.
    {
        R5_PHASE(R5P_bloom);
        Target->phase_bloom();
    }

    //	Distortion slot: R4's own mask-production point, post-forward, post-bloom
    //	(r4_rendertarget_phase_combine.cpp: `phase_bloom();` then the distortion-target clear and
    //	`r_dsgraph_render_distort()`), consumed only later by the final combine's E[3/4] element in
    //	phase_combine_final, below. Gated the opposite way from the early call above: this is the normal
    //	path, where the bloom MRT set is alive and phase_combine_final does the actual displacement read.
    if (Target->BloomActive())
    {
        R5_PHASE(R5P_distort);
        render_scene_distort();
    }

    //	R4's slot for the screen-space sun shafts (its phase_combine calls phase_sunshafts right after the
    //	distortion pass): after the shader bus 'scene' stage and the readback have seen the pre-shaft
    //	radiance, before fog scattering. Neither bloom (reads rt_bloom_src) nor the distortion mask (writes
    //	rt_Distort) touches rt_scene, so only the bus view of the scene differs from running it earlier.
    //	Self-gating: no-ops unless the mode and the weather both ask for shafts.
    {
        R5_PHASE(R5P_shafts);
        Target->phase_sunshafts();
    }

    //	R4's SSFX fog scattering arm (CRenderTarget::phase_ssfx_fog_scattering, rendertarget_phase_blur.cpp),
    //	at R4's position and gate (r4_rendertarget_phase_combine.cpp: `if (o.ssfx_fog &&
    //	ps_ssfx_fog_scattering > 0) { phase_ssfx_fog_scattering(); }`): after bloom, before R4's own regular
    //	blur-pyramid rebuild (this file's phase_pp_chain).
    {
        R5_PHASE(R5P_ssfx_fog);
        if (RImplementation.o.ssfx_fog && ps_ssfx_fog_scattering > 0.f)
            Target->phase_ssfx_fog_scattering();
    }
    //	R4's SSFX motion blur arm (CRenderTarget::phase_ssfx_motion_blur, rendertarget_phase_blur.cpp), at
    //	R4's position and gate (r4_rendertarget_phase_combine.cpp: `if (o.ssfx_motionblur &&
    //	ps_ssfx_motionblur.y > 0) { phase_ssfx_motion_blur(); }`): immediately after fog scattering, before
    //	R4's own blur-pyramid rebuild. R4 has no legacy-vs-SSFX motion-blur arbitration (see
    //	phase_ssfx_motion_blur in r5_rendertarget.cpp), and this port does not invent one.
    //	R4 also blurs second-viewport frames. The motion vectors of such a frame are measured against the main camera
    //	of the frame before, so the change of zoom counts as motion and can blur the scope image even at rest.
    {
        R5_PHASE(R5P_ssfx_mblur);
        if (RImplementation.o.ssfx_motionblur && ps_ssfx_motionblur.y > 0.f && !m_svp_frame)
            Target->phase_ssfx_motion_blur();
    }
}

//	Render: the post-combine pipeline - upscale/TAA or the vanilla chain, pp chain and SMAA.
void CRender::render_post_chain(const R5RenderFrame& ctx)
{
    //	Everything from here on works on the resolved frame at the output size: R4's "Reset to Target
    //	Resolution", the head of its SSS path (r4_rendertarget_phase_combine.cpp). The two sizes are equal
    //	while no upscaler is active.
    r5_frame_size_use_output();
    //	Two post-combine pipelines, selected as R4 selects them (r4_rendertarget_phase_combine.cpp: `if
    //	(!o.ssfx_core) { vanilla } else { SSS }`); the shared tail is combine_2.
    //
    //	Reset every frame, unconditionally, before TAA gets a chance to set it: CaptureFrameHistory (end of
    //	this function) reads it to decide whether phase_ssfx_taa already refreshed rt_prev_color itself this
    //	frame (see that copy in r5_rendertarget.cpp).
    m_taa_history_fresh = false;
    //	Before phase_ssfx_upscale_pos and phase_pp_chain, which must agree on the vision stages.
    Target->latch_vision_stages();
    if (RImplementation.o.ssfx_core)
    {
        PROF_EVENT("R5::PostChain", PROF_CAT(Rendering));
        //	SSS path. R4 runs TAA first, on the scene as the combine and the fog/motion-blur stages left it,
        //	and everything after it (blur pyramid, bloom, DoF, LUT, gas mask, night/heat vision, fake scope)
        //	works on the TAA output. SMAA never runs here, whatever r2_smaa says. Neither ping-pong flag has
        //	moved yet this frame (phase_pp_chain resets m_pp_chain itself later; nothing sets m_smaa_drew on
        //	this path), so TAA reads and sharpens rt_scene in place and the chain starts from there.
        Target->ssfx_core_chain_reset();
        //	An active upscaler owns the resolve: TAA never runs, and the frame leaves it in rt_sceneAA at the
        //	output size. A second-viewport frame must not reach the temporal upscaler, whose history is the
        //	main camera's, so it is only scaled. The G-buffer visualiser shows buffer values, which a vendor
        //	upscaler would filter and reproject, so it takes the plain scaling blit too.
        if (Target->upscaling())
        {
            R5_PHASE(R5P_upscale);
            if (m_svp_frame || r__vkdebug_gbuffer)
                Target->phase_ssfx_upscale_blit();
            else
                Target->phase_ssfx_upscale();
        }
        else
        {
            R5_PHASE(R5P_ssfx_taa);
            //	An SVP frame resolves nothing: m_history_valid stays true across it, so TAA here would blend
            //	the scope image against the main camera's rt_prev_color and overwrite rt_prev_color with it.
            if (!m_svp_frame && RImplementation.o.ssfx_taa && ps_ssfx_taa.x > 0.f)
                Target->phase_ssfx_taa();
        }

        //	R4's ssfx_PrevPos_Requiered copy (`CopyResource(rt_ssfx_prevPos, rt_Position)`): AFTER TAA, which binds
        //	rt_ssfx_prevPos as s_previous_depth for its disocclusion test (refreshing earlier would feed it THIS frame's depth
        //	as "previous" and zero the depth-delta check). Once per frame, after every consumer (AO, IL, SSR, TAA) has read last
        //	frame's value and before the HUD/scope passes, none of which write rt_Position. Not on an SVP frame: the copy would
        //	replace the main camera's previous position with the scope camera's.
        if (ctx.ssfx_prevpos_required && !m_svp_frame)
        {
            R5_PHASE(R5P_prevpos);
            Target->ssfx_prevpos_update();
        }

        //	R4's order for the rest of the SSS block, counted in the 3DSS census slot: the full-resolution HUD
        //	pass (rt_ssfx_taa + rt_tempzb), the upscaled position/heat the pp chain's night/heat vision and
        //	fake scope sample, the 3DSS gap fix + reticle, and the afterupscaling(true) entries drawn on the
        //	resolved scene.
        {
            R5_PHASE(R5P_3dss_reticle);
            Target->phase_ssfx_hudfull();
            Target->phase_ssfx_upscale_pos();
            if (scope_3D_fake_enabled)
                Target->phase_3DSSReticle();
            Target->phase_ssfx_afterupscaling();
        }
        //	R4 runs several separate post phases in this slot; R5 runs them as one phase_pp_chain() call. SVP
        //	handling lives inside it per stage (only the blur octaves are skipped on a secondary viewport
        //	frame, as in R4), so no IsSVPFrame() check belongs here.
        {
            R5_PHASE(R5P_ppchain);
            Target->phase_pp_chain();
        }
    }
    else
    {
        PROF_EVENT("R5::PostChain", PROF_CAT(Rendering));
        //	Vanilla path, R4's order: 3DSS reticle, the pp chain, then SMAA (r4_rendertarget_phase_combine.cpp:
        //	`if (scope_3D_fake_enabled) phase_3DSSReticle();` ... `if (ps_smaa_quality) phase_smaa();`). No
        //	TAA here: R4 only runs it on the SSS path. See CRenderTarget::phase_3DSSReticle()
        //	(r5_rendertarget.cpp) for the copy/bind/state/drain sequence it ports.
        {
            R5_PHASE(R5P_3dss_reticle);
            if (scope_3D_fake_enabled)
                Target->phase_3DSSReticle();
        }
        {
            R5_PHASE(R5P_ppchain);
            Target->phase_pp_chain();
        }
        //	R4's SMAA slot (r4_rendertarget_phase_combine.cpp: `if (ps_smaa_quality) { phase_smaa();... }`),
        //	which sits AFTER the forward/bloom block and BEFORE combine_2, so the antialiasing runs on the
        //	tonemapped LDR frame and the grading runs on the antialiased one (the DX11 order). Self-gating on
        //	r2_smaa; with it off nothing here executes and combine_final keeps its rt_scene binding, so the
        //	frame is the pre-SMAA frame bit for bit.
        {
            R5_PHASE(R5P_smaa);
            Target->phase_smaa();
        }
        //	Not on an SVP frame: the copy would replace the main camera's previous position with the
        //	scope camera's.
        if (ctx.ssfx_prevpos_required && !m_svp_frame)
        {
            R5_PHASE(R5P_prevpos);
            Target->ssfx_prevpos_update();
        }
    }
}

//	Render: combine_2, HDR10 bloom/flare, lens flares, bus 'post' and the actor post-process.
void CRender::render_combine_final()
{
    {
        R5_PHASE(R5P_combine2);
        Target->phase_combine_final();
        //	HDR10 half-res bloom, then lens flare, R4's slot (r4_rendertarget_phase_combine.cpp): straight
        //	after combine_2, before the lens-flare sprites, the bus 'post' stage and phase_pp, so they work on
        //	the unencoded image and phase_pp's HDR10_ToDisplay_World() encodes the result. On R5 the image is
        //	in rt_pp (pp_begin claims every frame), not R4's rt_Color. Counted in the
        //	combine2 census slot. Both no-op when ps_r4_hdr10_{bloom,flare}_on is 0 or the frame was not
        //	claimed.
        if (RImplementation.o.dx11_hdr10)
        {
            r5_hdr10_phase_bloom(*Target);
            r5_hdr10_phase_lens_flare(*Target);
        }
    }

    //	The lens flares and the sun's gradient glare, R4's slot (r4_rendertarget_phase_combine.cpp): after
    //	combine_2, so they draw onto the graded frame and never feed the bloom source. The small sun QUAD
    //	is not this call (it draws in the sky phase, dxEnvironmentRender.cpp, shared); this is the
    //	Render(FALSE, TRUE, TRUE) arm: the flare set and the wide gradient that make the sun read as a
    //	blazing disc on DX11. Same gate as R4; suppressed under the visualiser so instruments stay pure.
    if (ps_r2_anomaly_flags.test(R2_AN_FLAG_FLARES) && ps_r2_heatvision == 0 && !r__vkdebug_gbuffer)
    {
        R5_PHASE(R5P_flares);
        g_pGamePersistent->Environment().RenderFlares();
    }

    //	Shader bus stage 'post', R4's slot: after combine_2 and the lens flares, immediately before
    //	phase_pp. The image is rt_pp, which the final combine wrote whenever pp_begin() claimed the frame
    //	(see r5_bus_passes.h).
    r5_bus_phase(ShaderBus::stage_post);

    //	The actor/camera post-process, R4's slot (r4_rendertarget_phase_combine.cpp): after combine_2 AND
    //	after the lens flares, so the flares are inside the effect (on the PP_Complex path they drew into
    //	the same offscreen LDR image combine_2 wrote, which is what phase_pp reads). Before the HUD 3D-UI,
    //	which R4 also draws after phase_combine returns.
    //
    //	Self-gating: no-op unless CRenderTarget::pp_begin claimed the frame in phase_combine_final; otherwise
    //	combine_2 wrote the swapchain itself.
    {
        R5_PHASE(R5P_pp);
        Target->phase_pp();
    }

    //	The HUD item / cam-attached 3D UI is drawn not here but in the forward block above (R5P_ui3d), R4's
    //	slot before phase_pp, so the post chain grades and, under HDR10, PQ-encodes it with the scene.
}

//	The post-process UI over a finished frame: the menu on a menu frame, the in-game PP-UI on a scene frame whose
//	forward block did not draw it.
void CRender::render_ppui()
{
    //	The main menu draws through the post-process UI path, not through CMainMenu::OnRender: OnRenderPPUI_query() is true
    //	while the menu is up, which makes OnRender skip DoRenderDialogs and leaves the menu to OnRenderPPUI_main. The
    //	in-level call is in the forward block above (graded with the scene). This call is not redundant with it: that block
    //	sits under `if (b_loaded && Target && Target->Valid())`, FALSE in the main menu, and a menu frame runs no scene
    //	block at all, so without this call the menu would not render (black screen with only the cursor and the stats
    //	overlay, drawn by device.cpp after seqRender). ppui_drawn keeps exactly one of the two firing per frame. Nothing is
    //	lost by being ungraded: the composite never ran.
    //	OnRenderPPUI_PP (the distortion mask pass) is called here. rt_Distort is the wrong channel for it (it carries
    //	heat-shimmer UV offsets for phase_combine_final, and a menu mask would push garbage through the displacement read).
    //	Instead: rt_menu_color ("$user$menu_color") and rt_menu_mask ("$user$menu_mask"), own targets, R4's clear value
    //	(127/127/0/127) on the mask alone, and the corpus `distort` shader composited to the swapchain (R4's render_menu():
    //	colour, mask, composite).
    //	Gated on OnRenderPPUI_query(), R4's _menu_pp condition. When it is false, CMainMenu::OnRenderPPUI_main's own query()
    //	guard draws nothing, because the menu already drew through CMainMenu::OnRender -> DoRenderDialogs earlier this
    //	frame, and compositing rt_menu_color here would overwrite the swapchain with an empty target; the plain call in the
    //	else branch handles that case. Layered degrade: a missing TARGET (menu_color_begin() returns FALSE) costs the whole
    //	compositor and falls back to the direct OnRenderPPUI_main(); a missing SHADER (distort.ps absent or failing to
    //	compile) is menu_distort_composite()'s problem and degrades to a raw copy of rt_menu_color, never to FALSE.
    if (!g_pGamePersistent)
        return;
    R5_PHASE(R5P_ppui);
    if (g_pGamePersistent->OnRenderPPUI_query() && Target && Target->menu_color_begin())
    {
        g_pGamePersistent->OnRenderPPUI_main();
        Target->menu_mask_begin();
        g_pGamePersistent->OnRenderPPUI_PP();
        Target->menu_distort_composite();
    }
    else
        g_pGamePersistent->OnRenderPPUI_main();
}

//	Wall-clock-throttled check of the scope handed back to the engine.
void CRender::render_ui_handoff_check()
{
    //	The in-game console, the stats block and the dialog path draw after the frame returns, inheriting whatever scope is
    //	left open here (device.cpp runs them between seqRender and End()). If it is not an open scope on the swapchain
    //	image, their draws are recorded against nothing and the only symptom is missing UI, with no validation message. The
    //	menu is unaffected (OnRenderPPUI_main runs inside the scope).
    static u32 s_ui_last = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(s_ui_last, 10000))
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK UI handoff: scope %s, color[0] %s swapchain format",
                    RenderScopeVK.IsOpen() ? "open" : "CLOSED",
                    RenderScopeVK.ColorFormat(0) == HWVK.swapchain_format ? "==" : "!=");
    }
}

//	Render: details cleanup, the post-process UI, history capture and the UI-handoff check.
void CRender::render_frame_end(const R5RenderFrame& ctx)
{
    //	The r__vk_detail_async workers may still be copying this frame's blades into the ring; that has to end
    //	before the frame is submitted.
    r5_detail_async_join();
    //	r4_R_render.cpp, after the composite. Drops the fade distance and, when grass shadows kept the
    //	visible lists alive across the frame, frees them. Must run after the last pass that reads
    //	m_visibles, and only on a frame that drew the scene: there Details->Render() has already waited for
    //	MT_CALC. On any other frame that worker can still be filling the lists, and the next
    //	PrepareVisibility() clears them.
    if (Details && b_loaded && Target && Target->Valid())
        Details->details_clear();

    if (!ctx.ppui_drawn)
        render_ppui();

    //	See m_prev_view (r5.h) for the gating rationale. This runs only when THIS frame drew a real scene from the main
    //	camera (the scene block's gate plus !m_svp_frame, matching R4's !IsSVPFrame() guard on both its capture
    //	sites). It makes m_prev_view/m_prev_full live, per-frame, correctly-gated values a screen-space
    //	consumer can read; it does NOT by itself resolve the static/camera motion-vector arm (R4's G-buffer PS writes no
    //	per-pixel static velocity into rt_ssfx_motion_vectors; see rt_MotionVectors in r5_rendertarget.h).
    //	The ELSE matters as much as the IF: a menu frame or a not-yet-loaded/invalid Target frame is a gap a consumer
    //	must not bridge with a multi-frame-stale reference (TAA-style velocity clamping assumes ~one frame of motion, and a
    //	paused menu's seconds-old reference would explode the computed motion). Invalidating forces the first real frame
    //	after the gap to treat itself as frame one.
    //	An SVP frame is not such a gap: it draws the scope camera, captures nothing and touches no history target the main
    //	camera reads, so clearing the flag there would drop TAA/mblur on every main frame that follows a scope frame.
    if (b_loaded && Target && Target->Valid())
    {
        if (!m_svp_frame)
            CaptureFrameHistory();
    }
    else
        m_history_valid = false;

    render_ui_handoff_check();
}

//	Render: the once-a-second -vkdebug phase census (GPU time per phase, smap and light-material counters).
void CRender::render_phase_census()
{
    //	Once-a-second window report (-vkdebug): GPU time per phase plus the smap and light-material
    //	counters. Accumulated every frame, printed on a wall clock, never a frame count.
    {
        static u32 s_census_frames = 0;
        static u32 s_census_last = 0;
        static u32 s_smap_resizes = 0;

        //	RenderDebug::Enabled() is read at the site, never cached.
        if (RenderDebug::Enabled())
            ++s_census_frames;
        //	g_r5_smap_resizes is incremented live by ensure_point_smap_size
        //	(r5_rendertarget_accum.cpp); folded into the window sum and reset here so it never double-counts
        //	across two reports.
        s_smap_resizes += g_r5_smap_resizes;
        g_r5_smap_resizes = 0;

        if (RenderDebug::Enabled() && s_census_frames && RenderDebug::Throttled(s_census_last, 1000))
        {
            //	GPU time per phase, from timestamp queries. Its frames are the ones whose stamps came back in
            //	this window, so the line carries its own frame count.
            VK_GpuPhaseTimer::Totals gpu;
            GpuPhaseTimerVK.TakeTotals(gpu);
            if (gpu.frames)
            {
                static_assert(R5P_COUNT <= VK_GpuPhaseTimer::kMaxPhases, "the GPU timer holds too few phases");
                const double gk = 1e-6 / double(gpu.frames);
                string4096 gline;
                gline[0] = 0;
                float gtotal = 0.f, gother = 0.f;
                for (u32 i = 0; i < R5P_COUNT; ++i)
                {
                    const float ms = float(double(gpu.phase_ns[i]) * gk);
                    gtotal += ms;
                    if (ms < 0.05f)
                    {
                        gother += ms;
                        continue;
                    }
                    string64 entry;
                    xr_sprintf(entry, "%s %.2f ", r5_phase_name(i), ms);
                    xr_strcat(gline, entry);
                }
                RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                            "VK gpu: %sother %.2f | TOTAL %.2f of frame %.2f (unattr %.2f) ms | %u frames, %u dropped",
                            gline, gother, gtotal, float(double(gpu.frame_ns) * gk),
                            float(double(gpu.unattributed_ns) * gk), gpu.frames, gpu.dropped);
            }
            r5_report_lmat_elide(s_census_frames);
            //	Must read 0 once every bucket size a scene uses has been touched once (warm-up); see ensure_point_smap_size
            //	(r5_rendertarget_accum.cpp) for what counts as a resize (a GPU allocation, never a bucket-to-bucket repoint).
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK smap: %u resizes this frame (%.3f avg/frame over %u frames) | buckets 768/1024/1280/1536",
                        s_smap_resizes, float(s_smap_resizes) / float(s_census_frames), s_census_frames);
            s_census_frames = 0;
            s_smap_resizes = 0;
        }
    }
}

//	A frame with the post-processed menu up: no scene, only the light feed, the menu compositor and the frame's reports.
void CRender::render_menu_frame()
{
    render_frame_prepare();
    render_ppui();
    m_history_valid = false;
    render_ui_handoff_check();
    render_phase_census();
}

void CRender::Render()
{
    const R5FrameSizeGuard frame_size_guard;
    render_frame_latch();
    //	The menu draws through RenderMenu(), and CMainMenu takes the level off the render list while it is up. A level
    //	that finishes loading under an open menu adds itself back (IGame_Level::Load), so this call can see the menu too.
    if (r5_menu_only(m_svp_frame))
    {
        render_menu_frame();
        return;
    }
    if (!render_frame_gate())
        return;

    render_frame_prepare();
    //	Rasterize the occluders for this frame's camera, ahead of the walk that tests against them. R4 calls
    //	it at the same point (r4_R_render.cpp); it is guarded internally and idempotent per frame, so calling
    //	it here rather than off a worker only costs the time it takes.
    {
        R5_PHASE(R5P_hom);
        HOM.MT_RENDER();
    }

    R5RenderFrame ctx;
    if (b_loaded && Target && Target->Valid())
    {
        phase = PHASE_NORMAL;
        //	Whole scene block. The traversal, light and HUD timers below are slices of it: this renderer draws
        //	as it walks, so the walk timer cannot be separated from the draw time it contains.

        const R5StatScope dump_scope(Device.Statistic->RenderDUMP);
        //	Marks a second viewport frame on the GPU timeline. An empty zone, so that no scene zone gets a new parent.
        {
            R5_GPU_SUBZONE_W(m_svp_frame ? L"frame/svp" : nullptr);
        }
        render_frame_start();
        render_sky_motion_vectors();
        render_gbuffer_geometry();
        render_gbuffer_hud_lods(ctx);
        render_gbuffer_finish(ctx);
        render_ssfx_sss();
        render_sun_shadows();
        render_distort_no_bloom();
        render_lighting();
        render_ambient_occlusion(ctx);
        render_composite(ctx);
        render_forward_section(ctx);
        render_volumetrics_bloom();
        render_post_chain(ctx);
        render_combine_final();
    }

    render_frame_end(ctx);
    render_phase_census();
}

extern bool use_reshade;
extern void render_reshade_effects();

//	CMainMenu::OnRender is the only caller. It runs while the menu is up and no save screenshot is pending, where
//	CanSkipSceneRendering() holds, so no scene is ever drawn from here.
void CRender::RenderMenu()
{
    if (g_pGameLevel)
        Calculate();
    if (use_reshade)
        render_reshade_effects();

    const R5FrameSizeGuard frame_size_guard;
    render_frame_latch();
    if (r5_menu_only(m_svp_frame))
        render_menu_frame();
    else
        //	An SVP frame, or a menu without the post-processed background: CMainMenu::OnRender draws what there is of
        //	it. As at the gate, nothing is remembered.
        m_history_valid = false;
}
