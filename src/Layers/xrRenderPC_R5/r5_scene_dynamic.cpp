//	r5_scene_dynamic.cpp - CRender's dynamic objects and particles: the spatial walks, add_Dynamic's routing, the
//	per-object lighting state and the UI3D icon passes.

#include "stdafx.h"
#include "r5.h"
#include "r5_vk_demand.h"
#include "../xrRender/FBasicVisual.h"
#include "r5_rendertarget.h"
#include "r5_ui3d_atlas.h"
#include "r5_bus_mask.h" // r5_bus_mask_* - the shader bus object masks: tag stamp, draw capture and replay
#include "../xrRender/FHierrarhyVisual.h"
#include "../xrRender/SkeletonCustom.h"
#include "../xrRender/ParticleGroup.h"
#include "../xrRender/ParticleEffect.h"
#include "r5_custom_fov.h"
//	CParticlesAsync::Wait, the join for worker-built particle geometry (r4_R_render.cpp includes it for the
//	same reason).
#include "../../xrParticles/ParticlesAsyncManager.h"
// The spatial query for dynamic renderables needs both ISpatial.h (for the type bitmask and q_frustum) and
// IRenderable.h (for renderable_Render).
#include "../../xrCDB/ISpatial.h"
#include "../../xrEngine/IRenderable.h"
//	r5_report_once: the shared budget table the add_Dynamic diagnostic and the level-transition re-arm go
//	through.
#include "../xrRenderVK/vkDraw.h"
#include "../xrRenderVK/vkDrawTimer.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkLog.h"
//	CROS_impl, the per-object light tracer, shared with R1/R2/R4 (r4.cpp includes it for ros_create and
//	apply_object). xr_object.h for CObject, which render_scene_dynamic's view-entity pump dereferences.
#include "../xrRender/LightTrack.h"
#include "../../xrEngine/xr_object.h"
#include "r5_internal.h"

//	Dynamic objects. The spatial query finds every renderable in the view frustum and each one calls renderable_Render,
//	which calls back through add_Dynamic with the visual and its world-space transform. Drawing immediately is the same
//	spirit as render_scene_static: no dsgraph. Skinned visuals upload their bone matrices through the shared SkeletonX
//	constant-array path (set_ca into the vertex constant buffer), live under USE_VK.
//	rsDrawDynamic: R4 gates its whole dynamic capture on this flag (CDSGraphManager::r_dsgraph_capture_dynamic). R5's
//	sibling dynamic walks (render_scene_particles, render_scene_particles_gbuffer) carry the same test: disabling
//	dynamic drawing removes NPCs/props/viewmodel as well as dynamic shadows/particles.
//
//	hom_dynamic_visible: see m_hom_dyn_cache (r5.h). Always probes, as R4's per-spatial HOM test in its normal-phase
//	dynamic walk does; RFLAG_HOM_DYNAMIC gates only the separate world-box probe (r5_hom_box_hidden) of add_Dynamic
//	and the particle router.
//	Mirrors CHOM::visible(vis_data&): a never-seen key always tests, a hit that comes back visible schedules the next
//	test 10-25 frames out, and a hit that comes back hidden schedules the next test for next frame (an occluder
//	disappearing must be noticed promptly, as in the static path).
bool CRender::hom_dynamic_visible(ISpatial* key, Fsphere& sphere, u32& tests, u32& rasters)
{
    ++tests;
    const u32 now = Device.dwFrame;
    //	Probe window of m_hom_dyn_cache (see r5.h). A null key marks the end of a chain: slots only become
    //	non-null by insertion at the first free-or-expired slot of the window, so a key never sits past a
    //	null slot.
    const u32 home = u32((u64(uintptr_t(key) >> 4) * 0x9E3779B97F4A7C15ull) >> (64 - HOM_DYN_BITS));
    HomDynSlot* slot = nullptr;
    HomDynSlot* reuse = nullptr;
    HomDynSlot* soonest = &m_hom_dyn_cache[home];
    for (u32 i = 0; i < HOM_DYN_PROBES; ++i)
    {
        HomDynSlot& s = m_hom_dyn_cache[(home + i) & (HOM_DYN_SLOTS - 1)];
        if (s.key == key)
        {
            slot = &s;
            break;
        }
        if (!s.key)
        {
            if (!reuse)
                reuse = &s;
            break;
        }
        if (!reuse && now >= s.next_test)
            reuse = &s;
        if (s.next_test < soonest->next_test)
            soonest = &s;
    }
    if (!slot)
    {
        slot = reuse ? reuse : soonest;
        slot->key = key;
        slot->next_test = 0;
    }
    if (now < slot->next_test)
        return true;
    ++rasters;
    BOOL result = HOM.visible(sphere);
    u32 delay = result ? ::Random.randI(5 * 2, 5 * 5) : 1;
    slot->next_test = now + delay;
    return result != 0;
}

//	R4's per-item admission in r__dsgraph_render.cpp, after its broad-phase q_frustum. R4 runs HOM first; here the four
//	gates are ordered cheap-first (sector-null, the O(1) reached-sector hash lookup, the per-sector frustum loop) with the
//	HOM probe last, since it is the only one that is not a hash lookup or a few plane tests. On a fresh HOM probe the
//	admitted set is identical; hom_dynamic_visible() also reuses a visible verdict for 10 to 24 frames, so R5 can admit
//	a superset during that window.
CRender::SpatialAdmit CRender::spatial_admit(ISpatial* spatial, u32& hom_tests, u32& hom_rasters)
{
    CSector_R5* sector = static_cast<CSector_R5*>(spatial->spatial.sector);
    if (!sector)
        return SpatialAdmit::NoSector;
    const xr_vector<CFrustum>* reached = m_camera_sector_frustums.frustums_of(sector);
    if (!reached)
        return SpatialAdmit::Unreached;
    bool in_frustum = false;
    for (const CFrustum& fr : *reached)
    {
        if (fr.testSphere_dirty(spatial->spatial.sphere.P, spatial->spatial.sphere.R))
        {
            in_frustum = true;
            break;
        }
    }
    if (!in_frustum)
        return SpatialAdmit::Frustum;
    return hom_dynamic_visible(spatial, spatial->spatial.sphere, hom_tests, hom_rasters)
               ? SpatialAdmit::Admitted
               : SpatialAdmit::Occluded;
}

void CRender::render_scene_dynamic()
{
    if (!g_SpatialSpace || !psDeviceFlags.test(rsDrawDynamic))
        return;

    //	The view entity's light trace, forced once per frame as in R4's normal-phase dynamic collection. It is not
    //	redundant with apply_object's pump: in first person the actor is never drawn, so nothing would call update_smooth
    //	on its ROS, and two game-side readers depend on it (GamePersistent.cpp's indoor test, actor hemi < 0.05f, and the
    //	HUD lamp indicator in UIMainIngameWnd).
    if (g_pGameLevel)
        if (CObject* view = g_pGameLevel->CurrentViewEntity())
            if (!view->getDestroy())
                if (CROS_impl* R = (CROS_impl*)view->ROS())
                    R->update(view);

    //	Retained scratch (m_scene_dyn_renderables, r5.h) instead of a fresh local: this function has no
    //	early return once populated and always clears it below before returning, so only capacity, never a
    //	reference, survives across frames.
    g_SpatialSpace->q_frustum(m_scene_dyn_renderables, ISpatial_DB::O_ORDERED,
                              STYPE_RENDERABLE | STYPE_RENDERABLESHADOW,
                              ViewBase);

    //	R4's round-robin: one more visible object traced per frame, in turn. A resting object's own schedule is a trace
    //	every 1000 to 2000 frames, enough for its sky rays, but the share of each baked lamp grows only per trace and its
    //	sun ray waits for several. R4's list also holds the particles, whose turns trace nothing, so an object's turn comes
    //	up here at least as often.
    if (!m_scene_dyn_renderables.empty())
        if (IRenderable* next = m_scene_dyn_renderables[++m_light_track_turn % m_scene_dyn_renderables.size()]->dcast_Renderable())
            if (CROS_impl* R = (CROS_impl*)next->renderable_ROS())
                R->update(next);

    //	Sector-presence + camera-visible-sector + per-sector-frustum + HOM admission (spatial_admit).
    //	render_scene_dynamic only runs in the normal phase (shadow casters use render_smap_dynamic), so R4's
    //	`i_mask[fl_normal]` HOM gate is always true here.
    u32 dyn_no_sector = 0, dyn_unreached = 0, dyn_occluded = 0, dyn_frustum = 0, dyn_drawn = 0, dyn_far = 0;
    u32 dyn_hom_tests = 0, dyn_hom_rasters = 0;
    const R5FullDetail full_detail = r5_full_detail_latch();
    for (ISpatialShared& s : m_scene_dyn_renderables)
    {
        IRenderable* r = s->dcast_Renderable();
        if (!r)
            continue;

        //	R4 runs this first in its per-item loop, ahead of the sector lookup.
        if (!(r->renderable.visual && r->renderable.visual->flags.test(IRenderVisualFlags::eIgnoreOptimization)) &&
            r5_full_detail_reject_sphere(full_detail, s->spatial.sphere.P, s->spatial.sphere.R))
        {
            ++dyn_far;
            continue;
        }

        switch (spatial_admit(s.get(), dyn_hom_tests, dyn_hom_rasters))
        {
        case SpatialAdmit::NoSector:
            ++dyn_no_sector;
            continue;
        case SpatialAdmit::Unreached:
            ++dyn_unreached;
            continue;
        case SpatialAdmit::Frustum:
            ++dyn_frustum;
            continue;
        case SpatialAdmit::Occluded:
            //	An object on a mask layer draws into the layer target with no depth test, so occlusion culling
            //	must not drop it (R4's HOM exemption, r_dsgraph_insert_dynamic).
            if (r5_bus_mask_layer_bypass(r))
                break;
            ++dyn_occluded;
            continue;
        case SpatialAdmit::Admitted:
            break;
        }

        set_Object(r);
        //	Particle objects are not in this query's mask; render_scene_particles draws them in the forward
        //	section.
        r->renderable_Render_safed(this);
        set_Object();
        ++dyn_drawn;
    }
    //	Tagged objects the frame drew nowhere join the forward mask redraw (R4: the end of the dynamic
    //	capture).
    if (g_r5_bus_hidden)
        r5_bus_mask_gather_hidden();
    if (RenderDebug::Enabled())
    {
        static u32 s_dyn_sector_last = 0;
        if (RenderDebug::Throttled(s_dyn_sector_last, 10000))
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene dynamic: %u broad-phase, %u drawn, %u no-sector, %u "
                                                                                                        "sector-unreached, %u HOM-occluded, %u frustum-rejected, %u full-detail-rejected | %u hom-tests, "
                                                                                                        "%u hom-rasters",
                        u32(m_scene_dyn_renderables.size()), dyn_drawn, dyn_no_sector, dyn_unreached,
                        dyn_occluded, dyn_frustum, dyn_far, dyn_hom_tests, dyn_hom_rasters);
    }
    //	The spatial share-count is the only lock holding the renderable's reference alive across the query;
    //	clearing releases them, as the dsgraph's destructor does when its scope exits.
    m_scene_dyn_renderables.clear();
}

//	Particles, split between the scene phase and the forward section by r5_particle_in_scene_phase:
//	render_scene_particles_gbuffer hands the scene-phase items to add_Dynamic inside the G-buffer scope (the SET blend
//	mode's deffer_particle writes position and colour there) and collects the rest into m_particles_forward, which
//	render_scene_forward draws through render_scene_particles. The split is per item, mirroring add_Dynamic's
//	MT_PARTICLE_GROUP unwrap, because a group owns no shader of its own and can mix SET with forward blend modes;
//	routing it as a unit would put the minority in the wrong pass.

void CRender::render_scene_particles()
{
    if (!g_SpatialSpace || !psDeviceFlags.test(rsDrawDynamic))
        return;

    //	Particle geometry is built on a worker; this is the join. R4 waits at the same point, between its
    //	priority-1 static and dynamic queues (r4_R_render.cpp).
    CParticlesAsync::Wait();

    //	The drain runs AFTER render_scene_emissive (and, without the bloom set, render_scene_distort) has drained and
    //	cleared its list, so add_Dynamic's E[4] pushes here would be late or dead entries carrying raw visual pointers.
    //	Both E[4] elements were already collected at classification time by r5_route_particle_item, so nothing is lost by
    //	suppressing the re-push.
    m_particles_draining = TRUE;
    for (const ParticleForwardEntry& e : m_particles_forward)
    {

        IRenderable* r = e.ref->dcast_Renderable();
        if (!r)
            continue;

        set_Object(r);
        //	E.visual is the item add_Dynamic was given when it was classified; drawing it here lands in the
        //	forward scope, matching the class.
        add_Dynamic(e.visual, (Fmatrix*)&e.xform);
        set_Object();
    }
    m_particles_draining = FALSE;

    //	Shader bus object mask: the forward-class particles' tags into the particle target.
    r5_bus_mask_replay_particles();

    m_particles_forward.clear();
}

static bool r5_ssa_discard_dynamic(dxRender_Visual* V, float distSQ);

//	r__hom_dynamic: the probe of the visual's world box that R4's r_dsgraph_insert_dynamic adds to the spatial one in
//	the normal phase. Render thread; the frame's occluders are rasterized before the walks (CRender::Render).
static bool r5_hom_box_hidden(const dxRender_Visual* V, const Fmatrix& xform)
{
    if (!ps_r__common_flags.test(RFLAG_HOM_DYNAMIC))
        return false;
    Fbox world_bb;
    world_bb.xform(V->vis.box, xform);
    return !RImplementation.HOM.visible(world_bb);
}

//	The visual's drawable distortion element (E[4] with bDistort and a built first pass), or null. A shader
//	scripted with only an l_special function (particles\xdistort and every other heat-haze effect) has no
//	colour element at all: this is its entire draw, filed into the distort pass.
static ShaderElement* r5_drawable_distort_element(const dxRender_Visual* V)
{
    ShaderElement* Ed = V->shader->E[4]._get();
    return (Ed && Ed->flags.bDistort && !Ed->passes.empty() && Ed->passes[0]) ? Ed : nullptr;
}

//	Routes one particle visual (or one group item): add_Dynamic now, inside the open G-buffer scope, when
//	r5_particle_in_scene_phase takes its element, else stashed for render_scene_particles. Unwraps a group as
//	add_dynamic_particle_group does, so the per-item decision matches the per-item draw.
void CRender::r5_route_particle_item(dxRender_Visual* V, const Fmatrix& xform, const ISpatialShared& ref)
{
    if (!V)
        return;
    if (V->Type == MT_PARTICLE_GROUP)
    {
        PS::CParticleGroup* pG = (PS::CParticleGroup*)V->dcast_ParticleCustom();
        if (!pG)
            return;
        xrCriticalSectionGuard guard(&pG->onframe_lock);
        for (PS::CParticleGroup::SItem& I : pG->items)
        {
            r5_route_particle_item(I._effect, xform, ref);
            for (dxRender_Visual* c : I._children_related)
                r5_route_particle_item(c, xform, ref);
            for (dxRender_Visual* c : I._children_free)
                r5_route_particle_item(c, xform, ref);
        }
        return;
    }
    if (!V->shader)
    {
        m_particles_forward.push_back({ref, V, xform});
        return;
    }

    //	Select the element exactly as add_Dynamic does, so the class decision matches the element the draw
    //	would use.
    Fvector center;
    xform.transform_tiny(center, V->vis.sphere.P);
    const float distSQ = Device.vCameraPosition.distance_to_sqr(center) + EPS;
    ShaderElement* E = rimp_select_sh_dynamic(V, distSQ);
    IRenderable* r = ref->dcast_Renderable();
    if (E && r5_particle_in_scene_phase(*E, !!o.ssfx_core))
    {
        set_Object(r);
        add_Dynamic(V, (Fmatrix*)&xform);
        set_Object();
        return;
    }

    //	Forward section: the colour draw waits for render_scene_particles, which runs after the distortion and emissive
    //	lists have drained, so both E[4] draws are filed here, behind add_Dynamic's gates. The add_Dynamic arm above
    //	files its own.
    m_particles_forward.push_back({ref, V, xform});
    if (r5_ssa_discard_dynamic(V, distSQ) || r5_hom_box_hidden(V, xform))
        return;

    //	The distortion element, R4's contract: r_dsgraph_insert_dynamic files every visual whose E[4] carries bDistort into
    //	the Distort bucket in addition to its normal insert, independent of which colour element is selected. Campfire and
    //	anomaly heat shimmer are particles whose only visible product is that E[4] draw (the colour pass is a near-invisible
    //	sprite).
    if (o.distortion_enabled)
        if (ShaderElement* Ed = r5_drawable_distort_element(V))
            m_distort.push_back({V, Ed, xform, FALSE, r, TRUE, distSQ});

    //	Self-illumination. Strict sorting does not keep a world particle out of R4's emissive list; an afterupscaling
    //	element leaves R4's insert before it.
    if (E && (r5_element_route(*E, false, true, !!o.ssfx_core) & R5_ROUTE_EMISSIVE))
        if (ShaderElement* Ee = V->shader->E[4]._get())
            m_emissive.push_back({V, Ee, xform, FALSE, FALSE, r, V->vis.sphere.R * V->vis.sphere.R / distSQ});
}

//	The scene-phase half of the particle split, called right after the dynamic walk (see render_scene_particles
//	for why the split exists). r5_route_particle_item draws each effect item here or stashes it.
void CRender::render_scene_particles_gbuffer()
{
    if (!g_SpatialSpace || !psDeviceFlags.test(rsDrawDynamic))
        return;

    //	Same join as the forward walk: particle geometry is built on a worker and the scene-phase
    //	particles draw now.
    CParticlesAsync::Wait();

    m_particles_forward.clear();

    //	Retained scratch (m_scene_particles_scratch, r5.h) instead of a fresh local: this function has no
    //	early return once populated and always clears it below before returning, so only capacity, never a
    //	reference, survives across frames.
    g_SpatialSpace->q_frustum(m_scene_particles_scratch, ISpatial_DB::O_ORDERED, STYPE_PARTICLE, ViewBase);

    //	Same admission as render_scene_dynamic (spatial_admit), applied once here before routing (r5_route_particle_item) so
    //	both the immediate scene-phase draw and the forward stash only see admitted particles. R4 files STYPE_PARTICLE through
    //	the same r__dsgraph_render.cpp per-item loop as STYPE_RENDERABLE. One spatial entry per particle EFFECT object (this
    //	loop's `s`), never per individual particle. The cheap-first order pays here: a rain/water-splash burst can put
    //	thousands of STYPE_PARTICLE spatials through the query in one frame, so most of the HOM-probe saving lands here.
    u32 part_no_sector = 0, part_unreached = 0, part_occluded = 0, part_frustum = 0, part_routed = 0, part_far = 0;
    u32 part_hom_tests = 0, part_hom_rasters = 0;
    const R5FullDetail full_detail = r5_full_detail_latch();
    for (ISpatialShared& s : m_scene_particles_scratch)
    {
        IRenderable* r = s->dcast_Renderable();
        if (!r)
            continue;

        if (!(r->renderable.visual && r->renderable.visual->flags.test(IRenderVisualFlags::eIgnoreOptimization)) &&
            r5_full_detail_reject_sphere(full_detail, s->spatial.sphere.P, s->spatial.sphere.R))
        {
            ++part_far;
            continue;
        }

        dxRender_Visual* V = static_cast<dxRender_Visual*>(r->renderable.visual);
        if (!V)
            continue;

        switch (spatial_admit(s.get(), part_hom_tests, part_hom_rasters))
        {
        case SpatialAdmit::NoSector:
            ++part_no_sector;
            continue;
        case SpatialAdmit::Unreached:
            ++part_unreached;
            continue;
        case SpatialAdmit::Frustum:
            ++part_frustum;
            continue;
        case SpatialAdmit::Occluded:
            ++part_occluded;
            continue;
        case SpatialAdmit::Admitted:
            break;
        }

        ++part_routed;
        r5_route_particle_item(V, r->renderable.xform, s);
    }
    if (RenderDebug::Enabled())
    {
        static u32 s_part_sector_last = 0;
        if (RenderDebug::Throttled(s_part_sector_last, 10000))
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK scene particles: %u broad-phase, %u routed, %u no-sector, %u "
                                                                                                        "sector-unreached, %u HOM-occluded, %u frustum-rejected, %u full-detail-rejected | %u hom-tests, "
                                                                                                        "%u hom-rasters",
                        u32(m_scene_particles_scratch.size()), part_routed, part_no_sector, part_unreached,
                        part_occluded, part_frustum, part_far, part_hom_tests, part_hom_rasters);
    }

    m_scene_particles_scratch.clear();
}

//	R4's ros_create (r4.cpp). Every ROS in the process comes from here, which is what licenses
//	apply_object's unchecked downcast below, the same guarantee R1/R2/R4 rely on. Do not introduce a
//	second ROS class without also making that cast checked.
IRender_ObjectSpecific* CRender::ros_create(IRenderable*)
{
    return xr_new<CROS_impl>();
}

//	Arm for arm, CRender::apply_object of R4 (r4.h). Two of the three reads look like interface calls but
//	are not: get_hemi/get_sun are the SMOOTHED values, and update_smooth(O) is the pump that runs the
//	trace; the IRender_ObjectSpecific accessors reach get_hemi() too, but only ever with a null object
//	(LightTrack.h), so through them the rays never fire. get_sun() is the sun-occlusion term, and it is
//	NOT get_luminocity(): the latter is max(approximate) over ambient+hemi+sun colour, saturating in any
//	daylight, and is what the game reads for NPC vision (visual_memory_manager) and the HUD lamp. Feeding
//	it into o_sun would diverge from R4.
void CRender::apply_object(CBackend& cmd_list, IRenderable* O)
{
    //	Shader Bus obj_ lanes: first, before every early-out, as R4 does; a null or ROS-less object still
    //	has to restore the lanes' defaults.
    cmd_list.bus_object.apply(O);
    if (!O || !O->renderable_ROS())
    {
        cmd_list.o_hotness_own = false;
        //	Reset rather than early-return: o_hemi, o_sun and o_hemi_cube stay until the next apply_object or
        //	Invalidate, and every later material step writes them. An early return would light a draw without an object with the occlusion of
        //	whichever dynamic happened to be drawn last, which is spatial-query iteration order.
        cmd_list.reset_lmaterial();
        return;
    }

    CROS_impl& LT = *((CROS_impl*)O->renderable_ROS());
    LT.update_smooth(O);
    cmd_list.o_hemi = 0.75f * LT.get_hemi();
    cmd_list.o_sun = 0.75f * LT.get_sun();
    CopyMemory(cmd_list.o_hemi_cube, LT.get_hemi_cube(), sizeof(cmd_list.o_hemi_cube));
    //	R4's own two calls, same arm: per-object heat-vision/silencer-overheat terms. NOT sticky like
    //	o_hemi/o_sun/o_hemi_cube above: apply_lmaterial clears both on any material the object's own
    //	texture did not flag hot/glowing, so they need no restore-on-null-O branch. obj_hotness (Shader Bus)
    //	may replace the engine's value; `hotness` is in/out, and the return is true only for the object's
    //	own lane value.
    float hotness = O->GetHotness();
    cmd_list.o_hotness_own = ShaderBus::object_hotness(O->renderable.bus_values, hotness);
    cmd_list.hemi.set_hotness(hotness, O->GetTransparency(), 0.f, 0.f);
    cmd_list.hemi.set_glowing(sil_glow_color.x, sil_glow_color.y, sil_glow_color.z, O->GetGlowing());
}

//	The ROS half of apply_object for a shadow caster. Same guarantee as apply_object's downcast:
//	ros_create makes every ROS a CROS_impl.
static inline void r5_ros_pump(IRenderable* O)
{
    if (O)
        if (IRender_ObjectSpecific* r = O->renderable_ROS())
            static_cast<CROS_impl*>(r)->update_smooth(O);
}

//	Screen-area discard for dynamics, R4's gate verbatim (CDSGraphManager::r_dsgraph_insert_dynamic in
//	r__dsgraph_build.cpp: SSA = R*R / (dist_sq + EPS); exempt when eIgnoreOptimization or the dedicated E[4] element is
//	emissive). It applies in every phase (scene pass and sun shadow walk), or R5 would draw dynamics R4 discards as
//	sub-pixel. Hard cutoff, NOT the hash-weighted fade the static walk applies: R4 has the gradient only in
//	r_dsgraph_insert_STATIC, and a coin-flip fade on a moving object would pop it in and out as it travels.
static bool r5_ssa_discard_dynamic(dxRender_Visual* V, float distSQ)
{
    if (V->vis.sphere.R * V->vis.sphere.R / distSQ >= r_ssaDISCARD)
        return false;
    const ShaderElement* sh_d = V->shader ? V->shader->E[4]._get() : nullptr;
    return !(V->flags.test(IRenderVisualFlags::eIgnoreOptimization) ||
             (sh_d && sh_d->flags.bEmissive));
}

//	One leaf visual on its way through add_Dynamic's steps.
struct R5DynamicLeaf
{
    dxRender_Visual* v;
    const Fmatrix* xform;
    //	Camera distance to the transformed bounding sphere centre, squared (plus EPS).
    float distSQ;
    //	A shadow capture (PHASE_SMAP).
    bool smap;
    //	i_mask[fl_cam]
    BOOL cam;
    //	The selected element (may be null) and the screen-space area, set by gate_dynamic_leaf.
    ShaderElement* e = nullptr;
    float ssa = 0.f;
    //	Whether the visual is a particle, and the element's buckets (r5_element_route).
    bool particle = false;
    u32 route = 0;
};

//	A particle group owns no geometry and no shader of its own (the drawable effects hang off its item
//	list), so it has to be unwrapped before the shader test below or it returns having drawn nothing.
//	r__dsgraph_build.cpp walks it identically, under the same lock: the particle worker rebuilds items
//	while the frame reads them.
void CRender::add_dynamic_particle_group(dxRender_Visual* V, Fmatrix* xform)
{
    PS::CParticleGroup* pG = (PS::CParticleGroup*)V->dcast_ParticleCustom();
    if (!pG)
        return;

    xrCriticalSectionGuard guard(&pG->onframe_lock);
    for (PS::CParticleGroup::SItem& I : pG->items)
    {
        add_Dynamic(I._effect, xform);
        for (dxRender_Visual* c : I._children_related)
            add_Dynamic(c, xform);
        for (dxRender_Visual* c : I._children_free)
            add_Dynamic(c, xform);
    }
}

//	Skeleton root: same recursive contract as MT_HIERRARHY.
void CRender::add_dynamic_skeleton(CKinematics* pV, Fmatrix* xform, bool smap)
{
    //	m_lod proxy substitution, as R4: a distant skinned model swaps its full skeleton for a cheaper
    //	static proxy visual below r_ssaLOD_A, measured against HALF the root sphere radius (R4's own
    //	comment: "assume dynamics never consume full sphere"). Without it every skeleton would be drawn
    //	at full skeletal detail (and bone-matrix upload cost) at every distance.
    //	UI3D icons never substitute: R4 gates this on !get_UI3D() too.
    const bool ui3d = get_UI3D();
    BOOL use_lod = FALSE;
    if (pV->m_lod && !ui3d)
    {
        Fvector Tpos;
        xform->transform_tiny(Tpos, pV->vis.sphere.P);
        const float half_r = pV->vis.sphere.R * 0.5f;
        const float lod_ssa = half_r * half_r /
                              (Device.vCameraPosition.distance_to_sqr(Tpos) + EPS);
        if (lod_ssa < r_ssaLOD_A)
            use_lod = TRUE;
    }
    if (use_lod)
    {
        add_Dynamic(pV->m_lod, xform);
    }
    else
    {
        //	CalculateWallmarks mirrors R4's own gate: i_mask[fl_normal], i.e. NOT this shadow-capture
        //	phase; a UI3D icon is no world surface to mark. An icon's pose is computed here, exactly (R4's
        //	CalculateBones(TRUE)): nothing else ticks the skeleton of a CUI3dStatic model. A tagged
        //	object's pose is computed here too while the object mask runs (HUD-only tags excluded), and an
        //	object only the mask draws takes no wallmarks (R4's pair of gates, r__dsgraph_build.cpp).
        const bool bus_pose = !smap && (val_busTag & ~ShaderBus::hud_mask_bits) && r5_bus_mask_runs();
        if (ui3d || bus_pose)
            pV->CalculateBones(TRUE);
        if (!ui3d && !smap && !m_bus_mask_only)
            pV->CalculateWallmarks();
        for (IRenderVisual* rv : pV->children)
            add_Dynamic(rv, xform);
    }
}

bool CRender::gate_dynamic_leaf(R5DynamicLeaf& leaf)
{
    dxRender_Visual* V = leaf.v;
    const Fmatrix* xform = leaf.xform;
    const float distSQ = leaf.distSQ;
    const bool smap = leaf.smap;
    //	R4's second HOM probe, normal phase only, with its exemption for a mask-layer object's meshes.
    if (!smap && r5_hom_box_hidden(V, *xform) &&
        !(g_r5_bus_layer &&
          ((val_busTag & g_r5_bus_layer) || (val_pObject && r5_bus_mask_layer_bypass(val_pObject))) &&
          !V->dcast_ParticleCustom()))
        return false;
    ShaderElement* E = rimp_select_sh_dynamic(V, distSQ);
    const float ssa = V->vis.sphere.R * V->vis.sphere.R / distSQ;
    leaf.e = E;
    leaf.ssa = ssa;
    //	An object the game does not draw goes to the shader bus object mask alone (R4's bus_mask_only
    //	insert, after its SSA discard): listed for the coverage redraw, never drawn.
    if (m_bus_mask_only)
    {
        if (E)
            r5_bus_mask_hidden_add(V, E, *xform, val_pObject, calcLOD(ssa, V->vis.sphere.R), val_fCustomFOV,
                                   val_busTag);
        return false;
    }
    //	R4's shadow graphs admit priority 0 alone (i_mask in r_sun_cascades.h and light.h), and its insert rejects the
    //	rest ahead of any routing
    if (smap && E && !r5_deferred_priority(*E))
        return false;
    return true;
}

void CRender::file_dynamic_distort(const R5DynamicLeaf& leaf)
{
    dxRender_Visual* V = leaf.v;
    const Fmatrix* xform = leaf.xform;
    const float distSQ = leaf.distSQ;
    const bool smap = leaf.smap;
    //	E[4] is the dedicated distortion element (Shader.h), not the selected element, which writes
    //	colour: pushing the selected element would make a red-dot lens warp, since the combine reads its
    //	red channel as a horizontal offset instead of E[4]'s encoded depth. The guard matches the static
    //	walk. m_particles_draining: see render_scene_particles; r5_route_particle_item filed the entry.
    //	Filed ahead of the 3DSS lens switch, as R4 does, so a lens keeps its distortion draw: it runs before
    //	the reticle pass, and any depth it writes counts in the reticle's depth test where that uses the scene
    //	depth (phase_3DSSReticle; phase_3DSSReticle_sss tests the HUD pass's own).
    if (!smap && !m_particles_draining && o.distortion_enabled)
    {
        ShaderElement* Ed = V->shader->E[4]._get();
        if (Ed && Ed->flags.bDistort)
            m_distort.push_back({V, Ed, *xform, m_in_hud, val_pObject, TRUE, distSQ, val_fCustomFOV});
    }
}

bool CRender::route_dynamic_lens(const R5DynamicLeaf& leaf)
{
    dxRender_Visual* V = leaf.v;
    const Fmatrix* xform = leaf.xform;
    ShaderElement* E = leaf.e;
    const float distSQ = leaf.distSQ;
    const float ssa = leaf.ssa;
    //	3DSS (3D Shader Scopes) routing: R4's switch on SH->flags.iScopeLense, ahead of the emissive/wallmark/priority/
    //	strict-B2F routing; a nonzero case returns immediately in R4 and must never reach m_forward here.
    //	R5-local queues (ScopeLenseEntry in r5.h) stand in for R4's mapHUD/mapScopeHUD/
    //	mapScopeHUDSorted, drained by render_scope_hud() (types 1/2) and render_ScopeSorted() (type 3). Routed only while
    //	scope_3D_fake_enabled is on; with it OFF types 2 and 3 are swallowed (they must not surface as stray HUD geometry)
    //	and type 1 falls through to the ordinary HUD draw, as R4's mapHUD does. Restricted to `m_in_hud`: every deployed
    //	3DSS lens shader lives on a HUD weapon scope mesh, and the smap walk never sets m_in_hud.
    if (m_in_hud && E && E->flags.iScopeLense)
    {
        if (!scope_3D_fake_enabled)
        {
            if (E->flags.iScopeLense != 1)
                return true;
        }
        else
        {
            switch (E->flags.iScopeLense)
            {
            case 1: // back lens - R4's mapHUD.emplace_back(EPS, SSA, ...): front-pinned
                //	In the HUD mask with the lens bit, as R4 tags it. No tag while no shader declares the HUD lane: R4 draws no HUD
                //	entry into the mask then.
                m_scope_back.push_back({V, E, *xform, val_pObject, EPS, ssa, true, val_fCustomFOV,
                                        g_r5_bus_hud ? val_busTag | ShaderBus::hud_lens : 0});
                return true;
            case 2: // zwrite lens - R4's mapScopeHUD.emplace_back(distSQ, SSA, ...): ascending
                m_scope_zwrite.push_back({V, E, *xform, val_pObject, distSQ, ssa, false, val_fCustomFOV});
                return true;
            case 3: // reticle - R4's mapScopeHUDSorted.emplace_back(distSQ, SSA, ...): strict B2F
                m_scope_reticle.push_back({V, E, *xform, val_pObject, distSQ, ssa, false, val_fCustomFOV});
                return true;
            default:
                break;
            }
        }
    }
    return false;
}

bool CRender::defer_dynamic_leaf(const R5DynamicLeaf& leaf)
{
    dxRender_Visual* V = leaf.v;
    const Fmatrix* xform = leaf.xform;
    ShaderElement* E = leaf.e;
    const float distSQ = leaf.distSQ;
    const float ssa = leaf.ssa;
    const bool smap = leaf.smap;
    const BOOL is_cam = leaf.cam;
    const u32 route = leaf.route;
    //	Self-illumination, same contract as the static walk (selected element's flag selects, E[4] renders, the visual
    //	keeps drawing). The gate is R4's, arm for arm: on the HUD path both the strict-B2F and the plain branch file
    //	emissive into mapHUDSorted.Emissive; off the HUD the strict-B2F return fires first, which particles are exempt
    //	from. r5_element_route carries both exceptions.
    //	HUD emissive is not bloom-only on R4: r_dsgraph_render_emissive draws mapHUDSorted.Emissive
    //	unconditionally into the light accumulator, and the o.ssfx_bloom call into rt_ssfx_bloom_emissive is an extra
    //	pass. Dropping it would cost illuminated reticles and sight inserts their glow in first person.
    if (!smap && !m_particles_draining && (route & R5_ROUTE_EMISSIVE))
    {
        ShaderElement* Ee = V->shader->E[4]._get();
        if (Ee)
        {
            //	R4's cam-attached emissive bucket, mapCamAttachedSorted.Emissive, is filled
            //	(r__dsgraph_build.cpp) but never drawn: r_dsgraph_render_emissive drains only static,
            //	dynamic and mapHUDSorted.Emissive. Parity is "R5 also does not draw them": the entry still
            //	lands in the single m_emissive vector (no separate bucket) and counts toward
            //	m_emissive_collected, but render_scene_emissive excludes em.cam from both hud_pass draws
            //	(see the exclusion comment there).
            m_emissive.push_back({V, Ee, *xform, m_in_hud, is_cam, val_pObject, ssa, val_fCustomFOV});
        }
    }
    //	Blended geometry is held for the forward pass, which draws after the composite into the LDR image
    //	(phase_forward_begin), where slot 0 is the colour buffer rather than rt_Position. World particles are EXEMPT, as in
    //	R4 (its insert gate reads `bStrictB2F && !dcast_ParticleCustom()`; a HUD one is sorted like any HUD entry): a
    //	strict-sorted world particle falls through to the per-priority bucket render_forward draws. Without the exemption
    //	the draw is lost outright: a particle reaching here forward-class comes from render_scene_particles, which runs
    //	inside render_scene_forward while it walks m_forward, so the pushed entry would never be drawn and would
    //	invalidate that walk's iterators (shell casings use the
    //	`particles\blend` blender, one of two particle blenders with Strict sorting set; the other is `particles\xblend`).
    //	Under a shadow capture only a priority-0 strict element gets this far (a script's sorting(1, true)). It is R4's
    //	bForward_Shadows set, which every light class sends through a second translucent pass (sun:
    //	phase_smap_direct_tsh + r_dsgraph_render_sorted; local light: transluent=TRUE +
    //	phase_smap_spot_tsh + the same drain). m_smap_tsh is the counterpart: the sun drains it inline per cascade, spot
    //	and point through drain_smap_tsh. Never m_forward under smap: that list drains post-composite under the SCENE's
    //	matrices, so an entry parked there would draw in the wrong place or too late.
    if ((route & R5_ROUTE_FORWARD) && E->flags.bStrictB2F)
    {
        if (!smap)
        {
            //	R4 tests the custom field of view before HUD and cam-attached: such an entry joins
            //	mapCustomFOVSorted.Sorted, drawn with the world's sorted lists and their depth range.
            const bool custom_fov = val_fCustomFOV != 0.f;
            m_forward.push_back({V, E, *xform, custom_fov ? FALSE : m_in_hud, custom_fov ? FALSE : is_cam, val_pObject,
                                 ssa, val_busTag, val_fCustomFOV});
        }
        else
        {
            //	Two independent halves of R4's bForward_Shadows, both unconditional under a capture: the
            //	flag records that this walk SAW a translucent caster (render_spot_smap/render_point_smap
            //	read it for the accumulation-time SE_L_TRANSLUENT pick), and the collect arm is what gives
            //	the depth map the caster itself. Observation stays independent of arming so the element pick
            //	cannot change with it.
            m_smap_dyn_forward_seen = true;
            if (m_smap_tsh_collect)
                m_smap_tsh.push_back({V, E, *xform, distSQ, val_pObject});
        }
        return true;
    }
    if (route & R5_ROUTE_FORWARD)
    {
        //	Non-strict forward-priority element (e.g. water, compiled sorting(2, false)): for world geometry R4
        //	keys the deferred-vs-forward split on iPriority/2 before it looks at bStrictB2F, so this class
        //	defers to the post-composite forward pass like a strict one. Its HUD branch returns first, into
        //	mapHUD/mapCamAttached and HUDMask whatever the priority, so HUD entries are not filed here.
        m_forward.push_back({V, E, *xform, m_in_hud, is_cam, val_pObject, ssa, val_busTag, val_fCustomFOV});
        return true;
    }
    if (!E)
        return true;
    //	R4's wallmark gate, reached only past the strict-B2F return above (a shader with both goes to the forward list,
    //	never m_wmarks). Never under HUD: R4's HUD branch returns before this gate, so wallmark-flagged HUD geometry draws
    //	as ordinary HUD. `is_cam` implies `m_in_hud` (CActor::RenderCamAttached brackets it inside set_HUD(TRUE)), so
    //	the route's HUD test alone excludes both. A match files into m_wmarks and skips the ordinary draw, like the
    //	static walk's wmark arm.
    if (!smap && (route & R5_ROUTE_WMARK))
    {
        m_wmarks.push_back({V, E, *xform, TRUE, distSQ});
        return true;
    }
    //	A non-strict-B2F cam-attached visual, of either priority, is filed for r5_render_cam_deferred and drawn there,
    //	in the G-buffer HUD pass, not here: drawing it here would run under the HUD projection (inside
    //	g_hud->Render_Last's CHudInitializer(true) bracket) while R4 draws it from mapCamAttached under the CAM
    //	projection. One with its own field of view is in R4's mapCustomFOV, drawn inside the HUD bracket, so
    //	draw_dynamic_leaf draws it. `!smap`: cam-attached is a HUD-time-only draw.
    if (!smap && is_cam && val_fCustomFOV == 0.f)
    {
        //	A back lens reaches this point with the 3DSS cvar off, and keeps its lens bit, as in R4.
        const u32 bus_tag = E->flags.iScopeLense == 1 ? val_busTag | ShaderBus::hud_lens : val_busTag;
        g_r5_cam_deferred.push_back({V, E, *xform, m_in_hud, is_cam, val_pObject, ssa, bus_tag, val_fCustomFOV});
        return true;
    }
    return false;
}

void CRender::draw_dynamic_leaf(const R5DynamicLeaf& leaf)
{
    dxRender_Visual* V = leaf.v;
    const Fmatrix* xform = leaf.xform;
    ShaderElement* E = leaf.e;
    const float distSQ = leaf.distSQ;
    const float ssa = leaf.ssa;
    const bool smap = leaf.smap;
    const bool is_particle = leaf.particle;
    //	R4's HUDMask (r__dsgraph_build.cpp, `#if RENDER==R_R4`, filed with mapHUD for
    //	non-cam-attached HUD geometry; custom-FOV attachments leave through mapCustomFOV before this
    //	arm): the same entry is redrawn without jitter by the full-resolution HUD pass. R4 never
    //	files the back lens (iScopeLense 1) there: its switch returns first, and the drain skips it
    //	too. With the 3DSS cvar on route_dynamic_lens already took it, so this only matters with the
    //	cvar off.
    if (o.ssfx_core && m_in_hud && val_fCustomFOV == 0.f && E->flags.iScopeLense != 1)
        m_hud_mask.push_back({V, E, *xform, val_pObject, distSQ, ssa, false});
    //	R4's plain mapHUD.emplace_back(distSQ,...) arm: the SAME container the type-1 back-lens arm of
    //	route_dynamic_lens shares as mapHUD's EPS-keyed entry. Collected into m_scope_back instead of drawn immediately so
    //	this entry and any type-1 lens entry sort into ONE ascending sortKey order and drain together in render_scope_hud()
    //	(R4's single r_dsgraph_render_graph_sorted(mapHUD)). EPS is far below any real distSQ, so the lens back plate still
    //	sorts ahead of ordinary HUD geometry, as in R4 (models_scope_back.s's zero/one blend + unconditional stencil replace
    //	makes that order semantic). Only while m_in_hud AND armed: R4's mapHUD only holds HUD-flagged entries, and a type-1
    //	lens is only reached through route_dynamic_lens's m_in_hud-gated switch. Otherwise this arm is never taken.
    if (scope_3D_fake_enabled && m_in_hud)
    {
        //	render_scope_hud records the mask redraw, in the order it draws
        m_scope_back.push_back({V, E, *xform, val_pObject, distSQ, ssa, false, val_fCustomFOV, val_busTag});
    }
    else
    {
        //	World content here is priority 0 or a particle (exempt from the forward list): forward_class stays false
        //	under correct routing; it is a live regression check on the forward split, not an expected
        //	true outcome. HUD content draws here whatever its priority, as in R4. See
        //	r5_report_scope_mismatch.
        const bool forward_class = !is_particle && !m_in_hud && !r5_deferred_priority(*E);
        //	Shader bus object mask: a tagged opaque draw is recorded for the replay into the mask
        //	targets (r5_bus_mask.h); a HUD draw replays inside the HUD bracket. Not under a shadow
        //	capture; a forward-class particle drains after the replay site. A back lens drawn as ordinary
        //	HUD geometry (3DSS cvar off) keeps its lens bit, as in R4.
        const u32 bus_tag = m_in_hud && E->flags.iScopeLense == 1 ? val_busTag | ShaderBus::hud_lens : val_busTag;
        if (!smap && !m_particles_draining && r5_bus_mask_wants(m_in_hud, bus_tag))
            r5_bus_mask_capture(m_in_hud ? R5_BUSMASK_HUD : R5_BUSMASK_WORLD, V, E, *xform, val_pObject,
                                calcLOD(ssa, V->vis.sphere.R), val_fCustomFOV, bus_tag);
        //	A forward-class particle (drained by render_scene_particles) redraws into the particle
        //	target; a HUD particle takes no tag.
        if (m_particles_draining && is_particle && r5_bus_mask_wants_particle(val_busTag) &&
            !V->dcast_ParticleCustom()->GetHudMode())
            r5_bus_mask_capture(R5_BUSMASK_PARTICLE, V, E, *xform, val_pObject,
                                calcLOD(ssa, V->vis.sphere.R), val_fCustomFOV, val_busTag);
        //	R4 files dynamic visuals into mapDynamicPasses per pass and renders every pass bucket
        //	(r__dsgraph_build.cpp, r__dsgraph_render.cpp); drawing all passes here is the
        //	immediate-mode equivalent. Null passes are skipped the same way, so a draw cannot go out
        //	with stale state.
        for (u32 iPass = 0; iPass < E->passes.size(); ++iPass)
        {
            if (E->passes[iPass] == nullptr)
                continue;
            //	Particles build geometry of their own kind, and HUD draws come here only with 3D scopes off: both would blur
            //	the figures of the world's objects
            R5_DRAW_SAMPLE(smap || is_particle || m_in_hud ? R5DrawKind::None : R5DrawKind::Dynamic);
            if (!smap && RenderDebug::Enabled())
                r5_report_scope_mismatch(E->passes[iPass]->ps._get(), r5_staged_color_count(), forward_class);
            //	World before element (see r5_draw_stashed). Do not re-swap these two lines.
            //	The object's own field of view (val_fCustomFOV, set by a script attachment), set
            //	before the element so its table captures the custom projection. R4 draws a HUD entry
            //	from mapCustomFOV inside the HUD bracket (near range already held) and a world entry
            //	through the queue-0 packet draw, which takes the near range itself. Never under a
            //	shadow capture, whose projection is the light's.
            CCustomFOVInitializer fov_projection(smap ? 0.f : val_fCustomFOV, !m_in_hud);
            RCache.set_xform_world(*xform);
            RCache.set_Element(E, iPass);
            //	A shadow caster skips apply_lmaterial (its outputs are dead for shadow element
            //	shaders) but keeps the ROS pump: update_smooth feeds get_luminocity() and rain for
            //	casters outside the camera frustum.
            const bool smap_full = !smap;
            if (smap_full)
            {
                apply_object(RCache, val_pObject);
            }
            else
            {
                //	apply_object's first act, kept: the obj_ lanes of this element's table and the
                //	drawn-object pointer (particle tint) must follow the caster, or they carry the
                //	previous draw's values.
                RCache.bus_object.apply(val_pObject);
                r5_ros_pump(val_pObject);
            }
            if (smap_full)
                RCache.apply_lmaterial();
            {
                const float LOD = calcLOD(ssa, V->vis.sphere.R);
                set_LOD(LOD);
                //	Dynamic immediate admitted draw, stamped right before Render() below. This loop is
                //	shared with render_smap_dynamic's caster capture (smap==true): a shadow caster is
                //	still admitted work sampling E->passes[iPass]->T (e.g. an alpha-test shadow shader's
                //	diffuse texture), so it is touched like the normal scene draw; no HUD projection is
                //	active during a shadow capture, so the HUD flag stays off there. `ssa` is the value
                //	that just fed calcLOD above.
                r5_vk_demand_touch_pass(E->passes[iPass]._get(), ssa,
                                        r5_vk_demand_flags_for(V, E) | (m_in_hud ? vkDemandHUD : 0),
                                        V->Type == MT_PARTICLE_EFFECT ? EVkDemandPath::Particles : EVkDemandPath::Dynamic);
                V->Render(RCache, LOD, RImplementation.phase);
            }
            if (smap)
                ++m_smap_dyn_draws;
        }
    }
}

//	A leaf that reached add_Dynamic and drew nothing: no shader at all, or the selected element came back null. An
//	SSA-discarded leaf is not part of this population (the discard returns before the draw block but still selects an
//	element here). Containers never reach this point. Particle emitters (MT_PARTICLE_EFFECT) are not gated out: a
//	one-shot effect is legitimately empty at collect time, while one that never draws is invisible content, and only
//	the type histogram below separates those populations.
//
//	Two bounded lines, one sink: the per-leaf warning is budgeted at 8 through the shared report table (r5_report_once,
//	keyed by the message), so a level transition re-arms it rather than a private static that fills during the loading
//	screen and goes silent; the census line carries the whole population (both reasons plus the type histogram,
//	cumulative since level load), one line per 10 s window and only while the population is still growing. The shared
//	table never prints the count past its 8-line budget, so these counters keep every occurrence attributable.
//
//	A leaf whose only element is a drawable distortion one (E[4], see r5_drawable_distort_element) is not part of this
//	population: it has no colour element by design and is filed into the distort pass at classification, and R4's insert
//	drops its null colour element silently too.
//
//	add_Dynamic deliberately does not call this for a shadow capture. Under one, rimp_select_sh_dynamic selects
//	E[SE_R2_SHADOW], which a forward-rendered material does not have (blender_deffer_model.cpp and
//	Blender_Model_EbB.cpp skip it for any oBlend/oStrictSorting material; CResourceManager::_CreateElement returns 0
//	for an empty pass list), and R4's leaf insert drops that null silently in every phase. A leaf with no element in
//	the SCENE pass is invisible content, which is what this report exists to catch.
void CRender::report_dynamic_nothing_drawn(dxRender_Visual* V, float distSQ)
{
    const bool no_shader = V->shader == nullptr;
    const bool no_element = !no_shader && rimp_select_sh_dynamic(V, distSQ) == nullptr &&
                            r5_drawable_distort_element(V) == nullptr;
    if (no_shader || no_element)
    {
        if (no_shader)
            ++m_dyn_gap_no_shader;
        else
            ++m_dyn_gap_no_element;
        //	Bounds-checked rather than assumed: the histogram is sized like m_prof_type, and a visual
        //	type past the enum would otherwise write past it. Such a leaf still counts in the reason
        //	totals and lands in the line's `other` column.
        if (u32(V->Type) < 16)
            ++m_dyn_gap_type[V->Type];
        if (r5_report_once("VK add_Dynamic: nothing drawn", 8))
        {
            RendererLog(ELogCategory::Gap, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly, "VK add_Dynamic: visual type %u, shader %s - nothing drawn",
                        u32(V->Type), V->shader ? "present" : "null");
        }
        if (RenderDebug::Throttled(m_dyn_gap_last, 10000))
        {
            const u32 total = m_dyn_gap_no_shader + m_dyn_gap_no_element;
            //	`other` closes the histogram against the reason totals: the two must agree, so a type
            //	this line does not name (or one past the histogram) is still counted rather than silently
            //	dropped.
            const u32 listed = m_dyn_gap_type[MT_NORMAL] + m_dyn_gap_type[MT_PROGRESSIVE] +
                               m_dyn_gap_type[MT_SKELETON_GEOMDEF_ST] + m_dyn_gap_type[MT_SKELETON_GEOMDEF_PM] +
                               m_dyn_gap_type[MT_LOD] + m_dyn_gap_type[MT_TREE_ST] + m_dyn_gap_type[MT_TREE_PM] +
                               m_dyn_gap_type[MT_PARTICLE_EFFECT] + m_dyn_gap_type[MT_3DFLUIDVOLUME];
            RendererLog(ELogCategory::Gap, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly, "VK add_Dynamic gap: %u nothing-drawn since level load (no shader %u, "
                                                                                                         "element null %u) | by type - normal %u, progressive %u, skeleton_st %u, "
                                                                                                         "skeleton_pm %u, lod %u, tree_st %u, tree_pm %u, particle %u, fluid %u, other %u",
                        total, m_dyn_gap_no_shader, m_dyn_gap_no_element,
                        m_dyn_gap_type[MT_NORMAL], m_dyn_gap_type[MT_PROGRESSIVE],
                        m_dyn_gap_type[MT_SKELETON_GEOMDEF_ST], m_dyn_gap_type[MT_SKELETON_GEOMDEF_PM],
                        m_dyn_gap_type[MT_LOD], m_dyn_gap_type[MT_TREE_ST], m_dyn_gap_type[MT_TREE_PM],
                        m_dyn_gap_type[MT_PARTICLE_EFFECT], m_dyn_gap_type[MT_3DFLUIDVOLUME],
                        total - listed);
        }
    }
}

void CRender::add_Dynamic(IRenderVisual* piVisual, Fmatrix* xform)
{
    if (!piVisual || !xform)
        return;

    dxRender_Visual* V = static_cast<dxRender_Visual*>(piVisual);
    if (!V)
        return;

    //	Sun-shadow walk. R4 gives each cascade its own dsgraph (ContextSunCascade0..2 in CDSGraphManagerPool), so a shadow capture can
    //	never file into the scene's lists; R5 draws immediately into one shared set of side lists, and the phase separates
    //	them. Everything the scene pass defers (distortion, self-illumination, the blended forward bucket) is scene-only:
    //	those lists drain in passes that run long after this scope closes, so an entry filed now would draw a second time
    //	with the wrong matrices, or be dropped and leaked. The scope-mismatch instrument is muted for the same reason: the
    //	smap scope has ZERO colour attachments (phase_smap_begin), so every shadow element with a pixel shader would trip
    //	it every window.
    const bool smap = (PHASE_SMAP == phase);

    //	$no_shadows content: R4 rejects it at every non-normal insertion path (r__dsgraph_build.cpp):
    //	`!i_mask[fl_normal] && eNoShadow`, i.e. any capture that is not the main scene pass. `smap` is that
    //	same condition for this walk: add_Dynamic only runs in PHASE_NORMAL (the scene) or PHASE_SMAP (a
    //	shadow cascade/spot/point capture), so `smap` alone reproduces R4's test. FBasicVisual.cpp sets the
    //	flag for $no_shadows materials. Applies to every type this dispatch reaches (container or leaf),
    //	like R4's single check ahead of its switch.
    if (smap && V->flags.test(IRenderVisualFlags::eNoShadow))
        return;

    //	ESA_CamAttached script attachments push TRUE here while CActor::RenderCamAttached (Actor.cpp) walks
    //	them: set_CamAttached brackets exactly that loop, nested inside its own set_HUD(TRUE)/(FALSE) pair,
    //	so fl_cam reads TRUE for the whole subtree this call and its MT_HIERRARHY children draw. R4 stashes
    //	the same bit on the dsgraph item itself (i_mask[fl_cam], r__dsgraph_build.cpp) for the same reason:
    //	cam-attached is a THIRD projection, not a flavour of HUD.
    const BOOL is_cam = i_mask[fl_cam];

    if (V->Type == MT_PARTICLE_GROUP)
    {
        add_dynamic_particle_group(V, xform);
        return;
    }

    //	Recurse into every child through add_Dynamic itself, as R4's CDSGraphManager::add_Dynamic does for MT_HIERRARHY,
    //	never a flattened loop that reimplements the leaf draw inline. Re-entering add_Dynamic per child reaches every depth
    //	(a nested hierarchy/skeleton gets the same dispatch its parent got) and preserves R4's leaf-only shader invariant:
    //	a container visual never reaches rimp_select_sh_dynamic, which dereferences pVisual->shader unconditionally. A
    //	single-level loop would crash on a shaderless nested hierarchy/skeleton/LOD child.
    if (V->Type == MT_HIERRARHY)
    {
        FHierrarhyVisual* H = static_cast<FHierrarhyVisual*>(V);
        for (IRenderVisual* rv : H->children)
            add_Dynamic(rv, xform);
        return;
    }

    if (V->Type == MT_SKELETON_ANIM || V->Type == MT_SKELETON_RIGID)
    {
        add_dynamic_skeleton(static_cast<CKinematics*>(V), xform, smap);
        return;
    }

    //	Leaf. Everything that is not a particle group, a hierarchy or a skeleton root falls through to here, MT_LOD
    //	included (R4's switch has no MT_LOD case in add_Dynamic either). SSA-gated here, not at the top, because this is
    //	where R4 reaches its gate (r_dsgraph_insert_dynamic, a leaf visual that owns geometry): R4 never tests a group,
    //	hierarchy or skeleton ROOT against SSA, and testing a root here would make a model whose root sphere is stale or
    //	empty vanish whole.
    //	R4's CalcSSA: ONE transformed sphere centre (xform->transform_tiny of vis.sphere.P) feeds both the selector and the
    //	ssa/LOD term, with the same distSQ threaded through rimp_select_sh_dynamic and the queue record. Using the raw
    //	translation column `xform->c` (and no `+ EPS`) for the selector would pick an off-centre or rotated mesh's detail
    //	element off the wrong distance while its LOD curve read the right one. r5_ssa_discard_dynamic takes this distSQ as
    //	a parameter, so this stays the only transform in the leaf.
    Fvector center;
    xform->transform_tiny(center, V->vis.sphere.P);
    const float distSQ = Device.vCameraPosition.distance_to_sqr(center) + EPS;
    //	First: an icon must never fall through to the immediate draw below, which would put it into the
    //	bound target under the world camera.
    if (get_UI3D())
    {
        queue_ui3d_icon(V, *xform, distSQ);
        return;
    }
    if (V->shader && !r5_ssa_discard_dynamic(V, distSQ))
    {
        R5DynamicLeaf leaf{V, xform, distSQ, smap, is_cam};
        if (!gate_dynamic_leaf(leaf))
            return;
        file_dynamic_distort(leaf);
        if (route_dynamic_lens(leaf))
            return;
        leaf.particle = (V->dcast_ParticleCustom() != nullptr);
        //	The buckets of the selected element. A shadow capture and a particle draining into the forward pass have no
        //	afterupscaling queue.
        leaf.route = leaf.e ? r5_element_route(*leaf.e, !!m_in_hud, leaf.particle,
                                               !smap && !m_particles_draining && o.ssfx_core)
                            : 0u;
        //	afterupscaling(true) shaders (SSS24 reflex reticles, PDA overlay), R4's r__dsgraph_build.cpp arm:
        //	past the lens switch and the distortion push, before the emissive/HUD/priority routing, and it
        //	returns. Under o.ssfx_core the entry is drawn once, after TAA, by
        //	CRenderTarget::phase_ssfx_afterupscaling; without it R4 never drains the queue, so the ordinary
        //	routing below keeps drawing the element.
        if (leaf.route & R5_ROUTE_AFTER_UPSCALING)
        {
            m_after_upscaling.push_back({V, leaf.e, *xform, val_pObject, EPS, leaf.ssa, false});
            return;
        }
        if (!defer_dynamic_leaf(leaf))
            draw_dynamic_leaf(leaf);
    }

    if (!smap && RenderDebug::Enabled())
        report_dynamic_nothing_drawn(V, distSQ);
}

//	R4's icon classification and SSA test (r_dsgraph_insert_dynamic), which sit outside the world's HOM
//	culling.
void CRender::queue_ui3d_icon(dxRender_Visual* visual, const Fmatrix& xform, float distSQ)
{
    if (!visual->shader)
        return;
    if (visual->vis.sphere.R / distSQ <= r_ssaDISCARD)
        return;
    ShaderElement* element = rimp_select_sh_dynamic(visual, distSQ);
    if (!element)
        return;
    //	A strict back-to-front icon draws with this element itself, so it must own a first pass for
    //	set_Element to bind.
    ShaderElement* material = element->flags.bStrictB2F ? element : nullptr;
    if (material && (material->passes.empty() || !material->passes[0]))
        return;
    m_ui3d_queue.push_back({visual, xform, distSQ, material});
}

//	Per-pass state that RenderUI3DDirect borrows from the scene and gives back: the icon camera, and the
//	colour/depth set the icons draw into.
class R5Ui3dPass
{
public:
    //	bind_target false: the caller has already bound the colour/depth set (the icon atlas); only the icon
    //	camera is borrowed.
    explicit R5Ui3dPass(CRenderTarget& target, bool bind_target = true)
        : m_target(target),
          m_world(RCache.get_xform_world()),
          m_view(RCache.get_xform_view()),
          m_project(RCache.get_xform_project()),
          m_full(Device.mFullTransform),
          m_bind_target(bind_target)
    {
        Device.mFullTransform = Device.mFullTransform3DIcons;
        RCache.set_xform_view(Device.mView);
        RCache.set_xform_project(Device.mProject3DIcons);
        if (m_bind_target)
            m_previous_target = m_target.ui3d_begin();
    }
    ~R5Ui3dPass()
    {
        if (m_bind_target)
            m_target.ui3d_end(m_previous_target);
        Device.mFullTransform = m_full;
        RCache.set_xform_world(m_world);
        RCache.set_xform_view(m_view);
        RCache.set_xform_project(m_project);
    }
    R5Ui3dPass(const R5Ui3dPass&) = delete;
    R5Ui3dPass& operator=(const R5Ui3dPass&) = delete;

private:
    CRenderTarget& m_target;
    const Fmatrix m_world, m_view, m_project, m_full;
    const bool m_bind_target;
    CRenderTarget::Ui3dBindings m_previous_target;
};

//	Plain icons first, strict back-to-front materials last (R4 draws mapUI3DSorted after mapUI3D); each
//	group far to near.
template <class IconQueue>
static void r5_sort_ui3d_queue(IconQueue& queue)
{
    const auto far_first = [](const auto& a, const auto& b)
    {
        return a.distSQ > b.distSQ;
    };
    const auto materials_begin =
        std::stable_partition(queue.begin(), queue.end(), [](const auto& icon)
                              {
                                  return !icon.material;
                              });
    std::sort(queue.begin(), materials_begin, far_first);
    std::sort(materials_begin, queue.end(), far_first);
}

//	Binds the visual's own textures under the "ui_icons" element of its skinning mode. False when this
//	visual cannot be drawn as an icon.
static bool r5_bind_ui_icons_shader(CRenderTarget& target, dxRender_Visual* visual)
{
    if (visual->skinning < -1 || visual->skinning > 4)
        return false;
    Shader* icons = target.ui_icons_shader(visual->skinning);
    ShaderElement* own = visual->shader->E[0]._get();
    if (!icons || !own || own->passes.empty() || !own->passes[0])
        return false;
    RCache.set_Shader(icons);
    RCache.set_Textures(own->passes[0]->T);
    return true;
}

void CRender::draw_ui3d_icon(const Ui3dIcon& icon)
{
    dxRender_Visual* visual = icon.visual;
    const float ssa = visual->vis.sphere.R * visual->vis.sphere.R / icon.distSQ;
    //	World before element, see r5_draw_stashed.
    RCache.set_xform_world(icon.xform);
    if (icon.material)
        RCache.set_Element(icon.material);
    else if (!r5_bind_ui_icons_shader(*Target, visual))
        return;
    apply_object(RCache, nullptr);
    RCache.apply_lmaterial();
    ShaderElement* drawn = icon.material ? icon.material : visual->shader->E[0]._get();
    r5_vk_demand_touch_element0(drawn, ssa, r5_vk_demand_flags_for(visual, drawn), EVkDemandPath::Dynamic);
    visual->Render(RCache, icon.material ? calcLOD(ssa, visual->vis.sphere.R) : 0.f, RImplementation.phase);
}

void CRender::RenderUI3DDirect()
{
    if (m_ui3d_queue.empty())
        return;
    //	Without a recording frame (minimized/skipped) the scope switch is a no-op, and ui3d_begin's
    //	depth-clear latch would leak into the next unrelated pass.
    if (Target && Target->Valid() && FrameLoopVK.m_frame_valid)
    {
        r5_sort_ui3d_queue(m_ui3d_queue);
        R5Ui3dPass pass(*Target);
        for (const Ui3dIcon& icon : m_ui3d_queue)
            draw_ui3d_icon(icon);
    }
    m_ui3d_queue.clear();
}

bool CRender::GetUI3DIconAtlasInfo(u32& width, u32& height, float& resolution)
{
    return r5_ui3d_atlas_info(width, height, resolution);
}

bool CRender::BeginUI3DIconAtlas()
{
    return Target && r5_ui3d_atlas_begin(*Target);
}

//	The atlas is one pass over every cell's queued icons (far to near, strict back-to-front materials
//	last), like R4's single r_dsgraph_render_ui_3d.
void CRender::EndUI3DIconAtlas()
{
    if (!r5_ui3d_atlas_active())
        return;
    if (r5_ui3d_atlas_bind())
    {
        r5_sort_ui3d_queue(m_ui3d_queue);
        R5Ui3dPass pass(*Target, false);
        for (const Ui3dIcon& icon : m_ui3d_queue)
            draw_ui3d_icon(icon);
    }
    m_ui3d_queue.clear();
    r5_ui3d_atlas_finish();
}

//	Only the main scene pass queues: R4's graphs for shadow captures leave the normal mask off.
void CRender::add_RenderableUI(IRenderable* object)
{
    if (PHASE_NORMAL == phase)
        m_renderable_ui.push_back(object);
}

void CRender::render_renderable_ui()
{
    for (IRenderable* object : m_renderable_ui)
        object->renderable_RenderUI();
    m_renderable_ui.clear();
}

void CRender::drop_ui_queues()
{
    m_ui3d_queue.clear();
    m_renderable_ui.clear();
}

void CRender::set_Object(IRenderable* O)
{
    val_pObject = O;
    //	The object's live shader bus mask bits (R4's set_Object); one load while none is live.
    val_busTag = (O && g_r5_bus_live) ? r5_bus_mask_tag(O) : 0;
}
