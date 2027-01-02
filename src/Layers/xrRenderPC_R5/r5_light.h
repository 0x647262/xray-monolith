// r5_light.h : CLight_R5, its occlusion-query constants and the light basis helper.
// Part of r5.h, which includes it after what it needs: include r5.h, not this file.

#pragma once

//	-noshadows / -r4_dev suppression of local and static shadows. R4 derives
//	`o.noshadows = -noshadows || -r4_dev` at boot and re-applies it to every
//	light's flags.bShadow each frame in add_light. R5 has no per-frame per-light
//	traversal for that, so it is computed at option setup and read by
//	CLight_R5::is_shadowing(), which every shadow-facing consumer calls first.
extern bool g_r5_noshadows;

//	R4's progressive-LOD band, computed once per frame in CRender::Calculate(), alongside r_ssaLOD_A/B.
extern float r_ssaGLOD_start, r_ssaGLOD_end;

//	R4's screen-area-to-progressive-LOD curve over that band, shared by geometry and CLight_R5::get_LOD(). `R` is unused
//	in R4's body too; the signature keeps it for call-site parity (`calcLOD(item.ssa, V->vis.sphere.R)`).
static inline float calcLOD(float ssa, float R)
{
    return _sqrt(clampr((ssa - r_ssaGLOD_end) / (r_ssaGLOD_start - r_ssaGLOD_end), 0.f, 1.f));
}

//	Async per-light occlusion queries (r5_o.light_occq, cleared by -no_occq): a shadowed spot / point face whose stored
//	verdict is not visible is skipped (shadow render and accumulation); see CRender::light_occq_visible.
//	R5_OCCQ_HYSTERESIS: consecutive hidden results before a face is marked not visible.
constexpr u32 R5_OCCQ_HYSTERESIS = 4;
//	A face that is not visible and has had no result for MORE than this many frames is treated as visible again: its hull
//	was off-screen or culled and never re-queried, so its old `false` is stale. Read by CRender::light_occq_state_visible
//	and reset by CRenderTarget::phase_occq.
constexpr u32 R5_OCCQ_STALE_FRAMES = 4;
//	Per-light occlusion state slots: 6 point faces (R4's cmDir order), or slot 0
//	for a spot.
constexpr u32 R5_OCCQ_FACE_SLOTS = 7;

//	CTorch dereferences light_create()'s result on the next line, so a light must be an object, not a null. R4's
//	shadow-map slot and dsgraph package do not exist on R5. The constructor creates a spatial component (the light is
//	never registered in the spatial database) because ~ISpatialOwner dereferences SpatialComponent unconditionally.
class CLight_R5 : public IRender_Light
{
    //	render_smap_static_cached reads and writes m_static_caster_frames/_gen/_cache
    //	directly. These three fields skip a public accessor pair because CRender is
    //	both their sole reader and sole writer; the sector seed has a wrapper
    //	(resolve_smap_sector) because set_position/set_rotation also write it.
    friend class CRender;
    //	r5_compute_smap_size is a free function in r5_smap_light.cpp, like the smap walk
    //	helpers, but it owns m_smap_size's read/write hysteresis, so it gets friend
    //	access instead of a single-caller accessor pair.
    friend u32 r5_compute_smap_size(CLight_R5* L, const Fvector& sphere_P, float sphere_R,
                                    const Fvector& direction, float cone, u32 slot);
    LT m_type = POINT;
    std::atomic<bool> m_active{false};
    bool m_hud = false, m_occq = true;
    bool m_shadow = false;
    CObject* m_ignore = nullptr;
    CObject* m_decor[6] = {};
    vis_data m_hom{};

    //	m_occq is READ by CRenderTarget::phase_occq as R4's flags.bOccq (light::vis_prepare skips the test and keeps the
    //	light visible when it is clear). m_hom/get_homdata() stay unused: they exist because IRender_Light declares the
    //	virtuals (R4's get_homdata() is equally dead).
    //	The occlusion gate skips the shadow-map caster walk of a face whose hull the query found hidden: every pixel that
    //	face's wedge could light is behind scene depth, bar the four samples R4 also ignores. The accumulate draw needs no
    //	gate for correctness: Ldynamic_pos.w = 1/range^2 feeds att = saturate(1 - distSq*invRangeSq) and att<=0 discards the pixel.
    //	Light bleed through structures is not the query's job: R4's shadow-map gather traverses the light's own sector, so a
    //	shadowed light's map only contains geometry its sector graph reaches through portals. phase_accumulate draws every
    //	light R4 would draw.

    //	Stored light state for the accumulation phase: the game sets it through the IRender_Light virtuals and the accumulator
    //	reads it back, so every field MUST be kept. Defaults are R4's unset-light defaults (light::light in xrRender/light.cpp):
    //	an unpositioned light is parked 1000 m BELOW the origin pointing straight down, so a light activated before its
    //	owner's first Update (the player torch) contributes nothing instead of casting a static shadow walk from the origin.
    Fvector stored_position = {0, -1000, 0};
    Fvector stored_direction = {0, -1, 0};
    //	The light's own ROLL reference, supplied by the owner alongside the direction (a torch hands its camera's right
    //	vector). Either unit or exactly zero; zero means "none supplied" and the basis builders use the world-up fallback.
    //	It must be kept: without it every cookie and shadow frustum is framed on the fallback basis, so a rolled light would
    //	not roll.
    Fvector stored_right = {0, 0, 0};
    float stored_range = 8.f;
    float stored_cone = deg2rad(60.f);
    Fcolor stored_color = {1.f, 1.f, 1.f, 1.f};

    //	Per-face occlusion state: R4's light::vis (light.h) with the pending bookkeeping moved out of the light; pending
    //	queries live in CRender::m_occq_pending keyed by (light, face, generation). Defaults are fail-open: visible, test due
    //	immediately.
    //	  visible            the stored verdict; true until R5_OCCQ_HYSTERESIS consecutive hidden results arrive.
    //	  inv_streak         consecutive Hidden results, saturating at 255.
    //	  frame2test         Device.dwFrame at/after which the face may be queried again (R4's vis.frame2test).
    //	  last_result_frame  Device.dwFrame a result for this face last landed (harvest or inside-volume rule); drives the
    //	                     R5_OCCQ_STALE_FRAMES staleness reset.
    //	The struct is public (callers name it); the array stays private.
public:
    struct OccqFace
    {
        u32 frame2test = 0;
        u32 last_result_frame = 0;
        u8 inv_streak = 0;
        bool visible = true;
    };

private:
    OccqFace m_occq_face[R5_OCCQ_FACE_SLOTS];
    //	Bumped by every event that makes older pending queries meaningless (set_active edge, set_shadow/set_type change).
    //	A pending entry whose recorded generation differs is dropped at harvest instead of applied. A deleted light's entries
    //	are taken out by occq_forget_light.
    u32 m_occq_gen = 1;

    //	A HUD-mode light's owner authors position/direction/right in the HUD projection, while everything downstream reads
    //	world space. R4 converts in the setters and keeps the owner's value beside the converted one (light.cpp,
    //	position_internal). R5 stores the owner's value alone and converts it around the light walk: hud_to_world_apply at its
    //	top, hud_to_world_restore at its bottom (CRender::render_lighting), with the owner's value saved here meanwhile. The
    //	setters compare against that value next tick. A reader outside the walk uses get_world_position().
    //	m_hud_xformed makes restore exact rather than flag-dependent: a light whose owner clears the flag mid-walk is still
    //	restored.
    Fvector m_hud_saved_position = {0, 0, 0};
    Fvector m_hud_saved_direction = {0, 0, 0};
    Fvector m_hud_saved_right = {0, 0, 0};
    bool m_hud_xformed = false;

    //	The transformed basis the last accepted hud_to_world_apply() installed. Compared against the fresh transform there to
    //	detect that the world-space basis moved between brackets (see that function for why a moved basis must drop the frozen
    //	static-caster list and the bracket alone must not).
    Fvector m_hud_world_position = {0, 0, 0};
    Fvector m_hud_world_direction = {0, 0, 0};
    Fvector m_hud_world_right = {0, 0, 0};

    //	The shadow-caster gather's per-light sector seed, lazily resolved from stored_position, plus the dirty bit that
    //	invalidates it. R4's chain is light::spatial_move() -> get_sectors() -> ISpatial::spatial_updatesector() ->
    //	::Render->detectSector(sector_point), the entry point this renderer owns. The fields live on CLight_R5, not on its
    //	spatial component: the component is never registered, so nothing updates its sector.
    //	Dirty rule: set_position/set_rotation set a plain 'moved -> stale' bit, cleared by resolve_smap_sector() on the next real
    //	read (a light that never renders never pays a detectSector probe). m_smap_sector_dirty must stay a conservative
    //	superset of 'the seed might be stale'; mutable because const-shaped call sites resolve it. The sector-visibility
    //	admission gate re-arms it (seed_unresolved retry) when resolve_smap_sector() found no seed, since that function clears
    //	the bit even on a miss and the miss would otherwise be cached forever.
    //	m_smap_sector_gen guards what the dirty bit cannot: a light surviving a level transition. CRender::m_sectors is a
    //	by-value xr_vector<CSector_R5>, so UnloadSectors' clear() and LoadSectors' resize() invalidate every CSector_R5* taken
    //	into it (dangling, or reading as an unrelated sector of the new level). CRender::m_sectors_generation increments on both;
    //	resolve_smap_sector() re-resolves whenever its cached stamp disagrees, independent of the dirty bit.
    mutable CSector_R5* m_smap_sector = nullptr;
    mutable bool m_smap_sector_dirty = true;
    mutable u32 m_smap_sector_gen = 0;

    //	Owner-sector cache for the sector-visibility admission gate in phase_accumulate (r5_rendertarget_accum.cpp): R5's port of
    //	light::has_light_visible_from_sectors' loop over light::m_sectors, populated through detectSectorsBox (POINT) /
    //	detectSectorsFrustum (SPOT). CRender::light_visible_from_sectors (r5_sectors.cpp) is its sole reader and writer.
    //	Its dirty bit is separate from m_smap_sector_dirty: that one is cleared by whichever caller reaches
    //	resolve_smap_sector() first each frame, so a shared bit would let one reader's clear starve the other's refresh. This
    //	cache also depends on range and cone, and needs its own unresolved-owner retries.
    mutable xr_vector<CSector_R5*> m_light_sectors;
    mutable bool m_light_sectors_dirty = true;
    mutable u32 m_light_sectors_gen = 0;

    //	R4's static-caster cache, gated by its m_moving_frames settle counter (`< 32u`): R4 stops re-entering the sector/portal walk
    //	after 32 frames and renders the last populated static-pass containers untouched. R5 has no dsgraph, so the cache holds the
    //	walk's output per slot, each caster's (ShaderElement*, pass, LOD) in replay order, and a frozen frame replays that list
    //	with no traversal or frustum test. LOD is frozen too, as in R4.
    //	Six slots: slot 0 for a SPOT's walk, [0..5] for a POINT's faces (R4's six omnipart sublights each own a settle counter).
    //	Invalidation mirrors R4's spatial_move() gate on all four real triggers (set_position/set_rotation/set_range/set_cone), each
    //	comparing against the stored value with R4's eps before zeroing every slot's counter. It is not m_smap_sector_dirty, which is
    //	unconditional and would defeat the cache for owners that call a setter every tick with an unchanged value.
    //	m_static_caster_gen covers a hazard R4 lacks: the cached list holds raw dxRender_Visual* into the CPU scene graph, which
    //	LoadSectors/UnloadSectors free and rebuild per level (bumping RImplementation.m_sectors_generation).
    //	As in R2/R3/R4, reset_end() sets m_bFirstFrameAfterReset and the next Render() zeroes every light's m_static_caster_frames
    //	before returning, because camera position and other data are not ready in the first frame.
    mutable u8 m_static_caster_frames[6] = {};
    mutable u32 m_static_caster_gen = 0;
    mutable xr_vector<CachedStaticCasterDraw> m_static_caster_cache[6];

    //	R4's is_sector_visible(pOutdoorSector) answer for this slot's walk, cached like m_static_caster_cache: refreshed only on
    //	a fresh walk and held across frozen frames, since R4's per-light traverse only runs inside its settle window. One slot per
    //	m_static_caster_frames slot (a point's six faces each run their own walk). The default true matches the detail
    //	manager's light_sector_visible default, so readers before the first walk, or with no outdoor sector loaded, see "visible".
    mutable bool m_static_caster_sector_visible[6] = {true, true, true, true, true, true};

public:
    //	Public reader for m_static_caster_sector_visible. Its readers are file-local free functions in r5_smap_light.cpp that the
    //	`friend class CRender` grant does not cover and that cannot be named friends (the friend declaration here would be
    //	their first, with external linkage, conflicting with their later `static` forward declaration).
    //	render_smap_static_cached is the sole writer, through its friend access.
    bool static_caster_sector_visible(u32 slot) const
    {
        return m_static_caster_sector_visible[slot];
    }

private:
    //	R4's shadow-map size hysteresis: a cached previous size per light so a borderline light does not thrash its resolution
    //	on sub-1% noise and pay the destroy/create cost. Six slots like m_static_caster_frames (spot: slot 0, point: one per
    //	face). Zero = no cached size yet; the first call adopts the fresh value.
    mutable u32 m_smap_size[6] = {};

    //	Projected spot texture. R4's light::set_texture builds a dedicated shader per texture name; R5's accumulate pass is one
    //	embedded pipeline for every spot, so only the bound texture varies. Resolved eagerly by set_texture, at the owner's
    //	configuration call, because that is where R4 creates the cookie shader and starts the image load. An empty name clears
    //	back to no texture, as in R4.
    shared_str m_texture_name;
    ref_texture m_texture;

    //	Volumetric cone state, set by the IRender_Light virtuals below. Not every owner calls set_volumetric, so m_volumetric
    //	alone does not say whether the light draws a cone: draws_volumetric_cone() does.
    //	R4 initialises the distance to 0.1f, where it is the shadow projection's near plane; same default here.
    float m_virtual_size = 0.1f;

    bool m_volumetric = false;
    float m_volumetric_quality = 1.f;
    float m_volumetric_distance = 1.f;

    //	Mirrors R4's player-light flag on `light`. The torch and the flashlight call set_is_playerlight(true);
    //	phase_accumulate applies the same headlamp intensity dim R4 applies in accum_volumetric.
    bool m_is_playerlight = false;

    //	IRender_Light::set_ortho/get_ortho. R4's light::export_ builds the spot shadow projection with
    //	build_projection_ortho when set; build_spot_xform reads it directly (CRender is a friend) to do the same.
    //	Lua scripts set it through the light's `ortho` property (xrGame/script_light_script.cpp); false by default.
    bool m_ortho = false;

    //	Reflected/GI photon-mapped bounce samples. Mirrors shared light.h's indirect vector and photon count minus the
    //	IRender_Sector* field (R5's synthetic reflected draw registers no real IRender_Light/SpatialComponent). Regenerated lazily by
    //	CLight_R5::gi_generate() (out of line: it needs RImplementation's raycast DB) from gi_resolve_indirect().
    //	Seven sets, as in R4: a SPOT or unshadowed POINT accumulates from its own set (INDIRECT_WHOLE); a shadowed point accumulates
    //	from its six omnipart children's sets, one per face generated with that face's axis and PI_DIV_2 (R4's light::export_ pushes
    //	only the children into v_shadowed).
    //	m_indirect_built is one bit per slot, set once built against the current light state and photon budget, and cleared wholesale
    //	at the real-move gates R4's spatial_move() regenerates on (eps-gated set_position/_rotation/_range/_cone) plus set_active's
    //	activation edge. m_indirect_photon_budget records the build count so a live r2_gi_photons edit is honoured.
public:
    //	Public only because r5_rendertarget_accum.cpp's free functions (r5_render_indirect/r5_accum_reflected) name
    //	CLight_R5::Indirect for gi_resolve_indirect()'s return type; the fields that store it stay private, below.
    struct Indirect
    {
        Fvector P, D;
        float E;
    };
    //	Slots 0..5 are R4's cmDir face order (+X,-X,+Y,-Y,+Z,-Z); slot 6 is the
    //	light's own set.
    enum
    {
        INDIRECT_WHOLE = 6,
        INDIRECT_SLOTS = 7
    };

private:
    mutable xr_vector<Indirect> m_indirect[INDIRECT_SLOTS];
    mutable int m_indirect_photon_budget = -1;
    mutable u32 m_indirect_built = 0;
    void gi_generate(u32 slot) const;

public:
    CLight_R5();
    virtual ~CLight_R5();

    virtual void set_type(LT type)
    {
        if (type != m_type)
            occq_reset();
        m_type = type;
    }
    virtual LT get_type()
    {
        return m_type;
    }
    //	Occlusion state access. Public because CRenderTarget::phase_occq (r5_rendertarget_occq.cpp) writes it; CRender's
    //	harvest and accessor use the same entry points. `slot` < R5_OCCQ_FACE_SLOTS: point face 0..5, or 0 for a spot.
    OccqFace& occq_face(u32 slot)
    {
        return m_occq_face[slot];
    }
    const OccqFace& occq_face(u32 slot) const
    {
        return m_occq_face[slot];
    }
    u32 occq_generation() const
    {
        return m_occq_gen;
    }
    //	Every face back to visible/test-now, and a new generation so queries already in flight are ignored when they land.
    void occq_reset()
    {
        ++m_occq_gen;
        for (OccqFace& f : m_occq_face)
            f = OccqFace();
    }
    //	Activation edge only, as R4's set_active(true) -> spatial_register()+spatial_move(): the first indirect generation a
    //	newly-activated light gets. Re-calling with true on an active light is a no-op in R4 too (no position/rotation/range/cone
    //	changed), so this fires only on the false->true transition.
    virtual void set_active(bool b)
    {
        const bool active = m_active.load(std::memory_order_relaxed);
        //	Any activation edge (torch toggles etc.) forces every face visible and orphans the queries still in flight. Edge only: an
        //	owner that re-asserts the same value each tick must not invalidate every pending result each frame.
        if (b != active)
            occq_reset();
        if (b && !active)
        {
            m_indirect_built = 0;
            //	R4's set_active(true) -> spatial_move() also zeroes m_moving_frames for a SPOT (light.cpp); a POINT's omnipart children
            //	are independent light* objects R4 never touches on the parent's activation, so only slot 0 (the spot walk's own slot)
            //	resets here and POINT face slots are untouched.
            if (SPOT == m_type)
            {
                m_static_caster_frames[0] = 0;
            }
        }
        m_active.store(b, std::memory_order_relaxed);
    }
    virtual bool get_active()
    {
        return m_active.load(std::memory_order_relaxed);
    }
    //	R4's set_shadow(true) on a POINT deletes and recreates all six omnipart children (light.cpp): fresh light* objects, fresh
    //	settle counters. Only the off->on transition gets fresh casters; repeated true and a SPOT's own toggle (no omnipart
    //	children) leave the cache untouched.
    virtual void set_shadow(bool b)
    {
        //	A shadow toggle changes whether the light is queried at all (R4 recreates the omnipart children on it), so older state
        //	and pending queries are meaningless.
        if (b != m_shadow)
            occq_reset();
        if (b && !m_shadow && POINT == m_type)
        {
            for (u8& f : m_static_caster_frames)
                f = 0;
        }
        m_shadow = b;
    }
    //	Raw m_shadow read, deliberately separate from is_shadowing(): the
    //	full-admission-drop test in phase_accumulate (progressive shadow-LOD
    //	residual) needs the light's own configured shadow flag, not the
    //	g_r5_noshadows-suppressed view (see that call site for why folding it in
    //	would diverge from R4 under -noshadows).
    bool get_shadow() const
    {
        return m_shadow;
    }
    //	R4's light::spatial_move OMNIPART arm: the registration sphere of one face of a shadowed point light's six-way split.
    //	R4's distance-driven per-face decisions read exactly this sphere, never the light's own position/range sphere (the
    //	parent's). `axis` is that face's cmDir[f].
    static void face_sphere(const Fvector& pos, const Fvector& axis, float range,
                            Fvector& out_P, float& out_R)
    {
        out_R = range * M_SQRT1_2;
        out_P.mad(pos, axis, out_R);
    }
    //	R4's light::get_LOD() fade, evaluated against an explicit bounding sphere. A shadowed point light accumulates through
    //	its six OMNIPART children, whose spheres are face_sphere above, so the sphere is a parameter instead of derived from the
    //	light. R4's `distance = distSQ` side effect is not reproduced: its only consumer is SSS-slot bookkeeping, which R5 answers
    //	with a fresh per-frame distance read.
    static float lod_from_sphere(const Fvector& sphere_P, float sphere_R)
    {
        const float distSQ = Device.vCameraPosition.distance_to_sqr(sphere_P) + EPS;
        const float ssa = ps_r2_slight_fade * sphere_R / distSQ;
        return calcLOD(ssa, sphere_R);
    }
    //	R4's light::spatial_move POINT/SPOT arms: this light's own registration sphere. POINT is the position/range sphere,
    //	SPOT the minimal enclosing cone sphere (obtuse, cone >= 90d, versus acute, as R4 branches it). Every consumer that meters
    //	a camera distance to a light (the LOD fade, grass-shadow admission, SSS-ext admission) reproduces R4's vis.distance,
    //	which is measured to this centre, never to the raw light position.
    void registration_sphere(Fvector& out_P, float& out_R) const
    {
        if (POINT == m_type)
        {
            out_P = stored_position;
            out_R = stored_range;
            return;
        }
        if (stored_cone >= PI_DIV_2)
        {
            out_P.mad(stored_position, stored_direction, stored_range);
            out_R = stored_range * tanf(stored_cone / 2.f);
            return;
        }
        out_R = stored_range / (2.f * _sqr(_cos(stored_cone / 2.f)));
        out_P.mad(stored_position, stored_direction, out_R);
    }
    //	R4's light::get_LOD(). `if (!flags.bShadow) return 1`, so it only matters for a shadowing light: unshadowed callers
    //	always see 1. Reads this light's own registration sphere; a shadowed point light's per-face draws use face_sphere and
    //	phase_accumulate's per-face fade instead.
    float get_LOD() const
    {
        if (!m_shadow)
            return 1.f;
        Fvector sphere_P;
        float sphere_R;
        registration_sphere(sphere_P, sphere_R);
        return lod_from_sphere(sphere_P, sphere_R);
    }
    //	Progressive shadow-LOD fade and -noshadows/-r4_dev suppression, folded onto this one accessor: every shadow-facing
    //	consumer reads is_shadowing() first, and unlike get_active() it is not part of IRender_Light, so xrGame never calls it and
    //	renderer-only admission logic here cannot corrupt gameplay-visible state.
    //	g_r5_noshadows: R4's suppression, re-tested live.
    //	get_LOD() > ps_r2_shadow_lod_min: R4's progressive-LOD admission gate. A rejected light is dropped from the frame
    //	entirely, as on R4: phase_accumulate's admission (r5_accum_admit_light) tests get_LOD() itself.
    //	R4's other AND term, has_light_visible_from_sectors(*this), is CRender::light_visible_from_sectors (r5_sectors.cpp),
    //	gated in phase_accumulate's admission loop.
    bool is_shadowing() const
    {
        if (!m_shadow || g_r5_noshadows)
            return false;
        return get_LOD() > ps_r2_shadow_lod_min;
    }
    //	All three discard the caller's value as R4 does: storing the config value faithfully produces a visibly different game.
    //	  * set_volumetric: R4 forces b TRUE whenever ps_ssfx_volumetric.x > 0 (shipped at 1.0), so a call with false switches
    //	    the cone on as well. An owner that never calls it keeps false; draws_volumetric_cone() covers R4's call for those.
    //	  * set_volumetric_intensity: R4 ignores the argument and re-reads the global ps_ssfx_volumetric.y for every shadowed
    //	    light each frame, so nothing is stored and the volumetric pass reads the global (r5_rendertarget_volumetric.cpp).
    //	  * set_volumetric_distance: R4 pins 1.0 unconditionally, regardless of the config key.
    //	Keeping the caller's value while phase_accumulate caps the march at min(range, distance) would collapse the cone to
    //	one metre against R4's distance*range*0.95 (see the cone-reach note there).
    virtual void set_volumetric(bool b)
    {
        if (ps_ssfx_volumetric.x > 0)
            b = true;
        m_volumetric = b;
    }
    virtual void set_volumetric_quality(float f)
    {
        m_volumetric_quality = f;
    }
    virtual void set_volumetric_intensity(float)
    {
    }
    virtual void set_volumetric_distance(float)
    {
        m_volumetric_distance = 1.0f;
    }
    //	The float is the interface's change-detection epsilon, not a range: callers pass their own eps on every move, and
    //	treating it as a radius collapses the beam to a centimetre light. Range moves only through set_range.
    //	Both flip m_smap_sector_dirty (see that field for why rotation dirties the seed too) and carry R4's eps-gate, which
    //	resets m_static_caster_frames only on a real move. R4's light::set_position returns before touching anything when the
    //	value is within eps, so a sub-epsilon move neither re-stores the position nor re-seeds the smap sector.
    virtual void set_position(const Fvector& P, const float eps = EPS)
    {
        if (stored_position.similar(P, eps))
            return;
        //	A real move resets all 6 m_static_caster_frames slots.
        for (u8& f : m_static_caster_frames)
            f = 0;
        m_indirect_built = 0;
        stored_position.set(P);
        m_smap_sector_dirty = true;
        m_light_sectors_dirty = true;
    }
    virtual void set_rotation(const Fvector& D, const Fvector& R, const float eps = EPS)
    {
        //	R4's eps-gate (xrRender/light.cpp): the dot test reads the old stored direction against the raw incoming D and, on a
        //	real change, gates both the caster-frame reset and spatial_move()'s registration-sphere refresh (a SPOT's sphere is
        //	position+direction*R), so a sub-epsilon rotation must not re-seed m_light_sectors.
        //	m_smap_sector_dirty stays unconditional below (see its field comment).
        if (!fsimilar(1.f, stored_direction.dotproduct(D), eps))
        {
            for (u8& f : m_static_caster_frames)
                f = 0;
            m_indirect_built = 0;
            m_light_sectors_dirty = true;
        }
        //	Normalized at store time, as R4's unconditional direction.normalize(D) (light.cpp): the basis builders' magnitude test
        //	must see a unit vector, never the raw caller input.
        stored_direction.normalize(D);
        //	Right diverges from R4's unconditional right.normalize(R): "none supplied" needs a safe zero state (see stored_right).
        if (R.square_magnitude() > EPS)
            stored_right.normalize(R);
        else
            stored_right.set(0.f, 0.f, 0.f);
        m_smap_sector_dirty = true;
    }
    //	R4's eps-gate for range/cone resets m_static_caster_frames like set_position/set_rotation above. set_range scales its
    //	epsilon by the range (eps = max(range*0.1f, EPS)); set_cone uses fsimilar's default EPS. Reproduced so an owner that
    //	re-applies an effectively-unchanged value every tick does not keep zeroing the 32-frame settle counters. As in
    //	set_position, a sub-epsilon cone/range is not re-stored either.
    virtual void set_cone(float angle)
    {
        if (fsimilar(stored_cone, angle))
            return;
        //	A real move resets all 6 m_static_caster_frames slots.
        for (u8& f : m_static_caster_frames)
            f = 0;
        m_indirect_built = 0;
        stored_cone = angle;
        m_light_sectors_dirty = true;
    }
    virtual void set_range(float R)
    {
        float eps = _max(stored_range * 0.1f, EPS);
        if (fsimilar(stored_range, R, eps))
            return;
        //	A real move resets all 6 m_static_caster_frames slots.
        for (u8& f : m_static_caster_frames)
            f = 0;
        m_indirect_built = 0;
        stored_range = R;
        m_light_sectors_dirty = true;
    }
    //	Stored, not discarded: R4 uses virtual_size as the shadow projection's NEAR plane (its light export builds the
    //	projection from cone+tan_shift, 1.f, virtual_size, range+EPS_S), default 0.1. A hardcoded 0.05 would give a 500:1
    //	far/near ratio that crushes the usable depth range into the top 0.16 of the buffer; the flat bias then swamps surface
    //	separation and shadowed lights read as self-occluded.
    virtual void set_virtual_size(float R)
    {
        m_virtual_size = R;
    }
    float get_virtual_size() const
    {
        return m_virtual_size;
    }
    //	Eager create, as R4's light::set_texture (xrRender/light.cpp) builds the cookie shader at the owner's configuration call.
    //	ref_texture::create registers the texture and admits its load onto the loader pool (resptrcode_texture::create,
    //	xrRenderVK/vkSH_Texture.cpp); the load stays asynchronous. It MUST stay here, not move to the first read: resolving at the
    //	first accumulate starts the load from the very draw that needs it, which then binds an unresident image.
    //	Out of line so the previous cookie ref is retired into RImplementation before create/destroy releases it.
    virtual void set_texture(LPCSTR name);
    //	Null when the owner set no cookie.
    const ref_texture& get_texture() const
    {
        return m_texture;
    }
    virtual void set_color(const Fcolor& C)
    {
        stored_color.set(C);
    }
    virtual void set_color(float r, float g, float b)
    {
        stored_color.set(r, g, b, 1.f);
    }
    virtual void set_hud_mode(bool b)
    {
        m_hud = b;
    }
    //	Accumulation accessors. R4 transforms the position to view space in accum_point/accum_spot via Device.mView; R5 does the
    //	same in phase_accumulate before upload.
    virtual const Fvector& get_position() const
    {
        return stored_position;
    }
    //	The world-space position, also outside the walk's hud_to_world bracket, where a HUD-mode light's get_position() is
    //	still in the HUD projection.
    Fvector get_world_position() const
    {
        Fvector P = stored_position;
        if (m_hud && !m_hud_xformed)
            Device.hud_to_world(P);
        return P;
    }
    const Fvector& get_direction() const
    {
        return stored_direction;
    }
    //	IRender_Light::get_rotation: as R4's light::get_rotation, the unit direction passed to set_rotation (the same value as
    //	stored_direction), not the roll vector (that is get_right).
    virtual const Fvector& get_rotation() const
    {
        return stored_direction;
    }
    //	Unit, or exactly zero when the owner supplied none (see stored_right). Pass it to any basis builder whose result must
    //	carry the light's roll; pass a zero vector where the hull is roll-invariant, so the fallback branch is selected on purpose.
    virtual const Fvector& get_right() const
    {
        return stored_right;
    }
    float get_range() const
    {
        return stored_range;
    }
    virtual const float& get_cone() const
    {
        return stored_cone;
    }
    const Fcolor& get_color() const
    {
        return stored_color;
    }
    //	The seed sector for this light's shadow-caster gather: m_smap_sector's lazy resolution, out of line because it needs
    //	RImplementation. Called from render_spot_smap/render_point_smap once per light per frame. nullptr means the light's
    //	position resolved to no loaded sector (detectSector's miss case); callers MUST treat that as "fall back to the flat
    //	walk", never as "no casters".
    CSector_R5* resolve_smap_sector() const;
    //	Lazy-resolves one slot of m_indirect, out of line like resolve_smap_sector() above (it needs RImplementation's raycast
    //	DB). Rebuilds the slot when it has not been built since the last real move or activation, or r2_gi_photons no longer
    //	matches the budget the sets were built with. Called once per drawn face of an admitted shadowed POINT, or once with
    //	INDIRECT_WHOLE for a spot or unshadowed point, per frame; gated on R2FLAG_GI before this is reached.
    const xr_vector<Indirect>& gi_resolve_indirect(u32 slot = INDIRECT_WHOLE) const;
    //	The stored flag, for the occlusion query of a spot, where R4 tests just that. Whether a cone is drawn is
    //	draws_volumetric_cone().
    bool get_volumetric() const
    {
        return m_volumetric;
    }
    //	R4 draws the cone of a shadowed light whose flag is set while r2_volumetric_lights is on. For a shadowed point light,
    //	light::export_ calls set_volumetric on all six faces every frame, and that setter forces the flag on while
    //	ps_ssfx_volumetric.x > 0, so a campfire or a muzzle flash has a cone although its owner never asked for one. A spot
    //	keeps what its owner set. Shadowing is the caller's test.
    bool draws_volumetric_cone() const
    {
        return ps_r2_ls_flags.test(R2FLAG_VOLUMETRIC_LIGHTS) &&
               (m_volumetric || (POINT == m_type && ps_ssfx_volumetric.x > 0.f));
    }
    float get_volumetric_quality() const
    {
        return m_volumetric_quality;
    }
    float get_volumetric_distance() const
    {
        return m_volumetric_distance;
    }
    virtual bool get_hud_mode()
    {
        return m_hud;
    }
    //	Called once each by CRender::render_lighting around the whole light walk; the m_hud_saved_* fields carry the
    //	contract. Idempotent both ways: a second apply cannot double-transform and a restore without an apply is a no-op.
    void hud_to_world_apply()
    {
        if (!get_hud_mode() || m_hud_xformed)
            return;
        m_hud_saved_position = stored_position;
        m_hud_saved_direction = stored_direction;
        m_hud_saved_right = stored_right;
        Device.hud_to_world(stored_position);
        Device.hud_to_world_dir(stored_direction);
        Device.hud_to_world_dir(stored_right);
        //	The settle counter is not reset merely because the bracket ran: that would pin it at 0 and pay a full sector traverse
        //	plus static walk every frame, where a light at rest refreshes its static casters through the settle window and then
        //	freezes.
        //	It is reset when the transformed basis itself moved. R4 converts in the setter, so its world-space basis changes only
        //	together with the move that restarts the window. R5's build_spot_xform/build_point_xform read the basis converted here
        //	with this frame's camera, so without this gate a frozen list could be replayed under a frustum that has since moved. The
        //	epsilon is the eps-gated setters' own, so a bracket that reproduces the same world basis costs nothing.
        //	The sector seed and the GI photon set reset with it: R5 rebuilds all three from the transformed basis inside this bracket
        //	(resolve_smap_sector() seeds the re-enabled static walk; gi_generate() ray-casts from stored_position/stored_direction),
        //	where R4 computes its equivalents outside, in spatial_move(). Nothing else refreshes them for a light placed once.
        if (!m_hud_world_position.similar(stored_position, EPS) ||
            !m_hud_world_direction.similar(stored_direction, EPS) ||
            !m_hud_world_right.similar(stored_right, EPS))
        {
            for (u8& f : m_static_caster_frames)
                f = 0;
            m_smap_sector_dirty = true;
            m_light_sectors_dirty = true;
            m_indirect_built = 0;
            m_hud_world_position = stored_position;
            m_hud_world_direction = stored_direction;
            m_hud_world_right = stored_right;
        }
        m_hud_xformed = true;
    }
    void hud_to_world_restore()
    {
        if (!m_hud_xformed)
            return;
        stored_position = m_hud_saved_position;
        stored_direction = m_hud_saved_direction;
        stored_right = m_hud_saved_right;
        m_hud_xformed = false;
    }
    virtual void set_is_playerlight(bool b)
    {
        m_is_playerlight = b;
    }
    virtual bool get_is_playerlight()
    {
        return m_is_playerlight;
    }
    virtual void set_ortho(bool b)
    {
        if (m_ortho == b)
            return;
        //	The shadow frustum changes shape, so cached static casters were gathered against the old one (as in set_cone).
        for (u8& f : m_static_caster_frames)
            f = 0;
        m_ortho = b;
    }
    virtual bool get_ortho()
    {
        return m_ortho;
    }
    virtual vis_data& get_homdata()
    {
        return m_hom;
    }
    virtual void set_occq_mode(bool b)
    {
        m_occq = b;
    }
    virtual bool get_occq_mode()
    {
        return m_occq;
    }
    virtual void set_ignore_object(CObject* O)
    {
        m_ignore = O;
    }
    virtual CObject* get_ignore_object()
    {
        return m_ignore;
    }
    virtual void set_decor_object(CObject* O, int index = 0)
    {
        m_decor[index] = O;
    }
    virtual CObject* get_decor_object(int index = 0)
    {
        return m_decor[index];
    }
    virtual void destroy(bool = true);
};

//	R4's light basis, in the one place both the shadow projection and the light volume hull reach it: computing it
//	separately would frame the beam differently in each.
//	`right` non-degenerate means the owner supplied a roll reference: the basis is built from it and re-orthonormalized. A
//	zero `right` selects world up, biased onto Z when the light points nearly straight up or down. Returns the UP vector
//	build_camera_dir consumes; the right vector is recovered from the cross product and is not an output.
IC Fvector r5_light_basis_up(const Fvector& dir, const Fvector& right)
{
    Fvector up;
    if (right.square_magnitude() > EPS)
    {
        up.crossproduct(dir, right);
        //	A right vector parallel to the direction leaves nothing to cross: not a supplied roll, so it falls through to world up.
        if (up.square_magnitude() > EPS)
        {
            up.normalize();
            return up;
        }
    }
    up.set(0.f, 1.f, 0.f);
    if (_abs(up.dotproduct(dir)) > .99f)
        up.set(0.f, 0.f, 1.f);
    Fvector fallback_right;
    fallback_right.crossproduct(up, dir);
    fallback_right.normalize();
    up.crossproduct(dir, fallback_right);
    up.normalize();
    return up;
}
