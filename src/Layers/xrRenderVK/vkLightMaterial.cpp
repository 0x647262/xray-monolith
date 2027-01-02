// vkLightMaterial.cpp : CBackend's light material: the material, hemisphere cube, heat and glow constants that every
// material step writes into the bound constant table.

#include "stdafx.h"
#pragma hdrstop

#include "vkDebugGate.h"
#include "vkLog.h"

namespace
{
    //	The sampler whose texture carries the material. Interned once, so a material step does a table lookup only.
    shared_str s_base_name;

    //	For the 'VK lmat elide:' line: runs apply_lmaterial_tracked wrote and runs it skipped. Counted only under
    //	RenderDebug::Enabled().
    u32 s_applied = 0;
    u32 s_elided = 0;

    //	L_material.w carries the surface's material id, remapped as R4 does so the shader's lookup lands on the same row.
    float material_w(float mtl)
    {
        return (mtl < 5.f) ? (mtl + .5f) / 4.f : mtl;
    }

    void write_material(CBackend& be, float mtl_w, bool hot, bool glow)
    {
        //	R4's per-material heat/glow mask (r4.h apply_lmaterial): only the mounted texture xrGame flagged hot/glowing
        //	carries L_hotness/L_glowing; every other material clears both, so apply_object's per-object value cannot bleed
        //	onto a draw whose surface was never marked hot or glowing.
        if (!hot)
            be.hemi.set_hotness(0.f, 0.f, 0.f, 0.f);
        if (!glow)
            be.hemi.set_glowing(0.f, 0.f, 0.f, 0.f);

        //	The standard handlers have seated be.hemi on the bound table's constants; they upload no values themselves,
        //	so a table bound after this call keeps what was last written to it.
        //	Face order is CROS_impl's: +X +Y +Z then -X -Y -Z.
        be.hemi.set_material(be.o_hemi, be.o_sun, 0.f, mtl_w);
        be.hemi.set_pos_faces(be.o_hemi_cube[0], be.o_hemi_cube[1], be.o_hemi_cube[2]);
        be.hemi.set_neg_faces(be.o_hemi_cube[3], be.o_hemi_cube[4], be.o_hemi_cube[5]);
    }

    //	Debug material telemetry, wall-clock throttled: per frame, the apply count and the distinct (base texture -> mtl)
    //	pairs. Splits an angular material flicker into "the value for a texture moved" (input instability) versus "values
    //	are stable but some draw path inherited another surface's material" (a set_Element-only path).
    //	Callers gate it on RenderDebug::Enabled(), never on a fresh command-line scan: this runs once per state run in the
    //	sorted draw loop and once per dynamic object, so the gate must cost a load and a branch.
    void note_material(CTexture* T, float mtl)
    {
        static u32 s_frame = 0, s_applies = 0, s_seen_n = 0, s_over = 0, s_next = 0;
        //	s_tex holds raw pointers only for same-frame dedup and MUST NEVER be dereferenced: the print below fires on a
        //	later frame, and across a level reload these textures are already freed. The name is captured at insertion into
        //	s_name instead: shared_str is pool-refcounted, so the copy outlives the texture.
        static CTexture* s_tex[12];
        static shared_str s_name[12];
        static float s_mtl[12];
        if (Device.dwFrame != s_frame)
        {
            if (Device.dwTimeGlobal >= s_next && s_applies)
            {
                s_next = Device.dwTimeGlobal + 2000;
                RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK lmat: %u applies, %u distinct%s", s_applies, s_seen_n,
                            s_over ? " (+overflow)" : "");
                for (u32 k = 0; k < s_seen_n; ++k)
                    RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK lmat:   '%s' mtl %.3f",
                                s_name[k].c_str() ? s_name[k].c_str() : "<none>", s_mtl[k]);
            }
            s_frame = Device.dwFrame;
            s_applies = 0;
            s_seen_n = 0;
            s_over = 0;
        }
        ++s_applies;
        bool found = false;
        for (u32 k = 0; k < s_seen_n; ++k)
            if (s_tex[k] == T)
            {
                found = true;
                break;
            }
        if (!found)
        {
            if (s_seen_n < 12)
            {
                s_tex[s_seen_n] = T;
                s_name[s_seen_n] = T ? T->cName : shared_str("<none>");
                s_mtl[s_seen_n] = mtl;
                ++s_seen_n;
            }
            else
                ++s_over;
        }
    }
}

//	CRender::create() and destroy(): the key must exist before the first material and must not outlive the string
//	container.
void r5_light_material_create()
{
    s_base_name._set("s_base");
}
void r5_light_material_destroy()
{
    s_base_name = shared_str();
}

void r5_report_lmat_elide(u32 frames)
{
    const u32 runs = s_applied + s_elided;
    RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK lmat elide: lmat applied %u elided %u (%u frames, %u runs/frame, %.1f%% elided)",
                s_applied, s_elided, frames, runs / frames, runs ? 100.f * float(s_elided) / float(runs) : 0.f);
    s_applied = 0;
    s_elided = 0;
}

//	R4's open-sky ceiling: the per-face sums of LightTrack's 26-entry `hdir` table with every ray reaching the sky, times
//	r2_dhemi_sky_scale, floored at CROS_impl::update's 1/255 (no hdir entry points below the horizon, hence the floor on
//	the down face). o_hemi is the value at the default scale (0.08). Face order is CROS_impl's: +X +Y +Z then -X -Y -Z.
//	A real traced object lands at or below these.
//	RCache's constructor gets here before main: only constant-initialized data may be read.
void CBackend::reset_lmaterial()
{
    static constexpr float sky_sums[6] = {6.75194f, 10.11795f, 6.73050f, 6.75197f, 0.f, 6.73050f};
    o_hemi = 0.75f * 0.08f;
    o_sun = 0.75f;
    for (int i = 0; i < 6; ++i)
        o_hemi_cube[i] = _max(sky_sums[i] * ps_r2_dhemi_sky_scale, 1.f / 255.f);
}

void CBackend::apply_lmaterial()
{
    //	Shader Bus obj_ lanes: a material step right after apply_object keeps that object's values, any other one restores
    //	the lanes' defaults (R_bus_object::apply_static; one branch when the table has no obj_ lane). First, like R4,
    //	ahead of every early-out.
    bus_object.apply_static();
    const bool hotness_own = o_hotness_own;
    o_hotness_own = false;
    //	A table without s_base gets no material step, as in R4.
    R_constant* C = get_c(s_base_name);
    if (!C)
        return;
    CTexture* T = get_ActiveTexture(u32(C->samp.index));
    const float mtl = T ? T->m_material : 0.f;
    write_material(*this, material_w(mtl), hotness_own || (T && T->m_is_hot), T && T->m_is_glowing);
    if (RenderDebug::Enabled())
        note_material(T, mtl);
}

//	The output of a material step is a function of exactly four inputs: the bound constant table (which constants exist
//	and where the shadow is), L_material.w (s_base's texture m_material), and that texture's hot / glowing flags.
//	o_hemi/o_sun/o_hemi_cube are constant across a sorted run loop (only apply_object and reset_lmaterial move them) and
//	the writes land in the table's own persistent constant shadow, which only a table switch (set_Constants: handlers
//	re-seat, hemi.unmap()) or a later write touches. So a run that keeps the same table with the same (mtl_w, hot, glow)
//	would rewrite the bytes already there.
//	Call after the run's set_Element. `last` MUST be fresh (valid == false) at loop start and this MUST be the only apply
//	path used between its runs. The resolve itself (one s_base lookup plus the texture's three fields) still runs per
//	run: it is the input. A table without s_base is not written and invalidates `last`. Returns TRUE if it wrote.
bool CBackend::apply_lmaterial_tracked(LmatTrack& last)
{
    //	Shader Bus: not covered by the elision below. The bus write is per material step and depends on R_bus_object's own
    //	state (whether an object draw just ran, the lane set of the bound table), none of which is among the four inputs
    //	the elision keys on, so it runs on every call, before the test. One branch when the table declares no obj_ lane;
    //	with lanes it rewrites their defaults, which a run following an object draw or a table switch needs.
    bus_object.apply_static();
    const bool hotness_own = o_hotness_own;
    o_hotness_own = false;
    R_constant* C = get_c(s_base_name);
    if (!C)
    {
        last.valid = false;
        return false;
    }
    CTexture* T = get_ActiveTexture(u32(C->samp.index));
    const float mtl = T ? T->m_material : 0.f;
    const float mtl_w = material_w(mtl);
    const bool hot = hotness_own || (T && T->m_is_hot);
    const bool glow = T && T->m_is_glowing;
    //	Float compare on purpose: a NaN material never matches and so always writes.
    if (last.valid && last.ctable == ctable && last.mtl_w == mtl_w && last.hot == hot && last.glow == glow)
    {
        if (RenderDebug::Enabled())
            ++s_elided;
        return false;
    }
    write_material(*this, mtl_w, hot, glow);
    if (RenderDebug::Enabled())
    {
        ++s_applied;
        note_material(T, mtl);
    }
    last.ctable = ctable;
    last.mtl_w = mtl_w;
    last.hot = hot;
    last.glow = glow;
    last.valid = true;
    return true;
}
