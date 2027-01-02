// r5_fluid.cpp : level.fog_vol load, per-frame visibility gate and raycast draw. See r5_fluid.h for the
// storage shape and why this ports the DATA the dx10 3D-fluid pair reads rather than reusing
// dx103DFluidVolume/dx103DFluidData themselves.
//
// -----------------------------------------------------------------------
// WIRE FORMAT - $level$\level.fog_vol
// -----------------------------------------------------------------------
// Outer wrapper, the shape CRender::Load3DFluid reads:
//
//   step  type    meaning
//   ----  ------  -------------------------------------------
//   1     u16     version - must equal 3
//   2     u32     volume count
//   3     ...     `count` x per-volume payload
//
// Per-volume payload, dx103DFluidData::Load (the one stream read dx103DFluidVolume::Load performs is the
// call into this; everything else in that function is derived, not read):
//
//   step  type            meaning
//   ----  --------------  -------------------------------------------
//   1     stringZ         profile ini path, relative to $game_config$
//   2     Fmatrix (64B)   volume-to-world transform
//   3     u32             obstacle count
//   4     ...             obstacle_count x Fmatrix (64B each, a flat
//                          array - no per-obstacle header)
//
// That is the entire binary record. A volume load is therefore a TWO-file operation: this record, then
// $game_config$/<profile from step 1>.ltx, whose section/key table parse_profile() below reproduces.
//
// Sector attach: after each volume loads, the sector containing the volume's bounding-sphere center is
// detected (a unit box [-0.5,-0.5,-0.5]..[0.5,0.5,0.5] transformed by the volume's own transform) and its
// ID stored on the volume. That ID is half of the draw/sim gating contract: r5_fluid_visible() admits a
// volume only when its world-space bounding sphere passes ViewBase AND its sector is reachable from the
// camera's sector this frame, and both the sim loop and r5_fluid_sorted() honour the same per-frame answer.

#include "stdafx.h"
#include "r5.h" // RImplementation (detectSector/translateSector, o.volumetricfog), RenderDebug::Enabled()
#include "r5_fluid_internal.h"
#include "r5_rendertarget.h"     // CRenderTarget (rt_Position) - r5_fluid_draw below
#include "r5_engine_interface.h" // r5_build_shader_defines - r5_fluid_draw's corpus compile helper
#include "r5_corpus_shader.h"    // r5_attach_standard_binders - fluid's own merged-table binder attach

#include "../xrRenderDX10/dx10BufferUtils.h" // CreateVertexBuffer/CreateIndexBuffer - box/quad geometry
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkRenderTarget.h" // RenderScopeVK - the RT-clear calls below
#include "../xrRenderVK/vkConstantTable.h"
#include "../xrRenderVK/vkLog.h"
#include "../../xrEngine/environment.h" // CEnvDescriptor - CalculateLighting's hemi/ambient read

#include "../../xrCore/xr_ini.h"

namespace
{
    xr_vector<R5FluidVolume> s_volumes;

    const xr_token s_sim_type_token[] = {
        {"Fog", R5FluidSettings::Fog},
        {"Fire", R5FluidSettings::Fire},
        {0, 0},
    };

    const xr_token s_emitter_type_token[] = {
        {"SimpleGaussian", R5FluidEmitter::Gaussian},
        {"SimpleDraught", R5FluidEmitter::Draught},
        {0, 0},
    };

    // Profile ini, dx103DFluidData::ParseProfile made R5-native: same section/key names, same defaults, and
    // the same shape ("line_exist gates the optional volume-level knobs, required per-emitter keys are read
    // unconditionally"). Not ported: the WorldToFluid build, which needs simulation-grid dimensions the
    // parser should not own (see the world_space comment in r5_fluid.h), and the DEBUG-only
    // FluidManager::RegisterFluidData live-reload hook, since R5 has no FluidManager to register with.
    void parse_profile(const xr_string& profile, R5FluidSettings& settings, xr_vector<R5FluidEmitter>& emitters)
    {
        string_path fn;
        FS.update_path(fn, "$game_config$", profile.c_str());

        CInifile ini(fn, TRUE, TRUE, FALSE);

        if (RenderDebug::Enabled())
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK fluid: profile %s", fn);

        // All five volume-level knobs are optional; each already holds its default from R5FluidSettings
        // before the ini is opened.
        if (ini.line_exist("volume", "Type"))
            settings.sim_type = (R5FluidSettings::SimulationType)ini.r_token("volume", "Type", s_sim_type_token);
        if (ini.line_exist("volume", "Hemi"))
            settings.hemi = ini.r_float("volume", "Hemi");
        if (ini.line_exist("volume", "ConfinementScale"))
            settings.confinement_scale = ini.r_float("volume", "ConfinementScale");
        if (ini.line_exist("volume", "Decay"))
            settings.decay = ini.r_float("volume", "Decay");
        if (ini.line_exist("volume", "GravityBuoyancy"))
            settings.gravity_buoyancy = ini.r_float("volume", "GravityBuoyancy");

        // Required - no line_exist guard, exactly as dx10 reads it.
        u32 emitter_count = ini.r_u32("volume", "EmittersNum");
        emitters.resize(emitter_count);
        for (u32 i = 0; i < emitter_count; ++i)
        {
            // Section naming is "emitter%02d" - zero-padded to 2 digits.
            string32 section;
            xr_sprintf(section, "emitter%02d", i);
            R5FluidEmitter& e = emitters[i];

            e.type = (R5FluidEmitter::EmitterType)ini.r_token(section, "Type", s_emitter_type_token);

            // "Position" (already fluid-space) wins over "WorldPosition" (which the sim side must push
            // through its own WorldToFluid).
            if (ini.line_exist(section, "Position"))
            {
                e.world_space = false;
                e.position = ini.r_fvector3(section, "Position");
            }
            else
            {
                e.world_space = true;
                e.position = ini.r_fvector3(section, "WorldPosition");
            }

            e.radius = ini.r_float(section, "Radius");

            // FlowVelocity = FlowDirection * FlowSpeed.
            e.flow_velocity = ini.r_fvector3(section, "FlowDirection");
            float flow_speed = ini.r_float(section, "FlowSpeed");
            e.flow_velocity.mul(flow_speed);

            e.density = ini.r_float(section, "Density");

            e.apply_density = ini.r_bool(section, "ApplyDensity") ? true : false;
            e.apply_impulse = ini.r_bool(section, "ApplyImpulse") ? true : false;

            // The draught trio is read only for Draught emitters; a Gaussian emitter leaves all three at
            // zero.
            if (e.type == R5FluidEmitter::Draught)
            {
                e.draught_period = ini.r_float(section, "DraughtPeriod");
                e.draught_phase = ini.r_float(section, "DraughtPhase");
                e.draught_amp = ini.r_float(section, "DraughtAmp");
                VERIFY(e.draught_period > 0.0001f);
            }
        }
    }
}

void R5FluidVolume::Load(IReader* data)
{
    data->r_string(profile);
    data->r(&transform, sizeof(transform));

    u32 obstacle_count = data->r_u32();
    obstacles.reserve(obstacle_count);
    for (u32 i = 0; i < obstacle_count; ++i)
    {
        Fmatrix m;
        data->r(&m, sizeof(m));
        obstacles.push_back(m);
    }

    parse_profile(profile, settings, emitters);
}

void r5_fluid_load()
{
    s_volumes.clear();

    // R4's own gate, verbatim: RImplementation.o.volumetricfog is r5_setup_shader_options's port of the
    // R3FLAG_VOLUMETRIC_SMOKE test R4 runs.
    if (!RImplementation.o.volumetricfog)
        return;

    string_path fn_game;
    if (!FS.exist(fn_game, "$level$", "level.fog_vol"))
        return;

    IReader* F = FS.r_open(fn_game);
    u16 version = F->r_u16();

    if (version == 3)
    {
        u32 count = F->r_u32();
        s_volumes.reserve(count);
        for (u32 i = 0; i < count; ++i)
        {
            R5FluidVolume& V = s_volumes.emplace_back();
            V.Load(F);

            // Sector attach, ID only (see sector_id in r5_fluid.h). The bounding-sphere center is the
            // authored unit box transformed by the volume's own transform, matching dx103DFluidVolume's own
            // box; the radius is not stored because the draw and visibility paths recompute their own world
            // bounds from `transform`.
            Fbox box;
            box.min.set(-0.5f, -0.5f, -0.5f);
            box.max.set(0.5f, 0.5f, 0.5f);
            box.xform(V.transform);
            Fvector center;
            box.getcenter(center);

            IRender_Sector* sector = RImplementation.detectSector(center);
            VERIFY(sector); // a 3DFluid volume must sit inside a render sector
            V.sector_id = RImplementation.translateSector(sector);
        }
    }
    else
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: level.fog_vol version %u not supported (expected 3)", u32(version));
    }

    FS.r_close(F);

    if (RenderDebug::Enabled())
    {
        RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK fluid: %u volumes", u32(s_volumes.size()));
        for (const R5FluidVolume& V : s_volumes)
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "  - profile '%s', sector %d, %u obstacles, %u emitters",
                        V.profile.c_str(), V.sector_id, u32(V.obstacles.size()), u32(V.emitters.size()));
    }
}

void r5_fluid_unload()
{
    // Releases every volume's own 3D simulation volumes before the data they were built from goes (see
    // r5_fluid_sim_unload in r5_fluid.h for the split from r5_fluid_sim_shutdown's process-lifetime half).
    // This function has one caller (r5_loader.cpp, level transition), so unlike r5_fluid_sim_shutdown's
    // CRenderTarget::Destroy call the reason is never ambiguous here.
    r5_fluid_sim_unload("level unload");
    s_volumes.clear();
}

const xr_vector<R5FluidVolume>& r5_fluid_volumes()
{
    return s_volumes;
}

// ===========================================================================
// Fluid volume raycast draw.
// -----------------------------------------------------------------------
// Ported from xrRenderDX10/3DFluid's dx103DFluidRenderer (Initialize/CreateGridBox/CreateScreenQuad/
// CreateJitterTexture/CalculateRenderTextureSize/CreateRayDataResources/Draw/ComputeRayData/
// ComputeEdgeTexture/CalculateLighting/PrepareCBuffer) and the pass/state table CBlender_fluid_raydata::
// Compile / CBlender_fluid_raycast::Compile build; the per-case state is spelled out next to each
// fluid_tech_ready call below.
//
// CORPUS, NOT EMBEDDED: every shader this feature draws with (fluid_raydata_back(.vs/.ps),
// fluid_raydata_front(.vs/.ps), fluid_raydatacopy_quad.ps, fluid_edge_detect(.vs/.ps),
// fluid_raycast_quad(.vs/.ps), fluid_raycast_quad_fire.ps, fluid_raycastcopy_quad.ps,
// fluid_raycastcopy_quad_fire.ps) ships in the vanilla shader corpus, reached at runtime through
// $game_shaders$ (which resolves into the packed shaders.db0 archive), so r5_fluid_corpus_compile reads
// them through the same FS.exist/ShaderCompilerVK/VK_ShaderCache/r5_build_shader_defines chain every other
// corpus consumer uses. The simulation half of this feature (r5_fluid_sim.cpp) compiles its own mounted
// VS/GS/PS set through the same function, which is why it is declared in r5_fluid.h.
//
// GEOMETRY: real vertex/index buffers (dx10BufferUtils, the same VK-backed static-buffer API r5_loader.cpp
// uses for flora VBs) and a real SGeometry/ref_geom (CResourceManager::CreateGeom, the R4 idiom
// dx103DFluidRenderer::CreateGridBox/CreateScreenQuad uses). fluid_raydata_back.vs/fluid_raydata_front.vs/
// fluid_raycast_quad.vs/fluid_edge_detect.vs each declare a real `float3 pos : POSITION` input, so this
// is the one R5/VK feature that binds real geometry rather than drawing a vertex-ID-generated full-screen
// triangle.
//
// DEGRADE: every compiled unit (the geometry pair, the jitter texture, each of the eight techniques
// below) latches tried/ready once; a first-time failure logs exactly one line and every later
// r5_fluid_draw(index) call skips the affected volume/pass silently: no retry storm, no partial draw.
// r5_fluid_sim_view's FALSE return (sim not ready, or its 3D volume build failed) is the same per-volume
// skip one level up.
//
// NOT PORTED: dx103DFluidRenderer::CreateHHGGTexture's 1D LUT backs ONLY the tricubic filter branch of
// fluid_common_tricubic.h's Sample()/SampleGradient(), gated by `static const bool
// g_bRaycastFilterTricubic = false` in the corpus's fluid_common_render.h. That compile-time-false branch
// is dead-stripped by DXC, so HHGGTex never reaches the reflected resource set this file's name-driven
// binder fills, and nothing can flip the constant (it is neither level data nor a console var). Building
// the LUT would create a resource nothing samples.
// ===========================================================================

// Corpus compile plumbing, shared by this file's raycast passes and r5_fluid_sim.cpp's mounted simulation
// passes: reads r3\<name><ext> off $game_shaders$ for `target`, hands back the module, and merges its
// reflection into `table` at `dest` while reporting the per-stage view separately (a vertex stage's
// inputs are the only surviving record of the vertex layout once the module is gone). Every stage the
// fluid feature needs (vs_5_0, gs_5_0, ps_5_0) goes through here rather than
// CResourceManager::_CreateVS/_CreateGS/_CreatePS, which fills an SVS/SPS and routes destruction through
// DEV, into a CResourceManager that does not own the fluid feature's persistent state. Direct corpus
// loading fails closed on a missing/unopenable source: the ResourceManager's stub_default fallback is not
// reused because its varyings need not match the caller-owned fluid layout. Contract in r5_fluid.h.
VkShaderModule r5_fluid_corpus_compile(LPCSTR name, LPCSTR ext, LPCSTR target, u32 dest,
                                       VK_StageReflection& out_stage, R_constant_table& table, LPCSTR debug_name)
{
    string_path rel, full;
    xr_strcpy(rel, "r3\\");
    xr_strcat(rel, name);
    if (!FS.exist(full, "$game_shaders$", rel, ext))
    {
        //	Direct fluid corpus loads fail closed: fluid reflection feeds caller-owned layouts and
        //	pipelines, while the ResourceManager's stub_default replacement has generic varyings that need
        //	not match this fluid geometry. Substituting it would turn an absent source into a
        //	malformed/partial pipeline.
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK fluid: %s%s not in this install (direct corpus load refused)", name, ext);
        return VK_NULL_HANDLE;
    }
    IReader* file = FS.r_open(full);
    if (!file)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK fluid: %s%s source could not be opened (direct corpus load refused)", name, ext);
        return VK_NULL_HANDLE;
    }

    xr_vector<std::pair<shared_str, shared_str>> defines;
    r5_build_shader_defines(defines);

    VkShaderModule m = VK_NULL_HANDLE;
    xr_string acquireError;
    const bool ok = r5_corpus_acquire_spv(name, target, file, defines, [&](const void* spv, u32 spvSize) -> HRESULT
                                          {
                                              m = HWVK.CreateShaderModule(spv, spvSize, debug_name);
                                              if (VK_NULL_HANDLE == m)
                                                  return E_FAIL;
                                              if (table.parse_vk(spv, spvSize, dest, &out_stage))
                                                  return S_OK;
                                              HWVK.DestroyShaderModule(m);
                                              m = VK_NULL_HANDLE;
                                              return E_FAIL;
                                          },
                                          acquireError);
    FS.r_close(file);
    if (!ok)
    {
        if (acquireError.empty())
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: %s%s module or reflection failed", name, ext);
        else
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: %s%s compile failed: %s", name, ext, acquireError.c_str());
    }
    return m;
}

namespace
{
    // ---------------------------------------------------------------------
    // Vertex shaders: four families, each shared across every technique that names the same corpus .vs
    // (fluid_raycast_quad.vs alone backs five of the eight passes below).
    // ---------------------------------------------------------------------
    R5FluidVS s_vs_raydata_back, s_vs_raydata_front, s_vs_raycast_quad, s_vs_edge_detect;

    bool s_vs_tried = false;

    void fluid_compile_vs_set()
    {
        if (s_vs_tried)
            return;
        s_vs_tried = true;
        if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
            return;

        s_vs_raydata_back.load("fluid_raydata_back");
        s_vs_raydata_front.load("fluid_raydata_front");
        s_vs_raycast_quad.load("fluid_raycast_quad");
        s_vs_edge_detect.load("fluid_edge_detect");
    }

    // ---------------------------------------------------------------------
    // Geometry: dx103DFluidRenderer::CreateGridBox/CreateScreenQuad verbatim: the unit box's 8 corners and
    // 36-index triangle list, and the [-1,1] screen quad's 4 corners, drawn as a triangle strip to match
    // DrawScreenQuad.
    // ---------------------------------------------------------------------
    ID3DVertexBuffer* s_box_vb = nullptr;
    ID3DIndexBuffer* s_box_ib = nullptr;
    ref_geom s_box_geom;
    ID3DVertexBuffer* s_quad_vb = nullptr;
    ref_geom s_quad_geom;
    bool s_geom_tried = false, s_geom_ready = false;

    struct FluidVert
    {
        float x, y, z;
    };

    BOOL fluid_ensure_geom()
    {
        if (s_geom_tried)
            return s_geom_ready;
        s_geom_tried = true;

        static const FluidVert box_verts[8] = {
            {0, 0, 0},
            {0, 0, 1},
            {0, 1, 0},
            {0, 1, 1},
            {1, 0, 0},
            {1, 0, 1},
            {1, 1, 0},
            {1, 1, 1},
        };
        static const u16 box_idx[36] = {
            0,
            4,
            1,
            1,
            4,
            5,
            0,
            1,
            2,
            2,
            1,
            3,
            4,
            6,
            5,
            6,
            7,
            5,
            2,
            3,
            6,
            3,
            7,
            6,
            1,
            5,
            3,
            3,
            5,
            7,
            0,
            2,
            4,
            2,
            6,
            4,
        };
        static D3DVERTEXELEMENT9 layout[] = {
            {0, 0, D3DDECLTYPE_FLOAT3, D3DDECLMETHOD_DEFAULT, D3DDECLUSAGE_POSITION, 0},
            D3DDECL_END(),
        };

        if (FAILED(dx10BufferUtils::CreateVertexBuffer(&s_box_vb, box_verts, sizeof(box_verts))))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: box VB creation failed");
            return FALSE;
        }
        if (FAILED(dx10BufferUtils::CreateIndexBuffer(&s_box_ib, box_idx, sizeof(box_idx))))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: box IB creation failed");
            return FALSE;
        }
        s_box_geom.create(layout, s_box_vb, s_box_ib);

        static const FluidVert quad_verts[4] = {
            {-1.f, 1.f, 0.f},
            {1.f, 1.f, 0.f},
            {-1.f, -1.f, 0.f},
            {1.f, -1.f, 0.f},
        };
        if (FAILED(dx10BufferUtils::CreateVertexBuffer(&s_quad_vb, quad_verts, sizeof(quad_verts))))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: quad VB creation failed");
            return FALSE;
        }
        s_quad_geom.create(layout, s_quad_vb, nullptr);

        s_geom_ready = (bool)s_box_geom && (bool)s_quad_geom;
        if (!s_geom_ready)
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: geometry creation failed");
        return s_geom_ready;
    }

    // ---------------------------------------------------------------------
    // Render targets: dx103DFluidRenderer::CreateRayDataResources/CalculateRenderTextureSize verbatim.
    // rayDataTex stays NATIVE resolution; the other three cap at 3*sqrt(3)*maxGridDim on the long axis with
    // aspect preserved. At any ordinary screen size that is a large downsample, so the formula is kept
    // exact rather than approximated.
    // ---------------------------------------------------------------------
    ref_rt s_rt_raydata, s_rt_raydata_small, s_rt_raycast, s_rt_edge;
    u32 s_rt_w = 0, s_rt_h = 0, s_small_w = 0, s_small_h = 0;

    bool fluid_targets_ok()
    {
        return r5_rt_has_image(s_rt_raydata) && r5_rt_has_image(s_rt_raydata_small) && r5_rt_has_image(s_rt_raycast) &&
               r5_rt_has_image(s_rt_edge);
    }

    //	A set that failed is kept until the size changes or the device resets, so a full memory heap is asked once and
    //	the error is logged once.
    void fluid_ensure_targets(u32 w, u32 h)
    {
        if (s_rt_w == w && s_rt_h == h)
            return;
        s_rt_w = w;
        s_rt_h = h;

        const int max_projected_side = int(3.0 * _sqrt(3.0) * double(R5_FLUID_DIMF));
        const int max_screen_dim = _max(int(w), int(h));
        u32 small_w, small_h;
        if (max_screen_dim > max_projected_side)
        {
            const float aspect = float(w) / float(h);
            if (h > w)
            {
                small_h = u32(max_projected_side);
                small_w = u32(aspect * float(max_projected_side));
            }
            else
            {
                small_w = u32(max_projected_side);
                small_h = u32((1.f / aspect) * float(max_projected_side));
            }
        }
        else
        {
            small_w = w;
            small_h = h;
        }
        s_small_w = _max(small_w, 1u);
        s_small_h = _max(small_h, 1u);

        //	_CreateRT answers a name that is still registered with the existing target whatever extent is
        //	asked for, so a resize has to drop the old ones first or it keeps rendering at the previous
        //	size.
        s_rt_raydata.destroy();
        s_rt_raydata_small.destroy();
        s_rt_raycast.destroy();
        s_rt_edge.destroy();

        s_rt_raydata.create("$user$fluid_raydata", w, h, D3DFMT_A32B32G32R32F);
        s_rt_raydata_small.create("$user$fluid_raydata_small", s_small_w, s_small_h, D3DFMT_A32B32G32R32F);
        s_rt_raycast.create("$user$fluid_raycast", s_small_w, s_small_h, D3DFMT_A32B32G32R32F);
        s_rt_edge.create("$user$fluid_edge", s_small_w, s_small_h, D3DFMT_R32F);
        if (!fluid_targets_ok())
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: raycast render target creation failed");
    }

    // ---------------------------------------------------------------------
    // Jitter texture: dx103DFluidRenderer::CreateJitterTexture verbatim: 256x256 R8_UNORM, every texel an
    // independent uniform random byte (a plain per-texel `rand()/RAND_MAX*256`, no poisson-disc separation
    // as in the SSAO jitter generator).
    // ---------------------------------------------------------------------
    ref_texture s_jitter;
    bool s_jitter_tried = false;

    BOOL fluid_ensure_jitter()
    {
        if (s_jitter_tried)
            return (bool)s_jitter;
        s_jitter_tried = true;

        const u32 size = 256;
        xr_vector<u8> data(size * size);
        for (u32 i = 0; i < size * size; ++i)
            data[i] = u8(::Random.randI(0, 256));
        const void* mips[1] = {data.data()};
        VkImage img = TexturesVK.Create2D("$user$fluid_jitter", size, size, VK_FORMAT_R8_UNORM, 1, mips);
        if (VK_NULL_HANDLE == img)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: jitter texture creation failed");
            return FALSE;
        }
        s_jitter.create("$user$fluid_jitter");
        s_jitter->surface_set((ID3DBaseTexture*)img);
        TexturesVK.Release(img);
        return TRUE;
    }

    // Fire-only LUT, the "internal\internal_firetransferfunction" texture CBlender_fluid_raycast binds,
    // loaded lazily through the standard by-name resource path (resptrcode_texture::create ->
    // DEV->_CreateTexture) the first time any Fire-type volume draws; never touched by a Fog-only level.
    ref_texture s_fire_lut;
    bool s_fire_lut_tried = false;

    ref_texture fluid_fire_lut()
    {
        if (!s_fire_lut_tried)
        {
            s_fire_lut_tried = true;
            s_fire_lut.create("internal\\internal_firetransferfunction");
        }
        return s_fire_lut;
    }

    // ---------------------------------------------------------------------
    // One compiled technique: PS plus the VS/PS reflected tables merged via R_constant_table::merge (the
    // merge a blender-driven ShaderElement's table performs across its stages), so ONE
    // RCache.set_Constants/set_c sequence reaches both stages' cbuffer blocks, plus the baked render state
    // and a reusable texture list.
    // ---------------------------------------------------------------------
    struct FluidTech
    {
        bool tried = false, ready = false;
        VkShaderModule ps = VK_NULL_HANDLE;
        R_constant_table ps_table;
        R_constant_table combined;
        vkState* state = nullptr;
        STextureList* tex = nullptr;
    };

    FluidTech s_t_raydata_back, s_t_raydata_front, s_t_raydatacopy, s_t_edge;
    FluidTech s_t_raycast_fog, s_t_raycast_fire, s_t_raycastcopy_fog, s_t_raycastcopy_fire;

    //	dst_alpha exists because ONE technique (raydata_front) needs R4's per-channel split: DESTBLEND=ZERO
    //	for color but DESTBLENDALPHA=ONE. R4's r_Pass starts ONE/ONE and patches DEST COLOR only to ZERO, so
    //	alpha keeps ONE and REVSUBTRACT there yields dst-src, the back-minus-front ray interval. Every other
    //	technique passes dst_alpha == dst, the mirrored default r_Pass produces when nothing is patched.
    BOOL fluid_tech_ready(FluidTech& t, LPCSTR ps_name, R5FluidVS& vs, BOOL ztest, BOOL zwrite,
                          BOOL blend, D3DBLEND src, D3DBLEND dst, D3DBLENDOP op, D3DBLENDOP op_alpha,
                          BOOL color_write_all, D3DCULL cull, LPCSTR debug_name, D3DBLEND dst_alpha)
    {
        if (t.tried)
            return t.ready;
        t.tried = true;
        if (!vs.svs)
            return FALSE;

        VK_StageReflection ps_stage;
        t.ps = r5_fluid_corpus_compile(ps_name, ".ps", "ps_5_0", RC_dest_pixel, ps_stage, t.ps_table, debug_name);
        if (VK_NULL_HANDLE == t.ps)
            return FALSE;

        t.combined = vs.table;
        t.combined.merge(&t.ps_table);
        //	R_constant_table::merge does NOT carry the `handler` field across (r_constants.cpp), so a
        //	per-stage attach before this merge would be silently discarded for every name the PS stage
        //	contributes. Attach once, here, on the fully merged table.
        r5_attach_standard_binders(t.combined);

        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, ztest);
        code.set_RS(D3DRS_ZWRITEENABLE, zwrite);
        code.set_RS(D3DRS_STENCILENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, cull);
        code.set_RS(D3DRS_ALPHABLENDENABLE, blend);
        if (blend)
        {
            code.set_RS(D3DRS_SRCBLEND, src);
            code.set_RS(D3DRS_DESTBLEND, dst);
            code.set_RS(D3DRS_BLENDOP, op);
            code.set_RS(D3DRS_SRCBLENDALPHA, src);
            code.set_RS(D3DRS_DESTBLENDALPHA, dst_alpha);
            code.set_RS(D3DRS_BLENDOPALPHA, op_alpha);
        }
        if (!color_write_all)
            code.set_RS(D3DRS_COLORWRITEENABLE,
                        D3DCOLORWRITEENABLE_RED | D3DCOLORWRITEENABLE_GREEN | D3DCOLORWRITEENABLE_BLUE);

        r5_fluid_set_samplers(code, t.combined);

        t.state = vkState::Create(code);
        t.tex = xr_new<STextureList>();
        t.ready = (t.state != nullptr);
        if (!t.ready)
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK fluid: %s state creation failed", debug_name);
        return t.ready;
    }

    struct FluidBind
    {
        LPCSTR name;
        ref_texture tex;
    };

    // Fixed capacity, so a pass's name/texture list lives on the stack: the widest pass (the fire raycast
    // copy) binds six. The initializer_list constructor lets fluid_bind(t, {{"a", x}}) stay a one-line call.
    struct FluidBinds
    {
        static constexpr u32 kCapacity = 6;
        FluidBind e[kCapacity];
        u32 n = 0;

        FluidBinds() = default;
        FluidBinds(std::initializer_list<FluidBind> list)
        {
            for (const FluidBind& b : list)
                add(b.name, b.tex);
        }
        void add(LPCSTR name, const ref_texture& tex)
        {
            VERIFY(n < kCapacity);
            e[n].name = name;
            e[n].tex = tex;
            ++n;
        }
    };

    void fluid_bind(FluidTech& t, const FluidBinds& binds)
    {
        t.tex->clear();
        for (u32 i = 0; i < binds.n; ++i)
        {
            const R_constant* c = t.combined.get(binds.e[i].name);
            if (c)
                t.tex->push_back(std::make_pair(u32(c->samp.index), binds.e[i].tex));
        }
    }

    // World-space bounds of the volume's authored unit cube ([-0.5,-0.5,-0.5]..[0.5,0.5,0.5]) transformed
    // by the volume's own placement, via Fbox::modify(box, matrix) over its 8 corners. out_radius is a true
    // bounding-sphere radius, used by this feature's own frustum cull; out_half_extent is the per-axis
    // half-size dx10's CalculateLighting reduces via _max(x,y,z) for its light-falloff range test. They stay
    // separate because a true sphere radius would systematically overshoot that range test relative to
    // dx10's per-axis formula.
    void fluid_world_bounds(const Fmatrix& transform, Fvector& out_center, float& out_radius, Fvector& out_half_extent)
    {
        Fbox local;
        local.min.set(-0.5f, -0.5f, -0.5f);
        local.max.set(0.5f, 0.5f, 0.5f);
        Fbox world;
        world.invalidate();
        world.modify(local, transform);
        world.getcenter(out_center);
        out_radius = world.getradius();
        world.getradius(out_half_extent);
    }

    // PrepareCBuffer, re-derived onto Fmatrix's own convention: "mul(A,B) means transformation B, followed
    // by A", the REVERSE of D3DX's row-vector operator* left-to-right reading, so every operand pair below
    // is swapped relative to the D3DX source. No D3DXMatrixInverse equivalent is used: Fmatrix::invert() is
    // a 4x3 AFFINE inverse only, invalid on anything carrying the projection matrix's non-affine terms.
    // Every matrix inverted here IS affine (grid_matrix is a pure translate, volume.transform carries no
    // projection, and View has none), so Fmatrix::invert() is exact for each. The one non-affine inverse
    // needed, View*Projection's, reuses Device.mInvFullTransform, the general inverse the engine already
    // recomputes every frame.
    void fluid_prepare_render_config(const R5FluidVolume& volume, Fmatrix& out_wvp, Fmatrix& out_inv_wvp,
                                     float& out_grid_scale, Fvector4& out_eye_on_grid)
    {
        // m_gridMatrix is translate(-0.5) * scale(dim/maxDim per axis). This grid is a DIM=70 cube on every
        // axis (R5_FLUID_DIM), so the scale collapses to identity: a pure recenter.
        Fmatrix grid_matrix;
        grid_matrix.translate(-0.5f, -0.5f, -0.5f);

        // combined_affine: grid_matrix applied first, then the volume's own world placement (dx10's
        // "m_gridMatrix * gridWorld" chain). Fully affine.
        Fmatrix combined_affine;
        combined_affine.mul(volume.transform, grid_matrix);

        // WorldViewProjection: combined_affine applied first, then the camera's own View*Projection
        // (Device.mFullTransform), the same View-then-Projection chain dx10's WorldView*Projection composes.
        out_wvp.mul(Device.mFullTransform, combined_affine);

        // InvWorldViewProjection: undo mFullTransform first, then undo combined_affine (the reverse chain).
        Fmatrix inv_combined;
        inv_combined.invert(combined_affine);
        out_inv_wvp.mul(inv_combined, Device.mInvFullTransform);

        // gridScaleFactor: the WorldView matrix's X-axis row length, measured BEFORE the grid-matrix
        // recenter, as dx10 measures it. A pure translation cannot change that row's length, so the ordering
        // is inert here; it is kept to match dx10.
        Fmatrix world_view;
        world_view.mul(Device.mView, volume.transform);
        out_grid_scale = world_view.i.magnitude();

        // eyeOnGrid: the origin transformed by the FULL WorldView's own inverse, using WorldView AFTER the
        // grid-matrix recenter. WorldView carries no projection, so it stays affine end to end; transforming
        // the origin through any row-vector matrix yields that matrix's translation row, so this reads .c
        // directly rather than calling a general point-transform.
        Fmatrix world_view_full;
        world_view_full.mul(Device.mView, combined_affine);
        Fmatrix world_view_full_inv;
        world_view_full_inv.invert(world_view_full);
        out_eye_on_grid.set(world_view_full_inv.c.x, world_view_full_inv.c.y, world_view_full_inv.c.z, 1.f);
    }

    // CalculateLighting, R5-native: walks RImplementation.v_all_lights, the vector
    // CRenderTarget::phase_accumulate walks (every light that could reach the screen this frame is in it).
    // dx10 queries g_SpatialSpace for STYPE_LIGHTSOURCE, but lights register in g_SpatialSpaceLights, so its
    // fog gets no lamp light at all; here lamps do light it, as that code intends. dx10 skips
    // `pLight->flags.bStatic` lights, since baked-lightmap fixtures would double-count; CLight_R5 carries no
    // per-instance static flag, but v_static_feed (r5.h) is exactly the identity set of v_all_lights entries
    // that are static (the r2_allow_r1_lights bridge, UpdateStaticLightFeed), so membership in it is the
    // skip test. Without it, enabling the bridge would double-light fog.
    void fluid_calculate_lighting(const R5FluidVolume& volume, const Fvector& center, const Fvector& half_extent,
                                  Fvector4& out_diffuse)
    {
        if (!g_pGamePersistent || !g_pGamePersistent->Environment().CurrentEnv)
        {
            out_diffuse.set(1.f, 1.f, 1.f, 1.f);
            return;
        }
        CEnvDescriptor& E = *g_pGamePersistent->Environment().CurrentEnv;

        Fvector4 hemi = E.hemi_color;
        hemi.mul(volume.settings.hemi);
        Fvector light;
        light.set(hemi.x, hemi.y, hemi.z);
        light.add(E.ambient);

        const float max_extent = _max(half_extent.x, _max(half_extent.y, half_extent.z));
        for (CLight_R5* L : RImplementation.v_all_lights)
        {
            //	A switched-off light stays in v_all_lights.
            if (!L || !L->get_active())
                continue;
            bool is_static_feed = false;
            for (CLight_R5* S : RImplementation.v_static_feed)
            {
                if (S == L)
                {
                    is_static_feed = true;
                    break;
                }
            }
            if (is_static_feed)
                continue;

            const float d = L->get_world_position().distance_to(center);
            const float range = L->get_range();
            const float r = range + max_extent;
            if (d >= r)
                continue;

            const Fcolor& c = L->get_color();
            Fvector intensity;
            intensity.set(c.r, c.g, c.b);
            const float a = clampr(1.f - d / (range + EPS), 0.f, 1.f) * 2.f;
            intensity.mul(a);
            light.add(intensity);
        }

        out_diffuse.set(light.x, light.y, light.z, 1.f);
    }

    // SectorVisitor for the per-frame fluid sector walk. Reachability is read back from
    // s_fluid_sector_frustums, so the visit callback itself has nothing to record.
    struct FluidSectorCollector
    {
        void on_sector(CSector_R5*)
        {
        }
    };

    // Reached-sector table of the fluid walk, reused every frame so the walk allocates nothing. The camera
    // walk's m_camera_sector_frustums cannot stand in for it: that walk runs with TQ_HOM|TQ_SSA|TQ_FADE and
    // drops portals the fluid query (no options, like R4's) still recurses through.
    R5_SectorFrustums s_fluid_sector_frustums;
} // namespace

namespace
{
    // Per-frame cache for r5_fluid_visible() (r5_fluid.h), shared between the sim loop (CRender::Render in
    // r5_scene.cpp, ahead of the draws in frame order) and r5_fluid_sorted(), so both gate on an
    // identical per-volume answer without walking TraverseSectors twice a frame. Keyed on Device.dwFrame.
    u32 s_visible_frame = ~0u;
    xr_vector<u8> s_visible_flags; // index-aligned with r5_fluid_volumes()
    u32 s_visible_count = 0;
    u32 s_culled_count = 0;

    // R4's reached-by-visible-walk test, R5-native: world-space bounding sphere vs RImplementation.ViewBase,
    // AND volume.sector_id reachable from RImplementation.pLastSector this frame (TraverseSectors). Shared
    // by the sim loop and the draws (see r5_fluid_visible in r5_fluid.h for the R4 semantics).
    void fluid_recompute_visibility()
    {
        const xr_vector<R5FluidVolume>& volumes = r5_fluid_volumes();
        s_visible_flags.assign(volumes.size(), 0);
        s_visible_count = 0;
        s_culled_count = 0;

        // Sector reachability, gathered ONCE per frame (r5_gather_casters in r5_smap_static.cpp is the per-LIGHT
        // analogue of this TraverseSectors call shape; this one is per camera, since fluid volumes have no
        // light-specific frustum).
        const bool have_sectors = RImplementation.pLastSector != nullptr;
        if (have_sectors)
        {
            s_fluid_sector_frustums.reset(RImplementation.m_sectors.size());
            FluidSectorCollector collector;
            TraverseSectors(RImplementation.pLastSector, RImplementation.ViewBase, Device.vCameraPosition,
                            Device.mFullTransform, xr_make_delegate(&collector, &FluidSectorCollector::on_sector),
                            nullptr, 0, nullptr, &s_fluid_sector_frustums);
        }

        for (u32 vi = 0, vn = u32(volumes.size()); vi < vn; ++vi)
        {
            const R5FluidVolume& volume = volumes[vi];

            Fvector center, half_extent;
            float radius;
            fluid_world_bounds(volume.transform, center, radius, half_extent);

            bool visible = false;
            u32 mask = 0xff;
            if (RImplementation.ViewBase.testSphere(center, radius, mask))
                visible = have_sectors && volume.sector_id >= 0 && s_fluid_sector_frustums.is_reached(u32(volume.sector_id));

            s_visible_flags[vi] = visible ? 1 : 0;
            visible ? ++s_visible_count : ++s_culled_count;
        }

        s_visible_frame = Device.dwFrame;

        // Extends the load-time "VK fluid:" census (r5_fluid_load above) with this frame's gate result, so
        // with -dxdebug an operator sees both the level's static volume list and which volumes are being
        // simulated/drawn versus culled. Both sites are Stats/DedicatedOnly.
        if (RenderDebug::Enabled())
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK fluid: %u visible, %u culled this frame", s_visible_count, s_culled_count);
    }
} // namespace

bool r5_fluid_visible(u32 index)
{
    if (s_visible_frame != Device.dwFrame)
        fluid_recompute_visibility();
    return index < s_visible_flags.size() && s_visible_flags[index] != 0;
}

namespace
{
    //	FireLUT capture gate. The census counts the volumetric draws that reach the raycast/composite pair in a
    //	frame, split by simulation type, and records whether the fire transfer function reached the descriptor
    //	set: the load-time "VK fluid: %u volumes" line proves only that a level declares fluid volumes, and the
    //	texture existing in the archive proves less.
    struct FluidCensus
    {
        u32 fire_draws = 0;
        u32 fog_draws = 0;
        bool lut_declared = false;
        bool lut_loaded = false;
    };
    FluidCensus s_census; // the draws since the last r5_fluid_sorted()

    //	On-change only, rate-limited to 1 Hz: a level with a steady fire volume says this once, and a level that
    //	never draws fire reports fire_draws=0 rather than staying silent.
    void fluid_report_census()
    {
        static u32 s_fire_draws = u32(-1);
        static u32 s_fog_draws = u32(-1);
        static int s_lut_declared = -1;
        static int s_lut_loaded = -1;
        static u32 s_fire_last = 0;
        const bool changed = s_census.fire_draws != s_fire_draws || s_census.fog_draws != s_fog_draws ||
                             int(s_census.lut_declared) != s_lut_declared || int(s_census.lut_loaded) != s_lut_loaded;
        if (changed && RenderDebug::Throttled(s_fire_last, 1000))
        {
            s_fire_draws = s_census.fire_draws;
            s_fog_draws = s_census.fog_draws;
            s_lut_declared = int(s_census.lut_declared);
            s_lut_loaded = int(s_census.lut_loaded);
            RendererLog(ELogCategory::Stats, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK fluid fire: fire_draws=%u fog_draws=%u lut=\"%s\" lut_declared=%d"
                        " lut_loaded=%d raycast_ps=\"%s\" composite_ps=\"%s\"",
                        s_census.fire_draws, s_census.fog_draws, "internal\\internal_firetransferfunction",
                        s_census.lut_declared ? 1 : 0, s_census.lut_loaded ? 1 : 0,
                        s_census.fire_draws ? "fluid_raycast_quad_fire" : "fluid_raycast_quad",
                        s_census.fire_draws ? "fluid_raycastcopy_quad_fire" : "fluid_raycastcopy_quad");
        }
    }
} // namespace

void r5_fluid_sorted(xr_vector<R5FluidDraw>& out)
{
    out.clear();
    if (!RImplementation.o.volumetricfog)
        return;
    const xr_vector<R5FluidVolume>& volumes = r5_fluid_volumes();
    if (volumes.empty())
        return;
    if (RenderDebug::Enabled())
        fluid_report_census();
    s_census = {};

    for (u32 vi = 0, vn = u32(volumes.size()); vi < vn; ++vi)
    {
        if (!r5_fluid_visible(vi))
            continue;
        Fvector center, half_extent;
        float radius;
        fluid_world_bounds(volumes[vi].transform, center, radius, half_extent);
        out.push_back({center.distance_to_sqr(Device.vCameraPosition), vi});
    }
    std::sort(out.begin(), out.end(),
              [](const R5FluidDraw& a, const R5FluidDraw& b)
              {
                  return a.dist_sq > b.dist_sq;
              });
}

void r5_fluid_draw(u32 index)
{
    if (!RImplementation.Target || !RImplementation.Target->rt_Position)
        return;
    ID3DRenderTargetView* const target = RCache.get_RT(0);
    const R5FluidVolume& volume = r5_fluid_volumes()[index];
    ref_texture color_tex;
    if (!r5_fluid_sim_view(index, color_tex))
        return;

    if (!fluid_ensure_geom())
        return;
    fluid_compile_vs_set();
    if (!s_vs_raydata_back.svs || !s_vs_raydata_front.svs || !s_vs_raycast_quad.svs || !s_vs_edge_detect.svs)
        return;
    if (!fluid_ensure_jitter())
        return;

    const u32 w = Device.dwWidth, h = Device.dwHeight;
    fluid_ensure_targets(w, h);
    if (!fluid_targets_ok())
        return;

    ref_texture scene_depth = RImplementation.Target->rt_Position->pTexture;
    const float far_plane = (g_pGamePersistent && g_pGamePersistent->Environment().CurrentEnv)
                                ? g_pGamePersistent->Environment().CurrentEnv->far_plane
                                : 400.f;

    Fvector center, half_extent;
    float radius;
    fluid_world_bounds(volume.transform, center, radius, half_extent);

    const bool is_fire = (R5FluidSettings::Fire == volume.settings.sim_type);
    FluidTech& t_cast = is_fire ? s_t_raycast_fire : s_t_raycast_fog;
    FluidTech& t_copy = is_fire ? s_t_raycastcopy_fire : s_t_raycastcopy_fog;

    // CBlender_fluid_raydata::Compile case 0/1: back faces opaque (no blend, cull CW; dx10's own
    // "Front" comment, kept literal). Front faces subtractive with the PER-CHANNEL split R4's comment
    // spells out ("One Zero for color / One One for alpha, so patch dest color"): color ONE/ZERO, alpha
    // ONE/ONE, BOTH ops REVSUBTRACT. Alpha MUST keep dst_alpha == ONE: it carries the dst-src
    // back-minus-front ray interval, and a ZERO there degrades it to -src.
    if (!fluid_tech_ready(s_t_raydata_back, "fluid_raydata_back", s_vs_raydata_back,
                          FALSE, FALSE, FALSE, D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_ADD, D3DBLENDOP_ADD, TRUE,
                          D3DCULL_CW, "r5_fluid_raydata_back", D3DBLEND_ZERO))
        return;
    if (!fluid_tech_ready(s_t_raydata_front, "fluid_raydata_front", s_vs_raydata_front,
                          FALSE, FALSE, TRUE, D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_REVSUBTRACT,
                          D3DBLENDOP_REVSUBTRACT, TRUE, D3DCULL_CCW, "r5_fluid_raydata_front", D3DBLEND_ONE))
        return;
    // CBlender_fluid_raydata::Compile case 2: downsample, no blend,
    // cull CCW.
    if (!fluid_tech_ready(s_t_raydatacopy, "fluid_raydatacopy_quad", s_vs_raycast_quad,
                          FALSE, FALSE, FALSE, D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_ADD, D3DBLENDOP_ADD, TRUE,
                          D3DCULL_CCW, "r5_fluid_raydatacopy", D3DBLEND_ZERO))
        return;
    // CBlender_fluid_raycast::Compile case 0: edge detect, no blend,
    // cull NONE.
    if (!fluid_tech_ready(s_t_edge, "fluid_edge_detect", s_vs_edge_detect, FALSE, FALSE,
                          FALSE, D3DBLEND_ONE, D3DBLEND_ZERO, D3DBLENDOP_ADD, D3DBLENDOP_ADD, TRUE, D3DCULL_NONE,
                          "r5_fluid_edge_detect", D3DBLEND_ZERO))
        return;
    // CBlender_fluid_raycast::Compile case 1/3: the raw raycast into
    // its own offscreen target, no blend, cull CCW.
    if (!fluid_tech_ready(t_cast, is_fire ? "fluid_raycast_quad_fire" : "fluid_raycast_quad", s_vs_raycast_quad,
                          FALSE, FALSE, FALSE, D3DBLEND_ONE, D3DBLEND_ZERO,
                          D3DBLENDOP_ADD, D3DBLENDOP_ADD, TRUE, D3DCULL_CCW,
                          is_fire ? "r5_fluid_raycast_fire" : "r5_fluid_raycast_fog", D3DBLEND_ZERO))
        return;
    // CBlender_fluid_raycast::Compile case 2/4: the scene composite, SRCALPHA/INVSRCALPHA, ztest and
    // zwrite both false, colour write RGB only, cull CCW. dx10 reattaches the real depth buffer here
    // only to keep its RT group valid and never tests against it, so this pass binds no depth at all.
    if (!fluid_tech_ready(t_copy, is_fire ? "fluid_raycastcopy_quad_fire" : "fluid_raycastcopy_quad",
                          s_vs_raycast_quad, FALSE, FALSE, TRUE, D3DBLEND_SRCALPHA,
                          D3DBLEND_INVSRCALPHA, D3DBLENDOP_ADD, D3DBLENDOP_ADD, FALSE, D3DCULL_CCW,
                          is_fire ? "r5_fluid_raycastcopy_fire" : "r5_fluid_raycastcopy_fog", D3DBLEND_INVSRCALPHA))
        return;

    Fmatrix wvp, inv_wvp;
    float grid_scale;
    Fvector4 eye_on_grid;
    fluid_prepare_render_config(volume, wvp, inv_wvp, grid_scale, eye_on_grid);

    Fvector4 diffuse_light;
    fluid_calculate_lighting(volume, center, half_extent, diffuse_light);

    auto push_cbuffer = [&](u32 rtw, u32 rth)
    {
        RCache.set_c("RTWidth", float(rtw));
        RCache.set_c("RTHeight", float(rth));
        RCache.set_c("DiffuseLight", diffuse_light);
        RCache.set_c("WorldViewProjection", wvp);
        RCache.set_c("InvWorldViewProjection", inv_wvp);
        RCache.set_c("ZNear", VIEWPORT_NEAR);
        RCache.set_c("ZFar", far_plane);
        RCache.set_c("gridDim", R5_FLUID_DIMF, R5_FLUID_DIMF, R5_FLUID_DIMF, 0.f);
        RCache.set_c("recGridDim", 1.f / R5_FLUID_DIMF, 1.f / R5_FLUID_DIMF, 1.f / R5_FLUID_DIMF, 0.f);
        RCache.set_c("maxGridDim", R5_FLUID_DIMF);
        RCache.set_c("gridScaleFactor", grid_scale);
        RCache.set_c("eyeOnGrid", eye_on_grid);
    };

    // --- ComputeRayData: back faces, then front faces on top --------
    r5_fluid_set_rt(s_rt_raydata->pRT);
    RenderScopeVK.ClearNextOpen("fluid raydata", 0.f);
    RCache.set_VS(s_vs_raydata_back.svs);
    RCache.set_States(s_t_raydata_back.state);
    RCache.set_PS((ID3DPixelShader*)s_t_raydata_back.ps, "r5_fluid_raydata_back");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&s_t_raydata_back.combined);
    fluid_bind(s_t_raydata_back, {{"sceneDepthTex", scene_depth}});
    RCache.set_Textures(s_t_raydata_back.tex);
    push_cbuffer(w, h);
    RCache.set_Geometry(s_box_geom);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 0, 8, 0, 12);

    r5_fluid_set_rt(s_rt_raydata->pRT);
    RCache.set_VS(s_vs_raydata_front.svs);
    RCache.set_States(s_t_raydata_front.state);
    RCache.set_PS((ID3DPixelShader*)s_t_raydata_front.ps, "r5_fluid_raydata_front");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&s_t_raydata_front.combined);
    fluid_bind(s_t_raydata_front, {{"sceneDepthTex", scene_depth}});
    RCache.set_Textures(s_t_raydata_front.tex);
    push_cbuffer(w, h);
    RCache.set_Geometry(s_box_geom);
    RCache.Render(D3DPT_TRIANGLELIST, 0, 0, 8, 0, 12);

    // --- ComputeEdgeTexture: downsample, then Sobel edge detect -----
    r5_fluid_set_rt(s_rt_raydata_small->pRT);
    RCache.set_VS(s_vs_raycast_quad.svs);
    RCache.set_States(s_t_raydatacopy.state);
    RCache.set_PS((ID3DPixelShader*)s_t_raydatacopy.ps, "r5_fluid_raydatacopy");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&s_t_raydatacopy.combined);
    fluid_bind(s_t_raydatacopy, {{"rayDataTex", s_rt_raydata->pTexture}});
    RCache.set_Textures(s_t_raydatacopy.tex);
    push_cbuffer(s_small_w, s_small_h);
    RCache.set_Geometry(s_quad_geom);
    RCache.Render(D3DPT_TRIANGLESTRIP, 0, 2);

    r5_fluid_set_rt(s_rt_edge->pRT);
    RCache.set_VS(s_vs_edge_detect.svs);
    RCache.set_States(s_t_edge.state);
    RCache.set_PS((ID3DPixelShader*)s_t_edge.ps, "r5_fluid_edge_detect");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&s_t_edge.combined);
    fluid_bind(s_t_edge, {{"rayDataTexSmall", s_rt_raydata_small->pTexture}});
    RCache.set_Textures(s_t_edge.tex);
    push_cbuffer(s_small_w, s_small_h);
    RCache.set_Geometry(s_quad_geom);
    RCache.Render(D3DPT_TRIANGLESTRIP, 0, 2);

    // --- Draw: raycast into the offscreen target, then composite ----
    FluidBinds binds = {
        {"rayDataTex", s_rt_raydata->pTexture},
        {"colorTex", color_tex},
        {"jitterTex", s_jitter},
    };
    ref_texture fire_lut;
    if (is_fire)
    {
        //	fluid_bind drops any name the compiled raycast shader does not declare, so "declared" is the
        //	reflection answer and "loaded" is the live image behind the ref_texture. Both must hold for
        //	the descriptor to carry the real transfer function; otherwise the fire raycast samples the
        //	registry stand-in.
        fire_lut = fluid_fire_lut();
        binds.add("fireTransferFunction", fire_lut);
        s_census.lut_declared = t_cast.combined.get("fireTransferFunction") != nullptr;
        ++s_census.fire_draws;
    }
    else
        ++s_census.fog_draws;

    r5_fluid_set_rt(s_rt_raycast->pRT);
    RenderScopeVK.ClearNextOpen("fluid raycast", 0.f);
    RCache.set_VS(s_vs_raycast_quad.svs);
    RCache.set_States(t_cast.state);
    RCache.set_PS((ID3DPixelShader*)t_cast.ps, is_fire ? "r5_fluid_raycast_fire" : "r5_fluid_raycast_fog");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&t_cast.combined);
    fluid_bind(t_cast, binds);
    RCache.set_Textures(t_cast.tex);
    push_cbuffer(s_small_w, s_small_h);
    RCache.set_Geometry(s_quad_geom);
    RCache.Render(D3DPT_TRIANGLESTRIP, 0, 2);
    if (is_fire)
        s_census.lut_loaded = fire_lut && fire_lut->surface_get_raw() != nullptr;

    //	The copy pass reads everything the raycast did plus its two results.
    binds.add("rayCastTex", s_rt_raycast->pTexture);
    binds.add("edgeTex", s_rt_edge->pTexture);

    r5_fluid_set_rt(target);
    RCache.set_VS(s_vs_raycast_quad.svs);
    RCache.set_States(t_copy.state);
    RCache.set_PS((ID3DPixelShader*)t_copy.ps, is_fire ? "r5_fluid_raycastcopy_fire" : "r5_fluid_raycastcopy_fog");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&t_copy.combined);
    fluid_bind(t_copy, binds);
    RCache.set_Textures(t_copy.tex);
    push_cbuffer(w, h);
    RCache.set_Geometry(s_quad_geom);
    RCache.Render(D3DPT_TRIANGLESTRIP, 0, 2);
}

void r5_fluid_draw_shutdown()
{
    // Process-lifetime device objects. r5_fluid_sim_shutdown() calls this directly (see r5_fluid.h for why
    // it has no CRenderTarget::Destroy() call site of its own).
    FluidTech* const techs[] = {
        &s_t_raydata_back,
        &s_t_raydata_front,
        &s_t_raydatacopy,
        &s_t_edge,
        &s_t_raycast_fog,
        &s_t_raycast_fire,
        &s_t_raycastcopy_fog,
        &s_t_raycastcopy_fire,
    };
    for (FluidTech* t : techs)
    {
        if (t->ps)
            HWVK.DestroyShaderModule(t->ps);
        t->ps = VK_NULL_HANDLE;
        t->ps_table.clear();
        t->combined.clear();
        if (t->state)
        {
            t->state->Release();
            t->state = nullptr;
        }
        xr_delete(t->tex);
        t->tried = false;
        t->ready = false;
    }

    for (R5FluidVS* vs : {&s_vs_raydata_back, &s_vs_raydata_front, &s_vs_raycast_quad, &s_vs_edge_detect})
        vs->release();
    s_vs_tried = false;

    s_box_geom.destroy();
    s_quad_geom.destroy();
    _RELEASE(s_box_vb);
    _RELEASE(s_box_ib);
    _RELEASE(s_quad_vb);
    s_geom_tried = false;
    s_geom_ready = false;

    s_rt_raydata.destroy();
    s_rt_raydata_small.destroy();
    s_rt_raycast.destroy();
    s_rt_edge.destroy();
    s_rt_w = s_rt_h = s_small_w = s_small_h = 0;

    s_jitter.destroy();
    s_jitter_tried = false;
    s_fire_lut.destroy();
    s_fire_lut_tried = false;
}
