//	r5_rendertarget_ao.cpp - screen-space passes over the G-buffer: depth downsample, ambient occlusion with its
//	noise tables, and the sun shaft chain.

#include "stdafx.h"

#include "../xrRender/dxEnvironmentRender.h"
#include "r5.h"
#include "r5_rendertarget.h"
#include "r5_console.h"
#include "r5_rt_ops.h"       // r5_open_overwrite
#include "../xrRender/FVF.h" // FVF::TL / FVF::F_TL
#include "../xrRenderVK/vkShaderCompiler.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkConstantTable.h" // VK_StageReflection
#include "../xrRenderVK/vkRenderTarget.h"
#include "../xrRenderVK/vkState.h"
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderPC_R4/r2_types.h"
#include "r5_engine_interface.h" // r5_build_shader_defines
#include "r5_corpus_shader.h"
#include "r5_clamp.h" // r5_clamp_finite - NaN-safe scale clamps (AO / IL / SSR build)
#include "r5_rendertarget_accum_internal.h"

//	R4's whole noise table, not just the slot the stock body samples: R4 binds jitter0..jitter4
//	and jitterMipped into every element that asks for jitter, so all must be supplied or an
//	override reaching for another slot reads a stand-in. The bind step takes whatever the
//	reflection asks for. The last index is the HBAO direction/distance texture, with a different
//	format and fill from the first four.
static ref_texture g_ssao_jitter[TEX_jitter_count];
static ref_texture g_ssao_jitter_mipped;

//	Ambient-occlusion statics. ssao_init compiles the mounted bodies, builds the persistent
//	STextureList and the vkState; it is called lazily from phase_ssao on the first frame that asks
//	for it and is idempotent. The jitter noise is generated procedurally, as R4 builds its jitter
//	textures at device creation.

//	One list per exposure-pool parity: the mounted vertex stage reads s_tonemap itself, so the
//	resource set differs between the two pool entries, and set_Textures rebinds on list POINTER
//	identity (mutating one list in place would leave the second parity sampling the first's
//	exposure). The mounted vertex shader has its own pool slot: the vertex reflection MUST land in
//	this pass's table, so no module is shared with another pass even when both compile the same file.
static R5Pass<STextureList* [2]> g_ssao;
static BOOL g_ssao_jitter_ready = FALSE;
//	HDAO-ultra's compute variant: a compute pipeline and compute-stage reflection cannot share a
//	module, table or resource list with the pixel statics above, so it owns its own.
static VkShaderModule g_ssao_cs = VK_NULL_HANDLE;
static STextureList* g_ssao_cs_tex = nullptr;
static R_constant_table g_ssao_cs_table;

//	The noise tables and the compute AO variant, from r5_accum_release_lights.
void r5_ssao_release()
{
    for (ref_texture& t : g_ssao_jitter)
        t = 0;
    g_ssao_jitter_mipped = 0;
    g_ssao_jitter_ready = FALSE;
    r5_destroy_module(g_ssao_cs);
    g_ssao_cs_table.clear();
    xr_delete(g_ssao_cs_tex);
}

//	R4's depth-downsample element: one mounted vertex body and one mounted pixel body reflected
//	into a single table, with its own state and pool slot. Nothing is shared with the AO statics
//	above: a different element has a different reflection, and a shared table would give one pass
//	the other's register assignment.
//	One list per exposure-pool parity, for the reason the AO pass keeps two (the mounted vertex
//	stage reads the exposure texture itself).
static R5Pass<STextureList* [2]> g_halfdepth;

//	Builds R4's noise table under R4's registry aliases, so a mounted body asking for any jitter
//	slot gets R4's content rather than a stand-in.
//	 - jitter 0 .. TEX_jitter_count-2: TEX_jitter square, R8G8B8A8_SNORM. One rejection-sampled set
//	   per TEXEL supplies one channel-pair quad to EVERY one of these textures at that texel, which
//	   decorrelates the slots instead of making them shifted copies.
//	 - jitter TEX_jitter_count-1: TEX_jitter square, R32G32B32A32_SFLOAT, (cos a, sin a, dist, 0)
//	   with the angle quantised into the current quality's direction count (the HBAO ray jitter).
//	 - jitterMipped: mip 0 identical to jitter 0, every further mip a POINT decimation of it (the
//	   consumer wants raw sample pairs at a coarser stride; averaging would destroy the separation
//	   the rejection sampler paid for).
//	Idempotent once it has succeeded; a failure leaves the textures published so far registered,
//	and the next call builds the set again.
BOOL r5_ssao_jitter_ensure()
{
    if (g_ssao_jitter_ready)
        return TRUE;

    const u32 size = TEX_jitter;
    const u32 texels = size * size;
    const u32 packed_count = TEX_jitter_count - 1;

    //	Heaped: TEX_jitter_count-1 full textures will not sit on the stack.
    xr_vector<u32> packed;
    packed.resize(size_t(packed_count) * texels);
    for (u32 texel = 0; texel < texels; ++texel)
    {
        u32 quad[TEX_jitter_count - 1];
        if (!r5_generate_jitter(quad, packed_count))
        {
            static bool logged = false;
            if (!logged)
            {
                logged = true;
                RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                            "VK AO: jitter rejection sampler hit its attempt cap; accepted an unseparated sample");
            }
        }
        for (u32 it = 0; it < packed_count; ++it)
            packed[size_t(it) * texels + texel] = quad[it];
    }

    auto publish = [](ref_texture& out, LPCSTR name, u32 w, u32 h, VkFormat fmt,
                      u32 mip_count, const void* const* mips) -> BOOL
    {
        VkImage img = TexturesVK.Create2D(name, w, h, fmt, mip_count, mips);
        if (VK_NULL_HANDLE == img)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: '%s' creation failed", name);
            return FALSE;
        }
        out.create(name);
        out->surface_set((ID3DBaseTexture*)img);
        TexturesVK.Release(img);
        return TRUE;
    };

    for (u32 it = 0; it < packed_count; ++it)
    {
        string_path name;
        xr_sprintf(name, sizeof(name), "%s%d", r2_jitter, it);
        const void* mips[1] = {&packed[size_t(it) * texels]};
        if (!publish(g_ssao_jitter[it], name, size, size, VK_FORMAT_R8G8B8A8_SNORM, 1, mips))
            return FALSE;
    }

    //	Direction count per quality level, which quantises the angle; levels past the highest
    //	tabulated one keep its count.
    {
        float num_dir = 1.f;
        switch (ps_r_ssao)
        {
        case 1:
            num_dir = 4.f;
            break;
        case 2:
            num_dir = 6.f;
            break;
        default:
            num_dir = 8.f;
            break;
        }
        xr_vector<Fvector4> hbao;
        hbao.resize(texels);
        for (u32 texel = 0; texel < texels; ++texel)
        {
            const float angle = 2.f * PI * ::Random.randF(0.f, 1.f) / num_dir;
            hbao[texel].set(_cos(angle), _sin(angle), ::Random.randF(0.f, 1.f), 0.f);
        }
        string_path name;
        xr_sprintf(name, sizeof(name), "%s%d", r2_jitter, packed_count);
        const void* mips[1] = {&hbao[0]};
        if (!publish(g_ssao_jitter[packed_count], name, size, size,
                     VK_FORMAT_R32G32B32A32_SFLOAT, 1, mips))
            return FALSE;
    }

    //	Full mip chain over slot 0's content, decimated by point selection.
    {
        u32 mip_count = 1;
        for (u32 d = size; d > 1; d >>= 1)
            ++mip_count;
        xr_vector<u32> chain;
        xr_vector<const void*> mips;
        size_t total = 0;
        for (u32 m = 0, d = size; m < mip_count; ++m, d = (d > 1 ? d >> 1 : 1))
            total += size_t(d) * d;
        chain.resize(total);
        mips.resize(mip_count);
        size_t at = 0;
        for (u32 m = 0, d = size; m < mip_count; ++m, d = (d > 1 ? d >> 1 : 1))
        {
            mips[m] = &chain[at];
            const u32 step = size / d;
            for (u32 y = 0; y < d; ++y)
                for (u32 x = 0; x < d; ++x)
                    chain[at + size_t(y) * d + x] = packed[size_t(y * step) * size + x * step];
            at += size_t(d) * d;
        }
        if (!publish(g_ssao_jitter_mipped, r2_jitter_mipped, size, size,
                     VK_FORMAT_R8G8B8A8_SNORM, mip_count, &mips[0]))
            return FALSE;
    }

    g_ssao_jitter_ready = TRUE;
    return TRUE;
}

//	Compiles one stage of the mounted ssao pass with the engine's option/quality define set.
//
//	One deliberate deviation: the stock corpus implements this pass's quality define only up to its
//	highest pixel-path level, while the console can select a level beyond that for the compute AO
//	family, and a body that does not implement the requested level fails to compile. So the
//	requested level is tried first (an override that implements it must win), and only a failure
//	retries at the highest level the caller names as implementable. Nothing else in the define set
//	is touched.
static BOOL r5_ssao_corpus_stage(LPCSTR name, LPCSTR ext, LPCSTR target, u32 stage,
                                 R_constant_table& table, VkShaderModule& out_module,
                                 VK_StageReflection& out_stage, u32 quality_cap)
{
    xr_vector<std::pair<shared_str, shared_str>> defines;
    r5_build_shader_defines(defines);

    //	A failed r5_corpus_shader_load leaves out_module null (it destroys a module that reflected
    //	badly), so the retry needs no cleanup.
    if (r5_corpus_shader_load(name, ext, target, stage, defines, out_module, table, out_stage))
        return TRUE;

    shared_str capped;
    {
        string32 tmp;
        xr_sprintf(tmp, sizeof(tmp), "%d", quality_cap);
        capped = tmp;
    }
    BOOL lowered = FALSE;
    for (auto& def : defines)
        if (0 == xr_strcmp(def.first.c_str(), "SSAO_QUALITY") &&
            0 != xr_strcmp(def.second.c_str(), capped.c_str()))
        {
            def.second = capped;
            lowered = TRUE;
        }
    if (!lowered)
        return FALSE;

    RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                "VK AO: %s%s does not implement SSAO_QUALITY %u - retrying at %u",
                name, ext, clampr(ps_r_ssao, 0u, 9u), quality_cap);
    return r5_corpus_shader_load(name, ext, target, stage, defines, out_module, table, out_stage) ? TRUE : FALSE;
}

BOOL CRenderTarget::ssao_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    VK_StageReflection ps_stage;
    //	Mode 2: HDAO. Ultra is the only HDAO pass this renderer runs, as the only one the corpus
    //	exposes as an entry point. Below it the AO term is computed inside the scene composite from
    //	the same define set, so there is nothing to build here.
    if (m_ssao_mode == 2)
    {
        if (!m_ssao_ultra)
        {
            RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK AO: hdao below ultra needs no pass - the composite owns the term");
            return TRUE;
        }

        //	The PLAIN define set, not the quality-capping helper: this kernel exists only at the
        //	above-3 level, and lowering the quality define would compile the write-1.0 arm instead.
        xr_vector<std::pair<shared_str, shared_str>> defines;
        r5_build_shader_defines(defines);

        VK_StageReflection cs_stage;
        if (!r5_corpus_shader_load("ssao_hdao", ".cs", "cs_5_0", RC_dest_compute, defines,
                                   g_ssao_cs, g_ssao_cs_table, cs_stage))
        {
            //	There is no raster arm under this mode (the mode-1 vertex and pixel bodies are
            //	compiled by the block below, which mode 2 never reaches), so losing the kernel costs
            //	the whole AO pass; claiming otherwise would send phase_ssao into a draw with no vertex
            //	module.
            r5_destroy_module(g_ssao_cs);
            g_ssao_cs_table.clear();
            m_ssao_ultra = FALSE;
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: mounted hdao compute unavailable - no AO pass this session");
            return FALSE;
        }

        //	The sampled G-buffer and the storage output are named by reflection, never by a guessed
        //	register. The two indices differ because a resource index carries its class; the VERIFY
        //	keeps a regression there from degrading silently into one overwritten slot.
        R_constant* Cpos = g_ssao_cs_table.get("s_position");
        R_constant* Cout = g_ssao_cs_table.get("g_ResultTexture");
        if (!Cpos || !Cout)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: hdao-ultra reflection missing '%s' - no AO pass this session",
                        !Cpos ? "s_position" : "g_ResultTexture");
            r5_destroy_module(g_ssao_cs);
            g_ssao_cs_table.clear();
            m_ssao_ultra = FALSE;
            return FALSE;
        }
        VERIFY(Cpos->samp.index != Cout->samp.index);

        g_ssao_cs_tex = xr_new<STextureList>();
        r5_bind_tex(*g_ssao_cs_tex, *Cpos, rt_Position->pTexture);
        r5_bind_tex(*g_ssao_cs_tex, *Cout, rt_ssao->pTexture);

        //	A mounted kernel gathers through the corpus point sampler, so the dispatch needs a state
        //	carrying it.
        SimulatorStates code;
        if (!r5_pp_prog_samplers(g_ssao_cs_table, code, "smp_nofilter"))
        {
            xr_delete(g_ssao_cs_tex);
            r5_destroy_module(g_ssao_cs);
            g_ssao_cs_table.clear();
            m_ssao_ultra = FALSE;
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: hdao-ultra sampler not reflected - no AO pass this session");
            return FALSE;
        }
        g_ssao.state = vkState::Create(code);

        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK AO: hdao ready (quality ultra, mounted compute)");
        return TRUE;
    }

    //	Mode 1: R4's ssao-calc element, mounted. R4 pairs the ssao-calc pixel body with the combine
    //	vertex body and feeds it R4's quad stream, so both stages are compiled from the VFS. Both
    //	reflect into ONE table: the vertex stage samples the exposure texture itself, and a merged
    //	table lets a single texture list carry both stages' bindings.
    if (!r5_ssao_jitter_ensure())
        return FALSE;

    //	The previous handle is passed back so a re-init recycles this pass's pool slot.
    g_ssao.vs = r5_corpus_vs("combine_1", "r5_ssao_vs", g_ssao.table, g_ssao.vs);
    if (!g_ssao.vs)
        return FALSE;

    if (!r5_ssao_corpus_stage("ssao_calc_nomsaa", ".ps", "ps_5_0", RC_dest_pixel, g_ssao.table,
                              g_ssao.ps, ps_stage, 3))
        return FALSE;

    //	The shared screen-space quad stream, ensured here because it names the dynamic vertex buffer,
    //	which may not be up when the render targets are created.
    if (!r5_screen_geom_ensure())
        return FALSE;

    //	R4's element state: depth test and write off, no blend, no culling. R4's element also carries
    //	a stencil test, but its ssao phase binds NO depth-stencil attachment, so it can never apply;
    //	this pass binds none either, so no stencil recipe is recorded.
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    //	Every shared-bank sampler the compiled body reflected, each at the filter/address semantics
    //	its NAME carries in the corpus. Which a body samples depends on the include closure the VFS
    //	resolved, so none is required individually, but a body that reflected no sampler at all would
    //	draw through pipeline defaults, a hard failure. smp_jitter MUST wrap: its texture tiles across
    //	the screen.
    {
        static const R5SampSpec bank[] = {
            {"smp_nofilter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
            {"smp_point", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
            {"smp_jitter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_WRAP},
            {"smp_rtlinear", D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
            {"smp_linear", D3DTEXF_LINEAR, D3DTEXF_LINEAR, D3DTADDRESS_WRAP},
        };
        //	smp_base counts as known but stays unprogrammed: R4's SSAO elements register none, so it samples through
        //	D3D11's default state there and through the equal fallback sampler here.
        u32 programmed = g_ssao.table.get("smp_base") ? 1 : 0;
        programmed += r5_prog_sampler_bank(g_ssao.table, code, bank, u32(std::size(bank)));
        //	smp_material wraps W and has its own helper: this loop sets U and V only, so leaving the
        //	name in the bank would drop the wrap R4's recorder sets.
        r5_prog_smp_material(g_ssao.table, code);
        if (!programmed && r5_table_declares_sampler(g_ssao.table))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: mounted ssao body reflected no known sampler");
            return FALSE;
        }
    }
    g_ssao.state = vkState::Create(code);
    if (!g_ssao.state)
        return FALSE;

    //	R4's resource map for this element, bound at reflected indices for names the compiled body
    //	kept. Every slot other than the G-buffer is bind-if-present: which a body reads depends on the
    //	include closure the VFS resolved, and a name this renderer cannot satisfy must cost that slot,
    //	never the pass.
    for (STextureList*& list : g_ssao.tex)
    {
        xr_delete(list);
        list = xr_new<STextureList>();
    }
    if (!rt_Position || !r5_bind_pair(g_ssao.tex, g_ssao.table, "s_position", rt_Position->pTexture))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK AO: 's_position' missing from the mounted ssao reflection");
        return FALSE;
    }
    if (rt_Color)
        r5_bind_pair(g_ssao.tex, g_ssao.table, "s_diffuse", rt_Color->pTexture);
    if (rt_Accumulator)
        r5_bind_pair(g_ssao.tex, g_ssao.table, "s_accumulator", rt_Accumulator->pTexture);
    for (u32 it = 0; it < TEX_jitter_count; ++it)
    {
        string32 jname;
        xr_sprintf(jname, sizeof(jname), "jitter%d", it);
        r5_bind_pair(g_ssao.tex, g_ssao.table, jname, g_ssao_jitter[it]);
    }
    r5_bind_pair(g_ssao.tex, g_ssao.table, "jitterMipped", g_ssao_jitter_mipped);
    //	The downsampled depth the sibling pass in this slot fills, bound when the option that creates
    //	it is on. When off, a body that reads the name lands on the unbound-slot stand-in, as R4 does
    //	in that configuration; logged once so it does not look like a missing feature.
    if (rt_half_depth)
        r5_bind_pair(g_ssao.tex, g_ssao.table, "s_half_depth", rt_half_depth->pTexture);
    else if (g_ssao.table.get("s_half_depth"))
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "VK AO: mounted ssao body reads s_half_depth but the opt-data option is "
                    "off - reads the stand-in, R4's own behaviour in this configuration");
    //	Exposure: the only slot that differs between the two lists, and a vertex-stage read. Missing
    //	metering leaves the pool's primed value instead of failing the pass.
    for (u32 parity = 0; parity < 2; ++parity)
    {
        if (rt_LUM_pool[parity])
            r5_bind_rt(*g_ssao.tex[parity], g_ssao.table, "s_tonemap", rt_LUM_pool[parity]);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK AO: ssao ready (mounted, quality %u)", ps_r_ssao);
    return TRUE;
}
//////////////////////////////////////////////////////////////////////////
//	R4's depth-downsample element, mounted whole: its own vertex body and pixel body, both
//	reflected into one table. The vertex stage is compiled FIRST because the state block and texture
//	lists below are built from that same table, and a table missing the vertex stage's names would
//	program the wrong slots.
BOOL CRenderTarget::halfdepth_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;
    if (!r5_screen_geom_ensure())
        return FALSE;

    g_halfdepth.vs = r5_corpus_vs("combine_1", "r5_half_depth_vs", g_halfdepth.table, g_halfdepth.vs);
    if (!g_halfdepth.vs)
        return FALSE;
    //	The plain corpus compile, not the AO helper, whose quality-define retry is for the AO body;
    //	this one reads no quality define.
    g_halfdepth.ps = r5_pp_corpus_compile("depth_downs", g_halfdepth.table, "r5_half_depth");
    if (VK_NULL_HANDLE == g_halfdepth.ps)
        return FALSE;

    //	R4's element state: no depth test, depth write, stencil, blend or culling. It binds no
    //	depth-stencil attachment either, so the stencil recipe is stated off rather than defaulted.
    SimulatorStates code;
    code.set_RS(D3DRS_ZENABLE, FALSE);
    code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
    code.set_RS(D3DRS_STENCILENABLE, FALSE);
    code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
    code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
    //	The two sampler names R4 registers on THIS element, no more: a wider bank would program
    //	slots the body never reflected. No jitter sampler: this element requests none.
    {
        static const R5SampSpec bank[] = {
            {"smp_nofilter", D3DTEXF_POINT, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
            {"smp_rtlinear", D3DTEXF_LINEAR, D3DTEXF_NONE, D3DTADDRESS_CLAMP},
        };
        const u32 programmed = r5_prog_sampler_bank(g_halfdepth.table, code, bank, u32(std::size(bank)));
        //	smp_material wraps W and has its own helper; it is not in the bank above because that
        //	loop sets U and V only.
        r5_prog_smp_material(g_halfdepth.table, code);
        if (!programmed && r5_table_declares_sampler(g_halfdepth.table))
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK half-depth: mounted depth_downs body reflected no known sampler");
            return FALSE;
        }
    }
    g_halfdepth.state = vkState::Create(code);
    if (!g_halfdepth.state)
        return FALSE;

    //	Two lists, one per exposure parity. This pass PRODUCES the downsampled depth, so it binds no
    //	such name itself (nor does R4's element).
    for (STextureList*& list : g_halfdepth.tex)
    {
        xr_delete(list);
        list = xr_new<STextureList>();
    }
    if (!rt_Position || !r5_bind_pair(g_halfdepth.tex, g_halfdepth.table, "s_position", rt_Position->pTexture))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK half-depth: 's_position' missing from the mounted depth_downs reflection");
        return FALSE;
    }
    //	Exposure, the one slot that differs between the two lists, and a vertex-stage read. Absent
    //	metering leaves the pool's primed value rather than failing the pass.
    for (u32 parity = 0; parity < 2; ++parity)
    {
        if (rt_LUM_pool[parity])
            r5_bind_rt(*g_halfdepth.tex[parity], g_halfdepth.table, "s_tonemap", rt_LUM_pool[parity]);
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK half-depth: ready (%ux%u)", rt_half_depth->dwWidth, rt_half_depth->dwHeight);
    return TRUE;
}

//	Fills the downsampled depth from the G-buffer. Runs at the head of the AO slot so both readers
//	(the AO body in this slot and the scene combine later in the frame) see this frame's values. The
//	target's own extent is the raster extent in this backend, so there is no viewport call: R4
//	shrinks its viewport to match a target it created at full size, while this renderer creates the
//	target at the size it means to write.
void CRenderTarget::phase_downsamp()
{
    if (!Valid() || !r5_rt_has_image(rt_half_depth))
        return;
    if (!r5_stage_ensure(m_halfdepth_ready, m_halfdepth_failed, [&]
                         {
                             return halfdepth_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                         "VK half-depth: setup failed, s_half_depth stays on the stand-in");
                         }))
        return;

    r5_set_single_RT(rt_half_depth->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("half depth begin", 0.f);

    const float hd_w = float(rt_half_depth->dwWidth);
    const float hd_h = float(rt_half_depth->dwHeight);
    const float sw = float(Device.dwWidth);
    const float sh = float(Device.dwHeight);

    RCache.set_States(g_halfdepth.state);
    RCache.set_VS(g_halfdepth.vs);
    RCache.set_PS((ID3DPixelShader*)g_halfdepth.ps, "r5_half_depth");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&g_halfdepth.table);
    RCache.set_Textures(g_halfdepth.tex[m_lum_cur ^ 1]);

    //	Uploaded by name over any standard binder the table carries (r5_attach_standard_binders).
    //	screen_res stays FULL screen even when the target is half of it: the
    //	body's tap offsets are G-buffer texel steps, not steps in this target.
    RCache.set_c("m_v2w", Device.mInvView);
    RCache.set_c("m_inv_V", Device.mInvView);
    RCache.set_c("screen_res", sw, sh, 1.f / sw, 1.f / sh);
    //	R4's binder_pos_decompress_params formula, NOT 1.f/mProject._22 (an exact sign negation; see
    //	r5_accum_set_corpus_constants).
    const float vert_tan = -1.f * tanf(deg2rad(Device.fFOV / 2.f));
    const float horz_tan = -vert_tan / Device.fASPECT;
    RCache.set_c("pos_decompression_params", horz_tan, vert_tan,
                 (2.f * horz_tan) / sw, (2.f * vert_tan) / sh);
    //	"ssfx_jitter" needs no manual upload: r5_attach_standard_binders wires the standard binder onto
    //	this table and set_Constants already dispatched it (see r5_accum_set_corpus_constants).

    //	R4's quad for this element: position xy is ALREADY clip space and zw carries the G-buffer
    //	coordinate the mounted vertex body forwards; the coordinate pair carries the noise tile, scaled
    //	by THIS target's extent over the noise texture's size. Corner order is the one the shared quad
    //	index buffer assumes. Colour is declared and unread.
    const float scale_X = hd_w / float(TEX_jitter);
    const float scale_Y = hd_h / float(TEX_jitter);
    u32 Offset = 0;
    FVF::TL* pv = (FVF::TL*)RCache.Vertex.Lock(4, r5_shared_screen_geom().stride(), Offset);
    pv->set(-1.f, 1.f, 0.f, 1.f, 0u, 0.f, scale_Y);
    pv++;
    pv->set(-1.f, -1.f, 0.f, 0.f, 0u, 0.f, 0.f);
    pv++;
    pv->set(1.f, 1.f, 1.f, 1.f, 0u, scale_X, scale_Y);
    pv++;
    pv->set(1.f, -1.f, 1.f, 0.f, 0u, scale_X, 0.f);
    pv++;
    RCache.Vertex.Unlock(4, r5_shared_screen_geom().stride());

    //	Geometry before the draw: the mounted vertex body has a real input signature and the pipeline
    //	is built against the bound declaration.
    RCache.set_Geometry(r5_shared_screen_geom());
    RCache.Render(D3DPT_TRIANGLELIST, Offset, 0, 4, 0, 2);
}

//	rt_ssao's identity: fully unoccluded. The composite samples this target as s_occ for the whole
//	session once it exists, and an existing-but-unwritten target is undefined image memory that the
//	composite's unbound-slot guard cannot answer for, so a frame that will not draw AO still owes the
//	target its 1.0. Forced open with no draw, because a clear armed and never consumed leaks into
//	whichever scope opens next.
static void r5_ssao_clear_identity(ref_rt& rt_ssao)
{
    if (!r5_rt_has_image(rt_ssao))
        return;
    r5_set_single_RT(rt_ssao->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("ssao identity", 1.0f);
    RCache.set_RT_apply();
}

//////////////////////////////////////////////////////////////////////////
//	Ambient occlusion into rt_ssao. Runs after the base pass (which completes the G-buffer) and
//	before the composite, which consumes the result; the exposure meter reads the composed image and
//	needs no ordering against this.
//
//	Layout is the scope machinery's job: opening this scope moves the G-buffer out to shader-read and
//	rt_ssao to colour attachment, and the next scope change moves rt_ssao back. The compute family
//	bypasses that and writes rt_ssao as a storage image.
//
//	Cleared to 1.0 (no occlusion), so a frame in which this does not draw still reads identity, and
//	the composite's own guard turns an unbound slot into 1.0 as well. Losing AO must cost AO, never
//	the frame.
void CRenderTarget::phase_ssao()
{
    //	The console can express an AO configuration this device cannot adopt until it restarts, and
    //	silently dropping that request is worse than refusing it loudly. The console flags are read
    //	live, not the cached shader options (frozen at engine start, so they can never disagree with
    //	themselves), and ahead of the rt_ssao early-out below, so an off-to-on request, where no
    //	target exists at all, is still caught.
    {
        const BOOL live_on = (ps_r_ssao != 0);
        const BOOL live_hdao = live_on && ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_HDAO);
        const BOOL live_hbao = live_on && !live_hdao && ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_HBAO);
        //	R4's derivation of the two gates that decide whether the classic pass runs at all, read
        //	LIVE so a console change to either is reported rather than silently deferred.
        const BOOL live_blur = live_on && ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_BLUR);
        const BOOL live_opt = live_on && !live_hdao &&
                              ps_r2_ls_flags_ext.test(R2FLAGEXT_SSAO_OPT_DATA);
        const u32 live_mode = !live_on                                ? 0
                              : live_hdao                             ? 2
                              : (live_hbao || live_opt || !live_blur) ? 0
                                                                      : 1;
        const BOOL live_ultra = (live_mode == 2) && (ps_r_ssao > 3);
        if ((live_mode != m_ssao_mode || live_ultra != m_ssao_ultra) &&
            r5_report_once("VK AO: console setting differs from the active target", 5))
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "VK AO: console AO setting no longer matches the active target - "
                        "off/on and quality/ultra apply at the next display restart; "
                        "switching between the SSAO and HDAO families needs a full engine "
                        "restart");
    }

    if (!Valid() || !r5_rt_has_image(rt_ssao))
        return;

    //	Latched both ways: a persistent failure must not recompile and reprint every frame, and a
    //	target rebuild must retry cleanly. Either way the target still owes the composite its
    //	identity (the clear below the drawing path is not reached from here).
    if (!r5_stage_ensure(m_ssao_ready, m_ssao_failed, [&]
                         {
                             return ssao_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                                         "VK AO: setup failed, ambient occlusion disabled");
                         }))
    {
        r5_ssao_clear_identity(rt_ssao);
        return;
    }

    if (m_ssao_ultra)
    {
        //	Storage-image write, not a colour attachment, so none of the attachment/clear machinery
        //	below applies. The dispatch call closes whatever rendering scope was open and owns the
        //	layout transitions; no scope or barrier code belongs here.
        RCache.set_CS((ID3D11ComputeShader*)g_ssao_cs, "r5_hdao_ultra");
        RCache.set_States(g_ssao.state);
        RCache.set_Constants(&g_ssao_cs_table);
        RCache.set_Textures(g_ssao_cs_tex);
        RCache.set_c("screen_res", float(Device.dwWidth), float(Device.dwHeight),
                     1.f / float(Device.dwWidth), 1.f / float(Device.dwHeight));
        //	One group per output tile, ceil-divided so edge tiles are covered; the kernel bounds-checks
        //	its own writes.
        const u32 gx = (Device.dwWidth + 31) / 32;
        const u32 gy = (Device.dwHeight + 31) / 32;
        RCache.Compute(gx, gy, 1);
        return;
    }

    r5_set_single_RT(rt_ssao->pRT, nullptr);
    RenderScopeVK.ClearNextOpen("ssao begin", 1.0f);

    //	The raster extent is the bound target's, not always the screen: the mounted ssao family
    //	rasterises at half the screen on each axis. The G-buffer constants below stay full-screen,
    //	the space the G-buffer is in.
    const float ao_w = float(rt_ssao->dwWidth);
    const float ao_h = float(rt_ssao->dwHeight);
    const float sw = float(Device.dwWidth);
    const float sh = float(Device.dwHeight);

    RCache.set_States(g_ssao.state);

    //	Mounted family: R4's own vertex body over R4's own quad stream.
    RCache.set_VS(g_ssao.vs);
    RCache.set_PS((ID3DPixelShader*)g_ssao.ps, "r5_ssao");
    RCache.clear_GS_HS_DS();
    RCache.set_Constants(&g_ssao.table);
    //	The finished exposure entry, not the one this frame's meter is still writing: the vertex
    //	stage samples it.
    RCache.set_Textures(g_ssao.tex[m_lum_cur ^ 1]);

    //	R4's field-of-view compensation on both kernel scalars: the tangent ratio against a fixed
    //	reference angle keeps the sampling radius the same angular size at any zoom.
    const float ref_tan = tan(deg2rad(67.5f));
    const float fov_tan = tan(deg2rad(Device.fFOV));
    RCache.set_c("ssao_noise_tile_factor", 2.0f * ref_tan / fov_tan);
    RCache.set_c("ssao_kernel_size", 150.0f * ref_tan / fov_tan);
    //	Uploaded because R4 uploads them from its AO phase. The stock body declares neither, but a
    //	body reached through the VFS may, and an upload by name is free when the name is absent.
    RCache.set_c("m_v2w", Device.mInvView);
    RCache.set_c("resolution", ao_w, ao_h, 1.f / ao_w, 1.f / ao_h);
    //	The engine-bound globals any mounted G-buffer consumer needs, uploaded by name over any standard
    //	binder the table carries. All three describe the SCREEN, not this pass's smaller raster extent: the mounted body
    //	scales its own screen-space position into G-buffer space and needs the G-buffer's units.
    RCache.set_c("m_inv_V", Device.mInvView);
    RCache.set_c("screen_res", sw, sh, 1.f / sw, 1.f / sh);
    //	R4's binder_pos_decompress_params formula (cl_pos_decompress_params), NOT 1.f/mProject._22: the
    //	two are exact negations of each other (build_projection_HAT, _matrix.h, sets _22 = +cot(fovY/2)),
    //	so the reciprocal would mirror gbd.P.xy for every AO-reconstructed pixel this pass feeds into
    //	s_occ, which combine_1.ps samples for its ambient occlusion term.
    const float vert_tan = -1.f * tanf(deg2rad(Device.fFOV / 2.f));
    const float horz_tan = -vert_tan / Device.fASPECT;
    RCache.set_c("pos_decompression_params", horz_tan, vert_tan,
                 (2.f * horz_tan) / sw, (2.f * vert_tan) / sh);
    //	"ssfx_jitter" needs no manual upload: r5_attach_standard_binders wires the standard binder onto
    //	this table and set_Constants already dispatched it (see r5_accum_set_corpus_constants).

    //	R4's quad: clip-space corners in .xy, the G-buffer texcoord in .zw, and the jitter texcoord
    //	tiled by the raster extent over the noise texture's size. Corner order is LB, LT, RB, RT, the
    //	winding the shared quad index buffer assumes. The mounted vertex body passes .xy straight to
    //	clip space apart from flipping y, so these are normalised device coordinates, not pixels.
    const float scale_X = ao_w / float(TEX_jitter);
    const float scale_Y = ao_h / float(TEX_jitter);
    u32 Offset = 0;
    FVF::TL* pv = (FVF::TL*)RCache.Vertex.Lock(4, r5_shared_screen_geom().stride(), Offset);
    pv->set(-1.f, 1.f, 0.f, 1.f, 0, 0.f, scale_Y);
    pv++;
    pv->set(-1.f, -1.f, 0.f, 0.f, 0, 0.f, 0.f);
    pv++;
    pv->set(1.f, 1.f, 1.f, 1.f, 0, scale_X, scale_Y);
    pv++;
    pv->set(1.f, -1.f, 1.f, 0.f, 0, scale_X, 0.f);
    pv++;
    RCache.Vertex.Unlock(4, r5_shared_screen_geom().stride());

    //	Geometry before the draw: the mounted vertex body has a real input signature and the pipeline
    //	is built against the bound declaration.
    RCache.set_Geometry(r5_shared_screen_geom());
    RCache.Render(D3DPT_TRIANGLELIST, Offset, 0, 4, 0, 2);
}

//	Sun shafts: R4's screen-space chain (rendertarget_phase_sunshafts.cpp plus
//	ogse_sunshafts_{mask,blur,final}.ps). Five fullscreen passes: a sky mask, three radial blurs that
//	ping-pong the pair, and one blend into the LDR scene. The mask and the blurs take their formula
//	from the MOUNTED corpus (r3\ogse_sunshafts_mask.ps, r3\ogse_sunshafts_blur.ps), compiled through
//	the shared pp_stage_init/r5_pp_corpus_compile route every post-process stage in this file uses.
//	Both are fullscreen by construction: their PS entry takes v2p_ssss, R5's fullscreen VSOut with
//	the members in the other order (the layout identity pp_stage_init relies on for p_screen).
//	Neither reads a G-buffer channel whose R5 packing differs from R4's (the mask reads rt_Position.z
//	only, and sky there keeps its cleared z = 0, the input is_not_sky's `step(SKY_EPS, depth)`
//	expects), and neither samples the target it writes. Consequences: the blur's iteration count
//	rides the SUN_SHAFTS_QUALITY compile define (25/35/45/55) rather than an R5 constant, so
//	retuning r2_sun_shafts re-keys the shader cache (as every corpus quality option does); and
//	SS_LENGTH, FARPLANE, SKY_EPS and the is_not_sky/normalize_depth helpers come from whichever
//	anomaly_shaders.h / common_defines.h / common_functions.h the mod stack resolves.
//	The final blend takes its formula from the mounted corpus too, on the same route. That body
//	SAMPLES the LDR while producing the composed result, so the draw cannot target the LDR. R4 has
//	the identical problem and solves it by TOPOLOGY: it renders the element into a scratch target
//	and copies that back over the LDR. R5 reproduces that shape, borrowing rt_ssfx_generic_temp as
//	the scratch (the full-res A8R8G8B8 pairing R4 has between its own two generics) and the shared
//	copy stage as the copy, the substitution the fog-scattering and motion-blur passes make for
//	R4's own scratch borrows. Nothing reads that scratch between the SSR pass and fog scattering,
//	the window this pass occupies. An ONE/INVSRCCOLOR blend can reproduce the same arithmetic, but
//	the mounted body owns the formula, and a renderer-side blend that agrees today silently diverges
//	when an override changes it.

static R5Pass<> g_ss_mask;
static R5Pass<STextureList* [2]> g_ss_blur;
static R5Pass<> g_ss_final;

//	The copy half of R4's scratch-then-copy topology: a source list only, drawn by the shared copy
//	stage. It has its own list rather than one of that stage's: CBackend::set_Textures early-outs on
//	list POINTER equality, so a list shared with another pass whose source differs would leave one of
//	the two draws sampling the other's texture.
static R5Pass<> g_ss_copy;

BOOL CRenderTarget::sunshafts_init()
{
    if (!ShaderCompilerVK.IsLoaded() && !ShaderCompilerVK.Initialize())
        return FALSE;

    //	Corpus formulas off $game_shaders$: pp_stage_init pairs each pixel body with R4's vertex body
    //	for this family and carries the standard R5 define set (SUN_SHAFTS_QUALITY included) into both
    //	the compile and the cache key. No embedded fallback: a corpus file this install lacks fails the
    //	pass, as for every stage on this route.
    if (!pp_stage_init("ssss_notransform", "ogse_sunshafts_mask", "r5_sunshafts_mask", g_ss_mask.table, g_ss_mask.ps, g_ss_mask.vs))
        return FALSE;
    if (!pp_stage_init("ssss_notransform", "ogse_sunshafts_blur", "r5_sunshafts_blur", g_ss_blur.table, g_ss_blur.ps, g_ss_blur.vs))
        return FALSE;

    if (!pp_stage_init("ssss_notransform", "ogse_sunshafts_final", "r5_sunshafts_final", g_ss_final.table, g_ss_final.ps, g_ss_final.vs))
        return FALSE;
    //	The mounted body samples only through smp_rtlinear, and R4's element 4 carries no blend: an
    //	opaque draw into the scratch.
    if (!r5_pp_fixed_function_state(g_ss_final.table, "smp_rtlinear", g_ss_final.state))
        return FALSE;

    //	The copy-back draw fallback needs the shared copy stage, which is lazy and owned by the SSFX
    //	section, so it is stood up here rather than assuming an SSFX pass ran first (sun shafts do not
    //	depend on any SSFX option). The direct image copy is the normal path and needs no shader, so a
    //	failed stage init only removes the fallback.
    r5_stage_ensure(m_ssfx_copy_ready, m_ssfx_copy_failed, [&]
                    {
                        return ssfx_copy_init();
                    });
    if (!r5_rt_has_image(rt_ssfx_generic_temp))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK sunshafts: scratch unavailable, final blend cannot land");
        return FALSE;
    }

    auto make_state = [](R_constant_table& table, LPCSTR sampler, u32 filter) -> vkState*
    {
        const R_constant* smp = table.get(sampler);
        if (!smp)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK sunshafts: '%s' missing from reflection", sampler);
            return nullptr;
        }
        SimulatorStates code;
        code.set_RS(D3DRS_ZENABLE, FALSE);
        code.set_RS(D3DRS_ZWRITEENABLE, FALSE);
        code.set_RS(D3DRS_STENCILENABLE, FALSE);
        code.set_RS(D3DRS_CULLMODE, D3DCULL_NONE);
        code.set_RS(D3DRS_ALPHABLENDENABLE, FALSE);
        const u32 slot = u32(smp->samp.index);
        code.set_SAMP(slot, D3DSAMP_MINFILTER, filter);
        code.set_SAMP(slot, D3DSAMP_MAGFILTER, filter);
        code.set_SAMP(slot, D3DSAMP_MIPFILTER, D3DTEXF_NONE);
        //	All three address modes, always: a defaulted ADDRESSW is a known trap.
        code.set_SAMP(slot, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP);
        code.set_SAMP(slot, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP);
        code.set_SAMP(slot, D3DSAMP_ADDRESSW, D3DTADDRESS_CLAMP);
        return vkState::Create(code);
    };
    //	The mask's three neighbour taps are depth samples: point, never linear.
    g_ss_mask.state = make_state(g_ss_mask.table, "smp_nofilter", D3DTEXF_POINT);
    g_ss_blur.state = make_state(g_ss_blur.table, "smp_rtlinear", D3DTEXF_LINEAR);
    if (!g_ss_mask.state || !g_ss_blur.state)
        return FALSE;

    if (!r5_bind_required_rt(g_ss_mask.table, g_ss_mask.tex, "sunshafts", "s_position", rt_Position))
        return FALSE;
    if (!r5_bind_required_rt(g_ss_blur.table, g_ss_blur.tex[0], "sunshafts", "s_sun_shafts", rt_sunshafts_0) ||
        !r5_bind_required_rt(g_ss_blur.table, g_ss_blur.tex[1], "sunshafts", "s_sun_shafts", rt_sunshafts_1))
        return FALSE;
    //	R4's element 4 binds s_sun_shafts to the shaft buffer and s_image to the LDR. The corpus body
    //	reads both; the position target and jitter R4 also binds are dead in it and never reach reflection.
    if (!r5_bind_required_rt(g_ss_final.table, g_ss_final.tex, "sunshafts", "s_sun_shafts", rt_sunshafts_1) ||
        !r5_bind_required_rt(g_ss_final.table, g_ss_final.tex, "sunshafts", "s_image", rt_scene))
        return FALSE;

    xr_delete(g_ss_copy.tex);
    if (m_ssfx_copy_ready)
    {
        g_ss_copy.tex = r5_ssfx_copy_list(rt_ssfx_generic_temp->pTexture);
        if (!g_ss_copy.tex)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK sunshafts: copy-back source lists unavailable");
            return FALSE;
        }
    }

    RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK sunshafts: screen-space chain ready");
    return TRUE;
}

void CRenderTarget::phase_sunshafts()
{
    if (!Valid() || !m_sunshafts_ok || r__vkdebug_gbuffer)
        return;
    //	R4 gates on both the mode and the weather (its combine calls the phase only for
    //	SCREEN_SPACE/COMBINE, and the phase early-outs on intensity). Dropping either turns five
    //	fullscreen passes into an invisible no-op, so both are kept.
    CEnvDescriptor& env = *g_pGamePersistent->Environment().CurrentEnv;
    //	Gate report, wall-clock throttled and printed BEFORE the gates so a null result is
    //	self-diagnosing: "no shafts" beside "intensity 0.0000" is the weather; beside a live intensity
    //	and a ready chain it is a real defect.
    static u32 ss_logged = 0;
    if (RenderDebug::Enabled() && RenderDebug::Throttled(ss_logged, 1000))
    {
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly, "VK sunshafts: mode %u (needs 2 or 3), intensity %.4f (needs > 0.001), chain %s",
                    ps_sunshafts_mode, env.m_fSunShaftsIntensity,
                    m_sunshafts_ready ? "ready" : (m_sunshafts_failed ? "FAILED" : "not compiled yet"));
    }

    //	ps_sunshafts_mode is u32 and the R2SS_ enumerators are int: cast to avoid signed/unsigned.
    if (u32(R2SS_SCREEN_SPACE) != ps_sunshafts_mode && u32(R2SS_COMBINE_SUNSHAFTS) != ps_sunshafts_mode)
        return;
    if (env.m_fSunShaftsIntensity <= 0.001f)
        return;

    if (!r5_stage_ensure(m_sunshafts_ready, m_sunshafts_failed, [&]
                         {
                             return sunshafts_init();
                         },
                         [&]
                         {
                             RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK sunshafts: setup failed, sun shafts disabled");
                         }))
        return;

    const float w = float(Device.dwWidth);
    const float h = float(Device.dwHeight);
    //	R4's params: x exposure, y length, z the per-pass blur weight, w radius.
    Fvector4 params;
    params.set(env.m_fSunShaftsIntensity < 1.f ? env.m_fSunShaftsIntensity * 2.f : 1.f,
               ps_r2_ss_sunshafts_length, 0.f, ps_r2_ss_sunshafts_radius);
    //	Quality rides on the SUN_SHAFTS_QUALITY compile define for all three stages, as every corpus
    //	quality option does: retuning the console token re-keys the shader cache.

    auto set_common = [&](BOOL with_eye_dir)
    {
        RCache.set_c("screen_res", w, h, 1.f / w, 1.f / h);
        //	The RAW travel direction, as R4's binder_sun0_dir_w hands the shipped shader: the shafts'
        //	arithmetic depends on its sign.
        RCache.set_c("L_sun_dir_w", env.sun_dir.x, env.sun_dir.y, env.sun_dir.z, 0.f);
        RCache.set_c("eye_position", Device.vCameraPosition.x, Device.vCameraPosition.y,
                     Device.vCameraPosition.z, 1.f);
        if (with_eye_dir)
            RCache.set_c("eye_direction", Device.vCameraDirection.x, Device.vCameraDirection.y,
                         Device.vCameraDirection.z, 0.f);
        RCache.set_c("m_VP", Device.mFullTransform);
    };
    auto begin_pass = [&](ref_rt& dst, SVS* vs)
    {
        r5_set_single_RT(dst->pRT, nullptr);
        RCache.set_VS(vs);
    };

    //	1: the sky mask. R4 sets no c_sunshafts here and the shader reads none.
    begin_pass(rt_sunshafts_0, g_ss_mask.vs);
    r5_set_pass(g_ss_mask.state, g_ss_mask.ps, "r5_sunshafts_mask",
                &g_ss_mask.table, g_ss_mask.tex);
    //	R4's sunshafts quad: device pixels, its own half-texel coordinates, and no vertex colour (the
    //	mounted body applies the position offset itself).
    r5_screen_quad_draw_kd(w, h, Fvector2().set(0.5f / w, 0.5f / h),
                           Fvector2().set((w + 0.5f) / w, (h + 0.5f) / h));

    //	2-4: three radial blurs ping-ponging the pair, R4's weights in order.
    //	2-4: three radial blurs ping-ponging the pair, R4's weights in order. Pass 0 reads _0 writes
    //	_1, pass 1 reads _1 writes _0, pass 2 reads _0 writes _1, so the final pass reads _1.
    static const float weights[3] = {1.0f, 0.7f, 0.3f};
    for (u32 pass = 0; pass < 3; ++pass)
    {
        begin_pass((pass & 1) ? rt_sunshafts_0 : rt_sunshafts_1, g_ss_blur.vs);
        r5_set_pass(g_ss_blur.state, g_ss_blur.ps, "r5_sunshafts_blur",
                    &g_ss_blur.table, g_ss_blur.tex[pass & 1]);
        params.z = weights[pass];
        RCache.set_c("c_sunshafts", params);
        set_common(TRUE);
        //	The same quad as pass 1.
        r5_screen_quad_draw_kd(w, h, Fvector2().set(0.5f / w, 0.5f / h),
                               Fvector2().set((w + 0.5f) / w, (h + 0.5f) / h));
    }

    //	5: R4's element 4, an OPAQUE draw into the scratch: the corpus body samples s_image, so the
    //	LDR is an input here and cannot be the target.
    r5_set_single_RT(rt_ssfx_generic_temp->pRT, nullptr);
    RCache.set_VS(g_ss_final.vs);
    r5_set_pass(g_ss_final.state, g_ss_final.ps, "r5_sunshafts_final",
                &g_ss_final.table, g_ss_final.tex);
    params.z = 0.f;
    RCache.set_c("c_sunshafts", params);
    set_common(FALSE);
    //	Raw env sun colour, no lumscale: the engine applies the lumscale chain on R1 only and hands
    //	every later renderer the descriptor's sun colour as authored.
    RCache.set_c("L_sun_color", env.sun_color.x, env.sun_color.y, env.sun_color.z, 0.f);
    RCache.set_c("sun_shafts_intensity", env.m_fSunShaftsIntensity, env.m_fSunShaftsIntensity,
                 env.m_fSunShaftsIntensity, 0.f);
    //	The same quad as pass 1.
    r5_screen_quad_draw_kd(w, h, Fvector2().set(0.5f / w, 0.5f / h),
                           Fvector2().set((w + 0.5f) / w, (h + 0.5f) / h));

    //	6: R4's copy back into the LDR.
    if (!r5_ssfx_copy_direct(rt_ssfx_generic_temp, rt_scene))
    {
        if (!g_ss_copy.tex)
        {
            static u32 s_ss_copyfail_last = 0;
            if (RenderDebug::Throttled(s_ss_copyfail_last, 5000))
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK sunshafts: copy-back unavailable, this frame's shafts never reached rt_scene");
            return;
        }
        r5_set_single_RT(rt_scene->pRT, nullptr);
        r5_open_overwrite(rt_scene, "sunshafts copy back");
        r5_ssfx_copy_blit(g_ss_copy.tex);
    }
}

//	Screen-space sun shafts: the sky mask into rt_sunshafts_0, three radial blurs ping-ponging the
//	pair, and the blend into the scratch the copy-back reads. The stream is the one without vertex
//	colour.
void r5_warm_sunshafts_passes(const R5AccumWarmEmitter& out, CRenderTarget& rt)
{
    ref_geom& kd = r5_shared_screen_geom_kd();
    if (!kd || !kd->dcl)
        return;
    const SDeclaration* const decl = kd->dcl._get();
    auto single = [&](ref_rt& dst)
    {
        R5AccumWarmScope sc;
        sc.count = 1;
        sc.color[0] = r5_warm_color_format(dst);
        if (VK_FORMAT_UNDEFINED == sc.color[0])
            sc.count = 0;
        return sc;
    };
    out.one(g_ss_mask.vs, g_ss_mask.ps, g_ss_mask.state, &g_ss_mask.table, "r5_sunshafts_mask", decl,
            single(rt.rt_sunshafts_0));
    for (ref_rt* dst : {&rt.rt_sunshafts_0, &rt.rt_sunshafts_1})
        out.one(g_ss_blur.vs, g_ss_blur.ps, g_ss_blur.state, &g_ss_blur.table, "r5_sunshafts_blur", decl,
                single(*dst));
    out.one(g_ss_final.vs, g_ss_final.ps, g_ss_final.state, &g_ss_final.table, "r5_sunshafts_final", decl,
            single(rt.rt_ssfx_generic_temp));
}

ref_texture& r5_shared_ssao_jitter(u32 index)
{
    return g_ssao_jitter[index];
}

ref_texture& r5_shared_ssao_jitter_mipped()
{
    return g_ssao_jitter_mipped;
}
