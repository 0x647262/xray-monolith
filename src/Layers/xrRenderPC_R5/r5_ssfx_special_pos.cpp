// SSS24 special position buffer on R5. Contract in r5_ssfx_special_pos.h.
//
// Counterpart of R4's CRenderTarget::phase_ssfx_special_pos: one full-screen draw of the Lua
// shader `ssfx_special_pos` into `$user$ssfx_pos_special`. The shader goes through the same mesh
// shader system every Lua `.s` here resolves through (CResourceManager::_lua_Create), and the draw
// is the blender-route quad of r5_bus_passes.cpp: F_TL vertices over stub_screen_space,
// RCache.set_RT x4 + set_ZB(null), set_Element, set_Geometry, Render.
//
// Core SSFX modules do not depend on the shader bus: the scope close is r5_rt_ops.h's.

#include "stdafx.h"
#include "r5_ssfx_special_pos.h"
#include "r5.h"
#include "r5_rendertarget.h" // r5_prewarm_emit_spass
#include "r5_rt_ops.h"
#include "../xrRender/ResourceManager.h"
#include "../xrRender/SH_RT.h"
#include "../xrRender/FVF.h"
#include "../xrRender/dxRenderDeviceRender.h" // DEV
#include "../xrRenderVK/vkRenderTarget.h"     // RenderTargetsVK
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkLog.h"

namespace
{
    ref_rt g_rt;
    ref_shader g_shader;
    bool g_primed = false;
    bool g_draw_logged = false;

    bool shader_usable()
    {
        if (!g_shader._get())
            return false;
        ShaderElement* e = g_shader->E[0]._get();
        if (!e || e->passes.empty() || !e->passes[0]._get())
            return false;
        // the pixel shader is compiled with the element, a failed compile is visible here
        if (!e->passes[0]->ps)
            return false;
        return !e->passes[0]->ps->vk_compile_failed;
    }
} // namespace

bool r5_ssfx_special_pos_active()
{
    return g_rt._get() && g_rt->pRT && g_shader._get();
}

CRT* r5_ssfx_pos_special()
{
    return g_rt._get();
}

bool r5_ssfx_special_pos_create(u32 w, u32 h)
{
    if (r5_ssfx_special_pos_active())
        return true;
    // a half-made earlier attempt is dropped so the names are free
    r5_ssfx_special_pos_destroy();

    if (!RImplementation.o.ssfx_core || !w || !h)
        return false;

    // Probe the module's own files: SSS23-era installs share ssfx_core but ship no special position
    // script. The .ps alone is not enough, the .s is what makes the name resolve (a .s that fails to
    // parse is skipped at script load, then create() would substitute stub_default).
    string_path fn;
    if (!FS.exist(fn, "$game_shaders$", "r3\\ssfx_special_pos", ".ps") ||
        !FS.exist(fn, "$game_shaders$", "r3\\ssfx_special_pos", ".s"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK ssfx special pos: r3\\ssfx_special_pos.ps/.s not in this install, module off (s_pos_special keeps its stand-in)");
        return false;
    }
    if (!DEV->_lua_HasShader("ssfx_special_pos"))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK ssfx special pos: r3\\ssfx_special_pos.s present but 'ssfx_special_pos' is not in the shader script library (script failed to load), module off");
        return false;
    }

    // R4: rt_ssfx_pos_special.create(r2_RT_ssfx_pos_special, w, h, D3DFMT_A16B16G16R16F, 1). FP16 is
    // mandatory, the packed normal is a half-float bit pattern.
    g_rt.create(r2_RT_ssfx_pos_special, w, h, D3DFMT_A16B16G16R16F, 1);
    if (!g_rt._get() || !g_rt->pRT)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK ssfx special pos: could not create target '%s' (%ux%u A16B16G16R16F), module off", r2_RT_ssfx_pos_special, w, h);
        r5_ssfx_special_pos_destroy();
        return false;
    }

    // R4: s_ssfx_special_pos.create("ssfx_special_pos"), no texture argument, the script declares
    // its whole texture/sampler/state set.
    g_shader.create("ssfx_special_pos");
    if (!shader_usable())
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK ssfx special pos: 'ssfx_special_pos' shader resolved no usable element, module off");
        r5_ssfx_special_pos_destroy();
        return false;
    }

    g_primed = false;
    g_draw_logged = false;
    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                "VK ssfx special pos: ready, '%s' %ux%u A16B16G16R16F", r2_RT_ssfx_pos_special, w, h);
    return true;
}

void r5_ssfx_special_pos_destroy()
{
    // the shader holds the target's texture by name, so it goes first
    g_shader.destroy();
    g_rt.destroy();
    g_primed = false;
    g_draw_logged = false;
}

void r5_ssfx_special_pos_prime()
{
    if (g_primed || !r5_ssfx_special_pos_active() || !FrameLoopVK.m_frame_valid)
        return;
    if (!r5_rt_close_scope())
        return;

    // zero reads as "no depth": d_scene <= SKY_EPS ends the march with no occlusion, exactly what the
    // 1x1 stand-in gave, so a frame that samples before the first draw is unchanged
    const float zero[4] = {0.f, 0.f, 0.f, 0.f};
    if (!RenderTargetsVK.ClearColor(FrameLoopVK.current().cmd, (VkImageView)g_rt->pRT, zero))
        RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "VK ssfx special pos: '%s' could not be cleared, it holds undefined contents until its first draw",
                    r2_RT_ssfx_pos_special);
    g_primed = true;
}

void r5_ssfx_special_pos_collect_prewarm(R5PrewarmEmitFn emit, void* ctx)
{
    if (!emit || !r5_ssfx_special_pos_active() || !shader_usable() || !r5_screen_geom_ensure())
        return;
    const ref_geom& screen_geom = r5_shared_screen_geom();
    ShaderElement* e = g_shader->E[0]._get();
    const VkFormat format = RenderTargetsVK.FormatOf((VkImageView)g_rt->pRT);
    for (u32 i = 0; i < e->passes.size(); ++i)
        r5_prewarm_emit_spass(emit, ctx, e->passes[i]._get(), screen_geom->dcl._get(), format);
}

void r5_ssfx_special_pos_draw()
{
    if (!r5_ssfx_special_pos_active() || !FrameLoopVK.m_frame_valid)
        return;
    r5_ssfx_special_pos_prime();
    if (!r5_screen_geom_ensure())
        return;

    // what the phases around this one staged, put back at the end
    ID3DRenderTargetView* saved_rt[4];
    for (u32 i = 0; i < 4; ++i)
        saved_rt[i] = RCache.get_RT(i);
    ID3DDepthStencilView* saved_zb = RCache.get_ZB();
    const CBackend::ViewportOverride saved_vp_override = RCache.get_ViewportOverride();
    const bool saved_scissor_on = RCache.m_scissor_enabled;
    Irect saved_scissor = RCache.m_scissor;

    // a scissor or viewport override a phase left on would cut the quad to a corner of the target
    if (saved_scissor_on)
        RCache.set_Scissor(nullptr, "ssfx special pos");
    RCache.reset_ViewportSizeOverride();

    // the PSO key carries the attachment count: RT0 only, the other three slots and the depth explicit
    RCache.set_RT(g_rt->pRT, 0);
    RCache.set_RT(nullptr, 1);
    RCache.set_RT(nullptr, 2);
    RCache.set_RT(nullptr, 3);
    RCache.set_ZB(nullptr);
    // opaque quad over the whole target (scissor and override cleared above), no discard, and the
    // shader samples other targets only
    r5_open_overwrite(g_rt, "ssfx special pos");

    // state after set_Element: it seeds the cull/stencil/colour-write state from the shader
    RCache.set_Element(g_shader->E[0]);
    RCache.set_CullMode(CULL_NONE);
    RCache.set_Stencil(FALSE);
    RCache.set_ColorWriteEnable();
    // R4 pushes the quad in device pixels, the viewport is the target's own extent
    r5_screen_quad_draw(float(Device.dwWidth), float(Device.dwHeight),
                        Fvector2().set(0.f, 0.f), Fvector2().set(1.f, 1.f), color_rgba(0, 0, 0, 255), EPS_S);

    if (!g_draw_logged)
    {
        g_draw_logged = true;
        RendererLog(ELogCategory::Debug, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK ssfx special pos: first draw into '%s' (%ux%u)", r2_RT_ssfx_pos_special, g_rt->dwWidth, g_rt->dwHeight);
    }

    // leave no scope holding the target: the staged targets are put back for the next phase to open
    r5_rt_close_scope();

    for (u32 i = 0; i < 4; ++i)
        RCache.set_RT(saved_rt[i], i);
    RCache.set_ZB(saved_zb);
    if (saved_vp_override.active())
        RCache.set_ViewportOverride(saved_vp_override);
    if (saved_scissor_on)
        RCache.set_Scissor(&saved_scissor, "ssfx special pos restore");
}
