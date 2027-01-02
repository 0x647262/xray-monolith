#include "stdafx.h"
#include "dxEnvironmentRender.h"

#include "dxRenderDeviceRender.h"

#include "../../xrEngine/environment.h"
#include "../../Layers/xrRender/ResourceManager.h"
#if defined(USE_VK)
#include "../xrRenderVK/vkTexture.h"
#include "../xrRenderVK/vkSH_Texture.h"
#endif

#include "../../xrEngine/xr_efflensflare.h"

static Fmatrix mSky_prev = Fidentity;

//////////////////////////////////////////////////////////////////////////
// half box def
static Fvector3 hbox_verts[24] =
    {
        {-1.f, -1.f, -1.f}, {-1.f, -1.01f, -1.f}, // down
        {1.f, -1.f, -1.f},
        {1.f, -1.01f, -1.f}, // down
        {-1.f, -1.f, 1.f},
        {-1.f, -1.01f, 1.f}, // down
        {1.f, -1.f, 1.f},
        {1.f, -1.01f, 1.f}, // down
        /* AVO: sky box stretch fix
    {-1.f,	 2.f,	-1.f}, {-1.f,	 1.f,	-1.f},
    { 1.f,	 2.f,	-1.f}, { 1.f,	 1.f,	-1.f},
    {-1.f,	 2.f,	 1.f}, {-1.f,	 1.f,	 1.f},
    { 1.f,	 2.f,	 1.f}, { 1.f,	 1.f,	 1.f},
    */
        {-1.f, 1.f, -1.f},
        {-1.f, 1.f, -1.f},
        {1.f, 1.f, -1.f},
        {1.f, 1.f, -1.f},
        {-1.f, 1.f, 1.f},
        {-1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        /* AVO: end */
        {-1.f, 0.f, -1.f},
        {-1.f, -1.f, -1.f}, // half
        {1.f, 0.f, -1.f},
        {1.f, -1.f, -1.f}, // half
        {1.f, 0.f, 1.f},
        {1.f, -1.f, 1.f}, // half
        {-1.f, 0.f, 1.f},
        {-1.f, -1.f, 1.f} // half
};
static u16 hbox_faces[20 * 3] =
    {
        0, 2, 3,
        3, 1, 0,
        4, 5, 7,
        7, 6, 4,
        0, 1, 9,
        9, 8, 0,
        8, 9, 5,
        5, 4, 8,
        1, 3, 10,
        10, 9, 1,
        9, 10, 7,
        7, 5, 9,
        3, 2, 11,
        11, 10, 3,
        10, 11, 6,
        6, 7, 10,
        2, 0, 8,
        8, 11, 2,
        11, 8, 4,
        4, 6, 11};

#pragma pack(push, 1)
struct v_skybox
{
    Fvector3 p;
    u32 color;
    Fvector3 uv[2];

    void set(Fvector3& _p, u32 _c, Fvector3& _tc)
    {
        p = _p;
        color = _c;
        uv[0] = _tc;
        uv[1] = _tc;
    }
};

const u32 v_skybox_fvf = D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_TEX2 | D3DFVF_TEXCOORDSIZE3(0) | D3DFVF_TEXCOORDSIZE3(1);

struct v_clouds
{
    Fvector3 p;
    u32 color;
    u32 intensity;

    void set(Fvector3& _p, u32 _c, u32 _i)
    {
        p = _p;
        color = _c;
        intensity = _i;
    }
};

const u32 v_clouds_fvf = D3DFVF_XYZ | D3DFVF_DIFFUSE | D3DFVF_SPECULAR;
#pragma pack(pop)

void dxEnvDescriptorRender::Copy(IEnvDescriptorRender& _in)
{
    *this = *(dxEnvDescriptorRender*)&_in;
}

void dxEnvDescriptorMixerRender::Copy(IEnvDescriptorMixerRender& _in)
{
    dxEnvDescriptorMixerRender* other = (dxEnvDescriptorMixerRender*)&_in;

    clouds_r_textures.assign(other->clouds_r_textures.begin(), other->clouds_r_textures.end());
    clouds_r_textures.ref_count.fetch_add(1, std::memory_order_relaxed);

    sky_r_textures.assign(other->sky_r_textures.begin(), other->sky_r_textures.end());
    sky_r_textures.ref_count.fetch_add(1, std::memory_order_relaxed);

    sky_r_textures_env.assign(other->sky_r_textures_env.begin(), other->sky_r_textures_env.end());
    sky_r_textures_env.ref_count.fetch_add(1, std::memory_order_relaxed);
}

void dxEnvironmentRender::Copy(IEnvironmentRender& _in)
{
    *this = *(dxEnvironmentRender*)&_in;
}

particles_systems::library_interface const& dxEnvironmentRender::particles_systems_library()
{
    return (RImplementation.PSLibrary);
}

void dxEnvDescriptorMixerRender::Destroy()
{
    sky_r_textures.clear();
    sky_r_textures_env.clear();
    clouds_r_textures.clear();
}

void dxEnvDescriptorMixerRender::Clear()
{
    std::pair<u32, ref_texture> zero = mk_pair(u32(0), ref_texture(0));
    sky_r_textures.clear();
    sky_r_textures.push_back(zero);
    sky_r_textures.push_back(zero);
    sky_r_textures.push_back(zero);

    sky_r_textures_env.clear();
    sky_r_textures_env.push_back(zero);
    sky_r_textures_env.push_back(zero);
    sky_r_textures_env.push_back(zero);

    clouds_r_textures.clear();
    clouds_r_textures.push_back(zero);
    clouds_r_textures.push_back(zero);
    clouds_r_textures.push_back(zero);
}

#if defined(USE_VK)
//	The sky textures are loaded on request. Replaces the wanted pair with what this frame can show while the
//	loader makes the missing images.
static void r5_pick_sky_pair(const STextureList& shown, ref_texture& a, ref_texture& b)
{
    const R5TexImage image_a = r5_texture_request_image(a._get());
    const R5TexImage image_b = r5_texture_request_image(b._get());

    // A broken file: the other one stands in
    if (R5TexImage::Failed == image_a && R5TexImage::Ready == image_b)
        a = b;
    else if (R5TexImage::Failed == image_b && R5TexImage::Ready == image_a)
        b = a;
    // Still loading. Behind the loading screen, or with no pair on screen, nothing is changed here and OnFrame's
    // surface_get loads the wanted pair before the frame is drawn.
    else if ((R5TexImage::Loading == image_a || R5TexImage::Loading == image_b) && !Device.dwPrecacheFrame &&
             shown.size() >= 2 && shown[0].second && shown[0].second->surface_get_raw() && shown[1].second &&
             shown[1].second->surface_get_raw())
    {
        // In a weather step A is already on screen and the new B weighs about 0, so A stands in for it unseen
        if (R5TexImage::Ready == image_a && (a == shown[0].second || a == shown[1].second))
            b = a;
        // A forced change: the shown pair stays until the new one is in
        else
        {
            a = shown[0].second;
            b = shown[1].second;
        }
    }
}
#endif

void dxEnvDescriptorMixerRender::lerp(IEnvDescriptorRender* inA, IEnvDescriptorRender* inB)
{
    dxEnvDescriptorRender* pA = (dxEnvDescriptorRender*)inA;
    dxEnvDescriptorRender* pB = (dxEnvDescriptorRender*)inB;

#ifdef USE_DX11
    if (pA->skyName.size() || pB->skyName.size())
    {
        // Resolve both before releasing the old pair. Slot 1 often becomes slot 0.
        auto resolve = [&](const dxEnvDescriptorRender* desc) -> ref_texture
        {
            if (!desc->skyName.size())
                return desc->sky_texture;
            for (const auto& slot : sky_r_textures)
                if (slot.second && slot.second->cName == desc->skyName && slot.second->flags.bLoaded)
                    return slot.second;
            return DEV->AcquireTextureForSurface(desc->skyName.c_str());
        };
        ref_texture a = resolve(pA);
        ref_texture b = pA->skyName.size() && pA->skyName == pB->skyName ? a : resolve(pB);
        sky_r_textures.clear();
        sky_r_textures.push_back(mk_pair(0, a));
        sky_r_textures.push_back(mk_pair(1, b));
    }
    else
#endif
    {
#if defined(USE_VK)
        ref_texture a = pA->sky_texture;
        ref_texture b = pB->sky_texture;
        r5_pick_sky_pair(sky_r_textures, a, b);
        sky_r_textures.clear();
        sky_r_textures.push_back(mk_pair(0, a));
        sky_r_textures.push_back(mk_pair(1, b));
#else
        sky_r_textures.clear();
        sky_r_textures.push_back(mk_pair(0, pA->sky_texture));
        sky_r_textures.push_back(mk_pair(1, pB->sky_texture));
#endif
    }

    sky_r_textures_env.clear();

    sky_r_textures_env.push_back(mk_pair(0, pA->sky_texture_env));
    sky_r_textures_env.push_back(mk_pair(1, pB->sky_texture_env));

    clouds_r_textures.clear();
    clouds_r_textures.push_back(mk_pair(0, pA->clouds_texture));
    clouds_r_textures.push_back(mk_pair(1, pB->clouds_texture));
}

void dxEnvDescriptorRender::OnDeviceCreate(CEnvDescriptor& owner)
{
    dxEnvDescriptorMixerRender& mixRen = *(dxEnvDescriptorMixerRender*)&*g_pGamePersistent
                                              ->Environment()
                                              .CurrentEnv->m_pDescriptorMixer;

#ifdef USE_DX11
    skyName = nullptr;
    const char* name = owner.sky_texture_name.c_str();
    if (Core.ParamsData.test(ECoreParams::r4_stream_sky) && name && !strncmp(name, "sky\\", 4) &&
        !strchr(name, '#') && !g_pGamePersistent->Environment().m_paused)
    {
        // Keep reflections (#small), clouds and the paused preview on their usual path.
        skyName = owner.sky_texture_name;
        sky_texture.destroy();
    }
    else
#elif defined(USE_VK)
    const char* name = owner.sky_texture_name.c_str();
    if (name && !strncmp(name, "sky\\", 4) && !strchr(name, '#') && !g_pGamePersistent->Environment().m_paused)
    {
        // The weathers name hundreds of sky cubes: each is loaded when the sky first reaches it
        sky_texture = DEV->_CreateTexture(name);
        r5_texture_load_on_demand(sky_texture._get());
    }
    else
#endif
        if (owner.sky_texture_name.size())
    {
        sky_texture.create(owner.sky_texture_name.c_str());
        if (g_pGamePersistent->Environment().m_paused)
        {
            mixRen.sky_r_textures.clear();
            mixRen.sky_r_textures.push_back(mk_pair(0, sky_texture));
            mixRen.sky_r_textures.push_back(mk_pair(1, sky_texture));
        }
    }

    if (owner.sky_texture_env_name.size())
    {
        sky_texture_env.create(owner.sky_texture_env_name.c_str());
        // The combine pass copies this cube with surface_get and never applies it
        sky_texture_env->bNoEvict = true;
        if (g_pGamePersistent->Environment().m_paused)
        {
            mixRen.sky_r_textures_env.clear();
            mixRen.sky_r_textures_env.push_back(mk_pair(0, sky_texture_env));
            mixRen.sky_r_textures_env.push_back(mk_pair(1, sky_texture_env));
        }
    }

    if (owner.clouds_texture_name.size())
    {
        clouds_texture.create(owner.clouds_texture_name.c_str());
        if (g_pGamePersistent->Environment().m_paused)
        {
            mixRen.clouds_r_textures.clear();
            mixRen.clouds_r_textures.push_back(mk_pair(0, clouds_texture));
            mixRen.clouds_r_textures.push_back(mk_pair(1, clouds_texture));
        }
    }
}

void dxEnvDescriptorRender::OnDeviceDestroy()
{
#ifdef USE_DX11
    skyName = nullptr;
#endif
    sky_texture.destroy();
    sky_texture_env.destroy();
    clouds_texture.destroy();
}

dxEnvironmentRender::dxEnvironmentRender()
{
    tsky0 = DEV->_CreateTexture("$user$sky0");
    tsky1 = DEV->_CreateTexture("$user$sky1");
}

void dxEnvironmentRender::OnFrame(CEnvironment& env)
{
    PROF_EVENT("EnvironmentRender::OnFrame", PROF_CAT(Rendering));
    dxEnvDescriptorMixerRender& mixRen = *(dxEnvDescriptorMixerRender*)&*env.CurrentEnv->m_pDescriptorMixer;

    if (::Render->get_generation() == IRender_interface::GENERATION_R2)
    {
        //. very very ugly hack
#if defined(USE_VK)
        //	The DX10+ caps pin raster_major to 4 and bVTF to TRUE
        //	(HWCaps.cpp:220-231), so this resolves to the vertex-texture path
        //	R4 takes. Vulkan has no equivalent query and every 1.3 device
        //	samples textures in the vertex stage.
        if (true)
#else
        if (HW.Caps.raster_major >= 3 && HW.Caps.geometry.bVTF)
#endif
        {
            // tonemapping in VS
            mixRen.sky_r_textures.push_back(mk_pair(u32(D3DVERTEXTEXTURESAMPLER0), tonemap));     //. hack
            mixRen.sky_r_textures_env.push_back(mk_pair(u32(D3DVERTEXTEXTURESAMPLER0), tonemap)); //. hack
            mixRen.clouds_r_textures.push_back(mk_pair(u32(D3DVERTEXTEXTURESAMPLER0), tonemap));  //. hack
        }
        else
        {
            // tonemapping in PS
            mixRen.sky_r_textures.push_back(mk_pair(2, tonemap));     //. hack
            mixRen.sky_r_textures_env.push_back(mk_pair(2, tonemap)); //. hack
            mixRen.clouds_r_textures.push_back(mk_pair(2, tonemap));  //. hack
        }
    }

    //. Setup skybox textures, somewhat ugly
    ID3DBaseTexture* e0 = mixRen.sky_r_textures[0].second->surface_get();
    ID3DBaseTexture* e1 = mixRen.sky_r_textures[1].second->surface_get();

    tsky0->surface_set(e0);
#if defined(USE_VK)
    //	surface_get took a registry reference; surface_set took its own. Drop
    //	ours through the registry, because on R5 an ID3DBaseTexture is a VkImage
    //	handle with no Release() to call.
    TexturesVK.Release((VkImage)e0);
#else
    _RELEASE(e0);
#endif
    tsky1->surface_set(e1);
#if defined(USE_VK)
    TexturesVK.Release((VkImage)e1);
#else
    _RELEASE(e1);
#endif

    // ******************** Environment params (setting)
#if defined(USE_DX10) || defined(USE_DX11) || defined(USE_VK)
    //	TODO: DX10: Implement environment parameters setting for DX10 (if necessary)
#else //	USE_DX10

#if RENDER == R_R1
    Fvector3 fog_color = env.CurrentEnv->fog_color;
    fog_color.mul(ps_r1_fog_luminance);
#else  //	RENDER==R_R1
    Fvector3& fog_color = env.CurrentEnv->fog_color;
#endif //	RENDER==R_R1

    CHK_DX(HW.pDevice->SetRenderState(D3DRS_FOGCOLOR, color_rgba_f(fog_color.x, fog_color.y, fog_color.z, 0)));
    CHK_DX(HW.pDevice->SetRenderState(D3DRS_FOGSTART, *(u32*)(&env.CurrentEnv->fog_near)));
    CHK_DX(HW.pDevice->SetRenderState(D3DRS_FOGEND, *(u32*)(&env.CurrentEnv->fog_far)));
#endif //	USE_DX10
}

void dxEnvironmentRender::OnLoad()
{
#if defined(USE_VK)
    //	The sky2 shader samples s_tonemap in the vertex stage, where r3 applies
    //	the exposure the sky needs - it is stencilled out of combine_1, so that
    //	vertex sample is the ONLY exposure the sky gets. Without a surface every
    //	sample returns transparent black and the sky multiplies to zero, so this
    //	1x1 white is a frame-0 stand-in only: CRenderTarget::phase_frame_begin
    //	re-points t_LUM_dest at the completed luminance pool every frame (R4's
    //	arrangement), and the composite does not scale sky pixels a second time.
    tonemap = DEV->_CreateTexture("$user$tonemap"); //. hack
    {
        const u32 white = 0xFFFFFFFF;
        const void* mips[1] = {&white};
        VkImage img = TexturesVK.Create2D("$tonemap_fallback", 1, 1,
                                          VK_FORMAT_R8G8B8A8_UNORM, 1, mips);
        tonemap->surface_set((ID3DBaseTexture*)img);
        TexturesVK.Release(img);
    }
#else
    tonemap = DEV->_CreateTexture("$user$tonemap"); //. hack
#endif
}

#if defined(USE_VK)
//	The sky and cloud texture lists key the tonemap by D3DVERTEXTEXTURESAMPLER0,
//	which is the register fxc happened to assign. DXC numbers registers itself,
//	so each consuming shader has to be asked where its own tonemap landed before
//	the list reaches the backend. Get it wrong and the slot misses, the vertex
//	fetch reads the transparent-black stand-in, and the layer is multiplied to
//	zero - the failure is silent, since an unbound sampled image is legal.
//	Idempotent: once rewritten the entry no longer matches the hardcoded slot.
static void r5_retarget_tonemap(STextureList& list, const ref_selement& E)
{
    if (!E || E->passes.empty())
        return;

    R_constant_table* ct = &*E->passes[0]->constants;
    R_constant* C = ct ? ct->get("s_tonemap") : nullptr;
    if (!C)
        return;

    for (std::pair<u32, ref_texture>& slot : list)
        if (u32(D3DVERTEXTEXTURESAMPLER0) == slot.first)
            slot.first = C->samp.index;
}
#endif

void dxEnvironmentRender::OnUnload()
{
    tonemap = 0;
}

void dxEnvironmentRender::RenderSky(CEnvironment& env, bool OnlyMV)
{
    PROF_EVENT("EnvironmentRender::RenderSky", PROF_CAT(Rendering));
    // clouds_sh.create		("clouds","null");
    //. this is the bug-fix for the case when the sky is broken
    //. for some unknown reason the geoms happen to be invalid sometimes
    //. if vTune show this in profile, please add simple cache (move-to-forward last found)
    //. to the following functions:
    //.		CResourceManager::_CreateDecl
    //.		CResourceManager::CreateGeom
    if (env.bNeed_re_create_env)
    {
        sh_2sky.create(&m_b_skybox, "skybox_2t");
        sh_2geom.create(v_skybox_fvf, dxRenderDeviceRender::Instance().Vertex.Buffer(), dxRenderDeviceRender::Instance().Index.Buffer());
        clouds_sh.create("clouds", "null");
        clouds_geom.create(v_clouds_fvf, dxRenderDeviceRender::Instance().Vertex.Buffer(), dxRenderDeviceRender::Instance().Index.Buffer());
        env.bNeed_re_create_env = FALSE;
    }
    ::Render->rmFar(RCache);

    dxEnvDescriptorMixerRender& mixRen = *(dxEnvDescriptorMixerRender*)&*env.CurrentEnv->m_pDescriptorMixer;

    // draw sky box
    Fmatrix mSky;
    mSky.rotateY(env.CurrentEnv->sky_rotation);
    mSky.translate_over(Device.vCameraPosition);

    u32 i_offset, v_offset;
    u32 C = color_rgba_f(env.CurrentEnv->sky_color.x, env.CurrentEnv->sky_color.y,
                         env.CurrentEnv->sky_color.z, env.CurrentEnv->weight);

    // Fill index buffer
    u16* pib = dxRenderDeviceRender::Instance().Index.Lock(20 * 3, i_offset);
    CopyMemory(pib, hbox_faces, 20 * 3 * 2);
    dxRenderDeviceRender::Instance().Index.Unlock(20 * 3);

    // Fill vertex buffer
    v_skybox* pv = (v_skybox*)dxRenderDeviceRender::Instance().Vertex.Lock(12, sh_2geom.stride(), v_offset);
    for (u32 v = 0; v < 12; v++)
        pv[v].set(hbox_verts[v * 2], C, hbox_verts[v * 2 + 1]);
    dxRenderDeviceRender::Instance().Vertex.Unlock(12, sh_2geom.stride());

    // Apply skybox matrix
    RCache.set_xform_world(mSky);

    if (OnlyMV)
    {
        RCache.set_xform_world_prev(mSky_prev);
        mSky_prev = mSky;

        RCache.set_Geometry(sh_2geom);
        RCache.set_Shader(sh_2sky);
        RCache.set_Element(sh_2sky->E[1]);
        RCache.Render(D3DPT_TRIANGLELIST, v_offset, 0, 12, i_offset, 20);

        RCache.set_xform_world_prev(Fidentity);
    }
    else
    {
        RCache.set_Geometry(sh_2geom);
        RCache.set_Shader(sh_2sky);
        RCache.set_Element(sh_2sky->E[0]);
#if defined(USE_VK)
        r5_retarget_tonemap(mixRen.sky_r_textures, sh_2sky->E[0]);
#endif
        RCache.set_Textures(&mixRen.sky_r_textures);
        RCache.Render(D3DPT_TRIANGLELIST, v_offset, 0, 12, i_offset, 20);
    }

    // Sun
    ::Render->rmNormal(RCache);

    if (!OnlyMV)
    {
#if RENDER != R_R1
        //
        // This hack is done to make sure that the state is set for sure:
        // The state may be not set by RCache if the state is changed using API SetRenderState() function before
        // and the RCache flag will remain unchanged to it's old value.
        //
        RCache.set_Z(FALSE);
        RCache.set_Z(TRUE);
        env.eff_LensFlare->Render(TRUE, FALSE, FALSE);
        RCache.set_Z(FALSE);
#else
        env.eff_LensFlare->Render(TRUE, FALSE, FALSE);
#endif
    }
}

void dxEnvironmentRender::RenderClouds(CEnvironment& env)
{
    PROF_EVENT("EnvironmentRender::RenderClouds", PROF_CAT(Rendering));
    ::Render->rmFar(RCache);

    Fmatrix mXFORM, mScale;
    mScale.scale(10, 0.4f, 10);
    mXFORM.rotateY(env.CurrentEnv->sky_rotation);
    mXFORM.mulB_43(mScale);
    mXFORM.translate_over(Device.vCameraPosition);

    Fvector wd0, wd1;
    Fvector4 wind_dir;
    wd0.setHP(PI_DIV_4, 0);
    wd1.setHP(PI_DIV_4 + PI_DIV_8, 0);
    wind_dir.set(wd0.x, wd0.z, wd1.x, wd1.z).mul(0.5f).add(0.5f).mul(255.f);
    u32 i_offset, v_offset;
    u32 C0 = color_rgba(iFloor(wind_dir.x), iFloor(wind_dir.y), iFloor(wind_dir.w), iFloor(wind_dir.z));
    u32 C1 = color_rgba_f(env.CurrentEnv->clouds_color.x, env.CurrentEnv->clouds_color.y,
                          env.CurrentEnv->clouds_color.z, env.CurrentEnv->clouds_color.w);

    // Fill index buffer
    u16* pib = dxRenderDeviceRender::Instance().Index.Lock(env.CloudsIndices.size(), i_offset);
    CopyMemory(pib, &env.CloudsIndices.front(), env.CloudsIndices.size() * sizeof(u16));
    dxRenderDeviceRender::Instance().Index.Unlock(env.CloudsIndices.size());

    // Fill vertex buffer
    v_clouds* pv = (v_clouds*)dxRenderDeviceRender::Instance().Vertex.Lock(env.CloudsVerts.size(), clouds_geom.stride(), v_offset);
    for (FvectorIt it = env.CloudsVerts.begin(); it != env.CloudsVerts.end(); it++, pv++)
        pv->set(*it, C0, C1);
    dxRenderDeviceRender::Instance().Vertex.Unlock(env.CloudsVerts.size(), clouds_geom.stride());

    // Render
    RCache.set_xform_world(mXFORM);
    RCache.set_Geometry(clouds_geom);
    RCache.set_Shader(clouds_sh);
    dxEnvDescriptorMixerRender& mixRen = *(dxEnvDescriptorMixerRender*)&*env.CurrentEnv->m_pDescriptorMixer;
#if defined(USE_VK)
    r5_retarget_tonemap(mixRen.clouds_r_textures, clouds_sh->E[0]);
#endif
    RCache.set_Textures(&mixRen.clouds_r_textures);
    RCache.Render(D3DPT_TRIANGLELIST, v_offset, 0, env.CloudsVerts.size(), i_offset, env.CloudsIndices.size() / 3);

    ::Render->rmNormal(RCache);
}

void dxEnvironmentRender::OnDeviceCreate()
{
    sh_2sky.create(&m_b_skybox, "skybox_2t");
    sh_2geom.create(v_skybox_fvf, dxRenderDeviceRender::Instance().Vertex.Buffer(), dxRenderDeviceRender::Instance().Index.Buffer());
    clouds_sh.create("clouds", "null");
    clouds_geom.create(v_clouds_fvf, dxRenderDeviceRender::Instance().Vertex.Buffer(), dxRenderDeviceRender::Instance().Index.Buffer());
}

void dxEnvironmentRender::OnDeviceDestroy()
{
    tsky0->surface_set(NULL);
    tsky1->surface_set(NULL);

    sh_2sky.destroy();
    sh_2geom.destroy();
    clouds_sh.destroy();
    clouds_geom.destroy();
}
