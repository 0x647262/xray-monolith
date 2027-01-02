// r5_pp_params.h : the post-process parameter block and the IRender_Target stand-in that fills it.
// Part of r5.h, which includes it after what it needs: include r5.h, not this file.

#pragma once

//	R4's CRenderTarget param_* post-process block (r4_rendertarget.h, the set_blur/set_gray/... group), lifted out of the
//	target object because on R5 the engine writes it through IRender_Target (CCameraManager::ApplyDevice, every frame) in a
//	different translation unit from its reader, CRenderTarget::phase_pp (r5_rendertarget_pp.cpp). Seeded to pp_identity so a
//	frame with no camera manager yet (main menu) is a no-op rather than black. CCameraManager::ResetPP writes these values back.
struct R5_PPParams
{
    float blur = 0.f;
    float gray = 0.f;
    float duality_h = 0.f;
    float duality_v = 0.f;
    float noise = 0.f;
    float noise_scale = 1.f;
    float noise_fps = 30.f;
    //	D3DCOLOR, as R4 stores them: SPPInfo::SColor::operator u32 quantises
    //	(.5,.5,.5) to 0x808080 and (.333,.333,.333) to 0x555555.
    u32 color_base = 0x00808080;
    u32 color_gray = 0x00555555;
    Fvector color_add = {};

    //	The colour-map .ppe arm (postprocess_cm.ps, s_grad0/s_grad1): R4's
    //	param_color_map_influence/interpolate. CCameraManager::ResetPP's identity is
    //	influence=0, interpolate=1, so cm_interpolate defaults to 1.f unlike every
    //	other param above.
    float cm_influence = 0.f;
    float cm_interpolate = 1.f;
    //	The two gradient textures R4's ColorMapManager aliases into $user$cmap0/
    //	$user$cmap1. R5 binds textures by explicit STextureList, so there is no
    //	ColorMapManager: the name / ref_texture / dirty-flag idiom of CLight_R5's
    //	projected spot texture applies. Store the name, resolve lazily to a
    //	ref_texture on first read; an empty name clears back to none.
    shared_str cm_tex0_name, cm_tex1_name;
    mutable ref_texture cm_tex0, cm_tex1;
    mutable bool cm_tex0_dirty = false, cm_tex1_dirty = false;

    const ref_texture& get_cm_tex0() const
    {
        if (cm_tex0_dirty)
        {
            if (cm_tex0_name.size())
                cm_tex0.create(cm_tex0_name.c_str());
            else
                cm_tex0.destroy();
            cm_tex0_dirty = false;
        }
        return cm_tex0;
    }
    const ref_texture& get_cm_tex1() const
    {
        if (cm_tex1_dirty)
        {
            if (cm_tex1_name.size())
                cm_tex1.create(cm_tex1_name.c_str());
            else
                cm_tex1.destroy();
            cm_tex1_dirty = false;
        }
        return cm_tex1;
    }
    //	The names stay, so the next read resolves them again. Without this the global would release its textures at process
    //	exit, after the locks that ~CTexture takes are gone.
    void release_cm_textures()
    {
        cm_tex0.destroy();
        cm_tex1.destroy();
        cm_tex0_dirty = cm_tex1_dirty = true;
    }
};

extern R5_PPParams r5_pp;

// Stands in for R4's render-target pool. get_width/get_height answer from the
// ENGINE dims (see their definition in r5.cpp). The post-process setters store
// into r5_pp; CRenderTarget::phase_pp consumes them.
class CRenderTargetR5 : public IRender_Target
{
public:
    virtual void set_blur(float f)
    {
        r5_pp.blur = f;
    }
    virtual void set_gray(float f)
    {
        r5_pp.gray = f;
    }
    //	_abs, as in R4 (r4_rendertarget.h): a negative duality offset would shift
    //	the second image the wrong way and the effect is symmetric.
    //	set_noise_fps below follows the same rule: R1-R4 take the magnitude
    //	(_abs(f) + EPS_S), not a lower clamp, so a negative .ppe value still
    //	advances noise instead of freezing it at EPS_S.
    virtual void set_duality_h(float f)
    {
        r5_pp.duality_h = _abs(f);
    }
    virtual void set_duality_v(float f)
    {
        r5_pp.duality_v = _abs(f);
    }
    virtual void set_noise(float f)
    {
        r5_pp.noise = f;
    }
    virtual void set_noise_scale(float f)
    {
        r5_pp.noise_scale = f;
    }
    virtual void set_noise_fps(float f)
    {
        r5_pp.noise_fps = _abs(f) + EPS_S;
    }
    virtual void set_color_base(u32 f)
    {
        r5_pp.color_base = f;
    }
    virtual void set_color_gray(u32 f)
    {
        r5_pp.color_gray = f;
    }
    virtual void set_color_add(const Fvector& f)
    {
        r5_pp.color_add = f;
    }
    u32 get_width(CBackend&) override;
    u32 get_height(CBackend&) override;
    //	The colour-map arm (postprocess_cm.ps, s_grad0/s_grad1) is wired through;
    //	the shipped .ppe set drives it (the anomaly/psy-effect set). State lives in
    //	R5_PPParams above; the shader arm and texture binds live in
    //	CRenderTarget::pp_init/phase_pp.
    virtual void set_cm_imfluence(float f)
    {
        r5_pp.cm_influence = f;
    }
    virtual void set_cm_interpolate(float f)
    {
        r5_pp.cm_interpolate = f;
    }
    virtual void set_cm_textures(const shared_str& t0, const shared_str& t1)
    {
        if (!t0.equal(r5_pp.cm_tex0_name))
        {
            r5_pp.cm_tex0_name = t0;
            r5_pp.cm_tex0_dirty = true;
        }
        if (!t1.equal(r5_pp.cm_tex1_name))
        {
            r5_pp.cm_tex1_name = t1;
            r5_pp.cm_tex1_dirty = true;
        }
    }
};
