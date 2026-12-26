// r5_presets.cpp : define sets the validator compiles under.
//
// Each preset is a set of engine settings run through r5_emit_shader_defines
// (xrRenderPC_R5/r5_shader_defines.h), the function r5_build_shader_defines
// compiles with. "engine-default" holds the console variables' built-in
// defaults on NVIDIA (but for USE_DOF, on here, which the console registration
// clears), "engine-default-intel" the same on Intel; the others vary the
// quality settings, within the ranges the console accepts.

#include "r5_validator.h"
#include "../../Layers/xrRenderPC_R5/r5_shader_defines.h"

namespace r5v
{

    static auto AppendTo(DefineList& d)
    {
        return [&d](const char* name, const char* value)
        {
            d.push_back({name, value});
        };
    }

    static DefineList Emit(const R5_ShaderDefineSettings& s)
    {
        DefineList d;
        r5_emit_shader_defines(s, AppendTo(d));
        return d;
    }

    // The settings every preset starts from: SMAP/FP16/HW smap flags, branching, VTF,
    // SM_5, the advanced post-process block (sun quality high, one step above the
    // built-in default), SKIN_NONE (the skinning mode is -1 at boot). The SSFX
    // values come from the functions below.
    static R5_ShaderDefineSettings EngineBase()
    {
        R5_ShaderDefineSettings s;
        s.smap_size = 2048;
        s.fp16_filter = true;
        s.fp16_blend = true;
        s.hw_smap = true;
        s.hw_smap_pcf = true;
        s.use_branching = true;
        s.use_vtf = true;
        s.mblur = true;
        s.advancedpp = true;
        s.soft_water = true;
        s.soft_particles = true;
        s.dof = true;
        s.sunshafts_mode = 2;
        s.sun_shafts = 2;
        s.ssao = 3;
        s.ssao_mode = 2;
        s.sun_quality = 2;
        s.steep_parallax = true;
        s.reflections = true;
        s.smaa_quality = 3;
        s.vendor_nvidia = true;
        s.sm_5 = true;
        // The validator does not link xrEngine: keep equal to ShaderBus::version().
        s.shader_bus = 8;
        // A device with VK_KHR_fragment_shading_rate.
        s.shading_rate = true;
        return s;
    }

    // What the console variables' built-in defaults add on top of EngineBase() or change in it, on NVIDIA.
    // AMD differs by its vendor define alone. r3_minmax_sm autodetect with sun shafts at 2 turns the min/max
    // shadow map arms on for both. Any other vendor gets no vendor define and keeps those arms off.
    static void EngineDefaults(R5_ShaderDefineSettings& s)
    {
        s.sun_quality = 1;
        s.minmax_sm = true;
        s.ssfx_rain_quality = 2;
        s.ssfx_ssr_quality = 0;
        s.ssfx_water_quality = 1;
        s.ssfx_water_parallax = 2;
        s.ssfx_il_quality = 32;
        s.ssfx_ao_quality = 4;
        s.ssfx_pom_refine = 0;
        s.ssfx_terrain_pom_refine = 0;
        s.ssfx_sss_dir_quality = 12;
        s.ssfx_sss_omni_quality = 4;
    }

    static void SsfxLow(R5_ShaderDefineSettings& s)
    {
        s.ssfx_ssr_quality = 0;
        s.ssfx_water_quality = 0;
        s.ssfx_water_parallax = 0;
        s.ssfx_il_quality = 16;
        s.ssfx_ao_quality = 2;
        s.ssfx_pom_refine = 0;
        s.ssfx_terrain_pom_refine = 0;
        s.ssfx_sss_dir_quality = 1;
        s.ssfx_sss_omni_quality = 1;
    }

    static void SsfxMid(R5_ShaderDefineSettings& s)
    {
        s.ssfx_rain_quality = 2;
        s.ssfx_int_grass = 1;
        s.ssfx_ssr_quality = 3;
        s.ssfx_water_quality = 2;
        s.ssfx_water_parallax = 2;
        s.ssfx_il_quality = 16;
        s.ssfx_ao_quality = 4;
        s.ssfx_pom_refine = 1;
        s.ssfx_terrain_pom_refine = 1;
        s.ssfx_sss_dir_quality = 12;
        s.ssfx_sss_omni_quality = 6;
    }

    static void SsfxMax(R5_ShaderDefineSettings& s)
    {
        s.ssfx_rain_quality = 2;
        s.ssfx_int_grass = 1;
        s.ssfx_ssr_quality = 5;
        s.ssfx_water_quality = 4;
        s.ssfx_water_parallax = 3;
        s.ssfx_il_quality = 64;
        s.ssfx_ao_quality = 8;
        s.ssfx_pom_refine = 1;
        s.ssfx_terrain_pom_refine = 1;
        s.ssfx_sss_dir_quality = 24;
        s.ssfx_sss_omni_quality = 12;
    }

    bool BuildPresets(const std::string& selector, std::vector<Preset>& out, std::string& err)
    {
        out.clear();

        R5_ShaderDefineSettings defaults = EngineBase();
        EngineDefaults(defaults);

        Preset engine;
        engine.name = "engine-default";
        engine.defines = Emit(defaults);

        defaults.vendor_nvidia = false;
        defaults.minmax_sm = false;
        Preset intel;
        intel.name = "engine-default-intel";
        intel.defines = Emit(defaults);

        R5_ShaderDefineSettings low = EngineBase();
        SsfxLow(low);
        Preset vanilla;
        vanilla.name = "vanilla";
        vanilla.defines = Emit(low);

        R5_ShaderDefineSettings mid = EngineBase();
        SsfxMid(mid);
        Preset sss23;
        sss23.name = "gamma-sss23";
        sss23.defines = Emit(mid);

        // The engine never defines SSFX_BLOOM: a bloom pack does, in check_screenspace_BLOOM.h.
        // Forced here so that its arms are compiled.
        const Define ssfxBloom = {"SSFX_BLOOM", "1"};

        Preset bloom;
        bloom.name = "gamma-bloom";
        bloom.defines = sss23.defines;
        bloom.defines.push_back(ssfxBloom);

        R5_ShaderDefineSettings max = EngineBase();
        SsfxMax(max);
        Preset sss24;
        sss24.name = "sss24";
        sss24.defines = Emit(max);
        sss24.defines.push_back(ssfxBloom);

        // One preset per shadow-map bucket. The engine compiles the point-face shadow-sampling
        // elements and the volumetric passes once per SMAP_size rung (g_r5_smap_bucket_sizes in
        // r5_rendertarget_accum_volume.cpp), so every rung is its own compile target: the 2048 default
        // above (the spot atlas edge) never reaches the 768, 1280 or 1536 bodies. Each rung is
        // emitted as plain decimal (never %04d).
        static const uint32_t smapBuckets[] = {768, 1024, 1280, 1536};
        auto smapPreset = [&low](uint32_t size)
        {
            R5_ShaderDefineSettings s = low;
            s.smap_size = size;
            Preset p;
            p.name = "smap-" + std::to_string(size);
            p.defines = Emit(s);
            return p;
        };

        if (selector == "none")
        {
            Preset none;
            none.name = "none";
            out.push_back(none);
        }
        else if (selector == "engine-default")
            out.push_back(engine);
        else if (selector == "engine-default-intel")
            out.push_back(intel);
        else if (selector == "vanilla")
            out.push_back(vanilla);
        else if (selector == "gamma-sss23")
            out.push_back(sss23);
        else if (selector == "gamma-bloom")
            out.push_back(bloom);
        else if (selector == "sss24")
            out.push_back(sss24);
        else if (selector == "smap-buckets")
        {
            for (uint32_t size : smapBuckets)
                out.push_back(smapPreset(size));
        }
        else if (selector == "all")
        {
            out.push_back(engine);
            out.push_back(intel);
            out.push_back(vanilla);
            out.push_back(sss23);
            out.push_back(bloom);
            out.push_back(sss24);
        }
        else
        {
            err = "unknown preset '" + selector +
                  "' (engine-default, engine-default-intel, vanilla, gamma-sss23, gamma-bloom, sss24, smap-buckets, all, none)";
            return false;
        }
        return true;
    }

    // ---------------------------------------------------------------------------
    // Per-shader permutations. The engine adds these per blender pass
    // (addShaderOption) rather than globally, so the base compile cannot see them:
    //   skinning  - SKIN_0..SKIN_4 for the skinned model vertex shaders
    //   tessellation - TESS_PN / TESS_HM on the deffer_* family and dx11\tess*
    //   static lighting - USE_LM_HEMI / USE_TDETAIL / USE_TDETAIL_BUMP on deffer_*
    // ---------------------------------------------------------------------------
    static bool Contains(const std::string& s, const char* needle)
    {
        return s.find(needle) != std::string::npos;
    }

    static Variant MakeVariant(const char* label, std::initializer_list<const char*> names)
    {
        Variant v;
        v.label = label;
        for (const char* n : names)
        {
            Define d;
            d.name = n;
            d.value = "1";
            v.extra.push_back(d);
        }
        return v;
    }

    DefineList MergeDefines(const DefineList& base, const DefineList& extra)
    {
        DefineList out = base;
        for (const Define& e : extra)
        {
            size_t at = out.size();
            for (size_t i = 0; i < out.size(); ++i)
            {
                if (out[i].name == e.name)
                {
                    at = i;
                    break;
                }
            }
            if (e.value.empty())
            {
                if (at < out.size())
                    out.erase(out.begin() + std::ptrdiff_t(at));
            }
            else if (at < out.size())
                out[at].value = e.value;
            else
                out.push_back(e);
        }
        return out;
    }

    std::vector<Variant> VariantsFor(const std::string& key, const std::string& source, bool permute)
    {
        std::vector<Variant> v;
        v.push_back(Variant()); // base permutation

        if (!permute)
            return v;

        const size_t slash = key.rfind('/');
        const std::string file = slash == std::string::npos ? key : key.substr(slash + 1);
        const bool isVs = EndsWith(key, ".vs");
        const bool isDeffer = file.compare(0, 7, "deffer_") == 0;
        const bool isTess = Contains(key, "/dx11/tess") || EndsWith(key, ".hs") || EndsWith(key, ".ds");

        // Skinned model vertex shaders. The file name or its own text names the skinning.
        if (isVs && (Contains(file, "model") || Contains(file, "skin") || Contains(source, "SKIN_")))
        {
            static const char* const skins[] = {"SKIN_0", "SKIN_1", "SKIN_2", "SKIN_3", "SKIN_4"};
            for (const char* s : skins)
            {
                // SKIN_NONE is part of the base set; a skinned permutation replaces it
                Variant sv = MakeVariant(s, {s});
                Define none;
                none.name = "SKIN_NONE";
                none.value = ""; // empty value = "remove from the base set"
                sv.extra.push_back(none);
                v.push_back(sv);
            }
        }

        if (isDeffer || isTess)
        {
            v.push_back(MakeVariant("TESS_PN", {"TESS_PN"}));
            v.push_back(MakeVariant("TESS_HM", {"TESS_HM"}));
        }
        if (isDeffer)
            v.push_back(MakeVariant("LM_HEMI+TDETAIL", {"USE_LM_HEMI", "USE_TDETAIL", "USE_TDETAIL_BUMP"}));

        // HBAO (r2_ssao_hbao, off by default). Not part of the base set because it
        // is a console flag; these are the engine's AO defines with it on, without
        // half data or the AMD vectorized path.
        // ssao_blur.ps only mentions USE_HBAO in an #ifndef and fails the same way
        // with or without the define, so the variant would just duplicate its failure.
        const bool ssaoBlur = key.size() >= 12 && 0 == key.compare(key.size() - 12, 12, "ssao_blur.ps");
        if (!ssaoBlur && (Contains(source, "USE_HBAO") || Contains(source, "ssao_hbao")))
        {
            R5_ShaderDefineSettings ao;
            ao.ssao_hbao = true;
            Variant hv;
            hv.label = "HBAO";
            r5_emit_ao_defines(ao, AppendTo(hv.extra));
            v.push_back(hv);
        }

        return v;
    }

} // namespace r5v
