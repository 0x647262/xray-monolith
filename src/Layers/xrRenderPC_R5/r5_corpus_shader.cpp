// r5_corpus_shader.cpp - standard binder attach/verify for reflected tables, SPIR-V
// acquisition and the direct corpus shader load. Contract in r5_corpus_shader.h.

#include "stdafx.h"
#include "../xrRenderVK/vkShaderCompiler.h"
#include "r5_corpus_shader.h"
#include "../xrRenderVK/vkShaderCache.h"
#include "../xrRenderVK/vkLog.h"
#include "../xrRenderVK/vkDebugGate.h" // RenderDebug::Enabled
#include "../xrRenderVK/vkConstantTable.h"

//////////////////////////////////////////////////////////////////////////
// Standard constant binders for a REFLECTED table. Contract in r5_corpus_shader.h.
//
// A table built from SPIR-V has never been through a blender pass, so every R_constant in
// it has handler == nullptr and CBackend::set_Constants has nothing to call. Routing
// through CBlender_Compile::ApplyStandardMapping reuses the engine's one name->handler
// registry (the static list plus DEV's per-renderer setup list) instead of growing a second.

// RenderDebug::Enabled() invariant, declared in r5_corpus_shader.h: a name the standard
// mapping owns and some stage reads must carry a handler by the time its table is complete. A null
// handler is a silent defect on screen (stale matrices from m_inv_V, a wrong NDC map from
// screen_res, a collapsed view-space reconstruction from pos_decompression_params), so it
// is named at load time.
//
// Not run from r5_attach_standard_binders: that runs once per STAGE, and a table whose
// stages are still arriving would report the same name on every merge.
u32 r5_verify_standard_binders(R_constant_table& table, LPCSTR who)
{
    if (!RenderDebug::Enabled())
        return 0;

    static const LPCSTR required[] = {"m_inv_V", "screen_res", "pos_decompression_params"};
    u32 violations = 0;

    for (LPCSTR name : required)
    {
        const R_constant* C = table.get(name);
        if (!C || !C->used || C->handler)
            continue;
        ++violations;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "  ! %s: reflected %s has no binder - it will read the previous draw's value", who, name);
    }

    return violations;
}

void r5_attach_standard_binders(R_constant_table& table)
{
    CBlender_Compile::ApplyStandardMapping(table);
}

//////////////////////////////////////////////////////////////////////////
// SPIR-V acquisition. Declared in r5_corpus_shader.h.

HRESULT r5_acquire_spv(const R5_SpvRequest& request, const R5_SpvConsumer& consume, R5_SpvOutcome& out)
{
    //	The include-closure manifest names the .spv for this exact (raw source, name, defines, entry, profile, compiler,
    //	options) without running the preprocessor. A hit needs every recorded include to still have the hash it had;
    //	anything else (a miss, an edited header, a missing or unusable .spv, a blob the consumer fails on) falls through
    //	to Prepare, which records the fresh answer. `fastKey` is 0 only when the cache is off.
    u64 fastKey = 0;
    xr_string rejectedKey;
    if (VK_ShaderCache::LookupPrepared(request.name, request.source, request.source_len, request.entry, request.target,
                                       request.defines, fastKey, out.key))
    {
        u32 size = 0;
        if (void* spv = VK_ShaderCache::Load(out.key.c_str(), size))
        {
            out.have_spv = out.from_manifest = true;
            const HRESULT hr = consume(spv, size);
            xr_free(spv);
            if (SUCCEEDED(hr))
                return hr;
            out.have_spv = out.from_manifest = false;
            rejectedKey = out.key;
        }
    }

    //	Preprocess once: applies the shim and the include chain and folds in the defines, so the cache key and the code
    //	generation see the same retained bytes.
    xr_string prepared;
    VK_IncludeClosure closure;
    HRESULT hr_prep;
    {
        //	Not inside Prepare: the content of vkShaderCompiler.cpp is part of the shader cache key.
        PROF_EVENT("VK::PrepareDXC", PROF_CAT(Rendering));
        hr_prep = ShaderCompilerVK.Prepare(request.name, request.source, request.source_len, request.entry,
                                           request.target, request.defines, prepared, &out.prepare_log, &closure);
    }
    if (FAILED(hr_prep))
        return hr_prep;

    out.key.clear();
    VK_ShaderCache::ComputeKey(prepared.c_str(), (UINT)prepared.size(), request.entry, request.target, request.defines,
                               out.key);

    //	Called for a cached .spv once the consumer took it, and for a fresh one right after Store, before the consumer
    //	has seen it. Store does not report a failed write; the record then names a missing file, which the next Load
    //	treats as a miss, or an older one the consumer refused, which it refuses again.
    const auto record = [&]()
    {
        if (!fastKey)
            return;
        VK_ShaderCache::RecordPrepared(fastKey, out.key, closure);
        out.recorded = true;
    };

    u32 size = 0;
    void* spv = nullptr;
    //	The blob the manifest named was refused already; do not offer it to the consumer again.
    out.cache_rejected = !rejectedKey.empty() && rejectedKey == out.key;
    if (!out.cache_rejected)
        spv = VK_ShaderCache::Load(out.key.c_str(), size);
    if (spv)
    {
        out.have_spv = true;
        const HRESULT hr = consume(spv, size);
        xr_free(spv);
        if (SUCCEEDED(hr))
        {
            record();
            return hr;
        }
        out.cache_rejected = true;
        out.have_spv = false;
    }
    //	R4's cache-hit retry (r4.cpp): a blob this driver cannot use is compiled afresh from the same prepared bytes;
    //	the Store below overwrites the key.
    if (out.cache_rejected)
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::DedicatedOnly,
                    "VK: cache load_error %s (%s), recompiling", request.name, out.key.c_str());

    out.compiled = true;
    size = 0;
    const HRESULT hr = ShaderCompilerVK.CompilePrepared(request.name, prepared.c_str(), (UINT)prepared.size(),
                                                        request.entry, request.target, &spv, &size, &out.compile_log);
    if (FAILED(hr))
        return hr;
    if (!spv || !size)
    {
        xr_free(spv);
        return E_FAIL;
    }
    VK_ShaderCache::Store(out.key.c_str(), spv, size);
    record();
    out.have_spv = true;
    const HRESULT hr_consume = consume(spv, size);
    xr_free(spv);
    return hr_consume;
}

bool r5_corpus_acquire_spv(LPCSTR name, LPCSTR target, IReader* file,
                           const xr_vector<std::pair<shared_str, shared_str>>& defines,
                           const R5_SpvConsumer& consume, xr_string& out_error, LPCSTR ext)
{
    out_error.clear();
    R5_SpvOutcome out;
    const HRESULT hr = r5_acquire_spv({name, (LPCSTR)file->pointer(), u32(file->length()), "main", target, defines},
                                      consume, out);
    if (!out.have_spv)
    {
        const xr_string& log = out.compiled ? out.compile_log : out.prepare_log;
        out_error = log.empty() ? "compile failed" : log;
        return false;
    }
    //	Only a request that produced SPIR-V is worth asking for again.
    VK_ShaderCache::RecordRecipe(name, name, ext, target, "main", defines);
    //	Flushed here: only CRender::shader_compile's records have a later flush of their own.
    if (out.recorded)
        VK_ShaderCache::FlushManifestBatched();
    return SUCCEEDED(hr);
}

//////////////////////////////////////////////////////////////////////////
// Recipe replay pass: VK_ShaderCache calls r5_recipe_compile per recipe from the
// low-priority background recipe thread, or concurrently from the calling thread and
// pool workers during RunRecipeWarm. Contract in r5_corpus_shader.h.
//
// It runs the main thread's own acquisition (r5_acquire_spv) on the same source bytes
// (opened off $game_shaders$ so MO2/overlay order picks the body), name, entry, target and
// define pairs, so the SPIR-V and cache entries it leaves are the ones the main thread
// would have written. The manifest is left for the pass to write (one write per batch).
//
// Thread safety: runs on the background recipe thread (or concurrently on the calling
// thread and up to R5_RECIPE_LOAD_WORKERS - 1 pool workers during RunRecipeWarm),
// alongside the main thread and the prewarm/PPL workers. ShaderCompilerVK.Prepare/CompilePrepared
// are callable from any thread
// (each thread owns its DXC pair; the module lock is held shared per call, see
// vkShaderCompiler.h). VK_ShaderCache's tables are leaf-locked and .spv/manifest writes are
// atomic renames. Nothing here touches the device, the resource manager or render state. A
// main-thread request for a shader this thread is compiling compiles it a second time (each
// Store is a whole-file rename of identical bytes); that is accepted over serialising the two.

// Opens the recipe's source the way its original caller did: r3\<source><ext>
// under $game_shaders$. A resource-manager shader whose name carried the
// skinning suffix ("<name>_<n>") is opened as the unsuffixed file, as
// CResourceManager::_CreateVS does.
static IReader* r5_recipe_open_source(const VK_ShaderRecipe& recipe)
{
    string_path rel, full;
    const auto open = [&](LPCSTR source) -> IReader*
    {
        xr_strcpy(rel, "r3\\");
        xr_strcat(rel, source);
        if (!FS.exist(full, "$game_shaders$", rel, recipe.ext.c_str()))
            return nullptr;
        return FS.r_open(full);
    };

    if (IReader* file = open(recipe.source.c_str()))
        return file;
    const size_t n = recipe.source.size();
    if (n > 2 && recipe.source[n - 2] == '_' && recipe.source[n - 1] >= '0' && recipe.source[n - 1] <= '9' &&
        recipe.source.find('(') == xr_string::npos)
        return open(recipe.source.substr(0, n - 2).c_str());
    return nullptr;
}

static VK_RecipeResult r5_recipe_compile(const VK_ShaderRecipe& recipe)
{
    if (!ShaderCompilerVK.IsLoaded())
        return VK_RecipeResult::Aborted;

    IReader* file = r5_recipe_open_source(recipe);
    if (!file)
        return VK_RecipeResult::SourceMissing;

    xr_vector<std::pair<shared_str, shared_str>> defines;
    defines.reserve(recipe.defines->size());
    for (const auto& d : *recipe.defines)
        defines.emplace_back(shared_str(d.first.c_str()), shared_str(d.second.c_str()));

    //	Cheap answer first: the manifest names the .spv under the current key and the file
    //	is there, so there is nothing to do.
    {
        u64 fastKey = 0;
        xr_string cacheKey;
        if (VK_ShaderCache::LookupPrepared(recipe.name.c_str(), (LPCSTR)file->pointer(), file->length(),
                                           recipe.entry.c_str(), recipe.target.c_str(), defines, fastKey, cacheKey) &&
            VK_ShaderCache::Contains(cacheKey.c_str()))
        {
            FS.r_close(file);
            return VK_RecipeResult::Cached;
        }
    }

    R5_SpvOutcome out;
    HRESULT hr;
    {
        PROF_EVENT_DYNAMIC(recipe.name.c_str());
        hr = r5_acquire_spv({recipe.name.c_str(), (LPCSTR)file->pointer(), u32(file->length()), recipe.entry.c_str(), recipe.target.c_str(), defines}, [](const void*, u32)
                            {
                                return S_OK;
                            },
                            out);
    }
    FS.r_close(file);
    //	Load() parks the module it just reflected in a per-thread slot for the
    //	Parse that normally follows; nothing follows here.
    VK_ConstantTable::StashModule(nullptr);

    if (out.have_spv)
        return out.compiled ? VK_RecipeResult::Compiled : VK_RecipeResult::Cached;
    //	A compiler torn down under us is not this shader's fault.
    if (!ShaderCompilerVK.IsLoaded())
        return VK_RecipeResult::Aborted;

    //	The failure code, when it was the compiler's or an I/O step's rather than the source's.
    const HRESULT environmental = R5_IsEnvironmentalFailure(hr) ? hr : S_OK;
    //	One line, first line of the diagnostic only: DXC text can run to pages.
    xr_string error = out.compiled ? out.compile_log : out.prepare_log;
    if (error.empty())
        error = "compile failed";
    const size_t eol = error.find('\n');
    if (eol != xr_string::npos)
        error.resize(eol);
    if (error.size() > 200)
        error.resize(200);
    //	Not the source's fault (no DXC instance, out of memory, an unreadable include, a DXC
    //	older than the one that recorded it): the recipe stays and is retried. A healthy
    //	compiler declining this one shader (storage image without a format) is also kept, but
    //	counted apart: the compiler already logged the first refusal.
    if (R5_IsUnsupportedByCompiler(environmental))
        return VK_RecipeResult::Unsupported;
    if (FAILED(environmental))
    {
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK recipes: %s (%s) not rebuilt, compiler or I/O failure - keeping it: %s", recipe.name.c_str(),
                    recipe.target.c_str(), error.c_str());
        return VK_RecipeResult::Transient;
    }
    RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK recipes: %s (%s) does not compile, dropping it: %s", recipe.name.c_str(), recipe.target.c_str(),
                error.c_str());
    return VK_RecipeResult::Failed;
}

static constexpr u32 R5_RECIPE_LOAD_WORKERS = 8u;

void r5_shader_recipes_run_for_load()
{
    if (!ShaderCompilerVK.IsLoaded())
        return;
    VK_ShaderCache::RunRecipeWarm(&r5_recipe_compile,
                                  std::min<u32>(R5_RECIPE_LOAD_WORKERS, std::max<u32>(1u, CPU::ID.n_threads)));
}

void r5_shader_recipes_start_background()
{
    //	Never initialises the compiler: a level load that got here without one has
    //	no shaders to speak of, and starting DXC from a background request would
    //	race the teardown that ends it.
    if (!ShaderCompilerVK.IsLoaded())
        return;
    //	The load is over: write what the batching still holds. The pass writes at its own end, minutes away on
    //	a cold cache.
    VK_ShaderCache::FlushManifest();
    VK_ShaderCache::StartRecipeWarm(&r5_recipe_compile);
}

//////////////////////////////////////////////////////////////////////////
// The direct load of a DEPLOYED corpus shader: r3\<name><ext> off $game_shaders$
// (whatever body the VFS/overlay order resolves to), handing back the module plus its
// reflection merged into `table`. Declared in r5_corpus_shader.h.
//
// Not routed through create_shader_vk: that fills an SVS/SPS owned by a CResourceManager
// shader map, and the callers here (R5's corpus passes) hold caller-owned
// VkShaderModules. On every failure `out_module` is VK_NULL_HANDLE: a module
// this call created but could not reflect is destroyed here.
bool r5_corpus_shader_load(LPCSTR name, LPCSTR ext, LPCSTR target, u32 stage,
                           const xr_vector<std::pair<shared_str, shared_str>>& defines,
                           VkShaderModule& out_module, R_constant_table& table,
                           VK_StageReflection& out_stage)
{
    out_module = VK_NULL_HANDLE;
    string_path rel, full;
    xr_strcpy(rel, "r3\\");
    xr_strcat(rel, name);
    if (!FS.exist(full, "$game_shaders$", rel, ext))
    {
        //	Direct corpus loads fail closed. R4's ResourceManager substitutes stub_default for
        //	a missing source, which is only safe for the resource manager's expected
        //	interface: this loader's reflection feeds a caller-owned vertex layout and
        //	pipeline, and a generic stub can have incompatible varyings.
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "  - %s%s not in this install (direct corpus load refused)", name, ext);
        return false;
    }

    IReader* file = FS.r_open(full);
    if (!file)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "  - FAIL %s%s: source could not be opened (direct corpus load refused)", name, ext);
        return false;
    }

    xr_string acquireError;
    const bool ok = r5_corpus_acquire_spv(name, target, file, defines, [&](const void* spv, u32 spvSize) -> HRESULT
                                          {
                                              out_module = HWVK.CreateShaderModule(spv, spvSize, name);
                                              if (VK_NULL_HANDLE == out_module)
                                                  return E_FAIL;
                                              if (table.parse_vk(spv, spvSize, stage, &out_stage))
                                                  return S_OK;
                                              HWVK.DestroyShaderModule(out_module);
                                              out_module = VK_NULL_HANDLE;
                                              return E_FAIL;
                                          },
                                          acquireError, ext);
    FS.r_close(file);

    if (ok)
    {
        //	Attach the standard handlers (as R4 does before publishing a constant table) to
        //	every name a stage reflected into this table so far reads, including a name an earlier
        //	stage only declared and this one reads; names already bound keep their handler.
        r5_attach_standard_binders(table);
    }
    else
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "  - FAIL %s%s: %s", name, ext, acquireError.empty() ? "module or reflection" : acquireError.c_str());
    }
    return ok;
}
