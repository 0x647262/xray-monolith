// r5_corpus_shader.h : SPIR-V acquisition for every mounted shader, and the direct load of a DEPLOYED corpus shader.
//
// A corpus shader lives in the install as r3\<name>.<ext> under $game_shaders$ (the
// mod-authoring surface), as opposed to the LPCSTR literals R5's own passes embed. The
// source comes off the VFS, so the MO2/overlay resolution FS already performs decides
// WHICH body compiles, and it carries the normal R5 option/quality define set into both
// the compile and the cache key, as CRender::shader_compile does for every other shader.
//
// CResourceManager::_CreatePS (vkResourceManager_Resources.cpp) is the R4-parity entry,
// but it fills a registered SVS/SPS owned by the resource manager. R5's own passes want a
// bare module plus reflection that they hold and destroy themselves, with no registry
// entry and no ref-counted shader object. This is that path; implementation in
// r5_corpus_shader.cpp.

#pragma once

#include <functional>

#include "../xrRenderVK/vkHW.h" // VkShaderModule

class R_constant_table;
struct VK_StageReflection;

// Compiles r3\<name><ext> off $game_shaders$ for `target` and hands back the module plus
// its reflection, merged into `table` at `stage` (RC_dest_*) and also reported separately
// through `out_stage`: vs_stage.inputs is the only record of the vertex layout once the
// module is gone, so the caller needs the per-stage view.
//
// `defines` feeds the compile AND the cache key, so two configurations of the same source
// never collide in the .spv cache. Cache hits skip DXC entirely.
//
// Returns false, after logging why, when the shader is not in this install, fails to
// compile, or fails to produce a module or reflection. On failure `out_module` is
// VK_NULL_HANDLE; a module that reflected badly is destroyed inside the call.
bool r5_corpus_shader_load(LPCSTR name, LPCSTR ext, LPCSTR target, u32 stage,
                           const xr_vector<std::pair<shared_str, shared_str>>& defines,
                           VkShaderModule& out_module, R_constant_table& table,
                           VK_StageReflection& out_stage);

// Builds the caller's object from one SPIR-V blob, which the acquisition owns and frees.
// A failure must leave nothing behind: a cached blob that fails is recompiled from source
// and handed over again.
using R5_SpvConsumer = std::function<HRESULT(const void* spv, u32 spv_size)>;

// One shader request. All six fields feed the cache keys; `name` is one of them because
// the shim has name-gated rules.
struct R5_SpvRequest
{
    LPCSTR name;
    LPCSTR source;
    u32 source_len;
    LPCSTR entry;
    LPCSTR target;
    const xr_vector<std::pair<shared_str, shared_str>>& defines;
};

// What r5_acquire_spv did. Filled as it runs, so the consumer may read it.
struct R5_SpvOutcome
{
    xr_string key;               // .spv cache key of the blob
    xr_string prepare_log;       // preprocessor text: errors if it failed, else warnings
    xr_string compile_log;       // the same for code generation
    bool have_spv = false;       // the last blob handed over is the answer (cached or compiled)
    bool from_manifest = false;  // it came off the include-closure manifest, with no preprocess
    bool compiled = false;       // code generation ran
    bool cache_rejected = false; // the consumer failed on a cached blob, which was recompiled
    bool recorded = false;       // written to the manifest in memory; the caller flushes
};

// The one cache and compile sequence: the include-closure manifest first (no DXC
// preprocess on a warm start), then Prepare -> .spv cache -> compile and store. Returns
// the consumer's result, or the preprocessor's or compiler's failure when out.have_spv is
// false.
HRESULT r5_acquire_spv(const R5_SpvRequest& request, const R5_SpvConsumer& consume, R5_SpvOutcome& out);

// r5_acquire_spv for a corpus source the caller already opened off the VFS, entry "main".
// The file is not closed here. Returns false when nothing was built: `out_error` carries
// the compiler's text, or is empty when `consume` failed on the blob; the caller logs it
// under its own prefix.
//
// A request that produced SPIR-V is also recorded (name, target, defines, source spelling
// r3\<name><ext>) in the shader recipe store that r5_shader_recipes_start_background
// replays. `ext` is that source's extension; null derives it from `target` (vs_ -> ".vs",
// ps_ -> ".ps", ...), right for every caller that opens r3\<name><ext> with the extension
// its stage implies.
bool r5_corpus_acquire_spv(LPCSTR name, LPCSTR target, IReader* file,
                           const xr_vector<std::pair<shared_str, shared_str>>& defines,
                           const R5_SpvConsumer& consume, xr_string& out_error,
                           LPCSTR ext = nullptr);

// Starts the background pass over the recorded shader requests (VK_ShaderCache recipes):
// one low-priority thread that, for every request whose SPIR-V is not in the cache under
// the CURRENT compiler key, reopens the source off $game_shaders$ and compiles it as a
// main-thread request would. That keeps a new build or DXC (every key changes) from turning
// each first use of a shader into a main-thread compile. Call after the level's own prewarm.
// A pass still running is left alone; a no-op without a loaded compiler. Stop it with
// VK_ShaderCache::StopRecipeWarm() before level teardown; compiler teardown stops it itself.
void r5_shader_recipes_start_background();

// The same replay for a level load: run to the end on up to 8 threads before it returns, and only the define sets
// of this session and the last one. Call before the level asks for its shaders. A no-op without a loaded compiler.
void r5_shader_recipes_run_for_load();

// Attaches the engine's standard constant binders (CBlender_Compile::ApplyStandardMapping:
// the static registry plus the per-renderer list registered through
// CResourceManager::RegisterConstantSetup) to a table built by REFLECTION rather than
// recorded by a blender pass. Without it every constant in such a table has a null handler,
// so CBackend::set_Constants uploads nothing for it and the shader reads whatever the
// previous draw left in the ring (stale camera-space matrices, eye position, fog).
//
// Only constants that a stage reads are bound, so the call must follow the last reflection
// into the table. r5_corpus_shader_load calls this on its own success branch, after every
// STAGE, so a mounted table is never published unbound; re-applying is idempotent, and names
// an earlier stage bound keep the handler they have. A path that reflects a stage without the
// corpus loader (straight off a parse_vk), or merges tables (merge does not copy handlers),
// owes the same call afterwards.
//
// Only R_constant::handler fields are written; entries, order, blocks and refcounts are
// untouched. A per-pass set_c issued after set_Constants still wins: it writes the constant
// ring directly instead of going through the handler.
void r5_attach_standard_binders(R_constant_table& table);

// Invariant over a COMPLETE table, checked when RenderDebug::Enabled() (-dxdebug or
// -vkdebug): reports and counts every standard constant the table reads and leaves
// unbound. Returns 0 without the flag, and 0 when the table is sound, so a caller can fold
// it straight into a gate.
//
// `who` labels the table in the report. Run it once, after the LAST stage has merged:
// r5_attach_standard_binders is per-stage, so checking from inside it would re-report the
// same name on every merge.
//
// m_inv_V and screen_res are in the static registry; pos_decompression_params is in the
// per-renderer list, which CRender::create fills before it compiles any shader. So one a
// stage reads is always required.
u32 r5_verify_standard_binders(R_constant_table& table, LPCSTR who);
