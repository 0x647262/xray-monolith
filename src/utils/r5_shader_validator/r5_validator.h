// r5_validator.h : declarations shared by the offline R5 shader validator.
//
// Everything here is standalone: no xrCore, no xrRender, no Vulkan device.
// The engine sources it compiles are vkShaderShim.cpp (see
// r5_standalone_shim.h), vkInterfaceFill.cpp, vkFxcLink.cpp and r5_hdr10_screenshot.cpp.

#pragma once

#include "r5_standalone_shim.h"
#include "vkBindingLayout.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace r5v
{

    // ---------------------------------------------------------------------------
    // text / file helpers
    // ---------------------------------------------------------------------------
    // Lower case, '\\' -> '/', leading "./" stripped: the VFS key spelling.
    std::string ToLowerSlash(const std::string& s);
    bool ReadFile(const std::string& path, std::string& out);
    // Creates or replaces `path`. FALSE when it cannot be opened or written in full.
    bool WriteBytes(const std::string& path, const void* data, size_t size);
    bool EndsWith(const std::string& s, const char* suffix);
    // printf into a std::string (1 KiB cap).
    std::string Fmt(const char* format, ...);

    // ---------------------------------------------------------------------------
    // VFS: the shader tree the engine would see, as key -> real file.
    //   key = path under gamedata\shaders, lower case, '/' separators ("r3/common.h").
    // Layers are applied in call order, a later layer replacing an earlier file.
    // Read-only once built, so workers share it without locking.
    // ---------------------------------------------------------------------------
    struct VfsStats
    {
        uint32_t baseFiles = 0;
        uint32_t vfsEntries = 0; // gamedata\shaders lines seen in vfs.txt
        uint32_t fromMods = 0;   // of those, resolved to a mod file
        uint32_t missing = 0;    // owner folder or file not on disk
        std::vector<std::string> missingSample;
        uint32_t overlayFiles = 0;
    };

    class Vfs
    {
    public:
        // The unpacked shaders.db0 tree. Accepts the shaders root itself, or a
        // directory above it (gamedata, or one holding shaders\).
        bool AddBase(const std::string& dir, VfsStats& st, std::string& err);
        // vfs.txt from the MO2 VFS dump: "Data\<path>\t(<winning mod>)" per line.
        // Winners other than "(data)" resolve to <modsDir>\<mod>\gamedata\shaders.
        bool AddVfsTxt(const std::string& vfsPath, const std::string& modsDir, VfsStats& st, std::string& err);
        // A directory laid out like gamedata\shaders (or holding gamedata\shaders).
        bool AddOverlay(const std::string& dir, VfsStats& st, std::string& err);

        // nullptr when absent. `key` must already be in key spelling.
        const std::string* Find(const std::string& key) const;
        // Reads the file for `key`. realPath, when given, receives where it came from.
        bool Read(const std::string& key, std::string& out, std::string* realPath = nullptr) const;
        // Include resolution as the engine does it: "r3/<name>" first, then "<name>".
        bool ResolveInclude(const std::string& includeName, std::string& outKey) const;

        // Keys ending in one of `exts` (".ps", ".vs", ...), sorted.
        std::vector<std::string> KeysWithExt(const char* const* exts, size_t extCount) const;
        size_t Size() const
        {
            return m_files.size();
        }

    private:
        // FALSE when a directory under `root` cannot be read.
        bool AddTree(const std::string& root, uint32_t& counter, std::string& err);
        std::unordered_map<std::string, std::string> m_files;
    };

    // ---------------------------------------------------------------------------
    // .s scripts: shader:begin("<vs>", "<ps>") or shader:begin("<vs>", "<gs>", "<ps>")
    // ---------------------------------------------------------------------------
    struct PassPair
    {
        std::string script; // VFS key of the .s file
        std::string vs;
        std::string ps;
        std::string gs;
        uint32_t line = 0;
    };
    void ParseScriptPairs(const std::string& scriptKey, const std::string& text, std::vector<PassPair>& out);

    // ---------------------------------------------------------------------------
    // Define presets (mirror of r5_build_shader_defines for typical setups)
    // ---------------------------------------------------------------------------
    struct Define
    {
        std::string name;
        std::string value;
    };
    typedef std::vector<Define> DefineList;

    struct Preset
    {
        std::string name;
        DefineList defines;
    };
    // selector: engine-default | engine-default-intel | vanilla | gamma-sss23 | gamma-bloom | sss24 | smap-buckets | all | none
    bool BuildPresets(const std::string& selector, std::vector<Preset>& out, std::string& err);

    // One compile permutation of a shader on top of a preset (skinning, tessellation, ...).
    struct Variant
    {
        std::string label; // "" for the base permutation
        DefineList extra;
    };
    // The permutations worth compiling for `key`. `permute` off gives the base only.
    std::vector<Variant> VariantsFor(const std::string& key, const std::string& source, bool permute);

    // `extra` applied over `base`: same name replaces, an empty value removes.
    DefineList MergeDefines(const DefineList& base, const DefineList& extra);

    // ---------------------------------------------------------------------------
    // reflection results
    // ---------------------------------------------------------------------------
    enum Severity
    {
        SEV_INFO = 0,
        SEV_WARN = 1,
        SEV_FAIL = 2,
    };

    struct Issue
    {
        Severity sev = SEV_INFO;
        std::string text;
    };

    // Base scalar type of a stage input/output, for the cross-stage check.
    enum IoBase : uint32_t
    {
        IO_FLOAT = 0,
        IO_SINT = 1,
        IO_UINT = 2,
        IO_OTHER = 3,
    };

    struct IoVar
    {
        uint32_t location = 0;
        uint32_t base = IO_FLOAT;
        uint32_t comps = 4;
        uint32_t arraySize = 0; // elements of the array declared here, 0 = not an array
        uint32_t slots = 1;     // Locations the whole variable takes, matrix columns included
        uint32_t slot = 0;      // which of those sits at `location`
        std::string semantic;   // normalised: upper case, explicit index
    };

    struct StageInfo
    {
        bool compiled = false;
        bool blank = false;       // 0-byte / whitespace-only source: skipped, not failed
        std::string compileError; // DXC's text on failure
        std::vector<IoVar> inputs;
        std::vector<IoVar> outputs;
        uint32_t drawDescriptors = 0; // descriptors of the per-draw set, one per array element (a graphics stage's
                                      // canonical samplers are not in it)
        uint32_t svTargets = 0;       // highest SV_Target slot + 1 (pixel stage)
        uint32_t drops = 0;           // bindings reflection would silently drop
        std::vector<Issue> issues;
    };

    // Parses `spv` with spirv-reflect and fills `out` (inputs/outputs/issues/...).
    // FALSE when the module does not parse; `err` says why.
    bool ReflectSpirv(const std::vector<uint8_t>& spv, R5_VK_StageOrdinal stage, StageInfo& out, std::string& err);

    // Outputs of the stage feeding the pixel shader against its inputs, as the
    // pipeline would see them (VUID-VkGraphicsPipelineCreateInfo-Input-08743 and
    // friends). A mismatch on a semantic written at another Location is a warning:
    // the engine's register retarget may move the input. On an array or a matrix a
    // different shape or type, or a read of more components than are written, is
    // always a failure. A differing semantic name alone is a warning. When
    // `ps` is the engine's repaired copy, `compiled` is the module as compiled, so
    // that an input the zero-fill replaced although the producer writes its semantic
    // is still reported.
    void CrossStageCheck(const StageInfo& producer, const StageInfo& ps, std::vector<Issue>& out,
                         const StageInfo* compiled = nullptr);

    // The engine links a copy of the pixel module in which an input no producer
    // output feeds reads zero and one wider than the output is padded
    // (vkInterfaceFill.cpp). Applies the same passes and reflects the result into
    // `repaired`. FALSE (nothing to repair) when neither pass changes the module.
    bool RepairPixelInputs(const std::vector<uint8_t>& producer, const std::vector<uint8_t>& ps, StageInfo& repaired);

    // Per-draw descriptors of one pass. Past the device's push limit the engine
    // allocates a set instead; past this it cannot write them all and refuses the
    // pipeline. r5_reflect.cpp asserts this equals R5_MaxDescriptorWrites (vkSpvSetRemap.h).
    static const uint32_t MAX_DRAW_DESCRIPTORS = 64;

    // ---------------------------------------------------------------------------
    // DXC
    // ---------------------------------------------------------------------------
    struct DxcShared;

    // Loads dxcompiler.dll (explicitPath, else beside the exe, else the process
    // search path, else %VULKAN_SDK%\Bin) and probes the optional flags.
    DxcShared* LoadDxc(const std::string& explicitPath, std::string& err);
    void UnloadDxc(DxcShared* shared);
    const std::string& DxcPath(const DxcShared* shared);
    bool DxcAcceptsUnknownImageFormat(const DxcShared* shared);

    // The entry point the engine's resource manager picks from the source text
    // (resource_factory::FindVSEntry / FindPSEntry,
    // src/Layers/xrRenderVK/ResourceManagerFactories.h): legacy vertex and pixel
    // shaders name it main_vs_* / main_ps_*, comments count, and of several names
    // the highest model wins. Everything else is "main". `key` carries the stage
    // extension.
    const char* EntryPointFor(const std::string& key, const std::string& source);

    class DxcWorker
    {
    public:
        DxcWorker();
        ~DxcWorker();
        DxcWorker(const DxcWorker&) = delete;
        DxcWorker& operator=(const DxcWorker&) = delete;

        bool Init(const DxcShared* shared, std::string& err);

        enum Result
        {
            COMPILED = 0,
            BLANK = 1, // empty / whitespace-only source: no DXC call
            FAILED_COMPILE = 2,
        };

        // Shims `source` (top level), then compiles EntryPointFor(shaderName) with
        // the engine's canonical DXC arguments. `vfs` resolves #include as the engine does. `optLevel`
        // 0..3 replaces the canonical -O3. spirv receives the module on COMPILED.
        Result Compile(const Vfs& vfs, const std::string& shaderName, const std::string& source,
                       const char* targetProfile, const DefineList& defines, int optLevel,
                       std::vector<uint8_t>& spirv, std::string& errors);

    private:
        struct Impl;
        Impl* m_impl;
    };

    // ---------------------------------------------------------------------------
    // self test (r5_selftest.cpp). Returns the number of failed checks. `dxc` may
    // be null: the live-DXC checks are then skipped and reported as skipped.
    // ---------------------------------------------------------------------------
    int RunSelfTest(const DxcShared* dxc);

    // Mutes Msg() (the shim's log) - used while the self test provokes rules on purpose.
    void SetQuietLog(bool quiet);

    // ---------------------------------------------------------------------------
    // --fxc-link (r5_fxc_link.cpp): FXC register linkage against DXC Locations for
    // every vertex/geometry/domain -> pixel pair, with the engine's own retarget
    // code. Returns 0 pass, 1 expectation broken, 2 setup error.
    // ---------------------------------------------------------------------------
    struct FxcLinkOptions
    {
        std::string pairsFile; // extra pairs, one `vs=<n> ps=<n> [gs=<n>] [ds=<n>] [def=NAME=VALUE]` per line
        std::string srcDir;    // scanned for r_Pass("vs", "ps"[, "gs"]) literals (the engine's src\Layers)
        std::string filter;    // only pairs whose vs or ps path contains this
        std::string emitDir;   // receives the pixel module of every retargeted pair after retarget + fill + pad (for spirv-val),
                               // as <preset>__<vs>__<ps>[.<variant>].ps.spv
        int threads = 0;
        int optLevel = 3;
        bool permute = false; // also the vertex shader's SKIN_n / TESS_* / HBAO variants
        bool verbose = false;
    };
    int RunFxcLink(const DxcShared* dxc, const Vfs& vfs, const std::vector<Preset>& presets, const FxcLinkOptions& opt);

} // namespace r5v
