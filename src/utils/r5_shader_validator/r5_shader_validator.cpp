// r5_shader_validator.cpp : offline VFS shader-permutation validator for R5.
//
// Compiles the shader corpus a GAMMA install would hand the Vulkan renderer -
// the unpacked shaders.db0 tree with the MO2 VFS winners (or overlay
// directories) on top - through the engine's own CShaderShimVK and the
// engine's canonical DXC arguments, then reflects every module with
// spirv-reflect. No engine, no renderer, no Vulkan device.
//
// Checks, per shader permutation:
//   1. CShaderShimVK::Apply + DXC compile (any DXC error fails; 0-byte files
//      are skipped with a warning).
//   2. spirv-reflect: stage binding windows, class mismatches, resource arrays
//      that do not fit their slots, substituted dimensions, unformatted storage
//      images, SV_Target slots >= 4, more per-draw descriptors than the engine
//      can write.
//   3. Per .s pass (shader:begin("vs","ps") or ("vs","gs","ps")): the outputs of
//      the stage before the pixel shader against its inputs, after the engine's
//      zero-fill and padding - the VUID-...-Input-08743 class, caught offline.
//
// Exit code: 0 pass, 1 any failure (warnings too with --strict), 2 bad usage or
// setup, or a file that cannot be read or written.

#include "r5_validator.h"

#include <spirv_reflect.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>

BOOL g_vkdebug = FALSE;

static std::mutex g_logMutex;
static bool g_quietLog = false;

void Msg(const char* format, ...)
{
    char buf[2048];
    va_list args;
    va_start(args, format);
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    buf[sizeof(buf) - 1] = 0;
    if (g_quietLog)
        return;
    std::lock_guard<std::mutex> lock(g_logMutex);
    fprintf(stderr, "%s\n", buf);
}

namespace r5v
{
    void SetQuietLog(bool quiet)
    {
        g_quietLog = quiet;
    }
} // namespace r5v

using namespace r5v;

namespace
{

    struct Options
    {
        std::string base;
        std::vector<std::string> vfsFiles;
        std::string mods;
        std::vector<std::string> overlays;
        std::string dxc;
        std::string preset = "gamma-sss23";
        std::string jsonPath;
        std::string filter;
        std::string emitSpv; // directory receiving every compiled module as <key>.spv
        FxcLinkOptions fxc;  // --fxc-pairs / --fxc-src / threads / opt / permute / verbose
        bool fxcLink = false;
        DefineList userDefines;
        int threads = 0;
        int opt = 3;
        bool permute = false;
        bool strict = false;
        bool verbose = false;
        bool noPairs = false;
        bool includeMsaa = false;
        bool selftest = false;
        bool help = false;
    };

    void PrintUsage()
    {
        fputs(
            "r5_shader_validator - offline R5 shader permutation validator\n"
            "\n"
            "  --base <dir>         unpacked shaders.db0 tree (e.g. C:\\Anomaly\\tools\\_unpacked\\shaders)\n"
            "  --vfs <vfs.txt>      MO2 VFS dump; repeatable. Winners resolve under --mods\n"
            "  --mods <dir>         MO2 mods directory for --vfs (default <vfs dir>\\mods; required when that does not exist)\n"
            "  --overlay <dir>      directory laid out like gamedata\\shaders; repeatable, later wins\n"
            "  --dxc <dll>          dxcompiler.dll (default: beside the exe, PATH, %VULKAN_SDK%\\Bin)\n"
            "  --preset <name>      engine-default | engine-default-intel | vanilla | gamma-sss23 | gamma-bloom | sss24\n"
            "                       | smap-buckets | all | none\n"
            "                       (default gamma-sss23; engine-default = every console variable at its built-in value on\n"
            "                       NVIDIA, engine-default-intel = the same on Intel; none = no base defines, only --define)\n"
            "  --emit-spv <dir>     write each compiled module to <dir>\\<preset>__<key with / as ->.spv (as the engine would\n"
            "                       hand it to the driver); <dir> is created if missing;\n"
            "                       with --fxc-link: the pixel module of each retargeted pair after retarget, zero-fill and pad\n"
            "  --permute            also compile skinning (SKIN_0..4), tessellation and static-light variants\n"
            "  --define NAME=VALUE  extra define for every compile; repeatable\n"
            "  --threads <N>        worker threads (default: logical cores)\n"
            "  --opt <0-3>          DXC optimisation level (default 3, the engine's)\n"
            "  --filter <text>      only shaders whose VFS path contains <text>\n"
            "  --no-pairs           skip the .s pairing check (DXC Locations; a mismatch the engine's register retarget may\n"
            "                       resolve is a warning: --fxc-link decides)\n"
            "  --include-msaa       also compile the *_msaa shaders (R5 pins MSAA off, so they are skipped by default)\n"
            "  --json <file>        write a JSON report (not with --fxc-link)\n"
            "  --strict             warnings fail the run\n"
            "  -v, --verbose        list every warning and shim rule that fired\n"
            "  --selftest           run the built-in shim, binding and reflection checks (exit 2 without a DXC: the live\n"
            "                       checks did not run)\n"
            "  --fxc-link           report only: FXC register linkage against DXC Locations. For every vertex/geometry/domain ->\n"
            "                       pixel pair (the .s scripts, the names uber_deffer() builds, plus --fxc-src and --fxc-pairs) x\n"
            "                       preset: compile both stages with DXC and with FXC (d3dcompiler_47, raw source, the D3D11\n"
            "                       renderer's includer and flags), run the engine's retarget (vkInterfaceFill.cpp) and report\n"
            "                       each pair as agree / retargeted / unresolved with the consumed-component counts before and\n"
            "                       after. Expected: zero register disagreements after the retarget, models_reflex_reticle pairs\n"
            "                       agree with no retarget, and no gate misses. exit 0 unless that breaks (1). This is the authority\n"
            "                       on stage linkage; the pair check of a normal run is DXC-only. Pairs where D3D11 feeds a pixel\n"
            "                       TEXCOORD from the vertex SV_Position register (stub_screen_space -> copy_nomsaa, models_selflight\n"
            "                       -> accum_emissive) report unresolved: known and harmless in vanilla and GAMMA, not a regression.\n"
            "                       Honours --preset, --vfs/--overlay, --permute, --filter, --threads, --opt, -v.\n"
            "  --fxc-src <dir>      with --fxc-link: also take the r_Pass(\"vs\", \"ps\"[, \"gs\"]) literals of the C++ under <dir>\n"
            "                       (a <dir> holding none is an error)\n"
            "  --fxc-pairs <file>   with --fxc-link: extra pairs, one per line: vs=<name> ps=<name> [gs=<name>] [ds=<name>]\n"
            "                       [def=NAME[=VALUE]]...  (file stems under r3\\, '#' comments); ds pairs want def=TESS_PN etc.\n"
            "\n"
            "exit code: 0 pass, 1 failures, 2 usage or setup error (nothing compiled, or a file or directory that cannot be\n"
            "           read or written)\n",
            stdout);
    }

    bool ParseArgs(int argc, char** argv, Options& o, std::string& err)
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string a = argv[i];
            auto value = [&](std::string& out) -> bool
            {
                if (i + 1 >= argc)
                {
                    err = "missing value after " + a;
                    return false;
                }
                out = argv[++i];
                return true;
            };

            std::string v;
            if (a == "--help" || a == "-h" || a == "/?")
                o.help = true;
            else if (a == "--selftest")
                o.selftest = true;
            else if (a == "--fxc-link")
                o.fxcLink = true;
            else if (a == "--fxc-src")
            {
                if (!value(o.fxc.srcDir))
                    return false;
            }
            else if (a == "--fxc-pairs")
            {
                if (!value(o.fxc.pairsFile))
                    return false;
            }
            else if (a == "--permute")
                o.permute = true;
            else if (a == "--strict")
                o.strict = true;
            else if (a == "--no-pairs")
                o.noPairs = true;
            else if (a == "--include-msaa")
                o.includeMsaa = true;
            else if (a == "-v" || a == "--verbose")
                o.verbose = true;
            else if (a == "--base")
            {
                if (!value(o.base))
                    return false;
            }
            else if (a == "--vfs")
            {
                if (!value(v))
                    return false;
                o.vfsFiles.push_back(v);
            }
            else if (a == "--mods")
            {
                if (!value(o.mods))
                    return false;
            }
            else if (a == "--overlay")
            {
                if (!value(v))
                    return false;
                o.overlays.push_back(v);
            }
            else if (a == "--dxc")
            {
                if (!value(o.dxc))
                    return false;
            }
            else if (a == "--preset")
            {
                if (!value(o.preset))
                    return false;
            }
            else if (a == "--json")
            {
                if (!value(o.jsonPath))
                    return false;
            }
            else if (a == "--emit-spv")
            {
                if (!value(o.emitSpv))
                    return false;
            }
            else if (a == "--filter")
            {
                if (!value(o.filter))
                    return false;
                o.filter = ToLowerSlash(o.filter);
            }
            else if (a == "--define")
            {
                if (!value(v))
                    return false;
                Define d;
                const size_t eq = v.find('=');
                d.name = v.substr(0, eq);
                d.value = eq == std::string::npos ? std::string("1") : v.substr(eq + 1);
                if (d.name.empty())
                {
                    err = "--define needs NAME=VALUE";
                    return false;
                }
                o.userDefines.push_back(d);
            }
            else if (a == "--threads")
            {
                if (!value(v))
                    return false;
                o.threads = atoi(v.c_str());
            }
            else if (a == "--opt")
            {
                if (!value(v))
                    return false;
                o.opt = atoi(v.c_str());
                if (o.opt < 0 || o.opt > 3)
                {
                    err = "--opt must be 0..3";
                    return false;
                }
            }
            else
            {
                err = "unknown argument: " + a;
                return false;
            }
        }
        if (o.fxcLink && !o.jsonPath.empty())
        {
            err = "--json is not available with --fxc-link";
            return false;
        }
        return true;
    }

    // ---------------------------------------------------------------------------
    struct Unit
    {
        std::string key; // VFS key, e.g. "r3/accum_base.ps"
        std::string source;
        const char* target; // "ps_5_0"
        R5_VK_StageOrdinal stage;
        std::vector<Variant> variants;
    };

    struct Task
    {
        uint32_t unit;
        uint32_t preset;
        uint32_t variant;
    };

    struct Slot
    {
        uint32_t unit = 0;
        uint32_t preset = 0;
        std::string variant;
        std::string real;
        DxcWorker::Result status = DxcWorker::FAILED_COMPILE;
        StageInfo info;
        bool reflectFailed = false;
        std::vector<uint8_t> spirv; // kept for the stages a pair check links
    };

    const char* TargetFor(const std::string& key, R5_VK_StageOrdinal& stage)
    {
        if (EndsWith(key, ".vs"))
        {
            stage = R5_VK_STAGE_VERTEX;
            return "vs_5_0";
        }
        if (EndsWith(key, ".ps"))
        {
            stage = R5_VK_STAGE_PIXEL;
            return "ps_5_0";
        }
        if (EndsWith(key, ".gs"))
        {
            stage = R5_VK_STAGE_GEOMETRY;
            return "gs_5_0";
        }
        if (EndsWith(key, ".hs"))
        {
            stage = R5_VK_STAGE_HULL;
            return "hs_5_0";
        }
        if (EndsWith(key, ".ds"))
        {
            stage = R5_VK_STAGE_DOMAIN;
            return "ds_5_0";
        }
        if (EndsWith(key, ".cs"))
        {
            stage = R5_VK_STAGE_COMPUTE;
            return "cs_5_0";
        }
        return nullptr;
    }

    // first `lines` non-empty lines of DXC's text, indented
    std::string Head(const std::string& text, size_t lines)
    {
        std::string out;
        size_t pos = 0, shown = 0;
        while (pos < text.size() && shown < lines)
        {
            size_t eol = text.find('\n', pos);
            if (eol == std::string::npos)
                eol = text.size();
            std::string line = text.substr(pos, eol - pos);
            pos = eol + 1;
            while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
                line.pop_back();
            if (line.empty())
                continue;
            out += "      " + line + "\n";
            ++shown;
        }
        return out;
    }

    std::string JsonEscape(const std::string& s)
    {
        std::string o;
        for (char c : s)
        {
            switch (c)
            {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\r':
                o += "\\r";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if ((unsigned char)c < 0x20)
                    o += Fmt("\\u%04x", unsigned(c));
                else
                    o.push_back(c);
            }
        }
        return o;
    }

    struct PairResult
    {
        std::string preset;
        std::string script;
        uint32_t line = 0;
        std::string vs;
        std::string gs; // empty without a geometry shader
        std::string ps;
        std::string variant;
        std::vector<Issue> issues;
    };

    struct PresetTotals
    {
        uint32_t compiled = 0, pass = 0, warn = 0, fail = 0, blank = 0;
        uint32_t pairsChecked = 0, pairsFail = 0, pairsWarn = 0;
    };

    Severity Worst(const std::vector<Issue>& issues)
    {
        Severity w = SEV_INFO;
        for (const Issue& i : issues)
            if (i.sev > w)
                w = i.sev;
        return w;
    }

} // namespace

int main(int argc, char** argv)
{
    Options opt;
    std::string err;
    if (!ParseArgs(argc, argv, opt, err))
    {
        fprintf(stderr, "error: %s\n\n", err.c_str());
        PrintUsage();
        return 2;
    }
    if (opt.help)
    {
        PrintUsage();
        return 0;
    }

    // ---- DXC
    DxcShared* dxc = LoadDxc(opt.dxc, err);
    // an explicit --dxc that does not load is an error for the selftest too
    if (!dxc && (!opt.selftest || !opt.dxc.empty()))
    {
        fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    if (opt.selftest)
    {
        const int failed = RunSelfTest(dxc);
        UnloadDxc(dxc);
        if (failed)
            return 1;
        if (!dxc)
        {
            fprintf(stderr, "error: %s - the live DXC checks did not run\n", err.c_str());
            return 2;
        }
        return 0;
    }
    if (opt.base.empty())
    {
        fprintf(stderr, "error: --base is required\n\n");
        PrintUsage();
        UnloadDxc(dxc);
        return 2;
    }
    g_vkdebug = opt.verbose ? TRUE : FALSE;

    // ---- VFS
    Vfs vfs;
    VfsStats st;
    if (!opt.base.empty() && !vfs.AddBase(opt.base, st, err))
    {
        fprintf(stderr, "error: %s\n", err.c_str());
        UnloadDxc(dxc);
        return 2;
    }
    for (const std::string& v : opt.vfsFiles)
    {
        std::string mods = opt.mods;
        if (mods.empty())
        {
            std::error_code ec;
            const std::filesystem::path beside = std::filesystem::path(v).parent_path() / "mods";
            if (!std::filesystem::is_directory(beside, ec))
            {
                fprintf(stderr, "error: --vfs %s needs --mods <dir> (no mods directory beside it)\n", v.c_str());
                UnloadDxc(dxc);
                return 2;
            }
            mods = beside.string();
        }
        if (!vfs.AddVfsTxt(v, mods, st, err))
        {
            fprintf(stderr, "error: %s\n", err.c_str());
            UnloadDxc(dxc);
            return 2;
        }
    }
    for (const std::string& o : opt.overlays)
    {
        if (!vfs.AddOverlay(o, st, err))
        {
            fprintf(stderr, "error: %s\n", err.c_str());
            UnloadDxc(dxc);
            return 2;
        }
    }
    std::vector<Preset> presets;
    if (!BuildPresets(opt.preset, presets, err))
    {
        fprintf(stderr, "error: %s\n", err.c_str());
        UnloadDxc(dxc);
        return 2;
    }
    for (Preset& p : presets)
        p.defines = MergeDefines(p.defines, opt.userDefines);

    if (!opt.emitSpv.empty())
    {
        std::error_code ec;
        std::filesystem::create_directories(opt.emitSpv, ec);
        if (!std::filesystem::is_directory(opt.emitSpv, ec))
        {
            fprintf(stderr, "error: cannot create --emit-spv directory: %s\n", opt.emitSpv.c_str());
            UnloadDxc(dxc);
            return 2;
        }
    }

    if (opt.fxcLink)
    {
        opt.fxc.threads = opt.threads;
        opt.fxc.optLevel = opt.opt;
        opt.fxc.permute = opt.permute;
        opt.fxc.verbose = opt.verbose;
        opt.fxc.filter = opt.filter;
        opt.fxc.emitDir = opt.emitSpv;
        const int rc = RunFxcLink(dxc, vfs, presets, opt.fxc);
        UnloadDxc(dxc);
        return rc;
    }

    const auto tStart = std::chrono::steady_clock::now();

    // ---- units
    static const char* const stageExts[] = {".vs", ".ps", ".gs", ".hs", ".ds", ".cs"};
    std::vector<Unit> units;
    uint32_t skippedMsaa = 0;
    for (const std::string& key : vfs.KeysWithExt(stageExts, 6))
    {
        if (key.compare(0, 3, "r3/") != 0)
            continue;
        if (!opt.filter.empty() && key.find(opt.filter) == std::string::npos)
            continue;
        if (!opt.includeMsaa && key.find("_msaa") != std::string::npos)
        {
            ++skippedMsaa;
            continue;
        }
        Unit u;
        u.key = key;
        u.target = TargetFor(key, u.stage);
        if (!u.target)
            continue;
        if (!vfs.Read(key, u.source))
        {
            fprintf(stderr, "error: cannot read %s (%s)\n", key.c_str(), vfs.Find(key)->c_str());
            UnloadDxc(dxc);
            return 2;
        }
        u.variants = VariantsFor(key, u.source, opt.permute || opt.preset == "all");
        units.push_back(std::move(u));
    }
    if (units.empty())
    {
        fprintf(stderr, "error: nothing to compile: no r3 shader in the VFS matches (--base %s, --filter '%s')\n",
                opt.base.c_str(), opt.filter.c_str());
        UnloadDxc(dxc);
        return 2;
    }

    std::vector<Task> tasks;
    for (uint32_t u = 0; u < units.size(); ++u)
        for (uint32_t p = 0; p < presets.size(); ++p)
            for (uint32_t v = 0; v < units[u].variants.size(); ++v)
            {
                Task t;
                t.unit = u;
                t.preset = p;
                t.variant = v;
                tasks.push_back(t);
            }

    // ---- compile + reflect on a worker pool
    std::vector<Slot> slots(tasks.size());
    std::atomic<size_t> next(0);
    std::atomic<bool> workerInitFailed(false);
    std::atomic<bool> emitFailed(false);
    std::string workerError;
    int threadCount = opt.threads > 0 ? opt.threads : int(std::thread::hardware_concurrency());
    threadCount = std::max(1, std::min(threadCount, 64));
    threadCount = int(std::min<size_t>(size_t(threadCount), tasks.size()));

    auto work = [&]()
    {
        DxcWorker worker;
        std::string werr;
        if (!worker.Init(dxc, werr))
        {
            std::lock_guard<std::mutex> lock(g_logMutex);
            workerError = werr;
            workerInitFailed = true;
            return;
        }
        std::vector<uint8_t> spirv;
        std::string errors;
        for (;;)
        {
            const size_t i = next.fetch_add(1);
            if (i >= tasks.size())
                break;
            const Task& t = tasks[i];
            const Unit& u = units[t.unit];
            const Variant& var = u.variants[t.variant];
            Slot& s = slots[i];
            s.unit = t.unit;
            s.preset = t.preset;
            s.variant = var.label;
            if (const std::string* realPath = vfs.Find(u.key))
                s.real = *realPath;

            const DefineList defines = MergeDefines(presets[t.preset].defines, var.extra);
            s.status = worker.Compile(vfs, u.key, u.source, u.target, defines, opt.opt, spirv, errors);
            if (s.status == DxcWorker::COMPILED)
            {
                s.info.compiled = true;
                if (!opt.emitSpv.empty())
                {
                    // The preset is part of the name: with --preset all every preset compiles the same key on
                    // another worker, and two writers of one path would leave whichever finished last.
                    std::string name = presets[t.preset].name + "__" + u.key;
                    for (char& c : name)
                        if (c == '/' || c == '\\' || c == ':')
                            c = '-';
                    if (!var.label.empty())
                        name += "." + var.label;
                    const std::string path = opt.emitSpv + "\\" + name + ".spv";
                    if (!WriteBytes(path, spirv.data(), spirv.size()) && !emitFailed.exchange(true))
                        Msg("error: cannot write %s", path.c_str());
                }
                std::string rerr;
                if (!ReflectSpirv(spirv, u.stage, s.info, rerr))
                {
                    s.reflectFailed = true;
                    Issue iss;
                    iss.sev = SEV_FAIL;
                    iss.text = "spirv-reflect cannot parse the module: " + rerr;
                    s.info.issues.push_back(iss);
                }
                if (!opt.noPairs && (u.stage == R5_VK_STAGE_VERTEX || u.stage == R5_VK_STAGE_GEOMETRY ||
                                     u.stage == R5_VK_STAGE_PIXEL))
                    s.spirv = std::move(spirv);
            }
            else if (s.status == DxcWorker::BLANK)
                s.info.blank = true;
            else
                s.info.compileError = errors;
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < threadCount; ++i)
        pool.emplace_back(work);
    for (std::thread& th : pool)
        th.join();

    if (workerInitFailed)
    {
        fprintf(stderr, "error: %s\n", workerError.c_str());
        UnloadDxc(dxc);
        return 2;
    }
    if (std::all_of(slots.begin(), slots.end(), [](const Slot& s)
                    {
                        return s.info.blank;
                    }))
    {
        fprintf(stderr, "error: nothing was compiled: all %u matched shader source(s) are empty\n",
                unsigned(units.size()));
        UnloadDxc(dxc);
        return 2;
    }

    // ---- aggregate per-shader results
    std::vector<PresetTotals> totals(presets.size());
    for (const Slot& s : slots)
    {
        PresetTotals& tot = totals[s.preset];
        ++tot.compiled;
        if (s.info.blank)
        {
            ++tot.blank;
            continue;
        }
        if (!s.info.compiled)
        {
            ++tot.fail;
            continue;
        }
        const Severity w = Worst(s.info.issues);
        if (w == SEV_FAIL)
            ++tot.fail;
        else if (w == SEV_WARN)
            ++tot.warn;
        else
            ++tot.pass;
    }

    // ---- .s pairs
    std::vector<PairResult> pairResults;
    uint32_t pairsUnresolved = 0;
    if (!opt.noPairs)
    {
        // key|preset -> slot indices (base permutation first, as tasks were built)
        std::unordered_map<std::string, std::vector<size_t>> byKey;
        for (size_t i = 0; i < slots.size(); ++i)
            byKey[units[slots[i].unit].key + "|" + std::to_string(slots[i].preset)].push_back(i);

        static const char* const scriptExt[] = {".s"};
        std::set<std::string> seen;
        for (const std::string& skey : vfs.KeysWithExt(scriptExt, 1))
        {
            if (skey.compare(0, 3, "r3/") != 0)
                continue;
            std::string text;
            if (!vfs.Read(skey, text))
            {
                fprintf(stderr, "error: cannot read %s (%s)\n", skey.c_str(), vfs.Find(skey)->c_str());
                UnloadDxc(dxc);
                return 2;
            }
            std::vector<PassPair> pairs;
            ParseScriptPairs(skey, text, pairs);
            for (const PassPair& pp : pairs)
            {
                const std::string vsKey = "r3/" + ToLowerSlash(pp.vs) + ".vs";
                const std::string psKey = "r3/" + ToLowerSlash(pp.ps) + ".ps";
                // the stage that feeds the pixel shader: the geometry shader when the pass has one
                const bool hasGs = !pp.gs.empty() && ToLowerSlash(pp.gs) != "null";
                const std::string gsKey = hasGs ? "r3/" + ToLowerSlash(pp.gs) + ".gs" : std::string();
                for (uint32_t p = 0; p < presets.size(); ++p)
                {
                    const auto vsIt = byKey.find(vsKey + "|" + std::to_string(p));
                    const auto psIt = byKey.find(psKey + "|" + std::to_string(p));
                    const auto producerIt = hasGs ? byKey.find(gsKey + "|" + std::to_string(p)) : vsIt;
                    if (vsIt == byKey.end() || psIt == byKey.end() || producerIt == byKey.end())
                    {
                        // not compiled: missing from the VFS, or filtered out
                        if (opt.filter.empty() && p == 0)
                            ++pairsUnresolved;
                        continue;
                    }
                    for (size_t vi : producerIt->second)
                    {
                        const Slot& producer = slots[vi];
                        // a tessellation variant feeds the hull shader, not the pixel shader
                        if (!producer.info.compiled || producer.variant.compare(0, 5, "TESS_") == 0)
                            continue;
                        // the engine compiles the stages of a pass with the same options; a variant the pixel
                        // shader does not have is its base
                        const Slot* ps = &slots[psIt->second[0]];
                        for (size_t pi : psIt->second)
                            if (slots[pi].variant == producer.variant)
                                ps = &slots[pi];
                        if (!ps->info.compiled)
                            continue;
                        const std::string id =
                            vsKey + "|" + gsKey + "|" + psKey + "|" + std::to_string(p) + "|" + producer.variant;
                        if (!seen.insert(id).second)
                            continue;

                        PairResult pr;
                        pr.preset = presets[p].name;
                        pr.script = skey;
                        pr.line = pp.line;
                        pr.vs = vsKey;
                        pr.gs = gsKey;
                        pr.ps = psKey;
                        pr.variant = producer.variant;
                        StageInfo repaired;
                        const bool linkedCopy = RepairPixelInputs(producer.spirv, ps->spirv, repaired);
                        CrossStageCheck(producer.info, linkedCopy ? repaired : ps->info, pr.issues,
                                        linkedCopy ? &ps->info : nullptr);
                        // one descriptor set for the whole pass
                        uint32_t descriptors = ps->info.drawDescriptors + producer.info.drawDescriptors;
                        if (hasGs)
                        {
                            // a geometry shader variant does not say which vertex shader variant (SKIN_n) is
                            // drawn with it, so count the widest one
                            uint32_t widestVs = 0;
                            for (size_t v : vsIt->second)
                                if (slots[v].info.compiled)
                                    widestVs = std::max<uint32_t>(widestVs, slots[v].info.drawDescriptors);
                            descriptors += widestVs;
                        }
                        if (descriptors > MAX_DRAW_DESCRIPTORS)
                        {
                            Issue iss;
                            iss.sev = SEV_FAIL;
                            iss.text = Fmt("%u per-draw descriptors across the pass, over the %u the engine can write",
                                           descriptors, MAX_DRAW_DESCRIPTORS);
                            pr.issues.push_back(iss);
                        }
                        PresetTotals& tot = totals[p];
                        ++tot.pairsChecked;
                        const Severity w = Worst(pr.issues);
                        if (w == SEV_FAIL)
                            ++tot.pairsFail;
                        else if (w == SEV_WARN)
                            ++tot.pairsWarn;
                        pairResults.push_back(pr);
                    }
                }
            }
        }
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

    // ---- report
    uint32_t totalFail = 0, totalWarn = 0;
    for (const PresetTotals& t : totals)
    {
        totalFail += t.fail + t.pairsFail;
        totalWarn += t.warn + t.pairsWarn;
    }

    std::string rep;
    rep += Fmt("r5_shader_validator: %u units, %u compiles, %d threads, %.1f s, DXC %s (unknown-image-format %s)\n",
               unsigned(units.size()), unsigned(tasks.size()), threadCount, seconds, DxcPath(dxc).c_str(),
               DxcAcceptsUnknownImageFormat(dxc) ? "yes" : "no");
    rep += Fmt("VFS: %u files (base %u, vfs winners %u of %u, overlay %u", unsigned(vfs.Size()), st.baseFiles,
               st.fromMods, st.vfsEntries, st.overlayFiles);
    rep += Fmt("), %u vfs files not on disk, %u *_msaa shaders skipped\n", st.missing, skippedMsaa);
    if (st.missing && opt.verbose)
        for (const std::string& m : st.missingSample)
            rep += "  missing " + m + "\n";

    // failures
    rep += "\n== failures ==\n";
    uint32_t listed = 0;
    for (const Slot& s : slots)
    {
        const Unit& u = units[s.unit];
        if (s.info.blank)
            continue;
        const std::string tag = "[" + presets[s.preset].name + "] " + u.key +
                                (s.variant.empty() ? "" : " (" + s.variant + ")");
        if (!s.info.compiled)
        {
            rep += "FAIL " + tag + "\n      file: " + s.real + "\n" + Head(s.info.compileError, 3);
            ++listed;
            continue;
        }
        for (const Issue& i : s.info.issues)
        {
            if (i.sev == SEV_FAIL || (i.sev == SEV_WARN && (opt.verbose || opt.strict)))
            {
                rep += (i.sev == SEV_FAIL ? "FAIL " : "WARN ") + tag + "\n      " + i.text + "\n      file: " + s.real + "\n";
                ++listed;
            }
        }
    }
    if (!listed)
        rep += "(none)\n";

    rep += "\n== blank shaders (skipped) ==\n";
    uint32_t blankListed = 0;
    for (const Slot& s : slots)
    {
        if (s.info.blank && s.preset == 0 && s.variant.empty())
        {
            rep += "WARN " + units[s.unit].key + ": empty or whitespace-only source\n";
            ++blankListed;
        }
    }
    if (!blankListed)
        rep += "(none)\n";

    if (!opt.noPairs)
    {
        rep += "\n== vertex/pixel pairs (from .s scripts) ==\n";
        rep += "note: Location linkage here is DXC's, with the engine's zero-fill and padding applied but not its FXC\n"
               "      register retarget; --fxc-link is the authority on that.\n";
        uint32_t pairListed = 0;
        for (const PairResult& pr : pairResults)
        {
            for (const Issue& i : pr.issues)
            {
                if (i.sev == SEV_FAIL || (i.sev == SEV_WARN && (opt.verbose || opt.strict)))
                {
                    rep += (i.sev == SEV_FAIL ? "FAIL " : "WARN ");
                    rep += Fmt("[%s] %s:%u  vs=%s%s%s ps=%s%s%s\n      %s\n", pr.preset.c_str(), pr.script.c_str(),
                               pr.line, pr.vs.c_str(), pr.gs.empty() ? "" : " gs=", pr.gs.c_str(), pr.ps.c_str(),
                               pr.variant.empty() ? "" : " variant=", pr.variant.c_str(), i.text.c_str());
                    ++pairListed;
                }
            }
        }
        if (!pairListed)
            rep += "(none)\n";
        if (pairsUnresolved)
            rep += Fmt("(%u script pass(es) name a vs/ps that is not in the VFS)\n", pairsUnresolved);
    }

    rep += "\n== summary ==\n";
    rep += "preset         | shaders | pass | warn | fail | blank | pairs | pair fail | pair warn\n";
    for (size_t p = 0; p < presets.size(); ++p)
    {
        const PresetTotals& t = totals[p];
        rep += Fmt("%-14s | %7u | %4u | %4u | %4u | %5u | %5u | %9u | %9u\n", presets[p].name.c_str(), t.compiled,
                   t.pass, t.warn, t.fail, t.blank, t.pairsChecked, t.pairsFail, t.pairsWarn);
    }
    const bool failed = totalFail > 0 || (opt.strict && totalWarn > 0) || emitFailed;

    // ---- JSON, ahead of the result line: a failed write makes the run a FAIL
    bool jsonFailed = false;
    if (!opt.jsonPath.empty())
    {
        std::string js = "{\n";
        js += Fmt("  \"units\": %u, \"compiles\": %u, \"seconds\": %.2f, \"dxc\": \"%s\",\n", unsigned(units.size()),
                  unsigned(tasks.size()), seconds, JsonEscape(DxcPath(dxc)).c_str());
        js += Fmt("  \"result\": \"%s\", \"failures\": %u, \"warnings\": %u,\n", failed ? "fail" : "pass", totalFail,
                  totalWarn);
        js += "  \"presets\": [\n";
        for (size_t p = 0; p < presets.size(); ++p)
        {
            const PresetTotals& t = totals[p];
            js += Fmt("    {\"name\": \"%s\", \"shaders\": %u, \"pass\": %u, \"warn\": %u, \"fail\": %u, \"blank\": %u, "
                      "\"pairs\": %u, \"pairFail\": %u, \"pairWarn\": %u}%s\n",
                      presets[p].name.c_str(), t.compiled, t.pass, t.warn, t.fail, t.blank, t.pairsChecked,
                      t.pairsFail, t.pairsWarn, p + 1 < presets.size() ? "," : "");
        }
        js += "  ],\n  \"issues\": [\n";
        bool first = true;
        auto emit = [&](const char* kind, const std::string& preset, const std::string& where,
                        const std::string& file, Severity sev, const std::string& text)
        {
            if (!first)
                js += ",\n";
            first = false;
            js += "    {\"kind\": \"" + std::string(kind) + "\", \"severity\": \"" +
                  (sev == SEV_FAIL ? "fail" : sev == SEV_WARN ? "warn"
                                                              : "info") +
                  "\", \"preset\": \"" +
                  JsonEscape(preset) + "\", \"where\": \"" + JsonEscape(where) + "\", \"file\": \"" +
                  JsonEscape(file) + "\", \"text\": \"" + JsonEscape(text) + "\"}";
        };
        for (const Slot& s : slots)
        {
            const Unit& u = units[s.unit];
            const std::string where = u.key + (s.variant.empty() ? "" : " (" + s.variant + ")");
            if (s.info.blank)
                emit("blank", presets[s.preset].name, where, s.real, SEV_WARN, "empty or whitespace-only source");
            else if (!s.info.compiled)
                emit("compile", presets[s.preset].name, where, s.real, SEV_FAIL, s.info.compileError);
            for (const Issue& i : s.info.issues)
                if (i.sev >= SEV_WARN)
                    emit("reflect", presets[s.preset].name, where, s.real, i.sev, i.text);
        }
        for (const PairResult& pr : pairResults)
            for (const Issue& i : pr.issues)
                if (i.sev >= SEV_WARN)
                    emit("pair", pr.preset,
                         pr.script + ":" + std::to_string(pr.line) + " vs=" + pr.vs +
                             (pr.gs.empty() ? "" : " gs=" + pr.gs) + " ps=" + pr.ps,
                         "", i.sev, i.text);
        js += "\n  ]\n}\n";

        if (!WriteBytes(opt.jsonPath, js.data(), js.size()))
        {
            fprintf(stderr, "error: cannot write %s\n", opt.jsonPath.c_str());
            jsonFailed = true;
        }
    }

    rep += Fmt("RESULT: %s (%u failures, %u warnings%s)\n", failed || jsonFailed ? "FAIL" : "PASS", totalFail,
               totalWarn, opt.strict ? ", strict" : "");
    fputs(rep.c_str(), stdout);

    UnloadDxc(dxc);
    if (emitFailed || jsonFailed)
        return 2;
    return failed ? 1 : 0;
}
