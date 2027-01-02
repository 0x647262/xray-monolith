//	vkUpscalerFsr.cpp : the FidelityFX Super Resolution adapter behind vkUpscaler.h.
//	The SDK is used through its C API, loaded at run time from amd_fidelityfx_loader_vk.dll beside the exe
//	(which in turn loads the upscaler provider DLL from the same directory). Only the SDK headers are in the
//	tree; there is no import library.
//
//	Engine facts the flags and scales below encode:
//	  - Depth is standard (0 near, 1 far), so FFX_UPSCALE_ENABLE_DEPTH_INVERTED stays off.
//	  - The motion vectors are taken before the jitter is added to the vertex position, so they carry no jitter
//	    and FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION stays off.
//	  - No exposure, reactive or transparency resource is supplied; the provider's auto exposure is used.
//	  - The scene colour is sRGB encoded, in HDR10 as well: there it is floating point and exceeds 1, and the PQ
//	    curve is applied after the upscale. Creation and dispatch say so in both cases. FSR 4 darkens the image
//	    without it; the 3.x providers ignore both flags. The PQ flag would clip everything above 1.

#include "stdafx.h"
#include "vkUpscaler.h"
#include "vkDebugGate.h"
#include "vkLog.h"

#include "api/include/ffx_api.h"
#include "api/include/vk/ffx_api_vk.h"
#include "upscalers/include/ffx_upscale.h"
#include <spirv_reflect.h> // the SPIR-V enums

#include <atomic>
#include <mutex>

//	Full path of a loaded module, the exe for null. Empty when it cannot be resolved.
//	Wide characters throughout: an install path with non-ASCII characters has no faithful ANSI form.
static std::wstring module_path(HMODULE module)
{
    std::wstring path(MAX_PATH, L'\0');
    for (;;)
    {
        const DWORD n = GetModuleFileNameW(module, path.data(), DWORD(path.size()));
        if (0 == n)
            return std::wstring();
        if (n < path.size())
        {
            path.resize(n);
            return path;
        }
        //	Truncated: the call fills the buffer and reports its size. Long paths run to 32767 characters.
        if (path.size() >= 32768)
            return std::wstring();
        path.resize(path.size() * 2);
    }
}

std::wstring vk_exe_directory()
{
    std::wstring path = module_path(nullptr);
    const size_t slash = path.find_last_of(L"\\/");
    if (slash == std::wstring::npos)
        return std::wstring();
    path.resize(slash + 1);
    return path;
}

namespace
{
    //	After this many consecutive failed frames the last one decides: a failed dispatch hands over to kFallbackMajor.
    //	Otherwise, or when that cannot take over, vk_fsr_available() turns false until an option changes or the context
    //	is released (vk_fsr_release_context for a target rebuild, vk_fsr_release for device teardown).
    constexpr int kMaxFailedFrames = 3;

    //	Runs on every device, so it stands in for a version that does not.
    constexpr u32 kFallbackMajor = 3;
    constexpr size_t kNoProvider = size_t(-1);

    struct Provider
    {
        uint64_t id = 0;
        xr_string name;
        u32 major = 0;
        uint32_t version = 0;     //	FFX_UPSCALER_MAKE_VERSION order
        bool from_driver = false; //	comes with the display driver, not with the DLL beside the exe
    };

    //	Everything a context is created for. A different key means a different context.
    struct ContextKey
    {
        VkExtent2D render = {};
        VkExtent2D output = {};
        uint64_t provider = 0;
        bool debug_view = false;
        bool wave64 = false;

        bool operator==(const ContextKey& o) const
        {
            return render.width == o.render.width && render.height == o.render.height && output.width == o.output.width &&
                   output.height == o.output.height && provider == o.provider && debug_view == o.debug_view &&
                   wave64 == o.wave64;
        }
    };

    struct FsrState
    {
        HMODULE dll = nullptr;
        PfnFfxCreateContext create_fn = nullptr;
        PfnFfxDestroyContext destroy_fn = nullptr;
        PfnFfxQuery query_fn = nullptr;
        PfnFfxDispatch dispatch_fn = nullptr;
        PfnFfxConfigure configure_fn = nullptr; //	optional: only route_messages needs it
        bool load_attempted = false;            //	the library is loaded once until vk_fsr_release()
        bool unfit_depth_logged = false;

        bool providers_queried = false;
        xr_vector<Provider> providers;
        size_t chosen = kNoProvider; //	index into providers
        bool fell_back = false;      //	the requested version could not be created or run, kFallbackMajor stands in

        ffxContext ctx = nullptr;
        ContextKey key;
        bool fresh = false;            //	the context has not dispatched yet, so it has no history
        xr_vector<xr_string> messages; //	what the runtime has reported for this context, see ffx_message

        bool create_failed = false; //	creation failed for failed_key; logged once, not retried
        ContextKey failed_key;

        int failed_frames = 0;
        bool disabled = false;
        bool bad_input_logged = false;
        bool bad_depth_logged = false;
    };

    FsrState g;

    //	Not part of FsrState: it is the frontend's setting and outlives the library.
    VK_FsrOptions s_options;

    //	With the debug check on, the runtime checks its inputs on every dispatch and repeats what it finds. Each text is
    //	logged once per context, and a runtime that varies its texts cannot flood the log or grow the list past the limit.
    void ffx_message(uint32_t type, const wchar_t* message)
    {
        constexpr size_t kMaxMessages = 32;
        char text[512] = {};
        if (message)
            WideCharToMultiByte(CP_UTF8, 0, message, -1, text, int(sizeof(text)), nullptr, nullptr);
        text[sizeof(text) - 1] = 0;
        if (g.messages.size() >= kMaxMessages || g.messages.end() != std::find(g.messages.begin(), g.messages.end(), text))
            return;
        g.messages.push_back(text);
        RendererLog(ELogCategory::Pipeline, FFX_API_MESSAGE_TYPE_ERROR == type ? ELogSeverity::Error : ELogSeverity::Warning,
                    ERendererLogVisibility::MainAndDedicated, "FSR: runtime: %s", text);
    }

    const char* return_code_name(ffxReturnCode_t rc)
    {
        switch (rc)
        {
        case FFX_API_RETURN_OK:
            return "OK";
        case FFX_API_RETURN_ERROR:
            return "ERROR";
        case FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE:
            return "ERROR_UNKNOWN_DESCTYPE";
        case FFX_API_RETURN_ERROR_RUNTIME_ERROR:
            return "ERROR_RUNTIME_ERROR";
        case FFX_API_RETURN_NO_PROVIDER:
            return "NO_PROVIDER";
        case FFX_API_RETURN_ERROR_MEMORY:
            return "ERROR_MEMORY";
        case FFX_API_RETURN_ERROR_PARAMETER:
            return "ERROR_PARAMETER";
        case FFX_API_RETURN_PROVIDER_NO_SUPPORT_NEW_DESCTYPE:
            return "PROVIDER_NO_SUPPORT_NEW_DESCTYPE";
        }
        return "?";
    }

    // ---------------------------------------------------------------------------
    // Library
    // ---------------------------------------------------------------------------

    //	Full path of the loader DLL. It lives beside the exe, not in the working directory or the default search
    //	order. Empty when the exe directory cannot be resolved, because LOAD_WITH_ALTERED_SEARCH_PATH needs an
    //	absolute path.
    std::wstring loader_path()
    {
        std::wstring path = vk_exe_directory();
        if (!path.empty())
            path += L"amd_fidelityfx_loader_vk.dll";
        return path;
    }

    xr_string utf8_of(const std::wstring& wide)
    {
        const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), int(wide.size()), nullptr, 0, nullptr, nullptr);
        if (bytes <= 0)
            return xr_string();
        xr_string out;
        out.resize(size_t(bytes));
        WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), int(wide.size()), &out[0], bytes, nullptr, nullptr);
        return out;
    }

    bool resolve_entry_points()
    {
        g.create_fn = (PfnFfxCreateContext)GetProcAddress(g.dll, "ffxCreateContext");
        g.destroy_fn = (PfnFfxDestroyContext)GetProcAddress(g.dll, "ffxDestroyContext");
        g.query_fn = (PfnFfxQuery)GetProcAddress(g.dll, "ffxQuery");
        g.dispatch_fn = (PfnFfxDispatch)GetProcAddress(g.dll, "ffxDispatch");
        g.configure_fn = (PfnFfxConfigure)GetProcAddress(g.dll, "ffxConfigure");
        return g.create_fn && g.destroy_fn && g.query_fn && g.dispatch_fn;
    }

    //	Names the library that answered the load, which need not be the file asked for: OptiScaler hooks the load and
    //	serves FSR itself, while the version query still reaches the real loader. Its ini beside the exe is the only
    //	other trace it leaves here.
    void log_loaded_library()
    {
        RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "FSR: loader '%s'", utf8_of(module_path(g.dll)).c_str());
        const std::wstring ini = vk_exe_directory() + L"OptiScaler.ini";
        if (INVALID_FILE_ATTRIBUTES != GetFileAttributesW(ini.c_str()))
            RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                        "FSR: OptiScaler.ini is beside the exe, so OptiScaler may replace the upscaler named in this log");
    }

    //	Attempted once. The library is loaded with its own directory first in the search order, so the loader finds
    //	the provider DLL next to itself.
    bool load_library()
    {
        if (g.load_attempted)
            return nullptr != g.dll;
        g.load_attempted = true;

        const std::wstring path = loader_path();
        if (path.empty())
        {
            //	Not every empty result comes from a failed call (a path with no directory part), so the code can be stale.
            const DWORD err = GetLastError();
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, cannot resolve the exe directory (error %lu)", err);
            return false;
        }
        g.dll = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!g.dll)
        {
            //	Read before utf8_of runs: WideCharToMultiByte can overwrite the thread's last error.
            const DWORD err = GetLastError();
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, cannot load '%s' (error %lu)", utf8_of(path).c_str(), err);
            return false;
        }
        if (!resolve_entry_points())
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, '%s' lacks ffxCreateContext, ffxDestroyContext, ffxQuery or ffxDispatch",
                        utf8_of(path).c_str());
            FreeLibrary(g.dll);
            g.dll = nullptr;
            return false;
        }
        log_loaded_library();
        return true;
    }

    // ---------------------------------------------------------------------------
    // Wave size
    // ---------------------------------------------------------------------------

    //	FSR 4's shaders ask for 32 threads per wave. On an RX 6950 XT with AMD's Windows driver the whole upscale takes about
    //	a quarter less GPU time when the shaders picked here run with 64. The library reaches Vulkan through the lookup it is
    //	given (device_context), so these stand between it and the driver and raise the request, for the shaders whose result
    //	cannot depend on it. They pass everything through while `active` is false. FSR 3 never asks for a wave size.
    struct WaveWidening
    {
        std::mutex lock;                   //	the library may build its pipelines on threads of its own
        bool active = false;               //	from ContextKey::wave64 when a context is created, even if that fails; cleared on release
        std::atomic<u32> widened{0};       //	pipelines changed for this context; read outside `lock` for the log
        xr_vector<VkShaderModule> modules; //	the library's modules that may run in waves of 64
    };

    WaveWidening s_wave;

    //	Capabilities that give a shader no way to see its wave size. Anything else, the subgroup operations above all,
    //	leaves the shader as AMD built it.
    bool wave_neutral(uint32_t capability)
    {
        switch (capability)
        {
        case SpvCapabilityShader:
        case SpvCapabilityFloat16:
        case SpvCapabilityInt16:
        case SpvCapabilityInt8:
        case SpvCapabilityStorageImageExtendedFormats:
        case SpvCapabilityStorageImageReadWithoutFormat:
        case SpvCapabilityStorageImageWriteWithoutFormat:
        case SpvCapabilityDotProduct:
        case SpvCapabilityDotProductInputAll:
        case SpvCapabilityDotProductInput4x8Bit:
        case SpvCapabilityDotProductInput4x8BitPacked:
            return true;
        }
        return false;
    }

    //	True for a wave neutral shader whose thread group fills whole waves of 64 along x, which also keeps a request for
    //	full subgroups valid.
    bool fits_wave64(const VkShaderModuleCreateInfo& ci)
    {
        constexpr size_t kHeaderWords = 5;
        const uint32_t* const words = ci.pCode;
        const size_t count = ci.codeSize / sizeof(uint32_t);
        bool whole_waves = false;
        for (size_t i = kHeaderWords; i < count;)
        {
            const uint32_t op = words[i] & 0xffff;
            const size_t length = words[i] >> 16;
            if (0 == length || length > count - i)
                return false;
            if (SpvOpFunction == op)
                break; //	capabilities and execution modes come before the code
            if (SpvOpCapability == op && length > 1 && !wave_neutral(words[i + 1]))
                return false;
            if (SpvOpExecutionMode == op && length > 3 && SpvExecutionModeLocalSize == words[i + 2])
                whole_waves = 0 == words[i + 3] % 64;
            i += length;
        }
        return whole_waves;
    }

    VKAPI_ATTR VkResult VKAPI_CALL wave_create_shader_module(VkDevice device, const VkShaderModuleCreateInfo* ci,
                                                             const VkAllocationCallbacks* allocator, VkShaderModule* module)
    {
        const VkResult res = vkCreateShaderModule(device, ci, allocator, module);
        if (VK_SUCCESS != res)
            return res;
        std::lock_guard<std::mutex> guard(s_wave.lock);
        //	A handle can come back after its module was destroyed.
        s_wave.modules.erase(std::remove(s_wave.modules.begin(), s_wave.modules.end(), *module), s_wave.modules.end());
        if (s_wave.active && fits_wave64(*ci))
            s_wave.modules.push_back(*module);
        return res;
    }

    VKAPI_ATTR VkResult VKAPI_CALL wave_create_compute_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                 const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
    {
        using WaveSize = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo;
        xr_vector<VkComputePipelineCreateInfo> patched;
        patched.assign(infos, infos + count);
        xr_vector<WaveSize> sizes(count);
        {
            std::lock_guard<std::mutex> guard(s_wave.lock);
            for (uint32_t i = 0; s_wave.active && i < count; ++i)
            {
                VkPipelineShaderStageCreateInfo& stage = patched[i].stage;
                //	The library chains the request first. One further down would mean copying structures unknown here.
                const WaveSize* const asked = static_cast<const WaveSize*>(stage.pNext);
                if (!asked || VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO != asked->sType ||
                    32 != asked->requiredSubgroupSize ||
                    s_wave.modules.end() == std::find(s_wave.modules.begin(), s_wave.modules.end(), stage.module))
                    continue;
                sizes[i] = *asked;
                sizes[i].requiredSubgroupSize = 64;
                stage.pNext = &sizes[i];
                ++s_wave.widened;
            }
        }
        return vkCreateComputePipelines(device, cache, count, patched.data(), allocator, pipelines);
    }

    PFN_vkVoidFunction VKAPI_CALL library_device_proc(VkDevice device, const char* name)
    {
        if (0 == strcmp(name, "vkCreateShaderModule"))
            return (PFN_vkVoidFunction)wave_create_shader_module;
        if (0 == strcmp(name, "vkCreateComputePipelines"))
            return (PFN_vkVoidFunction)wave_create_compute_pipelines;
        return vkGetDeviceProcAddr(device, name);
    }

    void set_wave_widening(bool active)
    {
        std::lock_guard<std::mutex> guard(s_wave.lock);
        s_wave.active = active;
        s_wave.widened = 0;
        s_wave.modules.clear();
    }

    //	The discrete RDNA 2 chips, Navi 21 to 24. Only an RX 6950 XT (Navi 21) has been measured. 0x73F0 is a Navi 33, RDNA 3,
    //	in the middle of their range.
    bool device_gains_from_wave64()
    {
        const u32 id = HWVK.physical_device_props.deviceID;
        return 0x1002 == HWVK.physical_device_props.vendorID && 0x73F0 != id &&
               ((id >= 0x73A0 && id <= 0x73FF) || (id >= 0x7420 && id <= 0x743F));
    }

    // ---------------------------------------------------------------------------
    // Providers
    // ---------------------------------------------------------------------------

    VkDeviceContext device_context()
    {
        VkDeviceContext dc{};
        dc.vkDevice = HWVK.device;
        dc.vkPhysicalDevice = HWVK.physical_device;
        dc.vkDeviceProcAddr = library_device_proc;
        return dc;
    }

    //	The name is a version, "4.1.2", which AMD's manual also shows behind a prefix, "FSR 4.1.2 *". The star marks a
    //	provider of the display driver.
    Provider describe_provider(uint64_t id, const char* name)
    {
        Provider p;
        p.id = id;
        p.name = name;
        unsigned part[3] = {0, 0, 0};
        (void)sscanf(name + strcspn(name, "0123456789"), "%u.%u.%u", &part[0], &part[1], &part[2]);
        p.major = part[0];
        p.version = FFX_UPSCALER_MAKE_VERSION(part[0], part[1], part[2]);
        p.from_driver = nullptr != strchr(name, '*');
        return p;
    }

    //	The loader lists only the FSR 3.1 analytic provider when the query carries no device, so the real device
    //	context is passed.
    bool query_providers(xr_vector<Provider>& out)
    {
        VkDeviceContext dc = device_context();
        uint64_t count = 0;
        ffxQueryDescGetVersions q{};
        q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
        q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        q.device = &dc;
        q.outputCount = &count;
        ffxReturnCode_t rc = g.query_fn(nullptr, &q.header);
        if (FFX_API_RETURN_OK != rc || 0 == count)
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, provider count query failed (%s, %llu providers)", return_code_name(rc),
                        (unsigned long long)count);
            return false;
        }

        xr_vector<uint64_t> ids(size_t(count), 0);
        xr_vector<const char*> names(size_t(count), nullptr);
        q.versionIds = ids.data();
        q.versionNames = names.data();
        rc = g.query_fn(nullptr, &q.header);
        if (FFX_API_RETURN_OK != rc)
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, provider list query failed (%s)", return_code_name(rc));
            return false;
        }
        for (uint64_t i = 0; i < count && i < ids.size(); ++i)
            out.push_back(describe_provider(ids[size_t(i)], names[size_t(i)] ? names[size_t(i)] : "?"));
        return !out.empty();
    }

    //	The newest provider of the DLL beside the exe with this major version, 0 for any. The driver's own are left
    //	out: a log that names a version then always means the same code.
    size_t newest_shipped(u32 major)
    {
        size_t best = kNoProvider;
        for (size_t i = 0; i < g.providers.size(); ++i)
        {
            const Provider& p = g.providers[i];
            if (p.from_driver || (0 != major && major != p.major))
                continue;
            if (kNoProvider == best || p.version > g.providers[best].version)
                best = i;
        }
        return best;
    }

    //	Chooses the provider for the requested version and logs the choice with everything the device offers.
    void select_provider()
    {
        g.chosen = g.fell_back ? kNoProvider : newest_shipped(s_options.version);
        const bool as_requested = kNoProvider != g.chosen;
        if (!as_requested)
            g.chosen = newest_shipped(kFallbackMajor);
        if (kNoProvider == g.chosen)
            g.chosen = newest_shipped(0);

        xr_string offered;
        for (const Provider& p : g.providers)
        {
            if (!offered.empty())
                offered += ", ";
            offered += p.name;
        }
        const char* reason = "";
        if (!as_requested)
            reason = g.fell_back ? " (the requested version failed)" : " (the requested version is not offered)";
        RendererLog(ELogCategory::Device, as_requested ? ELogSeverity::Info : ELogSeverity::Warning,
                    ERendererLogVisibility::MainAndDedicated, "FSR: version %u requested, device offers %s, using %s%s",
                    s_options.version, offered.c_str(), kNoProvider == g.chosen ? "none" : g.providers[g.chosen].name.c_str(), reason);
    }

    //	Queries the providers once per library load. False when none can be used.
    bool providers_ready()
    {
        if (!g.providers_queried)
        {
            if (VK_NULL_HANDLE == HWVK.device || VK_NULL_HANDLE == HWVK.physical_device)
                return false;
            g.providers_queried = true;
            if (query_providers(g.providers))
                select_provider();
        }
        return kNoProvider != g.chosen;
    }

    //	Clears what failed frames latched, so the next dispatch tries the requested version again.
    void clear_failures()
    {
        g.create_failed = false;
        g.failed_key = ContextKey();
        g.failed_frames = 0;
        g.disabled = false;
        g.bad_input_logged = false;
        g.bad_depth_logged = false;
        g.fell_back = false;
    }

    // ---------------------------------------------------------------------------
    // Context
    // ---------------------------------------------------------------------------

    void destroy_context()
    {
        if (g.ctx)
        {
            //	Frames in flight reference the context's internal images and pipelines.
            if (HWVK.device)
                HWVK.WaitIdle("FSR context destroy");
            g.destroy_fn(&g.ctx, nullptr);
            g.ctx = nullptr;
        }
        set_wave_widening(false);
        g.key = ContextKey();
        g.fresh = false;
    }

    //	Current backend descriptor, the API version the application was built against, and the provider pin.
    ffxReturnCode_t create_with_backend(ffxCreateContextDescUpscale& cd, const VkDeviceContext& dc, uint64_t provider,
                                        ffxContext* out)
    {
        ffxCreateBackendVKDesc backend{};
        backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
        backend.deviceContext = dc;
        ffxCreateContextDescUpscaleVersion version{};
        version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
        version.version = FFX_UPSCALER_VERSION;
        ffxOverrideVersion pin{};
        pin.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        pin.versionId = provider;

        cd.header.pNext = &backend.header;
        backend.header.pNext = &version.header;
        version.header.pNext = &pin.header;
        return g.create_fn(out, &cd.header, nullptr);
    }

    //	For an older FidelityFX DLL put beside the exe: the FSR 3.1.4 Vulkan provider predates VkDeviceContext and the
    //	version descriptor and recognises only this deprecated backend descriptor, which carries the same three
    //	handles. Every provider of the DLL this renderer ships with refuses it.
    ffxReturnCode_t create_with_deprecated_backend(ffxCreateContextDescUpscale& cd, const VkDeviceContext& dc,
                                                   uint64_t provider, ffxContext* out)
    {
        ffxCreateBackendVKDesc_DEPRECATED backend{};
        backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK_DEPRECATED;
        backend.vkDevice = dc.vkDevice;
        backend.vkPhysicalDevice = dc.vkPhysicalDevice;
        backend.vkDeviceProcAddr = dc.vkDeviceProcAddr;
        ffxOverrideVersion pin{};
        pin.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        pin.versionId = provider;

        cd.header.pNext = &backend.header;
        backend.header.pNext = &pin.header;
        return g.create_fn(out, &cd.header, nullptr);
    }

    ffxCreateContextDescUpscale describe_context(const ContextKey& key)
    {
        ffxCreateContextDescUpscale cd{};
        cd.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        //	See the header comment for the colour flag.
        cd.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
        if (key.debug_view)
            cd.flags |= FFX_UPSCALE_ENABLE_DEBUG_VISUALIZATION;
        if (RenderDebug::Enabled())
            cd.flags |= FFX_UPSCALE_ENABLE_DEBUG_CHECKING; //	the provider reports odd inputs through ffx_message
        cd.maxRenderSize = {key.render.width, key.render.height};
        cd.maxUpscaleSize = {key.output.width, key.output.height};
        cd.fpMessage = ffx_message;
        return cd;
    }

    //	The FSR 4 provider ignores fpMessage in the creation description. It reports through a pointer the whole library
    //	shares, which a context of an older version sets as it is created, so without this call an FSR 4 context that
    //	comes first sends nothing to this log.
    void route_messages()
    {
        ffxConfigureDescGlobalDebug debug{};
        debug.header.type = FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG;
        debug.effectId = FFX_API_EFFECT_ID_UPSCALE;
        debug.fpMessage = ffx_message;
        debug.debugLevel = FFX_API_CONFIGURE_GLOBALDEBUG_LEVEL_WARNINGS;
        const ffxReturnCode_t rc = g.configure_fn ? g.configure_fn(nullptr, &debug.header) : FFX_API_RETURN_NO_PROVIDER;
        if (FFX_API_RETURN_OK != rc)
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: the runtime's input checks may not reach this log (%s)",
                        g.configure_fn ? return_code_name(rc) : "the library has no ffxConfigure");
    }

    bool create_context(const ContextKey& key)
    {
        PROF_EVENT("VK::FsrCreateContext", PROF_CAT(Rendering));
        g.messages.clear();
        if (RenderDebug::Enabled())
            route_messages();
        set_wave_widening(key.wave64);
        const VkDeviceContext dc = device_context();
        ffxCreateContextDescUpscale cd = describe_context(key);
        ffxContext ctx = nullptr;
        const ffxReturnCode_t modern = create_with_backend(cd, dc, key.provider, &ctx);
        ffxReturnCode_t legacy = FFX_API_RETURN_OK;
        if (FFX_API_RETURN_OK != modern || !ctx)
        {
            ctx = nullptr;
            legacy = create_with_deprecated_backend(cd, dc, key.provider, &ctx);
        }
        if (FFX_API_RETURN_OK != legacy || !ctx)
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: context creation failed for '%s', render %ux%u output %ux%u (backend %s, deprecated backend %s)",
                        g.providers[g.chosen].name.c_str(), key.render.width, key.render.height, key.output.width,
                        key.output.height, return_code_name(modern), return_code_name(legacy));
            return false;
        }

        g.ctx = ctx;
        g.key = key;
        g.fresh = true;
        const Provider& p = g.providers[g.chosen];
        RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "FSR: context created, render %ux%u output %ux%u, provider id=0x%llx '%s'", key.render.width,
                    key.render.height, key.output.width, key.output.height, (unsigned long long)p.id, p.name.c_str());
        return true;
    }

    ContextKey key_for(const VK_UpscaleFrame& f)
    {
        ContextKey key;
        key.render = f.render_size;
        key.output = f.output.extent;
        key.provider = g.providers[g.chosen].id;
        key.debug_view = s_options.debug_view;
        key.wave64 = s_options.wave64 && g.providers[g.chosen].major > kFallbackMajor && device_gains_from_wave64();
        return key;
    }

    //	Puts kFallbackMajor in place of a version that could not be created or run. False when it is what failed, or is
    //	not offered.
    bool fall_back()
    {
        const size_t fallback = newest_shipped(kFallbackMajor);
        if (g.fell_back || kNoProvider == fallback || fallback == g.chosen)
            return false;
        g.fell_back = true;
        select_provider();
        return true;
    }

    //	One failed frame toward the limit. `ran` says a context refused the dispatch, which another version may not.
    void count_failed_frame(bool ran)
    {
        if (++g.failed_frames < kMaxFailedFrames)
            return;
        if (ran && fall_back())
        {
            g.failed_frames = 0;
            return;
        }
        g.disabled = true;
        RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                    "FSR: disabled after %d consecutive failed frames; vid_restart or another r__vk_fsr_version tries again",
                    kMaxFailedFrames);
    }

    //	True when a context for this frame exists afterwards. A key change destroys the old context first, and a key
    //	whose creation failed is not retried.
    bool ensure_context(const VK_UpscaleFrame& f)
    {
        ContextKey key = key_for(f);
        if (g.ctx && g.key == key)
            return true;
        if (g.create_failed && g.failed_key == key)
            return false;
        destroy_context();
        bool created = create_context(key);
        if (!created && fall_back())
        {
            key = key_for(f);
            created = create_context(key);
        }
        g.create_failed = !created;
        if (!created)
            g.failed_key = key;
        return created;
    }

    // ---------------------------------------------------------------------------
    // Frame
    // ---------------------------------------------------------------------------

    bool image_usable(const VK_UpscaleImage& img)
    {
        return VK_NULL_HANDLE != img.image && 0 != img.extent.width && 0 != img.extent.height &&
               FFX_API_SURFACE_FORMAT_UNKNOWN != ffxApiGetSurfaceFormatVK(img.format);
    }

    bool covers(const VK_UpscaleImage& img, VkExtent2D size)
    {
        return img.extent.width >= size.width && img.extent.height >= size.height;
    }

    bool frame_usable(const VK_UpscaleFrame& f)
    {
        return VK_NULL_HANDLE != f.cmd && 0 != f.render_size.width && 0 != f.render_size.height &&
               image_usable(f.color) && image_usable(f.depth) && image_usable(f.motion) && image_usable(f.output) &&
               covers(f.color, f.render_size) && covers(f.depth, f.render_size) && covers(f.motion, f.render_size);
    }

    //	FidelityFX reads depth as floating point; a D24 image maps to an integer surface format it cannot use.
    bool depth_format_is_float(VkFormat format)
    {
        return VK_FORMAT_D32_SFLOAT_S8_UINT == format || VK_FORMAT_D32_SFLOAT == format;
    }

    //	Refusals are logged once each, then counted like any other failed frame.
    bool accept_frame(const VK_UpscaleFrame& f)
    {
        if (!frame_usable(f))
        {
            if (!g.bad_input_logged)
            {
                g.bad_input_logged = true;
                RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                            "FSR: dispatch refused, bad input (cmd %p, render %ux%u, color %p/%d %ux%u, depth %p/%d %ux%u, "
                            "motion %p/%d %ux%u, output %p/%d %ux%u)",
                            (void*)f.cmd, f.render_size.width, f.render_size.height, (void*)f.color.image, int(f.color.format),
                            f.color.extent.width, f.color.extent.height, (void*)f.depth.image, int(f.depth.format),
                            f.depth.extent.width, f.depth.extent.height, (void*)f.motion.image, int(f.motion.format),
                            f.motion.extent.width, f.motion.extent.height, (void*)f.output.image, int(f.output.format),
                            f.output.extent.width, f.output.extent.height);
            }
            return false;
        }
        if (!depth_format_is_float(f.depth.format))
        {
            if (!g.bad_depth_logged)
            {
                g.bad_depth_logged = true;
                RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                            "FSR: dispatch refused, depth format %d is not floating point (need D32_SFLOAT[_S8_UINT])",
                            int(f.depth.format));
            }
            return false;
        }
        return true;
    }

    //	The description carries the image's own extent, which can exceed render_size for the inputs and is the
    //	upscale size for the output. For a depth-stencil image the SDK helper adds the depth and stencil usage
    //	bits the backend rebuilds the image format from.
    FfxApiResource describe_image(const VK_UpscaleImage& img, VkImageUsageFlags usage, uint32_t state)
    {
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = img.format;
        ci.extent = {img.extent.width, img.extent.height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = usage;
        return ffxApiGetResourceVK((void*)img.image, ffxApiGetImageResourceDescriptionVK(img.image, ci, 0), state);
    }

    FfxApiResource read_image(const VK_UpscaleImage& img)
    {
        return describe_image(img, VK_IMAGE_USAGE_SAMPLED_BIT, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    }

    FfxApiResource write_image(const VK_UpscaleImage& img)
    {
        return describe_image(img, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    //	The SDK debug check rejects less than 1 ms, and a frame time can floor far below that.
    float clamped_frame_time_ms(float ms)
    {
        if (ms <= 0.f)
            return 16.6f;
        return ms < 1.f ? 1.f : (ms > 1000.f ? 1000.f : ms);
    }

    ffxDispatchDescUpscale describe_dispatch(const VK_UpscaleFrame& f)
    {
        ffxDispatchDescUpscale d{};
        d.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
        d.commandList = f.cmd;
        d.color = read_image(f.color);
        d.depth = read_image(f.depth);
        d.motionVectors = read_image(f.motion);
        d.output = write_image(f.output);
        d.jitterOffset = {f.jitter_x, f.jitter_y};
        //	FSR wants motion from the current to the previous frame in pixels. The frame's vectors point from
        //	previous to current in UV units, so the scale negates and converts.
        d.motionVectorScale = {-float(f.render_size.width), -float(f.render_size.height)};
        d.renderSize = {f.render_size.width, f.render_size.height};
        d.upscaleSize = {f.output.extent.width, f.output.extent.height};
        d.enableSharpening = false; //	R5 sharpens in its own pass, as R4 does
        d.frameTimeDelta = clamped_frame_time_ms(f.frame_time_ms);
        d.preExposure = 1.f;
        d.reset = f.reset || g.fresh; //	a context created this frame has no history to keep
        d.cameraNear = f.near_z;
        d.cameraFar = f.far_z;
        d.cameraFovAngleVertical = f.fov_y;
        d.viewSpaceToMetersFactor = 1.f;                  //	X-Ray world units are metres
        d.flags = FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB; //	see the header comment
        if (g.key.debug_view)
            d.flags |= FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW;
        return d;
    }

    bool record_dispatch(const VK_UpscaleFrame& f)
    {
        ffxDispatchDescUpscale d = describe_dispatch(f);
        const ffxReturnCode_t rc = g.dispatch_fn(&g.ctx, &d.header);
        if (FFX_API_RETURN_OK != rc)
        {
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: dispatch failed (%s, %d/%d)", return_code_name(rc), g.failed_frames + 1, kMaxFailedFrames);
            return false;
        }
        //	The library builds its pipelines in the first dispatch, not at creation.
        if (g.fresh && g.key.wave64)
            RendererLog(ELogCategory::Pipeline, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                        "FSR: %u shaders run in waves of 64 (r__vk_fsr_wave64)", s_wave.widened.load(std::memory_order_relaxed));
        g.fresh = false;
        return true;
    }
} // namespace

//	A device whose depth format FSR cannot read would build the low-resolution targets, fail every dispatch and
//	end up latched off with the frame stuck at the render size, so it is refused up front. HWVK.depth_stencil_format
//	is the one depth format of the renderer, and the upscale frame's depth image has it.
bool vk_fsr_available()
{
    if (g.disabled)
        return false;
    if (!depth_format_is_float(HWVK.depth_stencil_format))
    {
        if (!g.unfit_depth_logged)
        {
            g.unfit_depth_logged = true;
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "FSR: unavailable, depth format %d is not floating point", int(HWVK.depth_stencil_format));
        }
        return false;
    }
    return load_library() && providers_ready();
}

bool vk_fsr_dispatch(const VK_UpscaleFrame& f)
{
    if (!vk_fsr_available())
        return false;
    const bool ready = accept_frame(f) && ensure_context(f);
    if (!ready || !record_dispatch(f))
    {
        count_failed_frame(ready);
        return false;
    }
    g.failed_frames = 0;
    return true;
}

//	A change is a retry, like a target rebuild: what failed may have failed because of the old options. The next
//	dispatch rebuilds the context if the provider, the view or the wave size changed, and otherwise retries with the
//	one it has, or creates one if there is none.
void vk_fsr_set_options(const VK_FsrOptions& options)
{
    const bool new_version = options.version != s_options.version;
    if (!new_version && options.debug_view == s_options.debug_view && options.wave64 == s_options.wave64)
        return;
    const bool reselect = new_version || g.fell_back;
    s_options = options;
    clear_failures();
    if (reselect && !g.providers.empty())
        select_provider();
}

//	The library, its entry points and the provider list belong to the loaded library and the device, so they
//	stay. What a failed run latched is cleared: a target rebuild is the user's retry.
void vk_fsr_release_context()
{
    destroy_context();
    const bool fell_back = g.fell_back;
    clear_failures();
    if (fell_back)
        select_provider();
}

void vk_fsr_release()
{
    destroy_context();
    if (g.dll)
        FreeLibrary(g.dll);
    g = FsrState();
}
