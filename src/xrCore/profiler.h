#pragma once

#include <cstdint>

// Profiler backends
#define PROFILER_NONE (0)
#define PROFILER_TRACY (1)
#define PROFILER_OPTICK (2) // stands for a profiler this build does not have

// Set active profiler backend
#if !defined(XRCORE_PROFILER)
#define XRCORE_PROFILER PROFILER_NONE
#endif

// Zones, plots and thread names exist only when the backend is selected and Tracy itself is enabled
#if (XRCORE_PROFILER == PROFILER_TRACY) && defined(TRACY_ENABLE)
#define XR_PROFILER_ENABLED 1
#else
#define XR_PROFILER_ENABLED 0
#endif

namespace xrProfiler
{
    // Zone colour (0xRRGGBB); None leaves the colour to the viewer
    enum class Category : uint32_t
    {
        None = 0x000000,
        AI = 0xE74C3C,
        Animation = 0xF39C12,
        Audio = 0x9B59B6,
        Camera = 0x1ABC9C,
        Debug = 0x95A5A6,
        GPU_Lighting = 0xF1C40F,
        GPU_PostFX = 0xE91E63,
        GPU_Scene = 0x2E86C1,
        GPU_Shadows = 0x5D6D7E,
        GPU_UI = 0x58D68D,
        GPU_VFX = 0xAF7AC5,
        GPU_Water = 0x3498DB,
        GameLogic = 0xD35400,
        IO = 0x8D6E63,
        Input = 0x2ECC71,
        Navigation = 0x27AE60,
        Network = 0x16A085,
        Physics = 0xC0392B,
        Rendering = 0x2980B9,
        Scene = 0x7F8C8D,
        Script = 0x8E44AD,
        Streaming = 0xB7950B,
        UI = 0x48C9B0,
        VFX = 0xEC7063,
        Visibility = 0x5DADE2,
        Wait = 0x626567,
    };

    enum class PlotFormat : uint8_t
    {
        Number,
        Memory,
        Percentage
    };
}

#define PROF_CAT(X) (::xrProfiler::Category::X)

#if XR_PROFILER_ENABLED
#include <tracy/Tracy.hpp>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace xrProfiler
{
    // Overloads take the optional PROF_EVENT arguments: (), ("name"), (PROF_CAT(X)), ("name", PROF_CAT(X))
    constexpr ::tracy::SourceLocationData MakeSrcLoc(const char* function, const char* file, uint32_t line,
                                                     const char* name = nullptr, Category category = Category::None)
    {
        return {name, function, file, line, static_cast<uint32_t>(category)};
    }

    constexpr ::tracy::SourceLocationData MakeSrcLoc(const char* function, const char* file, uint32_t line, Category category)
    {
        return {nullptr, function, file, line, static_cast<uint32_t>(category)};
    }

    using SrcLoc = ::tracy::SourceLocationData;

    // Zone for the enclosing scope from a caller-owned source location, for names the PROF_EVENT macro cannot take
    // (one location per runtime id). The location must have static storage.
    class ScopedSrcZone
    {
    public:
        explicit ScopedSrcZone(const SrcLoc* location) : zone(location, TRACY_CALLSTACK, true)
        {
        }
        ScopedSrcZone(const ScopedSrcZone&) = delete;
        ScopedSrcZone& operator=(const ScopedSrcZone&) = delete;

    private:
        ::tracy::ScopedZone zone;
    };

    constexpr ::tracy::PlotFormatType ToTracy(PlotFormat format)
    {
        return format == PlotFormat::Memory       ? ::tracy::PlotFormatType::Memory
               : format == PlotFormat::Percentage ? ::tracy::PlotFormatType::Percentage
                                                  : ::tracy::PlotFormatType::Number;
    }

    // Threads keep the first name they get
    inline bool& ThreadNamed()
    {
        static thread_local bool named = false;
        return named;
    }

    inline void RegisterThread(const char* name)
    {
        bool& named = ThreadNamed();
        if (named)
            return;
        named = true;
        ::tracy::SetThreadName(name);
    }

    // Pool workers take a numbered name before the first engine task they run
    inline void RegisterWorker()
    {
        if (ThreadNamed())
            return;
        static xr_atomic_u32 count{0};
        char name[32];
        snprintf(name, sizeof(name), "PPL Worker %u", ++count);
        RegisterThread(name);
    }

    inline bool IsConnected()
    {
        return TracyIsConnected;
    }

    // Grows with every viewer that attaches, 0 while none is attached
    inline uint64_t ConnectionId()
    {
        if (!TracyIsConnected)
            return 0;
#ifdef TRACY_ON_DEMAND
        return ::tracy::GetProfiler().ConnectionId();
#else
        return 1;
#endif
    }

    // Tracy asserts a message shorter than 65535 bytes, so longer text is cut
    inline size_t MessageLength(const char* text)
    {
        const size_t length = strlen(text);
        return length < 65535 ? length : 65534;
    }
}

// Zone for the enclosing scope, named so PROF_TAG can attach to it. Two PROF_EVENTs in one scope do not compile.
#define PROF_EVENT(...)                                                                         \
    static constexpr ::tracy::SourceLocationData TracyConcat(xr_prof_srcloc_, TracyLine) =      \
        ::xrProfiler::MakeSrcLoc(TracyFunction, TracyFile, uint32_t(TracyLine), ##__VA_ARGS__); \
    SuppressVarShadowWarning(::tracy::ScopedZone ___tracy_scoped_zone(&TracyConcat(xr_prof_srcloc_, TracyLine), TRACY_CALLSTACK, true))
// Auxiliary line-named zone for wrapper macros (RENDER_SCOPE, PIX_EVENT) that may share a block with PROF_EVENT.
#define PROF_EVENT_AUX(...)                                                                     \
    static constexpr ::tracy::SourceLocationData TracyConcat(xr_prof_srcloc_, TracyLine) =      \
        ::xrProfiler::MakeSrcLoc(TracyFunction, TracyFile, uint32_t(TracyLine), ##__VA_ARGS__); \
    ::tracy::ScopedZone TracyConcat(xr_prof_aux_zone_, TracyLine)(&TracyConcat(xr_prof_srcloc_, TracyLine), TRACY_CALLSTACK, true)
// Runtime zone name, copied by Tracy
#define PROF_EVENT_DYNAMIC(Name) SuppressVarShadowWarning(ZoneTransientN(___tracy_scoped_zone, Name, true))
#define PROF_TAG(Name, Value) ZoneTextF("%s: %lld", Name, static_cast<long long>(Value))
// Text on the enclosing PROF_EVENT zone, copied by Tracy. The arguments are evaluated only while a viewer is connected.
// The text must be shorter than 65535 bytes
#define PROF_TEXT(Text, Length)          \
    do                                   \
    {                                    \
        if (::xrProfiler::IsConnected()) \
            ZoneText(Text, Length);      \
    } while (0)
#define PROF_TEXT_F(...)                               \
    do                                                 \
    {                                                  \
        if (::xrProfiler::IsConnected())               \
            ___tracy_scoped_zone.TextFmt(__VA_ARGS__); \
    } while (0)
// Names the zone that threads show while they wait for one xrCriticalSection, instead of the common
// "xrCriticalSection::Enter". Call it before a second thread can use the lock. Name must be a string literal
#define PROF_LOCK_NAME(Lock, Name)                                                                         \
    do                                                                                                     \
    {                                                                                                      \
        static constexpr ::xrProfiler::SrcLoc xr_prof_lock =                                               \
            ::xrProfiler::MakeSrcLoc(TracyFunction, TracyFile, uint32_t(TracyLine), Name, PROF_CAT(Wait)); \
        (Lock).SetProfilerZone(&xr_prof_lock);                                                             \
    } while (0)
#define PROF_THREAD(Name) ::xrProfiler::RegisterThread(Name);
#define PROF_FRAME(Name) FrameMark
// A second frame set: each call ends one frame of the set and starts the next. Name must be a string literal
#define PROF_FRAME_NAMED(Name) FrameMarkNamed(Name)
#define PROF_PLOT(Name, Value) TracyPlot(Name, static_cast<int64_t>(Value))
#define PROF_PLOT_F(Name, Value) TracyPlot(Name, static_cast<double>(Value))
#define PROF_PLOT_MEM(Name, Value) TracyPlot(Name, static_cast<int64_t>(Value))
#define PROF_PLOT_CONFIG(Name, Format, Step, Fill, Color) TracyPlotConfig(Name, ::xrProfiler::ToTracy(Format), Step, Fill, Color)
// Text and Color are evaluated only while a viewer is connected, and a null text is dropped
#define PROF_MSG(Text)                                                                 \
    do                                                                                 \
    {                                                                                  \
        if (::xrProfiler::IsConnected())                                               \
        {                                                                              \
            const char* xr_prof_text = (Text);                                         \
            if (xr_prof_text)                                                          \
                TracyMessage(xr_prof_text, ::xrProfiler::MessageLength(xr_prof_text)); \
        }                                                                              \
    } while (0)
#define PROF_MSG_C(Text, Color)                                                                \
    do                                                                                         \
    {                                                                                          \
        if (::xrProfiler::IsConnected())                                                       \
        {                                                                                      \
            const char* xr_prof_text = (Text);                                                 \
            if (xr_prof_text)                                                                  \
                TracyMessageC(xr_prof_text, ::xrProfiler::MessageLength(xr_prof_text), Color); \
        }                                                                                      \
    } while (0)
// Text for the viewer's info window. Tracy keeps it for the life of the process and replays it on every connection, so
// send facts that hold for the whole run, never anything per frame
#define PROF_APP_INFO(Text)                                                        \
    do                                                                             \
    {                                                                              \
        const char* xr_prof_text = (Text);                                         \
        if (xr_prof_text)                                                          \
            TracyAppInfo(xr_prof_text, ::xrProfiler::MessageLength(xr_prof_text)); \
    } while (0)
#define START_PROFILE(...) \
    {                      \
        PROF_EVENT(__VA_ARGS__)
#define STOP_PROFILE }
#else
namespace xrProfiler
{
    inline bool IsConnected()
    {
        return false;
    }
    inline uint64_t ConnectionId()
    {
        return 0;
    }
}

#define PROF_EVENT(...)
#define PROF_EVENT_AUX(...)
#define PROF_EVENT_DYNAMIC(Name)
#define PROF_TAG(Name, Value)
#define PROF_TEXT(Text, Length)
#define PROF_TEXT_F(...)
#define PROF_LOCK_NAME(Lock, Name)
#define PROF_THREAD(Name)
#define PROF_FRAME(Name)
#define PROF_FRAME_NAMED(Name)
#define PROF_PLOT(Name, Value)
#define PROF_PLOT_F(Name, Value)
#define PROF_PLOT_MEM(Name, Value)
#define PROF_PLOT_CONFIG(Name, Format, Step, Fill, Color)
#define PROF_MSG(Text)
#define PROF_MSG_C(Text, Color)
#define PROF_APP_INFO(Text)
#define START_PROFILE(...) {
#define STOP_PROFILE }
#endif
