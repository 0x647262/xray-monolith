//	r5_console.cpp - r5_console.h: the console variables and commands only the Vulkan renderer has.

#include "stdafx.h"
#include "r5_console.h"
#include "r5_upscaler.h"
#include "r5_latency.h"
#include "../xrRenderVK/vkEngineThread.h" // vk_on_engine_thread
#include "../xrRenderVK/vkDrawTimer.h"    // r__vk_draw_timer
#include "../xrRenderVK/vkHW.h"           // r__vk_streaming_budget
#include "../xrRenderVK/vkResidency.h"
#include "../xrRenderVK/vkSH_Texture.h" // r__vk_ram_payload_mb, r__vk_ui_async
#include "../../xrEngine/xr_ioconsole.h"
#include "../../xrEngine/xr_ioc_cmd.h"

//	r5_upscaler.h and r5_latency.h are included for the type check alone: the shared console declares the entry
//	points it calls in xrRender_console.h, and a return type that differs from the R5 header's fails here (a
//	differing parameter list only declares an overload, which fails at link).

int r__vkdebug_gbuffer = 0;
int r__vk_grade_windowed = 0;
int r__vk_prewarm_ms = 3000;
int r__vk_fsr_version = 3;
int r__vk_fsr_wave64 = 1;
int r__vk_low_latency = 1;
int r__vk_detail_async = 1;
int r__vk_fsr_debug_view = 0;

namespace
{
    //	A variable cfg_save never writes into user.ltx.
    template <class Command>
    class CCC_NoUserLtx : public Command
    {
    public:
        using Command::Command;
        virtual void Save(IWriter*)
        {
        }
    };

    //	CMD4 pastes the class name into an identifier, so it takes no template-ids: hence these aliases.
    using CCC_IntegerNoSave = CCC_NoUserLtx<CCC_Integer>;

    //	The r__vk_* settings have their own file under $app_data_root$: DX executables share user.ltx and drop
    //	the lines of commands they do not register.
    constexpr LPCSTR k_vk_settings_file = "user_r5.ltx";
    xr_vector<IConsole_Command*> s_vk_settings;

    template <class Command>
    class CCC_VK_Setting : public CCC_NoUserLtx<Command>
    {
    public:
        template <class... Args>
        CCC_VK_Setting(Args... args) : CCC_NoUserLtx<Command>(args...)
        {
            s_vk_settings.push_back(this);
        }
    };
    using CCC_VK_Integer = CCC_VK_Setting<CCC_Integer>;
    using CCC_VK_Float = CCC_VK_Setting<CCC_Float>;

    //	Hands the FSR options to the upscaler at once, so the log answers a change made in the menu too. A script can
    //	run a command on the game thread while a frame is recorded; that change waits for the next FSR dispatch.
    template <class Command>
    class CCC_FsrOption : public Command
    {
    public:
        using Command::Command;
        virtual void Execute(LPCSTR args)
        {
            Command::Execute(args);
            if (vk_on_engine_thread())
                r5_upscaler_fsr_options_changed();
        }
    };
    using CCC_FsrSetting = CCC_FsrOption<CCC_VK_Integer>;
    using CCC_FsrDebugView = CCC_FsrOption<CCC_IntegerNoSave>;

    void r5_vk_settings_path(string_path& path)
    {
        FS.update_path(path, "$app_data_root$", k_vk_settings_file);
    }

    void r5_save_vk_settings()
    {
        string_path path;
        r5_vk_settings_path(path);
        //	A read-only file is the user pinning the values.
        const DWORD attributes = GetFileAttributesA(path);
        if (INVALID_FILE_ATTRIBUTES != attributes && (attributes & FILE_ATTRIBUTE_READONLY))
            return;

        IWriter* F = FS.w_open(path);
        for (IConsole_Command* command : s_vk_settings)
        {
            IConsole_Command::TStatus status;
            command->Status(status);
            F->w_printf("%s %s\r\n", command->Name(), status);
        }
        FS.w_close(F);
    }

    //	Runs before the engine executes user.ltx, so a r__vk_* line still in that file wins over this one.
    void r5_load_vk_settings()
    {
        string_path path;
        r5_vk_settings_path(path);
        if (!FS.exist(path))
            return;
        IReader* F = FS.r_open(path);
        if (!F)
            return;
        string1024 line;
        while (!F->eof())
        {
            F->r_string(line, sizeof(line));
            Console->Execute(line);
        }
        FS.r_close(F);
    }

    //	vk_residency <texture_name> <skip>   - request an exact resident top-mip skip
    //	vk_residency status <texture_name>   - report requested/wanted/resident/pending/state
    //	vk_residency auto                    - report the automatic controller's status line
    //	Only tokenizes and reports the synchronous admission result; demotion and promotion live in
    //	vkResidency.h/.cpp.
    class CCC_VK_Residency : public IConsole_Command
    {
    public:
        CCC_VK_Residency(LPCSTR N) : IConsole_Command(N) {};

        //	Has no value to keep in user.ltx; its turn in cfg_save writes the settings file.
        virtual void Save(IWriter*)
        {
            r5_save_vk_settings();
        }

        virtual void Execute(LPCSTR args)
        {
            string256 tok1, tok2;
            tok1[0] = 0;
            tok2[0] = 0;
            sscanf(args, "%255s %255s", tok1, tok2);

            if (EQ(tok1, "auto"))
            {
                // string4096: the line is built from four string512 parts plus template text, so a
                // shorter buffer truncates it once both texture names are set.

                string4096 out;
                r5_vk_residency_auto_status(out, sizeof(out));
                Msg("- vk_residency auto: %s", out);
                return;
            }

            if (0 == tok1[0] || 0 == tok2[0])
            {
                InvalidSyntax();
                return;
            }

            if (EQ(tok1, "status"))
            {
                string256 out;
                if (r5_vk_residency_status(tok2, out, sizeof(out)))
                    Msg("- vk_residency status: %s", out);
                return;
            }

            u32 skip = 0;
            if (1 != sscanf(tok2, "%u", &skip))
            {
                InvalidSyntax();
                return;
            }
            r5_vk_residency_request(tok1, skip);
        }

        virtual void Info(TInfo& I)
        {
            xr_strcpy(I, "'<texture_name> <skip>', 'status <texture_name>', or 'auto'");
        }
    };
} // namespace

void r5_register_console()
{
    CMD4(CCC_IntegerNoSave, "r__vkdebug_gbuffer", &r__vkdebug_gbuffer, 0, 11);
    CMD1(CCC_VK_Residency, "vk_residency");
    CMD4(CCC_VK_Integer, "r__vk_grade_windowed", &r__vk_grade_windowed, 0, 1);
    CMD4(CCC_VK_Float, "r__vk_streaming_budget", &r__vk_streaming_budget, 0.10f, 1.00f);
    CMD4(CCC_VK_Integer, "r__vk_prewarm_ms", &r__vk_prewarm_ms, 0, 10000);
    CMD4(CCC_VK_Integer, "r__vk_ram_payload_mb", &r__vk_ram_payload_mb, 0, 65536);
    CMD4(CCC_VK_Integer, "r__vk_ui_async", &r__vk_ui_async, 0, 1);
    CMD4(CCC_VK_Integer, "r__vk_low_latency", &r__vk_low_latency, 0, 1);
    CMD4(CCC_VK_Integer, "r__vk_detail_async", &r__vk_detail_async, 0, 1);
    CMD4(CCC_FsrSetting, "r__vk_fsr_version", &r__vk_fsr_version, 3, 4);
    CMD4(CCC_FsrSetting, "r__vk_fsr_wave64", &r__vk_fsr_wave64, 0, 1);
    CMD4(CCC_FsrDebugView, "r__vk_fsr_debug_view", &r__vk_fsr_debug_view, 0, 1);
#if XR_PROFILER_ENABLED
    CMD4(CCC_IntegerNoSave, "r__vk_draw_timer", &r__vk_draw_timer, 0, 1);
#endif
    r5_load_vk_settings();
}
