#include "stdafx.h"
#include "reshade_compat.h"
#include <algorithm>
#include <mutex>
#include <vector>
EXTERN_C IMAGE_DOS_HEADER __ImageBase;
#pragma warning(disable : 4047)
HINSTANCE hInstance = (HINSTANCE)&__ImageBase;
#pragma warning(default : 4047)

//Credits for idea SSE ReShade Helper https://www.nexusmods.com/skyrimspecialedition/mods/78961

static reshade::api::effect_runtime* m_runtime = nullptr;
static reshade::api::command_list* m_cmdlist = nullptr;
static reshade::api::resource_view m_rtv;
static reshade::api::resource_view m_rtv_srgb;

static void on_reshade_begin_effects(reshade::api::effect_runtime* runtime, reshade::api::command_list* cmd_list, reshade::api::resource_view rtv, reshade::api::resource_view rtv_srgb)
{
    m_runtime = runtime;
    m_cmdlist = cmd_list;
    m_rtv = rtv;
    m_rtv_srgb = rtv_srgb;
}

namespace
{
    namespace api = reshade::api;

    //	Every event used here is one the standard ReShade build delivers. It refuses reset_command_list and the render pass
    //	events to add-ons, which only the build with full add-on support allows.
    namespace vulkan
    {
        struct BackBufferViews
        {
            api::device* device;
            api::resource image;
            api::resource_view linear;
            api::resource_view srgb;
        };

        ReShadeVulkanHost* host = nullptr;

        //	The callbacks run on the thread that presents or rebuilds the swapchain, the lookups on the render thread.
        std::mutex guard;
        std::vector<api::effect_runtime*> runtimes;
        std::vector<BackBufferViews> views;

        thread_local bool capturing = false;
        thread_local api::command_list* captured = nullptr;

        void add_runtime(api::effect_runtime* runtime)
        {
            if (runtime->get_device()->get_api() != api::device_api::vulkan)
                return;
            std::lock_guard<std::mutex> lock(guard);
            if (std::find(runtimes.begin(), runtimes.end(), runtime) == runtimes.end())
                runtimes.push_back(runtime);
        }

        void drop_views(api::device* device)
        {
            std::lock_guard<std::mutex> lock(guard);
            for (size_t i = views.size(); i-- > 0;)
            {
                if (device && views[i].device != device)
                    continue;
                views[i].device->destroy_resource_view(views[i].linear);
                views[i].device->destroy_resource_view(views[i].srgb);
                views.erase(views.begin() + i);
            }
        }

        //	The swapchain exists before this add-on registers, so its init_effect_runtime has been missed. Every present
        //	names the runtime again.
        void on_present(api::effect_runtime* runtime)
        {
            add_runtime(runtime);
        }

        void on_init_runtime(api::effect_runtime* runtime)
        {
            add_runtime(runtime);
        }

        //	ReShade has waited for the GPU by now. Views are only made for a runtime listed here, and this comes before its
        //	swapchain goes.
        void on_destroy_runtime(api::effect_runtime* runtime)
        {
            {
                std::lock_guard<std::mutex> lock(guard);
                runtimes.erase(std::remove(runtimes.begin(), runtimes.end(), runtime), runtimes.end());
            }
            drop_views(runtime->get_device());
        }

        void on_init_command_list(api::command_list* cmd_list)
        {
            if (capturing)
                captured = cmd_list;
        }

        api::effect_runtime* find_runtime(api::resource image)
        {
            std::lock_guard<std::mutex> lock(guard);
            for (api::effect_runtime* runtime : runtimes)
            {
                for (uint32_t i = 0, count = runtime->get_back_buffer_count(); i < count; ++i)
                {
                    if (runtime->get_back_buffer(i) == image)
                        return runtime;
                }
            }
            return nullptr;
        }

        //	The two views every live runtime has made of each back buffer for its own pass, and has no getter for: one that
        //	writes values as they are and one that encodes them as sRGB, for effects that ask for it. ReShade makes the
        //	swapchain mutable for them. A 10-bit format has no sRGB variant, so both name the same one there.
        BackBufferViews views_of(api::device* device, api::resource image)
        {
            std::lock_guard<std::mutex> lock(guard);
            for (const BackBufferViews& v : views)
            {
                if (v.device == device && v.image == image)
                    return v;
            }

            BackBufferViews v = {device, image, {0}, {0}};
            const api::format format = device->get_resource_desc(image).texture.format;
            if (!device->create_resource_view(image, api::resource_usage::render_target, api::resource_view_desc(api::format_to_default_typed(format, 0)), &v.linear))
                v.linear = {0};
            if (!device->create_resource_view(image, api::resource_usage::render_target, api::resource_view_desc(api::format_to_default_typed(format, 1)), &v.srgb))
                v.srgb = {0};
            views.push_back(v);
            return v;
        }

        bool registered = false;

        void add_events()
        {
            registered = reshade::register_addon(hInstance);
            if (!registered)
                return;
            reshade::register_event<reshade::addon_event::init_command_list>(on_init_command_list);
            reshade::register_event<reshade::addon_event::init_effect_runtime>(on_init_runtime);
            reshade::register_event<reshade::addon_event::destroy_effect_runtime>(on_destroy_runtime);
            reshade::register_event<reshade::addon_event::reshade_present>(on_present);
        }

        void remove_events()
        {
            reshade::unregister_event<reshade::addon_event::init_command_list>(on_init_command_list);
            reshade::unregister_event<reshade::addon_event::init_effect_runtime>(on_init_runtime);
            reshade::unregister_event<reshade::addon_event::destroy_effect_runtime>(on_destroy_runtime);
            reshade::unregister_event<reshade::addon_event::reshade_present>(on_present);
            reshade::unregister_addon(hInstance);
            registered = false;
            drop_views(nullptr);
            std::lock_guard<std::mutex> lock(guard);
            runtimes.clear();
        }
    }
}

void reshade_set_vulkan_host(ReShadeVulkanHost* host)
{
    vulkan::host = host;
}

bool reshade_vulkan_presents(uint64_t image)
{
    return image && vulkan::find_runtime({image});
}

void reshade_vulkan_capture_begin()
{
    vulkan::captured = nullptr;
    vulkan::capturing = true;
}

void* reshade_vulkan_capture_end(uint64_t command_buffer)
{
    vulkan::capturing = false;
    api::command_list* const list = vulkan::captured;
    vulkan::captured = nullptr;
    return list && list->get_native() == command_buffer ? list : nullptr;
}

//	From 6.8 on ReShade learns which image is current only when it is presented, so it takes this one for a target of
//	the add-on's own and compiles each effect file with an enabled technique once more for it, with the colour space
//	"unknown". While it compiles, no effects are drawn, here or at present. The default set cannot be made to match:
//	set_color_space refuses "unknown".
void reshade_vulkan_render(void* command_list, uint64_t image, uint64_t view)
{
    api::effect_runtime* const runtime = vulkan::find_runtime({image});
    if (!runtime)
        return;
    const vulkan::BackBufferViews views = vulkan::views_of(runtime->get_device(), {image});
    const api::resource_view linear = views.linear.handle ? views.linear : api::resource_view{view};
    const api::resource_view srgb = views.srgb.handle ? views.srgb : linear;
    runtime->render_effects(static_cast<api::command_list*>(command_list), linear, srgb);
}

void render_reshade_effects()
{
    if (vulkan::host)
        vulkan::host->render_effects();
    else if (m_runtime)
        m_runtime->render_effects(m_cmdlist, m_rtv, m_rtv_srgb);
}

bool init_reshade()
{
    if (vulkan::host)
    {
        vulkan::host->exclusive(vulkan::add_events);
        return vulkan::registered;
    }

    if (!reshade::register_addon(hInstance))
        return false;

    reshade::register_event<reshade::addon_event::reshade_begin_effects>(on_reshade_begin_effects);

    return true;
}

void unregister_reshade()
{
    if (vulkan::host)
    {
        vulkan::host->release();
        vulkan::host->exclusive(vulkan::remove_events);
        return;
    }

    reshade::unregister_event<reshade::addon_event::reshade_begin_effects>(on_reshade_begin_effects);
    reshade::unregister_addon(hInstance);
    m_runtime = nullptr;
    m_cmdlist = nullptr;
    m_rtv.handle = 0;
    m_rtv_srgb.handle = 0;
}
