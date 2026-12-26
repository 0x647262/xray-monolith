#include "stdafx.h"
#include "render.h"

IRender_interface::~IRender_interface() {
};

namespace
{
    thread_local bool t_hud_loading = false;
    thread_local bool t_hands_bone_parts = false;
}

bool IRender_interface::HudLoadingGet()
{
    return t_hud_loading;
}

void IRender_interface::HudLoadingSet(bool value)
{
    t_hud_loading = value;
}

bool IRender_interface::HandsBonePartsGet()
{
    return t_hands_bone_parts;
}

void IRender_interface::HandsBonePartsSet(bool value)
{
    t_hands_bone_parts = value;
}

//ENGINE_API IRender_interface* Render = NULL;

// resources
IRender_Light::~IRender_Light()
{
    ::Render->light_destroy(this);
}

IRender_Glow::~IRender_Glow()
{
    ::Render->glow_destroy(this);
}
