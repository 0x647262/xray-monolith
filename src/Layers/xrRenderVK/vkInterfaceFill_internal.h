// vkInterfaceFill_internal.h : the Location table of a stage interface, shared by vkInterfaceFill.cpp, which
// builds it, and vkFxcLink.cpp. Not part of the interface in vkInterfaceFill.h.

#pragma once

#include "vkInterfaceFill.h"

// One Location of an interface: the variable that covers it and the offset of
// the Location inside an array/matrix variable.
struct R5IfaceSlot
{
    const R5IfaceVar* var = nullptr;
    u32 offset = 0;
};

bool r5_build_iface_slots(const R5StageIface& iface, xr_vector<R5IfaceSlot>& slots);
