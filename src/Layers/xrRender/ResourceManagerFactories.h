// ResourceManagerFactories.h : the API-neutral half of CResourceManager's
// resource factories (matrices, constants, the texture/matrix/constant lists,
// texture lookup and removal), plus the pure parts of the R3/R4/R5 shader, state
// and pass factories (registry name, legacy entry point, shader bus traits).
//
// CResourceManager's registries are private, and each renderer family compiles
// its own copy of the factory file (xrRender/ResourceManager_Resources.cpp for
// R1/R2, xrRenderDX10/dx10ResourceManager_Resources.cpp for R3/R4,
// xrRenderVK/vkResourceManager_Resources.cpp for R5), so the shared logic is
// header-only: the members pass their own registries and creationGuard in. What
// differs per backend stays in the callers: the log sink (a Log policy with
// NotFound(kind) / NotFound(kind, name)), the texture-registry generation bump
// on removal, and VK's eager HUD admission after a texture list is registered.
#ifndef ResourceManagerFactoriesH
#define ResourceManagerFactoriesH
#pragma once

#include "ResourceManager.h"

void fix_texture_name(LPSTR fn);

#if defined(USE_DX10) || defined(USE_DX11) || defined(USE_VK)
#include "../../xrEngine/shader_bus.h"

bool bus_slot_fits(u32 slot);
#endif

namespace resource_factory
{
//	Log sink of the D3D renderers: the engine log with the "! ERROR" marker.
struct MsgLog
{
	static void NotFound(const char* kind) { Msg("! ERROR: Failed to find %s", kind); }
	static void NotFound(const char* kind, const char* name) { Msg("! ERROR: Failed to find %s '%s'", kind, name); }
};

struct NoOp
{
	void operator()() const {}
};

template <class T>
BOOL reclaim(xr_vector<T*>& vec, const T* ptr)
{
	auto it = vec.begin();
	auto end = vec.end();
	for (; it != end; it++)
		if (*it == ptr)
		{
			vec.erase(it);
			return TRUE;
		}
	return FALSE;
}

//	Name -> resource registries (matrices, constants). A new entry is born
//	registered with one reference held by the registry.
template <class Item, class Registry>
Item* CreateRegistered(Registry& registry, xrCriticalSection& creationGuard, LPCSTR Name)
{
	R_ASSERT(Name && Name[0]);
	if (0 == stricmp(Name, "$null")) return NULL;

	xrCriticalSectionGuard guard(creationGuard);
	auto I = registry.find(Name);
	if (I != registry.end()) return I->second;
	else
	{
		Item* item = xr_new<Item>();
		item->dwFlags |= xr_resource_flagged::RF_REGISTERED;
		item->dwReference.store(1, std::memory_order_relaxed);
		registry.insert(mk_pair(item->set_name(Name), item));
		return item;
	}
}

//	on_erased runs under creationGuard right after the entry leaves the registry.
//	Only the entry that is this very object is removed: another one may hold its name by now.
template <class Log, class Registry, class Item, class OnErased = NoOp>
void DeleteRegistered(Registry& registry, xrCriticalSection& creationGuard, const Item* item, const char* kind,
	OnErased on_erased = OnErased())
{
	xrCriticalSectionGuard guard(creationGuard);
	//	Read under the guard: DropDyingTexture clears it from another thread.
	if (0 == (item->dwFlags & xr_resource_flagged::RF_REGISTERED)) return;
	auto I = registry.find(*item->cName);
	if (I == registry.end())
	{
		Log::NotFound(kind, *item->cName);
		return;
	}
	if (I->second != item) return;
	registry.erase(I);
	on_erased();
}

//	creationGuard held. A texture whose last reference is gone cannot be handed out: its destructor has
//	not unregistered it yet, so unregister it here and let a fresh one take the name.
template <class Textures>
void DropDyingTexture(Textures& textures, typename Textures::iterator I)
{
	I->second->dwFlags &= ~xr_resource_flagged::RF_REGISTERED;
	textures.erase(I);
}

//	creationGuard held. A new reference to the texture registered under Name, or an empty one when the
//	name is free to register.
template <class Textures>
ref_texture ClaimTexture(Textures& textures, LPCSTR Name)
{
	auto I = textures.find(Name);
	if (I == textures.end()) return ref_texture();

	CTexture* T = I->second;
	const bool unclaimed = 0 != (T->dwFlags & CTexture::RF_UNCLAIMED);
	T->dwFlags &= ~CTexture::RF_UNCLAIMED;
	if (T->try_add_ref()) return ref_texture(T, false);
	if (unclaimed) return ref_texture(T);
	DropDyingTexture(textures, I);
	return ref_texture();
}

//	creationGuard held. ClaimTexture's lookup for a caller that takes no reference.
template <class Textures>
bool HasTexture(Textures& textures, LPCSTR Name)
{
	auto I = textures.find(Name);
	if (I == textures.end()) return false;

	const CTexture* T = I->second;
	if ((T->dwFlags & CTexture::RF_UNCLAIMED) || 0 != T->dwReference.load(std::memory_order_relaxed)) return true;
	DropDyingTexture(textures, I);
	return false;
}

//	Leaves size alone unless the texture is loaded and has dimensions.
inline void ReadTextureSize(CTexture& T, Fvector2& size)
{
	if (!T.flags.bLoaded) return;
	const u32 w = T.get_Width();
	const u32 h = T.get_Height();
	if (w && h) size.set(float(w), float(h));
}

//	Lookup only: never registers or loads. The name is normalised as
//	_CreateTexture normalises its key. True when a live texture is registered
//	under it; size, when given, then receives its dimensions.
template <class Registry>
bool FindTexture(Registry& textures, xrCriticalSection& creationGuard, LPCSTR _Name, Fvector2* size)
{
	if (!_Name || !_Name[0]) return false;
	if (0 == xr_strcmp(_Name, "null")) return false;

	string_path Name;
	xr_strcpy(Name, _Name);
	fix_texture_name(Name);

	//	Outlives the guard: dropping the last reference runs the texture's destructor.
	ref_texture pin;
	{
		xrCriticalSectionGuard guard(creationGuard);
		auto I = textures.find(Name);
		if (I == textures.end()) return false;

		CTexture* T = I->second;
		if (!T->try_add_ref())
		{
			if (0 == (T->dwFlags & CTexture::RF_UNCLAIMED)) return false;
			//	There is no reference to take, so read under the guard: only a claim, which needs
			//	it, can lead to destruction. A load in progress is not waited for while it is held.
			if (size && !T->flags.bLoading) ReadTextureSize(*T, *size);
			return true;
		}
		pin = ref_texture(T, false);
	}
	if (size) ReadTextureSize(*pin, *size);
	return true;
}

template <class Textures>
void VerifyTextures(Textures& textures)
{
	for (auto I = textures.begin(); I != textures.end(); I++)
	{
		R_ASSERT(I->first);
		R_ASSERT(I->second);
		R_ASSERT(I->second->cName);
		R_ASSERT(0 == xr_strcmp(I->first, *I->second->cName));
	}
}

//	Shared lists. The caller holds creationGuard around FindOrRegisterList.
template <class List>
List* FindOrRegisterList(xr_vector<List*>& lists, List& L)
{
	for (u32 it = 0; it < lists.size(); it++)
	{
		List* base = lists[it];
		if (L.equal(*base)) return base;
	}
	List* lst = xr_new<List>(L);
	lst->dwFlags |= xr_resource_flagged::RF_REGISTERED;
	lists.push_back(lst);
	return lst;
}

//	Matrix and constant lists: a list with no entry is not registered at all.
template <class List>
List* CreateNonEmptyList(xr_vector<List*>& lists, xrCriticalSection& creationGuard, List& L)
{
	BOOL bEmpty = TRUE;
	for (u32 i = 0; i < L.size(); i++)
		if (L[i])
		{
			bEmpty = FALSE;
			break;
		}
	if (bEmpty) return NULL;

	xrCriticalSectionGuard guard(creationGuard);
	return FindOrRegisterList(lists, L);
}

//	Texture lists compare in slot order, so L is sorted first.
template <class TextureList>
TextureList* RegisterTextureList(xr_vector<TextureList*>& lists, xrCriticalSection& creationGuard, TextureList& L)
{
	xrCriticalSectionGuard guard(creationGuard);
	std::sort(L.begin(), L.end(),
		[](const auto& _1, const auto& _2) { return _1.first < _2.first; });
	return FindOrRegisterList(lists, L);
}

template <class Log, class List>
void DeleteList(xr_vector<List*>& lists, xrCriticalSection& creationGuard, const List* L, const char* kind)
{
	if (0 == (L->dwFlags & xr_resource_flagged::RF_REGISTERED)) return;
	xrCriticalSectionGuard guard(creationGuard);
	if (reclaim(lists, L)) return;
	Log::NotFound(kind);
}

//	Registry name of a vertex shader. Each skinning mode has its own vertex layout,
//	SKIN_0 included, so all of them are suffixed; SKIN_NONE (-1) keeps the plain name.
inline xr_string SkinnedShaderName(LPCSTR name, int skinning)
{
	xr_string res_name = name;
	if (skinning >= 0)
		res_name += "_" + xr_string::ToString(skinning);
	return res_name;
}

//	A D3D9-era source names its entry point main_<model> instead of main. target is
//	that model, null for main. Of several names in one source the highest model wins.
struct ShaderEntry
{
	LPCSTR entry;
	LPCSTR target;
};

inline ShaderEntry FindVSEntry(LPCSTR source)
{
	if (strstr(source, "main_vs_2_0")) return {"main_vs_2_0", "vs_2_0"};
	if (strstr(source, "main_vs_1_1")) return {"main_vs_1_1", "vs_1_1"};
	return {"main", nullptr};
}

inline ShaderEntry FindPSEntry(LPCSTR source)
{
	if (strstr(source, "main_ps_2_0")) return {"main_ps_2_0", "ps_2_0"};
	if (strstr(source, "main_ps_1_4")) return {"main_ps_1_4", "ps_1_4"};
	if (strstr(source, "main_ps_1_3")) return {"main_ps_1_3", "ps_1_3"};
	if (strstr(source, "main_ps_1_2")) return {"main_ps_1_2", "ps_1_2"};
	if (strstr(source, "main_ps_1_1")) return {"main_ps_1_1", "ps_1_1"};
	return {"main", nullptr};
}

//	The blend and depth traits of a state that the shader bus object mask reads.
inline void ClassifyBusState(SState& state, const SimulatorStates& code)
{
	const bool blend = code.get_RS(D3DRS_ALPHABLENDENABLE, FALSE) != FALSE;
	const u32 dst = code.get_RS(D3DRS_DESTBLEND, D3DBLEND_ZERO);
	state.bus_additive = blend && dst == D3DBLEND_ONE;
	const u32 src = code.get_RS(D3DRS_SRCBLEND, D3DBLEND_ONE);
	if (state.bus_additive && src == D3DBLEND_ONE)
		state.bus_add_source = SState::bus_add_one;
	else if (state.bus_additive && src == D3DBLEND_SRCALPHA)
		state.bus_add_source = SState::bus_add_alpha;
	state.bus_alpha_blend = blend && dst == D3DBLEND_INVSRCALPHA;
	state.bus_zwrite = code.get_RS(D3DRS_ZENABLE, TRUE) != FALSE
		&& code.get_RS(D3DRS_ZFUNC, D3DCMP_LESSEQUAL) != D3DCMP_ALWAYS
		&& code.get_RS(D3DRS_ZWRITEENABLE, TRUE) != FALSE;
}

#if defined(USE_DX10) || defined(USE_DX11) || defined(USE_VK)
//	Counts the engine bus textures a pass samples, so their targets live while the
//	pass does (ShaderBus::samples_* stay false without it and no target is created).
inline void bus_count_pass_textures(const SPass* P, bool live)
{
	if (!P->constants._get())
		return;
	for (const ref_constant& C : P->constants->table)
		if (C->type == RC_dx10texture && 0 == strncmp(C->name.c_str(), "bus_engine_", 11) && bus_slot_fits(C->samp.index))
			ShaderBus::count_pass_texture(C->name.c_str(), live);
}
#endif
} // namespace resource_factory

#endif
