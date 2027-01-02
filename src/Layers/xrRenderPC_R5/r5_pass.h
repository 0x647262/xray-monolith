// r5_pass.h - the device objects of one full-screen pass, and their release.
// Included through r5_rendertarget_internal.h, which follows stdafx.h.

#pragma once

#include <type_traits>

class vkState;

//	Defined in r5_rendertarget.cpp. Destroy-and-null and release-and-null.
void r5_destroy_module(VkShaderModule& m);
void r5_release_state(vkState*& s);

//	`lists` is one STextureList* or an array of them, of any rank.
template <class Lists>
inline void r5_delete_lists(Lists& lists)
{
    if constexpr (std::is_array_v<Lists>)
    {
        for (auto& list : lists)
            r5_delete_lists(list);
    }
    else
        xr_delete(lists);
}

//	The part of R5Pass that does not depend on the shape of its texture lists. Every object links itself into one
//	process-wide list when constructed, so release_all() reaches a pass without any call site naming it. Passes have
//	static storage duration and are never unlinked. The list head is constant-initialised, so it is valid before the
//	first dynamic initialiser of any translation unit runs. There is deliberately no releasing destructor: at process
//	exit the device is gone, and only `table` destroys itself.
struct R5PassBase
{
    VkShaderModule ps = VK_NULL_HANDLE;
    //	Not owned: a handle into a vertex-module pool that is drained as a whole, so it is only ever nulled here.
    SVS* vs = nullptr;
    vkState* state = nullptr;
    R_constant_table table;

    R5PassBase(const R5PassBase&) = delete;
    R5PassBase& operator=(const R5PassBase&) = delete;

    //	Releases everything and keeps the vertex handle, for a pass that rebuilds mid-session and hands the handle
    //	back to r5_corpus_vs to keep its pool slot. Safe on a partially built or already released pass.
    void release_keep_vs()
    {
        r5_destroy_module(ps);
        table.clear();
        release_owned();
        r5_release_state(state);
    }

    //	Releases everything and forgets the vertex handle.
    void release()
    {
        release_keep_vs();
        vs = nullptr;
    }

    static void release_all()
    {
        for (R5PassBase* pass = s_head; pass; pass = pass->m_next)
            pass->release();
    }

protected:
    R5PassBase() : m_next(s_head)
    {
        s_head = this;
    }

    //	The texture lists, and whatever else a derived pass owns.
    virtual void release_owned() = 0;

private:
    R5PassBase* const m_next;
    inline static R5PassBase* s_head = nullptr;
};

//	One full-screen pass. `Lists` is the shape of its texture lists: one STextureList*, or an array of them when the
//	pass is drawn with several sources. An object used only for its lists is a draw that borrows another pass's
//	module, table and state.
template <class Lists = STextureList*>
struct R5Pass : R5PassBase
{
    Lists tex{};

protected:
    void release_owned() override
    {
        r5_delete_lists(tex);
    }
};
