// vkR_Backend_Runtime.cpp : CBackend's Vulkan versions of the methods shared R_Backend_Runtime.cpp compiles out under
// USE_VK, and the Vulkan half of its Invalidate().

#include "stdafx.h"
#pragma hdrstop

//	_BitScanForward64, for set_Textures' stale-slot walks.
#include <intrin.h>
//	The engine resource-index encoding set_Textures routes storage-image binds by; the VK layer owns it because
//	reflection is what produces those indices.
#include "vkConstantTable.h"

//	The slot-occupancy type is deduced below because CBackend keeps it private.
namespace
{
    //	Records one slot that the incoming texture list names, in any stage window.
    template <class Occupancy>
    ICF void bind_slot(CBackend& be, CTexture*& bound, Occupancy& occupied, Occupancy& stale, u32 slot, u32 load_id,
                       CTexture* load_surf)
    {
        stale.clear(slot);
        if (bound != load_surf)
        {
            bound = load_surf;
            occupied.set(slot, load_surf != nullptr);
#ifdef DEBUG
            be.stat.textures++;
#endif
            if (load_surf)
            {
                PGO(Msg("PGO:%s%d:%s", load_id < CTexture::rstInvalid ? "tex" : "uav", load_id, load_surf->cName.c_str()));
                load_surf->bind(be, load_id);
            }
        }
    }

    //	Empties the slots of one window that the outgoing list held and the incoming one never named, lowest first; the
    //	walk visits exactly those, never the width of the window. Clearing the member is the whole job: descriptors are
    //	pushed from these arrays at draw and dispatch time, so there is no persistent binding to undo.
    template <class Occupancy>
    ICF void drop_stale(CTexture** textures, Occupancy& occupied, const Occupancy& stale)
    {
        for (u32 w = 0; w < Occupancy::words; ++w)
        {
            u64 bits = stale.bits[w];
            while (bits)
            {
                unsigned long slot_in_word;
                _BitScanForward64(&slot_in_word, bits);
                bits &= bits - 1;
                const u32 slot = (w << 6) + u32(slot_in_word);
                textures[slot] = nullptr;
                occupied.clear(slot);
            }
        }
    }
} // namespace

//	No D3DPERF equivalent is wired here.
void CBackend::gpu_mark_begin(LPCWSTR)
{
}
void CBackend::gpu_mark_end()
{
}

void CBackend::OnFrameEnd()
{
    //	No immediate context to clear. Everything D3D11 unbinds here lives in a pipeline or a descriptor push, both of
    //	which are rebuilt from CBackend's own fields on the next draw; dropping those fields is exactly what Invalidate
    //	does.
    if (!g_dedicated_server)
        Invalidate();
}

void CBackend::OnFrameBegin()
{
    if (g_dedicated_server)
        return;
    PGO(Msg("PGO:*****frame[%d]*****", RDEVICE.dwFrame));
    //	Base RT and ZB are bound by the render-target layer when it begins a pass, not here: the swapchain image for this
    //	frame is not known until acquire, which happens after this call.
    Invalidate();
    Memory.mem_fill(&stat, 0, sizeof(stat));
    //	Flush plus the grow check: a mid-frame wrap last frame corrupted that frame's earliest geometry, and this is the
    //	only safe point to swap the backing store (recorded command buffers name the old one).
    Vertex.vk_frame_begin();
    Index.vk_frame_begin();
    set_Stencil(FALSE);
}

//	Nothing to set up: the states D3D keeps on the device are baked into each pipeline or sampler here.
void CBackend::SetupStates()
{
}

void CBackend::vk_invalidate()
{
    //	set_PS and set_VS skip an equal shader and leave the name alone, so it goes with the shader
    ps_name = nullptr;
    vs_name = nullptr;
    ps_compile_failed = false;
    gs = nullptr;
    hs = nullptr;
    ds = nullptr;
    cs = nullptr;
    //	A target change left pending across the invalidate would make the next draw apply a null target set and close the
    //	frame scope.
    m_bChangedRTorZB = false;
    //	A blend factor a mask redraw set must not outlive the state it was set under (vkDraw.h)
    r5_blend_constants_reset(*this);
    colorwrite_override = 0;
    //	Same reset as Invalidate's pRT/pZB: a layered phase that raised this must not leak the raised count into the next
    //	frame's first scope.
    m_rt_layers = 1;
    m_zb_read = false;
    //	A viewport override belongs to the walk that set it; a device reset or level load must not inherit one.
    reset_ViewportRectOverride();

    //	The bus obj_ lanes name constants of the table Invalidate dropped, and the drawn object belongs to a frame that is
    //	over: a particle effect drawn before the next apply() must not read it back through object(). Invalidate has
    //	already unmapped bus_object, so apply(nullptr) only clears the drawn pointer.
    bus_object.apply(nullptr);
    //	Replaces the o_hemi, o_sun and o_hemi_cube that Invalidate zeroed.
    reset_lmaterial();

    //	Every active shadow pointer names a block owned by whatever table was bound when it was set (r_constants.h).
    //	ctable is already dropped; drop these too so a stray RCache.set_c() before the next set_Constants cannot write
    //	through a pointer into a table this frame boundary left.
    for (u32 bt = 0; bt < R_constants::BT_COUNT; ++bt)
        for (u32 i = 0; i < MaxCBuffers; ++i)
            m_aStageConstants[bt][i] = nullptr;

    //	Invalidate clears textures_ps and textures_vs; these are the other windows.
    for (u32 gs_it = 0; gs_it < mtMaxGeometryShaderTextures;)
        textures_gs[gs_it++] = 0;
    for (u32 hs_it = 0; hs_it < mtMaxHullShaderTextures;)
        textures_hs[hs_it++] = 0;
    for (u32 ds_it = 0; ds_it < mtMaxDomainShaderTextures;)
        textures_ds[ds_it++] = 0;
    for (u32 cs_it = 0; cs_it < mtMaxComputeShaderTextures;)
        textures_cs[cs_it++] = 0;
    for (u32 uav_stage = 0; uav_stage < mtMaxUAVStages; ++uav_stage)
    {
        for (u32 uav_slot = 0; uav_slot < mtMaxComputeShaderTextures;)
            textures_uav[uav_stage][uav_slot++] = 0;
        occupied_uav[uav_stage].reset();
    }
    //	The masks and the arrays are one state: a mask that outlived its array would make set_Textures skip a live slot's
    //	clear, or clear a slot it never populated.
    occupied_ps.reset();
    occupied_vs.reset();
    occupied_gs.reset();
    occupied_hs.reset();
    occupied_ds.reset();
    occupied_cs.reset();
}

//	No fixed-function clip planes.
void CBackend::set_ClipPlanes(u32, Fplane*, u32)
{
}
void CBackend::set_ClipPlanes(u32, Fmatrix*, u32)
{
}

//	Occupancy-bitmask stale-slot tracking (SlotOccupancy, R_Backend.h). See the comment there for why VK needs this and
//	the DX version deliberately does not: the draw-time unbound-slot diagnostic depends on a slot's true state, including
//	the holes below the incoming list's highest slot that a high-water mark cannot see.
void CBackend::set_Textures(STextureList* _T)
{
    PROF_EVENT("set_Textures");
    if (T == _T)
        return;
    T = _T;

    //	Every slot the OUTGOING list left occupied. Each arm below clears the bit for a slot this list names, so what
    //	survives is exactly the set of bindings the incoming list does not account for. A draw may only sample what its
    //	own list bound.
    SlotOccupancy stale_ps = occupied_ps;
    SlotOccupancy stale_vs = occupied_vs;
    SlotOccupancy stale_gs = occupied_gs;
    SlotOccupancy stale_hs = occupied_hs;
    SlotOccupancy stale_ds = occupied_ds;
    SlotOccupancy stale_cs = occupied_cs;
    //	One mask per UAV stage window: the sampled arrays need only one each because each is a single window, while
    //	textures_uav is six.
    SlotOccupancy stale_uav[mtMaxUAVStages];
    for (u32 uav_init = 0; uav_init < mtMaxUAVStages; ++uav_init)
        stale_uav[uav_init] = occupied_uav[uav_init];

    STextureList::iterator _it = _T->begin();
    STextureList::iterator _end = _T->end();

    for (; _it != _end; _it++)
    {
        std::pair<u32, ref_texture>& loader = *_it;
        u32 load_id = loader.first;
        CTexture* load_surf = &*loader.second;
        if (load_id < CTexture::rstVertex)
        {
            VERIFY(load_id < mtMaxPixelShaderTextures);
            bind_slot(*this, textures_ps[load_id], occupied_ps, stale_ps, load_id, load_id, load_surf);
        }
        else if (load_id < CTexture::rstGeometry)
        {
            VERIFY(load_id < CTexture::rstVertex + mtMaxVertexShaderTextures);
            const u32 slot = load_id - CTexture::rstVertex;
            bind_slot(*this, textures_vs[slot], occupied_vs, stale_vs, slot, load_id, load_surf);
        }
        else if (load_id < CTexture::rstHull)
        {
            VERIFY(load_id < CTexture::rstGeometry + mtMaxGeometryShaderTextures);
            const u32 slot = load_id - CTexture::rstGeometry;
            bind_slot(*this, textures_gs[slot], occupied_gs, stale_gs, slot, load_id, load_surf);
        }
        else if (load_id < CTexture::rstDomain)
        {
            VERIFY(load_id < CTexture::rstHull + mtMaxHullShaderTextures);
            const u32 slot = load_id - CTexture::rstHull;
            bind_slot(*this, textures_hs[slot], occupied_hs, stale_hs, slot, load_id, load_surf);
        }
        else if (load_id < CTexture::rstCompute)
        {
            VERIFY(load_id < CTexture::rstDomain + mtMaxDomainShaderTextures);
            const u32 slot = load_id - CTexture::rstDomain;
            bind_slot(*this, textures_ds[slot], occupied_ds, stale_ds, slot, load_id, load_surf);
        }
        else if (load_id < CTexture::rstInvalid)
        {
            VERIFY(load_id < CTexture::rstCompute + mtMaxComputeShaderTextures);
            const u32 slot = load_id - CTexture::rstCompute;
            bind_slot(*this, textures_cs[slot], occupied_cs, stale_cs, slot, load_id, load_surf);
        }
        //	Storage-image window. Indices at or above CTexture::rstInvalid name a u# resource: same stage-local slot
        //	numbering as the sampled arms above, but a class of its own, so a u0 recorded here never disturbs the t0 the
        //	arms above recorded.
        else if (load_id < R5_RST_INDEX_LIMIT)
        {
            //	Dropped rather than clamped when it decomposes to no real (stage, slot): a reflected index always does, so
            //	a failure here is a hand-built list, and binding it somewhere else would be worse than not binding it.
            R5_VK_StageOrdinal uav_stage;
            u32 slot;
            if (!r5_vk_resource_index_decompose(load_id, uav_stage, slot))
                continue;
            bind_slot(*this, textures_uav[uav_stage][slot], occupied_uav[uav_stage], stale_uav[uav_stage], slot, load_id,
                      load_surf);
        }
        else
            VERIFY(!"Invalid enum");
    }

    //	Clear the slots this list dropped.
    drop_stale(textures_ps, occupied_ps, stale_ps);
    drop_stale(textures_vs, occupied_vs, stale_vs);
    drop_stale(textures_gs, occupied_gs, stale_gs);
    drop_stale(textures_hs, occupied_hs, stale_hs);
    drop_stale(textures_ds, occupied_ds, stale_ds);
    drop_stale(textures_cs, occupied_cs, stale_cs);
    for (u32 uav_stage = 0; uav_stage < mtMaxUAVStages; ++uav_stage)
        drop_stale(textures_uav[uav_stage], occupied_uav[uav_stage], stale_uav[uav_stage]);
}
