#include "stdafx.h"
#pragma hdrstop

#include "LightTrack.h"
#include "xrRender_console.h"
#include "../../xrEngine/IRenderable.h"

#if defined(USE_VK)
ECORE_API CBackend RCache;
#else
CBackend& GetRCache()
{
    return RImplementation.get_imm_command_list();
}
#endif

void CBackend::apply_lmaterial()
{
#if !defined(USE_VK)
    bus_object.apply_static();
    // Only the material immediately following this object's setup keeps its
    // own hotness on surfaces that do not have a hot texture.
#if RENDER == R_R3 || RENDER == R_R4
    const bool hotness_own = o_hotness_own;
#endif
    o_hotness_own = false;
#if RENDER == R_R1
    return;
#else
    R_constant* C = get_c(c_sbase); // get sampler
    if (!C)
        return;

    VERIFY(RC_dest_sampler == C->destination);
#if RENDER == R_R2
    VERIFY(RC_sampler == C->type);
#elif RENDER == R_R3 || RENDER == R_R4
    VERIFY(RC_dx10texture == C->type);
#endif

    CTexture* T = get_ActiveTexture(u32(C->samp.index));
    VERIFY(T);

    float mtl = T ? T->m_material : 0.f;
#ifdef DEBUG
    if (ps_r2_ls_flags.test(R2FLAG_GLOBALMATERIAL))
        mtl = ps_r2_gmaterial;
#endif

#if RENDER == R_R3 || RENDER == R_R4
    if (!hotness_own && !(T && T->m_is_hot)) //--DSR-- HeatVision
        hemi.set_hotness(0.f, 0.f, 0.f, 0.f);
    if (!(T && T->m_is_glowing)) //--DSR-- SilencerOverheat
        hemi.set_glowing(0.f, 0.f, 0.f, 0.f);
#endif

    hemi.set_material(o_hemi, o_sun, 0, (mtl < 5 ? (mtl + .5f) / 4.f : mtl));
    hemi.set_pos_faces(o_hemi_cube[CROS_impl::CUBE_FACE_POS_X],
                       o_hemi_cube[CROS_impl::CUBE_FACE_POS_Y],
                       o_hemi_cube[CROS_impl::CUBE_FACE_POS_Z]);
    hemi.set_neg_faces(o_hemi_cube[CROS_impl::CUBE_FACE_NEG_X],
                       o_hemi_cube[CROS_impl::CUBE_FACE_NEG_Y],
                       o_hemi_cube[CROS_impl::CUBE_FACE_NEG_Z]);
#endif
#endif
}

#if defined(USE_VK)

//	Written once at device create and never again, so it needs neither the
//	per-frame slicing the dynamic streams use nor a staging copy: a mapped
//	host-visible buffer filled in place is the whole job. Move it to
//	device-local with a transfer if index fetch ever shows up in a profile.
static void r5_fill_quad_ib(u16* Indices, u32 dwTriCount)
{
    int Cnt = 0;
    int ICnt = 0;
    for (u32 i = 0; i < dwTriCount; i++)
    {
        Indices[ICnt++] = u16(Cnt + 0);
        Indices[ICnt++] = u16(Cnt + 1);
        Indices[ICnt++] = u16(Cnt + 2);

        Indices[ICnt++] = u16(Cnt + 3);
        Indices[ICnt++] = u16(Cnt + 2);
        Indices[ICnt++] = u16(Cnt + 1);

        Cnt += 4;
    }
}

void CBackend::RestoreQuadIBData()
{
    //	No device-loss path in Vulkan the way D3D9 had one; the contents are
    //	still there. Refill anyway if the buffer exists, so a caller that
    //	expects this to be authoritative is not surprised.
    if (u16* Indices = (u16*)QuadIBvk.MappedAt(0))
    {
        r5_fill_quad_ib(Indices, 4 * (4096 * 8));
        QuadIBvk.Flush(0, QuadIBvk.SliceSize());
    }
}

void CBackend::CreateQuadIB()
{
    constexpr u32 dwTriCount = 4 * (4096 * 8);
    constexpr u32 dwIdxCount = dwTriCount * 2 * 3;

    //	Fatal, as the R_CHK on the D3D creation: every quad draw indexes through this buffer.
    const BOOL created = QuadIBvk.Create(dwIdxCount * 2, TRUE, "QuadIB", 1);
    R_ASSERT2(created, "VK: quad index buffer creation failed");
    QuadIB = QuadIBvk.Buffer();

    u16* Indices = (u16*)QuadIBvk.MappedAt(0);
    R_ASSERT(Indices);
    r5_fill_quad_ib(Indices, dwTriCount);
    //	Written straight into the mapping: on a heap that is not host-coherent the
    //	GPU only sees these indices after an explicit flush.
    QuadIBvk.Flush(0, QuadIBvk.SliceSize());
}

#endif //	USE_VK

// Device dependance
void CBackend::OnDeviceCreate()
{
#if defined(USE_DX10) || defined(USE_DX11)
    const u32 current_context_id = context_id;
#endif

#if defined(USE_VK)
    CreateQuadIB();

    // streams
    Vertex.Create();
    Index.Create();
#endif

#ifdef USE_DX11
    _RELEASE(pAnnotation);
    ID3DDeviceContext* context = HW.get_context(context_id);
    if (context)
        context->QueryInterface(__uuidof(ID3DUserDefinedAnnotation), reinterpret_cast<void**>(&pAnnotation));
#endif

    InitDebugDraw();

    // invalidate caching
    Invalidate();

#if defined(USE_DX10) || defined(USE_DX11)
    context_id = current_context_id;
#endif
}

void CBackend::OnDeviceDestroy()
{
#if defined(USE_VK)
    //	ctable and every active m_aStageConstants pointer name objects the
    //	teardown below is about to invalidate (constant tables and textures
    //	die with the device). Drop them here rather than leaving CBackend
    //	holding addresses into torn-down objects until whatever runs next
    //	happens to call set_Constants/set_Textures first.
    Invalidate();

    // streams
    Index.Destroy();
    Vertex.Destroy();
#endif

    DestroyDebugDraw();

#if defined(USE_VK)
    // Quad
    QuadIBvk.Destroy();
    QuadIB = NULL;
#endif

#if defined(USE_DX10) || defined(USE_DX11)
    // Destroy per-backend state managers. Device-wide immutable state caches
    // are owned by CHW and cleared with the D3D device.
    StateManager.Reset();
#endif

#ifdef USE_DX11
    _RELEASE(pAnnotation);
#endif
}

void R_bus_object::map(R_constant* C, ShaderBus::lane* l)
{
    cmd_list.set_c(C, l->bound.x, l->bound.y, l->bound.z, l->bound.w);
    if (count < ShaderBus::max_object_lanes)
    {
        c[count] = C;
        lanes[count++] = l;
    }
}

void R_bus_object::write_object(IRenderable* O)
{
    const ShaderBus::object_values* block = O ? O->renderable.bus_values : nullptr;
    for (u32 i = 0; i < count; ++i)
    {
        const Fvector4& v = ShaderBus::object_bound(lanes[i], block);
        cmd_list.set_c(c[i], v.x, v.y, v.z, v.w);
    }
    object_applied = true;
}

void R_bus_object::write_defaults()
{
    // the material step right after an object draw keeps that object's values
    if (object_applied)
    {
        object_applied = false;
        return;
    }

    for (u32 i = 0; i < count; ++i)
        cmd_list.set_c(c[i], lanes[i]->bound.x, lanes[i]->bound.y, lanes[i]->bound.z, lanes[i]->bound.w);
}
