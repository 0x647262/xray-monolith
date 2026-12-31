// DetailManager.h: interface for the CDetailManager class.
//
//////////////////////////////////////////////////////////////////////
#pragma once

#include "../../xrCore/xrpool.h"
#include "detailformat.h"
#include "detailmodel.h"
#if defined(USE_VK)
//	`light` is only ever passed through here (hw_Render takes one so the shadow
//	pass can reject by range) and never dereferenced. Including light.h would
//	drag in the dsgraph manager and the light package, neither of which R5
//	builds, so the declaration is all that is wanted.
class light;

#else
#include "light.h"
#endif

class CDSGraphManager;
class CBackend;

#ifdef _EDITOR
//.	#include	"ESceneClassList.h"
const int dm_max_decompress = 14;
class CCustomObject;
typedef u32 ObjClassID;

typedef xr_list<CCustomObject*> ObjectList;
typedef ObjectList::iterator ObjectIt;
typedef xr_map<ObjClassID, ObjectList> ObjectMap;
typedef ObjectMap::iterator ObjectPairIt;

#else
const int dm_max_decompress = 7;
#endif
//const int		dm_size				= 24;								//!
const int dm_cache1_count = 4; //
//const int 		dm_cache1_line		= dm_size*2/dm_cache1_count;		//! dm_size*2 must be div dm_cache1_count
const int dm_max_objects = 16383; // v4 14-bit id range (0x3FFF reserved for empty)
const int dm_obj_in_slot = 4;
//const int		dm_cache_line		= dm_size+1+dm_size;
//const int		dm_cache_size		= dm_cache_line*dm_cache_line;
//const float		dm_fade				= float(2*dm_size)-.5f;
const float dm_slot_size = DETAIL_SLOT_SIZE;

//AVO: detail radius
#include "../../build_config_defines.h"
#ifdef DETAIL_RADIUS
const u32 dm_max_cache_size = 62001 * 2; // assuming max dm_size = 124
extern u32 dm_size;
extern u32 dm_cache1_line;
extern u32 dm_cache_line;
extern u32 dm_cache_size;
extern float dm_fade;
extern u32 dm_current_size; //				= iFloor((float)ps_r__detail_radius/4)*2;				//!
extern u32 dm_current_cache1_line;
//		= dm_current_size*2/dm_cache1_count;		//! dm_current_size*2 must be div dm_cache1_count
extern u32 dm_current_cache_line; //		= dm_current_size+1+dm_current_size;
extern u32 dm_current_cache_size; //		= dm_current_cache_line*dm_current_cache_line;
extern float dm_current_fade;     //				= float(2*dm_current_size)-.5f;
extern float ps_current_detail_density;
extern float ps_current_detail_height;
#else
const int dm_size = 24;                                   //!
const int dm_cache1_line = dm_size * 2 / dm_cache1_count; //! dm_size*2 must be div dm_cache1_count
const int dm_cache_line = dm_size + 1 + dm_size;
const int dm_cache_size = dm_cache_line * dm_cache_line;
const float dm_fade = float(2 * dm_size) - .5f;
#endif

class ECORE_API CDetailManager
{
public:
#ifndef USE_DX11
    float fade_distance = 99999;
    Fvector light_position;
#if defined(USE_VK)
    //	Range of the casting light. R5 has no light object to dereference, so
    //	the shadow pass caller sets this next to light_position and the draw
    //	rejects instances outside it.
    float light_range = 99999;
    //	Whether the casting light's own sector traversal reached pOutdoorSector.
    //	Set by the shadow pass caller; true for every pass that does not set it.
    bool light_sector_visible = true;
#endif

    void details_clear();
#endif

    struct SlotItem
    {
        // один кустик
        Fvector hpb;
        Fvector pos;
        Fvector normal;
        float c_hemi;
#ifndef USE_DX11
        float scale_calculated;
        float c_sun;
        float distance;
        Fvector position;
        float alpha;
        float alpha_target;
#endif
#if RENDER == R_R1
        Fvector c_rgb;
#endif

        float scale;
        u8 vis_ID; // индекс в visibility списке он же тип [не качается, качается1, качается2]
#if defined(USE_VK)
        //	Set when this object is the base of a SlotItemTrig. Lives in the padding after vis_ID, so it costs no bytes.
        u8 has_hpb_trig;
#endif
    };

#if defined(USE_VK)
    //	A SlotItem that also carries the six sines and cosines Fmatrix::setHPB(hpb) starts from, in its order: sin h,
    //	cos h, sin p, cos p, sin b, cos b. Written once at decompression; hpb never changes afterwards, so the four-row
    //	`array` fill rebuilds the rotation from these with setHPB's own products instead of calling sinf/cosf for every
    //	blade of every pass. Only manufactured when the four-row layout is in use (hw_array_rows), because nothing else
    //	reads them; every other item is a plain SlotItem.
    struct SlotItemTrig : SlotItem
    {
        float hpb_trig[6];
    };
    static_assert(sizeof(SlotItem) == 80, "the trig cache must not widen the base item");
    static_assert(sizeof(SlotItemTrig) == sizeof(SlotItem) + sizeof(float[6]), "SlotItemTrig adds only the six floats");
#endif

    DEFINE_VECTOR(SlotItem*, SlotItemVec, SlotItemVecIt);

#ifdef USE_DX11
    struct InstanceData
    {
        Fvector hpb;
        float scale;
        Fvector pos;
        float hemi;
        Fvector4 exdata;
    };
    static_assert(sizeof(InstanceData) == 48, "DX11 detail instances must match the shader structured-buffer stride");

    using RenderItems = xr_vector<InstanceData>;
    struct VisibleSlot
    {
        const InstanceData* data;
        u32 count;
        float distance;
    };
#else
    using RenderItems = SlotItemVec;
    using VisibleSlot = const SlotItemVec*;
#endif

    class VisibleSlotList
    {
        xr_vector<VisibleSlot> m_slots;
        u32 m_total_items = 0;

#if defined(USE_VK)
    public:
        //	What the Vulkan dump needs to order and cut a list without reading the listed vectors, which are scattered in
        //	memory.
        struct Listed
        {
            float dist_sq; // squared eye distance of the slot when listed; SlotItem::distance dates from its last refresh
            u32 item_count;
        };

    private:
        xr_vector<Listed> m_listed; // m_listed[i] describes m_slots[i]
#endif

    public:
        // Slot lists must be finalized before insertion and remain unchanged until clear.
        void add(const RenderItems& items, float distance)
        {
            if (items.empty())
                return;
#ifdef USE_DX11
            m_slots.push_back({items.data(), u32(items.size()), distance});
#else
            m_slots.push_back(&items);
#endif
            m_total_items += items.size();
#if defined(USE_VK)
            m_listed.push_back({distance, u32(items.size())});
#endif
        }

        void clear_not_free()
        {
            m_slots.clear_not_free();
            m_total_items = 0;
#if defined(USE_VK)
            m_listed.clear_not_free();
#endif
        }

#if defined(USE_VK)
        const xr_vector<Listed>& listed() const
        {
            return m_listed;
        }
#endif

        bool empty() const
        {
            return m_slots.empty();
        }
        u32 total_items() const
        {
            return m_total_items;
        }
        auto begin() const
        {
            return m_slots.begin();
        }
        auto end() const
        {
            return m_slots.end();
        }
    };

    struct SlotPart
    {
        //
        u32 id;                 // ID модельки
        SlotItemVec items;      // список кустиков
        RenderItems r_items[3]; // список кустиков for render
    };

    enum SlotType
    {
        stReady = 0,
        // Ready to use
        stPending,
        // Pending for decompression

        stFORCEDWORD = 0xffffffff
    };

    struct Slot
    {
        // распакованый слот размером DETAIL_SLOT_SIZE
        struct
        {
            u32 empty : 1;
            u32 type : 1;
            u32 frame : 30;
        };

        int sx, sz;                 // координаты слота X x Y
        vis_data vis;               //
        SlotPart G[dm_obj_in_slot]; //
        float distance = 0.f;       // Squared distance at the last visibility classification.
#ifndef USE_DX11
        bool hidden = false;
#endif

        Slot()
        {
            frame = 0;
            empty = 1;
            type = stReady;
            sx = sz = 0;
            vis.clear();
        }
    };

    // Only ready, populated slots contribute to the group bounds.
    struct CacheSlot1
    {
        Fbox box;
        Fsphere sphere;
        u32 count = 0;
        u32 next_hom_test = 0;
        u32 last_cached_frame = 0;
        Slot* slots[dm_cache1_count * dm_cache1_count];
    };

    typedef xr_vector<VisibleSlotList> vis_list;
    typedef xr_vector<CDetail*> DetailVec; // dynamic; 14-bit id range enforced at Load()
    typedef DetailVec::iterator DetailIt;
    typedef poolSS<SlotItem, 4096> PSS;
#if defined(USE_VK)
    typedef poolSS<SlotItemTrig, 4096> PSST;
#endif
public:
    int dither[16][16];

public:
    // swing values
    struct SSwingValue
    {
        float rot1;
        float rot2;
        float amp1;
        float amp2;
        float speed;
        void lerp(const SSwingValue& v1, const SSwingValue& v2, float factor);
    };

    SSwingValue swing_desc[2];
    SSwingValue swing_current;
    float m_time_rot_1;
    float m_time_rot_2;
    float m_time_pos;
    float m_global_time_old;
    Fvector m_detail_camera_position;
    Fmatrix m_detail_full_transform;
    float m_detail_wind_strength;
    u32 m_detail_animation_frame;
    float m_detail_prev_time;
    Fvector4 m_detail_prev_dir1;
    Fvector4 m_detail_prev_dir2;
#if !defined(USE_DX11) && !defined(USE_VK)
    int m_detail_benders_count;
    Fvector4 m_detail_grass_pos[16];
    Fvector4 m_detail_grass_dir[16];
    Fvector4 m_detail_grass_prev_pos[16];
    Fvector4 m_detail_grass_prev_dir[16];
#endif
public:
    IReader* dtFS;
    DetailHeader dtH;
    DetailSlot* dtSlots; // note: pointer into VFS
    DetailSlot DS_empty;

public:
    DetailVec objects;
    vis_list m_visibles[3]; // 0=still, 1=Wave1, 2=Wave2

#ifndef _EDITOR
    xrXRC xrc;

    struct GroundTri
    {
        Fvector v[3];
    };
    xr_vector<GroundTri> m_ground_tris; // scratch of cache_Decompress, kept to reuse its memory
#endif
    //AVO: detail draw raius
    //CacheSlot1 					cache_level1[dm_cache1_line][dm_cache1_line];
    //Slot*							cache		[dm_cache_line][dm_cache_line];	// grid-cache itself
    //svector<Slot*,dm_cache_size>	cache_task;									// non-unpacked slots
    //Slot							cache_pool	[dm_cache_size];				// just memory for slots

#ifdef DETAIL_RADIUS
    CacheSlot1** cache_level1;
    Slot*** cache;                                // grid-cache itself
    svector<Slot*, dm_max_cache_size> cache_task; // non-unpacked slots
    Slot* cache_pool;                             // just memory for slots
#else
    CacheSlot1 cache_level1[dm_cache1_line][dm_cache1_line];
    Slot* cache[dm_cache_line][dm_cache_line]; // grid-cache itself
    svector<Slot*, dm_cache_size> cache_task;  // non-unpacked slots
    Slot cache_pool[dm_cache_size];            // just memory for slots*/
#endif

    int cache_cx;
    int cache_cz;

    PSS poolSI; // pool из которого выделяются SlotItem
#if defined(USE_VK)
    //	Items are SlotItemTrig from poolSIT when hw_array_rows is 4, SlotItem from poolSI otherwise. The layout is fixed by
    //	hw_Load_Shaders, which Load runs after cache_Initialize has emptied every slot and before any slot is decompressed,
    //	so no item outlives a layout change; has_hpb_trig routes the release to the pool that made the item regardless.
    PSST poolSIT;

    SlotItem* slot_item_create()
    {
        if (hw_array_rows != 4)
            return poolSI.create();
        SlotItemTrig* P = poolSIT.create();
        P->has_hpb_trig = 1;
        return P;
    }

    void slot_item_destroy(SlotItem*& P)
    {
        if (P->has_hpb_trig)
        {
            SlotItemTrig* T = static_cast<SlotItemTrig*>(P);
            poolSIT.destroy(T);
            P = nullptr;
        }
        else
            poolSI.destroy(P);
    }
#endif

    void PrepareVisibility(bool early = false);
    void UpdateVisibleM();
    void FinalizeVisibleDetails();
    void UpdateVisibleS();

public:
#ifdef _EDITOR
    virtual ObjectList* GetSnapList() = 0;
#endif

    // Hardware processor
    u32 hw_BatchSize;
#if defined(USE_VK)
    //	A detail shader takes its blades one of two ways. Under USE_DX11 the r3 shaders read a `detail_buffer` structured
    //	buffer by instance and draw CDetail's own mesh. Otherwise they read 61 blades from an `array` constant, indexed by a
    //	value baked into the batched vertex buffer below. Installed game data and mods can carry either kind.
    static constexpr u32 hw_array_blades = 61;
    //	float4 rows one blade takes in `array`, read from its declared size. Shaders from before upstream's grass rewrite
    //	declare `float4 array[61 * 4]`: three matrix rows and a colour. Later ones declare `float2x4 array[61]`:
    //	{hpb, scale} and {pos, hemi}.
    static u32 hw_array_rows_of(const R_constant& array)
    {
        return array.vs.size >= hw_array_blades * 4 * sizeof(Fvector4) ? 4u : 2u;
    }
    //	Whether any detail object's shader reads `array`, and the layout the batched buffer's blade index is built for.
    //	Set by hw_Load_Shaders; the batched buffer exists only when hw_batched.
    bool hw_batched = false;
    u32 hw_array_rows = 2;
#endif
#if !defined(USE_DX11)
    ref_geom hw_Geom;
    ID3DVertexBuffer* hw_VB;
    ID3DIndexBuffer* hw_IB;
#endif
    ref_constant hwc_consts;
    ref_constant hwc_wave;
    ref_constant hwc_wind;
    ref_constant hwc_array;
    ref_constant hwc_s_consts;
    ref_constant hwc_s_xform;
    ref_constant hwc_s_array;
    void hw_Load();
    void hw_Load_Geom();
    void hw_Load_Shaders();
    void hw_Unload();
#if defined(USE_DX10) || defined(USE_DX11)
    void UpdateWind();
#endif
#ifdef USE_DX11
    void PrepareEarlyVisibility()
    {
        PrepareVisibility(true);
    }
    void InvalidateVisibility();
    bool BeginFrame();
    bool CanRecordAsync() const;
    bool CanBindTexturesAsync() const;
    bool PrepareFrame();
    struct LocalGrass;
    const LocalGrass* PrepareLocalGrass(const light& source, bool retain);
    u32 Render(CBackend& cmd_list, u32 phase, float fade_distance = 99999.f,
               const LocalGrass* local = nullptr) const;

private:
    struct ModelRange
    {
        u32 model, first, count, slots;
    };

    // MT_CALC packs the visible instances. The main pass completes the snapshot
    // before scene end publishes it to the sun workers.
    struct DetailFrame
    {
        xr_vector<InstanceData> instances;
        xr_vector<float> distances; // Sun shadow fade only, outside the GPU payload.
        xr_vector<ModelRange> models[3];
        Fvector4 blender_mode, wave_consts;
        Fvector4 wave[2], prev_wave[2], wind[2];
        Fvector4 wind_anim, wind_anim_prev, wind_setup, wind_params;
        int grass_align;
        bool outdoor_visible = false;
    } m_detail_frame;

public:
    struct LocalGrass
    {
        Fvector position;
        float range_sqr;
        RenderItems instances;
        xr_vector<ModelRange> models[3];
    };

private:
    // The render thread appends while workers read previously published entries.
    // Deque growth keeps references stable until the next view starts.
    struct LocalGrassCache
    {
        xr_deque<LocalGrass> entries;
        u32 used = 0;
        const LocalGrass& get(const DetailFrame& frame, const light& source, bool retain);
    } m_local_grass;

    struct DetailPass
    {
        bool shadow;
        float fade_distance;
        const LocalGrass* local;
    };

    u32 render_pass(CBackend& cmd_list, const DetailPass& pass) const;
    u32 hw_Render_dump(CBackend& cmd_list, const Fvector4& consts, const Fvector4& wave, const Fvector4& wind,
                       const Fvector4& prev_wave, const Fvector4& prev_wind, u32 var_id, u32 lod_id, const DetailPass& pass) const;
    xr_map<u32, ID3D11ShaderResourceView*> detailSRV_map[RenderContext::ContextCount];
    xr_map<u32, ID3D11Buffer*> detailBuffer_map[RenderContext::ContextCount];
#elif defined(USE_VK)
    void Render();
    void hw_Render(light* L = nullptr);
    void hw_Render_dump(const Fvector4& consts, const Fvector4& wave, const Fvector4& wind,
                        const Fvector4& prev_wave, const Fvector4& prev_wind, u32 var_id, u32 lod_id, light* L = nullptr);
#else
    void hw_Render(CBackend& cmd_list, u32 phase, light* L = nullptr, CDSGraphManager* shadow_graph = nullptr);
#ifdef USE_DX10
    void hw_Render_dump(CBackend& cmd_list, const Fvector4& consts, const Fvector4& wave, const Fvector4& wind, const Fvector4& prev_wave, const Fvector4& prev_wind, u32 var_id, u32 lod_id, u32 phase, light* L = nullptr, CDSGraphManager* shadow_graph = nullptr);
#else  //	USE_DX10
    void hw_Render_dump(CBackend& cmd_list, ref_constant array, u32 var_id, u32 lod_id, u32 c_base, u32 phase, light* L = nullptr, CDSGraphManager* shadow_graph = nullptr);
#endif //	USE_DX10

#endif

public:
    // get unpacked slot
    DetailSlot& QueryDB(int sx, int sz);

    void cache_Initialize();
    void cache_RebuildGroup(u32 mx, u32 mz);
    void cache_Update(int sx, int sz, const Fvector& view);
#ifndef USE_DX11
    void cache_UpdateAt(Fvector view);
#endif
    void cache_DecompressNearest(const Fvector& view, bool rebuild_all);
    void cache_Task(int gx, int gz, Slot* D);
    Slot* cache_Query(int sx, int sz);
    void cache_Decompress(Slot* D);
    BOOL cache_Validate();
    // cache grid to world
    int cg2w_X(int x)
    {
        return cache_cx - dm_size + x;
    }
    int cg2w_Z(int z)
    {
        return cache_cz - dm_size + (dm_cache_line - 1 - z);
    }
    // world to cache grid
    int w2cg_X(int x)
    {
        return x - cache_cx + dm_size;
    }
    int w2cg_Z(int z)
    {
        return cache_cz - dm_size + (dm_cache_line - 1 - z);
    }

    void Load();
    void Unload();
#if !defined(USE_DX11) && !defined(USE_VK)
    void Render(CBackend& cmd_list, u32 phase, float pass_fade_distance = 99999.f,
                light* L = nullptr, CDSGraphManager* shadow_graph = nullptr);
#endif

    /// MT stuff
    u32 m_frame_calc;
    xr_atomic_u32 m_frame_rendered;
#ifndef USE_DX11
    u32 m_frame_unpacked; // last frame the slots were unpacked for, under m_mt_calc_guard
#endif
    xrCriticalSection m_mt_calc_guard;
#ifndef USE_DX11
    xrCriticalSection m_render_guard;
    xr_task_group m_unpack_task; // own group: a task of the device's group can reach Unload and would wait for itself
    void StartUnpack();
#endif
    void __stdcall MT_CALC();

    CDetailManager();
    virtual ~CDetailManager();
};

extern bool details_reload_pending;
void details_reload(CDetailManager*& D);

#if defined(USE_DX10) || defined(USE_DX11)
void upload_benders(CBackend& cmd_list, shared_str& name, int count,
                    const Fvector4* positions, const Fvector4* directions);
#elif defined(USE_VK)
// Uploads the grass benders, positions from row 0 and directions from row 16
void set_benders(CBackend& cmd_list, shared_str& pos, shared_str& prev_pos);
// Zeroes the grass bender slots past the current count, which shaders compiled at a higher count still read
void clear_unused_benders(CBackend& cmd_list, shared_str& array);
#endif
