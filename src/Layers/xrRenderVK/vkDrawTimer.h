// vkDrawTimer.h : samples where the CPU time of one draw goes, for the profiler's plots.
//
// Every 17th draw of the static and dynamic scene loops is followed from the first line of the loop body to its
// end. Each mark adds the time since the mark before it to one part, so the parts sum to the whole sample. Once a
// frame the sums become the plots "R5/Draw <kind> <part> (ns)": the mean per draw, less the measured cost of the
// marks. Weight frames by "R5/Draw <kind> Samples".
//
// Off by default, as it slows the loops it measures. With r__vk_draw_timer 1 and a viewer connected it runs in
// blocks of 64 frames ("R5/Draw Timer Mode"): 0 off, 1 plain, 2 off, 3 fenced. A plain clock read does not wait for
// the work before it, so a cache miss can be charged to the next part; a fenced one waits, which makes the total
// larger. An interval under about 100 ns is not resolved, and Const is a sum of such intervals, one per setter call,
// so its size alone proves nothing. Trust a part only if its share is the same in the plain and the fenced blocks.
// The off blocks show what the timer costs.
//
// Shadow casters, particles, grouped draws and the lists drawn after the scene (forward, HUD, LODs) are not
// sampled.
//
// Only the thread that records the frame draws, so nothing here is locked. Without XR_PROFILER_ENABLED every macro
// is empty; while the timer is off or no viewer is connected no sample ever starts and a mark is one test.

#pragma once

#include "../../xrCore/profiler.h"

#if XR_PROFILER_ENABLED
enum class R5DrawKind : u32
{
    Repeat,  // static, same pass as the draw before it
    First,   // static, first draw of a pass: binds the element
    Dynamic, // an object drawn as the scene walk meets it: binds the element every time
    Count,
    None, // not sampled
};

enum class R5DrawPart : u32
{
    Front,    // all other work of the caller: element bind with its R5::SetConstants zone, LOD, vertex streams, bone
              // palettes, the bytes written through access_direct's pointers, the end of the loop body
    Const,    // the constant setters of R_constants: block lookup, transpose, compare, copy
    State,    // rendering scope, pipeline lookup and bind, dynamic state
    Way,      // choice of the cached descriptor list and the check of its entries
    Blocks,   // constant blocks copied to the ring, or the whole list rebuilt
    Push,     // compare with what the command buffer holds, and the bookkeeping; an allocated set is all in here
    PushCall, // vkCmdPushDescriptorSet
    DrawCall, // vertex and index buffer binds, the draw call
    Count,
};

struct R5DrawTimer
{
    static constexpr u32 never = u32(-1);

    bool armed = false;    // a sample is open
    u32 countdown = never; // draws until the next sample

    //	Out of line, so the clock read stays out of the code of every draw that is not sampled.
    ICN void begin(R5DrawKind kind);
    ICN void hit(R5DrawPart part);
    ICN void issued();
    ICN void end();
};
extern R5DrawTimer g_r5_draw_timer; // vkDraw.cpp
//	1 runs the timer while a viewer is connected. Not saved.
extern int r__vk_draw_timer; // vkDraw.cpp

//	Plots the sums of the frame that just ended and sets the timer up for the next one. Call it once a frame.
void r5_draw_timer_frame(bool connected); // vkDraw.cpp

//	One draw of a scene loop. A scope object, so every way out of the loop body closes the sample.
struct R5DrawSample
{
    const bool on;
    ICF explicit R5DrawSample(R5DrawKind kind) : on(R5DrawKind::None != kind && 0 == --g_r5_draw_timer.countdown)
    {
        if (on)
            g_r5_draw_timer.begin(kind);
    }
    ICF ~R5DrawSample()
    {
        if (on)
            g_r5_draw_timer.end();
    }
    R5DrawSample(const R5DrawSample&) = delete;
    R5DrawSample& operator=(const R5DrawSample&) = delete;
};

//	How often a draw missed one of the caches in vkDraw.cpp. Taken and cleared once a frame.
struct R5_DrawCacheDiag
{
    u32 l1_misses = 0;    // pipeline lookups the render thread's own table did not answer
    u32 way_switches = 0; // draws served by a cached descriptor list other than the last one
    u32 way_misses = 0;   // draws no cached list matched
};
R5_DrawCacheDiag r5_vk_take_draw_cache_diag(); // vkDraw.cpp

#define R5_DRAW_SAMPLE(Kind) const R5DrawSample r5_draw_sample(Kind)
//	Ends the current interval and adds it to Part
#define R5_DRAW_MARK(Part)                         \
    do                                             \
    {                                              \
        if (g_r5_draw_timer.armed)                 \
            g_r5_draw_timer.hit(R5DrawPart::Part); \
    } while (0)
//	The same for DrawCall, and counts the draw
#define R5_DRAW_ISSUED()              \
    do                                \
    {                                 \
        if (g_r5_draw_timer.armed)    \
            g_r5_draw_timer.issued(); \
    } while (0)
#else
#define R5_DRAW_SAMPLE(Kind) ((void)0)
#define R5_DRAW_MARK(Part) ((void)0)
#define R5_DRAW_ISSUED() ((void)0)
#endif
