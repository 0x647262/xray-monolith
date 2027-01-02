// r5_screenshot.cpp - screenshots: the pre-grade frame mirror, the async latch,
// the queued requests and the JPEG/PNG/DDS/TGA writers behind CRender::Screenshot
// and TakeScreenshot. The mirror lifecycle entry points End()/reset/teardown
// call are declared in r5_engine_interface_internal.h.

#include "stdafx.h"
#include "r5_engine_interface.h"
#include "r5_engine_interface_internal.h"
#include "../xrRenderVK/vkImageTransfer.h"
#include "../xrRenderVK/vkReadback.h"
#include "../xrRenderVK/vkFrameLoop.h"
#include "../xrRenderVK/vkEngineThread.h" // vk_on_engine_thread
#include "../../xrEngine/CameraManager.h"
#include "../../xrEngine/FDemoRecord.h"
#include "r5_hdr10_screenshot.h" // r5_hdr10_encode_png16 / r5_png_encode_bgra8 / r5_hdr10_to_sdr_bgra - PNG writer and HDR10 helpers
#include "../xrRenderVK/vkLog.h"
#include "../xrRender/dxRenderDeviceRender.h"
#include "../xrRender/xrRender_console.h"

//////////////////////////////////////////////////////////////////////////
//	Screenshots.
//
//	R4 takes ONE surface, HW.pBaseRT's resource (the swapchain's buffer 0), synchronously at whatever
//	moment the main thread invokes Screenshot(): input dispatch (F12), CMainMenu::OnFrame (gamesave
//	thumbnail) or a console command. A Vulkan swapchain image can only be transferred from inside a
//	command buffer, and none of those call sites is inside one.
//
//	R5 keeps a device-local mirror of the latest submitted pre-grade frame (s_mirror_pregrade), refreshed
//	by r5_screenshot_mirror_update_pregrade() in CRenderDeviceRenderR5::End() only on frames something
//	wants it (r5_screenshot_mirror_wanted(): an armed async latch, a queued screenshot, a save-game
//	thumbnail the main menu is about to take, or a running demo_record), so steady-state gameplay
//	records no copy. ScreenshotImpl and TakeScreenshotImpl (main thread) and ScreenshotAsyncEnd (its
//	caller's thread) read the mirror synchronously, at call time, through a standalone one-shot command buffer
//	(HWVK.upload_pool + the upload timeline semaphore, the API the load-time uploads use): no parking, no
//	frame-count bookkeeping, independent of where in the frame the caller runs. While the mirror is wanted
//	the GPU cost is one device-local vkCmdCopyImage per frame; host-visible staging is allocated only per
//	request.
//
//	The mirror holds the LAST PRESENTED frame, the one on screen the instant Screenshot() runs. A capture
//	parked to the current frame's End() would be wrong for a gamesave thumbnail taken from the menu:
//	CMainMenu::Screenshot() re-adds g_pGameLevel to seqRender for a settle frame, and CMainMenu::OnFrame
//	later calls Screenshot() AND removes the level again, all before that frame renders, so a parked
//	capture would catch the level-less menu.
//
//	Screenshot() called while the mirror is NOT current (nothing could know a frame ahead, as with F12)
//	queues the request: the next End() records the copy, and once that frame is submitted the request
//	runs against it (r5_screenshot_service_pending). The captured frame is the one being presented when
//	the key was handled or the next one, never an older one. Screenshot() called off the main thread and
//	every TakeScreenshot() queue as well: scripts also run on the game task beside End(), where only the
//	locked queue may be touched. A save-game thumbnail runs at the call, with the menu open or closed:
//	the renderer sees the main menu's pending flag and mirrors the frames in between, so the mirror is
//	current when CMainMenu::OnFrame calls Screenshot(). That matters because the same OnFrame removes the
//	level or shows the console again, and a later frame would hold that. Only when no frame was presented
//	in between (minimized window) does it queue. demo_record does not queue either, see
//	r5_demo_record_active().
//
//	WRITERS. D3DX11SaveTextureToMemory has no Vulkan counterpart and the engine has no
//	renderer-independent image writer. JPEG goes through CxImage (xrEngine already links it for xrGame's
//	MP screenshots). CxImage is built with PNG disabled (CXIMAGE_SUPPORT_PNG 0 in ximacfg.h) and no
//	libpng/zlib is vendored, so r5_write_png hands the pixels to r5_png_encode_bgra8
//	(r5_hdr10_screenshot.cpp), the one dependency-free PNG encoder both the SDR and HDR10 screenshots
//	use: 8- or 16-bit RGB in DEFLATE "stored" (uncompressed) blocks (RFC 1951) inside a minimal zlib
//	stream (RFC 1950), framed as PNG chunks (RFC 2083). Any PNG decoder opens it; it is larger than a
//	real DEFLATE encoder's output, an accepted cost on a rare, latency-insensitive path. TGA (xrRender's
//	TGAdesc) is the fallback for the non-jpg/non-png token value.
//////////////////////////////////////////////////////////////////////////

#include "../xrRender/tga.h"
#include "../../xrEngine/xrImage_Resampler.h"
#include "ximage.h"
//	ximadef.h defines min/max as macros, which then swallow every std::min and
//	std::max in the rest of this translation unit. The header is only needed for
//	the encoder call below, so retract them immediately.
#undef min
#undef max

extern u32 ps_r_screenshot_token;

//	R4's GAMESAVE_SIZE (r__screenshot.cpp); the load list scales it itself.
static constexpr u32 R5_GAMESAVE_SIZE = 128;
//	R4's SM_FOR_SEND_WIDTH/HEIGHT (r__screenshot.cpp): the MP screenshot manager's RESULT_WIDTH
//	expectation.
static constexpr u32 R5_MPSEND_WIDTH = 640;
static constexpr u32 R5_MPSEND_HEIGHT = 480;

namespace
{
    //	The latest successfully submitted pre-grade frame (see the header comment above).
    //	s_mirror_pregrade is refreshed by r5_screenshot_mirror_update_pregrade(), which runs before
    //	r5_output_grade_apply() in the same End(), so every reader gets content captured ahead of the grade
    //	pass; nothing captures the swapchain after the grade. The readers of r5_screenshot_read_mirror take
    //	s_mirror_pregrade or the async latch frozen out of it.
    struct R5_ScreenshotMirror : VK_MirrorImage
    {
        bool valid = false; // false until a mirror-writing submit succeeds
        u64 sync_value = 0; // FrameLoopVK.timeline value the mirror-writing submit signals
        u64 sync_epoch = 0;
        // Committed engine frame id, published only after successful submission.
        // The statistics collector's frame ordinal is a separate counter.
        u32 source_frame = 0;
        bool copy_recorded = false;
        //	Only commit promotes this frame number into the public mirror state.
        u32 pending_source_frame = 0;
    };
    R5_ScreenshotMirror s_mirror_pregrade; // pre-grade: the instance every screenshot reader below takes
    //	Async latch, matching R4's t_ss_async: DoAsyncScreenshot() copies pBaseRT into a dedicated
    //	texture on the VERY NEXT frame after ScreenshotAsyncBegin(), frozen there however many frames later
    //	ScreenshotAsyncEnd() reads it back. Reading s_mirror_pregrade at End()-call time would let the
    //	content drift from Begin() whenever the MP caller does not call End() promptly.
    //	r5_screenshot_mirror_latch_async() (called from End() right after the pre-grade update) freezes
    //	this on the first eligible frame.
    R5_ScreenshotMirror s_mirror_async_latch;

    //	Set/cleared only for the VERIFY re-entrancy contract of R4's ScreenshotAsyncBegin/End pair;
    //	ScreenshotAsyncEnd always reads s_mirror_async_latch, not a resource this flag gates.
    bool s_async_pending = false;
    //	Armed by ScreenshotAsyncBegin(), consumed by the first r5_screenshot_mirror_latch_async() that
    //	runs afterward (End(), every frame).
    bool s_async_latch_pending = false;

    //	TRUE when s_mirror_pregrade holds the most recently SUBMITTED frame: set
    //	by r5_screenshot_mirror_commit() when that frame's End() recorded the
    //	pre-grade copy, cleared when a frame was submitted without one. A frame
    //	that never reached the GPU (minimized) leaves it untouched, because the
    //	last presented frame is still the one on screen.
    bool s_mirror_current = false;

    //	A screenshot request that could not run at the call: the mirror was not
    //	current, the caller was off the main thread, or it is a TakeScreenshot.
    //	Replayed by r5_screenshot_service_pending() once an End() has submitted a
    //	frame carrying the copy. Strings are copied: the caller's buffers are gone
    //	by then.
    struct R5_PendingShot
    {
        bool take = false; // TakeScreenshot(path, dimensions, encoding) rather than Screenshot(mode, name)
        bool has_name = false;
        IRender_interface::ScreenshotMode mode = IRender_interface::SM_NORMAL;
        string_path name{};
        Fvector2 dimensions{};
        IRender_interface::DxEncoding encoding = IRender_interface::eDXE_A8R8G8B8;
        u32 frames_waited = 0;
    };
    xr_vector<R5_PendingShot> s_pending_shots;
    //	Guards s_pending_shots: scripts add requests on the game task beside End(), which serves them.
    //	Never held across a readback, a file write or a call to Screenshot().
    xrCriticalSection s_pending_lock;

    void r5_screenshot_queue(const R5_PendingShot& shot)
    {
        xrCriticalSectionGuard guard(s_pending_lock);
        s_pending_shots.push_back(shot);
    }

    bool r5_screenshot_queued()
    {
        xrCriticalSectionGuard guard(s_pending_lock);
        return !s_pending_shots.empty();
    }

#pragma pack(push, 1)
    //	Only the fields a writer sets; the loader's copy of this lives in
    //	vkTextureDDS.cpp and is file-local there.
    struct R5_DDS_Header
    {
        u32 magic, size, flags, height, width, pitch, depth, mips;
        u32 reserved1[11];
        u32 pf_size, pf_flags, pf_fourCC, pf_bits, pf_r, pf_g, pf_b, pf_a;
        u32 caps, caps2, caps3, caps4, reserved2;
    };
#pragma pack(pop)

    //	Shared by the gamesave thumbnail, the MP DDS and TakeScreenshot: an uncompressed 32-bit
    //	A8R8G8B8 DDS header (R4's GAMESAVE_SIZE layout at an arbitrary width/height) for `mips` levels
    //	stored largest first.
    void r5_dds_header_a8r8g8b8(R5_DDS_Header& hdr, u32 w, u32 h, u32 mips = 1)
    {
        hdr = {};
        hdr.magic = 0x20534444; // 'DDS '
        hdr.size = 124;
        hdr.flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000; // CAPS|HEIGHT|WIDTH|PITCH|PIXELFORMAT
        hdr.height = h;
        hdr.width = w;
        hdr.pitch = w * 4;
        hdr.pf_size = 32;
        hdr.pf_flags = 0x40 | 0x1; // DDPF_RGB | DDPF_ALPHAPIXELS
        hdr.pf_bits = 32;
        hdr.pf_r = 0x00FF0000; // A8R8G8B8: BGRA in memory
        hdr.pf_g = 0x0000FF00;
        hdr.pf_b = 0x000000FF;
        hdr.pf_a = 0xFF000000;
        hdr.caps = 0x1000; // DDSCAPS_TEXTURE
        if (mips > 1)
        {
            hdr.flags |= 0x20000; // DDSD_MIPMAPCOUNT
            hdr.mips = mips;
            hdr.caps |= 0x8 | 0x400000; // DDSCAPS_COMPLEX|MIPMAP
        }
    }

    //	Box-filters a BGRA8 image in place to its next mip level, max(1, size / 2) per axis; a one-texel
    //	axis averages with itself. No texel is written before every read of it is done.
    void r5_halve_bgra8(u32* px, u32 w, u32 h)
    {
        const u32 half_w = std::max(w / 2, 1u), half_h = std::max(h / 2, 1u);
        for (u32 y = 0; y < half_h; ++y)
        {
            const u32* row0 = px + size_t(y * 2) * w;
            const u32* row1 = px + size_t(std::min(y * 2 + 1, h - 1)) * w;
            for (u32 x = 0; x < half_w; ++x)
            {
                const u32 x0 = x * 2, x1 = std::min(x0 + 1, w - 1);
                const u32 quad[4] = {row0[x0], row0[x1], row1[x0], row1[x1]};
                u32 texel = 0;
                for (u32 shift = 0; shift < 32; shift += 8)
                {
                    u32 sum = 2; // rounds to nearest
                    for (const u32 p : quad)
                        sum += (p >> shift) & 0xFF;
                    texel |= (sum / 4) << shift;
                }
                px[size_t(y) * half_w + x] = texel;
            }
        }
    }

    //	Legacy-fourCC block-compressed DDS header (BC1/BC3). vkTextureDDS.cpp's DDS loader maps 'DXT1' ->
    //	BC1_RGBA_UNORM_BLOCK and 'DXT5' -> BC3_UNORM_BLOCK, so a file this writes round-trips through the
    //	engine's own reader.
    void r5_dds_header_compressed(R5_DDS_Header& hdr, u32 w, u32 h, u32 fourCC, u32 block_bytes)
    {
        hdr = {};
        hdr.magic = 0x20534444; // 'DDS '
        hdr.size = 124;
        hdr.flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000; // CAPS|HEIGHT|WIDTH|PIXELFORMAT|LINEARSIZE
        hdr.height = h;
        hdr.width = w;
        const u32 blocks_w = (w + 3) / 4, blocks_h = (h + 3) / 4;
        hdr.pitch = blocks_w * blocks_h * block_bytes; // "pitch" field doubles as linear size here
        hdr.pf_size = 32;
        hdr.pf_flags = 0x4; // DDPF_FOURCC
        hdr.pf_fourCC = fourCC;
        hdr.caps = 0x1000; // DDSCAPS_TEXTURE
    }

    constexpr u32 r5_fourcc(char a, char b, char c, char d)
    {
        return u32(u8(a)) | (u32(u8(b)) << 8) | (u32(u8(c)) << 16) | (u32(u8(d)) << 24);
    }

    IC u16 r5_bc1_pack565(u8 r, u8 g, u8 b)
    {
        return u16(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
    }

    IC void r5_bc1_unpack565(u16 c, u8& r, u8& g, u8& b)
    {
        r = u8(((c >> 11) & 0x1F) * 255 / 31);
        g = u8(((c >> 5) & 0x3F) * 255 / 63);
        b = u8((c & 0x1F) * 255 / 31);
    }

    //	Minimal "range fit" BC1 (DXT1) block encoder: per-channel min/max as the two endpoints,
    //	nearest-of-4 index per texel. Lower quality than cluster fit, but a spec-legal compressor, which
    //	TakeScreenshot's DXT1 and DXT5 encodings need. Screenshot encoding is rare and
    //	latency-insensitive. `bgra`/`stride`: the block's top-left texel and the source row pitch in
    //	bytes (4-byte BGRA texels).
    void r5_bc1_encode_block(const u8* bgra, u32 stride, u8 out[8])
    {
        u8 minR = 255, minG = 255, minB = 255, maxR = 0, maxG = 0, maxB = 0;
        for (u32 y = 0; y < 4; ++y)
        {
            const u8* row = bgra + size_t(y) * stride;
            for (u32 x = 0; x < 4; ++x)
            {
                const u8 b = row[x * 4 + 0], g = row[x * 4 + 1], r = row[x * 4 + 2];
                minR = std::min(minR, r);
                maxR = std::max(maxR, r);
                minG = std::min(minG, g);
                maxG = std::max(maxG, g);
                minB = std::min(minB, b);
                maxB = std::max(maxB, b);
            }
        }

        u16 c0 = r5_bc1_pack565(maxR, maxG, maxB);
        u16 c1 = r5_bc1_pack565(minR, minG, minB);
        //	Opaque 4-colour mode needs c0 > c1 strictly (c0<=c1 decodes as the 3-colour +
        //	transparent-black mode); a flat block packs c0==c1, so nudge c1 down one 565 step. Otherwise
        //	c0>=c1 holds: max/min are independent per channel, so every 565 field of c0 is >= the matching
        //	field of c1, and that ordering carries through the packed value.
        if (c0 <= c1)
        {
            if (c1 > 0)
                --c1;
            else
                ++c0;
        }

        u8 pr[4], pg[4], pb[4];
        r5_bc1_unpack565(c0, pr[0], pg[0], pb[0]);
        r5_bc1_unpack565(c1, pr[1], pg[1], pb[1]);
        pr[2] = u8((2 * u32(pr[0]) + u32(pr[1])) / 3);
        pg[2] = u8((2 * u32(pg[0]) + u32(pg[1])) / 3);
        pb[2] = u8((2 * u32(pb[0]) + u32(pb[1])) / 3);
        pr[3] = u8((u32(pr[0]) + 2 * u32(pr[1])) / 3);
        pg[3] = u8((u32(pg[0]) + 2 * u32(pg[1])) / 3);
        pb[3] = u8((u32(pb[0]) + 2 * u32(pb[1])) / 3);

        u32 indices = 0;
        for (u32 y = 0; y < 4; ++y)
        {
            const u8* row = bgra + size_t(y) * stride;
            for (u32 x = 0; x < 4; ++x)
            {
                const int b = row[x * 4 + 0], g = row[x * 4 + 1], r = row[x * 4 + 2];
                u32 best = 0, bestDist = 0xFFFFFFFFu;
                for (u32 i = 0; i < 4; ++i)
                {
                    const int dr = r - pr[i], dg = g - pg[i], db = b - pb[i];
                    const u32 dist = u32(dr * dr + dg * dg + db * db);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        best = i;
                    }
                }
                indices |= best << (2 * (y * 4 + x));
            }
        }

        out[0] = u8(c0 & 0xFF);
        out[1] = u8(c0 >> 8);
        out[2] = u8(c1 & 0xFF);
        out[3] = u8(c1 >> 8);
        out[4] = u8(indices & 0xFF);
        out[5] = u8((indices >> 8) & 0xFF);
        out[6] = u8((indices >> 16) & 0xFF);
        out[7] = u8((indices >> 24) & 0xFF);
    }

    //	BC4 (single 8-bit channel, 8-value gradient mode) block encoder, BC3's alpha block.
    //	`comp_offset`: which byte of each 4-byte BGRA texel to read (0=B, 1=G, 2=R, 3=A).
    void r5_bc4_encode_block(const u8* bgra, u32 stride, u32 comp_offset, u8 out[8])
    {
        u8 lo = 255, hi = 0;
        for (u32 y = 0; y < 4; ++y)
        {
            const u8* row = bgra + size_t(y) * stride;
            for (u32 x = 0; x < 4; ++x)
            {
                const u8 v = row[x * 4 + comp_offset];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        //	8-value mode needs hi>lo; a flat block (hi==lo) nudges hi up by one so it does not flip to
        //	BC4's other (6-value + 0/255) mode.
        if (hi == lo)
        {
            if (hi < 255)
                ++hi;
            else
                --lo;
        }

        u8 pal[8];
        pal[0] = hi;
        pal[1] = lo;
        for (u32 i = 0; i < 6; ++i)
            pal[2 + i] = u8(((6 - i) * u32(hi) + (1 + i) * u32(lo)) / 7);

        u64 indices = 0;
        for (u32 y = 0; y < 4; ++y)
        {
            const u8* row = bgra + size_t(y) * stride;
            for (u32 x = 0; x < 4; ++x)
            {
                const u8 v = row[x * 4 + comp_offset];
                u32 best = 0, bestDist = 0xFFFFFFFFu;
                for (u32 i = 0; i < 8; ++i)
                {
                    const int d = int(v) - int(pal[i]);
                    const u32 dist = u32(d * d);
                    if (dist < bestDist)
                    {
                        bestDist = dist;
                        best = i;
                    }
                }
                indices |= u64(best) << (3 * (y * 4 + x));
            }
        }

        out[0] = hi;
        out[1] = lo;
        for (u32 i = 0; i < 6; ++i)
            out[2 + i] = u8((indices >> (8 * i)) & 0xFF);
    }

    //	BC3 (DXT5): a BC4 alpha block, then a BC1 colour block. A BC3 decoder always reads the colour
    //	block in 4-colour mode, the only mode r5_bc1_encode_block writes.
    void r5_bc3_encode_block(const u8* bgra, u32 stride, u8 out[16])
    {
        r5_bc4_encode_block(bgra, stride, 3, out);  // A
        r5_bc1_encode_block(bgra, stride, out + 8); // RGB
    }

    //	Encodes a whole BGRA8 image to BC3 or BC1. Both sides must be multiples of 4: the block
    //	encoders read the image in place.
    void r5_bc_encode_image(xr_vector<u8>& out, const u32* bgra, u32 w, u32 h, bool bc3)
    {
        const u32 block_bytes = bc3 ? 16u : 8u;
        out.resize(size_t(w / 4) * (h / 4) * block_bytes);

        u8* out_ptr = out.data();
        for (u32 y = 0; y < h; y += 4)
        {
            for (u32 x = 0; x < w; x += 4)
            {
                const u8* block = (const u8*)(bgra + size_t(y) * w + x);
                if (bc3)
                    r5_bc3_encode_block(block, w * 4, out_ptr);
                else
                    r5_bc1_encode_block(block, w * 4, out_ptr);
                out_ptr += block_bytes;
            }
        }
    }

    //	`retire`: the image may still be referenced by submitted GPU work (a resize while the previous
    //	frame's copy is in flight), so it is parked on the frame timeline instead of destroyed. Teardown
    //	passes FALSE: the caller owns the device-idle guarantee there.
    void r5_screenshot_mirror_free_one(R5_ScreenshotMirror& m, bool retire = false)
    {
        if (retire)
            m.Retire();
        else
            m.Destroy();
        m = R5_ScreenshotMirror();
    }

} // namespace

//	Frees retired mirror images whose retiring frame the timeline has passed.
//	`force`: the caller has already idled the device (teardown, reset drain).
void r5_screenshot_mirror_collect_retired(bool force)
{
    vk_mirror_collect_retired(force);
}

//	Destroys both mirror images now. Callers have idled the device: the clean
//	swapchain-reset bracket, or teardown. The pending screenshot requests stay
//	queued; the next frame re-mirrors and serves them.
void r5_screenshot_mirror_release()
{
    r5_screenshot_mirror_free_one(s_mirror_pregrade);
    r5_screenshot_mirror_free_one(s_mirror_async_latch);
    r5_screenshot_mirror_collect_retired(true);
    s_mirror_current = false;
    //	An async screenshot that already latched its frame just lost that image,
    //	so latch again on the next frame or ScreenshotAsyncEnd finds nothing.
    if (s_async_pending)
        s_async_latch_pending = true;
}

//	Device teardown: releases the mirrors and drops the screenshot requests
//	that can no longer be served.
void r5_screenshot_mirror_free()
{
    r5_screenshot_mirror_release();
    xrCriticalSectionGuard guard(s_pending_lock);
    s_pending_shots.clear();
}

namespace
{

    //	Lazily (re)creates one mirror at the current swapchain extent/format; a mismatch (vid_restart,
    //	resize) rebuilds it on the next End().
    bool r5_screenshot_mirror_ensure_one(R5_ScreenshotMirror& m, VkExtent2D ext, VkFormat fmt)
    {
        if (!ext.width || !ext.height)
            return false;
        if (m.image && m.extent.width == ext.width && m.extent.height == ext.height && m.format == fmt)
            return true;

        r5_screenshot_mirror_free_one(m, true);

        if (!m.Create(ext, fmt))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: %ux%u mirror image refused", ext.width, ext.height);
            return false;
        }
        return true;
    }

    //	Copies `src` (the swapchain image) into mirror `m` at the caller's point in the command stream.
    //	Same shape as CRender::RenderToTarget: close the scope (RenderScopeVK.End() is idempotent), then
    //	capture, which hands `src` back in the resting state (vkBarrier.h) the later stages of End()
    //	(grade, present barrier) expect.
    void r5_screenshot_mirror_update_one(R5_ScreenshotMirror& m, VkImage src)
    {
        if (!r5_screenshot_mirror_ensure_one(m, HWVK.swapchain_extent, HWVK.swapchain_format))
            return;

        VkCommandBuffer cmd = FrameLoopVK.current().cmd;
        if (VK_NULL_HANDLE == cmd || VK_NULL_HANDLE == src)
            return;

        //	The frame's clear is deferred until the first scope open on the frame view: if nothing has
        //	drawn yet, open it now (taking the clear) so the image holds defined contents before the
        //	copy. No-op otherwise.
        FrameLoopVK.OpenPendingFrameScope();
        RenderScopeVK.End(cmd);

        m.CaptureFrameColor(cmd, src, m.valid);
        m.pending_source_frame = Device.dwFrame;
        m.copy_recorded = true;

        //	Only recorded here; r5_screenshot_mirror_commit publishes the frame metadata once
        //	EndFrame() confirms the submission.
    }

    //	demo_record (F12, cube map, level map) calls Screenshot() from the camera update, ahead of that
    //	frame's render, and changes the HUD flags, device flags or camera for it: only the frame already
    //	presented holds what was asked for, so every frame is mirrored while a CDemoRecord exists. The
    //	cast rejects demo_play, which shares the effector type.
    bool r5_demo_record_active()
    {
        return g_pGameLevel && fast_dynamic_cast<CDemoRecord*>(g_pGameLevel->Cameras().GetCamEffector(cefDemo));
    }

    //	TRUE when this frame's pre-grade copy has a reader: an armed async latch (it copies out of the
    //	mirror in the same End()), a queued request awaiting a mirror, a running demo_record, or a save-game
    //	thumbnail the main menu is about to take. CMainMenu::Screenshot() sets that flag, with the menu open
    //	or closed, and hides the console; CMainMenu::OnFrame clears it a frame or two later in the call that
    //	invokes Screenshot() and shows the console again. Mirroring the frames in between makes the mirror
    //	current for that call, so the thumbnail holds a frame without the console.
    bool r5_screenshot_mirror_wanted()
    {
        if (s_async_latch_pending || r5_screenshot_queued() || r5_demo_record_active())
            return true;
        IMainMenu* menu = g_pGamePersistent ? g_pGamePersistent->m_pMainMenu : nullptr;
        return menu && menu->SaveScreenshotPending();
    }

    //	TRUE when a synchronous reader can take s_mirror_pregrade now and get the frame on screen. Main
    //	thread only: End() rewrites the mirror state.
    bool r5_screenshot_mirror_is_current()
    {
        return s_mirror_current && s_mirror_pregrade.valid &&
               s_mirror_pregrade.sync_epoch == FrameLoopVK.timeline_epoch;
    }

} // namespace

//	Pre-grade capture: called from End() BEFORE r5_output_grade_apply(), so the copy is of THIS
//	frame's active target ahead of the grade. Uses ActiveColorImage() rather than
//	HWVK.swapchain_images[image_index]: on a presentation-suppressed frame BeginFrame skipped the
//	acquire, so image_index still names the image the LAST presenting frame acquired (stale
//	content), while ActiveColorImage() resolves through the offscreen registry to what this frame drew.
void r5_screenshot_mirror_update_pregrade()
{
    if (!FrameLoopVK.m_frame_valid)
        return; // no frame this tick (minimized); mirror stays at its last valid content
    // Presentation suppressed (SVP / camera-latched): this frame's target is the
    // scope view, which must never become the screenshot source.
    if (FrameLoopVK.m_offscreen_active)
        return;
    if (!r5_screenshot_mirror_wanted())
        return; // nobody will read this frame; skip the full-screen copy
    r5_screenshot_mirror_update_one(s_mirror_pregrade, FrameLoopVK.ActiveColorImage());
}

//	Freezes s_mirror_pregrade's CURRENT content into s_mirror_async_latch once
//	ScreenshotAsyncBegin() armed s_async_latch_pending (R4's t_ss_async semantics, see
//	s_mirror_async_latch). Must run AFTER r5_screenshot_mirror_update_pregrade() in the same End():
//	the pregrade mirror has to already be in TRANSFER_SRC_OPTIMAL (the layout update_one leaves
//	it in) before this copies out of it.
void r5_screenshot_mirror_latch_async()
{
    if (!FrameLoopVK.m_frame_valid)
        return; // no frame this tick (minimized, or BeginFrame failed) - frames[i].cmd is not in the recording state
    if (FrameLoopVK.m_offscreen_active)
        return; // suppressed frame: the pregrade mirror was not refreshed, nothing to latch
    if (!s_async_latch_pending || !s_mirror_pregrade.copy_recorded)
        return;
    if (!r5_screenshot_mirror_ensure_one(s_mirror_async_latch, s_mirror_pregrade.extent, s_mirror_pregrade.format))
        return;

    VkCommandBuffer cmd = FrameLoopVK.current().cmd;
    if (VK_NULL_HANDLE == cmd)
        return;

    s_mirror_async_latch.CaptureMirror(cmd, s_mirror_pregrade, s_mirror_async_latch.valid);

    //	The frame stamp travels with the BYTES: copy it from the source mirror, never from
    //	Device.dwFrame. The pre-grade update ahead of this one can bail out (extent refusal, no
    //	recording command buffer) and leave an older frame in place, and that is what this latch
    //	then freezes.
    s_mirror_async_latch.pending_source_frame = s_mirror_pregrade.pending_source_frame;
    s_mirror_async_latch.copy_recorded = true;
}

//	Called from End(), AFTER FrameLoopVK.EndFrame() submitted the command buffer holding the
//	pre-grade and async-latch copies: timeline_next only reflects that submit's signal value then.
//	Without the sync_value stamped here, r5_screenshot_read_mirror's wait would be satisfied at
//	once and a readback could race the mirror-writing copy still in flight.
void r5_screenshot_mirror_commit(BOOL submitted)
{
    const bool async_copy_submitted = submitted && s_mirror_async_latch.copy_recorded;
    if (submitted)
        s_mirror_current = s_mirror_pregrade.copy_recorded;

    if (submitted && s_mirror_pregrade.copy_recorded)
    {
        s_mirror_pregrade.source_frame = s_mirror_pregrade.pending_source_frame;
        s_mirror_pregrade.sync_value = FrameLoopVK.timeline_next;
        s_mirror_pregrade.sync_epoch = FrameLoopVK.timeline_epoch;
        s_mirror_pregrade.valid = true;
    }
    s_mirror_pregrade.copy_recorded = false;
    s_mirror_pregrade.pending_source_frame = 0;

    if (submitted && s_mirror_async_latch.copy_recorded)
    {
        s_mirror_async_latch.source_frame = s_mirror_async_latch.pending_source_frame;
        s_mirror_async_latch.sync_value = FrameLoopVK.timeline_next;
        s_mirror_async_latch.sync_epoch = FrameLoopVK.timeline_epoch;
        s_mirror_async_latch.valid = true;
    }
    s_mirror_async_latch.copy_recorded = false;
    s_mirror_async_latch.pending_source_frame = 0;

    if (async_copy_submitted)
        s_async_latch_pending = false;
}

//	Replays the queued requests. Called from End() right after the commit: if the mirror holds the
//	frame on screen, every request runs against it. A request that sees no copy land within a few
//	submitted frames (extent refusal, no command buffer) is dropped rather than keeping the copy armed
//	forever.
void r5_screenshot_service_pending(BOOL submitted)
{
    constexpr u32 k_max_frames_waited = 8;
    xr_vector<R5_PendingShot> shots;
    u32 dropped = 0;
    {
        xrCriticalSectionGuard guard(s_pending_lock);
        if (r5_screenshot_mirror_is_current())
            shots.swap(s_pending_shots);
        else if (submitted)
        {
            for (size_t i = 0; i < s_pending_shots.size();)
            {
                if (++s_pending_shots[i].frames_waited > k_max_frames_waited)
                {
                    s_pending_shots.erase(s_pending_shots.begin() + i);
                    ++dropped;
                }
                else
                    ++i;
            }
        }
    }
    if (dropped)
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: no mirror copy landed within %u frames, %u request(s) dropped", k_max_frames_waited,
                    dropped);

    for (const R5_PendingShot& s : shots)
    {
        if (s.take)
            RImplementation.TakeScreenshotImpl(s.name, s.dimensions, s.encoding);
        else
            RImplementation.Screenshot(s.mode, s.has_name ? s.name : nullptr);
    }
}

namespace
{

    //	Synchronous readback of the mirror into a normalised BGRA buffer, shared by every public entry
    //	point. It uses the one-shot command buffer idiom of vkTexture.cpp's load-time uploads
    //	(HWVK.upload_pool/upload_timeline batch) and is decoupled from the frame loop's submission:
    //	nothing else touches the mirror image, so this can run at any point in the frame.
    //
    //	`hdr10` reports what `out` holds. FALSE: the normalised B,G,R,A bytes. TRUE: the mirror is the
    //	HDR10 swapchain (A2B10G10R10_UNORM_PACK32 carrying ST.2084 codes) and `out` is its raw packed u32
    //	pixels (R bits 0..9, G 10..19, B 20..29, A 30..31), the input r5_hdr10_encode_png16 /
    //	r5_hdr10_to_sdr_bgra take.
    bool r5_screenshot_read_mirror(R5_ScreenshotMirror& m, xr_vector<u8>& out, u32& w, u32& h, u32& src_frame,
                                   bool& hdr10)
    {
        hdr10 = false;
        if (!m.valid || VK_NULL_HANDLE == m.image)
            return false;
        if (!FrameLoopVK.m_ready || m.sync_epoch != FrameLoopVK.timeline_epoch)
            return false;
        //	Read here, beside the `valid` gate, so callers report the frame of the bytes THIS call returns.
        src_frame = m.source_frame;

        //	Wait out the submit that last wrote the mirror; a signalled semaphore gives the
        //	device-to-host visibility this needs.
        const VkResult wait_res = vk_wait_frame_timeline(m.sync_value);
        if (VK_SUCCESS != wait_res)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: mirror wait failed (%d), readback skipped", int(wait_res));
            return false;
        }

        //	Every consumer (BGRA normalize, PNG/JPG/TGA/DDS encode, MP wire format) assumes 4
        //	bytes/pixel. The mirror inherits the swapchain format, which r5_select_swapchain_format pins to
        //	an SDR 8888 pair (or A2B10G10R10 under HDR10) on every branch except its formats[0] last
        //	resort; a wide format from that fallback would overrun the w*h*4 staging buffer, so refuse.
        const bool is_hdr10_fmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32 == m.format;
        if (VK_FORMAT_B8G8R8A8_UNORM != m.format && VK_FORMAT_R8G8B8A8_UNORM != m.format &&
            VK_FORMAT_B8G8R8A8_SRGB != m.format && VK_FORMAT_R8G8B8A8_SRGB != m.format && !is_hdr10_fmt)
        {
            static bool s_warned = false;
            if (!s_warned)
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK screenshot: mirror format %d is neither an 8888 pair nor A2B10G10R10, screenshots disabled",
                            int(m.format));
                s_warned = true;
            }
            return false;
        }

        w = m.extent.width;
        h = m.extent.height;
        const VkDeviceSize bytes = VkDeviceSize(w) * h * 4;

        VK_ReadbackBuffer staging;
        if (!staging.Create(bytes, "screenshot readback"))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: %u B readback staging refused", u32(bytes));
            return false;
        }

        //	Allocate, record and submit are one span on the shared upload batch (the batch guard
        //	serializes recording; queue_guard is taken only inside the batch submit). The host wait runs
        //	after the span, on the upload timeline, so a screenshot never stalls the render thread's own
        //	submit/present behind a GPU wait. The command buffer belongs to the batch; nothing to release.
        u64 wait_value = 0;
        BOOL ok = FALSE;
        VK_UploadBatchScope batch;
        if (batch.valid())
        {
            const VkCommandBuffer cmd = batch.cmd();
            m.CopyToBuffer(cmd, staging.buffer);

            //	The host waits on the upload timeline below, which does not make the device's transfer write
            //	visible to the host by itself; this barrier does.
            staging.HostBarrier(cmd);

            ok = batch.SubmitSync(wait_value);
        }

        //	No lock held: SubmitSync released the batch guard. FALSE leaves the copy's completion unproven
        //	(device lost); the staging buffer is still released below, as the upload API allows.
        if (ok)
            ok = HWVK.WaitUploadCmd(wait_value);

        if (!ok)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: readback submit failed");
            staging.Destroy();
            return false;
        }

        staging.Invalidate();
        out.resize(size_t(bytes));
        memcpy(out.data(), staging.mapped, size_t(bytes));
        staging.Destroy();

        //	HDR10: the packed 10-bit pixels go out as read; the A2B10G10R10 layout is what the HDR10
        //	encoders consume.
        if (is_hdr10_fmt)
        {
            hdr10 = true;
            return true;
        }

        //	Downstream wants byte order B,G,R,A: TGA 24-bit reads p[0..2] as BGR, CxImage's 24bpp storage
        //	wants the same (the PNG encoder reorders to R,G,B), and the DDS writers use A8R8G8B8 masks.
        //	B8G8R8A8_UNORM and _SRGB are already B,G,R,A (SRGB changes only the colour-space
        //	interpretation); only the two R8G8B8A8_* formats need the R/B swap, as in R4.
        if (VK_FORMAT_R8G8B8A8_UNORM == m.format || VK_FORMAT_R8G8B8A8_SRGB == m.format)
        {
            u32* px = (u32*)out.data();
            const size_t count = size_t(w) * h;
            for (size_t i = 0; i < count; ++i)
            {
                const u32 p = px[i];
                px[i] = (p & 0xFF00FF00u) | ((p & 0x00FF0000u) >> 16) | ((p & 0x000000FFu) << 16);
            }
        }
        return true;
    }

    //	`root` is an FS path alias, or nullptr when `name` is a full path. FS.w_open returns a writer even
    //	when the file could not be opened, and only valid() tells; here that case is logged and gives nullptr.
    IWriter* r5_open_screenshot(LPCSTR root, LPCSTR name)
    {
        IWriter* fs = FS.w_open(root, name);
        if (fs->valid())
            return fs;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: cannot open '%s' for writing", fs->fName.c_str());
        FS.w_close(fs);
        return nullptr;
    }

    //	JPEG through CxImage, the encoder xrGame's screenshot_manager already uses. Only JPG is
    //	compiled in (ximacfg.h has PNG, BMP and TGA at 0).
    BOOL r5_write_jpg(IWriter& fs, const u8* bgra, u32 w, u32 h)
    {
        //	CxImage's 24bpp storage is a DIB triple (B,G,R), the readback's byte order; bFlipImage
        //	because a DIB is bottom-up and the copy is top-down.
        xr_vector<u8> bgr(size_t(w) * h * 3);
        for (size_t i = 0, n = size_t(w) * h; i < n; ++i)
        {
            bgr[i * 3 + 0] = bgra[i * 4 + 0];
            bgr[i * 3 + 1] = bgra[i * 4 + 1];
            bgr[i * 3 + 2] = bgra[i * 4 + 2];
        }

        CxImage img;
        if (!img.CreateFromArray(bgr.data(), w, h, 24, w * 3, true))
            return FALSE;
        img.SetJpegQuality(90);

        BYTE* encoded = nullptr;
        long encoded_size = 0;
        if (!img.Encode(encoded, encoded_size, CXIMAGE_FORMAT_JPG) || !encoded)
            return FALSE;
        fs.w(encoded, u32(encoded_size));
        img.FreeMemory(encoded);
        return TRUE;
    }

    //	`bgra`: the readback's normalised order (B,G,R,A per pixel). Alpha is dropped, as in every other
    //	SM_NORMAL encoding (the backbuffer's alpha is whatever the last blend left). The encoder is
    //	r5_hdr10_screenshot.cpp's.
    BOOL r5_write_png(IWriter& fs, const u8* bgra, u32 w, u32 h)
    {
        xr_vector<u8> png;
        if (!r5_png_encode_bgra8(bgra, w, h, png))
            return FALSE;
        fs.w(png.data(), u32(png.size()));
        return TRUE;
    }

    //	HDR10 F12 screenshot, R4's HDR10SavePNG: the raw PQ codes as a 16-bit RGB PNG tagged with a cICP
    //	chunk (BT.2020 / PQ / RGB / full range) under $screenshots$. As in R4 the name is always ".png"
    //	whatever ps_r_screenshot_token says: a JPG or TGA of PQ codes would look wrong. `a2b10g10r10` is
    //	the mirror readback with hdr10 TRUE.
    BOOL r5_write_hdr10_png(const u32* a2b10g10r10, u32 w, u32 h, u32 src_frame)
    {
        xr_vector<u8> png;
        if (!r5_hdr10_encode_png16(a2b10g10r10, w, h, png))
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: HDR10 PNG encode failed (%ux%u)", w, h);
            return FALSE;
        }
        string64 t_stemp;
        string_path buf;
        xr_sprintf(buf, sizeof(buf), "ss_%s_%s_(%s).png", Core.UserName, timestamp(t_stemp),
                   g_pGameLevel ? g_pGameLevel->name().c_str() : "mainmenu");
        IWriter* fs = r5_open_screenshot("$screenshots$", buf);
        if (!fs)
            return FALSE;
        fs->w(png.data(), u32(png.size()));
        FS.w_close(fs);
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: %s (%ux%u, HDR10 16-bit PQ), source frame %u", buf, w, h, src_frame);
        return TRUE;
    }

    //	HDR10 -> SDR for every 8-bit output: in place, packed A2B10G10R10 in, BGRA (0xAARRGGBB, the order
    //	the A8R8G8B8 DDS / TGA / MP writers expect) out, at full size; the later resize is the SDR path's
    //	imf_Process. SDR white / peak come from the cvars R4's HDR10ToSDR reads (ps_r4_hdr10_ui_nits,
    //	ps_r4_hdr10_whitepoint_nits). R4 averages a 4x4 grid of taps while downsizing; this converts
    //	first and lets imf_Process (lanczos3) filter, as the SDR thumbnail does.
    void r5_hdr10_mirror_to_sdr(xr_vector<u8>& pixels, u32 w, u32 h)
    {
        u32* px = (u32*)pixels.data();
        r5_hdr10_to_sdr_bgra(px, w, h, px, ps_r4_hdr10_ui_nits, ps_r4_hdr10_whitepoint_nits);
    }
} // namespace

void CRender::ScreenshotImpl(ScreenshotMode mode, LPCSTR name, CMemoryWriter* memory_writer)
{
    //	The thread test comes first: off the main thread the mirror state may not even be read.
    if (!vk_on_engine_thread() || !r5_screenshot_mirror_is_current())
    {
        //	Queue the request: End() records the copy and serves it. A caller-owned writer cannot
        //	outlive this call, so that form cannot be queued.
        if (memory_writer)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: a memory screenshot needs the main thread and a current frame (mode %d)", int(mode));
            return;
        }
        R5_PendingShot shot;
        shot.mode = mode;
        shot.has_name = name != nullptr;
        if (name)
            xr_strcpy(shot.name, sizeof(shot.name), name);
        r5_screenshot_queue(shot);
        return;
    }

    xr_vector<u8> bgra;
    u32 w = 0, h = 0, src_frame = 0;
    bool hdr10 = false;
    if (!r5_screenshot_read_mirror(s_mirror_pregrade, bgra, w, h, src_frame, hdr10))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: no frame captured yet (mode %d)", int(mode));
        return;
    }
    if (hdr10)
    {
        //	R4's split (r__screenshot.cpp, HDR10 back buffer): F12 keeps the raw PQ codes as a
        //	16-bit PNG; every other mode wants an 8-bit image and gets the SDR conversion. R4
        //	writes nothing for level-map/cubemap/MP modes under HDR10; here they get the SDR
        //	conversion.
        if (IRender_interface::SM_NORMAL == mode)
        {
            r5_write_hdr10_png((const u32*)bgra.data(), w, h, src_frame);
            return;
        }
        r5_hdr10_mirror_to_sdr(bgra, w, h);
    }
    u8* px8 = bgra.data();
    u32* px = (u32*)px8;

    switch (mode)
    {
    case IRender_interface::SM_NORMAL: {
        //	R4's file name; the extension tracks the token (0 jpg, 1 png, else tga).
        const u32 token = ps_r_screenshot_token;
        LPCSTR ext = (0 == token) ? "jpg" : (1 == token) ? "png"
                                                         : "tga";

        string64 t_stemp;
        string_path buf;
        xr_sprintf(buf, sizeof(buf), "ss_%s_%s_(%s).%s", Core.UserName, timestamp(t_stemp),
                   g_pGameLevel ? g_pGameLevel->name().c_str() : "mainmenu", ext);

        IWriter* fs = r5_open_screenshot("$screenshots$", buf);
        if (!fs)
            break;
        BOOL ok = FALSE;
        if (0 == token)
        {
            ok = r5_write_jpg(*fs, px8, w, h);
            if (!ok)
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK screenshot: JPEG encode failed, writing TGA bytes into '%s'", buf);
        }
        else if (1 == token)
        {
            ok = r5_write_png(*fs, px8, w, h);
            if (!ok)
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK screenshot: PNG encode failed, writing TGA bytes into '%s'", buf);
        }
        if (!ok)
        {
            TGAdesc p;
            p.format = IMG_24B;
            p.scanlenght = w * 4;
            p.width = w;
            p.height = h;
            p.data = px;
            p.maketga(*fs);
        }
        FS.w_close(fs);
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: %s (%ux%u), source frame %u", buf, w, h, src_frame);
    }
    break;

    case IRender_interface::SM_FOR_GAMESAVE: {
        //	R4 hands D3DX a 128x128 BC1 destination; here imf_Process (R4's level-map resampler)
        //	downsizes and the result goes out uncompressed, which the load list reads either way.
        xr_vector<u32> thumb(R5_GAMESAVE_SIZE * R5_GAMESAVE_SIZE);
        imf_Process(thumb.data(), R5_GAMESAVE_SIZE, R5_GAMESAVE_SIZE, px, w, h, imf_lanczos3);
        //	A presented swapchain image's alpha is whatever the last blend left; force opaque or
        //	the thumbnail would key out.
        for (u32& p : thumb)
            p |= 0xFF000000u;

        R5_DDS_Header hdr;
        r5_dds_header_a8r8g8b8(hdr, R5_GAMESAVE_SIZE, R5_GAMESAVE_SIZE);

        //	Absolute path from the caller (already FS.update_path'd), so it needs no root, as in R4.
        IWriter* fs = r5_open_screenshot(nullptr, name);
        if (!fs)
            break;
        fs->w(&hdr, sizeof(hdr));
        fs->w(thumb.data(), u32(thumb.size() * 4));
        FS.w_close(fs);
        //	The UI shader cache keeps a save picture loaded once it was shown.
        DEV->ReloadTextureFile(name);
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: save thumbnail '%s', source frame %u", name, src_frame);
    }
    break;

    case IRender_interface::SM_FOR_LEVELMAP:
    case IRender_interface::SM_FOR_CUBEMAP: {
        //	As R4: a SQUARE height x height lanczos resample of the whole frame, written as a
        //	24-bit TGA under "$screenshots$".
        string_path buf;
        strconcat(sizeof(buf), buf, name, ".tga");
        IWriter* fs = r5_open_screenshot("$screenshots$", buf);
        if (!fs)
            break;
        xr_vector<u32> square(size_t(h) * h);
        imf_Process(square.data(), h, h, px, w, h, imf_lanczos3);

        TGAdesc p;
        p.format = IMG_24B;
        p.scanlenght = h * 4;
        p.width = h;
        p.height = h;
        p.data = square.data();
        p.maketga(*fs);
        FS.w_close(fs);
        //	DedicatedOnly record naming the written file.
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK screenshot: %s (%ux%u), source frame %u", buf, h, h, src_frame);
    }
    break;

    case IRender_interface::SM_FOR_MPSENDING: {
        //	MP-only path (xrGame's screenshot_manager); the caller picks a file or memory
        //	destination as in R4. R4 block-compresses to BC1; this writes the uncompressed
        //	A8R8G8B8 DDS the gamesave thumbnail uses, at R4's SM_FOR_SEND dimensions.
        xr_vector<u32> thumb(size_t(R5_MPSEND_WIDTH) * R5_MPSEND_HEIGHT);
        imf_Process(thumb.data(), R5_MPSEND_WIDTH, R5_MPSEND_HEIGHT, px, w, h, imf_lanczos3);
        for (u32& p : thumb)
            p |= 0xFF000000u;

        R5_DDS_Header hdr;
        r5_dds_header_a8r8g8b8(hdr, R5_MPSEND_WIDTH, R5_MPSEND_HEIGHT);

        if (memory_writer)
        {
            memory_writer->w(&hdr, sizeof(hdr));
            memory_writer->w(thumb.data(), u32(thumb.size() * 4));
            RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                        "VK screenshot: MP screenshot -> memory (%ux%u), source frame %u",
                        R5_MPSEND_WIDTH, R5_MPSEND_HEIGHT, src_frame);
            break;
        }
        if (!name)
            break;
        IWriter* fs = r5_open_screenshot(nullptr, name);
        if (!fs)
            break;
        fs->w(&hdr, sizeof(hdr));
        fs->w(thumb.data(), u32(thumb.size() * 4));
        FS.w_close(fs);
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: MP screenshot '%s', source frame %u", name, src_frame);
    }
    break;

    default:
        break;
    }
}

void CRender::Screenshot(ScreenshotMode mode, LPCSTR name)
{
    ScreenshotImpl(mode, name, nullptr);
}

void CRender::Screenshot(ScreenshotMode mode, CMemoryWriter& memory_writer)
{
    ScreenshotImpl(mode, nullptr, &memory_writer);
}

//	Lua level.take_screenshot -> CRender::TakeScreenshot. As R4's DX10/DX11 arm, it resizes the
//	current frame to the caller's dimensions and saves a DDS to $game_textures$: a full mip chain for
//	A8R8G8B8, one level for the block formats.
//
//	Only queues: scripts also call it on the game task, beside End(). End() writes the file once a
//	presented frame has been copied, so it does not exist yet on return.
void CRender::TakeScreenshot(LPCSTR path, Fvector2 dimensions, DxEncoding encoding)
{
    R5_PendingShot shot;
    shot.take = true;
    shot.has_name = true;
    xr_strcpy(shot.name, sizeof(shot.name), path);
    shot.dimensions = dimensions;
    shot.encoding = encoding;
    r5_screenshot_queue(shot);
}

//	The capture behind TakeScreenshot. Main thread only, with a current mirror.
//
//	Encoding contract, as R4: `encoding` is clamped into [eDXE_A8R8G8B8, eDXE_DXT5], so eDXE_BC7 is
//	written as DXT5. DXT1 is BC1 and DXT5 is BC3, both with their sides rounded down to multiples of
//	4. Unlike R4, which keeps an SDR back buffer's alpha, alpha is forced opaque.
void CRender::TakeScreenshotImpl(LPCSTR path, Fvector2 dimensions, DxEncoding encoding)
{
    xr_vector<u8> bgra;
    u32 sw = 0, sh = 0, src_frame = 0;
    bool hdr10 = false;
    if (!r5_screenshot_read_mirror(s_mirror_pregrade, bgra, sw, sh, src_frame, hdr10))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: TakeScreenshot('%s') - no frame captured yet", path);
        return;
    }
    //	As R4 (DX11) HDR10ToSDR(src, 0): the whole frame to an 8-bit image, then the ordinary
    //	resize/encode below.
    if (hdr10)
        r5_hdr10_mirror_to_sdr(bgra, sw, sh);

    string_path fname;
    if (0 == strext(path))
        strconcat(sizeof(fname), fname, path, ".dds");
    else
        xr_strcpy(fname, sizeof(fname), path);
    FS.update_path(fname, "$game_textures$", fname);

    DxEncoding clamped = encoding;
    if (clamped < eDXE_A8R8G8B8)
        clamped = eDXE_A8R8G8B8;
    if (clamped > eDXE_DXT5)
        clamped = eDXE_DXT5; // R4's clamp: BC7 is written as DXT5

    int width = int(dimensions.x), height = int(dimensions.y);
    clamp(width, 0, int(sw));
    clamp(height, 0, int(sh));
    //	Block formats need whole 4x4 blocks.
    if (eDXE_A8R8G8B8 != clamped)
    {
        width &= ~3;
        height &= ~3;
    }
    //	imf_Process stops the game on a side below 2.
    if (width < 2 || height < 2)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: TakeScreenshot('%s') - degenerate %dx%d output", path, width, height);
        return;
    }

    xr_vector<u32> resized(size_t(width) * height);
    imf_Process(resized.data(), u32(width), u32(height), (u32*)bgra.data(), sw, sh, imf_lanczos3);
    for (u32& p : resized)
        p |= 0xFF000000u;

    const bool bc3 = (eDXE_DXT5 == clamped);
    xr_vector<u8> compressed;
    if (eDXE_A8R8G8B8 != clamped)
        r5_bc_encode_image(compressed, resized.data(), u32(width), u32(height), bc3);

    //	Opened after the encode: the file is empty until the first write, and a texture load that meets an
    //	empty file stops the game.
    R5_DDS_Header hdr;
    IWriter* fs = r5_open_screenshot(nullptr, fname);
    if (!fs)
        return;

    if (eDXE_A8R8G8B8 == clamped)
    {
        //	R4 asks D3DX for the whole chain (MipLevels = 0).
        u32 mips = 1;
        for (u32 side = u32(std::max(width, height)); side > 1; side /= 2)
            ++mips;
        r5_dds_header_a8r8g8b8(hdr, u32(width), u32(height), mips);
        fs->w(&hdr, sizeof(hdr));
        u32 mip_w = u32(width), mip_h = u32(height);
        for (u32 level = 0; level < mips; ++level)
        {
            if (level)
            {
                r5_halve_bgra8(resized.data(), mip_w, mip_h);
                mip_w = std::max(mip_w / 2, 1u);
                mip_h = std::max(mip_h / 2, 1u);
            }
            fs->w(resized.data(), mip_w * mip_h * 4);
        }
    }
    else
    {
        r5_dds_header_compressed(hdr, u32(width), u32(height), bc3 ? r5_fourcc('D', 'X', 'T', '5') : r5_fourcc('D', 'X', 'T', '1'),
                                 bc3 ? 16u : 8u);
        fs->w(&hdr, sizeof(hdr));
        fs->w(compressed.data(), u32(compressed.size()));
    }
    FS.w_close(fs);
    //	A script may already show an older file of this name.
    DEV->ReloadTextureFile(fname);
    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::MainAndDedicated,
                "VK screenshot: TakeScreenshot '%s' (%dx%d, encoding %d), source frame %u", fname, width,
                height, int(clamped), src_frame);
}

//	MP async screenshot pair (xrGame's screenshot_manager). R4 flips m_bMakeAsyncSS and the NEXT
//	frame's DoAsyncScreenshot() copies the backbuffer into t_ss_async, frozen until
//	ScreenshotAsyncEnd reads it. Begin() arms s_async_latch_pending; r5_screenshot_mirror_latch_async()
//	(called from End(), every frame) then freezes s_mirror_pregrade into s_mirror_async_latch on the
//	FIRST eligible frame, however many frames later ScreenshotAsyncEnd() reads it.
void CRender::ScreenshotAsyncBegin()
{
    VERIFY(!s_async_pending);
    s_async_pending = true;
    s_async_latch_pending = true;
}

void CRender::ScreenshotAsyncEnd(CMemoryWriter& memory_writer)
{
    VERIFY(s_async_pending);

    xr_vector<u8> bgra;
    u32 w = 0, h = 0, src_frame = 0;
    bool hdr10 = false;
    s_async_pending = false;
    if (s_async_latch_pending)
    {
        //	End closes the pair even when nothing was latched: a stale armed latch
        //	would otherwise freeze a frame for a request that is already over.
        s_async_latch_pending = false;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: ScreenshotAsyncEnd - no frame latched yet");
        return;
    }
    if (!r5_screenshot_read_mirror(s_mirror_async_latch, bgra, w, h, src_frame, hdr10))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK screenshot: ScreenshotAsyncEnd - no frame latched yet");
        return;
    }
    //	The wire format is 8-bit pixels the MP caller decodes itself, so an HDR10 frame goes out
    //	as its SDR conversion (R4 ships whatever 10-bit pixels the copy holds).
    if (hdr10)
        r5_hdr10_mirror_to_sdr(bgra, w, h);
    //	R4's wire format (r__screenshot.cpp): width, height, then raw 32-bit pixels with alpha forced
    //	opaque; no container format.
    u32* px = (u32*)bgra.data();
    for (size_t i = 0, n = size_t(w) * h; i < n; ++i)
        px[i] |= 0xFF000000u;
    memory_writer.w(&w, sizeof(w));
    memory_writer.w(&h, sizeof(h));
    memory_writer.w(bgra.data(), w * h * 4);
    //	The source frame is logged because the latch can hold a frame older than the Begin() call.
    RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK screenshot: ScreenshotAsyncEnd -> memory (%ux%u), source frame %u", w, h, src_frame);
}
