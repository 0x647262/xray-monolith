#pragma once
//	The console variables and commands only the Vulkan renderer has. The ones every renderer registers are in
//	xrRender_console.cpp, which every renderer compiles, and their variables are defined there or in another shared
//	source, with one exception: the DX renderers get OLES_SUN_LIMIT_27_01_07 (r2_sun_far) from R_sun.cpp, which this
//	renderer does not compile, so r5_engine_interface.cpp defines it.
//	The r__vk_* values below persist in $app_data_root$\user_r5.ltx, not in user.ltx.

//	Registers them and reads that file. Called once, right after r5_initconsole has registered the shared set.
void r5_register_console();

//	Buffer visualiser mode read by the composite pass; 0 shows the lit scene. Modes 1-11 each pick a buffer.
extern int r__vkdebug_gbuffer;
//	1 also applies the output grade in windowed and borderless mode (r5_output_grade.cpp).
extern int r__vk_grade_windowed;
//	Level-load budget in milliseconds for building pipelines ahead of use (r5_loader.cpp); 0 = off. Only a
//	cold driver cache comes near it: the full-screen passes alone cost about 2.4 s of compile there, and
//	whatever the budget cuts off compiles on the render thread at first use instead.
extern int r__vk_prewarm_ms;
//	1 packs shadowed spot lights into one shadow-map atlas per pass, as R4 does; 0 renders one light per pass.
//	Read once per frame.
extern int r__vk_spot_atlas_pack;
//	rt_Depth rests in a read-only depth layout between scopes: 0 off, 1 on (default), 2 audit only (renders as
//	0 and, with -vkdebug, logs every pass/shader that would write depth in a read-only scope). Read when the
//	render targets are created, so a change needs a restart. Troubleshooting a depth problem on R5: compare
//	0 and 1 at the same spot, then run 2 with -vkdebug and 1 with -vkvalidate; the log lines to look for
//	start with "VK depth_ro:" (VK_RenderScope::LogDepthRoWrite, UpgradeDepthToWrite, NoteDepthRoCensus).
extern int r__vk_depth_ro;
//	Major version of the FSR upscaler, 3 (default) or 4. Applies at the next upscaled frame, no restart. FSR 4
//	needs an AMD card that runs it; 3 stands in elsewhere, and the log line "FSR: version ..." says which is used.
extern int r__vk_fsr_version;
//	1, the default, runs 13 of FSR 4's shaders in waves of 64 threads on discrete RDNA 2 cards, where AMD's library
//	asks for 32: the same picture for less GPU time on the one card measured. 0 leaves the library's choice.
//	Applies at the next upscaled frame.
extern int r__vk_fsr_wave64;
//	1, the default, waits for the GPU before a frame reads input (VK_FrameLoop::WaitNextSlot): less input delay when
//	the GPU is the limit. The GPU then idles whenever a frame's CPU time, from the end of that wait to its submit, is
//	longer than the GPU time of the frame before it. 0 waits after the input was read, where work still queued on the
//	GPU covers part of that. Read every frame.
extern int r__vk_low_latency;
//	1 records the scene's grass draws at once and lets worker threads write the blades until the end of CRender::Render;
//	0 gathers them before the draws, on worker threads and the main thread. Grass that casts shadows ends the overlap at the first shadow
//	map that draws it. Read every frame.
extern int r__vk_detail_async;
//	1 draws FSR's own motion vectors and history weight over the upscaled image. Not saved.
extern int r__vk_fsr_debug_view;
