#pragma once
//	The console variables and commands only the Vulkan renderer has. The ones every renderer registers are in
//	xrRender_console.cpp. The r__vk_* values below persist in $app_data_root$\user_r5.ltx, not in user.ltx.

//	Registers them and reads that file. Called once, right after r5_initconsole has registered the shared set.
void r5_register_console();

//	Buffer visualiser mode read by the composite pass; 0 shows the lit scene. Modes 1-11 each pick a buffer.
extern int r__vkdebug_gbuffer;
//	1 also applies the output grade in windowed and borderless mode (r5_output_grade.cpp).
extern int r__vk_grade_windowed;
//	Ceiling for the residency controller's streaming target, as a fraction of the physical device-local heap
//	(VK_HW::DeviceLocalStreamingBudget, vkHW.cpp).
extern float r__vk_streaming_budget;
//	Level-load budget in milliseconds for building pipelines ahead of use (r5_loader.cpp); 0 = off. Only a
//	cold driver cache comes near it: the full-screen passes alone cost about 2.4 s of compile there, and
//	whatever the budget cuts off compiles on the render thread at first use instead.
extern int r__vk_prewarm_ms;
//	Minimum cap in MB on decoded DDS payloads held in system memory before first bind; the cap is a quarter of
//	physical RAM when that is larger (vkSH_Texture.cpp). 0 = no cap.
extern int r__vk_ram_payload_mb;
//	1 packs shadowed spot lights into one shadow-map atlas per pass, as R4 does; 0 renders one light per pass.
//	Read once per frame.
extern int r__vk_spot_atlas_pack;
//	rt_Depth rests in a read-only depth layout between scopes: 0 off, 1 on (default), 2 audit only (renders as
//	0 and, with -vkdebug, logs every pass/shader that would write depth in a read-only scope). Read when the
//	render targets are created, so a change needs a restart. Troubleshooting a depth problem on R5: compare
//	0 and 1 at the same spot, then run 2 with -vkdebug and 1 with -vkvalidate; the log lines to look for
//	start with "VK depth_ro:" (VK_RenderScope::LogDepthRoWrite, UpgradeDepthToWrite, NoteDepthRoCensus).
extern int r__vk_depth_ro;
