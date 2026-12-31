# Vulkan renderer (R5) add-on changelog

Each release is named after the xray-monolith release it is built on. A `.N` suffix is a rebuild against the same xray-monolith release.

## 2026.12.31-vk.1

This release of the R5 Vulkan renderer is built on xray-monolith 2026.12.31. Install that release first, then this one on top of it. Compared with the last full release, `2026.12.21-vk.2`, it fixes crashes with tessellation on and when the game closes. It also removes several causes of short freezes during play and uses less system memory, but more video memory. It adds the volumetric light that campfires, muzzle flashes, and explosions were missing. Changes in xray-monolith itself are listed in the release notes of [2026.12.26](https://github.com/themrdemonized/xray-monolith/releases/tag/2026.12.26) and [2026.12.31](https://github.com/themrdemonized/xray-monolith/releases/tag/2026.12.31).

This release needs the same shader mod versions as xray-monolith itself. With grass shaders that were not updated for the grass instancing of xray-monolith, grass is missing. See "Grass shaders" below.

### Grass shaders

Grass shaders receive the blades from the engine in one of two formats. xray-monolith changed the format when it added grass instancing in 2026.12.19, and [its readme](https://github.com/themrdemonized/xray-monolith#readme) asks for updated grass shaders since then. The DX11 renderer supports only the newer format. The Vulkan renderer supported both until this release and now supports only the newer one. Grass with a shader for the older format is not drawn, and the log names the shader in a line that starts with `[DETAILS] grass shader`.

- Affected: Enhanced Shaders, and Screen Space Shaders from 15 to 24 Hotfix 1, unless the optional `EX - Grass Instancing` folder of 24 is installed. Atmospherics 2.69 for Screen Space Shaders 24 without a hotfix is affected too.
- Not affected: Screen Space Shaders 24 Hotfix 2, Atmospherics 2.69 with Hotfix 1 or 2, and stock Anomaly with the shaders that xray-monolith 2026.12.31 installs.

If several of these mods are installed, the one that wins in the load order decides. GAMMA's own mod list, as of mid-December 2026, uses affected shaders, so its grass is not drawn until the shader mods are updated.

New grass now appears at once instead of fading in, as on DX11.

### Performance

Frame rates may differ from the last release, because xray-monolith 2026.12.26 by default no longer avoids Intel's E-cores or keeps to the X3D cores on AMD processors. `-cpu_affinity` in `commandline.txt` restores the old behavior.

Several events during play could hold up a single frame for about 10 to 100 ms. The times below were measured on one PC with an RX 6950 XT and an NVMe drive.

- Textures: the renderer takes video memory from the driver in blocks. When the blocks for textures were full, it requested another 256 MB, and a frame could wait 10 to 15 ms for it. The renderer now requests 32 MB at a time, which takes about 2 to 3 ms but happens more often.
- Item icons: the renderer opened the file of every new icon while the frame waited. With 16 to 35 new icons in one frame, for example in an inventory, this took 14 to 27 ms. An icon, like most interface pictures, is now drawn once it has loaded, which can be a few frames later.
- New models: when a model was created during play, the game waited until its shader pipelines were built. The longest wait measured was 107 ms. The pipelines are now built in the background, and the game waits only if a model is drawn before they are ready.
- Model textures: the textures of a model were moved to video memory in the frame that first showed it. A character with a weapon that has 4K textures took 31 to 40 ms in one frame and 16 to 20 ms in the next. For a model created after the level has loaded, this work is now done in the background when the model is created.
- Scopes with a second view: with an upscaler and sharpening on, the first aim through such a scope made one frame take 57 ms longer. The shader pipeline that this frame needs is now built while the level loads.
- Sounds: the game reads the file of a playing sound in small parts, and a frame could wait about 9 ms for a drive that had gone idle. The whole file is now read in the background when the sound starts.

The first use of a sound can still hold up a frame. The launch parameter `-prefetch_sounds`, which is part of xray-monolith, avoids most of these waits. It reads the length and settings of all sounds at startup, which took about 1 s for the 36,000 sounds of a GAMMA install.

Three other changes affect ordinary frames:

- Detail with an upscaler: the renderer decides by size on the screen which grass and distant objects to draw, and how detailed they are. With FSR or DLSS, it used the output resolution, and now uses the resolution that the game renders at, as on DX11. Grass is slightly thinner, distant objects are simplified or dropped earlier, and surfaces change to their simpler shader closer to the camera. In one view of the Marsh at 2560x1440 with FSR at Quality, a frame took 7.1 ms instead of 7.6 ms. Nothing changes without an upscaler.
- Grass: with `r2_mt` on (the default), new grass is unpacked while the game updates, so the frame rarely waits for it. This uses the camera position of the previous frame, so grass at the far edge, or all grass after a teleport, can appear one frame later. Sorting the grass is also faster. With the same amount of grass, a frame on the Marsh took 0.23 ms less on the render thread. Copying the grass for the graphics card took 0.8 ms of worker thread time per frame instead of 3.8 ms. This leaves more of the processor for the rest of the game.
- Position pass: with Screen Space Shaders, a pass that prepares position and heat data for night vision, heat vision, and 3D scopes ran in every frame. It now runs only while something uses its result. Skipping it saves 0.31 ms of GPU time per frame at 2560x1440 on an RX 6950 XT.

### Memory

- Sky pictures: every sky that the weather files name was kept in system memory, which took 3.6 GB on the Marsh in GAMMA. A sky is now loaded when the weather first needs it, and the old sky stays until the new one is ready.
- Model textures: the textures of a model created after the level has loaded now go to video memory when the model is created. In the same place on the Marsh, textures waiting in system memory fell from 8.4 GB to 3.3 GB together with the change for the sky. Video memory use rose from 3.5 GB to 6.1 GB. The early step stops while video memory use is above three quarters of what the renderer allows itself, and the remaining textures are moved at their first use, as before. `r__vk_prewarm_ms 0` turns it off. It also turns off the building of shader pipelines in advance, both for new models and while a level loads.
- Grass blades that were rejected, for example on steep ground, stayed in memory until the level was unloaded, so memory use grew while the player moved. These blades are no longer created.
- The renderer now reserves 384 MB of system memory at startup for uploads to the graphics card.

### Tessellation

Tessellation adds geometric detail to models on the GPU. In stock Anomaly, it is on the first time a new install is started and in the High and Extreme presets.

With tessellation on, the game could crash to the desktop, for example when lamps came into view on entering Sidorovich's bunker in a new game. After drawing a tessellated model, the renderer left the tessellation shaders of that model active. A later pass then built an invalid shader pipeline with them, and AMD's driver crashed while compiling it. Such passes now switch those shaders off first. The crash was reported on an RX 9070 XT with AMD driver 26.12.1 and no longer occurs for that player.

### Crashes when the game closes

The game could crash while closing, after the settings had been saved. This happened after a session with a screen effect that uses a color map, such as a radiation field, or after the game had faded out a distant doorway. The renderer kept textures and a shader of these effects until the end of the process and then could not free them. It now frees them when it shuts down.

### Lighting and shadows

On Vulkan, campfires, muzzle flashes, and explosions had no volumetric light, which is the glow in the air around a light. They also lit nothing in a direction where no object cast a shadow. Both are fixed when `r2_volumetric_lights` is on and the first value of `ssfx_volumetric` is above 0, which is the default. The Minimum and Low presets switch `r2_volumetric_lights` off.

- With the min/max shadow map on, sun shadows and sun shafts could be wrong in places, because they read a map that did not match them. With Screen Space Shaders, this affected the sun shadows near the player, and the shafts with `r2_sunshafts_mode` set to `volumetric` or `combined`. With `r2_sun_quality` at `st_opt_ultra` or `st_opt_extreme`, it affected the distant sun shadows. The default, `r3_minmax_sm autodetect`, can turn the map on with an AMD or NVIDIA card at `r2_sunshafts_quality` `st_opt_medium` or higher. With an AMD card, it can also do so at ultra or extreme sun quality.
- A lamp hanging in a doorway, within about 10 cm of the opening, could lose the shadows cast from the room beyond. It now keeps them.
- A distant doorway that the game fades out could get its tint twice. It now gets it once.
- With `r2_lights_details` on (it is off by default), a lamp with volumetric light now casts grass shadows only if something else in its reach casts a shadow, as on DX11.

### Scopes with a second view

Some scopes render the scene a second time for the lens. In GAMMA, the most likely example is the AS VAL with a PKA sight. Most GAMMA scopes and all stock scopes do not work this way and are unaffected.

- Main view: while the player aimed through such a scope, the renderer calculated motion in the main view from the scope's camera. TAA, FSR, DLSS, and the motion blur in Screen Space Shaders received wrong data, even when the player stood still. The renderer now uses the main view's own previous frame. DX11 still works the old way, so the two renderers can look different.
- Blur in the lens: the change of zoom between the main view and the scope counted as motion, so the lens could be blurred while the player stood still. The lens is no longer motion blurred, neither by Screen Space Shaders nor by `r2_mblur_enabled`. DX11 still applies the Screen Space Shaders blur there. The main view keeps its motion blur while aiming.
- Trembling: with TAA on and no upscaler, the picture in the lens no longer trembles by a fraction of a pixel.

### Menus, save pictures, and screenshots

- After the player left a level for the main menu, pictures that had not been shown before stayed empty until the next level was loaded. This was most visible on the settings pages of mods with their own banners. The main menu now loads them.
- If a save's picture had been viewed in the Load menu and the save was then overwritten, the menu could go on showing the old picture. It now shows the new one.
- `save <name>` typed in the console, with no menu open, no longer puts the console into the save picture.
- At some screen sizes, including widths of 1920 and 3840, creating a save picture no longer writes a few bytes past the end of a memory block.
- A screenshot file that cannot be opened is now logged as a failure. It was previously logged as saved.

### Depth clipping

`r3_depth_clip` controls whether surfaces very close to the camera are cut away. xray-monolith 2026.12.26 introduced it for the DX renderers, and it now works on Vulkan. The default, `1`, cuts them away. `0` draws them, which helps with the new camera collision modes (`g_actor_camera_collision_mode`). Changing the value can cause a short stutter.

### Race conditions

Four race conditions have been fixed. Two were between the frame being drawn and scripts, which can create or remove lights and take screenshots. The third was in the grass rebuild, when the window is resized after a change of grass density, height, or distance without `vid_restart`. Each of these three could crash the game. The fourth could leave a texture missing if it was requested while being freed.

### Other fixes and changes

- Distant helicopters, cars, and crows disappeared at half the view distance, or at 100 m if that is farther. This distance is set by `r4_full_detail_distance_scale`. They are now drawn beyond it.
- A screen effect with a color map, such as radiation, could darken the picture for a moment while its map was loading. It now starts when the map is ready.
- Grass and trees could stay bent where a character had stood after `ssfx_grass_interactive` was set to fewer characters. They now straighten.
- xray-monolith 2026.12.31 lets the DX11 renderer draw on several threads. The Vulkan renderer does not use this yet, and the new `r2_mt_*` options do not appear in its menu. If a DX11 executable saved `user.ltx`, the Vulkan executables log `Unknown command` for these options and save the file without them.
- `r__vk_spot_atlas_pack` and `r__vk_depth_ro` are removed. Both were switches for testing. If they are in `user.ltx`, the log shows `Unknown command` for them until the settings are saved again.
- The picture no longer shakes when TAA cannot be set up, for example because of a mismatched shader mod.
- With several mod setups sharing one `appdata` folder, the clean-up of old shaders could delete ones that another setup still used, and they had to be compiled again. The clean-up now counts a shader's age from its last use.
- With Screen Space Shaders, night vision could show a wrong distance for the sky for about 20 frames after `vid_restart`. After a level load, it read position data that was mixed with data from the previous level. Both are fixed.
- `r3_dynamic_wet_surfaces_sm_res` now takes effect without `vid_restart`.
- The renderer notices sooner when another program takes video memory.

### Known issues

- The game can crash when the renderer rebuilds its render targets during play, for example when the window is resized. The crash depends on timing and has been seen once, with a wrongly installed shader mod.
- "Grass instancing maximum buffer size" (`r2_detail_instancing_buffer_size`), an option added in xray-monolith 2026.12.26, has no effect on Vulkan. The launch parameters `-r4_texture_budget` and `-r4_stream_sky`, added in 2026.12.31, are for DX11 only. The Vulkan renderer loads sky pictures on demand without a parameter.
- In one room, surfaces lit by a lamp were 1 to 4% darker than on DX11.
- With ReShade 6.8 or newer and the compatibility add-on enabled, each active effect is compiled twice. No effects are shown during compilation, which happens after effects are loaded or reloaded, after `vid_restart` or a resolution change, and the first time another effect is switched on. Effects also cannot detect the screen's color space.
- Some mod shaders are refused (no stock or GAMMA shader is). These are shaders with a texture array followed by a resource without its own `register`, which DX11 accepts, and shaders with a constant buffer over 64 KiB. An affected pixel shader draws nothing; other shader types can close the game.

### Profiled executables

The `_profiled` executables record more in a Tracy capture, including the main settings and the console commands entered. Command arguments are left out, except for `mark` and some renderer, thread, and field of view settings. File opens of 0.5 ms or more and slow script updates now name the file or game object. A new draw timer is off by default because it slows the code that it measures; `r__vk_draw_timer 1` turns it on. Some plots and zones have changed, so new captures should not be compared with older ones.

A capture contains the Windows user name, the computer name, and source file paths, plus the names of other running programs if the game ran as administrator. Consider this before sharing one.

### For mod authors

- `level.take_screenshot` no longer loses the blue channel in DXT5 and BC7 pictures, and a side of 1 pixel no longer stops the game. DXT1, DXT5, and BC7 sizes are now rounded down to a multiple of 4, and a size that is too small logs an error. Pictures requested as BC7 are saved as DXT5. The file is now always written at the end of the frame, as on DX11, so it does not exist yet when the call returns. A screenshot that overwrites a file which the game has already shown now replaces the old picture in the game.
- `part_export` and `part_import` now work only from the main menu, as on DX11. With a level loaded, they could crash the game. `part_import` no longer saves an empty `particles.xr` when there are no loose particle files.
- `vid_restart` now picks up shader headers that were edited while the game was running.
- With tessellation on, level meshes with detail levels and a tessellated material could cast wrong shadows, because their shadow pass read positions only. It now reads the full vertex data. This affects level mods that tessellate their materials.
- Shader Bus: most object mask pipelines are now built while the level loads instead of at the first draw. A 3D scope lens now sets its bit in the HUD mask. Two compute passes that use one buffer as `RWBuffer<uint>` and `RWBuffer<uint4>` can no longer receive each other's view of it.
- With Screen Space Shaders, the position pass now stops while nothing reads `$user$upscaled_pos` or `$user$upscaled_heat`. A mod shader that samples one of them starts it again, but can read an old picture for one frame.
- In the Performance window and the `VK gpu:` log line, `vspot` now covers only the volumetric light cones of point lights and spotlights. Their blur is `vblur`, and the final combine is `vcomb`.
- Grass vertex shaders must read their blades from `detail_buffer`, as in `deffer_detail_w_flat.vs` and `deffer_detail_s_flat.vs`. Shaders that do not declare `detail_buffer`, such as those that read the constant `array`, are skipped.
- `USE_MINMAX_SM` is no longer defined for every shader, as on DX11. The shaders that need it define it themselves.
- `stat_memory` and `stat_textures` no longer count textures that have been freed.

### Needs testing

Please try these and report the results. The first six matter most.

1. Tessellation: enter `r4_enable_tessellation on` in the console, quit through the main menu, and start the game again. Begin a new game and enter Sidorovich's bunker. Report any crash. If you use a level mod with tessellated materials, check its shadows too.
2. Grass: check that it is drawn, and look at it near and far, in shadow, and while walking through it. If it is missing, report the names and versions of the shader mods and the line with `[DETAILS]` from the log.
3. Closing the game: walk through a radiation field, then quit through the main menu. Then look for a new `.mdmp` file in `bin\logs`, or in `overwrite\bin\logs` of Mod Organizer, and report it. The log looks normal even if the game crashed while closing.
4. Video memory: on a card with 8 GB or less, play for an hour over several levels. Report stutter, blurry or missing textures, and the frame rate at the start and at the end.
5. Short freezes: play for 30 minutes with your usual settings. Enter areas that you have not visited in the session, and open the inventory, stashes, and traders with new items. Report each freeze, what happened at that moment, and whether the last release did the same.
6. Pictures in menus: check the icons in the inventory, stashes, traders, and PDA. Then leave a level for the main menu and open the settings pages of your mods. Report pictures that are missing, have the wrong size, or appear late.
7. Sky: watch several weather changes, an emission, and a psi-storm. Report a black or wrong sky, a visible jump, and a sky that stops changing.
8. Fires and gunfire at night: compare campfires, muzzle flashes, and explosions with DX11. Look for a glow that flickers or is too strong. Note the frame rate with `r2_volumetric_lights` on and off.
9. Sun shadows and shafts: with Screen Space Shaders, a low sun, and `r2_sunshafts_mode combined`, compare `r3_minmax_sm on` and `off` in the same place. Enter `vid_restart` after each change. Look at near shadows, far shadows, and the shafts. Report a difference. Then restore `r2_sunshafts_mode` and enter `r3_minmax_sm autodetect`.
10. Save pictures: save, view the picture in the Load menu, go back, turn around, overwrite the save, and view it again. Then close the menu, enter `save test` in the console, and check that the console is not in the picture.
11. A long session: play for an hour or more with many quicksaves and loads, several level changes, and some alt-tabbing. Watch the far edge of the grass while moving. Change the grass density, then resize or minimize the window and return. Report crashes, missing textures, and any difference in frame rate from the last release.
12. Scopes: in GAMMA, aim through an AS VAL with a PKA sight. Stand still, turn, and walk, with TAA, with an upscaler, and with motion blur on and off. Report shimmer, smearing, or blur around the lens, blur or trembling inside it, and a freeze at the first look through it.
13. Night vision and heat vision: with Screen Space Shaders, switch each on and off several times, also right after loading a save and after `vid_restart`. Report an old, smeared, or wrong picture.
14. Sound: listen during a firefight and right after loading a save. Report crackling and sounds that are missing or cut off.
15. Indoor lamps: look for missing shadows from lamps in doorways and in rooms with several lamps. Look for distant doorways that look too dark. Look for shadows of moving people and doors that are cut off or lag behind. With `r2_lights_details on`, check grass shadows near lamps. In a lamp-lit room, take a DX11 and a Vulkan screenshot from the same save with the upscaler off, and send both.
16. Blood and bullet marks: check them on moving NPCs and corpses. xray-monolith 2026.12.26 changed how they are drawn.
17. Camera near walls: set `g_actor_camera_collision_mode 2`, push the view into a wall, and compare `r3_depth_clip 0` with `1`.
18. NVIDIA and OptiScaler: try DLSS and Reflex. If frames stutter or freeze, start with `-vksyncpresent` and report whether that helps. If you use OptiScaler, install it as `winmm.dll` and report whether it loads and works.
19. Mods: if you use or make mods that call `level.take_screenshot` or use Shader Bus object masks, check that their pictures and highlights still work.

With every report, include `appdata\logs\xray_<your user name>.log` from the run that showed the problem. The next start overwrites this file, so copy it first. State your graphics card, driver, upscaler and its setting, and whether you run GAMMA or stock Anomaly. Add a screenshot or video for a picture fault. For a crash, add the newest `.mdmp` file, if there is one. It is in the same folder, or in `bin\logs` if the game crashed while closing.

## 2026.12.21-vk.2

The first launch after updating compiles the shader cache again, so expect longer loading and some stutter at first. Shaders you used recently are rebuilt in the background once a level has loaded.

### New

- FSR 4 as an option. Type `r__vk_fsr_version 4` in the console while FSR is the selected upscaler; `3` switches back and stays the default. It needs a Radeon RX 6000 or newer (or a Ryzen APU that AMD's library supports) and falls back to FSR 3 elsewhere. In a test program on an RX 6950 XT at 1440p it took about 3.3 ms more per frame than FSR 3 at quality, so check your frame rate before you keep it.
- On discrete Radeon RX 6000 cards, FSR 4 runs 13 of its shaders in waves of 64. On an RX 6950 XT this saved about 1.25 ms per frame at quality in the test program, with the same picture. The gain depends on your card. `r__vk_fsr_wave64 0` switches it off.
- `r__vk_low_latency`, on by default, waits for the graphics card before reading your input. In one run at 23 fps on an RX 6950 XT, input to finished frame fell from about 114 to 87 ms at the same frame times. Where processor and card are about equally busy it can cost some frame rate, depending on your hardware. `0` switches it off.
- `r__vk_detail_async`, on by default, has worker threads write the grass while the main thread carries on. With about a million blades, far more than usual, the main thread had 6 to 7 ms less work per frame; frame rate didn't change where the card was the limit. `0` switches it off.
- `r__vk_ui_async`, on by default: the HUD and menus draw on while a UI texture loads, so an icon or overlay can appear a few frames late. It shortens the stall when you first open the inventory; how much depends on your hardware. It helps with loose texture files from mods; the base game's own UI textures, videos, animations and PNGs are still waited for. `0` waits as before.
- `r__vk_fsr_debug_view 1` draws FSR's own debug view over the picture, for bug reports. It isn't saved.
- For script authors: `render_get_graphics_api()` returns `"vulkan"` on these exes. The current xray-monolith DX exes and earlier VK builds don't have the function, so check that it exists first.

### Fixed: Anomaly's stock shaders

Installs with Screen Space Shaders (GAMMA, for example) weren't affected by these.

- There was no direct sunlight, and lamps, flashlights and campfires lit nothing.
- With motion blur off, which is Anomaly's default, bloom, colour grading, anti-aliasing, depth of field and full-screen effects (hits, radiation, night vision) were missing.
- HBAO did nothing when switched on.
- The visible beams under lamps had no moving, dusty grain and were dimmer than on DX11. This one hasn't been seen in the game yet.

### Fixed: particles and puddles

Seen with Glossy Puddles 3.5.1 and confirmed in the game on an RX 6950 XT.

- Leaves, scum and algae were drawn in the wrong pass, so they lost their colour and disturbed the lighting around them. Every mod's particles are now drawn in the pass their shader asks for, as on DX11.
- Leaves in a dust devil turned into long, thin shards.
- Some puddles filled with horizontal bands at certain angles.
- Puddle reflections were missing part of the sky light and shadowing they have on DX11. The difference is small.

### Fixed: lighting and weather

- With Screen Space Shaders or Atmospherics, fog, the horizon and distant water reflections changed colour as you turned, under skies that ship without mip levels.
- Lamp light on resting items and seated characters now follows DX11. With some shader mods, auto-exposure, the blur behind reloading and the inventory, and the softness of point light shadows follow it too.
- Lamps, flashlights and campfires had no effect on self-lit surfaces.
- With Screen Space Shaders, lights outside the view took screen-space shadow slots from lamps you could see.
- SSFX bloom ignored the weather presets with `ssfx_bloom_use_presets` on.
- The dither of volumetric light did nothing with Screen Space Shaders.
- With the first value of `ssfx_volumetric` at 0, changing its intensity didn't reach lamps already loaded.
- Volumetric smoke: the colour moves with the smoke, and lamps that are switched off no longer light it.
- On Radeon RX 7000 and RX 9000 cards and Ryzen processors with Radeon 700M or 800M graphics, AMD's Vulkan driver can make a shader read one of its built-in tables from the wrong place. With Atmospherics 2.69 Hotfix 1, one RX 9070 XT showed flickering black patches on the ground and tree trunks. The renderer now lays those tables out so the driver doesn't mix them up, and the tester with that card reports the patches gone.

### Fixed: characters, HUD and screen effects

- Blood and bullet marks show on characters.
- With an upscaler and Screen Space Shaders, the blur behind reloading, the inventory and the PDA turned weaker and grainy past a straight line across the screen. At 1440p this happened at quality, balanced and ultra performance.
- With Beef's NVG (part of GAMMA), night vision got a plain blur in place of its own depth blur and light glow. It now works as on DX11, so it looks different.
- Brightness jumped slightly when a screen effect started or ended.
- The radiation effect darkened the screen instead of tinting it grey.
- Smoke and fire volumes, water, distortion and blended HUD parts are drawn in DX11's order; smoke no longer covers glass in front of it.
- UI textures keep their full size when video memory runs low; icons could shift or crop.
- With Screen Space Shaders, rough sky reflections were too sharp with an upscaler or a negative `r__tf_mipbias`, and blurred water reflections had a dark edge.
- Video textures could show garbage before their first frame.

### Fixed: frame cap and menus

- With `r__framelimit`, on the pause screen and in the menu, one processor core was kept at 100%. In one test at a cap of 60 the main thread fell from 99% to 60% of a core; frame times were a little less even.
- The menu and pause cap use the refresh rate of the monitor the game is on.

### Fixed: differences from DX11

- The main and pause menus were slightly blurred.
- Water streaks on wet walls and the lens of 2D shader scopes were blocky.
- Without Screen Space Shaders, a scope view used the main view's blur, for example in depth of field.
- With some water shaders, distant waves had no mip levels.
- Lights on your weapon or hands lit smoke and cast contact shadows from the wrong place.

### Fixed: ReShade

- Effects no longer flicker with the ReShade compatibility add-on ticked. They are drawn under the HUD and inventory, and not in the main menu, as on DX11.
- The add-on also works with the standard ReShade download, which had refused it since 6.7. It needs ReShade 6.4 or newer.
- With the compatibility add-on ticked, depth effects were handed the scene depth in the wrong state. At a render scale of 50% or lower, also set the depth add-on to "Multiples of resolution", or effects may only see the depth of your hands and weapon.

### Fixed: everything else

- Changing `r__tf_mipbias` or the upscaler during a session could leave some passes using a sampler that no longer existed.
- Fullscreen changed the mode of the primary monitor when the game ran on another one.
- `demo_record` screenshots, level maps and cubemaps captured the wrong frame, and `level.take_screenshot` left out the mip chain of uncompressed files.
- Very large textures could stay at low resolution and hold up others.
- The game could crash, rarely, while models, animations and textures loaded in the background.
- `r__hom_dynamic`, `rs_render_statics` and `r2_exp_donttest_shad` were ignored.
- The pipeline cache was rebuilt at every launch when OptiScaler reported another card.
- Mod shaders: matrix `atan2`, vertex semantics in any letter case and unused `bus_` uniforms work as on DX11, and every element of a resource array is now bound. Particle shaders that glow keep their glow. A mod's min/max sun shaft shader (`r3_minmax_sm`) is now used; it never loaded before.
- Icons of single-bone models were drawn wrong in mods that show item icons in 3D.

### Less work per frame and at load

How much you gain depends on your hardware.

- With Screen Space Shaders, volumetric light cones are drawn at reduced resolution, as on DX11.
- Lamps that cast shadows are skipped while hidden, including those with a light cone. One that comes back into view can appear up to two frames late.
- Moving lights draw their shadows in batches.
- A resize or `vid_restart` keeps the compiled pipelines. More of them are built while a level loads instead of when first seen.

### Changed

- The download is split into four zips. Most players need only the first one. The `_profiled` zip has the exes for Tracy captures and goes over the main zip; `_pdb` and `_profiled_pdb` have the debug symbols.
- The light of lamps and campfires beyond about half the view distance (never less than 100 m) is no longer drawn, as on DX11. `r4_full_detail_distance_scale` sets the share (default 0.5); 1 removes the limit.
- The `r__vk_*` settings are saved in `appdata\user_r5.ltx`, because the DX exes drop them from `user.ltx`. All `-ltx` profiles share it. Delete that file too if you uninstall.
- The border between wet and dry ground under a roof now follows DX11.
- `-sunfilter` is ignored. These exes have no filtered sun pass, and the switch broke sun lighting.
- If the shadow map a light needs can't be created, the game closes with a message.
- The log names the FSR version and library in use when FSR is selected, and says when `OptiScaler.ini` is beside the exe.

### Known issues

- The game can crash when the renderer has to rebuild its render targets during play, for example when the game window is resized. It takes unlucky timing and has been seen once, with a wrongly installed shader mod.
- With ReShade 6.8 or newer and the compatibility add-on ticked, each effect you have switched on is compiled twice. No effects show while that runs: after loading or reloading effects, after `vid_restart` or a resolution change, and the first time you switch on another effect. Effects also can't tell the screen's colour space.
- DLSS and Reflex haven't been tested on an NVIDIA card, and nobody has confirmed that OptiScaler works. On NVIDIA cards, frames are now presented from a separate thread; if that causes trouble, start with `-vksyncpresent`.
- Mod shaders: a texture array followed by a resource without its own `register` is refused, though DX11 accepts it, and so is a uniform block over 64 KiB. A pixel shader isn't drawn; other shader types can close the game. No stock or GAMMA shader declares one.

### For testers

Most of this was tested on one PC with a Radeon RX 6950 XT, so results from other cards and setups help most. These checks are still open:

- **Light beams under lamps, without Screen Space Shaders:** enter `r2_volumetric_lights on` in the console, find a lamp with a visible beam at night and look at it from the side. The grain and the brightness should match DX11. GAMMA isn't affected by this fix.
- **Rooms lit by lamps:** compare Vulkan with DX11 from the same save, with the camera still and ReShade effects off. In one room, surfaces lit by a lamp were 1 to 4% darker on Vulkan, and we don't know why yet. Take one pair with the upscaler off on both. If you use FSR, take another with it on and `r__vk_fsr_version 3` on Vulkan, because DX11 uses FSR 3.
- **Stock Anomaly** (no shader mods): sun, shadows, lamps and bloom at noon; a flashlight, a campfire, the red flash when hit, and night vision at night.
- Particles from any mod: does anything look different from DX11?
- Open the inventory for the first time after a start, and aim through a 2D scope for the first time. Look for stalls, missing overlays and icons of the wrong size.
- With no frame cap, compare `r__vk_low_latency 1` and `0` while aiming through a 3D scope, and again while walking. Does either one feel slower or less even?
- Compare `r__vk_detail_async 1` and `0` while moving. Look for flicker and gaps in the grass.
- ReShade with the compatibility add-on ticked: which ReShade version do you use, and how long are effects missing after loading a save, after `vid_restart` and after a level change?
- FSR 4: compare frame rate, brightness, foliage, a 3D scope and rain with FSR 3. On HDR10, check that highlights aren't clipped. On RX 6000, also compare `r__vk_fsr_wave64 1` and `0` while moving.
- Sun bounce (RX 7000, RX 9000, Ryzen graphics): with Atmospherics, is there still a white flicker in the shadow near lamps? Attach the log; it should say `padded a small constant table in 'combine_1'`.
- Puddles: tell us if reflections flicker, and send a screenshot with `r__vk_fsr_debug_view 1`.
- Reload, open the inventory and open the PDA with an upscaler at quality and at balanced; the blur should cover the whole screen. Then try night vision at quality.
- Do any lamps pop in late at doorways or on fast turns, or lose their light while still in plain view? Does fog or the horizon still change colour as you turn?
- Shoot an NPC and look for blood and bullet marks, then watch a bloodsucker with marks on it go invisible.
- On an NVIDIA card, try DLSS and Reflex, and start with `-vksyncpresent` if frames stutter or freeze.
- Install OptiScaler as `winmm.dll`, not `dxgi.dll`, and tell us whether it loads at all.
- Try fullscreen on a second monitor and `demo_record` screenshots.

For a report, attach `appdata\logs\xray_<your user name>.log` from that run, and name your card, driver, upscaler and setting, and whether you run GAMMA or stock Anomaly. If you can repeat the problem, a log from a run started with `-vkdebug -vkvalidate` helps most. That needs the validation layer from the Vulkan SDK and lowers the frame rate.

## 2026.12.21-vk.1

- Fixed: the options menu hid most video settings on the VK exes. Mod scripts only show those settings for renderers they know (DX8 to DX11), and the VK exes reported a renderer name they didn't recognise. Scripts now see the same renderer as on DX11, and the renderer list still reads "Vulkan (Enhanced)". The `renderer` line in `user.ltx` is now `renderer_r4` for both the DX11 and VK exes.
- The PDB zip puts the PDBs in `bin\`, so it extracts over an install like the exe zip.

## 2026.12.21-vk

- First release: the Vulkan renderer for xray-monolith 2026.12.21, in four exes (AVX or not, Tracy profiler or not).
