# Vulkan renderer (R5) add-on changelog

Each release is named after the xray-monolith release it is built on. A `.N` suffix is a rebuild against the same xray-monolith release.

## 2026.12.31-vk.2

Changes since `2026.12.31-vk.1`:

* The Vulkan shader cache is rebuilt once on the first start
* Performance:
  * After a renderer update or shader mod change, recorded shaders are rebuilt during the level load on up to 8 threads. Loading one save took 15.5 s instead of 26.4 s on an 8-core CPU (about 2 s from the driver's pipeline cache)
  * Waits for texture loads sleep instead of spinning
* Fixes:
  * Fixed a possible hang while a loader thread publishes a texture
  * Fixed use of a texture that is being deleted
  * Fixed a thread race in the texture load retry delay
  * Fixed residency reading files from disk while holding its lock
  * Fixed layout failures from low memory never being retried, and WIC out-of-memory failures marking PNG textures unloadable
  * Fixed out-of-range shader or visual IDs reading past an array
  * Fixed the rain gloss pass reading the image that it writes
  * Fixed a failed color grading target being retried every frame
  * Fixed a division by zero when `r2_ssa_lod_a` equals `r2_ssa_lod_b`, and a negative range when `r2_ssa_lod_a` is smaller
  * Fixed a broken DDS file being read twice
  * Fixed grass texture demand using old distances and undrawn passes
  * Fixed the log repeating every frame when samplers cannot be created
  * Fixed the scope mismatch warning repeating after 16 shaders
  * Fixed model warm-up starting a texture load before checking the stop flag
  * Fixed the flora LOD vertex statistic
  * Fixed a light texture being released while the light is drawn, when a script changes it
  * Fixed the old window size staying in use after the window surface cannot be recreated
  * Fixed failed uploads reporting success after 64 failed batches
  * Fixed the GPU timings log and overlay showing totals as current counts
* A failed dynamic buffer allocation now names the buffer and its size
* Profiled executables restore early static diagnostics under Tracy

### Known issues

* Resizing the window during play can crash the game in rare cases
* `r2_detail_instancing_buffer_size` has no effect

### Needs testing

* Cold shader cache loading after updating, including CPUs with four threads or fewer
* Rain with glossy surfaces and reflections
* Cards with 8 GB of video memory or less
* Stock Anomaly without mods, and a first start with default settings
* Starting `AnomalyVKAVX.exe`

Attach `appdata\logs\xray_<your user name>.log` to reports, and the newest `.mdmp` file from `appdata\logs` or `bin\logs` after a crash.

## 2026.12.31-vk.1

Changes since the last full release, `2026.12.21-vk.2`:

* Updated to xray-monolith 2026.12.31
* Grass uses the same instancing as DX11. Grass shaders without instancing support are no longer drawn
* Performance:
  * Fewer and shorter freezes when new textures, item icons, and models first appear
  * Fixed a freeze at the first aim through a scope with a second view
  * Sound files are read in the background when a sound starts
  * With an upscaler, small and distant detail is culled at the render resolution, as on DX11
  * Grass takes less CPU time
  * The Screen Space Shaders position pass runs only while something uses it
  * Sky textures are loaded on demand, which saves 3.6 GB of RAM in GAMMA
  * Model textures are moved to video memory early, which uses more video memory
* Crashes:
  * Fixed a crash with tessellation on AMD cards, for example in Sidorovich's bunker
  * Fixed a crash when closing the game
  * Fixed rare crashes when scripts change lights or take screenshots
* Lighting:
  * Added the missing volumetric light of campfires, muzzle flashes, and explosions
  * Fixed wrong sun shadows and sun shafts with `r3_minmax_sm` on
  * Fixed missing shadows from lamps in doorways
* Scopes with a second view: fixed blur and shaking in the lens, and wrong motion data in the main view
* Fixed distant helicopters, cars, and crows disappearing
* Fixed a dark flash when a radiation or similar screen effect starts
* Fixed missing pictures in the main menu after leaving a level
* Fixed old or wrong save pictures
* Fixed night vision showing wrong distances after `vid_restart` and level loads
* `r3_depth_clip` works on Vulkan
* Removed `r__vk_spot_atlas_pack` and `r__vk_depth_ro`
* Modding:
  * `level.take_screenshot`: fixed colors in DXT5 and BC7 pictures. The file is written at the end of the frame
  * `part_export` and `part_import` work only from the main menu, as on DX11
  * `vid_restart` picks up edited shader headers
  * Shader Bus: 3D scope lenses set their bit in the HUD mask
* Profiled executables record more data. Do not compare new captures with older ones

### Known issues

* Resizing the window during play can crash the game in rare cases
* `r2_detail_instancing_buffer_size` has no effect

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
