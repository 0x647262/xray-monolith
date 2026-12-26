# Vulkan renderer (R5) add-on changelog

Each release is named after the xray-monolith release it is built on. A `.N` suffix is a rebuild against the same xray-monolith release.

## 2026.12.26-vk.1

Built on xray-monolith 2026.12.26, so install that release first. Its own changes are in [its release notes](https://github.com/themrdemonized/xray-monolith/releases/tag/2026.12.26).

### Fixed: crash with tessellation

- With tessellation on, the game could crash to desktop when lamps came into view, for example on entering Sidorovich's bunker in a new game. It was reported on an RX 9070 XT with AMD driver 26.12.1, and that player no longer gets the crash with the fix. In stock Anomaly, tessellation is on the first time you start a new install and in the High and Extreme presets.

### Fixed: lights and shadows

- Campfires, muzzle flashes and explosions had no volumetric light (the glow in the air around them), unlike on DX11. They also lit nothing in a direction where no object cast a shadow. Both need `r2_volumetric_lights` on, which the Minimum and Low presets switch off, and the first value of `ssfx_volumetric` above 0, the default.
- A lamp hanging in a doorway, within about 10 cm of the opening, could lose the shadows cast from the room beyond.
- A distant doorway that the game fades out could get its tint twice.

### Fixed: save pictures and screenshots

- If you looked at a save's picture in the Load menu and then overwrote that save, the menu could go on showing the old picture.
- `save <name>` typed in the console, with no menu open, put the console into the save picture.
- A screenshot file that couldn't be opened was still logged as saved. The log now says that it failed.
- At some screen sizes, 1920 and 3840 wide among them, making a save picture wrote a few bytes past the end of a memory block.

### Fixed: scopes with their own view

A few scopes draw the scene a second time for the lens. In GAMMA the one you're likely to find is the AS VAL with a PKA sight. Most GAMMA scopes and all stock ones aren't affected.

- While you aimed through one, the renderer worked out movement in the main view from the scope's camera, so TAA, FSR, DLSS and Screen Space Shaders' motion blur were given wrong movement, even when you stood still. DX11 still works this way, so the two can look different.
- With TAA on and no upscaler, the picture in the lens trembled by a fraction of a pixel.

### Fixed: timing faults

All of these depend on unlucky timing.

- Closed a race between scripts that create or remove lights and the frame being drawn.
- Closed a race in the grass rebuild when the window is resized after a change of grass density, height or distance without `vid_restart`.
- Closed a race between scripts that take screenshots and the frame being drawn.
- Closed a race that could leave a texture missing when it was requested just as it was being freed.

### Fixed: everything else

- If TAA couldn't be set up, for example with a mismatched shader mod, the picture kept shaking.
- With several mod setups sharing one `appdata` folder, the clean-up of old shaders could delete ones that another setup still used, and they had to compile again. It now goes by when a shader was last used.
- `stat_memory` and `stat_textures` counted textures that had already been freed.

### New

- `r3_depth_clip`, added to the DX renderers in xray-monolith 2026.12.26, works on Vulkan too. `0` draws surfaces that are very close to the camera instead of cutting them away, which helps with the new camera collision modes (`g_actor_camera_collision_mode`). The default is `1`. Switching it can cause a short stutter.

### Changed

- From xray-monolith 2026.12.26: the game no longer avoids Intel's E-cores or keeps to the X3D cores on AMD processors by default, so frame rates may differ from the last release. `-cpu_affinity` in `commandline.txt` brings that back.
- `r3_dynamic_wet_surfaces_sm_res` applies at once. It used to need `vid_restart`.
- With `r2_lights_details` on (it is off by default), a lamp with a light cone casts grass shadows only if something else in its reach casts a shadow, as on DX11.
- The renderer notices sooner when another program takes video memory.
- Drawing, lamp shadows and TAA do a little less work per frame, and the pipeline cache file is rewritten only after something new was compiled.
- The `_profiled` exes record more in a Tracy capture, including the main settings and the console commands you type (without what you type after them, except for `mark` and some renderer, thread and field of view settings). Some plots changed, so don't compare them with older captures. Before you share one: it contains your Windows user name, your computer name and source file paths, and the names of other running programs if the game ran as administrator.

### For mod authors

- `level.take_screenshot`: DXT5 and BC7 pictures had no blue, and a side of 1 pixel stopped the game. DXT1, DXT5 and BC7 sizes are now rounded down to a multiple of 4, and a size that is too small logs an error. The file is now always written at the end of the frame, as on DX11, so it isn't there yet when the call returns.
- `part_export` and `part_import` work only from the main menu now, as on DX11. With a level loaded they could crash the game. `part_import` with no loose particle files no longer saves an empty `particles.xr`.
- `vid_restart` picks up shader headers you edited while the game was running.
- With tessellation on, level meshes with detail levels and a tessellated material now draw their shadows from the full mesh. This matters for level mods that tessellate their materials.
- Shader Bus: most object mask pipelines are built while the level loads instead of at the first draw, a 3D scope lens sets its bit in the HUD mask, and two compute passes that use one buffer as `RWBuffer<uint>` and `RWBuffer<uint4>` no longer get each other's view of it.

### Known issues

- The game can crash when the renderer has to rebuild its render targets during play, for example when the game window is resized. It takes unlucky timing and has been seen once, with a wrongly installed shader mod.
- The option "Grass instancing maximum buffer size" (`r2_detail_instancing_buffer_size`), new in xray-monolith 2026.12.26, does nothing on Vulkan.
- In one room, surfaces lit by a lamp were 1 to 4% darker than on DX11.
- With ReShade 6.8 or newer and the compatibility add-on ticked, each effect you have switched on is compiled twice. No effects show while that runs: after loading or reloading effects, after `vid_restart` or a resolution change, and the first time you switch on another effect. Effects also can't tell the screen's colour space.
- Mod shaders: a texture array followed by a resource without its own `register` is refused, though DX11 accepts it, and so is a uniform block over 64 KiB. A pixel shader isn't drawn; other shader types can close the game. No stock or GAMMA shader declares one.

### Needs testing

Please try these and tell us what you see. The first four matter most.

1. Tessellation: enter `r4_enable_tessellation on` in the console, quit through the main menu and start the game again. Begin a new game and go into Sidorovich's bunker. Report a crash. If a level mod of yours tessellates its materials, check its shadows too.
2. Fires and gunfire at night: compare campfires, muzzle flashes and explosions with DX11. Look for a glow that is too strong or flickers. Note your frame rate with `r2_volumetric_lights` on and off.
3. Save pictures: save, look at the picture in the Load menu, go back, turn round, overwrite the save and look again. Then close the menu, enter `save test` in the console and check that the console isn't in the picture.
4. A long session: play for an hour or more with many quicksaves and loads, several level changes and some alt-tabbing. Change the grass density, then resize or minimise the window and come back. Report crashes and missing textures, and say if the frame rate differs from the last release.
5. Scopes: in GAMMA, aim through an AS VAL with a PKA sight. Stand still, turn and walk, with TAA, with an upscaler, and with motion blur on and off. Report shimmer, smearing or blur around the lens, and any trembling inside it.
6. Lamps indoors: look for missing shadows from lamps in doorways and in rooms with several lamps, and for a distant doorway that looks too dark. With `r2_lights_details on`, check grass shadows near lamps. In a lamp-lit room, send a DX11 and a Vulkan screenshot from the same save with the upscaler off.
7. Blood and bullet marks: look at them on moving NPCs and corpses. xray-monolith changed how they are drawn in this release.
8. Camera near walls: set `g_actor_camera_collision_mode 2`, push the view into a wall and compare `r3_depth_clip 0` and `1`.
9. NVIDIA and OptiScaler: try DLSS and Reflex. If frames stutter or freeze, start with `-vksyncpresent` and say whether that helps. If you use OptiScaler, install it as `winmm.dll` and tell us whether it loads and works.
10. Mods: if you use or make mods that call `level.take_screenshot` or use Shader Bus object masks, check that their pictures and highlights still work.

With a report, send `appdata\logs\xray_<your user name>.log` from that run. The next start overwrites it, so copy it first. Name your card, driver, upscaler and its setting, and say whether you run GAMMA or stock Anomaly. Add a screenshot or video for a picture fault, and for a crash the newest `.mdmp` file from the same folder, if there is one.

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
