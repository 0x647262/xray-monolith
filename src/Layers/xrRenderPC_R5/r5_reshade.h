// ReShade effects between the scene and the UI. The engine asks for them through render_reshade_effects() at the same
// points as on R4, and the add-on (ReShadeCompat) hands the call to this renderer.
#pragma once

// Before the engine registers the add-on (init_reshade).
void r5_reshade_attach();
