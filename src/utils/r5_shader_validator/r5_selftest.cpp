// r5_selftest.cpp : --selftest for the offline validator.
//
// Eleven groups:
//   1. CShaderShimVK::Apply, text in / text out - the eight rules, with the
//      traps each one has to survive (commented-out code, string literals,
//      Texture2DMS.Load, [unroll(4)], an unused duplicate TEXCOORD0, the
//      depth-only SV_Target strip). Pure text, needs nothing installed.
//   2. The VFS (layer precedence, vfs.txt winners, include resolution), the
//      .s pass parser and the binding-window math.
//   3. Live, when dxcompiler.dll loads: the sources the shim exists for compile
//      through the real DXC argument set (every one fails without the shim -
//      checked offline with dxc.exe), and spirv-reflect sees the stage
//      interface and binding windows the validator reports on.
//   4. Cross-stage: a pixel input with no vertex output is the
//      VUID-...-Input-08743 failure.
//   5. Shader bus object masks: the r3 bus_mask*.ps / bus_hidden_resolve.ps sources the
//      mask renderer binds - shim rules 4/5 leave them alone, the SV_Depth-only resolve and the
//      #define-main particle shaders compile and reflect, the register(t0)/(s0) cutout and
//      blend shaders bind where the mask code assumes.
//   6. HDR10 screenshots: the 16-bit cICP PNG encoder and the PQ -> SDR thumbnail converter of
//      r5_hdr10_screenshot.cpp, compiled into this project, decoded again with independent CRC / inflate code.
//   7. SPIR-V post-passes (r5_spirv_invariant_position) on hand-built modules - pure CPU, plus the live
//      compile of a vertex / domain / geometry shader in group 3.
//   8. Depth layout plan (vkDepthLayoutPlan.h): which layout the scene depth takes for each use, with and
//      without the read-only rest layout.
//   9. Graphics descriptor-set remap (vkSpvSetRemap.h): canonical samplers in set 0, everything else in the per-draw set.
//  10. Constant tables (vkSpvTablePad.h), in hand-built modules and compiled shaders: small ones padded past 32 bytes,
//      longer integer ones that end in their only zero given another, everything else left alone.
//  11. Built-in declarations (vkSpvBuiltin.h), in hand-built words and compiled shaders: which modules read
//      VertexIndex.

#include "r5_validator.h"
#include "vkShaderShim.h"
#include "r5_standalone_shim.h" // u32 / xr_vector for the SPIR-V interface fill
#include "vkInterfaceFill.h"
#include "vkDepthLayoutPlan.h"                              // pure layout planner of the scene depth, shared with the renderer
#include "vkSpvSetRemap.h"                                  // graphics descriptor-set numbering and module remap, shared with the renderer
#include "vkSpvTablePad.h"                                  // small constant tables, shared with the renderer
#include "vkSpvBuiltin.h"                                   // built-ins a module declares, shared with the renderer
#include "../../Layers/xrRenderPC_R5/r5_hdr10_screenshot.h" // pure-CPU HDR10 PNG + PQ->SDR, compiled into this project

#include <spirv_reflect.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <map>
#include <set>

namespace fs = std::filesystem;

namespace r5v
{
    namespace
    {

        struct Checker
        {
            int checks = 0;
            int failed = 0;

            void expect(bool ok, const std::string& what)
            {
                ++checks;
                if (!ok)
                {
                    ++failed;
                    printf("  FAIL %s\n", what.c_str());
                }
            }
        };

        // ---------------------------------------------------------------------------
        // 1. shim rules
        // ---------------------------------------------------------------------------
        // ---------------------------------------------------------------------------
        // The shader bus mask sources (R4 gamedata\shaders\r3), comments trimmed, otherwise verbatim:
        // the shim cases below feed them to CShaderShimVK::Apply as-is and the live cases compile them.
        // ---------------------------------------------------------------------------
        const char kBusMaskPs[] =
            "float main() : SV_Target\n"
            "{\n"
            "\treturn 1.0;\n"
            "}\n";
        const char kBusMaskBlendPs[] =
            "Texture2D s_base : register(t0);\n"
            "SamplerState smp_base : register(s0);\n"
            "\n"
            "float4 main(float2 tc : TEXCOORD0) : SV_Target\n"
            "{\n"
            "\tif (s_base.Sample(smp_base, tc).a <= 0)\n"
            "\t\tdiscard;\n"
            "\treturn 1.0;\n"
            "}\n";
        const char kBusMaskCutoutPs[] =
            "#include \"common_defines.h\"\n"
            "\n"
            "Texture2D s_base : register(t0);\n"
            "SamplerState smp_base : register(s0);\n"
            "\n"
            "float4 main(float2 tc : TEXCOORD0) : SV_Target\n"
            "{\n"
            "\tclip(s_base.Sample(smp_base, tc).a - def_aref);\n"
            "\treturn 1.0;\n"
            "}\n";
        const char kBusMaskParticlePs[] =
            "// the particle shader's soft fade, clip and fog run unchanged\n"
            "#define main bus_particle_main\n"
            "#include \"particle.ps\"\n"
            "#undef main\n"
            "\n"
            "float main(v2p I) : SV_Target\n"
            "{\n"
            "\tclip(bus_particle_main(I).a - 0.5);\n"
            "\treturn 1.0;\n"
            "}\n";
        const char kBusMaskParticleAddPs[] =
            "#define main bus_particle_main\n"
            "#include \"particle.ps\"\n"
            "#undef main\n"
            "\n"
            "float main(v2p I) : SV_Target\n"
            "{\n"
            "\tfloat4 c = bus_particle_main(I);\n"
            "#ifdef BUS_ADD_ALPHA\n"
            "\tc.rgb *= c.a;\n"
            "#endif\n"
            "\tif (max(c.r, max(c.g, c.b)) < 0.4 / 255)\n"
            "\t\tdiscard;\n"
            "\treturn 1.0;\n"
            "}\n";
        const char kBusMaskParticleAlphaAddPs[] =
            "#define BUS_ADD_ALPHA\n"
            "#include \"bus_mask_particle_add.ps\"\n";
        const char kBusHiddenResolvePs[] =
            "#include \"common.h\"\n"
            "\n"
            "float main(p_screen I) : SV_Depth\n"
            "{\n"
            "\tconst float4 p = mul(m_P, float4(0, 0, s_position.Load(int3(I.hpos.xy, 0)).z, 1));\n"
            "\treturn p.w == 0 ? 1 : p.z / p.w;\n"
            "}\n";

        // Stand-ins for what those sources include. The real headers need the unpacked shaders.db0 tree, which the
        // selftest does not have; these declare the same names with the shapes the mask shaders use. The corpus
        // declares s_base/smp_base without a register; the explicit t0/s0 here is the stand-in's choice.
        const char kStandInCommonH[] =
            "struct p_screen { float4 hpos : SV_Position; float2 tc0 : TEXCOORD0; };\n"
            "struct v2p { float4 hpos : SV_Position; float2 tc0 : TEXCOORD0; };\n"
            "cbuffer dynamic_transforms { float4x4 m_P; };\n"
            "Texture2D s_base : register(t0);\n"
            "SamplerState smp_base : register(s0);\n"
            "Texture2D s_position : register(t1);\n";
        const char kStandInCommonDefinesH[] = "#define def_aref (200.h/255.h)\n";
        const char kStandInParticlePs[] =
            "#include \"common.h\"\n"
            "float4 main(v2p I) : SV_Target { return s_base.Sample(smp_base, I.tc0); }\n";

        struct ShimCase
        {
            const char* name;
            const char* shader;
            bool topLevel;
            const char* in;
            const char* out;
            bool applied;
        };

        const ShimCase kShimCases[] =
            {
                // ---- Rule 1: Load(coord, int2(..)) -> Load(coord + int3(.., 0))
                {"R1 s_smap.Load offset", "x.ps", true,
                 "float4 f(){ return s_smap.Load(uv, int2(col, row)); }",
                 "float4 f(){ return s_smap.Load(uv + int3(col, row, 0)); }", true},
                {"R1 any texture object, not only s_smap", "x.ps", true,
                 "float4 f(){ return g_tx.Load(c, int2(i, 0)); }",
                 "float4 f(){ return g_tx.Load(c + int3(i, 0, 0)); }", true},
                {"R1 whitespace inside the call", "x.ps", true,
                 "x = s_smap.Load( uv , int2 ( a , b ) );",
                 "x = s_smap.Load( uv  + int3( a , b , 0));", true},
                {"R1 weak operator in the coordinate is parenthesised", "x.ps", true,
                 "float4 f(){ return t.Load(a ? b : c, int2(i, 0)); }",
                 "float4 f(){ return t.Load((a ? b : c) + int3(i, 0, 0)); }", true},
                {"R1 nested load in the coordinate", "x.ps", true,
                 "float4 f(){ return a.Load(b.Load(p, int2(i, 0)), int2(j, 0)); }",
                 "float4 f(){ return a.Load(b.Load(p + int3(i, 0, 0)) + int3(j, 0, 0)); }", true},
                {"R1 nested load in the offset (second pass)", "x.ps", true,
                 "float4 f(){ return a.Load(p, int2(b.Load(q, int2(i,0)).x, 0)); }",
                 "float4 f(){ return a.Load(p + int3(b.Load(q + int3(i,0, 0)).x, 0, 0)); }", true},
                {"R1 4-component constructor coordinate (Texture2DArray) takes a 4-component offset", "x.ps", true,
                 "float4 f(){ return t.Load( int4( a, b, s, 0 ), int2(i, 0)); }",
                 "float4 f(){ return t.Load( int4( a, b, s, 0 ) + int4(i, 0, 0, 0)); }", true},
                {"R1 4-wide declared variable coordinate (Texture2DArray) takes a 4-component offset", "x.ps", true,
                 "float4 f(){ int4 uv = int4(a,b,s,0); return t.Load(uv, int2(i, 0)); }",
                 "float4 f(){ int4 uv = int4(a,b,s,0); return t.Load(uv + int4(i, 0, 0, 0)); }", true},
                {"R1 4-wide parameter coordinate takes a 4-component offset", "x.ps", true,
                 "float4 f(uint4 c){ return t.Load(c, int2(i, 0)); }",
                 "float4 f(uint4 c){ return t.Load(c + int4(i, 0, 0, 0)); }", true},
                {"R1 3-wide declared variable coordinate keeps the int3 offset", "x.ps", true,
                 "float4 f(){ int3 uv = int3(a,b,0); return t.Load(uv, int2(i, 0)); }",
                 "float4 f(){ int3 uv = int3(a,b,0); return t.Load(uv + int3(i, 0, 0)); }", true},
                {"R1 the nearest preceding declaration decides, not an earlier one", "x.ps", true,
                 "float4 g(){ int4 uv = 0; return 0; }\n"
                 "float4 f(){ int3 uv = int3(a,b,0); return t.Load(uv, int2(i, 0)); }",
                 "float4 g(){ int4 uv = 0; return 0; }\n"
                 "float4 f(){ int3 uv = int3(a,b,0); return t.Load(uv + int3(i, 0, 0)); }",
                 true},
                {"R1 3-component constructor coordinate keeps the int3 offset", "x.ps", true,
                 "float4 f(){ return t.Load(int3(p, 0), int2(i, j)); }",
                 "float4 f(){ return t.Load(int3(p, 0) + int3(i, j, 0)); }", true},
                {"R1 Texture2DMS.Load, 3-argument, literal-offset and 1-argument forms untouched", "x.ps", true,
                 "float4 f(){ return tms.Load(pos, sampleIdx) + t.Load(int3(p, 0), int2(1, 0)) + t.Load(a, int2(i, 0), st) + t.Load(a); }",
                 "float4 f(){ return tms.Load(pos, sampleIdx) + t.Load(int3(p, 0), int2(1, 0)) + t.Load(a, int2(i, 0), st) + t.Load(a); }",
                 false},
                {"R1 comment and string traps untouched", "x.ps", true,
                 "// s_smap.Load(uv, int2(col, row))\n"
                 "/* t.Load(a, int2(i, j)) */\n"
                 "float4 f(){ return 0; } // g.Load(b, int2(x, y))\n"
                 "const string s = \"u.Load(a, int2(i, j))\";\n",
                 "// s_smap.Load(uv, int2(col, row))\n"
                 "/* t.Load(a, int2(i, j)) */\n"
                 "float4 f(){ return 0; } // g.Load(b, int2(x, y))\n"
                 "const string s = \"u.Load(a, int2(i, j))\";\n",
                 false},

                // ---- Rule 2: [unroll (expr)] -> [unroll]
                {"R2 unroll forms, comments untouched", "x.ps", true,
                 "[unroll(4)] a;\n"
                 "[unroll (EXPR)] b;\n"
                 "[unroll (q[IDX])] c;\n"
                 "[ unroll ( 2 ) ] d;\n"
                 "// [unroll (9)] e;\n"
                 "/* [unroll (8)] */ f;\n"
                 "[unroll] g;\n",
                 "[unroll] a;\n"
                 "[unroll] b;\n"
                 "[unroll] c;\n"
                 "[unroll] d;\n"
                 "// [unroll (9)] e;\n"
                 "/* [unroll (8)] */ f;\n"
                 "[unroll] g;\n",
                 true},
                {"R2 a // inside a string does not start a comment", "x.ps", true,
                 "const string s = \"a//b\"; [unroll (4)] for(;;){}\n",
                 "const string s = \"a//b\"; [unroll] for(;;){}\n", true},
                {"R2 a commented-out attribute alone is not a match", "x.ps", true,
                 "// [unroll (4)]\nfor(;;){}\n",
                 "// [unroll (4)]\nfor(;;){}\n", false},

                // ---- Rule 3: [partitioning("pow2")] -> [partitioning("integer")]
                {"R3 every occurrence, any spacing, comments and other schemes untouched", "x.hs", true,
                 "[partitioning(\"pow2\")]\n"
                 "[ partitioning ( \"pow2\" ) ]\n"
                 "// [partitioning(\"pow2\")]\n"
                 "[partitioning(\"fractional_odd\")]\n",
                 "[partitioning(\"integer\")]\n"
                 "[ partitioning ( \"integer\" ) ]\n"
                 "// [partitioning(\"pow2\")]\n"
                 "[partitioning(\"fractional_odd\")]\n",
                 true},

                // ---- Rule 4: duplicate entry-point semantic
                {"R4 models_lfo_light_dot_weapons: unused tc0 duplicates p_flat::tcdh", "models_lfo_light_dot_weapons.ps", true,
                 "float4 main\t(p_flat I, float4 pos2d: SV_Position, float2 tc0: TEXCOORD0): SV_Target\n{\n\treturn s_base.Load(pos2d.xyz);\n}\n",
                 "float4 main\t(p_flat I, float4 pos2d: SV_Position): SV_Target\n{\n\treturn s_base.Load(pos2d.xyz);\n}\n", true},
                {"R4 generic: two loose parameters share TEXCOORD0, the unused one goes", "other.ps", true,
                 "float4 main(float2 a: TEXCOORD0, float2 b: TEXCOORD0) : SV_Target { return float4(b, 0, 0); }",
                 "float4 main( float2 b: TEXCOORD0) : SV_Target { return float4(b, 0, 0); }", true},
                {"R4 a used parameter is never dropped", "other.ps", true,
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return float4(tc0, 0, 0); }",
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return float4(tc0, 0, 0); }", false},
                {"R4 no collision, no drop", "other.ps", true,
                 "float4 main(p_flat I, float2 tc: TEXCOORD5) : SV_Target { return 0; }",
                 "float4 main(p_flat I, float2 tc: TEXCOORD5) : SV_Target { return 0; }", false},
                {"R4 a mention only inside a comment does not count as a use", "other.ps", true,
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { /* tc0 */ return 0; }",
                 "float4 main(p_flat I) : SV_Target { /* tc0 */ return 0; }", true},
                {"R4 a commented-out main() is not the entry point", "other.ps", true,
                 "// float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target - old\n"
                 "float4 main(p_flat I) : SV_Target { return 0; }\n",
                 "// float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target - old\n"
                 "float4 main(p_flat I) : SV_Target { return 0; }\n",
                 false},
                {"R4 alternate mains: the duplicate is dropped from every definition that has it", "other.ps", true,
                 "#ifdef USE_MSAA\n"
                 "float4 main(p_flat I, uint s: SV_SAMPLEINDEX, float2 tc0: TEXCOORD0) : SV_Target { return 0; }\n"
                 "#else\n"
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return 1; }\n"
                 "#endif\n",
                 "#ifdef USE_MSAA\n"
                 "float4 main(p_flat I, uint s: SV_SAMPLEINDEX) : SV_Target { return 0; }\n"
                 "#else\n"
                 "float4 main(p_flat I) : SV_Target { return 1; }\n"
                 "#endif\n",
                 true},
                {"R4 alternate mains: a parameter used in one definition is kept there only", "other.ps", true,
                 "#if A\n"
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return 0; }\n"
                 "#else\n"
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return float4(tc0, 0, 0); }\n"
                 "#endif\n",
                 "#if A\n"
                 "float4 main(p_flat I) : SV_Target { return 0; }\n"
                 "#else\n"
                 "float4 main(p_flat I, float2 tc0: TEXCOORD0) : SV_Target { return float4(tc0, 0, 0); }\n"
                 "#endif\n",
                 true},
                {"R4 includes are never edited", "models_lfo_light_dot_weapons.ps", false,
                 "float4 main(p_flat I, float4 pos2d: SV_Position, float2 tc0: TEXCOORD0): SV_Target { return 0; }",
                 "float4 main(p_flat I, float4 pos2d: SV_Position, float2 tc0: TEXCOORD0): SV_Target { return 0; }", false},
                {"R4 system-value semantics are never deduped", "other.ps", true,
                 "float4 main(p_flat I, float4 p: SV_Position, float4 q: SV_Position) : SV_Target { return 0; }",
                 "float4 main(p_flat I, float4 p: SV_Position, float4 q: SV_Position) : SV_Target { return 0; }", false},
                {"R4 a vertex parameter goes only as a confirmed duplicate", "other.vs", true,
                 "float4 main(v_static I, float2 junk : TEXCOORD0) : SV_Position { return 0; }",
                 "float4 main(v_static I) : SV_Position { return 0; }", true},
                {"R4 an out parameter is never dropped", "other.ps", true,
                 "float4 main(p_flat I, out float2 tc0: TEXCOORD0) : SV_Target { return 0; }",
                 "float4 main(p_flat I, out float2 tc0: TEXCOORD0) : SV_Target { return 0; }", false},

                // ---- Rule 5: depth-only alpha-tested shadow caster PS
                {"R5 shadow_direct_base_aref: SV_Target export stripped, clip kept, comment untouched",
                 "r3/shadow_direct_base_aref.ps", true,
                 "float4 main(p_shadow_direct_aref I): SV_Target\n"
                 "{\n"
                 "    float4 C = s_base.Sample(smp_base, I.tc0);\n"
                 "    clip(C.w - def_aref); // return junk();\n"
                 "    return C;\n"
                 "}\n",
                 "void main(p_shadow_direct_aref I)\n"
                 "{\n"
                 "    float4 C = s_base.Sample(smp_base, I.tc0);\n"
                 "    clip(C.w - def_aref); // return junk();\n"
                 "    return;\n"
                 "}\n",
                 true},
                {"R5 alternate mains: every definition loses its SV_Target export", "r3/shadow_direct_base_aref.ps", true,
                 "#ifdef A\n"
                 "float4 main(p_shadow_direct_aref I): SV_Target\n{\n    clip(1);\n    return I.tc0.xyxy;\n}\n"
                 "#else\n"
                 "float4 main(p_shadow_direct_aref I, uint s : SV_SAMPLEINDEX): SV_Target\n{\n    clip(2);\n    return I.tc0.xyxy;\n}\n"
                 "#endif\n",
                 "#ifdef A\n"
                 "void main(p_shadow_direct_aref I)\n{\n    clip(1);\n    return;\n}\n"
                 "#else\n"
                 "void main(p_shadow_direct_aref I, uint s : SV_SAMPLEINDEX)\n{\n    clip(2);\n    return;\n}\n"
                 "#endif\n",
                 true},
                {"R5 a return expression with a call is left in place", "r3/shadow_direct_base_aref.ps", true,
                 "float4 main(p_shadow_direct_aref I): SV_Target\n{\n    clip(1);\n    return s_base.Sample(smp_base, I.tc0);\n}\n",
                 "float4 main(p_shadow_direct_aref I): SV_Target\n{\n    clip(1);\n    return s_base.Sample(smp_base, I.tc0);\n}\n",
                 false},
                {"R5 any other shader name is not touched", "r3/models_x.ps", true,
                 "float4 main(p_shadow_direct_aref I): SV_Target\n{\n    return I.tc0.xyxy;\n}\n",
                 "float4 main(p_shadow_direct_aref I): SV_Target\n{\n    return I.tc0.xyxy;\n}\n", false},
                {"R5 the vertex stage of the same name has no SV_Target and is untouched", "r3/shadow_direct_base_aref.vs", true,
                 "float4 main(v_shadow_direct_aref I) : POSITION { return I.P; }",
                 "float4 main(v_shadow_direct_aref I) : POSITION { return I.P; }", false},

                // ---- Rule 7: unannotated RWBuffer<T> gets the storage format its type has
                {"R7 RWBuffer<uint> with a register suffix", "bus_x.cs", true,
                 "RWBuffer<uint> bus_c : register(u0);\n",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> bus_c : register(u0);\n", true},
                {"R7 every type with a legal format, one line each", "bus_x.cs", true,
                 "RWBuffer<int> a;\nRWBuffer<float> b;\nRWBuffer<uint2> c;\nRWBuffer<int2> d;\nRWBuffer<float2> e;\n"
                 "RWBuffer<uint4> f;\nRWBuffer<int4> g;\nRWBuffer<float4> h;\n",
                 "[[vk::image_format(\"r32i\")]] RWBuffer<int> a;\n[[vk::image_format(\"r32f\")]] RWBuffer<float> b;\n"
                 "[[vk::image_format(\"rg32ui\")]] RWBuffer<uint2> c;\n[[vk::image_format(\"rg32i\")]] RWBuffer<int2> d;\n"
                 "[[vk::image_format(\"rg32f\")]] RWBuffer<float2> e;\n"
                 "[[vk::image_format(\"rgba32ui\")]] RWBuffer<uint4> f;\n[[vk::image_format(\"rgba32i\")]] RWBuffer<int4> g;\n"
                 "[[vk::image_format(\"rgba32f\")]] RWBuffer<float4> h;\n",
                 true},
                {"R7 whitespace and newlines inside the type", "bus_x.cs", true,
                 "RWBuffer <\n  uint > b[2] : register(u3);\n",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer <\n  uint > b[2] : register(u3);\n", true},
                {"R7 the attribute goes before globallycoherent", "bus_x.cs", true,
                 "globallycoherent RWBuffer<uint> b : register(u0);\n",
                 "[[vk::image_format(\"r32ui\")]] globallycoherent RWBuffer<uint> b : register(u0);\n", true},
                {"R7 an existing binding attribute is kept, the format is added beside it", "bus_x.cs", true,
                 "[[vk::binding(2, 0)]] RWBuffer<uint> b;\n",
                 "[[vk::image_format(\"r32ui\")]] [[vk::binding(2, 0)]] RWBuffer<uint> b;\n", true},
                {"R7 an annotated declaration is not annotated twice", "bus_x.cs", true,
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> a : register(u0);\n"
                 "[[vk::binding(1, 0), vk::image_format(\"rgba32ui\")]] RWBuffer<uint4> b;\n"
                 "[[vk::image_format(\"r32ui\")]] globallycoherent RWBuffer<uint> c;\n"
                 "[[vk::image_format(\"r32ui\")]]\n[[vk::binding(4, 0)]]\nRWBuffer<uint> d;\n",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> a : register(u0);\n"
                 "[[vk::binding(1, 0), vk::image_format(\"rgba32ui\")]] RWBuffer<uint4> b;\n"
                 "[[vk::image_format(\"r32ui\")]] globallycoherent RWBuffer<uint> c;\n"
                 "[[vk::image_format(\"r32ui\")]]\n[[vk::binding(4, 0)]]\nRWBuffer<uint> d;\n",
                 false},
                {"R7 an annotation on one declaration does not cover the next", "bus_x.cs", true,
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> a;\nRWBuffer<uint> b;\n",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> a;\n[[vk::image_format(\"r32ui\")]] RWBuffer<uint> b;\n", true},
                {"R7 comments and strings are not declarations, a commented attribute is not an annotation", "bus_x.cs", true,
                 "// RWBuffer<uint> x;\n/* RWBuffer<uint> y; */\nconst string s = \"RWBuffer<uint> z\";\n"
                 "// [[vk::image_format(\"r32ui\")]]\nRWBuffer<uint> b;\n",
                 "// RWBuffer<uint> x;\n/* RWBuffer<uint> y; */\nconst string s = \"RWBuffer<uint> z\";\n"
                 "// [[vk::image_format(\"r32ui\")]]\n[[vk::image_format(\"r32ui\")]] RWBuffer<uint> b;\n",
                 true},
                {"R7 parameters, locals, typedefs, macro bodies and formats without a Vulkan type untouched", "bus_x.cs", true,
                 "void f(RWBuffer<uint> p, RWBuffer<float4> q) { RWBuffer<uint> l = p; }\n"
                 "typedef RWBuffer<uint> BusU;\n"
                 "#define BUS_DECL RWBuffer<uint> bus_m\n"
                 "#define BUS_LONG(x) \\\n    RWBuffer<uint> x\n"
                 "RWBuffer<uint3> v3;\nRWBuffer<half> h;\nRWBuffer<MyType> m;\nRasterizerOrderedBuffer<uint> r;\n"
                 "RWBuffer_not_a_type<uint> n;\nRWBuffer;\n",
                 "void f(RWBuffer<uint> p, RWBuffer<float4> q) { RWBuffer<uint> l = p; }\n"
                 "typedef RWBuffer<uint> BusU;\n"
                 "#define BUS_DECL RWBuffer<uint> bus_m\n"
                 "#define BUS_LONG(x) \\\n    RWBuffer<uint> x\n"
                 "RWBuffer<uint3> v3;\nRWBuffer<half> h;\nRWBuffer<MyType> m;\nRasterizerOrderedBuffer<uint> r;\n"
                 "RWBuffer_not_a_type<uint> n;\nRWBuffer;\n",
                 false},
                {"R7 declarations after a directive line and inside #if branches", "bus_x.cs", true,
                 "#ifdef A\nRWBuffer<uint> a;\n#else\n  RWBuffer<float4> a;\n#endif\n",
                 "#ifdef A\n[[vk::image_format(\"r32ui\")]] RWBuffer<uint> a;\n#else\n  [[vk::image_format(\"rgba32f\")]] RWBuffer<float4> a;\n#endif\n",
                 true},
                {"R7 an include (not top level) is annotated too", "r3/bus_lanes.h", false,
                 "RWBuffer<uint> bus_c;\n",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> bus_c;\n", true},

                // ---- bus object masks: no rule fires on any of the sources the mask renderer binds
                {"bus_mask.ps (float main() : SV_Target) is untouched", "r3/bus_mask.ps", true,
                 kBusMaskPs, kBusMaskPs, false},
                {"bus_mask_blend.ps: a lone TEXCOORD0 parameter is not a duplicate (rule 4)", "r3/bus_mask_blend.ps", true,
                 kBusMaskBlendPs, kBusMaskBlendPs, false},
                {"bus_mask_cutout.ps: explicit register(t0)/(s0) survive, no rule fires", "r3/bus_mask_cutout.ps", true,
                 kBusMaskCutoutPs, kBusMaskCutoutPs, false},
                {"bus_mask_particle.ps: `#define main` + include, rule 4 reads only the real main(v2p) - a struct parameter",
                 "r3/bus_mask_particle.ps", true, kBusMaskParticlePs, kBusMaskParticlePs, false},
                {"bus_mask_particle_add.ps: same shape, a local named c is not an entry parameter",
                 "r3/bus_mask_particle_add.ps", true, kBusMaskParticleAddPs, kBusMaskParticleAddPs, false},
                {"bus_mask_particle_alpha_add.ps: a define and an include, no main of its own",
                 "r3/bus_mask_particle_alpha_add.ps", true, kBusMaskParticleAlphaAddPs, kBusMaskParticleAlphaAddPs, false},
                {"bus_hidden_resolve.ps: a one-argument Load is not rule 1's offset form", "r3/bus_hidden_resolve.ps", true,
                 kBusHiddenResolvePs, kBusHiddenResolvePs, false},
                {"the particle shader the mask includes is an include: rules 4/5 never edit it", "r3/particle.ps", false,
                 kStandInParticlePs, kStandInParticlePs, false},
        };

        // ---------------------------------------------------------------------------
        // HDR10 screenshots (r5_hdr10_screenshot.cpp). The PNG is decoded again here with an
        // independent CRC-32, a stored-block-only inflate (the encoder writes nothing else) and Adler-32.
        // ---------------------------------------------------------------------------
        // HDR10 selftest block begin
        uint32_t PngCrc(const uint8_t* p, size_t n) // bitwise, nothing shared with the encoder's table
        {
            uint32_t crc = 0xFFFFFFFFu;
            for (size_t i = 0; i < n; ++i)
            {
                crc ^= p[i];
                for (int b = 0; b < 8; ++b)
                    crc = (crc & 1u) ? (crc >> 1) ^ 0xEDB88320u : (crc >> 1);
            }
            return ~crc;
        }

        uint32_t PngBe32(const uint8_t* p)
        {
            return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
        }

        struct PngChunk
        {
            std::string type;
            size_t data = 0; // offset of the data in the file
            uint32_t len = 0;
            bool crcOk = false;
        };

        // Splits a PNG into chunks and checks every CRC; false when the structure runs off the end.
        bool PngChunks(const std::vector<uint8_t>& f, std::vector<PngChunk>& out)
        {
            size_t pos = 8;
            while (pos + 12 <= f.size())
            {
                PngChunk ck;
                ck.len = PngBe32(&f[pos]);
                if (pos + 12 + size_t(ck.len) > f.size())
                    return false;
                ck.type.assign(reinterpret_cast<const char*>(&f[pos + 4]), 4);
                ck.data = pos + 8;
                ck.crcOk = PngBe32(&f[pos + 8 + ck.len]) == PngCrc(&f[pos + 4], size_t(ck.len) + 4);
                out.push_back(ck);
                pos += 12 + size_t(ck.len);
            }
            return pos == f.size();
        }

        // zlib stream of stored blocks -> raw bytes. Checks the header, every block's LEN/NLEN and the Adler-32.
        bool InflateStored(const uint8_t* z, size_t n, std::vector<uint8_t>& raw, size_t& blocks)
        {
            raw.clear();
            blocks = 0;
            if (n < 6 || z[0] != 0x78 || ((uint32_t(z[0]) << 8 | z[1]) % 31) != 0)
                return false;
            size_t pos = 2;
            for (;;)
            {
                if (pos + 5 > n - 4)
                    return false;
                const uint8_t head = z[pos];
                const uint32_t len = z[pos + 1] | (uint32_t(z[pos + 2]) << 8);
                const uint32_t nlen = z[pos + 3] | (uint32_t(z[pos + 4]) << 8);
                if ((head & 6) != 0 || (len ^ nlen) != 0xFFFFu || pos + 5 + len > n - 4)
                    return false;
                raw.insert(raw.end(), z + pos + 5, z + pos + 5 + len);
                pos += 5 + len;
                ++blocks;
                if (head & 1)
                    break;
            }
            uint32_t a = 1, b = 0;
            for (uint8_t v : raw)
            {
                a = (a + v) % 65521u;
                b = (b + a) % 65521u;
            }
            return pos + 4 == n && PngBe32(z + pos) == ((b << 16) | a);
        }

        uint32_t A2B10(uint32_t r, uint32_t g, uint32_t b, uint32_t a = 3)
        {
            return r | (g << 10) | (b << 20) | (a << 30);
        }

        // ---------------------------------------------------------------------------
        // 8. Depth layout plan (vkDepthLayoutPlan.h)
        // ---------------------------------------------------------------------------
        void RunDepthLayoutPlanCases(Checker& c)
        {
            using vk_depth::Layout;
            using vk_depth::Resolve;
            using vk_depth::LayoutFor;
            using vk_depth::Use;
            using vk_depth::Want;
            constexpr Want wants[] = {Want::Attach, Want::SampleGraphics, Want::SampleCompute};
            constexpr Use uses[] = {Use::Write, Use::Read};

            // A target that did not opt in keeps the two states it always had, whatever the request.
            bool plainOk = true;
            for (Want w : wants)
                for (Use u : uses)
                    plainOk = plainOk && LayoutFor(false, w, u) == (w == Want::Attach ? Layout::AttachRW : Layout::ShaderRead);
            c.expect(plainOk, "depth plan: a target that did not opt in is attachment or shader-read, never read-only depth");

            c.expect(LayoutFor(true, Want::Attach, Use::Write) == Layout::AttachRW,
                     "depth plan: an opted-in target bound for writing takes the attachment layout");
            c.expect(LayoutFor(true, Want::Attach, Use::Read) == Layout::ReadStencilAttach,
                     "depth plan: an opted-in target bound read-only takes the read-only-depth layout");
            c.expect(LayoutFor(true, Want::SampleGraphics, Use::Write) == Layout::ReadStencilAttach &&
                         LayoutFor(true, Want::SampleGraphics, Use::Read) == Layout::ReadStencilAttach,
                     "depth plan: graphics sampling of an opted-in target is the read-only-depth rest layout");
            c.expect(LayoutFor(true, Want::SampleCompute, Use::Write) == Layout::ShaderRead &&
                         LayoutFor(true, Want::SampleCompute, Use::Read) == Layout::ShaderRead,
                     "depth plan: compute and upscaler reads keep the shader-read layout");

            c.expect(Resolve(true, Use::Read, false, false) == Use::Read, "depth plan: an opted-in read request is granted");
            c.expect(Resolve(true, Use::Read, true, false) == Use::Write,
                     "depth plan: an armed depth clear forces a writable open");
            c.expect(Resolve(true, Use::Read, false, true) == Use::Write,
                     "depth plan: a view denied after an upgrade resolves to write");
            c.expect(Resolve(false, Use::Read, false, false) == Use::Write,
                     "depth plan: a read request on a target that did not opt in resolves to write");
            c.expect(Resolve(true, Use::Write, false, false) == Use::Write, "depth plan: a write request stays a write");

            bool readOnlyIffGranted = true;
            bool writeNeverReadOnly = true;
            for (bool rest : {false, true})
                for (Use u : uses)
                    for (bool clearing : {false, true})
                        for (bool denied : {false, true})
                        {
                            const Use eff = Resolve(rest, u, clearing, denied);
                            const bool granted = rest && u == Use::Read && !clearing && !denied;
                            readOnlyIffGranted = readOnlyIffGranted && ((eff == Use::Read) == granted);
                            writeNeverReadOnly = writeNeverReadOnly && (eff != Use::Write ||
                                                                        LayoutFor(rest, Want::Attach, eff) == Layout::AttachRW);
                        }
            c.expect(readOnlyIffGranted, "depth plan: exhaustive sweep, a scope is read-only exactly when opted in, asked, "
                                         "not clearing and not denied");
            c.expect(writeNeverReadOnly, "depth plan: exhaustive sweep, a writable scope never gets the read-only layout");
        }

        void RunHdr10Cases(Checker& c)
        {
            // 3x2: black, PQ white (alpha 3), pure red / pure green, pure blue, an uneven mix.
            const uint32_t px[6] = {A2B10(0, 0, 0, 0), A2B10(1023, 1023, 1023), A2B10(1023, 0, 0, 0),
                                    A2B10(0, 1023, 0), A2B10(0, 0, 1023, 1), A2B10(1, 512, 1022, 2)};
            xr_vector<u8> png;
            const bool ok = r5_hdr10_encode_png16(px, 3, 2, png);
            c.expect(ok && png.size() > 8, "hdr10 png: a 3x2 image encodes");
            const std::vector<uint8_t> f(png.begin(), png.end());
            static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
            c.expect(f.size() >= 8 && memcmp(f.data(), sig, 8) == 0, "hdr10 png: the 8-byte PNG signature");

            std::vector<PngChunk> ck;
            const bool parsed = PngChunks(f, ck);
            c.expect(parsed && ck.size() == 4 && ck[0].type == "IHDR" && ck[1].type == "cICP" && ck[2].type == "IDAT" &&
                         ck[3].type == "IEND",
                     "hdr10 png: chunk order IHDR, cICP, IDAT, IEND, laid out end to end");
            bool allCrc = parsed && !ck.empty();
            for (const PngChunk& k : ck)
                allCrc = allCrc && k.crcOk;
            c.expect(allCrc, "hdr10 png: every chunk CRC is valid (independent bitwise CRC-32)");
            if (!parsed || ck.size() != 4)
                return;

            c.expect(ck[0].len == 13 && PngBe32(&f[ck[0].data]) == 3 && PngBe32(&f[ck[0].data + 4]) == 2,
                     "hdr10 png: IHDR is 13 bytes with width 3, height 2");
            c.expect(f[ck[0].data + 8] == 16 && f[ck[0].data + 9] == 2 && f[ck[0].data + 10] == 0 &&
                         f[ck[0].data + 11] == 0 && f[ck[0].data + 12] == 0,
                     "hdr10 png: IHDR is 16-bit, colour type 2 (RGB), deflate, filter 0, not interlaced");

            const uint8_t* cicp = &f[ck[1].data];
            c.expect(ck[1].len == 4 && cicp[0] == 9 && cicp[1] == 16 && cicp[2] == 0 && cicp[3] == 1,
                     "hdr10 png: cICP data is primaries 9 (BT.2020), transfer 16 (PQ), matrix 0, full range");
            c.expect(PngBe32(&f[ck[1].data + 4]) == 0x4d2323feu,
                     "hdr10 png: the cICP CRC is the constant R4 hard-codes, 0x4d2323fe");
            c.expect(ck[3].len == 0 && PngBe32(&f[ck[3].data]) == 0xAE426082u, "hdr10 png: IEND, CRC 0xAE426082");

            std::vector<uint8_t> raw;
            size_t blocks = 0;
            c.expect(InflateStored(&f[ck[2].data], ck[2].len, raw, blocks) && blocks == 1 && raw.size() == 2 * (1 + 3 * 6),
                     "hdr10 png: IDAT is one zlib stored block, Adler-32 right, 2 scanlines of 1 + 3*6 bytes");
            if (raw.size() != 2 * 19)
                return;
            // Row 0: filter 0, then black, white, red - big-endian samples, 10 -> 16 bits by bit replication.
            static const uint8_t row0[19] = {0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
            c.expect(memcmp(raw.data(), row0, 19) == 0, "hdr10 png: row 0 = black, white (all 0xFFFF), red 0xFFFF,0,0 in R,G,B order");
            // Row 1: green, blue, then R=1 -> 0x0040, G=512 -> 0x8020, B=1022 -> 0xFFBF (hi byte first). Alpha is dropped.
            static const uint8_t row1[19] = {0, 0, 0, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0x00, 0x40, 0x80, 0x20, 0xFF, 0xBF};
            c.expect(memcmp(raw.data() + 19, row1, 19) == 0,
                     "hdr10 png: row 1 = green, blue, and the mixed pixel 0x0040 / 0x8020 / 0xFFBF (big-endian)");

            // Wide enough that the scanline stream needs two stored blocks (100 rows of 1201 bytes = 120100 > 65535).
            {
                const u32 w = 200, h = 100;
                std::vector<uint32_t> img(size_t(w) * h);
                for (u32 i = 0; i < img.size(); ++i)
                    img[i] = A2B10(i & 1023u, (i * 7u) & 1023u, (i * 13u + 5u) & 1023u);
                xr_vector<u8> big;
                const bool bigOk = r5_hdr10_encode_png16(img.data(), w, h, big);
                std::vector<uint8_t> bf(big.begin(), big.end());
                std::vector<PngChunk> bk;
                std::vector<uint8_t> braw;
                size_t bblocks = 0;
                bool good = bigOk && PngChunks(bf, bk) && bk.size() == 4 && bk[2].type == "IDAT" &&
                            InflateStored(&bf[bk[2].data], bk[2].len, braw, bblocks) && bblocks == 2 && braw.size() == size_t(h) * 1201;
                bool pixelsOk = good;
                for (u32 y = 0; pixelsOk && y < h; ++y)
                {
                    const uint8_t* row = &braw[size_t(y) * 1201];
                    pixelsOk = row[0] == 0;
                    for (u32 x = 0; pixelsOk && x < w; ++x)
                        for (u32 ch = 0; ch < 3; ++ch)
                        {
                            const uint32_t v = (img[size_t(y) * w + x] >> (10 * ch)) & 1023u;
                            const uint32_t s = (v << 6) | (v >> 4);
                            const uint8_t* q = row + 1 + (size_t(x) * 3 + ch) * 2;
                            if (q[0] != (s >> 8) || q[1] != (s & 0xFF))
                                pixelsOk = false;
                        }
                }
                c.expect(good && pixelsOk, "hdr10 png: a 200x100 image spans two stored blocks and every sample round-trips");
            }

            // Refusals leave nothing behind.
            xr_vector<u8> junk(4, 1);
            c.expect(!r5_hdr10_encode_png16(nullptr, 3, 2, junk) && junk.empty(), "hdr10 png: null pixels refused, output cleared");
            junk.assign(4, 1);
            c.expect(!r5_hdr10_encode_png16(px, 0, 2, junk) && junk.empty() && !r5_hdr10_encode_png16(px, 3, 0, junk),
                     "hdr10 png: a zero width or height is refused");

            // PQ -> SDR: BGRA dwords (blue in byte 0, red in byte 2, alpha 0xFF), R4's math at its default nits.
            const uint32_t in[6] = {A2B10(0, 0, 0, 0), A2B10(1023, 1023, 1023, 3), A2B10(1023, 0, 0, 0),
                                    A2B10(0, 1023, 0, 1), A2B10(0, 0, 1023, 2), A2B10(1023, 0, 0, 3)};
            uint32_t sdr[7];
            for (uint32_t& v : sdr)
                v = 0xDEADBEEFu;
            r5_hdr10_to_sdr_bgra(in, 3, 2, sdr);
            c.expect(sdr[0] == 0xFF000000u, "hdr10 sdr: PQ black -> 0xFF000000 (opaque black)");
            c.expect(sdr[1] == 0xFFFFFFFFu, "hdr10 sdr: PQ white (all 1023) -> 0xFFFFFFFF");
            c.expect(sdr[2] == 0xFFFF0000u && (sdr[2] >> 16 & 0xFF) == 0xFF && (sdr[2] & 0xFF) == 0,
                     "hdr10 sdr: pure red -> 0xFFFF0000, red in byte 2 of the BGRA dword");
            c.expect(sdr[3] == 0xFF00FF00u, "hdr10 sdr: pure green -> 0xFF00FF00");
            c.expect(sdr[4] == 0xFF0000FFu, "hdr10 sdr: pure blue -> 0xFF0000FF, blue in byte 0");
            c.expect(sdr[5] == sdr[2], "hdr10 sdr: the input alpha bits do not reach the output");
            c.expect(sdr[6] == 0xDEADBEEFu, "hdr10 sdr: writes exactly width * height pixels");

            // 203 nits is PQ code ~593: with SDR white at 203 nits a neutral grey stays neutral and lands at white.
            const uint32_t grey = A2B10(593, 593, 593);
            uint32_t g = 0;
            r5_hdr10_to_sdr_bgra(&grey, 1, 1, &g, 203.f, 203.f);
            const uint32_t gb = g & 0xFF, gg = g >> 8 & 0xFF, gr = g >> 16 & 0xFF;
            c.expect(g >> 24 == 0xFF && gr >= 252 && gg >= 252 && gb >= 252 && std::max({gr, gg, gb}) - std::min({gr, gg, gb}) <= 2,
                     "hdr10 sdr: 203-nit PQ grey at ui_nits 203 stays neutral and reaches SDR white");
            // Darker code, darker output, monotonically.
            const uint32_t dim = A2B10(300, 300, 300), mid = A2B10(450, 450, 450);
            uint32_t dm[2] = {0, 0};
            r5_hdr10_to_sdr_bgra(&dim, 1, 1, &dm[0], 203.f, 203.f);
            r5_hdr10_to_sdr_bgra(&mid, 1, 1, &dm[1], 203.f, 203.f);
            c.expect((dm[0] & 0xFF) < (dm[1] & 0xFF) && (dm[1] & 0xFF) < gb && (dm[0] & 0xFF) > 0,
                     "hdr10 sdr: output rises with the PQ code (300 < 450 < 593), no clipping in the darks");

            // Roll-off: with ui_nits below the whitepoint the extended-Reinhard knee is live (t_peak > 1),
            // so a pixel well above SDR white must still sit below the peak instead of clipping with it.
            // 200 nits UI white, 1000 nit whitepoint: code 650 (~350 nits) lands under 255, code 769 (1000 nits) is the peak.
            {
                const uint32_t hi = A2B10(769, 769, 769), lo = A2B10(650, 650, 650);
                uint32_t o[2] = {0, 0};
                r5_hdr10_to_sdr_bgra(&lo, 1, 1, &o[0], 200.f, 1000.f);
                r5_hdr10_to_sdr_bgra(&hi, 1, 1, &o[1], 200.f, 1000.f);
                c.expect((o[0] & 0xFF) < (o[1] & 0xFF) && (o[1] & 0xFF) >= 254,
                         "hdr10 sdr: 200/1000-nit roll-off keeps a 350-nit pixel below the 1000-nit peak instead of clipping both");
            }

            // A NaN whitepoint fails the roll-off comparison and must fall back to SDR white (no roll-off),
            // not poison the LUT index: the output equals the whitepoint-equals-white result exactly.
            {
                const uint32_t hi = A2B10(769, 769, 769);
                uint32_t nan_out = 0, white_out = 0;
                r5_hdr10_to_sdr_bgra(&hi, 1, 1, &nan_out, 200.f, std::numeric_limits<float>::quiet_NaN());
                r5_hdr10_to_sdr_bgra(&hi, 1, 1, &white_out, 200.f, 200.f);
                c.expect(nan_out == white_out && (nan_out >> 24) == 0xFF,
                         "hdr10 sdr: a NaN whitepoint behaves as SDR white (no roll-off, opaque output)");
            }

            // The screenshot path converts in place (input and output are the same buffer): it must match the separate-buffer result.
            {
                uint32_t inplace[6];
                memcpy(inplace, in, sizeof(inplace));
                r5_hdr10_to_sdr_bgra(inplace, 3, 2, inplace);
                c.expect(memcmp(inplace, sdr, 6 * sizeof(uint32_t)) == 0,
                         "hdr10 sdr: converting in place (in == out) equals the separate-buffer result");
            }
        }
        // HDR10 selftest block end

        void RunShimCases(Checker& c)
        {
            for (const ShimCase& s : kShimCases)
            {
                xr_string out;
                const bool applied = CShaderShimVK::Apply(s.shader, s.in, UINT(strlen(s.in)), s.topLevel, out);
                const bool ok = (out == s.out) && applied == s.applied;
                c.expect(ok, s.name);
                if (!ok)
                    printf("      applied=%d (want %d)\n      got:  %s\n      want: %s\n", int(applied), int(s.applied),
                           out.c_str(), s.out);

                // Idempotent: the output of a rewrite is a fixed point of the shim.
                if (s.applied)
                {
                    xr_string again;
                    const bool reapplied = CShaderShimVK::Apply(s.shader, s.out, UINT(strlen(s.out)), s.topLevel, again);
                    const bool fixed = !reapplied && again == s.out;
                    c.expect(fixed, std::string(s.name) + " (idempotent)");
                    if (!fixed)
                        printf("      second pass changed it:\n      got: %s\n", again.c_str());
                }
            }
            c.expect(CShaderShimVK::IsDepthOnlyCasterPs("r3/shadow_direct_base_aref.ps"), "IsDepthOnlyCasterPs by name");
            c.expect(!CShaderShimVK::IsDepthOnlyCasterPs("r3/dumb.ps"), "IsDepthOnlyCasterPs rejects other names");
            c.expect(CShaderShimVK::IsDepthOnlyCasterPs("shadow_direct_base_aref") &&
                         CShaderShimVK::IsDepthOnlyCasterPs("r3\\shadow_direct_base_aref.ps"),
                     "IsDepthOnlyCasterPs takes the bare engine name and either path separator");
            c.expect(!CShaderShimVK::IsDepthOnlyCasterPs("r3/my_shadow_direct_base_aref.ps") &&
                         !CShaderShimVK::IsDepthOnlyCasterPs("r3/shadow_direct_base_aref_x.ps"),
                     "IsDepthOnlyCasterPs compares the whole base name");
            // rule 5 is name-gated: none of the mask shaders may ever land in the gate (it strips SV_Target)
            static const char* const kMaskNames[] = {"r3/bus_mask.ps", "r3/bus_mask_blend.ps", "r3/bus_mask_cutout.ps",
                                                     "r3/bus_mask_particle.ps", "r3/bus_mask_particle_add.ps",
                                                     "r3/bus_mask_particle_alpha_add.ps", "r3/bus_hidden_resolve.ps"};
            bool gated = false;
            for (const char* n : kMaskNames)
                gated = gated || CShaderShimVK::IsDepthOnlyCasterPs(n);
            c.expect(!gated, "no bus mask shader is in rule 5's depth-only caster gate");
        }

        // Rule 8 (atan2 -> r5_atan2_fxc): the helper prefix is the rule's own text, so the cases compare the part
        // after its "#line 1" line and check the prefix separately.
        void RunAtan2Cases(Checker& c)
        {
            static const char kMarker[] = "#line 1\n";
            struct Case
            {
                const char* name;
                bool topLevel;
                const char* in;
                const char* body; // expected text after the helper; nullptr = untouched
            };
            static const Case cases[] = {
                {"R8 scalar call", true,
                 "float f(float a, float b) { return atan2(a, b); }",
                 "float f(float a, float b) { return r5_atan2_fxc(a, b); }"},
                {"R8 vector call, whitespace before the paren, several calls per line, nested", true,
                 "float4 f() { return atan2(a, b).xxxx + atan2 \t(c.xy, atan2(d, e)).xyxy + atan2\n(g.xyz, h.xyz).xyzx; }",
                 "float4 f() { return r5_atan2_fxc(a, b).xxxx + r5_atan2_fxc \t(c.xy, r5_atan2_fxc(d, e)).xyxy + r5_atan2_fxc\n(g.xyz, h.xyz).xyzx; }"},
                {"R8 an include is rewritten too", false,
                 "float3 gbuf_n(float3 n) { float3 r; r.x = atan2(n.y, n.x) / 3.14159f; return r; }\n",
                 "float3 gbuf_n(float3 n) { float3 r; r.x = r5_atan2_fxc(n.y, n.x) / 3.14159f; return r; }\n"},
                {"R8 look-alike identifiers, atan, a member, a bare name, comments and strings are not calls", true,
                 "float f() { return my_atan2(a, b) + atan2_lut[0] + atan2f(a, b) + atan(a) + v.atan2(a, b); }\n"
                 "float atan2_scale;\nfloat g = atan2;\n// atan2(a, b)\n/* atan2(a, b) */\nconst string s = \"atan2(a, b)\";\n",
                 nullptr},
                {"R8 a call in code next to one in a comment: only the code one", true,
                 "float f() { return atan2(a, b); } // not atan2(c, d)\n",
                 "float f() { return r5_atan2_fxc(a, b); } // not atan2(c, d)\n"},
                {"R8 a #define / #undef of the name is not rewritten", true,
                 "#define atan2(y, x) my_atan2(y, x)\n  #  define   atan2 (y, x) my_atan2(y, x)\n#undef atan2\n",
                 nullptr},
                {"R8 a function named atan2 is not rewritten, whatever its return type", true,
                 "float atan2(float y, float x) { return y; }\nfloat3 atan2(float3 y, float3 x);\nvoid  atan2 (int a);\n"
                 "min16float4x4 atan2(min16float4x4 m);\n",
                 nullptr},
                {"R8 a file that defines its own atan2 keeps every call on that definition", true,
                 "float f() { return atan2(a, b); }\n#define atan2(y, x) 0\n"
                 "float g() { return atan2(a, b) + h(atan2(c, d)); }\n",
                 nullptr},
                {"R8 an object-like #define of atan2 keeps every call on it", true,
                 "#define atan2 my_atan2\nfloat f() { return atan2(a, b); }\n",
                 nullptr},
                {"R8 a file with its own atan2 function keeps every call on it", true,
                 "float atan2(float y, float x) { return y; }\nfloat f() { return atan2(a, b); }\n",
                 nullptr},
                {"R8 a call after a non-type word (return, an operator) is not a declaration", true,
                 "float f() { return atan2(a, b); }\nfloat g() { float r = 1.0f + atan2(a, b); return r; }\n",
                 "float f() { return r5_atan2_fxc(a, b); }\nfloat g() { float r = 1.0f + r5_atan2_fxc(a, b); return r; }\n"},
            };

            for (const Case& t : cases)
            {
                xr_string out;
                const bool applied = CShaderShimVK::Apply("r3/x.ps", t.in, UINT(strlen(t.in)), t.topLevel, out);
                if (!t.body)
                {
                    const bool ok = !applied && out == t.in;
                    c.expect(ok, t.name);
                    if (!ok)
                        printf("      applied=%d got: %s\n", int(applied), out.c_str());
                    continue;
                }
                const size_t marker = out.find(kMarker);
                const xr_string prefix = marker == xr_string::npos ? xr_string() : out.substr(0, marker + sizeof(kMarker) - 1);
                const xr_string body = marker == xr_string::npos ? out : out.substr(marker + sizeof(kMarker) - 1);
                const bool ok = applied && marker != xr_string::npos && body == t.body;
                c.expect(ok, t.name);
                if (!ok)
                    printf("      applied=%d\n      got:  %s\n      want body: %s\n", int(applied), out.c_str(), t.body);

                // the helper: guarded, defined once, FXC's five polynomial coefficients, one overload per vector width
                auto count = [&](const char* needle)
                {
                    size_t n = 0;
                    for (size_t at = prefix.find(needle); at != xr_string::npos; at = prefix.find(needle, at + 1))
                        ++n;
                    return n;
                };
                const bool helperOk = prefix.compare(0, 21, "#ifndef R5_ATAN2_FXC\n") == 0 && count("float r5_atan2_fxc(float r5_y") == 1 &&
                                      count("float2 r5_atan2_fxc(") == 1 && count("float3 r5_atan2_fxc(") == 1 && count("float4 r5_atan2_fxc(") == 1 &&
                                      count("0.020835f") == 1 && count("-0.085133f") == 1 && count("0.180141f") == 1 && count("-0.330299f") == 1 &&
                                      count("0.999866f") == 1;
                c.expect(helperOk, std::string(t.name) + " (helper text)");

                xr_string again;
                const bool reapplied = CShaderShimVK::Apply("r3/x.ps", out.c_str(), UINT(out.size()), t.topLevel, again);
                c.expect(!reapplied && again == out, std::string(t.name) + " (idempotent)");
            }

            // a UTF-8 BOM stays at offset 0: DXC only honours it there
            {
                const char in[] = "\xEF\xBB\xBF"
                                  "float f() { return atan2(a, b); }";
                xr_string out;
                const bool applied = CShaderShimVK::Apply("r3/x.ps", in, UINT(sizeof(in) - 1), false, out);
                c.expect(applied && out.compare(0, 3, "\xEF\xBB\xBF") == 0 && out.compare(3, 20, "#ifndef R5_ATAN2_FXC") == 0,
                         "R8 the helper goes after a UTF-8 BOM");
            }
        }

        // ---------------------------------------------------------------------------
        // 2. VFS, scripts, binding math
        // ---------------------------------------------------------------------------
        bool WriteTextFile(const fs::path& path, const char* text)
        {
            std::error_code ec;
            fs::create_directories(path.parent_path(), ec);
            FILE* f = fopen(path.string().c_str(), "wb");
            if (!f)
                return false;
            fwrite(text, 1, strlen(text), f);
            fclose(f);
            return true;
        }

        void RunVfsCases(Checker& c)
        {
            c.expect(ToLowerSlash(".\\.\\R3\\A.PS") == "r3/a.ps", "ToLowerSlash strips ./ and folds case");

            std::error_code ec;
            const fs::path root = fs::temp_directory_path(ec) / ("r5v_selftest_" + std::to_string(GetCurrentProcessId()));
            fs::remove_all(root, ec);
            const bool staged =
                WriteTextFile(root / "base" / "r3" / "a.ps", "base_a") &&
                WriteTextFile(root / "base" / "r3" / "common.h", "base_common") &&
                WriteTextFile(root / "base" / "shared" / "c.h", "base_c") &&
                WriteTextFile(root / "mods" / "ModA" / "gamedata" / "shaders" / "r3" / "a.ps", "mod_a") &&
                WriteTextFile(root / "ov" / "gamedata" / "shaders" / "r3" / "common.h", "ov_common") &&
                WriteTextFile(root / "vfs.txt",
                              "Data\\gamedata\\shaders\\r3\\a.ps\t(ModA)\r\n"
                              "Data\\gamedata\\shaders\\r3\\missing.ps\t(ModA)\r\n"
                              "Data\\tools\\_unpacked\\shaders\\r3\\common.h\t(data)\r\n"
                              "Data\\gamedata\\scripts\\x.script\t(ModA)\r\n");
            c.expect(staged, "VFS: staged the temp tree");
            if (staged)
            {
                Vfs vfs;
                VfsStats st;
                std::string err, text;
                c.expect(vfs.AddBase((root / "base").string(), st, err), "VFS: AddBase");
                c.expect(vfs.Read("r3/a.ps", text) && text == "base_a", "VFS: base file readable");
                c.expect(vfs.AddVfsTxt((root / "vfs.txt").string(), (root / "mods").string(), st, err), "VFS: AddVfsTxt");
                c.expect(vfs.Read("r3/a.ps", text) && text == "mod_a", "VFS: vfs.txt winner replaces the base file");
                c.expect(st.fromMods == 1 && st.missing == 1 && st.vfsEntries == 2,
                         "VFS: one winner resolved, one missing; lines outside gamedata\\shaders are not shader winners");
                c.expect(vfs.AddOverlay((root / "ov").string(), st, err), "VFS: AddOverlay");
                c.expect(vfs.Read("r3/common.h", text) && text == "ov_common", "VFS: overlay (accepts gamedata\\shaders) wins");

                std::string key;
                c.expect(vfs.ResolveInclude(".\\Common.h", key) && key == "r3/common.h", "VFS: include resolves r3/ first");
                c.expect(vfs.ResolveInclude(".\\.\\shared\\c.h", key) && key == "shared/c.h",
                         "VFS: include falls back to the literal path");
                c.expect(!vfs.ResolveInclude("nothere.h", key), "VFS: unknown include is not found");

                Vfs wrong;
                VfsStats ws;
                c.expect(!wrong.AddBase((root / "mods").string(), ws, err), "VFS: a base without r3 is refused");
                c.expect(!wrong.AddOverlay((root / "mods").string(), ws, err), "VFS: an overlay without r1/r2/r3 is refused");
                c.expect(!wrong.AddVfsTxt((root / "vfs.txt").string(), (root / "nomods").string(), ws, err),
                         "VFS: a mods directory that resolves no winner is refused");
            }
            fs::remove_all(root, ec);

            std::vector<PassPair> pairs;
            ParseScriptPairs("r3/t.s",
                             "function normal(shader, t_base)\n"
                             "\tshader:begin\t(\"accum_volumetric\", \"accum_volumetric\")\n"
                             "\t-- shader:begin(\"gone\", \"gone\")\n"
                             "\tshader:begin ( \"dx11\\\\tess\" , 'gs_name' ,\n \"ps_name\" )\n"
                             "end\n",
                             pairs);
            c.expect(pairs.size() == 2, "script: two begin() calls, the commented one skipped");
            if (pairs.size() == 2)
            {
                c.expect(pairs[0].vs == "accum_volumetric" && pairs[0].ps == "accum_volumetric" && pairs[0].line == 2,
                         "script: first pair and its line");
                c.expect(ToLowerSlash(pairs[1].vs) == "dx11/tess" && pairs[1].ps == "ps_name" && pairs[1].gs == "gs_name",
                         "script: escaped backslash, single quotes, (vs, gs, ps) across lines");
            }

            // binding windows: 3 classes x 6 stages x 128 slots from 512, b windows of 16 from 256
            c.expect(r5_vk_resource_binding_base(R5_VK_RESOURCE_TEXTURE, R5_VK_STAGE_VERTEX) == 640, "binding: t vertex");
            c.expect(r5_vk_resource_binding_base(R5_VK_RESOURCE_SAMPLER, R5_VK_STAGE_PIXEL) == 1280, "binding: s pixel");
            c.expect(r5_vk_resource_binding_base(R5_VK_RESOURCE_UAV, R5_VK_STAGE_GEOMETRY) == 2304, "binding: u geometry");
            c.expect(r5_vk_b_binding_base(R5_VK_STAGE_VERTEX) == 256 && r5_vk_b_binding_base(R5_VK_STAGE_HULL) == 304,
                     "binding: b vertex/hull");
            R5_VK_StageOrdinal stage = R5_VK_STAGE_PIXEL;
            c.expect(r5_vk_stage_from_profile("hs_5_0", stage) && stage == R5_VK_STAGE_HULL, "binding: profile -> stage");
            c.expect(!r5_vk_stage_from_profile("xx_5_0", stage) && !r5_vk_stage_from_profile(nullptr, stage),
                     "binding: bad profile refused");
            // too short to carry the "_s_" separator: refused without reading past the terminator
            c.expect(!r5_vk_stage_from_profile("", stage) && !r5_vk_stage_from_profile("v", stage) &&
                         !r5_vk_stage_from_profile("vs", stage),
                     "binding: empty / one- / two-character profile refused");
        }

        // ---------------------------------------------------------------------------
        // 3 + 4. live DXC
        // ---------------------------------------------------------------------------
        struct LiveCase
        {
            const char* name;
            const char* shader;
            const char* target;
            const char* source;
        };

        const LiveCase kLiveCases[] =
            {
                {"live R4: unused loose TEXCOORD0 next to p_flat compiles", "models_lfo_light_dot_weapons.ps", "ps_5_0",
                 "struct p_flat { float2 tcdh : TEXCOORD0; float4 position : TEXCOORD1; float3 N : TEXCOORD2; };\n"
                 "float4 main(p_flat I, float4 pos2d: SV_Position, float2 tc0: TEXCOORD0): SV_Target"
                 " { return float4(I.tcdh, pos2d.xy); }\n"},
                {"live R1: Load(coord, int2(i,0)) in a loop compiles", "x.ps", "ps_5_0",
                 "Texture2D t;\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { float4 r = 0;"
                 " for (int i = -1; i <= 1; ++i) r += t.Load(int3(pos.xy,0), int2(i, 0)); return r; }\n"},
                {"live R1: Texture2DArray int4 coordinate with int2 offset in a loop compiles", "x.ps", "ps_5_0",
                 "Texture2DArray t;\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { float4 r = 0;"
                 " for (int i = -1; i <= 1; ++i) r += t.Load(int4(pos.xy,0,0), int2(i, 0)); return r; }\n"},
                {"live R1: Texture2DArray int4 variable coordinate with int2 offset in a loop compiles", "x.ps", "ps_5_0",
                 "Texture2DArray t;\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { float4 r = 0; int4 c = int4(pos.xy,0,0);"
                 " for (int i = -1; i <= 1; ++i) r += t.Load(c, int2(i, 0)); return r; }\n"},
                {"live R2: [unroll (N[1])] compiles", "x.ps", "ps_5_0",
                 "Texture2D t;\n"
                 "static const int N[2] = {2,3};\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { float4 r = 0;"
                 " [unroll (N[1])] for (int i = 0; i < 3; ++i) r += t.Load(int3(pos.xy,0)); return r; }\n"},
                {"live bus: uint4 / float4[] / float4x4 cbuffer lanes and Buffer<uint4> compile", "bus_lanes.ps", "ps_5_0",
                 "uniform uint4 bus_u;\n"
                 "uniform float4 bus_arr[8];\n"
                 "uniform float4x4 bus_m;\n"
                 "Buffer<uint4> bus_buf : register(t2);\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target\n"
                 "{ return float4(bus_u) + bus_arr[(uint)pos.x & 7u] + mul(bus_m, pos) + float4(bus_buf[0]); }\n"},
                {"live bus: uint[] / float2[] / float3x4 / float2x4 / float4x4[] cbuffer lanes compile", "bus_lane_shapes.ps", "ps_5_0",
                 "uniform uint bus_ids[4];\n"
                 "uniform float2 bus_pairs[3];\n"
                 "uniform float3x4 bus_m34;\n"
                 "uniform float2x4 bus_m24;\n"
                 "uniform float4x4 bus_ms[2];\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target\n"
                 "{ uint i = (uint)pos.x & 3u; return float4(bus_pairs[i % 3u], 0, 0) + float4(mul(bus_m34, pos), 0) + float4(mul(bus_m24, pos), 0, 0)"
                 " + mul(bus_ms[i & 1u], pos) + float(bus_ids[i]); }\n"},
                {"live bus: SV_Depth-only pixel shader (no colour output) compiles", "bus_hidden_resolve.ps", "ps_5_0",
                 "float main(float4 pos : SV_Position) : SV_Depth { return pos.z; }\n"},
                {"live R3: [partitioning(\"pow2\")] hull shader compiles", "x.hs", "hs_5_0",
                 "struct VS_OUT { float4 p : POSITION; };\n"
                 "struct HS_CONST { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };\n"
                 "HS_CONST pc(InputPatch<VS_OUT,3> patch) { HS_CONST o; o.edges[0]=1; o.edges[1]=1; o.edges[2]=1; o.inside=1; return o; }\n"
                 "[domain(\"tri\")] [partitioning(\"pow2\")] [outputtopology(\"triangle_cw\")] [outputcontrolpoints(3)]"
                 " [patchconstantfunc(\"pc\")]\n"
                 "VS_OUT main(InputPatch<VS_OUT,3> patch, uint i : SV_OutputControlPointID) { return patch[i]; }\n"},
        };

        bool BuildStage(DxcWorker& worker, const Vfs& vfs, const char* name, const char* source, const char* target,
                        StageInfo& info, std::string& err)
        {
            std::vector<uint8_t> spirv;
            std::string errors;
            const DefineList none;
            if (worker.Compile(vfs, name, source, target, none, 1, spirv, errors) != DxcWorker::COMPILED)
            {
                err = errors;
                return false;
            }
            R5_VK_StageOrdinal stage = R5_VK_STAGE_PIXEL;
            r5_vk_stage_from_profile(target, stage);
            info.compiled = true;
            return ReflectSpirv(spirv, stage, info, err);
        }

        // Names of the standalone sampler bindings a compiled pixel shader reflects.
        bool ReflectedSamplers(DxcWorker& worker, const Vfs& vfs, const char* name, const char* source,
                               std::vector<std::string>& out, std::string& err)
        {
            std::vector<uint8_t> spirv;
            const DefineList none;
            if (worker.Compile(vfs, name, source, "ps_5_0", none, 1, spirv, err) != DxcWorker::COMPILED)
                return false;
            SpvReflectShaderModule module;
            if (spvReflectCreateShaderModule(spirv.size(), spirv.data(), &module) != SPV_REFLECT_RESULT_SUCCESS)
            {
                err = "spvReflectCreateShaderModule failed";
                return false;
            }
            uint32_t count = 0;
            spvReflectEnumerateDescriptorBindings(&module, &count, nullptr);
            std::vector<SpvReflectDescriptorBinding*> bindings(count);
            if (count)
                spvReflectEnumerateDescriptorBindings(&module, &count, bindings.data());
            for (const SpvReflectDescriptorBinding* b : bindings)
                if (b && b->name && b->descriptor_type == SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLER)
                    out.push_back(b->name);
            spvReflectDestroyShaderModule(&module);
            return true;
        }

        // One named binding of a compiled module as spirv-reflect sees it: the descriptor type and, for a
        // storage image or storage texel buffer, the OpTypeImage format the engine decodes into a channel count.
        struct ReflectedBinding
        {
            std::string name;
            SpvReflectDescriptorType type;
            SpvImageFormat format;
            uint32_t binding;
        };

        bool ReflectBindingsOfSpirv(const std::vector<uint8_t>& spirv, std::vector<ReflectedBinding>& out, std::string& err)
        {
            SpvReflectShaderModule module;
            if (spvReflectCreateShaderModule(spirv.size(), spirv.data(), &module) != SPV_REFLECT_RESULT_SUCCESS)
            {
                err = "spvReflectCreateShaderModule failed";
                return false;
            }
            uint32_t count = 0;
            spvReflectEnumerateDescriptorBindings(&module, &count, nullptr);
            std::vector<SpvReflectDescriptorBinding*> bindings(count);
            if (count)
                spvReflectEnumerateDescriptorBindings(&module, &count, bindings.data());
            for (const SpvReflectDescriptorBinding* b : bindings)
                if (b && b->name)
                    out.push_back({b->name, b->descriptor_type, b->image.image_format, b->binding});
            spvReflectDestroyShaderModule(&module);
            return true;
        }

        bool ReflectedBindings(DxcWorker& worker, const Vfs& vfs, const char* name, const char* source, const char* target,
                               std::vector<ReflectedBinding>& out, std::string& err)
        {
            std::vector<uint8_t> spirv;
            const DefineList none;
            if (worker.Compile(vfs, name, source, target, none, 1, spirv, err) != DxcWorker::COMPILED)
                return false;
            return ReflectBindingsOfSpirv(spirv, out, err);
        }

        // Mirror of r5_spirv_has_discard (vkShaderModules.cpp, behind VK_HW::ModuleHasDiscard): whether a
        // module can discard a fragment (OpKill / OpTerminateInvocation / OpDemoteToHelperInvocation) or
        // writes depth (BuiltIn FragDepth). The pipeline layer drops the pixel stage of a
        // zero-colour-attachment draw unless this is true, so a mask or resolve shader that has to run in a
        // depth-only scope must answer true. vkShaderModules.cpp cannot be compiled here (it needs the
        // engine); if its criterion changes, change this too.
        struct SpirvDepthEffect
        {
            bool discards = false;
            bool fragDepth = false;
            bool kept() const
            {
                return discards || fragDepth;
            }
        };

        SpirvDepthEffect ScanSpirvDepthEffect(const std::vector<uint8_t>& spirv)
        {
            SpirvDepthEffect r;
            if (spirv.size() < 20)
                return r;
            const uint32_t* words = reinterpret_cast<const uint32_t*>(spirv.data());
            const size_t total = spirv.size() / 4;
            size_t i = 5;
            while (i < total)
            {
                const uint32_t opcode = words[i] & 0xFFFFu;
                const uint32_t count = words[i] >> 16;
                if (count == 0 || count > total - i)
                    break;
                if (opcode == 252 || opcode == 4416 || opcode == 5380)
                    r.discards = true;
                if (opcode == 71 && count >= 4 && i + 3 < total && words[i + 2] == 11 && words[i + 3] == 22)
                    r.fragDepth = true;
                i += count;
            }
            return r;
        }

        // A compiled pixel shader as the mask code sees it.
        struct PsBuild
        {
            StageInfo info;
            std::vector<ReflectedBinding> bindings;
            SpirvDepthEffect depth;
            std::string err;
        };

        bool CompilePsFromVfs(DxcWorker& worker, const Vfs& vfs, const std::string& key, PsBuild& out)
        {
            std::string source;
            if (!vfs.Read(key, source))
            {
                out.err = "not in the VFS: " + key;
                return false;
            }
            std::vector<uint8_t> spirv;
            const DefineList none;
            if (worker.Compile(vfs, key, source, "ps_5_0", none, 1, spirv, out.err) != DxcWorker::COMPILED)
                return false;
            out.info.compiled = true;
            if (!ReflectSpirv(spirv, R5_VK_STAGE_PIXEL, out.info, out.err))
                return false;
            out.depth = ScanSpirvDepthEffect(spirv);
            return ReflectBindingsOfSpirv(spirv, out.bindings, out.err);
        }

        const ReflectedBinding* FindBinding(const std::vector<ReflectedBinding>& v, const char* name)
        {
            for (const ReflectedBinding& b : v)
                if (b.name == name)
                    return &b;
            return nullptr;
        }

        // The shader bus buffer lanes and UAV outputs: sources shaped like the lane shaders a script
        // registers, compiled through the live DXC path, and the descriptor type and storage format each reflects.
        // Most formats are annotated with [[vk::image_format]]: with -fspv-use-unknown-image-format an unannotated
        // RWBuffer<uint> would be an Unknown format (four components, no atomics), so the shim (rule 7) names the
        // format of an unannotated RWBuffer<T> itself; the "unannotated" cases below pin that.
        struct BusBindingCase
        {
            const char* name;
            const char* shader;
            const char* target;
            const char* source;
            const char* binding;
            SpvReflectDescriptorType type;
            bool checkFormat;
            SpvImageFormat format;
        };

        const BusBindingCase kBusBindingCases[] =
            {
                {"live bus: Buffer<float4> reads as a uniform texel buffer", "bus_buf_f.ps", "ps_5_0",
                 "Buffer<float4> bus_f : register(t1);\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { return bus_f[(uint)pos.x & 7u]; }\n",
                 "bus_f", SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, false, SpvImageFormatUnknown},
                {"live bus: Buffer<uint4> reads as a uniform texel buffer", "bus_buf_u.ps", "ps_5_0",
                 "Buffer<uint4> bus_u : register(t2);\n"
                 "float4 main(float4 pos : SV_Position) : SV_Target { return float4(bus_u[(uint)pos.x & 7u]); }\n",
                 "bus_u", SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, false, SpvImageFormatUnknown},
                {"live bus: RWBuffer<uint> InterlockedAdd is a storage texel buffer of r32ui", "bus_cs_buf.cs", "cs_5_0",
                 "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> bus_c : register(u0);\n"
                 "[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID)\n"
                 "{ uint old; InterlockedAdd(bus_c[id.x & 7u], 1u, old); }\n",
                 "bus_c", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatR32ui},
                {"live bus: RWBuffer<float4> write is a storage texel buffer of rgba32f", "bus_cs_buf_f.cs", "cs_5_0",
                 "[[vk::image_format(\"rgba32f\")]] RWBuffer<float4> bus_o : register(u0);\n"
                 "[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_o[id.x] = float4(id.x, 0, 0, 1); }\n",
                 "bus_o", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatRgba32f},
                {"live bus: RWBuffer<uint4> write is a storage texel buffer of rgba32ui", "bus_cs_buf_u.cs", "cs_5_0",
                 "[[vk::image_format(\"rgba32ui\")]] RWBuffer<uint4> bus_a : register(u0);\n"
                 "[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_a[0] = uint4(1, 1, 1, 0); }\n",
                 "bus_a", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatRgba32ui},
                {"live bus: UNANNOTATED RWBuffer<uint> InterlockedAdd is a storage texel buffer of r32ui (one component)",
                 "bus_cs_buf_un.cs", "cs_5_0",
                 "RWBuffer<uint> bus_c : register(u0);\n"
                 "[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID)\n"
                 "{ uint old; InterlockedAdd(bus_c[id.x & 7u], 1u, old); }\n",
                 "bus_c", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatR32ui},
                {"live bus: UNANNOTATED globallycoherent RWBuffer<uint> InterlockedAdd is r32ui", "bus_cs_buf_gc.cs", "cs_5_0",
                 "globallycoherent RWBuffer<uint> bus_c : register(u0);\n"
                 "[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID)\n"
                 "{ uint old; InterlockedAdd(bus_c[id.x & 7u], 1u, old); }\n",
                 "bus_c", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatR32ui},
                {"live bus: UNANNOTATED RWBuffer<uint4> write is a storage texel buffer of rgba32ui", "bus_cs_buf_u4.cs", "cs_5_0",
                 "RWBuffer<uint4> bus_a : register(u0);\n"
                 "[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_a[0] = uint4(1, 1, 1, 0); }\n",
                 "bus_a", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatRgba32ui},
                {"live bus: UNANNOTATED RWBuffer<float4> write is a storage texel buffer of rgba32f", "bus_cs_buf_f4.cs", "cs_5_0",
                 "RWBuffer<float4> bus_o : register(u0);\n"
                 "[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_o[id.x] = float4(id.x, 0, 0, 1); }\n",
                 "bus_o", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, true, SpvImageFormatRgba32f},
                {"live bus: RWTexture2D<float4> write is a storage image of rgba8", "bus_cs_tex.cs", "cs_5_0",
                 "[[vk::image_format(\"rgba8\")]] RWTexture2D<float4> bus_t : register(u0);\n"
                 "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_t[id.xy] = float4(1, 0, 0, 1); }\n",
                 "bus_t", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE, true, SpvImageFormatRgba8},
                {"live bus: RWTexture2D<float4> write beside a Buffer<float4> read is a storage image of rgba16f", "bus_cs_tex_buf.cs", "cs_5_0",
                 "Buffer<float4> bus_in : register(t0);\n"
                 "[[vk::image_format(\"rgba16f\")]] RWTexture2D<float4> bus_t : register(u1);\n"
                 "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_t[id.xy] = bus_in[id.x & 3u]; }\n",
                 "bus_t", SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE, true, SpvImageFormatRgba16f},
        };

        bool HasSeverity(const std::vector<Issue>& issues, Severity sev)
        {
            for (const Issue& i : issues)
                if (i.sev == sev)
                    return true;
            return false;
        }

        // The bus mask shaders through the live DXC path, with the includes they need staged in a temp VFS.
        void RunBusMaskLiveCases(Checker& c, DxcWorker& worker)
        {
            std::error_code ec;
            const fs::path root = fs::temp_directory_path(ec) / ("r5v_selftest_busmask_" + std::to_string(GetCurrentProcessId()));
            fs::remove_all(root, ec);
            struct File
            {
                const char* name;
                const char* text;
            };
            const File files[] = {
                {"bus_mask.ps", kBusMaskPs},
                {"bus_mask_blend.ps", kBusMaskBlendPs},
                {"bus_mask_cutout.ps", kBusMaskCutoutPs},
                {"bus_mask_particle.ps", kBusMaskParticlePs},
                {"bus_mask_particle_add.ps", kBusMaskParticleAddPs},
                {"bus_mask_particle_alpha_add.ps", kBusMaskParticleAlphaAddPs},
                {"bus_hidden_resolve.ps", kBusHiddenResolvePs},
                {"common.h", kStandInCommonH},
                {"common_defines.h", kStandInCommonDefinesH},
                {"particle.ps", kStandInParticlePs},
            };
            bool staged = true;
            for (const File& f : files)
                staged = WriteTextFile(root / "base" / "r3" / f.name, f.text) && staged;
            Vfs vfs;
            VfsStats st;
            std::string err;
            staged = staged && vfs.AddBase((root / "base").string(), st, err);
            c.expect(staged, "bus mask live: staged the bus mask sources in a temp VFS" + (staged ? std::string() : ": " + err));
            if (!staged)
            {
                fs::remove_all(root, ec);
                return;
            }

            auto build = [&](const char* key, PsBuild& b, const char* what)
            {
                const bool ok = CompilePsFromVfs(worker, vfs, key, b);
                c.expect(ok, std::string("bus mask live: ") + what + " compiles and reflects" + (ok ? "" : ": " + b.err));
                c.expect(ok && b.info.drops == 0 && !HasSeverity(b.info.issues, SEV_FAIL),
                         std::string("bus mask live: ") + what + " reflects with no window drop or failure");
                return ok;
            };
            auto expectBinding = [&](const PsBuild& b, const char* name, SpvReflectDescriptorType type, uint32_t binding,
                                     const char* what)
            {
                const ReflectedBinding* hit = FindBinding(b.bindings, name);
                c.expect(hit && hit->type == type && hit->binding == binding,
                         std::string("bus mask live: ") + what + ": '" + name + "' reflects at binding " + std::to_string(binding) +
                             (hit ? " (got " + std::to_string(hit->binding) + ")" : " (missing)"));
            };
            // R5_VK_STAGE_PIXEL window bases, as vkBindingLayout.h states them: t0 = 512, s0 = 1280
            const uint32_t t0 = r5_vk_resource_binding_base(R5_VK_RESOURCE_TEXTURE, R5_VK_STAGE_PIXEL);
            const uint32_t s0 = r5_vk_resource_binding_base(R5_VK_RESOURCE_SAMPLER, R5_VK_STAGE_PIXEL);

            // (a) the hidden depth resolve: no colour output, SV_Depth only. The pipeline layer keeps a zero-colour
            // pixel stage only when the module discards or carries BuiltIn FragDepth; this one is the latter.
            {
                PsBuild b;
                if (build("r3/bus_hidden_resolve.ps", b, "bus_hidden_resolve.ps (SV_Depth only)"))
                {
                    c.expect(b.info.svTargets == 0 && b.info.outputs.empty(),
                             "bus mask live: bus_hidden_resolve.ps writes no colour location");
                    c.expect(b.depth.fragDepth, "bus mask live: bus_hidden_resolve.ps carries BuiltIn FragDepth");
                    c.expect(b.depth.kept(),
                             "bus mask live: bus_hidden_resolve.ps' pixel stage is kept in a zero-colour scope (ModuleHasDiscard)");
                    const ReflectedBinding* pos = FindBinding(b.bindings, "s_position");
                    c.expect(pos && pos->type == SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                             "bus mask live: bus_hidden_resolve.ps reflects s_position as a sampled image");
                }
            }

            // the plain colour mask: one SV_Target, nothing bound, and no depth-visible effect - which is why a mask
            // draw must never be routed into a zero-colour scope (the stage would be dropped)
            {
                PsBuild b;
                if (build("r3/bus_mask.ps", b, "bus_mask.ps"))
                {
                    c.expect(b.info.svTargets == 1 && b.bindings.empty(),
                             "bus mask live: bus_mask.ps writes SV_Target0 and binds nothing");
                    c.expect(!b.depth.kept(),
                             "bus mask live: bus_mask.ps has no discard / FragDepth, so a zero-colour scope omits its stage");
                }
            }

            // (c) explicit register(t0) / register(s0): the cutout and blend masks bind slot 0 whatever the source
            // pass's own slots are
            {
                static const struct
                {
                    const char* key;
                    const char* what;
                } kSlot0[] = {
                    {"r3/bus_mask_cutout.ps", "bus_mask_cutout.ps"},
                    {"r3/bus_mask_blend.ps", "bus_mask_blend.ps"},
                };
                for (const auto& k : kSlot0)
                {
                    PsBuild b;
                    if (!build(k.key, b, k.what))
                        continue;
                    expectBinding(b, "s_base", SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE, t0, k.what);
                    expectBinding(b, "smp_base", SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLER, s0, k.what);
                    c.expect(b.bindings.size() == 2 && b.info.svTargets == 1 && b.depth.discards,
                             std::string("bus mask live: ") + k.what + " binds exactly t0 + s0, writes SV_Target0 and discards");
                }
            }

            // (b) #define main bus_particle_main + #include "particle.ps": compiles, the entry stays `main`, the
            // included shader's bindings come through, one SV_Target
            {
                static const struct
                {
                    const char* key;
                    const char* what;
                } kParticle[] = {
                    {"r3/bus_mask_particle.ps", "bus_mask_particle.ps"},
                    {"r3/bus_mask_particle_add.ps", "bus_mask_particle_add.ps"},
                    {"r3/bus_mask_particle_alpha_add.ps", "bus_mask_particle_alpha_add.ps (include chain + BUS_ADD_ALPHA)"},
                };
                for (const auto& k : kParticle)
                {
                    PsBuild b;
                    if (!build(k.key, b, k.what))
                        continue;
                    c.expect(b.info.svTargets == 1, std::string("bus mask live: ") + k.what + " writes SV_Target0");
                    expectBinding(b, "s_base", SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLED_IMAGE, t0, k.what);
                    expectBinding(b, "smp_base", SPV_REFLECT_DESCRIPTOR_TYPE_SAMPLER, s0, k.what);
                    c.expect(b.depth.discards, std::string("bus mask live: ") + k.what + " can discard (clip / threshold)");
                }
            }

            fs::remove_all(root, ec);
        }

        // ---------------------------------------------------------------------------
        // Invariant Position (vkInterfaceFill r5_spirv_invariant_position)
        // ---------------------------------------------------------------------------
        // The words of a module with one entry point (`model`) and one BuiltIn Position variable of `storage`
        // (1 = Input, 3 = Output), the layout DXC emits: capability, memory model, entry point, annotations,
        // types, the variable, a one-block function. With `already`, the variable is decorated Invariant too.
        std::vector<u32> BuildPositionModule(u32 model, u32 storage, bool already)
        {
            std::vector<u32> w = {0x07230203u, 0x00010300u, 0u, 9u, 0u};
            auto push = [&w](std::initializer_list<u32> ops)
            {
                w.insert(w.end(), ops);
            };
            push({(2u << 16) | 17u, 1u});                             // OpCapability Shader
            push({(3u << 16) | 14u, 0u, 1u});                         // OpMemoryModel Logical GLSL450
            push({(6u << 16) | 15u, model, 4u, 0x6E69616Du, 0u, 6u}); // OpEntryPoint model %4 "main" %6
            push({(4u << 16) | 71u, 6u, 11u, 0u});                    // OpDecorate %6 BuiltIn Position
            if (already)
                push({(3u << 16) | 71u, 6u, 18u});     // OpDecorate %6 Invariant
            push({(2u << 16) | 19u, 1u});              // %1 = OpTypeVoid
            push({(3u << 16) | 33u, 2u, 1u});          // %2 = OpTypeFunction %1
            push({(3u << 16) | 22u, 3u, 32u});         // %3 = OpTypeFloat 32
            push({(4u << 16) | 23u, 5u, 3u, 4u});      // %5 = OpTypeVector %3 4
            push({(4u << 16) | 32u, 7u, storage, 5u}); // %7 = OpTypePointer storage %5
            push({(4u << 16) | 59u, 7u, 6u, storage}); // %6 = OpVariable %7 storage
            push({(5u << 16) | 54u, 1u, 4u, 0u, 2u});  // %4 = OpFunction %1 None %2
            push({(2u << 16) | 248u, 8u});             // %8 = OpLabel
            push({(1u << 16) | 253u});                 // OpReturn
            push({(1u << 16) | 56u});                  // OpFunctionEnd
            return w;
        }

        // Every id in `words` that is BuiltIn Position / Invariant-decorated / an Output or Input variable, as the
        // pass's own scan sees them but read independently (instruction by instruction, no early exit at OpFunction).
        struct PositionFacts
        {
            std::set<u32> position, invariant, outputs, inputs;
        };

        PositionFacts ReadPositionFacts(const u32* words, size_t count)
        {
            PositionFacts f;
            for (size_t i = 5; i < count;)
            {
                const u32 op = words[i] & 0xFFFFu;
                const u32 n = words[i] >> 16;
                if (n == 0 || i + n > count)
                    break;
                if (op == 71 && n >= 4 && words[i + 2] == 11 && words[i + 3] == 0)
                    f.position.insert(words[i + 1]);
                else if (op == 71 && n >= 3 && words[i + 2] == 18)
                    f.invariant.insert(words[i + 1]);
                else if (op == 59 && n >= 4 && words[i + 3] == 3)
                    f.outputs.insert(words[i + 2]);
                else if (op == 59 && n >= 4 && words[i + 3] == 1)
                    f.inputs.insert(words[i + 2]);
                i += n;
            }
            return f;
        }

        // Every Position Output carries Invariant and no Position Input does.
        bool PositionOutputsInvariantOnly(const std::vector<uint8_t>& spv)
        {
            if (spv.size() % 4 != 0)
                return false;
            const u32* w = reinterpret_cast<const u32*>(spv.data());
            const PositionFacts f = ReadPositionFacts(w, spv.size() / 4);
            size_t outs = 0;
            for (const u32 id : f.position)
            {
                if (f.outputs.count(id))
                {
                    ++outs;
                    if (!f.invariant.count(id))
                        return false;
                }
                else if (f.invariant.count(id))
                    return false;
            }
            return outs > 0;
        }

        // ---------------------------------------------------------------------------
        // Fragment output strip / narrow input pad (vkInterfaceFill)
        // ---------------------------------------------------------------------------
        constexpr u32 kOpTypeVector = 23, kOpVariable = 59, kOpLoad = 61, kOpStore = 62, kOpDecorate = 71,
                      kOpCompositeConstruct = 80, kOpEntryPoint = 15, kOpKill = 252, kOpTerminateInvocation = 4416,
                      kOpDemoteToHelperInvocation = 5380;

        // Word index of the first instruction of `op` at or after `from`, or `count` when there is none.
        size_t FindOp(const u32* w, size_t count, u32 op, size_t from = 5)
        {
            for (size_t i = from; i < count && (w[i] >> 16) != 0;)
            {
                if ((w[i] & 0xFFFFu) == op)
                    return i;
                i += w[i] >> 16;
            }
            return count;
        }

        size_t CountOp(const u32* w, size_t count, u32 op)
        {
            size_t n = 0;
            for (size_t at = FindOp(w, count, op); at < count; at = FindOp(w, count, op, at + (w[at] >> 16)))
                ++n;
            return n;
        }

        size_t CountDiscards(const u32* w, size_t count)
        {
            return CountOp(w, count, kOpKill) + CountOp(w, count, kOpTerminateInvocation) +
                   CountOp(w, count, kOpDemoteToHelperInvocation);
        }

        bool HasBuiltInDecoration(const u32* w, size_t count, u32 builtin)
        {
            for (size_t at = FindOp(w, count, kOpDecorate); at < count; at = FindOp(w, count, kOpDecorate, at + (w[at] >> 16)))
                if ((w[at] >> 16) >= 4 && w[at + 2] == 11 && w[at + 3] == builtin)
                    return true;
            return false;
        }

        // No (element, count) pair is declared by two OpTypeVector instructions: a non-aggregate type may be declared once.
        bool VectorTypesUnique(const u32* w, size_t count)
        {
            std::set<std::pair<u32, u32>> seen;
            for (size_t at = FindOp(w, count, kOpTypeVector); at < count;
                 at = FindOp(w, count, kOpTypeVector, at + (w[at] >> 16)))
                if (!seen.insert({w[at + 2], w[at + 3]}).second)
                    return false;
            return true;
        }

        // Storage class of the OpVariable with result id `id`, ~0 when there is none.
        u32 VariableStorage(const u32* w, size_t count, u32 id)
        {
            for (size_t at = FindOp(w, count, kOpVariable); at < count; at = FindOp(w, count, kOpVariable, at + (w[at] >> 16)))
                if (w[at + 2] == id)
                    return w[at + 3];
            return ~0u;
        }

        std::vector<uint8_t> WordsToBytes(const xr_vector<u32>& words)
        {
            std::vector<uint8_t> bytes(words.size() * sizeof(u32));
            memcpy(bytes.data(), words.data(), bytes.size());
            return bytes;
        }

        // A fragment module with a colour Output (%6, Location 0) and a FragDepth Output (%7), each stored once.
        // `version` picks the OpEntryPoint interface rules (below 1.4 only Input/Output variables are listed).
        std::vector<u32> BuildOutputModule(u32 version)
        {
            std::vector<u32> w = {0x07230203u, version, 0u, 13u, 0u};
            auto push = [&w](std::initializer_list<u32> ops)
            {
                w.insert(w.end(), ops);
            };
            push({(2u << 16) | 17u, 1u});                              // OpCapability Shader
            push({(3u << 16) | 14u, 0u, 1u});                          // OpMemoryModel Logical GLSL450
            push({(7u << 16) | 15u, 4u, 4u, 0x6E69616Du, 0u, 6u, 7u}); // OpEntryPoint Fragment %4 "main" %6 %7
            push({(3u << 16) | 16u, 4u, 7u});                          // OpExecutionMode %4 OriginUpperLeft
            push({(3u << 16) | 16u, 4u, 12u});                         // OpExecutionMode %4 DepthReplacing
            push({(4u << 16) | 71u, 6u, 30u, 0u});                     // OpDecorate %6 Location 0
            push({(4u << 16) | 71u, 7u, 11u, 22u});                    // OpDecorate %7 BuiltIn FragDepth
            push({(2u << 16) | 19u, 1u});                              // %1 = OpTypeVoid
            push({(3u << 16) | 33u, 2u, 1u});                          // %2 = OpTypeFunction %1
            push({(3u << 16) | 22u, 3u, 32u});                         // %3 = OpTypeFloat 32
            push({(4u << 16) | 23u, 5u, 3u, 4u});                      // %5 = OpTypeVector %3 4
            push({(4u << 16) | 32u, 8u, 3u, 5u});                      // %8 = OpTypePointer Output %5
            push({(4u << 16) | 32u, 9u, 3u, 3u});                      // %9 = OpTypePointer Output %3
            push({(4u << 16) | 59u, 8u, 6u, 3u});                      // %6 = OpVariable %8 Output
            push({(4u << 16) | 59u, 9u, 7u, 3u});                      // %7 = OpVariable %9 Output
            push({(3u << 16) | 46u, 5u, 10u});                         // %10 = OpConstantNull %5
            push({(3u << 16) | 46u, 3u, 11u});                         // %11 = OpConstantNull %3
            push({(5u << 16) | 54u, 1u, 4u, 0u, 2u});                  // %4 = OpFunction %1 None %2
            push({(2u << 16) | 248u, 12u});                            // %12 = OpLabel
            push({(3u << 16) | 62u, 6u, 10u});                         // OpStore %6 %10
            push({(3u << 16) | 62u, 7u, 11u});                         // OpStore %7 %11
            push({(1u << 16) | 253u});                                 // OpReturn
            push({(1u << 16) | 56u});                                  // OpFunctionEnd
            return w;
        }

        // A fragment module reading one float4 Input at Location 2 (%6), loaded once as %10. `vec3Placement`: 0 = the
        // module declares no float3, 1 = it declares one above the variable, 2 = only below it.
        std::vector<u32> BuildPadModule(int vec3Placement)
        {
            std::vector<u32> w = {0x07230203u, 0x00010300u, 0u, 11u, 0u};
            auto push = [&w](std::initializer_list<u32> ops)
            {
                w.insert(w.end(), ops);
            };
            push({(2u << 16) | 17u, 1u});                          // OpCapability Shader
            push({(3u << 16) | 14u, 0u, 1u});                      // OpMemoryModel Logical GLSL450
            push({(6u << 16) | 15u, 4u, 4u, 0x6E69616Du, 0u, 6u}); // OpEntryPoint Fragment %4 "main" %6
            push({(3u << 16) | 16u, 4u, 7u});                      // OpExecutionMode %4 OriginUpperLeft
            push({(4u << 16) | 71u, 6u, 30u, 2u});                 // OpDecorate %6 Location 2
            push({(2u << 16) | 19u, 1u});                          // %1 = OpTypeVoid
            push({(3u << 16) | 33u, 2u, 1u});                      // %2 = OpTypeFunction %1
            push({(3u << 16) | 22u, 3u, 32u});                     // %3 = OpTypeFloat 32
            push({(4u << 16) | 23u, 5u, 3u, 4u});                  // %5 = OpTypeVector %3 4
            if (vec3Placement == 1)
                push({(4u << 16) | 23u, 9u, 3u, 3u}); // %9 = OpTypeVector %3 3
            push({(4u << 16) | 32u, 7u, 1u, 5u});     // %7 = OpTypePointer Input %5
            push({(4u << 16) | 59u, 7u, 6u, 1u});     // %6 = OpVariable %7 Input
            if (vec3Placement == 2)
                push({(4u << 16) | 23u, 9u, 3u, 3u}); // %9 = OpTypeVector %3 3
            push({(5u << 16) | 54u, 1u, 4u, 0u, 2u}); // %4 = OpFunction %1 None %2
            push({(2u << 16) | 248u, 8u});            // %8 = OpLabel
            push({(4u << 16) | 61u, 5u, 10u, 6u});    // %10 = OpLoad %5 %6
            push({(1u << 16) | 253u});                // OpReturn
            push({(1u << 16) | 56u});                 // OpFunctionEnd
            return w;
        }

        void RunOutputPadOfflineCases(Checker& c)
        {
            // Colour output strip: below SPIR-V 1.4 the variable leaves the interface list, from 1.4 it stays; FragDepth
            // and the stores are untouched either way, and a second pass finds nothing.
            for (const u32 version : {0x00010300u, 0x00010600u})
            {
                const char* tag = version < 0x00010400u ? "strip (SPIR-V 1.3): " : "strip (SPIR-V 1.6): ";
                const std::vector<u32> m = BuildOutputModule(version);
                xr_vector<u32> out;
                const bool rewrote = r5_spirv_strip_fragment_outputs(m.data(), m.size(), out);
                c.expect(rewrote, std::string(tag) + "the Location output is rewritten");
                if (!rewrote)
                    continue;
                c.expect(VariableStorage(out.data(), out.size(), 6) == 6 && VariableStorage(out.data(), out.size(), 7) == 3,
                         std::string(tag) + "the colour output is Private, the FragDepth output stays Output");
                c.expect(HasBuiltInDecoration(out.data(), out.size(), 22) &&
                             CountOp(out.data(), out.size(), kOpStore) == 2,
                         std::string(tag) + "FragDepth decoration and both stores are kept");
                bool noLocation = true;
                for (size_t at = FindOp(out.data(), out.size(), kOpDecorate); at < out.size();
                     at = FindOp(out.data(), out.size(), kOpDecorate, at + (out[at] >> 16)))
                    noLocation = noLocation && out[at + 2] != 30;
                c.expect(noLocation, std::string(tag) + "the Location decoration is dropped");
                const size_t ep = FindOp(out.data(), out.size(), kOpEntryPoint);
                const u32 interfaceWords = (out[ep] >> 16) - 5;
                c.expect(interfaceWords == (version < 0x00010400u ? 1u : 2u),
                         std::string(tag) + "the entry point interface drops the colour output only below 1.4");
                c.expect(out[3] == m[3] + 1, std::string(tag) + "one id is added to the bound");
                xr_vector<u32> again;
                c.expect(!r5_spirv_strip_fragment_outputs(out.data(), out.size(), again) && again.empty(),
                         std::string(tag) + "the pass is idempotent");
            }

            // Narrow pad: a float4 Input at Location 2 fed by a 3-wide (or scalar) vertex output.
            u8 vs[32];
            memset(vs, 0, sizeof(vs));
            vs[2] = 3;
            {
                const std::vector<u32> m = BuildPadModule(0);
                xr_vector<u32> out;
                const bool rewrote = r5_spirv_pad_narrow_inputs(m.data(), m.size(), vs, out);
                c.expect(rewrote, "pad: a float4 input fed by a float3 output is rewritten");
                if (rewrote)
                {
                    c.expect(VectorTypesUnique(out.data(), out.size()) && CountOp(out.data(), out.size(), kOpTypeVector) == 2,
                             "pad: the missing float3 type is declared once");
                    const size_t cc = FindOp(out.data(), out.size(), kOpCompositeConstruct);
                    const size_t ld = FindOp(out.data(), out.size(), kOpLoad);
                    c.expect(cc < out.size() && ld < out.size() && (out[cc] >> 16) == 5 && out[cc + 1] == 5u &&
                                 out[cc + 2] == 10u && out[cc + 3] == out[ld + 2] && out[ld + 1] != 5u,
                             "pad: the original result id is now OpCompositeConstruct(narrow load, zero)");
                    c.expect(out[3] == 15u, "pad: bound grows by vector, pointer, zero and the load temporary");
                    xr_vector<u32> again;
                    c.expect(!r5_spirv_pad_narrow_inputs(out.data(), out.size(), vs, again) && again.empty(),
                             "pad: the pass is idempotent");
                }
            }
            {
                const std::vector<u32> m = BuildPadModule(1);
                xr_vector<u32> out;
                const bool rewrote = r5_spirv_pad_narrow_inputs(m.data(), m.size(), vs, out);
                c.expect(rewrote && VectorTypesUnique(out.data(), out.size()) &&
                             CountOp(out.data(), out.size(), kOpTypeVector) == 2 && out[3] == 14u,
                         "pad: a float3 declared above the variable is reused, not declared again");
                if (rewrote)
                {
                    const size_t ld = FindOp(out.data(), out.size(), kOpLoad);
                    c.expect(ld < out.size() && out[ld + 1] == 9u, "pad: the narrow load uses the existing float3 type");
                }
            }
            {
                const std::vector<u32> m = BuildPadModule(2);
                xr_vector<u32> out;
                c.expect(!r5_spirv_pad_narrow_inputs(m.data(), m.size(), vs, out) && out.empty(),
                         "pad: a float3 declared only below the variable cannot be named, so the input is left alone");
            }
            {
                u8 scalar[32];
                memset(scalar, 0, sizeof(scalar));
                scalar[2] = 1;
                const std::vector<u32> m = BuildPadModule(2);
                xr_vector<u32> out;
                const bool rewrote = r5_spirv_pad_narrow_inputs(m.data(), m.size(), scalar, out);
                c.expect(rewrote && VectorTypesUnique(out.data(), out.size()) &&
                             CountOp(out.data(), out.size(), kOpTypeVector) == 2,
                         "pad: a scalar vertex output pads through the element type, no vector declared");
                const size_t cc = rewrote ? FindOp(out.data(), out.size(), kOpCompositeConstruct) : out.size();
                c.expect(cc < out.size() && (out[cc] >> 16) == 7, "pad: a scalar source takes three zero components");
            }
            {
                u8 matched[32], unknown[32];
                memset(matched, 0, sizeof(matched));
                matched[2] = 4;
                memset(unknown, 0xFF, sizeof(unknown));
                const std::vector<u32> m = BuildPadModule(0);
                xr_vector<u32> out;
                c.expect(!r5_spirv_pad_narrow_inputs(m.data(), m.size(), matched, out) &&
                             !r5_spirv_pad_narrow_inputs(m.data(), m.size(), unknown, out) && out.empty(),
                         "pad: a matched or unmodelled vertex output leaves the input alone");
                u8 comps[32];
                c.expect(r5_spirv_fragment_input_components(m.data(), m.size(), comps) == 4u && comps[2] == 4 && comps[0] == 0,
                         "pad: the fragment input query reports float4 at Location 2");
            }
        }

        void RunSpirvPassCases(Checker& c)
        {
            constexpr u32 vertex = 0, hull = 1, domain = 2, geometry = 3, fragment = 4;
            constexpr u32 input = 1, output = 3;

            // Output Position in a vertex module: one OpDecorate %6 Invariant lands at the end of the annotation section
            // (before the first type), the bound is untouched and nothing else moves.
            const std::vector<u32> vs = BuildPositionModule(vertex, output, false);
            xr_vector<u32> out;
            const bool rewrote = r5_spirv_invariant_position(vs.data(), vs.size(), out);
            c.expect(rewrote && out.size() == vs.size() + 3, "invariant position: a vertex Position output gains one OpDecorate");
            if (rewrote && out.size() == vs.size() + 3)
            {
                const size_t at = 5 + 2 + 3 + 6 + 4; // header, capability, memory model, entry point, BuiltIn decoration
                c.expect(out[at] == ((3u << 16) | 71u) && out[at + 1] == 6u && out[at + 2] == 18u,
                         "invariant position: OpDecorate %6 Invariant sits right after the last annotation");
                c.expect(out[3] == vs[3] && std::equal(vs.begin(), vs.begin() + at, out.begin()) &&
                             std::equal(vs.begin() + at, vs.end(), out.begin() + at + 3),
                         "invariant position: id bound and every other word are unchanged");

                xr_vector<u32> again;
                c.expect(!r5_spirv_invariant_position(out.data(), out.size(), again) && again.empty(),
                         "invariant position: the pass is idempotent");
            }

            xr_vector<u32> sink;
            const std::vector<u32> already = BuildPositionModule(vertex, output, true);
            c.expect(!r5_spirv_invariant_position(already.data(), already.size(), sink),
                     "invariant position: an already-Invariant variable is left alone");

            for (const u32 model : {domain, geometry})
            {
                const std::vector<u32> m = BuildPositionModule(model, output, false);
                xr_vector<u32> o;
                c.expect(r5_spirv_invariant_position(m.data(), m.size(), o),
                         model == domain ? "invariant position: a tessellation-evaluation module is decorated"
                                         : "invariant position: a geometry module is decorated");
            }
            for (const u32 model : {hull, fragment})
            {
                const std::vector<u32> m = BuildPositionModule(model, output, false);
                xr_vector<u32> o;
                c.expect(!r5_spirv_invariant_position(m.data(), m.size(), o),
                         model == hull ? "invariant position: a hull module is not touched"
                                       : "invariant position: a fragment module is not touched");
            }

            const std::vector<u32> gsInput = BuildPositionModule(geometry, input, false);
            c.expect(!r5_spirv_invariant_position(gsInput.data(), gsInput.size(), sink),
                     "invariant position: a Position Input (geometry input array) is never decorated");

            c.expect(!r5_spirv_invariant_position(vs.data(), 13, sink),
                     "invariant position: a stream that ends inside an instruction is refused");
            std::vector<u32> badMagic = vs;
            badMagic[0] = 0;
            c.expect(!r5_spirv_invariant_position(badMagic.data(), badMagic.size(), sink) &&
                         !r5_spirv_invariant_position(nullptr, 0, sink) && sink.empty(),
                     "invariant position: bad magic / null input is refused and out stays untouched");

            RunOutputPadOfflineCases(c);
        }

        // ---------------------------------------------------------------------------
        // 9. Graphics descriptor-set remap (vkSpvSetRemap.h): canonical samplers stay in set 0, every other resource of a graphics
        //    module moves to the per-draw set 1, compute is untouched. These cases pin it on hand-built modules and, with DXC, on
        //    real compiler output.
        // ---------------------------------------------------------------------------
        typedef std::map<std::string, std::pair<uint32_t, uint32_t>> SetBindingByName; // name -> (set, binding)

        SetBindingByName DescriptorDecorations(const std::vector<uint32_t>& w)
        {
            std::map<uint32_t, std::string> names;
            std::map<uint32_t, uint32_t> set, binding;
            for (size_t i = 5; i < w.size();)
            {
                const uint32_t op = w[i] & 0xFFFFu;
                const uint32_t n = w[i] >> 16;
                if (0 == n || n > w.size() - i)
                    break;
                if (5 == op && n >= 3)
                    names[w[i + 1]] = reinterpret_cast<const char*>(&w[i + 2]);
                else if (71 == op && n >= 4)
                {
                    if (34 == w[i + 2])
                        set[w[i + 1]] = w[i + 3];
                    else if (33 == w[i + 2])
                        binding[w[i + 1]] = w[i + 3];
                }
                i += n;
            }
            SetBindingByName out;
            for (const auto& kv : names)
            {
                const auto s = set.find(kv.first);
                const auto b = binding.find(kv.first);
                if (s != set.end() && b != binding.end())
                    out[kv.second] = {s->second, b->second};
            }
            return out;
        }

        // A module with the given execution model, one Uniform variable per entry of `cbs` and one sampler variable per entry of
        // `samplers`, everything `DescriptorSet 0` as DXC emits it. Variables are named "cb<binding>" and by the sampler name.
        struct ProbeCb
        {
            uint32_t binding;
            uint32_t members; // OpTypeStruct member count
            bool block;       // Block-decorated: a uniform buffer rather than a bare struct
        };

        std::vector<uint32_t> BuildProbeModule(uint32_t model, const std::vector<ProbeCb>& cbs,
                                               const std::vector<std::pair<std::string, uint32_t>>& samplers)
        {
            std::vector<uint32_t> w = {0x07230203u, 0x00010300u, 0u, 0u, 0u};
            uint32_t bound = 1;
            auto op = [&](uint32_t opcode, std::initializer_list<uint32_t> operands)
            {
                w.push_back((uint32_t(operands.size() + 1) << 16) | opcode);
                w.insert(w.end(), operands);
            };
            auto name = [&](uint32_t target, const std::string& s)
            {
                std::vector<uint32_t> str((s.size() + 4) / 4, 0u);
                memcpy(str.data(), s.data(), s.size());
                w.push_back((uint32_t(2 + str.size()) << 16) | 5u);
                w.push_back(target);
                w.insert(w.end(), str.begin(), str.end());
            };
            const uint32_t fn = bound++, f32 = bound++, sampler = bound++, samplerPtr = bound++;
            // OpEntryPoint <model> <fn> "main"
            w.push_back((5u << 16) | 15u);
            w.push_back(model);
            w.push_back(fn);
            w.push_back(0x6E69616Du);
            w.push_back(0u);
            struct Var
            {
                uint32_t id, binding;
            };
            std::vector<Var> vars;
            std::vector<uint32_t> blocks;
            std::vector<uint32_t> declarations;
            for (const ProbeCb& cb : cbs)
            {
                const uint32_t st = bound++, ptr = bound++, var = bound++;
                vars.push_back({var, cb.binding});
                name(var, "cb" + std::to_string(cb.binding));
                if (cb.block)
                    blocks.push_back(st);
                // types follow the decorations below: collect now, emit after
                declarations.push_back(st);
                declarations.push_back(cb.members);
                declarations.push_back(ptr);
                declarations.push_back(var);
            }
            std::vector<Var> samplerVars;
            for (const auto& s : samplers)
            {
                const uint32_t var = bound++;
                samplerVars.push_back({var, s.second});
                name(var, s.first);
            }
            for (uint32_t st : blocks)
                op(71, {st, 2});
            for (const Var& v : vars)
            {
                op(71, {v.id, 33, v.binding});
                op(71, {v.id, 34, 0});
            }
            for (const Var& v : samplerVars)
            {
                op(71, {v.id, 33, v.binding});
                op(71, {v.id, 34, 0});
            }
            op(22, {f32, 32});
            op(26, {sampler});
            op(32, {samplerPtr, 0, sampler});
            for (size_t i = 0; i < declarations.size(); i += 4)
            {
                const uint32_t st = declarations[i], members = declarations[i + 1], ptr = declarations[i + 2],
                               var = declarations[i + 3];
                w.push_back((uint32_t(2 + members) << 16) | 30u);
                w.push_back(st);
                for (uint32_t m = 0; m < members; ++m)
                    w.push_back(f32);
                op(32, {ptr, 2, st});
                op(59, {ptr, var, 2});
            }
            for (const Var& v : samplerVars)
                op(59, {samplerPtr, v.id, 0});
            w[3] = bound;
            return w;
        }

        // Remaps `words` and returns the (set, binding) of every named variable afterwards.
        R5_SetRemap RemapAt(const std::vector<uint32_t>& words, SetBindingByName& out)
        {
            std::vector<uint32_t> patched;
            const R5_SetRemap r = r5_spv_remap_graphics_sets(words.data(), words.size() * 4, patched);
            out = DescriptorDecorations(R5_SETREMAP_DONE == r ? patched : words);
            return r;
        }

        bool IsAt(const SetBindingByName& m, const char* name, uint32_t set, uint32_t binding)
        {
            const auto it = m.find(name);
            return it != m.end() && it->second.first == set && it->second.second == binding;
        }

        void RunSetRemapCases(Checker& c)
        {
            constexpr uint32_t VS = 0, PS = 4, CS = 5;
            SetBindingByName m;

            const std::vector<std::pair<std::string, uint32_t>> samplers = {{"smp_rtlinear", 1281}, {"smp_other", 1282}};

            // Every non-canonical resource in set 1, canonical samplers in set 0 at their table index.
            const std::vector<uint32_t> ps = BuildProbeModule(PS, {{272, 2, true}}, samplers);
            c.expect(R5_SETREMAP_DONE == RemapAt(ps, m) && IsAt(m, "cb272", 1, 272) && IsAt(m, "smp_other", 1, 1282) &&
                         IsAt(m, "smp_rtlinear", 0, 1),
                     "set remap: the cbuffer lands in the per-draw set 1 and the canonical sampler in set 0");

            // Compute: untouched.
            c.expect(R5_SETREMAP_NONE == RemapAt(BuildProbeModule(CS, {{336, 1, true}}, {}), m) && IsAt(m, "cb336", 0, 336),
                     "set remap: a compute module is not rewritten");

            // A malformed stream is refused.
            const std::vector<uint32_t> vs2 = BuildProbeModule(VS, {{256, 3, true}, {258, 1, true}}, {});
            std::vector<uint32_t> bad = vs2;
            bad.push_back(0u); // an instruction of length 0
            std::vector<uint32_t> sink;
            c.expect(R5_SETREMAP_FAILED == r5_spv_remap_graphics_sets(bad.data(), bad.size() * 4, sink),
                     "set remap: a zero-length instruction is refused");
            std::vector<uint32_t> over = vs2;
            over.push_back((9u << 16) | 71u); // claims more words than remain
            c.expect(R5_SETREMAP_FAILED == r5_spv_remap_graphics_sets(over.data(), over.size() * 4, sink),
                     "set remap: an instruction that runs past the end is refused");
            std::vector<uint32_t> magic = vs2;
            magic[0] = 0;
            c.expect(R5_SETREMAP_FAILED == r5_spv_remap_graphics_sets(magic.data(), magic.size() * 4, sink),
                     "set remap: a stream without the SPIR-V magic is refused");
        }

        // ---------------------------------------------------------------------------
        // 10. Constant tables (vkSpvTablePad.h).
        // ---------------------------------------------------------------------------

        // The constants every function-local array is filled with, as raw words. A vector member gives the ids of its components
        // looked up the same way, so a table reads as the plain list of its values. A store counts only when what it writes has
        // the variable's type and as many members as that type declares.
        std::vector<std::vector<uint32_t>> StoredTables(const std::vector<uint32_t>& w)
        {
            std::map<uint32_t, std::vector<uint32_t>> values;
            std::map<uint32_t, std::pair<uint32_t, uint32_t>> composites; // id -> type, members
            std::map<uint32_t, uint32_t> lengths;                         // array type -> the id of its length
            std::map<uint32_t, uint32_t> pointees;                        // pointer type or local -> what it points to
            std::vector<std::vector<uint32_t>> found;
            for (size_t i = 5; i < w.size() && (w[i] >> 16); i += w[i] >> 16)
            {
                const uint32_t op = w[i] & 0xFFFFu, n = w[i] >> 16;
                if (43 == op) // OpConstant
                    values[w[i + 2]] = {w[i + 3]};
                else if (46 == op) // OpConstantNull
                    values[w[i + 2]] = {0u};
                else if (28 == op) // OpTypeArray
                    lengths[w[i + 1]] = w[i + 3];
                else if (32 == op) // OpTypePointer
                    pointees[w[i + 1]] = w[i + 3];
                else if (44 == op) // OpConstantComposite
                {
                    composites[w[i + 2]] = {w[i + 1], n - 3};
                    std::vector<uint32_t> all;
                    for (uint32_t k = 3; k < n; ++k)
                        all.insert(all.end(), values[w[i + k]].begin(), values[w[i + k]].end());
                    values[w[i + 2]] = all;
                }
                else if (59 == op && 7 == w[i + 3]) // OpVariable, Function
                    pointees[w[i + 2]] = pointees[w[i + 1]];
                else if (62 == op && pointees.count(w[i + 1]) && composites.count(w[i + 2])) // OpStore
                {
                    const uint32_t type = pointees[w[i + 1]];
                    const std::pair<uint32_t, uint32_t> stored = composites[w[i + 2]];
                    if (type == stored.first && lengths.count(type) &&
                        values[lengths[type]] == std::vector<uint32_t>{stored.second})
                        found.push_back(values[w[i + 2]]);
                }
            }
            return found;
        }

        // One function-local array per entry of `tables`, each filled with its constants by one store and then indexed. `use` is
        // done to the first of them as well.
        struct ProbeTable
        {
            std::vector<uint32_t> values;
            bool integer;
            bool null_zeros; // zeros are OpConstantNull
        };
        enum class TableUse
        {
            Indexed,
            ElementWritten,
            Loaded,
            StoredTwice,
            Copied,
            EmptyChain,
        };

        std::vector<uint32_t> BuildTableModule(const std::vector<ProbeTable>& tables, TableUse use = TableUse::Indexed,
                                               uint32_t vector_components = 4)
        {
            std::vector<uint32_t> w = {0x07230203u, 0x00010300u, 0u, 0u, 0u};
            auto op = [&](uint32_t opcode, const std::vector<uint32_t>& operands)
            {
                w.push_back((uint32_t(operands.size() + 1) << 16) | opcode);
                w.insert(w.end(), operands.begin(), operands.end());
            };
            enum : uint32_t
            {
                kVoid = 1,
                kFunctionType,
                kUint,
                kFloat,
                kVector,
                kOne,
                kVectorArray,
                kFunction,
                kLabel,
                kFree
            };
            uint32_t bound = kFree;
            op(19, {kVoid});
            op(33, {kFunctionType, kVoid});
            op(21, {kUint, 32, 0});
            op(22, {kFloat, 32});
            op(23, {kVector, kFloat, vector_components});
            op(43, {kUint, kOne, 1});
            op(28, {kVectorArray, kVector, kOne});
            struct Built
            {
                uint32_t element, element_pointer, array, pointer, constant, var;
            };
            std::vector<Built> built;
            for (const ProbeTable& t : tables)
            {
                Built b{t.integer ? kUint : kFloat, bound++, bound++, bound++, bound++, bound++};
                std::vector<uint32_t> composite = {b.array, b.constant};
                for (uint32_t v : t.values)
                {
                    composite.push_back(bound);
                    if (0 == v && t.null_zeros)
                        op(46, {b.element, bound++});
                    else
                        op(43, {b.element, bound++, v});
                }
                const uint32_t length = bound++;
                op(43, {kUint, length, uint32_t(t.values.size())});
                op(28, {b.array, b.element, length});
                op(32, {b.pointer, 7, b.array});
                op(32, {b.element_pointer, 7, b.element});
                op(44, composite);
                built.push_back(b);
            }
            op(54, {kVoid, kFunction, 0, kFunctionType});
            op(248, {kLabel});
            for (const Built& b : built)
                op(59, {b.pointer, b.var, 7});
            for (const Built& b : built)
            {
                op(62, {b.var, b.constant});
                op(65, {b.element_pointer, bound++, b.var, kOne});
            }
            if (!built.empty())
            {
                const Built& b = built[0];
                switch (use)
                {
                case TableUse::Indexed:
                    break;
                case TableUse::ElementWritten:
                    op(62, {bound - 1, b.constant + 2});
                    break; // through the last access chain
                case TableUse::Loaded:
                    op(61, {b.array, bound++, b.var});
                    break;
                case TableUse::StoredTwice:
                    op(62, {b.var, b.constant});
                    break;
                case TableUse::Copied:
                    op(83, {b.pointer, bound++, b.var});
                    break;
                case TableUse::EmptyChain:
                    op(66, {b.pointer, bound++, b.var});
                    break;
                }
            }
            op(253, {});
            op(56, {});
            w[3] = bound;
            return w;
        }

        void RunTablePadCases(Checker& c)
        {
            using Values = std::vector<uint32_t>;
            std::vector<uint32_t> out;
            auto pads = [&](const std::vector<uint32_t>& words)
            {
                out.clear();
                return r5_spv_pad_small_tables(words.data(), words.size(), out);
            };
            const ProbeTable four = {{0x3F800000u, 0x40000000u, 0x40400000u, 0x40800000u}, false, false}; // 1, 2, 3, 4
            const Values four_padded = {0x3F800000u, 0x40000000u, 0x40400000u, 0x40800000u, 0x40800000u,
                                        0x40800000u, 0x40800000u, 0x40800000u, 0x40800000u};
            using Tables = std::vector<Values>;

            const std::vector<uint32_t> plain = BuildTableModule({four});
            c.expect(Tables{four.values} == StoredTables(plain), "table pad: the probe module stores its table");
            c.expect(pads(plain) && Tables{four_padded} == StoredTables(out) && out[3] == plain[3] + 4,
                     "table pad: a small float table is padded with its last element");
            c.expect(pads(BuildTableModule({four}, TableUse::ElementWritten)) && Tables{four_padded} == StoredTables(out),
                     "table pad: writing one element does not stop it");
            c.expect(!pads(BuildTableModule({four}, TableUse::Loaded)), "table pad: a table loaded whole is left alone");
            c.expect(!pads(BuildTableModule({four}, TableUse::StoredTwice)), "table pad: a table stored twice is left alone");
            c.expect(!pads(BuildTableModule({four}, TableUse::Copied)), "table pad: a copied table pointer is left alone");
            c.expect(!pads(BuildTableModule({four}, TableUse::EmptyChain)),
                     "table pad: an access chain without an index is left alone");
            c.expect(!pads(BuildTableModule({}, TableUse::Indexed, 0)), "table pad: a vector of no components is survived");

            const ProbeTable pair = {{7, 9}, true, false};
            const std::vector<uint32_t> two = BuildTableModule({four, pair});
            c.expect(pads(two) && Tables{four_padded, {7, 9, 9, 9, 9, 9, 9, 9, 9}} == StoredTables(out) && out[3] == two[3] + 8,
                     "table pad: two tables keep their own values");

            // Longer than 32 bytes: only an integer table that would be a string.
            const Values string = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0};
            Values string_padded = string;
            string_padded.push_back(0);
            c.expect(pads(BuildTableModule({{string, true, false}})) && Tables{string_padded} == StoredTables(out),
                     "table pad: an integer table ending in its only zero gets a second one");
            c.expect(pads(BuildTableModule({{string, true, true}})) && Tables{string_padded} == StoredTables(out),
                     "table pad: a null constant counts as that zero");
            c.expect(!pads(BuildTableModule({{string_padded, true, false}})), "table pad: a second zero needs no pad");
            c.expect(!pads(BuildTableModule({{{1, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, false}})),
                     "table pad: a zero elsewhere needs no pad");
            c.expect(!pads(BuildTableModule({{{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, true, false}})),
                     "table pad: a long integer table without a zero is left alone");
            c.expect(!pads(BuildTableModule({{string, false, false}})), "table pad: a long float table ending in 0 is left alone");
            // The longest array one OpConstantComposite can fill has no room for another member.
            Values longest(0xFFFF - 3, 1);
            longest.back() = 0;
            c.expect(!pads(BuildTableModule({{longest, true, false}})), "table pad: a table too long to extend is left alone");
        }

        void RunTablePadLiveCases(Checker& c, DxcWorker& worker, const Vfs& vfs)
        {
            struct Case
            {
                const char* name;
                const char* tables;
                const char* read;
                size_t before, after; // values in the first table
            };
            static const Case kCases[] = {
                {"float[4]", "static const float t[4] = {0.5, 0.25, 0.125, 2};", "t[i].xxxx", 4, 9},
                {"float2[4]", "static const float2 t[4] = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};", "t[i].xyxy", 8, 10},
                {"float3[2]", "static const float3 t[2] = {{1, 2, 3}, {4, 5, 6}};", "t[i & 1].xyzz", 6, 9},
                {"float[9]", "static const float t[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};", "t[i].xxxx", 9, 9},
                {"uint[12] with one 0 last", "static const uint t[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0};", "t[i].xxxx", 12, 13},
                {"uint[12]", "static const uint t[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};", "t[i].xxxx", 12, 12},
            };
            const DefineList none;
            for (const Case& k : kCases)
            {
                const std::string source = std::string(k.tables) +
                                           "\nfloat4 main(nointerpolation uint i : TEXCOORD0) : SV_Target { return " + k.read + "; }\n";
                std::vector<uint8_t> spv;
                std::string e;
                const bool ok = worker.Compile(vfs, "table.ps", source, "ps_5_0", none, 1, spv, e) == DxcWorker::COMPILED;
                c.expect(ok, std::string("table pad: ") + k.name + " shader compiles" + (ok ? "" : ": " + e));
                if (!ok)
                    continue;
                const uint32_t* begin = reinterpret_cast<const uint32_t*>(spv.data());
                const std::vector<uint32_t> words(begin, begin + spv.size() / 4);
                const auto original = StoredTables(words);
                c.expect(1 == original.size() && k.before == original[0].size(),
                         std::string("table pad: ") + k.name + " compiles to one constant table");

                std::vector<uint32_t> out;
                const bool padded = r5_spv_pad_small_tables(words.data(), words.size(), out);
                c.expect(padded == (k.before != k.after), std::string("table pad: ") + k.name + " is padded only when it needs to be");
                if (!padded || original.empty())
                    continue;
                const auto now = StoredTables(out);
                c.expect(1 == now.size() && k.after == now[0].size() &&
                             std::equal(original[0].begin(), original[0].end(), now[0].begin()),
                         std::string("table pad: ") + k.name + " keeps its values and gets the length it needs");
                c.expect(out[3] == words[3] + 4, std::string("table pad: ") + k.name + " adds four ids");
                std::vector<uint32_t> again;
                c.expect(!r5_spv_pad_small_tables(out.data(), out.size(), again),
                         std::string("table pad: ") + k.name + " needs no second pass");
                std::vector<uint32_t> broken = words;
                broken.push_back(0u); // an instruction of length 0
                c.expect(!r5_spv_pad_small_tables(broken.data(), broken.size(), again),
                         "table pad: a malformed stream is left alone");
            }
        }

        // Group 9 on real compiler output: the set remap makes the same decisions there.
        void RunSetRemapLiveCases(Checker& c, DxcWorker& worker, const Vfs& vfs)
        {
            struct Probe
            {
                const char* name;
                const char* shader;
                const char* target;
                const char* source;
            };
            static const Probe kPixel = {"ps 1 cbuffer + samplers", "cb_ps1.ps", "ps_5_0",
                                         "cbuffer CbC : register(b1) { float4 c; };\n"
                                         "Texture2D tex : register(t0);\n"
                                         "SamplerState smp_rtlinear : register(s0);\n"
                                         "SamplerState smp_other : register(s1);\n"
                                         "float4 main(float2 uv : TEXCOORD0) : SV_Target"
                                         " { return tex.Sample(smp_rtlinear, uv) * c + tex.Sample(smp_other, uv); }\n"};
            static const Probe kCompute = {"cs 1 cbuffer", "cb_cs.cs", "cs_5_0",
                                           "cbuffer CbS : register(b0) { uint n; };\n"
                                           "[[vk::image_format(\"r32ui\")]] RWBuffer<uint> o : register(u0);\n"
                                           "[numthreads(1, 1, 1)] void main(uint3 t : SV_DispatchThreadID)"
                                           " { o[t.x & 7u] = n; }\n"};

            const DefineList none;
            auto compile = [&](const Probe& p, std::vector<uint32_t>& words)
            {
                std::vector<uint8_t> spv;
                std::string err;
                const bool ok = worker.Compile(vfs, p.shader, p.source, p.target, none, 1, spv, err) == DxcWorker::COMPILED;
                c.expect(ok, std::string("live: set remap probe '") + p.name + "' compiles" + (ok ? "" : ": " + err));
                if (ok)
                {
                    words.resize(spv.size() / 4);
                    memcpy(words.data(), spv.data(), words.size() * 4);
                }
                return ok;
            };

            SetBindingByName m;
            std::vector<uint32_t> words;
            if (compile(kPixel, words))
                c.expect(R5_SETREMAP_DONE == RemapAt(words, m) && IsAt(m, "CbC", 1, 273) && IsAt(m, "smp_rtlinear", 0, 1) &&
                             IsAt(m, "smp_other", 1, r5_vk_resource_binding_base(R5_VK_RESOURCE_SAMPLER, R5_VK_STAGE_PIXEL) + 1) &&
                             IsAt(m, "tex", 1, r5_vk_resource_binding_base(R5_VK_RESOURCE_TEXTURE, R5_VK_STAGE_PIXEL)),
                         "live: set remap: a compiled pixel shader splits into canonical set 0 and per-draw set 1");
            if (compile(kCompute, words))
                c.expect(R5_SETREMAP_NONE == RemapAt(words, m) && IsAt(m, "CbS", 0, 336),
                         "live: set remap: a compiled compute shader is not rewritten");
        }

        // ---------------------------------------------------------------------------
        // 11. Built-in declarations (vkSpvBuiltin.h).
        // ---------------------------------------------------------------------------

        void RunBuiltinCases(Checker& c)
        {
            using namespace r5_spv_builtin;
            constexpr uint32_t k_instance_index = 43;
            auto build = [](std::initializer_list<uint32_t> body)
            {
                std::vector<uint32_t> w = {0x07230203u, 0x00010600u, 0u, 8u, 0u};
                w.insert(w.end(), body);
                return w;
            };
            auto reads = [](const std::vector<uint32_t>& w, size_t count, uint32_t builtin)
            {
                return r5_spirv_declares_builtin(w.data(), count, builtin);
            };

            const std::vector<uint32_t> plain = build({4u << 16 | k_op_decorate, 1u, k_decoration_builtin, k_vertex_index});
            const std::vector<uint32_t> member =
                build({5u << 16 | k_op_member_decorate, 1u, 0u, k_decoration_builtin, k_vertex_index});
            const std::vector<uint32_t> other = build({4u << 16 | k_op_decorate, 1u, k_decoration_builtin, k_instance_index});
            const std::vector<uint32_t> zero =
                build({0u, 4u << 16 | k_op_decorate, 1u, k_decoration_builtin, k_vertex_index});

            c.expect(reads(member, member.size(), k_vertex_index), "builtin scan: a struct member built-in is found");
            c.expect(!reads(other, other.size(), k_vertex_index) && reads(other, other.size(), k_instance_index),
                     "builtin scan: another built-in is told apart from VertexIndex");
            c.expect(reads(plain, plain.size(), k_vertex_index) && !reads(plain, plain.size() - 1, k_vertex_index),
                     "builtin scan: a truncated last instruction is not read past");
            c.expect(!reads(zero, zero.size(), k_vertex_index), "builtin scan: a zero-length instruction ends the walk");
            const std::vector<uint32_t> second = build({4u << 16 | k_op_decorate, 1u, k_decoration_builtin, k_instance_index,
                                                        4u << 16 | k_op_decorate, 2u, k_decoration_builtin, k_vertex_index});
            c.expect(reads(second, second.size(), k_vertex_index), "builtin scan: a built-in after another one is found");
        }

        // What VK_HW::ModuleReadsVertexIndex records for modules out of the live DXC path.
        void RunBuiltinLiveCases(Checker& c, DxcWorker& worker, const Vfs& vfs)
        {
            const DefineList none;
            auto expectReads = [&](const char* what, const char* shader, const char* target, const char* source, bool reads)
            {
                std::vector<uint8_t> spv;
                std::string err;
                const bool ok = worker.Compile(vfs, shader, source, target, none, 1, spv, err) == DxcWorker::COMPILED;
                c.expect(ok && reads == r5_spirv_declares_builtin(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4,
                                                                  r5_spv_builtin::k_vertex_index),
                         std::string("live: VertexIndex: ") + what + (ok ? "" : ": " + err));
            };

            expectReads("a vertex shader that reads SV_VertexID declares it", "vid.vs", "vs_5_0",
                        "float4 main(uint v : SV_VertexID) : SV_Position { return float4(v & 3, v >> 2, 0, 1); }\n", true);
            expectReads("a vertex shader that reads SV_InstanceID alone does not", "iid.vs", "vs_5_0",
                        "float4 main(float3 p : POSITION, uint i : SV_InstanceID) : SV_Position { return float4(p + i, 1); }\n",
                        false);
        }

        void RunLiveCases(Checker& c, const DxcShared* dxc)
        {
            DxcWorker worker;
            std::string err;
            if (!worker.Init(dxc, err))
            {
                c.expect(false, "live: DXC worker: " + err);
                return;
            }
            Vfs vfs; // no includes needed

            for (const LiveCase& l : kLiveCases)
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, l.shader, l.source, l.target, info, err);
                c.expect(ok, std::string(l.name) + (ok ? "" : ": " + err));
            }

            // Texel buffers and UAV outputs compile through the live DXC path, reflect with the
            // validator without a window drop, and carry the descriptor type and storage format the engine decodes
            for (const BusBindingCase& b : kBusBindingCases)
            {
                StageInfo info;
                const bool built = BuildStage(worker, vfs, b.shader, b.source, b.target, info, err);
                c.expect(built && info.drops == 0 && !HasSeverity(info.issues, SEV_FAIL),
                         std::string(b.name) + (built ? ": reflection reports a drop or failure" : ": " + err));
                std::vector<ReflectedBinding> found;
                const bool reflected = ReflectedBindings(worker, vfs, b.shader, b.source, b.target, found, err);
                const ReflectedBinding* hit = nullptr;
                for (const ReflectedBinding& r : found)
                    if (r.name == b.binding)
                        hit = &r;
                c.expect(reflected && hit && hit->type == b.type,
                         std::string(b.name) + ": '" + b.binding + "' reflects with the wrong descriptor type or not at all");
                if (b.checkFormat)
                    c.expect(hit && hit->format == b.format,
                             std::string(b.name) + ": '" + b.binding + "' reflects with another storage image format");
            }

            // An unannotated RWTexture2D<float4> is declared Unknown (the engine's compile flag) and needs the device's
            // read/write-without-format features; DXC older than 1.9 refuses it instead, which is the engine's refusal too.
            if (DxcAcceptsUnknownImageFormat(dxc))
            {
                std::vector<ReflectedBinding> found;
                const bool ok = ReflectedBindings(worker, vfs, "bus_cs_tex_unformatted.cs",
                                                  "RWTexture2D<float4> bus_t : register(u0);\n"
                                                  "[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { bus_t[id.xy] = float4(1, 0, 0, 1); }\n",
                                                  "cs_5_0", found, err);
                const bool unknown = ok && found.size() == 1 && found[0].type == SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                                     found[0].format == SpvImageFormatUnknown;
                c.expect(unknown, std::string("live bus: unannotated RWTexture2D<float4> is a storage image of Unknown format") +
                                      (ok ? "" : ": " + err));
            }

            // Rule 5: the stripped caster compiles and writes no colour attachment
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "r3/shadow_direct_base_aref.ps",
                                           "struct p_shadow_direct_aref { float2 tc0 : TEXCOORD1; };\n"
                                           "Texture2D s_base; SamplerState smp_base;\n"
                                           "float4 main(p_shadow_direct_aref I): SV_Target\n"
                                           "{\n"
                                           "    float4 C = s_base.Sample(smp_base, I.tc0);\n"
                                           "    clip(C.w - 0.5);\n"
                                           "    return C;\n"
                                           "}\n",
                                           "ps_5_0", info, err);
                c.expect(ok, std::string("live R5: depth-only caster compiles") + (ok ? "" : ": " + err));
                c.expect(ok && info.svTargets == 0, "live R5: the stripped caster has no SV_Target output");
            }

            // Rule 8: atan2 compiles through the real DXC argument set for every argument shape and leaves no GLSL.std.450 Atan2
            {
                std::vector<uint8_t> spirv;
                std::string errors;
                const DefineList none;
                const bool built = worker.Compile(vfs, "r3/atan2_live.ps",
                                                  "cbuffer cb : register(b0) { float4 a; float4 b; int2 i; uint u; }\n"
                                                  "float4 main() : SV_Target\n"
                                                  "{\n"
                                                  "    float4 r = atan2(a, b);\n"
                                                  "    r.xyz += atan2(a.xyz, b.x);\n"
                                                  "    r.xy += atan2(a.x, b.xy);\n"
                                                  "    r.x += atan2(i.x, i.y) + atan2(u, a.x) + atan2(a.x, 1);\n"
                                                  "    return r;\n"
                                                  "}\n",
                                                  "ps_5_0", none, 1, spirv, errors) == DxcWorker::COMPILED;
                c.expect(built, std::string("live R8: atan2 of every argument shape compiles") + (built ? "" : ": " + errors));
                bool atan2Left = false;
                if (built && spirv.size() >= 20 && spirv.size() % 4 == 0)
                {
                    const u32* w = reinterpret_cast<const u32*>(spirv.data());
                    const size_t count = spirv.size() / 4;
                    for (size_t k = 5; k < count;)
                    {
                        const u32 len = w[k] >> 16;
                        if (len == 0)
                            break;
                        if ((w[k] & 0xFFFF) == 12 /*OpExtInst*/ && len >= 5 && w[k + 4] == 25 /*GLSL.std.450 Atan2*/)
                            atan2Left = true;
                        k += len;
                    }
                }
                c.expect(built && !atan2Left, "live R8: the module has no GLSL.std.450 Atan2");
            }

            // Rule 8 on matrices: every element gets its own expansion. The expansion takes |x| and |y|, so a float3x3
            // call is 18 FAbs; a matrix converted to the scalar overload leaves 2.
            {
                std::vector<uint8_t> spirv;
                std::string errors;
                const DefineList none;
                const bool built = worker.Compile(vfs, "r3/atan2_matrix.ps",
                                                  "cbuffer cb : register(b0) { float3x3 a; float3x3 b; }\n"
                                                  "float4 main() : SV_Target { float3x3 r = atan2(a, b); return float4(r[0] + r[1] * 2 + r[2] * 4, 1); }\n",
                                                  "ps_5_0", none, 3, spirv, errors) == DxcWorker::COMPILED;
                c.expect(built, std::string("live R8: atan2 of a float3x3 compiles") + (built ? "" : ": " + errors));
                uint32_t fabsCount = 0;
                if (built && spirv.size() >= 20 && spirv.size() % 4 == 0)
                {
                    const u32* w = reinterpret_cast<const u32*>(spirv.data());
                    const size_t count = spirv.size() / 4;
                    for (size_t k = 5; k < count;)
                    {
                        const u32 len = w[k] >> 16;
                        if (len == 0)
                            break;
                        if ((w[k] & 0xFFFF) == 12 /*OpExtInst*/ && len >= 5 && w[k + 4] == 4 /*GLSL.std.450 FAbs*/)
                            ++fabsCount;
                        k += len;
                    }
                }
                c.expect(built && fabsCount == 18, "live R8: all nine elements of a float3x3 atan2 are computed");
            }

            // A legacy entry name compiles as the engine compiles it
            {
                std::vector<uint8_t> spirv;
                std::string errors;
                const DefineList none;
                const bool built = worker.Compile(vfs, "r3/legacy.ps", "float4 main_ps_2_0() : SV_Target { return 1; }\n",
                                                  "ps_5_0", none, 1, spirv, errors) == DxcWorker::COMPILED;
                c.expect(built, std::string("live: a main_ps_2_0 shader compiles") + (built ? "" : ": " + errors));
            }

            // binding windows: t/s/u classes, a StructuredBuffer (t) next to an RWStructuredBuffer (u), b window
            static const char kWindows[] =
                "Texture2D t0 : register(t0); SamplerState s0 : register(s0);\n"
                "StructuredBuffer<float4> sb : register(t3);\n"
                "RWStructuredBuffer<float4> ub : register(u1);\n"
                "cbuffer cb : register(b2) { float4 k; }\n";
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "windows.ps",
                                           (std::string(kWindows) +
                                            "float4 main(float4 pos : SV_Position) : SV_Target { ub[0] = sb[0]; return t0.Sample(s0, pos.xy) * k; }\n")
                                               .c_str(),
                                           "ps_5_0", info, err);
                c.expect(ok, std::string("live: window test shader compiles") + (ok ? "" : ": " + err));
                c.expect(ok && info.drops == 0 && !HasSeverity(info.issues, SEV_FAIL),
                         "live: bindings in their stage windows report no drops");
                c.expect(ok && info.drawDescriptors == 5, "live: per-draw descriptor count (cb, t0, sb, s0, ub)");
            }
            {
                // 70 textures and a sampler in two bindings: over the limit only when every element counts
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "array_count.ps",
                                           "Texture2D t[70] : register(t0); SamplerState s0 : register(s0);\n"
                                           "float4 main(float4 pos : SV_Position) : SV_Target { return t[69].Sample(s0, pos.xy); }\n",
                                           "ps_5_0", info, err);
                c.expect(ok && info.drawDescriptors == 71 && HasSeverity(info.issues, SEV_FAIL),
                         std::string("live: each element of a resource array is a per-draw descriptor") + (ok ? "" : ": " + err));
            }
            {
                // DXC puts `b` on the binding after `a`'s one, which is the slot of a[1]
                StageInfo overlapped, alone;
                const bool ok =
                    BuildStage(worker, vfs, "array_overlap.ps",
                               "Texture2D a[4]; Texture2D b; SamplerState s0 : register(s0);\n"
                               "float4 main(float4 pos : SV_Position) : SV_Target"
                               " { return a[3].Sample(s0, pos.xy) + b.Sample(s0, pos.xy); }\n",
                               "ps_5_0", overlapped, err) &&
                    BuildStage(worker, vfs, "array_alone.ps",
                               "Texture2D a[4]; SamplerState s0 : register(s0);\n"
                               "float4 main(float4 pos : SV_Position) : SV_Target { return a[3].Sample(s0, pos.xy); }\n",
                               "ps_5_0", alone, err);
                c.expect(ok, std::string("live: resource array shaders compile") + (ok ? "" : ": " + err));
                c.expect(ok && HasSeverity(overlapped.issues, SEV_FAIL),
                         "live: a resource array covering another resource's binding is a failure");
                c.expect(ok && alone.drawDescriptors == 5 && !HasSeverity(alone.issues, SEV_FAIL),
                         "live: a resource array with its slots to itself passes");
            }
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "canon.ps",
                                           "Texture2D t0; SamplerState smp_nofilter;\n"
                                           "float4 main(float4 pos : SV_Position) : SV_Target { return t0.Sample(smp_nofilter, pos.xy); }\n",
                                           "ps_5_0", info, err);
                c.expect(ok && info.drawDescriptors == 1,
                         std::string("live: a canonical sampler is not a per-draw descriptor") + (ok ? "" : ": " + err));
            }
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "window_drop.ps",
                                           (std::string(kWindows) + "cbuffer big : register(b20) { float4 kk; }\n"
                                                                    "float4 main(float4 pos : SV_Position) : SV_Target { ub[0] = sb[0]; return t0.Sample(s0, pos.xy) * k + kk; }\n")
                                               .c_str(),
                                           "ps_5_0", info, err);
                c.expect(ok, std::string("live: out-of-window shader compiles") + (ok ? "" : ": " + err));
                c.expect(ok && info.drops == 1 && HasSeverity(info.issues, SEV_FAIL),
                         "live: a uniform block outside the b window is a reflection drop (register b20)");
            }
            {
                StageInfo info;
                const bool ok = BuildStage(worker, vfs, "mrt.ps",
                                           "struct O { float4 a : SV_Target0; float4 e : SV_Target4; };\n"
                                           "O main(float4 pos : SV_Position, float2 tc : TEXCOORD0) { O o; o.a = float4(tc,0,1); o.e = pos; return o; }\n",
                                           "ps_5_0", info, err);
                c.expect(ok, std::string("live: MRT shader compiles") + (ok ? "" : ": " + err));
                c.expect(ok && info.svTargets == 5 && HasSeverity(info.issues, SEV_WARN),
                         "live: SV_Target4 is flagged (slot >= 4)");
            }

            // The engine's sampler probe (r5_pp_prog_samplers) depends on this: DXC
            // keeps only SAMPLED samplers, so a body that fetches by texel declares
            // none however many the shared headers declare, and must not be failed
            // for lacking one.
            {
                static const char kDecls[] = "Texture2D img; sampler smp_nofilter; sampler smp_linear;\n";
                std::vector<std::string> fetched, sampled;
                const bool okFetch = ReflectedSamplers(worker, vfs, "texel_fetch.ps",
                                                       (std::string(kDecls) +
                                                        "float4 main(float4 pos : SV_Position) : SV_Target { return img[int2(pos.xy)]; }\n")
                                                           .c_str(),
                                                       fetched, err);
                const bool okSample = ReflectedSamplers(worker, vfs, "sampled.ps",
                                                        (std::string(kDecls) +
                                                         "float4 main(float4 pos : SV_Position) : SV_Target { return img.SampleLevel(smp_nofilter, pos.xy, 0); }\n")
                                                            .c_str(),
                                                        sampled, err);
                c.expect(okFetch && okSample, std::string("live: sampler-reflection shaders compile") + (okFetch && okSample ? "" : ": " + err));
                c.expect(okFetch && fetched.empty(), "live: a texel-fetch-only body reflects no sampler");
                c.expect(okSample && sampled.size() == 1 && sampled[0] == "smp_nofilter",
                         "live: only the sampled sampler reflects, the unused smp_linear is dropped");
            }

            // cross-stage: the VUID-08743 shape
            StageInfo psTc, vsNone, vsTc;
            const bool okPs = BuildStage(worker, vfs, "cross.ps",
                                         "float4 main(float4 pos : SV_Position, float2 tc : TEXCOORD0) : SV_Target { return float4(tc, 0, 1); }\n",
                                         "ps_5_0", psTc, err);
            const bool okVs0 = BuildStage(worker, vfs, "cross0.vs",
                                          "float4 main(float4 p : POSITION) : SV_Position { return p; }\n", "vs_5_0", vsNone, err);
            const bool okVs1 = BuildStage(worker, vfs, "cross1.vs",
                                          "struct VO { float2 tc : TEXCOORD0; float4 pos : SV_Position; };\n"
                                          "VO main(float4 p : POSITION) { VO o; o.tc = p.xy; o.pos = p; return o; }\n",
                                          "vs_5_0", vsTc, err);
            c.expect(okPs && okVs0 && okVs1, "live: cross-stage shaders compile");
            if (okPs && okVs0 && okVs1)
            {
                std::vector<Issue> issues;
                CrossStageCheck(vsNone, psTc, issues);
                c.expect(HasSeverity(issues, SEV_FAIL) && issues[0].text.find("08743") != std::string::npos,
                         "cross-stage: a PS input with no VS output is VUID-08743");
                issues.clear();
                CrossStageCheck(vsTc, psTc, issues);
                c.expect(!HasSeverity(issues, SEV_FAIL) && !HasSeverity(issues, SEV_WARN),
                         "cross-stage: matching TEXCOORD0 passes clean");

                // TEXCOORD1 sits at Location 0 for the PS and Location 1 for the VS, over a float: the engine's retarget
                // territory, so not a failure here
                StageInfo vsTwo, psSecond;
                const bool okTwo = BuildStage(worker, vfs, "cross2.vs",
                                              "struct VO { float a : TEXCOORD0; uint b : TEXCOORD1; float4 pos : SV_Position; };\n"
                                              "VO main(float4 p : POSITION) { VO o; o.a = p.x; o.b = 1; o.pos = p; return o; }\n",
                                              "vs_5_0", vsTwo, err);
                const bool okSecond = BuildStage(worker, vfs, "cross2.ps",
                                                 "float4 main(nointerpolation uint b : TEXCOORD1) : SV_Target { return b; }\n", "ps_5_0", psSecond, err);
                issues.clear();
                if (okTwo && okSecond)
                    CrossStageCheck(vsTwo, psSecond, issues);
                c.expect(okTwo && okSecond && !HasSeverity(issues, SEV_FAIL) && HasSeverity(issues, SEV_WARN),
                         "cross-stage: a semantic written at another Location is a warning");

                // arrays: the engine neither moves, fills nor pads one, so a shape mismatch is a failure even though the
                // semantic is written
                StageInfo vsArray, psSame, psLonger, psShorter;
                const bool okArrays =
                    BuildStage(worker, vfs, "cross_array.vs",
                               "struct VO { float4 a[3] : TEXCOORD0; float4 pos : SV_Position; };\n"
                               "VO main(float4 p : POSITION) { VO o; o.a[0] = p; o.a[1] = p; o.a[2] = p; o.pos = p; return o; }\n",
                               "vs_5_0", vsArray, err) &&
                    BuildStage(worker, vfs, "cross_array3.ps",
                               "float4 main(float4 a[3] : TEXCOORD0) : SV_Target { return a[0] + a[1] + a[2]; }\n",
                               "ps_5_0", psSame, err) &&
                    BuildStage(worker, vfs, "cross_array4.ps",
                               "float4 main(float4 a[4] : TEXCOORD0) : SV_Target { return a[0] + a[1] + a[2] + a[3]; }\n",
                               "ps_5_0", psLonger, err) &&
                    BuildStage(worker, vfs, "cross_array2.ps",
                               "float4 main(float4 a[2] : TEXCOORD0) : SV_Target { return a[0] + a[1]; }\n",
                               "ps_5_0", psShorter, err);
                c.expect(okArrays, std::string("live: arrayed cross-stage shaders compile") + (okArrays ? "" : ": " + err));
                if (okArrays)
                {
                    issues.clear();
                    CrossStageCheck(vsArray, psSame, issues);
                    c.expect(issues.empty(), "cross-stage: matching arrays pass clean");
                    issues.clear();
                    CrossStageCheck(vsArray, psLonger, issues);
                    c.expect(HasSeverity(issues, SEV_FAIL), "cross-stage: a longer PS array is a failure");
                    issues.clear();
                    CrossStageCheck(vsArray, psShorter, issues);
                    c.expect(HasSeverity(issues, SEV_FAIL), "cross-stage: a shorter PS array is a failure");
                }

                // matrices take one Location per column: an array of them is compared by its whole span, and a matrix is no
                // more movable than an array
                StageInfo vsMatArray, vsVecArray, vsMatMoved, psMatArray, psMat;
                const bool okMatrices =
                    BuildStage(worker, vfs, "cross_mat_array.vs",
                               "struct VO { float3x3 m[2] : TEXCOORD0; float4 pos : SV_Position; };\n"
                               "VO main(float4 p : POSITION) { VO o; o.m[0] = (float3x3)p.x; o.m[1] = (float3x3)p.y; o.pos = p;"
                               " return o; }\n",
                               "vs_5_0", vsMatArray, err) &&
                    BuildStage(worker, vfs, "cross_vec_array.vs",
                               "struct VO { float3 m[2] : TEXCOORD0; float4 pos : SV_Position; };\n"
                               "VO main(float4 p : POSITION) { VO o; o.m[0] = p.xyz; o.m[1] = p.yzx; o.pos = p; return o; }\n",
                               "vs_5_0", vsVecArray, err) &&
                    BuildStage(worker, vfs, "cross_mat_moved.vs",
                               "struct VO { float a : TEXCOORD0; float3x3 m : TEXCOORD1; float4 pos : SV_Position; };\n"
                               "VO main(float4 p : POSITION) { VO o; o.a = p.x; o.m = (float3x3)p.y; o.pos = p; return o; }\n",
                               "vs_5_0", vsMatMoved, err) &&
                    BuildStage(worker, vfs, "cross_mat_array.ps",
                               "float4 main(float3x3 m[2] : TEXCOORD0) : SV_Target { return float4(m[0][0] + m[1][2], 1); }\n",
                               "ps_5_0", psMatArray, err) &&
                    BuildStage(worker, vfs, "cross_mat.ps",
                               "float4 main(float3x3 m : TEXCOORD1) : SV_Target { return float4(m[0] + m[2], 1); }\n",
                               "ps_5_0", psMat, err);
                c.expect(okMatrices, std::string("live: matrix cross-stage shaders compile") + (okMatrices ? "" : ": " + err));
                if (okMatrices)
                {
                    issues.clear();
                    CrossStageCheck(vsMatArray, psMatArray, issues);
                    c.expect(issues.empty(), "cross-stage: matching matrix arrays pass clean");
                    issues.clear();
                    CrossStageCheck(vsVecArray, psMatArray, issues);
                    c.expect(HasSeverity(issues, SEV_FAIL), "cross-stage: a matrix array over a vector array is a failure");
                    issues.clear();
                    CrossStageCheck(vsMatMoved, psMat, issues);
                    c.expect(HasSeverity(issues, SEV_FAIL), "cross-stage: a matrix at another Location is a failure");
                }
            }

            // an input the zero-fill replaces is still reported when the producer writes its semantic elsewhere
            {
                const DefineList none;
                std::vector<uint8_t> psSpv, vsSpv;
                std::string e1, e2;
                const bool ok =
                    worker.Compile(vfs, "filled.ps",
                                   "float4 main(float4 pos : SV_Position, float2 a : TEXCOORD0, float2 b : TEXCOORD1) : SV_Target"
                                   " { return float4(a, b); }\n",
                                   "ps_5_0", none, 1, psSpv, e1) == DxcWorker::COMPILED &&
                    worker.Compile(vfs, "filled.vs",
                                   "struct VO { float2 b : TEXCOORD1; float4 pos : SV_Position; };\n"
                                   "VO main(float4 p : POSITION) { VO o; o.b = p.xy; o.pos = p; return o; }\n",
                                   "vs_5_0", none, 1, vsSpv, e2) == DxcWorker::COMPILED;
                StageInfo psInfo, vsInfo, repaired;
                std::string e3;
                const bool linked = ok && ReflectSpirv(psSpv, R5_VK_STAGE_PIXEL, psInfo, e3) &&
                                    ReflectSpirv(vsSpv, R5_VK_STAGE_VERTEX, vsInfo, e3) && RepairPixelInputs(vsSpv, psSpv, repaired);
                c.expect(linked, std::string("live: moved-semantic shaders compile and are repaired") + (ok ? "" : ": " + e1 + e2));
                if (linked)
                {
                    std::vector<Issue> issues;
                    CrossStageCheck(vsInfo, repaired, issues, &psInfo);
                    c.expect(std::any_of(issues.begin(), issues.end(), [](const Issue& i)
                                         {
                                             return i.sev == SEV_WARN && i.text.find("TEXCOORD1") != std::string::npos &&
                                                    i.text.find("reads zero") != std::string::npos;
                                         }),
                             "cross-stage: a zero-filled input whose semantic sits at another Location is reported");
                }
            }

            // interface zero-fill (vkInterfaceFill): the models_selflight -> accum_emissive shape. D3D11 reads a PS input
            // with no VS output as 0; the engine rewrites such an input into a zero-initialised Private variable.
            {
                const DefineList none;
                std::vector<uint8_t> psSpv, vsNoneSpv, vsTcSpv;
                std::string e1, e2, e3;
                const bool okPs2 = worker.Compile(vfs, "fill.ps",
                                                  "float4 main(float4 pos : SV_Position, float2 tc : TEXCOORD0) : SV_Target { return float4(tc, 0, 1); }\n",
                                                  "ps_5_0", none, 1, psSpv, e1) == DxcWorker::COMPILED;
                const bool okVs2 = worker.Compile(vfs, "fill0.vs",
                                                  "float4 main(float4 p : POSITION) : SV_Position { return p; }\n", "vs_5_0", none, 1, vsNoneSpv, e2) ==
                                   DxcWorker::COMPILED;
                const bool okVs3 = worker.Compile(vfs, "fill1.vs",
                                                  "struct VO { float2 tc : TEXCOORD0; float4 pos : SV_Position; };\n"
                                                  "VO main(float4 p : POSITION) { VO o; o.tc = p.xy; o.pos = p; return o; }\n",
                                                  "vs_5_0", none, 1, vsTcSpv, e3) == DxcWorker::COMPILED;
                c.expect(okPs2 && okVs2 && okVs3, "live: zero-fill shaders compile");
                if (okPs2 && okVs2 && okVs3)
                {
                    const u32* ps = reinterpret_cast<const u32*>(psSpv.data());
                    const size_t psN = psSpv.size() / 4;
                    const u32 vsNoneOut = r5_spirv_vertex_output_locations(reinterpret_cast<const u32*>(vsNoneSpv.data()),
                                                                           vsNoneSpv.size() / 4);
                    const u32 vsTcOut = r5_spirv_vertex_output_locations(reinterpret_cast<const u32*>(vsTcSpv.data()),
                                                                         vsTcSpv.size() / 4);
                    const u32 cand = r5_spirv_fragment_fill_candidates(ps, psN);
                    c.expect(vsNoneOut == 0 && vsTcOut == 1 && cand == 1,
                             "zero-fill: SV_Position-only VS writes no location, TEXCOORD0 VS writes 1, PS reads location 0");

                    xr_vector<u32> patched;
                    c.expect(r5_spirv_zero_fill_inputs(ps, psN, cand & ~vsNoneOut, patched),
                             "zero-fill: the unmatched TEXCOORD0 input is rewritten");
                    xr_vector<u32> untouched;
                    c.expect((cand & ~vsTcOut) == 0 && !r5_spirv_zero_fill_inputs(ps, psN, cand & ~vsTcOut, untouched),
                             "zero-fill: a matched interface needs no rewrite");
                    StageInfo repaired, unrepaired;
                    c.expect(RepairPixelInputs(vsNoneSpv, psSpv, repaired) && repaired.inputs.empty() &&
                                 !RepairPixelInputs(vsTcSpv, psSpv, unrepaired),
                             "pair check: the pixel inputs are repaired only where the engine would");

                    std::vector<uint8_t> bytes(patched.size() * sizeof(u32));
                    memcpy(bytes.data(), patched.data(), bytes.size());
                    StageInfo patchedPs, vsInfo;
                    std::string err2;
                    const bool reflected = !bytes.empty() && ReflectSpirv(bytes, R5_VK_STAGE_PIXEL, patchedPs, err2) &&
                                           ReflectSpirv(vsNoneSpv, R5_VK_STAGE_VERTEX, vsInfo, err2);
                    c.expect(reflected, std::string("zero-fill: the rewritten module parses") + (reflected ? "" : ": " + err2));
                    if (reflected)
                    {
                        std::vector<Issue> issues;
                        CrossStageCheck(vsInfo, patchedPs, issues);
                        c.expect(patchedPs.inputs.empty() && !HasSeverity(issues, SEV_FAIL),
                                 "zero-fill: the rewritten PS has no input left for the VS to miss (no 08743)");
                    }
                }
            }

            // zero-fill must leave an interpolated input alone: EvaluateAttributeCentroid/Snapped compile to OpExtInst
            // InterpolateAt*, whose interpolant has to stay an Input variable (VUID-StandaloneSpirv-OpExtInst-04672); a Private
            // rewrite would make the module invalid. The plainly loaded TEXCOORD1 next to it is still rewritten.
            {
                const DefineList none;
                std::vector<uint8_t> evSpv, vsNoneSpv;
                std::string e1, e2;
                const bool okEv = worker.Compile(vfs, "fill_eval.ps",
                                                 "struct P { float4 a : TEXCOORD0; float4 b : TEXCOORD1; float4 c : TEXCOORD2; };\n"
                                                 "float4 main(P I) : SV_Target { return EvaluateAttributeCentroid(I.a) + I.b + "
                                                 "EvaluateAttributeSnapped(I.c, int2(1, 1)); }\n",
                                                 "ps_5_0", none, 1, evSpv, e1) == DxcWorker::COMPILED;
                const bool okVs = worker.Compile(vfs, "fill_eval.vs",
                                                 "float4 main(float4 p : POSITION) : SV_Position { return p; }\n", "vs_5_0", none, 1, vsNoneSpv, e2) ==
                                  DxcWorker::COMPILED;
                c.expect(okEv && okVs, std::string("live: interpolant zero-fill shaders compile") + (okEv && okVs ? "" : ": " + e1));
                if (okEv && okVs)
                {
                    const u32* ps = reinterpret_cast<const u32*>(evSpv.data());
                    const size_t psN = evSpv.size() / 4;
                    const u32 cand = r5_spirv_fragment_fill_candidates(ps, psN);
                    c.expect(cand == 2, "zero-fill: InterpolateAt* inputs (locations 0, 2) are not candidates, the loaded one is");

                    xr_vector<u32> patched;
                    const bool rewrote = r5_spirv_zero_fill_inputs(ps, psN, cand, patched);
                    c.expect(rewrote, "zero-fill: the loaded input beside the interpolants is rewritten");
                    if (rewrote)
                    {
                        std::vector<uint8_t> bytes(patched.size() * sizeof(u32));
                        memcpy(bytes.data(), patched.data(), bytes.size());
                        StageInfo info;
                        std::string err3;
                        const bool reflected = ReflectSpirv(bytes, R5_VK_STAGE_PIXEL, info, err3);
                        bool keptInputs = reflected && info.inputs.size() == 2;
                        for (const IoVar& in : info.inputs)
                            keptInputs = keptInputs && (in.location == 0 || in.location == 2);
                        c.expect(keptInputs, "zero-fill: the interpolants stay Input variables, the loaded one is gone");
                    }
                }
            }

            // Depth-only colour output strip through the real compiler: an alpha-tested caster that a zero-attachment scope
            // keeps for its clip() loses its SV_Target exports but keeps the discard, and BuiltIn FragDepth is never touched.
            {
                const DefineList none;
                std::vector<uint8_t> mrtSpv, depthSpv;
                std::string e1, e2;
                const bool okMrt = worker.Compile(vfs, "strip_mrt.ps",
                                                  "struct O { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; };\n"
                                                  "O main(float4 pos : SV_Position, float2 tc : TEXCOORD0)\n"
                                                  "{ clip(tc.x - 0.5); O o; o.a = float4(tc, 0, 1); o.b = pos; o.c = pos.zzzz; o.d = pos.wwww; return o; }\n",
                                                  "ps_5_0", none, 1, mrtSpv, e1) == DxcWorker::COMPILED;
                const bool okDepth = worker.Compile(vfs, "strip_depth.ps",
                                                    "struct O { float4 a : SV_Target0; float z : SV_Depth; };\n"
                                                    "O main(float4 pos : SV_Position, float2 tc : TEXCOORD0)\n"
                                                    "{ clip(tc.x - 0.5); O o; o.a = float4(tc, 0, 1); o.z = pos.z; return o; }\n",
                                                    "ps_5_0", none, 1, depthSpv, e2) == DxcWorker::COMPILED;
                c.expect(okMrt && okDepth,
                         std::string("live: output-strip shaders compile") + (okMrt && okDepth ? "" : ": " + e1 + e2));
                if (okMrt)
                {
                    const u32* w = reinterpret_cast<const u32*>(mrtSpv.data());
                    const size_t n = mrtSpv.size() / 4;
                    StageInfo before;
                    std::string err2;
                    const bool reflectedBefore = ReflectSpirv(mrtSpv, R5_VK_STAGE_PIXEL, before, err2);
                    c.expect(reflectedBefore && before.outputs.size() == 4 && CountDiscards(w, n) > 0,
                             "strip: the 4-MRT alpha-tested shader writes four colour outputs and discards");
                    xr_vector<u32> stripped;
                    const bool rewrote = r5_spirv_strip_fragment_outputs(w, n, stripped);
                    c.expect(rewrote, "strip: the 4-MRT alpha-tested shader is rewritten");
                    if (rewrote)
                    {
                        StageInfo after;
                        const std::vector<uint8_t> bytes = WordsToBytes(stripped);
                        const bool reflected = ReflectSpirv(bytes, R5_VK_STAGE_PIXEL, after, err2);
                        c.expect(reflected && after.outputs.empty() && after.svTargets == 0,
                                 std::string("strip: no colour output remains and the module parses") +
                                     (reflected ? "" : ": " + err2));
                        c.expect(CountDiscards(stripped.data(), stripped.size()) == CountDiscards(w, n),
                                 "strip: the discard is preserved");
                        xr_vector<u32> again;
                        c.expect(!r5_spirv_strip_fragment_outputs(stripped.data(), stripped.size(), again) && again.empty(),
                                 "strip: a second call finds nothing to do");
                    }
                }
                if (okDepth)
                {
                    const u32* w = reinterpret_cast<const u32*>(depthSpv.data());
                    const size_t n = depthSpv.size() / 4;
                    xr_vector<u32> stripped;
                    const bool rewrote = r5_spirv_strip_fragment_outputs(w, n, stripped);
                    c.expect(rewrote, "strip: SV_Target0 beside SV_Depth is rewritten");
                    if (rewrote)
                    {
                        StageInfo after;
                        std::string err2;
                        const std::vector<uint8_t> bytes = WordsToBytes(stripped);
                        const bool reflected = ReflectSpirv(bytes, R5_VK_STAGE_PIXEL, after, err2);
                        c.expect(reflected && after.outputs.empty(),
                                 std::string("strip: SV_Target0 is gone") + (reflected ? "" : ": " + err2));
                        c.expect(HasBuiltInDecoration(w, n, 22) && HasBuiltInDecoration(stripped.data(), stripped.size(), 22),
                                 "strip: BuiltIn FragDepth is still decorated");
                        c.expect(CountDiscards(stripped.data(), stripped.size()) == CountDiscards(w, n) &&
                                     CountDiscards(w, n) > 0,
                                 "strip: the discard beside FragDepth is preserved");
                    }
                }
            }

            // Narrow VS->PS vectors through the real compiler: the ssfx_water shape (VS float3, PS float4 at Location 2) next
            // to a matched float4 at Location 0.
            {
                const DefineList none;
                std::vector<uint8_t> vsSpv, psSpv;
                std::string e1, e2;
                const bool okVs = worker.Compile(vfs, "pad.vs",
                                                 "struct VO { [[vk::location(0)]] float4 a : TEXCOORD0; [[vk::location(2)]] float3 b : TEXCOORD2;\n"
                                                 "            float4 pos : SV_Position; };\n"
                                                 "VO main([[vk::location(0)]] float4 p : POSITION) { VO o; o.a = p; o.b = p.xyz; o.pos = p; return o; }\n",
                                                 "vs_5_0", none, 1, vsSpv, e1) == DxcWorker::COMPILED;
                const bool okPs = worker.Compile(vfs, "pad.ps",
                                                 "float4 main(float4 pos : SV_Position, [[vk::location(0)]] float4 a : TEXCOORD0,\n"
                                                 "            [[vk::location(2)]] float4 b : TEXCOORD2) : SV_Target { return a * b; }\n",
                                                 "ps_5_0", none, 1, psSpv, e2) == DxcWorker::COMPILED;
                c.expect(okVs && okPs, std::string("live: narrow-pad shaders compile") + (okVs && okPs ? "" : ": " + e1 + e2));
                if (okVs && okPs)
                {
                    const u32* vsW = reinterpret_cast<const u32*>(vsSpv.data());
                    const u32* psW = reinterpret_cast<const u32*>(psSpv.data());
                    const size_t vsN = vsSpv.size() / 4, psN = psSpv.size() / 4;
                    u8 vsComps[32], psComps[32];
                    const bool vsOk = r5_spirv_vertex_output_components(vsW, vsN, vsComps);
                    const u32 cand = r5_spirv_fragment_input_components(psW, psN, psComps);
                    c.expect(vsOk && vsComps[0] == 4 && vsComps[2] == 3 && vsComps[1] == 0 && vsComps[3] == 0,
                             "pad: the vertex module writes float4 at Location 0 and float3 at Location 2");
                    c.expect(cand == 5u && psComps[0] == 4 && psComps[2] == 4 && psComps[1] == 0,
                             "pad: the pixel module reads float4 at Locations 0 and 2");

                    StageInfo vsInfo, psBefore;
                    std::string err2;
                    const bool reflected0 = ReflectSpirv(vsSpv, R5_VK_STAGE_VERTEX, vsInfo, err2) &&
                                            ReflectSpirv(psSpv, R5_VK_STAGE_PIXEL, psBefore, err2);
                    c.expect(reflected0, "pad: the compiled pair reflects");
                    if (reflected0)
                    {
                        std::vector<Issue> issues;
                        CrossStageCheck(vsInfo, psBefore, issues);
                        c.expect(HasSeverity(issues, SEV_FAIL), "pad: the unpatched pair reads more components than written");
                    }

                    xr_vector<u32> padded;
                    const bool rewrote = r5_spirv_pad_narrow_inputs(psW, psN, vsComps, padded);
                    c.expect(rewrote, "pad: the narrow Location 2 input is rewritten");
                    if (rewrote && reflected0)
                    {
                        StageInfo psAfter;
                        const std::vector<uint8_t> bytes = WordsToBytes(padded);
                        const bool reflected = ReflectSpirv(bytes, R5_VK_STAGE_PIXEL, psAfter, err2);
                        c.expect(reflected, std::string("pad: the rewritten module parses") + (reflected ? "" : ": " + err2));
                        if (reflected)
                        {
                            u32 comps0 = 0, comps2 = 0;
                            for (const IoVar& in : psAfter.inputs)
                            {
                                if (in.location == 0)
                                    comps0 = in.comps;
                                else if (in.location == 2)
                                    comps2 = in.comps;
                            }
                            c.expect(comps0 == 4 && comps2 == 3, "pad: Location 2 now reads 3 components, Location 0 still 4");
                            std::vector<Issue> issues;
                            CrossStageCheck(vsInfo, psAfter, issues);
                            c.expect(!HasSeverity(issues, SEV_FAIL), "pad: the rewritten pair passes the cross-stage check");
                        }
                        c.expect(VectorTypesUnique(padded.data(), padded.size()), "pad: no vector type is declared twice");
                        xr_vector<u32> again;
                        c.expect(!r5_spirv_pad_narrow_inputs(padded.data(), padded.size(), vsComps, again) && again.empty(),
                                 "pad: a second call finds nothing to do");
                    }

                    // A matched pair (VS writes float4 at Location 2 too) is left alone.
                    u8 matched[32];
                    memcpy(matched, vsComps, sizeof(matched));
                    matched[2] = 4;
                    xr_vector<u32> untouched;
                    c.expect(!r5_spirv_pad_narrow_inputs(psW, psN, matched, untouched) && untouched.empty(),
                             "pad: a matched pair needs no rewrite");
                }
            }

            // Invariant Position through the real compiler path: DxcWorker::Compile applies r5_spirv_invariant_position
            // to what DXC returns, exactly as CShaderCompilerVK does, so every compiled vertex / domain / geometry module
            // must come back with its Position output decorated and its Position input (geometry) untouched.
            {
                struct PositionCase
                {
                    const char* name;
                    const char* shader;
                    const char* target;
                    const char* source;
                };
                static const PositionCase kPositionCases[] = {
                    {"vertex", "inv.vs", "vs_5_0", "float4 main(float4 p : POSITION) : SV_Position { return p; }\n"},
                    {"domain", "inv.ds", "ds_5_0",
                     "struct PCF { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };\n"
                     "struct CP { float4 pos : POSITION; };\n"
                     "[domain(\"tri\")]\n"
                     "float4 main(PCF pcf, float3 bary : SV_DomainLocation, const OutputPatch<CP, 3> patch) : SV_Position\n"
                     "{ return patch[0].pos * bary.x + patch[1].pos * bary.y + patch[2].pos * bary.z; }\n"},
                    {"geometry", "inv.gs", "gs_5_0",
                     "struct GSV { float4 pos : SV_Position; };\n"
                     "[maxvertexcount(3)]\n"
                     "void main(triangle float4 ip[3] : SV_Position, inout TriangleStream<GSV> os)\n"
                     "{ for (int i = 0; i < 3; ++i) { GSV o; o.pos = ip[i]; os.Append(o); } }\n"},
                };
                const DefineList none;
                for (const PositionCase& pc : kPositionCases)
                {
                    std::vector<uint8_t> spv;
                    std::string e;
                    const bool ok = worker.Compile(vfs, pc.shader, pc.source, pc.target, none, 1, spv, e) == DxcWorker::COMPILED;
                    c.expect(ok, std::string("live: invariant position ") + pc.name + " shader compiles" + (ok ? "" : ": " + e));
                    if (!ok)
                        continue;
                    c.expect(PositionOutputsInvariantOnly(spv),
                             std::string("invariant position: compiled ") + pc.name + " module has an Invariant Position output");
                    xr_vector<u32> again;
                    c.expect(!r5_spirv_invariant_position(reinterpret_cast<const u32*>(spv.data()), spv.size() / 4, again),
                             std::string("invariant position: compiled ") + pc.name + " module needs no second pass");
                }

                // A pixel shader reads SV_Position as FragCoord (an Input): the pass never touches a fragment module.
                std::vector<uint8_t> psSpv;
                std::string e;
                const bool okPs = worker.Compile(vfs, "inv.ps", "float4 main(float4 p : SV_Position) : SV_Target { return p; }\n",
                                                 "ps_5_0", none, 1, psSpv, e) == DxcWorker::COMPILED;
                xr_vector<u32> psOut;
                c.expect(okPs && !r5_spirv_invariant_position(reinterpret_cast<const u32*>(psSpv.data()), psSpv.size() / 4, psOut),
                         "invariant position: a compiled pixel shader is not decorated");
            }

            RunBusMaskLiveCases(c, worker);
            RunSetRemapLiveCases(c, worker, vfs);
            RunTablePadLiveCases(c, worker, vfs);
            RunBuiltinLiveCases(c, worker, vfs);
        }

    } // namespace

    int RunSelfTest(const DxcShared* dxc)
    {
        SetQuietLog(true); // rule 5's impure-return report is provoked on purpose
        Checker c;

        printf("r5_shader_validator --selftest\n");
        RunShimCases(c);
        RunAtan2Cases(c);
        printf("  shim rules:   %d checks, %d failed\n", c.checks, c.failed);

        const int shimChecks = c.checks;
        const int shimFailed = c.failed;
        RunVfsCases(c);
        printf("  vfs/scripts:  %d checks, %d failed\n", c.checks - shimChecks, c.failed - shimFailed);

        const int hdrChecks = c.checks;
        const int hdrFailed = c.failed;
        RunHdr10Cases(c);
        printf("  hdr10 shots:  %d checks, %d failed\n", c.checks - hdrChecks, c.failed - hdrFailed);

        const int depthChecks = c.checks;
        const int depthFailed = c.failed;
        RunDepthLayoutPlanCases(c);
        printf("  depth plan:   %d checks, %d failed\n", c.checks - depthChecks, c.failed - depthFailed);

        const int spvChecks = c.checks;
        const int spvFailed = c.failed;
        RunSpirvPassCases(c);
        RunSetRemapCases(c);
        RunTablePadCases(c);
        RunBuiltinCases(c);
        printf("  spirv passes: %d checks, %d failed\n", c.checks - spvChecks, c.failed - spvFailed);

        const int liveChecks = c.checks;
        const int liveFailed = c.failed;
        if (dxc)
        {
            RunLiveCases(c, dxc);
            printf("  live DXC:     %d checks, %d failed (%s)\n", c.checks - liveChecks, c.failed - liveFailed,
                   DxcPath(dxc).c_str());
        }
        else
            printf("  live DXC:     skipped (dxcompiler.dll not found)\n");

        printf("selftest: %d checks, %d failed - %s\n", c.checks, c.failed,
               c.failed != 0 ? "FAIL" : dxc ? "PASS"
                                            : "INCOMPLETE");
        SetQuietLog(false);
        return c.failed;
    }

} // namespace r5v
