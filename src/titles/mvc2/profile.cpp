// MvC2's title profile (Marvel vs. Capcom 2, title 43430007): its natives table (natives.cpp), its API skips with
// their default bits, its markers and hooks. README.md: the settings and facts
#include "titles/mvc2/mvc2.h"
#include "titles/title.h"

namespace olive {
namespace titles {
namespace {
using namespace x86::jit;
using namespace x86::titles::mvc2;

// 0x287ee0(flags) with flags 0 pushes a constant-load header, 12 words from 0x291080 and four transposes of the matrix
// at 0x291030 (210 guest instructions); its inputs repeat on 99.9 % of calls (Cemu D3DW input watch, kit t287w) and
// skipping it on every call leaves the Cemu frames identical (kit t287c): bit 256 skips it when they repeat (default:
// console kit t287k -6.1 %, every hash identical)
const uint32_t g_t287_inputs[2][2] = {{0x291030, 0x40}, {0x291080, 0x30}};
// The commit 0x288040 (thiscall, the device: 7 callers, none reads eax) pushes c0-c1 (8 viewport words), then the
// 0x30-word table 0x291220 (0x2910b0 / 0x291170 with other modes) as vertex program slots 0-11 through 0x287810 (a
// fixed-function program), 78 words, 131 guest
// instructions (jitprof kit agmp2: own 57 + 0x287810 63 + the reserve 11). Its inputs: device +8, +0x508 .. +0x51c,
// +0xaa8 / +0xaac, the globals 0x292fd4 / 0x29309c / 0x2930c0, the tables, and the vertex shader's flag bit 2 ([+0x37c]
// + 4): clear, the call stops after 7 instructions (25 % of calls), so that term gates the skip. No other routine
// loads c0-c1 (0x287ee0 loads from c60, the game's constants from c96). Inputs repeat ~84 % with the shader pointer, ~95 % with its flag (D3DW, kits
// agmw1* / agmw2)
const uint32_t g_c288040_inputs[8][2] = {{0x293108, 4}, {0x293608, 8}, {0x293618, 8}, {0x293ba8, 8},
                                         {0x292fd4, 4}, {0x29309c, 4}, {0x2930c0, 4}, {0x2910b0, 0x230}};
const ApiSkipTerm g_c288040_terms[1] = {{0x29347c, 4, ApiSkipTerm::TERM_DEREF | ApiSkipTerm::TERM_GATE, 2}};
// the 0x30 table words go to vertex program slots 0-11 (0x1e9c / 0xb00): SetVertexShader's program load 0x287e00
// (slot 0), LoadVertexShaderProgram 0x288000 and the game's raw pushes 0x2837a0 overwrite them, so their entries drop
// the copy
const uint32_t g_c288040_clear[3] = {0x287e00, 0x288000, 0x2837a0};
const ApiSkipExtra g_c288040_extra = {g_c288040_terms, 1, 0, {}, 0, g_c288040_clear, 3};
// the combiner compiler 0x290790(device, dirty), called only from the flush 0x28cce0 (returns to 0x28cd05): reads
// device +8 (and clears / sets its bits 0x40 / 0x10000), +0x36c (a pixel shader: nothing to do), the globals
// 0x292ffc / 0x293038, per texture stage the fields +0x30 .. +0x50 (ops and arguments) and whether the stage has a
// texture (device +0xb38: null or not); pushes ~38 words, 311 guest instructions on average (kit agmp2); returns
// the dirty word it got (| 0x400f in the 0x10000 case, which the memo's check refuses)
const uint32_t g_comb_inputs[8][2] = {{0x293108, 4}, {0x29346c, 4}, {0x292ffc, 4}, {0x293038, 4},
                                      {0x292c90, 0x24}, {0x292d10, 0x24}, {0x292d90, 0x24}, {0x292e10, 0x24}};
const ApiSkipTerm g_comb_terms[4] = {{0x293c38, 0, ApiSkipTerm::TERM_ZERO, ~0u}, {0x293c3c, 0, ApiSkipTerm::TERM_ZERO, ~0u},
                                     {0x293c40, 0, ApiSkipTerm::TERM_ZERO, ~0u}, {0x293c44, 0, ApiSkipTerm::TERM_ZERO, ~0u}};
// the pixel shader commit 0x28b960 (flush bit 0x100) loads the same combiner registers: it drops the copy
const uint32_t g_comb_clear[1] = {0x28b960};
const ApiSkipExtra g_comb_extra = {g_comb_terms, 4, 0x28cd05, {0x8b, 0xd8, 0xf6, 0xc7, 0x40, 0x74, 0x06, 0x56, 0xe8, 0xbe, 0xed, 0xff, 0xff, 0xf6, 0xc3, 0x0f}, 8,
                                   g_comb_clear, 1};
// T3a / T3b: SetVertexShader (bit 4, default: kit AS1 -6.8 %, display hashes identical: the device at [0x2930f8]
// keeps the current handle at +0x380; 310 = the call's average, kit HF2), and the T3b ceilings (timing only)
const ApiSkipDesc api_skips[] = {
    {"svs", 0x288130, {0x51, 0x53, 0x8b, 0x5c, 0x24, 0x0c, 0xf6, 0xc3, 0x01, 0x55, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29}, 4,
     ApiSkipDesc::DEVICE_FIELD, 4, 0, 4, 0, 0x2930f8, 0x380, 0, 310, 0},
    {"drawA", 0x2870f0, {0x55, 0x8b, 0xec, 0x83, 0xec, 0x14, 0x57, 0x8b, 0x3d, 0xf8, 0x30, 0x29, 0x00, 0x8b, 0xcf, 0x89}, 8,
     ApiSkipDesc::ALWAYS, 0x10, 0, 4, 0, 0, 0, 0, 300, 0},
    {"drawB", 0x287250, {0x55, 0x8b, 0xec, 0x83, 0xec, 0x08, 0x53, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29, 0x00, 0x8b, 0x46}, 16,
     ApiSkipDesc::ALWAYS, 0xc, 0, 4, 0, 0, 0, 0, 300, 0},
    {"287ee0", 0x287ee0, {0x8b, 0x44, 0x24, 0x04, 0xa8, 0x10, 0x53, 0x8b, 0x1d, 0xf8, 0x30, 0x29, 0x00, 0x8b, 0x4b, 0x08}, 32,
     ApiSkipDesc::ALWAYS, 4, 0, 4, 0, 0, 0, 0, 40, 0},
    {"287ee0-same", 0x287ee0, {0x8b, 0x44, 0x24, 0x04, 0xa8, 0x10, 0x53, 0x8b, 0x1d, 0xf8, 0x30, 0x29, 0x00, 0x8b, 0x4b, 0x08}, 256,
     ApiSkipDesc::INPUTS_SAME, 4, 0, 4, 0, 0, 0, 0, 210, 0, g_t287_inputs, 2},
    // the viewport / fixed-program commit 0x288040: bit 512 ceiling (timing only: Cemu frames differ), bit 1024
    // skipped when its inputs repeat (default: kit d1a +5.4 % both tiers); the device 0x293100 = [0x2930f8], a static object
    {"288040-ceiling", 0x288040, {0x56, 0x8b, 0xf1, 0x8b, 0x86, 0x7c, 0x03, 0x00, 0x00, 0xf6, 0x40, 0x04, 0x02, 0x0f, 0x84, 0xda}, 512,
     ApiSkipDesc::ALWAYS, 0, 0, 4, 0, 0, 0, 0, 131, 0},
    {"288040-same", 0x288040, {0x56, 0x8b, 0xf1, 0x8b, 0x86, 0x7c, 0x03, 0x00, 0x00, 0xf6, 0x40, 0x04, 0x02, 0x0f, 0x84, 0xda}, 1024,
     ApiSkipDesc::INPUTS_SAME, 0, 1, 4, 0, 0, 0, 0, 131, 0, g_c288040_inputs, 8, 0x293100, &g_c288040_extra},
    // bit 2048: the combiner compiler skipped when its inputs repeat, with the memo (eax = the dirty argument)
    {"comb-same", 0x290790, {0x8b, 0x4c, 0x24, 0x04, 0x8b, 0x81, 0x6c, 0x03, 0x00, 0x00, 0x81, 0xec, 0xb8, 0x00, 0x00, 0x00}, 2048,
     ApiSkipDesc::INPUTS_SAME, 8, 0, 4, 0, 0, 0, 0, 311, 0, g_comb_inputs, 8, 0x293100, &g_comb_extra},
    {"svs-ceiling", 0x288130, {0x51, 0x53, 0x8b, 0x5c, 0x24, 0x0c, 0xf6, 0xc3, 0x01, 0x55, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29}, 64,
     ApiSkipDesc::ALWAYS, 4, 0, 4, 0, 0, 0, 0, 310, 0},
};
// the title's markers (settings.inc)
const TitleSwitch switches[] = {
    {"mvnative", "mv.batch2"},
    {"setvs", "mv.setvs"},
    {"mvnative3", "mv.batch3"},
};
}  // namespace

extern const TitleProfile g_mvc2_profile = [] {
    TitleProfile p;
    p.name = "MvC2";
    p.title_ids[0] = 0x43430007u;
    p.natives = g_mvc2_natives, p.natives_n = g_mvc2_natives_n;
    p.api_skips = api_skips, p.api_skips_n = sizeof api_skips / sizeof api_skips[0];
    p.api_skip_default = 4 | 256 | 1024 | 2048;  // svs, 287ee0-same, 288040-same, comb-same (above)
    p.switches = switches, p.switches_n = sizeof switches / sizeof switches[0];
#if !OLIVE_RELEASE
    p.report = setvs_report;
#endif
    p.signal_traps.param = 5, p.signal_traps.cmd = 1;  // D1 (marker trapnowait): its signal-only traps
    return p;
}();

}  // namespace titles
}  // namespace olive
