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
    {"svs-ceiling", 0x288130, {0x51, 0x53, 0x8b, 0x5c, 0x24, 0x0c, 0xf6, 0xc3, 0x01, 0x55, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29}, 64,
     ApiSkipDesc::ALWAYS, 4, 0, 4, 0, 0, 0, 0, 310, 0},
};
// the title's markers (settings.inc)
const TitleSwitch switches[] = {
    {"mvnative", "mv.batch2"},
    {"setvs", "mv.setvs"},
};
}  // namespace

extern const TitleProfile g_mvc2_profile = [] {
    TitleProfile p;
    p.name = "MvC2";
    p.title_ids[0] = 0x43430007u;
    p.natives = g_mvc2_natives, p.natives_n = g_mvc2_natives_n;
    p.api_skips = api_skips, p.api_skips_n = sizeof api_skips / sizeof api_skips[0];
    p.api_skip_default = 4 | 256;  // svs and 287ee0-same (above)
    p.switches = switches, p.switches_n = sizeof switches / sizeof switches[0];
#if !OLIVE_RELEASE
    p.report = setvs_report;
#endif
    p.signal_traps.param = 5, p.signal_traps.cmd = 1;  // D1 (marker trapnowait): its signal-only traps
    return p;
}();

}  // namespace titles
}  // namespace olive
