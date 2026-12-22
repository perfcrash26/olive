// Halo's title profile (Halo: Combat Evolved, title 4d530004): its natives table (natives.cpp), its API skips (none
// on by default), its markers and quirks. README.md: the settings and facts
#include "titles/halo/halo.h"
#include "titles/title.h"

namespace olive {
namespace titles {
namespace {
using namespace x86::jit;
using namespace x86::titles::halo;

// T3a (off by default; run key apiskip): SetRenderState (states < 0x74: D3D's copy at 0x18f380 + 4 * state; 21
// instructions for states < 0x52 (the push through 0x1820a0), else 12), the texture-stage setter (ecx stage, edx type:
// D3D's copy at 0x18f180 + 4 * (32 * stage + type)); T3c ceiling, timing only: DrawIndexedVertices (~720 instructions)
const ApiSkipDesc api_skips[] = {
    {"setrs", 0x1820f0, {0x56, 0x8b, 0x74, 0x24, 0x08, 0x83, 0xfe, 0x52, 0x7d, 0x1f, 0x8b, 0x0c, 0xb5, 0xc8, 0x08, 0x1f}, 1,
     ApiSkipDesc::STATE_TABLE, 8, 0, 8, 0x74, 0x18f380, 0, 0x52, 21, 12},
    {"texstage", 0x182150, {0x8b, 0x04, 0x95, 0xe0, 0xf0, 0x18, 0x00, 0x56, 0x8b, 0x35, 0x08, 0xf8, 0x18, 0x00, 0xc1, 0xe1}, 2,
     ApiSkipDesc::STATE_TABLE, 4, 1, 4, 0x80, 0x18f180, 0, 0, 11, 0},
    {"halodraw", 0x1842d0, {0x55, 0x8b, 0xec, 0x83, 0xec, 0x08, 0x53, 0x56, 0x8b, 0x35, 0x90, 0x23, 0x19, 0x00, 0x8b, 0x86}, 128,
     ApiSkipDesc::ALWAYS, 0xc, 0, 4, 0, 0, 0, 0, 720, 0},
};
// the title's markers (settings.inc)
const TitleSwitch switches[] = {
    {"halosetrs", "halo.setrs"},
    {"ibrceil", "halo.ibrceil"},
    {"ibr", "halo.ibr"},
};
}  // namespace

extern const TitleProfile g_halo_profile = [] {
    TitleProfile p;
    p.name = "Halo";
    p.title_ids[0] = 0x4d530004u;
    p.natives = g_halo_natives, p.natives_n = g_halo_natives_n;
    p.api_skips = api_skips, p.api_skips_n = sizeof api_skips / sizeof api_skips[0];
    p.api_skip_default = 1 | 2;  // setrs, texstage: console hp2 12-18 ship +2.8 % (t1) / +3.0 % (t2), hashes identical
    // it claims fixed physical memory under its image (XPhysicalAlloc at 0x61000 and 0x3a6000)
    p.switches = switches, p.switches_n = sizeof switches / sizeof switches[0];
    p.quirks = Q_XBE_REMAP;
    return p;
}();

}  // namespace titles
}  // namespace olive
