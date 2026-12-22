// MvC2 module internals (included only inside src/titles/mvc2): the natives table and the native routines it lists
// (natives.cpp, setvs.cpp), the SetVertexShader routine's diagnostics (SETVS lines)
#pragma once
#include "jit/native_api.h"

#include <stddef.h>

namespace x86 {
namespace titles {
namespace mvc2 {
extern const jit::NativeDesc g_mvc2_natives[];  // natives.cpp: the XDK library natives of this build, then its own
extern const size_t g_mvc2_natives_n;
// natives.cpp (batch 2)
uint32_t mv_viewport(Cpu &c, uint32_t budget, bool check_bytes);  // D3D viewport constants 0x283830
uint32_t native_mvviewport(Cpu &c, uint32_t budget);
uint32_t native_mvattr1(Cpu &c, uint32_t budget);        // vertex-attribute loop 0x28cde1
uint32_t native_mvattr2(Cpu &c, uint32_t budget);        // vertex-attribute loop 0x28ce20
uint32_t native_mvxform(Cpu &c, uint32_t budget);        // 4x4 transform 0x1efcc0
uint32_t native_mvxform_thunk(Cpu &c, uint32_t budget);  // its jmp thunk 0x1eead0
uint32_t native_mvftol(Cpu &c, uint32_t budget);         // _ftol 0x278dbc
uint32_t native_mvrot3(Cpu &c, uint32_t budget);         // 3x3 rotation 0x1ef9c0
// natives_d3d.cpp (batch 3)
uint32_t native_mvconsts(Cpu &c, uint32_t budget);   // push-buffer constant runs 0x287810
uint32_t native_mvcombkey(Cpu &c, uint32_t budget);  // register-combiner input byte 0x2906f0
uint32_t native_mvxpose(Cpu &c, uint32_t budget);    // SSE 4x4 transpose 0x2128a5
uint32_t native_mvpscomb(Cpu &c, uint32_t budget);   // register combiners of the texture stages 0x290790
uint32_t native_mvidxcopy(Cpu &c, uint32_t budget);  // DrawIndexedVertices: index copy loop 0x287390
uint32_t native_mvvtxcopy(Cpu &c, uint32_t budget);  // DrawVerticesUP: vertex gather loop 0x2871ec
extern const uint32_t g_consts_range[1][3], g_combkey_range[2][3], g_xpose_range[1][3];
extern const uint32_t g_pscomb_ranges[4][3], g_idxcopy_range[1][3], g_vtxcopy_range[1][3];
// setvs.cpp: routines of the SetVertexShader tree on their own (batch 3)
uint32_t native_mvcblock(Cpu &c, uint32_t budget);  // constants header + block 0x288040
uint32_t native_mvupload(Cpu &c, uint32_t budget);  // program upload 0x287e00
uint32_t native_mvview(Cpu &c, uint32_t budget);    // viewport / transform words 0x2843a0
uint32_t native_mvsettex(Cpu &c, uint32_t budget);  // SetTexture 0x286690
uint32_t native_mvsetpal(Cpu &c, uint32_t budget);  // SetPalette 0x286840
uint32_t native_mvfog(Cpu &c, uint32_t budget);     // constants + fog state 0x28be20 (fog off)
uint32_t native_mvdirty(Cpu &c, uint32_t budget);   // dirty-state dispatcher 0x28cce0, to its first other update
extern const uint32_t g_cblock_ranges[3][3], g_upload_ranges[3][3], g_view_ranges[2][3];
extern const uint32_t g_settex_range[1][3], g_setpal_range[1][3], g_dirty_ranges[5][3];
// setvs.cpp
uint32_t native_mvsetvs(Cpu &c, uint32_t budget);  // SetVertexShader 0x288130 + call tree
extern const uint32_t g_setvs_ranges[9][3];        // that call tree: {lo, hi, FNV-1a}
// diagnostics: early stops by guest address; timebase ticks [0] native total, [1] setup, [2] body, [3] viewport,
// [4] guest instructions, [5..9] callees inclusive (287620, 287e00, 287810, 2843a0, 288040)
extern uint32_t g_setvs_stop_ip[8], g_setvs_stop_n[8], g_setvs_stops, g_setvs_calls, g_setvs_low;
extern uint64_t g_setvs_tb[10];
void setvs_report(void (*log)(const char *line), uint32_t tb_per_ms);  // the SETVS lines (TitleProfile::report)
}  // namespace mvc2
}  // namespace titles
}  // namespace x86
