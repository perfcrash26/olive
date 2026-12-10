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
