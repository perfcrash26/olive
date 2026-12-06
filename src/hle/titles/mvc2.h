// MvC2 internals shared by mvc2.cpp and mvc2_setvs.cpp, and the SetVertexShader routine's diagnostics (SETVS lines)
#pragma once
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t mv_viewport(Cpu &c, uint32_t budget, bool check_bytes);  // D3D viewport constants 0x283830 (mvc2.cpp)
uint32_t native_mvsetvs(Cpu &c, uint32_t budget);                 // SetVertexShader 0x288130 + call tree (mvc2_setvs.cpp)
extern const uint32_t g_setvs_ranges[9][3];                       // that call tree: {lo, hi, FNV-1a}
// diagnostics: early stops by guest address; timebase ticks [0] native total, [1] setup, [2] body, [3] viewport,
// [4] guest instructions, [5..9] callees inclusive (287620, 287e00, 287810, 2843a0, 288040)
extern uint32_t g_setvs_stop_ip[8], g_setvs_stop_n[8], g_setvs_stops, g_setvs_calls, g_setvs_low;
extern uint64_t g_setvs_tb[10];
}  // namespace hle
}  // namespace x86
