// Library natives, the MSVC C runtime (crt_msvc.cpp; the build src/titles/halo lists)
#pragma once
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_crt_floor(Cpu &c, uint32_t budget);  // floor(double) with its _controlfp / frndint helpers (0x19e7b)
extern const uint32_t g_crt_floor_tree[3][3];        // floor, _controlfp, the frndint wrapper: {lo, hi, FNV-1a}
}  // namespace hle
}  // namespace x86
