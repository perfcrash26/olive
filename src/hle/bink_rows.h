// Library natives, Bink 1: the two BINK32 row functions' loops as exact natives (group binkrow, off by default, marker
// binkrows; bink_rows.cpp). Each function converts a row pair (YUV 4:2:0 -> 32-bit B, G, R, 0) in two loops, one a row;
// a native sits at each loop's head (the jb target) and runs as many whole passes (4 pixels each) as the budget holds,
// so a slice still ends on the same guest instruction as without it. tests/ppc/binkrows_test.cpp.
#pragma once
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
// the loop-head natives of build b (function k, row r: out index 2k + r, only the functions with row_exact[k]): group
// "binkrow", off by default, exact; signature = the head's 16 bytes, call tree = the rest of the loop to its exit
constexpr size_t BINK_ROW_NATIVES = 4;
size_t bink_row_descs(const BinkBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[BINK_ROW_NATIVES]);
// function k, row r (the build comes from bink_build(): bink_natives.h)
uint32_t native_bink_row_10(Cpu &c, uint32_t budget);
uint32_t native_bink_row_11(Cpu &c, uint32_t budget);
uint32_t native_bink_row_20(Cpu &c, uint32_t budget);
uint32_t native_bink_row_21(Cpu &c, uint32_t budget);
}  // namespace hle
}  // namespace x86
