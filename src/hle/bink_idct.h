// Library natives, Bink 1: the two IDCTs as exact natives at their entries (group binkidct, off by default, marker
// binkidct; bink_idct.cpp). One call: an 8x8 block's dequantised coefficients through the inverse DCT (columns, then
// rows), each result added to the prediction's byte (wrapping; idct) or stored (idct_put) to the destination;
// tests/ppc/binkidct_test.cpp.
#pragma once
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
// the natives of build b (those BinkBuild::idct / idct_put found): group "binkidct", off by default, exact; signature =
// the entry's 16 bytes, call tree = the rest of the function (idct: but the tables' address)
size_t bink_idct_descs(const BinkBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[2]);
uint32_t native_bink_idct(Cpu &c, uint32_t budget);
uint32_t native_bink_idct_put(Cpu &c, uint32_t budget);
// the guest instructions one call runs: base + per column (any of rows 1-7 nonzero: COL; the rest take a short path)
constexpr uint32_t BINK_IDCT_BASE = 886, BINK_IDCT_PUT_BASE = 737, BINK_IDCT_ZERO = 41, BINK_IDCT_COL = 127;
}  // namespace hle
}  // namespace x86
