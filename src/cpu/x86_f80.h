// F80 (x87 extended precision) value classes: zero, denormal, unnormal (unsupported), infinity, NaN, signaling NaN,
// and the sign. Used by the interpreter's x87 model (x86_x87_model.h); internal linkage, as the model's own helpers
// (the JIT's fast path keeps its own rules in jit/x87/f80.h, with their emitted twins).
#pragma once
#include "cpu/x86_cpu.h"

namespace x86 {
namespace detail {
namespace {

inline unsigned fexp(F80 x) { return x.se & 0x7FFF; }
inline bool fsign(F80 x) { return x.se >> 15; }
inline bool f_zero(F80 x) { return fexp(x) == 0 && x.sig == 0; }
inline bool f_denorm(F80 x) { return fexp(x) == 0 && x.sig != 0; }
inline bool f_unsup(F80 x) { return fexp(x) != 0 && !(x.sig >> 63); }
inline bool f_inf(F80 x) { return fexp(x) == 0x7FFF && x.sig == 0x8000000000000000ull; }
inline bool f_nan(F80 x) { return fexp(x) == 0x7FFF && (x.sig >> 63) && (x.sig << 1) != 0; }
inline bool f_snan(F80 x) { return f_nan(x) && !((x.sig >> 62) & 1); }
inline F80 f_neg(F80 x) { x.se ^= 0x8000; return x; }

}  // namespace
}  // namespace detail
}  // namespace x86
