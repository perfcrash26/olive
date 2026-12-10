// The F80 <-> double rules of the x87 fast path (x87/fast.cpp: x87_fast and the C run enter / commit), and which
// m32 / m64 operands it takes. A value converts when it is exact and normal, or zero: no NaN, infinity, denormal,
// unnormal or more than 53 significant bits; anything else stays with the interpreter (cpu/x86_x87.cpp).
// The emitted twins follow the same rules and must stay in step: x87_run_enter_inline (F80 -> double) and
// x87_run_commit_inline (double -> F80) in x87/comp_run.cpp, the operand checks in x87/run_step.cpp (load_mem).
#pragma once

#include <stdint.h>
#include <string.h>

#include "cpu/x86_cpu.h"

namespace x86 {
namespace jit {
namespace {  // internal linkage, as the fast path's other helpers (the same inlining)

inline uint64_t dbits(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
inline double bitsd(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }

// F80 -> double when exact and normal (or zero)
inline bool to_d(const F80 &x, double &d)
{
    const unsigned e = x.se & 0x7FFF;
    const uint64_t s = (uint64_t)(x.se >> 15) << 63;
    if (e == 0) {
        if (x.sig) return false;
        d = bitsd(s);
        return true;
    }
    if (!(x.sig >> 63) || (x.sig & 0x7FF)) return false;
    const int de = (int)e - 16383 + 1023;
    if (de < 1 || de > 2046) return false;
    d = bitsd(s | (uint64_t)de << 52 | ((x.sig >> 11) & 0xFFFFFFFFFFFFFull));
    return true;
}
// double (normal or zero) -> F80
inline bool from_d(double d, F80 &x)
{
    const uint64_t b = dbits(d);
    const unsigned de = (unsigned)(b >> 52) & 0x7FF;
    const uint16_t s = (b >> 63) ? 0x8000 : 0;
    if (de == 0x7FF) return false;
    if (de == 0) {
        if (b & 0xFFFFFFFFFFFFFull) return false;
        x = F80{0, s};
        return true;
    }
    x = F80{(1ull << 63) | ((b & 0xFFFFFFFFFFFFFull) << 11), (uint16_t)(s | (de - 1023 + 16383))};
    return true;
}
inline bool m64_ok(uint64_t b)
{
    const unsigned de = (unsigned)(b >> 52) & 0x7FF;
    return de != 0x7FF && (de != 0 || !(b & 0xFFFFFFFFFFFFFull));
}
inline bool m32_ok(uint32_t b)
{
    const unsigned e = (b >> 23) & 0xFF;
    return e != 0xFF && (e != 0 || !(b & 0x7FFFFF));
}

}  // namespace
}  // namespace jit
}  // namespace x86
