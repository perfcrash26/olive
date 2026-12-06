// Helpers shared by the native routines (src/hle): float bit views, 64-bit MMX lanes, store checks against JIT code
// and write watches, loop byte checks, F80 <-> double for exact x87 results
#pragma once
#include "jit/native_api.h"
#include "common/fastcopy.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"

#include <string.h>

namespace x86 {
namespace hle {
using namespace x86::jit;

inline bool f32_plain(uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return (e != 0 && e != 0xFF) || !(b & 0x7FFFFFFF); }
inline float f32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
inline uint32_t f32b(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
// the bytes at p hold JIT code or a watch: the compiled path handles stores there
inline bool watched(const Memory &m, const uint8_t *p, uint32_t len)
{
    if (!m.code_pages) return false;
    const uint32_t off = (uint32_t)(p - m.code_base);
    return off < m.code_size && (m.code_pages[off >> 12] || m.code_pages[(off + len - 1) >> 12]);
}
inline uint64_t ld64(const uint8_t *p) { return ld32(p) | (uint64_t)ld32(p + 4) << 32; }
inline void st64(uint8_t *p, uint64_t v) { st32(p, (uint32_t)v), st32(p + 4, (uint32_t)(v >> 32)); }
inline uint64_t pshufw_d8(uint64_t q)  // words 0, 2, 1, 3
{
    return (q & 0xFFFF00000000FFFFull) | ((q >> 16) & 0xFFFF) << 32 | ((q >> 32) & 0xFFFF) << 16;
}
inline uint64_t punpckldq(uint64_t a, uint64_t b) { return (a & 0xFFFFFFFFull) | b << 32; }
inline uint64_t punpckhdq(uint64_t a, uint64_t b) { return (a >> 32) | (b & 0xFFFFFFFF00000000ull); }
inline uint64_t punpcklwd(uint64_t a, uint64_t b)
{
    return (a & 0xFFFF) | (b & 0xFFFF) << 16 | ((a >> 16) & 0xFFFF) << 32 | ((b >> 16) & 0xFFFF) << 48;
}
inline uint64_t punpckhwd(uint64_t a, uint64_t b)
{
    return ((a >> 32) & 0xFFFF) | ((b >> 32) & 0xFFFF) << 16 | ((a >> 48) & 0xFFFF) << 32 | (b >> 48) << 48;
}
inline void mmx_state(Cpu &c, const uint64_t mm[8])
{
    for (int i = 0; i < 8; i++) c.fpu.st[i].sig = mm[i], c.fpu.st[i].se = 0xFFFF;
    c.fpu.top = 0, c.fpu.empty = 0;  // MMX: TOP = 0, every tag valid
}
inline bool overlaps(uint32_t a, uint32_t alen, uint32_t b, uint32_t blen) { return a < b + blen && b < a + alen; }
// 0: plain RAM, 1: JIT code on the page (refuse), 2: a write watch only (write, then report)
inline int store_kind(const Memory &m, const uint8_t *p, uint32_t len)
{
    if (!m.code_pages) return 0;
    const uint32_t off = (uint32_t)(p - m.code_base);
    if (off >= m.code_size) return 0;
    const int a = jit::native_page_kind(off), b = jit::native_page_kind(off + len - 1);
    return (a == 1 || b == 1) ? 1 : (a | b) ? 2 : 0;
}
// the whole loop's bytes on every call (the 16-byte signature covers only the head): FNV-1a of [head, exit)
inline bool loop_bytes_ok(const Memory &m, uint32_t head, uint32_t len, uint32_t fnv)
{
    const uint8_t *p = m.translate(head, len);
    if (!p) return false;
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < len; i++) h = (h ^ p[i]) * 16777619u;
    return h == fnv;
}
inline void stored(const Memory &m, const uint8_t *p, uint32_t len, int kind)
{
    if (kind == 2) jit::native_invalidate((uint32_t)(p - m.code_base), len);
}
inline bool f80_of(double d, F80 &x)  // normal or zero (x87_fast.cpp from_d)
{
    uint64_t b;
    memcpy(&b, &d, 8);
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
inline bool f80_d(const F80 &x, double &d)  // F80 -> double when exact and normal (or zero) (x87_fast.cpp to_d)
{
    const unsigned e = x.se & 0x7FFF;
    const uint64_t s = (uint64_t)(x.se >> 15) << 63;
    if (e == 0) {
        if (x.sig) return false;
        memcpy(&d, &s, 8);
        return true;
    }
    if (!(x.sig >> 63) || (x.sig & 0x7FF)) return false;
    const int de = (int)e - 16383 + 1023;
    if (de < 1 || de > 2046) return false;
    const uint64_t b = s | (uint64_t)de << 52 | ((x.sig >> 11) & 0xFFFFFFFFFFFFFull);
    memcpy(&d, &b, 8);
    return true;
}
}  // namespace hle
}  // namespace x86
