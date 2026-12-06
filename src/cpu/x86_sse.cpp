// MMX and SSE1 (Pentium III): MMX integer ops on the x87 register file, the SSE1 integer additions to MMX, and
// SSE single-precision floating point with MXCSR (rounding, flush-to-zero, masked flags). Exact through SoftFloat,
// except RCPPS/RSQRTPS (hardware approximations; marked in cpu.approx_xmm and compared with a tolerance).
#include "cpu/x86_exec.h"

#include <math.h>

extern "C" {
#include "platform.h"
#include "internals.h"
#include "softfloat.h"
}

namespace x86 {
namespace detail {
namespace {

constexpr uint32_t MX_IE = 1, MX_DE = 2, MX_ZE = 4, MX_OE = 8, MX_UE = 0x10, MX_PE = 0x20, MX_FTZ = 0x8000;
constexpr uint32_t QNAN_INDEF = 0xFFC00000u;
const uint8_t k_rm[4] = {softfloat_round_near_even, softfloat_round_min, softfloat_round_max, softfloat_round_minMag};

inline bool s_nan(uint32_t v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu); }
inline bool s_snan(uint32_t v) { return s_nan(v) && !(v & 0x400000u); }
inline bool s_denorm(uint32_t v) { return (v & 0x7F800000u) == 0 && (v & 0x7FFFFFu); }
inline bool s_zero(uint32_t v) { return (v & 0x7FFFFFFFu) == 0; }
inline uint32_t s_quiet(uint32_t v) { return v | 0x400000u; }
inline float32_t F(uint32_t v) { float32_t f; f.v = v; return f; }

// lane-wise helpers on 64-bit MMX values
template <unsigned BITS, class Fn> uint64_t lanes(uint64_t a, uint64_t b, Fn fn)
{
    uint64_t r = 0;
    const uint64_t m = BITS == 64 ? ~0ull : (1ull << BITS) - 1;
    for (unsigned i = 0; i < 64; i += BITS) r |= ((uint64_t)fn((a >> i) & m, (b >> i) & m) & m) << i;
    return r;
}
inline int64_t sx(uint64_t v, unsigned bits) { return (int64_t)(v << (64 - bits)) >> (64 - bits); }
inline uint64_t sat_s(int64_t v, unsigned bits)
{
    int64_t hi = (1ll << (bits - 1)) - 1, lo = -(1ll << (bits - 1));
    return (uint64_t)(v > hi ? hi : v < lo ? lo : v);
}
inline uint64_t sat_u(int64_t v, unsigned bits)
{
    int64_t hi = (1ll << bits) - 1;
    return (uint64_t)(v > hi ? hi : v < 0 ? 0 : v);
}

struct Simd {
    Exec &e;
    Cpu &c;
    const Insn &in;
    uint32_t mx_exc = 0;

    explicit Simd(Exec &ex) : e(ex), c(ex.c), in(ex.in) {}

    // ---- MMX register file (aliases x87 physical registers)
    void mmx_enter() { c.fpu.top = 0; c.fpu.empty = 0; }
    uint64_t mm(unsigned i) const { return c.fpu.st[i].sig; }
    void set_mm(unsigned i, uint64_t v) { c.fpu.st[i].sig = v; c.fpu.st[i].se = 0xFFFF; }
    uint64_t rd64(uint32_t a) { uint64_t lo = e.rd(a, 4); return lo | (uint64_t)e.rd(a + 4, 4) << 32; }
    void wr64(uint32_t a, uint64_t v) { e.wr(a, 4, (uint32_t)v); e.wr(a + 4, 4, (uint32_t)(v >> 32)); }
    uint64_t mm_src() { return in.mod == 3 ? mm(in.rm) : rd64(e.ea()); }

    // ---- XMM
    struct V { uint32_t l[4]; };
    V xmm(unsigned i) const { V v; memcpy(v.l, c.xmm[i], 16); return v; }
    void set_xmm(unsigned i, const V &v) { memcpy(c.xmm[i], v.l, 16); }
    bool rd128(uint32_t a, V &v, bool aligned)
    {
        if (aligned && (a & 15)) { e.fault(Fault::GP); return false; }
        for (int i = 0; i < 4; i++) v.l[i] = e.rd(a + 4 * i, 4);
        return !e.faulted();
    }
    bool wr128(uint32_t a, const V &v, bool aligned)
    {
        if (aligned && (a & 15)) { e.fault(Fault::GP); return false; }
        for (int i = 0; i < 4; i++) e.wr(a + 4 * i, 4, v.l[i]);
        return !e.faulted();
    }
    bool xmm_src(V &v, bool aligned = true)
    {
        if (in.mod == 3) { v = xmm(in.rm); return true; }
        return rd128(e.ea(), v, aligned);
    }
    bool ss_src(uint32_t &v)  // scalar: xmm low lane or m32
    {
        if (in.mod == 3) { v = c.xmm[in.rm][0]; return true; }
        v = e.rd(e.ea(), 4);
        return !e.faulted();
    }

    // ---- SSE float arithmetic (single precision)
    void sf_begin()
    {
        softfloat_roundingMode = k_rm[(c.mxcsr >> 13) & 3];
        softfloat_exceptionFlags = 0;
    }
    uint32_t sf_flags()
    {
        uint8_t fl = softfloat_exceptionFlags;
        return (fl & softfloat_flag_invalid ? MX_IE : 0) | (fl & softfloat_flag_infinite ? MX_ZE : 0) |
               (fl & softfloat_flag_overflow ? MX_OE : 0) | (fl & softfloat_flag_underflow ? MX_UE : 0) |
               (fl & softfloat_flag_inexact ? MX_PE : 0);
    }
    // flush-to-zero of tiny results (masked underflow)
    uint32_t ftz(uint32_t r, uint32_t &fl)
    {
        if ((c.mxcsr & MX_FTZ) && s_denorm(r)) { fl |= MX_UE | MX_PE; return r & 0x80000000u; }
        return r;
    }
    // op: 0 add 1 mul 4 sub 6 div (a = destination, b = source), 8 sqrt(b)
    uint32_t arith(unsigned op, uint32_t a, uint32_t b)
    {
        if (op == 8) {
            if (s_nan(b)) { if (s_snan(b)) mx_exc |= MX_IE; return s_quiet(b); }
            if (s_denorm(b) && !(b >> 31)) mx_exc |= MX_DE;
            sf_begin();
            uint32_t r = f32_sqrt(F(b)).v, fl = sf_flags();
            mx_exc |= fl;
            return r;
        }
        if (s_nan(a) || s_nan(b)) {  // SSE rule: first NaN operand wins
            if (s_snan(a) || s_snan(b)) mx_exc |= MX_IE;
            return s_quiet(s_nan(a) ? a : b);
        }
        bool zdiv = op == 6 && s_zero(b);
        if ((s_denorm(a) || s_denorm(b)) && !zdiv) mx_exc |= MX_DE;
        sf_begin();
        uint32_t r;
        switch (op) {
        case 0: r = f32_add(F(a), F(b)).v; break;
        case 1: r = f32_mul(F(a), F(b)).v; break;
        case 4: r = f32_sub(F(a), F(b)).v; break;
        default: r = f32_div(F(a), F(b)).v; break;
        }
        uint32_t fl = sf_flags();
        r = ftz(r, fl);
        mx_exc |= fl;
        return r;
    }
    uint32_t minmax(bool is_max, uint32_t a, uint32_t b)
    {
        if (s_nan(a) || s_nan(b)) { mx_exc |= MX_IE; return b; }  // any NaN: the source operand
        if (s_denorm(a) || s_denorm(b)) mx_exc |= MX_DE;
        softfloat_exceptionFlags = 0;
        bool take_a = is_max ? f32_lt(F(b), F(a)) : f32_lt(F(a), F(b));
        return take_a ? a : b;
    }
    uint32_t cmp(unsigned pred, uint32_t a, uint32_t b)
    {
        pred &= 7;
        bool signaling = pred == 1 || pred == 2 || pred == 5 || pred == 6;
        bool un = s_nan(a) || s_nan(b);
        if (un) {
            if (s_snan(a) || s_snan(b) || signaling) mx_exc |= MX_IE;
        } else if (s_denorm(a) || s_denorm(b)) {
            mx_exc |= MX_DE;
        }
        softfloat_exceptionFlags = 0;
        bool eq = !un && f32_eq(F(a), F(b)), lt = !un && f32_lt(F(a), F(b)), le = eq || lt;
        bool r;
        switch (pred) {
        case 0: r = eq; break;
        case 1: r = lt; break;
        case 2: r = le; break;
        case 3: r = un; break;
        case 4: r = !eq; break;
        case 5: r = !lt; break;
        case 6: r = !le; break;
        default: r = !un; break;
        }
        return r ? 0xFFFFFFFFu : 0;
    }
    uint32_t to_i32(uint32_t a, bool trunc)
    {
        softfloat_exceptionFlags = 0;
        int32_t v = f32_to_i32(F(a), trunc ? (uint8_t)softfloat_round_minMag : k_rm[(c.mxcsr >> 13) & 3], true);
        uint32_t fl = sf_flags();
        if (fl & MX_IE) { mx_exc |= MX_IE; return 0x80000000u; }
        mx_exc |= fl;
        return (uint32_t)v;
    }
    uint32_t from_i32(uint32_t v)
    {
        sf_begin();
        uint32_t r = i32_to_f32((int32_t)v).v;
        mx_exc |= sf_flags();
        return r;
    }
    uint32_t approx(bool rsqrt, uint32_t a, unsigned reg, unsigned lane)
    {
        uint32_t sign = a & 0x80000000u;
        if (s_nan(a)) return s_quiet(a);
        if (s_zero(a) || s_denorm(a)) return sign | 0x7F800000u;  // denormals count as zero
        if ((a & 0x7FFFFFFFu) == 0x7F800000u) return rsqrt && sign ? QNAN_INDEF : sign;
        if (rsqrt && sign) return QNAN_INDEF;
        float x;
        memcpy(&x, &a, 4);
        float r = rsqrt ? (float)(1.0 / sqrt((double)x)) : (float)(1.0 / (double)x);
        uint32_t rv;
        memcpy(&rv, &r, 4);
        if (s_denorm(rv)) return rv & 0x80000000u;  // no denormal results
        c.approx_xmm |= 1u << (reg * 4 + lane);
        return rv;
    }

    void run();
    void run_mmx(unsigned o);
};

void Simd::run_mmx(unsigned o)
{
    mmx_enter();
    const unsigned d = in.reg;
    switch (o) {
    case 0x6E: { uint32_t v = in.mod == 3 ? c.r[in.rm] : e.rd(e.ea(), 4); if (!e.faulted()) set_mm(d, v); return; }
    case 0x7E: if (in.mod == 3) c.r[in.rm] = (uint32_t)mm(d); else e.wr(e.ea(), 4, (uint32_t)mm(d)); return;
    case 0x6F: { uint64_t v = mm_src(); if (!e.faulted()) set_mm(d, v); return; }
    case 0x7F: case 0xE7:
        if (in.mod == 3) { if (o == 0xE7) { e.fault(Fault::UD); return; } set_mm(in.rm, mm(d)); }
        else wr64(e.ea(), mm(d));
        return;
    case 0x71: case 0x72: case 0x73: {  // shift by immediate (register operand only)
        if (in.mod != 3) { e.fault(Fault::UD); return; }
        unsigned bits = o == 0x71 ? 16 : o == 0x72 ? 32 : 64, cnt = in.imm & 0xFF;
        uint64_t v = mm(in.rm), r;
        switch (in.reg) {
        case 2:
            r = bits == 16 ? lanes<16>(v, 0, [&](uint64_t x, uint64_t) { return cnt > 15 ? 0 : x >> cnt; })
              : bits == 32 ? lanes<32>(v, 0, [&](uint64_t x, uint64_t) { return cnt > 31 ? 0 : x >> cnt; })
                           : (cnt > 63 ? 0 : v >> cnt);
            break;
        case 4:
            if (bits == 64) { e.fault(Fault::UD); return; }
            r = bits == 16 ? lanes<16>(v, 0, [&](uint64_t x, uint64_t) { return (uint64_t)(sx(x, 16) >> (cnt > 15 ? 15 : cnt)); })
                           : lanes<32>(v, 0, [&](uint64_t x, uint64_t) { return (uint64_t)(sx(x, 32) >> (cnt > 31 ? 31 : cnt)); });
            break;
        case 6:
            r = bits == 16 ? lanes<16>(v, 0, [&](uint64_t x, uint64_t) { return cnt > 15 ? 0 : x << cnt; })
              : bits == 32 ? lanes<32>(v, 0, [&](uint64_t x, uint64_t) { return cnt > 31 ? 0 : x << cnt; })
                           : (cnt > 63 ? 0 : v << cnt);
            break;
        default: e.fault(Fault::UD); return;
        }
        set_mm(in.rm, r);
        return;
    }
    case 0x77: c.fpu.empty = 0xFF; return;  // emms (handled before mmx_enter would matter: tags empty)
    case 0x70: {  // pshufw
        uint64_t s = mm_src();
        if (e.faulted()) return;
        uint64_t r = 0;
        for (int i = 0; i < 4; i++) r |= ((s >> (16 * ((in.imm >> (2 * i)) & 3))) & 0xFFFF) << (16 * i);
        set_mm(d, r);
        return;
    }
    case 0xC4: {  // pinsrw mm, r32/m16, imm
        uint32_t v = in.mod == 3 ? c.r[in.rm] : e.rd(e.ea(), 2);
        if (e.faulted()) return;
        unsigned sh = 16 * (in.imm & 3);
        set_mm(d, (mm(d) & ~(0xFFFFull << sh)) | ((uint64_t)(v & 0xFFFF) << sh));
        return;
    }
    case 0xC5:  // pextrw r32, mm, imm
        if (in.mod != 3) { e.fault(Fault::UD); return; }
        c.r[d] = (uint32_t)(mm(in.rm) >> (16 * (in.imm & 3))) & 0xFFFF;
        return;
    case 0xD7: {  // pmovmskb r32, mm
        if (in.mod != 3) { e.fault(Fault::UD); return; }
        uint64_t v = mm(in.rm);
        uint32_t m = 0;
        for (int i = 0; i < 8; i++) m |= (uint32_t)((v >> (8 * i + 7)) & 1) << i;
        c.r[d] = m;
        return;
    }
    case 0xF7: {  // maskmovq mm1, mm2: bytes of mm1 selected by mm2's sign bits to DS:EDI
        if (in.mod != 3) { e.fault(Fault::UD); return; }
        uint64_t v = mm(d), m = mm(in.rm);
        uint32_t base = c.segbase[in.seg != SEG_NONE ? in.seg : DS] + (in.adsize == 2 ? c.r[EDI] & 0xFFFF : c.r[EDI]);
        for (int i = 0; i < 8; i++)
            if ((m >> (8 * i + 7)) & 1) e.wr(base + i, 1, (uint32_t)(v >> (8 * i)) & 0xFF);
        return;
    }
    }

    // two-operand mm, mm/m64 ops
    uint64_t a = mm(d), b = mm_src();
    if (e.faulted()) return;
    uint64_t r;
    auto shcnt = [&](unsigned bits, bool arith, bool left) {
        uint64_t cnt = b;
        if (bits == 64) return left ? (cnt > 63 ? 0 : a << cnt) : (cnt > 63 ? 0 : a >> cnt);
        if (bits == 16)
            return lanes<16>(a, 0, [&](uint64_t x, uint64_t) {
                if (arith) return (uint64_t)(sx(x, 16) >> (cnt > 15 ? 15 : cnt));
                return cnt > 15 ? 0 : left ? x << cnt : x >> cnt;
            });
        return lanes<32>(a, 0, [&](uint64_t x, uint64_t) {
            if (arith) return (uint64_t)(sx(x, 32) >> (cnt > 31 ? 31 : cnt));
            return cnt > 31 ? 0 : left ? x << cnt : x >> cnt;
        });
    };
    switch (o) {
    case 0x60: case 0x61: case 0x62: case 0x68: case 0x69: case 0x6A: {  // punpck l/h bw wd dq
        unsigned bits = 8u << ((o & 3) == 0 ? 0 : (o & 3) == 1 ? 1 : 2);
        bool high = o >= 0x68;
        unsigned n = 32 / bits;
        r = 0;
        for (unsigned i = 0; i < n; i++) {
            unsigned src = (high ? n + i : i) * bits;
            const uint64_t m = bits == 32 ? 0xFFFFFFFFull : (1ull << bits) - 1;
            r |= ((a >> src) & m) << (2 * i * bits);
            r |= ((b >> src) & m) << ((2 * i + 1) * bits);
        }
        break;
    }
    case 0x63: case 0x6B: {  // packsswb / packssdw
        unsigned bits = o == 0x63 ? 16 : 32, half = bits / 2, n = 64 / bits;
        r = 0;
        for (unsigned i = 0; i < n; i++) {
            r |= sat_s(sx(a >> (i * bits), bits), half) << (i * half) & (((1ull << half) - 1) << (i * half));
            r |= sat_s(sx(b >> (i * bits), bits), half) << ((i + n) * half) & (((1ull << half) - 1) << ((i + n) * half));
        }
        break;
    }
    case 0x67: {  // packuswb
        r = 0;
        for (unsigned i = 0; i < 4; i++) {
            r |= sat_u(sx(a >> (16 * i), 16), 8) << (8 * i);
            r |= sat_u(sx(b >> (16 * i), 16), 8) << (8 * (i + 4));
        }
        break;
    }
    case 0x64: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return sx(x, 8) > sx(y, 8) ? ~0ull : 0; }); break;
    case 0x65: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sx(x, 16) > sx(y, 16) ? ~0ull : 0; }); break;
    case 0x66: r = lanes<32>(a, b, [](uint64_t x, uint64_t y) { return sx(x, 32) > sx(y, 32) ? ~0ull : 0; }); break;
    case 0x74: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return x == y ? ~0ull : 0; }); break;
    case 0x75: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return x == y ? ~0ull : 0; }); break;
    case 0x76: r = lanes<32>(a, b, [](uint64_t x, uint64_t y) { return x == y ? ~0ull : 0; }); break;
    case 0xD1: r = shcnt(16, false, false); break;
    case 0xD2: r = shcnt(32, false, false); break;
    case 0xD3: r = shcnt(64, false, false); break;
    case 0xE1: r = shcnt(16, true, false); break;
    case 0xE2: r = shcnt(32, true, false); break;
    case 0xF1: r = shcnt(16, false, true); break;
    case 0xF2: r = shcnt(32, false, true); break;
    case 0xF3: r = shcnt(64, false, true); break;
    case 0xD5: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return (uint64_t)(sx(x, 16) * sx(y, 16)); }); break;
    case 0xE5: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return (uint64_t)((sx(x, 16) * sx(y, 16)) >> 16); }); break;
    case 0xE4: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return (x * y) >> 16; }); break;
    case 0xF5: {  // pmaddwd
        r = 0;
        for (unsigned i = 0; i < 2; i++) {
            int64_t s = sx(a >> (32 * i), 16) * sx(b >> (32 * i), 16) + sx(a >> (32 * i + 16), 16) * sx(b >> (32 * i + 16), 16);
            r |= ((uint64_t)s & 0xFFFFFFFFull) << (32 * i);
        }
        break;
    }
    case 0xD8: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return sat_u((int64_t)x - (int64_t)y, 8); }); break;
    case 0xD9: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sat_u((int64_t)x - (int64_t)y, 16); }); break;
    case 0xDC: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return sat_u((int64_t)(x + y), 8); }); break;
    case 0xDD: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sat_u((int64_t)(x + y), 16); }); break;
    case 0xE8: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return sat_s(sx(x, 8) - sx(y, 8), 8); }); break;
    case 0xE9: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sat_s(sx(x, 16) - sx(y, 16), 16); }); break;
    case 0xEC: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return sat_s(sx(x, 8) + sx(y, 8), 8); }); break;
    case 0xED: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sat_s(sx(x, 16) + sx(y, 16), 16); }); break;
    case 0xF8: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return x - y; }); break;
    case 0xF9: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return x - y; }); break;
    case 0xFA: r = lanes<32>(a, b, [](uint64_t x, uint64_t y) { return x - y; }); break;
    case 0xFC: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return x + y; }); break;
    case 0xFD: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return x + y; }); break;
    case 0xFE: r = lanes<32>(a, b, [](uint64_t x, uint64_t y) { return x + y; }); break;
    case 0xDB: r = a & b; break;
    case 0xDF: r = ~a & b; break;
    case 0xEB: r = a | b; break;
    case 0xEF: r = a ^ b; break;
    case 0xDA: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return x < y ? x : y; }); break;
    case 0xDE: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return x > y ? x : y; }); break;
    case 0xEA: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sx(x, 16) < sx(y, 16) ? x : y; }); break;
    case 0xEE: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return sx(x, 16) > sx(y, 16) ? x : y; }); break;
    case 0xE0: r = lanes<8>(a, b, [](uint64_t x, uint64_t y) { return (x + y + 1) >> 1; }); break;
    case 0xE3: r = lanes<16>(a, b, [](uint64_t x, uint64_t y) { return (x + y + 1) >> 1; }); break;
    case 0xF6: {  // psadbw
        uint64_t s = 0;
        for (int i = 0; i < 8; i++) {
            int64_t x = (int64_t)((a >> (8 * i)) & 0xFF), y = (int64_t)((b >> (8 * i)) & 0xFF);
            s += (uint64_t)(x > y ? x - y : y - x);
        }
        r = s;
        break;
    }
    default: e.fault(Fault::UD); return;
    }
    set_mm(d, r);
}

void Simd::run()
{
    const unsigned o = in.op & 0xFF;
    // Pentium III: 66 and F2 forms are SSE2 (undefined here); F3 selects the scalar forms
    if (in.opsize_prefix || in.rep == 0xF2) { e.fault(Fault::UD); return; }
    const bool ss = in.rep == 0xF3;
    bool has_ss = o == 0x10 || o == 0x11 || o == 0x2A || o == 0x2C || o == 0x2D || (o >= 0x51 && o <= 0x53) ||
                  o == 0x58 || o == 0x59 || (o >= 0x5C && o <= 0x5F) || o == 0xC2;
    if (ss && !has_ss) { e.fault(Fault::UD); return; }
    const bool is_float = (o >= 0x10 && o <= 0x17) || (o >= 0x28 && o <= 0x2F) || (o >= 0x50 && o <= 0x5F) ||
                          o == 0xC2 || o == 0xC6;
    if (!is_float) { run_mmx(o); return; }

    const unsigned d = in.reg;
    V a = xmm(d), b;
    switch (o) {
    case 0x10: case 0x11: {  // movups / movss
        if (o == 0x10) {
            if (ss) {
                if (in.mod == 3) { a.l[0] = c.xmm[in.rm][0]; set_xmm(d, a); }
                else { uint32_t v = e.rd(e.ea(), 4); if (!e.faulted()) set_xmm(d, V{{v, 0, 0, 0}}); }
            } else if (xmm_src(b, false)) {
                set_xmm(d, b);
            }
        } else {
            if (in.mod == 3) {
                V t = xmm(in.rm);
                if (ss) t.l[0] = a.l[0]; else t = a;
                set_xmm(in.rm, t);
            } else if (ss) {
                e.wr(e.ea(), 4, a.l[0]);
            } else {
                wr128(e.ea(), a, false);
            }
        }
        return;
    }
    case 0x12: case 0x16: {  // movlps/movhlps, movhps/movlhps
        unsigned lo = o == 0x12 ? 0 : 2;
        if (in.mod == 3) {
            V s = xmm(in.rm);
            if (o == 0x12) { a.l[0] = s.l[2]; a.l[1] = s.l[3]; }
            else { a.l[2] = s.l[0]; a.l[3] = s.l[1]; }
        } else {
            uint32_t m = e.ea();
            a.l[lo] = e.rd(m, 4);
            a.l[lo + 1] = e.rd(m + 4, 4);
            if (e.faulted()) return;
        }
        set_xmm(d, a);
        return;
    }
    case 0x13: case 0x17: {
        if (in.mod == 3) { e.fault(Fault::UD); return; }
        unsigned lo = o == 0x13 ? 0 : 2;
        uint32_t m = e.ea();
        e.wr(m, 4, a.l[lo]);
        e.wr(m + 4, 4, a.l[lo + 1]);
        return;
    }
    case 0x14: case 0x15: {
        if (!xmm_src(b)) return;
        V r = o == 0x14 ? V{{a.l[0], b.l[0], a.l[1], b.l[1]}} : V{{a.l[2], b.l[2], a.l[3], b.l[3]}};
        set_xmm(d, r);
        return;
    }
    case 0x28: if (xmm_src(b)) set_xmm(d, b); return;
    case 0x29: case 0x2B:
        if (in.mod == 3) { if (o == 0x2B) { e.fault(Fault::UD); return; } set_xmm(in.rm, a); }
        else wr128(e.ea(), a, true);
        return;
    case 0x2A: {
        if (ss) {  // cvtsi2ss xmm, r/m32
            uint32_t v = in.mod == 3 ? c.r[in.rm] : e.rd(e.ea(), 4);
            if (e.faulted()) return;
            a.l[0] = from_i32(v);
        } else {  // cvtpi2ps xmm, mm/m64
            uint64_t v = in.mod == 3 ? mm(in.rm) : rd64(e.ea());
            if (e.faulted()) return;
            if (in.mod == 3) mmx_enter();
            a.l[0] = from_i32((uint32_t)v);
            a.l[1] = from_i32((uint32_t)(v >> 32));
        }
        set_xmm(d, a);
        return;
    }
    case 0x2C: case 0x2D: {
        bool trunc = o == 0x2C;
        if (ss) {  // cvt(t)ss2si r32, xmm/m32
            uint32_t v;
            if (!ss_src(v)) return;
            c.r[d] = to_i32(v, trunc);
        } else {  // cvt(t)ps2pi mm, xmm/m64
            uint32_t v0, v1;
            if (in.mod == 3) { v0 = c.xmm[in.rm][0]; v1 = c.xmm[in.rm][1]; }
            else { uint32_t m = e.ea(); v0 = e.rd(m, 4); v1 = e.rd(m + 4, 4); if (e.faulted()) return; }
            mmx_enter();
            uint64_t r0 = to_i32(v0, trunc), r1 = to_i32(v1, trunc);
            set_mm(d, r0 | r1 << 32);
        }
        return;
    }
    case 0x2E: case 0x2F: {  // ucomiss / comiss
        uint32_t s;
        if (!ss_src(s)) return;
        uint32_t x = a.l[0];
        bool un = s_nan(x) || s_nan(s);
        uint32_t fl;
        if (un) {
            if (o == 0x2F || s_snan(x) || s_snan(s)) mx_exc |= MX_IE;
            fl = F_ZF | F_PF | F_CF;
        } else {
            if (s_denorm(x) || s_denorm(s)) mx_exc |= MX_DE;
            softfloat_exceptionFlags = 0;
            fl = f32_eq(F(x), F(s)) ? F_ZF : f32_lt(F(x), F(s)) ? F_CF : 0;
        }
        c.eflags = (c.eflags & ~(F_ZF | F_PF | F_CF | F_OF | F_SF | F_AF)) | fl;
        return;
    }
    case 0x50: {  // movmskps
        if (in.mod != 3) { e.fault(Fault::UD); return; }
        V s = xmm(in.rm);
        c.r[d] = (s.l[0] >> 31) | ((s.l[1] >> 31) << 1) | ((s.l[2] >> 31) << 2) | ((s.l[3] >> 31) << 3);
        return;
    }
    case 0x54: case 0x55: case 0x56: case 0x57: {
        if (!xmm_src(b)) return;
        for (int i = 0; i < 4; i++)
            a.l[i] = o == 0x54 ? a.l[i] & b.l[i] : o == 0x55 ? ~a.l[i] & b.l[i] : o == 0x56 ? a.l[i] | b.l[i] : a.l[i] ^ b.l[i];
        set_xmm(d, a);
        return;
    }
    case 0xC6: {  // shufps
        if (!xmm_src(b)) return;
        unsigned im = in.imm;
        V r{{a.l[im & 3], a.l[(im >> 2) & 3], b.l[(im >> 4) & 3], b.l[(im >> 6) & 3]}};
        set_xmm(d, r);
        return;
    }
    }

    // arithmetic, compares, sqrt/rcp/rsqrt: packed or scalar
    if (ss) {
        uint32_t s;
        if (!ss_src(s)) return;
        b = a;
        b.l[0] = s;
    } else if (!xmm_src(b)) {
        return;
    }
    const unsigned n = ss ? 1 : 4;
    V r = a;
    for (unsigned i = 0; i < n; i++) {
        uint32_t x = a.l[i], y = b.l[i];
        switch (o) {
        case 0x51: r.l[i] = arith(8, x, y); break;
        case 0x52: r.l[i] = approx(true, y, d, i); break;
        case 0x53: r.l[i] = approx(false, y, d, i); break;
        case 0x58: r.l[i] = arith(0, x, y); break;
        case 0x59: r.l[i] = arith(1, x, y); break;
        case 0x5C: r.l[i] = arith(4, x, y); break;
        case 0x5E: r.l[i] = arith(6, x, y); break;
        case 0x5D: r.l[i] = minmax(false, x, y); break;
        case 0x5F: r.l[i] = minmax(true, x, y); break;
        case 0xC2: r.l[i] = cmp(in.imm, x, y); break;
        default: e.fault(Fault::UD); return;
        }
    }
    set_xmm(d, r);
}

}  // namespace

void Exec::simd()
{
    uint8_t save_fpu[sizeof(Fpu)];
    memcpy(save_fpu, &c.fpu, sizeof(Fpu));
    uint32_t save_xmm[8][4], save_mxcsr = c.mxcsr;
    memcpy(save_xmm, c.xmm, sizeof save_xmm);
    Simd s(*this);
    if ((in.op & 0xFF) == 0x77) { c.fpu.top = 0; c.fpu.empty = 0xFF; return; }  // emms: TOP = 0, all tags empty
    s.run();
    if (faulted()) {
        memcpy(&c.fpu, save_fpu, sizeof(Fpu));
        memcpy(c.xmm, save_xmm, sizeof save_xmm);
        c.mxcsr = save_mxcsr;
        return;
    }
    c.mxcsr |= s.mx_exc;  // masked exceptions only: Xbox code runs with the MXCSR masks set (#XM not modelled)
}

}  // namespace detail
}  // namespace x86
