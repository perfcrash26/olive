// x87 fast path for the JIT: the common instructions computed with the host's PowerPC double FPU, giving exactly
// the interpreter's results (cpu/x86_x87.cpp, SoftFloat extF80) under guards:
//  - control word: all exceptions masked; arithmetic also needs round to nearest and 53-bit precision (what
//    Windows / XDK code runs with); loads, exact stores, compares and moves work at any precision; stores to m32
//    need round to nearest; conversions to integer accept nearest or toward zero
//  - every operand is a normal number exactly representable as a double, or zero (no NaN, infinity, denormal,
//    unnormal; no value with more than 53 significant bits)
//  - every result is a normal double, or an exact zero (x - x, 0 * y, 0 / y)
//  - no stack overflow / underflow, guest memory is plain RAM without JIT code
// Under those guards an x87 operation rounded to 53 bits equals the IEEE double operation, C1 ("rounded up in
// magnitude") and PE come from the exact rounding error (see op2). Anything else returns 0 and the interpreter runs the instruction.
#include "jit/x87/fast.h"
#include "jit/x87/f80.h"

#include <math.h>
#include <string.h>

#include "cpu/x86_cpu.h"

extern "C" {
#include "platform.h"  // SOFTFLOAT_FAST_INT64: the extF80 value API (fsin / fcos below)
#include "softfloat.h"
}

namespace x86 {
namespace jit {

uint64_t g_x87_fld32_why[4];  // fld m32 left to the interpreter: exceptions unmasked, stack full, not RAM, special value

#if defined(__powerpc__) || defined(__PPC__)

namespace {

constexpr uint16_t SW_IE = 1, SW_PE = 0x20, SW_C0 = 0x100, SW_C1 = 0x200, SW_C2 = 0x400, SW_C3 = 0x4000;

struct Res {
    double v;
    bool inexact, up;
};
inline bool neg(double d) { uint64_t b; memcpy(&b, &d, 8); return b >> 63; }
// the JIT sets FPSCR to round to nearest (x87_fast_enter) before running guest code; reading FPSCR per operation
// (mffs) is slow, on hardware and even more in emulators
inline uint32_t fpscr_rn() { return 0; }
// One FPU operation and its exact rounding error (TwoSum for add/sub, a fused multiply-subtract for mul/div):
// inexact = error != 0, up = rounded away from zero. FPSCR.FR would say the same, but qemu and Cemu do not
// emulate it, so it is not used.
inline bool op2(unsigned k, double a, double b, Res &r)
{
    if (fpscr_rn()) return false;  // the host must round to nearest
    if (k == 5 || k == 7) { double t = a; a = b; b = t; k = k == 5 ? 4 : 6; }  // reversed forms
    double v, err;
    bool up;
    // the fused error terms of mul/div are exact only while they do not underflow: keep exponents well clear
    auto ex = [](double d) { uint64_t bb; memcpy(&bb, &d, 8); return (int)((bb >> 52) & 0x7FF) - 1023; };
    auto zero = [](double d) { uint64_t bb; memcpy(&bb, &d, 8); return (bb << 1) == 0; };
    if (k == 1 && !zero(a) && !zero(b) && ex(a) + ex(b) < -900) return false;
    if (k == 6 && !zero(a) && ex(a) < -900) return false;
    switch (k) {
    case 0: case 4: {
        double bb = k == 4 ? -b : b;
        __asm__ volatile("fadd %0,%1,%2" : "=f"(v) : "f"(a), "f"(bb));
        double t1, t2, t3, t4;  // TwoSum: err = (a + bb) - v exactly
        __asm__ volatile("fsub %0,%1,%2" : "=f"(t1) : "f"(v), "f"(a));     // t1 = v - a
        __asm__ volatile("fsub %0,%1,%2" : "=f"(t2) : "f"(v), "f"(t1));    // t2 = v - t1
        __asm__ volatile("fsub %0,%1,%2" : "=f"(t3) : "f"(a), "f"(t2));    // t3 = a - t2
        __asm__ volatile("fsub %0,%1,%2" : "=f"(t4) : "f"(bb), "f"(t1));   // t4 = bb - t1
        __asm__ volatile("fadd %0,%1,%2" : "=f"(err) : "f"(t3), "f"(t4));
        up = err != 0 && neg(err) != neg(v);
        break;
    }
    case 1:
        __asm__ volatile("fmul %0,%1,%2" : "=f"(v) : "f"(a), "f"(b));
        __asm__ volatile("fmsub %0,%1,%2,%3" : "=f"(err) : "f"(a), "f"(b), "f"(v));  // a*b - v
        up = err != 0 && neg(err) != neg(v);
        break;
    default:
        __asm__ volatile("fdiv %0,%1,%2" : "=f"(v) : "f"(a), "f"(b));
        __asm__ volatile("fnmsub %0,%1,%2,%3" : "=f"(err) : "f"(v), "f"(b), "f"(a));  // a - v*b
        up = err != 0 && neg(err) != neg(a);  // |v| > |a/b| exactly when a - v*b and a differ in sign
        break;
    }
    r.v = v;
    r.inexact = err != 0;
    r.up = up;
    return true;
}
inline bool to_single(double a, float &out, bool &inexact, bool &up)
{
    if (fpscr_rn()) return false;
    double r;
    __asm__ volatile("frsp %0,%1" : "=f"(r) : "f"(a));
    double err = a - r;  // exact (r is a rounding of a to fewer bits, both in range)
    inexact = err != 0;
    up = inexact && neg(err) != neg(r);
    out = (float)r;
    return true;
}

inline bool is_zero(double d) { return (dbits(d) & 0x7FFFFFFFFFFFFFFFull) == 0; }
inline bool normal(double d)
{
    const unsigned de = (unsigned)(dbits(d) >> 52) & 0x7FF;
    return de != 0 && de != 0x7FF;
}

struct Fast {
    Cpu &c;
    Fpu &f;
    explicit Fast(Cpu &cc) : c(cc), f(cc.fpu) {}
    unsigned phys(unsigned i) const { return (f.top + i) & 7; }
    bool full(unsigned i) const { return !((f.empty >> phys(i)) & 1); }
    bool push_ok() const { return (f.empty >> ((f.top - 1) & 7)) & 1; }
    bool arith_ok() const { return (f.cw & 0x0F3F) == 0x023F; }  // masks, nearest, 53-bit
    // loads, exact stores and compares do not round: any precision control
    bool masks_ok() const { return (f.cw & 0x3F) == 0x3F; }
    bool round_ok() const { return (f.cw & 0x0C3F) == 0x003F; }  // masks, round to nearest (stores to m32)

    // guest memory: plain RAM only (stores: no JIT code on the page)
    const uint8_t *rd(uint32_t a, unsigned n) { return c.mem->translate(a, n); }
    uint8_t *wr(uint32_t a, unsigned n)
    {
        uint8_t *h = c.mem->translate(a, n);
        if (!h) return nullptr;
        const Memory &m = *c.mem;
        if (m.code_pages) {
            uint32_t off = (uint32_t)(h - m.code_base);
            if (off < m.code_size && (m.code_pages[off >> 12] || m.code_pages[(off + n - 1) >> 12])) return nullptr;
        }
        return h;
    }

    // a = st(dst) op b, with the interpreter's flag rules; false if a guard fails (nothing changed)
    bool arith(unsigned k, double a, double b, F80 &out, uint16_t &sw)
    {
        if ((k == 6 && is_zero(b)) || (k == 7 && is_zero(a))) return false;  // zero divide
        Res r;
        if (!op2(k, a, b, r)) return false;
        if (!normal(r.v)) {
            // exact zeros only: cancellation (add/sub) or a zero operand (mul/div)
            if (!is_zero(r.v) || r.inexact) return false;
            if (k == 1 && !is_zero(a) && !is_zero(b)) return false;
            if ((k == 6 && !is_zero(a)) || (k == 7 && !is_zero(b))) return false;
        }
        if (!from_d(r.v, out)) return false;
        sw = (uint16_t)((f.sw & ~SW_C1) | (r.inexact ? SW_PE : 0) | (r.inexact && r.up ? SW_C1 : 0));
        return true;
    }
    static uint16_t cmp_cc(double a, double b) { return a == b ? SW_C3 : a < b ? SW_C0 : 0; }
    void set_cc(uint16_t &sw, uint16_t cc) { sw = (uint16_t)((sw & ~(SW_C0 | SW_C2 | SW_C3)) | cc); }
    void comi(uint16_t cc)
    {
        uint32_t fl = (cc & SW_C3 ? F_ZF : 0) | (cc & SW_C0 ? F_CF : 0);
        c.eflags = (c.eflags & ~(F_ZF | F_PF | F_CF | F_OF | F_SF | F_AF)) | fl;
    }
    void set(unsigned i, const F80 &v)
    {
        unsigned p = phys(i);
        f.st[p] = v;
        f.empty &= (uint8_t)~(1u << p);
    }
    void push(const F80 &v)
    {
        f.top = (uint8_t)((f.top - 1) & 7);
        f.st[f.top] = v;
        f.empty &= (uint8_t)~(1u << f.top);
    }
    void pop() { f.empty |= (uint8_t)(1u << f.top); f.top = (f.top + 1) & 7; }
};

}  // namespace

int g_x87_fast_sqrt_selftest = -1;
static void fast_sqrt_selftest()
{
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    bool ok = true;
    for (int i = 0; i < 4096 && ok; i++) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        uint64_t b = (seed & 0x000FFFFFFFFFFFFFull) | ((uint64_t)(1023 - 900 + (int)(seed >> 52) % 1800) << 52);
        if (i < 64) b = 0x3FF0000000000000ull + ((uint64_t)i << 52) / 2 * 2;  // a few exact powers / squares
        double a;
        memcpy(&a, &b, 8);
        double r;
        bool inx, up;
        if (!sqrt_exact(a, r, inx, up)) continue;
        float64_t A, R, Z;
        memcpy(&A.v, &a, 8);
        softfloat_roundingMode = softfloat_round_near_even;
        softfloat_exceptionFlags = 0;
        R = f64_sqrt(A);
        const bool sinx = (softfloat_exceptionFlags & softfloat_flag_inexact) != 0;
        softfloat_roundingMode = softfloat_round_minMag;
        Z = f64_sqrt(A);
        softfloat_roundingMode = softfloat_round_near_even;
        uint64_t rb;
        memcpy(&rb, &r, 8);
        ok = rb == R.v && inx == sinx && up == (sinx && R.v != Z.v);
    }
    g_x87_fast_sqrt_selftest = ok ? 1 : 0;
    if (!ok) g_x87_fast_sqrt = false;
}

void x87_fast_enter()
{
    __asm__ volatile("mtfsfi 7,0");  // XE = NI = 0, RN = round to nearest
    if (g_x87_fast_sqrt_selftest < 0 && g_x87_fast_sqrt) fast_sqrt_selftest();
}

bool g_x87_fast_sqrt = true;
bool sqrt_exact(double a, double &r, bool &inexact, bool &up)
{
    if (!(a >= 0x1p-1000 && a <= 0x1p1000)) return false;
    double y;
    __asm__("frsqrte %0,%1" : "=f"(y) : "f"(a));  // ~5 bits on the 750 family
    const double ha = 0.5 * a;
    for (int i = 0; i < 5; i++) {  // y ~ 1 / sqrt(a), precision doubling each step
        const double t = y * y;
        const double e = __builtin_fma(-ha, t, 0.5);
        y = __builtin_fma(y, e, y);
    }
    double s = a * y;
    s = __builtin_fma(__builtin_fma(-s, s, a), 0.5 * y, s);  // within an ulp of sqrt(a)
    // the exact residuals (a - c * c is representable for c within an ulp of sqrt(a)) of s and its neighbours
    uint64_t sb;  // s is positive and normal: its neighbours are its bits +- 1
    double hi, lo;
    memcpy(&sb, &s, 8);
    const uint64_t hb = sb + 1, lb = sb - 1;
    memcpy(&hi, &hb, 8), memcpy(&lo, &lb, 8);
    const double rs = __builtin_fma(-s, s, a), rh = __builtin_fma(-hi, hi, a), rl = __builtin_fma(-lo, lo, a);
    double c = s, rc = rs;
    if (fabs(rh) < fabs(rc)) c = hi, rc = rh;
    if (fabs(rl) < fabs(rc)) c = lo, rc = rl;
    r = c;
    inexact = rc != 0;
    up = rc < 0;  // c * c > a: rounded up
    return true;
}

bool x87_fast(Cpu &c, const Insn &in, uint32_t addr, uint32_t eip)
{
    Fast x(c);
    Fpu &f = c.fpu;
    const unsigned op = in.op & 7, reg = in.reg, i = in.rm;
    bool control = false;
    uint16_t sw = f.sw;
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return false;  // FDP/FDS bookkeeping for overrides: the interpreter
        switch (op) {
        case 0: case 4: {  // D8 / DC: st0 op m32 / m64 (and fcom / fcomp)
            if (!((reg == 2 || reg == 3) ? x.masks_ok() : x.arith_ok()) || !x.full(0)) return false;
            double a, b;
            if (!to_d(f.st[x.phys(0)], a)) return false;
            if (op == 0) {
                const uint8_t *h = x.rd(addr, 4);
                if (!h) return false;
                uint32_t v = ld32(h);
                if (!m32_ok(v)) return false;
                float fv;
                memcpy(&fv, &v, 4);
                b = fv;
            } else {
                const uint8_t *h = x.rd(addr, 8);
                if (!h) return false;
                uint64_t v = (uint64_t)ld32(h) | (uint64_t)ld32(h + 4) << 32;
                if (!m64_ok(v)) return false;
                b = bitsd(v);
            }
            if (reg == 2 || reg == 3) {
                x.set_cc(sw, Fast::cmp_cc(a, b));
                sw &= (uint16_t)~SW_C1;
                f.sw = sw;
                if (reg == 3) x.pop();
                break;
            }
            F80 r;
            if (!x.arith(reg, a, b, r, sw)) return false;
            x.set(0, r);
            f.sw = sw;
            break;
        }
        case 1:  // D9: fld / fst / fstp m32, fldcw, fnstcw
            switch (reg) {
            case 0: {
                if (!x.masks_ok()) return g_x87_fld32_why[0]++, false;
                if (!x.push_ok()) return g_x87_fld32_why[1]++, false;
                const uint8_t *h = x.rd(addr, 4);
                if (!h) return g_x87_fld32_why[2]++, false;
                uint32_t v = ld32(h);
                if (!m32_ok(v)) {  // NaN, infinity, denormal: exact as the interpreter's from_f32 + load_conv (all masked)
                    const uint16_t sign = (v >> 31) ? 0x8000 : 0;
                    const uint32_t e = (v >> 23) & 0xFF, m = v & 0x7FFFFF;
                    F80 r;
                    uint16_t exc = 0;
                    if (e == 0xFF) {
                        r = F80{(1ull << 63) | ((uint64_t)m << 40), (uint16_t)(sign | 0x7FFF)};
                        if (m && !(m & 0x400000)) exc |= SW_IE, r.sig |= 1ull << 62;  // signaling NaN: quieted, IE
                    } else {  // denormal: m * 2^-149, normalized
                        const unsigned msb = 31 - (unsigned)__builtin_clz(m);
                        r = F80{(uint64_t)m << (63 - msb), (uint16_t)(sign | (16383 + msb - 149))};
                        exc |= 2;  // DE
                    }
                    x.push(r);
                    f.sw = (uint16_t)((sw & ~SW_C1) | exc);
                    g_x87_fld32_why[3]++;
                    break;
                }
                float fv;
                memcpy(&fv, &v, 4);
                F80 r;
                if (!from_d((double)fv, r)) return false;
                x.push(r);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            case 2: case 3: {
                if (!x.round_ok() || !x.full(0)) return false;
                double a;
                if (!to_d(f.st[x.phys(0)], a)) return false;
                float fv;
                bool inexact, up;
                if (!to_single(a, fv, inexact, up)) return false;
                uint32_t b;
                memcpy(&b, &fv, 4);
                const unsigned e = (b >> 23) & 0xFF;
                if (e == 0xFF || (e == 0 && (b & 0x7FFFFF)) || (e == 0 && !is_zero(a))) return false;  // over/underflow
                uint8_t *h = x.wr(addr, 4);
                if (!h) return false;
                st32(h, b);
                f.sw = (uint16_t)((sw & ~SW_C1) | (inexact ? SW_PE : 0) | (inexact && up ? SW_C1 : 0));
                if (reg == 3) x.pop();
                break;
            }
            case 5: {  // fldcw
                const uint8_t *h = x.rd(addr, 2);
                if (!h) return false;
                f.cw = (uint16_t)((ld16(h) & 0x1F3F) | 0x40);
                if (f.sw & ~f.cw & 0x3F) f.sw |= 0x8080;  // ES | B
                else f.sw &= (uint16_t)~0x8080;
                control = true;
                break;
            }
            case 7: {  // fnstcw
                uint8_t *h = x.wr(addr, 2);
                if (!h) return false;
                st16(h, f.cw);
                control = true;
                break;
            }
            default: return false;
            }
            break;
        case 5:  // DD: fld / fst / fstp m64
            if (reg == 0) {
                if (!x.masks_ok() || !x.push_ok()) return false;
                const uint8_t *h = x.rd(addr, 8);
                if (!h) return false;
                uint64_t v = (uint64_t)ld32(h) | (uint64_t)ld32(h + 4) << 32;
                if (!m64_ok(v)) return false;
                F80 r;
                if (!from_d(bitsd(v), r)) return false;
                x.push(r);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if (reg == 7) {  // fnstsw m16 (a control instruction)
                uint8_t *h = x.wr(addr, 2);
                if (!h) return false;
                st16(h, (uint16_t)((f.sw & ~0x3800u) | ((f.top & 7u) << 11)));
                control = true;
                break;
            }
            if (reg == 2 || reg == 3) {
                if (!x.masks_ok() || !x.full(0)) return false;
                double a;
                if (!to_d(f.st[x.phys(0)], a)) return false;  // exact: no rounding, C1 = 0
                uint8_t *h = x.wr(addr, 8);
                if (!h) return false;
                uint64_t b = dbits(a);
                st32(h, (uint32_t)b);
                st32(h + 4, (uint32_t)(b >> 32));
                f.sw = (uint16_t)(sw & ~SW_C1);
                if (reg == 3) x.pop();
                break;
            }
            return false;
        case 3:  // DB: fild / fist / fistp m32
            if (reg == 0) {
                if ((f.cw & 0x3F) != 0x3F || !x.push_ok()) return false;
                const uint8_t *h = x.rd(addr, 4);
                if (!h) return false;
                int32_t v = (int32_t)ld32(h);
                F80 r;
                if (v == 0) r = F80{0, 0};
                else {
                    uint32_t m = v < 0 ? (uint32_t)-(int64_t)v : (uint32_t)v;
                    unsigned lz = (unsigned)__builtin_clz(m);
                    r = F80{(uint64_t)m << (32 + lz), (uint16_t)((v < 0 ? 0x8000 : 0) | (16383 + 31 - lz))};
                }
                x.push(r);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if (reg == 2 || reg == 3) {
                const unsigned rc = (f.cw >> 10) & 3;
                if ((f.cw & 0x3F) != 0x3F || (rc != 0 && rc != 3) || !x.full(0)) return false;
                double a;
                if (!to_d(f.st[x.phys(0)], a)) return false;
                if (!(a > -2147483648.5 && a < 2147483647.5)) return false;  // range: the interpreter decides
                double t;
                if (rc == 0) __asm__ volatile("fctiw %0,%1" : "=f"(t) : "f"(a));
                else __asm__ volatile("fctiwz %0,%1" : "=f"(t) : "f"(a));
                const int32_t v = (int32_t)(uint32_t)dbits(t);
                const int32_t z = (int32_t)a;  // toward zero
                if ((double)v != a && !(a >= -2147483648.0 && a <= 2147483647.0)) return false;
                uint8_t *h = x.wr(addr, 4);
                if (!h) return false;
                st32(h, (uint32_t)v);
                const bool inexact = (double)v != a;
                f.sw = (uint16_t)((sw & ~SW_C1) | (inexact ? SW_PE : 0) | (inexact && v != z ? SW_C1 : 0));
                if (reg == 3) x.pop();
                break;
            }
            return false;
        case 7:  // DF: fild m16 / m64, fist / fistp m16, fistp m64 (the console fell back here ~20k times a second in one game)
            if (reg == 0 || reg == 5) {
                if ((f.cw & 0x3F) != 0x3F || !x.push_ok()) return false;
                const uint8_t *h = x.rd(addr, reg == 0 ? 2 : 8);
                if (!h) return false;
                const int64_t v = reg == 0 ? (int64_t)(int16_t)ld16(h) : (int64_t)((uint64_t)ld32(h) | (uint64_t)ld32(h + 4) << 32);
                F80 r;
                if (v == 0) r = F80{0, 0};
                else {
                    const uint64_t m = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
                    const unsigned lz = (unsigned)__builtin_clzll(m);
                    r = F80{m << lz, (uint16_t)((v < 0 ? 0x8000 : 0) | (16383 + 63 - lz))};
                }
                x.push(r);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if (reg == 2 || reg == 3 || reg == 7) {
                const unsigned rc = (f.cw >> 10) & 3;
                if ((f.cw & 0x3F) != 0x3F || (rc != 0 && rc != 3) || !x.full(0)) return false;
                double a;
                if (!to_d(f.st[x.phys(0)], a)) return false;
                const bool m64 = reg == 7;
                // in range with a margin (the boundary cases go to the interpreter); doubles here are exact integers
                // past 2^53, so rounding is exact either way
                if (m64 ? !(a > -9.2e18 && a < 9.2e18) : !(a > -32768.5 && a < 32767.5)) return false;
                double t;
                t = rc == 0 ? __builtin_rint(a) : __builtin_trunc(a);       // FPSCR is round to nearest (x87_fast_enter)
                if (!m64 && (t < -32768.0 || t > 32767.0)) return false;
                const int64_t v = (int64_t)t;
                const int64_t z = (int64_t)__builtin_trunc(a);  // toward zero
                uint8_t *h = x.wr(addr, m64 ? 8 : 2);
                if (!h) return false;
                if (m64) st32(h, (uint32_t)v), st32(h + 4, (uint32_t)((uint64_t)v >> 32));
                else st16(h, (uint16_t)v);
                const bool inexact = t != a;
                f.sw = (uint16_t)((sw & ~SW_C1) | (inexact ? SW_PE : 0) | (inexact && v != z ? SW_C1 : 0));
                if (reg != 2) x.pop();
                break;
            }
            return false;
        default:
            return false;
        }
    } else {
        switch (op) {
        case 0: case 4: case 6: {  // D8 st0 op= st(i); DC st(i) op= st0; DE ...p
            if (op == 6 && reg == 3) {  // fcompp (DE D9)
                if (i != 1 || !x.masks_ok() || !x.full(0) || !x.full(1)) return false;
                double a, b;
                if (!to_d(f.st[x.phys(0)], a) || !to_d(f.st[x.phys(1)], b)) return false;
                x.set_cc(sw, Fast::cmp_cc(a, b));
                f.sw = (uint16_t)(sw & ~SW_C1);
                x.pop();
                x.pop();
                break;
            }
            if (!((reg == 2 || reg == 3) ? x.masks_ok() : x.arith_ok()) || !x.full(0) || !x.full(i)) return false;
            if (reg == 2 || reg == 3) {  // fcom / fcomp st(i) (DE /2 = fcomp)
                double a, b;
                if (!to_d(f.st[x.phys(0)], a) || !to_d(f.st[x.phys(i)], b)) return false;
                x.set_cc(sw, Fast::cmp_cc(a, b));
                f.sw = (uint16_t)(sw & ~SW_C1);
                if (reg == 3 || op == 6) x.pop();
                break;
            }
            const unsigned k = op == 0 ? reg : swap_k[reg];
            const unsigned dst = op == 0 ? 0 : i, src = op == 0 ? i : 0;
            double a, b;
            if (!to_d(f.st[x.phys(dst)], a) || !to_d(f.st[x.phys(src)], b)) return false;
            F80 r;
            if (!x.arith(k, a, b, r, sw)) return false;
            x.set(dst, r);
            f.sw = sw;
            if (op == 6) x.pop();
            break;
        }
        case 1:  // D9
            if (reg == 0) {  // fld st(i): a copy, any value
                if (!x.full(i) || !x.push_ok()) return false;
                F80 v = f.st[x.phys(i)];
                x.push(v);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if (reg == 1) {  // fxch
                if (!x.full(0) || !x.full(i)) return false;
                F80 a = f.st[x.phys(0)], b = f.st[x.phys(i)];
                x.set(0, b);
                x.set(i, a);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if (reg == 4 && (i == 4 || i == 5)) {  // ftst / fxam (item 5): a normal value or a zero only
                if (!x.full(0)) return false;
                const F80 a = f.st[x.phys(0)];
                const unsigned e = a.se & 0x7FFF;
                const bool s = (a.se >> 15) != 0, zero = e == 0 && a.sig == 0, normal = e != 0 && e != 0x7FFF && (a.sig >> 63);
                if (!zero && !normal) return false;  // NaN, infinity, denormal, unnormal: the interpreter
                // ftst: compare with +0 (C1 cleared); fxam: class (zero C3, normal C2) and C1 = the sign
                const uint16_t cc = i == 4 ? (uint16_t)(zero ? SW_C3 : s ? SW_C0 : 0) : (uint16_t)((zero ? SW_C3 : SW_C2) | (s ? SW_C1 : 0));
                f.sw = (uint16_t)((sw & ~(SW_C0 | SW_C1 | SW_C2 | SW_C3)) | cc);
                break;
            }
            if (reg == 4 && (i == 0 || i == 1)) {  // fchs / fabs
                if (!x.full(0)) return false;
                F80 a = f.st[x.phys(0)];
                a.se = i == 0 ? (uint16_t)(a.se ^ 0x8000) : (uint16_t)(a.se & 0x7FFF);
                x.set(0, a);
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            if ((reg == 6 && (i == 3 || i == 5)) || (reg == 7 && i == 0)) {
                // item 5 (12-21): fpatan / fprem1 / fprem, the interpreter's steps (cpu/x86_x87.cpp, x86_x87_model.h) for
                // normal operands only; zeros, infinities, NaNs, denormals, unnormals: the interpreter
                if (!x.masks_ok() || !x.full(0) || !x.full(1)) return false;
                const F80 a = f.st[x.phys(0)], b = f.st[x.phys(1)];
                auto nrm = [](const F80 &v) { const unsigned e = v.se & 0x7FFF; return e != 0 && e != 0x7FFF && (v.sig >> 63); };
                if (!nrm(a) || !nrm(b)) return false;
                const int ea = (int)(a.se & 0x7FFF), eb = (int)(b.se & 0x7FFF);
                if (reg == 6 && i == 3) {  // fpatan: st1 = atan2(st1, st0) on the operands scaled together (X87::split), pop
                    auto split = [](const F80 &v) { const double m = ldexp((double)v.sig, -63); return (v.se >> 15) ? -m : m; };
                    const int top = ea > eb ? ea : eb;
                    const double r = atan2(ldexp(split(b), eb - top), ldexp(split(a), ea - top));
                    float64_t o;
                    memcpy(&o.v, &r, 8);
                    const extFloat80_t R = f64_to_extF80(o);  // X87::from_d
                    x.set(1, F80{R.signif, R.signExp});
                    x.pop();
                    c.approx_st |= 1;  // as X87::approx(0) after the pop
                    c.undef_fsw |= SW_C1 | SW_PE | 0x10;
                    f.sw = (uint16_t)((sw & ~SW_C1) | SW_PE);
                    break;
                }
                // fprem (chopped quotient) / fprem1 (nearest): X87::fprem's shift-subtract division of the significands
                const bool ieee = reg == 6;
                bool sign = (a.se >> 15) != 0;
                const uint64_t A = a.sig, B = b.sig;
                const int d = ea - eb;
                uint64_t q = 0, r = A;
                int rexp;
                uint16_t nsw = (uint16_t)(sw & ~(SW_C0 | SW_C1 | SW_C2 | SW_C3));
                if (d < 0 && !(ieee && d == -1 && A > B)) { f.sw = nsw; break; }  // |st0| < |st1|: unchanged, quotient 0
                bool partial = false;
                if (d < 0) {  // fprem1, |a| > |b| / 2: quotient 1
                    rexp = ea;
                    r = B - (A - B);
                    sign = !sign;
                    q = 1;
                } else {
                    partial = d >= 64;
                    const int steps = partial ? 32 + (d % 32) : d;
                    for (int k = 0; k <= steps; k++) {
                        bool carry = false;
                        if (k) { carry = r >> 63; r <<= 1; }
                        q <<= 1;
                        if (carry || r >= B) { r -= B; q |= 1; }
                    }
                    rexp = partial ? ea - steps : eb;
                    if (!partial && ieee) {
                        const bool carry = r >> 63;
                        const uint64_t r2 = r << 1;
                        if (carry || r2 > B || (r2 == B && (q & 1))) { r = B - r; sign = !sign; q++; }
                    }
                }
                if (partial) nsw |= SW_C2;
                else nsw |= (uint16_t)(((q >> 2) & 1 ? SW_C0 : 0) | ((q >> 1) & 1 ? SW_C3 : 0) | (q & 1 ? SW_C1 : 0));
                F80 res;
                if (r == 0) {
                    res = F80{0, (uint16_t)(a.se & 0x8000)};
                } else {
                    const int sh = __builtin_clzll(r);
                    uint64_t s = r << sh;
                    int ex = rexp - sh;
                    if (ex < 1) { s >>= (1 - ex); ex = 0; }
                    res = F80{s, (uint16_t)((sign ? 0x8000 : 0) | ex)};
                }
                x.set(0, res);
                f.sw = nsw;
                break;
            }
            if (reg == 7 && i == 2) {  // fsqrt: at 53-bit precision the correctly rounded double square root
                if (!x.arith_ok() || !x.full(0)) return false;
                double a;
                if (!to_d(f.st[x.phys(0)], a)) return false;
                if (neg(a) && !is_zero(a)) return false;  // invalid: the interpreter
                double rd;
                bool inexact = false, up = false;
                if (!g_x87_fast_sqrt || !sqrt_exact(a, rd, inexact, up)) {
                    float64_t A;
                    memcpy(&A.v, &a, 8);
                    softfloat_roundingMode = softfloat_round_near_even;
                    softfloat_exceptionFlags = 0;
                    float64_t r = f64_sqrt(A);
                    inexact = (softfloat_exceptionFlags & softfloat_flag_inexact) != 0;
                    if (inexact) {
                        softfloat_roundingMode = softfloat_round_minMag;
                        float64_t z = f64_sqrt(A);
                        softfloat_roundingMode = softfloat_round_near_even;
                        up = r.v != z.v;  // positive result: a different (larger) value means rounded up
                    }
                    memcpy(&rd, &r.v, 8);
                }
                F80 out;
                if (!from_d(rd, out)) return false;
                x.set(0, out);
                f.sw = (uint16_t)((sw & ~SW_C1) | (inexact ? SW_PE : 0) | (up ? SW_C1 : 0));
                break;
            }
            if (reg == 7 && i == 4) {  // frndint (~15k a 5 s in one game): the interpreter's extF80_roundToInt, normal finite values only
                if (!x.masks_ok() || !x.full(0)) return false;
                const F80 a = f.st[x.phys(0)];
                const unsigned e = a.se & 0x7FFF;
                if (e == 0x7FFF) return false;                    // infinity / NaN: the interpreter
                if (e == 0 ? a.sig != 0 : !(a.sig >> 63)) return false;  // denormal / unsupported: the interpreter
                static const uint8_t rms[4] = {softfloat_round_near_even, softfloat_round_min, softfloat_round_max,
                                               softfloat_round_minMag};
                extFloat80_t A;
                A.signif = a.sig, A.signExp = a.se;
                const uint8_t rm0 = softfloat_roundingMode;
                softfloat_exceptionFlags = 0;
                const extFloat80_t r = extF80_roundToInt(A, rms[(f.cw >> 10) & 3], true);
                const bool inexact = (softfloat_exceptionFlags & softfloat_flag_inexact) != 0;
                bool up = false;
                if (inexact) {  // C1: rounded away from zero (a larger magnitude than the truncation)
                    const extFloat80_t t = extF80_roundToInt(A, softfloat_round_minMag, false);
                    up = (r.signExp & 0x7FFF) != (t.signExp & 0x7FFF) ? (r.signExp & 0x7FFF) > (t.signExp & 0x7FFF)
                                                                    : r.signif > t.signif;
                }
                softfloat_exceptionFlags = 0, softfloat_roundingMode = rm0;
                x.set(0, F80{r.signif, r.signExp});
                f.sw = (uint16_t)((sw & ~SW_C1) | (inexact ? SW_PE : 0) | (up ? SW_C1 : 0));
                break;
            }
            if ((reg == 7 && (i == 6 || i == 7 || i == 3)) || (reg == 6 && i == 2)) {
                // fsin / fcos / fsincos / fptan (the last two: item 5, 12-21): the interpreter's X87::trig, step for step
                const unsigned which = reg == 6 ? 3 : i == 3 ? 2 : i - 6;  // 0 sin 1 cos 2 sincos 3 tan
                if (!x.masks_ok() || !x.full(0) || (which >= 2 && !x.push_ok())) return false;
                const F80 a = f.st[x.phys(0)];
                const unsigned e = a.se & 0x7FFF;
                const uint16_t nsw = (uint16_t)(sw & ~(SW_C1 | SW_C2));
                if (e == 0 && a.sig == 0) {  // +-0: fsin keeps it, fcos is 1, fsincos / fptan push 1 (exact, no PE)
                    if (which == 1) x.set(0, F80{1ull << 63, 0x3FFF});
                    else if (which >= 2) x.push(F80{1ull << 63, 0x3FFF});
                    f.sw = nsw;
                    break;
                }
                // normal and |x| < 2^20 (beyond, the interpreter marks the result undefined); NaN / inf / denormal: there
                if (!(a.sig >> 63) || e == 0 || e == 0x7FFF || e >= 0x3FFF + 20) return false;
                auto sf = [](const F80 &v) { extFloat80_t t; t.signif = v.sig; t.signExp = v.se; return t; };
                auto f64 = [](extFloat80_t t) {  // X87::to_d: round to nearest, flags untouched
                    const uint8_t save = softfloat_roundingMode, fl = softfloat_exceptionFlags;
                    softfloat_roundingMode = softfloat_round_near_even;
                    const uint64_t v = extF80_to_f64(t).v;
                    softfloat_roundingMode = save;
                    softfloat_exceptionFlags = fl;
                    double d;
                    memcpy(&d, &v, 8);
                    return d;
                };
                // X87::reduce: x = k * (pi / 2) + r with the x87's 66-bit pi, in 80-bit arithmetic
                const uint8_t rm = softfloat_roundingMode, pc = extF80_roundingPrecision, fl = softfloat_exceptionFlags;
                softfloat_roundingMode = softfloat_round_near_even;
                extF80_roundingPrecision = 80;
                const double k = nearbyint(f64(sf(a)) * 0.63661977236758134308);
                const extFloat80_t K = i64_to_extF80((int64_t)k), P1 = sf(F80{0xC90FDAA200000000ull, 0x3FFF});
                extFloat80_t P2 = i64_to_extF80(0x2168C234), P3 = ui64_to_extF80(0xC000000000000000ull);
                P2.signExp = (uint16_t)(P2.signExp - 63);
                P3.signExp = (uint16_t)(P3.signExp - 127);
                extFloat80_t rr = extF80_sub(sf(a), extF80_mul(K, P1));
                rr = extF80_sub(rr, extF80_mul(K, P2));
                rr = extF80_sub(rr, extF80_mul(K, P3));
                softfloat_roundingMode = rm;
                extF80_roundingPrecision = pc;
                softfloat_exceptionFlags = fl;
                const int q = (int)((int64_t)k & 3);
                const double r = f64(rr), sr = sin(r), cr = cos(r);
                const double sn[4] = {sr, cr, -sr, -cr}, cs[4] = {cr, -sr, -cr, sr};
                auto fd = [](double v) { float64_t o; memcpy(&o.v, &v, 8); const extFloat80_t r = f64_to_extF80(o); return F80{r.signif, r.signExp}; };  // X87::from_d
                const double sx = sn[q], cx = cs[q];
                if (which == 0) x.set(0, fd(sx)), c.approx_st |= 1;  // as X87::approx(0)
                else if (which == 1) x.set(0, fd(cx)), c.approx_st |= 1;
                else if (which == 2) x.set(0, fd(sx)), x.push(fd(cx)), c.approx_st |= 3;  // approx(0), approx(1) after the push
                else x.set(0, fd(sx / cx)), x.push(F80{1ull << 63, 0x3FFF}), c.approx_st |= 2;  // tan, then 1; approx(1)
                c.undef_fsw |= SW_C1 | SW_PE | 0x10;  // C1, PE, UE
                f.sw = (uint16_t)(nsw | SW_PE);
                break;
            }
            if (reg == 5 && (i == 0 || i == 6)) {  // fld1 / fldz
                if (!x.push_ok()) return false;
                x.push(i == 0 ? F80{1ull << 63, 0x3FFF} : F80{0, 0});
                f.sw = (uint16_t)(sw & ~SW_C1);
                break;
            }
            return false;
        case 5:  // DD: fst / fstp st(i)
            if (reg == 2 || reg == 3) {
                if (!x.full(0)) return false;
                F80 v = f.st[x.phys(0)];
                x.set(i, v);
                f.sw = (uint16_t)(sw & ~SW_C1);
                if (reg == 3) x.pop();
                break;
            }
            return false;
        case 2: case 3:  // DA fcmovb/e/be/u, DB fcmovnb/ne/nbe/nu (EFLAGS materialized by the caller)
            if (reg < 4) {
                if (!x.full(0) || !x.full(i)) return false;
                const uint32_t fl = c.eflags;
                bool cond = reg == 0 ? (fl & F_CF) : reg == 1 ? (fl & F_ZF) : reg == 2 ? (fl & (F_CF | F_ZF)) : (fl & F_PF);
                if (op == 3) cond = !cond;
                if (cond) {
                    F80 v = f.st[x.phys(i)];
                    x.set(0, v);
                }
                break;  // C1 unchanged
            }
            if (op == 2) return false;
            [[fallthrough]];
        case 7:  // DB fucomi / fcomi, DF fucomip / fcomip
            if (reg == 5 || reg == 6) {
                if (!x.masks_ok() || !x.full(0) || !x.full(i)) return false;
                double a, b;
                if (!to_d(f.st[x.phys(0)], a) || !to_d(f.st[x.phys(i)], b)) return false;
                x.comi(Fast::cmp_cc(a, b));  // EFLAGS: the caller materialized the lazy flags
                if (op == 7) x.pop();
                break;
            }
            return false;
        default:
            return false;
        }
    }
    if (!control) {
        f.fop = (uint16_t)((op << 8) | (in.mod << 6) | (in.reg << 3) | in.rm);
        f.fip = eip;
        f.fcs = c.sel[CS];
        if (in.mod != 3) { f.fdp = addr; f.fds = c.sel[in.ss_default ? SS : DS]; }
    }
    return true;
}

uint64_t g_x87_run_stats[3];

uint32_t x87_run_enter(Cpu &c, uint32_t masks, double *s)
{
    Fpu &f = c.fpu;
    const bool rc_free = (masks >> 24) & 1;  // the run has only RC / PC independent forms: masked exceptions suffice
    if (rc_free ? (f.cw & 0x3F) != 0x3F : (f.cw & 0x0F3F) != 0x023F) return g_x87_run_stats[2]++, 0;  // (Fast::arith_ok)
    const unsigned T = f.top, full = masks & 0xFF, empty = (masks >> 8) & 0xFF, load = (masks >> 16) & 0xFF;
    for (unsigned r = 0; r < 8; r++) {
        const unsigned p = (T + r) & 7;
        const bool is_empty = (f.empty >> p) & 1;
        if ((((full >> r) & 1) && is_empty) || (((empty >> r) & 1) && !is_empty)) return g_x87_run_stats[2]++, 0;
        if ((load >> r) & 1) {
            double d;
            if (!to_d(f.st[p], d)) return g_x87_run_stats[2]++, 0;
            s[3 + r] = d;
        }
    }
    return 1;
}

void x87_run_commit(Cpu &c, uint32_t desc, uint32_t ptr, uint32_t fip, uint32_t fdp, const double *s)
{
    Fpu &f = c.fpu;
    g_x87_run_stats[(desc >> 20) & 1]++;
    const unsigned T = f.top;
    for (unsigned r = 0; r < 8; r++) {
        const unsigned a = (desc >> (2 * r)) & 3, p = (T + r) & 7;
        if (a & 1) {  // 1: a value, 3: a popped register's contents
            F80 v;
            from_d(s[3 + r], v);  // normal or zero: the run's guards
            f.st[p] = v;
        }
        if (a == 1) f.empty &= (uint8_t)~(1u << p);
        else if (a >= 2) f.empty |= (uint8_t)(1u << p);
    }
    f.top = (uint8_t)((T + ((desc >> 16) & 7)) & 7);
    uint16_t sw = (uint16_t)(f.sw & ~SW_C1);
    if (desc & (1u << 21)) {  // a compare in the run: its C3 C2 C0 (context slot after s[12]'s first word)
        uint32_t cc;
        memcpy(&cc, (const uint8_t *)s + 100, 4);
        sw = (uint16_t)((sw & ~(SW_C0 | SW_C2 | SW_C3)) | cc);
    }
    if (s[0] != 0) sw |= SW_PE;
    if (desc & (1u << 19)) {
        const double v = s[1], e = s[2];
        if (e != 0 && neg(e) != neg(v)) sw |= SW_C1;
    }
    f.sw = sw;
    f.fop = (uint16_t)(ptr & 0x7FF);
    f.fip = fip;
    f.fcs = c.sel[CS];
    if (ptr & (1u << 16)) {
        f.fdp = fdp;
        f.fds = c.sel[(ptr & (1u << 17)) ? SS : DS];
    }
}

#else

bool x87_fast(Cpu &, const Insn &, uint32_t, uint32_t) { return false; }
bool g_x87_fast_sqrt = true;
bool sqrt_exact(double, double &, bool &, bool &) { return false; }
int g_x87_fast_sqrt_selftest = -1;
void x87_fast_enter() {}
uint64_t g_x87_run_stats[3];
uint32_t x87_run_enter(Cpu &, uint32_t, double *) { return 0; }
void x87_run_commit(Cpu &, uint32_t, uint32_t, uint32_t, uint32_t, const double *) {}

#endif

}  // namespace jit
}  // namespace x86
