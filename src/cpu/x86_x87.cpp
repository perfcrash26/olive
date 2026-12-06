// x87 FPU: exact 80-bit arithmetic through Berkeley SoftFloat (8086 specialization = x87 NaN rules), with the
// x87 precision control, rounding control, tags, stack faults and C0-C3. Transcendentals go through host doubles
// for now and are flagged as approximate (cpu.approx_st) so tests compare them with a tolerance.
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

constexpr uint16_t SW_IE = 1, SW_DE = 2, SW_ZE = 4, SW_OE = 8, SW_UE = 0x10, SW_PE = 0x20, SW_SF = 0x40,
                   SW_ES = 0x80, SW_C0 = 0x100, SW_C1 = 0x200, SW_C2 = 0x400, SW_C3 = 0x4000, SW_B = 0x8000;
constexpr F80 INDEF = {0xC000000000000000ull, 0xFFFF};
constexpr F80 ONE = {0x8000000000000000ull, 0x3FFF};

inline unsigned fexp(F80 x) { return x.se & 0x7FFF; }
inline bool fsign(F80 x) { return x.se >> 15; }
inline bool f_zero(F80 x) { return fexp(x) == 0 && x.sig == 0; }
inline bool f_denorm(F80 x) { return fexp(x) == 0 && x.sig != 0; }
inline bool f_unsup(F80 x) { return fexp(x) != 0 && !(x.sig >> 63); }
inline bool f_inf(F80 x) { return fexp(x) == 0x7FFF && x.sig == 0x8000000000000000ull; }
inline bool f_nan(F80 x) { return fexp(x) == 0x7FFF && (x.sig >> 63) && (x.sig << 1) != 0; }
inline bool f_snan(F80 x) { return f_nan(x) && !((x.sig >> 62) & 1); }
inline F80 f_neg(F80 x) { x.se ^= 0x8000; return x; }
inline extFloat80_t SF(F80 x) { extFloat80_t t; t.signif = x.sig; t.signExp = x.se; return t; }
inline F80 FX(extFloat80_t t) { return F80{t.signif, t.signExp}; }
// magnitude order of two extended values (same sign assumed by the callers)
inline bool mag_gt(F80 a, F80 b) { return fexp(a) != fexp(b) ? fexp(a) > fexp(b) : a.sig > b.sig; }

const uint8_t k_rm[4] = {softfloat_round_near_even, softfloat_round_min, softfloat_round_max, softfloat_round_minMag};

struct X87;
// #D for an operation that has a denormal operand, unless it turns out invalid or a zero divide
struct DenormUnlessInvalid {
    X87 &x;
    bool dn;
    uint16_t exc0;
    ~DenormUnlessInvalid();
};

struct X87 {
    Exec &e;
    Cpu &c;
    Fpu &f;
    uint16_t exc = 0;
    int c1 = -1;  // -1 = unchanged
    bool stack_fault = false;
    bool src_denorm = false;  // the memory source operand was a denormal (reported unless a NaN is involved)

    explicit X87(Exec &ex) : e(ex), c(ex.c), f(ex.c.fpu) {}

    unsigned phys(unsigned i) const { return (f.top + i) & 7; }
    bool empty(unsigned i) const { return (f.empty >> phys(i)) & 1; }
    F80 &st(unsigned i) { return f.st[phys(i)]; }
    void underflow() { exc |= SW_IE | SW_SF; stack_fault = true; c1 = 0; }
    bool rd(unsigned i, F80 &v)
    {
        if (empty(i)) { underflow(); v = INDEF; return false; }
        v = st(i);
        return true;
    }
    void wr(unsigned i, F80 v)
    {
        unsigned p = phys(i);
        f.st[p] = v;
        f.empty &= (uint8_t)~(1u << p);
    }
    void push(F80 v)
    {
        unsigned p = (f.top - 1) & 7;
        if (!((f.empty >> p) & 1)) { exc |= SW_IE | SW_SF; if (!stack_fault) c1 = 1; stack_fault = true; v = INDEF; }
        f.top = (uint8_t)p;
        f.st[p] = v;
        f.empty &= (uint8_t)~(1u << p);
    }
    void pop() { f.empty |= (uint8_t)(1u << f.top); f.top = (f.top + 1) & 7; }
    bool push_ok() const { return (f.empty >> ((f.top - 1) & 7)) & 1; }
    void set_c1_round(bool up) { if (!stack_fault) c1 = up ? 1 : 0; }
    void set_cc(uint16_t c320) { f.sw = (uint16_t)((f.sw & ~(SW_C0 | SW_C2 | SW_C3)) | c320); }

    // ---- SoftFloat plumbing
    void sf_begin(bool use_pc)
    {
        softfloat_roundingMode = k_rm[(f.cw >> 10) & 3];
        unsigned pc = (f.cw >> 8) & 3;
        extF80_roundingPrecision = !use_pc ? 80 : pc == 0 ? 32 : pc == 2 ? 64 : pc == 3 ? 80 : 32;
        softfloat_exceptionFlags = 0;
    }
    uint8_t sf_end()
    {
        uint8_t fl = softfloat_exceptionFlags;
        if (fl & softfloat_flag_invalid) exc |= SW_IE;
        if (fl & softfloat_flag_infinite) exc |= SW_ZE;
        if (fl & softfloat_flag_overflow) exc |= SW_OE;
        if (fl & softfloat_flag_underflow) exc |= SW_UE;
        if (fl & softfloat_flag_inexact) exc |= SW_PE;
        return fl;
    }
    // run fn under the current RC (and PC if use_pc); C1 = "rounded up in magnitude"
    template <class Fn> F80 rounded(Fn fn, bool use_pc)
    {
        sf_begin(use_pc);
        F80 r = FX(fn());
        uint8_t fl = sf_end();
        bool up = false;
        if (fl & softfloat_flag_inexact) {
            softfloat_roundingMode = softfloat_round_minMag;
            softfloat_exceptionFlags = 0;
            F80 z = FX(fn());
            up = mag_gt(r, z);  // C1: rounded away from zero
        }
        set_c1_round(up);
        return r;
    }

    // ---- operations
    F80 arith(unsigned k, F80 a, F80 b)  // a = destination, b = source
    {
        set_c1_round(false);
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; return INDEF; }
        bool zdiv = (k == 6 && f_zero(b)) || (k == 7 && f_zero(a));
        if ((f_denorm(a) || f_denorm(b) || src_denorm) && !f_nan(a) && !f_nan(b) && !zdiv) exc |= SW_DE;
        extFloat80_t A = SF(a), B = SF(b);
        return rounded([&] {
            switch (k) {
            case 0: return extF80_add(A, B);
            case 1: return extF80_mul(A, B);
            case 4: return extF80_sub(A, B);
            case 5: return extF80_sub(B, A);
            case 6: return extF80_div(A, B);
            default: return extF80_div(B, A);
            }
        }, true);
    }

    // C3 C2 C0 result of comparing a with b; quiet = FUCOM rules (only SNaN signals)
    uint16_t compare(F80 a, F80 b, bool quiet)
    {
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; return SW_C3 | SW_C2 | SW_C0; }
        if (f_nan(a) || f_nan(b)) {
            if (!quiet || f_snan(a) || f_snan(b)) exc |= SW_IE;
            return SW_C3 | SW_C2 | SW_C0;
        }
        if (f_denorm(a) || f_denorm(b) || src_denorm) exc |= SW_DE;
        softfloat_exceptionFlags = 0;
        if (extF80_eq(SF(a), SF(b))) return SW_C3;
        if (extF80_lt(SF(a), SF(b))) return SW_C0;
        return 0;
    }
    void comi_flags(uint16_t cc)
    {
        uint32_t fl = (cc & SW_C3 ? F_ZF : 0) | (cc & SW_C2 ? F_PF : 0) | (cc & SW_C0 ? F_CF : 0);
        c.eflags = (c.eflags & ~(F_ZF | F_PF | F_CF | F_OF | F_SF | F_AF)) | fl;
    }

    F80 from_f32(uint32_t v)  // exact; NaNs keep their signaling bit (the using instruction signals)
    {
        uint16_t sign = (v >> 31) ? 0x8000 : 0;
        if ((v & 0x7F800000u) == 0x7F800000u && (v & 0x7FFFFFu))
            return F80{(1ull << 63) | ((uint64_t)(v & 0x7FFFFFu) << 40), (uint16_t)(sign | 0x7FFF)};
        if ((v & 0x7F800000u) == 0 && (v & 0x7FFFFFu)) src_denorm = true;
        float32_t x;
        x.v = v;
        return FX(f32_to_extF80(x));
    }
    F80 from_f64(uint64_t v)
    {
        uint16_t sign = (v >> 63) ? 0x8000 : 0;
        if ((v & 0x7FF0000000000000ull) == 0x7FF0000000000000ull && (v & 0xFFFFFFFFFFFFFull))
            return F80{(1ull << 63) | ((v & 0xFFFFFFFFFFFFFull) << 11), (uint16_t)(sign | 0x7FFF)};
        if ((v & 0x7FF0000000000000ull) == 0 && (v & 0xFFFFFFFFFFFFFull)) src_denorm = true;
        float64_t x;
        x.v = v;
        return FX(f64_to_extF80(x));
    }
    F80 load_conv(F80 x)  // FLD m32/m64: the load itself signals SNaN and denormal
    {
        if (f_snan(x)) { exc |= SW_IE; x.sig |= 1ull << 62; }
        if (src_denorm) exc |= SW_DE;
        return x;
    }
    uint32_t to_f32(F80 a)
    {
        set_c1_round(false);
        if (f_unsup(a)) { exc |= SW_IE; return 0xFFC00000u; }
        sf_begin(false);
        uint32_t r = extF80_to_f32(SF(a)).v;
        uint8_t fl = sf_end();
        bool up = false;
        if (fl & softfloat_flag_inexact) {
            softfloat_roundingMode = softfloat_round_minMag;
            up = (r & 0x7FFFFFFFu) > (extF80_to_f32(SF(a)).v & 0x7FFFFFFFu);
        }
        set_c1_round(up);
        return r;
    }
    uint64_t to_f64(F80 a)
    {
        set_c1_round(false);
        if (f_unsup(a)) { exc |= SW_IE; return 0xFFF8000000000000ull; }
        sf_begin(false);
        uint64_t r = extF80_to_f64(SF(a)).v;
        uint8_t fl = sf_end();
        bool up = false;
        if (fl & softfloat_flag_inexact) {
            softfloat_roundingMode = softfloat_round_minMag;
            up = (r & 0x7FFFFFFFFFFFFFFFull) > (extF80_to_f64(SF(a)).v & 0x7FFFFFFFFFFFFFFFull);
        }
        set_c1_round(up);
        return r;
    }
    uint64_t to_int(F80 a, unsigned size)  // FIST: current RC, integer indefinite on invalid
    {
        const uint64_t indef = size == 2 ? 0x8000u : size == 4 ? 0x80000000u : 0x8000000000000000ull;
        set_c1_round(false);
        if (f_unsup(a) || f_nan(a)) { exc |= SW_IE; return indef; }
        softfloat_exceptionFlags = 0;
        int64_t v = extF80_to_i64(SF(a), k_rm[(f.cw >> 10) & 3], true);
        uint8_t fl = softfloat_exceptionFlags;
        bool range = size == 8 || (size == 4 ? v >= INT32_MIN && v <= INT32_MAX : v >= INT16_MIN && v <= INT16_MAX);
        if ((fl & softfloat_flag_invalid) || !range) { exc |= SW_IE; return indef; }
        bool up = false;
        if (fl & softfloat_flag_inexact) {
            exc |= SW_PE;
            softfloat_exceptionFlags = 0;
            int64_t z = extF80_to_i64(SF(a), softfloat_round_minMag, false);
            up = v != z;
        }
        set_c1_round(up);
        return (uint64_t)v & (size == 8 ? ~0ull : (1ull << (size * 8)) - 1);
    }
    F80 from_int(int64_t v) { return FX(i64_to_extF80(v)); }

    // ---- memory
    uint64_t rd64(uint32_t a) { uint64_t lo = e.rd(a, 4); return lo | (uint64_t)e.rd(a + 4, 4) << 32; }
    void wr64(uint32_t a, uint64_t v) { e.wr(a, 4, (uint32_t)v); e.wr(a + 4, 4, (uint32_t)(v >> 32)); }
    F80 rd80(uint32_t a) { F80 v; v.sig = rd64(a); v.se = (uint16_t)e.rd(a + 8, 2); return v; }
    void wr80(uint32_t a, F80 v) { wr64(a, v.sig); e.wr(a + 8, 2, v.se); }

    void arith_st0(unsigned k, F80 v)  // st0 = st0 op v (D8/DA/DC/DE memory forms)
    {
        F80 a;
        bool ok = rd(0, a);
        if (k == 2 || k == 3) {
            uint16_t cc = ok ? compare(a, v, false) : (uint16_t)(SW_C3 | SW_C2 | SW_C0);
            set_cc(cc);
            if (!stack_fault) c1 = 0;
            if (k == 3) pop();
            return;
        }
        wr(0, ok ? arith(k, a, v) : INDEF);
    }
    void arith_reg(unsigned k, unsigned dst, unsigned src, bool pop_after)
    {
        F80 a, b;
        bool ok = rd(dst, a);
        ok = rd(src, b) && ok;
        wr(dst, ok ? arith(k, a, b) : INDEF);
        if (pop_after) pop();
    }
    void com_reg(unsigned i, bool quiet, int pops, bool to_eflags)
    {
        F80 a, b;
        bool ok = rd(0, a);
        ok = rd(i, b) && ok;
        uint16_t cc = ok ? compare(a, b, quiet) : (uint16_t)(SW_C3 | SW_C2 | SW_C0);
        if (to_eflags) comi_flags(cc);
        else set_cc(cc);
        if (!stack_fault && !to_eflags) c1 = 0;
        while (pops--) pop();
    }

    uint16_t full_tag()
    {
        uint16_t t = 0;
        for (unsigned p = 0; p < 8; p++) {
            unsigned v;
            F80 x = f.st[p];
            if ((f.empty >> p) & 1) v = 3;
            else if (f_zero(x)) v = 1;
            else if (fexp(x) == 0x7FFF || fexp(x) == 0 || f_unsup(x)) v = 2;
            else v = 0;
            t |= (uint16_t)(v << (2 * p));
        }
        return t;
    }
    uint16_t sw_full() const { return (uint16_t)((f.sw & ~0x3800u) | ((f.top & 7u) << 11)); }
    void store_env(uint32_t a)
    {
        e.wr(a + 0, 4, 0xFFFF0000u | f.cw);
        e.wr(a + 4, 4, 0xFFFF0000u | sw_full());
        e.wr(a + 8, 4, 0xFFFF0000u | full_tag());
        e.wr(a + 12, 4, f.fip);
        e.wr(a + 16, 4, (uint32_t)f.fcs | ((uint32_t)(f.fop & 0x7FF) << 16));
        e.wr(a + 20, 4, f.fdp);
        e.wr(a + 24, 4, 0xFFFF0000u | f.fds);
    }
    void load_env(uint32_t a)
    {
        uint32_t cw = e.rd(a, 4), sw = e.rd(a + 4, 4), tag = e.rd(a + 8, 4), fip = e.rd(a + 12, 4);
        uint32_t fcs = e.rd(a + 16, 4), fdp = e.rd(a + 20, 4), fds = e.rd(a + 24, 4);
        if (e.faulted()) return;
        f.cw = (uint16_t)((cw & 0x1F3F) | 0x40);
        f.sw = (uint16_t)(sw & ~0x3800u);
        f.top = (uint8_t)((sw >> 11) & 7);
        f.empty = 0;
        for (unsigned p = 0; p < 8; p++)
            if (((tag >> (2 * p)) & 3) == 3) f.empty |= (uint8_t)(1u << p);
        f.fip = fip;
        f.fcs = (uint16_t)fcs;
        f.fop = (uint16_t)((fcs >> 16) & 0x7FF);
        f.fdp = fdp;
        f.fds = (uint16_t)fds;
    }

    // ---- FPREM / FPREM1 (exact; partial remainder rule as on Intel/AMD)
    void fprem(bool ieee)
    {
        F80 a, b;
        bool ok = rd(0, a);
        ok = rd(1, b) && ok;
        f.sw &= (uint16_t)~SW_C2;
        if (!stack_fault) c1 = 0;
        if (!ok) { wr(0, INDEF); return; }
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(0, INDEF); return; }
        if (f_nan(a) || f_nan(b)) {
            sf_begin(false);
            wr(0, FX(extF80_rem(SF(a), SF(b))));
            sf_end();
            return;
        }
        if (f_inf(a) || f_zero(b)) { exc |= SW_IE; wr(0, INDEF); return; }
        f.sw &= (uint16_t)~(SW_C0 | SW_C3);
        if (f_denorm(a) || f_denorm(b)) exc |= SW_DE;
        if (f_zero(a) || f_inf(b)) return;  // st0 unchanged, quotient 0
        bool sign = fsign(a);
        auto norm = [](F80 x, int &ex) {
            uint64_t s = x.sig;
            ex = (int)fexp(x);
            if (ex == 0) {
                ex = 1;
                int sh = __builtin_clzll(s);
                s <<= sh;
                ex -= sh;
            }
            return s;
        };
        int ea, eb;
        uint64_t A = norm(a, ea), B = norm(b, eb);
        int d = ea - eb;
        uint64_t q = 0, r = A;
        int rexp;  // biased exponent of r's scale
        if (d < 0 && !(ieee && d == -1 && A > B)) return;  // |st0| < |st1|: unchanged, quotient 0
        if (d < 0) {
            rexp = ea;
            if (ieee && d == -1 && A > B) {  // |a| > |b|/2: rounds to quotient 1
                r = B - (A - B);              // = 2B - A at a's scale, fits since A < 2B
                sign = !sign;
                q = 1;
            }
        } else {
            bool partial = d >= 64;
            int steps = partial ? 32 + (d % 32) : d;
            for (int i = 0; i <= steps; i++) {
                bool carry = false;
                if (i) { carry = r >> 63; r <<= 1; }
                q <<= 1;
                if (carry || r >= B) { r -= B; q |= 1; }
            }
            rexp = partial ? ea - steps : eb;
            if (partial) {
                f.sw |= SW_C2;
                c1 = 0;
                goto pack;
            }
            if (ieee) {
                bool carry = r >> 63;
                uint64_t r2 = r << 1;
                if (carry || r2 > B || (r2 == B && (q & 1))) { r = B - r; sign = !sign; q++; }
            }
        }
        f.sw |= (uint16_t)(((q >> 2) & 1 ? SW_C0 : 0) | ((q >> 1) & 1 ? SW_C3 : 0));
        c1 = (int)(q & 1);
    pack:
        F80 res;
        if (r == 0) {
            res = F80{0, (uint16_t)(fsign(a) ? 0x8000 : 0)};
        } else {
            int sh = __builtin_clzll(r);
            uint64_t s = r << sh;
            int ex = rexp - sh;
            if (ex < 1) { s >>= (1 - ex); ex = 0; }
            res = F80{s, (uint16_t)((sign ? 0x8000 : 0) | ex)};
            if (ex == 0) exc |= 0;  // exact denormal remainder: no underflow on x87 (result exact)
        }
        wr(0, res);
    }

    void fscale()
    {
        F80 a, b;
        bool ok = rd(0, a);
        ok = rd(1, b) && ok;
        if (!ok) { wr(0, INDEF); return; }
        c1 = 0;
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(0, INDEF); return; }
        if (f_nan(a) || f_nan(b)) {
            sf_begin(false);
            wr(0, FX(extF80_add(SF(a), SF(b))));  // NaN propagation with x87 rules
            sf_end();
            return;
        }
        if (f_denorm(a) || f_denorm(b)) exc |= SW_DE;
        if (f_inf(b)) {
            if (fsign(b)) {
                if (f_inf(a)) { exc |= SW_IE; wr(0, INDEF); }
                else wr(0, F80{0, (uint16_t)(a.se & 0x8000)});
            } else {
                if (f_zero(a)) { exc |= SW_IE; wr(0, INDEF); }
                else wr(0, F80{0x8000000000000000ull, (uint16_t)((a.se & 0x8000) | 0x7FFF)});
            }
            return;
        }
        if (f_zero(a) || f_inf(a)) return;
        softfloat_exceptionFlags = 0;
        int64_t n = fexp(b) >= 0x3FFF + 31 ? (fsign(b) ? -70000 : 70000) : extF80_to_i64(SF(b), softfloat_round_minMag, false);
        if (n > 70000) n = 70000;
        if (n < -70000) n = -70000;
        uint64_t s = a.sig;
        int ex = (int)fexp(a);
        if (ex == 0) { ex = 1; int sh = __builtin_clzll(s); s <<= sh; ex -= sh; }
        ex += (int)n;
        F80 r;
        if (ex >= 1 && ex <= 0x7FFE) {
            r = F80{s, (uint16_t)((a.se & 0x8000) | ex)};
            c1 = 0;
        } else {
            sf_begin(false);
            r = FX(softfloat_roundPackToExtF80(fsign(a), ex, s, 0, 80));
            uint8_t fl = sf_end();
            bool up = false;
            if (fl & softfloat_flag_inexact) {
                softfloat_roundingMode = softfloat_round_minMag;
                up = mag_gt(r, FX(softfloat_roundPackToExtF80(fsign(a), ex, s, 0, 80)));
            }
            set_c1_round(up);
        }
        wr(0, r);
    }

    void fxtract()
    {
        F80 a;
        if (!rd(0, a) || !push_ok()) { wr(0, INDEF); push(INDEF); return; }
        c1 = 0;
        if (f_zero(a)) {
            exc |= SW_ZE;
            wr(0, F80{0x8000000000000000ull, 0xFFFF});  // exponent = -inf
            push(a);
        } else if (f_unsup(a)) {
            exc |= SW_IE;
            wr(0, INDEF);
            push(INDEF);
        } else if (f_nan(a)) {
            if (f_snan(a)) { exc |= SW_IE; a.sig |= 1ull << 62; }
            wr(0, a);
            push(a);
        } else if (f_inf(a)) {
            wr(0, F80{0x8000000000000000ull, 0x7FFF});
            push(a);
        } else {
            uint64_t s = a.sig;
            int ex = (int)fexp(a);
            if (ex == 0) { exc |= SW_DE; ex = 1; int sh = __builtin_clzll(s); s <<= sh; ex -= sh; }
            wr(0, from_int(ex - 16383));
            push(F80{s, (uint16_t)((a.se & 0x8000) | 0x3FFF)});
        }
    }

    void bcd_load(uint32_t a)
    {
        uint64_t v = 0;
        uint8_t b[10];
        for (int i = 0; i < 10; i++) b[i] = (uint8_t)e.rd(a + i, 1);
        if (e.faulted()) return;
        for (int i = 8; i >= 0; i--) v = v * 100 + (b[i] >> 4) * 10 + (b[i] & 15);
        F80 r = from_int((int64_t)v);
        if (b[9] & 0x80) r.se |= 0x8000;
        push(r);
    }
    void bcd_store(uint32_t a)
    {
        F80 x;
        bool ok = rd(0, x);
        uint8_t b[10] = {0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF};  // BCD indefinite
        set_c1_round(false);
        if (ok && !f_unsup(x) && !f_nan(x)) {
            softfloat_exceptionFlags = 0;
            int64_t v = extF80_to_i64(SF(x), k_rm[(f.cw >> 10) & 3], true);
            uint8_t fl = softfloat_exceptionFlags;
            uint64_t m = v < 0 ? (uint64_t)-v : (uint64_t)v;
            if (!(fl & softfloat_flag_invalid) && m < 1000000000000000000ull) {
                for (int i = 0; i < 9; i++) { b[i] = (uint8_t)((m % 10) | ((m / 10 % 10) << 4)); m /= 100; }
                b[9] = fsign(x) ? 0x80 : 0;
                bool up = false;
                if (fl & softfloat_flag_inexact) {
                    exc |= SW_PE;
                    up = v != extF80_to_i64(SF(x), softfloat_round_minMag, false);
                }
                set_c1_round(up);
            } else {
                exc |= SW_IE;
            }
        } else if (ok) {
            exc |= SW_IE;
        }
        for (int i = 0; i < 10; i++) e.wr(a + i, 1, b[i]);
        pop();
    }

    // ---- transcendentals via host double (approximate)
    double to_d(F80 a)
    {
        uint8_t save = softfloat_roundingMode, fl = softfloat_exceptionFlags;
        softfloat_roundingMode = softfloat_round_near_even;
        uint64_t v = extF80_to_f64(SF(a)).v;
        softfloat_roundingMode = save;
        softfloat_exceptionFlags = fl;
        double d;
        memcpy(&d, &v, 8);
        return d;
    }
    F80 from_d(double d)
    {
        float64_t x;
        memcpy(&x.v, &d, 8);
        return FX(f64_to_extF80(x));
    }
    // x = m * 2^e with |m| in [1, 2)
    static double split(F80 x, int &e)
    {
        uint64_t s = x.sig;
        int ex = (int)fexp(x);
        if (ex == 0) { ex = 1; int sh = __builtin_clzll(s); s <<= sh; ex -= sh; }
        e = ex - 16383;
        double m = ldexp((double)s, -63);
        return fsign(x) ? -m : m;
    }
    F80 from_d_scaled(double d, int e)
    {
        F80 r = from_d(d);
        if (f_zero(r) || fexp(r) == 0x7FFF) return r;
        int ex = (int)fexp(r) + e;
        if (ex >= 0x7FFF) return F80{1ull << 63, (uint16_t)((r.se & 0x8000) | 0x7FFF)};
        if (ex <= 0) return F80{0, (uint16_t)(r.se & 0x8000)};
        return F80{r.sig, (uint16_t)((r.se & 0x8000) | ex)};
    }
    void approx(unsigned i) { c.approx_st |= (uint8_t)(1u << i); c.undef_fsw |= SW_C1 | SW_PE | SW_UE; }
    // common NaN / unsupported screening for one-operand transcendentals; true = handled
    bool screen1(F80 a)
    {
        if (f_unsup(a)) { exc |= SW_IE; wr(0, INDEF); return true; }
        if (f_nan(a)) { if (f_snan(a)) { exc |= SW_IE; a.sig |= 1ull << 62; } wr(0, a); return true; }
        if (f_denorm(a)) exc |= SW_DE;
        return false;
    }
    // x = k*(pi/2) + r with r computed in 80-bit (Cody-Waite) using the x87 66-bit pi; returns r as double, k mod 4
    double reduce(F80 x, int &quad)
    {
        uint8_t rm = softfloat_roundingMode, pc = extF80_roundingPrecision, fl = softfloat_exceptionFlags;
        softfloat_roundingMode = softfloat_round_near_even;
        extF80_roundingPrecision = 80;
        double k = nearbyint(to_d(x) * 0.63661977236758134308);
        extFloat80_t K = i64_to_extF80((int64_t)k);
        extFloat80_t P1 = SF(F80{0xC90FDAA200000000ull, 0x3FFF});
        extFloat80_t P2 = i64_to_extF80(0x2168C234);
        P2.signExp = (uint16_t)(P2.signExp - 63);
        extFloat80_t P3 = ui64_to_extF80(0xC000000000000000ull);  // Intel reduces with a 66-bit pi: only 2 more bits
        P3.signExp = (uint16_t)(P3.signExp - 127);
        extFloat80_t r = extF80_sub(SF(x), extF80_mul(K, P1));
        r = extF80_sub(r, extF80_mul(K, P2));
        r = extF80_sub(r, extF80_mul(K, P3));
        softfloat_roundingMode = rm;
        extF80_roundingPrecision = pc;
        softfloat_exceptionFlags = fl;
        quad = (int)((int64_t)k & 3);
        return to_d(FX(r));
    }
    void trig(unsigned which)  // 0 sin 1 cos 2 sincos 3 tan
    {
        F80 a;
        f.sw &= (uint16_t)~SW_C2;
        if (!rd(0, a) || (which >= 2 && !push_ok())) { wr(0, INDEF); if (which >= 2) push(INDEF); return; }
        c1 = 0;
        if (f_unsup(a) || f_nan(a)) {
            screen1(a);
            if (which >= 2) push(st(0));
            return;
        }
        if (f_inf(a)) { exc |= SW_IE; wr(0, INDEF); if (which >= 2) push(INDEF); return; }
        if (fexp(a) >= 0x3FFF + 63) { f.sw |= SW_C2; return; }  // out of range: operand unchanged
        if (f_denorm(a)) exc |= SW_DE;
        if (f_zero(a)) {
            if (which == 1) wr(0, ONE);
            else if (which == 2) { push(ONE); }
            else if (which == 3) push(ONE);
            return;
        }
        exc |= SW_PE;
        if (fexp(a) > 0x3FFF + 20) c.undef_st |= which >= 2 ? 3 : 1;  // Intel reduces with a 66-bit pi: not reproducible
        int q;
        double r = reduce(a, q), sr = sin(r), cr = cos(r);
        const double sn[4] = {sr, cr, -sr, -cr}, cs[4] = {cr, -sr, -cr, sr};
        double sx = sn[q], cx = cs[q];
        switch (which) {
        case 0: wr(0, from_d(sx)); approx(0); break;
        case 1: wr(0, from_d(cx)); approx(0); break;
        case 2: wr(0, from_d(sx)); push(from_d(cx)); approx(0); approx(1); break;
        default: wr(0, from_d(sx / cx)); push(ONE); approx(1); break;
        }
    }

    void run_mem();
    void run_reg();
};

DenormUnlessInvalid::~DenormUnlessInvalid()
{
    if (dn && !((x.exc & ~exc0) & (SW_IE | SW_ZE))) x.exc |= SW_DE;  // #IA and #Z take precedence
}

void X87::run_mem()
{
    const Insn &in = e.in;
    const unsigned op = in.op & 7, reg = in.reg;
    const uint32_t a = e.ea();
    switch (op) {
    case 0: { uint32_t m = e.rd(a, 4); if (!e.faulted()) arith_st0(reg, empty(0) ? INDEF : from_f32(m)); return; }
    case 4: { uint64_t m = rd64(a); if (!e.faulted()) arith_st0(reg, empty(0) ? INDEF : from_f64(m)); return; }
    case 2: { uint32_t m = e.rd(a, 4); if (!e.faulted()) arith_st0(reg, from_int((int32_t)m)); return; }
    case 6: { uint32_t m = e.rd(a, 2); if (!e.faulted()) arith_st0(reg, from_int((int16_t)m)); return; }
    case 1:
        switch (reg) {
        case 0: { uint32_t m = e.rd(a, 4); if (!e.faulted()) { c1 = 0; push(push_ok() ? load_conv(from_f32(m)) : INDEF); } return; }
        case 2: case 3: {
            F80 x;
            uint32_t v = rd(0, x) ? to_f32(x) : 0xFFC00000u;
            e.wr(a, 4, v);
            if (reg == 3) pop();
            return;
        }
        case 4: load_env(a); return;
        case 5: {
            uint32_t v = e.rd(a, 2);
            if (e.faulted()) return;
            f.cw = (uint16_t)((v & 0x1F3F) | 0x40);
            if (f.sw & ~f.cw & 0x3F) f.sw |= SW_ES | SW_B;
            else f.sw &= (uint16_t)~(SW_ES | SW_B);
            return;
        }
        case 6: store_env(a); if (!e.faulted()) f.cw |= 0x3F; return;
        case 7: e.wr(a, 2, f.cw); return;
        }
        break;
    case 3:
        switch (reg) {
        case 0: { F80 v = from_int((int32_t)e.rd(a, 4)); if (!e.faulted()) { c1 = 0; push(v); } return; }
        case 2: case 3: {
            F80 x;
            uint32_t v = rd(0, x) ? (uint32_t)to_int(x, 4) : 0x80000000u;
            e.wr(a, 4, v);
            if (reg == 3) pop();
            return;
        }
        case 5: { F80 v = rd80(a); if (!e.faulted()) { c1 = 0; push(v); } return; }
        case 7: { F80 x; rd(0, x); if (!stack_fault) c1 = 0; wr80(a, x); pop(); return; }
        }
        break;
    case 5:
        switch (reg) {
        case 0: { uint64_t m = rd64(a); if (!e.faulted()) { c1 = 0; push(push_ok() ? load_conv(from_f64(m)) : INDEF); } return; }
        case 2: case 3: {
            F80 x;
            uint64_t v = rd(0, x) ? to_f64(x) : 0xFFF8000000000000ull;
            wr64(a, v);
            if (reg == 3) pop();
            return;
        }
        case 4: {  // frstor
            load_env(a);
            for (unsigned i = 0; i < 8 && !e.faulted(); i++) f.st[phys(i)] = rd80(a + 28 + 10 * i);
            return;
        }
        case 6: {  // fnsave
            store_env(a);
            for (unsigned i = 0; i < 8; i++) wr80(a + 28 + 10 * i, f.st[phys(i)]);
            if (e.faulted()) return;
            f.cw = 0x037F; f.sw = 0; f.top = 0; f.empty = 0xFF;
            f.fip = f.fdp = 0; f.fop = f.fcs = f.fds = 0;
            return;
        }
        case 7: e.wr(a, 2, sw_full()); return;
        }
        break;
    case 7:
        switch (reg) {
        case 0: { F80 v = from_int((int16_t)e.rd(a, 2)); if (!e.faulted()) { c1 = 0; push(v); } return; }
        case 2: case 3: {
            F80 x;
            uint32_t v = rd(0, x) ? (uint32_t)to_int(x, 2) : 0x8000u;
            e.wr(a, 2, v);
            if (reg == 3) pop();
            return;
        }
        case 4: bcd_load(a); if (!e.faulted() && !stack_fault) c1 = 0; return;
        case 5: { F80 v = from_int((int64_t)rd64(a)); if (!e.faulted()) { c1 = 0; push(v); } return; }
        case 6: bcd_store(a); return;
        case 7: {
            F80 x;
            uint64_t v = rd(0, x) ? to_int(x, 8) : 0x8000000000000000ull;
            wr64(a, v);
            pop();
            return;
        }
        }
        break;
    }
    e.fault(Fault::UD);  // FISTTP (SSE3) and reserved encodings
}

void X87::run_reg()
{
    const Insn &in = e.in;
    const unsigned op = in.op & 7, reg = in.reg, i = in.rm;
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};  // DC/DE: st(i) op st0 encodings swap sub/subr, div/divr
    switch (op) {
    case 0:
        if (reg == 2 || reg == 3) com_reg(i, false, reg == 3, false);
        else arith_reg(reg, 0, i, false);
        return;
    case 4:
        if (reg == 2 || reg == 3) com_reg(i, false, reg == 3, false);
        else arith_reg(swap_k[reg], i, 0, false);
        return;
    case 6:
        if (reg == 2) { com_reg(i, false, 1, false); return; }
        if (reg == 3) { if (i == 1) { com_reg(1, false, 2, false); return; } break; }
        arith_reg(swap_k[reg], i, 0, true);
        return;
    case 1:
        switch (reg) {
        case 0: { F80 v; rd(i, v); if (!stack_fault) c1 = 0; push(v); return; }
        case 1: {  // fxch
            F80 a, b;
            bool ea = !rd(0, a), eb = !rd(i, b);
            if (ea) a = INDEF;
            if (eb) b = INDEF;
            wr(0, b);
            wr(i, a);
            if (!stack_fault) c1 = 0;
            return;
        }
        case 2: if (i == 0) return; break;  // fnop
        case 3: { F80 v; rd(0, v); wr(i, v); pop(); return; }  // fstp1 (alias)
        case 4: {
            F80 a;
            if (i == 0 || i == 1) {  // fchs / fabs
                if (!rd(0, a)) { wr(0, INDEF); return; }
                a.se = i == 0 ? (uint16_t)(a.se ^ 0x8000) : (uint16_t)(a.se & 0x7FFF);
                wr(0, a);
                c1 = 0;
                return;
            }
            if (i == 4) {  // ftst
                uint16_t cc = rd(0, a) ? compare(a, F80{0, 0}, false) : (uint16_t)(SW_C3 | SW_C2 | SW_C0);
                set_cc(cc);
                if (!stack_fault) c1 = 0;
                return;
            }
            if (i == 5) {  // fxam (no exceptions, even when empty)
                F80 x = st(0);
                uint16_t cc;
                if (empty(0)) cc = SW_C3 | SW_C0;
                else if (f_unsup(x)) cc = 0;
                else if (f_nan(x)) cc = SW_C0;
                else if (f_inf(x)) cc = SW_C2 | SW_C0;
                else if (f_zero(x)) cc = SW_C3;
                else if (f_denorm(x)) cc = SW_C3 | SW_C2;
                else cc = SW_C2;
                set_cc(cc);
                c1 = fsign(x);
                return;
            }
            break;
        }
        case 5: {
            if (i == 7) break;
            static const uint16_t se[7] = {0x3FFF, 0x4000, 0x3FFF, 0x4000, 0x3FFD, 0x3FFE, 0};
            static const uint64_t near_[7] = {0x8000000000000000ull, 0xD49A784BCD1B8AFEull, 0xB8AA3B295C17F0BCull,
                                              0xC90FDAA22168C235ull, 0x9A209A84FBCFF799ull, 0xB17217F7D1CF79ACull, 0};
            static const uint64_t down[7] = {0x8000000000000000ull, 0xD49A784BCD1B8AFEull, 0xB8AA3B295C17F0BBull,
                                             0xC90FDAA22168C234ull, 0x9A209A84FBCFF798ull, 0xB17217F7D1CF79ABull, 0};
            static const uint64_t up[7] = {0x8000000000000000ull, 0xD49A784BCD1B8AFFull, 0xB8AA3B295C17F0BCull,
                                           0xC90FDAA22168C235ull, 0x9A209A84FBCFF799ull, 0xB17217F7D1CF79ACull, 0};
            unsigned rc = (f.cw >> 10) & 3;
            uint64_t s = rc == 0 ? near_[i] : rc == 2 ? up[i] : down[i];
            c1 = 0;
            push(F80{s, se[i]});
            return;
        }
        case 6:
            switch (i) {
            case 0: {  // f2xm1
                F80 a;
                if (!rd(0, a)) { wr(0, INDEF); return; }
                c1 = 0;
                if (screen1(a) || f_zero(a)) return;
                if (f_inf(a)) { wr(0, fsign(a) ? f_neg(ONE) : a); return; }
                double x = to_d(a);
                if (fabs(x) > 1.0) c.undef_st |= 1;  // F2XM1 is defined for -1 <= x <= 1 only
                wr(0, from_d(expm1(x * 0.69314718055994530942)));
                exc |= SW_PE;
                approx(0);
                return;
            }
            case 1: case 3: {  // fyl2x / fpatan: st1 = f(st1, st0), pop
                F80 a, b;
                bool ok = rd(0, a);
                ok = rd(1, b) && ok;
                c1 = 0;
                if (!ok) { wr(1, INDEF); pop(); return; }
                if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return; }
                if (f_nan(a) || f_nan(b)) { sf_begin(false); wr(1, FX(extF80_add(SF(a), SF(b)))); sf_end(); pop(); return; }
                DenormUnlessInvalid dg{*this, f_denorm(a) || f_denorm(b), exc};
                double r;
                if (i == 1) {
                    const F80 inf_pos{1ull << 63, 0x7FFF}, inf_neg{1ull << 63, 0xFFFF};
                    auto done = [&](F80 v, uint16_t ex) { exc |= ex; wr(1, v); pop(); };
                    if (fsign(a) && !f_zero(a)) { done(INDEF, SW_IE); return; }  // log of a negative number
                    if (f_zero(a)) {                                             // log2(0) = -inf
                        if (f_zero(b)) { done(INDEF, SW_IE); return; }
                        done(fsign(b) ? inf_pos : inf_neg, f_inf(b) ? 0 : SW_ZE);
                        return;
                    }
                    bool one = a.se == 0x3FFF && a.sig == 1ull << 63;
                    if (f_inf(a)) {                                              // log2(inf) = +inf
                        if (f_zero(b)) { done(INDEF, SW_IE); return; }
                        done(fsign(b) ? inf_neg : inf_pos, 0);
                        return;
                    }
                    if (f_inf(b)) {
                        if (one) { done(INDEF, SW_IE); return; }                 // inf * 0
                        bool neg = fsign(b) != (fexp(a) < 0x3FFF);              // sign of log2(x) is - for x < 1
                        done(neg ? inf_neg : inf_pos, 0);
                        return;
                    }
                    if (one || f_zero(b)) {                                      // exact zero result
                        bool neg = fsign(b) != (fexp(a) < 0x3FFF);
                        done(F80{0, (uint16_t)(neg ? 0x8000 : 0)}, 0);
                        return;
                    }
                    int ea, eb;
                    double ma = split(a, ea), mb = split(b, eb);
                    wr(1, from_d_scaled(mb * ((double)ea + log2(ma)), eb));
                } else {
                    int ea, eb;
                    double ma = split(a, ea), mb = split(b, eb);
                    int top = ea > eb ? ea : eb;
                    r = atan2(f_zero(b) ? (fsign(b) ? -0.0 : 0.0) : f_inf(b) ? mb * INFINITY : ldexp(mb, eb - top),
                              f_zero(a) ? (fsign(a) ? -0.0 : 0.0) : f_inf(a) ? ma * INFINITY : ldexp(ma, ea - top));
                    wr(1, from_d(r));
                }
                exc |= SW_PE;
                pop();
                approx(0);
                return;
            }
            case 2: trig(3); return;
            case 4: fxtract(); return;
            case 5: fprem(true); return;
            case 6: f.top = (f.top - 1) & 7; c1 = 0; return;
            case 7: f.top = (f.top + 1) & 7; c1 = 0; return;
            }
            break;
        case 7:
            switch (i) {
            case 0: fprem(false); return;
            case 1: {  // fyl2xp1
                F80 a, b;
                bool ok = rd(0, a);
                ok = rd(1, b) && ok;
                c1 = 0;
                if (!ok) { wr(1, INDEF); pop(); return; }
                if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return; }
                if (f_nan(a) || f_nan(b)) { sf_begin(false); wr(1, FX(extF80_add(SF(a), SF(b)))); sf_end(); pop(); return; }
                DenormUnlessInvalid dg{*this, f_denorm(a) || f_denorm(b), exc};
                if (f_inf(a) && fsign(a)) { exc |= SW_IE; wr(1, INDEF); pop(); return; }
                if (f_zero(a)) {  // log2(1 + 0) = 0
                    if (f_inf(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return; }
                    wr(1, F80{0, (uint16_t)((a.se ^ b.se) & 0x8000)});
                    pop();
                    return;
                }
                if (f_inf(a) && f_zero(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return; }
                if (f_inf(b) || f_inf(a)) {
                    bool neg = fsign(a) != fsign(b);
                    wr(1, F80{1ull << 63, (uint16_t)(neg ? 0xFFFF : 0x7FFF)});
                    pop();
                    return;
                }
                if (fabs(to_d(a)) >= 0.29289321881345247560) c.undef_st |= 1;  // |x| < 1 - sqrt(2)/2 only
                int ea, eb;
                double ma = split(a, ea), mb = split(b, eb);
                if (ea < -60) wr(1, from_d_scaled(mb * ma * 1.44269504088896340736, ea + eb));  // log2(1+x) = x/ln2
                else wr(1, from_d_scaled(mb * log1p(to_d(a)) * 1.44269504088896340736, eb));
                exc |= SW_PE;
                pop();
                approx(0);
                return;
            }
            case 2: {  // fsqrt
                F80 a;
                if (!rd(0, a)) { wr(0, INDEF); return; }
                set_c1_round(false);
                if (f_unsup(a)) { exc |= SW_IE; wr(0, INDEF); return; }
                if (f_denorm(a) && !fsign(a)) exc |= SW_DE;
                extFloat80_t A = SF(a);
                wr(0, rounded([&] { return extF80_sqrt(A); }, true));
                return;
            }
            case 3: trig(2); return;
            case 4: {  // frndint
                F80 a;
                if (!rd(0, a)) { wr(0, INDEF); return; }
                set_c1_round(false);
                if (f_unsup(a)) { exc |= SW_IE; wr(0, INDEF); return; }
                if (f_denorm(a)) exc |= SW_DE;
                uint8_t rm = k_rm[(f.cw >> 10) & 3];
                softfloat_exceptionFlags = 0;
                F80 r = FX(extF80_roundToInt(SF(a), rm, true));
                uint8_t fl = sf_end();
                bool up = (fl & softfloat_flag_inexact) && mag_gt(r, FX(extF80_roundToInt(SF(a), softfloat_round_minMag, false)));
                set_c1_round(up);
                wr(0, r);
                return;
            }
            case 5: fscale(); return;
            case 6: trig(0); return;
            case 7: trig(1); return;
            }
            break;
        }
        break;
    case 2:
        if (reg < 4) {  // fcmovb / fcmove / fcmovbe / fcmovu
            bool cond = reg == 0 ? (c.eflags & F_CF) : reg == 1 ? (c.eflags & F_ZF)
                      : reg == 2 ? (c.eflags & (F_CF | F_ZF)) : (c.eflags & F_PF);
            F80 v, d;
            bool ok = rd(0, d);
            ok = rd(i, v) && ok;
            if (!ok) wr(0, INDEF);
            else if (cond) wr(0, v);
            return;
        }
        if (reg == 5 && i == 1) { com_reg(1, true, 2, false); return; }  // fucompp
        break;
    case 3:
        if (reg < 4) {  // fcmovnb / fcmovne / fcmovnbe / fcmovnu
            bool cond = reg == 0 ? !(c.eflags & F_CF) : reg == 1 ? !(c.eflags & F_ZF)
                      : reg == 2 ? !(c.eflags & (F_CF | F_ZF)) : !(c.eflags & F_PF);
            F80 v, d;
            bool ok = rd(0, d);
            ok = rd(i, v) && ok;
            if (!ok) wr(0, INDEF);
            else if (cond) wr(0, v);
            return;
        }
        if (reg == 4) {
            if (i == 2) { f.sw &= (uint16_t)~0x80FFu; return; }  // fnclex
            if (i == 3) {  // fninit
                f.cw = 0x037F; f.sw = 0; f.top = 0; f.empty = 0xFF;
                f.fip = f.fdp = 0; f.fop = f.fcs = f.fds = 0;
                return;
            }
            if (i == 0 || i == 1 || i == 4) return;  // feni / fdisi / fsetpm: no-ops since the 387
            break;
        }
        if (reg == 5) { com_reg(i, true, 0, true); return; }  // fucomi
        if (reg == 6) { com_reg(i, false, 0, true); return; }  // fcomi
        break;
    case 5:
        switch (reg) {
        case 0: f.empty |= (uint8_t)(1u << phys(i)); c1 = 0; return;  // ffree
        case 1: { F80 a, b; if (!rd(0, a)) a = INDEF; if (!rd(i, b)) b = INDEF; wr(0, b); wr(i, a); if (!stack_fault) c1 = 0; return; }
        case 2: case 3: { F80 v; rd(0, v); wr(i, v); if (!stack_fault) c1 = 0; if (reg == 3) pop(); return; }
        case 4: com_reg(i, true, 0, false); return;
        case 5: com_reg(i, true, 1, false); return;
        }
        break;
    case 7:
        switch (reg) {
        case 0: f.empty |= (uint8_t)(1u << phys(i)); pop(); return;  // ffreep
        case 1: { F80 a, b; if (!rd(0, a)) a = INDEF; if (!rd(i, b)) b = INDEF; wr(0, b); wr(i, a); if (!stack_fault) c1 = 0; return; }
        case 2: case 3: { F80 v; rd(0, v); wr(i, v); pop(); return; }
        case 4: if (i == 0) { e.set(2, EAX, sw_full()); return; } break;  // fnstsw ax
        case 5: com_reg(i, true, 1, true); return;   // fucomip
        case 6: com_reg(i, false, 1, true); return;  // fcomip
        }
        break;
    }
    e.fault(Fault::UD);
}

}  // namespace

void Exec::x87()
{
    Fpu save = c.fpu;
    X87 x(*this);
    if (in.mod != 3) x.run_mem();
    else x.run_reg();
    if (faulted()) { c.fpu = save; return; }
    Fpu &f = c.fpu;
    f.sw |= x.exc;
    if (x.c1 >= 0) f.sw = (uint16_t)((f.sw & ~SW_C1) | (x.c1 ? SW_C1 : 0));
    if (f.sw & ~f.cw & 0x3F) f.sw |= SW_ES | SW_B;
    // last-instruction pointers (not for control instructions)
    const unsigned op = in.op & 7;
    bool control = (op == 1 && in.mod != 3 && in.reg >= 4) || (op == 5 && in.mod != 3 && (in.reg == 4 || in.reg == 6 || in.reg == 7)) ||
                   (op == 3 && in.mod == 3 && in.reg == 4) || (op == 7 && in.mod == 3 && in.reg == 4);
    if (!control) {
        f.fop = (uint16_t)((op << 8) | (in.mod << 6) | (in.reg << 3) | in.rm);
        f.fip = c.eip;
        f.fcs = c.sel[CS];
        if (in.mod != 3) { f.fdp = offset(); f.fds = c.sel[data_seg()]; }
    }
}

}  // namespace detail

void fxsave_image(const Cpu &c, uint8_t *o)
{
    const Fpu &f = c.fpu;
    memset(o, 0, 512);
    st16(o + 0, f.cw);
    st16(o + 2, (uint16_t)((f.sw & ~0x3800u) | ((f.top & 7u) << 11)));
    o[4] = (uint8_t)~f.empty;
    st16(o + 6, f.fop);
    st32(o + 8, f.fip);
    st16(o + 12, f.fcs);
    st32(o + 16, f.fdp);
    st16(o + 20, f.fds);
    st32(o + 24, c.mxcsr);
    st32(o + 28, 0xFFBF);  // MXCSR_MASK: Pentium III, no DAZ
    for (unsigned i = 0; i < 8; i++) {
        const F80 &x = f.st[(f.top + i) & 7];
        st32(o + 32 + 16 * i, (uint32_t)x.sig);
        st32(o + 36 + 16 * i, (uint32_t)(x.sig >> 32));
        st16(o + 40 + 16 * i, x.se);
    }
    for (unsigned r = 0; r < 8; r++)
        for (unsigned l = 0; l < 4; l++) st32(o + 160 + 16 * r + 4 * l, c.xmm[r][l]);
}

void fxrstor_image(Cpu &c, const uint8_t *in)
{
    Fpu &f = c.fpu;
    f.cw = ld16(in + 0);
    uint16_t sw = ld16(in + 2);
    f.sw = (uint16_t)(sw & ~0x3800u);
    f.top = (uint8_t)((sw >> 11) & 7);
    f.empty = (uint8_t)~in[4];
    f.fop = ld16(in + 6);
    f.fip = ld32(in + 8);
    f.fcs = ld16(in + 12);
    f.fdp = ld32(in + 16);
    f.fds = ld16(in + 20);
    c.mxcsr = ld32(in + 24);
    for (unsigned i = 0; i < 8; i++) {
        F80 &x = f.st[(f.top + i) & 7];
        x.sig = ld32(in + 32 + 16 * i) | (uint64_t)ld32(in + 36 + 16 * i) << 32;
        x.se = ld16(in + 40 + 16 * i);
    }
    for (unsigned r = 0; r < 8; r++)
        for (unsigned l = 0; l < 4; l++) c.xmm[r][l] = ld32(in + 160 + 16 * r + 4 * l);
}

}  // namespace x86
