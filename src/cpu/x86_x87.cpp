// x87 FPU instructions in the interpreter: the opcode dispatch (memory forms, register forms) over the x87 model
// (x86_x87_model.h: exact 80-bit arithmetic through SoftFloat; transcendentals through host doubles, flagged as
// approximate in cpu.approx_st so tests compare them with a tolerance), the status / last-instruction updates after
// each instruction, and the FXSAVE / FXRSTOR images.
#include "cpu/x86_x87_model.h"

namespace x86 {
namespace detail {
namespace {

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


// D9 register forms C0-EF: fld st(i), fxch, fnop, fstp1, the sign / test / examine group (E0-E5), the constants
// (E8-EE). false: an undefined encoding (#UD)
bool X87::run_reg_d9(unsigned reg, unsigned i)
{
    switch (reg) {
    case 0: { F80 v; rd(i, v); if (!stack_fault) c1 = 0; push(v); return true; }
    case 1: {  // fxch
        F80 a, b;
        bool ea = !rd(0, a), eb = !rd(i, b);
        if (ea) a = INDEF;
        if (eb) b = INDEF;
        wr(0, b);
        wr(i, a);
        if (!stack_fault) c1 = 0;
        return true;
    }
    case 2: if (i == 0) return true; break;  // fnop
    case 3: { F80 v; rd(0, v); wr(i, v); pop(); return true; }  // fstp1 (alias)
    case 4: {
        F80 a;
        if (i == 0 || i == 1) {  // fchs / fabs
            if (!rd(0, a)) { wr(0, INDEF); return true; }
            a.se = i == 0 ? (uint16_t)(a.se ^ 0x8000) : (uint16_t)(a.se & 0x7FFF);
            wr(0, a);
            c1 = 0;
            return true;
        }
        if (i == 4) {  // ftst
            uint16_t cc = rd(0, a) ? compare(a, F80{0, 0}, false) : (uint16_t)(SW_C3 | SW_C2 | SW_C0);
            set_cc(cc);
            if (!stack_fault) c1 = 0;
            return true;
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
            return true;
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
        return true;
    }
    }
    return false;
}

// D9 F0-F7: f2xm1, fyl2x, fptan, fpatan, fxtract, fprem1, fdecstp, fincstp
bool X87::run_reg_d9_math1(unsigned i)
{
    switch (i) {
    case 0: {  // f2xm1
        F80 a;
        if (!rd(0, a)) { wr(0, INDEF); return true; }
        c1 = 0;
        if (screen1(a) || f_zero(a)) return true;
        if (f_inf(a)) { wr(0, fsign(a) ? f_neg(ONE) : a); return true; }
        double x = to_d(a);
        if (fabs(x) > 1.0) c.undef_st |= 1;  // F2XM1 is defined for -1 <= x <= 1 only
        wr(0, from_d(expm1(x * 0.69314718055994530942)));
        exc |= SW_PE;
        approx(0);
        return true;
    }
    case 1: case 3: {  // fyl2x / fpatan: st1 = f(st1, st0), pop
        F80 a, b;
        bool ok = rd(0, a);
        ok = rd(1, b) && ok;
        c1 = 0;
        if (!ok) { wr(1, INDEF); pop(); return true; }
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return true; }
        if (f_nan(a) || f_nan(b)) { sf_begin(false); wr(1, FX(extF80_add(SF(a), SF(b)))); sf_end(); pop(); return true; }
        DenormUnlessInvalid dg{*this, f_denorm(a) || f_denorm(b), exc};
        double r;
        if (i == 1) {
            const F80 inf_pos{1ull << 63, 0x7FFF}, inf_neg{1ull << 63, 0xFFFF};
            auto done = [&](F80 v, uint16_t ex) { exc |= ex; wr(1, v); pop(); };
            if (fsign(a) && !f_zero(a)) { done(INDEF, SW_IE); return true; }  // log of a negative number
            if (f_zero(a)) {                                             // log2(0) = -inf
                if (f_zero(b)) { done(INDEF, SW_IE); return true; }
                done(fsign(b) ? inf_pos : inf_neg, f_inf(b) ? 0 : SW_ZE);
                return true;
            }
            bool one = a.se == 0x3FFF && a.sig == 1ull << 63;
            if (f_inf(a)) {                                              // log2(inf) = +inf
                if (f_zero(b)) { done(INDEF, SW_IE); return true; }
                done(fsign(b) ? inf_neg : inf_pos, 0);
                return true;
            }
            if (f_inf(b)) {
                if (one) { done(INDEF, SW_IE); return true; }                 // inf * 0
                bool neg = fsign(b) != (fexp(a) < 0x3FFF);              // sign of log2(x) is - for x < 1
                done(neg ? inf_neg : inf_pos, 0);
                return true;
            }
            if (one || f_zero(b)) {                                      // exact zero result
                bool neg = fsign(b) != (fexp(a) < 0x3FFF);
                done(F80{0, (uint16_t)(neg ? 0x8000 : 0)}, 0);
                return true;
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
        return true;
    }
    case 2: trig(3); return true;
    case 4: fxtract(); return true;
    case 5: fprem(true); return true;
    case 6: f.top = (f.top - 1) & 7; c1 = 0; return true;
    case 7: f.top = (f.top + 1) & 7; c1 = 0; return true;
    }
    return false;
}

// D9 F8-FF: fprem, fyl2xp1, fsqrt, fsincos, frndint, fscale, fsin, fcos
bool X87::run_reg_d9_math2(unsigned i)
{
    switch (i) {
    case 0: fprem(false); return true;
    case 1: {  // fyl2xp1
        F80 a, b;
        bool ok = rd(0, a);
        ok = rd(1, b) && ok;
        c1 = 0;
        if (!ok) { wr(1, INDEF); pop(); return true; }
        if (f_unsup(a) || f_unsup(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return true; }
        if (f_nan(a) || f_nan(b)) { sf_begin(false); wr(1, FX(extF80_add(SF(a), SF(b)))); sf_end(); pop(); return true; }
        DenormUnlessInvalid dg{*this, f_denorm(a) || f_denorm(b), exc};
        if (f_inf(a) && fsign(a)) { exc |= SW_IE; wr(1, INDEF); pop(); return true; }
        if (f_zero(a)) {  // log2(1 + 0) = 0
            if (f_inf(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return true; }
            wr(1, F80{0, (uint16_t)((a.se ^ b.se) & 0x8000)});
            pop();
            return true;
        }
        if (f_inf(a) && f_zero(b)) { exc |= SW_IE; wr(1, INDEF); pop(); return true; }
        if (f_inf(b) || f_inf(a)) {
            bool neg = fsign(a) != fsign(b);
            wr(1, F80{1ull << 63, (uint16_t)(neg ? 0xFFFF : 0x7FFF)});
            pop();
            return true;
        }
        if (fabs(to_d(a)) >= 0.29289321881345247560) c.undef_st |= 1;  // |x| < 1 - sqrt(2)/2 only
        int ea, eb;
        double ma = split(a, ea), mb = split(b, eb);
        if (ea < -60) wr(1, from_d_scaled(mb * ma * 1.44269504088896340736, ea + eb));  // log2(1+x) = x/ln2
        else wr(1, from_d_scaled(mb * log1p(to_d(a)) * 1.44269504088896340736, eb));
        exc |= SW_PE;
        pop();
        approx(0);
        return true;
    }
    case 2: {  // fsqrt
        F80 a;
        if (!rd(0, a)) { wr(0, INDEF); return true; }
        set_c1_round(false);
        if (f_unsup(a)) { exc |= SW_IE; wr(0, INDEF); return true; }
        if (f_denorm(a) && !fsign(a)) exc |= SW_DE;
        extFloat80_t A = SF(a);
        wr(0, rounded([&] { return extF80_sqrt(A); }, true));
        return true;
    }
    case 3: trig(2); return true;
    case 4: {  // frndint
        F80 a;
        if (!rd(0, a)) { wr(0, INDEF); return true; }
        set_c1_round(false);
        if (f_unsup(a)) { exc |= SW_IE; wr(0, INDEF); return true; }
        if (f_denorm(a)) exc |= SW_DE;
        uint8_t rm = k_rm[(f.cw >> 10) & 3];
        softfloat_exceptionFlags = 0;
        F80 r = FX(extF80_roundToInt(SF(a), rm, true));
        uint8_t fl = sf_end();
        bool up = (fl & softfloat_flag_inexact) && mag_gt(r, FX(extF80_roundToInt(SF(a), softfloat_round_minMag, false)));
        set_c1_round(up);
        wr(0, r);
        return true;
    }
    case 5: fscale(); return true;
    case 6: trig(0); return true;
    case 7: trig(1); return true;
    }
    return false;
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
        if (reg == 6 ? run_reg_d9_math1(i) : reg == 7 ? run_reg_d9_math2(i) : run_reg_d9(reg, i)) return;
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
