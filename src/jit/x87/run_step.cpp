// Compiler: one instruction of an x87 run (x87_run_step): the model (stack slots, FPRs, value ranges) and, when
// emitted, its guards and operand accesses. The forms and the lean plan: x87/run_plan.cpp; entering and leaving
// runs: x87/comp_run.cpp
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>

#include "common/log.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/compiler.h"
#include "jit/emit_exits.h"
#include "jit/emit_flags.h"
#include "jit/emit_mem.h"
#include "jit/helpers.h"
#include "jit/jit_prof.h"
#include "jit/x87/fast.h"
#include "jit/x87/run_forms.h"

#include <cmath>

namespace x86 {
namespace jit {
// 0.5 for the square root's Newton steps (x87/fast.cpp sqrt_exact)
alignas(8) static const double g_div_k[1] = {0.5};
alignas(8) static const double g_rnd_k[2] = {0x1p52, 1.0};  // frndint
// doubles the coverage forms use: 2^52 + 2^31 (signed int32 -> double), 2^52 (unsigned), 2^32, the FIST range limits
alignas(8) static const uint32_t g_cover_k[] = {0x43300000, 0x80000000, 0x43300000, 0, 0x41F00000, 0,
                                                0x40DFFFC0, 0, 0x41DFFFFF, 0xFFC00000};

// one instruction of a run: the model always, code when rc (the guards branch to this instruction's bail bi).
// The form emitters return false when the instruction cannot join the run (what the model knows of the stack).
// Value ranges decide which guards are needed; errors go straight into ferr; PE adds err * err in one fmadd when
// that cannot underflow; operands through fastmem or a hoisted base check.
struct X87Step {
    Compiler &c;
    X87Model &m;
    X87RunCold *rc;
    const Compiler::Item &it;
    const Insn &in;
    size_t idx, bi;
    int kind;
    unsigned k;  // the form's operation (arith: 0 add, 1 mul, 4 dst - src, 5 src - dst, 6 / 7 the divisions; compares: pops)
    bool pop;
    bool fm = false;       // the operand is accessed through fastmem: each access is a fault site
    bool lean_c1 = false;  // this instruction left C1's value in c1v (else c1v is cleared after it)

    X87Step(Compiler &c, X87Model &m, X87RunCold *rc, const Compiler::Item &it, size_t idx, size_t bi, int kind,
            unsigned k, bool pop)
        : c(c), m(m), rc(rc), it(it), in(it.in), idx(idx), bi(bi), kind(kind), k(k), pop(pop) {}

    // the cold code: a branch to this instruction's bail, a small-value fixup (its branch, then where it returns)
    void bail_br(uint32_t *p) { rc->bails[bi].br.push_back(p); }
    void small(uint32_t *p, int sk, u32 v, u32 a, u32 b) { rc->smalls.push_back({p, nullptr, sk, v, a, b, bi}); }
    void small_back() { rc->smalls.back().back = here(); }
    // the value ranges of FPRs
    Iv iv(int reg) { const unsigned i = (unsigned)reg - m.base; return {m.lo[i], m.hi[i], m.q[i]}; }
    void set_iv(int reg, Iv v)
    {
        const unsigned i = (unsigned)reg - m.base;
        auto cl = [](int x) { return (int16_t)(x < -30000 ? -30000 : x > 30000 ? 30000 : x); };
        m.lo[i] = cl(v.lo), m.hi[i] = cl(v.hi), m.q[i] = cl(v.q);
    }
    // PE: fsum += |ferr| (qerr: ferr is a multiple of 2^qerr; err * err >= 2^-1074 when nonzero)
    void pe_add(int qerr)
    {
        if (qerr >= -537) ppc_fmaddx(m.fsum(), m.ferr(), m.fsum(), m.ferr(), 0);
        else {
            ppc_fabsx(9, m.ferr(), 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
        }
    }
    u32 mx = R12;  // after mem_at: the register with the operand's RAM offset (a load's address itself: Jit::fm_direct)
    // mx = the RAM offset of the operand (T0 = its address); true: fastmem, each access is a fault site (site())
    bool mem_at(unsigned len, bool store)
    {
        c.ea(in);
        c.ea_hoist = false;
        mx = R12;
        if (c.fastmem_on()) {
            if (store) c.fm_addr(R12, T0);  // the window offset, as the integer fastmem path
            else mx = c.fm_index(T0);
            if (store) {  // a page with JIT code: the exact path (it invalidates)
                c.fm_page();
                ppc_lbzx(R0, RPAGES, R0);
                ppc_cmpi(7, R0, 0, 0);
                bail_br(bc_fwd(BO_FALSE, 4 * 7 + CR_EQ));
                if (c.j.code_protect()) {  // W5: RAM only (then onto the heap mapping); the rest takes the exact path
                    ppc_rlwinmx(R0, R12, 0, 0, 31 - c.ram_bits, 1);
                    bail_br(bc_fwd(BO_FALSE, CR_EQ));
                    c.heap_shift();
                }
            }
            return true;
        }
        if (!store && idx < c.x87_hoist.size() && c.x87_hoist[idx]) {
            if (c.x87_hoist[idx] == 2) {  // the group's one check: [base + lo, + span) is plain RAM
                c.j.stats.x87_hoist_groups++;
                addi32(T1, c.HR((unsigned)in.base), c.x87_hlo[idx]);
                c.fast_range(T1, c.x87_hspan[idx], false, rc->bails[bi].br);
            }
            rlwinm(R12, T0, 0, 32 - c.ram_bits, 31);
            return false;
        }
        c.fast_range(T0, len, store, rc->bails[bi].br);
        return false;
    }
    void site()
    {
        if (!fm) return;
        rc->bails[bi].sites.push_back(here());
        if (mx != R12) c.direct_site(here());
    }
    // the model: reads (a slot still in memory is loaded by the prologue), pushes, pops, writes
    int read(unsigned i)
    {
        const unsigned r = m.slot(i);
        if (m.state[r] >= 2) return -1;
        if (m.state[r] == 0) {
            if (rc) return -1;  // the dry run saw every load: cannot happen
            const int n = m.alloc();
            if (n < 0) return -1;
            m.need_full |= (uint8_t)(1u << r), m.load |= (uint8_t)(1u << r);
            m.state[r] = 1, m.fpr[r] = (uint8_t)n;
            set_iv(n, IV_ANY);
        }
        return m.fpr[r];
    }
    bool can_push() { return m.state[(m.vt - 1) & 7] != 1; }
    void push(int n)
    {
        const unsigned r = (m.vt - 1) & 7;
        if (m.state[r] == 0) m.need_empty |= (uint8_t)(1u << r);
        if (m.state[r] == 3) m.release(m.fpr[r]);
        m.state[r] = 1, m.fpr[r] = (uint8_t)n, m.vt = r;
    }
    void do_pop()
    {
        const unsigned r = m.vt;
        m.state[r] = m.state[r] == 1 ? 3 : 2, m.vt = (m.vt + 1) & 7;
    }
    bool write(unsigned i, int n)
    {
        const unsigned r = m.slot(i);
        if (m.state[r] >= 2) return false;
        if (m.state[r] == 0) m.need_full |= (uint8_t)(1u << r);
        else m.release(m.fpr[r]);
        m.state[r] = 1, m.fpr[r] = (uint8_t)n;
        return true;
    }
    // an m32 / m64 operand into FPR fr: plain RAM, not NaN / infinity / denormal (zero is fine)
    void load_mem(unsigned len, u32 fr)
    {
        fm = mem_at(len, false);
        if (len == 4) {
            site();
            ppc_lwbrx(R8, RRAM, mx);
            // exponent - 1 > 0xFD: zero / denormal (exp 0) or NaN / infinity (exp 0xFF); R9 in the cold code
            rlwinm(R10, R8, 9, 24, 31);
            ppc_addi(R10, R10, (u32)-1);
            ppc_cmpli(1, R10, 0xFD, 0);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_GT), 3, 0, 0, 0);
            small_back();
            ppc_stw(R8, RCTX, CTX_X87 + 88);
            ppc_lfs(fr, RCTX, CTX_X87 + 88);
        } else {
            site();
            ppc_lwbrx(R8, RRAM, mx);  // low word
            ppc_addi(R11, mx, 4);
            site();
            ppc_lwbrx(R9, RRAM, R11);
            rlwinm(R10, R9, 0, 1, 31);
            ppc_addis(R10, R10, 0xFFF0);
            rlwinm(R10, R10, 12, 21, 31);
            ppc_cmpli(1, R10, 0x7FD, 0);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_GT), 4, 0, 0, 0);
            small_back();
            ppc_stw(R9, RCTX, CTX_X87 + 88);
            ppc_stw(R8, RCTX, CTX_X87 + 92);
            ppc_lfd(fr, RCTX, CTX_X87 + 88);
        }
        c.x87_note_fdp(m);
    }
    // FPR fr = the int32 in src, exact: (2^52 + 2^31 + x) - (2^52 + 2^31)
    void i32_to_d(u32 src, u32 fr)
    {
        ppc_xoris(R9, src, 0x8000);
        li32(R10, 0x43300000);
        ppc_stw(R10, RCTX, CTX_X87 + 88);
        ppc_stw(R9, RCTX, CTX_X87 + 92);
        ppc_lfd(fr, RCTX, CTX_X87 + 88);
        li32(R11, (uint32_t)(uintptr_t)g_cover_k);
        ppc_lfd(10, R11, 0);
        ppc_fsubx(fr, fr, 10, 0);
    }
    // an m16 / m32 integer operand into FPR fr (exact: no value guards)
    void load_int(unsigned len, u32 fr)
    {
        fm = mem_at(len, false);
        site();
        if (len == 2) {
            ppc_lhbrx(R8, RRAM, mx);
            ppc_extshx(R8, R8, 0);
        } else ppc_lwbrx(R8, RRAM, mx);
        i32_to_d(R8, fr);
        c.x87_note_fdp(m);
    }
    // the memory operand of an arithmetic / compare form into FPR fr, and its range
    void load_operand(u32 fr)
    {
        switch (kind) {
        case XR_IAR32: case XR_IDIV32: case XR_ICOM32: load_int(4, fr); break;
        case XR_IAR16: case XR_IDIV16: case XR_ICOM16: load_int(2, fr); break;
        case XR_AR32: case XR_DIV32: case XR_COMM32: load_mem(4, fr); break;
        default: load_mem(8, fr); break;
        }
    }
    Iv operand_iv() const
    {
        switch (kind) {
        case XR_IAR32: case XR_IDIV32: case XR_FILD32: return {0, 31, 0};
        case XR_IAR16: case XR_IDIV16: case XR_FILD16: return {0, 15, 0};
        case XR_AR32: case XR_DIV32: return IV_M32;
        default: return IV_ANY;
        }
    }
    // the result range of a k b (kk 1 mul, 0 add, 4 sub, 5 subr), whether the guard is provably not needed, and the
    // error's quantum. Exact results stay normal doubles: mul >= 2^-1022 with an exact fmsub error (q >= -1074), add
    // a multiple of 2^q >= 2^-1022, both <= 2^1020 (TwoSum's intermediates stay finite)
    Iv plan(unsigned kk, Iv ia, Iv ib, bool &safe, int &qerr)
    {
        Iv r;
        if (kk == 1) r = {ia.lo + ib.lo, ia.hi + ib.hi, ia.q + ib.q}, qerr = ia.q + ib.q;
        else { const int qq = std::min(ia.q, ib.q); r = {qq, std::max(ia.hi, ib.hi) + 1, qq}, qerr = qq; }
        safe = r.lo >= -1022 && r.q >= -1074 && r.hi <= 1020;
        if (!safe) r = {std::max(r.lo, IV_BAND.lo), std::min(r.hi, IV_BAND.hi), std::max(r.q, IV_BAND.q)};  // the guard's band
        return r;
    }
    // n = a k b, exact-safe by the ranges (plan): the error straight into ferr, PE by pe_add
    void arith_lean(unsigned kk, u32 a, u32 b, u32 n, int qerr)
    {
        if (kk == 5) { u32 t = a; a = b; b = t; kk = 4; }
        const u32 e = m.ferr();
        if (kk == 1) {
            ppc_fmulx(n, a, b, 0);
            ppc_fmsubx(e, a, n, b, 0);  // a*b - n, exact
        } else if (kk == 0) {
            ppc_faddx(n, a, b, 0);
            ppc_fsubx(9, n, a, 0);
            ppc_fsubx(10, n, 9, 0);
            ppc_fsubx(10, a, 10, 0);
            ppc_fsubx(9, b, 9, 0);
            ppc_faddx(e, 10, 9, 0);
        } else {
            ppc_fsubx(n, a, b, 0);
            ppc_fsubx(9, n, a, 0);
            ppc_fsubx(10, n, 9, 0);
            ppc_fsubx(10, a, 10, 0);
            ppc_faddx(9, b, 9, 0);
            ppc_fsubx(e, 10, 9, 0);
        }
        pe_add(qerr);
    }
    // n = a k b with the result range guard; the error into f10, then f11 / f12 / f13 updated (after the guards)
    void arith(unsigned kk, u32 a, u32 b, u32 n)
    {
        if (kk == 5) { u32 t = a; a = b; b = t; kk = 4; }
        if (kk == 1) {
            ppc_fmulx(n, a, b, 0);
            ppc_fmsubx(10, a, n, b, 0);  // a*b - n, exact
        } else if (kk == 0) {
            ppc_faddx(n, a, b, 0);
            ppc_fsubx(9, n, a, 0);    // TwoSum: t1 = n - a
            ppc_fsubx(10, n, 9, 0);   // n - t1
            ppc_fsubx(10, a, 10, 0);  // a - (n - t1)
            ppc_fsubx(9, b, 9, 0);    // b - t1
            ppc_faddx(10, 10, 9, 0);  // the error
        } else {  // a - b = a + (-b); (-b) - t1 = -(b + t1) exactly, so nothing is negated in place
            ppc_fsubx(n, a, b, 0);
            ppc_fsubx(9, n, a, 0);
            ppc_fsubx(10, n, 9, 0);
            ppc_fsubx(10, a, 10, 0);
            ppc_faddx(9, b, 9, 0);    // b + t1
            ppc_fsubx(10, 10, 9, 0);  // the error
        }
        ppc_fabsx(9, n, 0);
        ppc_fcmpu(1, 9, 14);
        small(bc_fwd(BO_TRUE, 4 * 1 + CR_LT), kk == 1 ? 1 : 0, n, a, b);
        small_back();
        ppc_fcmpu(1, 9, 15);
        bail_br(bc_fwd(BO_FALSE, 4 * 1 + CR_LT));  // too large, or NaN
        ppc_fmrx(m.fval(), n, 0);
        ppc_fmrx(m.ferr(), 10, 0);
        ppc_fabsx(9, 10, 0);
        ppc_faddx(m.fsum(), m.fsum(), 9, 0);
    }

    // fld m32 / m64: push the operand (plain RAM, a normal double or zero)
    bool fld_mem()
    {
        if (!can_push()) return false;
        const int n = m.alloc();
        if (n < 0) return false;
        if (rc) load_mem(kind == XR_LD32 ? 4 : 8, (u32)n);
        set_iv(n, kind == XR_LD32 ? IV_M32 : IV_ANY);
        push(n);
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fadd / fmul / fsub / fsubr m32 / m64, fiadd .. fisubr m32 / m16: st0 = st0 k operand (the lean form when the ranges prove it exact-safe)
    bool fop_mem()
    {
        const int a = read(0), n = a < 0 ? -1 : m.alloc();
        if (n < 0) return false;
        bool safe;
        int qerr;
        const Iv ia = iv(a), ib = operand_iv();
        const Iv r = (k == 5) ? plan(k, ib, ia, safe, qerr) : plan(k, ia, ib, safe, qerr);
        if (rc) {
            load_operand(0);
            if (safe) arith_lean(k, (u32)a, 0, (u32)n, qerr), c.j.stats.x87_lean_ops++;
            else arith(k, (u32)a, 0, (u32)n);
        }
        set_iv(n, r);
        write(0, n);
        if (safe) m.c1v = (uint8_t)n, lean_c1 = true;
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fadd / fmul / fsub / fsubr st(i) and the ...p forms
    bool fop_reg()
    {
        const unsigned i = in.rm, dst = (in.op & 7) == 0 ? 0 : i, src = (in.op & 7) == 0 ? i : 0;
        const int a = read(dst), b = a < 0 ? -1 : read(src), n = b < 0 ? -1 : m.alloc();
        if (n < 0) return false;
        bool safe;
        int qerr;
        const Iv r = (k == 5) ? plan(k, iv(b), iv(a), safe, qerr) : plan(k, iv(a), iv(b), safe, qerr);
        if (rc) {
            if (safe) arith_lean(k, (u32)a, (u32)b, (u32)n, qerr), c.j.stats.x87_lean_ops++;
            else arith(k, (u32)a, (u32)b, (u32)n);
        }
        set_iv(n, r);
        write(dst, n);
        if (pop) do_pop();
        if (safe) m.c1v = (uint8_t)n, lean_c1 = true;
        m.c1_pair = true;
        return true;
    }
    // fld st(i)
    bool fld_reg()
    {
        const int s = read(in.rm);
        if (s < 0 || !can_push()) return false;
        const int n = m.alloc();
        if (n < 0) return false;
        if (rc) ppc_fmrx((u32)n, (u32)s, 0);
        set_iv(n, iv(s));
        push(n);
        m.c1_pair = false;
        return true;
    }
    // fxch st(i): the model swaps the FPRs, no code
    bool fxch()
    {
        const int a = read(0), b = a < 0 ? -1 : read(in.rm);
        if (b < 0) return false;
        const unsigned r0 = m.slot(0), ri = m.slot(in.rm);
        std::swap(m.fpr[r0], m.fpr[ri]);
        m.c1_pair = false;
        return true;
    }
    // fst / fstp st(i)
    bool fst_reg()
    {
        const int v = read(0);
        if (v < 0) return false;
        if (in.rm != 0) {
            if (m.state[m.slot(in.rm)] >= 2) return false;
            const int n = m.alloc();
            if (n < 0) return false;
            if (rc) ppc_fmrx((u32)n, (u32)v, 0);
            set_iv(n, iv(v));
            write(in.rm, n);
        }
        if (pop) do_pop();
        m.c1_pair = false;
        return true;
    }
    // fchs / fabs
    bool fchs_fabs()
    {
        const int v = read(0), n = v < 0 ? -1 : m.alloc();
        if (n < 0) return false;
        if (rc) {
            if (kind == XR_CHS) ppc_fnegx((u32)n, (u32)v, 0);
            else ppc_fabsx((u32)n, (u32)v, 0);
        }
        set_iv(n, iv(v));
        write(0, n);
        m.c1_pair = false;
        return true;
    }
    // fst / fstp m32: the error straight into ferr after the store, C1's value = v (the same sign as the rounded value)
    bool fst_m32()
    {
        const int v = read(0);
        if (v < 0) return false;
        // the error straight into ferr after the store, C1's value = v (the same sign as the rounded value)
        const Iv a = iv(v);
        const bool in_float = a.lo >= -126 && a.hi <= 127;  // rounds to a normal float: no underflow / overflow
        if (rc) {
            ppc_frspx(0, (u32)v, 0);
            if (in_float) c.j.stats.x87_lean_st++;
            if (!in_float) {
                ppc_fabsx(9, 0, 0);
                ppc_fcmpu(1, 9, 17);
                small(bc_fwd(BO_TRUE, 4 * 1 + CR_LT), 2, (u32)v, 0, 0);
                small_back();
                ppc_fcmpu(1, 9, 18);
                bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_GT));
            }
            ppc_stfs(0, RCTX, CTX_X87 + 88);
            fm = mem_at(4, true);
            ppc_lwz(R8, RCTX, CTX_X87 + 88);
            site();
            ppc_stwbrx(R8, RRAM, R12);
            ppc_fsubx(m.ferr(), (u32)v, 0, 0);  // exact (Sterbenz)
            pe_add(a.q);
            c.x87_note_fdp(m);
        }
        if (pop) do_pop();
        m.c1v = (uint8_t)v, lean_c1 = true;
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fst / fstp m64 (exact)
    bool fst_m64()
    {
        const int v = read(0);
        if (v < 0) return false;
        if (rc) {
            fm = mem_at(8, true);
            ppc_stfd((u32)v, RCTX, CTX_X87 + 88);
            ppc_lwz(R8, RCTX, CTX_X87 + 88);  // high word
            ppc_lwz(R9, RCTX, CTX_X87 + 92);
            site();
            ppc_stwbrx(R9, RRAM, R12);
            ppc_addi(R11, R12, 4);
            site();
            ppc_stwbrx(R8, RRAM, R11);
            c.x87_note_fdp(m);
        }
        if (pop) do_pop();
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fcom / fcomp / fcompp / fucom(p)(p) m32 / m64 / st(i), ficom(p): C3 C2 C0 from an exact compare (no NaN under the guards)
    bool fcom()
    {
        const int a = read(0);
        if (a < 0) return false;
        int b = 0;
        if (kind == XR_COMREG && (b = read(k == 2 ? 1u : in.rm)) < 0) return false;
        if (k == 2 && m.state[m.slot(1)] != 1) return false;
        if (rc) {
            if (kind != XR_COMREG) load_operand(0);
            ppc_fcmpu(1, (u32)a, kind == XR_COMREG ? (u32)b : 0);
            bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_SO));  // unordered: the exact path
            li(R3, 0x4000);
            uint32_t *eq = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
            li(R3, 0x100);
            uint32_t *lt = bc_fwd(BO_TRUE, 4 * 1 + CR_LT);
            li(R3, 0);
            bind(eq);
            bind(lt);
            ppc_stw(R3, RCTX, CTX_X87 + 100);
        }
        for (unsigned p = 0; p < k; p++) do_pop();
        m.c1_pair = false, m.cc_set = true;
        if (kind != XR_COMREG) m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fnstsw ax: AX = the status word the commit would write, with the run's TOP
    void fnstsw_ax()
    {
        if (rc) {
            ppc_lhz(R6, RCPU, OFF_FSW);
            if (m.any) ppc_andi(R6, R6, 0xFDFF);  // before the run's first x87 op C1 is still the incoming one
            if (m.cc_set) {
                ppc_andi(R6, R6, 0xBAFF);
                ppc_lwz(R7, RCTX, CTX_X87 + 100);
                ppc_orx(R6, R6, R7, 0);
            }
            ppc_fcmpu(1, m.fsum(), 16);
            uint32_t *exact = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
            ppc_ori(R6, R6, 0x20);
            bind(exact);
            if (m.c1_pair && m.any) {
                ppc_stfd(m.c1val(), RCTX, CTX_X87 + 8);
                ppc_stfd(m.ferr(), RCTX, CTX_X87 + 16);
                ppc_fcmpu(1, m.ferr(), 16);
                uint32_t *zero = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
                ppc_lwz(R7, RCTX, CTX_X87 + 16);
                ppc_lwz(R8, RCTX, CTX_X87 + 8);
                ppc_xorx(R7, R7, R8, 0);
                ppc_cmpi(0, R7, 0, 0);
                uint32_t *same = bc_fwd(BO_FALSE, CR_LT);
                ppc_ori(R6, R6, 0x200);
                bind(zero);
                bind(same);
            }
            ppc_lbz(R5, RCPU, OFF_FTOP);
            if (m.vt & 7) ppc_addi(R5, R5, m.vt & 7);
            ppc_andi(R5, R5, 7);
            ppc_rlwimix(R6, R5, 11, 18, 20, 0);
            c.set16(0, R6);
        }
    }
    // fild m16 / m32 / m64: exact (m64: |value| < 2^53)
    bool fild()
    {
        if (!can_push()) return false;
        const int n = m.alloc();
        if (n < 0) return false;
        if (rc) {
            if (kind != XR_FILD64) load_int(kind == XR_FILD16 ? 2 : 4, (u32)n);
            else {
                fm = mem_at(8, false);
                ppc_addi(R11, mx, 4);
                site();
                ppc_lwbrx(R7, RRAM, R11);  // high word
                site();
                ppc_lwbrx(R8, RRAM, mx);  // low word
                ppc_addis(R10, R7, 0x0020);  // |high| < 2^21: the value fits a double exactly
                rlwinm(R10, R10, 10, 22, 31);
                ppc_cmpli(0, R10, 0, 0);
                bail_br(bc_fwd(BO_FALSE, CR_EQ));
                i32_to_d(R7, 9);
                li32(R10, 0x43300000);  // the low word as unsigned: (2^52 + lo) - 2^52
                ppc_stw(R10, RCTX, CTX_X87 + 88);
                ppc_stw(R8, RCTX, CTX_X87 + 92);
                ppc_lfd(0, RCTX, CTX_X87 + 88);
                ppc_lfd(10, R11, 8);
                ppc_fsubx(0, 0, 10, 0);
                ppc_lfd(10, R11, 16);  // 2^32
                ppc_fmaddx((u32)n, 9, 0, 10, 0);  // high * 2^32 + low (fmadd: A * C + B), exact below 2^53
                c.x87_note_fdp(m);
            }
        }
        set_iv(n, kind == XR_FILD64 ? Iv{0, 53, 0} : operand_iv());
        push(n);
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fist(p) m16 / m32, fistp m64: nearest (the run's control word); out of range -> the exact path
    bool fist()
    {
        const int v = read(0);
        if (v < 0) return false;
        if (rc) {
            li32(R11, (uint32_t)(uintptr_t)g_cover_k);
            ppc_fabsx(9, (u32)v, 0);
            ppc_lfd(10, R11, kind == XR_FIST16 ? 24 : 32);
            ppc_fcmpu(1, 9, 10);
            bail_br(bc_fwd(BO_FALSE, 4 * 1 + CR_LT));  // >= the limit, or NaN
            const unsigned len = kind == XR_FIST16 ? 2 : kind == XR_FIST32 ? 4 : 8;
            fm = mem_at(len, true);  // the address first: a failed check leaves the run's state untouched
            li32(R11, (uint32_t)(uintptr_t)g_cover_k);
            ppc_fctiwx(9, (u32)v, 0);
            ppc_stfd(9, RCTX, CTX_X87 + 88);
            ppc_lwz(R8, RCTX, CTX_X87 + 92);  // the integer
            ppc_xoris(R9, R8, 0x8000);  // back to a double, exactly
            li32(R10, 0x43300000);
            ppc_stw(R10, RCTX, CTX_X87 + 88);
            ppc_stw(R9, RCTX, CTX_X87 + 92);
            ppc_lfd(10, RCTX, CTX_X87 + 88);
            ppc_lfd(0, R11, 0);
            ppc_fsubx(10, 10, 0, 0);
            // the store before the status registers (a fastmem fault resumes in the bail with them untouched)
            site();
            if (len == 2) ppc_sthbrx(R8, RRAM, R12);
            else ppc_stwbrx(R8, RRAM, R12);
            if (len == 8) {
                ppc_srawix(R9, R8, 31, 0);
                ppc_addi(R11, R12, 4);
                site();
                ppc_stwbrx(R9, RRAM, R11);
            }
            ppc_fsubx(m.ferr(), (u32)v, 10, 0);  // the rounding error, exact (|error| <= 1/2)
            pe_add(std::min(iv(v).q, 0));
            c.x87_note_fdp(m);
        }
        if (pop) do_pop();
        m.c1v = (uint8_t)v, lean_c1 = true;
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // fdiv / fdivr m32 / m64 / st(i) (B4), fidiv(r): n = a / b (k 6) or b / a (k 7), x87_fast's arith rules
    bool fdiv()
    {
        int a, b = 0;
        unsigned dst = 0;
        Iv ib;
        if (kind == XR_DIVREG) {
            const unsigned i = in.rm, src = (in.op & 7) == 0 ? i : 0;
            dst = (in.op & 7) == 0 ? 0 : i;
            a = read(dst);
            if (a < 0 || (b = read(src)) < 0) return false;
            ib = iv(b);
        } else {
            a = read(0);
            if (a < 0) return false;
            ib = operand_iv();
        }
        const int n = m.alloc();
        if (n < 0) return false;
        Iv ia = iv(a);
        u32 ra = (u32)a, rb = kind == XR_DIVREG ? (u32)b : 0;
        if (k == 7) std::swap(ra, rb), std::swap(ia, ib);  // ra / rb from here
        // the result: the guard band, or an exact zero from a zero dividend (2^lo <= |n| <= 2^hi, a multiple of 2^(lo - 52))
        Iv r = {std::max(ia.lo - ib.hi, IV_BAND.lo), std::min(ia.hi - ib.lo, IV_BAND.hi), 0};
        if (r.lo > r.hi) r.lo = IV_BAND.lo;
        r.q = r.lo - 52;
        if (rc) {
            if (kind != XR_DIVREG) load_operand(0);
            // the residual a - n * b is exact for a quotient in the band and |a| >= 2^-900 (x87_fast op2's bound);
            // the error a / b - n has its sign times b's
            ppc_fdivx((u32)n, ra, rb, 0);
            ppc_fnmsubx(10, (u32)n, ra, rb, 0);  // ra - n * rb
            ppc_fnegx(9, 10, 0);
            ppc_fselx(10, rb, 9, 10, 0);  // rb >= 0 ? r : -r (rb is not zero past the guards)
            ppc_fabsx(9, (u32)n, 0);
            ppc_fcmpu(1, 9, 14);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_LT), 5, (u32)n, ra, rb);  // zero: only from a zero dividend
            ppc_fcmpu(1, 9, 15);
            bail_br(bc_fwd(BO_FALSE, 4 * 1 + CR_LT));  // too large, infinite (zero divisor) or NaN (0 / 0)
            if (!(ia.lo >= IV_BAND.lo)) {
                ppc_fabsx(9, ra, 0);
                ppc_fcmpu(1, 9, 14);
                bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));
            }
            small_back();
            ppc_fmrx(m.fval(), (u32)n, 0);
            ppc_fmrx(m.ferr(), 10, 0);
            ppc_fabsx(9, 10, 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
            c.j.stats.x87_div_ops++;
        }
        set_iv(n, r);
        write(dst, n);
        if (pop) do_pop();
        m.c1_pair = true;
        if (kind != XR_DIVREG) m.has_mem = true, m.mem_ss = in.ss_default;
        return true;
    }
    // frndint: n = a to nearest ((a + c) - c, c = +-2^52), one step back for the directed modes (RC read here, so the
    // run need not have the standard control word); |a| >= 2^52 is an integer already; a zero has a's sign
    bool frndint()
    {
        const int v = read(0), nr = v < 0 ? -1 : m.alloc();
        if (nr < 0) return false;
        const u32 a = (u32)v, n = (u32)nr;
        const Iv ia = iv(v);
        if (rc) {
            ppc_fmrx(n, a, 0);
            if (ia.q < 0) {
                li32(R11, (uint32_t)(uintptr_t)g_rnd_k);
                ppc_lfd(10, R11, 0);
                ppc_fabsx(9, a, 0);
                ppc_fcmpu(1, 9, 10);
                uint32_t *big = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
                ppc_fnegx(0, 10, 0);
                ppc_fselx(10, a, 0, 10, 0);  // a >= 0 ? 2^52 : -2^52
                ppc_faddx(n, a, 10, 0);
                ppc_fsubx(n, n, 10, 0);
                ppc_lhz(R8, RCPU, OFF_FCW);
                ppc_andi(R8, R8, 0xC00);
                ppc_cmpi(1, R8, 0, 0);
                uint32_t *nearest = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
                ppc_lfd(10, R11, 8);
                ppc_cmpi(1, R8, 0x800, 0);
                uint32_t *down = bc_fwd(BO_TRUE, 4 * 1 + CR_LT);
                uint32_t *up = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
                ppc_fcmpu(1, a, 16);  // toward zero: up for a negative value
                uint32_t *up2 = bc_fwd(BO_TRUE, 4 * 1 + CR_LT);
                bind(down);
                ppc_fcmpu(1, n, a);
                uint32_t *ok1 = bc_fwd(BO_FALSE, 4 * 1 + CR_GT);
                ppc_fsubx(n, n, 10, 0);
                uint32_t *ok2 = b_fwd();
                bind(up), bind(up2);
                ppc_fcmpu(1, n, a);
                uint32_t *ok3 = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
                ppc_faddx(n, n, 10, 0);
                bind(nearest), bind(ok1), bind(ok2), bind(ok3);
                ppc_fcmpu(1, n, 16);
                uint32_t *nz = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                ppc_fmulx(n, a, 16, 0);
                bind(nz);
                bind(big);
            }
            ppc_fsubx(m.ferr(), a, n, 0);  // its sign and whether it is zero count (C1, PE)
            pe_add(std::min((int)ia.q, 0));
        }
        set_iv(nr, {0, std::max((int)ia.hi, 0) + 1, 0});
        write(0, nr);
        m.c1v = (uint8_t)nr, lean_c1 = true;
        m.c1_pair = true;
        return true;
    }
    // fsqrt (B4): x87_fast's sqrt_exact inline (frsqrte, 5 Newton steps, the best of s and its neighbours)
    bool fsqrt()
    {
        const int a = read(0), n = a < 0 ? -1 : m.alloc();
        if (n < 0) return false;
        const Iv ia = iv(a);
        const int lo = std::max((int)ia.lo, IV_BAND.lo), hi = std::min((int)ia.hi, IV_BAND.hi);
        Iv r = {(int)std::floor(lo / 2.0), (int)std::ceil(hi / 2.0), 0};
        if (r.lo > r.hi) r.lo = r.hi;
        r.q = r.lo - 52;
        if (rc) {
            // temporaries: block runs keep their stack in f19-f26, plain runs in f1-f8; no call within one instruction
            const u32 t0 = 1, t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3, t4 = t0 + 4, A = (u32)a, N = (u32)n;
            ppc_fcmpu(1, A, 16);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_EQ), 6, N, A, 0);  // +-0: the result is the operand, exact
            bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));  // negative: invalid (the exact path)
            if (!(ia.lo >= IV_BAND.lo && ia.hi < IV_BAND.hi)) {  // sqrt_exact's range (narrower): [2^-900, 2^900)
                ppc_fcmpu(1, A, 14);
                bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));
                ppc_fcmpu(1, A, 15);
                bail_br(bc_fwd(BO_FALSE, 4 * 1 + CR_LT));
            }
            li32(R11, (uint32_t)(uintptr_t)g_div_k);
            ppc_lfd(t0, R11, 0);          // 0.5
            ppc_frsqrtex(t1, A, 0);       // y
            ppc_fmulx(t2, t0, A, 0);      // ha = 0.5 * a
            for (int i = 0; i < 5; i++) {
                ppc_fmulx(t3, t1, t1, 0);          // t = y * y
                ppc_fnmsubx(t4, t2, t0, t3, 0);    // e = 0.5 - ha * t
                ppc_fmaddx(t1, t1, t1, t4, 0);     // y = y * e + y
            }
            ppc_fmulx(N, A, t1, 0);          // s = a * y
            ppc_fnmsubx(t3, N, A, N, 0);     // a - s * s
            ppc_fmulx(t2, t0, t1, 0);        // 0.5 * y
            ppc_fmaddx(N, t3, N, t2, 0);     // s = (a - s * s) * (0.5 * y) + s
            // the neighbours of s (positive normal: the bit pattern +- 1)
            ppc_stfd(N, RCTX, CTX_X87 + 88);
            ppc_lwz(R8, RCTX, CTX_X87 + 88);
            ppc_lwz(R9, RCTX, CTX_X87 + 92);
            ppc_addic(R10, R9, 1, 0);
            ppc_addzex(R7, R8, 0, 0);
            ppc_stw(R7, RCTX, CTX_X87 + 88);
            ppc_stw(R10, RCTX, CTX_X87 + 92);
            ppc_lfd(t0, RCTX, CTX_X87 + 88);  // hi
            ppc_addic(R10, R9, (u32)-1, 0);
            ppc_addmex(R7, R8, 0, 0);
            ppc_stw(R7, RCTX, CTX_X87 + 88);
            ppc_stw(R10, RCTX, CTX_X87 + 92);
            ppc_lfd(t1, RCTX, CTX_X87 + 88);  // lo
            ppc_fnmsubx(t4, N, A, N, 0);    // rs = a - s * s (exact)
            ppc_fnmsubx(t2, t0, A, t0, 0);  // rh
            ppc_fnmsubx(0, t1, A, t1, 0);   // rl
            ppc_fabsx(9, t4, 0);
            ppc_fabsx(10, t2, 0);
            ppc_fcmpu(1, 10, 9);
            uint32_t *skip1 = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
            ppc_fmrx(N, t0, 0);
            ppc_fmrx(t4, t2, 0);
            ppc_fmrx(9, 10, 0);
            bind(skip1);
            ppc_fabsx(10, 0, 0);
            ppc_fcmpu(1, 10, 9);
            uint32_t *skip2 = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
            ppc_fmrx(N, t1, 0);
            ppc_fmrx(t4, 0, 0);
            bind(skip2);
            ppc_fmrx(10, t4, 0);  // the residual: the error's sign (C1: negative = rounded up), zero = exact
            small_back();
            ppc_fmrx(m.fval(), N, 0);
            ppc_fmrx(m.ferr(), 10, 0);
            ppc_fabsx(9, 10, 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
            c.j.stats.x87_sqrt_ops++;
        }
        set_iv(n, r);
        write(0, n);
        m.c1_pair = true;
        return true;
    }
};

// one instruction of a run: the model always; code when rc (the guards branch to this instruction's bail).
// Returns 0 when the instruction cannot join the run (form, or what the model knows of the stack).
int Compiler::x87_run_step(const Item &it, X87Model &m, X87RunCold *rc, size_t idx)
{
    const Insn &in = it.in;
    unsigned k;
    bool pop;
    const int kind = x87_form(in, k, pop);
    if (kind == XR_NONE || (kind == XR_SQRT && !g_x87_fast_sqrt)) return 0;  // the self-test failed: the softfloat helper
    // RC / PC independent forms (exact loads, double stores of run values, moves, sign, compares, fnstsw): a run of only
    // these enters with any rounding control and precision (MSVC floor / ceil switch RC around them)
    if (kind == XR_ST32 || kind == XR_AR32 || kind == XR_AR64 || kind == XR_ARREG || kind == XR_FILD64 || kind == XR_FIST16 ||
        kind == XR_FIST32 || kind == XR_FIST64 || kind == XR_DIV32 || kind == XR_DIV64 || kind == XR_DIVREG || kind == XR_SQRT ||
        kind == XR_IAR32 || kind == XR_IAR16 || kind == XR_IDIV32 || kind == XR_IDIV16)
        m.rc_dep = true;
    const size_t bi = rc ? rc->bails.size() : 0;
    if (rc) rc->bails.push_back({m, idx, {}});
    X87Step s(*this, m, rc, it, idx, bi, kind, k, pop);
    bool ok = false;
    switch (kind) {
    case XR_LD32: case XR_LD64: ok = s.fld_mem(); break;
    case XR_AR32: case XR_AR64: case XR_IAR32: case XR_IAR16: ok = s.fop_mem(); break;
    case XR_ARREG: ok = s.fop_reg(); break;
    case XR_FLDREG: ok = s.fld_reg(); break;
    case XR_FXCH: ok = s.fxch(); break;
    case XR_FSTREG: ok = s.fst_reg(); break;
    case XR_CHS: case XR_ABS: ok = s.fchs_fabs(); break;
    case XR_ST32: ok = s.fst_m32(); break;
    case XR_ST64: ok = s.fst_m64(); break;
    case XR_COMM32: case XR_COMM64: case XR_COMREG: case XR_ICOM32: case XR_ICOM16: ok = s.fcom(); break;
    case XR_FNSTSW: s.fnstsw_ax(); return 1;  // a control instruction: the last-instruction pointers stay
    case XR_FILD16: case XR_FILD32: case XR_FILD64: ok = s.fild(); break;
    case XR_FIST16: case XR_FIST32: case XR_FIST64: ok = s.fist(); break;
    case XR_DIV32: case XR_DIV64: case XR_DIVREG: case XR_IDIV32: case XR_IDIV16: ok = s.fdiv(); break;
    case XR_SQRT: ok = s.fsqrt(); break;
    case XR_RNDINT: ok = s.frndint(); break;
    default: break;
    }
    if (!ok) return 0;
    if (!s.lean_c1) m.c1v = 0;
    m.fop = ((in.op & 7) << 8) | (in.mod << 6) | (in.reg << 3) | in.rm;
    m.fip = it.eip;
    m.any = true;
    return 1;
}

}  // namespace jit
}  // namespace x86
