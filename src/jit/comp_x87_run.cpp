// Compiler: x87 runs (FPR-resident sequences, cold exits); block runs span integer code (comp_x87_block.cpp)
#include "jit/jit_internal.h"

#include <cmath>

namespace x86 {
namespace jit {

// ---- x87 runs
// The forms a run holds (the same results as x87_fast.cpp under its arith_ok control word): loads and stores of
// m32 / m64, add / mul / sub / subr with m32 / m64 / st(i) (and the ...p forms), fld st(i), fxch, fst(p) st(i),
// fchs, fabs. k: 0 add, 1 mul, 4 dst - src, 5 src - dst.
enum { XR_NONE, XR_LD32, XR_LD64, XR_ST32, XR_ST64, XR_AR32, XR_AR64, XR_ARREG, XR_FLDREG, XR_FXCH, XR_FSTREG, XR_CHS, XR_ABS,
       // the coverage batch (block runs, x87_cover): compares, FNSTSW AX, integer loads / stores
       XR_COMM32, XR_COMM64, XR_COMREG, XR_FNSTSW, XR_FILD16, XR_FILD32, XR_FILD64, XR_FIST16, XR_FIST32, XR_FIST64,
       // B4 (x87_div): fdiv / fdivr m32 / m64 / st(i) (and fdiv(r)p), fsqrt
       XR_DIV32, XR_DIV64, XR_DIVREG, XR_SQRT };
// the division / square root forms (k: 6 dst / src, 7 src / dst, as x87_fast's arith)
static int x87_div_kind(const Insn &in, unsigned &k, bool &pop)
{
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7, reg = in.reg;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if ((op == 0 || op == 4) && (reg == 6 || reg == 7)) { k = reg; return op == 0 ? XR_DIV32 : XR_DIV64; }
        return XR_NONE;
    }
    if ((op == 0 || op == 4 || op == 6) && (reg == 6 || reg == 7)) { k = op == 0 ? reg : swap_k[reg]; pop = op == 6; return XR_DIVREG; }
    if (op == 1 && reg == 7 && in.rm == 2) return XR_SQRT;
    return XR_NONE;
}
// 0.5 for the square root's Newton steps (x87_fast.cpp sqrt_exact)
alignas(8) static const double g_div_k[1] = {0.5};
// the coverage forms (k: pops of a compare; pop: FISTP). fcom / fcomp m32 / m64 / st(i), fcompp, fucom(p) st(i), fucompp,
// fnstsw ax, fild m16 / m32 / m64, fist(p) m16 / m32, fistp m64
static int x87_cover_kind(const Insn &in, unsigned &k, bool &pop)
{
    const unsigned op = in.op & 7, reg = in.reg;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if ((op == 0 || op == 4) && (reg == 2 || reg == 3)) { k = reg - 2; return op == 0 ? XR_COMM32 : XR_COMM64; }
        if (op == 7 && reg == 0) return XR_FILD16;
        if (op == 3 && reg == 0) return XR_FILD32;
        if (op == 7 && reg == 5) return XR_FILD64;
        if (op == 7 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FIST16; }
        if (op == 3 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FIST32; }
        if (op == 7 && reg == 7) { pop = true; return XR_FIST64; }
        return XR_NONE;
    }
    if (op == 0 && (reg == 2 || reg == 3)) { k = reg - 2; return XR_COMREG; }
    if (op == 6 && reg == 3 && in.rm == 1) { k = 2; return XR_COMREG; }  // fcompp
    if (op == 5 && (reg == 4 || reg == 5)) { k = reg - 4; return XR_COMREG; }
    if (op == 2 && reg == 5 && in.rm == 1) { k = 2; return XR_COMREG; }  // fucompp
    if (op == 7 && reg == 4 && in.rm == 0) return XR_FNSTSW;
    return XR_NONE;
}
// doubles the coverage forms use: 2^52 + 2^31 (signed int32 -> double), 2^52 (unsigned), 2^32, the FIST range limits
alignas(8) static const uint32_t g_cover_k[] = {0x43300000, 0x80000000, 0x43300000, 0, 0x41F00000, 0,
                                                0x40DFFFC0, 0, 0x41DFFFFF, 0xFFC00000};
static int x87_run_kind(const Insn &in, unsigned &k, bool &pop)
{
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7, reg = in.reg;
    const bool arith = reg == 0 || reg == 1 || reg == 4 || reg == 5;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if (op == 1 && reg == 0) return XR_LD32;
        if (op == 1 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_ST32; }
        if (op == 5 && reg == 0) return XR_LD64;
        if (op == 5 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_ST64; }
        if ((op == 0 || op == 4) && arith) { k = reg; return op == 0 ? XR_AR32 : XR_AR64; }
        return XR_NONE;
    }
    if ((op == 0 || op == 4 || op == 6) && arith) { k = op == 0 ? reg : swap_k[reg]; pop = op == 6; return XR_ARREG; }
    if (op == 1 && reg == 0) return XR_FLDREG;
    if (op == 1 && reg == 1) return XR_FXCH;
    if (op == 1 && reg == 4 && in.rm == 0) return XR_CHS;
    if (op == 1 && reg == 4 && in.rm == 1) return XR_ABS;
    if (op == 5 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FSTREG; }
    return XR_NONE;
}

// one instruction of a run: the model always; code when rc (the guards branch to this instruction's bail).
// Returns 0 when the instruction cannot join the run (form, or what the model knows of the stack).
int Compiler::x87_run_step(const Item &it, X87Model &m, X87RunCold *rc, size_t idx)
{
    const Insn &in = it.in;
    unsigned k;
    bool pop;
    int kind = x87_run_kind(in, k, pop);
    if (kind == XR_NONE && m.block() && j.x87_cover) kind = x87_cover_kind(in, k, pop);
    if (kind == XR_NONE && j.x87_div) kind = x87_div_kind(in, k, pop);
    if (kind == XR_NONE || (kind == XR_SQRT && !g_x87_fast_sqrt)) return 0;  // nofastsqrt: the softfloat helper
    // RC / PC independent forms (exact loads, double stores of run values, moves, sign, compares, fnstsw): a run of only
    // these enters with any rounding control and precision (MSVC floor / ceil switch RC around them)
    if (kind == XR_ST32 || kind == XR_AR32 || kind == XR_AR64 || kind == XR_ARREG || kind == XR_FILD64 || kind == XR_FIST16 ||
        kind == XR_FIST32 || kind == XR_FIST64 || kind == XR_DIV32 || kind == XR_DIV64 || kind == XR_DIVREG || kind == XR_SQRT)
        m.rc_dep = true;
    const size_t bi = rc ? rc->bails.size() : 0;
    if (rc) rc->bails.push_back({m, idx, {}});
    auto bail_br = [&](uint32_t *p) { rc->bails[bi].br.push_back(p); };
    auto small = [&](uint32_t *p, int sk, u32 v, u32 a, u32 b) { rc->smalls.push_back({p, nullptr, sk, v, a, b, bi}); };
    auto small_back = [&]() { rc->smalls.back().back = here(); };
    // lean (block runs, x87_lean): value ranges decide which guards are needed; errors go straight into ferr; PE adds
    // err * err in one fmadd when that cannot underflow; operands through fastmem or a hoisted base check
    const bool lean = m.block() && j.x87_lean;
    bool lean_c1 = false;  // this instruction left C1's value in c1v (else c1v is cleared below)
    struct Iv { int lo, hi, q; };
    auto iv = [&](int reg) -> Iv { const unsigned i = (unsigned)reg - m.base; return {m.lo[i], m.hi[i], m.q[i]}; };
    auto set_iv = [&](int reg, Iv v) {
        const unsigned i = (unsigned)reg - m.base;
        auto cl = [](int x) { return (int16_t)(x < -30000 ? -30000 : x > 30000 ? 30000 : x); };
        m.lo[i] = cl(v.lo), m.hi[i] = cl(v.hi), m.q[i] = cl(v.q);
    };
    const Iv IV_ANY = {-1022, 1024, -1074}, IV_M32 = {-126, 128, -149}, IV_BAND = {-900, 900, -952};  // the guard band (g_x87k: 2^-900 .. 2^900)
    // PE: fsum += |ferr| (qerr: ferr is a multiple of 2^qerr; err * err >= 2^-1074 when nonzero)
    auto pe_add = [&](int qerr) {
        if (qerr >= -537) ppc_fmaddx(m.fsum(), m.ferr(), m.fsum(), m.ferr(), 0);
        else {
            ppc_fabsx(9, m.ferr(), 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
        }
    };
    // R12 = the RAM offset of the operand (T0 = its address); true: fastmem, each access is a fault site (site())
    auto mem_at = [&](unsigned len, bool store) -> bool {
        ea(in);
        ea_hoist = false;
        if (lean && j.x87_lean_fm && fastmem_on()) {
            fm_addr(R12, T0);  // the window offset, as the integer fastmem path
            if (store) {  // a page with JIT code: the exact path (it invalidates)
                fm_page();
                ppc_lbzx(R0, RPAGES, R0);
                ppc_cmpi(7, R0, 0, 0);
                bail_br(bc_fwd(BO_FALSE, 4 * 7 + CR_EQ));
                if (j.code_protect()) {  // W5: RAM only (then onto the heap mapping); the rest takes the exact path
                    ppc_rlwinmx(R0, R12, 0, 0, 31 - ram_bits, 1);
                    bail_br(bc_fwd(BO_FALSE, CR_EQ));
                    heap_shift();
                }
            }
            return true;
        }
        if (lean && !store && idx < x87_hoist.size() && x87_hoist[idx]) {
            if (x87_hoist[idx] == 2) {  // the group's one check: [base + lo, + span) is plain RAM
                j.stats.x87_hoist_groups++;
                addi32(T1, HR((unsigned)in.base), x87_hlo[idx]);
                fast_range(T1, x87_hspan[idx], false, rc->bails[bi].br);
            }
            rlwinm(R12, T0, 0, 32 - ram_bits, 31);
            return false;
        }
        fast_range(T0, len, store, rc->bails[bi].br);
        return false;
    };
    bool fm = false;
    auto site = [&]() { if (fm) rc->bails[bi].sites.push_back(here()); };
    // the model: reads (a slot still in memory is loaded by the prologue), pushes, pops, writes
    auto read = [&](unsigned i) -> int {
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
    };
    auto can_push = [&]() { return m.state[(m.vt - 1) & 7] != 1; };
    auto push = [&](int n) {
        const unsigned r = (m.vt - 1) & 7;
        if (m.state[r] == 0) m.need_empty |= (uint8_t)(1u << r);
        if (m.state[r] == 3) m.release(m.fpr[r]);
        m.state[r] = 1, m.fpr[r] = (uint8_t)n, m.vt = r;
    };
    auto do_pop = [&]() {
        const unsigned r = m.vt;
        m.state[r] = m.state[r] == 1 ? 3 : 2, m.vt = (m.vt + 1) & 7;
    };
    auto write = [&](unsigned i, int n) {
        const unsigned r = m.slot(i);
        if (m.state[r] >= 2) return false;
        if (m.state[r] == 0) m.need_full |= (uint8_t)(1u << r);
        else m.release(m.fpr[r]);
        m.state[r] = 1, m.fpr[r] = (uint8_t)n;
        return true;
    };
    // an m32 / m64 operand into FPR fr: plain RAM, not NaN / infinity / denormal (zero is fine)
    auto load_mem = [&](unsigned len, u32 fr) {
        fm = mem_at(len, false);
        if (len == 4) {
            site();
            ppc_lwbrx(R8, RRAM, R12);
            if (lean) {  // exponent - 1 > 0xFD: zero / denormal (exp 0) or NaN / infinity (exp 0xFF); R9 in the cold code
                rlwinm(R10, R8, 9, 24, 31);
                ppc_addi(R10, R10, (u32)-1);
            } else {
                rlwinm(R9, R8, 0, 1, 31);
                ppc_addis(R10, R9, 0xFF80);   // |bits| - smallest normal
                rlwinm(R10, R10, 9, 23, 31);  // >> 23: 0..0xFD for normals
            }
            ppc_cmpli(1, R10, 0xFD, 0);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_GT), 3, 0, 0, 0);
            small_back();
            ppc_stw(R8, RCTX, CTX_X87 + 88);
            ppc_lfs(fr, RCTX, CTX_X87 + 88);
        } else {
            site();
            ppc_lwbrx(R8, RRAM, R12);  // low word
            ppc_addi(R11, R12, 4);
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
        x87_note_fdp(m);
    };
    // n = a k b with the result range guard; the error into f10, then f11 / f12 / f13 updated (after the guards)
    // the result range of a k b (kk 1 mul, 0 add, 4 sub, 5 subr), whether the guard is provably not needed, and the
    // error's quantum. Exact results stay normal doubles: mul >= 2^-1022 with an exact fmsub error (q >= -1074), add
    // a multiple of 2^q >= 2^-1022, both <= 2^1020 (TwoSum's intermediates stay finite)
    auto plan = [&](unsigned kk, Iv ia, Iv ib, bool &safe, int &qerr) -> Iv {
        Iv r;
        if (kk == 1) r = {ia.lo + ib.lo, ia.hi + ib.hi, ia.q + ib.q}, qerr = ia.q + ib.q;
        else { const int qq = std::min(ia.q, ib.q); r = {qq, std::max(ia.hi, ib.hi) + 1, qq}, qerr = qq; }
        safe = lean && r.lo >= -1022 && r.q >= -1074 && r.hi <= 1020;
        if (!safe) r = {std::max(r.lo, IV_BAND.lo), std::min(r.hi, IV_BAND.hi), std::max(r.q, IV_BAND.q)};  // the guard's band
        return r;
    };
    auto arith_lean = [&](unsigned kk, u32 a, u32 b, u32 n, int qerr) {
        if (kk == 5) { u32 t = a; a = b; b = t; kk = 4; }
        if (j.x87_noerr) {  // MEASUREMENT ONLY: the bare operation, no rounding error (PE / C1 then wrong)
            if (kk == 1) ppc_fmulx(n, a, b, 0);
            else if (kk == 0) ppc_faddx(n, a, b, 0);
            else ppc_fsubx(n, a, b, 0);
            return;
        }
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
    };
    auto arith = [&](unsigned kk, u32 a, u32 b, u32 n) {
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
    };
    switch (kind) {
    case XR_LD32: case XR_LD64: {
        if (!can_push()) return 0;
        const int n = m.alloc();
        if (n < 0) return 0;
        if (rc) load_mem(kind == XR_LD32 ? 4 : 8, (u32)n);
        set_iv(n, kind == XR_LD32 ? IV_M32 : IV_ANY);
        push(n);
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_AR32: case XR_AR64: {
        const int a = read(0), n = a < 0 ? -1 : m.alloc();
        if (n < 0) return 0;
        bool safe;
        int qerr;
        const Iv ia = iv(a), ib = kind == XR_AR32 ? IV_M32 : IV_ANY;
        const Iv r = (k == 5) ? plan(k, ib, ia, safe, qerr) : plan(k, ia, ib, safe, qerr);
        if (rc) {
            load_mem(kind == XR_AR32 ? 4 : 8, 0);
            if (safe) arith_lean(k, (u32)a, 0, (u32)n, qerr), j.stats.x87_lean_ops++;
            else arith(k, (u32)a, 0, (u32)n);
        }
        set_iv(n, r);
        write(0, n);
        if (safe) m.c1v = (uint8_t)n, lean_c1 = true;
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_ARREG: {
        const unsigned i = in.rm, dst = (in.op & 7) == 0 ? 0 : i, src = (in.op & 7) == 0 ? i : 0;
        const int a = read(dst), b = a < 0 ? -1 : read(src), n = b < 0 ? -1 : m.alloc();
        if (n < 0) return 0;
        bool safe;
        int qerr;
        const Iv r = (k == 5) ? plan(k, iv(b), iv(a), safe, qerr) : plan(k, iv(a), iv(b), safe, qerr);
        if (rc) {
            if (safe) arith_lean(k, (u32)a, (u32)b, (u32)n, qerr), j.stats.x87_lean_ops++;
            else arith(k, (u32)a, (u32)b, (u32)n);
        }
        set_iv(n, r);
        write(dst, n);
        if (pop) do_pop();
        if (safe) m.c1v = (uint8_t)n, lean_c1 = true;
        m.c1_pair = true;
        break;
    }
    case XR_FLDREG: {
        const int s = read(in.rm);
        if (s < 0 || !can_push()) return 0;
        const int n = m.alloc();
        if (n < 0) return 0;
        if (rc) ppc_fmrx((u32)n, (u32)s, 0);
        set_iv(n, iv(s));
        push(n);
        m.c1_pair = false;
        break;
    }
    case XR_FXCH: {
        const int a = read(0), b = a < 0 ? -1 : read(in.rm);
        if (b < 0) return 0;
        const unsigned r0 = m.slot(0), ri = m.slot(in.rm);
        std::swap(m.fpr[r0], m.fpr[ri]);
        m.c1_pair = false;
        break;
    }
    case XR_FSTREG: {
        const int v = read(0);
        if (v < 0) return 0;
        if (in.rm != 0) {
            if (m.state[m.slot(in.rm)] >= 2) return 0;
            const int n = m.alloc();
            if (n < 0) return 0;
            if (rc) ppc_fmrx((u32)n, (u32)v, 0);
            set_iv(n, iv(v));
            write(in.rm, n);
        }
        if (pop) do_pop();
        m.c1_pair = false;
        break;
    }
    case XR_CHS: case XR_ABS: {
        const int v = read(0), n = v < 0 ? -1 : m.alloc();
        if (n < 0) return 0;
        if (rc) {
            if (kind == XR_CHS) ppc_fnegx((u32)n, (u32)v, 0);
            else ppc_fabsx((u32)n, (u32)v, 0);
        }
        set_iv(n, iv(v));
        write(0, n);
        m.c1_pair = false;
        break;
    }
    case XR_ST32: {
        const int v = read(0);
        if (v < 0) return 0;
        if (lean) {  // the error straight into ferr after the store, C1's value = v (the same sign as the rounded value)
            const Iv a = iv(v);
            const bool in_float = a.lo >= -126 && a.hi <= 127;  // rounds to a normal float: no underflow / overflow
            if (rc) {
                ppc_frspx(0, (u32)v, 0);
                if (in_float) j.stats.x87_lean_st++;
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
                x87_note_fdp(m);
            }
            if (pop) do_pop();
            m.c1v = (uint8_t)v, lean_c1 = true;
            m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
            break;
        }
        if (rc) {
            ppc_frspx(0, (u32)v, 0);
            ppc_fsubx(10, (u32)v, 0, 0);  // exact (Sterbenz)
            ppc_fabsx(9, 0, 0);
            ppc_fcmpu(1, 9, 17);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_LT), 2, (u32)v, 0, 0);
            small_back();
            ppc_fcmpu(1, 9, 18);
            bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_GT));  // overflows to infinity
            ea(in);
            ea_hoist = false;
            fast_range(T0, 4, true, rc->bails[bi].br);
            ppc_stfs(0, RCTX, CTX_X87 + 88);
            ppc_lwz(R8, RCTX, CTX_X87 + 88);
            ppc_stwbrx(R8, RRAM, R12);
            ppc_fmrx(m.fval(), 0, 0);
            ppc_fmrx(m.ferr(), 10, 0);
            ppc_fabsx(9, 10, 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
            x87_note_fdp(m);
        }
        if (pop) do_pop();
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_ST64: {
        const int v = read(0);
        if (v < 0) return 0;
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
            x87_note_fdp(m);
        }
        if (pop) do_pop();
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_COMM32: case XR_COMM64: case XR_COMREG: {  // C3 C2 C0 from an exact compare (no NaN under the guards)
        const int a = read(0);
        if (a < 0) return 0;
        int b = 0;
        if (kind == XR_COMREG && (b = read(k == 2 ? 1u : in.rm)) < 0) return 0;
        if (k == 2 && m.state[m.slot(1)] != 1) return 0;
        if (rc) {
            if (kind != XR_COMREG) load_mem(kind == XR_COMM32 ? 4 : 8, 0);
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
        break;
    }
    case XR_FNSTSW: {  // AX = the status word the commit would write, with the run's TOP (a control instruction:
        // the last-instruction pointers stay)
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
            set16(0, R6);
        }
        return 1;
    }
    case XR_FILD16: case XR_FILD32: case XR_FILD64: {  // exact (m64: |value| < 2^53)
        if (!can_push()) return 0;
        const int n = m.alloc();
        if (n < 0) return 0;
        if (rc) {
            const unsigned len = kind == XR_FILD16 ? 2 : kind == XR_FILD32 ? 4 : 8;
            fm = mem_at(len, false);
            auto i32_to_d = [&](u32 src, u32 fr) {  // (2^52 + 2^31 + x) - (2^52 + 2^31), exact
                ppc_xoris(R9, src, 0x8000);
                li32(R10, 0x43300000);
                ppc_stw(R10, RCTX, CTX_X87 + 88);
                ppc_stw(R9, RCTX, CTX_X87 + 92);
                ppc_lfd(fr, RCTX, CTX_X87 + 88);
                li32(R11, (uint32_t)(uintptr_t)g_cover_k);
                ppc_lfd(10, R11, 0);
                ppc_fsubx(fr, fr, 10, 0);
            };
            if (len == 2) {
                site();
                ppc_lhbrx(R8, RRAM, R12);
                ppc_extshx(R8, R8, 0);
                i32_to_d(R8, (u32)n);
            } else if (len == 4) {
                site();
                ppc_lwbrx(R8, RRAM, R12);
                i32_to_d(R8, (u32)n);
            } else {
                ppc_addi(R11, R12, 4);
                site();
                ppc_lwbrx(R7, RRAM, R11);  // high word
                site();
                ppc_lwbrx(R8, RRAM, R12);  // low word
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
            }
            x87_note_fdp(m);
        }
        set_iv(n, {0, kind == XR_FILD16 ? 15 : kind == XR_FILD32 ? 31 : 53, 0});
        push(n);
        m.c1_pair = false, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_FIST16: case XR_FIST32: case XR_FIST64: {  // nearest (the run's control word); out of range -> the exact path
        const int v = read(0);
        if (v < 0) return 0;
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
            if (lean) {
                ppc_fsubx(m.ferr(), (u32)v, 10, 0);  // the rounding error, exact (|error| <= 1/2)
                pe_add(std::min(iv(v).q, 0));
            } else {
                ppc_fsubx(9, (u32)v, 10, 0);
                ppc_fmrx(m.fval(), (u32)v, 0);  // C1 = rounded away from zero: the error's sign against the source's
                ppc_fmrx(m.ferr(), 9, 0);
                ppc_fabsx(9, 9, 0);
                ppc_faddx(m.fsum(), m.fsum(), 9, 0);
            }
            x87_note_fdp(m);
        }
        if (pop) do_pop();
        if (lean) m.c1v = (uint8_t)v, lean_c1 = true;
        m.c1_pair = true, m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_DIV32: case XR_DIV64: case XR_DIVREG: {  // B4: n = a / b (k 6) or b / a (k 7), x87_fast's arith rules
        int a, b = 0;
        unsigned dst = 0;
        Iv ib;
        if (kind == XR_DIVREG) {
            const unsigned i = in.rm, src = (in.op & 7) == 0 ? i : 0;
            dst = (in.op & 7) == 0 ? 0 : i;
            a = read(dst);
            if (a < 0 || (b = read(src)) < 0) return 0;
            ib = iv(b);
        } else {
            a = read(0);
            if (a < 0) return 0;
            ib = kind == XR_DIV32 ? IV_M32 : IV_ANY;
        }
        const int n = m.alloc();
        if (n < 0) return 0;
        Iv ia = iv(a);
        u32 ra = (u32)a, rb = kind == XR_DIVREG ? (u32)b : 0;
        if (k == 7) std::swap(ra, rb), std::swap(ia, ib);  // ra / rb from here
        // the result: the guard band, or an exact zero from a zero dividend (2^lo <= |n| <= 2^hi, a multiple of 2^(lo - 52))
        Iv r = {std::max(ia.lo - ib.hi, IV_BAND.lo), std::min(ia.hi - ib.lo, IV_BAND.hi), 0};
        if (r.lo > r.hi) r.lo = IV_BAND.lo;
        r.q = r.lo - 52;
        if (rc) {
            if (kind != XR_DIVREG) load_mem(kind == XR_DIV32 ? 4 : 8, 0);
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
            if (!(lean && ia.lo >= IV_BAND.lo)) {
                ppc_fabsx(9, ra, 0);
                ppc_fcmpu(1, 9, 14);
                bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));
            }
            small_back();
            ppc_fmrx(m.fval(), (u32)n, 0);
            ppc_fmrx(m.ferr(), 10, 0);
            ppc_fabsx(9, 10, 0);
            ppc_faddx(m.fsum(), m.fsum(), 9, 0);
            j.stats.x87_div_ops++;
        }
        set_iv(n, r);
        write(dst, n);
        if (pop) do_pop();
        m.c1_pair = true;
        if (kind != XR_DIVREG) m.has_mem = true, m.mem_ss = in.ss_default;
        break;
    }
    case XR_SQRT: {  // B4: x87_fast's sqrt_exact inline (frsqrte, 5 Newton steps, the best of s and its neighbours)
        const int a = read(0), n = a < 0 ? -1 : m.alloc();
        if (n < 0) return 0;
        const Iv ia = iv(a);
        const int lo = std::max((int)ia.lo, IV_BAND.lo), hi = std::min((int)ia.hi, IV_BAND.hi);
        Iv r = {(int)std::floor(lo / 2.0), (int)std::ceil(hi / 2.0), 0};
        if (r.lo > r.hi) r.lo = r.hi;
        r.q = r.lo - 52;
        if (rc) {
            // temporaries: block runs keep their stack in f19-f26, plain runs in f1-f8; no call within one instruction
            const u32 t0 = m.block() ? 1 : 19, t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3, t4 = t0 + 4, A = (u32)a, N = (u32)n;
            ppc_fcmpu(1, A, 16);
            small(bc_fwd(BO_TRUE, 4 * 1 + CR_EQ), 6, N, A, 0);  // +-0: the result is the operand, exact
            bail_br(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));  // negative: invalid (the exact path)
            if (!(lean && ia.lo >= IV_BAND.lo && ia.hi < IV_BAND.hi)) {  // sqrt_exact's range (narrower): [2^-900, 2^900)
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
            j.stats.x87_sqrt_ops++;
        }
        set_iv(n, r);
        write(0, n);
        m.c1_pair = true;
        break;
    }
    default: return 0;
    }
    if (!lean_c1) m.c1v = 0;
    m.fop = ((in.op & 7) << 8) | (in.mod << 6) | (in.reg << 3) | in.rm;
    m.fip = it.eip;
    m.any = true;
    return 1;
}

// x87_run_enter (x87_fast.cpp) emitted inline: the control word, the full / empty requirements against the tag bits
// rotated by TOP, and each loaded register F80 -> double into its context slot (to_d's rules exactly). A failed check
// branches to `refuse` (the instruction-by-instruction chain). Uses R3-R11 and cr0.
void Compiler::x87_run_enter_inline(const X87Model &m, std::vector<uint32_t *> &refuse)
{
    uint32_t *ceil_done = nullptr;
    if (j.x87_ceil) {  // x87ceil (timing only): after a ceiling commit, the doubles from the live copy area, no checks
        ppc_lwz(R0, RCTX, CTX_X87 + 8 * 22);
        ppc_cmpi(0, R0, 0, 0);
        uint32_t *full = bc_fwd(BO_TRUE, CR_EQ);
        li(R0, 0);
        ppc_stw(R0, RCTX, CTX_X87 + 8 * 22);
        if (m.load) ppc_lbz(R5, RCPU, OFF_FTOP);
        for (unsigned r = 0; r < 8; r++) {
            if (!((m.load >> r) & 1)) continue;
            ppc_addi(R8, R5, r);
            rlwinm(R8, R8, 3, 26, 28);
            ppc_addx(R8, R8, RCTX, 0, 0);
            ppc_lfd(0, R8, CTX_X87 + 8 * X87_LIVE);
            ppc_stfd(0, RCTX, CTX_X87 + 8 * (3 + r));
        }
        ceil_done = b_fwd();
        bind(full);
    }
    ppc_lhz(R3, RCPU, OFF_FCW);
    ppc_andi(R4, R3, m.rc_dep ? 0x0F3F : 0x003F);
    ppc_cmpli(0, R4, m.rc_dep ? 0x023F : 0x003F, 0);  // masks, nearest, 53-bit (Fast::arith_ok); RC-free runs: masks only
    refuse.push_back(bc_fwd(BO_FALSE, CR_EQ));
    ppc_lbz(R5, RCPU, OFF_FTOP);
    if (m.need_full || m.need_empty) {
        ppc_lbz(R6, RCPU, OFF_FEMPTY);
        ppc_rlwimix(R6, R6, 8, 16, 23, 0);  // e | e << 8
        ppc_srwx(R7, R6, R5, 0);            // bit r: physical register (TOP + r) & 7 is empty
        if (m.need_full) {
            ppc_andi(R8, R7, m.need_full);
            refuse.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        if (m.need_empty) {
            ppc_andi(R8, R7, m.need_empty);
            ppc_cmpli(0, R8, m.need_empty, 0);
            refuse.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
    }
    const bool live = j.x87_live;
    if (live && m.load) ppc_lwz(R12, RCTX, CTX_X87 + 8 * X87_LIVE_MASK);  // the live copy's valid bits
    for (unsigned r = 0; r < 8; r++) {
        if (!((m.load >> r) & 1)) continue;
        const uint32_t slot = CTX_X87 + 8 * (3 + r);
        uint32_t *cached_done = nullptr;
        if (live) {  // physical register (TOP + r) & 7 in the live copy: its double, no F80 decode
            ppc_addi(R8, R5, r);
            rlwinm(R8, R8, 0, 29, 31);
            ppc_srwx(R11, R12, R8, 0);
            ppc_andi(R11, R11, 1);
            uint32_t *decode = bc_fwd(BO_TRUE, CR_EQ);
            rlwinm(R8, R8, 3, 26, 28);
            ppc_addx(R8, R8, RCTX, 0, 0);
            ppc_lfd(0, R8, CTX_X87 + 8 * X87_LIVE);
            ppc_stfd(0, RCTX, slot);
            if (j.profile) x87ch_count(10);  // jitprof: slots read from the live copy
            cached_done = b_fwd();
            bind(decode);
            if (j.profile) x87ch_count(11);  // jitprof: slots decoded from Cpu.fpu.st
        }
        ppc_addi(R8, R5, r);
        rlwinm(R8, R8, 4, 25, 27);  // ((TOP + r) & 7) * sizeof(F80)
        ppc_addx(R8, R8, RCPU, 0, 0);
        ppc_lwz(R9, R8, OFF_FST);       // significand, high word
        ppc_lwz(R10, R8, OFF_FST + 4);  // low word
        ppc_lhz(R11, R8, OFF_FST + 8);  // sign + exponent
        rlwinm(R3, R11, 16, 0, 0);      // the sign as the double's bit 63
        rlwinm(R4, R11, 0, 17, 31);     // the exponent
        ppc_cmpli(0, R4, 0, 0);
        uint32_t *nz = bc_fwd(BO_FALSE, CR_EQ);
        ppc_orx(R7, R9, R10, 1);  // exponent 0: only a zero converts
        refuse.push_back(bc_fwd(BO_FALSE, CR_EQ));
        ppc_stw(R3, RCTX, slot);
        ppc_stw(R7, RCTX, slot + 4);
        uint32_t *done = b_fwd();
        bind(nz);
        ppc_cmpi(0, R9, 0, 0);  // the explicit integer bit
        refuse.push_back(bc_fwd(BO_FALSE, CR_LT));
        ppc_andi(R7, R10, 0x7FF);  // no bits below the double's precision
        refuse.push_back(bc_fwd(BO_FALSE, CR_EQ));
        ppc_addi(R4, R4, (u32)-15361);  // the double exponent - 1: must be 0..2045
        ppc_cmpli(0, R4, 2045, 0);
        refuse.push_back(bc_fwd(BO_TRUE, CR_GT));
        ppc_addi(R4, R4, 1);
        rlwinm(R7, R9, 21, 12, 31);  // fraction bits 51..32
        ppc_orx(R3, R3, R7, 0);
        ppc_rlwimix(R3, R4, 20, 1, 11, 0);  // the exponent
        rlwinm(R7, R9, 21, 0, 10);   // fraction bits 31..21
        rlwinm(R8, R10, 21, 11, 31); // fraction bits 20..0
        ppc_orx(R7, R7, R8, 0);
        ppc_stw(R3, RCTX, slot);
        ppc_stw(R7, RCTX, slot + 4);
        bind(done);
        if (cached_done) bind(cached_done);
    }
    if (ceil_done) bind(ceil_done);
}

// x87_run_commit (x87_fast.cpp) emitted inline: each written register double -> F80 (normal or zero: the run's
// guards), the tag bits and TOP, the status word (C1 cleared, PE sticky from the inexact sum f13, C1 from the last
// rounding error f12 against the value f11), and the last-instruction pointers. The doubles are in the context
// slots already (stored by x87_run_commit before this). Uses R3-R11, cr0, cr1.
// the guest registers an integer item of a block run may write (conservative: unknown forms say all)
static uint8_t int_writes(const Insn &in)
{
    const unsigned op = in.op, rmw = in.mod == 3 ? 1u << in.rm : 0, rg = 1u << in.reg;
    const unsigned r8 = in.mod == 3 ? 1u << (in.rm & 3) : 0, g8 = 1u << (in.reg & 3);  // AL..BH: their register
    if (op < 0x40) {
        if ((op & 0x38) == 0x38) return 0;  // cmp
        switch (op & 7) {
        case 0: return (uint8_t)r8;
        case 1: return (uint8_t)rmw;
        case 2: return (uint8_t)g8;
        case 3: return (uint8_t)rg;
        case 4: case 5: return 1;
        default: return 0xFF;
        }
    }
    if (op >= 0x40 && op <= 0x4F) return (uint8_t)(1u << (op & 7));
    if ((op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F) || op == 0xEB || op == 0xE9) return 0;  // H1: side jccs, followed jmps
    if (op >= 0x50 && op <= 0x57) return 1u << 4;
    if (op >= 0x58 && op <= 0x5F) return (uint8_t)(1u << 4 | 1u << (op & 7));
    if (op == 0x68 || op == 0x6A) return 1u << 4;
    if (op == 0x69 || op == 0x6B || op == 0x8A || op == 0x8B || op == 0x8D) return (uint8_t)(op == 0x8A ? g8 : rg);
    if (op == 0x80 || op == 0x82) return in.reg == 7 ? 0 : (uint8_t)r8;
    if (op == 0x81 || op == 0x83) return in.reg == 7 ? 0 : (uint8_t)rmw;
    if (op == 0x84 || op == 0x85 || op == 0x90 || op == 0x9E || op == 0xA2 || op == 0xA3) return 0;
    if (op == 0x86) return (uint8_t)(g8 | r8);
    if (op == 0x87) return (uint8_t)(rg | rmw);
    if (op == 0x88 || op == 0xC6 || op == 0xC0 || op == 0xD0 || op == 0xD2 || op == 0xFE) return (uint8_t)r8;
    if (op == 0x89 || op == 0xC7 || op == 0xC1 || op == 0xD1 || op == 0xD3) return (uint8_t)rmw;
    if (op >= 0x91 && op <= 0x97) return (uint8_t)(1u | 1u << (op & 7));
    if (op == 0x98 || op == 0x9F || op == 0xA0 || op == 0xA1) return 1;
    if (op == 0x99) return 1u << 2;
    if (op >= 0xB0 && op <= 0xB7) return (uint8_t)(1u << (op & 3));
    if (op >= 0xB8 && op <= 0xBF) return (uint8_t)(1u << (op & 7));
    if (op == 0xF6 || op == 0xF7) {
        if (in.reg <= 1) return 0;
        if (in.reg <= 3) return (uint8_t)(op == 0xF6 ? r8 : rmw);
        return op == 0xF6 ? 1 : 5;  // mul / div: eax (edx)
    }
    if (op == 0xFF) return (uint8_t)rmw;
    if (op >= 0x140 && op <= 0x14F) return (uint8_t)rg;
    if (op >= 0x190 && op <= 0x19F) return (uint8_t)r8;
    if (op == 0x1A3) return 0;
    if (op == 0x1BA) return in.reg >= 5 ? (uint8_t)rmw : 0;
    if (op == 0x1AB || op == 0x1B3 || op == 0x1BB || op == 0x1A4 || op == 0x1A5 || op == 0x1AC || op == 0x1AD) return (uint8_t)rmw;
    if (op == 0x1AF || op == 0x1B6 || op == 0x1B7 || op == 0x1BE || op == 0x1BF || op == 0x1BC || op == 0x1BD) return (uint8_t)rg;
    if (op == 0x1C0 || op == 0x1C1) return (uint8_t)(rg | (op == 0x1C0 ? r8 : rmw));
    if (op >= 0x1C8 && op <= 0x1CF) return (uint8_t)(1u << (op & 7));
    return 0xFF;
}

// lean block runs without fastmem: loads with the same base register and no write to it between them share one
// range check at the group's first load (its bail covers the group: nothing of the group has run yet there)
void Compiler::x87_lean_plan(size_t k0, size_t n)
{
    x87_hoist.assign(n, 0), x87_hlo.assign(n, 0), x87_hspan.assign(n, 0);
    if (!j.x87_lean || (j.x87_lean_fm && fastmem_on()) || j.excl_redirect_ || j.ram_guest_ != 0) return;
    struct Grp { size_t first; int64_t lo, hi; unsigned cnt; };
    std::vector<std::pair<unsigned, Grp>> grps;  // key: base * 4096 + writes to the base so far
    unsigned wcount[8] = {};
    std::vector<unsigned> key_of(n, ~0u);
    for (size_t i = 0; i < n; i++) {
        const Insn &in = items[k0 + i].in;
        if (in.op >= 0xD8 && in.op <= 0xDF) {
            unsigned k;
            bool pop;
            int kind = x87_run_kind(in, k, pop);
            if (kind == XR_NONE && j.x87_cover) kind = x87_cover_kind(in, k, pop);
            if (kind == XR_NONE && j.x87_div) kind = x87_div_kind(in, k, pop);
            if (kind == XR_FNSTSW) { wcount[0]++; continue; }
            unsigned len = 0;
            if (kind == XR_LD32 || kind == XR_AR32 || kind == XR_COMM32 || kind == XR_FILD32 || kind == XR_DIV32) len = 4;
            else if (kind == XR_LD64 || kind == XR_AR64 || kind == XR_COMM64 || kind == XR_FILD64 || kind == XR_DIV64) len = 8;
            else if (kind == XR_FILD16) len = 2;
            if (!len || in.mod == 3 || in.base < 0 || in.index >= 0 || in.seg != SEG_NONE) continue;
            const unsigned key = (unsigned)in.base * 4096 + wcount[in.base];
            Grp *g = nullptr;
            for (auto &e : grps) if (e.first == key) g = &e.second;
            const int64_t lo = in.disp, hi = (int64_t)in.disp + len;
            if (!g) grps.push_back({key, {i, lo, hi, 1}});
            else g->lo = std::min(g->lo, lo), g->hi = std::max(g->hi, hi), g->cnt++;
            key_of[i] = key;
        } else {
            const uint8_t w = int_writes(in);
            for (unsigned r = 0; r < 8; r++) if ((w >> r) & 1) wcount[r]++;
        }
    }
    for (auto &e : grps) {
        const Grp &g = e.second;
        const int64_t span = g.hi - g.lo;
        if (g.cnt < 2 || span > 32768 || (j.excl_pages_ && span >= (int64_t)j.excl_pages_ * 4096)) continue;
        for (size_t i = 0; i < n; i++) if (key_of[i] == e.first) x87_hoist[i] = 1;
        x87_hoist[g.first] = 2, x87_hlo[g.first] = (int32_t)g.lo, x87_hspan[g.first] = (uint32_t)span;
    }
}

uint32_t g_x87ch[16];
void x87ch_break(int kind)
{
    if (g_x87ch[0]) g_x87ch[0] = 0, g_x87ch[3 + kind]++;
}
// the Cpu.fpu readers among instructions run outside the JIT's x87 runs (interpreter, fallbacks)
int x87ch_reader_kind(const Insn &in, bool interp)
{
    const unsigned o = in.op;
    int k = -1;
    if (o >= 0xD8 && o <= 0xDF) {
        const bool env = in.mod != 3 && ((o == 0xD9 && in.reg >= 4) || (o == 0xDD && (in.reg == 4 || in.reg == 6)));
        k = env ? X87CH_FSAVE : X87CH_FALLBACK;
    } else if (o == 0x1AE && in.mod != 3 && in.reg <= 1) {
        k = X87CH_FSAVE;  // fxsave / fxrstor
    } else if (!in.opsize_prefix && !in.rep && ((o >= 0x160 && o <= 0x17F) || (o >= 0x1D0 && o <= 0x1FF) || o == 0x1C4 || o == 0x1C5 || o == 0x10E)) {
        k = X87CH_MMX;
    }
    if (k >= 0 && interp) k = X87CH_DISPATCH;
    return k;
}
void Compiler::x87ch_start(uint32_t words)
{
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    ppc_lwz(R0, R11, 0);
    ppc_cmpi(0, R0, 0, 0);
    uint32_t *dead = bc_fwd(BO_TRUE, CR_EQ);
    ppc_lwz(R12, R11, 4);
    ppc_addi(R12, R12, 1);
    ppc_stw(R12, R11, 4);
    uint32_t *done = b_fwd();
    bind(dead);
    ppc_lwz(R12, R11, 8);
    ppc_addi(R12, R12, 1);
    ppc_stw(R12, R11, 8);
    bind(done);
    ppc_lwz(R12, R11, 56);
    addi32(R12, R12, (int32_t)words);
    ppc_stw(R12, R11, 56);
}
void Compiler::x87ch_count(unsigned i)  // g_x87ch[i]++ (r0 / r11; the prologue's free registers)
{
    li32(R11, (uint32_t)(uintptr_t)&g_x87ch[i]);
    ppc_lwz(R0, R11, 0);
    ppc_addic(R0, R0, 1, 0);
    ppc_stw(R0, R11, 0);
}
void Compiler::x87ch_commit(uint32_t words)
{
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    li(R0, 1);
    ppc_stw(R0, R11, 0);
    ppc_lwz(R12, R11, 60);
    addi32(R12, R12, (int32_t)words);
    ppc_stw(R12, R11, 60);
}
void Compiler::x87ch_break_emit(int kind)
{
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    ppc_lwz(R0, R11, 0);
    ppc_cmpi(0, R0, 0, 0);
    uint32_t *skip = bc_fwd(BO_TRUE, CR_EQ);
    li(R0, 0);
    ppc_stw(R0, R11, 0);
    ppc_lwz(R12, R11, 12 + 4 * kind);
    ppc_addi(R12, R12, 1);
    ppc_stw(R12, R11, 12 + 4 * kind);
    bind(skip);
}

// x87flow (x87_flow.h)
X87FlowCount g_x87f_start[X87FLOW_N], g_x87f_commit[X87FLOW_N];
X87FlowFact g_x87f_sfact[X87FLOW_N], g_x87f_cfact[X87FLOW_N];
uint32_t g_x87f_nstart, g_x87f_ncommit;
uint32_t Compiler::x87f_site(bool start)
{
    uint32_t &n = start ? g_x87f_nstart : g_x87f_ncommit;
    if (n + 1 >= X87FLOW_N) return 0;
    const uint32_t id = n + 1;
    X87FlowFact &f = (start ? g_x87f_sfact : g_x87f_cfact)[id];
    f = X87FlowFact{};
    f.eip = b->eip;
    n = id;  // the stats thread reads facts below n only
    return id;
}
// the shared routines (r12 = the site's X87FlowCount; r0 / r11 / cr0 scratch; return through LR)
void x87f_emit_stubs(uint32_t *stub[3])
{
    auto inc = [](u32 base, int16_t off) { ppc_lwz(R0, base, (u32)off); ppc_addic(R0, R0, 1, 0); ppc_stw(R0, base, (u32)off); };
    // [0] a run start: its executions; with the live flag set, the edge on both sites (static / dynamic) and partners
    stub[0] = g_emit;
    inc(R12, 0);
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    ppc_lwz(R0, R11, 0);
    ppc_cmpi(0, R0, 0, 0);
    ppc_bclrx(BO_TRUE, CR_EQ, 0);    // not live: return
    ppc_stw(R0, R12, 12);           // start.last = the flag (commit site, bit 31 dynamic)
    rlwinm(R11, R0, 4, 12, 27);     // (site & 0xFFFF) * 16
    li32(R0, (uint32_t)(uintptr_t)g_x87f_commit);
    ppc_addx(R11, R11, R0, 0, 0);   // the commit's counters (cr0 still: lt = a dynamic edge)
    uint32_t *dyn = bc_fwd(BO_TRUE, CR_LT);
    inc(R11, 4);
    inc(R12, 4);
    uint32_t *join = b_fwd();
    bind(dyn);
    inc(R11, 8);
    inc(R12, 8);
    bind(join);
    li32(R0, (uint32_t)(uintptr_t)g_x87f_start);
    ppc_subfx(R0, R0, R12, 0, 0);
    rlwinm(R0, R0, 28, 4, 31);      // this start's site
    ppc_stw(R0, R11, 12);           // commit.last = this start
    blr();
    // [1] a commit: its executions, the live flag = 0x10000 | its site
    stub[1] = g_emit;
    inc(R12, 0);
    li32(R11, (uint32_t)(uintptr_t)g_x87f_commit);
    ppc_subfx(R0, R11, R12, 0, 0);
    rlwinm(R0, R0, 28, 4, 31);
    ppc_oris(R0, R0, 1);
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    ppc_stw(R0, R11, 0);
    blr();
    // [2] a dynamic edge: bit 31 of a set live flag
    stub[2] = g_emit;
    li32(R11, (uint32_t)(uintptr_t)g_x87ch);
    ppc_lwz(R0, R11, 0);
    ppc_cmpi(0, R0, 0, 0);
    ppc_bclrx(BO_TRUE, CR_EQ, 0);
    ppc_oris(R0, R0, 0x8000);
    ppc_stw(R0, R11, 0);
    blr();
}
// per site: its counters' address in r12, bl to the shared routine (4 words)
void Compiler::x87f_start(uint32_t sid)
{
    li32(R12, (uint32_t)(uintptr_t)&g_x87f_start[sid]);
    uint32_t *p = g_emit;
    ppc_bx(0, 0, 1);
    patch(p, j.x87f_stub_[0]);
}
void Compiler::x87f_commit(uint32_t cid)
{
    li32(R12, (uint32_t)(uintptr_t)&g_x87f_commit[cid]);
    uint32_t *p = g_emit;
    ppc_bx(0, 0, 1);
    patch(p, j.x87f_stub_[1]);
}
void Compiler::x87f_run_done(uint32_t sid, const X87Model &m, size_t k0, size_t n, unsigned nx, unsigned maxfpr, bool block)
{
    if (!m.any) return;  // nothing ran: the guest FPU and the live flag are unchanged
    const uint32_t cid = x87f_site(false);
    if (cid) {
        X87FlowFact &c = g_x87f_cfact[cid];
        c.item = (uint16_t)(k0 + n), c.pair = (uint16_t)sid, c.block = block;
        for (unsigned r = 0; r < 8; r++) c.depth += m.state[r] == 1, c.popped += m.state[r] >= 2;
        c.tail = sid && x87_tail_static(k0 + n);
    }
    if (sid) {
        X87FlowFact &s = g_x87f_sfact[sid];
        s.item = (uint16_t)k0, s.pair = (uint16_t)cid, s.nx = (uint8_t)std::min(nx, 255u);
        s.load = (uint8_t)__builtin_popcount(m.load), s.maxfpr = (uint8_t)maxfpr, s.why = run_why, s.block = block;
    }
    x87f_commit(cid);
}

// x87ceil: nothing after `from` reads Cpu.fpu (x87, MMX, FSAVE family) and the block leaves by a static exit
bool Compiler::x87_tail_static(size_t from) const
{
    for (size_t i = from; i < items.size(); i++) {
        const Insn &in = items[i].in;
        if ((in.op >= 0xD8 && in.op <= 0xDF) || x87ch_reader_kind(in, false) >= 0) return false;
    }
    const Insn &l = items.back().in;
    if (!is_control_flow(l)) return true;  // the block's size limit: falls through to a static exit
    const unsigned op = l.op;
    return l.opsize == 4 && (op == 0xEB || op == 0xE9 || op == 0xE8 || (op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F));
}

// IR4 slice 1a: fold the live copy back into Cpu.fpu (h_x87sync) when any register is valid there
void Compiler::x87_sync_emit()
{
    ppc_lwz(R0, RCTX, CTX_X87 + 8 * X87_LIVE_MASK);
    ppc_cmpi(0, R0, 0, 0);
    uint32_t *none = bc_fwd(BO_TRUE, CR_EQ);
    mr(R3, RCPU);
    call((const void *)h_x87sync);
    bind(none);
}

void Compiler::x87_run_commit_inline(const X87Model &m)
{
    ppc_lbz(R5, RCPU, OFF_FTOP);
    uint32_t clr = 0, set = 0, wrote = 0;
    const bool live = j.x87_live;
    const bool ceil = ceil_commit_;  // x87ceil (timing only): the doubles by physical register, TOP and tags; no F80, no status
    for (unsigned r = 0; r < 8; r++) {
        const unsigned a = m.state[r];
        if (a == 1) clr |= 1u << r;
        else if (a >= 2) set |= 1u << r;
        if (!(a & 1)) continue;  // 1: a value, 3: a popped register's contents
        const uint32_t slot = CTX_X87 + 8 * (3 + r);
        wrote |= 1u << r;
        if (ceil) {
            ppc_lfd(0, RCTX, slot);
            ppc_addi(R11, R5, r);
            rlwinm(R11, R11, 3, 26, 28);
            ppc_addx(R11, R11, RCTX, 0, 0);
            ppc_stfd(0, R11, CTX_X87 + 8 * X87_LIVE);
            continue;
        }
        if (live) {  // the double into the live copy at physical register (TOP + r) & 7
            ppc_lfd(0, RCTX, slot);
            ppc_addi(R11, R5, r);
            rlwinm(R11, R11, 3, 26, 28);
            ppc_addx(R11, R11, RCTX, 0, 0);
            ppc_stfd(0, R11, CTX_X87 + 8 * X87_LIVE);
            if (!j.x87_check) continue;  // the check mode keeps Cpu.fpu.st current too (x87_sync compares)
        }
        ppc_lwz(R3, RCTX, slot);
        ppc_lwz(R4, RCTX, slot + 4);
        rlwinm(R6, R3, 12, 21, 31);  // the double exponent
        rlwinm(R7, R3, 16, 16, 16);  // the sign as 0x8000
        ppc_cmpli(0, R6, 0, 0);
        uint32_t *nz = bc_fwd(BO_FALSE, CR_EQ);
        li(R8, 0);
        li(R9, 0);
        mr(R10, R7);
        uint32_t *done = b_fwd();
        bind(nz);
        ppc_addi(R10, R6, 15360);   // the F80 exponent
        ppc_orx(R10, R10, R7, 0);
        rlwinm(R8, R3, 11, 1, 20);   // fraction bits 51..32 below the integer bit
        ppc_oris(R8, R8, 0x8000);    // the integer bit
        rlwinm(R9, R4, 11, 21, 31);  // fraction bits 31..21
        ppc_orx(R8, R8, R9, 0);
        rlwinm(R9, R4, 11, 0, 20);   // fraction bits 20..0, shifted up
        bind(done);
        ppc_addi(R11, R5, r);
        rlwinm(R11, R11, 4, 25, 27);
        ppc_addx(R11, R11, RCPU, 0, 0);
        ppc_stw(R8, R11, OFF_FST);
        ppc_stw(R9, R11, OFF_FST + 4);
        ppc_sth(R10, R11, OFF_FST + 8);
    }
    if (live && wrote && !ceil) {  // the live copy's valid bits: the written registers, rotated by TOP
        li(R7, wrote);
        ppc_slwx(R7, R7, R5, 0);
        rlwinm(R8, R7, 24, 8, 31);
        ppc_orx(R7, R7, R8, 0);
        rlwinm(R7, R7, 0, 24, 31);
        ppc_lwz(R6, RCTX, CTX_X87 + 8 * X87_LIVE_MASK);
        ppc_orx(R6, R6, R7, 0);
        ppc_stw(R6, RCTX, CTX_X87 + 8 * X87_LIVE_MASK);
    }
    if (clr || set) {  // the tag bits: masks rotated by TOP
        ppc_lbz(R6, RCPU, OFF_FEMPTY);
        auto rotated = [&](uint32_t mask) {
            li(R7, mask);
            ppc_slwx(R7, R7, R5, 0);
            rlwinm(R8, R7, 24, 8, 31);  // the bits past 8 wrap around
            ppc_orx(R7, R7, R8, 0);
        };
        if (clr) { rotated(clr); ppc_andcx(R6, R6, R7, 0); }
        if (set) { rotated(set); ppc_orx(R6, R6, R7, 0); }
        ppc_stb(R6, RCPU, OFF_FEMPTY);
    }
    if (m.vt & 7) {
        ppc_addi(R7, R5, m.vt & 7);
        ppc_andi(R7, R7, 7);
        ppc_stb(R7, RCPU, OFF_FTOP);
    }
    if (ceil) {  // the next run's entry takes the doubles (x87ceil)
        li(R6, 1);
        ppc_stw(R6, RCTX, CTX_X87 + 8 * 22);
        return;
    }
    ppc_lhz(R6, RCPU, OFF_FSW);
    ppc_andi(R6, R6, 0xFDFF);  // C1 cleared
    if (m.cc_set) {  // the run's last compare: C3 C2 C0
        ppc_andi(R6, R6, 0xBAFF);
        ppc_lwz(R7, RCTX, CTX_X87 + 100);
        ppc_orx(R6, R6, R7, 0);
    }
    ppc_fcmpu(1, m.fsum(), 16);  // the inexact sum against 0 (f16)
    uint32_t *exact = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
    ppc_ori(R6, R6, 0x20);     // PE
    bind(exact);
    if (m.c1_pair) {  // C1: the last rounding went up (error and value of opposite signs)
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
    ppc_sth(R6, RCPU, OFF_FSW);
    li(R6, m.fop & 0x7FF);
    ppc_sth(R6, RCPU, OFF_FOP);
    li32(R6, m.fip);
    ppc_stw(R6, RCPU, OFF_FIP);
    ppc_lhz(R6, RCPU, OFF_SEL + 2 * CS);
    ppc_sth(R6, RCPU, OFF_FCS);
    if (m.has_mem) {
        if (m.block()) {
            ppc_lwz(R7, RCTX, CTX_X87 + 96);
            ppc_stw(R7, RCPU, OFF_FDP);
        } else {
            ppc_stw(T4, RCPU, OFF_FDP);
        }
        ppc_lhz(R6, RCPU, OFF_SEL + 2 * (m.mem_ss ? SS : DS));
        ppc_sth(R6, RCPU, OFF_FDS);
    }
}

// the model's state into the guest FPU (x87_run_commit in x87_fast.cpp)
void Compiler::x87_run_commit(const X87Model &m, bool bail)
{
    if (!m.any) return;  // nothing ran yet (a run can open with FNSTSW AX): the guest FPU is unchanged
    uint32_t desc = (m.vt << 16) | (m.c1_pair ? 1u << 19 : 0) | (bail ? 1u << 20 : 0) | (m.cc_set ? 1u << 21 : 0);
    for (unsigned r = 0; r < 8; r++) {
        if (m.state[r] == 1 || m.state[r] == 3) ppc_stfd(m.fpr[r], RCTX, CTX_X87 + 8 * (3 + r));
        desc |= (uint32_t)m.state[r] << (2 * r);  // 1 write, 2 empty, 3 write and empty
    }
    ppc_stfd(m.fsum(), RCTX, CTX_X87);
    if (m.c1_pair) { ppc_stfd(m.c1val(), RCTX, CTX_X87 + 8); ppc_stfd(m.ferr(), RCTX, CTX_X87 + 16); }
    // inline only on the run's own exit: every bail point has its own model, and an inline commit at each of them
    // filled the 32 MB code cache in MvC2 (flushes every few seconds, 0.5 fps on the console: batch b1)
    if (x87_inline() && !bail) { x87_run_commit_inline(m); return; }
    mr(R3, RCPU);
    li32(R4, desc);
    li32(R5, m.fop | (m.has_mem ? 1u << 16 : 0) | (m.mem_ss ? 1u << 17 : 0));
    li32(R6, m.fip);
    if (m.block()) ppc_lwz(R7, RCTX, CTX_X87 + 96);
    else mr(R7, T4);
    ppc_addi(R8, RCTX, CTX_X87);
    call((const void *)&::x86::jit::x87_run_commit);
}

// a run of x87 instructions from items[k0]: the number compiled (0: none, the caller emits them one by one)
size_t Compiler::x87_run(size_t k0)
{
    size_t limit = items.size() - k0;
    auto preload = [](const X87Model &a) {
        X87Model p;
        p.need_full = a.need_full, p.need_empty = a.need_empty, p.load = a.load, p.rc_dep = a.rc_dep;
        for (unsigned r = 0; r < 8; r++)
            if ((a.load >> r) & 1) p.state[r] = 1, p.fpr[r] = (uint8_t)p.alloc();
        return p;
    };
    bool shortened = false;
    for (;;) {
        X87Model a;
        size_t n = 0;
        while (n < limit && !items[k0 + n].followed && x87_run_step(items[k0 + n], a, nullptr, n) > 0) n++;
        {  // the stopping item, for the profile report (no effect on the code)
            const size_t s = k0 + n;
            unsigned kk;
            bool pp;
            run_cand = (uint8_t)std::min<size_t>(n, 255);
            run_end_op = 0, run_end_sub = 0;
            if (s >= items.size()) run_why = X87W_BLOCKEND;
            else {
                const Insn &e = items[s].in;
                run_end_op = (uint16_t)(e.op & 0x1FF);
                run_end_sub = e.op >= 0xD8 && e.op <= 0xDF ? (uint8_t)(e.reg | (e.mod == 3 ? 8 | e.rm << 4 : 0)) : 0;
                if (shortened && n == limit) run_why = X87W_MODEL;
                else if (items[s].followed) run_why = X87W_FOLLOWED;
                else if (e.op < 0xD8 || e.op > 0xDF) run_why = X87W_NONX87;
                else if (x87_run_kind(e, kk, pp) == XR_NONE && !(j.x87_div && x87_div_kind(e, kk, pp) != XR_NONE)) run_why = X87W_FORM;
                else run_why = X87W_MODEL;
            }
        }
        if (n < j.x87_run_min) return 0;
        // the emitted code loads first (other register choices than the analysis): the same steps again on that
        X87Model d = preload(a);
        size_t ok = 0;
        while (ok < n && x87_run_step(items[k0 + ok], d, nullptr, ok) > 0) ok++;
        if (ok < n) { limit = ok; shortened = true; continue; }
        X87RunCold rc;
        rc.k0 = k0, rc.n = n, rc.dirty = dirty;
        X87Model m = preload(a);
        uint32_t *const pro0 = g_emit;
        if (x87_inline()) x87_run_enter_inline(m, rc.to_chain0);
        else {
            mr(R3, RCPU);
            li32(R4, (uint32_t)m.need_full | (uint32_t)m.need_empty << 8 | (uint32_t)m.load << 16 | (uint32_t)!m.rc_dep << 24);
            ppc_addi(R5, RCTX, CTX_X87);
            call((const void *)&::x86::jit::x87_run_enter);
            ppc_cmpi(0, R3, 0, 0);
            rc.to_chain0.push_back(bc_fwd(BO_TRUE, CR_EQ));
        }
        for (unsigned r = 0; r < 8; r++)
            if ((m.load >> r) & 1) ppc_lfd(m.fpr[r], RCTX, CTX_X87 + 8 * (3 + r));
        ppc_fmrx(m.fsum(), 16, 0);  // the inexact sum = 0
        if (j.profile) x87ch_start((uint32_t)(g_emit - pro0));
        const uint32_t sid = j.x87flow ? x87f_site(true) : 0;
        if (j.x87flow) x87f_start(sid);
        unsigned maxfpr = (unsigned)__builtin_popcount(m.pool);
        for (size_t i = 0; i < n; i++) {
            cur_k = (uint32_t)(k0 + i);
            x87_run_step(items[k0 + i], m, &rc, i);
            maxfpr = std::max(maxfpr, (unsigned)__builtin_popcount(m.pool));
        }
        uint32_t *const com0 = g_emit;
        ceil_commit_ = j.x87_ceil && x87_inline() && m.any && x87_tail_static(k0 + n);
        x87_run_commit(m, false);
        ceil_commit_ = false;
        if (j.profile) x87ch_commit((uint32_t)(g_emit - com0));
        if (j.x87flow) x87f_run_done(sid, m, k0, n, (unsigned)n, maxfpr, false);
        rc.back = here();
        x87_runs_cold.push_back(std::move(rc));
        guard_reg = -1;
        return n;
    }
}

// after the block body: the exact-zero checks, the bails (commit, then the chain) and the chain (each instruction
// through x87_slow, as without runs)
void Compiler::emit_x87_runs_cold()
{
    for (X87RunCold &rc : x87_runs_cold) {
        if (rc.block) { emit_x87_block_cold(rc); continue; }
        cur_k = (uint32_t)rc.k0;
        dirty = rc.dirty;
        for (const X87Small &s : rc.smalls) {
            bind(s.br);
            uint32_t *to_bail = nullptr, *ok = nullptr, *ok2 = nullptr;
            switch (s.kind) {
            case 0:  // add / sub: an exact zero only
                ppc_fcmpu(1, s.v, 16);
                to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                break;
            case 1:  // mul: zero, from a zero operand
                ppc_fcmpu(1, s.v, 16);
                to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                ppc_fcmpu(1, s.a, 16);
                ok = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
                ppc_fcmpu(1, s.b, 16);
                ok2 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
                rc.bails[s.bail].br.push_back(b_fwd());
                break;
            case 2:  // store m32 of a zero
                ppc_fcmpu(1, s.v, 16);
                to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                break;
            case 5:  // div: a zero quotient from a zero dividend
                ppc_fcmpu(1, s.v, 16);
                to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                ppc_fcmpu(1, s.a, 16);
                rc.bails[s.bail].br.push_back(bc_fwd(BO_FALSE, 4 * 1 + CR_EQ));
                break;
            case 6:  // sqrt of +-0: the operand, exact
                ppc_fmrx(s.v, s.a, 0);
                ppc_fmrx(10, 16, 0);
                break;
            case 3:  // m32 bits (R9 = |bits|): zero
                ppc_cmpi(1, R9, 0, 0);
                to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                break;
            default:  // m64 bits (R9 high, R8 low): zero
                rlwinm(R0, R9, 0, 1, 31);
                ppc_orx(R0, R0, R8, 1);
                to_bail = bc_fwd(BO_FALSE, CR_EQ);
                break;
            }
            if (to_bail) rc.bails[s.bail].br.push_back(to_bail);
            if (ok) bind(ok);
            if (ok2) bind(ok2);
            b_to(s.back);
        }
        std::vector<std::vector<uint32_t *>> to_chain(rc.n);
        to_chain[0] = rc.to_chain0;
        for (const X87Bail &bl : rc.bails) {
            if (bl.br.empty()) continue;
            for (uint32_t *p : bl.br) bind(p);
            if (bl.m.any) x87_run_commit(bl.m, true);
            to_chain[bl.idx].push_back(b_fwd());
        }
        for (size_t i = 0; i < rc.n; i++) {
            for (uint32_t *p : to_chain[i]) bind(p);
            cur_k = (uint32_t)(rc.k0 + i);
            const Item &it = items[rc.k0 + i];
            if (it.in.mod != 3) { ea(it.in); ea_hoist = false; }
            x87_slow(it);
        }
        b_to(rc.back);
    }
}


}  // namespace jit
}  // namespace x86
