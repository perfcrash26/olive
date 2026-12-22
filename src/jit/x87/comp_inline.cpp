// Compiler: x87 inline forms (outside runs); the runs are in x87/comp_run.cpp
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

namespace x86 {
namespace jit {

// the F80 at base+off as double bits in hi/lo, for |x| in [2^-450, 2^450] or +-0 (else slow); uses R0, R9-R11
inline void Compiler::f80_bits(u32 base, uint32_t off, u32 hi, u32 lo, std::vector<uint32_t *> &slow)
{
    ppc_lwz(R10, base, off);
    ppc_lwz(R11, base, off + 4);
    ppc_lhz(R9, base, off + 8);
    rlwinm(hi, R9, 0, 17, 31);
    ppc_cmpi(0, hi, 0, 0);
    uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
    ppc_cmpi(0, R10, 0, 0);
    slow.push_back(bc_fwd(BO_FALSE, CR_LT));  // unnormal
    ppc_andi(R0, R11, 0x7FF);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // more than 53 bits
    ppc_addi(hi, hi, (u32)-(15360 + 573));
    ppc_cmpli(0, hi, 900, 0);
    slow.push_back(bc_fwd(BO_TRUE, CR_GT));  // outside the window
    ppc_addi(hi, hi, 573);  // double exponent
    rlwinm(lo, R11, 21, 11, 31);
    ppc_rlwimix(lo, R10, 21, 0, 10, 0);
    rlwinm(R0, R10, 21, 12, 31);
    ppc_rlwimix(R0, hi, 20, 1, 11, 0);
    ppc_rlwimix(R0, R9, 16, 0, 0, 0);
    mr(hi, R0);
    uint32_t *done = b_fwd();
    bind(zero);
    ppc_orx(R0, R10, R11, 1);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    rlwinm(hi, R9, 16, 0, 0);
    li(lo, 0);
    bind(done);
}

// double bits (exponent field in `e`): within the window or zero, else slow
inline void Compiler::dbits_window(u32 hi, u32 lo, u32 e, std::vector<uint32_t *> &slow)
{
    rlwinm(e, hi, 12, 21, 31);
    ppc_cmpi(0, e, 0, 0);
    uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
    ppc_addi(e, e, (u32)-573);
    ppc_cmpli(0, e, 900, 0);
    slow.push_back(bc_fwd(BO_TRUE, CR_GT));
    uint32_t *done = b_fwd();
    bind(zero);
    rlwinm(R0, hi, 0, 12, 31);
    ppc_orx(R0, R0, lo, 1);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // denormal
    bind(done);
}

// R12 = &st(phys slot (top + i) & 7) relative to RCPU + OFF_FST; R5 = empty mask; checks the slot's tag
inline void Compiler::x87_slot(u32 top, unsigned i, u32 dst, bool want_full, std::vector<uint32_t *> &slow)
{
    ppc_addi(R6, top, i);
    rlwinm(R6, R6, 0, 29, 31);
    ppc_srwx(R0, R5, R6, 0);
    ppc_andi(R0, R0, 1);  // 1 = empty
    slow.push_back(bc_fwd(want_full ? BO_FALSE : BO_TRUE, CR_EQ));
    rlwinm(dst, R6, 4, 24, 27);
    ppc_addx(dst, dst, RCPU, 0, 0);
}

inline void Compiler::clear_c1()
{
    ppc_lhz(R3, RCPU, OFF_FSW);
    rlwinm(R3, R3, 0, 23, 21);
    ppc_sth(R3, RCPU, OFF_FSW);
}

// FPU last-instruction pointers, as the interpreter keeps them for non-control instructions
void Compiler::x87_pointers(const Item &it)
{
    const Insn &in = it.in;
    li(R3, (int32_t)(((in.op & 7) << 8) | (in.mod << 6) | (in.reg << 3) | in.rm));
    ppc_sth(R3, RCPU, OFF_FOP);
    li32(R3, it.eip);
    ppc_stw(R3, RCPU, OFF_FIP);
    ppc_lhz(R3, RCPU, OFF_SEL + 2 * CS);
    ppc_sth(R3, RCPU, OFF_FCS);
    if (in.mod != 3) {
        ppc_stw(T0, RCPU, OFF_FDP);
        ppc_lhz(R3, RCPU, OFF_SEL + 2 * (in.ss_default ? SS : DS));
        ppc_sth(R3, RCPU, OFF_FDS);
    }
}

// fld m64 / fst m64 / fstp m64 inline (the same rules as x87/fast.cpp: exceptions masked, the double a normal
// number or zero, exactly representable; stack slot free / full). Guards branch to `slow`.
void Compiler::x87_inline_m64(const Item &it, std::vector<uint32_t *> &slow)
{
    const Insn &in = it.in;
    // exceptions masked
    ppc_lhz(R3, RCPU, OFF_FCW);
    ppc_andi(R3, R3, 0x3F);
    ppc_cmpi(0, R3, 0x3F, 0);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    ppc_lbz(R4, RCPU, OFF_FTOP);
    ppc_lbz(R5, RCPU, OFF_FEMPTY);
    if (in.reg == 0) {  // fld m64: push
        ppc_addi(R4, R4, (u32)-1);
        rlwinm(R4, R4, 0, 29, 31);  // new top
        ppc_srwx(R6, R5, R4, 0);
        ppc_andi(R6, R6, 1);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));  // slot not empty: stack overflow
        fast_range(T0, 8, false, slow);
        ppc_lwbrx(R7, RRAM, R12);  // low word
        ppc_addi(R12, R12, 4);
        ppc_lwbrx(R8, RRAM, R12);  // high word
        rlwinm(R9, R8, 12, 21, 31);  // exponent
        ppc_cmpi(0, R9, 0x7FF, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));  // NaN / infinity
        ppc_cmpi(0, R9, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        rlwinm(R10, R8, 11, 1, 20);  // significand: 1.mantissa << 11
        ppc_oris(R10, R10, 0x8000);
        ppc_rlwimix(R10, R7, 11, 21, 31, 0);
        rlwinm(R11, R7, 11, 0, 20);
        ppc_addi(R9, R9, 16383 - 1023);
        uint32_t *have = b_fwd();
        bind(zero);
        rlwinm(R0, R8, 0, 12, 31);
        ppc_orx(R0, R0, R7, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // denormal
        li(R10, 0);
        li(R11, 0);
        li(R9, 0);
        bind(have);
        ppc_rlwimix(R9, R8, 16, 16, 16, 0);  // sign
        rlwinm(R12, R4, 4, 24, 27);         // physical slot * 16
        ppc_addx(R12, R12, RCPU, 0, 0);
        ppc_stw(R10, R12, OFF_FST);
        ppc_stw(R11, R12, OFF_FST + 4);
        ppc_sth(R9, R12, OFF_FST + 8);
        ppc_stb(R4, RCPU, OFF_FTOP);
        li(R6, 1);
        ppc_slwx(R6, R6, R4, 0);
        ppc_andcx(R5, R5, R6, 0);
        ppc_stb(R5, RCPU, OFF_FEMPTY);
    } else {  // fst / fstp m64: st0 must be full and exactly a double
        ppc_srwx(R6, R5, R4, 0);
        ppc_andi(R6, R6, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // empty: stack underflow
        rlwinm(R12, R4, 4, 24, 27);
        ppc_addx(R12, R12, RCPU, 0, 0);
        ppc_lwz(R10, R12, OFF_FST);
        ppc_lwz(R11, R12, OFF_FST + 4);
        ppc_lhz(R9, R12, OFF_FST + 8);
        rlwinm(R7, R9, 0, 17, 31);  // exponent
        ppc_cmpi(0, R7, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        ppc_cmpi(0, R10, 0, 0);
        slow.push_back(bc_fwd(BO_FALSE, CR_LT));  // integer bit clear: unnormal
        ppc_andi(R0, R11, 0x7FF);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // more than 53 bits
        ppc_addi(R7, R7, (u32)-(16383 - 1023));
        ppc_addi(R0, R7, (u32)-1);
        ppc_cmpli(0, R0, 2045, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_GT));  // outside the double exponent range
        // high word: sign | exponent << 20 | sig bits 62..43; low word: sig bits 42..11
        rlwinm(R8, R10, 21, 12, 31);
        ppc_rlwimix(R8, R7, 20, 1, 11, 0);
        ppc_rlwimix(R8, R9, 16, 0, 0, 0);
        rlwinm(R7, R11, 21, 11, 31);
        ppc_rlwimix(R7, R10, 21, 0, 10, 0);
        uint32_t *have = b_fwd();
        bind(zero);
        ppc_orx(R0, R10, R11, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // pseudo-denormal / denormal
        rlwinm(R8, R9, 16, 0, 0);
        li(R7, 0);
        bind(have);
        fast_range(T0, 8, true, slow);
        ppc_stwbrx(R7, RRAM, R12);
        ppc_addi(R12, R12, 4);
        ppc_stwbrx(R8, RRAM, R12);
        if (in.reg == 3) {  // pop
            ppc_lbz(R4, RCPU, OFF_FTOP);
            ppc_lbz(R5, RCPU, OFF_FEMPTY);
            li(R6, 1);
            ppc_slwx(R6, R6, R4, 0);
            ppc_orx(R5, R5, R6, 0);
            ppc_stb(R5, RCPU, OFF_FEMPTY);
            ppc_addi(R4, R4, 1);
            rlwinm(R4, R4, 0, 29, 31);
            ppc_stb(R4, RCPU, OFF_FTOP);
        }
    }
    // C1 = 0 (no rounding)
    ppc_lhz(R3, RCPU, OFF_FSW);
    rlwinm(R3, R3, 0, 23, 21);
    ppc_sth(R3, RCPU, OFF_FSW);
    x87_pointers(it);
}

// fld st(i), fxch st(i), fst / fstp st(i): copies with the stack checks (no value checks, no exceptions)
void Compiler::x87_inline_reg(const Item &it, std::vector<uint32_t *> &slow)
{
    const Insn &in = it.in;
    const unsigned i = in.rm;
    ppc_lbz(R4, RCPU, OFF_FTOP);
    ppc_lbz(R5, RCPU, OFF_FEMPTY);
    if (in.op == 0xD9 && in.reg == 0) {  // fld st(i): push a copy
        x87_slot(R4, i, R7, true, slow);
        ppc_addi(R8, R4, (u32)-1);
        rlwinm(R8, R8, 0, 29, 31);  // new top
        ppc_srwx(R0, R5, R8, 0);
        ppc_andi(R0, R0, 1);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));  // overflow
        rlwinm(R9, R8, 4, 24, 27);
        ppc_addx(R9, R9, RCPU, 0, 0);
        ppc_lwz(R10, R7, OFF_FST);
        ppc_lwz(R11, R7, OFF_FST + 4);
        ppc_lhz(R3, R7, OFF_FST + 8);
        ppc_stw(R10, R9, OFF_FST);
        ppc_stw(R11, R9, OFF_FST + 4);
        ppc_sth(R3, R9, OFF_FST + 8);
        ppc_stb(R8, RCPU, OFF_FTOP);
        li(R6, 1);
        ppc_slwx(R6, R6, R8, 0);
        ppc_andcx(R5, R5, R6, 0);
        ppc_stb(R5, RCPU, OFF_FEMPTY);
    } else if (in.op == 0xD9) {  // fxch st(i)
        x87_slot(R4, 0, R7, true, slow);
        x87_slot(R4, i, R8, true, slow);
        ppc_lwz(R9, R7, OFF_FST);
        ppc_lwz(R10, R7, OFF_FST + 4);
        ppc_lhz(R11, R7, OFF_FST + 8);
        ppc_lwz(R3, R8, OFF_FST);
        ppc_lwz(R6, R8, OFF_FST + 4);
        ppc_lhz(R0, R8, OFF_FST + 8);
        ppc_stw(R3, R7, OFF_FST);
        ppc_stw(R6, R7, OFF_FST + 4);
        ppc_sth(R0, R7, OFF_FST + 8);
        ppc_stw(R9, R8, OFF_FST);
        ppc_stw(R10, R8, OFF_FST + 4);
        ppc_sth(R11, R8, OFF_FST + 8);
    } else {  // DD: fst / fstp st(i)
        x87_slot(R4, 0, R7, true, slow);
        ppc_addi(R6, R4, i);
        rlwinm(R6, R6, 0, 29, 31);
        rlwinm(R8, R6, 4, 24, 27);
        ppc_addx(R8, R8, RCPU, 0, 0);
        ppc_lwz(R9, R7, OFF_FST);
        ppc_lwz(R10, R7, OFF_FST + 4);
        ppc_lhz(R11, R7, OFF_FST + 8);
        ppc_stw(R9, R8, OFF_FST);
        ppc_stw(R10, R8, OFF_FST + 4);
        ppc_sth(R11, R8, OFF_FST + 8);
        li(R3, 1);
        ppc_slwx(R3, R3, R6, 0);
        ppc_andcx(R5, R5, R3, 0);  // st(i) full
        if (in.reg == 3) {         // pop: st0's slot empty, top + 1
            li(R3, 1);
            ppc_slwx(R3, R3, R4, 0);
            ppc_orx(R5, R5, R3, 0);
            ppc_addi(R4, R4, 1);
            rlwinm(R4, R4, 0, 29, 31);
            ppc_stb(R4, RCPU, OFF_FTOP);
        }
        ppc_stb(R5, RCPU, OFF_FEMPTY);
    }
    clear_c1();
    x87_pointers(it);
}

// fld m32: exact (normal or zero floats only)
void Compiler::x87_inline_m32(const Item &it, std::vector<uint32_t *> &slow)
{
    ppc_lhz(R3, RCPU, OFF_FCW);
    ppc_andi(R3, R3, 0x3F);
    ppc_cmpi(0, R3, 0x3F, 0);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    ppc_lbz(R4, RCPU, OFF_FTOP);
    ppc_lbz(R5, RCPU, OFF_FEMPTY);
    ppc_addi(R4, R4, (u32)-1);
    rlwinm(R4, R4, 0, 29, 31);
    ppc_srwx(R6, R5, R4, 0);
    ppc_andi(R6, R6, 1);
    slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
    fast_range(T0, 4, false, slow);
    ppc_lwbrx(R8, RRAM, R12);
    rlwinm(R9, R8, 9, 24, 31);  // exponent
    ppc_cmpi(0, R9, 0xFF, 0);
    slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
    ppc_cmpi(0, R9, 0, 0);
    uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
    rlwinm(R10, R8, 8, 1, 23);  // mantissa << 8 below the integer bit
    ppc_oris(R10, R10, 0x8000);
    ppc_addi(R9, R9, 16383 - 127);
    uint32_t *have = b_fwd();
    bind(zero);
    ppc_rlwinmx(R0, R8, 0, 9, 31, 1);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // denormal
    li(R10, 0);
    li(R9, 0);
    bind(have);
    ppc_rlwimix(R9, R8, 16, 16, 16, 0);  // sign
    rlwinm(R12, R4, 4, 24, 27);
    ppc_addx(R12, R12, RCPU, 0, 0);
    li(R11, 0);
    ppc_stw(R10, R12, OFF_FST);
    ppc_stw(R11, R12, OFF_FST + 4);
    ppc_sth(R9, R12, OFF_FST + 8);
    ppc_stb(R4, RCPU, OFF_FTOP);
    li(R6, 1);
    ppc_slwx(R6, R6, R4, 0);
    ppc_andcx(R5, R5, R6, 0);
    ppc_stb(R5, RCPU, OFF_FEMPTY);
    clear_c1();
    x87_pointers(it);
}

// fadd / fmul / fsub / fsubr / fdiv / fdivr in the D8 / DC / DE forms (memory m32 / m64, st(i)) with exact results:
// operands limited to |x| in [2^-450, 2^450] or zero, so nothing overflows or underflows and the error terms
// (TwoSum, fused multiply-subtract) are exact; C1 = rounded away from zero, PE = inexact (as x87/fast.cpp).
void Compiler::x87_inline_arith(const Item &it, std::vector<uint32_t *> &slow)
{
    const Insn &in = it.in;
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7;
    const bool mem = in.mod != 3;
    unsigned k = (mem || op == 0) ? in.reg : swap_k[in.reg];
    const bool pop = op == 6;
    // control: masks, nearest, 53-bit
    ppc_lhz(R3, RCPU, OFF_FCW);
    ppc_andi(R3, R3, 0x0F3F);
    ppc_cmpi(0, R3, 0x023F, 0);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    ppc_lbz(R4, RCPU, OFF_FTOP);
    ppc_lbz(R5, RCPU, OFF_FEMPTY);
    // destination slot (st0, or st(i) for the DC / DE register forms) in T2; source value
    const unsigned di = (mem || op == 0) ? 0 : in.rm, si = (mem || op == 0) ? in.rm : 0;
    x87_slot(R4, di, T2, true, slow);
    f80_bits(T2, OFF_FST, R7, R8, slow);  // a: R7 hi, R8 lo
    ppc_stw(R7, RCTX, CTX_SCR);
    ppc_stw(R8, RCTX, CTX_SCR + 4);
    if (mem) {
        if (op == 4) {  // m64
            fast_range(T0, 8, false, slow);
            ppc_lwbrx(R8, RRAM, R12);
            ppc_addi(R12, R12, 4);
            ppc_lwbrx(R7, RRAM, R12);
            dbits_window(R7, R8, R9, slow);
        } else {  // m32 -> double bits
            fast_range(T0, 4, false, slow);
            ppc_lwbrx(R6, RRAM, R12);
            rlwinm(R9, R6, 9, 24, 31);
            ppc_cmpi(0, R9, 0xFF, 0);
            slow.push_back(bc_fwd(BO_TRUE, CR_EQ));  // NaN / infinity
            ppc_cmpi(0, R9, 0, 0);
            uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
            ppc_addi(R9, R9, (u32)-(127 - 1023 + 573));
            ppc_cmpli(0, R9, 900, 0);
            slow.push_back(bc_fwd(BO_TRUE, CR_GT));
            ppc_addi(R9, R9, 573);
            rlwinm(R7, R6, 29, 12, 31);           // mantissa >> 3
            ppc_rlwimix(R7, R9, 20, 1, 11, 0);    // exponent
            ppc_rlwimix(R7, R6, 0, 0, 0, 0);      // sign
            rlwinm(R8, R6, 29, 0, 2);             // mantissa << 29
            uint32_t *done = b_fwd();
            bind(zero);
            ppc_rlwinmx(R0, R6, 0, 9, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            rlwinm(R7, R6, 0, 0, 0);
            li(R8, 0);
            bind(done);
        }
    } else {
        x87_slot(R4, si, T3, true, slow);
        f80_bits(T3, OFF_FST, R7, R8, slow);
    }
    ppc_stw(R7, RCTX, CTX_SCR + 8);
    ppc_stw(R8, RCTX, CTX_SCR + 12);
    // x = a, y = b (reversed forms swap); 1 = x, 2 = y
    const bool rev = k == 5 || k == 7;
    ppc_lfd(rev ? 2 : 1, RCTX, CTX_SCR);
    ppc_lfd(rev ? 1 : 2, RCTX, CTX_SCR + 8);
    if (rev) k = k == 5 ? 4 : 6;
    if (k == 6) {  // zero divisor: the interpreter (ZE / IE)
        ppc_lwz(R3, RCTX, rev ? CTX_SCR : CTX_SCR + 8);
        ppc_lwz(R6, RCTX, rev ? CTX_SCR + 4 : CTX_SCR + 12);
        rlwinm(R3, R3, 0, 1, 31);
        ppc_orx(R3, R3, R6, 1);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
    }
    // result in f3, exact error in f4
    if (k == 0 || k == 4) {
        if (k == 4) ppc_fnegx(2, 2, 0);
        ppc_faddx(3, 1, 2, 0);
        ppc_fsubx(5, 3, 1, 0);   // t1 = s - x
        ppc_fsubx(6, 3, 5, 0);   // t2 = s - t1
        ppc_fsubx(6, 1, 6, 0);   // t3 = x - t2
        ppc_fsubx(5, 2, 5, 0);   // t4 = y - t1
        ppc_faddx(4, 6, 5, 0);   // err = t3 + t4
    } else if (k == 1) {
        ppc_fmulx(3, 1, 2, 0);
        ppc_fmsubx(4, 1, 3, 2, 0);   // x*y - s
    } else {
        ppc_fdivx(3, 1, 2, 0);
        ppc_fnmsubx(4, 3, 1, 2, 0);  // x - s*y
    }
    ppc_stfd(3, RCTX, CTX_SCR + 16);
    ppc_stfd(4, RCTX, CTX_SCR + 24);
    ppc_lwz(R7, RCTX, CTX_SCR + 16);
    ppc_lwz(R8, RCTX, CTX_SCR + 20);
    // F80 of the result (normal or zero inside the window)
    rlwinm(R9, R7, 12, 21, 31);
    ppc_cmpi(0, R9, 0, 0);
    uint32_t *rzero = bc_fwd(BO_TRUE, CR_EQ);
    rlwinm(R10, R7, 11, 1, 20);
    ppc_oris(R10, R10, 0x8000);
    ppc_rlwimix(R10, R8, 11, 21, 31, 0);
    rlwinm(R11, R8, 11, 0, 20);
    ppc_addi(R9, R9, 16383 - 1023);
    uint32_t *rdone = b_fwd();
    bind(rzero);
    li(R10, 0);
    li(R11, 0);
    bind(rdone);
    ppc_rlwimix(R9, R7, 16, 16, 16, 0);
    // status: PE if the error is nonzero; C1 if it has the other sign than the result (division: than x)
    ppc_lwz(R3, RCTX, CTX_SCR + 24);
    ppc_lwz(R6, RCTX, CTX_SCR + 28);
    rlwinm(R0, R3, 0, 1, 31);
    ppc_orx(R0, R0, R6, 1);
    ppc_lhz(R6, RCPU, OFF_FSW);
    rlwinm(R6, R6, 0, 23, 21);  // C1 = 0
    uint32_t *exact = bc_fwd(BO_TRUE, CR_EQ);
    ppc_ori(R6, R6, 0x20);
    if (k == 6) ppc_lwz(R0, RCTX, rev ? CTX_SCR + 8 : CTX_SCR);  // x
    else mr(R0, R7);
    ppc_xorx(R0, R0, R3, 0);
    rlwinm(R0, R0, 10, 22, 22);  // sign difference -> C1 (0x200)
    ppc_orx(R6, R6, R0, 0);
    bind(exact);
    // commit
    ppc_stw(R10, T2, OFF_FST);
    ppc_stw(R11, T2, OFF_FST + 4);
    ppc_sth(R9, T2, OFF_FST + 8);
    ppc_sth(R6, RCPU, OFF_FSW);
    if (pop) {
        ppc_lbz(R4, RCPU, OFF_FTOP);
        ppc_lbz(R5, RCPU, OFF_FEMPTY);
        li(R3, 1);
        ppc_slwx(R3, R3, R4, 0);
        ppc_orx(R5, R5, R3, 0);
        ppc_stb(R5, RCPU, OFF_FEMPTY);
        ppc_addi(R4, R4, 1);
        rlwinm(R4, R4, 0, 29, 31);
        ppc_stb(R4, RCPU, OFF_FTOP);
    }
    x87_pointers(it);
}

// fnstcw m16 and fldcw m16 inline (they are not run forms); false: not one of them
bool Compiler::x87_control(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    if (o == 0xD9 && in.mod != 3 && in.reg == 7) {  // fnstcw m16 (C runtime float-to-int: ~26k a 5 s in one game)
        ea(in);
        ppc_lhz(T1, RCPU, OFF_FCW);
        store(2, T0, T1);
        return true;
    }
    if (o == 0xD9 && in.mod != 3 && in.reg == 5) {  // fldcw m16, as x86_x87.cpp: cw, then ES / B from the masks
        ea(in);
        load(2, T0, T1);
        li32(R5, 0x1F3F);
        ppc_andx(T1, T1, R5, 0);
        ppc_ori(T1, T1, 0x40);
        ppc_sth(T1, RCPU, OFF_FCW);
        ppc_lhz(R3, RCPU, OFF_FSW);
        ppc_andcx(R4, R3, T1, 0);
        ppc_andi(R4, R4, 0x3F);         // cr0.eq: no unmasked exception pending
        li32(R5, 0x7F7F);
        ppc_andx(R3, R3, R5, 0);        // ES (0x80) and B (0x8000) cleared
        uint32_t *none = bc_fwd(BO_TRUE, CR_EQ);
        ppc_ori(R3, R3, 0x8080);
        bind(none);
        ppc_sth(R3, RCPU, OFF_FSW);
        return true;
    }
    return false;
}

// x87: inline forms, then the fast helper (jit/x87/fast.cpp), else the interpreter
bool Compiler::x87(const Item &it)
{
    const Insn &in = it.in;
    if (x87ch_on()) x87ch_break_emit(X87CH_INLINE);  // an x87 instruction outside the runs reads Cpu.fpu
    if (in.op == 0xDF && in.mod == 3 && in.reg == 4 && in.rm == 0) {  // fnstsw ax (status word and TOP only)
        mr(R3, RCPU);
        call((const void *)h_fnstsw);
        set16(0, R3);
        return true;
    }
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return false;
        ea(in);
    }
    // inline forms: the ones x87_inline_mask selects (1 fld m32, 2 m64 load / store, 4 register
    // moves, 8 arithmetic): the hottest forms inline without the whole inline set's code size (the old churn)
    const unsigned im = j.x87_inline_mask;
    if (im) {
        std::vector<uint32_t *> slow;
        bool did = true;
        const uint32_t k0 = cur_k, dirty0 = dirty;
        if ((im & 2) && in.op == 0xDD && in.mod != 3 && (in.reg == 0 || in.reg == 2 || in.reg == 3)) x87_inline_m64(it, slow);
        else if ((im & 1) && in.op == 0xD9 && in.mod != 3 && in.reg == 0) x87_inline_m32(it, slow);
        else if ((im & 4) && in.mod == 3 && ((in.op == 0xD9 && in.reg <= 1) || (in.op == 0xDD && (in.reg == 2 || in.reg == 3))))
            x87_inline_reg(it, slow);
        else if ((im & 8) && (in.op == 0xD8 || in.op == 0xDC || (in.op == 0xDE && in.mod == 3)) && in.reg != 2 && in.reg != 3)
            x87_inline_arith(it, slow);
        else did = false;
        if (did) {  // the slow path goes to the cold section; afterwards the state is what it leaves (reload)
            x87_cold.push_back({slow, here(), k0, dirty0, it});
            guard_reg = -1;
            if (x87_writes_eflags(in)) fstate = F_EFLAGS;
            return true;
        }
    }
    x87_slow(it);
    if (x87_writes_eflags(in)) fstate = F_EFLAGS;
    return true;
}

// an x87 instruction through the C fast helper, else the interpreter
void Compiler::x87_slow(const Item &it)
{
    const Insn &in = it.in;
    mr(R3, RCPU);
    li32(R4, (uint32_t)(uintptr_t)&b->insns[insn_base + cur_k]);
    if (in.mod != 3) mr(R5, T0);
    else li(R5, 0);
    li32(R6, it.eip);
    call((const void *)h_x87);
    ppc_cmpi(0, R3, 0, 0);
    uint32_t *done = bc_fwd(BO_FALSE, CR_EQ);
    sync();
    interp_call(it);
    reload();
    bind(done);
}

}  // namespace jit
}  // namespace x86
