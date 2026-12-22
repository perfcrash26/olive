// Compiler: x87 runs (FPR-resident sequences, cold exits): entering and leaving them, chain profiling. The forms
// and one instruction of a run: x87/run_step.cpp; block runs span integer code (x87/comp_block.cpp)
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

#include <cmath>

namespace x86 {
namespace jit {

// x87_run_enter (x87/fast.cpp) emitted inline: the control word, the full / empty requirements against the tag bits
// rotated by TOP, and each loaded register F80 -> double into its context slot (to_d's rules exactly). A failed check
// branches to `refuse` (the instruction-by-instruction chain). Uses R3-R11 and cr0.
void Compiler::x87_run_enter_inline(const X87Model &m, std::vector<uint32_t *> &refuse)
{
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
    for (unsigned r = 0; r < 8; r++) {
        if (!((m.load >> r) & 1)) continue;
        const uint32_t slot = CTX_X87 + 8 * (3 + r);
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
    }
}

uint32_t g_x87ch[16];
uint32_t g_fu_x87[4];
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

// x87_run_commit (x87/fast.cpp) emitted inline: each written register double -> F80 (normal or zero: the run's
// guards), the tag bits and TOP, the status word (C1 cleared, PE sticky from the inexact sum f13, C1 from the last
// rounding error f12 against the value f11), and the last-instruction pointers. The doubles are in the context
// slots already (stored by x87_run_commit before this). Uses R3-R11, cr0, cr1.
void Compiler::x87_run_commit_inline(const X87Model &m)
{
    ppc_lbz(R5, RCPU, OFF_FTOP);
    uint32_t clr = 0, set = 0;
    for (unsigned r = 0; r < 8; r++) {
        const unsigned a = m.state[r];
        if (a == 1) clr |= 1u << r;
        else if (a >= 2) set |= 1u << r;
        if (!(a & 1)) continue;  // 1: a value, 3: a popped register's contents
        const uint32_t slot = CTX_X87 + 8 * (3 + r);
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
        ppc_lwz(R7, RCTX, CTX_X87 + 96);
        ppc_stw(R7, RCPU, OFF_FDP);
        ppc_lhz(R6, RCPU, OFF_SEL + 2 * (m.mem_ss ? SS : DS));
        ppc_sth(R6, RCPU, OFF_FDS);
    }
}

// the model's state into the guest FPU (x87_run_commit in x87/fast.cpp)
void Compiler::x87_run_commit(const X87Model &m, bool bail)
{
    if (!m.any) return;  // nothing ran yet (a run can open with FNSTSW AX): the guest FPU is unchanged
    PurpScope ps(P_COMMIT_FPU);
    uint32_t desc = (m.vt << 16) | (m.c1_pair ? 1u << 19 : 0) | (bail ? 1u << 20 : 0) | (m.cc_set ? 1u << 21 : 0);
    for (unsigned r = 0; r < 8; r++) {
        if (m.state[r] == 1 || m.state[r] == 3) ppc_stfd(m.fpr[r], RCTX, CTX_X87 + 8 * (3 + r));
        desc |= (uint32_t)m.state[r] << (2 * r);  // 1 write, 2 empty, 3 write and empty
    }
    ppc_stfd(m.fsum(), RCTX, CTX_X87);
    if (m.c1_pair) { ppc_stfd(m.c1val(), RCTX, CTX_X87 + 8); ppc_stfd(m.ferr(), RCTX, CTX_X87 + 16); }
    // inline only on the run's own exit: every bail point has its own model, and an inline commit at each of them
    // filled the 32 MB code cache (flushes every few seconds, 0.5 fps on the console: batch b1)
    if (x87_inline() && !bail) { x87_run_commit_inline(m); return; }
    mr(R3, RCPU);
    li32(R4, desc);
    li32(R5, m.fop | (m.has_mem ? 1u << 16 : 0) | (m.mem_ss ? 1u << 17 : 0));
    li32(R6, m.fip);
    ppc_lwz(R7, RCTX, CTX_X87 + 96);
    ppc_addi(R8, RCTX, CTX_X87);
    call((const void *)&::x86::jit::x87_run_commit);
}

// after the block body: each block run's cold code (x87/comp_block.cpp)
void Compiler::emit_x87_runs_cold()
{
    for (X87RunCold &rc : x87_runs_cold) emit_x87_block_cold(rc);
}

}  // namespace jit
}  // namespace x86
