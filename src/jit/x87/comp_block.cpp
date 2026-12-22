// Compiler: block runs. An x87 run that also holds the integer instructions between its x87 instructions, so the
// x87 stack stays in FPRs across them instead of being written back and reloaded at every `mov`. The interface to
// the rest of the compiler is in compiler.h (x87_block_run, emit_item, x87_snap_at / x87_snaps, emit_x87_block_cold).
//
// How it stays exact:
//  - the stack lives in callee-saved FPRs (f19-f26; the status sums in f27-f29), so helper calls made by the
//    integer instructions (slow memory paths, the interpreter) keep it; the entry trampoline saves them per run();
//  - the x87 instructions go through x87_run_step, with its guards;
//  - every way out of the block from inside the run writes the guest FPU first: the exit stubs of integer items
//    commit the model recorded for their item (emit_stubs), the run's end commits inline, and a failed x87 guard or
//    a refused prologue commits, runs that one instruction exactly (x87_slow) and leaves at the next instruction.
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

// the memory operand's address (T0) for fdp, in a context slot (T4 belongs to integer code)
void Compiler::x87_note_fdp(const X87Model &)
{
    ppc_stw(T0, RCTX, CTX_X87 + 96);
}

// integer instructions a block run may hold: plain ALU / move / stack / shift / multiply-divide / string / bit
// forms that neither branch nor touch the FPU, MMX or system state (anything else ends the run)
bool Compiler::x87_block_int_ok(const Item &it) const
{
    const Insn &in = it.in;
    if (it.side) return true;  // H1: a side jcc (its exit stub commits the run)
    if (in.lock || is_control_flow(in)) return false;
    const unsigned op = in.op;
    if (op < 0x100) {
        if (op <= 0x3F) return !(op == 0x06 || op == 0x07 || op == 0x0E || op == 0x16 || op == 0x17 || op == 0x1E || op == 0x1F);
        if (op >= 0x40 && op <= 0x61) return true;  // inc / dec / push / pop (pusha / popa)
        if (op == 0x68 || op == 0x69 || op == 0x6A || op == 0x6B) return true;
        if (op >= 0x80 && op <= 0x8B) return true;  // ALU imm, test, xchg, mov
        if (op == 0x8D) return true;                // lea
        if (op >= 0x90 && op <= 0x99) return true;  // nop / xchg / cwde / cdq
        if (op == 0x9E || op == 0x9F) return true;  // sahf / lahf (FNSTSW AX consumers)
        if (op >= 0xA0 && op <= 0xAF) return true;  // mov moffs, string instructions
        if (op >= 0xB0 && op <= 0xBF) return true;  // mov imm
        if (op == 0xC0 || op == 0xC1 || (op >= 0xD0 && op <= 0xD3)) return true;  // shifts / rotates
        if (op == 0xC6 || op == 0xC7) return true;
        if (op == 0xF6 || op == 0xF7) return true;  // test / not / neg / mul / div (a #DE faults through a stub)
        if (op == 0xFE || (op == 0xFF && in.reg <= 1)) return true;  // inc / dec m
        return false;
    }
    if (op >= 0x140 && op <= 0x14F) return true;  // cmov
    if (op >= 0x190 && op <= 0x19F) return true;  // setcc
    if (op == 0x1A3 || op == 0x1AB || op == 0x1B3 || op == 0x1BB || op == 0x1BA) return true;  // bt / bts / btr / btc
    if (op == 0x1A4 || op == 0x1A5 || op == 0x1AC || op == 0x1AD) return true;  // shld / shrd
    if (op == 0x1AF || op == 0x1B6 || op == 0x1B7 || op == 0x1BE || op == 0x1BF) return true;  // imul, movzx / movsx
    if (op == 0x1BC || op == 0x1BD || op == 0x1C0 || op == 0x1C1) return true;  // bsf / bsr, xadd
    if (op >= 0x1C8 && op <= 0x1CF) return true;  // bswap
    return false;
}

// leave the block after item k (its instruction done by x87_slow): eip = the next one
void Compiler::x87_block_exit_after(size_t k)
{
    li32(R0, items[k].next);
    ppc_stw(R0, RCPU, OFF_EIP);
    addi32(RBUDGET, RBUDGET, (int32_t)(b->ninsn - (uint32_t)(k + 1)));
    li(R3, EXIT_DISPATCH);
    b_to(j.exit_);
}

// a block run from items[k0] (an x87 item): the items compiled, 0 for none
size_t Compiler::x87_block_run(size_t k0)
{
    if (x87_snap_at.size() != items.size()) x87_snap_at.assign(items.size(), -1);
    auto is_x87 = [](const Item &it) { return it.in.op >= 0xD8 && it.in.op <= 0xDF; };
    auto preload = [&](const X87Model &a) {
        X87Model p;
        p.need_full = a.need_full, p.need_empty = a.need_empty, p.load = a.load, p.rc_dep = a.rc_dep;
        for (unsigned r = 0; r < 8; r++)
            if ((a.load >> r) & 1) p.state[r] = 1, p.fpr[r] = (uint8_t)p.alloc();
        return p;
    };
    size_t limit = items.size() - 1 - k0;  // never the block's final item
    for (;;) {
        // the analysis: x87 items through the model, integer items by form; the run ends at its last x87 item
        X87Model a;
        size_t n = 0, end = 0, nx = 0, cand_nx = 0;
        while (n < limit) {
            const Item &it = items[k0 + n];
            if (it.followed) {  // H1: a jmp the block follows: no code, the run goes on
                n++;
                continue;
            }
            if (is_x87(it)) {
                if (x87_run_step(it, a, nullptr, n) <= 0) break;
                end = n + 1;
                cand_nx = ++nx;
            } else if (!x87_block_int_ok(it)) {
                break;
            }
            n++;
        }
        n = end;
        run_cand = (uint8_t)std::min<size_t>(cand_nx, 255);
        run_why = X87W_MODEL, run_end_op = 0, run_end_sub = 0;
        if (k0 + n < items.size()) {
            const Insn &e = items[k0 + n].in;
            run_end_op = (uint16_t)(e.op & 0x1FF);
            run_why = items[k0 + n].followed ? X87W_FOLLOWED : is_x87(items[k0 + n]) ? X87W_FORM : X87W_NONX87;
        }
        // the coverage batch: inside a block run 2 x87 instructions already pay for the prologue + commit
        if (nx < std::min<unsigned>(j.x87_run_min, 2)) return 0;
        // the emitted code loads first (other register choices than the analysis): the same steps again on that
        X87Model d = preload(a);
        size_t ok = 0;
        while (ok < n && (!is_x87(items[k0 + ok]) || x87_run_step(items[k0 + ok], d, nullptr, ok) > 0)) ok++;
        if (ok < n) { limit = ok; continue; }
        // the code
        X87RunCold rc;
        rc.k0 = k0, rc.n = n, rc.dirty = dirty;
        rc.dirty_at.assign(n, 0);
        x87_lean_plan(k0, n);
        X87Model m = preload(a);
        uint32_t *const pro0 = g_emit;
        PurpScope ps_enter(P_RELOAD_FPU);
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
        purp_set(P_BODY);  // (the run's body; ps_enter restores the outer purpose at the scope's end)
        if (j.profile) x87ch_start((uint32_t)(g_emit - pro0));
        if (j.profile && unit) {  // funit 3a: the last commit was this unit's, its state still live
            const uint32_t pw = (uint32_t)(g_emit - pro0);
            li32(R11, (uint32_t)(uintptr_t)g_fu_x87);
            ppc_lwz(R0, R11, 0);
            li32(R12, (uint32_t)(uintptr_t)b);
            ppc_cmp(0, R0, R12, 0);
            uint32_t *no1 = bc_fwd(BO_FALSE, CR_EQ);
            li32(R12, (uint32_t)(uintptr_t)g_x87ch);
            ppc_lwz(R0, R12, 0);
            ppc_cmpi(0, R0, 0, 0);
            uint32_t *no2 = bc_fwd(BO_TRUE, CR_EQ);
            ppc_lwz(R12, R11, 8);
            ppc_addi(R12, R12, 1);
            ppc_stw(R12, R11, 8);
            ppc_lwz(R12, R11, 12);
            ppc_lwz(R0, R11, 4);
            ppc_addx(R12, R12, R0, 0, 0);
            addi32(R12, R12, (int32_t)pw);
            ppc_stw(R12, R11, 12);
            bind(no1);
            bind(no2);
        }
        x87_block_n = 0;
        for (size_t i = 0; i < n; i++) {
            cur_k = (uint32_t)(k0 + i);
            const Item &it = items[cur_k];
            rc.dirty_at[i] = dirty;
            if (it.followed) {  // the jump itself: counted, no code
                j.stats.insns++;
                continue;
            }
            store_in_insn = false;
            ea_hoist = false;
            if (j.pc_map) b->pc_ops.push_back({(uint16_t)std::min<size_t>(g_emit - b->code, 0xFFFF), (uint16_t)(it.in.op & 0x1FF)});
            cur_seg_override = it.in.seg == FS || it.in.seg == GS;
            if (is_x87(it)) {
                flush_rec();  // x87 code uses the temporaries a pending record may sit in
                x87_run_step(it, m, &rc, i);
                x87_block_n++;
            } else {
                // its exits commit this model first (emit_stubs)
                x87_snap_at[cur_k] = (int)x87_snaps.size();
                x87_snaps.push_back(m);
                const unsigned op = it.in.op;
                const bool consumer = ((op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F)) ||
                                      ((op >= 0x190 && op <= 0x19F) && it.in.mod == 3) ||
                                      ((op >= 0x140 && op <= 0x14F) && it.in.mod == 3);
                if (!consumer) flush_rec();
                emit_item(it);
            }
        }
        uint32_t *const com0 = g_emit;
        x87_run_commit(m, false);
        if (j.profile) x87ch_commit((uint32_t)(g_emit - com0));
        if (j.profile && unit) {  // funit 3a: this unit committed (and how much)
            const uint32_t cw = (uint32_t)(g_emit - com0);
            li32(R11, (uint32_t)(uintptr_t)g_fu_x87);
            li32(R12, (uint32_t)(uintptr_t)b);
            ppc_stw(R12, R11, 0);
            li32(R12, cw);
            ppc_stw(R12, R11, 4);
        }
        rc.back = here();
        x87_runs_cold.push_back(std::move(rc));
        guard_reg = -1;
        return n;
    }
}

// a block run's cold code: the exact-zero checks, then each bail / the refused prologue: commit, the
// failing instruction through x87_slow, leave the block after it
void Compiler::emit_x87_block_cold(X87RunCold &rc)
{
    for (const X87Small &s : rc.smalls) {
        bind(s.br);
        uint32_t *to_bail = nullptr, *ok = nullptr, *ok2 = nullptr;
        switch (s.kind) {
        case 0:  // add / sub: an exact zero only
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
        case 1:  // mul: zero, from a zero operand
            ppc_fcmpu(1, s.v, 16);
            to_bail = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
            ppc_fcmpu(1, s.a, 16);
            ok = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
            ppc_fcmpu(1, s.b, 16);
            ok2 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
            rc.bails[s.bail].br.push_back(b_fwd());
            break;
        case 3:  // m32 bits (R8): zero
            rlwinm(R9, R8, 0, 1, 31);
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
    auto one_then_leave = [&](size_t idx) {
        cur_k = (uint32_t)(rc.k0 + idx);
        dirty = rc.dirty_at[idx];
        const Item &it = items[cur_k];
        if (it.in.mod != 3) { ea(it.in); ea_hoist = false; }
        x87_slow(it);
        x87_block_exit_after(cur_k);
    };
    if (!rc.to_chain0.empty()) {  // the prologue refused (control word, tags, a slot's value): nothing in FPRs yet
        for (uint32_t *p : rc.to_chain0) bind(p);
        one_then_leave(0);
    }
    for (const X87Bail &bl : rc.bails) {
        if (bl.br.empty() && bl.sites.empty()) continue;
        for (uint32_t *p : bl.br) bind(p);
        for (uint32_t *s : bl.sites) j.fault_sites_[(uint32_t)(uintptr_t)s] = (uint32_t)(uintptr_t)here();  // fastmem
        if (bl.m.any) x87_run_commit(bl.m, true);
        one_then_leave(bl.idx);
    }
}

}  // namespace jit
}  // namespace x86
