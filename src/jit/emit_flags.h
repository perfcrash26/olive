// Compiler: the lazy flag record (inline bodies). A flag-producing instruction leaves a record (kind, operands,
// result) instead of EFLAGS, in registers while the next consumer can read it there (pend), else in Cpu::lf_*;
// cond() turns a condition code into a PowerPC branch on that record, or on EFLAGS through h_cond.
#pragma once
#include "jit/compiler.h"
#include "jit/helpers.h"
#include "jit/jit_prof.h"

namespace x86 {
namespace jit {

inline void Compiler::store_rec(uint32_t kind, u32 a, u32 bv, u32 r)
{
    PurpScope ps(P_COMMIT_FLAGS);
    li(R0, (int32_t)kind);
    ppc_stw(R0, RCPU, OFF_LFK);
    if (pend && pend_undo) {  // rebuild a and b from the result (only R0: flushes happen between instructions)
        ppc_addi(R0, r, (u32)pend_undo);
        ppc_stw(R0, RCPU, OFF_LFA);
        li(R0, 1);
        ppc_stw(R0, RCPU, OFF_LFB);
        ppc_stw(r, RCPU, OFF_LFR);
        return;
    }
    ppc_stw(a, RCPU, OFF_LFA);
    ppc_stw(bv, RCPU, OFF_LFB);
    ppc_stw(r, RCPU, OFF_LFR);
}

inline void Compiler::record(uint32_t kind, u32 a, u32 bv, u32 r, bool eager)
{
    pend = false;
    pend_undo = 0;
    if (eager || store_in_insn || !is_temp(a) || !is_temp(bv) || !is_temp(r)) store_rec(kind, a, bv, r);
    else { pend = true; pend_a = a; pend_b = bv; pend_r = r; }
    fstate = F_REC;
    fkind = kind;
}

// a stub's saved pending record into Cpu::lf_* (fstate as at the branch)
inline void Compiler::store_pend(const PendRec &p)
{
    const bool p0 = pend;
    const int32_t u0 = pend_undo;
    pend = true, pend_undo = p.undo;
    store_rec(p.kind, p.a, p.b, p.r);
    pend = p0, pend_undo = u0;
}

inline void Compiler::flush_rec()
{
    if (!pend) return;
    store_rec(fkind, pend_a, pend_b, pend_r);
    pend = false;
}

// mul / imul: CF and OF are set from the product and SF / ZF / AF / PF are undefined, so the previous flags are
// dead: drop the record (no materialize) and make EFLAGS authoritative; the caller then writes CF / OF into it.
// jitprof: these call_materialize calls were 99.9 % of all in a Bink video (~0.6 M a 5 s, ~14 % of core 1)
inline void Compiler::flags_for_cf_of()
{
    if (fstate == F_EFLAGS) return;
    pend = false;
    li(R0, 0);
    ppc_stw(R0, RCPU, OFF_LFK);  // no record: EFLAGS holds the flags (the arithmetic ones stale = undefined)
    fstate = F_EFLAGS;
}

// nobody reads these flags
inline void Compiler::drop_rec()
{
    if (!pend) return;
    pend = false;
    fstate = F_UNKNOWN;  // memory holds an older record
}

// CF (0/1) into d when the record's kind is known only at run time (an earlier block's; fstate F_UNKNOWN): the
// same formulas as get_cf, picked by Cpu.lf_kind: subtract a < b, add r < a, logic 0, inc / dec / no record the
// EFLAGS bit; other kinds (shifts, adc / sbb records ...) through the materializer. Scratch r3 r4 r6 r7; d last.
// In a Bink video an h_materialize at such block starts was ~14 % of core 1
inline void Compiler::cf_runtime(u32 d)
{
    ppc_lwz(R6, RCPU, OFF_LFK);
    rlwinm(R7, R6, 30, 2, 31);  // the record's operation (kind >> 2)
    ppc_cmpi(1, R7, LF_SUB, 0);
    uint32_t *not_sub = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
    ppc_lwz(R3, RCPU, OFF_LFA);
    ppc_lwz(R4, RCPU, OFF_LFB);
    ppc_cmpl(0, R3, R4, 0);  // a < b
    uint32_t *have_cr = b_fwd();
    bind(not_sub);
    ppc_cmpi(1, R7, LF_ADD, 0);
    uint32_t *not_add = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
    ppc_lwz(R3, RCPU, OFF_LFA);
    ppc_lwz(R4, RCPU, OFF_LFR);
    ppc_cmpl(0, R4, R3, 0);  // r < a
    uint32_t *have_cr2 = b_fwd();
    bind(not_add);
    ppc_cmpi(1, R7, LF_LOGIC, 0);
    uint32_t *not_logic = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
    li(d, 0);
    uint32_t *done_logic = b_fwd();
    bind(not_logic);
    ppc_cmpi(1, R7, LF_INC, 0);
    uint32_t *is_eflags = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
    ppc_cmpi(1, R7, LF_DEC, 0);
    uint32_t *is_eflags2 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
    ppc_cmpi(1, R7, LF_NONE, 0);
    uint32_t *is_eflags3 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
    if (j.profile) flagprof_emit(0, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 17);
    mr(R3, RCPU);
    call((const void *)h_materialize);
    bind(is_eflags), bind(is_eflags2), bind(is_eflags3);
    ppc_lwz(d, RCPU, OFF_EFLAGS);
    rlwinm(d, d, 0, 31, 31);
    uint32_t *done_eflags = b_fwd();
    bind(have_cr), bind(have_cr2);
    ppc_mfcr(d);
    rlwinm(d, d, 1, 31, 31);  // CR0.LT
    bind(done_logic), bind(done_eflags);
}

// EFLAGS.CF (0/1) into d
inline void Compiler::get_cf(u32 d)
{
    flush_rec();
    if (fstate == F_REC) {
        const unsigned op = fkind >> 2;
        if (op == LF_SUB || op == LF_ADD) {
            ppc_lwz(R3, RCPU, OFF_LFA);
            if (op == LF_SUB) { ppc_lwz(R4, RCPU, OFF_LFB); ppc_cmpl(0, R3, R4, 0); }  // a < b
            else { ppc_lwz(R4, RCPU, OFF_LFR); ppc_cmpl(0, R4, R3, 0); }              // r < a
            ppc_mfcr(d);
            rlwinm(d, d, 1, 31, 31);  // CR0.LT
            return;
        }
        if (op == LF_LOGIC) { li(d, 0); return; }
        if (op != LF_INC && op != LF_DEC) call_materialize();
    } else if (fstate == F_UNKNOWN) {
        cf_runtime(d);
        return;
    } else if (fstate != F_EFLAGS) {
        call_materialize();
    }
    ppc_lwz(d, RCPU, OFF_EFLAGS);
    rlwinm(d, d, 0, 31, 31);
}

// jitprof: g_flagprof[table][idx]++ (r0 / r11: around a call)
inline void Compiler::flagprof_emit(unsigned table, unsigned idx)
{
    li32(R11, (uint32_t)(uintptr_t)&g_flagprof[table][idx]);
    ppc_lwz(R0, R11, 0);
    ppc_addic(R0, R0, 1, 0);
    ppc_stw(R0, R11, 0);
}

inline void Compiler::call_materialize()
{
    if (j.profile) flagprof_emit(0, items[cur_k].in.op & 0x1FF), flagprof_emit(3, flagprof_kind());
    flush_rec();
    mr(R3, RCPU);
    call((const void *)h_materialize);
    fstate = F_EFLAGS;
}

inline Compiler::Cond Compiler::cond(unsigned cc)
{
    const bool inv = cc & 1;
    auto mk = [&](u32 bit, bool when_set) {  // branch if (bit set) == when_set, adjusted for inversion
        bool set = when_set != inv;
        return Cond{false, false, set ? BO_TRUE : BO_FALSE, bit};
    };
    auto k = [&](bool v) { return Cond{true, v != inv, 0, 0}; };
    const unsigned base = cc >> 1;
    if (fstate == F_REC) {
        const unsigned op = fkind >> 2, size = 1u << (fkind & 3);
        auto ld = [&](u32 d, uint32_t off, bool sx) {
            if (pend && pend_undo && off == OFF_LFA) ppc_addi(d, pend_r, (u32)pend_undo);
            else if (pend && pend_undo && off == OFF_LFB) li(d, 1);
            else if (pend) mr(d, off == OFF_LFA ? pend_a : off == OFF_LFB ? pend_b : pend_r);
            else ppc_lwz(d, RCPU, off);
            if (sx && size == 1) ppc_extsbx(d, d, 0);
            if (sx && size == 2) ppc_extshx(d, d, 0);
        };
        if (base == 5) {  // PF: even parity of the result's low byte (every kind; jp / jnp)
            ld(R5, OFF_LFR, false);
            rlwinm(R5, R5, 0, 24, 31);
            rlwinm(R6, R5, 28, 28, 31);  // the high nibble
            ppc_xorx(R5, R5, R6, 0);
            rlwinm(R5, R5, 0, 28, 31);   // the low byte's parity folded into a nibble
            li(R6, 0x6996);              // bit n: the parity of nibble n (odd)
            ppc_srwx(R6, R6, R5, 0);
            ppc_andi(R6, R6, 1);         // cr0.eq: even parity = PF set
            return mk(CR_EQ, true);
        }
        // 16-bit records too: their a / b / r are zero-extended 16-bit values (get16, 16-bit loads, masked
        // immediates and results), ld sign-extends them for the signed conditions
        {
            if (base == 2 || base == 4) {  // ZF / SF from the result
                ld(R5, OFF_LFR, true);
                ppc_cmpi(0, R5, 0, 0);
                return base == 2 ? mk(CR_EQ, true) : mk(CR_LT, true);
            }
            if (op == LF_SUB) {
                switch (base) {
                case 1: ld(R3, OFF_LFA, false); ld(R4, OFF_LFB, false); ppc_cmpl(0, R3, R4, 0); return mk(CR_LT, true);
                case 3: ld(R3, OFF_LFA, false); ld(R4, OFF_LFB, false); ppc_cmpl(0, R3, R4, 0); return mk(CR_GT, false);
                case 6: ld(R3, OFF_LFA, true); ld(R4, OFF_LFB, true); ppc_cmp(0, R3, R4, 0); return mk(CR_LT, true);
                case 7: ld(R3, OFF_LFA, true); ld(R4, OFF_LFB, true); ppc_cmp(0, R3, R4, 0); return mk(CR_GT, false);
                default: break;
                }
            } else if (op == LF_LOGIC) {
                switch (base) {
                case 0: return k(false);  // OF = 0
                case 1: return k(false);  // CF = 0
                case 3: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_EQ, true);
                case 6: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_LT, true);
                case 7: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_GT, false);
                default: break;
                }
            } else if (op == LF_ADD && base == 1) {
                ld(R3, OFF_LFA, false);
                ld(R5, OFF_LFR, false);
                ppc_cmpl(0, R5, R3, 0);
                return mk(CR_LT, true);
            }
        }
    }
    // flags from an earlier block (fstate unknown): at run time, a 32-bit cmp / sub or test / logic record is
    // evaluated from its operands like the F_REC cases above, anything else through EFLAGS (h_cond). Every path
    // leaves cr0.eq = !condition, the helper's sense. (jl / jg / jb chains after a cmp)
    if (fstate == F_UNKNOWN) {
        // plan: kind of compare (0 unsigned a:b, 1 signed a:b, 2 result:0 signed, 3 constant false), the cr0 bit
        // and whether the condition is that bit set (before the cc's inversion)
        struct Plan { int how; u32 bit; bool when_set; };
        auto sub_plan = [&](Plan &p) {
            switch (base) {
            case 1: p = {0, CR_LT, true}; return true;   // B
            case 2: p = {0, CR_EQ, true}; return true;   // Z
            case 3: p = {0, CR_GT, false}; return true;  // BE
            case 4: p = {2, CR_LT, true}; return true;   // S
            case 6: p = {1, CR_LT, true}; return true;   // L
            case 7: p = {1, CR_GT, false}; return true;  // LE
            default: return false;
            }
        };
        auto logic_plan = [&](Plan &p) {
            switch (base) {
            case 0: case 1: p = {3, 0, false}; return true;  // O, B: OF = CF = 0
            case 2: case 3: p = {2, CR_EQ, true}; return true;  // Z, BE (= ZF)
            case 4: case 6: p = {2, CR_LT, true}; return true;  // S, L (= SF)
            case 7: p = {2, CR_GT, false}; return true;         // LE (= ZF or SF)
            default: return false;
            }
        };
        auto emit_plan = [&](const Plan &p) {
            if (p.how == 3) {  // condition = inv
                if (inv) ppc_crxor(2, 2, 2);  // true: eq = 0
                else ppc_cmp(0, R6, R6, 0);   // false: eq = 1
                return;
            }
            if (p.how == 2) {
                ppc_lwz(R5, RCPU, OFF_LFR);
                ppc_cmpi(0, R5, 0, 0);
            } else {
                ppc_lwz(R3, RCPU, OFF_LFA);
                ppc_lwz(R4, RCPU, OFF_LFB);
                if (p.how == 0) ppc_cmpl(0, R3, R4, 0);
                else ppc_cmp(0, R3, R4, 0);
            }
            const bool set = p.when_set != inv;  // condition = (bit == set)
            if (set) ppc_crnor(2, p.bit, p.bit);  // eq = !bit
            else ppc_cror(2, p.bit, p.bit);       // eq = bit
        };
        Plan ps, pl;
        const bool has_sub = sub_plan(ps), has_logic = logic_plan(pl);
        if (has_sub || has_logic) {
            std::vector<uint32_t *> done;
            ppc_lwz(R6, RCPU, OFF_LFK);
            if (has_sub) {
                ppc_cmpi(1, R6, (LF_SUB << 2) | 2, 0);
                uint32_t *other = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                emit_plan(ps);
                done.push_back(b_fwd());
                bind(other);
            }
            if (has_logic) {
                ppc_cmpi(1, R6, (LF_LOGIC << 2) | 2, 0);
                uint32_t *other = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                emit_plan(pl);
                done.push_back(b_fwd());
                bind(other);
            }
            if (j.profile) flagprof_emit(1, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 32 + flagprof_kind());
            mr(R3, RCPU);
            li(R4, (int32_t)cc);
            call((const void *)h_cond);
            ppc_cmpi(0, R3, 0, 0);
            for (uint32_t *p : done) bind(p);
            return Cond{false, false, BO_FALSE, CR_EQ};  // fstate stays unknown: the record may still be there
        }
    }
    // generic: through EFLAGS
    if (j.profile) flagprof_emit(1, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 32 + flagprof_kind());
    flush_rec();
    mr(R3, RCPU);
    li(R4, (int32_t)cc);
    call((const void *)h_cond);
    ppc_cmpi(0, R3, 0, 0);
    fstate = F_EFLAGS;
    return Cond{false, false, BO_FALSE, CR_EQ};
}

}  // namespace jit
}  // namespace x86
