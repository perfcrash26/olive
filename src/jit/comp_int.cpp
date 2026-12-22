// Compiler: the integer families beside the ALU: shld / shrd, bit ops, inc / dec, shifts and rotates, imul,
// setcc / cmov (dispatched from Compiler::emit, comp_emit.cpp)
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

// shld / shrd (32-bit, count in an immediate or CL)
bool Compiler::emit_shift_double(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    case 0x1A4: case 0x1A5: case 0x1AC: case 0x1AD: {  // shld / shrd (32-bit)
        if (!o4) return false;
        const bool right = o >= 0x1AC, cl = o & 1;
        const unsigned cnt = in.imm & 31;
        if (!cl && cnt == 0) {  // no change, flags kept; the operand is still read (and may fault)
            if (in.mod != 3) { ea(in); load(4, T0, T1); }
            return true;
        }
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else { mr(T1, HR(in.rm)); v = T1; }
        u32 srcr = HR(in.reg);
        uint32_t *skip = nullptr;
        if (cl) {
            rlwinm(T3, HR(1), 0, 27, 31);
            ppc_cmpi(0, T3, 0, 0);
            skip = bc_fwd(BO_TRUE, CR_EQ);
            ppc_subfic(R4, T3, 32);
            if (!right) { ppc_slwx(T4, v, T3, 0); ppc_srwx(R5, srcr, R4, 0); }
            else { ppc_srwx(T4, v, T3, 0); ppc_slwx(R5, srcr, R4, 0); }
            ppc_orx(T4, T4, R5, 0);
        } else {
            li(T3, (int32_t)cnt);
            if (!right) { rlwinm(T4, v, cnt, 0, 31 - cnt); ppc_rlwimix(T4, srcr, cnt, 32 - cnt, 31, 0); }
            else { rlwinm(T4, v, 32 - cnt, cnt, 31); ppc_rlwimix(T4, srcr, 32 - cnt, 0, cnt - 1, 0); }
        }
        if (in.mod != 3) store(4, T0, T4);
        if (flags_live(F_ARITH)) record(((right ? LF_SHRD : LF_SHLD) << 2) | 2, v, T3, T4, cl);
        if (in.mod == 3) mr(def(in.rm), T4);
        if (skip) {
            // CL = 0: nothing changed; the flags may or may not be the record now
            if (in.mod == 3) {
                uint32_t *over = b_fwd();
                bind(skip);
                bind(over);
            } else bind(skip);
            fstate = F_UNKNOWN;
        }
        return true;
    }
    default: break;
    }
    return false;
}

// bt / bts / btr / btc (CF only; register bit strings) and bsf / bsr (ZF only)
bool Compiler::emit_bitops(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB: case 0x1BA: {  // bt / bts / btr / btc: CF only
        if (!o4) return false;
        if (o == 0x1BA && in.reg < 4) return false;  // #UD
        if (o != 0x1BA && in.mod != 3) return false;  // bit string in memory: the interpreter
        const unsigned kind = o == 0x1BA ? in.reg - 4 : ((o & 0xFF) >> 3) & 3;
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else v = HR(in.rm);
        if (o == 0x1BA) li(T3, (int32_t)(in.imm & 31));
        else rlwinm(T3, HR(in.reg), 0, 27, 31);
        if (fstate != F_EFLAGS) call_materialize();
        ppc_subfic(R4, T3, 32);
        ppc_rlwnmx(R3, v, R4, 31, 31, 0);  // (v >> bit) & 1
        ppc_lwz(R5, RCPU, OFF_EFLAGS);
        ppc_rlwimix(R5, R3, 0, 31, 31, 0);
        ppc_stw(R5, RCPU, OFF_EFLAGS);
        if (kind) {
            li(R6, 1);
            ppc_slwx(R6, R6, T3, 0);
            if (kind == 1) ppc_orx(T4, v, R6, 0);
            else if (kind == 2) ppc_andcx(T4, v, R6, 0);
            else ppc_xorx(T4, v, R6, 0);
            if (in.mod != 3) store(4, T0, T4);
            else mr(def(in.rm), T4);
        }
        fstate = F_EFLAGS;
        return true;
    }

    case 0x1BC: case 0x1BD: {  // bsf / bsr: ZF only (other flags kept); destination kept when the source is 0
        if (!o4) return false;
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else { mr(T1, HR(in.rm)); v = T1; }
        if (fstate != F_EFLAGS) call_materialize();
        HR(in.reg);
        ppc_lwz(R4, RCPU, OFF_EFLAGS);
        ppc_cmpi(0, v, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        if (o == 0x1BC) { ppc_negx(R3, v, 0, 0); ppc_andx(R3, R3, v, 0); ppc_cntlzwx(R3, R3, 0); }
        else ppc_cntlzwx(R3, v, 0);
        guard_kill(in.reg);
        ppc_subfic(HR(in.reg), R3, 31);
        rlwinm(R4, R4, 0, 26, 24);  // ZF = 0
        uint32_t *done = b_fwd();
        bind(zero);
        ppc_ori(R4, R4, F_ZF);
        bind(done);
        ppc_stw(R4, RCPU, OFF_EFLAGS);
        dirty |= 1u << in.reg;
        fstate = F_EFLAGS;
        return true;
    }
    default: break;
    }
    return false;
}

// inc / dec (40-4F, FE / FF /0 /1) and push r/m32 (FF /6): INC / DEC keep CF, so the record relies on
// EFLAGS.CF being current
bool Compiler::emit_incdec(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    // inc / dec
    case 0x40: case 0x41: case 0x42: case 0x43: case 0x44: case 0x45: case 0x46: case 0x47:
    case 0x48: case 0x49: case 0x4A: case 0x4B: case 0x4C: case 0x4D: case 0x4E: case 0x4F:
    case 0xFE: case 0xFF: {
        bool dec;
        unsigned size = 4;
        bool mem = false;
        unsigned r = 0;
        if (o < 0x50) { dec = o >= 0x48; r = o & 7; size = sz; }
        else {
            if (o == 0xFF && in.reg == 6 && o4) {  // push r/m32: the operand (its address with the old esp)
                if (in.mod != 3) { ea(in); load(4, T0, T1); }
                else mr(T1, HR(in.rm));
                ppc_addi(T0, HR(4), (u32)-4);
                ea_hoist = false;
                store(4, T0, T1);
                mr(def(4), T0);
                return true;
            }
            if (in.reg > 1) break;  // FF /2.. handled below
            dec = in.reg == 1;
            size = o == 0xFE ? 1 : sz;
            mem = in.mod != 3;
            r = in.rm;
        }
        const bool live = flags_live(F_ARITH & ~F_CF);
        if (!live && !mem && size == 4) {  // flags dead (and CF untouched): one add on the resident register
            u32 s = HR(r);
            ppc_addi(def(r), s, dec ? (u32)-1 : 1u);
            return true;
        }
        // INC/DEC keep CF: the record relies on EFLAGS.CF being current. Only CF is brought up to date when the flags
        // are a subtract / add / logic record (inline), rather than materializing all of EFLAGS
        if (live && (items[cur_k].live_after & F_CF) && !(fstate == F_EFLAGS || (fstate == F_REC && ((fkind >> 2) == LF_INC || (fkind >> 2) == LF_DEC)))) {
            const unsigned fop = fkind >> 2;
            if (fstate == F_REC && (fop == LF_SUB || fop == LF_ADD || fop == LF_LOGIC)) {
                get_cf(R5);
                ppc_lwz(R6, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R6, R5, 0, 31, 31, 0);
                ppc_stw(R6, RCPU, OFF_EFLAGS);
            } else if (fstate == F_UNKNOWN) {  // the record's kind at run time (cf_runtime)
                cf_runtime(R5);
                ppc_lwz(R6, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R6, R5, 0, 31, 31, 0);
                ppc_stw(R6, RCPU, OFF_EFLAGS);
                fstate = F_EFLAGS;  // CF is current in EFLAGS (the rest comes from the record below)
            } else {
                call_materialize();
            }
        }
        if (!mem && size == 4 && !store_in_insn && cur_k + 1 < items.size() && !items[cur_k + 1].followed) {
            const unsigned nop = items[cur_k + 1].in.op;
            if ((nop >= 0x70 && nop <= 0x7F) || (nop >= 0x180 && nop <= 0x18F)) {
                // the next instruction is a jcc (it writes no register): add on the resident register and hold the
                // record as that register; a (r -/+ 1) and b (1) are rebuilt only where the record is read or stored
                u32 s = HR(r);
                ppc_addi(def(r), s, dec ? (u32)-1 : 1u);
                pend = true;
                pend_undo = dec ? 1 : -1;
                pend_r = HR(r);
                fstate = F_REC;
                fkind = ((dec ? LF_DEC : LF_INC) << 2) | 2;
                return true;
            }
        }
        u32 v;
        if (mem) { ea(in); load(size, T0, T1); v = T1; }
        else if (size == 4) v = HR(r);
        else if (size == 2) { get16(r, T1); v = T1; }
        else { get8(r, T1); v = T1; }
        if (live && v != T1) { mr(T1, v); v = T1; }
        ppc_addi(T4, v, dec ? (u32)-1 : 1u);
        if (size == 1) rlwinm(T4, T4, 0, 24, 31);
        if (size == 2) rlwinm(T4, T4, 0, 16, 31);
        if (mem) store(size, T0, T4);
        if (live) { li(T3, 1); record(((dec ? LF_DEC : LF_INC) << 2) | (size == 4 ? 2 : size == 2 ? 1 : 0), v, T3, T4); }
        if (!mem) {
            if (size == 4) mr(def(r), T4);
            else if (size == 2) set16(r, T4);
            else set8(r, T4);
        }
        return true;
    }
    default: break;
    }
    return false;
}


// shifts by an immediate / 1 / CL: rol / ror (32-bit), shl, shr, sar (8 and 32 bits)
bool Compiler::emit_shift(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    switch (o) {
    // shifts by an immediate / 1 / CL: shl, shr, sar (32-bit)
    case 0xC0: case 0xD0: case 0xD2: case 0xC1: case 0xD1: case 0xD3: {
        const unsigned n = (o & 1) ? sz : 1;
        if ((in.reg == 0 || in.reg == 1) && (n == 4 || n == 1)) {  // rol / ror: CF and OF only, nothing when the count is 0
            // 8-bit: the byte copied into all four bytes, so the 32-bit rotate by any count rotates it mod 8 (item 5)
            const bool cl = o == 0xD3 || o == 0xD2;
            const unsigned cnt = (o == 0xD1 || o == 0xD0) ? 1 : (in.imm & 31);
            if (!cl && cnt == 0) {
                if (in.mod != 3) { ea(in); load(n, T0, T1); store(n, T0, T1); }
                return true;
            }
            // a count in CL may be 0 at run time (flags unchanged, the skip below): the flags must already be real EFLAGS
            // on both paths, not only on the rotating one (else later readers saw a stale record; cleanup audit)
            if (cl && flags_live(F_CF | F_OF) && fstate != F_EFLAGS) call_materialize();
            u32 v = T1;
            if (in.mod != 3) { ea(in); load(n, T0, T1); }
            else if (n == 4) mr(T1, HR(in.rm));
            else get8(in.rm, T1);
            if (n == 1) { ppc_rlwimix(T1, T1, 8, 16, 23, 0); ppc_rlwimix(T1, T1, 16, 0, 15, 0); }
            uint32_t *skip = nullptr;
            if (cl) {
                rlwinm(T3, HR(1), 0, 27, 31);
                ppc_cmpi(0, T3, 0, 0);
                skip = bc_fwd(BO_TRUE, CR_EQ);
                if (in.reg == 1) ppc_subfic(T3, T3, 32);  // ror n = rol 32-n
                ppc_rlwnmx(T4, v, T3, 0, 31, 0);
            } else {
                rlwinm(T4, v, in.reg == 0 ? cnt : 32 - cnt, 0, 31);
            }
            if (in.mod != 3) store(n, T0, T4);
            if (flags_live(F_CF | F_OF)) {
                if (fstate != F_EFLAGS) call_materialize();
                const unsigned top = n == 4 ? 1 : 25;  // the rotate that brings the msb (bit 31 / bit 7) to bit 0
                if (in.reg == 0) { rlwinm(R3, T4, 0, 31, 31); rlwinm(R4, T4, top, 31, 31); }  // cf = bit 0, msb
                else { rlwinm(R3, T4, top, 31, 31); rlwinm(R4, T4, top + 1, 31, 31); }       // cf = msb, the bit below
                ppc_xorx(R4, R4, R3, 0);  // rol: msb ^ cf; ror: msb ^ bit 30
                ppc_lwz(R5, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R5, R3, 0, 31, 31, 0);
                ppc_rlwimix(R5, R4, 11, 20, 20, 0);
                ppc_stw(R5, RCPU, OFF_EFLAGS);
            }
            if (in.mod == 3) {
                if (n == 4) mr(def(in.rm), T4);
                else set8(in.rm, T4);
            }
            if (skip) {
                if (in.mod == 3) { uint32_t *over = b_fwd(); bind(skip); bind(over); }
                else bind(skip);
            }
            return true;
        }
        if (n == 2 || (in.reg != 4 && in.reg != 5 && in.reg != 7 && in.reg != 6)) return false;
        const unsigned op = in.reg == 6 ? 4 : in.reg;
        const bool cl = o == 0xD3 || o == 0xD2;
        const unsigned cnt = (o == 0xD1 || o == 0xD0) ? 1 : (in.imm & 31);
        if (!cl && cnt == 0) {  // no change, flags kept; still touches memory
            if (in.mod != 3) { ea(in); load(n, T0, T1); store(n, T0, T1); }
            return true;
        }
        u32 v = T1;
        if (in.mod != 3) { ea(in); load(n, T0, T1); }
        else if (n == 4) mr(T1, HR(in.rm));
        else get8(in.rm, T1);
        const uint32_t kind = ((op == 4 ? LF_SHL : op == 5 ? LF_SHR : LF_SAR) << 2) | (n == 4 ? 2 : 0);
        const bool live = flags_live(F_ARITH);
        u32 sv = v;
        if (op == 7 && n == 1) { ppc_extsbx(T2, v, 0); sv = T2; }
        if (cl) rlwinm(T3, HR(1), 0, 27, 31);
        else li(T3, (int32_t)cnt);
        if (cl || n == 1) {
            if (op == 4) ppc_slwx(T4, v, T3, 0);
            else if (op == 5) ppc_srwx(T4, v, T3, 0);
            else ppc_srawx(T4, sv, T3, 0);
        } else {
            if (op == 4) rlwinm(T4, v, cnt, 0, 31 - cnt);
            else if (op == 5) rlwinm(T4, v, 32 - cnt, cnt, 31);
            else ppc_srawix(T4, v, cnt, 0);
        }
        if (n == 1) rlwinm(T4, T4, 0, 24, 31);
        if (in.mod != 3) store(n, T0, T4);
        if (live) {
            if (cl) {
                ppc_cmpi(0, T3, 0, 0);
                uint32_t *skip = bc_fwd(BO_TRUE, CR_EQ);
                record(kind, v, T3, T4, true);
                bind(skip);
                fstate = F_UNKNOWN;
            } else record(kind, v, T3, T4);
        }
        if (in.mod == 3) {
            if (n == 4) mr(def(in.rm), T4);
            else set8(in.rm, T4);
        }
        return true;
    }
    default: break;
    }
    return false;
}

// imul r32, r/m32 (, imm): CF / OF from the high product; SF ZF AF PF undefined (cleared, as the interpreter)
bool Compiler::emit_imul(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    // imul
    case 0x1AF: case 0x69: case 0x6B: {
        if (!o4) return false;
        u32 a;
        if (in.mod != 3) { ea(in); load(4, T0, T1); a = T1; }
        else a = HR(in.rm);
        u32 bv;
        if (o == 0x1AF) bv = HR(in.reg);
        else { li32(T3, o == 0x6B ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm); bv = T3; }
        ppc_mullwx(T4, a, bv, 0, 0);
        if (flags_live(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF)) {
            flags_for_cf_of();
            ppc_mulhwx(R3, a, bv, 0);
            ppc_srawix(R4, T4, 31, 0);
            ppc_xorx(R3, R3, R4, 0);      // nonzero: the product does not fit
            ppc_negx(R4, R3, 0, 0);
            ppc_orx(R3, R3, R4, 0);
            rlwinm(R3, R3, 1, 31, 31);   // 1 if nonzero
            ppc_mulli(R3, R3, F_CF | F_OF);
            ppc_lwz(R4, RCPU, OFF_EFLAGS);
            li32(R5, ~(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF));  // SF ZF AF PF undefined after a multiply: cleared, as the interpreter
            ppc_andx(R4, R4, R5, 0);
            ppc_orx(R4, R4, R3, 0);
            ppc_stw(R4, RCPU, OFF_EFLAGS);
        }
        mr(def(in.reg), T4);
        return true;
    }
    default: break;
    }
    return false;
}

// setcc r/m8: the condition from the flag record (cond)
bool Compiler::emit_setcc(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    switch (o) {
    // setcc / cmovcc
    case 0x190: case 0x191: case 0x192: case 0x193: case 0x194: case 0x195: case 0x196: case 0x197:
    case 0x198: case 0x199: case 0x19A: case 0x19B: case 0x19C: case 0x19D: case 0x19E: case 0x19F: {
        Cond cd = cond(o & 15);
        // the result in R6, not a temporary: T1/T3/T4 may hold the pending flag record (flushed after this)
        if (cd.constant) li(R6, cd.value);
        else {
            li(R6, 1);
            uint32_t *t = bc_fwd(cd.bo, cd.bi);
            li(R6, 0);
            bind(t);
        }
        if (in.mod != 3) { mr(T2, R6); ea(in); store(1, T0, T2); }
        else set8(in.rm, R6);
        return true;
    }
    default: break;
    }
    return false;
}

// cmovcc r32, r/m32: the source is read (and may fault) whether or not it moves
bool Compiler::emit_cmov(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    case 0x140: case 0x141: case 0x142: case 0x143: case 0x144: case 0x145: case 0x146: case 0x147:
    case 0x148: case 0x149: case 0x14A: case 0x14B: case 0x14C: case 0x14D: case 0x14E: case 0x14F: {
        if (!o4) return false;
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else v = HR(in.rm);
        HR(in.reg);
        Cond cd = cond(o & 15);
        if (cd.constant) { if (cd.value) mr(def(in.reg), v); return true; }  // v is read before def
        uint32_t *t = bc_fwd(cd.bo, cd.bi);
        uint32_t *skip = b_fwd();
        bind(t);
        guard_kill(in.reg);
        mr(HR(in.reg), v);
        bind(skip);
        dirty |= 1u << in.reg;
        return true;
    }
    default: break;
    }
    return false;
}
}  // namespace jit
}  // namespace x86
