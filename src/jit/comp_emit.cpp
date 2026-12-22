// Compiler: the per-instruction dispatch (Compiler::emit), side exits, moves, unary ops, the stack forms and block-end
// control flow (emit_branch). Shifts, bit ops, inc / dec, imul, setcc / cmov: comp_int.cpp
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

// H1: a jcc the block goes on through (Item::side): branch to its side exit when it goes the other way. The exit stub
// (emit_stubs) stores a pending flag record, commits a block run's x87 model, gives back the budget of the items not
// run and leaves through a linkable static exit.
void Compiler::side_exit(const Item &it)
{
    const Cond cd = cond(it.in.op & 15);
    const bool exit_if = it.side_target != it.next;  // followed the fall-through: leave when the condition holds
    uint32_t *br = nullptr;
    if (cd.constant) {
        if (cd.value == exit_if) br = b_fwd();
    } else {
        br = bc_fwd(exit_if ? cd.bo : (cd.bo == BO_TRUE ? BO_FALSE : BO_TRUE), cd.bi);
    }
    if (br) stubs.push_back({Stub::SIDE, br, cur_k, dirty, it.side_target, pend_snap()});
    j.stats.cmp_side++;
}

// H1: a probing block's final jcc, direction d (0 taken, 1 not): count it; the execution that completes the count
// leaves to the dispatcher (Jit::repredict_), which decides the direction and drops the block for a recompile
void Compiler::probe_path(unsigned d, uint32_t target)
{
    li32(R11, (uint32_t)(uintptr_t)&b->probe[0]);
    ppc_lwz(R12, R11, 4 * d);
    ppc_addi(R12, R12, 1);
    ppc_stw(R12, R11, 4 * d);
    ppc_lwz(R0, R11, 4 * (1 - d));
    ppc_addx(R0, R0, R12, 0, 0);
    ppc_cmpli(0, R0, (u32)j.cmp_probe_n, 0);
    uint32_t *more = bc_fwd(BO_FALSE, CR_EQ);
    li32(R12, (uint32_t)(uintptr_t)b);
    li32(R11, (uint32_t)(uintptr_t)&j.repredict_);
    ppc_stw(R12, R11, 0);
    li32(R0, target);
    ppc_stw(R0, RCPU, OFF_EIP);
    li(R3, EXIT_DISPATCH);
    b_to(j.exit_);
    bind(more);
}

// one instruction: its code, or false (the interpreter runs it). The integer families have their own emitters
// below; SSE (comp_sse.cpp), MMX (comp_mmx.cpp) and x87 (x87/comp_inline.cpp, x87/comp_run.cpp) theirs
bool Compiler::emit(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    if (it.side) { side_exit(it); return true; }
    if (in.adsize != 4 || in.lock) return false;
    const unsigned sz = in.opsize;

    // ALU forms 00-3D
    if (o < 0x40 && (o & 7) < 6 && o != 0x0F) {
        unsigned op = o >> 3, f = o & 7;
        unsigned size = (f & 1) ? sz : 1;
        if (f >= 4) return alu(op, size, in, 3, size == 1 ? (in.imm & 0xFF) : in.imm);
        return alu(op, size, in, (f & 2) ? 1 : 0, 0);
    }
    switch (o) {
    case 0x80: case 0x82: return alu(in.reg, 1, in, 2, in.imm & 0xFF);
    case 0x81: return alu(in.reg, sz, in, 2, in.imm);
    case 0x83: return alu(in.reg, sz, in, 2, (uint32_t)(int32_t)(int8_t)in.imm);
    case 0x84: return alu(8, 1, in, 0, 0);
    case 0x85: return alu(8, sz, in, 0, 0);
    case 0xA8: return alu(8, 1, in, 3, in.imm & 0xFF);
    case 0xA9: return alu(8, sz, in, 3, in.imm);
    case 0xF6: case 0xF7:  // test / not / neg / mul / div
        return emit_unary(it);
    case 0x88: case 0x89: case 0x8A: case 0x8B: case 0xC6: case 0xC7: case 0xA0: case 0xA1: case 0xA2: case 0xA3:
    case 0xB0: case 0xB1: case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6: case 0xB7:
    case 0xB8: case 0xB9: case 0xBA: case 0xBB: case 0xBC: case 0xBD: case 0xBE: case 0xBF:
    case 0x8D: case 0x1B6: case 0x1B7: case 0x1BE: case 0x1BF: case 0x98: case 0x99:
    case 0x86: case 0x87: case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97:  // mov, lea, movzx / sx, cbw, cdq, xchg
        return emit_mov(it);
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57: case 0x68: case 0x6A:
    case 0x58: case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0xC9:  // push, pop, leave
        return emit_stack(it);
    case 0x40: case 0x41: case 0x42: case 0x43: case 0x44: case 0x45: case 0x46: case 0x47:
    case 0x48: case 0x49: case 0x4A: case 0x4B: case 0x4C: case 0x4D: case 0x4E: case 0x4F: case 0xFE: case 0xFF:
        return emit_incdec(it);
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3:
        return emit_shift(it);
    case 0x1A4: case 0x1A5: case 0x1AC: case 0x1AD:  // shld / shrd
        return emit_shift_double(it);
    case 0x1AF: case 0x69: case 0x6B:
        return emit_imul(it);
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB: case 0x1BA: case 0x1BC: case 0x1BD:  // bt*, bsf / bsr
        return emit_bitops(it);
    case 0x190: case 0x191: case 0x192: case 0x193: case 0x194: case 0x195: case 0x196: case 0x197:
    case 0x198: case 0x199: case 0x19A: case 0x19B: case 0x19C: case 0x19D: case 0x19E: case 0x19F:
        return emit_setcc(it);
    case 0x140: case 0x141: case 0x142: case 0x143: case 0x144: case 0x145: case 0x146: case 0x147:
    case 0x148: case 0x149: case 0x14A: case 0x14B: case 0x14C: case 0x14D: case 0x14E: case 0x14F:
        return emit_cmov(it);
    case 0xA4: case 0xA5: case 0xAA: case 0xAB:  // movs / stos
        if (in.rep == 0xF2 || (in.opsize == 2 && (o & 1)) || in.seg != SEG_NONE) return false;
        string_op(it);
        return true;
    case 0x90: return true;  // nop (xchg eax, eax)
    case 0x9B: return true;  // fwait: a no-op here as in the interpreter (no unmasked x87 exceptions are raised)
    case 0xD7:  // xlat: al = [ebx + al] (item 5: ~14-16 k fallbacks per 5 s in the windowed ship run)
        if (in.adsize != 4) return false;
        rlwinm(T1, HR(0), 0, 24, 31);
        ppc_addx(T0, HR(3), T1, 0, 0);
        ea_hoist = false;
        if (in.seg != SEG_NONE) { ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg); ppc_addx(T0, T0, R0, 0, 0); }
        load(1, T0, T1);
        set8(0, T1);
        return true;
    case 0x9E:  // sahf: SF ZF AF PF CF from AH (item 5: ~7 k fallbacks per 5 s in the windowed ship run)
        if (fstate != F_EFLAGS) call_materialize();
        get8(4, T1);
        li(T2, 0xD5);
        ppc_andx(T1, T1, T2, 0);
        ppc_lwz(R5, RCPU, OFF_EFLAGS);
        ppc_andcx(R5, R5, T2, 0);
        ppc_orx(R5, R5, T1, 0);
        ppc_stw(R5, RCPU, OFF_EFLAGS);
        return true;
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        if (x87_control(it)) return true;  // fnstcw / fldcw
        return x87(it);
    case 0x110: case 0x111: case 0x128: case 0x129: case 0x12B: case 0x158: case 0x159: case 0x15C: case 0x15E:
    case 0x112: case 0x113: case 0x114: case 0x115: case 0x116: case 0x117: case 0x1C6: case 0x15D: case 0x15F:
    case 0x1C2: case 0x12A: case 0x12C: case 0x12D: case 0x12E: case 0x12F: case 0x154: case 0x155: case 0x156:
    case 0x157: case 0x150: case 0x151: case 0x152: case 0x153:
        return sse(it);
    case 0x16F: case 0x17F: case 0x170: case 0x161: case 0x162: case 0x169: case 0x16A: case 0x1E7: case 0x177:
        return mmx(it);
    case 0x118:  // prefetchnta / t0 / t1 / t2: a hint, never faults
        return in.mod != 3 && in.reg < 4;
    case 0x1AE:  // sfence: nothing (the rest of the group: the interpreter)
        return in.mod == 3 && in.reg == 7 && !in.rep && !in.opsize_prefix && !in.lock;
    default:
        if (mmx_ext_op(o)) return mmx(it);  // the MMX integer forms
        break;
    }
    return false;
}

// F6 / F7: test, not, neg, mul / imul (edx:eax), div / idiv (inline when the dividend fits 32 bits and
// nothing faults, else h_div64 or the interpreter)
bool Compiler::emit_unary(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    case 0xF6:
        if (in.reg == 0 || in.reg == 1) return alu(8, 1, in, 2, in.imm & 0xFF);
        if (in.reg == 2 || in.reg == 3) {  // E1: not / neg r/m8 (neg bl: ~57 k a 5 s in one game)
            u32 v;
            if (in.mod != 3) { ea(in); load(1, T0, T1); v = T1; }
            else { get8(in.rm, T1); v = T1; }
            if (in.reg == 2) ppc_norx(T4, v, v, 0);
            else ppc_negx(T4, v, 0, 0);
            rlwinm(T4, T4, 0, 24, 31);
            const bool live = in.reg == 3 && flags_live(F_ARITH);
            if (live) li(T3, 0);
            if (in.mod != 3) store(1, T0, T4);
            if (live) record(LF_SUB << 2 | 0, T3, v, T4);  // 0 - v, byte size
            if (in.mod == 3) set8(in.rm, T4);
            return true;
        }
        break;
    case 0xF7:
        if (!o4) return false;
        if (in.reg == 0 || in.reg == 1) return alu(8, 4, in, 2, in.imm);
        if (in.reg >= 4) {  // mul / imul / div / idiv (edx:eax)
            u32 v;
            if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
            else { mr(T1, HR(in.rm)); v = T1; }
            u32 a = HR(0);
            if (in.reg <= 5) {
                ppc_mullwx(T4, a, v, 0, 0);
                if (in.reg == 4) ppc_mulhwux(T2, a, v, 0);
                else ppc_mulhwx(T2, a, v, 0);
                if (flags_live(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF)) {
                    flags_for_cf_of();
                    if (in.reg == 4) mr(R3, T2);
                    else { ppc_srawix(R4, T4, 31, 0); ppc_xorx(R3, T2, R4, 0); }
                    ppc_negx(R4, R3, 0, 0);
                    ppc_orx(R3, R3, R4, 0);
                    rlwinm(R3, R3, 1, 31, 31);
                    ppc_mulli(R3, R3, F_CF | F_OF);
                    ppc_lwz(R4, RCPU, OFF_EFLAGS);
                    li32(R5, ~(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF));  // SF ZF AF PF undefined after a multiply: cleared, as the interpreter
                    ppc_andx(R4, R4, R5, 0);
                    ppc_orx(R4, R4, R3, 0);
                    ppc_stw(R4, RCPU, OFF_EFLAGS);
                }
                mr(def(0), T4);
                mr(def(2), T2);
                return true;
            }
            // div / idiv: inline when the dividend fits 32 bits and nothing faults, else the interpreter
            u32 d = HR(2);
            std::vector<uint32_t *> slow;
            ppc_cmpi(0, v, 0, 0);
            slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
            if (in.reg == 6) {
                ppc_cmpi(0, d, 0, 0);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
                ppc_divwux(T4, a, v, 0, 0);
            } else {
                ppc_srawix(R3, a, 31, 0);
                ppc_cmp(0, R3, d, 0);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
                ppc_cmpi(0, v, (u32)-1, 0);  // INT_MIN / -1 overflows
                uint32_t *ok = bc_fwd(BO_FALSE, CR_EQ);
                ppc_addis(R3, 0, 0x8000);
                ppc_cmp(0, a, R3, 0);
                slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
                bind(ok);
                ppc_divwx(T4, a, v, 0, 0);
            }
            ppc_mullwx(R3, T4, v, 0, 0);
            ppc_subfx(def(2), R3, a, 0, 0);  // remainder = a - q * v
            mr(def(0), T4);
            uint32_t *done = b_fwd();
            for (uint32_t *p : slow) bind(p);
            // the interpreter: flush what the fast path did not write, run it, reload EAX/EDX
            // (on this path EAX/EDX still hold their old values; every dirty register is stored, the merged state
            // keeps them dirty: storing again later is harmless)
            sync();
            // a 64-bit dividend: h_div64 (no interpreter, no materialize); #DE stays the interpreter's
            mr(R4, v);
            li(R5, in.reg == 7);
            mr(R3, RCPU);
            call((const void *)h_div64);
            ppc_cmpi(0, R3, 0, 0);
            uint32_t *div_ok = bc_fwd(BO_FALSE, CR_EQ);
            interp_call(it);
            bind(div_ok);
            ppc_lwz(HR(0), RCPU, OFF_R);
            ppc_lwz(HR(2), RCPU, OFF_R + 8);
            bind(done);
            return true;
        }
        if (in.reg == 2 || in.reg == 3) {  // not / neg
            u32 v;
            if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
            else v = HR(in.rm);
            if (in.reg == 2) ppc_norx(T4, v, v, 0);
            else ppc_negx(T4, v, 0, 0);
            const bool live = in.reg == 3 && flags_live(F_ARITH);
            if (live) li(T3, 0);
            if (live && v != T1) { mr(T1, v); v = T1; }
            if (in.mod != 3) store(4, T0, T4);
            if (live) record(LF_SUB << 2 | 2, T3, v, T4);
            if (in.mod == 3) mr(def(in.rm), T4);
            return true;
        }
        return false;
    default: break;
    }
    return false;
}

// data movement: mov (8, 16, 32 bits; registers, memory, immediates, moffs), lea, movzx / movsx, xchg,
// cbw / cwde, cwd / cdq
bool Compiler::emit_mov(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    // moves (8, 16 and 32 bits)
    case 0x88: case 0x89: case 0x8A: case 0x8B: {
        const unsigned n = (o & 1) ? sz : 1;
        const bool to_reg = (o & 2) != 0;
        auto rd = [&](unsigned r, u32 tmp) -> u32 {
            if (n == 4) return HR(r);
            if (n == 2) get16(r, tmp); else get8(r, tmp);
            return tmp;
        };
        auto wr = [&](unsigned r, u32 v) {
            if (n == 4) mr(def(r), v);
            else if (n == 2) set16(r, v);
            else set8(r, v);
        };
        if (to_reg) {
            if (in.mod != 3) {
                const u32 a = ea_addr(in);
                if (n == 4) {  // straight into the register: written only when the load succeeds
                    load(4, a, HR(in.reg));
                    def(in.reg);
                } else { load(n, a, T1); wr(in.reg, T1); }
                return true;
            }
            if (n == 4) mov_reg(in.reg, in.rm);
            else wr(in.reg, rd(in.rm, T1));
            return true;
        }
        if (in.mod != 3) {
            u32 v = rd(in.reg, T1);
            const u32 a = ea_addr(in);
            store(n, a, v);
            return true;
        }
        if (n == 4) mov_reg(in.rm, in.reg);
        else wr(in.rm, rd(in.reg, T1));
        return true;
    }
    case 0xC6: case 0xC7: {
        if (in.reg != 0) return false;
        const unsigned n = o == 0xC6 ? 1 : sz;
        li32(T1, n == 1 ? (in.imm & 0xFF) : n == 2 ? (in.imm & 0xFFFF) : in.imm);
        if (in.mod != 3) { ea(in); store(n, T0, T1); }
        else if (n == 1) set8(in.rm, T1);
        else if (n == 2) set16(in.rm, T1);
        else mr(def(in.rm), T1);
        return true;
    }
    case 0xB0: case 0xB1: case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6: case 0xB7:
        li(T1, (int32_t)(in.imm & 0xFF));
        set8(o & 7, T1);
        return true;
    case 0xB8: case 0xB9: case 0xBA: case 0xBB: case 0xBC: case 0xBD: case 0xBE: case 0xBF:
        if (o4) li32(def(o & 7), in.imm);
        else { li32(T1, in.imm & 0xFFFF); set16(o & 7, T1); }
        return true;
    case 0xA0: case 0xA1: case 0xA2: case 0xA3: {
        const unsigned n = (o & 1) ? sz : 1;
        li32(T0, in.imm);
        ea_hoist = false;
        if (in.seg != SEG_NONE) { ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg); ppc_addx(T0, T0, R0, 0, 0); }
        if (o < 0xA2) {
            load(n, T0, T1);
            if (n == 1) set8(0, T1);
            else if (n == 2) set16(0, T1);
            else mr(def(0), T1);
        } else {
            u32 v = HR(0);
            if (n == 1) { get8(0, T1); v = T1; }
            else if (n == 2) { get16(0, T1); v = T1; }
            store(n, T0, v);
        }
        return true;
    }

    case 0x98:  // cbw / cwde
        if (o4) { u32 a = HR(0); ppc_extshx(def(0), a, 0); }
        else { get8(0, T1); ppc_extsbx(T1, T1, 0); set16(0, T1); }
        return true;

    case 0x8D:
        if (!o4 || in.mod == 3) return false;
        ea(in, T0);
        mr(def(in.reg), T0);
        return true;

    case 0x1B6: case 0x1B7: case 0x1BE: case 0x1BF: {
        if (!o4 && sz != 2) return false;
        const unsigned n = (o & 1) ? 2 : 1;
        const bool sx = o >= 0x1BE;
        if (in.mod != 3) { ea(in); load(n, T0, T1, sx); }
        else if (n == 1) { get8(in.rm, T1); if (sx) ppc_extsbx(T1, T1, 0); }
        else { rlwinm(T1, HR(in.rm), 0, 16, 31); if (sx) ppc_extshx(T1, T1, 0); }
        if (o4) mr(def(in.reg), T1);
        else set16(in.reg, T1);  // a 16-bit destination (item 5: the fighting title's movzx r16): the upper half kept
        return true;
    }

    case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: {
        if (!o4) return false;
        unsigned r = o & 7;
        mr(T1, HR(0));
        mov_reg(0, r);
        mr(def(r), T1);
        return true;
    }

    case 0x87:
        if (!o4) return false;
        if (in.mod != 3) {  // xchg [m], r32 (item 5; one thread: the bus lock changes nothing here)
            ea(in);
            load(4, T0, T1);
            store(4, T0, HR(in.reg));
            mr(def(in.reg), T1);
            return true;
        }
        mr(T1, HR(in.rm));
        mov_reg(in.rm, in.reg);
        mr(def(in.reg), T1);
        return true;
    case 0x86:  // xchg r/m8, r8 (item 5: ~3-5 k fallbacks per 5 s in the windowed ship run)
        if (in.mod != 3) {
            ea(in);
            load(1, T0, T1);
            get8(in.reg, T2);
            store(1, T0, T2);
            set8(in.reg, T1);
            return true;
        }
        get8(in.rm, T1);
        get8(in.reg, T2);
        set8(in.rm, T2);
        set8(in.reg, T1);
        return true;

    case 0x99:  // cdq / cwd
        if (o4) { u32 s0 = HR(0); ppc_srawix(def(2), s0, 31, 0); }
        else { get16(0, T1); ppc_extshx(T1, T1, 0); ppc_srawix(T1, T1, 16, 0); set16(2, T1); }
        return true;
    default: break;
    }
    return false;
}

// push r32 / imm, pop r32, leave
bool Compiler::emit_stack(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;
    switch (o) {
    // stack
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
        if (!o4) return false;
        mr(T1, HR(o & 7));  // push esp pushes the old value
        ppc_addi(T0, HR(4), (u32)-4);
        ea_hoist = false;
        store(4, T0, T1);
        mr(def(4), T0);
        return true;
    case 0x68: case 0x6A:
        if (!o4) return false;
        li32(T1, o == 0x6A ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm);
        ppc_addi(T0, HR(4), (u32)-4);
        ea_hoist = false;
        store(4, T0, T1);
        mr(def(4), T0);
        return true;
    case 0x58: case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: {
        if (!o4) return false;
        const unsigned r = o & 7;
        u32 sp = HR(4);
        load(4, sp, T1);
        ppc_addi(def(4), sp, 4);
        mr(def(r), T1);  // pop esp: the loaded value wins
        return true;
    }
    case 0xC9:  // leave
        if (!o4) return false;
        { u32 bp = HR(5); load(4, bp, T1); ppc_addi(def(4), bp, 4); mr(def(5), T1); }
        return true;
    default: break;
    }
    return false;
}


// control flow at the end of a block: returns false if the interpreter must run it
bool emit_branch(Compiler &cp, const Compiler::Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    if (in.adsize != 4 || in.opsize != 4) return false;
    auto rel = [&](void) -> uint32_t {
        return it.next + (in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm);
    };
    if ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F)) {
        uint32_t target = rel();
        Compiler::Cond cd = cp.cond(o & 15);
        uint32_t *const w0 = g_emit;
        if (cp.live_out) cp.flush_rec();
        else cp.drop_rec();
        if (cp.unit) cp.unit_flush_words += (uint32_t)(g_emit - w0);
        cp.flush();
        if (cd.constant) { cp.static_exit(cd.value ? target : it.next); return true; }
        const bool probe = cp.b->probe_eip == it.eip;
        if (probe) cp.j.stats.cmp_probe++;
        uint32_t *t = bc_fwd(cd.bo, cd.bi);
        if (probe) cp.probe_path(1, it.next);
        cp.static_exit(it.next);
        bind(t);
        if (probe) cp.probe_path(0, target);
        cp.static_exit(target);
        return true;
    }
    switch (o) {
    case 0xEB: case 0xE9:
        cp.flush();
        cp.static_exit(rel());
        return true;
    case 0xE8: {
        if (cp.j.funit) cp.j.fu_seeds_.insert(rel());  // a function entry (compile time only)
        li32(T1, it.next);
        ppc_addi(T0, cp.HR(4), (u32)-4);
        cp.ea_hoist = false;
        cp.store(4, T0, T1);
        mr(cp.def(4), T0);
        cp.flush();
        cp.static_exit(rel());
        return true;
    }
    case 0xC3: case 0xC2: {
        u32 sp = cp.HR(4);
        cp.load(4, sp, T1);
        addi32(cp.def(4), sp, o == 0xC2 ? 4 + (int32_t)(in.imm & 0xFFFF) : 4);
        cp.flush();
        cp.dynamic_exit_reg(T1);
        return true;
    }
    case 0xFF:
        if (in.reg == 2 || in.reg == 4) {  // call / jmp r/m32
            if (in.mod != 3) { cp.ea(in); cp.load(4, T0, T2); }
            else mr(T2, cp.HR(in.rm));
            if (in.reg == 2) {
                li32(T1, it.next);
                ppc_addi(T0, cp.HR(4), (u32)-4);
        cp.ea_hoist = false;
                cp.store(4, T0, T1);
                mr(cp.def(4), T0);
            }
            cp.flush();
            cp.dynamic_exit_reg(T2);
            return true;
        }
        return false;
    default: return false;
    }
}


}  // namespace jit
}  // namespace x86
