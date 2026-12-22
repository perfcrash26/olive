// Compiler: interpreter fallbacks, string ops, integer ALU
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


void Compiler::fallback(const Item &it)
{
    flush_rec();  // a consumer that falls back reads the flags from memory
    sync();
    interp_call(it);
    reload();
    fstate = F_EFLAGS;
    j.stats.fallback_insns++;
}

// movs / stos (8/32-bit, 32-bit addressing): short copies inline, else the string helper.
// S1 short path: DF clear, 1..256 bytes, both ranges plain RAM, no code / watch on the
// destination pages: an element loop here, forward, each element read then written as on x86 (so overlaps match).
// Measured: ~120k rep movs / stos a second, 98 % under 256 bytes, ~260 cycles each through h_string (STRHIST).
void Compiler::string_op(const Item &it)
{
    const unsigned size = (it.in.op & 1) ? it.in.opsize : 1;
    const bool movs = it.in.op == 0xA4 || it.in.op == 0xA5, rep = it.in.rep == 0xF3;
    std::vector<uint32_t *> slow;
    uint32_t *done = nullptr;
    if ((size == 1 || size == 4) && j.ram_guest_ == 0 && !j.excl_pages_ && (!j.views_ || j.mirror_inline) && !j.profile) {
        const u32 me = 31 - ram_bits, sh = size == 4 ? 2 : 0;
        ppc_lwz(R0, RCPU, OFF_EFLAGS);
        ppc_andi(R0, R0, 0x400);  // DF
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        if (rep) {
            ppc_addi(R3, HR(ECX), (u32)-1);
            ppc_cmpli(0, R3, (256u >> sh) - 1, 0);  // 1..256 bytes (ECX 0 wraps: the helper)
            slow.push_back(bc_fwd(BO_TRUE, CR_GT));
            if (sh) rlwinm(R4, HR(ECX), sh, 0, 31 - sh);
            else mr(R4, HR(ECX));
            ppc_addi(R4, R4, (u32)-1);  // bytes - 1
        } else {
            li(R4, (int32_t)size - 1);
        }
        // off: the RAM offset (mirror bit folded), end: its last byte; views: their window offsets (the mirror: the physical view)
        auto range = [&](u32 off, u32 end, unsigned r) {
            rlwinm(off, HR(r), 0, 1, 31);
            ppc_addx(end, off, R4, 0, 0);
            ppc_rlwinmx(R0, end, 0, 0, me, 1);  // cr0.eq: the last byte inside RAM (so the first too)
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            if (j.views_) {
                ppc_rlwimix(off, HR(r), 28, 4, 4, 0);
                ppc_rlwimix(end, HR(r), 28, 4, 4, 0);
            }
        };
        range(R5, R6, EDI);
        for (int q = 0; q < 2; q++) {  // the destination's first and last page: no JIT code, no armed watch
            const u32 p = q ? R6 : R5;  // (GCC 11 can drop the stores of a list {R5, R6} as dead: backend.cpp)
            rlwinm(R0, p, 20, j.views_ ? 16 : 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        if (movs) range(R7, R8, ESI);
        // host RAM (writable under code protection, as fast_string); views: the window
        li32(R9, (uint32_t)(uintptr_t)(j.views_ ? j.rram_ : j.ram_));
        ppc_addx(R5, R5, R9, 0, 0);
        if (movs) ppc_addx(R7, R7, R9, 0, 0);
        li(R10, 0);
        if (rep) mtctr(HR(ECX));
        uint32_t *loop = here();
        if (movs) {
            if (size == 4) { ppc_lwzx(R0, R7, R10); ppc_stwx(R0, R5, R10); }  // bytes as they are (little-endian both ends)
            else { ppc_lbzx(R0, R7, R10); ppc_stbx(R0, R5, R10); }
        } else {
            if (size == 4) ppc_stwbrx(HR(EAX), R5, R10);
            else ppc_stbx(HR(EAX), R5, R10);
        }
        if (rep) {
            ppc_addi(R10, R10, size);
            patch(bc_fwd(16, 0), loop);  // bdnz
        }
        ppc_addi(R4, R4, 1);  // bytes
        ppc_addx(def(EDI), HR(EDI), R4, 0, 0);
        if (movs) ppc_addx(def(ESI), HR(ESI), R4, 0, 0);
        if (rep) li(def(ECX), 0);
        done = b_fwd();
        for (uint32_t *p : slow) bind(p);
    }
    sync();
    li32(R0, it.eip);
    ppc_stw(R0, RCPU, OFF_EIP);
    mr(R3, RCPU);
    addi32(R4, RBUDGET, (int32_t)(b->ninsn - cur_k));
    li32(R5, (uint32_t)(uintptr_t)b);
    li32(R6, (uint32_t)(uintptr_t)&b->insns[insn_base + cur_k]);
    li32(R7, it.in.len | ((it.in.op & 1) ? (unsigned)it.in.opsize : 1u) << 8 | (it.in.rep == 0xF3 ? 1u << 16 : 0));
    call((const void *)h_string);
    ppc_cmpi(0, R3, 0, 0);
    uint32_t *bad = bc_fwd(BO_FALSE, CR_EQ);
    stubs.push_back({Stub::FAULT_INTERP, bad, cur_k, 0, it.eip});
    reload();
    if (done) bind(done);
    fstate = F_UNKNOWN;
    j.stats.fallback_insns++;
}

// the interpreter runs this instruction (registers must be flushed); leaves the compile state alone
void Compiler::interp_call(const Item &it)
{
    PurpScope ps(P_INTERP);
    li32(R0, it.eip);
    ppc_stw(R0, RCPU, OFF_EIP);
    mr(R3, RCPU);
    addi32(R4, RBUDGET, (int32_t)(b->ninsn - cur_k));  // budget left before this instruction
    li32(R5, (uint32_t)(uintptr_t)b);
    li32(R6, (uint32_t)(uintptr_t)&b->insns[insn_base + cur_k]);
    call((const void *)h_interp);
    ppc_cmpi(0, R3, 0, 0);
    uint32_t *bad = bc_fwd(BO_FALSE, CR_EQ);
    stubs.push_back({Stub::FAULT_INTERP, bad, cur_k, 0, it.eip});
}

// ALU group: op 0 add 1 or 4 and 5 sub 6 xor 7 cmp, 8 = test. form: 0 r/m <- reg, 1 reg <- r/m, 2 r/m <- imm,
// 3 eAX <- imm
bool Compiler::alu(unsigned op, unsigned size, const Insn &in, int form, uint32_t imm)
{
    const bool carry = op == 2 || op == 3;  // adc / sbb
    if (carry) get_cf(T2);  // first: it may call the materializer
    const bool writes = op != 7 && op != 8;
    const bool dst_mem = (form == 0 || form == 2) && in.mod != 3;
    const unsigned dreg0 = form == 3 ? 0 : form == 1 ? in.reg : in.rm;
    if (size == 4 && !dst_mem && writes && !carry && (form == 2 || form == 3) && !flags_live(F_ARITH)) {
        // register op= immediate, flags dead: one instruction when the immediate fits
        const int32_t si = op == 5 ? -(int32_t)imm : (int32_t)imm;
        u32 d = HR(dreg0);
        if ((op == 0 || op == 5) && si >= -32768 && si < 32768) { ppc_addi(def(dreg0), d, (u32)si); return true; }
        if (op == 1 && imm < 0x10000) { ppc_ori(def(dreg0), d, imm); return true; }
        if (op == 6 && imm < 0x10000) { ppc_xori(def(dreg0), d, imm); return true; }
        if (op == 4 && imm < 0x10000) { ppc_andi(def(dreg0), d, imm); return true; }
    }
    // source operand -> bv
    u32 a, bv;
    auto rdreg = [&](unsigned r, u32 tmp) -> u32 {
        if (size == 4) return HR(r);
        if (size == 2) get16(r, tmp); else get8(r, tmp);
        return tmp;
    };
    if (form == 2 || form == 3) {
        li32(T3, size == 1 ? (imm & 0xFF) : size == 2 ? (imm & 0xFFFF) : imm);
        bv = T3;
    } else if (form == 0) {  // r/m <- reg
        bv = rdreg(in.reg, T3);
    } else {  // reg <- r/m
        if (in.mod != 3) { ea(in); load(size, T0, T3); bv = T3; }
        else bv = rdreg(in.rm, T3);
    }
    unsigned dreg = form == 3 ? 0 : form == 1 ? in.reg : in.rm;
    // fast case: 32-bit register destination, flags dead: operate in place (immediates fitting 16 bits inline)
    if (size == 4 && !dst_mem && writes && !carry && !flags_live(F_ARITH)) {
        u32 d = HR(dreg);
        switch (op) {
        case 0: ppc_addx(def(dreg), d, bv, 0, 0); break;
        case 1: ppc_orx(def(dreg), d, bv, 0); break;
        case 4: ppc_andx(def(dreg), d, bv, 0); break;
        case 5: ppc_subfx(def(dreg), bv, d, 0, 0); break;
        case 6: ppc_xorx(def(dreg), d, bv, 0); break;
        default: return false;
        }
        return true;
    }
    // destination operand -> a
    if (dst_mem) { ea(in); load(size, T0, T1); a = T1; }
    else a = rdreg(dreg, T1);
    const u32 r = T4;
    switch (op) {
    case 0: ppc_addx(r, a, bv, 0, 0); break;
    case 2: ppc_addx(r, a, bv, 0, 0); ppc_addx(r, r, T2, 0, 0); break;
    case 3: ppc_subfx(r, bv, a, 0, 0); ppc_subfx(r, T2, r, 0, 0); break;
    case 1: ppc_orx(r, a, bv, 0); break;
    case 4: case 8: ppc_andx(r, a, bv, 0); break;
    case 5: case 7: ppc_subfx(r, bv, a, 0, 0); break;
    case 6: ppc_xorx(r, a, bv, 0); break;
    default: return false;
    }
    if (size == 1) rlwinm(r, r, 0, 24, 31);
    if (size == 2) rlwinm(r, r, 0, 16, 31);
    const uint32_t szc = size == 4 ? 2 : size == 2 ? 1 : 0;
    const uint32_t kind = ((op == 0 || op == 2 ? LF_ADD : (op == 5 || op == 7 || op == 3) ? LF_SUB : LF_LOGIC) << 2) | szc;
    const bool live = flags_live(F_ARITH);
    if (carry) {
        // the kind depends on the carry in: ADD/SUB + 8 = ADC/SBB (cin = 1)
        auto rec = [&]() {
            rlwinm(R11, T2, 5, 26, 26);
            ppc_addi(R11, R11, kind);  // (not r0: addi would read 0)
            ppc_stw(R11, RCPU, OFF_LFK);
            ppc_stw(a, RCPU, OFF_LFA);
            ppc_stw(bv, RCPU, OFF_LFB);
            ppc_stw(r, RCPU, OFF_LFR);
            fstate = F_UNKNOWN;
        };
        if (dst_mem) { store(size, T0, r); if (live) rec(); return true; }
        if (live) rec();
        if (size == 4) mr(def(dreg), r);
        else if (size == 2) set16(dreg, r);
        else set8(dreg, r);
        return true;
    }
    if (writes && dst_mem) {
        store(size, T0, r);
        if (live) record(kind, a, bv, r);
        return true;
    }
    if (live && size == 4) {  // register operands (maybe the destination) as copies: the record can stay in registers
        if (!is_temp(a)) { mr(T1, a); a = T1; }
        if (!is_temp(bv)) { mr(T3, bv); bv = T3; }
    }
    if (live) record(kind, a, bv, r);
    if (writes) {
        if (size == 4) mr(def(dreg), r);
        else if (size == 2) set16(dreg, r);
        else set8(dreg, r);
    }
    return true;
}


}  // namespace jit
}  // namespace x86
