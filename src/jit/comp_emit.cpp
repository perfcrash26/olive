// Compiler: the per-instruction emitter (Compiler::emit) and block-end control flow
#include "jit/jit_internal.h"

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

bool Compiler::emit(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    if (it.side) { side_exit(it); return true; }
    if (in.adsize != 4 || in.lock) return false;
    const unsigned sz = in.opsize;
    const bool o4 = sz == 4;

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
    case 0xF6:
        if (in.reg == 0 || in.reg == 1) return alu(8, 1, in, 2, in.imm & 0xFF);
        if ((in.reg == 2 || in.reg == 3) && j.byte_unary) {  // E1: not / neg r/m8 (Halo 0x8043b neg bl: ~57 k a 5 s)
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
            else { mr(T1, get(in.rm)); v = T1; }
            u32 a = get(0);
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
            u32 d = get(2);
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
            uint32_t *div_ok = nullptr;
            if (j.div64) {  // a 64-bit dividend: h_div64 (no interpreter, no materialize); #DE stays the interpreter's
                mr(R4, v);
                li(R5, in.reg == 7);
                mr(R3, RCPU);
                call((const void *)h_div64);
                ppc_cmpi(0, R3, 0, 0);
                div_ok = bc_fwd(BO_FALSE, CR_EQ);
            }
            interp_call(it);
            if (div_ok) bind(div_ok);
            ppc_lwz(HR(0), RCPU, OFF_R);
            ppc_lwz(HR(2), RCPU, OFF_R + 8);
            bind(done);
            return true;
        }
        if (in.reg == 2 || in.reg == 3) {  // not / neg
            u32 v;
            if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
            else v = get(in.rm);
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

    // moves (8, 16 and 32 bits)
    case 0x88: case 0x89: case 0x8A: case 0x8B: {
        const unsigned n = (o & 1) ? sz : 1;
        const bool to_reg = (o & 2) != 0;
        auto rd = [&](unsigned r, u32 tmp) -> u32 {
            if (n == 4) return get(r);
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
            u32 v = get(0);
            if (n == 1) { get8(0, T1); v = T1; }
            else if (n == 2) { get16(0, T1); v = T1; }
            store(n, T0, v);
        }
        return true;
    }
    case 0x110: case 0x111: case 0x128: case 0x129: case 0x12B:
        if (in.rep == 0xF3 && !in.opsize_prefix && (o == 0x110 || o == 0x111)) {  // movss
            const uint32_t xd = OFF_XMM + 16 * in.reg;
            if (in.mod == 3) {
                const uint32_t xs = OFF_XMM + 16 * (o == 0x110 ? in.rm : in.reg), xt = OFF_XMM + 16 * (o == 0x110 ? in.reg : in.rm);
                ppc_lwz(R3, RCPU, xs);
                ppc_stw(R3, RCPU, xt);
                return true;
            }
            ea(in);
            if (o == 0x110) {
                load(4, T0, T1);
                li(R0, 0);
                ppc_stw(T1, RCPU, xd);
                ppc_stw(R0, RCPU, xd + 4);
                ppc_stw(R0, RCPU, xd + 8);
                ppc_stw(R0, RCPU, xd + 12);
            } else {
                ppc_lwz(T1, RCPU, xd);
                store(4, T0, T1);
            }
            return true;
        }
        return sse_move(it);
    case 0x158: case 0x159: case 0x15C: case 0x15E:
        return sse_arith(it);
    case 0x16F: case 0x17F: case 0x170: case 0x161: case 0x162: case 0x169: case 0x16A: case 0x1E7:
        return mmx_op(it);
    case 0x160: case 0x163: case 0x164: case 0x165: case 0x166: case 0x167: case 0x168: case 0x16B: case 0x16E:
    case 0x171: case 0x172: case 0x173: case 0x174: case 0x175: case 0x176: case 0x17E:
    case 0x1D1: case 0x1D2: case 0x1D3: case 0x1D5: case 0x1D8: case 0x1D9: case 0x1DB: case 0x1DC: case 0x1DD: case 0x1DF:
    case 0x1E1: case 0x1E2: case 0x1E4: case 0x1E5: case 0x1E8: case 0x1E9: case 0x1EB: case 0x1EC: case 0x1ED: case 0x1EF:
    case 0x1F1: case 0x1F2: case 0x1F3: case 0x1F5: case 0x1F8: case 0x1F9: case 0x1FA: case 0x1FC: case 0x1FD: case 0x1FE:
        return j.mmx_jit && mmx_ext(it);
    case 0x177:  // emms: TOP = 0, every tag empty (x86_sse.cpp Exec::simd)
        if (in.rep || in.opsize_prefix) return false;
        if (x87ch_on()) x87ch_break_emit(X87CH_MMX);
        li(R0, 0);
        ppc_stb(R0, RCPU, OFF_FTOP);
        li(R0, 0xFF);
        ppc_stb(R0, RCPU, OFF_FEMPTY);
        return true;
    case 0x118:  // prefetchnta / t0 / t1 / t2: a hint, never faults
        return in.mod != 3 && in.reg < 4;
    case 0x112: case 0x113: case 0x114: case 0x115: case 0x116: case 0x117: case 0x1C6:
        return sse_shuffle(it);
    case 0x15D: case 0x15F: case 0x1C2:
        return sse_minmax_cmp(it);
    case 0x12A:  // cvtsi2ss xmm, r/m32
        if (in.rep != 0xF3 || in.opsize_prefix) return false;
        {
            u32 v;
            if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
            else v = get(in.rm);
            mr(R3, RCPU);
            mr(R4, v);
            li(R5, (int32_t)in.reg);
            call((const void *)h_cvtsi2ss);
            ppc_cmpi(0, R3, 0, 0);
            uint32_t *done = bc_fwd(BO_FALSE, CR_EQ);
            sync();
            interp_call(it);
            bind(done);
        }
        return true;
    case 0x12C: case 0x12D:  // cvttss2si / cvtss2si r32, xmm/m32
        if (in.rep != 0xF3 || in.opsize_prefix) return false;
        {
            if (in.mod != 3) { ea(in); load(4, T0, T1); }
            else ppc_lwz(T1, RCPU, OFF_XMM + 16 * in.rm);
            mr(R3, RCPU);
            mr(R4, T1);
            li(R5, o == 0x12C ? 1 : 0);
            call((const void *)h_cvt_f2i);
            ppc_cmpi(0, R3, 0, 0);
            uint32_t *slow = bc_fwd(BO_TRUE, CR_EQ);
            mr(def(in.reg), R4);
            uint32_t *done = b_fwd();
            bind(slow);
            sync();
            interp_call(it);
            reload();
            bind(done);
        }
        return true;
    case 0x12E: case 0x12F: {  // ucomiss / comiss: all arithmetic flags; NaN / denormal: the interpreter
        if (in.rep || in.opsize_prefix) return false;
        std::vector<uint32_t *> slow;
        if (in.mod != 3) {
            ea(in);
            load(4, T0, T1);
            ppc_stw(T1, RCTX, CTX_SCR);
        } else {
            ppc_lwz(T1, RCPU, OFF_XMM + 16 * in.rm);
            ppc_stw(T1, RCTX, CTX_SCR);
        }
        ppc_lwz(R5, RCPU, OFF_XMM + 16 * in.reg);
        for (u32 x : {(u32)R5, (u32)T1}) {  // reject exponent 0xFF (NaN/inf: inf is fine but rare) and denormals
            rlwinm(R7, x, 9, 24, 31);
            ppc_addi(R7, R7, (u32)-1);
            ppc_cmpli(0, R7, 253, 0);
            uint32_t *ok = bc_fwd(BO_FALSE, CR_GT);
            ppc_rlwinmx(R7, x, 0, 1, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            bind(ok);
        }
        ppc_lfs(1, RCPU, OFF_XMM + 16 * in.reg);
        ppc_lfs(2, RCTX, CTX_SCR);
        ppc_fcmpu(1, 1, 2);
        // ZF = eq, CF = lt, PF = 0; OF/SF/AF = 0
        ppc_mfcr(R3);
        rlwinm(R4, R3, 5, 31, 31);   // cr1.lt (CR bit 4) -> CF (bit 0)
        rlwinm(R6, R3, 13, 25, 25);  // cr1.eq (CR bit 6) -> ZF (bit 6)
        ppc_orx(R4, R4, R6, 0);
        ppc_lwz(R6, RCPU, OFF_EFLAGS);
        li32(R7, ~F_ARITH);
        ppc_andx(R6, R6, R7, 0);
        ppc_orx(R6, R6, R4, 0);
        ppc_stw(R6, RCPU, OFF_EFLAGS);
        li(R7, 0);
        ppc_stw(R7, RCPU, OFF_LFK);
        uint32_t *done = b_fwd();
        for (uint32_t *p : slow) bind(p);
        sync();
        interp_call(it);
        bind(done);
        fstate = F_EFLAGS;
        return true;
    }
    case 0x154: case 0x155: case 0x156: case 0x157: {  // andps / andnps / orps / xorps
        if (in.rep || in.opsize_prefix) return false;
        const uint32_t xd = OFF_XMM + 16 * in.reg;
        const unsigned lo = o & 0xFF;
        auto combine = [&](u32 a, u32 bv) {
            if (lo == 0x54) ppc_andx(a, a, bv, 0);
            else if (lo == 0x55) ppc_andcx(a, bv, a, 0);  // ~a & b
            else if (lo == 0x56) ppc_orx(a, a, bv, 0);
            else ppc_xorx(a, a, bv, 0);
        };
        if (in.mod == 3) {
            const uint32_t xs = OFF_XMM + 16 * in.rm;
            for (int i = 0; i < 4; i++) {
                ppc_lwz(R3, RCPU, xd + 4 * i);
                ppc_lwz(R4, RCPU, xs + 4 * i);
                combine(R3, R4);
                ppc_stw(R3, RCPU, xd + 4 * i);
            }
            return true;
        }
        ea(in);
        std::vector<uint32_t *> slow;
        ppc_andi(R0, T0, 15);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        fast_range(T0, 16, false, slow);
        for (int i = 0; i < 4; i++) {
            ppc_lwbrx(R4, RRAM, R12);
            if (i < 3) ppc_addi(R12, R12, 4);
            ppc_lwz(R3, RCPU, xd + 4 * i);
            combine(R3, R4);
            ppc_stw(R3, RCPU, xd + 4 * i);
        }
        uint32_t *done = b_fwd();
        for (uint32_t *p : slow) bind(p);
        sync();
        interp_call(it);
        bind(done);
        return true;
    }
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
        else { mr(T1, get(in.rm)); v = T1; }
        u32 srcr = get(in.reg);
        uint32_t *skip = nullptr;
        if (cl) {
            rlwinm(T3, get(1), 0, 27, 31);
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
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        if (o == 0xD9 && in.mod != 3 && in.reg == 7) {  // fnstcw m16 (C runtime float-to-int: ~26k a 5 s in Halo)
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
        return x87(it);
    case 0x98:  // cbw / cwde
        if (o4) { u32 a = get(0); ppc_extshx(def(0), a, 0); }
        else { get8(0, T1); ppc_extsbx(T1, T1, 0); set16(0, T1); }
        return true;
    case 0xA4: case 0xA5: case 0xAA: case 0xAB:
        if (in.rep == 0xF2 || (in.opsize == 2 && (o & 1)) || in.seg != SEG_NONE) return false;
        string_op(it);
        return true;
    case 0x8D:
        if (!o4 || in.mod == 3) return false;
        ea(in, T0);
        mr(def(in.reg), T0);
        return true;
    case 0x1B6: case 0x1B7: case 0x1BE: case 0x1BF: {
        if (!o4) return false;
        const unsigned n = (o & 1) ? 2 : 1;
        const bool sx = o >= 0x1BE;
        if (in.mod != 3) { ea(in); load(n, T0, T1, sx); mr(def(in.reg), T1); return true; }
        if (n == 1) { get8(in.rm, T1); if (sx) ppc_extsbx(T1, T1, 0); }
        else { rlwinm(T1, get(in.rm), 0, 16, 31); if (sx) ppc_extshx(T1, T1, 0); }
        mr(def(in.reg), T1);
        return true;
    }
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB: case 0x1BA: {  // bt / bts / btr / btc: CF only
        if (!o4) return false;
        if (o == 0x1BA && in.reg < 4) return false;  // #UD
        if (o != 0x1BA && in.mod != 3) return false;  // bit string in memory: the interpreter
        const unsigned kind = o == 0x1BA ? in.reg - 4 : ((o & 0xFF) >> 3) & 3;
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else v = get(in.rm);
        if (o == 0x1BA) li(T3, (int32_t)(in.imm & 31));
        else rlwinm(T3, get(in.reg), 0, 27, 31);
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
        else { mr(T1, get(in.rm)); v = T1; }
        if (fstate != F_EFLAGS) call_materialize();
        get(in.reg);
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
    case 0x90: return true;  // nop (xchg eax, eax)
    case 0x9B: return true;  // fwait: a no-op here as in the interpreter (no unmasked x87 exceptions are raised)
    case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: {
        if (!o4) return false;
        unsigned r = o & 7;
        mr(T1, get(0));
        mov_reg(0, r);
        mr(def(r), T1);
        return true;
    }
    case 0x87:
        if (!o4 || in.mod != 3) return false;
        mr(T1, get(in.rm));
        mov_reg(in.rm, in.reg);
        mr(def(in.reg), T1);
        return true;
    case 0x99:  // cdq / cwd
        if (o4) { u32 s0 = get(0); ppc_srawix(def(2), s0, 31, 0); }
        else { get16(0, T1); ppc_extshx(T1, T1, 0); ppc_srawix(T1, T1, 16, 0); set16(2, T1); }
        return true;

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
            if (o == 0xFF && in.reg == 6 && o4 && j.push_rm) {  // push r/m32: the operand (its address with the old esp)
                if (in.mod != 3) { ea(in); load(4, T0, T1); }
                else mr(T1, get(in.rm));
                ppc_addi(T0, get(4), (u32)-4);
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
            u32 s = get(r);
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
            } else if (fstate == F_UNKNOWN && j.cf_runtime) {  // the record's kind at run time (cf_runtime)
                cf_runtime(R5);
                ppc_lwz(R6, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R6, R5, 0, 31, 31, 0);
                ppc_stw(R6, RCPU, OFF_EFLAGS);
                fstate = F_EFLAGS;  // CF is current in EFLAGS (the rest comes from the record below)
            } else if (fstate == F_UNKNOWN && j.cond_from_record) {
                // an earlier block's record, its kind known only at run time: 32-bit subtract (CF = a < b) or logic
                // (CF = 0) inline, anything else through the materializer
                ppc_lwz(R6, RCPU, OFF_LFK);
                ppc_cmpi(1, R6, (LF_SUB << 2) | 2, 0);
                uint32_t *not_sub = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                ppc_lwz(R3, RCPU, OFF_LFA);
                ppc_lwz(R4, RCPU, OFF_LFB);
                ppc_cmpl(0, R3, R4, 0);
                ppc_mfcr(R5);
                rlwinm(R5, R5, 1, 31, 31);  // CR0.LT
                uint32_t *have_sub = b_fwd();
                bind(not_sub);
                ppc_cmpi(1, R6, (LF_LOGIC << 2) | 2, 0);
                uint32_t *not_logic = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                li(R5, 0);
                uint32_t *have_logic = b_fwd();
                bind(not_logic);
                mr(R3, RCPU);
                call((const void *)h_materialize);
                uint32_t *done = b_fwd();
                bind(have_sub);
                bind(have_logic);
                ppc_lwz(R6, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R6, R5, 0, 31, 31, 0);
                ppc_stw(R6, RCPU, OFF_EFLAGS);
                bind(done);
                fstate = F_EFLAGS;  // CF is current in EFLAGS on every path (the rest comes from the record below)
            } else {
                call_materialize();
            }
        }
        if (!mem && size == 4 && !store_in_insn && cur_k + 1 < items.size() && !items[cur_k + 1].followed) {
            const unsigned nop = items[cur_k + 1].in.op;
            if ((nop >= 0x70 && nop <= 0x7F) || (nop >= 0x180 && nop <= 0x18F)) {
                // the next instruction is a jcc (it writes no register): add on the resident register and hold the
                // record as that register; a (r -/+ 1) and b (1) are rebuilt only where the record is read or stored
                u32 s = get(r);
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
        else if (size == 4) v = get(r);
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

    // stack
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
        if (!o4) return false;
        mr(T1, get(o & 7));  // push esp pushes the old value
        ppc_addi(T0, get(4), (u32)-4);
        ea_hoist = false;
        store(4, T0, T1);
        mr(def(4), T0);
        return true;
    case 0x68: case 0x6A:
        if (!o4) return false;
        li32(T1, o == 0x6A ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm);
        ppc_addi(T0, get(4), (u32)-4);
        ea_hoist = false;
        store(4, T0, T1);
        mr(def(4), T0);
        return true;
    case 0x58: case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: {
        if (!o4) return false;
        const unsigned r = o & 7;
        u32 sp = get(4);
        load(4, sp, T1);
        ppc_addi(def(4), sp, 4);
        mr(def(r), T1);  // pop esp: the loaded value wins
        return true;
    }
    case 0xC9:  // leave
        if (!o4) return false;
        { u32 bp = get(5); load(4, bp, T1); ppc_addi(def(4), bp, 4); mr(def(5), T1); }
        return true;

    // shifts by an immediate / 1 / CL: shl, shr, sar (32-bit)
    case 0xC0: case 0xD0: case 0xD2: case 0xC1: case 0xD1: case 0xD3: {
        const unsigned n = (o & 1) ? sz : 1;
        if ((in.reg == 0 || in.reg == 1) && n == 4) {  // rol / ror: CF and OF only, nothing when the count is 0
            const bool cl = o == 0xD3;
            const unsigned cnt = o == 0xD1 ? 1 : (in.imm & 31);
            if (!cl && cnt == 0) {
                if (in.mod != 3) { ea(in); load(4, T0, T1); store(4, T0, T1); }
                return true;
            }
            // a count in CL may be 0 at run time (flags unchanged, the skip below): the flags must already be real EFLAGS
            // on both paths, not only on the rotating one (else later readers saw a stale record; cleanup audit)
            if (cl && flags_live(F_CF | F_OF) && fstate != F_EFLAGS) call_materialize();
            u32 v = T1;
            if (in.mod != 3) { ea(in); load(4, T0, T1); }
            else mr(T1, get(in.rm));
            uint32_t *skip = nullptr;
            if (cl) {
                rlwinm(T3, get(1), 0, 27, 31);
                ppc_cmpi(0, T3, 0, 0);
                skip = bc_fwd(BO_TRUE, CR_EQ);
                if (in.reg == 1) ppc_subfic(T3, T3, 32);  // ror n = rol 32-n
                ppc_rlwnmx(T4, v, T3, 0, 31, 0);
            } else {
                rlwinm(T4, v, in.reg == 0 ? cnt : 32 - cnt, 0, 31);
            }
            if (in.mod != 3) store(4, T0, T4);
            if (flags_live(F_CF | F_OF)) {
                if (fstate != F_EFLAGS) call_materialize();
                if (in.reg == 0) { rlwinm(R3, T4, 0, 31, 31); rlwinm(R4, T4, 1, 31, 31); }  // cf = bit 0, msb
                else { rlwinm(R3, T4, 1, 31, 31); rlwinm(R4, T4, 2, 31, 31); }             // cf = msb, bit 30
                ppc_xorx(R4, R4, R3, 0);  // rol: msb ^ cf; ror: msb ^ bit 30
                ppc_lwz(R5, RCPU, OFF_EFLAGS);
                ppc_rlwimix(R5, R3, 0, 31, 31, 0);
                ppc_rlwimix(R5, R4, 11, 20, 20, 0);
                ppc_stw(R5, RCPU, OFF_EFLAGS);
            }
            if (in.mod == 3) mr(def(in.rm), T4);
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
        else if (n == 4) mr(T1, get(in.rm));
        else get8(in.rm, T1);
        const uint32_t kind = ((op == 4 ? LF_SHL : op == 5 ? LF_SHR : LF_SAR) << 2) | (n == 4 ? 2 : 0);
        const bool live = flags_live(F_ARITH);
        u32 sv = v;
        if (op == 7 && n == 1) { ppc_extsbx(T2, v, 0); sv = T2; }
        if (cl) rlwinm(T3, get(1), 0, 27, 31);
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

    // imul
    case 0x1AF: case 0x69: case 0x6B: {
        if (!o4) return false;
        u32 a;
        if (in.mod != 3) { ea(in); load(4, T0, T1); a = T1; }
        else a = get(in.rm);
        u32 bv;
        if (o == 0x1AF) bv = get(in.reg);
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
    case 0x140: case 0x141: case 0x142: case 0x143: case 0x144: case 0x145: case 0x146: case 0x147:
    case 0x148: case 0x149: case 0x14A: case 0x14B: case 0x14C: case 0x14D: case 0x14E: case 0x14F: {
        if (!o4) return false;
        u32 v;
        if (in.mod != 3) { ea(in); load(4, T0, T1); v = T1; }
        else v = get(in.rm);
        get(in.reg);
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
        if (cp.live_out) cp.flush_rec();
        else cp.drop_rec();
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
        li32(T1, it.next);
        ppc_addi(T0, cp.get(4), (u32)-4);
        cp.ea_hoist = false;
        cp.store(4, T0, T1);
        mr(cp.def(4), T0);
        cp.flush();
        cp.static_exit(rel());
        return true;
    }
    case 0xC3: case 0xC2: {
        u32 sp = cp.get(4);
        cp.load(4, sp, T1);
        addi32(cp.def(4), sp, o == 0xC2 ? 4 + (int32_t)(in.imm & 0xFFFF) : 4);
        cp.flush();
        cp.dynamic_exit_reg(T1);
        return true;
    }
    case 0xFF:
        if (in.reg == 2 || in.reg == 4) {  // call / jmp r/m32
            if (in.mod != 3) { cp.ea(in); cp.load(4, T0, T2); }
            else mr(T2, cp.get(in.rm));
            if (in.reg == 2) {
                li32(T1, it.next);
                ppc_addi(T0, cp.get(4), (u32)-4);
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
