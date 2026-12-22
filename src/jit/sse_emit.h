// SSE (Cpu::xmm), one emitter for both tiers: moves, conversions, compares, arithmetic, logic, shuffles, min / max. The
// XMM registers live in Cpu; the guest registers are in r14-r21 (abi.h). Scratch: r0, r3-r12, f0-f13 and the host's A, D.
// The host H (tier 1's Compiler, tier 2's Emitter) gives:
//   A, D                      address and data registers (A is not read after the range check, D may be r3-r12 free)
//   ea(in)                    the memory operand's address into A
//   fast_range(A, n, st, slow)  r12 = RRAM offset of [A, A + n) in plain RAM, else a branch pushed to slow
//   load4(slow), store4(slow) 32 bits at A into D / from D
//   def(n), flags_set(), call(fn)
//   interp(in)                the interpreter runs the instruction (nothing of it has happened yet)
// emit(): false = the form is not inline, nothing was emitted.
#pragma once
#include <vector>

#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/abi.h"
#include "jit/helpers.h"
#include "jit/x87/fast.h"

namespace x86 {
namespace jit {

template <class H> struct SseEmit {
    H &h;
    explicit SseEmit(H &host) : h(host) {}

    // the slow ways of an instruction, after its fast code: the interpreter
    void finish(const Insn &in, const std::vector<uint32_t *> &slow)
    {
        if (slow.empty()) return;
        uint32_t *done = b_fwd();
        for (uint32_t *p : slow) bind(p);
        h.interp(in);
        bind(done);
    }

    // movups / movaps / movntps (no prefix): xmm registers live in Cpu; 16 bytes of fast RAM inline, anything else
    // (unaligned movaps, MMIO, other memory, code pages) through the interpreter
    bool sse_move(const Insn &in)
    {
        const unsigned o = in.op & 0xFF;
        if (in.rep || in.opsize_prefix) return false;
        const bool aligned = o == 0x28 || o == 0x29 || o == 0x2B, to_xmm = o == 0x10 || o == 0x28;
        const uint32_t xd = OFF_XMM + 16 * in.reg;
        if (in.mod == 3) {
            if (o == 0x2B) return false;  // #UD
            const uint32_t xs = OFF_XMM + 16 * (to_xmm ? in.rm : in.reg), xt = OFF_XMM + 16 * (to_xmm ? in.reg : in.rm);
            for (int i = 0; i < 4; i++) { ppc_lwz(R3 + i, RCPU, xs + 4 * i); }
            for (int i = 0; i < 4; i++) { ppc_stw(R3 + i, RCPU, xt + 4 * i); }
            return true;
        }
        h.ea(in);
        std::vector<uint32_t *> slow;
        if (aligned) {
            ppc_andi(R0, h.A, 15);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        h.fast_range(h.A, 16, !to_xmm, slow);
        if (to_xmm) {
            for (int i = 0; i < 4; i++) {
                ppc_lwbrx(R3 + i, RRAM, R12);
                if (i < 3) ppc_addi(R12, R12, 4);
            }
            for (int i = 0; i < 4; i++) ppc_stw(R3 + i, RCPU, xd + 4 * i);
        } else {
            for (int i = 0; i < 4; i++) ppc_lwz(R3 + i, RCPU, xd + 4 * i);
            for (int i = 0; i < 4; i++) {
                ppc_stwbrx(R3 + i, RRAM, R12);
                if (i < 3) ppc_addi(R12, R12, 4);
            }
        }
        finish(in, slow);
        return true;
    }

    // addps/ss, subps/ss, mulps/ss, divps/ss on the PowerPC FPU. Exact (same bits and MXCSR flags as the
    // interpreter's SoftFloat) under guards: MXCSR at its default control (masks set, round to nearest, no FTZ),
    // every operand a normal number or zero (no NaN, infinity or denormal), every result normal (so no zero divisor).
    // PowerPC single-precision ops round correctly, so results match; the inexact flag (PE) comes from FPSCR.XX, and
    // only while MXCSR does not have it yet (it is sticky: after a game's first inexact result it always is).
    // Anything else runs in the interpreter, which still has the untouched inputs.
    // Class test: x + 00800000 has an empty 7F000000 field for exponents 0 and 255 only; those leave the line (a zero
    // comes back).
    struct Side { uint32_t *br, *back; u32 x; int lane; };  // lane < 0: an operand; else lane's result
    void side_test(u32 x, int lane, std::vector<Side> &side)
    {
        ppc_addis(R0, x, 0x80);
        ppc_rlwinmx(R0, R0, 0, 1, 7, 1);
        uint32_t *br = bc_fwd(BO_TRUE, CR_EQ);
        side.push_back({br, g_emit, x, lane});
    }
    bool sse_arith(const Insn &in)
    {
        const unsigned o = in.op & 0xFF;
        if (in.opsize_prefix || in.rep == 0xF2) return false;
        const bool ss = in.rep == 0xF3, mem = in.mod != 3;
        const unsigned lanes = ss ? 1 : 4;
        const uint32_t xd = OFF_XMM + 16 * in.reg;
        std::vector<uint32_t *> slow;
        std::vector<Side> side;
        constexpr u32 CR1_NE = 4 * 1 + CR_EQ;  // (used with BO_FALSE: PE is set already)
        ppc_lwz(R3, RCPU, OFF_MXCSR);
        rlwinm(R4, R3, 0, 16, 25);  // control bits (6..15)
        rlwinm(R5, R3, 0, 26, 26);  // PE
        ppc_cmpli(0, R4, 0x1F80, 0);
        ppc_cmpli(1, R5, 0, 0);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        // b's lanes in r3-r6 and memory the lfs can read: the XMM register in Cpu, or a copy in the scratch area
        const u32 bbase = mem ? (u32)RCTX : (u32)RCPU;
        const uint32_t boff = mem ? CTX_SCR : OFF_XMM + 16 * in.rm;
        if (mem) {
            h.ea(in);
            if (!ss) {
                ppc_andi(R0, h.A, 15);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            }
            h.fast_range(h.A, 4 * lanes, false, slow);
            for (unsigned i = 0; i < lanes; i++) {
                ppc_lwbrx(R3 + i, RRAM, R12);
                if (i + 1 < lanes) ppc_addi(R12, R12, 4);
            }
            for (unsigned i = 0; i < lanes; i++) ppc_stw(R3 + i, RCTX, CTX_SCR + 4 * i);
        } else for (unsigned i = 0; i < lanes; i++) ppc_lwz(R3 + i, RCPU, boff + 4 * i);
        for (unsigned i = 0; i < lanes; i++) side_test(R3 + i, -1, side);
        for (unsigned i = 0; i < lanes; i++) {
            ppc_lwz(R7, RCPU, xd + 4 * i);
            ppc_lfs(1 + i, RCPU, xd + 4 * i);
            side_test(R7, -1, side);
            ppc_lfs(5 + i, bbase, boff + 4 * i);
        }
        uint32_t *pe = bc_fwd(BO_FALSE, CR1_NE);
        ppc_mtfsb0x(6, 0);  // FPSCR.XX = 0
        bind(pe);
        for (unsigned i = 0; i < lanes; i++) {
            const u32 r = 9 + i, a = 1 + i, b = 5 + i;
            switch (o) {
            case 0x58: ppc_faddsx(r, a, b, 0); break;
            case 0x5C: ppc_fsubsx(r, a, b, 0); break;
            case 0x59: ppc_fmulsx(r, a, b, 0); break;
            default: ppc_fdivsx(r, a, b, 0); break;
            }
        }
        for (unsigned i = 0; i < lanes; i++) ppc_stfs(9 + i, RCTX, CTX_SCR + 16 + 4 * i);
        for (unsigned i = 0; i < lanes; i++) ppc_lwz(R3 + i, RCTX, CTX_SCR + 16 + 4 * i);
        for (unsigned i = 0; i < lanes; i++) side_test(R3 + i, (int)i, side);
        pe = bc_fwd(BO_FALSE, CR1_NE);
        ppc_mffsx(0, 0);
        ppc_stfd(0, SP, 8);
        ppc_lwz(R7, SP, 12);
        ppc_rlwinmx(R7, R7, 0, 6, 6, 1);  // XX: inexact
        uint32_t *exact = bc_fwd(BO_TRUE, CR_EQ);
        ppc_lwz(R7, RCPU, OFF_MXCSR);
        ppc_ori(R7, R7, 0x20);  // PE
        ppc_stw(R7, RCPU, OFF_MXCSR);
        bind(exact), bind(pe);
        for (unsigned i = 0; i < lanes; i++) ppc_stw(R3 + i, RCPU, xd + 4 * i);
        uint32_t *done = b_fwd();
        // exponents 0 and 255. An operand: +-0 goes on, else slow. A result: a zero that is exact for a
        // reason the inputs show: mul with a +-0 operand, div with a +-0 dividend, add/sub of |a| == |b| (exact
        // cancellation, or zeros). Any other zero may be a denormal the FPU flushed (non-IEEE mode): slow. Signs agree
        // under round to nearest (the only mode the guard lets through): x*+-0 by xor, x + (-x) = +0, -0 + -0 = -0.
        for (const Side &z : side) {
            bind(z.br);
            ppc_rlwinmx(R0, z.x, 0, 1, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            if (z.lane >= 0) {
                ppc_lwz(R9, RCPU, xd + 4 * z.lane);  // a (the destination, not yet written)
                ppc_lwz(R10, bbase, boff + 4 * z.lane);
                if (o == 0x59) {
                    ppc_rlwinmx(R0, R9, 0, 1, 31, 1);
                    uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
                    ppc_rlwinmx(R0, R10, 0, 1, 31, 1);
                    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
                    bind(zero);
                } else {
                    if (o != 0x5E) ppc_xorx(R9, R9, R10, 0);
                    ppc_rlwinmx(R0, R9, 0, 1, 31, 1);
                    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
                }
            }
            patch(b_fwd(), z.back);
        }
        for (uint32_t *p : slow) bind(p);
        h.interp(in);
        bind(done);
        return true;
    }

    // SSE: the forms compiled inline, by family; false: the interpreter runs the instruction (the decoder's SSE
    // opcode here)
    bool emit(const Insn &in)
    {
        const unsigned o = in.op;
        switch (o) {
        case 0x110: case 0x111: case 0x128: case 0x129: case 0x12B:
            if (in.rep == 0xF3 && !in.opsize_prefix && (o == 0x110 || o == 0x111)) {  // movss
                const uint32_t xd = OFF_XMM + 16 * in.reg;
                if (in.mod == 3) {
                    const uint32_t xs = OFF_XMM + 16 * (o == 0x110 ? in.rm : in.reg), xt = OFF_XMM + 16 * (o == 0x110 ? in.reg : in.rm);
                    ppc_lwz(R3, RCPU, xs);
                    ppc_stw(R3, RCPU, xt);
                    return true;
                }
                std::vector<uint32_t *> slow;
                h.ea(in);
                if (o == 0x110) {
                    h.load4(slow);
                    li(R0, 0);
                    ppc_stw(h.D, RCPU, xd);
                    for (unsigned i = 1; i < 4; i++) ppc_stw(R0, RCPU, xd + 4 * i);
                } else {
                    ppc_lwz(h.D, RCPU, xd);
                    h.store4(slow);
                }
                finish(in, slow);
                return true;
            }
            return sse_move(in);
        case 0x158: case 0x159: case 0x15C: case 0x15E:
            return sse_arith(in);
        case 0x112: case 0x113: case 0x114: case 0x115: case 0x116: case 0x117: case 0x1C6:
            return sse_shuffle(in);
        case 0x15D: case 0x15F: case 0x1C2:
            return sse_minmax_cmp(in);
        case 0x12A: case 0x12C: case 0x12D:
            return sse_convert(in);
        case 0x150:
            return sse_movmsk(in);
        case 0x151: case 0x152: case 0x153:
            return sse_unary(in);
        case 0x12E: case 0x12F:
            return sse_compare(in);
        case 0x154: case 0x155: case 0x156: case 0x157:
            return sse_logic(in);
        default: break;
        }
        return false;
    }

    // cvtsi2ss xmm, r/m32 (h_cvtsi2ss) and cvttss2si / cvtss2si r32, xmm/m32 (h_cvt_f2i); refusals: the interpreter
    bool sse_convert(const Insn &in)
    {
        if (in.rep != 0xF3 || in.opsize_prefix) return false;
        const bool to_xmm = in.op == 0x12A;
        std::vector<uint32_t *> slow;
        u32 v = h.D;
        if (in.mod != 3) { h.ea(in); h.load4(slow); }
        else if (to_xmm) v = RG0 + (u32)in.rm;
        else ppc_lwz(h.D, RCPU, OFF_XMM + 16 * in.rm);
        mr(R4, v);
        mr(R3, RCPU);
        li(R5, to_xmm ? (int32_t)in.reg : in.op == 0x12C ? 1 : 0);
        h.call(to_xmm ? (const void *)h_cvtsi2ss : (const void *)h_cvt_f2i);
        ppc_cmpi(0, R3, 0, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
        if (!to_xmm) mr(h.def(in.reg), R4);
        finish(in, slow);
        return true;
    }

    // sqrtps/ss, rsqrtps/ss, rcpps/ss through h_sse_un: normal operands (sqrt: or zeros), else the interpreter
    bool sse_unary(const Insn &in)
    {
        if (in.opsize_prefix || in.rep == 0xF2) return false;
        const bool ss = in.rep == 0xF3;
        const unsigned lanes = ss ? 1 : 4;
        std::vector<uint32_t *> slow;
        if (in.mod == 3) ppc_addi(R4, RCPU, OFF_XMM + 16 * in.rm);
        else {
            h.ea(in);
            if (!ss) {
                ppc_andi(R0, h.A, 15);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            }
            h.fast_range(h.A, 4 * lanes, false, slow);
            for (unsigned i = 0; i < lanes; i++) {
                ppc_lwbrx(R5, RRAM, R12);
                ppc_stw(R5, RCTX, CTX_SCR + 4 * i);
                if (i + 1 < lanes) ppc_addi(R12, R12, 4);
            }
            ppc_addi(R4, RCTX, CTX_SCR);
        }
        mr(R3, RCPU);
        li(R5, (int32_t)((in.op & 0xFF) | lanes << 8 | in.reg << 12));
        h.call((const void *)h_sse_un);
        ppc_cmpi(0, R3, 0, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_EQ));
        finish(in, slow);
        return true;
    }

    // movmskps r32, xmm: the four signs
    bool sse_movmsk(const Insn &in)
    {
        if (in.opsize_prefix || in.rep || in.mod != 3) return false;
        li(R3, 0);
        for (unsigned i = 0; i < 4; i++) {
            ppc_lwz(R4, RCPU, OFF_XMM + 16 * in.rm + 4 * i);
            ppc_rlwimix(R3, R4, (1 + i) & 31, 31 - i, 31 - i, 0);
        }
        mr(h.def(in.reg), R3);
        return true;
    }

    // ucomiss / comiss: all arithmetic flags from one FPU compare; NaN, infinity or denormal operands: the interpreter
    bool sse_compare(const Insn &in)
    {
        const unsigned o = in.op;
        switch (o) {
        case 0x12E: case 0x12F: {  // ucomiss / comiss: all arithmetic flags; NaN / denormal: the interpreter
            if (in.rep || in.opsize_prefix) return false;
            std::vector<uint32_t *> slow;
            if (in.mod != 3) {
                h.ea(in);
                h.load4(slow);
                ppc_stw(h.D, RCTX, CTX_SCR);
            } else {
                ppc_lwz(h.D, RCPU, OFF_XMM + 16 * in.rm);
                ppc_stw(h.D, RCTX, CTX_SCR);
            }
            ppc_lwz(R5, RCPU, OFF_XMM + 16 * in.reg);
            for (int q = 0; q < 2; q++) {  // reject exponent 0xFF (NaN/inf: inf is fine but rare) and denormals
                const u32 x = q ? h.D : (u32)R5;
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
            finish(in, slow);
            h.flags_set();
            return true;
        }
        default: break;
        }
        return false;
    }

    // andps / andnps / orps / xorps: four 32-bit lanes in Cpu::xmm (16-byte aligned fast RAM for a memory operand)
    bool sse_logic(const Insn &in)
    {
        const unsigned o = in.op;
        switch (o) {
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
            h.ea(in);
            std::vector<uint32_t *> slow;
            ppc_andi(R0, h.A, 15);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            h.fast_range(h.A, 16, false, slow);
            for (int i = 0; i < 4; i++) {
                ppc_lwbrx(R4, RRAM, R12);
                if (i < 3) ppc_addi(R12, R12, 4);
                ppc_lwz(R3, RCPU, xd + 4 * i);
                combine(R3, R4);
                ppc_stw(R3, RCPU, xd + 4 * i);
            }
            finish(in, slow);
            return true;
        }
        default: break;
        }
        return false;
    }

    // shufps, unpcklps/unpckhps, movlps/movhps/movhlps/movlhps (load and store forms): lane moves in Cpu::xmm.
    // Memory: 16-byte aligned fast RAM (8 bytes, any alignment, for movlps/movhps), else the interpreter.
    bool sse_shuffle(const Insn &in)
    {
        const unsigned o = in.op & 0xFF;
        if (in.rep || in.opsize_prefix) return false;
        const uint32_t xd = OFF_XMM + 16 * in.reg;
        const bool half = o == 0x12 || o == 0x13 || o == 0x16 || o == 0x17;
        const bool store_form = o == 0x13 || o == 0x17;
        if (store_form && in.mod == 3) return false;  // #UD
        std::vector<uint32_t *> slow;
        // source lanes -> R3..R6 (only R3/R4 for the 8-byte memory forms)
        if (in.mod == 3) {
            for (int i = 0; i < 4; i++) ppc_lwz(R3 + i, RCPU, OFF_XMM + 16 * in.rm + 4 * i);
        } else if (!store_form) {
            h.ea(in);
            if (!half) {
                ppc_andi(R0, h.A, 15);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            }
            const unsigned n = half ? 2 : 4;
            h.fast_range(h.A, 4 * n, false, slow);
            for (unsigned i = 0; i < n; i++) {
                ppc_lwbrx(R3 + i, RRAM, R12);
                if (i + 1 < n) ppc_addi(R12, R12, 4);
            }
        }
        if (store_form) {  // movlps / movhps m64, xmm
            h.ea(in);
            h.fast_range(h.A, 8, true, slow);
            const unsigned lo = o == 0x13 ? 0 : 2;
            ppc_lwz(R3, RCPU, xd + 4 * lo);
            ppc_lwz(R4, RCPU, xd + 4 * lo + 4);
            ppc_stwbrx(R3, RRAM, R12);
            ppc_addi(R12, R12, 4);
            ppc_stwbrx(R4, RRAM, R12);
        } else {
            // destination lanes in R7..R10, then write the result lanes
            for (int i = 0; i < 4; i++) ppc_lwz(R7 + i, RCPU, xd + 4 * i);
            u32 out[4] = {R7, R8, R9, R10};
            const u32 A[4] = {R7, R8, R9, R10}, B[4] = {R3, R4, R5, R6};
            switch (o) {
            case 0x14: out[0] = A[0]; out[1] = B[0]; out[2] = A[1]; out[3] = B[1]; break;
            case 0x15: out[0] = A[2]; out[1] = B[2]; out[2] = A[3]; out[3] = B[3]; break;
            case 0xC6: {
                const unsigned im = in.imm;
                out[0] = A[im & 3]; out[1] = A[(im >> 2) & 3]; out[2] = B[(im >> 4) & 3]; out[3] = B[(im >> 6) & 3];
                break;
            }
            case 0x12:  // movlps m64 / movhlps (register: lanes 2,3 of the source)
                if (in.mod == 3) { out[0] = B[2]; out[1] = B[3]; } else { out[0] = B[0]; out[1] = B[1]; }
                break;
            default:    // 0x16 movhps m64 / movlhps
                out[2] = B[0];
                out[3] = B[1];
                break;
            }
            for (int i = 0; i < 4; i++) ppc_stw(out[i], RCPU, xd + 4 * i);
        }
        if (slow.empty()) return true;
        finish(in, slow);
        return true;
    }

    // minps/ss, maxps/ss, cmpps/ss: exact without rounding; NaN or denormal operands (IE / DE): the interpreter
    bool sse_minmax_cmp(const Insn &in)
    {
        const unsigned o = in.op & 0xFF;
        if (in.opsize_prefix || in.rep == 0xF2) return false;
        const bool ss = in.rep == 0xF3;
        const unsigned lanes = ss ? 1 : 4;
        const uint32_t xd = OFF_XMM + 16 * in.reg;
        const unsigned pred = in.imm & 7;
        std::vector<uint32_t *> slow;
        u32 bbase;
        uint32_t boff;
        if (in.mod == 3) { bbase = RCPU; boff = OFF_XMM + 16 * in.rm; }
        else {
            h.ea(in);
            if (!ss) { ppc_andi(R0, h.A, 15); slow.push_back(bc_fwd(BO_FALSE, CR_EQ)); }
            h.fast_range(h.A, ss ? 4 : 16, false, slow);
            for (unsigned i = 0; i < lanes; i++) {
                ppc_lwbrx(R5, RRAM, R12);
                ppc_stw(R5, RCTX, CTX_SCR + 4 * i);
                if (i + 1 < lanes) ppc_addi(R12, R12, 4);
            }
            bbase = RCTX;
            boff = CTX_SCR;
        }
        // results to the scratch area first (inputs stay untouched until every lane passed its guards)
        for (unsigned i = 0; i < lanes; i++) {
            ppc_lwz(R5, RCPU, xd + 4 * i);
            ppc_lwz(R6, bbase, boff + 4 * i);
            for (int q = 0; q < 2; q++) {
                const u32 x = q ? R6 : R5;
                rlwinm(R7, x, 9, 24, 31);
                ppc_addi(R7, R7, (u32)-1);
                ppc_cmpli(0, R7, 253, 0);
                uint32_t *ok = bc_fwd(BO_FALSE, CR_GT);
                ppc_rlwinmx(R7, x, 0, 1, 31, 1);  // exponent 0 or 255: only +-0 passes
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
                bind(ok);
            }
            ppc_stw(R5, RCTX, CTX_SCR + 16 + 4 * i);  // a (the lfs needs memory)
            ppc_lfs(1, RCTX, CTX_SCR + 16 + 4 * i);
            ppc_lfs(2, bbase, boff + 4 * i);
            ppc_fcmpu(0, 1, 2);
            if (o == 0x5D || o == 0x5F) {
                // min: a < b ? a : b; max: b < a ? a : b (equal, including +-0: b)
                uint32_t *take_a = bc_fwd(BO_TRUE, o == 0x5D ? CR_LT : CR_GT);
                mr(R5, R6);
                bind(take_a);
            } else {
                // predicates without NaNs: eq lt le unord(0) neq nlt nle ord(1)
                li(R5, 0);
                uint32_t *f = nullptr;
                switch (pred) {
                case 0: f = bc_fwd(BO_FALSE, CR_EQ); break;
                case 1: f = bc_fwd(BO_FALSE, CR_LT); break;
                case 2: f = bc_fwd(BO_TRUE, CR_GT); break;
                case 3: f = b_fwd(); break;
                case 4: f = bc_fwd(BO_TRUE, CR_EQ); break;
                case 5: f = bc_fwd(BO_TRUE, CR_LT); break;
                case 6: f = bc_fwd(BO_FALSE, CR_GT); break;
                default: break;
                }
                li(R5, -1);
                if (f) bind(f);
            }
            ppc_stw(R5, RCTX, CTX_SCR + 16 + 4 * i);
        }
        for (unsigned i = 0; i < lanes; i++) {
            ppc_lwz(R5, RCTX, CTX_SCR + 16 + 4 * i);
            ppc_stw(R5, RCPU, xd + 4 * i);
        }
        finish(in, slow);
        return true;
    }
};

}  // namespace jit
}  // namespace x86
