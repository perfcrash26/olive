// Compiler: SSE / MMX moves, arithmetic, shuffles, min / max / compare
#include "jit/jit_internal.h"

namespace x86 {
namespace jit {

// movups / movaps / movntps (no prefix): xmm registers live in Cpu; 16 bytes of fast RAM inline, anything else
// (unaligned movaps, MMIO, other memory, code pages) through the interpreter
bool Compiler::sse_move(const Item &it)
{
    const Insn &in = it.in;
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
    ea(in);
    std::vector<uint32_t *> slow;
    if (aligned) {
        ppc_andi(R0, T0, 15);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    }
    fast_range(T0, 16, !to_xmm, slow);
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
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    interp_call(it);  // the instruction leaves the general registers alone: no reload
    bind(done);
    return true;
}

// addps/ss, subps/ss, mulps/ss, divps/ss on the PowerPC FPU. Exact (same bits and MXCSR flags as the
// interpreter's SoftFloat) under guards: MXCSR at its default control (masks set, round to nearest, no FTZ),
// every operand a normal number or zero (no NaN, infinity or denormal; no zero divisor), every result normal.
// PowerPC single-precision ops round correctly, so results match; the inexact flag (PE) comes from FPSCR.XX.
// Anything else runs in the interpreter, which still has the untouched inputs.
bool Compiler::sse_arith(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op & 0xFF;
    if (in.opsize_prefix || in.rep == 0xF2) return false;
    const bool ss = in.rep == 0xF3;
    const unsigned lanes = ss ? 1 : 4;
    const uint32_t xd = OFF_XMM + 16 * in.reg;
    std::vector<uint32_t *> slow;
    ppc_lwz(R3, RCPU, OFF_MXCSR);
    rlwinm(R4, R3, 0, 16, 25);  // control bits (6..15)
    ppc_cmpli(0, R4, 0x1F80, 0);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    // source lanes: an XMM register in Cpu, or memory copied to the scratch area (host order)
    u32 bbase;
    uint32_t boff;
    if (in.mod == 3) {
        bbase = RCPU;
        boff = OFF_XMM + 16 * in.rm;
    } else {
        ea(in);
        if (!ss) {
            ppc_andi(R0, T0, 15);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        fast_range(T0, ss ? 4 : 16, false, slow);
        for (unsigned i = 0; i < lanes; i++) {
            ppc_lwbrx(R5, RRAM, R12);
            ppc_stw(R5, RCTX, CTX_SCR + 4 * i);
            if (i + 1 < lanes) ppc_addi(R12, R12, 4);
        }
        bbase = RCTX;
        boff = CTX_SCR;
    }
    // operand classes: normal or +-0 (exponent 1..254, or the whole value 0)
    auto check_in = [&](u32 x, bool nonzero) {
        rlwinm(R7, x, 9, 24, 31);
        ppc_addi(R7, R7, (u32)-1);
        ppc_cmpli(0, R7, 253, 0);
        uint32_t *ok = bc_fwd(BO_FALSE, CR_GT);
        ppc_rlwinmx(R7, x, 0, 1, 31, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        if (nonzero) slow.push_back(b_fwd());
        bind(ok);
    };
    ppc_mtfsb0x(6, 0);  // FPSCR.XX = 0
    for (unsigned i = 0; i < lanes; i++) {
        ppc_lwz(R5, RCPU, xd + 4 * i);
        check_in(R5, false);
        ppc_lwz(R6, bbase, boff + 4 * i);
        check_in(R6, o == 0x5E);
        ppc_lfs(1, RCPU, xd + 4 * i);
        ppc_lfs(2, bbase, boff + 4 * i);
        const u32 fr = 3 + i;
        switch (o) {
        case 0x58: ppc_faddsx(fr, 1, 2, 0); break;
        case 0x5C: ppc_fsubsx(fr, 1, 2, 0); break;
        case 0x59: ppc_fmulsx(fr, 1, 2, 0); break;
        default: ppc_fdivsx(fr, 1, 2, 0); break;
        }
    }
    // results must be normal numbers (no overflow, underflow or NaN), or a zero that is exact for a reason the
    // inputs show: mul with a +-0 operand, div with a +-0 dividend, add/sub of |a| == |b| (exact cancellation,
    // or zeros). Any other zero may be a denormal the FPU flushed (non-IEEE mode): slow. Signs agree under
    // round to nearest (the only mode the guard lets through): x*+-0 by xor, x + (-x) = +0, -0 + -0 = -0.
    for (unsigned i = 0; i < lanes; i++) {
        ppc_stfs(3 + i, RCTX, CTX_SCR + 16 + 4 * i);
        ppc_lwz(R5, RCTX, CTX_SCR + 16 + 4 * i);
        rlwinm(R7, R5, 9, 24, 31);
        ppc_addi(R7, R7, (u32)-1);
        ppc_cmpli(0, R7, 253, 0);
        uint32_t *normal = bc_fwd(BO_FALSE, CR_GT);
        ppc_rlwinmx(R0, R5, 0, 1, 31, 1);  // the result +-0?
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        ppc_lwz(R9, RCPU, xd + 4 * i);        // a (the destination, not yet written)
        ppc_lwz(R10, bbase, boff + 4 * i);    // b
        if (o == 0x59) {
            ppc_rlwinmx(R0, R9, 0, 1, 31, 1);
            uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
            ppc_rlwinmx(R0, R10, 0, 1, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            bind(zero);
        } else if (o == 0x5E) {
            ppc_rlwinmx(R0, R9, 0, 1, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        } else {
            ppc_xorx(R11, R9, R10, 0);
            ppc_rlwinmx(R0, R11, 0, 1, 31, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        bind(normal);
    }
    ppc_mffsx(0, 0);
    ppc_stfd(0, SP, 8);
    ppc_lwz(R8, SP, 12);
    // commit
    for (unsigned i = 0; i < lanes; i++) {
        ppc_lwz(R5, RCTX, CTX_SCR + 16 + 4 * i);
        ppc_stw(R5, RCPU, xd + 4 * i);
    }
    ppc_rlwinmx(R8, R8, 0, 6, 6, 1);  // XX: inexact
    uint32_t *exact = bc_fwd(BO_TRUE, CR_EQ);
    ppc_lwz(R3, RCPU, OFF_MXCSR);
    ppc_ori(R3, R3, 0x20);  // PE
    ppc_stw(R3, RCPU, OFF_MXCSR);
    bind(exact);
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    interp_call(it);
    bind(done);
    return true;
}

// MMX moves and lane shuffles on the x87 register file (Cpu::fpu.st[i]: sig as two big-endian words, +0 bits
// 63..32, +4 bits 31..0; se = 0xFFFF): movq (6F, 7F), pshufw (70), punpcklwd / punpckldq / punpckhwd / punpckhdq
// (61 62 69 6A), as Simd::run_mmx does them. Every MMX instruction sets TOP = 0 and all tags valid. Memory
// operands (8 bytes, as the interpreter reads them): fast RAM, else the interpreter.
bool Compiler::mmx_op(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op & 0xFF;
    if (in.rep || in.opsize_prefix) return false;  // F2 / F3 / 66: SSE forms
    if (x87ch_on()) x87ch_break_emit(X87CH_MMX);  // MMX registers alias st[]
    if (j.x87_live) x87_sync_emit();
    auto st = [](unsigned i) { return OFF_FST + (uint32_t)sizeof(F80) * i; };
    std::vector<uint32_t *> slow;
    if ((o == 0x7F || o == 0xE7) && in.mod != 3) {  // movq m64, mm; movntq (the same store, no cache hint here)
        ea(in);
        fast_range(T0, 8, true, slow);
        ppc_lwz(R4, RCPU, st(in.reg));
        ppc_lwz(R3, RCPU, st(in.reg) + 4);
        ppc_stwbrx(R3, RRAM, R12);
        ppc_addi(R12, R12, 4);
        ppc_stwbrx(R4, RRAM, R12);
    } else {
        // the source in R4 (bits 63..32) : R3 (31..0)
        if (in.mod == 3) {
            const unsigned sr = o == 0x7F ? in.reg : in.rm;
            ppc_lwz(R4, RCPU, st(sr));
            ppc_lwz(R3, RCPU, st(sr) + 4);
        } else {
            ea(in);
            fast_range(T0, 8, false, slow);
            ppc_lwbrx(R3, RRAM, R12);
            ppc_addi(R12, R12, 4);
            ppc_lwbrx(R4, RRAM, R12);
        }
        const unsigned d = o == 0x7F ? in.rm : in.reg;
        u32 hi = R4, lo = R3;
        if (o == 0x70) {  // pshufw: result word i = source word (imm >> 2i) & 3
            for (unsigned i = 0; i < 4; i++) {
                const unsigned k = (in.imm >> (2 * i)) & 3;
                const bool rot = (k & 1) != (i & 1);
                ppc_rlwimix(i < 2 ? R5 : R6, k < 2 ? R3 : R4, rot ? 16 : 0, (i & 1) ? 0 : 16, (i & 1) ? 15 : 31, 0);
            }
            lo = R5, hi = R6;
        } else if (o != 0x6F && o != 0x7F) {  // punpck*: interleave the destination (a) with the source (b)
            ppc_lwz(R8, RCPU, st(d));
            ppc_lwz(R7, RCPU, st(d) + 4);
            const bool high = o >= 0x68;
            const u32 a = high ? R8 : R7, b = high ? R4 : R3;
            if (o == 0x62 || o == 0x6A) lo = a, hi = b;  // dq: b.dword : a.dword
            else {  // wd: b.w1 a.w1 : b.w0 a.w0 (of the chosen halves)
                rlwinm(R5, b, 16, 0, 15);
                ppc_rlwimix(R5, a, 0, 16, 31, 0);
                rlwinm(R6, a, 16, 16, 31);
                ppc_rlwimix(R6, b, 0, 0, 15, 0);
                lo = R5, hi = R6;
            }
        }
        ppc_stw(hi, RCPU, st(d));
        ppc_stw(lo, RCPU, st(d) + 4);
        li(R0, -1);
        ppc_sth(R0, RCPU, st(d) + 8);  // se = 0xFFFF
    }
    li(R0, 0);
    ppc_stb(R0, RCPU, OFF_FTOP);
    ppc_stb(R0, RCPU, OFF_FEMPTY);
    if (slow.empty()) return true;
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    if ((o == 0x7F || o == 0xE7) && in.mod != 3 && j.mmx_store_helper) {
        // E1: a store that is not plain RAM (a watched page: Halo's push-buffer copy, ~340 k a 5 s) through the
        // store helper (two h_write, the watch / code / MMIO rules of any store) instead of the whole interpreter
        li32(R0, it.eip);
        ppc_stw(R0, RCPU, OFF_EIP);
        ea(in);
        mr(R4, T0);
        ppc_lwz(R5, RCPU, st(in.reg));      // bits 63..32
        ppc_lwz(R6, RCPU, st(in.reg) + 4);  // bits 31..0
        li32(R7, (uint32_t)(uintptr_t)b);
        li32(R8, it.next);
        mr(R3, RCPU);
        call((const void *)h_store64);
        ppc_cmpi(0, R3, 0, 0);
        uint32_t *bad = bc_fwd(BO_FALSE, CR_EQ);
        stubs.push_back({Stub::FAULT_INTERP, bad, cur_k, 0, it.eip});
    } else
        interp_call(it);  // general registers untouched: no reload
    bind(done);
    return true;
}

namespace {
// lane of w bits at bit p of word s into d (sign- or zero-extended)
void lane_get(u32 d, u32 s, unsigned p, unsigned w, bool sgn)
{
    if (w == 32) { mr(d, s); return; }
    if (!sgn) { rlwinm(d, s, (32 - p) & 31, 32 - w, 31); return; }
    if (p + w == 32) { ppc_srawix(d, s, 32 - w, 0); return; }
    if (p == 0) { if (w == 16) ppc_extshx(d, s, 0); else ppc_extsbx(d, s, 0); return; }
    rlwinm(d, s, (32 - p - w) & 31, 0, w - 1);
    ppc_srawix(d, d, 32 - w, 0);
}
// the low w bits of v into lane p of d (every lane of d gets written: d's old bits do not matter)
void lane_put(u32 d, u32 v, unsigned p, unsigned w) { ppc_rlwimix(d, v, p, 32 - p - w, 31 - p, 0); }
// signed saturation of v to w bits (low w bits valid): t is a temporary
void sat_s(u32 v, u32 t, unsigned w)
{
    if (w == 16) ppc_extshx(t, v, 0);
    else ppc_extsbx(t, v, 0);
    ppc_cmp(0, t, v, 0);
    uint32_t *ok = bc_fwd(BO_TRUE, CR_EQ);
    ppc_srawix(v, v, 31, 0);
    ppc_xori(v, v, w == 16 ? 0x7FFF : 0x7F);  // over: 0 ^ max; under: -1 ^ max (the low w bits: the minimum)
    bind(ok);
}
}  // namespace

// The MMX integer ops Simd::run_mmx does on two 32-bit halves in GPRs (SWAR words, or lane by lane), with the same
// MMX side effects as mmx_op: movd (6E 7E), padd / psub b w d (FC-FE F8-FA), the saturating ones (EC ED E8 E9 DC DD
// D8 D9), pand / pandn / por / pxor, shifts by immediate (71-73) and by mm / m64 (D1-D3 E1 E2 F1-F3), punpcklbw /
// punpckhbw, packsswb / packuswb / packssdw, pcmpeq / pcmpgt b w d, pmullw / pmulhw / pmulhuw / pmaddwd. Memory
// operands: fast RAM inline, anything else through the interpreter (no general register changes there).
// Registers: the source b in R4 (bits 63..32) : R3, the destination a in R8 : R7, the result in R6 : R5.
bool Compiler::mmx_ext(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op & 0xFF;
    if (in.rep || in.opsize_prefix) return false;  // F2 / F3 / 66: SSE forms
    const bool shimm = o >= 0x71 && o <= 0x73;
    if (shimm && (in.mod != 3 || !(in.reg == 2 || in.reg == 4 || in.reg == 6) || (o == 0x73 && in.reg == 4))) return false;  // #UD
    if (x87ch_on()) x87ch_break_emit(X87CH_MMX);
    if (j.x87_live) x87_sync_emit();
    auto st = [](unsigned i) { return OFF_FST + (uint32_t)sizeof(F80) * i; };
    std::vector<uint32_t *> slow;
    const u32 A[2] = {R7, R8}, B[2] = {R3, R4}, Rr[2] = {R5, R6};
    unsigned d = in.reg;
    bool write = true;
    if (o == 0x7E) {  // movd r/m32, mm
        write = false;
        if (in.mod == 3) ppc_lwz(def(in.rm), RCPU, st(in.reg) + 4);
        else {
            ea(in);
            fast_range(T0, 4, true, slow);
            ppc_lwz(R3, RCPU, st(in.reg) + 4);
            ppc_stwbrx(R3, RRAM, R12);
        }
    } else if (o == 0x6E) {  // movd mm, r/m32
        if (in.mod == 3) mr(R5, get(in.rm));
        else {
            ea(in);
            fast_range(T0, 4, false, slow);
            ppc_lwbrx(R5, RRAM, R12);
        }
        li(R6, 0);
    } else if (shimm) {  // shift mm by an immediate
        d = in.rm;
        ppc_lwz(R8, RCPU, st(d));
        ppc_lwz(R7, RCPU, st(d) + 4);
        const unsigned c = in.imm & 0xFF, kind = in.reg;  // 2 logical right, 4 arithmetic right, 6 left
        if (o == 0x73) {
            if (c > 63) { li(R5, 0); li(R6, 0); }
            else if (c == 0) { mr(R5, R7); mr(R6, R8); }
            else if (kind == 2) {
                if (c < 32) {
                    rlwinm(R5, R7, 32 - c, c, 31);
                    ppc_rlwimix(R5, R8, 32 - c, 0, c - 1, 0);
                    rlwinm(R6, R8, 32 - c, c, 31);
                } else {
                    rlwinm(R5, R8, (64 - c) & 31, c - 32, 31);
                    li(R6, 0);
                }
            } else {
                if (c < 32) {
                    rlwinm(R6, R8, c, 0, 31 - c);
                    ppc_rlwimix(R6, R7, c, 32 - c, 31, 0);
                    rlwinm(R5, R7, c, 0, 31 - c);
                } else {
                    rlwinm(R6, R7, c - 32, 0, 63 - c);
                    li(R5, 0);
                }
            }
        } else {
            const unsigned w = o == 0x71 ? 16 : 32;
            for (int h = 0; h < 2; h++) {
                const u32 a = A[h], r = Rr[h];
                if (kind == 4) {
                    const unsigned cc = c > w - 1 ? w - 1 : c;
                    if (cc == 0) mr(r, a);
                    else if (w == 32) ppc_srawix(r, a, cc, 0);
                    else {
                        ppc_srawix(r, a, cc, 0);
                        ppc_extshx(R9, a, 0);
                        ppc_srawix(R9, R9, cc, 0);
                        ppc_rlwimix(r, R9, 0, 16, 31, 0);
                    }
                } else if (c >= w) li(r, 0);
                else if (c == 0) mr(r, a);
                else if (w == 32) {
                    if (kind == 2) rlwinm(r, a, 32 - c, c, 31);
                    else rlwinm(r, a, c, 0, 31 - c);
                } else if (kind == 2) {
                    rlwinm(r, a, 32 - c, c, 15);
                    ppc_rlwimix(r, a, 32 - c, 16 + c, 31, 0);
                } else {
                    rlwinm(r, a, c, 0, 15 - c);
                    ppc_rlwimix(r, a, c, 16, 31 - c, 0);
                }
            }
        }
    } else {
        // two operands: a = mm(reg), b = mm(rm) or m64
        if (in.mod == 3) {
            ppc_lwz(R4, RCPU, st(in.rm));
            ppc_lwz(R3, RCPU, st(in.rm) + 4);
        } else {
            ea(in);
            fast_range(T0, 8, false, slow);
            ppc_lwbrx(R3, RRAM, R12);
            ppc_addi(R12, R12, 4);
            ppc_lwbrx(R4, RRAM, R12);
        }
        ppc_lwz(R8, RCPU, st(d));
        ppc_lwz(R7, RCPU, st(d) + 4);
        switch (o) {
        case 0x60: case 0x68: {  // punpcklbw / punpckhbw: b1 a1 b0 a0 : b3 a3 b2 a2 (of the chosen halves)
            const u32 a = o == 0x68 ? R8 : R7, b = o == 0x68 ? R4 : R3;
            rlwinm(R5, a, 0, 24, 31);
            ppc_rlwimix(R5, b, 8, 16, 23, 0);
            ppc_rlwimix(R5, a, 8, 8, 15, 0);
            ppc_rlwimix(R5, b, 16, 0, 7, 0);
            rlwinm(R6, a, 16, 24, 31);
            ppc_rlwimix(R6, b, 24, 16, 23, 0);
            ppc_rlwimix(R6, a, 24, 8, 15, 0);
            ppc_rlwimix(R6, b, 0, 0, 7, 0);
            break;
        }
        case 0x63: case 0x67: case 0x6B: {  // packsswb / packuswb / packssdw: a's lanes -> low half, b's -> high half
            for (int h = 0; h < 2; h++) {
                const u32 s0 = h ? R3 : R7, s1 = h ? R4 : R8, r = Rr[h];
                if (o == 0x6B) {
                    for (int i = 0; i < 2; i++) {
                        mr(R9, i ? s1 : s0);
                        sat_s(R9, R10, 16);
                        lane_put(r, R9, 16 * i, 16);
                    }
                    continue;
                }
                for (int i = 0; i < 4; i++) {
                    lane_get(R9, i < 2 ? s0 : s1, 16 * (i & 1), 16, true);
                    if (o == 0x63) sat_s(R9, R10, 8);
                    else {  // unsigned: < 0 -> 0, > 255 -> 255
                        ppc_cmpli(0, R9, 255, 0);
                        uint32_t *ok = bc_fwd(BO_FALSE, CR_GT);
                        ppc_srawix(R9, R9, 31, 0);
                        ppc_norx(R9, R9, R9, 0);
                        bind(ok);
                    }
                    lane_put(r, R9, 8 * i, 8);
                }
            }
            break;
        }
        case 0xD3: case 0xF3: {  // psrlq / psllq by mm / m64: counts above 63 give 0
            ppc_cmpi(0, R4, 0, 0);
            uint32_t *z1 = bc_fwd(BO_FALSE, CR_EQ);
            ppc_cmpli(0, R3, 63, 0);
            uint32_t *z2 = bc_fwd(BO_TRUE, CR_GT);
            ppc_subfic(R10, R3, 32);
            ppc_addi(R11, R3, (u32)-32);
            if (o == 0xF3) {
                ppc_slwx(R6, R8, R3, 0);
                ppc_srwx(R12, R7, R10, 0);
                ppc_orx(R6, R6, R12, 0);
                ppc_slwx(R12, R7, R11, 0);
                ppc_orx(R6, R6, R12, 0);
                ppc_slwx(R5, R7, R3, 0);
            } else {
                ppc_srwx(R5, R7, R3, 0);
                ppc_slwx(R12, R8, R10, 0);
                ppc_orx(R5, R5, R12, 0);
                ppc_srwx(R12, R8, R11, 0);
                ppc_orx(R5, R5, R12, 0);
                ppc_srwx(R6, R8, R3, 0);
            }
            uint32_t *done = b_fwd();
            bind(z1);
            bind(z2);
            li(R5, 0);
            li(R6, 0);
            bind(done);
            break;
        }
        default: {
            if (o == 0xD1 || o == 0xD2 || o == 0xE1 || o == 0xE2 || o == 0xF1 || o == 0xF2) {
                // the count in R9, clamped to 32 (PowerPC shifts take 6 bits: 32 gives 0 / all sign bits)
                mr(R9, R3);
                ppc_cmpi(0, R4, 0, 0);
                uint32_t *small = bc_fwd(BO_TRUE, CR_EQ);
                li(R9, 32);
                bind(small);
                ppc_cmpli(0, R9, 32, 0);
                uint32_t *ok = bc_fwd(BO_FALSE, CR_GT);
                li(R9, 32);
                bind(ok);
            }
            if (o == 0xFC || o == 0xF8) li32(R12, 0x80808080u);
            for (int h = 0; h < 2; h++) {
                const u32 a = A[h], b = B[h], r = Rr[h];
                switch (o) {
                case 0xDB: ppc_andx(r, a, b, 0); break;
                case 0xDF: ppc_andcx(r, b, a, 0); break;
                case 0xEB: ppc_orx(r, a, b, 0); break;
                case 0xEF: ppc_xorx(r, a, b, 0); break;
                case 0xFE: ppc_addx(r, a, b, 0, 0); break;
                case 0xFA: ppc_subfx(r, b, a, 0, 0); break;
                case 0xFD:  // high lane: (a & 0xFFFF0000) + b, low lane: a + b
                    ppc_addx(R10, a, b, 0, 0);
                    rlwinm(R9, a, 0, 0, 15);
                    ppc_addx(r, R9, b, 0, 0);
                    ppc_rlwimix(r, R10, 0, 16, 31, 0);
                    break;
                case 0xF9:
                    rlwinm(R9, a, 0, 0, 15);
                    rlwinm(R10, b, 0, 0, 15);
                    ppc_subfx(R11, b, a, 0, 0);
                    ppc_subfx(r, R10, R9, 0, 0);
                    ppc_rlwimix(r, R11, 0, 16, 31, 0);
                    break;
                case 0xFC:  // ((a & ~H) + (b & ~H)) ^ ((a ^ b) & H), H = 0x80 bytes
                    ppc_andcx(R9, a, R12, 0);
                    ppc_andcx(R10, b, R12, 0);
                    ppc_addx(R9, R9, R10, 0, 0);
                    ppc_xorx(R10, a, b, 0);
                    ppc_andx(R10, R10, R12, 0);
                    ppc_xorx(r, R9, R10, 0);
                    break;
                case 0xF8:  // ((a | H) - (b & ~H)) ^ (~(a ^ b) & H)
                    ppc_orx(R9, a, R12, 0);
                    ppc_andcx(R10, b, R12, 0);
                    ppc_subfx(R9, R10, R9, 0, 0);
                    ppc_eqvx(R10, a, b, 0);
                    ppc_andx(R10, R10, R12, 0);
                    ppc_xorx(r, R9, R10, 0);
                    break;
                case 0xD2: ppc_srwx(r, a, R9, 0); break;
                case 0xE2: ppc_srawx(r, a, R9, 0); break;
                case 0xF2: ppc_slwx(r, a, R9, 0); break;
                case 0xD1: case 0xE1: case 0xF1:  // 16-bit lanes: each half shifted alone, masked
                    if (o == 0xE1) {
                        ppc_srawx(R10, a, R9, 0);
                        ppc_extshx(R11, a, 0);
                        ppc_srawx(R11, R11, R9, 0);
                    } else {
                        rlwinm(R10, a, 0, 0, 15);
                        rlwinm(R11, a, 0, 16, 31);
                        if (o == 0xD1) { ppc_srwx(R10, R10, R9, 0); ppc_srwx(R11, R11, R9, 0); }
                        else { ppc_slwx(R10, R10, R9, 0); ppc_slwx(R11, R11, R9, 0); }
                    }
                    rlwinm(R10, R10, 0, 0, 15);
                    rlwinm(R11, R11, 0, 16, 31);
                    ppc_orx(r, R10, R11, 0);
                    break;
                case 0xF5:  // pmaddwd: a0 * b0 + a1 * b1 (signed words)
                    lane_get(R9, a, 0, 16, true);
                    lane_get(R10, b, 0, 16, true);
                    ppc_mullwx(R9, R9, R10, 0, 0);
                    lane_get(R10, a, 16, 16, true);
                    lane_get(R11, b, 16, 16, true);
                    ppc_mullwx(R10, R10, R11, 0, 0);
                    ppc_addx(r, R9, R10, 0, 0);
                    break;
                case 0x66:  // pcmpgtd
                    li(r, -1);
                    ppc_cmp(0, a, b, 0);
                    { uint32_t *gt = bc_fwd(BO_TRUE, CR_GT); li(r, 0); bind(gt); }
                    break;
                default: {  // lane by lane
                    const unsigned w = (o == 0x76) ? 32
                                     : (o == 0x64 || o == 0x74 || o == 0xD8 || o == 0xDC || o == 0xE8 || o == 0xEC) ? 8 : 16;
                    const bool sgn = o == 0x64 || o == 0x65 || o == 0xE5 || (o >= 0xE8 && o <= 0xED);
                    for (unsigned p = 0; p < 32; p += w) {
                        lane_get(R9, a, p, w, sgn);
                        lane_get(R10, b, p, w, sgn);
                        switch (o) {
                        case 0x64: case 0x65:  // pcmpgt: b - a < 0
                            ppc_subfx(R9, R9, R10, 0, 0);
                            ppc_srawix(R9, R9, 31, 0);
                            break;
                        case 0x74: case 0x75: case 0x76:  // pcmpeq: cntlzw(a ^ b) == 32
                            ppc_xorx(R9, R9, R10, 0);
                            ppc_cntlzwx(R9, R9, 0);
                            rlwinm(R9, R9, 27, 5, 31);
                            ppc_negx(R9, R9, 0, 0);
                            break;
                        case 0xD5: ppc_mullwx(R9, R9, R10, 0, 0); break;
                        case 0xE5: ppc_mullwx(R9, R9, R10, 0, 0); ppc_srawix(R9, R9, 16, 0); break;
                        case 0xE4: ppc_mullwx(R9, R9, R10, 0, 0); rlwinm(R9, R9, 16, 16, 31); break;
                        case 0xEC: case 0xED: ppc_addx(R9, R9, R10, 0, 0); sat_s(R9, R11, w); break;
                        case 0xE8: case 0xE9: ppc_subfx(R9, R10, R9, 0, 0); sat_s(R9, R11, w); break;
                        case 0xDC: case 0xDD:  // unsigned add: a carry out of the lane sets every lane bit
                            ppc_addx(R9, R9, R10, 0, 0);
                            rlwinm(R11, R9, 32 - w, w, 31);
                            ppc_negx(R11, R11, 0, 0);
                            ppc_orx(R9, R9, R11, 0);
                            break;
                        default:  // D8 D9 unsigned sub: a negative difference gives 0
                            ppc_subfx(R9, R10, R9, 0, 0);
                            ppc_srawix(R11, R9, 31, 0);
                            ppc_andcx(R9, R9, R11, 0);
                            break;
                        }
                        if (w == 32) mr(r, R9);
                        else lane_put(r, R9, p, w);
                    }
                    break;
                }
                }
            }
            break;
        }
        }
    }
    if (write) {
        ppc_stw(R6, RCPU, st(d));
        ppc_stw(R5, RCPU, st(d) + 4);
        li(R0, -1);
        ppc_sth(R0, RCPU, st(d) + 8);  // se = 0xFFFF
    }
    li(R0, 0);
    ppc_stb(R0, RCPU, OFF_FTOP);
    ppc_stb(R0, RCPU, OFF_FEMPTY);
    if (slow.empty()) return true;
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    interp_call(it);  // general registers untouched: no reload
    bind(done);
    return true;
}

// shufps, unpcklps/unpckhps, movlps/movhps/movhlps/movlhps (load and store forms): lane moves in Cpu::xmm.
// Memory: 16-byte aligned fast RAM (8 bytes, any alignment, for movlps/movhps), else the interpreter.
bool Compiler::sse_shuffle(const Item &it)
{
    const Insn &in = it.in;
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
        ea(in);
        if (!half) {
            ppc_andi(R0, T0, 15);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
        const unsigned n = half ? 2 : 4;
        fast_range(T0, 4 * n, false, slow);
        for (unsigned i = 0; i < n; i++) {
            ppc_lwbrx(R3 + i, RRAM, R12);
            if (i + 1 < n) ppc_addi(R12, R12, 4);
        }
    }
    if (store_form) {  // movlps / movhps m64, xmm
        ea(in);
        fast_range(T0, 8, true, slow);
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
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    interp_call(it);
    bind(done);
    return true;
}

// minps/ss, maxps/ss, cmpps/ss: exact without rounding; NaN or denormal operands (IE / DE): the interpreter
bool Compiler::sse_minmax_cmp(const Item &it)
{
    const Insn &in = it.in;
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
        ea(in);
        if (!ss) { ppc_andi(R0, T0, 15); slow.push_back(bc_fwd(BO_FALSE, CR_EQ)); }
        fast_range(T0, ss ? 4 : 16, false, slow);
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
        for (u32 x : {(u32)R5, (u32)R6}) {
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
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    interp_call(it);
    bind(done);
    return true;
}


}  // namespace jit
}  // namespace x86
