// Compiler: MMX (the x87 register file as MM0-MM7): moves, lane shuffles and the integer forms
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

// MMX: the forms compiled inline; false: the interpreter. mmx_op: moves and lane shuffles on the x87 register file;
// mmx_ext: the integer forms (mmx_ext_op in x86_facts.h); emms here
bool Compiler::mmx(const Item &it)
{
    const Insn &in = it.in;
    const unsigned o = in.op;
    if (mmx_ext_op(o)) return mmx_ext(it);
    switch (o) {
    case 0x16F: case 0x17F: case 0x170: case 0x161: case 0x162: case 0x169: case 0x16A: case 0x1E7:
        return mmx_op(it);
    case 0x177:  // emms: TOP = 0, every tag empty (x86_sse.cpp Exec::simd)
        if (in.rep || in.opsize_prefix) return false;
        if (x87ch_on()) x87ch_break_emit(X87CH_MMX);
        li(R0, 0);
        ppc_stb(R0, RCPU, OFF_FTOP);
        li(R0, 0xFF);
        ppc_stb(R0, RCPU, OFF_FEMPTY);
        return true;
    default: break;
    }
    return false;
}

// the x87 register file slot of MMi (Cpu::fpu.st[i])
static uint32_t mm_st(unsigned i) { return OFF_FST + (uint32_t)sizeof(F80) * i; }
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
    std::vector<uint32_t *> slow;
    if ((o == 0x7F || o == 0xE7) && in.mod != 3) {  // movq m64, mm; movntq (the same store, no cache hint here)
        ea(in);
        fast_range(T0, 8, true, slow);
        ppc_lwz(R4, RCPU, mm_st(in.reg));
        ppc_lwz(R3, RCPU, mm_st(in.reg) + 4);
        ppc_stwbrx(R3, RRAM, R12);
        ppc_addi(R12, R12, 4);
        ppc_stwbrx(R4, RRAM, R12);
    } else {
        // the source in R4 (bits 63..32) : R3 (31..0)
        if (in.mod == 3) {
            const unsigned sr = o == 0x7F ? in.reg : in.rm;
            ppc_lwz(R4, RCPU, mm_st(sr));
            ppc_lwz(R3, RCPU, mm_st(sr) + 4);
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
            ppc_lwz(R8, RCPU, mm_st(d));
            ppc_lwz(R7, RCPU, mm_st(d) + 4);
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
        ppc_stw(hi, RCPU, mm_st(d));
        ppc_stw(lo, RCPU, mm_st(d) + 4);
        li(R0, -1);
        ppc_sth(R0, RCPU, mm_st(d) + 8);  // se = 0xFFFF
    }
    li(R0, 0);
    ppc_stb(R0, RCPU, OFF_FTOP);
    ppc_stb(R0, RCPU, OFF_FEMPTY);
    if (slow.empty()) return true;
    uint32_t *done = b_fwd();
    for (uint32_t *p : slow) bind(p);
    sync();
    if ((o == 0x7F || o == 0xE7) && in.mod != 3) {
        // E1: a store that is not plain RAM (a watched page: a push-buffer copy, ~340 k a 5 s) through the
        // store helper (two h_write, the watch / code / MMIO rules of any store) instead of the whole interpreter
        li32(R0, it.eip);
        ppc_stw(R0, RCPU, OFF_EIP);
        ea(in);
        mr(R4, T0);
        ppc_lwz(R5, RCPU, mm_st(in.reg));      // bits 63..32
        ppc_lwz(R6, RCPU, mm_st(in.reg) + 4);  // bits 31..0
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
    std::vector<uint32_t *> slow;
    unsigned d = in.reg;
    bool write = true;
    if (o == 0x7E) {  // movd r/m32, mm
        write = false;
        if (in.mod == 3) ppc_lwz(def(in.rm), RCPU, mm_st(in.reg) + 4);
        else {
            ea(in);
            fast_range(T0, 4, true, slow);
            ppc_lwz(R3, RCPU, mm_st(in.reg) + 4);
            ppc_stwbrx(R3, RRAM, R12);
        }
    } else if (o == 0x6E) {  // movd mm, r/m32
        if (in.mod == 3) mr(R5, HR(in.rm));
        else {
            ea(in);
            fast_range(T0, 4, false, slow);
            ppc_lwbrx(R5, RRAM, R12);
        }
        li(R6, 0);
    } else if (shimm) {
        d = in.rm;
        mmx_shift_imm(in);
    } else {
        // two operands: a = mm(reg), b = mm(rm) or m64
        if (in.mod == 3) {
            ppc_lwz(R4, RCPU, mm_st(in.rm));
            ppc_lwz(R3, RCPU, mm_st(in.rm) + 4);
        } else {
            ea(in);
            fast_range(T0, 8, false, slow);
            ppc_lwbrx(R3, RRAM, R12);
            ppc_addi(R12, R12, 4);
            ppc_lwbrx(R4, RRAM, R12);
        }
        ppc_lwz(R8, RCPU, mm_st(d));
        ppc_lwz(R7, RCPU, mm_st(d) + 4);
        mmx_binary(o);
    }
    if (write) {
        ppc_stw(R6, RCPU, mm_st(d));
        ppc_stw(R5, RCPU, mm_st(d) + 4);
        li(R0, -1);
        ppc_sth(R0, RCPU, mm_st(d) + 8);  // se = 0xFFFF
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

// shift mm(rm) by an immediate (71-73 /2 /4 /6, 73 /3 /7 not MMX): R8 : R7 in, R6 : R5 out
void Compiler::mmx_shift_imm(const Insn &in)
{
    const unsigned o = in.op & 0xFF, d = in.rm;
    const u32 A[2] = {R7, R8}, Rr[2] = {R5, R6};
    ppc_lwz(R8, RCPU, mm_st(d));
    ppc_lwz(R7, RCPU, mm_st(d) + 4);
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
}

// the two-operand forms: a = R8 : R7, b = R4 : R3; the result into R6 : R5. Unpacks, packs and 64-bit shifts here,
// the lane-wise ones in mmx_lanes
void Compiler::mmx_binary(unsigned o)
{
    const u32 Rr[2] = {R5, R6};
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
    default:
        mmx_lanes(o);
        break;
    }
}

// the lane-wise forms on each 32-bit half (SWAR words or lane by lane): padd / psub, the saturating ones, logic,
// shifts by mm / m64 per lane, compares, multiplies
void Compiler::mmx_lanes(unsigned o)
{
    const u32 A[2] = {R7, R8}, B[2] = {R3, R4}, Rr[2] = {R5, R6};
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
}

}  // namespace jit
}  // namespace x86
