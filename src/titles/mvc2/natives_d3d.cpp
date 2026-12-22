// MvC2's own natives, batch 3 (group mv.batch3, off by default, marker mvnative3): hot D3D routines of the heavy fight,
// written to be timed one by one (console bench: marker blockbench; offline: routines.txt). Each one is exact or
// refuses before changing anything (native_api.h). The second 4x4 multiply (0x28a440) is in hle/xdk_d3d.cpp; the
// routines of the SetVertexShader tree (0x288040, 0x2843a0, 0x287e00) are in setvs.cpp.
#include "hle/native_util.h"
#include "titles/mvc2/mvc2.h"

namespace x86 {
namespace titles {
namespace mvc2 {
using namespace x86::jit;
using namespace x86::hle;

const uint32_t g_consts_range[1][3] = {{0x287810, 0x287878, 0x55a5d39du}};
const uint32_t g_combkey_range[2][3] = {{0x2906f0, 0x290771, 0x4800064bu}, {0x290774, 0x29078c, 0xd0cecdc6u}};
const uint32_t g_xpose_range[1][3] = {{0x2128a5, 0x2128f0, 0x97dde6d4u}};
const uint32_t g_pscomb_ranges[4][3] = {{0x290790, 0x290d07, 0x33439416u}, {0x290d08, 0x290d70, 0x113df04du}, {0x2906f0, 0x290771, 0x4800064bu}, {0x290774, 0x29078c, 0xd0cecdc6u}};
const uint32_t g_idxcopy_range[1][3] = {{0x287390, 0x2873e1, 0x60d6637bu}}, g_vtxcopy_range[1][3] = {{0x2871ec, 0x287202, 0x1ff6b09eu}};

// 0x287810, stdcall (dst, src, count): count dwords into the push buffer as TRANSFORM_CONSTANT runs of at most 32, a
// header each; returns the end of dst. The loop's stack cells (src, count) and the four pushes are written as the guest
// leaves them. Refused: DF set, ranges that overlap, a destination page with JIT code or a watch
uint32_t native_mvconsts(Cpu &c, uint32_t budget)
{
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    uint8_t *S = m.translate(sp - 16, 32);  // edi, esi, ebp, ebx | ret, dst, src, count
    if (!S || (c.eflags & F_DF)) return 0;
    const uint32_t ret = ld32(S + 16), dst = ld32(S + 20), src = ld32(S + 24), count = ld32(S + 28);
    if (count > 0x1000) return 0;
    const uint32_t full = count / 32, last = count % 32, passes = full + (last || !count);  // (count 0: one empty run)
    const uint32_t n = 7 + passes * 25 + full + 5, slen = 4 * count, dlen = slen + 4 * passes;
    if (budget < n) return 0;
    const uint8_t *A = m.translate(src, slen ? slen : 4);
    uint8_t *D = m.translate(dst, dlen);
    if (!A || !D || watched(m, S, 32) || watched(m, D, dlen)) return 0;
    if ((D < A + slen && A < D + dlen) || (D < S + 32 && S < D + dlen) || (A < S + 32 && S < A + slen)) return 0;
    for (uint32_t left = count, k = 0; k < passes; k++) {
        const uint32_t run = left < 32 ? left : 32;
        st32(D, (run << 18) + 0xb00);
        memcpy(D + 4, A, 4 * run);
        D += 4 + 4 * run, A += 4 * run, left -= run;
    }
    const uint32_t lrun = last || !count ? last : 32;
    st32(S, c.r[EDI]), st32(S + 4, c.r[ESI]), st32(S + 8, c.r[EBP]), st32(S + 12, c.r[EBX]);
    st32(S + 24, src + slen), st32(S + 28, 0);
    c.r[EAX] = dst + dlen, c.r[ECX] = 0, c.r[EDX] = 4 * lrun;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = lrun, c.lf_b = lrun, c.lf_r = 0;  // sub ecx, ebx
    c.eip = ret, c.r[ESP] = sp + 16;
    return n;
}

// 0x2906f0 as a function (x: argument, f: flags, s: the stage's shift << 13): the byte before its shift; false: past the
// jump table. n counts its instructions; case 4 also sets bit 0x40 of [0x293108] (set40: the caller stores it)
static inline bool combkey(const Memory &m, uint32_t x, uint32_t f, uint32_t s, uint32_t &v, uint32_t &n, bool &set40)
{
    uint32_t key;
    n += 4 + 19;
    switch (x & 15) {
    case 0: key = 4, n += 1; break;
    case 1: key = (f & 0x10) ? 4 : 0xc, n += (f & 0x10) ? 4 : 3; break;
    case 2: {
        const uint8_t *T = m.translate(0x293c38 + 4 * (f & 3), 4);
        if (!T) return false;
        key = ld32(T) ? (f & 3) + 8 : 0xffffffffu, n += 7;
        break;
    }
    case 3: key = 1, n += 2; break;
    case 4: key = 5, n += 5, set40 = true; break;
    case 5: key = 0xd, n += 2; break;
    default: return false;
    }
    v = (((s | f | x) >> 1) & 0x10) | (((s ^ x) & 0x10) << 1) | (s & 0x40) | key;
    return true;
}

// 0x2906f0 (edi, edx, ecx as above): a register-combiner input byte, shifted into its place. Only 24-30 instructions
uint32_t native_mvcombkey(Cpu &c, uint32_t budget)
{
    if (budget < 32) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP], ecx = c.r[ECX];
    uint8_t *S = m.translate(sp - 4, 8), *F = m.translate(0x293108, 4);
    if (!S || !F || watched(m, S, 8) || watched(m, F, 4)) return 0;
    uint32_t v, n = 0;
    bool set40 = false;
    if (!combkey(m, c.r[EDI], c.r[EDX], ecx, v, n, set40)) return 0;
    if (set40) st32(F, ld32(F) | 0x40);
    const uint32_t sh = (ecx >> 13) & 0x78, k = sh & 31;
    st32(S, c.r[ESI]);  // push esi
    c.r[EAX] = v << k, c.r[ECX] = sh, c.r[EDX] = ecx & 0x40;
    if (k) c.lf_kind = LF_SHL << 2 | 2, c.lf_a = v, c.lf_b = k, c.lf_r = v << k;  // shl eax, cl
    else c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = 0, c.lf_b = 0, c.lf_r = sh;      // and ecx, 0x78
    c.eip = ld32(S + 4), c.r[ESP] = sp + 4;
    return n;
}

// 0x290790, stdcall (device, dirty): the register combiners of the four texture stages (0x292c60, 0x80 bytes a stage)
// from their D3DTSS operations and arguments, pushed as one 36-word block. The frame's cells keep the guest's
// values. Every store waits until nothing can refuse any more. Refused: the push buffer is full (its wait is the
// guest's), an operation or argument past the jump tables
uint32_t native_mvpscomb(Cpu &c, uint32_t budget)
{
    if (budget < 2600) return 0;
    Memory &m = *c.mem;
    const uint32_t E = c.r[ESP], F = E - 0xc8;
    uint8_t *S = m.translate(F - 8, 0xd0 + 12);  // last call (esi, return), the frame, ret, device, dirty
    if (!S) return 0;
    S += 8;
    const uint32_t ret = ld32(S + 0xc8), dev = ld32(S + 0xcc);
    uint8_t *D = m.translate(dev, 0x370);
    if (!D) return 0;
    if (ld32(D + 0x36c)) {  // a pixel shader is set: nothing to do
        c.r[ECX] = dev, c.r[EAX] = ld32(S + 0xd0);
        c.lf_kind = LF_ADD << 2 | 2, c.lf_a = E - 0xb8, c.lf_b = 0xb8, c.lf_r = E;
        c.eip = ret, c.r[ESP] = E + 12;
        return 8;
    }
    const uint32_t put = ld32(D), lo = 0x292c60, hi = 0x293c48;  // the D3D globals read here
    if (put >= ld32(D + 4)) return 0;
    const uint8_t *G = m.translate(lo, hi - lo);
    uint8_t *P = m.translate(put, 0xa0), *G108 = m.translate(0x293108, 4);
    if (!G || !P || !G108 || watched(m, S - 8, 0xdc) || watched(m, D, 12) || watched(m, P, 0xa0) || watched(m, G108, 4)) return 0;
    if (overlaps(put, 0xa0, lo, hi - lo) || overlaps(put, 0xa0, dev, 0x370) || overlaps(put, 0xa0, F - 8, 0xdc) ||
        overlaps(dev, 12, F - 8, 0xdc) || overlaps(dev, 12, lo, 0x200) || overlaps(dev, 12, 0x292ffc, 4) ||
        overlaps(dev, 12, 0x293038, 4) || overlaps(dev, 12, 0x293c38, 16))
        return 0;
    // the game's device is a global itself (0x293100): the key's bit 0x40 goes to its flags word (dev + 8)
    const bool dev108 = dev + 8 == 0x293108;
    if (!dev108 && overlaps(dev, 12, 0x293108, 4)) return 0;
    const uint32_t orig = ld32(D + 8), start = ld32(G + (0x293038 - lo)) ? 3 : 0;
    uint32_t dflags = orig & 0xfffeffbf, n = 5 + 9 + (start ? 2 : 0) + 15;
    uint32_t out[4][9], pos = 0;  // [row][0]: the push-buffer headers
    out[0][0] = 0x200ac0, out[1][0] = 0x201e40, out[2][0] = 0x200260, out[3][0] = 0x200aa0;
    uint32_t stage = start, t = start * 0x80, ebx = start | 0x10, v10 = 0, v14 = 0, v24 = t, v2c = 0, v30 = 0, count;
    bool w30 = false, set40 = false;
    uint32_t c_ret = 0, c_esi = 0, esi, edi, ebp, eax, ecx;
#define KEY(a, s, r) do { uint32_t v_; c_ret = (r), c_esi = esi; if (!combkey(m, (a), ebx, (s), v_, n, set40)) return 0; \
                          eax = v_ << (((s) >> 13) & 0x78 & 31); } while (0)
    for (;;) {  // a stage (0x290810)
        const uint8_t *T = G + t;
        uint32_t op = ld32(T + 0x30);
        edi = ld32(T + 0x34), esi = ld32(T + 0x38), ebp = ld32(T + 0x3c);
        v2c = ld32(T + 0x50) != 5 ? 0xc00 : 0xd00, v10 = edi, n += 13;
        bool last = false;
        for (;;) {  // RGB, then alpha (0x290840)
            v14 = v2c, n += 3;
            const uint32_t in0 = edi;
            enum { B7A, B7C, B83, B85, B87, T92 } at = T92;
            ecx = 0;
            switch (op) {
            case 1:
                n += 2;
                if (!(ebx & 0x10)) { eax = 0, v14 = 0, n += 3; break; }
                n += 8, eax = (ebx & 0x20) << 0x17 | 0x4200000;
                if (ebx & 0x20) break;
                out[0][1 + pos] = eax, out[1][1 + pos] = v2c, out[2][1 + pos] = eax | 0x10000000, out[3][1 + pos] = v2c;
                n += 10, last = true;
                break;
            case 2: n += 4; KEY(esi, 0x30000, 0x2908a6); eax |= 0x200000, n += 2; break;
            case 3: n += 4; KEY(ebp, 0, 0x2908bb); eax |= 0x2000, n += 2; break;
            case 5: v14 = v2c | 0x10000, n += 3;  // fall through
            case 4: n += 4; KEY(esi, 0x30000, 0x290903); esi = eax, ecx = 0x20000, n += 3, at = B87; break;
            case 6: v14 = v2c | 0x20000, n += 7; KEY(esi, 0x30000, 0x2908de); esi = eax, ecx = 0x20000, n += 3, at = B87; break;
            case 9: v14 = v2c | 0x18000, n += 3;  // fall through
            case 8: v14 |= 0x8000, n += 1;        // fall through
            case 7: n += 4; KEY(esi, 0x30000, 0x290930); esi = eax | 0x202000, n += 3, at = B85; break;
            case 10: n += 4; KEY(esi, 0x30000, 0x29094b); esi = eax | 0x204000, n += 3, at = B85; break;
            case 11: case 18: case 20: {
                static const uint32_t K[3][3] = {{0x10010, 0x290966, 0x29097b}, {0x10020, 0x290a24, 0x290a39}, {0x10030, 0x290a57, 0x290a6c}};
                const uint32_t *k = K[op == 11 ? 0 : op == 18 ? 1 : 2];
                n += 4; KEY(esi, 0x30000, k[1]);
                v10 = eax | 0x200000, n += 5; KEY(esi, k[0], k[2]);
                esi = v10, n += 2, at = B83;
                break;
            }
            case 12: case 13: case 14: case 15:
                v10 = op - 12, n += 6; KEY(esi, 0x30000, 0x290999);
                edi = v10, esi = eax, n += 5; KEY(edi, 0x20020, 0x2909ab);
                ecx = 0x10030, n += 2, at = B7A;
                break;
            case 16: n += 4; KEY(esi, 0x30000, 0x2909c3); esi = eax | 0x200000, edi = 2, ecx = 0x10030, n += 5, at = B7C; break;
            case 17:
                n += 4; KEY(esi, 0x30000, 0x2909e8);
                esi = eax, n += 3;
                if (ebx & 0x10) { n += 4; KEY(2, 0x20000, 0x290a00); eax |= esi, esi = eax; }
                else eax = esi |= 0x200000;
                n += 3;
                break;
            case 19: case 21:
                n += op == 19 ? 2 : 1;
                n += 3; KEY(esi, op == 19 ? 0x30000 : 0x30010, 0x290a83);
                v10 = eax, n += 5; KEY(ebp, 0x20000, 0x290a95);
                ebp = v10 | eax, n += 6; KEY(esi, 0x10020, 0x290aa9);
                eax |= ebp | 0x20, n += 3;
                break;
            case 22:
                n += 4; KEY(esi, 0x30040, 0x290aef);
                esi = eax, n += 5; KEY(ebp, 0x20040, 0x290aff);
                v14 = (v2c | 0x820000) >> 4, eax |= esi, ebx |= 0x80, n += 11;
                out[2][1 + pos] = 0, out[3][1 + pos] = 0;
                break;
            case 23:
                n += 3; KEY(edi, 0x30000, 0x290b32);
                v10 = eax | 0x200000, n += 6; KEY(esi, 0x10000, 0x290b49);
                esi = v10, n += 2, at = B83;
                break;
            case 24:
                n += 3; KEY(edi, 0x30000, 0x290b5b);
                v30 = eax, w30 = true, n += 5; KEY(esi, 0x20000, 0x290b6d);
                esi = v30, edi = in0, ecx = 0x10010, n += 3, at = B7A;
                break;
            case 25: case 26: n += 4; KEY(1, 0x30000, 0x290ac4); dflags |= 0x10000, eax |= 0x200000, n += 6; break;
            default: return 0;  // past the jump table
            }
            if (last) break;
            switch (at) {
            case B7A: esi |= eax, n++;                           // fall through
            case B7C: n += 2; KEY(edi, ecx, 0x290b83);           // fall through
            case B83: esi |= eax, n++;                           // fall through
            case B85: ecx = 0, n++;                              // fall through
            case B87: n += 3; KEY(ebp, ecx, 0x290b90); eax |= esi, n++;  // fall through
            case T92: break;
            }
            n += 4;
            if ((eax & 0xff000000) == 0xff000000) eax = (~ebx & 0x10) << 0x17 | 0x4200000 | (ebx & 0x20) << 0x17, n += 10;
            const unsigned row = (ebx & 0x40) ? 2 : 0;
            out[row][1 + pos] = eax, out[row + 1][1 + pos] = v14, n += 8;
            if (ebx & 0x80) break;
            op = ld32(T + 0x40), edi = ld32(T + 0x44), esi = ld32(T + 0x48), ebp = ld32(T + 0x4c);
            ebx |= 0xe8, v10 = edi, n += 10;
        }
        if (last) { count = stage + 1, pos++; break; }  // (the cells of stage and position stay)
        pos++, stage++, t += 0x80, n += 10;
        if (stage == 4) { count = stage, n += 1; break; }
        v24 = t, ebx = stage, n += 5;
        if (ld32(G + t + 0x30) == 1) { count = stage, n += 1; break; }
    }
#undef KEY
    const bool early = stage + 1 == count;  // left through operation 1: the cells still hold this stage
    count -= start, n += 4 + 7 * (8 - count);
    for (uint32_t i = pos; i < 8; i++)
        for (int r = 0; r < 4; r++) out[r][1 + i] = 0;
    // the stores: the frame, the globals, the push buffer, the device
    if (c_ret) st32(S - 4, c_ret), st32(S - 8, c_esi);
    st32(S, c.r[EDI]), st32(S + 4, c.r[ESI]), st32(S + 8, c.r[EBP]), st32(S + 12, c.r[EBX]);
    st32(S + 0x10, v10), st32(S + 0x14, v14), st32(S + 0x18, F + 0x3c + 4 * (early ? pos - 1 : pos)), st32(S + 0x1c, start);
    st32(S + 0x20, stage), st32(S + 0x24, lo + v24), st32(S + 0x28, lo + t), st32(S + 0x2c, v2c), st32(S + 0x34, orig);
    if (w30) st32(S + 0x30, v30);
    st32(P, 0x41e60), st32(P + 4, count);
    for (int r = 0; r < 4; r++)
        for (int i = 0; i < 9; i++) st32(S + 0x38 + 4 * (9 * r + i), out[r][i]), st32(P + 8 + 4 * (9 * r + i), out[r][i]);
    if (set40 && !dev108) st32(G108, ld32(G108) | 0x40);
    if (set40 && dev108) dflags |= 0x40;
    uint32_t edx = dflags ^ orig, end = put + 0x98;
    n += 8 + 6 + 8;
    if (edx & 0x40) {
        edx = ld32(G + (0x292ffc - lo)), n += 3;
        if (!edx) st32(P + 0x98, 0x403b8), st32(P + 0x9c, (dflags >> 6) & 1), end += 8, n += 5;
    }
    st32(D + 8, dflags), st32(D, end), n += 5;
    if ((dflags | orig) & 0x10000) st32(S + 0xd0, ld32(S + 0xd0) | 0x400f), n += 1;
    c.r[EAX] = ld32(S + 0xd0), c.r[ECX] = end, c.r[EDX] = edx;
    c.lf_kind = LF_ADD << 2 | 2, c.lf_a = E - 0xb8, c.lf_b = 0xb8, c.lf_r = E;  // add esp, 0xb8
    c.eip = ret, c.r[ESP] = E + 12;
    return n + 7;
}


// 0x287390: DrawIndexedVertices' index copy, 64 bytes a pass (MMX, ecx passes). As many whole passes as the slice holds
uint32_t native_mvidxcopy(Cpu &c, uint32_t budget)
{
    Memory &m = *c.mem;
    const uint32_t left = c.r[ECX], src = c.r[ESI], dst = c.r[EDI];
    if (!left || left > 0x4000 || budget < 24) return 0;
    const uint32_t k = left < budget / 24 ? left : budget / 24, len = 64 * k;
    const uint8_t *A = m.translate(src, len);
    uint8_t *D = m.translate(dst, len);
    if (!A || !D || watched(m, D, len) || (D < A + len && A < D + len)) return 0;
    uint64_t mm[8];
    for (int i = 0; i < 8; i++) mm[i] = ld64(A + len - 64 + 8 * i);
    memcpy(D, A, len);
    mmx_state(c, mm);
    c.r[ESI] = src + len, c.r[EDI] = dst + len, c.r[ECX] = left - k;
    c.eflags &= ~F_CF;
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = left - k + 1, c.lf_b = 0, c.lf_r = left - k;
    c.eip = left == k ? 0x2873e1 : 0x287390;
    return 24 * k;
}

// 0x2871ec: DrawVerticesUP-style gather, edx vertices of [ebp - 4] streams each: {dwords, skip to the next stream} at
// [ebp - 0x10]. As many whole vertices as the slice holds
uint32_t native_mvvtxcopy(Cpu &c, uint32_t budget)
{
    Memory &m = *c.mem;
    const uint32_t ebp = c.r[EBP], left = c.r[EDX], src = c.r[ESI], dst = c.r[EDI];
    const uint8_t *L = m.translate(ebp - 0x10, 16);
    if (!L || (c.eflags & F_DF) || !left || left > 0x10000) return 0;
    const uint32_t tab = ld32(L), streams = ld32(L + 12);
    if (!streams || streams > 16) return 0;
    const uint32_t per = 4 + 6 * streams, k = left < budget / per ? left : budget / per;
    const uint8_t *T = m.translate(tab, 8 * streams);
    if (!T || !k) return 0;
    uint32_t words[16], at[16], off = 0, total = 0;
    for (uint32_t i = 0; i < streams; i++) {
        words[i] = ld32(T + 8 * i), at[i] = off;
        if (words[i] > 0x100) return 0;
        total += words[i], off += 4 * words[i] + ld32(T + 8 * i + 4);
    }
    const uint32_t stride = off, dlen = 4 * total * k;
    if (stride > 0x1000 || !total) return 0;  // (a stride below 0 too)
    uint8_t *D = m.translate(dst, dlen);
    if (!D || watched(m, D, dlen) || overlaps(dst, dlen, tab, 8 * streams) || overlaps(dst, dlen, ebp - 0x10, 16)) return 0;
    const uint8_t *A[16];
    for (uint32_t i = 0; i < streams; i++) {
        const uint32_t len = stride * (k - 1) + 4 * words[i];
        A[i] = m.translate(src + at[i], len ? len : 4);
        if (!A[i] || (D < A[i] + len && A[i] < D + dlen)) return 0;
    }
    for (uint32_t v = 0; v < k; v++)
        for (uint32_t i = 0; i < streams; i++) {
            const uint8_t *s = A[i] + v * stride;
            for (uint32_t w = words[i]; w; w--, s += 4, D += 4) {
                uint32_t x;
                memcpy(&x, s, 4), memcpy(D, &x, 4);
            }
        }
    c.r[ESI] = src + stride * k, c.r[EDI] = dst + dlen, c.r[EAX] = 0, c.r[ECX] = 0, c.r[EBX] = tab + 8 * streams;
    c.r[EDX] = left - k;
    c.eflags &= ~F_CF;
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = left - k + 1, c.lf_b = 0, c.lf_r = left - k;
    c.eip = left == k ? 0x287202 : 0x2871ec;
    return per * k;
}

// 0x2128a5, stdcall (out, in): the SSE 4x4 transpose (D3DX). Everything is loaded first, so out may be in. Refused:
// in not aligned (movaps faults)
uint32_t native_mvxpose(Cpu &c, uint32_t budget)
{
    if (budget < 21) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    const uint8_t *S = m.translate(sp, 12);
    if (!S) return 0;
    const uint32_t ret = ld32(S), po = ld32(S + 4), pi = ld32(S + 8);
    const uint8_t *I = m.translate(pi, 64);
    uint8_t *O = m.translate(po, 64);
    if ((pi & 15) || !I || !O || watched(m, O, 64)) return 0;
    uint32_t a[4][4];
    for (int r = 0; r < 4; r++)
        for (int l = 0; l < 4; l++) a[r][l] = ld32(I + 16 * r + 4 * l);
    for (int r = 0; r < 4; r++)
        for (int l = 0; l < 4; l++) st32(O + 16 * r + 4 * l, a[l][r]);
    for (int l = 0; l < 4; l++) c.xmm[2][l] = a[1][l], c.xmm[5][l] = a[3][l];
    for (int p = 0; p < 2; p++) {  // unpcklps (0, 1), unpckhps (2, 3)
        c.xmm[p][0] = a[0][2 * p], c.xmm[p][1] = a[1][2 * p], c.xmm[p][2] = a[0][2 * p + 1], c.xmm[p][3] = a[1][2 * p + 1];
        c.xmm[3 + p][0] = a[2][2 * p], c.xmm[3 + p][1] = a[3][2 * p], c.xmm[3 + p][2] = a[2][2 * p + 1], c.xmm[3 + p][3] = a[3][2 * p + 1];
    }
    c.approx_xmm &= ~0x00FFFFFFu;  // xmm0..5 loaded from memory
    c.r[EAX] = po, c.r[ECX] = pi;
    c.eip = ret, c.r[ESP] = sp + 12;
    return 21;
}

}  // namespace mvc2
}  // namespace titles
}  // namespace x86
