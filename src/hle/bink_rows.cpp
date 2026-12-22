// Library natives, Bink 1: the BINK32 row functions' loops as exact natives (bink_rows.h; group binkrow, marker
// binkrows). Exact: pixels, the registers the loop changes (edi, edx, ebp, ebx, eax), mm0-mm6 and the MMX tag state,
// the flags of its last `cmp edi, eax`, and the charge (the loop's instructions a pass, no data-dependent branch inside
// a pass). The loop reads its end from the pointer block each pass ([g + 4 r]); everything it reads must lie outside
// what it writes (refused otherwise), so the order of reads and writes cannot matter.
//
// One pass (4 pixels, lanes l = 0..3; Y = 4 bytes at edx, chroma pairs at ebp / ebx; tables of dwords, a word per lane):
//   Y'[l] = pmulhw(psllw(psubusw(Y[l], ysub[l]), 2), ymul[l])
//   function 1: lane l takes chroma (l >> 1) of the pair, word l & 1 (punpckldq of the two dwords);
//   function 2: lanes (c0 word 1, c1 word 0, c1 word 1, c2 word 0), c2 the next pair's first (psrlq 16, then the
//               next dword << 48): it reads one chroma byte past the pass;
//   B = ub + Y', G = (ug + vg) + Y', R = vr + Y' (wrapping words); each clamped: psubusw(paddsw(x, bias), bias), bias
//   the lane of mm7 (loaded before the loop);
//   pixel l = B | G << 8 | R << 16 (dwords: punpck*wd with mm0 = 0, pslld, por), stored as two quadwords.
// After the last pass: mm1 = pixels 0, 1; mm4 = pixels 2, 3; mm2 = G0, G1 << 8; mm3 = R0, R1 << 16; mm5 = G2, G3 << 8;
// mm6 = R2, R3 << 16 (dword lanes); mm0 = 0.
#include "hle/native_util.h"
#include "hle/bink_natives.h"
#include "hle/bink_rows.h"

namespace x86 {
namespace hle {
using namespace x86::jit;

namespace {
uint32_t g_tree[BINK_ROW_NATIVES][3];  // each native's loop past its signature: lo, hi, FNV-1a

constexpr int CH_OFF[2][4] = {{0, 0, 1, 1}, {0, 1, 1, 2}};   // chroma byte of the pass, per lane
constexpr int CH_WORD[2][4] = {{0, 1, 0, 1}, {1, 0, 1, 0}};  // word of the table dword, per lane

inline uint16_t lane(uint64_t q, int l) { return (uint16_t)(q >> (16 * l)); }
inline uint16_t clampw(int16_t s, uint16_t bias)  // psubusw(paddsw(s, bias), bias)
{
    int32_t q = (int32_t)s + (int16_t)bias;
    q = q < -32768 ? -32768 : q > 32767 ? 32767 : q;
    const uint16_t u = (uint16_t)q;
    return u >= bias ? (uint16_t)(u - bias) : 0;
}
// Y' per lane and value, and the clamp of a lane's sums near zero, for the constants of the last call
struct Consts {
    uint64_t ysub = ~0ull, ymul = ~0ull, bias = ~0ull;
    bool yt_ok = false, cl_ok = false;
    int16_t yt[4][256];
    static constexpr int LR = 1024;
    uint16_t cl[2 * LR];  // clampw(s, bias) for s in [-LR, LR) when the four bias lanes are equal
    bool cl_same = false;
    void set(uint64_t s, uint64_t m, uint64_t b)
    {
        if (!yt_ok || s != ysub || m != ymul) {
            ysub = s, ymul = m, yt_ok = true;
            for (int l = 0; l < 4; l++)
                for (int y = 0; y < 256; y++) {
                    uint16_t a = (uint16_t)(y >= lane(s, l) ? y - lane(s, l) : 0);
                    a = (uint16_t)(a << 2);
                    yt[l][y] = (int16_t)(((int32_t)(int16_t)a * (int32_t)(int16_t)lane(m, l)) >> 16);
                }
        }
        if (!cl_ok || b != bias) {
            bias = b, cl_ok = true;
            cl_same = lane(b, 0) == lane(b, 1) && lane(b, 0) == lane(b, 2) && lane(b, 0) == lane(b, 3);
            if (cl_same)
                for (int x = -LR; x < LR; x++) cl[x + LR] = clampw((int16_t)x, lane(b, 0));
        }
    }
    inline uint16_t clamp(int16_t s, int l) const
    {
        const uint32_t i = (uint32_t)(s + LR);
        return cl_same && i < 2u * LR ? cl[i] : clampw(s, lane(bias, l));
    }
};
Consts g_k;  // (the emulator thread only)

// function k's loop for row r (pointer word r holds the row's end): `passes` passes from the registers, as the guest
template <int K, int R>
uint32_t row_native(Cpu &c, uint32_t budget)
{
    const BinkBuild &b = bink_build();
    const uint32_t pass = BINK_ROW_PASS[K];
    if (!b.found() || !b.row_exact[K] || budget < pass) return 0;
    Memory &m = *c.mem;
    const uint32_t gend = b.rowg + 4 * R;
    const uint8_t *GE = m.translate(gend, 4), *KS = m.translate(b.ysub, 8), *KM = m.translate(b.ymul, 8);
    if (!GE || !KS || !KM) return 0;
    const uint32_t end = ld32(GE), edi = c.r[EDI], edx = c.r[EDX], ebp = c.r[EBP], ebx = c.r[EBX];
    // passes: the loop runs at least once and goes on while edi < end (unsigned); as many as fit the budget
    const uint64_t left = edi < end ? ((uint64_t)end - edi + 15) / 16 : 1;
    const uint32_t n = (uint32_t)(left < budget / pass ? left : budget / pass);
    const uint32_t dlen = 16 * n, ylen = 4 * n, clen = 2 * n + (K ? 1 : 0);
    if ((uint64_t)edi + dlen > 0x100000000ull || (uint64_t)edx + ylen > 0x100000000ull || (uint64_t)ebp + clen > 0x100000000ull ||
        (uint64_t)ebx + clen > 0x100000000ull)
        return 0;
    uint8_t *D = m.translate(edi, dlen);
    const uint8_t *Y = m.translate(edx, ylen), *U = m.translate(ebp, clen), *V = m.translate(ebx, clen);
    const uint8_t *TUB = m.translate(b.ub, 0x400), *TUG = m.translate(b.ug, 0x400), *TVG = m.translate(b.vg, 0x400),
                  *TVR = m.translate(b.vr, 0x400);
    if (!D || !Y || !U || !V || !TUB || !TUG || !TVG || !TVR) return 0;
    // what the passes read, against what they write
    const uint32_t rd_lo[10] = {edx, ebp, ebx, gend, b.ysub, b.ymul, b.ub, b.ug, b.vg, b.vr};
    const uint32_t rd_len[10] = {ylen, clen, clen, 4, 8, 8, 0x400, 0x400, 0x400, 0x400};
    for (int i = 0; i < 10; i++)
        if (overlaps(edi, dlen, rd_lo[i], rd_len[i])) return 0;
    const int kind = store_kind(m, D, dlen);
    if (kind == 1) return 0;
    g_k.set(ld64(KS), ld64(KM), c.fpu.st[7].sig);
    uint16_t B[4] = {}, G[4] = {}, Rr[4] = {};
    for (uint32_t p = 0; p < n; p++) {
        const uint8_t *y = Y + 4 * p, *u = U + 2 * p, *v = V + 2 * p;
        uint8_t *d = D + 16 * p;
        for (int l = 0; l < 4; l++) {
            const uint32_t uo = 4u * u[CH_OFF[K][l]] + 2 * CH_WORD[K][l], vo = 4u * v[CH_OFF[K][l]] + 2 * CH_WORD[K][l];
            const int16_t yp = g_k.yt[l][y[l]];
            const int16_t g2 = (int16_t)(ld16(TUG + uo) + ld16(TVG + vo));
            B[l] = g_k.clamp((int16_t)(ld16(TUB + uo) + yp), l);
            G[l] = g_k.clamp((int16_t)(g2 + yp), l);
            Rr[l] = g_k.clamp((int16_t)(ld16(TVR + vo) + yp), l);
            st32(d + 4 * l, (uint32_t)B[l] | (uint32_t)G[l] << 8 | (uint32_t)Rr[l] << 16);
        }
    }
    stored(m, D, dlen, kind);
    auto px = [&](int l) { return (uint64_t)((uint32_t)B[l] | (uint32_t)G[l] << 8 | (uint32_t)Rr[l] << 16); };
    const uint64_t mm[7] = {0,
                            px(0) | px(1) << 32,
                            (uint64_t)((uint32_t)G[0] << 8) | (uint64_t)((uint32_t)G[1] << 8) << 32,
                            (uint64_t)((uint32_t)Rr[0] << 16) | (uint64_t)((uint32_t)Rr[1] << 16) << 32,
                            px(2) | px(3) << 32,
                            (uint64_t)((uint32_t)G[2] << 8) | (uint64_t)((uint32_t)G[3] << 8) << 32,
                            (uint64_t)((uint32_t)Rr[2] << 16) | (uint64_t)((uint32_t)Rr[3] << 16) << 32};
    for (int i = 0; i < 7; i++) c.fpu.st[i].sig = mm[i], c.fpu.st[i].se = 0xFFFF;
    c.fpu.top = 0, c.fpu.empty = 0;  // MMX: TOP = 0, every tag valid
    const uint32_t e = edi + dlen;
    c.r[EDI] = e, c.r[EDX] = edx + ylen, c.r[EBP] = ebp + 2 * n, c.r[EBX] = ebx + 2 * n, c.r[EAX] = end;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = e, c.lf_b = end, c.lf_r = e - end;  // cmp edi, eax
    c.eip = b.row[K] + (e < end ? BINK_ROW_HEAD[K][R] : BINK_ROW_EXIT[K][R]);
    return n * pass;
}
}  // namespace

uint32_t native_bink_row_10(Cpu &c, uint32_t budget) { return row_native<0, 0>(c, budget); }
uint32_t native_bink_row_11(Cpu &c, uint32_t budget) { return row_native<0, 1>(c, budget); }
uint32_t native_bink_row_20(Cpu &c, uint32_t budget) { return row_native<1, 0>(c, budget); }
uint32_t native_bink_row_21(Cpu &c, uint32_t budget) { return row_native<1, 1>(c, budget); }

size_t bink_row_descs(const BinkBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[BINK_ROW_NATIVES])
{
    static const char *const names[4] = {"bink_row_10", "bink_row_11", "bink_row_20", "bink_row_21"};
    static const NativeFn fns[4] = {native_bink_row_10, native_bink_row_11, native_bink_row_20, native_bink_row_21};
    size_t n = 0;
    if (!b.found()) return 0;
    for (int k = 0; k < 2; k++) {
        if (!b.row_exact[k]) continue;
        for (int r = 0; r < 2; r++) {
            const uint32_t head = b.row[k] + BINK_ROW_HEAD[k][r], exit = b.row[k] + BINK_ROW_EXIT[k][r];
            const uint8_t *p = rd(ctx, head, exit - head);
            if (!p) return 0;
            uint32_t h = 2166136261u;
            for (uint32_t q = 16; q < exit - head; q++) h = (h ^ p[q]) * 16777619u;
            uint32_t *t = g_tree[2 * k + r];
            t[0] = head + 16, t[1] = exit, t[2] = h;
            out[n] = NativeDesc{names[2 * k + r], "binkrow", head, {}, fns[2 * k + r], NATIVE_DEFAULT_OFF};
            memcpy(out[n].sig, p, 16);
            out[n].tree = &g_tree[2 * k + r], out[n].tree_n = 1;
            n++;
        }
    }
    return n;
}

}  // namespace hle
}  // namespace x86
