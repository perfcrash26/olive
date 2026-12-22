// MvC2's own natives, batch 2 (group mv.batch2, off by default): the D3D viewport constants, the vertex-attribute
// setup loops, the 4x4 transform, _ftol and the 3x3 rotation. Each one is exact (or refuses) as native_api.h asks.
// SetVertexShader is in setvs.cpp. The natives table at the end lists them with the XDK library natives of this
// build; profile.cpp installs it.
#include "hle/native_util.h"
#include "hle/xdk.h"
#include "titles/mvc2/mvc2.h"

#include <cmath>

namespace x86 {
namespace titles {
namespace mvc2 {
using namespace x86::jit;
using namespace x86::hle;

// ---- MvC2 (X7): D3D viewport constants (0x283830, stdcall P, Q; kit S cluster 1.9 % of core 1, 222 k calls in the
// Cemu jitprof window): with G = [0x2930f8], the viewport ints (unsigned: +2^32 when negative) times the scales plus
// offsets, an optional half-pixel shift (G[8] bit 15 and [0x2930c0]), then P = {s0 + A, B - s1, s2, 0}, Q = {s0, s1,
// s3, 0} through four single-precision locals. Exact at PC 53 (x87 rounds like double; fild is exact): RC nearest,
// exceptions masked, three slots below TOP empty, no NaN / infinity / denormal operand. Up to 72 instructions
__attribute__((optimize("fp-contract=off"))) uint32_t mv_viewport(Cpu &c, uint32_t budget, bool check_bytes)
{
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c, (void)budget;
    return 0;  // host builds: PE needs the PowerPC FPSCR
#else
    if (budget < 72) return 0;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0F3F) != 0x023F) return 0;  // PC 53, RC nearest, every exception masked
    const unsigned s1 = (f.top - 1) & 7, s2 = (f.top - 2) & 7, s3 = (f.top - 3) & 7;
    if (!((f.empty >> s1) & 1) || !((f.empty >> s2) & 1) || !((f.empty >> s3) & 1)) return 0;
    Memory &m = *c.mem;
    if (check_bytes && !loop_bytes_ok(m, 0x283830, 0x283955 - 0x283830, 0xe32e2929u)) return 0;  // B1: the tree hash covers it
    const uint8_t *GP = m.translate(0x2930f8, 4), *SH = m.translate(0x2930c0, 4);
    const uint8_t *KU = m.translate(0x2cde7c, 4), *KH = m.translate(0x2c7bc8, 4), *KY = m.translate(0x2cb748, 4);
    const uint32_t sp = c.r[ESP];
    uint8_t *S = m.translate(sp - 16, 28);  // the 4 locals, ret, P, Q
    if (!GP || !SH || !KU || !KH || !KY || !S || watched(m, S, 28)) return 0;
    const uint32_t g = ld32(GP);
    const uint8_t *Gw = m.translate(g, 0xab0);
    if (!Gw) return 0;
    const uint32_t ret = ld32(S + 16), pp = ld32(S + 20), pq = ld32(S + 24);
    uint8_t *P = m.translate(pp, 16), *Q = m.translate(pq, 16);
    if (!P || !Q || watched(m, P, 16) || watched(m, Q, 16) || overlaps(pp, 16, pq, 16) || overlaps(pp, 16, sp - 16, 28) ||
        overlaps(pq, 16, sp - 16, 28))
        return 0;
    auto okf = [](uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return e != 0xFF && (e != 0 || !(b & 0x7FFFFF)); };
    const uint32_t fb[9] = {ld32(Gw + 0x518), ld32(Gw + 0x51c), ld32(Gw + 0xaa8), ld32(Gw + 0xaac), ld32(Gw + 0xaa4), ld32(Gw + 0xaa0),
                            ld32(Gw + 0x50c), ld32(KH), ld32(KY)};
    for (uint32_t b : fb) if (!okf(b)) return 0;
    const uint32_t ub = ld32(KU);
    if (!okf(ub)) return 0;
    const double sx = f32(fb[0]), sy = f32(fb[1]), ox = f32(fb[2]), oy = f32(fb[3]), z1 = f32(fb[4]), z0 = f32(fb[5]), zs = f32(fb[6]);
    const double h = f32(fb[7]), ky = f32(fb[8]), u = f32(ub);
    const int32_t i0 = (int32_t)ld32(Gw + 0xa90), i1 = (int32_t)ld32(Gw + 0xa94), i2 = (int32_t)ld32(Gw + 0xa98), i3 = (int32_t)ld32(Gw + 0xa9c);
    const bool shift = (ld32(Gw + 8) & 0x8000) != 0, shift_on = shift && ld32(SH) != 0;
    uint32_t n = 72 - (i0 >= 0) - (i1 >= 0) - (i2 >= 0) - (i3 >= 0) - (!shift ? 6 : !shift_on ? 4 : 0);
    __asm__ volatile("mtfsb0 6" : : "r"(Gw), "r"(S) : "memory");
    double v[12];  // the x87 values in the guest's order (each op rounds to double: PC 53)
    v[0] = i0 < 0 ? (double)i0 + u : (double)i0;
    v[0] = v[0] * sx;
    const double A0 = v[0] + ox;
    v[1] = i1 < 0 ? (double)i1 + u : (double)i1;
    v[1] = v[1] * sy;
    const double B0 = v[1] + oy;
    const double A = shift_on ? A0 - h : A0, B = shift_on ? B0 - h : B0;
    v[2] = i2 < 0 ? (double)i2 + u : (double)i2;
    v[2] = (v[2] * sx) * h;
    float l[4];
    l[0] = (float)v[2];
    v[3] = i3 < 0 ? (double)i3 + u : (double)i3;
    v[3] = (v[3] * sy) * ky;
    l[1] = (float)v[3];
    v[4] = ((double)f32(fb[4]) - z0) * zs;
    l[3] = (float)v[4];
    v[5] = z0 * zs;
    l[2] = (float)v[5];
    const double p0 = (double)l[0] + A;
    const float P0 = (float)p0;
    const double p1 = -(double)l[1] + B;
    const float P1 = (float)p1;
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(l), "r"(v) : "memory");
    uint64_t q;
    memcpy(&q, &fs, 8);
    const bool inexact = ((uint32_t)(q >> 25) & 1) != 0;
    (void)z1;
    F80 r1, r2, r3;
    if (!f80_of((double)l[0], r1) || !f80_of(B, r2) || !f80_of(p1, r3)) return 0;
    // a float store that overflows or goes denormal raises OE / UE: left to the guest code
    const double sd[6] = {v[2], v[3], v[4], v[5], p0, p1};
    for (double d : sd) {
        const double ad = d < 0 ? -d : d;
        if (ad != 0 && !(ad >= 1.1754943508222875e-38 && ad < 3.4028235677973366e+38)) return 0;  // [2^-126, rounds to 2^128)
    }
    // stores in the guest's order (locals, P[3], P[2], P[0], P[1], Q[1], Q[2], Q[3], Q[0])
    st32(S, f32b(l[0])), st32(S + 4, f32b(l[1])), st32(S + 12, f32b(l[3])), st32(S + 8, f32b(l[2]));
    st32(P + 12, 0), st32(P + 8, f32b(l[2])), st32(P, f32b(P0)), st32(P + 4, f32b(P1));
    st32(Q + 4, f32b(l[1])), st32(Q + 8, f32b(l[3])), st32(Q + 12, 0), st32(Q, f32b(l[0]));
    f.st[s1] = r1, f.st[s2] = r2, f.st[s3] = r3;  // after the pops: s0 (the last fld), B, B - s1
    if (inexact) f.sw |= 0x20;
    f.sw &= (uint16_t)~0x200;  // C1 of the last fstp [Q] (exact)
    f.fop = 0x118, f.fip = 0x28394d, f.fcs = c.sel[CS], f.fdp = pq, f.fds = c.sel[DS];
    c.r[EAX] = pq, c.r[ECX] = 0, c.r[EDX] = f32b(l[3]);
    c.r[ESP] = sp + 12;
    c.lf_kind = LF_ADD << 2 | 2, c.lf_a = sp - 16, c.lf_b = 0x10, c.lf_r = sp;  // add esp, 0x10
    c.eip = ret;
    return n;
#endif
}

uint32_t native_mvviewport(Cpu &c, uint32_t budget) { return mv_viewport(c, budget, true); }

// MvC2 (X7): D3D vertex-attribute setup loops (kit S cluster 0x28cd4b-0x28d00e 1.1 % of core 1, ~80 k calls in the
// Cemu jitprof window; 16 passes each, one to three JIT blocks a pass). Both run whole passes from the head in the
// guest's load / store order and leave at the exit or at the head (budget, an unreadable cell, a store to a page
// with JIT code), with the registers and the lazy record of the last cmp as the guest leaves them
// 0x28cde1: for edx < 16: a = [ebp + edx] << 4, s = [esp + 0x10]; [ecx] = ([[a + s + 0x14] * 12 + 0x295148] << 8) +
// [a + s + 0x1c]; ecx += 4. 15 instructions a pass; exit 0x28ce0f
uint32_t native_mvattr1(Cpu &c, uint32_t budget)
{
    constexpr uint32_t PASS = 15, HEAD = 0x28cde1, EXIT = 0x28ce0f;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, HEAD, EXIT - HEAD, 0xc1a22476u)) return 0;
    const uint8_t *SP = m.translate(c.r[ESP] + 0x10, 4);
    if (!SP) return 0;
    uint32_t eax = c.r[EAX], ebx = c.r[EBX], ecx = c.r[ECX], edx = c.r[EDX], esi = c.r[ESI];
    const uint32_t ebp = c.r[EBP];
    uint32_t done = 0;
    bool exited = false;
    while (budget - done >= PASS) {
        const uint8_t *B = m.translate(ebp + edx, 1);
        if (!B) break;
        const uint32_t s = ld32(SP), a = (uint32_t)B[0] << 4;
        const uint8_t *E = m.translate(a + s + 0x14, 12);  // [a + s + 0x14] .. [a + s + 0x1c]
        if (!E) break;
        const uint32_t x = ld32(E + 8), idx = ld32(E);
        const uint8_t *T = m.translate(idx * 12 + 0x295148, 4);
        uint8_t *D = m.translate(ecx, 4);
        const int kd = D ? store_kind(m, D, 4) : 1;
        if (!T || kd == 1) break;
        const uint32_t v = (ld32(T) << 8) + x;
        st32(D, v), stored(m, D, 4, kd);
        eax = a + s, ebx = x, esi = v;
        ecx += 4, edx += 1, done += PASS;
        if (edx >= 0x10) { exited = true; break; }
    }
    if (!done) return 0;
    c.r[EAX] = eax, c.r[EBX] = ebx, c.r[ECX] = ecx, c.r[EDX] = edx, c.r[ESI] = esi;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = edx, c.lf_b = 0x10, c.lf_r = edx - 0x10;  // cmp edx, 0x10
    c.eip = exited ? EXIT : HEAD;
    return done;
}
// 0x28ce20: for edi < 0x41760 (edi += 4, ebx++): a = [ebp + ebx] << 4, d = [esp + 0x10] + a; unless [d + 0x1c] == 2
// or the entry [[d + 0x14] * 12 + 0x295150] is 0: [ecx] = edi, [ecx + 4] = [entry + 4] + [d + 0x18] + [... + 4],
// ecx += 8. 10 / 16 / 22 instructions a pass; exit 0x28ce68
uint32_t native_mvattr2(Cpu &c, uint32_t budget)
{
    constexpr uint32_t HEAD = 0x28ce20, EXIT = 0x28ce68;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, HEAD, EXIT - HEAD, 0x6eafe7d9u)) return 0;
    const uint8_t *SP = m.translate(c.r[ESP] + 0x10, 4);
    if (!SP) return 0;
    uint32_t eax = c.r[EAX], ebx = c.r[EBX], ecx = c.r[ECX], edx = c.r[EDX], esi = c.r[ESI], edi = c.r[EDI];
    const uint32_t ebp = c.r[EBP];
    uint32_t done = 0;
    bool exited = false;
    while (budget - done >= 22) {
        const uint8_t *B = m.translate(ebp + ebx, 1);
        if (!B) break;
        const uint32_t a = (uint32_t)B[0] << 4, d = ld32(SP) + a;
        const uint8_t *E = m.translate(d + 0x14, 12);  // [d + 0x14], [d + 0x18], [d + 0x1c]
        if (!E) break;
        uint32_t n = 10, na = a, ns = esi;
        if (ld32(E + 8) != 2) {
            const uint32_t i3 = ld32(E) * 3;
            const uint8_t *T = m.translate(i3 * 4 + 0x295148, 12);  // [+0x295148 .. +0x295150]
            if (!T) break;
            const uint32_t ent = ld32(T + 8);
            ns = i3 * 4 + 0x295148, na = ent, n = 16;
            if (ent) {
                const uint8_t *N = m.translate(ent + 4, 4);
                uint8_t *D = m.translate(ecx, 8);
                const int kd = D ? store_kind(m, D, 8) : 1;
                if (!N || kd == 1) break;
                na = ld32(N) + ld32(E + 4) + ld32(T + 4);
                st32(D, edi), st32(D + 4, na), stored(m, D, 8, kd);
                ecx += 8, n = 22;
            }
        }
        eax = na, edx = d, esi = ns;
        edi += 4, ebx += 1, done += n;
        if (edi >= 0x41760) { exited = true; break; }
    }
    if (!done) return 0;
    c.r[EAX] = eax, c.r[EBX] = ebx, c.r[ECX] = ecx, c.r[EDX] = edx, c.r[ESI] = esi, c.r[EDI] = edi;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = edi, c.lf_b = 0x41760, c.lf_r = edi - 0x41760;  // cmp edi, 0x41760
    c.eip = exited ? EXIT : HEAD;
    return done;
}

// MvC2 (X7): the game's 4x4 matrix x vec4 transform (cdecl out, v, m; 0x1efcc0, called through the jmp thunk
// 0x1eead0: ~150 k calls in the Cemu jitprof window, 53 guest instructions compiled to ~16 KB). Four x87 dot
// products in the guest's order, each stored with fstp m32. Exact at PC 53 (float products are exact in double,
// each add rounds like x87). out == v (in place) is modelled: later components read the stored ones. Refused:
// other overlaps, NaN / infinity / denormal operands, results that would overflow or go denormal (no OE / UE / DE)
__attribute__((optimize("fp-contract=off"))) uint32_t mv_xform(Cpu &c, uint32_t budget, uint32_t extra)
{
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c, (void)budget, (void)extra;
    return 0;  // host builds: PE needs the PowerPC FPSCR
#else
    if (budget < 52 + extra) return 0;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0F3F) != 0x023F) return 0;  // PC 53, RC nearest, every exception masked
    const unsigned s1 = (f.top - 1) & 7, s2 = (f.top - 2) & 7;
    if (!((f.empty >> s1) & 1) || !((f.empty >> s2) & 1)) return 0;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, 0x1efcc0, 0x1efd4b - 0x1efcc0, 0xc00f2295u)) return 0;
    const uint32_t sp = c.r[ESP];
    const uint8_t *S = m.translate(sp, 16);
    if (!S) return 0;
    const uint32_t ret = ld32(S), po = ld32(S + 4), pv = ld32(S + 8), pm = ld32(S + 12);
    uint8_t *O = m.translate(po, 16);
    const uint8_t *V = m.translate(pv, 16), *M = m.translate(pm, 64);
    if (!O || !V || !M || watched(m, O, 16)) return 0;
    const bool inplace = po == pv;
    if ((!inplace && overlaps(po, 16, pv, 16)) || overlaps(po, 16, pm, 64)) return 0;
    auto okf = [](uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return e != 0xFF && (e != 0 || !(b & 0x7FFFFF)); };
    double mm[16], vv[4];
    for (int i = 0; i < 16; i++) {
        const uint32_t b = ld32(M + 4 * i);
        if (!okf(b)) return 0;
        mm[i] = f32(b);
    }
    for (int i = 0; i < 4; i++) {
        const uint32_t b = ld32(V + 4 * i);
        if (!okf(b)) return 0;
        vv[i] = f32(b);
    }
    // per component: the four (matrix index, vector index) products in the guest's order
    static const uint8_t ord[4][4][2] = {{{12, 3}, {4, 1}, {8, 2}, {0, 0}}, {{13, 3}, {5, 1}, {1, 0}, {9, 2}},
                                         {{14, 3}, {6, 1}, {2, 0}, {10, 2}}, {{15, 3}, {7, 1}, {3, 0}, {11, 2}}};
    float r[4];
    double s = 0, last = 0;
    __asm__ volatile("mtfsb0 6" : : "r"(mm), "r"(vv) : "memory");
    for (int k = 0; k < 4; k++) {
        s = mm[ord[k][0][0]] * vv[ord[k][0][1]];
        for (int t = 1; t < 4; t++) {
            last = mm[ord[k][t][0]] * vv[ord[k][t][1]];
            s = s + last;
        }
        const double a = s < 0 ? -s : s;
        if (a >= 3.4028235677973366e38 || (a != 0 && a < 1.1754943508222875e-38)) return 0;  // overflow / denormal store
        r[k] = (float)s;
        if (inplace) vv[k] = r[k];  // the next components read the stored value (normal or zero here)
    }
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(r), "r"(vv) : "memory");
    uint64_t q;
    memcpy(&q, &fs, 8);
    const bool inexact = ((uint32_t)(q >> 25) & 1) != 0;
    const double fa = r[3] < 0 ? -(double)r[3] : (double)r[3], sa = s < 0 ? -s : s;
    const bool c1 = fa > sa;  // the last fstp rounded up in magnitude
    F80 a1, a2;
    if (!f80_of(s, a1) || !f80_of(last, a2)) return 0;
    for (int k = 0; k < 4; k++) st32(O + 4 * k, f32b(r[k]));
    f.st[s1] = a1, f.st[s2] = a2;  // the last sum (popped by its fstp) and the last product (popped by faddp)
    if (inexact) f.sw |= 0x20;
    f.sw = (uint16_t)((f.sw & ~0x200) | (c1 ? 0x200 : 0));
    f.fop = 0x15a, f.fip = 0x1efd47, f.fcs = c.sel[CS], f.fdp = po + 0xc, f.fds = c.sel[DS];  // fstp dword [edx+0xc]
    c.r[EAX] = pv, c.r[ECX] = pm, c.r[EDX] = po;
    c.r[ESP] = sp + 4;
    c.eip = ret;  // (no flag writer: the lazy record stays)
    return 52 + extra;
#endif
}
uint32_t native_mvxform(Cpu &c, uint32_t budget) { return mv_xform(c, budget, 0); }
uint32_t native_mvxform_thunk(Cpu &c, uint32_t budget)  // 0x1eead0: jmp 0x1efcc0 first
{
    if (!loop_bytes_ok(*c.mem, 0x1eead0, 5, 0x2d4360a4u)) return 0;
    return mv_xform(c, budget, 1);
}

// MvC2 (X7): the C runtime's _ftol (0x278dbc: ST0 to edx:eax, truncated; 570 k calls in the Cemu jitprof window).
// fld st0 / fst m32 / fistp m64 (round to nearest) / fild m64, then either the zero case (two fstp) or fsubp and
// an adc / sbb fix-up from the sign of the float difference. ST0 is consumed. Exact for X normal or zero with
// |X| < 2^52 (fistp in range, every value a double), PC 53, RC nearest, masked, the slot below TOP empty; float
// stores that would go denormal or overflow are refused. 19-28 instructions
uint32_t native_mvftol(Cpu &c, uint32_t budget)
{
    if (budget < 28) return 0;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0F3F) != 0x023F) return 0;  // PC 53, RC nearest, every exception masked
    const unsigned t0 = f.top & 7, t1 = (f.top - 1) & 7;
    if (((f.empty >> t0) & 1) || !((f.empty >> t1) & 1)) return 0;  // ST0 valid, the slot below free
    double x;
    if (!f80_d(f.st[t0], x)) return 0;
    const double ax = x < 0 ? -x : x;
    if (ax >= 4503599627370496.0 || (ax != 0 && ax < 1.1754943508222875e-38)) return 0;  // 2^52; no denormal float
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, 0x278dbc, 0x278e31 - 0x278dbc, 0x41c7a9f8u)) return 0;
    const uint32_t sp = c.r[ESP], ebp1 = sp - 4, lp = (ebp1 - 0x20) & ~15u;  // push ebp; mov ebp, esp; sub 0x20; and ~15
    uint8_t *S = m.translate(lp, sp + 4 - lp);
    if (!S || watched(m, S, sp + 4 - lp)) return 0;
    uint8_t *L = S, *R = S + (sp - lp);  // locals at lp; R = [esp0] (return address)
    // the values: n = X rounded to nearest even (fistp), d = X - n (exact), the float stores
    const double nd = __builtin_nearbyint(x);  // RN (the FPSCR's mode: round to nearest)
    const int64_t n = (int64_t)nd;
    const double nn = (double)n;  // fild m64: +0.0 for 0 (nearbyint keeps the sign: -0.0 for -0.3)
    const float fx = (float)x;
    const uint32_t lo = (uint32_t)n, hi = (uint32_t)((uint64_t)n >> 32);
    bool pe = (double)fx != x || nd != x;
    const uint32_t fxb = f32b(fx);
    // stores in the guest's order: push ebp, fst [lp + 0x18], fistp [lp + 0x10]
    st32(R - 4, c.r[EBP]);
    st32(L + 0x18, fxb);
    st32(L + 0x10, lo), st32(L + 0x14, hi);
    uint32_t eax = lo, ecx = c.r[ECX], edx = fxb, cnt = 12;
    bool c1;
    uint32_t fop, fdp;
    double slot_t0;
    if (lo == 0 && !(hi & 0x7FFFFFFF)) {  // 0x278e1b, then both fstp [lp + 0x18]: n (0) then X
        edx = hi, cnt += 3 + 2 + 2;
        st32(L + 0x18, f32b((float)nn));
        st32(L + 0x18, fxb);
        c1 = (fx < 0 ? -(double)fx : (double)fx) > ax;
        fop = 0x15c, fdp = lp + 0x18;
        slot_t0 = x;
        c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = 0, c.lf_b = 0, c.lf_r = hi & 0x7FFFFFFF;  // test edx, 0x7fffffff
    } else {
        if (lo == 0) edx = hi, cnt += 3;  // 0x278e1b: high part nonzero, on to the fsubp with edx = high
        const double d = x - nn;  // exact (|d| <= 1/2, both on the same ulp grid)
        const float fd = (float)d;
        const double afd = fd < 0 ? -(double)fd : (double)fd, ad = d < 0 ? -d : d;
        if (afd != 0 && afd < 1.1754943508222875e-38) return 0;  // (cannot happen for |X| >= 2^-126; kept as a guard)
        pe = pe || (double)fd != d;
        c1 = afd > ad;
        const uint32_t db = f32b(fd);
        st32(L, db);
        slot_t0 = d;
        fop = 0x11c, fdp = lp;
        cnt += 3;
        if ((int32_t)edx < 0) {  // L3: ecx = db ^ 0x80000000; ecx += 0x7fffffff; adc eax, 0; adc edx, 0 (edx = high)
            const uint32_t e1 = db ^ 0x80000000u, e2 = e1 + 0x7FFFFFFFu;
            const uint32_t cf1 = e2 < e1;
            const uint32_t a2 = eax + cf1, cf2 = cf1 && a2 == 0;
            ecx = e2, eax = a2;
            const uint32_t h2 = hi + cf2;
            c.lf_kind = (cf2 ? LF_ADD + 8 : LF_ADD) << 2 | 2, c.lf_a = hi, c.lf_b = 0, c.lf_r = h2;
            edx = h2, cnt += 8;
        } else {  // L4: ecx = db + 0x7fffffff; sbb eax, 0; sbb edx, 0
            const uint32_t e2 = db + 0x7FFFFFFFu, cf1 = e2 < db;
            const uint32_t cf2 = cf1 && eax == 0, a2 = eax - cf1;
            ecx = e2, eax = a2;
            const uint32_t h2 = hi - cf2;
            c.lf_kind = (cf2 ? LF_SUB + 8 : LF_SUB) << 2 | 2, c.lf_a = hi, c.lf_b = 0, c.lf_r = h2;
            edx = h2, cnt += 7;
        }
        cnt += 2;
    }
    // x87: TOP + 1 (ST0 consumed); the physical registers keep the last values written
    F80 rt0, rt1;
    if (!f80_of(slot_t0, rt0) || !f80_of(nn, rt1)) return 0;
    f.st[t0] = rt0, f.st[t1] = rt1;
    f.empty |= (uint8_t)(1u << t0);
    f.top = (uint8_t)((f.top + 1) & 7);
    if (pe) f.sw |= 0x20;
    f.sw = (uint16_t)((f.sw & ~0x200) | (c1 ? 0x200 : 0));
    f.fop = (uint16_t)fop, f.fip = fop == 0x15c ? 0x278e2b : ((int32_t)(lo == 0 ? hi : fxb) < 0 ? 0x278de5 : 0x278e03);
    f.fcs = c.sel[CS], f.fdp = fdp, f.fds = c.sel[SS];
    c.r[EAX] = eax, c.r[ECX] = ecx, c.r[EDX] = edx;
    c.r[ESP] = sp + 4;  // leave (esp = ebp, pop ebp), ret
    c.eip = ld32(R);
    return cnt;
}

// MvC2 (X7): the game's 3x3 rotation multiply (cdecl out, a, b; rows 16 bytes apart; 0x1ef9c0: ~66 k calls in the
// Cemu jitprof window, 85 instructions, the first 64 compiled to ~20 KB). Nine outputs, each ((p1 + p2) + p3) of
// float products in the guest's order (x87, exact at PC 53), stored with fstp m32. out == a or out == b exactly is
// modelled (later terms read the stored outputs); other overlaps and NaN / infinity / denormal operands or results
// are refused. Table: per output its word, then three (a word, b word) products
__attribute__((optimize("fp-contract=off"))) uint32_t native_mvrot3(Cpu &c, uint32_t budget)
{
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c, (void)budget;
    return 0;
#else
    static const uint8_t T[9][7] = {
        {0, 1, 4, 0, 0, 2, 8},    {1, 1, 5, 0, 1, 2, 9},    {2, 1, 6, 0, 2, 2, 10},
        {4, 6, 8, 5, 4, 4, 0},    {5, 6, 9, 5, 5, 4, 1},    {6, 6, 10, 5, 6, 4, 2},
        {8, 8, 0, 10, 8, 9, 4},   {9, 10, 9, 9, 5, 8, 1},   {10, 10, 10, 9, 6, 8, 2},
    };
    if (budget < 85) return 0;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0F3F) != 0x023F) return 0;  // PC 53, RC nearest, every exception masked
    const unsigned s1 = (f.top - 1) & 7, s2 = (f.top - 2) & 7;
    if (!((f.empty >> s1) & 1) || !((f.empty >> s2) & 1)) return 0;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, 0x1ef9c0, 0x1efaa7 - 0x1ef9c0, 0x39f37802u)) return 0;
    const uint32_t sp = c.r[ESP];
    const uint8_t *S = m.translate(sp, 16);
    if (!S) return 0;
    const uint32_t ret = ld32(S), po = ld32(S + 4), pa = ld32(S + 8), pb = ld32(S + 12);
    uint8_t *O = m.translate(po, 44);
    const uint8_t *A = m.translate(pa, 44), *B = m.translate(pb, 44);
    if (!O || !A || !B || watched(m, O, 44)) return 0;
    const bool oa = po == pa, ob = po == pb;
    if ((!oa && overlaps(po, 44, pa, 44)) || (!ob && overlaps(po, 44, pb, 44))) return 0;
    auto okf = [](uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return e != 0xFF && (e != 0 || !(b & 0x7FFFFF)); };
    double a[11], b[11];
    for (int i = 0; i < 11; i++) {
        if ((i & 3) == 3) { a[i] = b[i] = 0; continue; }  // the fourth column is never read
        const uint32_t x = ld32(A + 4 * i), y = ld32(B + 4 * i);
        if (!okf(x) || !okf(y)) return 0;
        a[i] = f32(x), b[i] = f32(y);
    }
    float r[9];
    double s = 0, last = 0;
    __asm__ volatile("mtfsb0 6" : : "r"(a), "r"(b) : "memory");
    for (int k = 0; k < 9; k++) {
        s = a[T[k][1]] * b[T[k][2]];
        last = a[T[k][3]] * b[T[k][4]];
        s = s + last;
        last = a[T[k][5]] * b[T[k][6]];
        s = s + last;
        const double v = s < 0 ? -s : s;
        if (v >= 3.4028235677973366e38 || (v != 0 && v < 1.1754943508222875e-38)) return 0;  // overflow / denormal store
        r[k] = (float)s;
        if (oa) a[T[k][0]] = r[k];  // in place: later products read the stored word
        if (ob) b[T[k][0]] = r[k];
    }
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(r), "r"(a), "r"(b) : "memory");
    uint64_t q;
    memcpy(&q, &fs, 8);
    const bool inexact = ((uint32_t)(q >> 25) & 1) != 0;
    const double fa = r[8] < 0 ? -(double)r[8] : (double)r[8], sa = s < 0 ? -s : s;
    F80 a1, a2;
    if (!f80_of(s, a1) || !f80_of(last, a2)) return 0;
    for (int k = 0; k < 9; k++) st32(O + 4 * T[k][0], f32b(r[k]));
    f.st[s1] = a1, f.st[s2] = a2;
    if (inexact) f.sw |= 0x20;
    f.sw = (uint16_t)((f.sw & ~0x200) | (fa > sa ? 0x200 : 0));
    f.fop = 0x15a, f.fip = 0x1efaa3, f.fcs = c.sel[CS], f.fdp = po + 0x28, f.fds = c.sel[DS];  // fstp dword [edx+0x28]
    c.r[EAX] = pb, c.r[ECX] = pa, c.r[EDX] = po;
    c.r[ESP] = sp + 4;
    c.eip = ret;
    return 85;
#endif
}
// ---- the natives table (profile.cpp installs it). Natives in their table order (NATIVE line columns); groups: d3d, xg (run key nativeoff=xg),
// mv.batch2 (off: console kits Y / Z +3 %, marker mvnative), mv.setvs (off: kit SV1 +4 %, marker setvs)
const NativeDesc g_mvc2_natives[] = {
    {"matmul4", "d3d", 0x2127a7, {0x8b, 0x44, 0x24, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0x0f, 0x28, 0x10, 0x0f, 0xc6, 0xd2, 0x00, 0x0f}, native_matmul4, 0},
    {"svsc4", "d3d", 0x287cc0, {0xa1, 0x00, 0x31, 0x29, 0x00, 0x83, 0xc0, 0x4c, 0x3b, 0x05, 0x04, 0x31, 0x29, 0x00, 0x0f, 0x83}, native_svsc4, 0},
    {"transpose4", "d3d", 0x2890c0, {0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x08, 0x89, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0x8b, 0x11}, native_transpose4, NATIVE_DEFAULT_OFF},
    {"xg_dq", "xg", 0x2b1ec6, {0x8b, 0xc3, 0x2b, 0x5d, 0xf4, 0x0b, 0xc1, 0x0f, 0x70, 0x04, 0x06, 0xd8, 0x0f, 0x70, 0x54, 0x06}, native_xgloop_dq, 0, 12, g_xgloop_dq_tree, 1},
    {"xg_wd", "xg", 0x2b304a, {0x0f, 0x6f, 0x06, 0x0f, 0x6f, 0x0c, 0x16, 0x03, 0xf2, 0x8b, 0xc3, 0x0f, 0x6f, 0x24, 0x16, 0x0f}, native_xgloop_wd, 0, 12, g_xgloop_wd_tree, 1},
    {"mvviewport", "mv.batch2", 0x283830, {0xa1, 0xf8, 0x30, 0x29, 0x00, 0x8b, 0x88, 0x90, 0x0a, 0x00, 0x00, 0xdb, 0x80, 0x90, 0x0a, 0x00}, native_mvviewport, NATIVE_DEFAULT_OFF},
    {"mvattr1", "mv.batch2", 0x28cde1, {0x0f, 0xb6, 0x04, 0x2a, 0x8b, 0x74, 0x24, 0x10, 0xc1, 0xe0, 0x04, 0x8b, 0x5c, 0x30, 0x1c, 0x03}, native_mvattr1, NATIVE_DEFAULT_OFF},
    {"mvattr2", "mv.batch2", 0x28ce20, {0x0f, 0xb6, 0x04, 0x2b, 0x8b, 0x54, 0x24, 0x10, 0xc1, 0xe0, 0x04, 0x03, 0xd0, 0x83, 0x7a, 0x1c}, native_mvattr2, NATIVE_DEFAULT_OFF},
    {"mvxform", "mv.batch2", 0x1efcc0, {0x8b, 0x4c, 0x24, 0x0c, 0x8b, 0x44, 0x24, 0x08, 0xd9, 0x41, 0x30, 0xd8, 0x48, 0x0c, 0x8b, 0x54}, native_mvxform, NATIVE_DEFAULT_OFF},
    {"mvxform_thunk", "mv.batch2", 0x1eead0, {0xe9, 0xeb, 0x11, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90}, native_mvxform_thunk, NATIVE_DEFAULT_OFF},
    {"mvftol", "mv.batch2", 0x278dbc, {0x55, 0x8b, 0xec, 0x83, 0xec, 0x20, 0x83, 0xe4, 0xf0, 0xd9, 0xc0, 0xd9, 0x54, 0x24, 0x18, 0xdf}, native_mvftol, NATIVE_DEFAULT_OFF},
    {"mvrot3", "mv.batch2", 0x1ef9c0, {0x8b, 0x4c, 0x24, 0x08, 0x8b, 0x44, 0x24, 0x0c, 0xd9, 0x41, 0x04, 0xd8, 0x48, 0x10, 0x8b, 0x54}, native_mvrot3, NATIVE_DEFAULT_OFF},
    {"mvsetvs", "mv.setvs", 0x288130, {0x51, 0x53, 0x8b, 0x5c, 0x24, 0x0c, 0xf6, 0xc3, 0x01, 0x55, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29}, native_mvsetvs, NATIVE_DEFAULT_OFF, 400, g_setvs_ranges, 9},
    {"mvmatmulb", "d3d", 0x28a440, {0x8b, 0x44, 0x24, 0x08, 0x8b, 0x4c, 0x24, 0x0c, 0x0f, 0x28, 0x10, 0x0f, 0xc6, 0xd2, 0x00, 0x0f}, native_matmul4b, 0},
    {"mvconsts", "mv.batch3", 0x287810, {0x8b, 0x44, 0x24, 0x04, 0x8b, 0x4c, 0x24, 0x0c, 0x53, 0x55, 0x56, 0x57, 0x8d, 0x64, 0x24, 0x00}, native_mvconsts, NATIVE_DEFAULT_OFF, 12, g_consts_range, 1},
    {"mvcombkey", "mv.batch3", 0x2906f0, {0x8b, 0xc7, 0x56, 0x83, 0xe0, 0x0f, 0xff, 0x24, 0x85, 0x74, 0x07, 0x29, 0x00, 0x8b, 0xc2, 0x83}, native_mvcombkey, NATIVE_DEFAULT_OFF, 12, g_combkey_range, 2},
    {"mvxpose", "mv.batch3", 0x2128a5, {0x8b, 0x4c, 0x24, 0x08, 0x8b, 0x44, 0x24, 0x04, 0x0f, 0x28, 0x01, 0x0f, 0x28, 0x51, 0x10, 0x0f}, native_mvxpose, NATIVE_DEFAULT_OFF, 12, g_xpose_range, 1},
    {"mvcblock", "mv.batch3", 0x288040, {0x56, 0x8b, 0xf1, 0x8b, 0x86, 0x7c, 0x03, 0x00, 0x00, 0xf6, 0x40, 0x04, 0x02, 0x0f, 0x84, 0xda}, native_mvcblock, NATIVE_DEFAULT_OFF, 12, g_cblock_ranges, 3},
    {"mvupload", "mv.batch3", 0x287e00, {0x53, 0x55, 0x8b, 0x2d, 0xf8, 0x30, 0x29, 0x00, 0x8a, 0x45, 0x08, 0x56, 0x57, 0x8b, 0x7c, 0x24}, native_mvupload, NATIVE_DEFAULT_OFF, 12, g_upload_ranges, 3},
    {"mvview", "mv.batch3", 0x2843a0, {0x83, 0xec, 0x24, 0x56, 0x8b, 0xf1, 0x8b, 0x86, 0x7c, 0x03, 0x00, 0x00, 0xf6, 0x40, 0x04, 0x12}, native_mvview, NATIVE_DEFAULT_OFF, 12, g_view_ranges, 2},
    {"mvsettex", "mv.batch3", 0x286690, {0x83, 0xec, 0x08, 0x53, 0x55, 0x8b, 0x2d, 0xf8, 0x30, 0x29, 0x00, 0x56, 0x8b, 0x74, 0x24, 0x18}, native_mvsettex, NATIVE_DEFAULT_OFF, 12, g_settex_range, 1},
    {"mvsetpal", "mv.batch3", 0x286840, {0x53, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29, 0x00, 0x57, 0x8b, 0x7c, 0x24, 0x10, 0x8b, 0x84, 0xbe}, native_mvsetpal, NATIVE_DEFAULT_OFF, 12, g_setpal_range, 1},
    {"mvfog", "mv.batch3", 0x28be20, {0x83, 0xec, 0x08, 0x56, 0x8b, 0x74, 0x24, 0x10, 0x8b, 0xce, 0xe8, 0x11, 0xc2, 0xff, 0xff, 0xa1}, native_mvfog, NATIVE_DEFAULT_OFF, 12, g_dirty_ranges + 1, 4},
    {"mvdirty", "mv.batch3", 0x28cce0, {0x53, 0x8b, 0x1d, 0x58, 0x2c, 0x29, 0x00, 0xf6, 0xc7, 0x01, 0x56, 0x8b, 0x35, 0xf8, 0x30, 0x29}, native_mvdirty, NATIVE_DEFAULT_OFF, 12, g_dirty_ranges, 5},
    {"mvpscomb", "mv.batch3", 0x290790, {0x8b, 0x4c, 0x24, 0x04, 0x8b, 0x81, 0x6c, 0x03, 0x00, 0x00, 0x81, 0xec, 0xb8, 0x00, 0x00, 0x00}, native_mvpscomb, NATIVE_DEFAULT_OFF, 12, g_pscomb_ranges, 4},
    {"mvidxcopy", "mv.batch3", 0x287390, {0x0f, 0x18, 0x46, 0x40, 0x0f, 0x18, 0x46, 0x60, 0x0f, 0x6f, 0x06, 0x0f, 0x6f, 0x4e, 0x08, 0x0f}, native_mvidxcopy, NATIVE_DEFAULT_OFF, 12, g_idxcopy_range, 1},
    {"mvvtxcopy", "mv.batch3", 0x2871ec, {0x8b, 0x5d, 0xf0, 0x8b, 0x45, 0xfc, 0x8b, 0x0b, 0xf3, 0xa5, 0x03, 0x73, 0x04, 0x83, 0xc3, 0x08}, native_mvvtxcopy, NATIVE_DEFAULT_OFF, 12, g_vtxcopy_range, 1},
};
const size_t g_mvc2_natives_n = sizeof g_mvc2_natives / sizeof g_mvc2_natives[0];

}  // namespace mvc2
}  // namespace titles
}  // namespace x86
