// Library natives, XGRAPHICS of XDK 5028 (src/titles/mvc2 lists it): the swizzle loops
#include "hle/native_util.h"
#include "hle/xdk.h"

#include <cmath>

namespace x86 {
namespace hle {
using namespace x86::jit;

// ---- G7: XGRAPHICS swizzle loops (XDK 5028: one game's two hottest guest blocks, ~2.7 % of core 1). Each native runs
// its loop from the head, iteration by iteration in the guest's load / store order, and leaves at the loop's exit
// with the registers, mm0-mm7, the tag word, the frame cells and the lazy flags the guest code leaves. It stops at an
// iteration boundary (the state as at the loop head, eip = the head) when the budget ends or a check fails.
// Stores: a page with JIT code stops the native before the iteration; a page with only a write watch (the GPU's
// texture watch) is written and reported, as the compiled store path does (Jit::invalidate).
// 0x2b1ec6: 4 rows of 16 bytes per iteration from a swizzled source (esi + (ebx | ecx)), pshufw $0xd8 + punpck[lh]dq;
// inner: ebx -= [ebp-0xc], ebx &= [ebp-4]; outer: ecx -= [ebp-8], edi += 3 edx, ecx &= [ebp+0x14]. Exit 0x2b1f63 (emms)
const uint32_t g_xgloop_dq_tree[1][3] = {{0x2b1ec6, 0x2b1f63, 0xe73b200cu}};
uint32_t native_xgloop_dq(Cpu &c, uint32_t budget)
{
    constexpr uint32_t INNER = 36, OUTER = 5, HEAD = 0x2b1ec6, EXIT = 0x2b1f63;
    Memory &m = *c.mem;
    const uint32_t ebp = c.r[EBP];
    const uint8_t *F = m.translate(ebp - 0xc, 0x24);  // [ebp-0xc, ebp+0x18)
    if (!F) return 0;
    const uint32_t k_sub_b = ld32(F), k_sub_c = ld32(F + 4), k_and_b = ld32(F + 8), k_and_c = ld32(F + 0x20);
    uint32_t esi = c.r[ESI], edi = c.r[EDI], edx = c.r[EDX], ebx = c.r[EBX], ecx = c.r[ECX], eax = c.r[EAX];
    uint64_t mm[8];
    for (int i = 0; i < 8; i++) mm[i] = c.fpu.st[i].sig;
    uint32_t done = 0;
    bool exited = false;
    while (budget - done >= INNER + OUTER) {
        const uint32_t a = ebx | ecx;
        const uint8_t *S = m.translate(esi + a, 0x60);
        uint8_t *D[4];
        int kd[4];
        bool ok = S != nullptr;
        for (uint32_t k = 0; k < 4 && ok; k++) {
            const uint32_t da = edi + k * edx;
            D[k] = m.translate(da, 16);
            ok = D[k] && !overlaps(da, 16, ebp - 0xc, 0x24) && (kd[k] = store_kind(m, D[k], 16)) != 1;
        }
        if (!ok) break;
        eax = a;
        ebx -= k_sub_b;
        mm[0] = pshufw_d8(ld64(S)), mm[2] = pshufw_d8(ld64(S + 0x40)), mm[4] = pshufw_d8(ld64(S + 0x10)),
        mm[6] = pshufw_d8(ld64(S + 0x50));
        mm[1] = mm[0], mm[3] = mm[2];
        mm[0] = punpckldq(mm[0], mm[4]), mm[1] = punpckhdq(mm[1], mm[4]);
        mm[2] = punpckldq(mm[2], mm[6]), mm[3] = punpckhdq(mm[3], mm[6]);
        st64(D[0], mm[0]), st64(D[0] + 8, mm[2]), stored(m, D[0], 16, kd[0]);
        st64(D[1], mm[1]), st64(D[1] + 8, mm[3]), stored(m, D[1], 16, kd[1]);
        mm[4] = pshufw_d8(ld64(S + 0x08)), mm[5] = pshufw_d8(ld64(S + 0x48)), mm[6] = pshufw_d8(ld64(S + 0x18)),
        mm[7] = pshufw_d8(ld64(S + 0x58));
        mm[0] = mm[4], mm[1] = mm[5];
        mm[0] = punpckldq(mm[0], mm[6]), mm[4] = punpckhdq(mm[4], mm[6]);
        mm[1] = punpckldq(mm[1], mm[7]), mm[5] = punpckhdq(mm[5], mm[7]);
        // the guest moved edi on by edx before these: [edi + edx] = row 2, [edi + 2 edx] = row 3
        st64(D[2], mm[0]), st64(D[2] + 8, mm[1]), stored(m, D[2], 16, kd[2]);
        st64(D[3], mm[4]), st64(D[3] + 8, mm[5]), stored(m, D[3], 16, kd[3]);
        edi += 0x10;
        ebx &= k_and_b;
        done += INNER;
        if (ebx) continue;
        ecx -= k_sub_c;
        edi += 3 * edx;
        ecx &= k_and_c;
        done += OUTER;
        if (!ecx) { exited = true; break; }
    }
    if (!done) return 0;
    c.r[EAX] = eax, c.r[EBX] = ebx, c.r[ECX] = ecx, c.r[EDI] = edi;  // esi, edx unchanged
    mmx_state(c, mm);
    // the last flag writer: `and ecx, [ebp+0x14]` (exit: 0), else `and ebx, [ebp-4]` / `and ecx` (back at the head)
    c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = 0, c.lf_b = 0, c.lf_r = exited ? 0 : (ebx ? ebx : ecx);
    c.eip = exited ? EXIT : HEAD;
    return done;
}

// 0x2b304a (XGSwizzleRect, 2-byte texels): 8 source rows of 8 bytes (esi + k edx) into 64 bytes at edi + (ebx | ecx),
// punpck[lh]wd; esi += 8; inner: ebx -= [ebp+0x6c], ebx &= [ebp+0x38], --[ebp-4]; outer: [ebp-4] = [ebp+0x60],
// ebx = [ebp+0x64], esi = [ebp+0x7c] += [ebp-0x10] * 8, eax = [ebp-0x10], ecx = (ecx - [ebp+0x74]) & [ebp+0x3c],
// --[ebp+0]. Exit 0x2b3117 (emms) when [ebp+0] reaches 0
const uint32_t g_xgloop_wd_tree[1][3] = {{0x2b304a, 0x2b3117, 0xf33504a8u}};
uint32_t native_xgloop_wd(Cpu &c, uint32_t budget)
{
    constexpr uint32_t INNER = 70, OUTER = 11, HEAD = 0x2b304a, EXIT = 0x2b3117;
    Memory &m = *c.mem;
    const uint32_t ebp = c.r[EBP];
    uint8_t *F = m.translate(ebp - 0x10, 0x90);  // [ebp-0x10, ebp+0x80): counters, reloads, the row base
    if (!F || store_kind(m, F, 0x90) == 1) return 0;
    const int kf = store_kind(m, F, 0x90);
    auto fr = [&](int32_t d) { return F + 0x10 + d; };
    const uint32_t k_sub_b = ld32(fr(0x6c)), k_and_b = ld32(fr(0x38)), k_reload = ld32(fr(0x60)), k_ebx0 = ld32(fr(0x64)),
                   k_step = ld32(fr(-0x10)), k_sub_c = ld32(fr(0x74)), k_and_c = ld32(fr(0x3c));
    uint32_t esi = c.r[ESI], edi = c.r[EDI], edx = c.r[EDX], ebx = c.r[EBX], ecx = c.r[ECX], eax = c.r[EAX];
    uint32_t inner_n = ld32(fr(-4)), outer_n = ld32(fr(0)), rowbase = ld32(fr(0x7c));
    uint64_t mm[8];
    for (int i = 0; i < 8; i++) mm[i] = c.fpu.st[i].sig;
    uint32_t done = 0, last = 0;  // last: the counter value the last decl left
    bool exited = false, wrote_frame = false;
    while (budget - done >= INNER + OUTER) {
        const uint32_t a = ebx | ecx;
        uint8_t *D = m.translate(edi + a, 64);
        const uint8_t *S[8];
        bool ok = D && !overlaps(edi + a, 64, ebp - 0x10, 0x90);
        for (uint32_t k = 0; k < 8 && ok; k++)  // (a source row in the frame would read counters not yet written back)
            ok = (S[k] = m.translate(esi + k * edx, 8)) != nullptr && !overlaps(esi + k * edx, 8, ebp - 0x10, 0x90);
        const int kd = ok ? store_kind(m, D, 64) : 1;
        if (!ok || kd == 1) break;
        // all loads come before the stores in the guest's order (r0 r1 r2 r3 r5 r6 r7 r4)
        const uint64_t r0 = ld64(S[0]), r1 = ld64(S[1]), r2 = ld64(S[2]), r3 = ld64(S[3]), r5 = ld64(S[5]),
                       r6 = ld64(S[6]), r7 = ld64(S[7]), r4 = ld64(S[4]);
        eax = a;
#if defined(__powerpc__) || defined(__PPC__)
        // M1: the 64 bytes are two whole cache lines when aligned: zero them (dcbz) so the stores do not read them
        // from memory first (all loads above already happened, so an overlapping source is unaffected)
        if (!((uintptr_t)D & 31))
            __asm__ volatile("dcbz 0,%0\n\tdcbz %1,%0" : : "b"(D), "b"(32) : "memory");
#endif
        mm[6] = punpckhwd(r2, r3), mm[2] = punpckhwd(r0, r1), mm[4] = punpcklwd(r2, r3);
        mm[3] = r5, mm[7] = r7, mm[0] = punpcklwd(r0, r1);
        st64(D, mm[0]), st64(D + 8, mm[4]), st64(D + 0x10, mm[2]), st64(D + 0x18, mm[6]);
        mm[0] = punpcklwd(r4, r5), mm[4] = punpcklwd(r6, r7), mm[1] = punpckhwd(r4, r5), mm[5] = punpckhwd(r6, r7);
        st64(D + 0x20, mm[0]), st64(D + 0x28, mm[4]), st64(D + 0x30, mm[1]), st64(D + 0x38, mm[5]);
        stored(m, D, 64, kd);
        ebx -= k_sub_b;
        esi += 8;
        ebx &= k_and_b;
        last = --inner_n;
        wrote_frame = true;
        done += INNER;
        if (inner_n) continue;
        inner_n = k_reload;
        ebx = k_ebx0;
        eax = k_step;
        ecx = (ecx - k_sub_c) & k_and_c;
        rowbase += k_step * 8;
        esi = rowbase;
        last = --outer_n;
        done += OUTER;
        if (!outer_n) { exited = true; break; }
    }
    if (!done) return 0;
    if (wrote_frame) {
        st32(fr(-4), inner_n), st32(fr(0), outer_n), st32(fr(0x7c), rowbase);
        stored(m, F, 0x90, kf);
    }
    c.r[EAX] = eax, c.r[EBX] = ebx, c.r[ECX] = ecx, c.r[ESI] = esi;  // edi, edx unchanged
    mmx_state(c, mm);
    // the last flag writer: a decl (CF kept from the `and` before it: 0)
    materialize(c);  // (nothing pending after an and; kept for safety)
    c.eflags &= ~F_CF;
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = last + 1, c.lf_b = 0, c.lf_r = last;
    c.eip = exited ? EXIT : HEAD;
    return done;
}
}  // namespace hle
}  // namespace x86
