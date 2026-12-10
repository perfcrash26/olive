// MvC2's D3DDevice_SetVertexShader with its call tree as one host routine (B1; group mv.setvs, off by default)
#include "titles/mvc2/setvs_core.h"

#include <cmath>
#include <cstdio>

namespace x86 {
namespace titles {
namespace mvc2 {
using namespace x86::jit;
using namespace x86::hle;

// ---- B1 spike (review 11): MvC2's D3DDevice_SetVertexShader (XDK 5028, stdcall handle; 0x288130, ~238 calls a frame,
// ~500 guest instructions a call with its callees, ~10 % of core 1) with its whole call tree as one host routine.
// Instruction by instruction in the guest's order: the same loads / stores (stack included), the same registers, the
// lazy flags of the last flag writer, the x87 state of each x87 instruction; every instruction is counted. Paths it
// does not model, an address outside RAM, a store to a page with JIT code or a watch, an x87 precondition, or the
// budget stop it *before* that instruction with the exact guest state there (eip = that instruction): the compiled
// guest code goes on from there. The tree's bytes are hashed once per compile (native_index) and the entry block
// depends on them (native_deps), so a rewrite drops it. Off: marker nosetvs.
// Callees: 0x287620 (FVF shader build into 0x295320), 0x287e00 / 0x287760 (program upload), 0x287e60, 0x2843a0
// (viewport / transform words; the viewport math 0x283830 through mv_viewport), 0x288040 (constants header, x87),
// 0x287810 (TRANSFORM_CONSTANT runs), 0x289890 (push-buffer space: its wait path is left to the guest).
uint32_t g_setvs_stop_ip[8], g_setvs_stop_n[8], g_setvs_stops, g_setvs_calls, g_setvs_low;
uint64_t g_setvs_tb[10];  // B1 timing (timebase ticks): h_native, setup, body, viewport; [4] guest instructions; [5..9] callees inclusive
__attribute__((noinline)) void setvs_note_stop(uint32_t ip)
{
    g_setvs_stops++;
    for (int i = 0; i < 8; i++)
        if (g_setvs_stop_ip[i] == ip || !g_setvs_stop_n[i]) { g_setvs_stop_ip[i] = ip, g_setvs_stop_n[i]++; return; }
}
const uint32_t g_setvs_ranges[9][3] = {
    {0x288130, 0x288280, 0x9f7fa3c3u}, {0x287620, 0x287760, 0x0cb3073du}, {0x287760, 0x287810, 0x6fec54c4u},
    {0x287810, 0x287878, 0x55a5d39du}, {0x287e00, 0x287ee0, 0x1348fcbcu}, {0x2843a0, 0x284585, 0x1ed73239u},
    {0x288040, 0x288130, 0xa35cc47au}, {0x289890, 0x2898d4, 0xc3e138afu}, {0x283830, 0x283955, 0xe32e2929u}};
#define CK(x) do { if (!(x)) return false; } while (0)
#define CKT(slot, x) do { const uint32_t t_ = setvs_tb(); const bool ok_ = (x); g_setvs_tb[slot] += setvs_tb() - t_; if (!ok_) return false; } while (0)
// fix 1: a store outside the windows validated at entry takes the full check (pages with JIT code or a watch)
__attribute__((noinline)) bool setvs_wok_slow(uint32_t RS, uint32_t x, uint32_t l)
{
    if (x >= RS || l > RS - x) return false;
    for (uint32_t p = x >> 12; p <= (x + l - 1) >> 12; p++)
        if (jit::native_page_kind(p << 12)) return false;
    return true;
}

// the routines of the call tree, one member per guest function, over the model in setvs_core.h
struct SetVs : SetVsCore {
    using SetVsCore::SetVsCore;

    bool f289890(uint32_t ra)  // push-buffer space for [esp+4] dwords (stdcall); the wait path is the guest's
    {
        CK(budget_ok(0x289890));
        CK(ld(0x289890, ecx, 0x2930f8));
        CK(ld(0x289896, eax, ecx));
        CK(ld(0x289898, ecx, ecx + 4));
        CK(push(0x28989b, esi));
        CK(ld(0x28989c, esi, esp + 8));
        edx = eax + esi * 4, x();
        f_add(ecx, 0x200), ecx += 0x200, x();
        f_sub(edx, ecx), x();
        x();  // jb
        if (!(edx < ecx)) return stop(0x2898ad);
        CK(pop(0x2898d0, esi));
        return ret(0x2898d1, ra, 4);
    }
    bool f287810(uint32_t ra)  // (dst, src, count): TRANSFORM_CONSTANT runs of up to 32 dwords
    {
        CK(budget_ok(0x287810));
        CK(ld(0x287810, eax, esp + 4));
        CK(ld(0x287814, ecx, esp + 0xc));
        CK(push(0x287818, ebx));
        CK(push(0x287819, ebp));
        CK(push(0x28781a, esi));
        CK(push(0x28781b, edi));
        x();  // lea esp, [esp]
        do {
            CK(budget_ok(0x287820));
            f_sub(ecx, 0x20), x();
            const bool below = ecx < 0x20;
            ebx = ecx, x();
            x();  // jb
            if (!below) ebx = 0x20, x();
            CK(ld(0x28782c, esi, esp + 0x18));
            ecx = ebx, x();
            f_shl(ecx, 0x12), ecx <<= 0x12, x();
            f_add(ecx, 0xb00), ecx += 0xb00, x();
            CK(st(0x28783b, eax, ecx));
            edx = ebx * 4, x();
            ecx = edx, x();
            ebp = ecx, x();
            f_shr(ecx, 2), ecx >>= 2, x();
            edi = eax + 4, x();
            CK(rep_movs(0x28784e, 4));
            ecx = ebp, x();
            ecx &= 3, f_logic32(ecx), x();
            CK(rep_movs(0x287855, 1));
            CK(ld(0x287857, esi, esp + 0x18));
            CK(ld(0x28785b, ecx, esp + 0x1c));
            f_add(esi, edx), esi += edx, x();
            f_sub(ecx, ebx), ecx -= ebx, x();
            CK(st(0x287863, esp + 0x18, esi));
            eax = eax + edx + 4, x();
            CK(st(0x28786b, esp + 0x1c, ecx));
            x();  // jne
        } while (ecx);
        CK(pop(0x287871, edi));
        CK(pop(0x287872, esi));
        CK(pop(0x287873, ebp));
        CK(pop(0x287874, ebx));
        return ret(0x287875, ra, 0xc);
    }
    bool f287620(uint32_t ra)  // (shader, fvf): the fixed-function shader for an FVF
    {
        CK(budget_ok(0x287620));
        CK(ld(0x287620, eax, esp + 4));
        CK(push(0x287624, ebx));
        CK(push(0x287625, esi));
        CK(push(0x287626, edi));
        edi = eax + 0x1c, x();
        CK(st(0x28762a, eax + 4, 0));
        CK(st(0x287631, eax + 0x10, 0));
        edx = edi, x();
        esi = 0x10, x();
        x();  // nop (0x28763f)
        do {
            CK(st(0x287640, edx, 2));
            f_add(edx, 0x10), edx += 0x10, x();
            f_dec(esi), esi--, x();
            x();  // jne
        } while (esi);
        CK(ld(0x28764c, ebx, esp + 0x14));
        esi = ebx, x();
        esi &= 0xe, f_logic32(esi), x();
        edx = 0, f_logic32(0), x();
        f_sub(esi, 4), x();
        x();  // jne
        if (esi == 4) {
            CK(orm(0x28765c, eax + 4, 2));
            CK(st(0x287660, edi, 0x42));
            edx = 0x10, x();
            x();  // jmp
        } else {
            f_logic32(esi), x();  // test esi, esi
            x();                  // je
            if (esi) {
                f_sub(esi, 6), x();
                CK(st(0x287674, edi, 0x32));
                edx = 0xc, x();
                x();  // jb
                if (esi >= 6) {
                    edx = esi - 6, x();
                    f_shr(edx, 1), edx >>= 1, x();
                    f_inc(edx), edx++, x();
                    ecx = edx, x();
                    f_shl(ecx, 4), ecx <<= 4, x();
                    ecx |= 2, f_logic32(ecx), x();
                    CK(st(0x28768f, eax + 0x28, 0xc));
                    CK(st(0x287696, eax + 0x2c, ecx));
                    edx = edx * 4 + 0xc, x();
                }
            }
        }
        f_logic8(ebx & 0x10), x();  // 2876a0 test bl, 0x10
        x();                        // je
        if (ebx & 0x10) {
            CK(st(0x2876a5, eax + 0x38, edx));
            CK(st(0x2876a8, eax + 0x3c, 0x32));
            f_add(edx, 0xc), edx += 0xc, x();
        }
        ecx = 0x40, x();
        f_logic8(ecx & ebx), x();  // test cl, bl
        x();                       // je
        if (ebx & 0x40) {
            CK(ld(0x2876bb, edi, eax + 4));
            edi |= 0x400, f_logic32(edi), x();
            CK(st(0x2876c4, eax + 0x48, edx));
            CK(st(0x2876c7, eax + 0x4c, ecx));
            CK(st(0x2876ca, eax + 4, edi));
            f_add(edx, 4), edx += 4, x();
        }
        f_logic8(ebx), x();  // test bl, bl
        x();                 // jns
        if (ebx & 0x80) {
            CK(ld(0x2876d4, esi, eax + 4));
            esi |= 0x800, f_logic32(esi), x();
            CK(st(0x2876dd, eax + 0x58, edx));
            CK(st(0x2876e0, eax + 0x5c, ecx));
            CK(st(0x2876e3, eax + 4, esi));
            f_add(edx, 4), edx += 4, x();
        }
        esi = ebx, x();
        f_shr(esi, 8), esi >>= 8, x();
        esi &= 0xf, f_logic32(esi), x();
        f_shr(ebx, 0x10), ebx >>= 0x10, x();
        f_logic32(esi), x();  // test esi, esi
        CK(st(0x2876f6, esp + 0x10, ebx));
        x();  // jbe
        if (esi) {
            ecx = 0, f_logic32(0), x();
            edi = eax + 0xac, x();
            CK(st(0x287704, esp + 0x14, esi));
            CK(push(0x287708, ebp));
            x();  // lea esp, [esp]
            do {
                CK(budget_ok(0x287710));
                ebx &= 3, f_logic32(ebx), x();
                CK(ld(0x287713, esi, ebx * 4 + 0x2912e0));
                ebx = esi, x();
                f_shl(ebx, 4), ebx <<= 4, x();
                ebx |= 2, f_logic32(ebx), x();
                CK(st(0x287722, edi, ebx));
                ebx = esi, x();
                f_shl(ebx, ecx), ebx <<= (ecx & 31), x();  // shl ebx, cl (count 0: flags kept)
                CK(st(0x287728, edi - 4, edx));
                CK(ld(0x28772b, ebp, eax + 0x10));
                edx = edx + esi * 4, x();
                CK(ld(0x287731, esi, esp + 0x18));
                ebp |= ebx, f_logic32(ebp), x();
                CK(ld(0x287737, ebx, esp + 0x14));
                f_shr(ebx, 2), ebx >>= 2, x();
                f_add(edi, 0x10), edi += 0x10, x();
                f_add(ecx, 8), ecx += 8, x();
                f_dec(esi), esi--, x();
                CK(st(0x287745, eax + 0x10, ebp));
                CK(st(0x287748, esp + 0x14, ebx));
                CK(st(0x28774c, esp + 0x18, esi));
                x();  // jne
            } while (esi);
            CK(pop(0x287752, ebp));
        }
        CK(pop(0x287753, edi));
        CK(pop(0x287754, esi));
        CK(pop(0x287755, ebx));
        return ret(0x287756, ra, 8);
    }
    bool f287760(uint32_t ra)  // (shader, index): the program's token list into the device / slot shadows
    {
        CK(budget_ok(0x287760));
        CK(ld(0x287760, eax, esp + 4));
        CK(ld(0x287764, ecx, esp + 8));
        CK(ld(0x287768, edx, 0x2930f8));
        CK(push(0x28776e, ebx));
        CK(push(0x28776f, ebp));
        f_add(eax, 0x114), eax += 0x114, x();
        f_shl(ecx, 4), ecx <<= 4, x();
        CK(push(0x287778, esi));
        ecx = ecx + edx + 0xc58, x();
        CK(push(0x287780, edi));
        CK(ld(0x287781, edi, esp + 0x14));
        CK(st(0x287785, esp + 0x18, ecx));
        x();  // lea esp, [esp]
        do {
            CK(budget_ok(0x287790));
            CK(ld(0x287790, ecx, eax));
            edx = ecx, x();
            f_shr(edx, 0x12), edx >>= 0x12, x();
            f_add(eax, 4), eax += 4, x();
            f_sub(edx, 1), x();
            x();  // jne
            bool to_7fd = false;
            if (edx == 1) {
                CK(ld(0x28779f, edi, eax));
                f_shl(edi, 4), edi <<= 4, x();
                f_add(edi, 0x292040), edi += 0x292040, x();
                x();  // jmp 2877f9
            } else {
                ecx &= 0xffff, f_logic32(ecx), x();
                ebx = edx * 4, x();
                f_sub(ecx, 0xb00), x();
                const bool consts = ecx == 0xb00;
                ecx = ebx, x();
                esi = eax, x();
                ebp = ecx, x();
                x();  // jne
                if (consts) {
                    CK(ld(0x2877c7, edi, esp + 0x18));
                    f_shr(ecx, 2), ecx >>= 2, x();
                    CK(rep_movs(0x2877ce, 4));
                    ecx = ebp, x();
                    ecx &= 3, f_logic32(ecx), x();
                    CK(rep_movs(0x2877d5, 1));
                    CK(ld(0x2877d7, ecx, esp + 0x18));
                    CK(ld(0x2877db, edi, esp + 0x14));
                    f_add(ecx, ebx), ecx += ebx, x();
                    CK(st(0x2877e1, esp + 0x18, ecx));
                    x();  // jmp 2877fd
                    to_7fd = true;
                } else {
                    f_shr(ecx, 2), ecx >>= 2, x();
                    CK(rep_movs(0x2877ea, 4));
                    ecx = ebp, x();
                    ecx &= 3, f_logic32(ecx), x();
                    CK(rep_movs(0x2877f1, 1));
                    CK(ld(0x2877f3, edi, esp + 0x14));
                    f_add(edi, ebx), edi += ebx, x();
                }
            }
            if (!to_7fd) CK(st(0x2877f9, esp + 0x14, edi));
            CK(ld(0x2877fd, ecx, eax + edx * 4));
            f_logic32(ecx), x();
            eax = eax + edx * 4, x();
            x();  // jne
        } while (ecx);
        CK(pop(0x287807, edi));
        CK(pop(0x287808, esi));
        CK(pop(0x287809, ebp));
        CK(pop(0x28780a, ebx));
        return ret(0x28780b, ra, 8);
    }
    bool f287e00(uint32_t ra)  // (handle, index): the program upload
    {
        CK(budget_ok(0x287e00));
        CK(push(0x287e00, ebx));
        CK(push(0x287e01, ebp));
        CK(ld(0x287e02, ebp, 0x2930f8));
        CK(ld8(0x287e08, eax, ebp + 8));
        CK(push(0x287e0b, esi));
        CK(push(0x287e0c, edi));
        CK(ld(0x287e0d, edi, esp + 0x14));
        f_dec(edi), edi--, x();
        f_logic8(eax & 0x10), x();
        x();  // jne
        if (!(eax & 0x10)) {
            CK(ld(0x287e16, eax, esp + 0x18));
            CK(push(0x287e1a, eax));
            CK(push(0x287e1b, edi));
            CK(call(0x287e1c, 0x287e21));
            CK(f287760(0x287e21));
        }
        CK(ld(0x287e21, esi, edi + 0xc));
        ebx = esi + 2, x();
        CK(push(0x287e27, ebx));
        CK(call(0x287e28, 0x287e2d));
        CK(f289890(0x287e2d));
        CK(ld(0x287e2d, ecx, esp + 0x18));
        CK(st(0x287e31, eax, 0x41e9c));
        CK(st(0x287e37, eax + 4, ecx));
        ecx = esi, x();
        esi = edi + 0x114, x();
        edi = eax + 8, x();
        CK(rep_movs(0x287e45, 4));
        CK(pop(0x287e47, edi));
        edx = eax + ebx * 4, x();
        CK(pop(0x287e4b, esi));
        CK(st(0x287e4c, ebp, edx));
        CK(pop(0x287e4f, ebp));
        CK(pop(0x287e50, ebx));
        return ret(0x287e51, ra, 8);
    }
    bool f2843a0(uint32_t ra)  // fastcall (device, push-buffer pointer): viewport / transform words; eax = the new pointer
    {
        CK(budget_ok(0x2843a0));
        f_sub(esp, 0x24), esp -= 0x24, x();
        CK(push(0x2843a3, esi));
        esi = ecx, x();
        CK(ld(0x2843a6, eax, esi + 0x37c));
        bool t;
        CK(testm8(0x2843ac, eax + 4, 0x12, t));
        CK(push(0x2843b0, edi));
        edi = edx, x();
        x();  // je
        if (!t) return stop(0x28448b);  // the fixed-function viewport path: not modelled
        ecx = esp + 0x1c, x();
        CK(push(0x2843bd, ecx));
        edx = esp + 0x10, x();
        CK(push(0x2843c2, edx));
        CK(call(0x2843c3, 0x2843c8));
        sync();
        const uint32_t t0 = setvs_tb();
        const uint32_t k = mv_viewport(c, cap - n, false);
        g_setvs_tb[3] += setvs_tb() - t0;
        if (!k || c.eip != 0x2843c8) return stop(0x283830);
        n += k;
        eax = c.r[EAX], ecx = c.r[ECX], edx = c.r[EDX], esp = c.r[ESP];
        lk = c.lf_kind, la = c.lf_a, lb = c.lf_b, lr = c.lf_r;
        CK(ld(0x2843c8, eax, esi + 8));
        f_logic8((eax >> 8) & 2), x();  // test ah, 2
        x();                            // jne
        if (!(eax & 0x200)) {
            CK(ld(0x2843d0, eax, esp + 0xc));
            CK(ld(0x2843d4, ecx, esp + 0x10));
            CK(ld(0x2843d8, edx, esp + 0x14));
            CK(st(0x2843dc, edi + 4, eax));
            CK(ld(0x2843df, eax, esp + 0x18));
            CK(st(0x2843e3, edi + 8, ecx));
            CK(ld(0x2843e6, ecx, esp + 0x1c));
            CK(st(0x2843ea, edi + 0xc, edx));
            CK(ld(0x2843ed, edx, esp + 0x20));
            CK(st(0x2843f1, edi + 0x10, eax));
            CK(ld(0x2843f4, eax, esp + 0x24));
            CK(st(0x2843f8, edi, 0x100a20));
            CK(st(0x2843fe, edi + 0x18, ecx));
            CK(ld(0x284401, ecx, esp + 0x28));
            CK(st(0x284405, edi + 0x14, 0x100af0));
            CK(st(0x28440c, edi + 0x1c, edx));
            CK(st(0x28440f, edi + 0x20, eax));
            CK(st(0x284412, edi + 0x24, ecx));
            f_add(edi, 0x28), edi += 0x28, x();
        }
        CK(ld8(0x284418, ecx, esi + 0x17b8));
        eax = 2, x();
        f_logic8(eax & ecx), x();  // test al, cl
        x();                       // jne
        if (!(ecx & 2)) {
            uint32_t m;
            CK(cmpmi(0x284427, 0x29309c, eax, m));
            x();  // jne
            if (m == 2) return stop(0x28442f);  // the z-scale path (x87 products): not modelled
            CK(ld(0x284464, eax, esi + 0x50c));
            CK(st(0x28446a, esi + 0x17b0, 0));
            CK(st(0x284474, esi + 0x17b4, eax));
        }
        CK(fld32(0x28447a, 0x186, esi + 0x17b4));
        CK(fld32(0x284480, 0x186, esi + 0x17b0));
        x();  // jmp 284570
        CK(fstp32(0x284570, 0x15f, edi + 4));
        CK(st(0x284573, edi, 0x80394));
        eax = edi + 0xc, x();
        CK(fstp32(0x28457c, 0x15f, edi + 8));
        CK(pop(0x28457f, edi));
        CK(pop(0x284580, esi));
        f_add(esp, 0x24), esp += 0x24, x();
        return ret(0x284584, ra, 0);
    }
    bool f287e60(uint32_t ra)  // (handle, index)
    {
        CK(budget_ok(0x287e60));
        CK(ld(0x287e60, eax, esp + 4));
        f_logic32(eax), x();
        CK(push(0x287e66, esi));
        CK(ld(0x287e67, esi, 0x2930f8));
        x();  // je
        if (eax) {
            CK(push(0x287e6f, edi));
            edi = eax - 1, x();
            CK(st(0x287e73, esi + 0x380, eax));
            CK(st(0x287e79, esi + 0x37c, edi));
            CK(orm(0x287e7f, 0x292c58, 0x1070));
            CK(ld(0x287e89, eax, esi));
            uint32_t m;
            CK(cmprm(0x287e8b, eax, esi + 4, m));
            x();  // jb
            if (!(eax < m)) return stop(0x287e90);
            CK(ld(0x287e95, ecx, edi + 4));
            ecx &= 1, f_logic32(ecx), x();
            CK(st(0x287e9b, eax, 0x81e94));
            CK(st(0x287ea1, eax + 4, 6));
            CK(st(0x287ea8, eax + 8, ecx));
            edx = eax + 0xc, x();
            ecx = esi, x();
            CK(call(0x287eb0, 0x287eb5));
            CKT(8, f2843a0(0x287eb5));
            CK(st(0x287eb5, esi, eax));
            CK(pop(0x287eb7, edi));
        }
        CK(ld(0x287eb8, eax, esi));
        uint32_t m;
        CK(cmprm(0x287eba, eax, esi + 4, m));
        x();  // jb
        if (!(eax < m)) return stop(0x287ebf);
        CK(ld(0x287ec4, ecx, esp + 0xc));
        CK(st(0x287ec8, eax, 0x41ea0));
        CK(st(0x287ece, eax + 4, ecx));
        f_add(eax, 8), eax += 8, x();
        CK(st(0x287ed4, esi, eax));
        CK(st(0x287ed6, esi + 0x384, ecx));
        CK(pop(0x287edc, esi));
        return ret(0x287edd, ra, 8);
    }
    bool f288040(uint32_t ra)  // fastcall (device): the constants header and the TRANSFORM_CONSTANT block
    {
        CK(budget_ok(0x288040));
        CK(push(0x288040, esi));
        esi = ecx, x();
        CK(ld(0x288043, eax, esi + 0x37c));
        bool t;
        CK(testm8(0x288049, eax + 4, 2, t));
        x();  // je
        if (!t) {
            CK(pop(0x28812d, esi));
            return ret(0x28812e, ra, 0);
        }
        CK(ld(0x288053, eax, 0x292fd4));
        CK(push(0x288058, ebx));
        ebx = 0, f_logic32(0), x();
        f_sub(eax, ebx), x();
        CK(push(0x28805d, ebp));
        CK(push(0x28805e, edi));
        x();  // jne
        if (!eax) {
            ebp = 0x291220, x();
            x();  // jmp 28807f
            edi = 0x30, x();
        } else {
            bool t2;
            CK(testm8(0x288068, esi + 8, 2, t2));
            x();  // je
            if (t2) {
                edi = 0x2c, x();
                ebp = 0x291170, x();
                x();  // jmp 288084
            } else {
                ebp = 0x2910b0, x();
                edi = 0x30, x();
            }
        }
        ecx = edi + 0x1e, x();
        CK(push(0x288087, ecx));
        CK(call(0x288088, 0x28808d));
        CK(f289890(0x28808d));
        CK(st(0x28808d, eax, 0x41ea4));
        CK(st(0x288093, eax + 4, ebx));
        CK(st(0x288096, eax + 8, 0x200b80));
        uint32_t m;
        CK(cmpmi(0x28809d, 0x29309c, 2, m));
        x();  // jne
        if (m == 2) return stop(0x2880a6);  // the z-scale product: not modelled
        CK(fld32(0x2880b4, 0x105, 0x2c80a0));
        CK(ld(0x2880ba, edx, esi + 0x518));
        CK(st(0x2880c0, eax + 0xc, edx));
        CK(ld(0x2880c3, ecx, esi + 0x51c));
        CK(st(0x2880c9, eax + 0x10, ecx));
        CK(ld(0x2880cc, edx, esi + 0x50c));
        CK(fstp32(0x2880d2, 0x158, eax + 0x18));
        CK(fld32(0x2880d5, 0x105, 0x2c7b70));
        CK(st(0x2880db, eax + 0x14, edx));
        CK(ld(0x2880de, ecx, esi + 8));
        f_logic8(ecx >> 8), x();  // test ch, ch
        x();                      // jns
        if (ecx & 0x8000) {
            uint32_t h;
            CK(cmpmi(0x2880e5, 0x2930c0, ebx, h));
            x();  // je
            if (h) {
                CK(fstp_st0(0x2880ed));
                CK(fld32(0x2880ef, 0x105, 0x2c7bc8));
            }
        }
        CK(fld32(0x2880f5, 0x186, esi + 0xaa8));
        CK(push(0x2880fb, edi));
        CK(fsub01(0x2880fc));
        CK(push(0x2880fe, ebp));
        f_add(eax, 0x34), eax += 0x34, x();
        CK(push(0x288102, eax));
        CK(fstp32(0x288103, 0x158, eax - 0x18));
        CK(fld32(0x288106, 0x186, esi + 0xaac));
        CK(st(0x28810c, eax - 0x10, ebx));
        CK(fsub01(0x28810f));
        CK(st(0x288111, eax - 0xc, ebx));
        CK(fstp32(0x288114, 0x158, eax - 0x14));
        CK(st(0x288117, eax - 8, 0x41e9c));
        CK(st(0x28811e, eax - 4, ebx));
        CK(fstp_st0(0x288121));
        CK(call(0x288123, 0x288128));
        CKT(7, f287810(0x288128));
        CK(pop(0x288128, edi));
        CK(pop(0x288129, ebp));
        CK(st(0x28812a, esi, eax));
        CK(pop(0x28812c, ebx));
        CK(pop(0x28812d, esi));
        return ret(0x28812e, ra, 0);
    }
    bool f288130()  // D3DDevice_SetVertexShader(handle), stdcall
    {
        CK(push(0x288130, ecx));
        CK(push(0x288131, ebx));
        CK(ld(0x288132, ebx, esp + 0xc));
        f_logic8(ebx & 1), x();
        CK(push(0x288139, ebp));
        CK(push(0x28813a, esi));
        CK(ld(0x28813b, esi, 0x2930f8));
        CK(ld(0x288141, eax, esi + 0x37c));
        CK(ld(0x288147, ecx, eax + 4));
        CK(ld(0x28814a, ebp, eax + 0x10));
        CK(push(0x28814d, edi));
        CK(st(0x28814e, esp + 0x10, ecx));
        x();  // je
        if (ebx & 1) {
            edi = ebx - 1, x();
            x();  // jmp 288165
        } else {
            CK(push(0x288159, ebx));
            edi = 0x295320, x();
            CK(push(0x28815f, edi));
            CK(call(0x288160, 0x288165));
            CKT(5, f287620(0x288165));
        }
        CK(ld(0x288165, ecx, 0x292c58));
        ecx |= 0x70, f_logic32(ecx), x();
        CK(st(0x28816e, 0x292c58, ecx));
        uint32_t m;
        CK(cmprm(0x288174, ebp, edi + 0x10, m));
        x();  // je
        if (ebp != m) {
            eax = ecx, x();
            eax |= 0x400, f_logic32(eax), x();
            CK(st(0x288180, 0x292c58, eax));
        }
        CK(ld(0x288185, edx, esp + 0x10));
        CK(cmprm(0x288189, edx, edi + 4, m));
        x();  // je
        if (edx != m) CK(orm(0x28818e, 0x292c58, 0x1600));
        CK(st(0x288198, esi + 0x37c, edi));
        CK(st(0x28819e, esi + 0x380, ebx));
        CK(ld8(0x2881a4, eax, edi + 4));
        ebp = 0, f_logic32(0), x();
        f_logic8(eax & 0x10), x();
        x();  // je
        if (eax & 0x10) {
            CK(push(0x2881ad, ebp));
            CK(push(0x2881ae, ebx));
            CK(call(0x2881af, 0x2881b4));
            CKT(6, f287e00(0x2881b4));
            CK(push(0x2881b4, ebp));
            CK(push(0x2881b5, ebx));
            CK(call(0x2881b6, 0x2881bb));
            CK(f287e60(0x2881bb));
            CK(pop(0x2881bb, edi));
            CK(pop(0x2881bc, esi));
            CK(pop(0x2881bd, ebp));
            CK(pop(0x2881be, ebx));
            CK(pop(0x2881bf, ecx));
            return leave(0x2881c0);
        }
        CK(ld(0x2881c3, eax, esi));
        CK(cmprm(0x2881c5, eax, esi + 4, m));
        CK(st(0x2881c8, esi + 0x384, ebp));
        x();  // jb
        if (!(eax < m)) return stop(0x2881d0);
        CK(ld(0x2881d5, edx, edi + 4));
        ecx = 0xffffffffu, f_logic32(ecx), x();
        f_logic8((edx >> 8) & 4), x();
        x();  // jne
        if (!(edx & 0x400)) {
            CK(st(0x2881e0, eax, 0x4194c));
            CK(st(0x2881e6, eax + 4, ecx));
            f_add(eax, 8), eax += 8, x();
        }
        CK(ld(0x2881ec, edx, edi + 4));
        f_logic8((edx >> 8) & 8), x();
        x();  // jne
        if (!(edx & 0x800)) {
            CK(st(0x2881f4, eax, 0x41950));
            CK(st(0x2881fa, eax + 4, ebp));
            f_add(eax, 8), eax += 8, x();
        }
        CK(ld(0x288200, edx, edi + 4));
        f_logic8((edx >> 8) & 0x10), x();
        x();  // jne
        if (!(edx & 0x1000)) {
            CK(st(0x288208, eax, 0x4195c));
            CK(st(0x28820e, eax + 4, ecx));
            f_add(eax, 8), eax += 8, x();
        }
        CK(ld(0x288214, ecx, edi + 4));
        f_logic8((ecx >> 8) & 0x20), x();
        x();  // jne
        if (!(ecx & 0x2000)) {
            CK(st(0x28821c, eax, 0x41960));
            CK(st(0x288222, eax + 4, ebp));
            f_add(eax, 8), eax += 8, x();
        }
        bool t;
        CK(testm8(0x288228, edi + 4, 2, t));
        ecx = esi, x();
        x();  // je
        if (t) {
            CK(st(0x288230, eax, 0x41ea0));
            CK(st(0x288236, eax + 4, ebp));
            CK(st(0x288239, eax + 8, 0x81e94));
            CK(st(0x288240, eax + 0xc, 6));
            edx = eax + 0x14, x();
            CK(st(0x28824a, eax + 0x10, ebp));
            CK(call(0x28824d, 0x288252));
            CKT(8, f2843a0(0x288252));
            ecx = esi, x();
            CK(st(0x288254, esi, eax));
            CK(call(0x288256, 0x28825b));
            CKT(9, f288040(0x28825b));
            CK(pop(0x28825b, edi));
            CK(pop(0x28825c, esi));
            CK(pop(0x28825d, ebp));
            CK(pop(0x28825e, ebx));
            CK(pop(0x28825f, ecx));
            return leave(0x288260);
        }
        CK(st(0x288263, eax, 0x41e94));
        edx = eax + 8, x();
        CK(st(0x28826c, eax + 4, 4));
        CK(call(0x288273, 0x288278));
        CKT(8, f2843a0(0x288278));
        CK(pop(0x288278, edi));
        CK(st(0x288279, esi, eax));
        CK(pop(0x28827b, esi));
        CK(pop(0x28827c, ebp));
        CK(pop(0x28827d, ebx));
        CK(pop(0x28827e, ecx));
        return leave(0x28827f);
    }
    bool leave(uint32_t ip)  // the final ret 4 to the game's caller
    {
        if (!rok(esp, 4)) return stop(ip);
        const uint32_t to = L(esp);
        esp += 8;
        n++;
        exit_eip = to;
        return true;
    }
};
#undef CK
// fix 2: flattened (every SetVs member inlined, nothing takes its address), so its fields live in registers
__attribute__((flatten)) static uint32_t mvsetvs_body(Cpu &c, uint32_t budget)
{
    g_setvs_calls++;
    if (budget < 1200) { g_setvs_low++; if (budget < 320) return 0; }  // (routine entries and loop heads check for 300 more)
    // RAM as one flat block at guest 0 (the self-check runs natives on a copy: take the base from translate)
    const uint8_t *g = c.mem->translate(0x2930f8, 4), *sp = c.mem->translate(c.r[ESP] & 0x7FFFFFFFu, 4);
    if (c.mem->code_size < 0x300000 || !g || !sp || sp != g - 0x2930f8 + (c.r[ESP] & 0x7FFFFFFFu)) return 0;
    const uint32_t t0 = setvs_tb();
    double svbuf[8];
    SetVs s(c, const_cast<uint8_t *>(g) - 0x2930f8, budget, svbuf);
    const uint32_t D = ld32(g);
    if (D) s.window(0, ld32(s.R + (D & 0x7FFFFFFFu)), 0x1000);  // the push buffer from put
    s.window(1, c.r[ESP] - 0x200, 0x208);                       // the stack frames of the tree
    s.window(2, D, 0x1900);                                     // the device (shadow tables included)
    s.window(3, 0x291000, 0x5000);                              // D3D globals, slot tables, the FVF shader object
    const uint32_t t1 = setvs_tb();
    s.f288130();  // done (eip = the caller) or stopped (eip = the next guest instruction); s.n counts either way
    g_setvs_tb[1] += t1 - t0, g_setvs_tb[2] += setvs_tb() - t1, g_setvs_tb[4] += s.n;
    s.sync();
    c.eip = s.exit_eip;
    if (s.stopped) setvs_note_stop(s.exit_eip);
    return s.n;
}
uint32_t native_mvsetvs(Cpu &c, uint32_t budget)
{
    const uint32_t t0 = setvs_tb();
    const uint32_t n = mvsetvs_body(c, budget);
    g_setvs_tb[0] += setvs_tb() - t0;
    return n;
}

#if !OLIVE_RELEASE  // release builds: no report lines (TitleProfile::report stays null)
// the SETVS lines (cumulative): calls and early stops by guest address, the time by phase and by callee
void setvs_report(void (*log)(const char *line), uint32_t tb_per_ms)
{
    char sb[200];
    int sk = snprintf(sb, sizeof sb, "[olive] SETVS calls %u, budget < 1200 %u, stopped %u:", g_setvs_calls, g_setvs_low, g_setvs_stops);
    for (int i = 0; i < 8 && g_setvs_stop_n[i]; i++)
        sk += snprintf(sb + sk, sizeof sb - sk, " %06x/%u", g_setvs_stop_ip[i], g_setvs_stop_n[i]);
    log(sb);
    const uint64_t *tb = g_setvs_tb;
    char tl[300];
    snprintf(tl, sizeof tl, "[olive] SETVS time ms (cumulative): h_native %llu, setup %llu, body %llu (viewport %llu); guest insns %llu",
             (unsigned long long)(tb[0] / tb_per_ms), (unsigned long long)(tb[1] / tb_per_ms), (unsigned long long)(tb[2] / tb_per_ms),
             (unsigned long long)(tb[3] / tb_per_ms), (unsigned long long)tb[4]);
    log(tl);
    snprintf(tl, sizeof tl, "[olive] SETVS callee ms (inclusive): fvf 287620 %llu, upload 287e00 %llu, consts 287810 %llu, view 2843a0 %llu, cblock 288040 %llu",
             (unsigned long long)(tb[5] / tb_per_ms), (unsigned long long)(tb[6] / tb_per_ms), (unsigned long long)(tb[7] / tb_per_ms),
             (unsigned long long)(tb[8] / tb_per_ms), (unsigned long long)(tb[9] / tb_per_ms));
    log(tl);
}
#endif

}  // namespace mvc2
}  // namespace titles
}  // namespace x86
