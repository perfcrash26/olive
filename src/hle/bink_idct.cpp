// Library natives, Bink 1: the two IDCTs (bink_idct.h; group binkidct, marker binkidct). Exact by construction: each
// body (bink_idct_body.inc, bink_idct_put_body.inc, made by tools/bink-idct-gen.py) is the guest function one
// statement an instruction, over the guest's registers and a host copy of its stack frame (the 4 pushes, its 0x12c
// bytes of locals, the return address and the arguments), written back whole; so the registers, the locals it leaves
// below esp, the pixels and the flags (of its last `add esp, 0x12c`) are the guest's. Everything else it touches is
// guest RAM in place, in the guest's order: the coefficients (0x80 bytes), the dequant table row (0x100), the
// prediction (add: 0x40), 8 destination rows of 8 bytes; refused when any of them overlaps the frame (the frame is
// written back last) or is not plain RAM.
#include "hle/native_util.h"
#include "hle/bink_natives.h"
#include "hle/bink_idct.h"

namespace x86 {
namespace hle {
using namespace x86::jit;

namespace {
uint32_t g_tree[2][3], g_tree_put[1][3];  // past the signatures (add: without the tables' address): lo, hi, FNV-1a

// what both IDCTs check before they change anything: the frame [esp0 - 0x13c, esp0 + args), the inputs and the 8
// destination rows (dst + r pitch) plain RAM and apart from the frame; then the charge against the budget
struct Io {
    uint8_t *F = nullptr, *D[9] = {};
    const uint8_t *C = nullptr, *T = nullptr, *P = nullptr;
    int kind[8] = {}, fkind = 0;
};
bool frame(Cpu &c, uint32_t args, Io &io)
{
    const uint32_t esp0 = c.r[ESP];
    if (esp0 < 0x13c || esp0 > 0xFFFFFFFFu - args) return false;
    return (io.F = c.mem->translate(esp0 - 0x13c, 0x13c + args)) != nullptr;
}
uint32_t inputs(Cpu &c, uint32_t args, uint32_t dst, uint32_t pitch, uint32_t c0, uint32_t t0, uint32_t p0, bool pred, uint32_t base,
                uint32_t budget, Io &io)
{
    Memory &m = *c.mem;
    const uint32_t lo = c.r[ESP] - 0x13c, fl = 0x13c + args;
    if (c0 > 0xFFFFFFFFu - 0x80 || t0 > 0xFFFFFFFFu - 0x100 || (pred && p0 > 0xFFFFFFFFu - 0x40)) return 0;
    io.C = m.translate(c0, 0x80), io.T = m.translate(t0, 0x100);
    if (!io.C || !io.T || overlaps(lo, fl, c0, 0x80) || overlaps(lo, fl, t0, 0x100)) return 0;
    if (pred && (!(io.P = m.translate(p0, 0x40)) || overlaps(lo, fl, p0, 0x40))) return 0;
    for (int r = 0; r < 8; r++) {
        const uint32_t g = dst + (uint32_t)r * pitch;
        if (g > 0xFFFFFFFFu - 8 || overlaps(lo, fl, g, 8) || !(io.D[r] = m.translate(g, 8))) return 0;
        if ((io.kind[r] = store_kind(m, io.D[r], 8)) == 1) return 0;
    }
    if ((io.fkind = store_kind(m, io.F, fl)) == 1) return 0;
    // the charge: a column whose rows 1-7 are all zero takes the short path (the coefficients are only read)
    uint32_t charge = base;
    for (int k = 0; k < 8; k++) {
        uint32_t o = 0;
        for (int j = 1; j < 8; j++) o |= ld16(io.C + 2 * k + 16 * j);
        charge += o ? BINK_IDCT_COL : BINK_IDCT_ZERO;
    }
    return charge <= budget ? charge : 0;
}
// the end both share: the frame back, the registers, `add esp, 0x12c`'s flags, the return
void finish(Cpu &c, uint32_t args, uint32_t pop, const uint32_t *S, const uint32_t r[8], Io &io)
{
    const uint32_t esp0 = c.r[ESP], fl = 0x13c + args;
    for (uint32_t i = 0; i < fl / 4; i++) st32(io.F + 4 * i, S[i]);
    for (int i = 0; i < 8; i++)
        if (i != ESP) c.r[i] = r[i];
    c.r[ESP] = esp0 + 4 + pop;
    c.lf_kind = LF_ADD << 2 | 2, c.lf_a = esp0 - 0x12c, c.lf_b = 0x12c, c.lf_r = esp0;
    c.eip = S[0x13c / 4];
    for (int k = 0; k < 8; k++) stored(*c.mem, io.D[k], 8, io.kind[k]);
    stored(*c.mem, io.F, fl, io.fkind);
}
}  // namespace

uint32_t native_bink_idct(Cpu &c, uint32_t budget)
{
    constexpr uint32_t ARGS = 0x18, FRAME = 0x13c + ARGS;
    const BinkBuild &b = bink_build();
    Io io;
    if (!b.idct || budget < BINK_IDCT_BASE + 8 * BINK_IDCT_ZERO || !frame(c, ARGS, io)) return 0;
    const uint8_t *Q = c.mem->translate(b.idct + 0x1d, 4);
    if (!Q) return 0;
    uint8_t *F = io.F;
    const uint32_t dst = ld32(F + 0x140), pitch = ld32(F + 0x144), c0 = ld32(F + 0x148), qi = ld32(F + 0x14c), p0 = ld32(F + 0x150);
    const uint32_t q = ld32(Q), t0 = (qi << 8) + q;
    if (!inputs(c, ARGS, dst, pitch, c0, t0, p0, true, BINK_IDCT_BASE, budget, io)) return 0;
    const uint8_t *C = io.C, *T = io.T, *P = io.P;
    uint8_t *const *D = io.D;
    const uint32_t esp0 = c.r[ESP];
    uint32_t S[FRAME / 4];
    for (uint32_t i = 0; i < FRAME / 4; i++) S[i] = ld32(F + 4 * i);
    uint32_t eax = c.r[EAX], ecx = c.r[ECX], edx = c.r[EDX], ebx = c.r[EBX], ebp = c.r[EBP], esi = c.r[ESI], edi = c.r[EDI];
    uint32_t n = 0;
    bool zf = false;
    int dr = 0;
#include "hle/bink_idct_body.inc"
done:
    const uint32_t r[8] = {eax, ecx, edx, ebx, 0, ebp, esi, edi};
    finish(c, ARGS, 0x14, S, r, io);
    return n;  // == the charge inputs() checked (tests/ppc/binkidct_test.cpp)
}

uint32_t native_bink_idct_put(Cpu &c, uint32_t budget)
{
    constexpr uint32_t ARGS = 0xc, FRAME = 0x13c + ARGS;
    const BinkBuild &b = bink_build();
    Io io;
    if (!b.idct_put || budget < BINK_IDCT_PUT_BASE + 8 * BINK_IDCT_ZERO || !frame(c, ARGS, io)) return 0;
    uint8_t *F = io.F;
    const uint32_t dst = ld32(F + 0x140), pitch = ld32(F + 0x144), c0 = c.r[EAX], t0 = c.r[EDX];
    if (!inputs(c, ARGS, dst, pitch, c0, t0, 0, false, BINK_IDCT_PUT_BASE, budget, io)) return 0;
    const uint8_t *C = io.C, *T = io.T;
    uint8_t *const *D = io.D;
    const uint32_t esp0 = c.r[ESP];
    uint32_t S[FRAME / 4];
    for (uint32_t i = 0; i < FRAME / 4; i++) S[i] = ld32(F + 4 * i);
    uint32_t eax = c.r[EAX], ecx = c.r[ECX], edx = c.r[EDX], ebx = c.r[EBX], ebp = c.r[EBP], esi = c.r[ESI], edi = c.r[EDI];
    uint32_t n = 0;
    bool zf = false;
    int dr = 0;
#include "hle/bink_idct_put_body.inc"
done:
    const uint32_t r[8] = {eax, ecx, edx, ebx, 0, ebp, esi, edi};
    finish(c, ARGS, 0, S, r, io);
    return n;
}

size_t bink_idct_descs(const BinkBuild &b, BinkRead rd, void *ctx, NativeDesc out[2])
{
    size_t n = 0;
    if (b.idct) {
        const uint8_t *p = rd(ctx, b.idct, BINK_IDCT_LEN);
        if (!p) return 0;
        const uint32_t cut[2][2] = {{16, 0x1d}, {0x21, BINK_IDCT_LEN}};
        for (int i = 0; i < 2; i++) {
            uint32_t h = 2166136261u;
            for (uint32_t q = cut[i][0]; q < cut[i][1]; q++) h = (h ^ p[q]) * 16777619u;
            g_tree[i][0] = b.idct + cut[i][0], g_tree[i][1] = b.idct + cut[i][1], g_tree[i][2] = h;
        }
        out[n] = NativeDesc{"bink_idct", "binkidct", b.idct, {}, native_bink_idct, NATIVE_DEFAULT_OFF};
        memcpy(out[n].sig, p, 16);
        out[n].tree = g_tree, out[n].tree_n = 2;
        n++;
    }
    if (b.idct_put) {
        const uint8_t *p = rd(ctx, b.idct_put, BINK_IDCT_PUT_LEN);
        if (!p) return n;
        uint32_t h = 2166136261u;
        for (uint32_t q = 16; q < BINK_IDCT_PUT_LEN; q++) h = (h ^ p[q]) * 16777619u;
        g_tree_put[0][0] = b.idct_put + 16, g_tree_put[0][1] = b.idct_put + BINK_IDCT_PUT_LEN, g_tree_put[0][2] = h;
        out[n] = NativeDesc{"bink_idct_put", "binkidct", b.idct_put, {}, native_bink_idct_put, NATIVE_DEFAULT_OFF};
        memcpy(out[n].sig, p, 16);
        out[n].tree = g_tree_put, out[n].tree_n = 1;
        n++;
    }
    return n;
}

}  // namespace hle
}  // namespace x86
