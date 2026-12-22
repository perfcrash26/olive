// Halo's own natives (groups halo and halo.setrs): the sorted-array scan, SetRenderState, the matrix multiply, the
// frustum loop and the masked vertex copy. Each one is exact (or refuses) as native_api.h asks. The natives table at
// the end lists them with the library natives of this build (XDK, MSVC C runtime); profile.cpp installs it.
#include "hle/native_util.h"
#include "hle/xdk.h"
#include "hle/crt.h"
#include "titles/halo/halo.h"
#include "common/index_ring.h"

#include <cmath>

namespace x86 {
namespace titles {
namespace halo {
using namespace x86::jit;
using namespace x86::hle;

// ---- Halo natives batch (review 8, scratch/olive-hn): integer routines at the top of Halo's core-1 profile
// 0x54132: a sorted-array scan, 6 instructions a pass over two JIT blocks (kit X: 2.2 % of core 1):
//   54132 mov esi,[esp+0x14]; add ebx,4; cmp ebx,esi; jae 54141 / 5413d cmp [ebx],ecx; jl 54132
// Runs whole passes from the head; leaves at 0x54141 (either exit) or at the head (budget, unreadable element) with
// the registers and the lazy record of the last compare as the guest leaves them
const uint32_t g_hsearch_tree[1][3] = {{0x54132, 0x54141, 0xe6632979u}};  // the loop (checked at compile: NativeDesc::tree)
uint32_t native_hsearch(Cpu &c, uint32_t budget)
{
    constexpr uint32_t PASS = 6, HEAD = 0x54132, EXIT = 0x54141;
    Memory &m = *c.mem;
    const uint8_t *E = m.translate(c.r[ESP] + 0x14, 4);
    if (!E || watched(m, E, 4)) return 0;  // (the loop stores nothing: the end cell cannot change while it runs)
    const uint32_t end = ld32(E);
    const uint32_t ecx = c.r[ECX];
    uint32_t ebx = c.r[EBX], done = 0, fa = 0, fb = 0;
    bool exited = false;
    while (budget - done >= PASS) {
        const uint32_t nb = ebx + 4;
        if (nb >= end) { ebx = nb, fa = nb, fb = end, done += 4, exited = true; break; }  // jae taken
        const uint8_t *p = m.translate(nb, 4);
        if (!p) break;  // the guest code takes this pass (its slow path)
        const uint32_t v = ld32(p);
        ebx = nb, fa = v, fb = ecx, done += PASS;
        if ((int32_t)v >= (int32_t)ecx) { exited = true; break; }  // jl not taken
    }
    if (!done) return 0;
    c.r[EBX] = ebx, c.r[ESI] = end;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = fa, c.lf_b = fb, c.lf_r = fa - fb;  // the last cmp
    c.eip = exited ? EXIT : HEAD;
    return done;
}

// 0x1820f0: D3D SetRenderState-style (stdcall state, value; state < 0x52 path): the method from a table, then the
// two-word push-buffer write 0x1820a0 (put += 8 unless the limit is hit: refused, the guest makes space), then the
// shadow cell; 21 instructions with a call and two rets. Loads / stores in the guest's order, pushes included
uint32_t native_hsetrs(Cpu &c, uint32_t budget)
{
    if (budget < 21) return 0;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, 0x1820f0, 0x182119 - 0x1820f0, 0xdb3aa24eu) || !loop_bytes_ok(m, 0x1820a0, 0x1820bc - 0x1820a0, 0x28cb89f2u)) return 0;
    const uint32_t sp = c.r[ESP];
    uint8_t *S = m.translate(sp - 12, 24);  // [esp0-12, esp0+12): the three pushes, ret, state, value
    uint8_t *G = m.translate(0x18f800, 8);  // put, limit
    if (!S || !G || watched(m, S, 24) || watched(m, G, 8)) return 0;
    const uint32_t state = ld32(S + 16);
    if ((int32_t)state >= 0x52) return 0;
    const uint8_t *T = m.translate(0x1f08c8 + state * 4, 4);
    uint8_t *H = m.translate(0x18f380 + state * 4, 4);
    const uint32_t put = ld32(G) + 8, lim = ld32(G + 4);
    if (!T || !H || put >= lim) return 0;
    uint8_t *P = m.translate(put - 8, 8);
    if (!P || watched(m, P, 8) || watched(m, H, 4)) return 0;
    // the guest's order: push esi, load state, load the method, push edi, load value, call (push), put / limit,
    // put store, the pair, the shadow, pop edi, pop esi, ret 8
    const uint32_t esi0 = c.r[ESI], edi0 = c.r[EDI];
    st32(S + 8, esi0);
    const uint32_t meth = ld32(T);
    st32(S + 4, edi0);
    const uint32_t value = ld32(S + 20);
    st32(S, 0x18210d);
    st32(G, put);
    st32(P, meth), st32(P + 4, value);
    st32(H, value);
    c.r[EDI] = ld32(S + 4), c.r[ESI] = ld32(S + 8);
    c.eip = ld32(S + 12);
    c.r[EAX] = put, c.r[ECX] = meth, c.r[EDX] = value;
    c.r[ESP] = sp + 12;
    c.lf_kind = LF_SUB << 2 | 2, c.lf_a = put, c.lf_b = lim, c.lf_r = put - lim;  // cmp eax, [limit] (jae not taken)
    return 21;
}

// 0xb5b40: Halo's real_matrix4x3 multiply (stdcall a, b, out; 13 floats each: scale, 3 rotation rows, position),
// 89 instructions: the rows in SSE (movss / movhps loads, shufps broadcasts, mulps / addps, no FMA), then the scale
// with x87 (fld [a] / fmul [b] / fstp [out]). Every XMM lane is computed as the guest computes it (fp-contract off,
// MXCSR.PE from FPSCR.XX); inputs zero or 2^-30 <= |x| < 2^31 keep every product and sum normal and finite (no
// denormal / overflow / NaN rules to match). The x87 tail: the slot below TOP must be empty, RC nearest, exceptions
// masked; C1 / PE / FOP / FIP / FDP / the physical register as the interpreter leaves them
const uint32_t g_hmat_tree[1][3] = {{0xb5b40, 0xb5c93, 0x1baea29cu}};  // the routine (checked at compile: NativeDesc::tree)
__attribute__((optimize("fp-contract=off"))) uint32_t native_hmat(Cpu &c, uint32_t budget)
{
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c, (void)budget;
    return 0;  // host builds: the flags need the PowerPC FPSCR
#else
    if (budget < 89 || (c.mxcsr & 0xFFC0) != 0x1F80) return 0;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0C3F) != 0x003F) return 0;  // round to nearest, every exception masked
    const unsigned pc = (f.cw >> 8) & 3;
    const unsigned slot = (f.top - 1) & 7;
    if (pc == 1 || !((f.empty >> slot) & 1)) return 0;  // reserved PC; fld would overflow the stack
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    uint8_t *S = m.translate(sp - 16, 32);  // the 4 locals, then ret, a, b, out
    if (!S || watched(m, S, 32)) return 0;
    const uint32_t ret = ld32(S + 16), pa = ld32(S + 20), pb = ld32(S + 24), po = ld32(S + 28);
    const uint8_t *A = m.translate(pa, 52), *B = m.translate(pb, 52);
    uint8_t *O = m.translate(po, 52);
    if (!A || !B || !O || watched(m, O, 52)) return 0;
    // out may be a or b exactly (in-place multiply): every load of a / b reads an element the guest has not stored
    // yet (b[9] after out[1..3], a / b[10..12] after out[1..9], a[0] / b[0] before out[0]). Partial overlaps: refused
    if ((po != pa && overlaps(po, 52, pa, 52)) || (po != pb && overlaps(po, 52, pb, 52)) || overlaps(po, 52, sp - 16, 32)) return 0;
    float a[13], b[13];
    for (int i = 0; i < 13; i++) {
        const uint32_t x = ld32(A + 4 * i), y = ld32(B + 4 * i);
        const uint32_t ex = (x >> 23) & 0xFF, ey = (y >> 23) & 0xFF;
        if (((x & 0x7FFFFFFF) && (ex < 97 || ex > 157)) || ((y & 0x7FFFFFFF) && (ey < 97 || ey > 157))) return 0;
        a[i] = f32(x), b[i] = f32(y);
    }
    // the x87 scale first (its own FPSCR reading: FI = inexact, FR = rounded up in magnitude)
    double fs0;
    __asm__ volatile("mtfsb0 6" : : "r"(a), "r"(b) : "memory");
    float sc[1];
    sc[0] = a[0] * b[0];
    __asm__ volatile("mffs %0" : "=f"(fs0) : "r"(sc) : "memory");
    uint64_t q0;
    memcpy(&q0, &fs0, 8);
    // C1 (rounded up in magnitude) from the exact product (two floats: exact in a double), not FPSCR.FR (qemu-ppc does not
    // set FR, so the offline routine check could not see it)
    const bool sc_inexact = ((uint32_t)(q0 >> 17) & 1) != 0, sc_up = std::fabs((double)sc[0]) > std::fabs((double)a[0] * (double)b[0]);
    // the SSE rows, lane by lane in the guest's instruction order
    struct X { float l[4]; };
    X x[8];
    auto ldss = [&](int r, float v) { x[r] = X{{v, 0.0f, 0.0f, 0.0f}}; };
    auto ldhps = [&](int r, float v2, float v3) { x[r].l[2] = v2, x[r].l[3] = v3; };
    auto shuf = [&](int r, unsigned imm) { const X s = x[r]; x[r] = X{{s.l[imm & 3], s.l[(imm >> 2) & 3], s.l[(imm >> 4) & 3], s.l[(imm >> 6) & 3]}}; };
    auto mul = [&](int d, int s) { for (int l = 0; l < 4; l++) x[d].l[l] = x[d].l[l] * x[s].l[l]; };
    auto add = [&](int d, int s) { for (int l = 0; l < 4; l++) x[d].l[l] = x[d].l[l] + x[s].l[l]; };
    float o[13];
    // ecx = a + 4 ([ecx + n] = a[1 + n / 4]), edx = b + 4, eax = out + 4
    __asm__ volatile("mtfsb0 6" : : "r"(x), "r"(a), "r"(b) : "memory");
    ldss(2, a[9]), ldhps(2, a[7], a[8]);
    ldss(3, b[1]);
    ldss(4, b[2]);
    ldss(0, a[1]), ldhps(0, a[2], a[3]);
    shuf(2, 0x36), shuf(3, 0x00);
    ldss(1, a[4]), ldhps(1, a[5], a[6]);
    shuf(4, 0x00);
    mul(3, 0);
    ldss(5, b[3]);
    ldss(6, b[4]);
    mul(4, 1);
    shuf(5, 0x00);
    mul(5, 2);
    shuf(6, 0x00);
    mul(6, 0);
    add(3, 4);
    ldss(7, b[5]);
    ldss(4, b[8]);
    shuf(7, 0x00);
    add(3, 5);
    mul(7, 1);
    shuf(4, 0x00);
    ldss(5, b[6]);
    shuf(5, 0x00);
    mul(4, 1);
    mul(5, 2);
    add(6, 7);
    ldss(7, b[7]);
    o[1] = x[3].l[0], o[2] = x[3].l[2], o[3] = x[3].l[3];
    add(6, 5);
    shuf(7, 0x00);
    ldss(5, b[9]);
    mul(7, 0);
    shuf(5, 0x00);
    o[4] = x[6].l[0];
    mul(5, 2);
    add(7, 4);
    o[5] = x[6].l[2], o[6] = x[6].l[3];
    add(7, 5);
    shuf(7, 0x8f);
    o[7] = x[7].l[2], o[8] = x[7].l[3];
    o[9] = x[7].l[0];
    ldss(3, b[10]);
    ldss(4, b[11]);
    ldss(5, b[12]);
    shuf(3, 0x00), shuf(4, 0x00), shuf(5, 0x00);
    mul(3, 0);
    mul(4, 1);
    mul(5, 2);
    ldss(6, a[10]);
    add(3, 4);
    ldhps(6, a[11], a[12]);
    add(3, 5);
    ldss(5, a[0]);
    shuf(5, 0x00);
    mul(3, 5);
    add(3, 6);
    o[10] = x[3].l[0], o[11] = x[3].l[2], o[12] = x[3].l[3];
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(x), "r"(o) : "memory");
    uint64_t q;
    memcpy(&q, &fs, 8);
    const bool sse_inexact = ((uint32_t)(q >> 25) & 1) != 0;  // FPSCR.XX
    o[0] = sc[0];
    // stores: the locals, the result, the x87 / SSE state, the registers
    st32(S + 0, pa), st32(S + 4, po + 4), st32(S + 8, pb + 4), st32(S + 12, pa + 4);
    for (int i = 0; i < 13; i++) st32(O + 4 * i, f32b(o[i]));
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++) c.xmm[r][l] = f32b(x[r].l[l]);
    c.approx_xmm = 0;
    if (sse_inexact) c.mxcsr |= 0x20;  // PE
    F80 st;
    if (!f80_of(pc == 0 ? (double)sc[0] : (double)a[0] * (double)b[0], st)) return 0;  // (cannot fail: normal or zero)
    f.st[slot] = st;  // fld / fmul leave the product in the register; fstp pops it (tag empty, TOP back)
    if (sc_inexact) f.sw |= 0x20;  // PE: fmul (PC 24) or fstp (PC 53 / 64) rounded
    const bool c1 = pc == 0 ? false : sc_up;  // the fstp's C1: rounded up in magnitude (PC 24: exact, 0)
    f.sw = (uint16_t)((f.sw & ~0x200) | (c1 ? 0x200 : 0));
    f.fop = 0x119, f.fip = 0xb5c8b, f.fcs = c.sel[CS], f.fdp = po, f.fds = c.sel[DS];  // fstp dword [ecx]
    c.r[EAX] = pb, c.r[ECX] = po, c.r[EDX] = pa;
    c.r[ESP] = sp + 16;
    c.lf_kind = LF_ADD << 2 | 2, c.lf_a = sp - 16, c.lf_b = 0x10, c.lf_r = sp;  // add esp, 0x10
    c.eip = ret;
    return 89;
#endif
}

// 0x5c3f2: Halo's box-corner / frustum-plane loop (kit X: the 0x5c36b routine 2.7 % of core 1): per corner (x, y, z
// at edx - 4 / edx / edx + 4, edx += 12, the count in [esp + 0xc]) four plane tests in x87, each three products, two
// adds and a subtract, then fcomp against [0x1f0a68], fnstsw ax / test ah, 0x41 and an outcode bit (1, 2, 8, 4);
// ebp &= bits, ebx |= bits. 66-70 instructions a corner over ~10 JIT blocks. Exact at PC 53 (x87 rounds like
// double; float products are exact), so only then: RC nearest, exceptions masked, both slots below TOP empty, no
// NaN / infinity / denormal operand (no IE / DE). Leaves at 0x5c4f0 or at the head after whole corners, with the
// x87 registers / status / pointers of the last plane and the lazy record of the last `dec eax` (CF of `add edx`)
const uint32_t g_hfrustum_tree[1][3] = {{0x5c3f2, 0x5c4f0, 0x562ad24fu}};  // the loop (checked at compile: NativeDesc::tree)
__attribute__((optimize("fp-contract=off"))) uint32_t native_hfrustum(Cpu &c, uint32_t budget)
{
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c, (void)budget;
    return 0;  // host builds: PE needs the PowerPC FPSCR
#else
    constexpr uint32_t HEAD = 0x5c3f2, EXIT = 0x5c4f0, MAXPASS = 70;
    Fpu &f = c.fpu;
    if ((f.cw & 0x0F3F) != 0x023F) return 0;  // PC 53, RC nearest, every exception masked
    const unsigned s1 = (f.top - 1) & 7, s2 = (f.top - 2) & 7;
    if (!((f.empty >> s1) & 1) || !((f.empty >> s2) & 1)) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP], pp = c.r[ECX] + 0x78;
    uint8_t *C = m.translate(sp + 0xc, 4);
    const uint8_t *P = m.translate(pp, 64), *K = m.translate(0x1f0a68, 4);
    if (!C || !P || !K || watched(m, C, 4) || overlaps(sp + 0xc, 4, pp, 64)) return 0;
    auto okf = [](uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return e != 0xFF && (e != 0 || !(b & 0x7FFFFF)); };
    double p[16];
    for (int i = 0; i < 16; i++) {
        const uint32_t b = ld32(P + 4 * i);
        if (!okf(b)) return 0;
        p[i] = (double)f32(b);
    }
    const uint32_t kb = ld32(K);
    if (!okf(kb)) return 0;
    const double k = (double)f32(kb);
    uint32_t edx = c.r[EDX], esi = c.r[ESI], ebp = c.r[EBP], ebx = c.r[EBX], eax = c.r[EAX];
    uint32_t done = 0, edx_before = 0;
    bool exited = false;
    double t4 = 0, last = 0;
    __asm__ volatile("mtfsb0 6" : : "r"(p) : "memory");
    while (budget - done >= MAXPASS) {
        if (overlaps(sp + 0xc, 4, edx - 4, 12)) break;
        const uint8_t *V = m.translate(edx - 4, 12);
        if (!V) break;
        const uint32_t xb = ld32(V), yb = ld32(V + 4), zb = ld32(V + 8);
        if (!okf(xb) || !okf(yb) || !okf(zb)) break;  // the guest code runs this corner
        const double x = (double)f32(xb), y = (double)f32(yb), z = (double)f32(zb);
        // each plane in the guest's operation order (products exact; each add / sub rounds to double)
        const double t1 = ((x * p[0] + y * p[1]) + p[2] * z) - p[3];
        const double t2 = ((p[4] * x + p[6] * z) + y * p[5]) - p[7];
        const double t3 = ((p[10] * z + y * p[9]) + p[8] * x) - p[11];
        const double pr = p[12] * x;
        t4 = ((p[14] * z + y * p[13]) + pr) - p[15];
        last = pr;
        const bool b1 = t1 > k, b2 = t2 > k, b3 = t3 > k, b4 = t4 > k;
        const uint32_t bits = (b1 ? 1u : 0u) | (b2 ? 2u : 0u) | (b3 ? 8u : 0u) | (b4 ? 4u : 0u);
        esi = bits, ebp &= bits, ebx |= bits;
        edx_before = edx, edx += 0xc;
        eax = ld32(C) - 1;
        st32(C, eax);
        done += 62 + (b1 ? 2 : 1) + (b2 ? 2 : 1) + (b3 ? 2 : 1) + (b4 ? 2 : 1);
        if (!eax) { exited = true; break; }
    }
    if (!done) return 0;
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(p) : "memory");  // every add feeds the outcode bits: none is dead
    uint64_t q;
    memcpy(&q, &fs, 8);
    if ((uint32_t)(q >> 25) & 1) f.sw |= 0x20;  // PE: some add / subtract rounded (FPSCR.XX)
    c.r[EDX] = edx, c.r[ESI] = esi, c.r[EBP] = ebp, c.r[EBX] = ebx, c.r[EAX] = eax;
    // the x87 state of the last plane: st(T-1) = its difference, st(T-2) = its last product, both popped
    F80 a1, a2;
    if (!f80_of(t4, a1) || !f80_of(last, a2)) return 0;
    f.st[s1] = a1, f.st[s2] = a2;
    const uint16_t cc = t4 == k ? 0x4000 : t4 < k ? 0x100 : 0;  // C3 equal, C0 less (C2 0: no NaN), C1 0 (fcomp)
    f.sw = (uint16_t)((f.sw & ~(0x4000 | 0x400 | 0x200 | 0x100)) | cc);
    f.fop = 0x01d, f.fip = 0x5c4c2, f.fcs = c.sel[CS], f.fdp = 0x1f0a68, f.fds = c.sel[DS];  // fcomp dword [0x1f0a68]
    materialize(c);  // CF from `add edx, 0xc`, the rest from `dec eax`
    if ((uint32_t)(edx_before + 0xc) < edx_before) c.eflags |= F_CF;
    else c.eflags &= ~F_CF;
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = eax + 1, c.lf_b = 0, c.lf_r = eax;
    c.eip = exited ? EXIT : HEAD;
    return done;
#endif
}

// 0x53ed0: Halo's masked 6-byte vertex copy (kit X: 1.2 % of core 1). Per pass: G = [0x39be58]; edx >= [G + 0xf8]
// (signed) leaves at 0x53f36; if [mask] (mask = [esp + 0x1c]) has bit cl: [ebp] = edx, three words from
// [G + 0xfc] + esi to [esp + 0x20] + di * 6, ebp += 4, edi++; then [esp + 0x18] += 1 (ecx), edx++, esi += 6 and
// `cmp cx, 0x20; jl` back (else jmp 0x53f36). 15 / 30 instructions a pass over 3-4 JIT blocks. Loads / stores in
// the guest's order each pass (nothing cached but host pointers of fixed addresses); a store to a page with JIT
// code stops at the pass boundary, a watched page is written and reported (as the compiled store path)
uint32_t native_hvcopy(Cpu &c, uint32_t budget)
{
    constexpr uint32_t HEAD = 0x53ed0, EXIT = 0x53f36;
    Memory &m = *c.mem;
    if (!loop_bytes_ok(m, HEAD, 0x53f33 - HEAD, 0x223e9322u)) return 0;
    const uint32_t sp = c.r[ESP];
    uint8_t *Gp = m.translate(0x39be58, 4), *SC = m.translate(sp + 0x18, 12);  // [esp+0x18] count, +0x1c mask ptr, +0x20 base
    if (!Gp || !SC) return 0;
    const int ksc = store_kind(m, SC, 4);
    if (ksc == 1) return 0;
    uint32_t eax = c.r[EAX], ebx = c.r[EBX], ecx = c.r[ECX], edx = c.r[EDX], esi = c.r[ESI], edi = c.r[EDI], ebp = c.r[EBP];
    uint32_t done = 0, fa = 0, fb = 0, fsz = 2;
    bool exited = false;
    while (budget - done >= 31) {
        const uint32_t g = ld32(Gp);
        const uint8_t *L = m.translate(g + 0xf8, 8);  // limit, source base
        if (!L) break;
        const uint32_t lim = ld32(L);
        if ((int32_t)edx >= (int32_t)lim) {  // jge: out
            eax = g, fa = edx, fb = lim, fsz = 2, done += 3, exited = true;
            break;
        }
        const uint32_t bit = 1u << (ecx & 31), mp = ld32(SC + 4);
        const uint8_t *M = m.translate(mp, 4);
        if (!M) break;
        if (ld32(M) & bit) {
            const uint32_t src = ld32(L + 4) + esi, base = ld32(SC + 8);
            const uint32_t dst = base + (uint32_t)(int32_t)(int16_t)edi * 6;
            uint8_t *E = m.translate(ebp, 4), *D = m.translate(dst, 6);
            const uint8_t *S = m.translate(src, 6);
            const int ke = E ? store_kind(m, E, 4) : 1, kd = D ? store_kind(m, D, 6) : 1;
            if (!S || ke == 1 || kd == 1) break;  // this pass in the guest code
            st32(E, edx), stored(m, E, 4, ke);
            const uint16_t v0 = ld16(S);
            st16(D, v0);
            const uint16_t v1 = ld16(S + 2);
            st16(D + 2, v1);
            const uint16_t v2 = ld16(S + 4);
            st16(D + 4, v2), stored(m, D, 6, kd);
            eax = (src & 0xFFFF0000u) | v2, ebx = (base & 0xFFFF0000u) | v1, ecx = dst;
            ebp += 4, edi += 1;
            done += 30;
        } else {
            eax = g, ebx = bit, ecx = mp;
            done += 15;
        }
        ecx = ld32(SC) + 1;
        edx += 1, esi += 6;
        st32(SC, ecx), stored(m, SC, 4, ksc);
        fa = ecx & 0xFFFF, fb = 0x20, fsz = 1;  // cmp cx, 0x20
        if ((int16_t)(ecx & 0xFFFF) >= 0x20) { done += 1, exited = true; break; }  // jl not taken: jmp 0x53f36
    }
    if (!done) return 0;
    c.r[EAX] = eax, c.r[EBX] = ebx, c.r[ECX] = ecx, c.r[EDX] = edx, c.r[ESI] = esi, c.r[EDI] = edi, c.r[EBP] = ebp;
    c.lf_kind = LF_SUB << 2 | fsz, c.lf_a = fa, c.lf_b = fb, c.lf_r = fsz == 1 ? (fa - fb) & 0xFFFF : fa - fb;
    c.eip = exited ? EXIT : HEAD;
    return done;
}
// D2 step 0 (scratch/olive-d2-design.md), TIMING ONLY, marker ibrceil: DrawIndexedVertices (0x1842d0) from the
// return of its SetStateVB call (0x1842f0) on, without the indices: BEGIN(prim) and END(0) only, so the index copy, its
// reserves / MakeSpace calls and the parser's index decode all disappear (wrong frames: the draws have no indices).
// Prices D2's index-by-reference draws against HCEIL1's whole call (-9.8 %). At 0x1842f0: esi = the device, ebp the
// frame ([ebp - 0x14] edi, [ebp - 0x10] esi, [ebp - 0xc] ebx saved; [ebp + 8] prim, + 0xc count, + 0x10 indices).
// Device: [+0] put, [+4] the reserve limit (space while put + 4 n < limit + 0x200), [+0xc] flags (the call sets 0x800,
// clears 0x1800 at its end; with 0x1000 it fences first: refused, as a full ring, the frame or the push words outside
// RAM, or code on those pages). Returns with ret 0xc; charged ~ the copy path's guest instructions (IBR_CHARGE)
const uint32_t g_ibrceil_tree[1][3] = {{0x184300, 0x184538, 0xb4e5b642u}};  // the rest of the call
uint32_t native_ibrceil(Cpu &c, uint32_t budget)
{
    Memory &m = *c.mem;
    const uint32_t dev = c.r[ESI], fb = c.r[EBP] - 0x14;
    uint8_t *D = m.translate(dev, 16), *F = m.translate(fb, 0x28);
    if (!D || !F) return 0;
    const uint32_t put = ld32(D), lim = ld32(D + 4), flags = ld32(D + 0xc), count = ld32(F + 0x20);
    if ((flags & 0x1000) || put + 16 >= lim + 0x200) return 0;
    const uint32_t charge = ibr_charge(count);
    if (charge > budget) return 0;
    uint8_t *P = m.translate(put, 16);
    const int kp = P ? store_kind(m, P, 16) : 1, kd = store_kind(m, D, 16);
    if (kp == 1 || kd == 1) return 0;
    st32(P, 0x417fc), st32(P + 4, ld32(F + 0x1c)), st32(P + 8, 0x417fc), st32(P + 12, 0), stored(m, P, 16, kp);
    const uint32_t f = flags & ~0x1800u;
    st32(D, put + 16), st32(D + 0xc, f), stored(m, D, 16, kd);
    c.r[EDI] = ld32(F), c.r[ESI] = ld32(F + 4), c.r[EBX] = ld32(F + 8), c.r[EBP] = ld32(F + 0x14);
    c.r[EAX] = f, c.r[ESP] = fb + 0x14 + 0x14;  // ret 0xc past the return address
    c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = f, c.lf_b = 0, c.lf_r = f;  // and eax, 0xffffe7ff
    c.eip = ld32(F + 0x18);
    return charge;
}

// D2 step 1 (scratch/olive-d2-design.md), marker ibr, NOT EXACT (the push buffer differs; the GPU gets the same
// draws): DrawIndexedVertices from 0x1842f0 on with its indices by reference: they go into the host index ring
// (common/index_ring.h) and the push buffer gets BEGIN(prim), one K_OLIVE_IDXREF word, END(0) in place of the index
// words (the parser takes the indices back in order). The rest as the guest: flags 0x800 set then 0x1800 cleared, the
// saved registers, ret 0xc, charged the copy path's guest instructions (ibr_charge: virtual time as the guest path's,
// less the MakeSpace calls the index words would have needed). Refuses (the guest code runs) as ibrceil, and when
// there is no ring, the count is 0, the indices are not in RAM or the ring is full
uint32_t native_ibr(Cpu &c, uint32_t budget)
{
    olive::IndexRing *ring = olive::g_index_ring;
    if (!ring) return 0;
    Memory &m = *c.mem;
    const uint32_t dev = c.r[ESI], fb = c.r[EBP] - 0x14;
    uint8_t *D = m.translate(dev, 16), *F = m.translate(fb, 0x28);
    if (!D || !F) return 0;
    const uint32_t put = ld32(D), lim = ld32(D + 4), flags = ld32(D + 0xc), count = ld32(F + 0x20);
    if ((flags & 0x1000) || !count || count > olive::IndexRing::MAX_N || put + 24 >= lim + 0x200) return 0;
    const uint32_t charge = ibr_charge(count);
    if (charge > budget) return 0;
    const uint8_t *I = m.translate(ld32(F + 0x24), 2 * count);
    uint8_t *P = m.translate(put, 24);
    const int kp = P ? store_kind(m, P, 24) : 1, kd = store_kind(m, D, 16);
    if (!I || kp == 1 || kd == 1) return 0;
    const uint32_t w = ring->put(I, count);  // last check: it changes the ring only when it succeeds
    if (!w) return 0;
    st32(P, 0x417fc), st32(P + 4, ld32(F + 0x1c));                      // BEGIN(prim)
    st32(P + 8, 1u << 18 | olive::K_OLIVE_IDXREF), st32(P + 12, w);    // the ring word
    st32(P + 16, 0x417fc), st32(P + 20, 0), stored(m, P, 24, kp);       // END(0)
    const uint32_t f = flags & ~0x1800u;
    st32(D, put + 24), st32(D + 0xc, f), stored(m, D, 16, kd);
    c.r[EDI] = ld32(F), c.r[ESI] = ld32(F + 4), c.r[EBX] = ld32(F + 8), c.r[EBP] = ld32(F + 0x14);
    c.r[EAX] = f, c.r[ESP] = fb + 0x14 + 0x14;  // ret 0xc past the return address
    c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = f, c.lf_b = 0, c.lf_r = f;  // and eax, 0xffffe7ff
    c.eip = ld32(F + 0x18);
    return charge;
}

// ---- the natives table (profile.cpp installs it). Natives in their table order (NATIVE line columns); groups (run key nativeoff=<group> switches one
// off): xgcopy, halo, halo.setrs (off since kit ST2b: -2.9 % / -1.0 % with them off; marker halosetrs), crt (MSVC C
// runtime floor). Bink 1 is found by its code in any XBE (src/hle/bink_detect.cpp; group bink, marker binknative)
const NativeDesc g_halo_natives[] = {
    {"xgcopy64", "xgcopy", 0x184420, {0x0f, 0x18, 0x46, 0x40, 0x0f, 0x18, 0x46, 0x60, 0x0f, 0x6f, 0x06, 0x0f, 0x6f, 0x4e, 0x08, 0x0f}, native_xgcopy64, 0, 12, g_xgcopy64_tree, 1},
    {"hsearch", "halo", 0x054132, {0x8b, 0x74, 0x24, 0x14, 0x83, 0xc3, 0x04, 0x3b, 0xde, 0x73, 0x04, 0x39, 0x0b, 0x7c, 0xf1, 0x66}, native_hsearch, 0, 12, g_hsearch_tree, 1},
    {"hsetrs", "halo.setrs", 0x1820f0, {0x56, 0x8b, 0x74, 0x24, 0x08, 0x83, 0xfe, 0x52, 0x7d, 0x1f, 0x8b, 0x0c, 0xb5, 0xc8, 0x08, 0x1f}, native_hsetrs, NATIVE_DEFAULT_OFF},
    {"hmat", "halo", 0x0b5b40, {0x83, 0xec, 0x10, 0x8b, 0x44, 0x24, 0x14, 0x8b, 0x54, 0x24, 0x18, 0x8d, 0x48, 0x04, 0x89, 0x4c}, native_hmat, 0, 12, g_hmat_tree, 1},
    {"hfrustum", "halo", 0x05c3f2, {0xd9, 0x42, 0xfc, 0xd8, 0x49, 0x78, 0xd9, 0x02, 0xd8, 0x49, 0x7c, 0xde, 0xc1, 0xd9, 0x81, 0x80}, native_hfrustum, 0, 12, g_hfrustum_tree, 1},
    {"hvcopy", "halo.setrs", 0x053ed0, {0xa1, 0x58, 0xbe, 0x39, 0x00, 0x3b, 0x90, 0xf8, 0x00, 0x00, 0x00, 0x7d, 0x59, 0xbb, 0x01, 0x00}, native_hvcopy, NATIVE_DEFAULT_OFF},
    {"ibrceil", "halo.ibrceil", 0x1842f0, {0x8b, 0x46, 0x0c, 0x68, 0x09, 0x02, 0x00, 0x00, 0x0d, 0x00, 0x08, 0x00, 0x00, 0x56, 0x89, 0x46}, native_ibrceil, NATIVE_NOT_EXACT | NATIVE_DEFAULT_OFF, 0, g_ibrceil_tree, 1},
    {"ibr", "halo.ibr", 0x1842f0, {0x8b, 0x46, 0x0c, 0x68, 0x09, 0x02, 0x00, 0x00, 0x0d, 0x00, 0x08, 0x00, 0x00, 0x56, 0x89, 0x46}, native_ibr, NATIVE_NOT_EXACT | NATIVE_DEFAULT_OFF, 0, g_ibrceil_tree, 1},
    {"crt_floor", "crt", 0x19e7b, {0x55, 0x8b, 0xec, 0x51, 0x51, 0x53, 0x56, 0xbe, 0xff, 0xff, 0x00, 0x00, 0x56, 0xff, 0x35, 0x40}, native_crt_floor, 0, 200, g_crt_floor_tree, 3},
};
const size_t g_halo_natives_n = sizeof g_halo_natives / sizeof g_halo_natives[0];

}  // namespace halo
}  // namespace titles
}  // namespace x86
