// Library natives, Direct3D / D3DX of XDK 5028 (matmul4, svsc4, transpose4; src/titles/mvc2) and of another XDK build
// (the 64-byte copy loop; src/titles/halo). The bodies read the library's data at the addresses of the build they were written for (the
// title profiles list them with those builds' entry addresses).
#include "hle/native_util.h"
#include "hle/xdk.h"

#include <cmath>

namespace x86 {
namespace hle {
using namespace x86::jit;

// D3DX-style 4x4 multiply, stdcall (pOut, pM1, pM2), SSE (XDK 5028): row i = ((a0 B0 + a1 B1) + a2 B2) + a3 B3
// second: D3D's own copy, which leaves eax = pM1 and takes 68 instructions
__attribute__((optimize("fp-contract=off"), always_inline)) static inline uint32_t matmul4(Cpu &c, uint32_t budget, bool second)
{
    (void)budget, (void)second;
#if !(defined(__powerpc__) || defined(__PPC__))
    (void)c;
    return 0;  // host builds (PC gates): the inexact flag needs the PowerPC FPSCR; the guest's own code runs
#else
    if (budget < (second ? 68u : 69u)) return 0;  // charged exactly (below): the slice must hold the whole routine
    if ((c.mxcsr & 0xFFC0) != 0x1F80) return 0;  // control bits as the default (round to nearest, masked, no FTZ / DAZ)
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    const uint8_t *s = m.translate(sp, 16);
    if (!s) return 0;
    const uint32_t ret = ld32(s), po = ld32(s + 4), pa = ld32(s + 8), pb = ld32(s + 12);
    if ((po | pa | pb) & 15) return 0;  // movaps would fault
    const uint8_t *A = m.translate(pa, 64), *B = m.translate(pb, 64);
    uint8_t *O = m.translate(po, 64);
    if (!A || !B || !O) return 0;
    if (m.code_pages) {  // the output must not hold JIT code (or a watch): the compiled path handles that
        const uint32_t off = (uint32_t)(O - m.code_base);
        if (off < m.code_size && (m.code_pages[off >> 12] || m.code_pages[(off + 63) >> 12])) return 0;
    }
    // W14: every input zero or 2^-50 <= |x| < 2^51 keeps every product in [2^-100, 2^102) and every sum on the 2^-123
    // grid below 2^105, so no intermediate can overflow, go denormal or turn NaN / infinity: no per-value checks (each
    // was a store + load on the 750). Other inputs: the exact SSE path
    float fa[16], fb[16];
    for (int i = 0; i < 16; i++) {
        const uint32_t x = ld32(A + 4 * i), y = ld32(B + 4 * i);
        const uint32_t ex = (x >> 23) & 0xFF, ey = (y >> 23) & 0xFF;
        if (((x & 0x7FFFFFFF) && (ex < 77 || ex > 177)) || ((y & 0x7FFFFFFF) && (ey < 77 || ey > 177))) return 0;
        fa[i] = f32(x), fb[i] = f32(y);
    }
    float rf[16], x0f[4], x1f[4];
    // FPSCR.XX = 0 (the inexact flag for MXCSR.PE); the escaped arrays order the arithmetic between the two asms
    __asm__ volatile("mtfsb0 6" : : "r"(fa), "r"(fb) : "memory");
    for (int row = 0; row < 4; row++) {
        const float a0 = fa[4 * row], a1 = fa[4 * row + 1], a2 = fa[4 * row + 2], a3 = fa[4 * row + 3];
        for (int l = 0; l < 4; l++) {
            const float p2 = a2 * fb[8 + l], p3 = a3 * fb[12 + l];
            rf[4 * row + l] = ((a0 * fb[l] + a1 * fb[4 + l]) + p2) + p3;
            if (row == 3) x0f[l] = p2, x1f[l] = p3;
        }
    }
    double fs;
    __asm__ volatile("mffs %0" : "=f"(fs) : "r"(rf), "r"(x0f), "r"(x1f) : "memory");
    uint64_t fb64;
    memcpy(&fb64, &fs, 8);
    const bool inexact = ((uint32_t)(fb64 >> 25) & 1) != 0;  // FPSCR bit 6 (XX) counted from the msb of the low word
    uint32_t r[16], x0[4], x1[4];
    for (int i = 0; i < 16; i++) r[i] = f32b(rf[i]);
    for (int l = 0; l < 4; l++) x0[l] = f32b(x0f[l]), x1[l] = f32b(x1f[l]);
    for (int i = 0; i < 16; i++) st32(O + 4 * i, r[i]);
    for (int l = 0; l < 4; l++) {
        c.xmm[0][l] = x0[l], c.xmm[1][l] = x1[l];
        for (int row = 0; row < 4; row++) c.xmm[2 + row][l] = r[4 * row + l];
    }
    c.approx_xmm &= ~0x00FFFFFFu;  // xmm0..5 exact
    if (inexact) c.mxcsr |= 0x20;  // PE
    c.r[ECX] = po, c.r[EAX] = second ? pa : po;
    c.r[ESP] = sp + 16;
    c.eip = ret;
    return second ? 68 : 69;  // the routine's instructions (straight line, ret 12 included): emulated time as the interpreter's
#endif
}

__attribute__((optimize("fp-contract=off"))) uint32_t native_matmul4(Cpu &c, uint32_t budget) { return matmul4(c, budget, false); }
__attribute__((optimize("fp-contract=off"))) uint32_t native_matmul4b(Cpu &c, uint32_t budget) { return matmul4(c, budget, true); }

// D3D SetVertexShaderConstant4 (XDK 5028; fastcall ecx = first register, edx = 4 vec4): CONSTANT_LOAD
// and a 16-word TRANSFORM_CONSTANT method into the push buffer, the vec4s into the device's shadow table, through
// mm0-mm7 (emms at the end); 36 instructions. Refused when the push buffer is full (the guest's make-space call)
uint32_t native_svsc4(Cpu &c, uint32_t budget)
{
    if (budget < 36) return 0;
    Memory &m = *c.mem;
    uint8_t *G = m.translate(0x293100, 8);  // the push-buffer put pointer and its limit
    if (!G) return 0;
    const uint32_t put = ld32(G) + 0x4c, lim = ld32(G + 4);
    if (put >= lim) return 0;
    const uint32_t reg = c.r[ECX], sh = 0x292040 + (reg << 4);
    const uint8_t *S = m.translate(c.r[EDX], 64), *T = m.translate(c.r[ESP], 4);
    uint8_t *P = m.translate(put - 0x4c, 0x4c), *H = m.translate(sh, 64);
    if (!S || !T || !P || !H || watched(m, G, 4) || watched(m, P, 0x4c) || watched(m, H, 64)) return 0;
    uint64_t q[8];
    for (int i = 0; i < 8; i++) q[i] = ld32(S + 8 * i) | (uint64_t)ld32(S + 8 * i + 4) << 32;  // all loaded first
    st32(G, put);
    st32(P, 0x41ea4), st32(P + 4, reg), st32(P + 8, 0x400b80);
    for (int i = 0; i < 8; i++) {  // the guest's store order: push buffer, then the shadow, per register
        st32(P + 12 + 8 * i, (uint32_t)q[i]), st32(P + 16 + 8 * i, (uint32_t)(q[i] >> 32));
        st32(H + 8 * i, (uint32_t)q[i]), st32(H + 8 * i + 4, (uint32_t)(q[i] >> 32));
    }
    for (int i = 0; i < 8; i++) c.fpu.st[i].sig = q[i], c.fpu.st[i].se = 0xFFFF;  // MMX writes
    c.fpu.top = 0, c.fpu.empty = 0xFF;                                         // emms
    c.lf_kind = LF_SHL << 2 | 2, c.lf_a = reg, c.lf_b = 4, c.lf_r = reg << 4;     // the last flag writer: shl ecx, 4
    c.r[EAX] = put, c.r[ECX] = sh;
    c.eip = ld32(T), c.r[ESP] += 4;
    return 36;
}

// D3D internal 4x4 transpose into the push buffer (XDK 5028; stdcall dst, header, src): dst[0] = header,
// dst[1 + 4 c + r] = src[4 r + c], load / store pairs in the guest's order (overlap behaves the same); 37 instructions
uint32_t native_transpose4(Cpu &c, uint32_t budget)
{
    if (budget < 37) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    const uint8_t *T = m.translate(sp, 16);
    if (!T) return 0;
    const uint32_t ret = ld32(T), dst = ld32(T + 4), hdr = ld32(T + 8), src = ld32(T + 12);
    uint8_t *D = m.translate(dst, 0x44), *S = m.translate(src, 64);
    if (!D || !S || watched(m, D, 0x44)) return 0;
    st32(D, hdr);
    uint32_t v = 0;
    for (int col = 0, k = 1; col < 4; col++)
        for (int row = 0; row < 4; row++, k++) {
            v = ld32(S + 16 * row + 4 * col);
            st32(D + 4 * k, v);
            if (k == 15) c.r[EDX] = v;  // edx holds the 15th word; the 16th goes through ecx
        }
    c.r[EAX] = dst, c.r[ECX] = v;
    c.eip = ret, c.r[ESP] = sp + 16;
    return 37;
}

// N6 / O7: D3D's 64-byte copy loop (the other XDK build: prefetchnta x2, movq mm0-7 <- [esi], movntq [edi] <- mm0-7, esi += 64,
// edi += 64, --ecx, jne; 24 instructions a pass). Whole stretches of passes as one dcbz line copy when source and
// destination do not overlap (else pass by pass, each pass loads all 64 bytes before storing, as the guest); stops
// at a pass boundary (state as at the head) on the budget or a failed check. Exit 0x184471: mm0-7 = the last 64
// bytes, esi / edi advanced, ecx = 0, the flags of the last dec (CF from the add edi before it)
const uint32_t g_xgcopy64_tree[1][3] = {{0x184420, 0x184471, 0x60d6637bu}};
uint32_t native_xgcopy64(Cpu &c, uint32_t budget)
{
    constexpr uint32_t PASS = 24, HEAD = 0x184420, EXIT = 0x184471;
    Memory &m = *c.mem;
    uint32_t esi = c.r[ESI], edi = c.r[EDI], ecx = c.r[ECX];
    if (!ecx) return 0;  // a zero count would wrap (the guest's dec makes it 0xFFFFFFFF): leave it to the guest
    uint32_t n = std::min<uint32_t>(ecx, budget / PASS);
    if (!n) return 0;
    uint64_t mm[8];
    for (int i = 0; i < 8; i++) mm[i] = c.fpu.st[i].sig;
    uint32_t done = 0, last_edi = edi;  // last_edi: edi before the last add (for CF)
    // whole stretch: both ranges translate, no overlap, no JIT code in the destination
    const uint32_t bytes = n * 64;
    const uint8_t *S = m.translate(esi, bytes);
    uint8_t *D = m.translate(edi, bytes);
    if (S && D && !overlaps(esi, bytes, edi, bytes) && bytes <= 1u << 24) {
        int kind = 0;
        for (uint32_t o = 0; o < bytes && kind != 1; o += 4096) kind = std::max(kind, store_kind(m, D + o, std::min<uint32_t>(4096, bytes - o)));
        if (kind != 1) kind = std::max(kind, store_kind(m, D + bytes - 1, 1));
        if (kind != 1) {
            olive::fast_copy(D, S, bytes);
            if (kind == 2) stored(m, D, bytes, 2);
            for (int i = 0; i < 8; i++) mm[i] = ld64(S + bytes - 64 + 8 * i);
            last_edi = edi + bytes - 64;
            esi += bytes, edi += bytes, ecx -= n, done = n * PASS;
        }
    }
    if (!done) {  // pass by pass
        for (uint32_t k = 0; k < n; k++) {
            const uint8_t *s = m.translate(esi, 64);
            uint8_t *d = m.translate(edi, 64);
            const int kd = d ? store_kind(m, d, 64) : 1;
            if (!s || kd == 1) break;
            for (int i = 0; i < 8; i++) mm[i] = ld64(s + 8 * i);  // all loads first
            for (int i = 0; i < 8; i++) st64(d + 8 * i, mm[i]);
            stored(m, d, 64, kd);
            last_edi = edi;
            esi += 64, edi += 64, ecx--, done += PASS;
        }
        if (!done) return 0;
    }
    c.r[ESI] = esi, c.r[EDI] = edi, c.r[ECX] = ecx;
    mmx_state(c, mm);
    materialize(c);  // CF comes from the add edi before the dec
    if ((uint32_t)(last_edi + 0x40) < last_edi) c.eflags |= F_CF;
    else c.eflags &= ~F_CF;
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = ecx + 1, c.lf_b = 0, c.lf_r = ecx;
    c.eip = ecx ? HEAD : EXIT;
    return done;
}
}  // namespace hle
}  // namespace x86
