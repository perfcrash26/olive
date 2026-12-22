// Library natives, the XDK movie player (XMV): its YUV 4:2:0 -> 32-bit RGB macroblock converters (group xmv, off by
// default, marker xmvconv). Exact natives: pixels, registers, MMX / x87 tag state, XMM, MXCSR, lazy flags and the
// stack words come out as the guest's routine leaves them, and the call is charged the routine's instruction count
// (constant: no data-dependent branch). scratch/olive-xmv-design.md; tests/ppc/xmvconv_test.cpp.
#include "hle/native_util.h"
#include "hle/xmv_natives.h"

#include <math.h>

namespace x86 {
namespace hle {
using namespace x86::jit;

namespace {
XmvBuild g_xb;            // xmv_set_build (the emulator thread; set at XBE load)
uint32_t g_tree[2][3];    // each converter's call tree (the routine past its signature): lo, hi, FNV-1a
// The converter's first 0x49 bytes (both variants, every build seen: KOTOR, HL2, Fable, Fable's cdx): prologue,
// argument loads, the first U / V unpack, up to the first `mov ebx, <return point>`
const uint8_t ANCHOR[0x49] = {
    0x55, 0x8b, 0xec, 0x53, 0x56, 0x57, 0x8b, 0x75, 0x08, 0x8b, 0x7d, 0x1c, 0x8b, 0x4d, 0x0c, 0x8b, 0x55, 0x10, 0xb8,
    0x10, 0x00, 0x00, 0x00, 0x0f, 0x6e, 0x01, 0x0f, 0x60, 0xc4, 0x0f, 0x7f, 0xc3, 0x0f, 0x61, 0xc4, 0x0f, 0xfe, 0xc6,
    0x0f, 0x2a, 0xc8, 0x0f, 0xc6, 0xc9, 0x50, 0x0f, 0x6e, 0x02, 0x0f, 0x60, 0xc4, 0x0f, 0x7f, 0xc1, 0x0f, 0x61, 0xc4,
    0x0f, 0xfe, 0xc6, 0x0f, 0x2a, 0xd0, 0x0f, 0xc6, 0xd2, 0x50, 0x0f, 0x69, 0xd9, 0x0f, 0x6e, 0x06};
// the four `mov ebx, imm32` return points into the routine (absolute: imm = routine + value), and the FNV-1a of each
// variant's bytes with those four immediates zeroed
constexpr uint32_t IMM_OFF[4] = {0x4a, 0x62, 0x9f, 0xb6}, IMM_VAL[4] = {0x53, 0x6b, 0xa5, 0xbc};
constexpr uint32_t CONV_FNV[2] = {0x398afc4e, 0xea915a1b};

uint32_t fnv1a(const uint8_t *p, uint32_t n, bool masked)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) {
        bool imm = false;
        if (masked)
            for (uint32_t o : IMM_OFF) imm = imm || (i >= o && i < o + 4);
        h = (h ^ (imm ? 0 : p[i])) * 16777619u;
    }
    return h;
}
// which variant the routine at va is (-1: none): the masked bytes and the four return points
int variant(BinkRead rd, void *ctx, uint32_t va)
{
    for (int v = 0; v < 2; v++) {
        const uint8_t *p = rd(ctx, va, XMV_CONV_LEN[v]);
        if (!p || memcmp(p, ANCHOR, sizeof ANCHOR)) continue;
        bool ok = true;
        for (int k = 0; k < 4; k++) ok = ok && ld32(p + IMM_OFF[k]) == va + IMM_VAL[k];
        if (ok && fnv1a(p, XMV_CONV_LEN[v], true) == CONV_FNV[v]) return v;
    }
    return -1;
}

// ---- the routine's MMX / SSE operations, as the interpreter computes them
inline uint64_t punpcklbw(uint64_t a, uint64_t b)
{
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) r |= ((a >> (8 * i)) & 0xFF) << (16 * i) | ((b >> (8 * i)) & 0xFF) << (16 * i + 8);
    return r;
}
inline uint64_t lanes16(uint64_t a, uint64_t b, int16_t (*f)(int16_t, int16_t))
{
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) r |= (uint64_t)(uint16_t)f((int16_t)(a >> (16 * i)), (int16_t)(b >> (16 * i))) << (16 * i);
    return r;
}
inline uint64_t paddw(uint64_t a, uint64_t b) { return lanes16(a, b, [](int16_t x, int16_t y) { return (int16_t)(x + y); }); }
inline uint64_t dw(int32_t lo, int32_t hi) { return (uint32_t)lo | (uint64_t)(uint32_t)hi << 32; }
inline int32_t d0(uint64_t q) { return (int32_t)(uint32_t)q; }
inline int32_t d1(uint64_t q) { return (int32_t)(uint32_t)(q >> 32); }
inline int16_t wd(uint64_t q, int i) { return (int16_t)(q >> (16 * i)); }
inline uint64_t paddd(uint64_t a, uint64_t b) { return dw((int32_t)((uint32_t)d0(a) + (uint32_t)d0(b)), (int32_t)((uint32_t)d1(a) + (uint32_t)d1(b))); }
inline uint64_t pslld(uint64_t a, int n) { return dw((int32_t)((uint32_t)d0(a) << n), (int32_t)((uint32_t)d1(a) << n)); }
inline uint64_t psrld(uint64_t a, int n) { return dw((int32_t)((uint32_t)d0(a) >> n), (int32_t)((uint32_t)d1(a) >> n)); }
inline uint64_t psrad(uint64_t a, int n) { return dw(d0(a) >> n, d1(a) >> n); }
inline uint64_t pshufw(uint64_t a, unsigned imm)
{
    uint64_t r = 0;
    for (int i = 0; i < 4; i++) r |= ((a >> (16 * ((imm >> (2 * i)) & 3))) & 0xFFFF) << (16 * i);
    return r;
}
inline uint64_t pmaddwd(uint64_t a, uint64_t b)
{
    auto m = [&](int i) { return (uint32_t)((int32_t)wd(a, i) * wd(b, i)); };
    return dw((int32_t)(m(0) + m(1)), (int32_t)(m(2) + m(3)));
}
inline uint16_t sat16(int32_t v) { return (uint16_t)(int16_t)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }
inline uint64_t packssdw(uint64_t a, uint64_t b)
{
    return sat16(d0(a)) | (uint64_t)sat16(d1(a)) << 16 | (uint64_t)sat16(d0(b)) << 32 | (uint64_t)sat16(d1(b)) << 48;
}
inline uint64_t packuswb(uint64_t a, uint64_t b)
{
    uint64_t r = 0;
    for (int i = 0; i < 8; i++) {
        const int16_t v = wd(i < 4 ? a : b, i & 3);
        r |= (uint64_t)(v < 0 ? 0 : v > 255 ? 255 : v) << (8 * i);
    }
    return r;
}

struct Xmm {
    uint32_t l[4];
};
struct Fp {
    bool pe = false;  // a result rounded (MXCSR PE)
    void cvtpi2ps(Xmm &x, uint64_t m)
    {
        for (int i = 0; i < 2; i++) {
            const int32_t v = i ? d1(m) : d0(m);
            const float f = (float)v;
            pe |= (int64_t)f != v;
            x.l[i] = f32b(f);
        }
    }
    static Xmm shufps(const Xmm &a, const Xmm &b, unsigned imm)
    {
        return Xmm{{a.l[imm & 3], a.l[(imm >> 2) & 3], b.l[(imm >> 4) & 3], b.l[(imm >> 6) & 3]}};
    }
    // single precision, round to nearest: the exact result in double (the operands here are integers below 2^25),
    // rounded once to float
    void mulps(Xmm &a, const Xmm &b)
    {
        for (int i = 0; i < 4; i++) {
            const double p = (double)f32(a.l[i]) * (double)f32(b.l[i]);
            const float r = (float)p;
            pe |= (double)r != p;
            a.l[i] = f32b(r);
        }
    }
    void addps(Xmm &a, const Xmm &b)
    {
        for (int i = 0; i < 4; i++) {
            const double s = (double)f32(a.l[i]) + (double)f32(b.l[i]);
            const float r = (float)s;
            pe |= (double)r != s;
            a.l[i] = f32b(r);
        }
    }
    uint64_t cvtps2pi(const Xmm &x)
    {
        int32_t v[2];
        for (int i = 0; i < 2; i++) {
            const float f = f32(x.l[i]), r = rintf(f);
            pe |= r != f;
            v[i] = (int32_t)r;  // |f| < 2^25 here (checked constants)
        }
        return dw(v[0], v[1]);
    }
};
// the constants the frame driver loads before the macroblock loop (BT.601 x 32768, Y - 16, UV - 128); the native
// refuses any other values
constexpr uint64_t K_MM5 = 0x400054fb400054fbull, K_MM6 = 0xffffff80ffffff80ull, K_MM7 = 0xfff0fff0fff0fff0ull;
constexpr uint32_t K_XMM[4] = {0x47812700, 0xc6d02000, 0xc6483000, 0x474c4a00};  // xmm4 U->B, xmm5 V->G, xmm6 U->G, xmm7 V->R
}  // namespace

bool xmv_detect(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, XmvBuild &out)
{
    out = XmvBuild();
    unsigned hits[2] = {0, 0};
    for (size_t i = 0; i < n; i++) {
        if (exec[i].hi <= exec[i].lo || exec[i].hi - exec[i].lo < XMV_CONV_LEN[1]) continue;
        const uint32_t span = exec[i].hi - exec[i].lo;
        const uint8_t *base = rd(ctx, exec[i].lo, span);
        if (!base) continue;
        for (const uint8_t *p = base, *end = base + span - sizeof ANCHOR + 1; p < end; p++) {
            p = (const uint8_t *)memchr(p, ANCHOR[0], (size_t)(end - p));
            if (!p) break;
            if (memcmp(p, ANCHOR, sizeof ANCHOR)) continue;
            const uint32_t va = exec[i].lo + (uint32_t)(p - base);
            const int v = variant(rd, ctx, va);
            if (v < 0) continue;
            if (!hits[v]++) out.conv[v] = va;
        }
    }
    for (int v = 0; v < 2; v++) {
        if (hits[v] > 1) out.conv[v] = 0, out.why = "a converter found more than once";
        if (out.conv[v]) out.fnv[v] = fnv1a(rd(ctx, out.conv[v], XMV_CONV_LEN[v]), XMV_CONV_LEN[v], false);
    }
    return out.found();
}
void xmv_set_build(const XmvBuild &b) { g_xb = b; }
const XmvBuild &xmv_build() { return g_xb; }
size_t xmv_native_descs(const XmvBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[XMV_NATIVES])
{
    static const char *const names[2] = {"xmv_rgb32_a0", "xmv_rgb32_aff"};
    size_t k = 0;
    for (int v = 0; v < 2; v++) {
        if (!b.conv[v]) continue;
        const uint8_t *p = rd(ctx, b.conv[v], XMV_CONV_LEN[v]);
        if (!p) return 0;
        g_tree[v][0] = b.conv[v] + 16, g_tree[v][1] = b.conv[v] + XMV_CONV_LEN[v];
        g_tree[v][2] = fnv1a(p + 16, XMV_CONV_LEN[v] - 16, false);
        out[k] = NativeDesc{names[v], "xmv", b.conv[v], {}, v ? native_xmv_rgb32_aff : native_xmv_rgb32_a0, NATIVE_DEFAULT_OFF};
        memcpy(out[k].sig, p, 16);
        out[k].tree = &g_tree[v], out[k].tree_n = 1;
        k++;
    }
    return k;
}

// One 16x16 macroblock (stdcall: Y, U, V, Y pitch, UV pitch, destination, destination pitch). The loop: 16 passes of
// 2 rows x 8 pixels, left half then right half of each row pair; per 4 pixels the inner routine (jmp ebx) converts
// with the constants above. Refused (nothing changed): another build's bytes (the call tree), the charge does not fit,
// other constants, MXCSR not round-to-nearest with every exception masked (or FTZ / DAZ), a row not in RAM, the
// destination on JIT code or over the routine's own stack frame.
// The variant comes from the descriptor, not from c.eip: generated code does not store eip before a native.
static uint32_t xmv_rgb32(Cpu &c, uint32_t budget, int v)
{
    if (!g_xb.conv[v] || budget < XMV_CONV_COUNT[v]) return 0;
    Memory &m = *c.mem;
    const uint32_t esp0 = c.r[ESP];
    uint8_t *S = m.translate(esp0 - 16, 16 + 0x20);  // the four pushes, the return address, 7 arguments
    if (!S || store_kind(m, S, 16) == 1) return 0;
    uint64_t mm[8];
    for (int i = 0; i < 8; i++) mm[i] = c.fpu.st[i].sig;
    if (mm[4] || mm[5] != K_MM5 || mm[6] != K_MM6 || mm[7] != K_MM7 || (c.mxcsr & 0xFFC0) != 0x1F80) return 0;
    for (int r = 0; r < 4; r++)
        for (int l = 0; l < 4; l++)
            if (c.xmm[4 + r][l] != K_XMM[r]) return 0;
    const uint32_t ret = ld32(S + 16), Y = ld32(S + 20), U = ld32(S + 24), V = ld32(S + 28), yp = ld32(S + 32),
                   uvp = ld32(S + 36), dst = ld32(S + 40), dp = ld32(S + 44);
    const uint8_t *Yr[16], *Ur[8], *Vr[8];
    uint8_t *Dr[16];
    int kind[16];
    for (uint32_t r = 0; r < 16; r++) {
        Yr[r] = m.translate(Y + r * yp, 16), Dr[r] = m.translate(dst + r * dp, 64);
        if (!Yr[r] || !Dr[r] || (kind[r] = store_kind(m, Dr[r], 64)) == 1 || overlaps(dst + r * dp, 64, esp0 - 16, 0x30)) return 0;
        if (r < 8 && (!(Ur[r] = m.translate(U + r * uvp, 8)) || !(Vr[r] = m.translate(V + r * uvp, 8)))) return 0;
    }
    // taken: the guest's pushes (ebp, ebx, esi, edi), then the loop in program order (reads before the writes that
    // follow them, as the guest does)
    st32(S + 12, c.r[EBP]), st32(S + 8, c.r[EBX]), st32(S + 4, c.r[ESI]), st32(S, c.r[EDI]);
    Xmm x[4];
    for (int i = 0; i < 4; i++) memcpy(x[i].l, c.xmm[i], 16);
    const Xmm &k4 = *(const Xmm *)c.xmm[4], &k5 = *(const Xmm *)c.xmm[5], &k6 = *(const Xmm *)c.xmm[6], &k7 = *(const Xmm *)c.xmm[7];
    Fp fp;
    uint64_t &m0 = mm[0], &m1 = mm[1], &m2 = mm[2], &m3 = mm[3];
    const uint64_t m4 = mm[4], m5 = mm[5], m6 = mm[6], m7 = mm[7];
    auto chan = [&](uint64_t q) { return punpcklwd(punpcklbw(packuswb(packssdw(psrad(q, 15), m4), m4), m4), m4); };
    auto inner = [&]() {  // the 4-pixel routine: mm0 = 4 Y bytes, xmm1 / xmm2 = U' / V' per pixel pair -> mm0, mm1
        m0 = paddw(punpcklbw(m0, m4), m7);
        m1 = pmaddwd(pshufw(m0, 0xfa), m5), m0 = pmaddwd(pshufw(m0, 0x50), m5);
        fp.cvtpi2ps(x[0], m0), fp.cvtpi2ps(x[3], m1);
        x[0] = Fp::shufps(x[0], x[3], 0x44);
        x[3] = x[1], fp.mulps(x[3], k4), fp.addps(x[3], x[0]);  // B
        if (v) {
            m0 = pslld(m7, 20), m2 = chan(fp.cvtps2pi(x[3])), m0 |= m2;
            m1 = pslld(m7, 20), x[3] = Fp::shufps(x[3], x[3], 0x2e), m2 = chan(fp.cvtps2pi(x[3])), m1 |= m2;
        } else {
            m0 = chan(fp.cvtps2pi(x[3]));
            x[3] = Fp::shufps(x[3], x[3], 0x2e), m1 = chan(fp.cvtps2pi(x[3]));
        }
        x[3] = x[2], fp.mulps(x[3], k7), fp.addps(x[3], x[0]);  // R
        m2 = chan(fp.cvtps2pi(x[3])) << 16, m0 |= m2;
        x[3] = Fp::shufps(x[3], x[3], 0x2e), m2 = chan(fp.cvtps2pi(x[3])) << 16, m1 |= m2;
        x[3] = x[2], fp.mulps(x[3], k5), fp.addps(x[0], x[3]);  // G
        x[3] = x[1], fp.mulps(x[3], k6), fp.addps(x[0], x[3]);
        m2 = chan(fp.cvtps2pi(x[0])) << 8, m0 |= m2;
        x[0] = Fp::shufps(x[0], x[0], 0x2e), m2 = chan(fp.cvtps2pi(x[0])) << 8, m1 |= m2;
    };
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t rp = i >> 1, h = i & 1;
        const uint8_t *Up = Ur[rp] + 4 * h, *Vp = Vr[rp] + 4 * h, *Y0 = Yr[2 * rp] + 8 * h, *Y1 = Yr[2 * rp + 1] + 8 * h;
        uint8_t *D0 = Dr[2 * rp] + 32 * h, *D1 = Dr[2 * rp + 1] + 32 * h;
        m0 = punpcklbw(ld32(Up), m4), m3 = m0, m0 = paddd(punpcklwd(m0, m4), m6);
        fp.cvtpi2ps(x[1], m0), x[1] = Fp::shufps(x[1], x[1], 0x50);
        m0 = punpcklbw(ld32(Vp), m4), m1 = m0, m0 = paddd(punpcklwd(m0, m4), m6);
        fp.cvtpi2ps(x[2], m0), x[2] = Fp::shufps(x[2], x[2], 0x50);
        m3 = punpckhwd(m3, m1);
        m0 = ld32(Y0), inner(), st64(D0, m0), st64(D0 + 8, m1);
        m0 = ld32(Y1), inner(), st64(D1, m0), st64(D1 + 8, m1);
        m0 = paddd(psrld(pslld(m3, 16), 16), m6), fp.cvtpi2ps(x[1], m0), x[1] = Fp::shufps(x[1], x[1], 0x50);
        m3 = paddd(psrld(m3, 16), m6), fp.cvtpi2ps(x[2], m3), x[2] = Fp::shufps(x[2], x[2], 0x50);
        m0 = ld32(Y0 + 4), inner(), st64(D0 + 16, m0), st64(D0 + 24, m1);
        m0 = ld32(Y1 + 4), inner(), st64(D1 + 16, m0), st64(D1 + 24, m1);
    }
    for (int r = 0; r < 16; r++) stored(m, Dr[r], 64, kind[r]);
    stored(m, S, 16, store_kind(m, S, 16));
    for (int i = 0; i < 4; i++) c.fpu.st[i].sig = mm[i], c.fpu.st[i].se = 0xFFFF;
    c.fpu.top = 0, c.fpu.empty = 0;  // MMX: TOP = 0, every tag valid
    for (int i = 0; i < 4; i++) memcpy(c.xmm[i], x[i].l, 16);
    if (fp.pe) c.mxcsr |= 0x20;
    // eax 0 (the loop counter), ecx / edx the last pass's U / V pointers; ebx, esi, edi, ebp popped
    const uint32_t e14 = V + 7 * uvp;  // edx before the last `add edx, 4` (pass 14 -> 15)
    c.r[EAX] = 0, c.r[ECX] = U + 7 * uvp + 4, c.r[EDX] = e14 + 4;
    c.r[ESP] = esp0 + 0x20;
    c.eip = ret;
    // flags: `dec eax` (1 -> 0) last; CF from that `add edx, 4`
    c.eflags = (c.eflags & ~F_CF) | (e14 + 4 < e14 ? F_CF : 0);
    c.lf_kind = LF_DEC << 2 | 2, c.lf_a = 1, c.lf_b = 0, c.lf_r = 0;
    return XMV_CONV_COUNT[v];
}

// ---- X2a: the frame decode's return site
namespace {
// push esi; mov [ebp+8], edx; mov [esi+0xf8], eax; mov [esi+8], edi; mov [esi+4], ebx; call <decode>;
// then mov eax, [ebp+8]; add edi, eax; dec dword [esi+0x3c]; mov [esi+8], edi; mov edi, ...
const uint8_t CALL_PRE[16] = {0x56, 0x89, 0x55, 0x08, 0x89, 0x86, 0xf8, 0x00, 0x00, 0x00, 0x89, 0x7e, 0x08, 0x89, 0x5e, 0x04};
const uint8_t CALL_POST[12] = {0x8b, 0x45, 0x08, 0x03, 0xf8, 0xff, 0x4e, 0x3c, 0x89, 0x7e, 0x08, 0x8b};
// the frame decode's first bytes: push esi; mov esi, [esp+8]; push edi; mov ecx, esi; call
const uint8_t DECODE_HEAD[9] = {0x56, 0x8b, 0x74, 0x24, 0x08, 0x57, 0x8b, 0xce, 0xe8};
XmvDecodedHook g_decoded;
uint32_t g_ret_tree[1][3];
}  // namespace
uint32_t xmv_detect_decode(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, const char **why)
{
    uint32_t found = 0;
    unsigned hits = 0;
    if (why) *why = nullptr;
    for (size_t i = 0; i < n; i++) {
        if (exec[i].hi <= exec[i].lo || exec[i].hi - exec[i].lo < 33) continue;
        const uint32_t span = exec[i].hi - exec[i].lo;
        const uint8_t *base = rd(ctx, exec[i].lo, span);
        if (!base) continue;
        for (const uint8_t *p = base, *end = base + span - 33 + 1; p < end; p++) {
            p = (const uint8_t *)memchr(p, CALL_PRE[0], (size_t)(end - p));
            if (!p) break;
            if (memcmp(p, CALL_PRE, 16) || p[16] != 0xe8 || memcmp(p + 21, CALL_POST, 12)) continue;
            const uint32_t va = exec[i].lo + (uint32_t)(p - base), target = va + 21 + ld32(p + 17);
            const uint8_t *t = rd(ctx, target, sizeof DECODE_HEAD);
            if (!t || memcmp(t, DECODE_HEAD, sizeof DECODE_HEAD)) continue;
            if (!hits++) found = va + 21;
        }
    }
    if (hits > 1) {
        if (why) *why = "the frame decode call found more than once";
        return 0;
    }
    return found;
}
void xmv_set_decoded_hook(XmvDecodedHook h) { g_decoded = h; }
// at the return site (esi = the decoder context, edi = the frame's data, [ebp+8] = its size): hand them to the hook,
// then refuse (the guest code runs on, unchanged)
uint32_t native_xmv_decoded(Cpu &c, uint32_t)
{
    if (!g_decoded) return 0;
    const uint8_t *sz = c.mem->translate(c.r[EBP] + 8, 4);
    if (sz) g_decoded(c.r[ESI], c.r[EDI], ld32(sz));
    return 0;
}
size_t xmv_check_desc(uint32_t ret, BinkRead rd, void *ctx, jit::NativeDesc out[1])
{
    if (!ret) return 0;
    const uint8_t *p = rd(ctx, ret, 16), *q = rd(ctx, ret - 21, 21);
    if (!p || !q) return 0;
    g_ret_tree[0][0] = ret - 21, g_ret_tree[0][1] = ret, g_ret_tree[0][2] = fnv1a(q, 21, false);
    out[0] = NativeDesc{"xmv_decoded", "xmvchk", ret, {}, native_xmv_decoded, NATIVE_NOT_EXACT | NATIVE_DEFAULT_OFF};
    memcpy(out[0].sig, p, 16);
    out[0].tree = &g_ret_tree[0], out[0].tree_n = 1;
    return 1;
}

uint32_t native_xmv_rgb32_a0(Cpu &c, uint32_t budget) { return xmv_rgb32(c, budget, 0); }
uint32_t native_xmv_rgb32_aff(Cpu &c, uint32_t budget) { return xmv_rgb32(c, budget, 1); }

}  // namespace hle
}  // namespace x86
