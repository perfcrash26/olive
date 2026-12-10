// Software renderer: texture views, texel fetch, texture decode (texdec), sampling
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include "host/sw/sw_internal.h"

namespace olive {

// ---------------------------------------------------------------- textures
Nv2a::TexView Nv2a::tex_view(unsigned i)
{
    TexView tv;
    const uint32_t *t = &kelvin_[(K_TEXTURE + i * 0x40) >> 2];
    uint32_t offset = t[0], format = t[1], address = t[2], control1 = t[4], filter = t[5], rect = t[7];
    unsigned color = (format >> 8) & 0x7F;
    bool linear_layout = (color >= 0x10 && color <= 0x13) || (color >= 0x1B && color <= 0x20) || color == 0x17 ||
                         color == 0x24 || color == 0x25 ||  // LC_IMAGE YUV 4:2:2
                         color == 0x2E || color == 0x2F || color == 0x30 || color == 0x31 || color == 0x35 ||
                         color >= 0x3F;
    unsigned w, h, pitch = control1 >> 16;
    if (linear_layout) { w = rect >> 16; h = rect & 0xFFFF; }
    else { w = 1u << ((format >> 20) & 0xF); h = 1u << ((format >> 24) & 0xF); }
    uint32_t base, lim;
    dma_object(kelvin_[(((format & 3) == 2) ? K_DMA_B : K_DMA_A) >> 2], base, lim);
    base += offset;
    unsigned bpp;
    switch (color) {
    case 0x06: case 0x07: case 0x12: case 0x1E: case 0x2A: case 0x2B: case 0x2E: case 0x2F: case 0x3A: case 0x3B: case 0x3C: case 0x3F: case 0x40: case 0x41: bpp = 4; break;
    case 0x00: case 0x01: case 0x0B: case 0x13: case 0x19: case 0x1B: case 0x1F: bpp = 1; break;
    default: bpp = 2; break;
    }
    // border texels stored in the texture (format bit 3 clear = BORDER_SOURCE_TEXTURE, swizzled 2D): the image is
    // max(16, 2 x size) with the picture 4 texels in; coordinates stay relative to the reported size
    unsigned lw = w, lh = h;
    bool border = !(format & 8) && !linear_layout;
    if (border) { w = std::max(16u, 2 * w); h = std::max(16u, 2 * h); }
    if (!linear_layout && color != 0x0C && color != 0x0E && color != 0x0F) pitch = w * bpp;
    bool dxt = color == 0x0C || color == 0x0E || color == 0x0F;
    tv.lw = lw, tv.lh = lh, tv.border = border;
    tv.d = tv.ld = ((format >> 4) & 0xF) == 3 ? 1u << ((format >> 28) & 0xF) : 1;  // volume: 2^P slices
    if (border && tv.d > 1) tv.d = std::max(16u, 2 * tv.d);  // bordered volumes: 4 border slices each side
    tv.t = t;
    tv.base = base;
    tv.w = w, tv.h = h, tv.pitch = pitch, tv.bpp = bpp, tv.color = color;
    tv.linear_layout = linear_layout, tv.dxt = dxt;
    tv.address = address, tv.filter = filter;
    return tv;
}

void Nv2a::tex_texel(const TexView &tv, int u, int v, float c[4], int p)
{
    const uint32_t *t = tv.t;
    uint32_t base = tv.base;
    unsigned w = tv.w, h = tv.h, pitch = tv.pitch, bpp = tv.bpp, color = tv.color;
    bool linear_layout = tv.linear_layout, dxt = tv.dxt;
    auto rb = [&](uint32_t pa) { return (uint32_t)ram[pa & (ram_size - 1)]; };
    if (dxt) {  // 4x4 blocks in rows (not swizzled): DXT1 8 bytes, DXT3/5 16 bytes
        unsigned bw = (w + 3) / 4, bsize = color == 0x0C ? 8 : 16;
        uint32_t blk = base + ((unsigned)v / 4 * bw + (unsigned)u / 4) * bsize;
        unsigned ti = (v & 3) * 4 + (u & 3);
        uint32_t cb = blk + (color == 0x0C ? 0 : 8);
        uint16_t c0 = (uint16_t)(rb(cb) | rb(cb + 1) << 8), c1 = (uint16_t)(rb(cb + 2) | rb(cb + 3) << 8);
        uint32_t idx = rb(cb + 4) | rb(cb + 5) << 8 | rb(cb + 6) << 16 | rb(cb + 7) << 24;
        unsigned ci = (idx >> (2 * ti)) & 3;
        int r0 = ((c0 & 0xF800) >> 8) * 0xFF / 0xF8, g0 = ((c0 & 0x07E0) >> 3) * 0xFF / 0xFC, b0 = ((c0 & 0x1F) << 3) * 0xFF / 0xF8;
        int r1 = ((c1 & 0xF800) >> 8) * 0xFF / 0xF8, g1 = ((c1 & 0x07E0) >> 3) * 0xFF / 0xFC, b1 = ((c1 & 0x1F) << 3) * 0xFF / 0xF8;
        int r, g, bl, al = 255;
        bool transparent = color == 0x0C && c0 <= c1;
        switch (ci) {
        case 0: r = r0, g = g0, bl = b0; break;
        case 1: r = r1, g = g1, bl = b1; break;
        case 2:
            if (transparent) r = (r0 + r1) / 2, g = (g0 + g1) / 2, bl = (b0 + b1) / 2;
            else r = (2 * r0 + r1) / 3, g = (2 * g0 + g1) / 3, bl = (2 * b0 + b1) / 3;
            break;
        default:
            if (transparent) r = g = bl = al = 0;
            else r = (r0 + 2 * r1) / 3, g = (g0 + 2 * g1) / 3, bl = (b0 + 2 * b1) / 3;
            break;
        }
        if (color == 0x0E) al = (((rb(blk + ti / 2) >> (4 * (ti & 1))) & 0xF) << 4) * 0xFF / 0xF0;
        else if (color == 0x0F) {
            int a0 = (int)rb(blk), a1 = (int)rb(blk + 1);
            uint64_t bits = 0;
            for (int k = 0; k < 6; k++) bits |= (uint64_t)rb(blk + 2 + k) << (8 * k);
            unsigned ai = (bits >> (3 * ti)) & 7;
            if (ai == 0) al = a0;
            else if (ai == 1) al = a1;
            else if (a0 > a1) al = ((8 - ai) * a0 + (ai - 1) * a1) / 7;
            else if (ai < 6) al = ((6 - ai) * a0 + (ai - 1) * a1) / 5;
            else al = ai == 6 ? 0 : 255;
        }
        c[0] = r / 255.0f, c[1] = g / 255.0f, c[2] = bl / 255.0f, c[3] = al / 255.0f;
        return;
    }
    uint32_t off;
    unsigned d = tv.d;
    if (linear_layout) off = (uint32_t)p * pitch * h + v * pitch + u * bpp;
    else {  // swizzled: interleave the coordinate bits, u first (then v, then the slice for volumes)
        uint32_t o = 0, bit = 1;
        for (uint32_t m = 1; m < w || m < h || m < d; m <<= 1) {
            if (m < w) { if (u & m) o |= bit; bit <<= 1; }
            if (m < h) { if (v & m) o |= bit; bit <<= 1; }
            if (m < d) { if ((uint32_t)p & m) o |= bit; bit <<= 1; }
        }
        off = o * bpp;
    }
    uint32_t pa = base + off;
    auto b = [&](unsigned k) { return rb(pa + k); };
    uint32_t p32 = bpp == 4 ? b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24 : bpp == 2 ? b(0) | b(1) << 8 : b(0);
    auto set = [&](uint32_t r, uint32_t g, uint32_t bl, uint32_t al) {
        c[0] = r / 255.0f, c[1] = g / 255.0f, c[2] = bl / 255.0f, c[3] = al / 255.0f;
    };
    switch (color) {
    // depth formats: c[0] is the depth in its own units (fixed: the integer; float: the decoded value), c[1] its maximum
    case 0x2A: case 0x2E: c[0] = (float)(p32 >> 8), c[1] = (float)0xFFFFFF, c[2] = c[3] = 0; break;
    case 0x2C: case 0x30: c[0] = (float)p32, c[1] = (float)0xFFFF, c[2] = c[3] = 0; break;
    case 0x2B: case 0x2F: {  // 24-bit float: e8 m16
        uint32_t d = p32 >> 8, e = d >> 16, m = d & 0xFFFF;
        c[0] = e ? ldexpf(1.0f + m / 65536.0f, (int)e - 127) : ldexpf(m / 65536.0f, -126);
        c[1] = ldexpf(2.0f, 128) , c[2] = c[3] = 0;
        break;
    }
    case 0x2D: case 0x31: {  // 16-bit float: e4 m12
        uint32_t e = p32 >> 12, m = p32 & 0xFFF;
        c[0] = e ? ldexpf(1.0f + m / 4096.0f, (int)e - 7) : ldexpf(m / 4096.0f, -6);
        c[1] = 511.9375f, c[2] = c[3] = 0;
        break;
    }
    case 0x06: case 0x12: argb_to_vec(p32, c); break;
    case 0x07: case 0x1E: argb_to_vec(p32 | 0xFF000000u, c); break;
    case 0x3A: case 0x3F: set(b(0), b(1), b(2), b(3)); break;  // A8B8G8R8: bytes R G B A
    case 0x3B: case 0x40: set(b(1), b(2), b(3), b(0)); break;  // B8G8R8A8: bytes A R G B
    case 0x3C: case 0x41: set(b(3), b(2), b(1), b(0)); break;  // R8G8B8A8: bytes A B G R
    case 0x05: case 0x11:
        c[0] = ((p32 >> 11) & 31) / 31.0f; c[1] = ((p32 >> 5) & 63) / 63.0f; c[2] = (p32 & 31) / 31.0f; c[3] = 1;
        break;
    case 0x27: {  // R6G5B5
        uint32_t r6 = (p32 >> 10) & 0x3F, g5 = (p32 >> 5) & 0x1F, b5 = p32 & 0x1F;
        set((r6 << 2) | (r6 >> 4), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2), 255);
        break;
    }
    case 0x02: case 0x10: case 0x03: case 0x1C:
        c[0] = ((p32 >> 10) & 31) / 31.0f; c[1] = ((p32 >> 5) & 31) / 31.0f; c[2] = (p32 & 31) / 31.0f;
        c[3] = (color == 0x03 || color == 0x1C) ? 1.0f : (float)(p32 >> 15);
        break;
    case 0x04: case 0x1D:
        c[0] = ((p32 >> 8) & 15) / 15.0f; c[1] = ((p32 >> 4) & 15) / 15.0f; c[2] = (p32 & 15) / 15.0f; c[3] = (p32 >> 12) / 15.0f;
        break;
    case 0x00: case 0x13: c[0] = c[1] = c[2] = p32 / 255.0f; c[3] = 1; break;  // Y8
    case 0x19: case 0x1F: c[0] = c[1] = c[2] = 1; c[3] = p32 / 255.0f; break;   // A8
    case 0x01: case 0x1B: c[0] = c[1] = c[2] = c[3] = p32 / 255.0f; break;       // AY8
    case 0x28: case 0x17: set(b(0), b(1), b(0), b(1)); break;  // G8B8
    case 0x29: set(b(1), b(0), b(0), b(1)); break;             // R8B8
    case 0x1A: case 0x20: set(b(0), b(0), b(0), b(1)); break;  // A8Y8
    case 0x32: case 0x35: set(255, b(1), b(0), 255); break;    // Y16
    case 0x24: case 0x25: {  // YUV 4:2:2 (YUY2 / UYVY): two pixels share the chroma
        uint32_t pair = base + v * pitch + (u & ~1) * 2;
        int y, cb, cr;
        if (color == 0x24) y = (int)rb(pair + (u & 1) * 2), cb = (int)rb(pair + 1), cr = (int)rb(pair + 3);
        else y = (int)rb(pair + 1 + (u & 1) * 2), cb = (int)rb(pair), cr = (int)rb(pair + 2);
        int cc = y - 16, d = cb - 128, e = cr - 128;
        auto clip = [](int x) { return (uint32_t)(x < 0 ? 0 : x > 255 ? 255 : x); };
        set(clip((298 * cc + 409 * e + 128) >> 8), clip((298 * cc - 100 * d - 208 * e + 128) >> 8),
            clip((298 * cc + 516 * d + 128) >> 8), 255);
        break;
    }
    case 0x0B: {  // I8 into an A8R8G8B8 palette
        uint32_t pal = t[8], pbase, plim;
        dma_object(kelvin_[((pal & 1) ? K_DMA_B : K_DMA_A) >> 2], pbase, plim);
        argb_to_vec(ram32(pbase + (pal & ~63u) + 4 * p32), c);
        break;
    }
    default:
        if (warn_once(0x40000 | color)) olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[pgraph] texture format %02x not implemented\n", color);
        c[0] = c[1] = c[2] = c[3] = 1;
        break;
    }
}

uint32_t Nv2a::palette_at(const TexView &tv) const
{
    uint32_t pal = tv.t[8], pbase, plim;
    dma_object(kelvin_[((pal & 1) ? K_DMA_B : K_DMA_A) >> 2], pbase, plim);
    return pbase + (pal & ~63u);
}

namespace texdec {
enum { ARGB = 1, XRGB, ABGR, BGRA, RGBA, R5G6B5, R6G5B5, A1R5G5B5, X1R5G5B5, A4R4G4B4, Y8, A8, AY8, G8B8, R8B8, A8Y8,
       Y16, PAL8 };
static const unsigned kind_bpp[] = {0, 4, 4, 4, 4, 4, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 1};
struct Expand {  // n-bit -> 8-bit, rounded as (x / max) * 255 + 0.5
    uint8_t s5[32], s6[64], s4[16];
    Expand()
    {
        for (int i = 0; i < 32; i++) s5[i] = (uint8_t)((i * 510 + 31) / 62);
        for (int i = 0; i < 64; i++) s6[i] = (uint8_t)((i * 510 + 63) / 126);
        for (int i = 0; i < 16; i++) s4[i] = (uint8_t)((i * 510 + 15) / 30);
    }
};
// one format, one texel size: the per-texel switch and the address masks of the generic loop folded away (the
// GX2 renderer decodes every texture it misses through here: ~100 cycles a texel before)
template <int K>
static void rows(const uint8_t *src, const uint32_t *su, const uint32_t *sv, unsigned w, unsigned h, uint8_t *dst,
                 unsigned dst_pitch, const uint32_t *pal)
{
    static const Expand e;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    // 32-bit formats and PAL8 a word at a time (the same bytes as below): the output word is R G B A in memory order,
    // the source word as loaded is b0 b1 b2 b3 (raw) or b3 b2 b1 b0 (le); a palette converted to output words once
    if (K == ARGB || K == XRGB || K == ABGR || K == BGRA || K == RGBA || K == PAL8) {
        uint32_t pw[256];
        if (K == PAL8)
            for (unsigned i = 0; i < 256; i++) {
                const uint32_t c = pal[i];  // A R G B
                pw[i] = (c << 8) | (c >> 24);
            }
        for (unsigned v = 0; v < h; v++) {
            const uint8_t *row = src + sv[v];
            uint32_t *o = (uint32_t *)(dst + (size_t)v * dst_pitch);
#if defined(__powerpc__) || defined(__PPC__)
            // the cache lines this row writes whole, claimed without reading them first (the output is cold GPU
            // memory: palette textures spent ~37 cycles a texel, mostly fetching lines about to be overwritten)
            if (!((uintptr_t)o & 31))
                for (unsigned l = 0; l + 32 <= w * 4; l += 32) __asm__ volatile("dcbz %0, %1" : : "b"(o), "r"(l) : "memory");
#endif
            for (unsigned u = 0; u < w; u++) {
                const uint8_t *q = row + su[u];
                uint32_t out;
                if (K == PAL8) {
                    out = pw[q[0]];
                } else {
                    uint32_t raw;
                    memcpy(&raw, q, 4);
                    const uint32_t le = __builtin_bswap32(raw);  // A R G B for ARGB / XRGB
                    out = K == ARGB ? (le << 8) | (le >> 24)
                        : K == XRGB ? (le << 8) | 0xFFu
                        : K == ABGR ? raw
                        : K == BGRA ? (raw << 8) | (raw >> 24)
                                    : le;  // RGBA
                }
                o[u] = out;
            }
        }
        return;
    }
#endif
    for (unsigned v = 0; v < h; v++) {
        const uint8_t *row = src + sv[v];
        uint8_t *o = dst + (size_t)v * dst_pitch;
        for (unsigned u = 0; u < w; u++, o += 4) {
            const uint8_t *q = row + su[u];
            const uint32_t b0 = q[0], b1 = kind_bpp[K] >= 2 ? q[1] : 0, b2 = kind_bpp[K] == 4 ? q[2] : 0,
                           b3 = kind_bpp[K] == 4 ? q[3] : 0, p16 = b0 | b1 << 8;
            uint32_t r, g, bl, al;
            switch (K) {
            case ARGB: r = b2, g = b1, bl = b0, al = b3; break;
            case XRGB: r = b2, g = b1, bl = b0, al = 255; break;
            case ABGR: r = b0, g = b1, bl = b2, al = b3; break;
            case BGRA: r = b1, g = b2, bl = b3, al = b0; break;
            case RGBA: r = b3, g = b2, bl = b1, al = b0; break;
            case R5G6B5: r = e.s5[(p16 >> 11) & 31], g = e.s6[(p16 >> 5) & 63], bl = e.s5[p16 & 31], al = 255; break;
            case R6G5B5: {
                uint32_t r6 = (p16 >> 10) & 0x3F, g5 = (p16 >> 5) & 0x1F, b5 = p16 & 0x1F;
                r = (r6 << 2) | (r6 >> 4), g = (g5 << 3) | (g5 >> 2), bl = (b5 << 3) | (b5 >> 2), al = 255;
                break;
            }
            case A1R5G5B5: r = e.s5[(p16 >> 10) & 31], g = e.s5[(p16 >> 5) & 31], bl = e.s5[p16 & 31], al = (p16 >> 15) ? 255 : 0; break;
            case X1R5G5B5: r = e.s5[(p16 >> 10) & 31], g = e.s5[(p16 >> 5) & 31], bl = e.s5[p16 & 31], al = 255; break;
            case A4R4G4B4: r = e.s4[(p16 >> 8) & 15], g = e.s4[(p16 >> 4) & 15], bl = e.s4[p16 & 15], al = e.s4[p16 >> 12]; break;
            case Y8: r = g = bl = b0, al = 255; break;
            case A8: r = g = bl = 255, al = b0; break;
            case AY8: r = g = bl = al = b0; break;
            case G8B8: r = b0, g = b1, bl = b0, al = b1; break;
            case R8B8: r = b1, g = b0, bl = b0, al = b1; break;
            case A8Y8: r = g = bl = b0, al = b1; break;
            case Y16: r = 255, g = b1, bl = b0, al = 255; break;
            default: {  // PAL8
                const uint32_t c = pal[b0];
                r = (c >> 16) & 0xFF, g = (c >> 8) & 0xFF, bl = c & 0xFF, al = c >> 24;
                break;
            }
            }
            o[0] = (uint8_t)r, o[1] = (uint8_t)g, o[2] = (uint8_t)bl, o[3] = (uint8_t)al;
        }
    }
}
typedef void (*RowsFn)(const uint8_t *, const uint32_t *, const uint32_t *, unsigned, unsigned, uint8_t *, unsigned,
                       const uint32_t *);
static const RowsFn rows_for[] = {nullptr, rows<ARGB>, rows<XRGB>, rows<ABGR>, rows<BGRA>, rows<RGBA>, rows<R5G6B5>,
                                  rows<R6G5B5>, rows<A1R5G5B5>, rows<X1R5G5B5>, rows<A4R4G4B4>, rows<Y8>, rows<A8>,
                                  rows<AY8>, rows<G8B8>, rows<R8B8>, rows<A8Y8>, rows<Y16>, rows<PAL8>};
}  // namespace texdec

// DXT1 / DXT3 / DXT5 into RGBA8 a block at a time, with tex_texel's integer formulas (so the bytes are the ones its
// float path rounds to: tests/texdecode checks every texel). Load hitches in one game (kit ST2b): 113 new textures took
// 1.9 s of per-texel float decode in one 5 s window, ~all of it DXT.
static void dxt_decode(const uint8_t *ram, uint32_t ram_mask, const Nv2a::TexView &tv, uint8_t *dst, unsigned dst_pitch)
{
    const unsigned w = tv.w, h = tv.h, color = tv.color, bw = (w + 3) / 4, bh = (h + 3) / 4, bsize = color == 0x0C ? 8 : 16;
    auto rb = [&](uint32_t pa) { return (uint32_t)ram[pa & ram_mask]; };
    for (unsigned by = 0; by < bh; by++)
        for (unsigned bx = 0; bx < bw; bx++) {
            const uint32_t blk = tv.base + (by * bw + bx) * bsize, cb = blk + (color == 0x0C ? 0 : 8);
            const uint16_t c0 = (uint16_t)(rb(cb) | rb(cb + 1) << 8), c1 = (uint16_t)(rb(cb + 2) | rb(cb + 3) << 8);
            const uint32_t idx = rb(cb + 4) | rb(cb + 5) << 8 | rb(cb + 6) << 16 | rb(cb + 7) << 24;
            const int r0 = ((c0 & 0xF800) >> 8) * 0xFF / 0xF8, g0 = ((c0 & 0x07E0) >> 3) * 0xFF / 0xFC, b0 = ((c0 & 0x1F) << 3) * 0xFF / 0xF8;
            const int r1 = ((c1 & 0xF800) >> 8) * 0xFF / 0xF8, g1 = ((c1 & 0x07E0) >> 3) * 0xFF / 0xFC, b1 = ((c1 & 0x1F) << 3) * 0xFF / 0xF8;
            const bool transparent = color == 0x0C && c0 <= c1;
            uint8_t pal[4][4] = {{(uint8_t)r0, (uint8_t)g0, (uint8_t)b0, 255}, {(uint8_t)r1, (uint8_t)g1, (uint8_t)b1, 255}};
            if (transparent) {
                pal[2][0] = (uint8_t)((r0 + r1) / 2), pal[2][1] = (uint8_t)((g0 + g1) / 2), pal[2][2] = (uint8_t)((b0 + b1) / 2), pal[2][3] = 255;
                pal[3][0] = pal[3][1] = pal[3][2] = pal[3][3] = 0;
            } else {
                pal[2][0] = (uint8_t)((2 * r0 + r1) / 3), pal[2][1] = (uint8_t)((2 * g0 + g1) / 3), pal[2][2] = (uint8_t)((2 * b0 + b1) / 3), pal[2][3] = 255;
                pal[3][0] = (uint8_t)((r0 + 2 * r1) / 3), pal[3][1] = (uint8_t)((g0 + 2 * g1) / 3), pal[3][2] = (uint8_t)((b0 + 2 * b1) / 3), pal[3][3] = 255;
            }
            uint8_t alpha[16];
            bool have_alpha = false;
            if (color == 0x0E) {
                for (unsigned ti = 0; ti < 16; ti++) alpha[ti] = (uint8_t)((((rb(blk + ti / 2) >> (4 * (ti & 1))) & 0xF) << 4) * 0xFF / 0xF0);
                have_alpha = true;
            } else if (color == 0x0F) {
                const int a0 = (int)rb(blk), a1 = (int)rb(blk + 1);
                uint64_t bits = 0;
                for (int k = 0; k < 6; k++) bits |= (uint64_t)rb(blk + 2 + k) << (8 * k);
                for (unsigned ti = 0; ti < 16; ti++) {
                    const unsigned ai = (bits >> (3 * ti)) & 7;
                    int al;
                    if (ai == 0) al = a0;
                    else if (ai == 1) al = a1;
                    else if (a0 > a1) al = ((8 - ai) * a0 + (ai - 1) * a1) / 7;
                    else if (ai < 6) al = ((6 - ai) * a0 + (ai - 1) * a1) / 5;
                    else al = ai == 6 ? 0 : 255;
                    alpha[ti] = (uint8_t)al;
                }
                have_alpha = true;
            }
            for (unsigned ty = 0; ty < 4; ty++) {
                const unsigned y = by * 4 + ty;
                if (y >= h) break;
                uint8_t *row = dst + y * dst_pitch;
                for (unsigned tx = 0; tx < 4; tx++) {
                    const unsigned x = bx * 4 + tx;
                    if (x >= w) break;
                    const unsigned ti = ty * 4 + tx, ci = (idx >> (2 * ti)) & 3;
                    uint8_t *px = row + x * 4;
                    px[0] = pal[ci][0], px[1] = pal[ci][1], px[2] = pal[ci][2], px[3] = have_alpha ? alpha[ti] : pal[ci][3];
                }
            }
        }
}

bool Nv2a::tex_decode(const TexView &tv, uint8_t *dst, unsigned dst_pitch)
{
    if (tv.dxt && tv.d <= 1) {  // DXT1 / 3 / 5 a block at a time
        dxt_decode(ram, ram_size - 1, tv, dst, dst_pitch);
        return true;
    }
    if (tv.dxt || tv.d > 1) return false;
    const unsigned w = tv.w, h = tv.h, bpp = tv.bpp, color = tv.color;
    // per-format: 0 = unsupported, else the conversion below
    using namespace texdec;
    int kind = 0;
    switch (color) {
    case 0x06: case 0x12: kind = ARGB; break;
    case 0x07: case 0x1E: kind = XRGB; break;
    case 0x3A: case 0x3F: kind = ABGR; break;
    case 0x3B: case 0x40: kind = BGRA; break;
    case 0x3C: case 0x41: kind = RGBA; break;
    case 0x05: case 0x11: kind = R5G6B5; break;
    case 0x27: kind = R6G5B5; break;
    case 0x02: case 0x10: kind = A1R5G5B5; break;
    case 0x03: case 0x1C: kind = X1R5G5B5; break;
    case 0x04: case 0x1D: kind = A4R4G4B4; break;
    case 0x00: case 0x13: kind = Y8; break;
    case 0x19: case 0x1F: kind = A8; break;
    case 0x01: case 0x1B: kind = AY8; break;
    case 0x28: case 0x17: kind = G8B8; break;
    case 0x29: kind = R8B8; break;
    case 0x1A: case 0x20: kind = A8Y8; break;
    case 0x32: case 0x35: kind = Y16; break;
    case 0x0B: kind = PAL8; break;
    default: return false;
    }
    if (!w || !h || (bpp != 1 && bpp != 2 && bpp != 4)) return false;
    uint32_t pal_at = 0;
    if (kind == PAL8) pal_at = palette_at(tv);
    // swizzled layouts interleave u and v bits: the offset is su[u] | sv[v]
    std::vector<uint32_t> su(w), sv(h);
    if (!tv.linear_layout) {
        for (unsigned u = 0; u < w; u++) {
            uint32_t o = 0, bit = 1;
            for (uint32_t m = 1; m < w || m < h; m <<= 1) {
                if (m < w) { if (u & m) o |= bit; bit <<= 1; }
                if (m < h) bit <<= 1;
            }
            su[u] = o * bpp;
        }
        for (unsigned v = 0; v < h; v++) {
            uint32_t o = 0, bit = 1;
            for (uint32_t m = 1; m < w || m < h; m <<= 1) {
                if (m < w) bit <<= 1;
                if (m < h) { if (v & m) o |= bit; bit <<= 1; }
            }
            sv[v] = o * bpp;
        }
    } else {
        for (unsigned u = 0; u < w; u++) su[u] = u * bpp;
        for (unsigned v = 0; v < h; v++) sv[v] = v * tv.pitch;
    }
    {  // the whole image inside RAM and the usual texel size: the specialised loop
        const uint32_t start = tv.base & (ram_size - 1);
        const uint64_t end = (uint64_t)start + sv[h - 1] + su[w - 1] + bpp;
        if (fast_decode && kind_bpp[kind] == bpp && end <= ram_size) {
            uint32_t pal[256];
            if (kind == PAL8)
                for (unsigned i = 0; i < 256; i++) pal[i] = ram32(pal_at + 4 * i);
            rows_for[kind](ram + start, su.data(), sv.data(), w, h, dst, dst_pitch, pal);
            return true;
        }
    }
    static uint8_t s5[32], s6[64], s4[16];  // n-bit -> 8-bit, rounded as (x / max) * 255 + 0.5
    if (!s5[31]) {
        for (int i = 0; i < 32; i++) s5[i] = (uint8_t)((i * 510 + 31) / 62);
        for (int i = 0; i < 64; i++) s6[i] = (uint8_t)((i * 510 + 63) / 126);
        for (int i = 0; i < 16; i++) s4[i] = (uint8_t)((i * 510 + 15) / 30);
    }
    const uint32_t mask = ram_size - 1, base = tv.base;
    for (unsigned v = 0; v < h; v++) {
        uint8_t *o = dst + (size_t)v * dst_pitch;
        const uint32_t row = base + sv[v];
        for (unsigned u = 0; u < w; u++, o += 4) {
            const uint32_t pa = row + su[u];
            uint32_t b0 = ram[pa & mask], b1 = 0, b2 = 0, b3 = 0;
            if (bpp >= 2) b1 = ram[(pa + 1) & mask];
            if (bpp == 4) b2 = ram[(pa + 2) & mask], b3 = ram[(pa + 3) & mask];
            const uint32_t p16 = b0 | b1 << 8;
            uint32_t r, g, bl, al;
            switch (kind) {
            case ARGB: r = b2, g = b1, bl = b0, al = b3; break;
            case XRGB: r = b2, g = b1, bl = b0, al = 255; break;
            case ABGR: r = b0, g = b1, bl = b2, al = b3; break;
            case BGRA: r = b1, g = b2, bl = b3, al = b0; break;
            case RGBA: r = b3, g = b2, bl = b1, al = b0; break;
            case R5G6B5: r = s5[(p16 >> 11) & 31], g = s6[(p16 >> 5) & 63], bl = s5[p16 & 31], al = 255; break;
            case R6G5B5: {
                uint32_t r6 = (p16 >> 10) & 0x3F, g5 = (p16 >> 5) & 0x1F, b5 = p16 & 0x1F;
                r = (r6 << 2) | (r6 >> 4), g = (g5 << 3) | (g5 >> 2), bl = (b5 << 3) | (b5 >> 2), al = 255;
                break;
            }
            case A1R5G5B5: r = s5[(p16 >> 10) & 31], g = s5[(p16 >> 5) & 31], bl = s5[p16 & 31], al = (p16 >> 15) ? 255 : 0; break;
            case X1R5G5B5: r = s5[(p16 >> 10) & 31], g = s5[(p16 >> 5) & 31], bl = s5[p16 & 31], al = 255; break;
            case A4R4G4B4: r = s4[(p16 >> 8) & 15], g = s4[(p16 >> 4) & 15], bl = s4[p16 & 15], al = s4[p16 >> 12]; break;
            case Y8: r = g = bl = b0, al = 255; break;
            case A8: r = g = bl = 255, al = b0; break;
            case AY8: r = g = bl = al = b0; break;
            case G8B8: r = b0, g = b1, bl = b0, al = b1; break;
            case R8B8: r = b1, g = b0, bl = b0, al = b1; break;
            case A8Y8: r = g = bl = b0, al = b1; break;
            case Y16: r = 255, g = b1, bl = b0, al = 255; break;
            default: {  // PAL8
                uint32_t c = ram32(pal_at + 4 * b0);
                r = (c >> 16) & 0xFF, g = (c >> 8) & 0xFF, bl = c & 0xFF, al = c >> 24;
                break;
            }
            }
            o[0] = (uint8_t)r, o[1] = (uint8_t)g, o[2] = (uint8_t)bl, o[3] = (uint8_t)al;
        }
    }
    return true;
}

void Nv2a::sample_texture(unsigned i, const float tc[4], float out[4], int face, bool normalized)
{
    TexView tv = tex_view(i);
    if (face > 0) {  // cube faces follow each other, each with its mip chain, 128-byte aligned
        uint32_t len = 0, levels = (tv.t[1] >> 16) & 0xF;
        for (uint32_t l = 0; l < (levels ? levels : 1); l++) {
            uint32_t lw = std::max(1u, tv.w >> l), lh = std::max(1u, tv.h >> l);
            len += tv.dxt ? std::max(1u, lw / 4) * std::max(1u, lh / 4) * (tv.color == 0x0C ? 8 : 16) : lw * lh * tv.bpp;
        }
        tv.base += face * ((len + 127) & ~127u);
    }
    // level of detail: log2 of the texel footprint (lod_[i], from the rasterizer) + bias, clamped; above 0 the min
    // filter applies and may pick or blend mip levels
    const uint32_t *t = tv.t;
    float lod = lod_[i];
    unsigned levels = std::max(1u, (t[1] >> 16) & 0xF), minf = (tv.filter >> 16) & 0xFF;
    bool nearest = ((tv.filter >> 24) & 0xF) == 1 || (tv.color >= 0x2A && tv.color <= 0x31);  // depth: point
    if (!std::isnan(lod) && !tv.linear_layout && !tv.border) {
        int bias = (int)((tv.filter & 0x1FFF) << 19) >> 19;
        float minc = ((t[3] >> 18) & 0xFFF) / 256.0f, maxc = ((t[3] >> 6) & 0xFFF) / 256.0f;
        lod += bias / 256.0f;
        if (lod > maxc) lod = maxc;
        if (lod < minc) lod = minc;
        if (lod > 0) {
            nearest = minf == 1 || minf == 3 || minf == 5;
            float l = std::min(lod, (float)(levels - 1));
            if (minf == 3 || minf == 4) l = floorf(l + 0.5f);
            else if (minf != 5 && minf != 6) l = 0;
            int l0 = (int)l;
            float frac = l - l0;
            sample_view(level_view(tv, l0), tc, out, normalized, nearest);
            if (frac > 0 && l0 + 1 < (int)levels) {
                float o2[4];
                sample_view(level_view(tv, l0 + 1), tc, o2, normalized, nearest);
                for (int k = 0; k < 4; k++) out[k] += (o2[k] - out[k]) * frac;
            }
            return;
        }
    }
    sample_view(tv, tc, out, normalized, nearest);
}

Nv2a::TexView Nv2a::level_view(TexView tv, int l)
{
    for (int k = 0; k < l; k++) {
        uint32_t lw = std::max(1u, tv.w >> k), lh = std::max(1u, tv.h >> k), ld = std::max(1u, tv.d >> k);
        tv.base += (tv.dxt ? std::max(1u, lw / 4) * std::max(1u, lh / 4) * (tv.color == 0x0C ? 8 : 16) : lw * lh * tv.bpp) * ld;
    }
    tv.w = std::max(1u, tv.w >> l), tv.h = std::max(1u, tv.h >> l), tv.d = std::max(1u, tv.d >> l);
    tv.ld = std::max(1u, tv.ld >> l);
    tv.lw = tv.w, tv.lh = tv.h;
    if (!tv.dxt) tv.pitch = tv.w * tv.bpp;
    return tv;
}

void Nv2a::sample_view(const TexView &tv, const float tc[4], float out[4], bool normalized, bool nearest)
{
    const uint32_t *t = tv.t;
    unsigned w = tv.w, h = tv.h;
    uint32_t address = tv.address;
    bool linear_layout = tv.linear_layout;
    auto texel = [&](int u, int v, float c[4]) { tex_texel(tv, u, v, c); };
    float q = tc[3] != 0 ? tc[3] : 1.0f;
    float s = tc[0] / q, tt = tc[1] / q;
    if (!linear_layout || normalized) { s *= (float)tv.lw; tt *= (float)tv.lh; }  // normalized coordinates
    if (tv.border) { s += 4.0f; tt += 4.0f; }
    const bool border_texels = tv.border;  // clamp-to-border reads the stored border, not the border colour
    auto addr = [border_texels](int c, unsigned size, unsigned mode, bool &border) {
        int n = (int)size;
        if (mode == 4 && border_texels) mode = 3;
        switch (mode) {
        case 1: c %= n; if (c < 0) c += n; return c;  // wrap
        case 2: { int p = c % (2 * n); if (p < 0) p += 2 * n; return p < n ? p : 2 * n - 1 - p; }  // mirror
        case 4: if (c < 0 || c >= n) border = true; return c < 0 ? 0 : c >= n ? n - 1 : c;
        default: return c < 0 ? 0 : c >= n ? n - 1 : c;  // clamp
        }
    };
    unsigned au = address & 0xF, av = (address >> 8) & 0xF, ap = (address >> 16) & 0xF;
    if (tv.d > 1) {  // volume texture: r selects the slice (nearest, or blended between two slices)
        float r = tc[2] / q * (float)tv.ld + (tv.border ? 4.0f : 0.0f);
        float fs = s - 0.5f, ft = tt - 0.5f, fr = r - 0.5f;
        auto at = [&](int u, int v, int pz, float *c) {
            bool border = false;
            u = addr(u, w, au, border), v = addr(v, h, av, border), pz = addr(pz, tv.d, ap, border);
            if (border) argb_to_vec(t[9], c);
            else tex_texel(tv, u, v, c, pz);
        };
        if (nearest) { at((int)floorf(s), (int)floorf(tt), (int)floorf(r), out); return; }
        int u0 = (int)floorf(fs), v0 = (int)floorf(ft), p0 = (int)floorf(fr);
        float a = fs - u0, b = ft - v0, g = fr - p0;
        float acc[4] = {};
        for (int k = 0; k < 8; k++) {
            float c[4], wgt = ((k & 1) ? a : 1 - a) * ((k & 2) ? b : 1 - b) * ((k & 4) ? g : 1 - g);
            at(u0 + (k & 1), v0 + ((k >> 1) & 1), p0 + (k >> 2), c);
            for (int j = 0; j < 4; j++) acc[j] += c[j] * wgt;
        }
        memcpy(out, acc, sizeof acc);
        return;
    }
    if (nearest) {  // nearest
        bool border = false;
        int u = addr((int)floorf(s), w, au, border), v = addr((int)floorf(tt), h, av, border);
        if (border) argb_to_vec(t[9], out);
        else texel(u, v, out);
        return;
    }
    // bilinear (tent and the convolution filters)
    float fs = s - 0.5f, ft = tt - 0.5f;
    int u0 = (int)floorf(fs), v0 = (int)floorf(ft);
    float a = fs - (float)u0, bfrac = ft - (float)v0;
    float c00[4], c10[4], c01[4], c11[4];
    float *cs[4] = {c00, c10, c01, c11};
    for (int k = 0; k < 4; k++) {
        bool border = false;
        int u = addr(u0 + (k & 1), w, au, border), v = addr(v0 + (k >> 1), h, av, border);
        if (border) argb_to_vec(t[9], cs[k]);
        else texel(u, v, cs[k]);
    }
    for (int k = 0; k < 4; k++) {
        float top = c00[k] * (1 - a) + c10[k] * a, bot = c01[k] * (1 - a) + c11[k] * a;
        out[k] = top * (1 - bfrac) + bot * bfrac;
    }
}


}  // namespace olive
