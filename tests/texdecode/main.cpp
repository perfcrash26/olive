// Nv2a::tex_decode (integer RGBA8 decode for the hardware backend) must give exactly what tex_texel gives, scaled to
// 0..255 and rounded like the GX2 upload did: every 2D format it takes, swizzled and linear, square and not.
// Run: tests/texdecode/run.sh
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "hw/nv2a/nv2a.h"

int main()
{
    static olive::Nv2a g;
    std::vector<uint8_t> ram(4u << 20);
    uint32_t seed = 12345;
    for (auto &b : ram) { seed = seed * 1103515245u + 12345u; b = (uint8_t)(seed >> 16); }
    g.ram = ram.data();
    g.ram_size = (uint32_t)ram.size();
    static const struct { unsigned color, bpp; } fmts[] = {
        {0x06, 4}, {0x12, 4}, {0x07, 4}, {0x1E, 4}, {0x3A, 4}, {0x3F, 4}, {0x3B, 4}, {0x40, 4}, {0x3C, 4}, {0x41, 4},
        {0x05, 2}, {0x11, 2}, {0x27, 2}, {0x02, 2}, {0x10, 2}, {0x03, 2}, {0x1C, 2}, {0x04, 2}, {0x1D, 2},
        {0x00, 1}, {0x13, 1}, {0x19, 1}, {0x1F, 1}, {0x01, 1}, {0x1B, 1}, {0x28, 2}, {0x17, 2}, {0x29, 2},
        {0x1A, 2}, {0x20, 2}, {0x32, 2}, {0x35, 2}, {0x0B, 1}, {0x0C, 4}, {0x0E, 4}, {0x0F, 4}};  // DXT1 / 3 / 5 last
    static const unsigned sizes[][2] = {{1, 1}, {4, 4}, {16, 8}, {8, 32}, {64, 64}, {128, 32}, {3, 5}, {100, 30}};
    uint32_t methods[16] = {};
    methods[8] = 0x3000;  // palette offset (DMA A at instance 0: base 0)
    int bad = 0, checked = 0;
    for (int fast = 1; fast >= 0; fast--)  // the per-format loops and the generic one
    for (auto &f : fmts)
        for (auto &sz : sizes)
            for (int linear = 0; linear < 2; linear++) {
                bool pow2 = !(sz[0] & (sz[0] - 1)) && !(sz[1] & (sz[1] - 1));
                if (!linear && !pow2) continue;  // swizzled images are powers of two
                g.fast_decode = fast;
                olive::Nv2a::TexView tv = {};
                tv.t = methods;
                tv.base = 0x10000;
                tv.w = sz[0], tv.h = sz[1], tv.bpp = f.bpp, tv.color = f.color;
                tv.pitch = linear ? (sz[0] * f.bpp + 63) & ~63u : sz[0] * f.bpp;
                tv.linear_layout = linear;
                tv.dxt = f.color == 0x0C || f.color == 0x0E || f.color == 0x0F;
                tv.d = tv.ld = 1;
                tv.lw = tv.w, tv.lh = tv.h;
                std::vector<uint8_t> out(sz[0] * sz[1] * 4);
                if (!g.tex_decode(tv, out.data(), sz[0] * 4)) { printf("format %02x: not decoded\n", f.color); bad++; continue; }
                for (unsigned y = 0; y < sz[1]; y++)
                    for (unsigned x = 0; x < sz[0]; x++) {
                        float c[4];
                        g.tex_texel(tv, (int)x, (int)y, c);
                        for (int q = 0; q < 4; q++) {
                            uint8_t want = (uint8_t)(c[q] * 255.0f + 0.5f), got = out[(y * sz[0] + x) * 4 + q];
                            checked++;
                            if (want != got && bad++ < 20)
                                printf("%s format %02x %ux%u %s (%u,%u) channel %d: tex_texel %u, tex_decode %u\n", fast ? "fast" : "generic", f.color, sz[0], sz[1],
                                       linear ? "linear" : "swizzled", x, y, q, want, got);
                        }
                    }
            }
    printf("texdecode: %d values checked, %d differ: %s\n", checked, bad, bad ? "FAIL" : "PASS");
    return bad != 0;
}
