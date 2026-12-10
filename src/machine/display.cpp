// The displayed image as the host sees it: the scanout surface (AvSetDisplayMode / PCRTC), its hash (host vs
// console comparisons) and PPM screenshots with the video overlay composited.
#include "machine/machine.h"

#include <stdio.h>
#include <stdlib.h>

namespace olive {

bool Machine::display(uint32_t &addr, unsigned &w, unsigned &h, unsigned &pitch, unsigned &bpp)
{
    uint32_t fb = gpu.fb_start() ? gpu.fb_start() : av.fb;
    if (!av.pitch || !fb) return false;
    pitch = av.pitch;
    // 32-bit: LIN_A8R8G8B8 0x12, LIN_X8R8G8B8 0x1E (and the swizzled 0x06 / 0x07); else 16-bit (R5G6B5 0x11, X1R5G5B5)
    bpp = (av.format == 0x12 || av.format == 0x1E || av.format == 0x06 || av.format == 0x07) ? 4 : 2;
    w = pitch / bpp;
    h = w == 1280 ? 720 : w == 1920 ? 1080 : 480;
    addr = fb & 0x7FFFFFFFu;
    return true;
}

uint32_t Machine::display_hash()
{
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!display(fb, w, h, pitch, bpp)) return 0;
    uint32_t hash = 2166136261u;
    for (unsigned y = 0; y < h; y++) {
        const uint8_t *row = ptr(fb + y * pitch, w * bpp);
        if (!row) return 0;
        for (unsigned i = 0; i < w * bpp; i++) hash = (hash ^ row[i]) * 16777619u;
    }
    return hash;
}

// one overlay pixel at (dx, dy) inside its output rectangle: nearest texel of the YUV 4:2:2 surface, BT.601
void Machine::overlay_pixel(const Nv2a::Overlay &ov, uint32_t dx, uint32_t dy, uint8_t rgb[3])
{
    uint32_t sx = (uint32_t)((((uint64_t)ov.s0 << 16) + (uint64_t)dx * ov.ds_dx) >> 20);  // S is 12.4: << 16 = 20-bit fraction
    uint32_t sy = (uint32_t)((((uint64_t)ov.t0 << 17) + (uint64_t)dy * ov.dt_dy) >> 20);  // T is 12.3
    if (sx >= ov.in_w) sx = ov.in_w - 1;
    if (sy >= ov.in_h) sy = ov.in_h - 1;
    const uint32_t a = ov.addr + sy * ov.pitch + (sx & ~1u) * 2;
    const uint8_t *p = ptr(a, 4);
    if (!p) { rgb[0] = rgb[1] = rgb[2] = 0; return; }
    // YUY2 (Y0 U Y1 V) or UYVY (U Y0 V Y1)
    const int yv = ov.uyvy ? p[(sx & 1) ? 3 : 1] : p[(sx & 1) ? 2 : 0];
    const int u = (ov.uyvy ? p[0] : p[1]) - 128, v = (ov.uyvy ? p[2] : p[3]) - 128;
    const float yy = 1.164f * (float)(yv - 16);
    const float c[3] = {yy + 1.596f * (float)v, yy - 0.392f * (float)u - 0.813f * (float)v, yy + 2.017f * (float)u};
    for (int i = 0; i < 3; i++) rgb[i] = (uint8_t)(c[i] < 0 ? 0 : c[i] > 255 ? 255 : (int)c[i]);
}

bool Machine::screenshot_ppm(const char *path)
{
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!display(fb, w, h, pitch, bpp)) return false;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    const Nv2a::Overlay ov = gpu.overlay();
    static const bool ov_trace = getenv("OLIVE_TRACE_OVERLAY") != nullptr;
    if (ov_trace)
    {
        uint32_t nz = 0;
        for (uint32_t i = 0; ov.active && i < ov.pitch * ov.in_h; i += 4) nz += rd32(ov.addr + i) != 0;
        logf("[video] overlay surface: %u non-zero words, first %08x %08x", nz, rd32(ov.addr), rd32(ov.addr + 4));
        logf("[video] overlay %d: addr %08x pitch %u %s in %ux%u at %u/16,%u/8 step %08x %08x out %u,%u %ux%u key %d %08x", ov.active, ov.addr,
             ov.pitch, ov.uyvy ? "UYVY" : "YUY2", ov.in_w, ov.in_h, ov.s0, ov.t0, ov.ds_dx, ov.dt_dy, ov.out_x, ov.out_y, ov.out_w, ov.out_h,
             ov.keyed, ov.key);
    }
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            uint32_t a = (fb & 0x7FFFFFFFu) + y * pitch + x * bpp;
            uint8_t rgb[3];
            const uint32_t raw = bpp == 4 ? rd32(a) & 0xFFFFFFu : rd16(a);
            if (ov.active && x - ov.out_x < ov.out_w && y - ov.out_y < ov.out_h && (!ov.keyed || raw == (ov.key & (bpp == 4 ? 0xFFFFFFu : 0xFFFFu)))) {
                overlay_pixel(ov, x - ov.out_x, y - ov.out_y, rgb);  // the video overlay, composited at scanout
                fwrite(rgb, 1, 3, f);
                continue;
            }
            if (bpp == 4) { uint32_t p = rd32(a); rgb[0] = (uint8_t)(p >> 16); rgb[1] = (uint8_t)(p >> 8); rgb[2] = (uint8_t)p; }
            else {
                uint16_t p = rd16(a);
                if (av.format == 0x11) { rgb[0] = (uint8_t)((p >> 11) << 3); rgb[1] = (uint8_t)(((p >> 5) & 63) << 2); rgb[2] = (uint8_t)((p & 31) << 3); }
                else { rgb[0] = (uint8_t)(((p >> 10) & 31) << 3); rgb[1] = (uint8_t)(((p >> 5) & 31) << 3); rgb[2] = (uint8_t)((p & 31) << 3); }
            }
            fwrite(rgb, 1, 3, f);
        }
    fclose(f);
    return true;
}

}  // namespace olive
