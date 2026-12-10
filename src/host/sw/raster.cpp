// Software renderer: primitive assembly and the fixed-point rasterizer
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include "host/sw/sw_internal.h"

namespace olive {

// ---------------------------------------------------------------- primitive assembly
void Nv2a::flush_prims()
{
    // with a hardware backend, the triangles are collected (after culling) and drawn in one batch; if the
    // backend cannot draw this state, they go through the software rasterizer after all
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    hw_capture_ = hw != nullptr;
    hw_tris_.clear();
    flush_prims_sw();
    hw_capture_ = false;
    if (hw && !hw_tris_.empty() && !(split_ ? split_draw_tris(hw_tris_) : hw->draw(*this, hw_tris_))) {
        // the software rasterizer writes guest RAM: the backend's results must be there first (and its copies
        // reload from RAM afterwards), or the next sync overwrites these pixels
        sw_fallbacks++;
        hw_sync_if_pending(PS_SWTRIS);
        triangles -= hw_tris_.size() / 3;
        for (size_t i = 0; i + 2 < hw_tris_.size(); i += 3) raster_triangle(hw_tris_[i], hw_tris_[i + 1], hw_tris_[i + 2], false);
        if (ram_watch) {  // the surfaces the software rasterizer wrote (they may be read as textures later)
            uint32_t fmt = kelvin_[0x208 >> 2], pitch = kelvin_[0x20C >> 2], cv = kelvin_[0x204 >> 2], base, lim;
            int y1 = (int)((cv & 0xFFFF) + (cv >> 16)) * (((fmt >> 12) & 0xF) == 2 ? 2 : 1);
            if (dma_object(kelvin_[0x194 >> 2], base, lim)) ram_written(base + kelvin_[0x210 >> 2], surface_span(pitch & 0xFFFF, 4, y1));
            if (dma_object(kelvin_[0x198 >> 2], base, lim)) ram_written(base + kelvin_[0x214 >> 2], surface_span(pitch >> 16, 4, y1));
        }
    }
    hw_tris_.clear();
    if (prof_clock) prof_draw(prof_clock() - t0);
}

void Nv2a::flush_prims_sw()
{
    const std::vector<Vtx> &p = prim_;
    size_t n = p.size();
    switch (prim_mode_) {
    case 5: for (size_t i = 0; i + 2 < n; i += 3) raster_triangle(p[i], p[i + 1], p[i + 2]); break;  // triangles
    case 6:  // triangle strip
        for (size_t i = 0; i + 2 < n; i++)
            if (i & 1) raster_triangle(p[i + 1], p[i], p[i + 2]);
            else raster_triangle(p[i], p[i + 1], p[i + 2]);
        break;
    case 7: case 10: for (size_t i = 1; i + 1 < n; i++) raster_triangle(p[0], p[i], p[i + 1]); break;  // fan, polygon
    case 8:  // quads
        for (size_t i = 0; i + 3 < n; i += 4) { raster_triangle(p[i], p[i + 1], p[i + 2]); raster_triangle(p[i], p[i + 2], p[i + 3]); }
        break;
    case 9:  // quad strip
        for (size_t i = 0; i + 3 < n; i += 2) { raster_triangle(p[i], p[i + 1], p[i + 3]); raster_triangle(p[i], p[i + 3], p[i + 2]); }
        break;
    case 1: for (size_t i = 0; i < n; i++) draw_point(p[i]); break;  // points
    case 2: case 3: case 4:  // lines, line loop, line strip
        if (prim_mode_ == 2) for (size_t i = 0; i + 1 < n; i += 2) draw_line(p[i], p[i + 1]);
        else {
            for (size_t i = 0; i + 1 < n; i++) draw_line(p[i], p[i + 1]);
            if (prim_mode_ == 3 && n > 2) draw_line(p[n - 1], p[0]);
        }
        break;
    default:
        if (n && warn_once(0x20000 | prim_mode_)) olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[pgraph] primitive %u not implemented\n", prim_mode_);
        break;
    }
    prim_.clear();
}

// ---------------------------------------------------------------- rasterizer
// a point: a size x size square (SET_POINT_SIZE in 1/8 pixels), flat attributes
void Nv2a::draw_point(const Vtx &v)
{
    uint32_t ps = kelvin_[0x43C >> 2];
    int32_t half = ps > 8 ? (int32_t)ps : 8;  // half the size in 1/16 pixels
    Vtx q[4];
    for (int k = 0; k < 4; k++) {
        q[k] = v;
        q[k].x += (k == 1 || k == 2) ? half : -half;
        q[k].y += (k >= 2) ? half : -half;
    }
    raster_triangle(q[0], q[1], q[2], false);
    raster_triangle(q[0], q[2], q[3], false);
}

// a line: a one pixel wide quad across the minor axis
void Nv2a::draw_line(const Vtx &a, const Vtx &b)
{
    int32_t dx = b.x - a.x, dy = b.y - a.y;
    bool xmajor = (dx < 0 ? -dx : dx) >= (dy < 0 ? -dy : dy);
    Vtx q[4] = {a, a, b, b};
    int32_t o = 8;
    if (xmajor) { q[0].y -= o; q[1].y += o; q[2].y += o; q[3].y -= o; }
    else { q[0].x -= o; q[1].x += o; q[2].x += o; q[3].x -= o; }
    raster_triangle(q[0], q[1], q[2], false);
    raster_triangle(q[0], q[2], q[3], false);
}

void Nv2a::raster_triangle(const Vtx &v0, const Vtx &v1, const Vtx &v2, bool cull)
{
    triangles++;
    int64_t area = (int64_t)(v1.x - v0.x) * (v2.y - v0.y) - (int64_t)(v1.y - v0.y) * (v2.x - v0.x);
    if (area == 0) return;
    // facing: counter-clockwise on screen (y down) has area < 0
    if (cull) {  // a real triangle (not a point / line quad): culling, then the polygon mode of its face
        bool ccw = area < 0, front_ccw = kelvin_[K_FRONT_FACE >> 2] == 0x901;
        bool front = ccw == front_ccw;
        uint32_t cullf = kelvin_[K_CULL_FACE >> 2];
        if (kelvin_[K_CULL_ENABLE >> 2] && (cullf == 0x408 || (cullf == 0x404 && front) || (cullf == 0x405 && !front))) return;
        uint32_t mode = kelvin_[(front ? 0x38C : 0x390) >> 2];
        if (mode == 0x1B01) {  // GL_LINE: the three edges
            const Vtx *e[3] = {&v0, &v1, &v2};
            for (int k = 0; k < 3; k++) draw_line(*e[k], *e[(k + 1) % 3]);
            triangles--;
            return;
        }
        if (mode == 0x1B00) {  // GL_POINT: the three corners
            draw_point(v0), draw_point(v1), draw_point(v2);
            triangles--;
            return;
        }
    }
    if (hw_capture_) {  // the hardware backend draws it (flush_prims hands the list over)
        hw_tris_.push_back(v0);
        hw_tris_.push_back(v1);
        hw_tris_.push_back(v2);
        return;
    }
    if (!zclear_.empty()) apply_zeta_clear();  // the software rasterizer tests against guest Z
    const Vtx *p[3] = {&v0, &v1, &v2};
    uint32_t fmt = kelvin_[K_SURFACE_FORMAT >> 2];
    // anti-aliased surfaces are supersampled: 2x1 (centre + corner) or 2x2 (square offset); positions and the
    // clip are scaled onto the larger surface
    unsigned aa = (fmt >> 12) & 0xF;
    int sx = aa ? 2 : 1, sy = aa == 2 ? 2 : 1;
    Vtx sv[3];
    if (aa) {
        for (int k = 0; k < 3; k++) { sv[k] = *p[k]; sv[k].x *= sx; sv[k].y *= sy; p[k] = &sv[k]; }
        area *= sx * sy;
    }
    if (area < 0) { std::swap(p[1], p[2]); area = -area; }  // make the edge functions positive inside
    uint32_t ch = kelvin_[K_CLIP_H >> 2], cv = kelvin_[K_CLIP_V >> 2];
    int cx0 = (ch & 0xFFFF) * sx, cx1 = cx0 + (int)(ch >> 16) * sx, cy0 = (cv & 0xFFFF) * sy, cy1 = cy0 + (int)(cv >> 16) * sy;
    int32_t minx = std::min(p[0]->x, std::min(p[1]->x, p[2]->x)), maxx = std::max(p[0]->x, std::max(p[1]->x, p[2]->x));
    int32_t miny = std::min(p[0]->y, std::min(p[1]->y, p[2]->y)), maxy = std::max(p[0]->y, std::max(p[1]->y, p[2]->y));
    int x0 = std::max(cx0, (int)((minx - 8) >> 4)), x1 = std::min(cx1 - 1, (int)((maxx + 8) >> 4) + 1);
    int y0 = std::max(cy0, (int)((miny - 8) >> 4)), y1 = std::min(cy1 - 1, (int)((maxy + 8) >> 4) + 1);
    if (x0 > x1 || y0 > y1) return;

    uint32_t cbase = 0, zbase = 0, lim;
    unsigned cfmt = fmt & 0xF, zfmt = (fmt >> 4) & 0xF, cbpp = cfmt == 0x9 ? 1 : (cfmt <= 3 || cfmt == 0xA) ? 2 : 4;
    uint32_t cpitch = kelvin_[K_SURFACE_PITCH >> 2] & 0xFFFF, zpitch = kelvin_[K_SURFACE_PITCH >> 2] >> 16;
    bool has_color = cfmt && dma_object(kelvin_[K_DMA_COLOR >> 2], cbase, lim);
    bool has_z = zfmt && dma_object(kelvin_[K_DMA_ZETA >> 2], zbase, lim);
    cbase += kelvin_[K_COLOR_OFFSET >> 2];
    zbase += kelvin_[K_ZETA_OFFSET >> 2];
    bool ztest = has_z && kelvin_[K_DEPTH_TEST_ENABLE >> 2], zwrite = ztest && kelvin_[K_DEPTH_MASK >> 2];
    // stencil (Z24S8 only): func / ref / masks / ops are GL enums
    bool stest = has_z && zfmt == 2 && kelvin_[0x32C >> 2];
    uint32_t sfunc = kelvin_[0x364 >> 2] & 7, sref = kelvin_[0x368 >> 2] & 0xFF, sfmask = kelvin_[0x36C >> 2] & 0xFF;
    uint32_t swmask = kelvin_[0x360 >> 2] & 0xFF, sop_fail = kelvin_[0x370 >> 2], sop_zfail = kelvin_[0x374 >> 2],
             sop_zpass = kelvin_[0x378 >> 2];
    auto compare = [](uint32_t func, uint32_t a, uint32_t b) {
        switch (func) {
        case 0: return false;
        case 1: return a < b;
        case 2: return a == b;
        case 3: return a <= b;
        case 4: return a > b;
        case 5: return a != b;
        case 6: return a >= b;
        default: return true;
        }
    };
    uint32_t zfunc = kelvin_[K_DEPTH_FUNC >> 2] & 7, zmax = zfmt == 2 ? 0xFFFFFF : 0xFFFF;
    bool flat = kelvin_[K_SHADE_MODE >> 2] == 0x1D00;
    bool zpass_on = kelvin_[0x17CC >> 2] != 0;  // occlusion query counting
    bool zreplace = false;  // a DOT_ZW stage replaces the depth after shading
    for (unsigned i = 2; i < 4; i++)
        if (((kelvin_[K_SHADER_STAGE_PROGRAM >> 2] >> (5 * i)) & 0x1F) == 10) zreplace = true;
    float clip_min = bits_f(kelvin_[K_CLIP_MIN >> 2]), clip_max = bits_f(kelvin_[K_CLIP_MAX >> 2]);
    bool zclip = clip_max > clip_min;

    // edge function of edge (a -> b) at sample s: positive on the inside; top-left rule for ties
    auto edge = [](const Vtx *a, const Vtx *b, int64_t sx, int64_t sy) {
        return (int64_t)(b->x - a->x) * (sy - a->y) - (int64_t)(b->y - a->y) * (sx - a->x);
    };
    // area > 0 (after the swap) means p0 -> p1 -> p2 runs clockwise on the y-down screen; edge(a, b) is then
    // positive inside. Top edge: horizontal, running right; left edge: running up.
    auto top_left = [](const Vtx *a, const Vtx *b) {
        int32_t dx = b->x - a->x, dy = b->y - a->y;
        return dy < 0 || (dy == 0 && dx > 0);
    };
    bool tl0 = top_left(p[1], p[2]), tl1 = top_left(p[2], p[0]), tl2 = top_left(p[0], p[1]);
    double inv_area = 1.0 / (double)area;
    double iw[3] = {1.0 / p[0]->w, 1.0 / p[1]->w, 1.0 / p[2]->w};

    // attributes the pixel stage can read: both colors, the enabled texture stages' coordinates, fog
    bool use[NATTR] = {true, true, false, false, true};
    for (unsigned i = 0; i < 4; i++)
        use[A_T0 + i] = ((kelvin_[K_SHADER_STAGE_PROGRAM >> 2] >> (5 * i)) & 0x1F) != 0;
    float attr[NATTR][4] = {};
    ShadeSetup ss;
    shade_setup(ss);
    // stages that need a level of detail: 2D / cube lookups of mipmapped (or LOD-clamped) swizzled textures
    bool need_lod[4] = {};
    bool any_lod = false;
    for (unsigned i = 0; i < 4; i++) {
        lod_[i] = NAN;
        unsigned m = ss.tex_mode[i];
        if (m != 1 && m != 3) continue;
        const uint32_t *t = &kelvin_[(K_TEXTURE + i * 0x40) >> 2];
        if (((t[1] >> 16) & 0xF) > 1 || ((t[3] >> 18) & 0xFFF) || (t[5] & 0x1FFF)) need_lod[i] = any_lod = true;
    }
    // edge functions step by -16*dy per pixel to the right
    const int64_t dx0 = -16 * (int64_t)(p[2]->y - p[1]->y), dx1 = -16 * (int64_t)(p[0]->y - p[2]->y),
                  dx2 = -16 * (int64_t)(p[1]->y - p[0]->y);
    const int64_t dy0 = 16 * (int64_t)(p[2]->x - p[1]->x), dy1 = 16 * (int64_t)(p[0]->x - p[2]->x),
                  dy2 = 16 * (int64_t)(p[1]->x - p[0]->x);
    for (int py = y0; py <= y1; py++) {
        int64_t sy = (int64_t)py * 16 + 8, sx0 = (int64_t)x0 * 16 + 8;
        int64_t r0 = edge(p[1], p[2], sx0, sy), r1 = edge(p[2], p[0], sx0, sy), r2 = edge(p[0], p[1], sx0, sy);
        for (int px = x0; px <= x1; px++, r0 += dx0, r1 += dx1, r2 += dx2) {
            int64_t e0 = r0, e1 = r1, e2 = r2;
            if ((e0 | e1 | e2) < 0) continue;
            if ((e0 == 0 && !tl0) || (e1 == 0 && !tl1) || (e2 == 0 && !tl2)) continue;
            double b0 = e0 * inv_area, b1 = e1 * inv_area, b2 = e2 * inv_area;
            // base + deltas: constant values interpolate exactly
            double z = p[0]->z + b1 * ((double)p[1]->z - p[0]->z) + b2 * ((double)p[2]->z - p[0]->z);
            if (zclip && (z < clip_min || z > clip_max)) continue;
            uint32_t zi = z <= 0 ? 0 : z >= zmax ? zmax : (uint32_t)z;
            uint32_t zpa = 0, zold = 0, zraw = 0;
            bool zpass = true;
            if (ztest || stest) {
                zpa = zbase + surf_offset(px, py, zpitch, zfmt == 2 ? 4 : 2);
                zraw = zfmt == 2 ? ram32(zpa) : (ram[zpa & (ram_size - 1)] | ram[(zpa + 1) & (ram_size - 1)] << 8);
                zold = zfmt == 2 ? zraw >> 8 : zraw;
                if (ztest) zpass = compare(zfunc, zi, zold);
                if (!zpass && !stest && !zreplace) continue;  // early depth reject (nothing else to update)
            }
            // perspective-correct attributes
            double q0 = b0 * iw[0], q1 = b1 * iw[1], q2 = b2 * iw[2], qs = 1.0 / (q0 + q1 + q2);
            double w1 = q1 * qs, w2 = q2 * qs;
            for (int i = 0; i < NATTR; i++)
                if (use[i]) for (int k = 0; k < 4; k++) {
                    if (flat && i <= A_B1) attr[i][k] = v0.a[i][k];
                    else {
                        double a0 = p[0]->a[i][k];
                        attr[i][k] = (float)(a0 + w1 * (p[1]->a[i][k] - a0) + w2 * (p[2]->a[i][k] - a0));
                    }
                }
            if (any_lod) {
                // texture coordinates one pixel right and one down (perspective-correct) give the footprint
                auto at = [&](double c0, double c1, double c2, unsigned a, float o[4]) {
                    double r0 = c0 * iw[0], r1 = c1 * iw[1], r2 = c2 * iw[2], rs = 1.0 / (r0 + r1 + r2);
                    for (int k = 0; k < 4; k++) {
                        double a0 = p[0]->a[a][k];
                        o[k] = (float)(a0 + r1 * rs * (p[1]->a[a][k] - a0) + r2 * rs * (p[2]->a[a][k] - a0));
                    }
                };
                double ddx0 = dx0 * inv_area, ddx1 = dx1 * inv_area, ddx2 = dx2 * inv_area;
                double ddy0 = dy0 * inv_area, ddy1 = dy1 * inv_area, ddy2 = dy2 * inv_area;
                for (unsigned i = 0; i < 4; i++) {
                    if (!need_lod[i]) continue;
                    float tx[4], ty[4];
                    const float *t0 = attr[A_T0 + i];
                    at(b0 + ddx0, b1 + ddx1, b2 + ddx2, A_T0 + i, tx);
                    at(b0 + ddy0, b1 + ddy1, b2 + ddy2, A_T0 + i, ty);
                    TexView tv = tex_view(i);
                    float sx, tx_, sy, ty_;
                    if (ss.tex_mode[i] == 3) {  // cube: face coordinates on the centre's face
                        float ax = fabsf(t0[0]), ay = fabsf(t0[1]), az = fabsf(t0[2]);
                        int axis = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
                        float ma = fabsf(t0[axis]);
                        if (ma == 0) { lod_[i] = INFINITY; continue; }
                        auto fc = [&](const float *v, float &u, float &w) {
                            float m = fabsf(v[axis]);
                            if (m == 0) m = ma;
                            u = v[(axis + 1) % 3] / m * 0.5f, w = v[(axis + 2) % 3] / m * 0.5f;
                        };
                        float u0, w0, u1, w1, u2, w2;
                        fc(t0, u0, w0), fc(tx, u1, w1), fc(ty, u2, w2);
                        sx = u1 - u0, tx_ = w1 - w0, sy = u2 - u0, ty_ = w2 - w0;
                    } else {
                        float q0 = t0[3] != 0 ? t0[3] : 1, q1 = tx[3] != 0 ? tx[3] : 1, q2 = ty[3] != 0 ? ty[3] : 1;
                        sx = tx[0] / q1 - t0[0] / q0, tx_ = tx[1] / q1 - t0[1] / q0;
                        sy = ty[0] / q2 - t0[0] / q0, ty_ = ty[1] / q2 - t0[1] / q0;
                    }
                    float W = (float)tv.lw, H = (float)tv.lh;
                    float rx = (sx * W) * (sx * W) + (tx_ * H) * (tx_ * H), ry = (sy * W) * (sy * W) + (ty_ * H) * (ty_ * H);
                    float rho2 = std::max(rx, ry);
                    lod_[i] = rho2 > 0 ? 0.5f * log2f(rho2) : -INFINITY;
                }
            }
            float c[4];
            zrep_ = NAN;
            if (!shade(ss, attr, c)) continue;
            if (zreplace && !std::isnan(zrep_)) {  // DOT_ZW: the pixel shader's z / w replaces the depth
                float zr = std::min(std::max(zrep_, 0.0f), (float)zmax);  // in depth buffer units
                zi = (uint32_t)zr;
                if (ztest) zpass = compare(zfunc, zi, zold);
                if (!zpass && !stest) continue;
            }
            if (stest) {
                uint32_t sv = zraw & 0xFF, m = sfmask;
                bool spass = compare(sfunc, sref & m, sv & m);
                uint32_t op = !spass ? sop_fail : !zpass ? sop_zfail : sop_zpass;
                uint32_t nv = sv;
                switch (op) {
                case 0: nv = 0; break;
                case 0x1E01: nv = sref; break;
                case 0x1E02: nv = sv < 255 ? sv + 1 : 255; break;
                case 0x1E03: nv = sv > 0 ? sv - 1 : 0; break;
                case 0x150A: nv = ~sv; break;
                case 0x8507: nv = sv + 1; break;
                case 0x8508: nv = sv - 1; break;
                default: break;  // KEEP
                }
                nv = (sv & ~swmask) | (nv & swmask);
                if ((nv & 0xFF) != sv) { zraw = (zraw & ~0xFFu) | (nv & 0xFF); ram_w32(zpa, zraw); }
                if (!spass || !zpass) continue;
            }
            pixels++;
            if (zpass_on) zpass_count_++;
            if (zwrite) {
                if (zfmt == 2) ram_w32(zpa, (zraw & 0xFF) | zi << 8);
                else { ram[zpa & (ram_size - 1)] = (uint8_t)zi; ram[(zpa + 1) & (ram_size - 1)] = (uint8_t)(zi >> 8); }
            }
            if (!has_color) continue;
            uint32_t cpa = cbase + surf_offset(px, py, cpitch, cbpp);
            uint32_t mask = kelvin_[K_COLOR_MASK >> 2];
            // destination colour (alpha reads 1 where the format stores none, or a fixed one bit)
            auto rb8 = [&](uint32_t a) { return (uint32_t)ram[a & (ram_size - 1)]; };
            uint32_t old = cbpp == 4 ? ram32(cpa) : cbpp == 2 ? rb8(cpa) | rb8(cpa + 1) << 8 : rb8(cpa);
            float d[4];
            switch (cfmt) {
            case 0x1: case 0x2:  // X1R5G5B5 (Z: bit 15 holds alpha >= 0.5)
                d[0] = ((old >> 10) & 31) / 31.0f, d[1] = ((old >> 5) & 31) / 31.0f, d[2] = (old & 31) / 31.0f;
                d[3] = 1.0f;
                break;
            case 0x3:
                d[0] = ((old >> 11) & 31) / 31.0f, d[1] = ((old >> 5) & 63) / 63.0f, d[2] = (old & 31) / 31.0f, d[3] = 1;
                break;
            case 0x9: d[0] = d[1] = 0, d[2] = old / 255.0f, d[3] = 1; break;
            case 0xA: d[0] = 0, d[1] = (old >> 8) / 255.0f, d[2] = (old & 0xFF) / 255.0f, d[3] = 1; break;
            default: argb_to_vec(old, d); break;
            }
            if (kelvin_[K_BLEND_ENABLE >> 2]) {
                    float bc[4];
                    argb_to_vec(kelvin_[K_BLEND_COLOR >> 2], bc);
                    auto factor = [&](uint32_t f, int k, float out[4]) {
                        float a = 1;
                        switch (f) {
                        case 0: a = 0; break;
                        case 1: a = 1; break;
                        case 0x300: a = c[k]; break;
                        case 0x301: a = 1 - c[k]; break;
                        case 0x302: a = c[3]; break;
                        case 0x303: a = 1 - c[3]; break;
                        case 0x304: a = d[3]; break;
                        case 0x305: a = 1 - d[3]; break;
                        case 0x306: a = d[k]; break;
                        case 0x307: a = 1 - d[k]; break;
                        case 0x308: a = k == 3 ? 1 : std::min(c[3], 1 - d[3]); break;
                        case 0x8001: a = bc[k]; break;
                        case 0x8002: a = 1 - bc[k]; break;
                        case 0x8003: a = bc[3]; break;
                        case 0x8004: a = 1 - bc[3]; break;
                        }
                        out[k] = a;
                    };
                    float sf[4], df[4], r[4];
                    for (int k = 0; k < 4; k++) {
                        factor(kelvin_[K_BLEND_SFACTOR >> 2], k, sf);
                        factor(kelvin_[K_BLEND_DFACTOR >> 2], k, df);
                        float s = c[k] * sf[k], t = d[k] * df[k];
                        switch (kelvin_[K_BLEND_EQUATION >> 2]) {
                        case 0x8007: r[k] = std::min(c[k], d[k]); break;
                        case 0x8008: r[k] = std::max(c[k], d[k]); break;
                        case 0x800A: r[k] = s - t; break;
                        case 0x800B: r[k] = t - s; break;
                        default: r[k] = s + t; break;
                        }
                        r[k] = clampf(r[k], 0, 1);
                    }
                    memcpy(c, r, sizeof r);
                }
            auto q = [](float v, float s) { return (uint32_t)(clampf(v, 0, 1) * s + 0.5f); };
            if (cbpp == 4) {
                uint32_t nv = q(c[3], 255) << 24 | q(c[0], 255) << 16 | q(c[1], 255) << 8 | q(c[2], 255);
                uint32_t m = ((mask & 0x01000000) ? 0xFF000000u : 0) | ((mask & 0x00010000) ? 0x00FF0000u : 0) |
                             ((mask & 0x00000100) ? 0x0000FF00u : 0) | ((mask & 0x00000001) ? 0x000000FFu : 0);
                // the O ("one") formats store alpha 0xFF; the Z formats keep the computed alpha
                if (cfmt == 0x5) m |= 0xFF000000u, nv |= 0xFF000000u;
                else if (cfmt == 0x7) m |= 0x80000000u, nv |= 0x80000000u;  // O1A7: top alpha bit one
                ram_w32(cpa, (old & ~m) | (nv & m));
            } else if (cfmt == 0x9) {  // B8: the blue channel only
                if (mask & 0x01) ram[cpa & (ram_size - 1)] = (uint8_t)q(c[2], 255);
            } else if (cfmt == 0xA) {  // G8B8: blue, green bytes
                if (mask & 0x01) ram[cpa & (ram_size - 1)] = (uint8_t)q(c[2], 255);
                if (mask & 0x100) ram[(cpa + 1) & (ram_size - 1)] = (uint8_t)q(c[1], 255);
            } else {
                uint32_t nv = cfmt == 0x3 ? (q(c[0], 31) << 11 | q(c[1], 63) << 5 | q(c[2], 31))  // R5G6B5
                                          : (q(c[0], 31) << 10 | q(c[1], 31) << 5 | q(c[2], 31) |
                                             (cfmt == 0x2 || c[3] >= 0.5f ? 0x8000u : 0));  // X1R5G5B5
                ram[cpa & (ram_size - 1)] = (uint8_t)nv;
                ram[(cpa + 1) & (ram_size - 1)] = (uint8_t)(nv >> 8);
            }
        }
    }
}


}  // namespace olive
