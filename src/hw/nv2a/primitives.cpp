// NV2A 3D in software: vertex fetch, the vertex program engine, primitive assembly, a fixed-point triangle
// rasterizer (1/16 pixel positions, as the hardware truncates them), texture fetch, register combiners, alpha / depth
// tests, blending and the color write. It renders into guest RAM like the GPU does.
// Every host must produce the same pixels: no fused multiply-add (the pragma below), no host GPU, no threads.
// This file: the 3D methods (immediate attributes, the render method switch); stages in sw_*.cpp.
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include "host/sw/sw_internal.h"

namespace olive {

bool warn_once(uint32_t key)
{
    static uint32_t seen[64];
    static unsigned n;
    for (unsigned i = 0; i < n; i++) if (seen[i] == key) return false;
    if (n < 64) seen[n++] = key;
    return true;
}



// ---------------------------------------------------------------- methods
// legacy immediate-mode attribute methods (0x1500..0x16CC): SET_VERTEX3F/4F, normals, colors, texture
// coordinates, fog, weights. Writing the last position component provokes a vertex.
bool Nv2a::immediate_attr(uint32_t method, uint32_t param)
{
    enum Kind { F, F3W1, F2, S2T, S4, NS, UB };  // F2 / S2T also set z = 0, w = 1; F3W1 sets w = 1
    static const struct { uint32_t base; unsigned words, attr; Kind kind; } t[] = {
        {0x1500, 3, 0, F3W1}, {0x1518, 4, 0, F}, {0x1530, 3, 2, F}, {0x1540, 2, 2, NS}, {0x1550, 4, 3, F},
        {0x1560, 3, 3, F3W1}, {0x156C, 1, 3, UB}, {0x1570, 4, 4, F}, {0x1580, 3, 4, F3W1}, {0x158C, 1, 4, UB},
        {0x1590, 2, 9, F2}, {0x1598, 1, 9, S2T}, {0x15A0, 4, 9, F}, {0x15B0, 2, 9, S4},
        {0x15B8, 2, 10, F2}, {0x15C0, 1, 10, S2T}, {0x15C8, 4, 10, F}, {0x15D8, 2, 10, S4},
        {0x15E0, 2, 11, F2}, {0x15E8, 1, 11, S2T}, {0x15F0, 4, 11, F}, {0x1600, 2, 11, S4},
        {0x1608, 2, 12, F2}, {0x1610, 1, 12, S2T}, {0x1620, 4, 12, F}, {0x1630, 2, 12, S4},
        {0x1698, 1, 5, F}, {0x169C, 1, 1, F}, {0x16A0, 2, 1, F2}, {0x16B0, 3, 1, F3W1}, {0x16C0, 4, 1, F},
    };
    for (const auto &e : t) {
        if (method < e.base || method >= e.base + 4 * e.words) continue;
        unsigned slot = (method - e.base) >> 2;
        float *a = inline_attr_[e.attr];
        sdirty_ia(e.attr);
        switch (e.kind) {
        case F: a[slot] = bits_f(param); break;
        case F3W1: a[slot] = bits_f(param); a[3] = 1; break;
        case F2: a[slot] = bits_f(param); a[2] = 0; a[3] = 1; break;
        case S2T: a[0] = (int16_t)(param & 0xFFFF); a[1] = (int16_t)(param >> 16); a[2] = 0; a[3] = 1; break;
        case S4: a[slot * 2] = (int16_t)(param & 0xFFFF); a[slot * 2 + 1] = (int16_t)(param >> 16); break;
        case NS: {
            float x = (int16_t)(param & 0xFFFF) / 32767.0f, y = (int16_t)(param >> 16) / 32767.0f;
            a[slot * 2] = x < -1 ? -1 : x;
            if (slot * 2 + 1 < 3) a[slot * 2 + 1] = y < -1 ? -1 : y;
            break;
        }
        case UB: for (int c = 0; c < 4; c++) a[c] = ((param >> (8 * c)) & 0xFF) / 255.0f; break;
        }
        if (e.attr == 0 && slot == e.words - 1) emit_vertex(~0u);
        return true;
    }
    return false;
}

// the transform-constant row a fixed-function matrix / vector method writes (rows 0..0x5F), -1 for none
int Nv2a::fixed_row(uint32_t method)
{
    if (method >= 0x440 && method < 0x480) return 0x04 + ((method - 0x440) >> 4);                      // projection
    if (method >= 0x480 && method < 0x580) return 0x08 + ((method - 0x480) >> 6) * 8 + (((method - 0x480) >> 4) & 3);  // modelview
    if (method >= 0x580 && method < 0x680) return 0x0C + ((method - 0x580) >> 6) * 8 + (((method - 0x580) >> 4) & 3);  // inverse
    if (method >= 0x680 && method < 0x6C0) return 0x00 + ((method - 0x680) >> 4);                      // composite
    if (method >= 0x6C0 && method < 0x7C0) return 0x44 + ((method - 0x6C0) >> 6) * 8 + (((method - 0x6C0) >> 4) & 3);  // texture
    if (method >= 0x840 && method < 0x940) return 0x40 + ((method - 0x840) >> 6) * 8 + (((method - 0x840) >> 4) & 3);  // texgen planes
    if (method >= 0x9D0 && method < 0x9E0) return 0x39;  // fog plane
    if (method >= 0xA20 && method < 0xA30) return 0x3B;  // viewport offset
    if (method >= 0xAF0 && method < 0xB00) return 0x3A;  // viewport scale
    if (method >= 0xA50 && method < 0xA60) return 0x38;  // eye position
    return -1;
}

bool Nv2a::render_method(uint32_t method, uint32_t param)
{
    // a direct batch takes indices only: immediate vertex data, inline arrays or array changes inside it fetch what
    // it collected (with the state it was collected under) and finish it the usual way
    if (direct_ && method >= 0x1500 && method < 0x1B00 && method != K_BEGIN_END && method != K_ARRAY_ELEMENT16 &&
        method != K_ARRAY_ELEMENT32 && method != K_DRAW_ARRAYS && method != K_OLIVE_IDXREF)
        undirect();
    if (method >= K_TRANSFORM_PROGRAM && method < K_TRANSFORM_PROGRAM + 0x80) {
        sdirty(SW_VP + (vp_load_ % 136) * 4 + ((method >> 2) & 3));
        vp_[vp_load_ % 136][(method >> 2) & 3] = param;
        vp_gen_++;
        if (((method >> 2) & 3) == 3) vp_load_++;
        return true;
    }
    if (method >= K_TRANSFORM_CONSTANT && method < K_TRANSFORM_CONSTANT + 0x80) {
        sdirty(SW_VC + (vc_load_ % 192) * 4 + ((method >> 2) & 3));
        vc_[vc_load_ % 192][(method >> 2) & 3] = param;
        vc_wrote(vc_load_ % 192);
        if (((method >> 2) & 3) == 3) vc_load_++;
        return true;
    }
    if (method >= K_VERTEX_DATA4F && method < K_VERTEX_DATA4F + 0x100) {
        unsigned a = (method - K_VERTEX_DATA4F) >> 4, c = (method >> 2) & 3;
        sdirty_ia(a);
        inline_attr_[a][c] = bits_f(param);
        if (a == 0 && c == 3) { if (prim_mode_) emit_vertex(~0u); }  // writing the position provokes a vertex
        return true;
    }
    if (method >= K_VERTEX_DATA2F && method < K_VERTEX_DATA2F + 0x80) {
        unsigned a = (method - K_VERTEX_DATA2F) >> 3, c = (method >> 2) & 1;
        sdirty_ia(a);
        inline_attr_[a][c] = bits_f(param);
        if (c == 1) { inline_attr_[a][2] = 0; inline_attr_[a][3] = 1; if (a == 0 && prim_mode_) emit_vertex(~0u); }
        return true;
    }
    if (method >= K_VERTEX_DATA4UB && method < K_VERTEX_DATA4UB + 0x40) {
        unsigned a = (method - K_VERTEX_DATA4UB) >> 2;
        sdirty_ia(a);
        for (int c = 0; c < 4; c++) inline_attr_[a][c] = ((param >> (8 * c)) & 0xFF) / 255.0f;
        if (a == 0 && prim_mode_) emit_vertex(~0u);
        return true;
    }
    // fixed-function matrices and vectors live in the transform constants (rows 0..0x5F)
    {
        const int row = fixed_row(method);
        const unsigned slot = (method >> 2) & 3;
        if (row >= 0) { vc_[row][slot] = param; vc_wrote((unsigned)row); sdirty(SW_VC + row * 4 + slot); return true; }
    }
    if (method >= 0x1500 && method < 0x16D0 && immediate_attr(method, param)) return true;
    if (method >= 0x1900 && method < 0x1940) {  // SET_VERTEX_DATA2S
        unsigned a = (method - 0x1900) >> 2;
        sdirty_ia(a);
        inline_attr_[a][0] = (int16_t)(param & 0xFFFF);
        inline_attr_[a][1] = (int16_t)(param >> 16);
        inline_attr_[a][2] = 0;
        inline_attr_[a][3] = 1;
        if (a == 0) emit_vertex(~0u);
        return true;
    }
    if (method >= 0x1980 && method < 0x1A00) {  // SET_VERTEX_DATA4S_M
        unsigned slot = (method - 0x1980) >> 2, a = slot >> 1, part = slot & 1;
        sdirty_ia(a);
        inline_attr_[a][part * 2] = (int16_t)(param & 0xFFFF);
        inline_attr_[a][part * 2 + 1] = (int16_t)(param >> 16);
        if (a == 0 && part == 1) emit_vertex(~0u);
        return true;
    }
    switch (method) {
    case K_PROGRAM_LOAD: vp_load_ = param; return true;
    case K_CONSTANT_LOAD: vc_load_ = param; return true;
    case K_BEGIN_END:
        if (param != 0 && direct_) undirect();  // a BEGIN without an END: what it collected, as usual
        if (param == 0 && direct_) {  // a direct batch: the backend reads the arrays itself
            const uint64_t t0 = prof_clock ? prof_clock() : 0;
            // the index range found here, on the parser (core 2 has slack; the scan was ~1.7 us a draw on the submitter)
            uint32_t imin = ~0u, imax = 0;
            for (uint32_t v : didx_) imin = std::min(imin, v), imax = std::max(imax, v);
            if (didx_.size() >= 3 && (split_ ? split_draw_arrays(didx_.data(), didx_.size(), prim_mode_, imin, imax)
                                          : hw->draw_arrays(*this, didx_.data(), didx_.size(), prim_mode_, imin, imax))) {
                direct_draws++, direct_vertices += didx_.size(), gpu_vs_vertices += didx_.size(), vertices += didx_.size();
                didx_.clear();
                direct_ = false;
                inline_buf_.clear();
                prim_mode_ = 0;
                if (prof_clock) prof_draw(prof_clock() - t0);
                return true;
            }
            direct_fallbacks++;
            undirect();
        }
        // a whole batched primitive (every vertex still untransformed) to the GPU vertex program: filled triangles only
        if (param == 0 && hw && prim_.empty() && vbatch_.size() >= 3 * 64 && prim_mode_ >= 5 && prim_mode_ <= 10 &&
            kelvin_[0x38C >> 2] != 0x1B00 && kelvin_[0x38C >> 2] != 0x1B01 && kelvin_[0x390 >> 2] != 0x1B00 &&
            kelvin_[0x390 >> 2] != 0x1B01) {
            const uint64_t t0 = prof_clock ? prof_clock() : 0;
            const size_t n = vbatch_.size() / 64;
            // split: the checks draw_impl would refuse on, here (the submitter cannot hand a draw back)
            if (split_ ? n <= 65535 && program_gpu_ok() && split_draw_program(vbatch_.data(), n, prim_mode_)
                       : hw->draw_program(*this, vbatch_.data(), n, prim_mode_)) {
                gpu_vs_vertices += n, vertices += n;
                vbatch_.clear();
                inline_buf_.clear();
                prim_mode_ = 0;
                if (prof_clock) prof_draw(prof_clock() - t0);
                return true;
            }
        }
        if (!vbatch_.empty()) run_vertex_batch();
        if (param == 0) flush_prims();
        else prim_.clear();
        inline_buf_.clear();
        prim_mode_ = param;
        // a filled-triangle batch the GPU vertex program can take: collect its indices only
        direct_ = param && hw && param >= 5 && param <= 10 &&
                  (kelvin_[K_TRANSFORM_EXECUTION_MODE >> 2] & 3) == 2 && kelvin_[0x38C >> 2] != 0x1B00 &&
                  kelvin_[0x38C >> 2] != 0x1B01 && kelvin_[0x390 >> 2] != 0x1B00 && kelvin_[0x390 >> 2] != 0x1B01 &&
                  !program_writes_constants();
        didx_.clear();
        return true;
    case K_DRAW_ARRAYS: {
        uint32_t start = param & 0xFFFFFF, count = (param >> 24) + 1;
        for (uint32_t i = 0; i < count; i++) emit_vertex(start + i);
        return true;
    }
    case K_ARRAY_ELEMENT16: emit_vertex(param & 0xFFFF); emit_vertex(param >> 16); return true;
    case K_ARRAY_ELEMENT32: emit_vertex(param); return true;
    case K_OLIVE_IDXREF:  // D2: a draw's indices from the host index ring (out of order or missing: counted, draw dropped)
        idx_ring.take(param, [this](uint32_t v) { emit_vertex(v); });
        return true;
    case K_INLINE_ARRAY: inline_array_word(param); return true;
    default: return false;
    }
}


}  // namespace olive
