// Software renderer: register combiners and the per-pixel stages
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include "host/sw/sw_internal.h"

namespace olive {

// ---------------------------------------------------------------- register combiners

void Nv2a::shade_setup(ShadeSetup &s)
{
    uint32_t prog = kelvin_[K_SHADER_STAGE_PROGRAM >> 2];
    for (unsigned i = 0; i < 4; i++) {
        unsigned mode = (prog >> (5 * i)) & 0x1F;
        bool enabled = kelvin_[((K_TEXTURE + i * 0x40) >> 2) + 3] & 0x40000000u;
        // pass-through and clip-plane stages read no texture; the others need the stage enabled
        s.tex_mode[i] = (mode == 4 || mode == 5 || enabled) ? mode : 0;
        static const bool known[32] = {true, true, true, true, true, true, true, true, false, true, true, true,
                                       true, true, true, true, true, true, true};
        if (!known[s.tex_mode[i]] && warn_once(0x50000 | mode)) olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[pgraph] texture mode %u not implemented\n", mode);
    }
    s.r0a_t0 = prog & 0x1F;
    argb_to_vec(kelvin_[K_FOG_COLOR >> 2], s.fog);
    std::swap(s.fog[0], s.fog[2]);  // SET_FOG_COLOR is ABGR
    uint32_t ctl = kelvin_[K_COMBINER_CONTROL >> 2];
    s.stages = std::min(ctl & 0xFFu, 8u);
    s.mux_msb = ctl & 0x100;
    bool unique_c0 = ctl & 0x1000, unique_c1 = ctl & 0x10000;
    for (unsigned st = 0; st < s.stages; st++) {
        argb_to_vec(kelvin_[(K_COMBINER_FACTOR0 >> 2) + (unique_c0 ? st : 0)], s.c0[st]);
        argb_to_vec(kelvin_[(K_COMBINER_FACTOR1 >> 2) + (unique_c1 ? st : 0)], s.c1[st]);
        s.icw[st][0] = kelvin_[(K_COLOR_ICW >> 2) + st];
        s.icw[st][1] = kelvin_[(K_ALPHA_ICW >> 2) + st];
        s.ocw[st][0] = kelvin_[(K_COLOR_OCW >> 2) + st];
        s.ocw[st][1] = kelvin_[(K_ALPHA_OCW >> 2) + st];
    }
    s.f0 = kelvin_[K_SPECFOG_CW0 >> 2];
    s.f1 = kelvin_[K_SPECFOG_CW1 >> 2];
    s.final_on = s.f0 || s.f1;
    argb_to_vec(kelvin_[K_SPECFOG_FACTOR0 >> 2], s.fc0);
    argb_to_vec(kelvin_[K_SPECFOG_FACTOR1 >> 2], s.fc1);
    s.alpha_test = kelvin_[K_ALPHA_TEST_ENABLE >> 2];
    s.alpha_func = kelvin_[K_ALPHA_FUNC >> 2] & 7;
    s.alpha_ref = (int)kelvin_[K_ALPHA_REF >> 2];
    s.dot_other = (kelvin_[0x1E74 >> 2] & 0xFFF) | (kelvin_[0x1E78 >> 2] & 0xFFFF000);
    for (int k = 0; k < 3; k++) s.eye[k] = bits_f(kelvin_[(0x181C >> 2) + k]);
}

bool Nv2a::shade(const ShadeSetup &S, const float attr[NATTR][4], float out[4])
{
    float reg[16][4] = {};
    float dots[4] = {};  // per-stage dot products of the dot-product texture modes
    // SHADERCTL: dot RGB mappings (bits 0..11, SET_DOT_RGBMAPPING) | other-stage inputs (bits 12..27)
    uint32_t other = (kelvin_[0x1E74 >> 2] & 0xFFF) | (kelvin_[0x1E78 >> 2] & 0xFFFF000);
    auto sign1 = [](float x) { x *= 255.0f; return (x - 128.0f) / 127.0f; };
    auto sign2 = [](float x) { x *= 255.0f; return x >= 128.0f ? (x - 255.5f) / 127.5f : (x + 0.5f) / 127.5f; };
    auto sign3 = [](float x) { x *= 255.0f; return x >= 128.0f ? (x - 256.0f) / 127.0f : x / 127.0f; };
    auto input_of = [&](unsigned i) { return i == 2 ? (other >> 16) & 3 : i == 3 ? (other >> 20) & 3 : 0u; };
    // dot(T_i.xyz, mapped colour of the stage's input texture); the mapping comes from SHADER_OTHER_STAGE_INPUT
    auto dot_stage = [&](unsigned i) {
        const float *T = attr[A_T0 + i], *c = reg[8 + input_of(i)];
        unsigned map = (other >> (4 * (i - 1))) & 0xF;
        float v[3];
        for (int k = 0; k < 3; k++) {
            switch (map) {
            case 1: v[k] = sign1(c[k]); break;
            case 2: v[k] = sign2(c[k]); break;
            case 3: v[k] = sign3(c[k]); break;
            default: v[k] = c[k]; break;
            }
        }
        if (map == 4) {  // HILO: two 16-bit values
            uint32_t hi = (uint32_t)(c[3] * 255.0f) << 8 | (uint32_t)(c[0] * 255.0f);
            uint32_t lo = (uint32_t)(c[1] * 255.0f) << 8 | (uint32_t)(c[2] * 255.0f);
            v[0] = hi / 65535.0f, v[1] = lo / 65535.0f, v[2] = 1.0f;
        } else if (map == 7) {  // HILO_HEMISPHERE: signed 16-bit x, y; z completes a unit vector
            int32_t hi = (int16_t)((uint32_t)(c[3] * 255.0f + 0.5f) << 8 | (uint32_t)(c[0] * 255.0f + 0.5f));
            int32_t lo = (int16_t)((uint32_t)(c[1] * 255.0f + 0.5f) << 8 | (uint32_t)(c[2] * 255.0f + 0.5f));
            v[0] = hi / 32767.0f, v[1] = lo / 32767.0f;
            v[2] = sqrtf(std::max(0.0f, 1.0f - v[0] * v[0] - v[1] * v[1]));
        }
        return T[0] * v[0] + T[1] * v[1] + T[2] * v[2];
    };
    // cube map lookup: the major axis picks the face (a 2D texture uses the vector's x, y instead)
    auto cube = [&](unsigned i, float x, float y, float z, float *out) {
        if (!(kelvin_[((K_TEXTURE + i * 0x40) >> 2) + 1] & 4)) {
            float st[4] = {x, y, 0, 1};
            sample_texture(i, st, out);
            return;
        }
        float ax = fabsf(x), ay = fabsf(y), az = fabsf(z), sc, tc, ma;
        int face;
        if (ax == 0 && ay == 0 && az == 0) {  // zero vector: texel (0, 0) of +X (hardware)
            float st[4] = {0, 0, 0, 1};
            sample_texture(i, st, out, 0);
            return;
        }
        if (ax >= ay && ax >= az) { face = x > 0 ? 0 : 1; ma = ax; sc = x > 0 ? -z : z; tc = -y; }
        else if (ay >= az) { face = y > 0 ? 2 : 3; ma = ay; sc = x; tc = y > 0 ? z : -z; }
        else { face = z > 0 ? 4 : 5; ma = az; sc = z > 0 ? x : -x; tc = -y; }
        float st[4] = {ma > 0 ? (sc / ma + 1) * 0.5f : 0.5f, ma > 0 ? (tc / ma + 1) * 0.5f : 0.5f, 0, 1};
        sample_texture(i, st, out, face);
    };
    for (unsigned i = 0; i < 4; i++) {
        const float *T = attr[A_T0 + i];
        float *out = reg[8 + i];
        unsigned in_tex = input_of(i);
        switch (S.tex_mode[i]) {
        case 0: break;
        case 1: case 2: {  // 2D / 3D projective
            unsigned color = (kelvin_[((K_TEXTURE + i * 0x40) >> 2) + 1] >> 8) & 0x7F;
            if (color < 0x2A || color > 0x31) { sample_texture(i, T, out); break; }
            // depth texture: shadow comparison (2D projective compares with 0, 3D with r / q)
            uint32_t f = kelvin_[0x1E6C >> 2] & 7;
            float d[4];
            sample_texture(i, T, d);
            float ref = 0;
            if (S.tex_mode[i] == 2) {
                float q = T[3] != 0 ? T[3] : 1;
                ref = std::min(std::max(T[2] / q, 0.0f), d[1]);
            }
            bool pass = f == 7 || (f == 1 && d[0] < ref) || (f == 2 && d[0] == ref) || (f == 3 && d[0] <= ref) ||
                        (f == 4 && d[0] > ref) || (f == 5 && d[0] != ref) || (f == 6 && d[0] >= ref);
            for (int k = 0; k < 4; k++) out[k] = pass ? 1.0f : 0.0f;
            break;
        }
        case 3: cube(i, T[0], T[1], T[2], out); break;
        case 0x11: if (i) dots[i] = dot_stage(i); break;  // DOTPRODUCT: feeds the next stage
        case 9: {  // DOT_ST: (previous dot, this dot) as 2D coordinates
            if (i < 2) break;
            dots[i] = dot_stage(i);
            float st[4] = {dots[i - 1], dots[i], 0, 1};
            sample_texture(i, st, out, -1, true);
            break;
        }
        case 10:  // DOT_ZW: depth = dot(previous) / dot(this); colour 0
            if (i >= 2) {
                dots[i] = dot_stage(i);
                zrep_ = dots[i] != 0 ? dots[i - 1] / dots[i] : INFINITY;
            }
            break;
        case 11: {  // DOT_RFLCT_DIFF (stage 2): normal from stages 1, 2 and stage 3's dot
            if (i != 2) break;
            dots[2] = dot_stage(2);
            float n3 = dot_stage(3);
            cube(i, dots[1], dots[2], n3, out);
            break;
        }
        case 12: case 18: {  // DOT_RFLCT_SPEC (eye from the texture coordinates' w) / _CONST (eye vector)
            if (i != 3) break;
            dots[3] = dot_stage(3);
            float n[3] = {dots[1], dots[2], dots[3]}, e[3];
            if (S.tex_mode[i] == 12) e[0] = attr[A_T0 + 1][3], e[1] = attr[A_T0 + 2][3], e[2] = attr[A_T0 + 3][3];
            else for (int k = 0; k < 3; k++) e[k] = bits_f(kelvin_[(0x181C >> 2) + k]);
            float ne = n[0] * e[0] + n[1] * e[1] + n[2] * e[2], nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
            float r[3];
            for (int k = 0; k < 3; k++) r[k] = nn != 0 ? 2 * n[k] * ne / nn - e[k] : -e[k];
            cube(i, r[0], r[1], r[2], out);
            break;
        }
        case 13: case 14: {  // DOT_STR_3D / DOT_STR_CUBE: (dot1, dot2, dot3)
            if (i != 3) break;
            dots[3] = dot_stage(3);
            if (S.tex_mode[i] == 14) cube(i, dots[1], dots[2], dots[3], out);
            else { float st[4] = {dots[1], dots[2], 0, 1}; sample_texture(i, st, out, -1, true); }
            break;
        }
        case 4: for (int k = 0; k < 4; k++) out[k] = clampf(T[k], 0, 1); break;  // pass-through
        case 5: {  // clip plane: discard where a coordinate fails its test
            uint32_t mode = kelvin_[0x17F8 >> 2];
            for (int j = 0; j < 4; j++) {
                bool ge = (mode >> (4 * i + j)) & 1;
                if (ge ? T[j] >= 0 : T[j] < 0) return false;
            }
            break;
        }
        case 6: case 7: {  // bump environment map: offset by the previous stage's (signed) blue / green
            if (i == 0) break;
            const float *src = reg[8 + (i == 1 ? 0 : in_tex)];
            // signed 8-bit offsets scale by 1/128 (-1 .. 127/128)
            auto sb = [](float x) { int v = (int)(x * 255.0f + 0.5f); return (float)(v >= 128 ? v - 256 : v) / 128.0f; };
            float ds = sb(src[2]), dt = sb(src[1]);
            const uint32_t *bm = &kelvin_[(0x1B28 + i * 0x40) >> 2];
            float m0 = bits_f(bm[0]), m1 = bits_f(bm[1]), m2 = bits_f(bm[2]), m3 = bits_f(bm[3]);
            float st[4] = {T[0] + m0 * ds + m2 * dt, T[1] + m1 * ds + m3 * dt, 0, 1};
            sample_texture(i, st, out);
            if (S.tex_mode[i] == 7) {
                float l = src[0] * bits_f(kelvin_[(0x1B38 + i * 0x40) >> 2]) + bits_f(kelvin_[(0x1B3C + i * 0x40) >> 2]);
                for (int k = 0; k < 4; k++) out[k] *= l;
            }
            break;
        }
        case 15: case 16: {  // dependent read: the previous stage's A,R or G,B are the coordinates
            if (i == 0) break;
            const float *src = reg[8 + (i == 1 ? 0 : in_tex)];
            float st[4] = {S.tex_mode[i] == 15 ? src[3] : src[1], S.tex_mode[i] == 15 ? src[0] : src[2], 0, 1};
            sample_texture(i, st, out, -1, true);
            break;
        }
        default: break;
        }
    }
    memcpy(reg[4], attr[A_D0], sizeof reg[4]);
    memcpy(reg[5], attr[A_D1], sizeof reg[5]);
    memcpy(reg[3], S.fog, sizeof reg[3]);
    reg[3][3] = clampf(attr[A_FOG][0], 0, 1);
    reg[12][3] = S.r0a_t0 ? reg[8][3] : 1.0f;  // r0.a starts as t0.a
    const unsigned stages = S.stages;
    const bool mux_msb = S.mux_msb;

    // input mappings; RGB inputs take .rgb or .aaa, alpha inputs .b or .a
    auto map_in = [](float x, unsigned mod) {
        switch (mod) {
        case 0x00: return x > 0 ? x : 0.0f;
        case 0x20: return 1.0f - clampf(x, 0, 1);
        case 0x40: return 2.0f * (x > 0 ? x : 0) - 1.0f;
        case 0x60: return -2.0f * (x > 0 ? x : 0) + 1.0f;
        case 0x80: return (x > 0 ? x : 0) - 0.5f;
        case 0xA0: return -(x > 0 ? x : 0) + 0.5f;
        case 0xC0: return x;
        default: return -x;
        }
    };
    auto in3 = [&](uint32_t sel, float v[3]) {
        const float *s = reg[sel & 0xF];
        unsigned mod = sel & 0xE0;
        if (sel & 0x10) v[0] = v[1] = v[2] = map_in(s[3], mod);
        else for (int k = 0; k < 3; k++) v[k] = map_in(s[k], mod);
    };
    auto in1 = [&](uint32_t sel) { const float *s = reg[sel & 0xF]; return map_in((sel & 0x10) ? s[3] : s[2], sel & 0xE0); };
    auto mapping = [](float x, unsigned m) {
        switch (m) {
        case 0x08: return x - 0.5f;
        case 0x10: return x * 2.0f;
        case 0x18: return (x - 0.5f) * 2.0f;
        case 0x20: return x * 4.0f;
        case 0x30: return x / 2.0f;
        default: return x;
        }
    };
    auto writable = [](unsigned dst) { return dst > 3 && dst < 14; };
    for (unsigned st = 0; st < stages; st++) {
        memcpy(reg[1], S.c0[st], sizeof reg[1]);
        memcpy(reg[2], S.c1[st], sizeof reg[2]);
        // both portions read the registers as they were before the stage
        bool mux_cd = mux_msb ? reg[12][3] >= 0.5f : ((uint32_t)(reg[12][3] * 255.0f) & 1);
        uint32_t icw = S.icw[st][0], ocw = S.ocw[st][0], flags = ocw >> 12;
        float A[3], B[3], C[3], D[3], ab[3], cd[3], sum[3];
        in3(icw >> 24, A);
        in3((icw >> 16) & 0xFF, B);
        in3((icw >> 8) & 0xFF, C);
        in3(icw & 0xFF, D);
        if (flags & 2) { float d = A[0] * B[0] + A[1] * B[1] + A[2] * B[2]; ab[0] = ab[1] = ab[2] = d; }
        else for (int k = 0; k < 3; k++) ab[k] = A[k] * B[k];
        if (flags & 1) { float d = C[0] * D[0] + C[1] * D[1] + C[2] * D[2]; cd[0] = cd[1] = cd[2] = d; }
        else for (int k = 0; k < 3; k++) cd[k] = C[k] * D[k];
        for (int k = 0; k < 3; k++) sum[k] = (flags & 4) ? (mux_cd ? cd[k] : ab[k]) : ab[k] + cd[k];
        uint32_t aicw = S.icw[st][1], aocw = S.ocw[st][1], aflags = aocw >> 12;
        float aA = in1(aicw >> 24), aB = in1((aicw >> 16) & 0xFF), aC = in1((aicw >> 8) & 0xFF), aD = in1(aicw & 0xFF);
        float aab = aA * aB, acd = aC * aD, asum = (aflags & 4) ? (mux_cd ? acd : aab) : aab + acd;
        // writes: RGB portion (with blue-to-alpha), then the alpha portion
        unsigned map = flags & 0x38, cd_dst = ocw & 0xF, ab_dst = (ocw >> 4) & 0xF, sum_dst = (ocw >> 8) & 0xF;
        if (writable(ab_dst)) {
            for (int k = 0; k < 3; k++) reg[ab_dst][k] = clampf(mapping(ab[k], map), -1, 1);
            if (flags & 0x80) reg[ab_dst][3] = clampf(mapping(ab[2], map), -1, 1);
        }
        if (writable(cd_dst)) {
            for (int k = 0; k < 3; k++) reg[cd_dst][k] = clampf(mapping(cd[k], map), -1, 1);
            if (flags & 0x40) reg[cd_dst][3] = clampf(mapping(cd[2], map), -1, 1);
        }
        if (writable(sum_dst)) for (int k = 0; k < 3; k++) reg[sum_dst][k] = clampf(mapping(sum[k], map), -1, 1);
        unsigned amap = aflags & 0x38;
        if (writable((aocw >> 4) & 0xF)) reg[(aocw >> 4) & 0xF][3] = clampf(mapping(aab, amap), -1, 1);
        if (writable(aocw & 0xF)) reg[aocw & 0xF][3] = clampf(mapping(acd, amap), -1, 1);
        if (writable((aocw >> 8) & 0xF)) reg[(aocw >> 8) & 0xF][3] = clampf(mapping(asum, amap), -1, 1);
    }
    if (S.final_on) {
        const uint32_t f0 = S.f0, f1 = S.f1;
        memcpy(reg[1], S.fc0, sizeof reg[1]);
        memcpy(reg[2], S.fc1, sizeof reg[2]);
        float E[3], F[3], A[3], B[3], C[3], D[3];
        in3(f1 >> 24, E);
        in3((f1 >> 16) & 0xFF, F);
        unsigned fl = f1 & 0xFF;
        for (int k = 0; k < 3; k++) {
            reg[15][k] = E[k] * F[k];
            float v1 = (fl & 0x40) ? 1 - reg[5][k] : reg[5][k], r0 = (fl & 0x20) ? 1 - reg[12][k] : reg[12][k];
            reg[14][k] = (fl & 0x80) ? clampf(v1 + r0, 0, 1) : v1 + r0;
        }
        reg[14][3] = reg[15][3] = 0;
        in3(f0 >> 24, A);
        in3((f0 >> 16) & 0xFF, B);
        in3((f0 >> 8) & 0xFF, C);
        in3(f0 & 0xFF, D);
        float G = in1((f1 >> 8) & 0xFF);
        for (int k = 0; k < 3; k++) out[k] = clampf(D[k] + (C[k] * (1 - A[k]) + B[k] * A[k]), 0, 1);
        out[3] = clampf(G, 0, 1);
    } else {
        for (int k = 0; k < 4; k++) out[k] = clampf(reg[12][k], 0, 1);
    }
    if (S.alpha_test) {
        int a = (int)(out[3] * 255.0f + 0.5f), ref = S.alpha_ref;
        bool pass;
        switch (S.alpha_func) {
        case 0: pass = false; break;
        case 1: pass = a < ref; break;
        case 2: pass = a == ref; break;
        case 3: pass = a <= ref; break;
        case 4: pass = a > ref; break;
        case 5: pass = a != ref; break;
        case 6: pass = a >= ref; break;
        default: pass = true; break;
        }
        if (!pass) return false;
    }
    return true;
}


}  // namespace olive
