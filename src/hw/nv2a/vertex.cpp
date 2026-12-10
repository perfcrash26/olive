// Software renderer: vertex fetch, the vertex program engine, fixed-function transform and lighting
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include "host/sw/sw_internal.h"

namespace olive {

// ---------------------------------------------------------------- vertex fetch
namespace {
// bytes one array attribute occupies (inline arrays pad each attribute to whole dwords)
unsigned attr_bytes(unsigned type, unsigned size)
{
    unsigned n = size == 7 ? 3 : size;
    switch (type) {
    case 0: case 4: return (n + 3) & ~3u;
    case 1: case 5: return (2 * n + 3) & ~3u;
    case 6: return 4;
    default: return 4 * n;
    }
}
// one attribute from its little-endian bytes
void decode_attr(unsigned type, unsigned size, const uint8_t *b, float v[4])
{
    v[0] = v[1] = v[2] = 0;
    v[3] = 1;
    auto s16 = [&](unsigned k) { return (int16_t)(b[2 * k] | b[2 * k + 1] << 8); };
    switch (type) {
    case 0:  // UB_D3D: D3DCOLOR bytes B G R A
        if (size >= 4) { v[0] = b[2] / 255.0f; v[1] = b[1] / 255.0f; v[2] = b[0] / 255.0f; v[3] = b[3] / 255.0f; }
        else for (unsigned c = 0; c < size; c++) v[c] = b[c] / 255.0f;
        break;
    case 4:  // UB_OGL: R G B A
        for (unsigned c = 0; c < size && c < 4; c++) v[c] = b[c] / 255.0f;
        break;
    case 1:  // S1: signed normalized
        for (unsigned c = 0; c < size && c < 4; c++) v[c] = (2.0f * s16(c) + 1.0f) / 65535.0f;
        break;
    case 5:  // S32K: signed short as is
        for (unsigned c = 0; c < size && c < 4; c++) v[c] = s16(c);
        break;
    case 2: {  // F
        unsigned n = size == 7 ? 3 : size;
        for (unsigned c = 0; c < n && c < 4; c++) {
            uint32_t u = b[4 * c] | b[4 * c + 1] << 8 | b[4 * c + 2] << 16 | (uint32_t)b[4 * c + 3] << 24;
            v[c] = bits_f(u);
        }
        break;
    }
    case 6: {  // CMP: 11:11:10 signed normalized
        uint32_t p = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24;
        int32_t x = (int32_t)(p << 21) >> 21, y = (int32_t)(p << 10) >> 21, z = (int32_t)p >> 22;
        v[0] = x / 1023.0f;
        v[1] = y / 1023.0f;
        v[2] = z / 511.0f;
        break;
    }
    default:
        if (warn_once(0x10000 | type)) olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[pgraph] vertex attribute type %u not implemented\n", type);
        break;
    }
}
}  // namespace

void Nv2a::fetch_attrs(uint32_t index, float in[16][4])
{
    if (index != ~0u) {
        if (fetch_dirty_) {
            fetch_n_ = 0;
            for (unsigned i = 0; i < 16; i++) {
                uint32_t fmt = kelvin_[(K_ARRAY_FORMAT >> 2) + i], off = kelvin_[(K_ARRAY_OFFSET >> 2) + i];
                unsigned size = (fmt >> 4) & 0xF;
                if (!size) continue;
                uint32_t base, limit;
                dma_object(kelvin_[((off & 0x80000000u) ? K_DMA_VERTEX_B : K_DMA_VERTEX_A) >> 2], base, limit);
                fetch_plan_[fetch_n_++] = {(uint8_t)i, (uint8_t)(fmt & 0xF), (uint8_t)size, fmt >> 8, base + (off & 0x7FFFFFFF)};
            }
            fetch_dirty_ = false;
        }
        memcpy(in, inline_attr_, sizeof inline_attr_);
        for (unsigned j = 0; j < fetch_n_; j++) {
            const FetchAttr &f = fetch_plan_[j];
            uint32_t pa = (f.start + index * f.stride) & (ram_size - 1);
            if (pa + 16 <= ram_size) decode_attr(f.type, f.size, ram + pa, in[f.slot]);
            else {
                uint8_t b[16];
                for (unsigned k = 0; k < 16; k++) b[k] = ram[(pa + k) & (ram_size - 1)];
                decode_attr(f.type, f.size, b, in[f.slot]);
            }
        }
        return;
    }
    for (unsigned i = 0; i < 16; i++) {
        uint32_t fmt = kelvin_[(K_ARRAY_FORMAT >> 2) + i], off = kelvin_[(K_ARRAY_OFFSET >> 2) + i];
        unsigned type = fmt & 0xF, size = (fmt >> 4) & 0xF, stride = fmt >> 8;
        memcpy(in[i], inline_attr_[i], sizeof in[i]);
        if (!size || index == ~0u) continue;
        uint32_t base, limit;
        dma_object(kelvin_[((off & 0x80000000u) ? K_DMA_VERTEX_B : K_DMA_VERTEX_A) >> 2], base, limit);
        uint32_t pa = base + (off & 0x7FFFFFFF) + index * stride;
        uint8_t b[16];
        for (unsigned k = 0; k < 16; k++) b[k] = ram[(pa + k) & (ram_size - 1)];
        decode_attr(type, size, b, in[i]);
    }
}

void Nv2a::inline_layout()
{
    const uint32_t *fmt = &kelvin_[K_ARRAY_FORMAT >> 2];
    memcpy(inl_fmt_, fmt, sizeof inl_fmt_);
    inl_n_ = inl_need_ = 0;
    for (unsigned i = 0; i < 16; i++) {
        const unsigned type = fmt[i] & 0xF, size = (fmt[i] >> 4) & 0xF;
        if (!size) continue;
        inl_attr_[inl_n_++] = {(uint8_t)i, (uint8_t)type, (uint8_t)size, (uint8_t)inl_need_};
        inl_need_ += attr_bytes(type, size);
    }
    inl_valid_ = true;
}

// O6: the layout is found when a vertex starts (formats cannot change inside one vertex's words), float attributes
// are taken from the words as they are; the rest decode as before
void Nv2a::inline_array_word(uint32_t w)
{
    inline_words++;
    if (!inl_valid_ || (inline_buf_.empty() && memcmp(inl_fmt_, &kelvin_[K_ARRAY_FORMAT >> 2], sizeof inl_fmt_)))
        inline_layout();
    inline_buf_.push_back(w);
    const unsigned need = inl_need_;
    if (!need || inline_buf_.size() * 4 < need) return;
    inline_verts++;
    float in[16][4];
    memcpy(in, inline_attr_, sizeof in);
    const uint32_t *wd = inline_buf_.data();
    for (unsigned k = 0; k < inl_n_; k++) {
        const InlAttr &a = inl_attr_[k];
        float *v = in[a.slot];
        if (a.type == 2) {  // F: the words are the floats (decode_attr's case 2 without the byte shuffle)
            v[0] = v[1] = v[2] = 0, v[3] = 1;
            const unsigned n = a.size == 7 ? 3 : (a.size > 4 ? 4 : a.size);
            for (unsigned c = 0; c < n; c++) v[c] = bits_f(wd[(a.at >> 2) + c]);
            continue;
        }
        uint8_t b[16] = {};
        for (unsigned j = 0; j < 16 && a.at + j < need; j++) b[j] = (uint8_t)(wd[(a.at + j) >> 2] >> (8 * ((a.at + j) & 3)));
        decode_attr(a.type, a.size, b, v);
    }
    inline_buf_.clear();
    transform_vertex(in);
}

// ---------------------------------------------------------------- vertex programs
void Nv2a::run_program(float in[16][4], Vtx &out)
{
    float R[13][4] = {}, O[16][4] = {};
    for (int i = 1; i < 16; i++) O[i][3] = 1;  // colors / texture coordinates default to (0,0,0,1)
    float(&opos)[4] = O[0];
    int A0 = 0;
    unsigned pc = kelvin_[K_PROGRAM_START >> 2];
    for (unsigned n = 0; n < 136 && pc < 136; n++, pc++) {
        const uint32_t *t = vp_[pc];
        vp_insns++;
        unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        auto fetch = [&](unsigned mux, unsigned r, unsigned neg, unsigned sw, bool scalar, float v[4]) {
            const float *src;
            float cbuf[4];
            if (mux == 1) src = r == 12 ? opos : R[r < 13 ? r : 0];
            else if (mux == 2) src = in[(t[1] >> 9) & 0xF];
            else {
                int ci = (int)((t[1] >> 13) & 0xFF) + (((t[3] >> 1) & 1) ? A0 : 0);
                for (int k = 0; k < 4; k++) cbuf[k] = (ci >= 0 && ci < 192) ? bits_f(vc_[ci][k]) : 0.0f;
                src = cbuf;
            }
            for (int k = 0; k < 4; k++) {
                unsigned s = scalar ? (sw >> 6) & 3 : (sw >> (6 - 2 * k)) & 3;
                v[k] = neg ? -src[s] : src[s];
            }
        };
        float a[4], b[4], c[4];
        fetch((t[2] >> 26) & 3, (t[2] >> 28) & 0xF, (t[1] >> 8) & 1, t[1] & 0xFF, false, a);
        fetch((t[2] >> 11) & 3, (t[2] >> 13) & 0xF, (t[2] >> 25) & 1, (t[2] >> 17) & 0xFF, false, b);
        bool scalar = ilu >= 2 && ilu <= 6;
        fetch((t[3] >> 28) & 3, ((t[2] & 3) << 2) | (t[3] >> 30), (t[2] >> 10) & 1, (t[2] >> 2) & 0xFF, scalar, c);
        float m[4] = {}, l[4] = {};
        switch (mac) {
        case 1: memcpy(m, a, sizeof m); break;                                        // MOV
        case 2: for (int k = 0; k < 4; k++) m[k] = vmul(a[k], b[k]); break;          // MUL
        case 3: for (int k = 0; k < 4; k++) m[k] = a[k] + c[k]; break;               // ADD
        case 4: for (int k = 0; k < 4; k++) m[k] = vmul(a[k], b[k]) + c[k]; break;   // MAD
        case 5: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; for (float &x : m) x = d; break; }          // DP3
        case 6: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + b[3]; for (float &x : m) x = d; break; }  // DPH
        case 7: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; for (float &x : m) x = d; break; }
        case 8: m[0] = 1; m[1] = a[1] * b[1]; m[2] = a[2]; m[3] = b[3]; break;      // DST
        case 9: for (int k = 0; k < 4; k++) m[k] = a[k] < b[k] ? a[k] : b[k]; break;  // MIN
        case 10: for (int k = 0; k < 4; k++) m[k] = a[k] > b[k] ? a[k] : b[k]; break;  // MAX
        case 11: for (int k = 0; k < 4; k++) m[k] = a[k] < b[k] ? 1.0f : 0.0f; break;  // SLT
        case 12: for (int k = 0; k < 4; k++) m[k] = a[k] >= b[k] ? 1.0f : 0.0f; break;  // SGE
        case 13: break;                                                                // ARL (below)
        default: break;
        }
        float s = c[0];
        switch (ilu) {
        case 1: memcpy(l, c, sizeof l); break;  // MOV
        case 2: for (float &x : l) x = 1.0f / s; break;  // RCP
        case 3: for (float &x : l) x = clamp_away_zero_inf(1.0f / s); break;  // RCC
        case 4: {  // RSQ
            float r = s == 0 ? INFINITY : isinf(s) ? 0.0f : 1.0f / sqrtf(fabsf(s));
            for (float &x : l) x = r;
            break;
        }
        case 5: l[0] = exp2f(floorf(s)); l[1] = s - floorf(s); l[2] = exp2f(s); l[3] = 1; break;  // EXP
        case 6: {  // LOG
            float v = fabsf(s);
            if (v == 0) { l[0] = -INFINITY; l[1] = 1; l[2] = -INFINITY; l[3] = 1; }
            else { float e = floorf(log2f(v)); l[0] = e; l[1] = v / exp2f(e); l[2] = log2f(v); l[3] = 1; }
            break;
        }
        case 7: {  // LIT
            float x = c[0] > 0 ? c[0] : 0, y = c[1] > 0 ? c[1] : 0, w = clampf(c[3], -(128 - 1 / 256.0f), 128 - 1 / 256.0f);
            l[0] = 1; l[1] = x; l[2] = x > 0 ? exp2f(w * log2f(y)) : 0; l[3] = 1;
            break;
        }
        default: break;
        }
        // writes (all inputs were read first)
        unsigned out_r = (t[3] >> 20) & 0xF, mac_mask = (t[3] >> 24) & 0xF, ilu_mask = (t[3] >> 16) & 0xF;
        unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        auto wr = [](float *d, const float *v, unsigned mask) {
            for (int k = 0; k < 4; k++) if (mask & (8 >> k)) d[k] = v[k];
        };
        auto reg = [&](unsigned r) -> float * { return r == 12 ? opos : r < 12 ? R[r] : nullptr; };
        if (mac == 13) A0 = (int)floorf(a[0]);
        else if (mac && !(ilu && out_r == 1)) { if (float *d = reg(out_r)) wr(d, m, mac_mask); }
        if (ilu) { if (float *d = reg(mac ? 1 : out_r)) wr(d, l, ilu_mask); }
        if (o_mask && (omux ? ilu : mac)) {
            const float *v = omux ? l : m;
            if (orb == 1) wr(O[oaddr & 0xF], v, o_mask);
            else if (oaddr < 192) for (int k = 0; k < 4; k++) if (o_mask & (8 >> k)) vc_[oaddr][k] = f_bits(v[k]);
            if (oaddr < 192 && orb != 1) {
                for (int k = 0; k < 4; k++) sdirty(SW_VC + oaddr * 4 + k);
                vc_wrote(oaddr);  // the GX2 backend's constant block (it missed these before)
            }
            if (oaddr < 192) vc_gen_++;
        }
        if (t[3] & 1) break;  // final
    }
    finish_program_vertex(opos, O, out);
}

void Nv2a::finish_program_vertex(const float opos[4], const float (*O)[4], Vtx &out)
{
    // outputs: oPos 0, oD0 3, oD1 4, oFog 5, oPts 6, oB0 7, oB1 8, oT0..3 9..12
    out.x = (int32_t)truncf(opos[0] * 16.0f);
    out.y = (int32_t)truncf(opos[1] * 16.0f);
    out.z = opos[2];
    out.w = clamp_away_zero_inf(opos[3]);
    static const int map[NATTR] = {3, 4, 7, 8, 5, 9, 10, 11, 12};
    for (int i = 0; i < NATTR; i++)
        for (int k = 0; k < 4; k++) {
            float v = O[map[i]][k];
            out.a[i][k] = i <= A_B1 ? clampf(v != v ? (f_bits(v) >> 31 ? 0.0f : 1.0f) : v, 0, 1) : v;  // saturated (NaN by sign)
        }
}

// B1 split: the state checks Gx2Renderer::clear_color refuses on (a swizzled or anti-aliased target, other colour
// formats, no DMA object, an empty surface): those clears stay on the CPU path, as without the split (games clear
// swizzled render-to-texture targets; dropped on core 0 they left stale pixels, console halob2)
bool Nv2a::backend_clear_ok() const
{
    const uint32_t fmt = kelvin_[0x208 >> 2], cfmt = fmt & 0xF, stype = (fmt >> 8) & 0xF;
    if ((stype != 1 && stype != 2) || ((fmt >> 12) & 0xF)) return false;  // pitched or swizzled, not anti-aliased
    if (!(cfmt == 0x4 || cfmt == 0x5 || cfmt == 0x8)) return false;
    uint32_t base, lim;
    if (!dma_object(kelvin_[0x194 >> 2], base, lim)) return false;
    if (stype == 2) return true;  // the power-of-two surface from the format
    const uint32_t ch = kelvin_[0x200 >> 2], cv = kelvin_[0x204 >> 2];
    return ((ch & 0xFFFF) + (ch >> 16)) && ((cv & 0xFFFF) + (cv >> 16)) && (kelvin_[0x20C >> 2] & 0xFFFF);
}

// B1 split: what the GX2 backend's program draws need (vp_hash in host/gx2/gx2_shaders.cpp): the program reads a vertex input
// and writes no constants
bool Nv2a::program_gpu_ok() const
{
    unsigned pc = kelvin_[K_PROGRAM_START >> 2];
    if (pc >= 136) return false;
    uint16_t inputs = 0;
    for (; pc < 136; pc++) {
        const uint32_t *t = vp_[pc];
        unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        if (((t[2] >> 26) & 3) == 2 || ((t[2] >> 11) & 3) == 2 || ((t[3] >> 28) & 3) == 2) inputs |= 1u << ((t[1] >> 9) & 0xF);
        unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        if (o_mask && (omux ? ilu : mac) && orb != 1 && oaddr < 192) return false;
        if (t[3] & 1) break;
    }
    prog_inputs_ = inputs;
    return inputs != 0;
}

bool Nv2a::program_writes_constants() const
{
    unsigned pc = kelvin_[K_PROGRAM_START >> 2];
    for (unsigned n = 0; n < 136 && pc < 136; n++, pc++) {
        const uint32_t *t = vp_[pc];
        unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        if (o_mask && (omux ? ilu : mac) && orb != 1 && oaddr < 192) return true;
        if (t[3] & 1) break;
    }
    return false;
}

void Nv2a::run_vertex_batch()
{
    const size_t n = vbatch_.size() / 64;
    if (!n) return;
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    vb_R_.assign(n * 13 * 4, 0.0f);
    vb_O_.assign(n * 16 * 4, 0.0f);
    vb_A0_.assign(n, 0);
    float *R = vb_R_.data(), *O = vb_O_.data();
    const float *IN = vbatch_.data();
    for (size_t v = 0; v < n; v++)
        for (int i = 1; i < 16; i++) O[v * 64 + i * 4 + 3] = 1;  // colors / texture coordinates default to (0,0,0,1)
    int *A0 = vb_A0_.data();
    unsigned pc = kelvin_[K_PROGRAM_START >> 2];
    // a source operand, decoded once: where it reads (per vertex), negate, the swizzle per component
    struct Src {
        int kind;  // 0 temp R, 1 opos (O[0]), 2 input, 3 constant
        unsigned idx;
        bool rel, neg;
        unsigned sw[4];
        float k[4];  // kind 3 without relative addressing: the swizzled, negated value (the same for every vertex)
    };
    for (unsigned step = 0; step < 136 && pc < 136; step++, pc++) {
        const uint32_t *t = vp_[pc];
        vp_insns += n;
        const unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        const bool scalar = ilu >= 2 && ilu <= 6;
        auto decode = [&](unsigned mux, unsigned r, unsigned neg, unsigned swz, bool sc) {
            Src s;
            s.neg = neg != 0;
            s.rel = false;
            if (mux == 1) { s.kind = r == 12 ? 1 : 0; s.idx = r < 13 ? r : 0; }
            else if (mux == 2) { s.kind = 2; s.idx = (t[1] >> 9) & 0xF; }
            else { s.kind = 3; s.idx = (t[1] >> 13) & 0xFF; s.rel = (t[3] >> 1) & 1; }
            for (int k = 0; k < 4; k++) s.sw[k] = sc ? (swz >> 6) & 3 : (swz >> (6 - 2 * k)) & 3;
            if (s.kind == 3 && !s.rel)
                for (int k = 0; k < 4; k++) {
                    float x = s.idx < 192 ? bits_f(vc_[s.idx][s.sw[k]]) : 0.0f;
                    s.k[k] = s.neg ? -x : x;
                }
            return s;
        };
        const Src sa = decode((t[2] >> 26) & 3, (t[2] >> 28) & 0xF, (t[1] >> 8) & 1, t[1] & 0xFF, false);
        const Src sb = decode((t[2] >> 11) & 3, (t[2] >> 13) & 0xF, (t[2] >> 25) & 1, (t[2] >> 17) & 0xFF, false);
        const Src sc = decode((t[3] >> 28) & 3, ((t[2] & 3) << 2) | (t[3] >> 30), (t[2] >> 10) & 1, (t[2] >> 2) & 0xFF, scalar);
        const unsigned out_r = (t[3] >> 20) & 0xF, mac_mask = (t[3] >> 24) & 0xF, ilu_mask = (t[3] >> 16) & 0xF;
        const unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        const bool mac_wr = mac && mac != 13 && !(ilu && out_r == 1), out_wr = o_mask && (omux ? ilu : mac) && orb == 1;
        const unsigned ilu_r = mac ? 1 : out_r;
        for (size_t v = 0; v < n; v++) {
            float *Rv = R + v * 52, *Ov = O + v * 64;
            const float *Iv = IN + v * 64;
            auto fetch = [&](const Src &s, float o[4]) {
                const float *src;
                float cbuf[4];
                if (s.kind == 3 && !s.rel) { memcpy(o, s.k, 16); return; }
                if (s.kind == 0) src = Rv + s.idx * 4;
                else if (s.kind == 1) src = Ov;
                else if (s.kind == 2) src = Iv + s.idx * 4;
                else {
                    int ci = (int)s.idx + (s.rel ? A0[v] : 0);
                    for (int k = 0; k < 4; k++) cbuf[k] = (ci >= 0 && ci < 192) ? bits_f(vc_[ci][k]) : 0.0f;
                    src = cbuf;
                }
                for (int k = 0; k < 4; k++) o[k] = s.neg ? -src[s.sw[k]] : src[s.sw[k]];
            };
            float a[4], b[4], c[4];
            fetch(sa, a);
            fetch(sb, b);
            fetch(sc, c);
            float m[4] = {}, l[4] = {};
            switch (mac) {
            case 1: memcpy(m, a, sizeof m); break;
            case 2: for (int k = 0; k < 4; k++) m[k] = vmul(a[k], b[k]); break;
            case 3: for (int k = 0; k < 4; k++) m[k] = a[k] + c[k]; break;
            case 4: for (int k = 0; k < 4; k++) m[k] = vmul(a[k], b[k]) + c[k]; break;
            case 5: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; for (float &x : m) x = d; break; }
            case 6: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + b[3]; for (float &x : m) x = d; break; }
            case 7: { float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; for (float &x : m) x = d; break; }
            case 8: m[0] = 1; m[1] = a[1] * b[1]; m[2] = a[2]; m[3] = b[3]; break;
            case 9: for (int k = 0; k < 4; k++) m[k] = a[k] < b[k] ? a[k] : b[k]; break;
            case 10: for (int k = 0; k < 4; k++) m[k] = a[k] > b[k] ? a[k] : b[k]; break;
            case 11: for (int k = 0; k < 4; k++) m[k] = a[k] < b[k] ? 1.0f : 0.0f; break;
            case 12: for (int k = 0; k < 4; k++) m[k] = a[k] >= b[k] ? 1.0f : 0.0f; break;
            default: break;
            }
            const float s = c[0];
            switch (ilu) {
            case 1: memcpy(l, c, sizeof l); break;
            case 2: for (float &x : l) x = 1.0f / s; break;
            case 3: for (float &x : l) x = clamp_away_zero_inf(1.0f / s); break;
            case 4: { float r = s == 0 ? INFINITY : isinf(s) ? 0.0f : 1.0f / sqrtf(fabsf(s)); for (float &x : l) x = r; break; }
            case 5: l[0] = exp2f(floorf(s)); l[1] = s - floorf(s); l[2] = exp2f(s); l[3] = 1; break;
            case 6: {
                float q = fabsf(s);
                if (q == 0) { l[0] = -INFINITY; l[1] = 1; l[2] = -INFINITY; l[3] = 1; }
                else { float e = floorf(log2f(q)); l[0] = e; l[1] = q / exp2f(e); l[2] = log2f(q); l[3] = 1; }
                break;
            }
            case 7: {
                float x = c[0] > 0 ? c[0] : 0, y = c[1] > 0 ? c[1] : 0, w = clampf(c[3], -(128 - 1 / 256.0f), 128 - 1 / 256.0f);
                l[0] = 1; l[1] = x; l[2] = x > 0 ? exp2f(w * log2f(y)) : 0; l[3] = 1;
                break;
            }
            default: break;
            }
            auto reg = [&](unsigned r) -> float * { return r == 12 ? Ov : r < 12 ? Rv + r * 4 : nullptr; };
            auto wr = [](float *d, const float *x, unsigned mask) {
                for (int k = 0; k < 4; k++) if (mask & (8 >> k)) d[k] = x[k];
            };
            if (mac == 13) A0[v] = (int)floorf(a[0]);
            else if (mac_wr) { if (float *d = reg(out_r)) wr(d, m, mac_mask); }
            if (ilu) { if (float *d = reg(ilu_r)) wr(d, l, ilu_mask); }
            if (out_wr) wr(Ov + (oaddr & 0xF) * 4, omux ? l : m, o_mask);
        }
        if (t[3] & 1) break;  // final
    }
    const uint64_t t1 = prof_clock ? prof_clock() : 0;
    for (size_t v = 0; v < n; v++) {
        Vtx x;
        const float(*Ov)[4] = (const float(*)[4])(O + v * 64);
        finish_program_vertex(Ov[0], Ov, x);
        vertex_fog(x);
        prim_.push_back(x);
    }
    vp_vertices += n;
    vertices += n;
    vbatch_.clear();
    if (prof_clock) {
        const uint64_t t2 = prof_clock();
        program_ticks += t1 - t0, finish_ticks += t2 - t1, vertex_ticks += t2 - t0;
    }
}

void Nv2a::emit_vertex(uint32_t index)
{
    if (!prim_mode_) return;
    if (direct_) {
        if (index != ~0u) { didx_.push_back(index); return; }
        undirect();  // an immediate-mode vertex: this batch goes the usual way
    }
    float in[16][4];
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    fetch_attrs(index, in);
    if (prof_clock) fetch_ticks += prof_clock() - t0;
    transform_vertex(in);
}

void Nv2a::undirect()
{
    if (!direct_) return;
    direct_ = false;
    std::vector<uint32_t> ix;
    ix.swap(didx_);
    for (uint32_t i : ix) emit_vertex(i);
    didx_.swap(ix);
    didx_.clear();  // keeps its capacity
}

void Nv2a::transform_vertex(float in[16][4])
{
    if (!prim_mode_) return;
    if ((kelvin_[K_TRANSFORM_EXECUTION_MODE >> 2] & 3) == 2) {
        if (vbatch_.empty()) vbatch_ok_ = !program_writes_constants();
        if (vbatch_ok_) {
            vbatch_.insert(vbatch_.end(), &in[0][0], &in[0][0] + 64);
            return;
        }
    }
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    Vtx v;
    if ((kelvin_[K_TRANSFORM_EXECUTION_MODE >> 2] & 3) == 2) run_program(in, v), vp_vertices++;
    else run_fixed(in, v), ff_vertices++;
    if (prof_clock) program_ticks += prof_clock() - t0;
    vertices++;
    vertex_fog(v);
    prim_.push_back(v);
    if (prof_clock) vertex_ticks += prof_clock() - t0;
}

// fog factor from the fog distance the transform left in the fog output (NV_fog_distance style)
void Nv2a::vertex_fog(Vtx &v)
{
    float d = v.a[A_FOG][0], f = 1.0f;
    if (kelvin_[0x2A4 >> 2]) {
        float px = bits_f(kelvin_[0x9C0 >> 2]), py = bits_f(kelvin_[(0x9C0 >> 2) + 1]);
        uint32_t mode = kelvin_[0x29C >> 2];
        bool linear = mode == 0x2601 || mode == 0x804, exp1 = mode == 0x800 || mode == 0x802;
        bool absf = mode == 0x802 || mode == 0x803 || mode == 0x804;
        float inf_result = (mode == 0x2601 || mode == 0x804 || mode == 0x800) ? 1.0f : 0.0f;
        if (linear) f = px + d * py - 1.0f;
        else if (exp1) f = px + exp2f(d * py * 16.0f) - 1.5f;
        else f = px + exp2f(-d * d * py * py * 32.0f) - 1.5f;
        if (absf) f = fabsf(f);
        if (isinf(d)) f = inf_result;
        else if (isnan(f)) f = inf_result;
        else f = clampf(f, -3.4028235e38f, 3.4028235e38f);
    }
    v.a[A_FOG][0] = f;
}

// ---------------------------------------------------------------- fixed-function transform and lighting
namespace {
#define FIXED_INLINE __attribute__((always_inline)) inline  // run_fixed's stages: one function, as before the split

// the fixed-function stage's view of the state: NV097 methods and transform constants as floats
struct FixedState {
    const uint32_t (&k)[0x2000 / 4];
    const uint32_t (&vc)[192][4];
    float c(unsigned row, int i) const { return bits_f(vc[row][i]); }
    float kf(uint32_t method) const { return bits_f(k[method >> 2]); }
    // row vector times the matrix whose columns are constant rows base..base+3
    void mulm(const float v[4], unsigned base, float r[4]) const
    {
        for (int j = 0; j < 4; j++) r[j] = v[0] * c(base + j, 0) + v[1] * c(base + j, 1) + v[2] * c(base + j, 2) + v[3] * c(base + j, 3);
    }
};
FIXED_INLINE float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
FIXED_INLINE void normalize(float *v)
{
    float l = sqrtf(dot3(v, v));
    if (l > 0) for (int k = 0; k < 3; k++) v[k] /= l;
}

// SKIN_MODE: blend matrices, the last weight implied (mix) or given
const struct { bool mix; unsigned count; } skin_modes[7] = {
    {false, 0}, {true, 2}, {false, 2}, {true, 3}, {false, 3}, {true, 4}, {false, 4}};

// eye-space position and normal: the model-view matrix, or the weighted blend of up to 4 (skinning)
FIXED_INLINE void fixed_eye(const FixedState &S, const float in[16][4], unsigned skin, float tpos[4], float tnrm[3])
{
    const float *pos = in[0], *wt = in[1];
    float nrm4[4] = {in[2][0], in[2][1], in[2][2], 0};
    float t[4];
    if (skin_modes[skin].count == 0) {
        S.mulm(pos, 0x08, tpos);
        S.mulm(nrm4, 0x0C, t);
        memcpy(tnrm, t, 3 * sizeof(float));
    } else {
        float rest = 1.0f;
        for (unsigned i = 0; i < skin_modes[skin].count; i++) {
            float w;
            if (skin_modes[skin].mix) { w = i + 1 < skin_modes[skin].count ? wt[i] : rest; rest -= w; }
            else w = wt[i];
            S.mulm(pos, 0x08 + i * 8, t);
            for (int k = 0; k < 4; k++) tpos[k] += t[k] * w;
            S.mulm(nrm4, 0x0C + i * 8, t);
            for (int k = 0; k < 3; k++) tnrm[k] += t[k] * w;
        }
    }
    if (S.k[0x3A4 >> 2]) normalize(tnrm);
}

// texture coordinates: texgen per channel (eye / object linear, sphere map, reflection, normal), then the texture matrix
FIXED_INLINE void fixed_texgen(const FixedState &S, const float in[16][4], const float tpos[4], const float tnrm[3], float O[16][4])
{
    const float *pos = in[0];
    bool infinite_viewer = S.k[0x9CC >> 2] != 0;
    for (unsigned i = 0; i < 4; i++) {
        float *oT = O[9 + i];
        const float *tex = in[9 + i];
        float r[3] = {};
        bool have_r = false;
        for (unsigned j = 0; j < 4; j++) {
            uint32_t mode = S.k[(0x3C0 + j * 4 + i * 16) >> 2];
            unsigned plane = 0x40 + i * 8 + j;
            if ((mode == 0x2402 || mode == 0x8512) && !have_r) {
                float u[3] = {0, 0, 1};
                if (!infinite_viewer) { memcpy(u, tpos, sizeof u); normalize(u); }
                float nu = dot3(tnrm, u);
                for (int k = 0; k < 3; k++) r[k] = u[k] - 2.0f * nu * tnrm[k];
                have_r = true;
            }
            switch (mode) {
            case 0x2400: oT[j] = S.c(plane, 0) * tpos[0] + S.c(plane, 1) * tpos[1] + S.c(plane, 2) * tpos[2] + S.c(plane, 3) * tpos[3]; break;
            case 0x2401: oT[j] = S.c(plane, 0) * pos[0] + S.c(plane, 1) * pos[1] + S.c(plane, 2) * pos[2] + S.c(plane, 3) * pos[3]; break;
            case 0x2402: {
                float m[3] = {r[0], r[1], r[2] + 1.0f};
                float inv = 1.0f / (2.0f * sqrtf(dot3(m, m)));
                oT[j] = j < 3 ? r[j] * inv + 0.5f : tex[j];
                break;
            }
            case 0x8512: oT[j] = j < 3 ? r[j] : tex[j]; break;
            case 0x8511: oT[j] = j < 3 ? tnrm[j] : tex[j]; break;
            default: oT[j] = tex[j]; break;
            }
        }
        if (S.k[(0x420 >> 2) + i]) {
            float m[4];
            S.mulm(oT, 0x44 + i * 8, m);
            memcpy(oT, m, sizeof m);
        }
    }
}

// one light's direction terms: n.vp (diffuse), n.h (specular half vector) and the attenuation (local / spot: distance
// and the spot cone; infinite: none). false: a local light out of its range (no contribution)
FIXED_INLINE bool fixed_light_dir(const FixedState &S, uint32_t L, unsigned type, const float tpos[4], const float tnrm[3],
                                  bool local_eye, const float vpeye[3], float &att, float &nvp, float &nhv)
{
    att = 1;
    float vp[3];
    if (type == 2 || type == 3) {  // local / spot
        float tp[3] = {tpos[0] / tpos[3], tpos[1] / tpos[3], tpos[2] / tpos[3]};
        for (int k = 0; k < 3; k++) vp[k] = S.kf(L + 0x5C + 4 * k) - tp[k];
        float d = sqrtf(dot3(vp, vp));
        if (!(d <= S.kf(L + 0x24))) return false;
        normalize(vp);
        att = 1.0f / (S.kf(L + 0x68) + S.kf(L + 0x6C) * d + S.kf(L + 0x70) * d * d);
        float h[3];
        for (int k = 0; k < 3; k++) h[k] = vp[k] + (local_eye ? vpeye[k] : 0.0f);
        normalize(h);
        nvp = std::max(0.0f, dot3(tnrm, vp));
        nhv = std::max(0.0f, dot3(tnrm, h));
        if (type == 3) {
            float sd[3] = {S.kf(L + 0x4C), S.kf(L + 0x50), S.kf(L + 0x54)};
            float s = dot3(sd, vp) + S.kf(L + 0x58);
            if (s <= 0) att = 0;
            else if (s < 1) {
                float fL = S.kf(L + 0x40), fM = S.kf(L + 0x44), fN = S.kf(L + 0x48), sf = 0;
                if (s > -fL) {
                    float den = fM * s + fN;
                    if (den == 0) sf = 1;
                    else if (den > 0) sf = clampf((s + fL) / den, 0, 1);
                }
                att *= sf;
            }
        }
    } else {  // infinite
        float ld[3] = {S.kf(L + 0x34), S.kf(L + 0x38), S.kf(L + 0x3C)};
        normalize(ld);
        nvp = std::max(0.0f, dot3(tnrm, ld));
        if (local_eye) {
            float h[3];
            for (int k = 0; k < 3; k++) h[k] = ld[k] + vpeye[k];
            normalize(h);
            nhv = std::max(0.0f, dot3(tnrm, h));
        } else {
            float hv[3] = {S.kf(L + 0x28), S.kf(L + 0x2C), S.kf(L + 0x30)};
            nhv = std::max(0.0f, dot3(tnrm, hv));
        }
    }
    return true;
}

// lighting on: D0 = emission + scene ambient (by the color material sources), then each enabled light's ambient,
// diffuse (D0) and specular (D1) terms
FIXED_INLINE void fixed_lighting(const FixedState &S, const float in[16][4], const float tpos[4], const float tnrm[3],
                                 uint32_t lctl, float *D0, float *D1)
{
    const float *dif = in[3], *spe = in[4];
    uint32_t cm = S.k[0x298 >> 2];
    unsigned emis = cm & 3, amb = (cm >> 2) & 3, difs = (cm >> 4) & 3, spcs = (cm >> 6) & 3;
    float alpha = difs == 0 ? S.kf(0x3B4) : difs == 2 ? spe[3] : dif[3];
    const float *emis_src = emis == 1 ? dif : spe, *amb_src = amb == 1 ? dif : spe;
    float scene[3] = {S.kf(0xA10), S.kf(0xA14), S.kf(0xA18)}, mat_emis[3] = {S.kf(0x3A8), S.kf(0x3AC), S.kf(0x3B0)};
    if (emis == 0 || amb == 0) {
        for (int k = 0; k < 3; k++) D0[k] = scene[k];
        const float *added = emis != 0 ? emis_src : amb != 0 ? amb_src : nullptr;
        if (added) for (int k = 0; k < 3; k++) D0[k] += added[k] * mat_emis[k];
    } else {
        for (int k = 0; k < 3; k++) D0[k] = emis_src[k] + amb_src[k] * mat_emis[k];
    }
    D0[3] = alpha;
    D1[0] = D1[1] = D1[2] = 0;
    D1[3] = spe[3];
    bool local_eye = lctl & (1u << 16);
    float vpeye[3] = {};
    if (local_eye) {
        float ew = S.c(0x38, 3), pw = tpos[3];
        for (int k = 0; k < 3; k++) vpeye[k] = S.c(0x38, k) / ew - tpos[k] / pw;
        normalize(vpeye);
    }
    float sL = S.kf(0x9E0), sM = S.kf(0x9E4), sN = S.kf(0x9E8);
    uint32_t mask = S.k[0x3BC >> 2];
    for (unsigned i = 0; i < 8; i++) {
        unsigned type = (mask >> (2 * i)) & 3;
        if (!type) continue;
        uint32_t L = 0x1000 + i * 0x80;
        float att, nvp, nhv;
        if (!fixed_light_dir(S, L, type, tpos, tnrm, local_eye, vpeye, att, nvp, nhv)) continue;
        float pf = 0;
        if (nvp > 0 && nhv > -sL) {
            float den = sM * nhv + sN;
            if (den == 0) pf = 10000.0f;
            else if (den > 0) pf = clampf((nhv + sL) / den, 0, 10000.0f);
        }
        for (int k = 0; k < 3; k++) {
            float la = S.kf(L + 4 * k) * att, ld = S.kf(L + 0xC + 4 * k) * att * nvp, ls = S.kf(L + 0x18 + 4 * k) * att * pf;
            D0[k] += amb == 0 ? la : (amb == 1 ? dif[k] : spe[k]) * la;
            D0[k] += difs == 0 ? ld : (difs == 1 ? dif[k] : spe[k]) * ld;
            D1[k] += spcs == 0 ? ls : (spcs == 1 ? dif[k] : spe[k]) * ls;
        }
    }
}

// fog distance (the fog factor is computed in transform_vertex)
FIXED_INLINE float fixed_fog(const FixedState &S, const float in[16][4], const float tpos[4])
{
    const float *spe = in[4];
    float fogd = 0;
    switch (S.k[0x2A0 >> 2]) {
    case 0: fogd = clampf(spe[3], 0, 1); break;
    case 1: fogd = sqrtf(tpos[0] * tpos[0] + tpos[1] * tpos[1] + tpos[2] * tpos[2]); break;
    case 2: case 3:
        fogd = S.c(0x39, 0) * tpos[0] + S.c(0x39, 1) * tpos[1] + S.c(0x39, 2) * tpos[2] + S.c(0x39, 3);
        if (S.k[0x2A0 >> 2] == 3) fogd = fabsf(fogd);
        break;
    default: fogd = in[5][0]; break;
    }
    return fogd;
}
#undef FIXED_INLINE
}  // namespace

void Nv2a::run_fixed(float in[16][4], Vtx &out)
{
    const FixedState S{kelvin_, vc_};
    const float *pos = in[0], *dif = in[3], *spe = in[4], *bdif = in[7], *bspe = in[8];
    unsigned skin = kelvin_[0x328 >> 2] < 7 ? kelvin_[0x328 >> 2] : 0;
    float tpos[4] = {}, tnrm[3] = {};
    fixed_eye(S, in, skin, tpos, tnrm);
    float O[16][4] = {};
    for (int i = 1; i < 16; i++) O[i][3] = 1;
    fixed_texgen(S, in, tpos, tnrm, O);
    float *D0 = O[3], *D1 = O[4], *B0 = O[7], *B1 = O[8];
    bool lighting = kelvin_[0x314 >> 2];
    uint32_t lctl = kelvin_[0x294 >> 2];
    if (!lighting) {
        memcpy(D0, dif, 16);
        memcpy(D1, spe, 16);
    } else {
        fixed_lighting(S, in, tpos, tnrm, lctl, D0, D1);
    }
    memcpy(B0, bdif, 16);
    memcpy(B1, bspe, 16);
    if (!kelvin_[0x3B8 >> 2]) {  // specular disabled
        D1[0] = D1[1] = D1[2] = 0, D1[3] = 1;
        B1[0] = B1[1] = B1[2] = 0, B1[3] = 1;
    } else {
        if (!(lctl & 1)) {  // not separate specular
            if (lighting) for (int k = 0; k < 3; k++) D0[k] += D1[k], B0[k] += B1[k];
            memcpy(D1, spe, 16);
            memcpy(B1, bspe, 16);
        }
        if (!(lctl & (1u << 17))) D1[3] = B1[3] = 1;  // specular alpha only from the material when asked
    }
    O[5][0] = fixed_fog(S, in, tpos);
    // position: the composite matrix applies to the untransformed position unless skinning
    const float *p = skin_modes[skin].count ? tpos : pos;
    float op[4];
    S.mulm(p, 0x00, op);
    float w = clamp_away_zero_inf(op[3]);
    float sx = op[0] / w + S.c(0x3B, 0), sy = op[1] / w + S.c(0x3B, 1);
    out.x = (int32_t)truncf(sx * 16.0f);
    out.y = (int32_t)truncf(sy * 16.0f);
    out.z = op[2] / w;
    out.w = w;
    static const int map[NATTR] = {3, 4, 7, 8, 5, 9, 10, 11, 12};
    for (int i = 0; i < NATTR; i++)
        for (int k = 0; k < 4; k++) {
            float v = O[map[i]][k];
            out.a[i][k] = i <= A_B1 ? clampf(v != v ? 1.0f : v, 0, 1) : v;
        }
}


}  // namespace olive
