// GX2 renderer: shader generation (register combiners -> pixel shader GLSL, vertex programs -> GLSL),
// GX2 state mappings, the shader key
#ifdef __WIIU__
#include "host/gx2/gx2_internal.h"

namespace olive {


void *gpu_alloc(uint32_t size, uint32_t align) { return MEMAllocFromDefaultHeapEx(size, (int)align); }


// vertex layout: position (x, y in pixels, z 0..1, w), diffuse, specular, fog, 4 texture coordinates

const char *VERTEX_SHADER = R"(#version 430 core
layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec4 a_d0;
layout(location = 2) in vec4 a_d1;
layout(location = 3) in vec4 a_fog;
layout(location = 4) in vec4 a_t0;
layout(location = 5) in vec4 a_t1;
layout(location = 6) in vec4 a_t2;
layout(location = 7) in vec4 a_t3;
layout(binding = 0, std140) uniform vs_data { vec4 scale; };
out vec4 v_d0;
out vec4 v_d1;
out vec4 v_fog;
out vec4 v_t0;
out vec4 v_t1;
out vec4 v_t2;
out vec4 v_t3;
void main() {
    float w = a_pos.w;
    gl_Position = vec4((a_pos.x * scale.x - 1.0) * w, (a_pos.y * scale.y + scale.w) * w, a_pos.z * w, w);
    v_d0 = a_d0; v_d1 = a_d1; v_fog = a_fog;
    v_t0 = a_t0; v_t1 = a_t1; v_t2 = a_t2; v_t3 = a_t3;
}
)";


const char *reg_name(unsigned r)
{
    static const char *n[16] = {"zero", "c0", "c1", "fog", "v0", "v1", "zero", "zero",
                                "t0",   "t1", "t2", "t3",  "r0", "r1", "v1r0", "ef"};
    return n[r & 15];
}

// one combiner input: RGB inputs read .rgb or .aaa, alpha inputs .b or .a; then the input mapping
std::string input(uint32_t sel, bool alpha)
{
    std::string src = reg_name(sel & 0xF);
    bool achan = sel & 0x10;
    std::string x = alpha ? src + (achan ? ".a" : ".b") : src + (achan ? ".aaa" : ".rgb");
    const char *t = alpha ? "float" : "vec3";
    switch (sel & 0xE0) {
    case 0x00: return "max(" + x + ", " + t + "(0.0))";
    case 0x20: return "(" + std::string(t) + "(1.0) - clamp(" + x + ", 0.0, 1.0))";
    case 0x40: return "(2.0 * max(" + x + ", " + t + "(0.0)) - 1.0)";
    case 0x60: return "(-2.0 * max(" + x + ", " + t + "(0.0)) + 1.0)";
    case 0x80: return "(max(" + x + ", " + t + "(0.0)) - 0.5)";
    case 0xA0: return "(-max(" + x + ", " + t + "(0.0)) + 0.5)";
    case 0xC0: return x;
    default: return "(-" + x + ")";
    }
}

std::string mapping(const std::string &x, unsigned m)
{
    switch (m) {
    case 0x08: return "(" + x + " - 0.5)";
    case 0x10: return "(" + x + " * 2.0)";
    case 0x18: return "((" + x + " - 0.5) * 2.0)";
    case 0x20: return "(" + x + " * 4.0)";
    case 0x30: return "(" + x + " / 2.0)";
    default: return x;
    }
}

bool writable(unsigned d) { return d > 3 && d < 14; }

// the texture a stage samples: 0 none, 1 2D, 2 3D, 3 cube (dot-product modes as Nv2a::shade, at the stages it handles)
unsigned tex_kind(const Nv2a::ShadeSetup &S, unsigned i)
{
    switch (S.tex_mode[i]) {
    case 1: return 1;
    case 2: return 2;  // volume (a 2D texture there is drawn as mode 1)
    case 3: return 3;
    case 9: return i >= 2 ? 1 : 0;
    case 11: return i == 2 ? 3 : 0;
    case 12: case 14: case 18: return i == 3 ? 3 : 0;
    default: return 0;
    }
}
// 0 if the pixel shader can do this stage setup, else the refusal detail (the first unsupported mode / mapping)
uint32_t unsupported_stages(const Nv2a::ShadeSetup &S)
{
    bool dot[4] = {};
    for (unsigned i = 0; i < 4; i++) {
        const unsigned m = S.tex_mode[i];
        if (m <= 4) continue;
        if (m == 0x11) { dot[i] = i > 0; continue; }
        if (m == 9 && i >= 2) { dot[i] = true; continue; }
        if (m == 11 && i == 2) { dot[2] = dot[3] = true; continue; }
        if ((m == 12 || m == 14 || m == 18) && i == 3) { dot[3] = true; continue; }
        return m;
    }
    for (unsigned i = 1; i < 4; i++) {
        const unsigned map = (S.dot_other >> (4 * (i - 1))) & 0xF;
        if (dot[i] && map > 3) return 0x400 | map;  // HILO mappings: software
    }
    return 0;
}

// GLSL for the texture stages, the combiner stages and the final combiner of this state
std::string pixel_shader(const Nv2a::ShadeSetup &S, const bool rect[4])
{
    std::string s = R"(#version 430 core
in vec4 v_d0;
in vec4 v_d1;
in vec4 v_fog;
in vec4 v_t0;
in vec4 v_t1;
in vec4 v_t2;
in vec4 v_t3;
out vec4 color;
layout(binding = 1, std140) uniform ps_data { vec4 c0s[8]; vec4 c1s[8]; vec4 fc0; vec4 fc1; vec4 fogc; vec4 texscale[4]; vec4 eye; };
// dot-product stage input mappings (as Nv2a::shade): unsigned, -128 bias, -255 bias, two's complement
vec3 dmap1(vec3 c) { vec3 x = floor(c * 255.0 + 0.5); return (x - 128.0) / 127.0; }
vec3 dmap2(vec3 c) { vec3 x = floor(c * 255.0 + 0.5); return mix((x + 0.5) / 127.5, (x - 255.5) / 127.5, step(128.0, x)); }
vec3 dmap3(vec3 c) { vec3 x = floor(c * 255.0 + 0.5); return (x - 256.0 * step(128.0, x)) / 127.0; }
)";
    for (unsigned i = 0; i < 4; i++)
        if (unsigned kind = tex_kind(S, i))
            s += "layout(binding = " + std::to_string(i) + ") uniform " + (kind == 3 ? "samplerCube" : kind == 2 ? "sampler3D" : "sampler2D") + " tex" +
                 std::to_string(i) + ";\n";
    s += "void main() {\n  vec4 zero = vec4(0.0);\n  vec4 c0 = vec4(0.0), c1 = vec4(0.0);\n";
    s += "  vec4 v0 = v_d0, v1 = v_d1, fog = vec4(fogc.rgb, clamp(v_fog.x, 0.0, 1.0));\n";
    // every stage's result starts at zero (a dot stage may read a later stage's, as the software path does)
    s += "  vec4 t0 = vec4(0.0), t1 = vec4(0.0), t2 = vec4(0.0), t3 = vec4(0.0);\n  float d1 = 0.0, d2 = 0.0, d3 = 0.0;\n";
    const uint32_t other = S.dot_other;
    // dot(T_i.xyz, the mapped colour of the stage's input texture)
    auto dot_of = [&](unsigned i) {
        const unsigned in = i == 2 ? (other >> 16) & 3 : i == 3 ? (other >> 20) & 3 : 0u, map = (other >> (4 * (i - 1))) & 0xF;
        std::string c = "t" + std::to_string(in) + ".rgb";
        if (map >= 1 && map <= 3) c = "dmap" + std::to_string(map) + "(" + c + ")";
        return "dot(v_t" + std::to_string(i) + ".xyz, " + c + ")";
    };
    for (unsigned i = 0; i < 4; i++) {
        std::string n = std::to_string(i);
        switch (S.tex_mode[i]) {
        case 3:  // cube map: the direction (s, t, r); faces as stored, the GL / D3D face rules
            s += "  t" + n + " = texture(tex" + n + ", v_t" + n + ".xyz);\n";
            break;
        case 1: {
            std::string tc = "(v_t" + n + ".xy / (v_t" + n + ".w != 0.0 ? v_t" + n + ".w : 1.0))";
            if (rect[i]) tc = "(" + tc + " * texscale[" + n + "].xy)";
            s += "  t" + n + " = texture(tex" + n + ", " + tc + ");\n";
            break;
        }
        case 2:  // volume: (s, t, r) / q
            s += "  t" + n + " = texture(tex" + n + ", v_t" + n + ".xyz / (v_t" + n + ".w != 0.0 ? v_t" + n + ".w : 1.0));\n";
            break;
        case 4: s += "  t" + n + " = clamp(v_t" + n + ", 0.0, 1.0);\n"; break;  // pass-through
        case 0x11: if (i) s += "  d" + n + " = " + dot_of(i) + ";\n"; break;  // DOTPRODUCT: feeds the next stage
        case 9:  // DOT_ST: (previous dot, this dot) as 2D coordinates
            s += "  d" + n + " = " + dot_of(i) + ";\n  t" + n + " = texture(tex" + n + ", vec2(d" + std::to_string(i - 1) + ", d" + n + "));\n";
            break;
        case 11:  // DOT_RFLCT_DIFF (stage 2): normal from stages 1, 2 and stage 3's dot
            s += "  d2 = " + dot_of(2) + ";\n  t2 = texture(tex2, vec3(d1, d2, " + dot_of(3) + "));\n";
            break;
        case 12: case 18:  // DOT_RFLCT_SPEC (eye from the coordinates' w) / _CONST: the eye reflected about the normal
            s += "  d3 = " + dot_of(3) + ";\n  {\n  vec3 n = vec3(d1, d2, d3), e = " +
                 (S.tex_mode[i] == 12 ? "vec3(v_t1.w, v_t2.w, v_t3.w)" : "eye.xyz") + ";\n" +
                 "  float nn = dot(n, n);\n  t3 = texture(tex3, nn != 0.0 ? 2.0 * n * dot(n, e) / nn - e : -e);\n  }\n";
            break;
        case 14:  // DOT_STR_CUBE: (dot1, dot2, dot3)
            s += "  d3 = " + dot_of(3) + ";\n  t3 = texture(tex3, vec3(d1, d2, d3));\n";
            break;
        default: break;
        }
    }
    s += std::string("  vec4 r0 = vec4(0.0, 0.0, 0.0, ") + (S.r0a_t0 ? "t0.a" : "1.0") + "), r1 = vec4(0.0);\n";
    s += "  vec4 v1r0 = vec4(0.0), ef = vec4(0.0);\n";
    for (unsigned st = 0; st < S.stages; st++) {
        std::string n = std::to_string(st);
        s += "  // stage " + n + "\n  {\n";
        s += "  c0 = c0s[" + n + "]; c1 = c1s[" + n + "];\n";
        s += std::string("  bool mux_cd = ") + (S.mux_msb ? "r0.a >= 0.5" : "(uint(r0.a * 255.0) & 1u) == 1u") + ";\n";
        uint32_t icw = S.icw[st][0], ocw = S.ocw[st][0], fl = ocw >> 12;
        s += "  vec3 A = " + input(icw >> 24, false) + ";\n  vec3 B = " + input((icw >> 16) & 0xFF, false) + ";\n";
        s += "  vec3 C = " + input((icw >> 8) & 0xFF, false) + ";\n  vec3 D = " + input(icw & 0xFF, false) + ";\n";
        s += std::string("  vec3 ab = ") + ((fl & 2) ? "vec3(dot(A, B))" : "A * B") + ";\n";
        s += std::string("  vec3 cd = ") + ((fl & 1) ? "vec3(dot(C, D))" : "C * D") + ";\n";
        s += std::string("  vec3 sum = ") + ((fl & 4) ? "(mux_cd ? cd : ab)" : "ab + cd") + ";\n";
        uint32_t aicw = S.icw[st][1], aocw = S.ocw[st][1], afl = aocw >> 12;
        s += "  float aA = " + input(aicw >> 24, true) + ";\n  float aB = " + input((aicw >> 16) & 0xFF, true) + ";\n";
        s += "  float aC = " + input((aicw >> 8) & 0xFF, true) + ";\n  float aD = " + input(aicw & 0xFF, true) + ";\n";
        s += "  float aab = aA * aB, acd = aC * aD;\n";
        s += std::string("  float asum = ") + ((afl & 4) ? "(mux_cd ? acd : aab)" : "aab + acd") + ";\n";
        unsigned map = fl & 0x38, amap = afl & 0x38;
        unsigned cd_dst = ocw & 0xF, ab_dst = (ocw >> 4) & 0xF, sum_dst = (ocw >> 8) & 0xF;
        if (writable(ab_dst)) {
            s += std::string("  ") + reg_name(ab_dst) + ".rgb = clamp(" + mapping("ab", map) + ", -1.0, 1.0);\n";
            if (fl & 0x80) s += std::string("  ") + reg_name(ab_dst) + ".a = clamp(" + mapping("ab.b", map) + ", -1.0, 1.0);\n";
        }
        if (writable(cd_dst)) {
            s += std::string("  ") + reg_name(cd_dst) + ".rgb = clamp(" + mapping("cd", map) + ", -1.0, 1.0);\n";
            if (fl & 0x40) s += std::string("  ") + reg_name(cd_dst) + ".a = clamp(" + mapping("cd.b", map) + ", -1.0, 1.0);\n";
        }
        if (writable(sum_dst)) s += std::string("  ") + reg_name(sum_dst) + ".rgb = clamp(" + mapping("sum", map) + ", -1.0, 1.0);\n";
        if (writable((aocw >> 4) & 0xF)) s += std::string("  ") + reg_name((aocw >> 4) & 0xF) + ".a = clamp(" + mapping("aab", amap) + ", -1.0, 1.0);\n";
        if (writable(aocw & 0xF)) s += std::string("  ") + reg_name(aocw & 0xF) + ".a = clamp(" + mapping("acd", amap) + ", -1.0, 1.0);\n";
        if (writable((aocw >> 8) & 0xF)) s += std::string("  ") + reg_name((aocw >> 8) & 0xF) + ".a = clamp(" + mapping("asum", amap) + ", -1.0, 1.0);\n";
        s += "  }\n";
    }
    if (S.final_on) {
        uint32_t f0 = S.f0, f1 = S.f1, fl = f1 & 0xFF;
        s += "  c0 = fc0; c1 = fc1;\n";
        s += "  vec3 E = " + input(f1 >> 24, false) + ";\n  vec3 F = " + input((f1 >> 16) & 0xFF, false) + ";\n";
        s += "  ef = vec4(E * F, 0.0);\n";
        s += std::string("  vec3 sv1 = ") + ((fl & 0x40) ? "1.0 - v1.rgb" : "v1.rgb") + ", sr0 = " + ((fl & 0x20) ? "1.0 - r0.rgb" : "r0.rgb") + ";\n";
        s += std::string("  v1r0 = vec4(") + ((fl & 0x80) ? "clamp(sv1 + sr0, 0.0, 1.0)" : "sv1 + sr0") + ", 0.0);\n";
        s += "  vec3 fA = " + input(f0 >> 24, false) + ";\n  vec3 fB = " + input((f0 >> 16) & 0xFF, false) + ";\n";
        s += "  vec3 fC = " + input((f0 >> 8) & 0xFF, false) + ";\n  vec3 fD = " + input(f0 & 0xFF, false) + ";\n";
        s += "  float fG = " + input((f1 >> 8) & 0xFF, true) + ";\n";
        s += "  vec4 res = vec4(clamp(fD + (fC * (1.0 - fA) + fB * fA), 0.0, 1.0), clamp(fG, 0.0, 1.0));\n";
    } else {
        s += "  vec4 res = clamp(r0, 0.0, 1.0);\n";
    }
    // the colour buffer is R8G8B8A8 over A8R8G8B8 guest memory (bytes B, G, R, A)
    s += "  color = res.bgra;\n}\n";
    return s;
}

GX2CompareFunction compare(uint32_t f) { return (GX2CompareFunction)(f & 7); }

GX2StencilFunction stencil_op(uint32_t op)
{
    switch (op) {
    case 0: return GX2_STENCIL_FUNCTION_ZERO;
    case 0x1E01: return GX2_STENCIL_FUNCTION_REPLACE;
    case 0x1E02: return GX2_STENCIL_FUNCTION_INCR_CLAMP;
    case 0x1E03: return GX2_STENCIL_FUNCTION_DECR_CLAMP;
    case 0x150A: return GX2_STENCIL_FUNCTION_INV;
    case 0x8507: return GX2_STENCIL_FUNCTION_INCR_WRAP;
    case 0x8508: return GX2_STENCIL_FUNCTION_DECR_WRAP;
    default: return GX2_STENCIL_FUNCTION_KEEP;
    }
}

GX2BlendMode blend_factor(uint32_t f)
{
    switch (f) {
    case 0: return GX2_BLEND_MODE_ZERO;
    case 1: return GX2_BLEND_MODE_ONE;
    case 0x300: return GX2_BLEND_MODE_SRC_COLOR;
    case 0x301: return GX2_BLEND_MODE_INV_SRC_COLOR;
    case 0x302: return GX2_BLEND_MODE_SRC_ALPHA;
    case 0x303: return GX2_BLEND_MODE_INV_SRC_ALPHA;
    case 0x304: return GX2_BLEND_MODE_DST_ALPHA;
    case 0x305: return GX2_BLEND_MODE_INV_DST_ALPHA;
    case 0x306: return GX2_BLEND_MODE_DST_COLOR;
    case 0x307: return GX2_BLEND_MODE_INV_DST_COLOR;
    case 0x308: return GX2_BLEND_MODE_SRC_ALPHA_SAT;
    case 0x8001: return GX2_BLEND_MODE_BLEND_FACTOR;
    case 0x8002: return GX2_BLEND_MODE_INV_BLEND_FACTOR;
    case 0x8003: return GX2_BLEND_MODE_CONSTANT_ALPHA;
    case 0x8004: return GX2_BLEND_MODE_INV_CONSTANT_ALPHA;
    default: return GX2_BLEND_MODE_ONE;
    }
}

GX2BlendCombineMode blend_op(uint32_t e)
{
    switch (e) {
    case 0x8007: return GX2_BLEND_COMBINE_MODE_MIN;
    case 0x8008: return GX2_BLEND_COMBINE_MODE_MAX;
    case 0x800A: return GX2_BLEND_COMBINE_MODE_SUB;
    case 0x800B: return GX2_BLEND_COMBINE_MODE_REV_SUB;
    default: return GX2_BLEND_COMBINE_MODE_ADD;
    }
}

GX2TexClampMode clamp_mode(unsigned m)
{
    switch (m) {
    case 1: return GX2_TEX_CLAMP_MODE_WRAP;
    case 2: return GX2_TEX_CLAMP_MODE_MIRROR;
    case 4: return GX2_TEX_CLAMP_MODE_CLAMP_BORDER;
    default: return GX2_TEX_CLAMP_MODE_CLAMP;
    }
}

// byte-swapped copy of 32-bit words. Through memcpy: reading the float arrays it is given through a uint32_t
// pointer broke strict aliasing, and GCC -O2 then read the uniforms before they were stored, depending on the code
// around the call (the vertex scale came out as garbage and nothing was drawn, console and Cemu)
void swap_copy(void *dst, const void *src, size_t bytes)
{
    for (size_t i = 0; i < bytes / 4; i++) {
        uint32_t w;
        memcpy(&w, (const uint8_t *)src + i * 4, 4);
        w = __builtin_bswap32(w);
        memcpy((uint8_t *)dst + i * 4, &w, 4);
    }
}

// ---------------------------------------------------------------- vertex programs on the GPU
// The program's words from `start` to its final instruction: a hash (programs are looked up by it each draw) and
// the inputs it reads.
uint64_t vp_hash(const uint32_t (*vp)[4], unsigned start, uint16_t &inputs, bool &writes_c)
{
    uint64_t h = 1469598103934665603ull;
    inputs = 0;
    writes_c = false;
    for (unsigned pc = start; pc < 136; pc++) {
        const uint32_t *t = vp[pc];
        for (int k = 0; k < 4; k++) h = (h ^ t[k]) * 1099511628211ull;
        unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        if (((t[2] >> 26) & 3) == 2 || ((t[2] >> 11) & 3) == 2 || ((t[3] >> 28) & 3) == 2) inputs |= 1u << ((t[1] >> 9) & 0xF);
        unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        if (o_mask && (omux ? ilu : mac) && orb != 1 && oaddr < 192) writes_c = true;
        if (t[3] & 1) break;
    }
    return h;
}

// GLSL for the program, then what the CPU path does after it (Nv2a::finish_program_vertex, vertex_fog, and the
// screen -> clip step of VERTEX_SHADER), with the same outputs as VERTEX_SHADER. Semantics follow Nv2a::run_program.
// cmp: inputs fetched as packed CMP words (11:11:10 signed, direct arrays), unpacked here as decode_attr does
std::string vp_glsl(const uint32_t (*vp)[4], unsigned start, uint16_t inputs, uint16_t cmp, std::vector<uint8_t> *rows)
{
    // compact constants (rows != nullptr): without relative addressing the program reads a fixed set of c[] rows; the
    // block then holds scale, fogp, misc and only those rows, in order (rows: their indices), instead of 195 vec4
    int cmap[192];
    for (int &x : cmap) x = -1;
    bool compact = rows != nullptr;
    if (rows) {
        rows->clear();
        for (unsigned pc = start; pc < 136; pc++) {
            const uint32_t *t = vp[pc];
            const unsigned mux[3] = {(t[2] >> 26) & 3, (t[2] >> 11) & 3, (t[3] >> 28) & 3};
            const unsigned ci = (t[1] >> 13) & 0xFF;
            for (unsigned m : mux)
                if (m == 3) {
                    if ((t[3] >> 1) & 1) compact = false;  // relative addressing: the whole array
                    else if (ci < 192 && cmap[ci] < 0) cmap[ci] = 0, rows->push_back((uint8_t)ci);
                }
            if (t[3] & 1) break;
        }
        if (!compact) rows->clear();
        else {
            std::sort(rows->begin(), rows->end());
            if (rows->empty()) rows->push_back(0);  // a block needs one row
            for (size_t i = 0; i < rows->size(); i++) cmap[(*rows)[i]] = (int)i;
        }
    }
    std::string s = "#version 430 core\n";
    for (int i = 0; i < 16; i++)
        if (inputs & (1u << i)) s += ((cmp & (1u << i)) ? "in uint v" + std::to_string(i) + "c;\n" : "in vec4 v" + std::to_string(i) + ";\n");
    if (cmp)
        s += "vec4 cmpdec(uint p) { int q = int(p); return vec4(float((q << 21) >> 21) / 1023.0, float((q << 10) >> 21) / 1023.0,"
             " float(q >> 22) / 511.0, 1.0); }\n";
    if (compact)
        s += "layout(binding = 0, std140) uniform vs_data { vec4 scale; vec4 fogp; vec4 misc; vec4 c[" + std::to_string(rows->size()) + "]; };\n";
    else
        s += "layout(binding = 0, std140) uniform vs_data { vec4 c[192]; vec4 scale; vec4 fogp; vec4 misc; };\n"
             "vec4 C(int i) { return (i >= 0 && i < 192) ? c[i] : vec4(0.0); }\n";
    s += "out vec4 v_d0;\nout vec4 v_d1;\nout vec4 v_fog;\nout vec4 v_t0;\nout vec4 v_t1;\nout vec4 v_t2;\nout vec4 v_t3;\n"
         "float rcc(float r) { return (r > 0.0 || floatBitsToUint(r) == 0u) ? clamp(r, 5.421010862e-20, 1.844674407e19)"
         " : clamp(r, -1.844674407e19, -5.421010862e-20); }\n"
         "void main() {\n"
         "  vec4 R0 = vec4(0.0), R1 = R0, R2 = R0, R3 = R0, R4 = R0, R5 = R0, R6 = R0, R7 = R0, R8 = R0, R9 = R0, R10 = R0, R11 = R0;\n"
         "  vec4 o0 = vec4(0.0), o1 = vec4(0.0, 0.0, 0.0, 1.0), o2 = o1, o3 = o1, o4 = o1, o5 = o1, o6 = o1, o7 = o1, o8 = o1,"
         " o9 = o1, o10 = o1, o11 = o1, o12 = o1, o13 = o1, o14 = o1, o15 = o1;\n"
         "  int A0 = 0;\n  vec4 a, b, k, m, l;\n";
    for (int i = 0; i < 16; i++)
        if (cmp & (1u << i)) s += "  vec4 v" + std::to_string(i) + " = cmpdec(v" + std::to_string(i) + "c);\n";
    static const char xyzw[] = "xyzw";
    auto reg = [](unsigned r) -> std::string { return r == 12 ? "o0" : r < 12 ? "R" + std::to_string(r) : ""; };
    for (unsigned pc = start; pc < 136; pc++) {
        const uint32_t *t = vp[pc];
        const unsigned ilu = (t[1] >> 25) & 7, mac = (t[1] >> 21) & 0xF;
        const bool scalar = ilu >= 2 && ilu <= 6;
        auto src = [&](unsigned mux, unsigned r, unsigned neg, unsigned sw, bool sc) {
            std::string base;
            if (mux == 1) base = r == 12 ? "o0" : "R" + std::to_string(r < 13 ? r : 0);
            else if (mux == 2) base = "v" + std::to_string((t[1] >> 9) & 0xF);
            else {
                unsigned ci = (t[1] >> 13) & 0xFF;
                if ((t[3] >> 1) & 1) base = "C(A0 + " + std::to_string(ci) + ")";
                else base = ci < 192 ? "c[" + std::to_string(compact ? cmap[ci] : (int)ci) + "]" : "vec4(0.0)";
            }
            if ((mux == 2) && !(inputs & (1u << ((t[1] >> 9) & 0xF)))) base = "vec4(0.0, 0.0, 0.0, 1.0)";
            std::string w = ".";
            for (int q = 0; q < 4; q++) w += xyzw[sc ? (sw >> 6) & 3 : (sw >> (6 - 2 * q)) & 3];
            return (neg ? "-" : "") + base + w;
        };
        s += "  a = " + src((t[2] >> 26) & 3, (t[2] >> 28) & 0xF, (t[1] >> 8) & 1, t[1] & 0xFF, false) + ";\n";
        s += "  b = " + src((t[2] >> 11) & 3, (t[2] >> 13) & 0xF, (t[2] >> 25) & 1, (t[2] >> 17) & 0xFF, false) + ";\n";
        s += "  k = " + src((t[3] >> 28) & 3, ((t[2] & 3) << 2) | (t[3] >> 30), (t[2] >> 10) & 1, (t[2] >> 2) & 0xFF, scalar) + ";\n";
        switch (mac) {
        case 1: s += "  m = a;\n"; break;
        case 2: s += "  m = a * b;\n"; break;
        case 3: s += "  m = a + k;\n"; break;
        case 4: s += "  m = a * b + k;\n"; break;
        case 5: s += "  m = vec4(dot(a.xyz, b.xyz));\n"; break;
        case 6: s += "  m = vec4(dot(a.xyz, b.xyz) + b.w);\n"; break;
        case 7: s += "  m = vec4(dot(a, b));\n"; break;
        case 8: s += "  m = vec4(1.0, a.y * b.y, a.z, b.w);\n"; break;
        case 9: s += "  m = min(a, b);\n"; break;
        case 10: s += "  m = max(a, b);\n"; break;
        case 11: s += "  m = vec4(lessThan(a, b));\n"; break;
        case 12: s += "  m = vec4(greaterThanEqual(a, b));\n"; break;
        default: s += "  m = vec4(0.0);\n"; break;
        }
        switch (ilu) {
        case 1: s += "  l = k;\n"; break;
        case 2: s += "  l = vec4(1.0 / k.x);\n"; break;
        case 3: s += "  l = vec4(rcc(1.0 / k.x));\n"; break;
        case 4: s += "  l = vec4(inversesqrt(abs(k.x)));\n"; break;
        case 5: s += "  l = vec4(exp2(floor(k.x)), k.x - floor(k.x), exp2(k.x), 1.0);\n"; break;
        case 6:
            s += "  { float q = abs(k.x), e = floor(log2(q)); l = q == 0.0 ? vec4(-1.0 / 0.0, 1.0, -1.0 / 0.0, 1.0)"
                 " : vec4(e, q / exp2(e), log2(q), 1.0); }\n";
            break;
        case 7:
            s += "  { float x = max(k.x, 0.0), y = max(k.y, 0.0), w = clamp(k.w, -127.99609375, 127.99609375);"
                 " l = vec4(1.0, x, x > 0.0 ? exp2(w * log2(y)) : 0.0, 1.0); }\n";
            break;
        default: s += "  l = vec4(0.0);\n"; break;
        }
        const unsigned out_r = (t[3] >> 20) & 0xF, mac_mask = (t[3] >> 24) & 0xF, ilu_mask = (t[3] >> 16) & 0xF;
        const unsigned o_mask = (t[3] >> 12) & 0xF, orb = (t[3] >> 11) & 1, oaddr = (t[3] >> 3) & 0xFF, omux = (t[3] >> 2) & 1;
        auto wr = [&](const std::string &d, const char *v, unsigned mask) {
            if (d.empty() || !mask) return;
            if (mask == 15) { s += "  " + d + " = " + v + ";\n"; return; }
            std::string sw;
            for (int q = 0; q < 4; q++) if (mask & (8 >> q)) sw += xyzw[q];
            s += "  " + d + "." + sw + " = " + v + "." + sw + ";\n";
        };
        if (mac == 13) s += "  A0 = int(floor(a.x));\n";
        else if (mac && !(ilu && out_r == 1)) wr(reg(out_r), "m", mac_mask);
        if (ilu) wr(reg(mac ? 1 : out_r), "l", ilu_mask);
        if (o_mask && (omux ? ilu : mac) && orb == 1) wr("o" + std::to_string(oaddr & 0xF), omux ? "l" : "m", o_mask);
        if (t[3] & 1) break;
    }
    // finish: 1/16 pixel positions, clip w, saturated colours, the fog factor; then pixels -> clip space
    s += "  float px = trunc(o0.x * 16.0) / 16.0, py = trunc(o0.y * 16.0) / 16.0, w = rcc(o0.w);\n"
         "  gl_Position = vec4((px * scale.x - 1.0) * w, (py * scale.y + scale.w) * w, o0.z / misc.x * w, w);\n"
         "  v_d0 = clamp(o3, 0.0, 1.0); v_d1 = clamp(o4, 0.0, 1.0);\n"
         "  float d = o5.x, f = 1.0;\n"
         "  if (fogp.w != 0.0) {\n"
         "    if (fogp.z == 0.0) f = fogp.x + d * fogp.y - 1.0;\n"
         "    else if (fogp.z == 1.0) f = fogp.x + exp2(d * fogp.y * 16.0) - 1.5;\n"
         "    else f = fogp.x + exp2(-d * d * fogp.y * fogp.y * 32.0) - 1.5;\n"
         "    if (misc.y != 0.0) f = abs(f);\n"
         "    if (isinf(d) || isnan(f)) f = misc.z; else f = clamp(f, -3.4028235e38, 3.4028235e38);\n"
         "  }\n"
         "  v_fog = vec4(f, o5.yzw);\n"
         "  v_t0 = o9; v_t1 = o10; v_t2 = o11; v_t3 = o12;\n"
         "}\n";
    return s;
}


// bytes from one cube face to the next: its mip chain, 128-byte aligned (as Nv2a::sample_texture)
uint32_t cube_face_stride(const Nv2a::TexView &t)
{
    uint32_t len = 0, levels = (t.t[1] >> 16) & 0xF;
    for (uint32_t l = 0; l < (levels ? levels : 1); l++) {
        uint32_t lw = std::max(1u, t.w >> l), lh = std::max(1u, t.h >> l);
        len += t.dxt ? std::max(1u, lw / 4) * std::max(1u, lh / 4) * (t.color == 0x0C ? 8 : 16) : lw * lh * t.bpp;
    }
    return (len + 127) & ~127u;
}
ShaderKey shader_key(const Nv2a::ShadeSetup &S, const bool rect[4])
{
    ShaderKey k;
    for (unsigned i = 0; i < 4; i++) {
        if (S.tex_mode[i] == 1) k.tex |= 1u << i;
        if (S.tex_mode[i] == 1 && rect[i]) k.rect |= 1u << i;
    }
    k.stages = (uint8_t)S.stages;
    k.flags = (S.mux_msb ? 1 : 0) | (S.r0a_t0 ? 2 : 0) | (S.final_on ? 4 : 0);
    for (unsigned i = 0; i < 4; i++)
        if (S.tex_mode[i] == 3) k.flags |= (uint8_t)(8u << i);  // cube-map stages
    bool dots = false;
    for (unsigned i = 0; i < 4; i++) {
        k.mode[i] = (uint8_t)S.tex_mode[i];
        dots |= S.tex_mode[i] >= 9 && S.tex_mode[i] != 15 && S.tex_mode[i] != 16;
    }
    if (dots) k.dot_other = S.dot_other;
    for (unsigned st = 0; st < S.stages && st < 8; st++)
        for (int c = 0; c < 2; c++) k.icw[st][c] = S.icw[st][c], k.ocw[st][c] = S.ocw[st][c];
    if (S.final_on) k.f0 = S.f0, k.f1 = S.f1;
    return k;
}


}  // namespace olive
#endif
