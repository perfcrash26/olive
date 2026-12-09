// The GX2 renderer's internals shared by its files: the program / shader-key types, the shader
// generators' interface and Gx2Renderer::Impl. Not part of the renderer's interface (video/nv2a_gx2.h).
#pragma once
#ifdef __WIIU__
#include "video/nv2a_gx2.h"
#include "common/log.h"

#include <cafeglsl/CafeGLSLCompiler.h>
#include <coreinit/cache.h>
#include <coreinit/memdefaultheap.h>
#include <coreinit/time.h>
#include <gx2/clear.h>
#include <gx2/context.h>
#include <gx2/draw.h>
#include <gx2/enum.h>
#include <gx2/event.h>
#include <gx2/mem.h>
#include <gx2/registers.h>
#include <gx2/sampler.h>
#include <gx2/shaders.h>
#include <gx2/state.h>
#include <gx2/surface.h>
#include <gx2/texture.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <string>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "video/nv2a.h"

namespace olive {

// GX2 occlusion queries (in gx2.rpl, not in wut's headers): type 0 = occlusion, CPU readable; the data is 64 bytes,
// 64-byte aligned, in GPU-visible memory; the result is the samples that passed depth / stencil between begin and end
extern "C" {
void GX2QueryBegin(uint32_t type, void *data);
void GX2QueryEnd(uint32_t type, void *data);
int GX2QueryGetOcclusionResult(void *data, uint64_t *result);
}
extern "C" void GX2SampleTopGPUCycle(uint64_t *out);
extern "C" void GX2SampleBottomGPUCycle(uint64_t *out);
extern "C" uint64_t GX2GPUTimeToCPUTime(uint64_t gpu);

constexpr unsigned VTX_FLOATS = 32, VTX_BYTES = VTX_FLOATS * 4;
extern const char *VERTEX_SHADER;

// a direct-array fetch layout: per input (slot | constant << 8 | fetch offset << 16, format, component select)
struct DirectFetchKey {
    uint32_t n = 0;
    uint32_t w[48];
    bool operator==(const DirectFetchKey &o) const { return n == o.n && !memcmp(w, o.w, n * 12); }
};
struct DirectFetch {
    DirectFetchKey key;
    GX2FetchShader fs;
};

struct Program {
    GX2VertexShader *vs = nullptr;
    GX2PixelShader *ps = nullptr;
    GX2FetchShader fetch{};
    void *fetch_mem = nullptr;
    int samplers[4] = {-1, -1, -1, -1};
    int vs_block = -1, ps_block = -1;  // uniform block locations (-1: the shader has none)
    uint16_t in_mask = 0;              // translated vertex program: the inputs it reads (0: VERTEX_SHADER)
    // compact constants (vp_glsl rows): the c[] rows it reads, in block order after scale / fogp / misc; its last block
    bool compact = false;
    std::vector<uint8_t> crow;
    uint8_t *cblk_at = nullptr;
    uint64_t cblk_wrap = 0;
    std::vector<uint32_t> cblk_copy;
    // direct arrays: fetch shaders by layout (per input: format, component select, constant), one buffer per input
    std::vector<std::unique_ptr<DirectFetch>> direct_fetch;  // few per program: searched in order, the last hit first
    unsigned direct_fetch_last = 0;
};

// everything the pixel shader's text depends on (pixel_shader): programs are looked up by this, so the GLSL is only
// generated for a new combination (stage 1b; building the text every draw cost ~90 us on the console)
struct ShaderKey {
    uint8_t tex = 0, rect = 0, stages = 0, flags = 0;  // flags: mux_msb, r0a_t0, final_on
    uint8_t mode[4] = {};  // texture-stage modes
    uint32_t dot_other = 0;  // dot-product mappings and inputs (stages with dot modes)
    uint32_t icw[8][2] = {}, ocw[8][2] = {}, f0 = 0, f1 = 0;
    bool operator==(const ShaderKey &o) const { return !memcmp(this, &o, sizeof *this); }
};
struct ShaderKeyHash {
    size_t operator()(const ShaderKey &k) const
    {
        const uint8_t *p = (const uint8_t *)&k;
        uint32_t h = 2166136261u;
        for (size_t i = 0; i < sizeof k; i++) h = (h ^ p[i]) * 16777619u;
        return h;
    }
};
// gx2_shaders.cpp
void *gpu_alloc(uint32_t size, uint32_t align);
unsigned tex_kind(const Nv2a::ShadeSetup &S, unsigned i);
uint32_t unsupported_stages(const Nv2a::ShadeSetup &S);
std::string pixel_shader(const Nv2a::ShadeSetup &S, const bool rect[4]);
GX2CompareFunction compare(uint32_t f);
GX2StencilFunction stencil_op(uint32_t op);
GX2BlendMode blend_factor(uint32_t f);
GX2BlendCombineMode blend_op(uint32_t e);
GX2TexClampMode clamp_mode(unsigned m);
void swap_copy(void *dst, const void *src, size_t bytes);
uint64_t vp_hash(const uint32_t (*vp)[4], unsigned start, uint16_t &inputs, bool &writes_c);
std::string vp_glsl(const uint32_t (*vp)[4], unsigned start, uint16_t inputs, uint16_t cmp = 0, std::vector<uint8_t> *rows = nullptr);
uint32_t cube_face_stride(const Nv2a::TexView &t);
ShaderKey shader_key(const Nv2a::ShadeSetup &S, const bool rect[4]);
// gx2_shader_cache.cpp (W13)
uint64_t shader_key_hash(const std::string &key);
std::vector<uint8_t> shader_pair_save(const GX2VertexShader *vs, const GX2PixelShader *ps);
bool shader_pair_load(const uint8_t *p, size_t n, GX2VertexShader **vs, GX2PixelShader **ps);

struct Gx2Renderer::Impl {
    // occlusion queries of draws with Z-pass counting on (NV2A 0x17CC): summed into the report at GET_REPORT
    struct Query {
        void *data;
        bool busy, discard;  // discard: begun before a CLEAR_REPORT_VALUE (not counted)
    };
    std::vector<Query> queries;
    bool query_free() const
    {
        if (queries.size() < 256) return true;
        for (const Query &q : queries)
            if (!q.busy) return true;
        return false;
    }
    int query_get()
    {
        for (size_t i = 0; i < queries.size(); i++)
            if (!queries[i].busy) { queries[i].busy = true, queries[i].discard = false; return (int)i; }
        if (queries.size() >= 256) return -1;
        void *m = gpu_alloc(64, 64);
        if (!m) return -1;
        memset(m, 0, 64);
        DCFlushRange(m, 64);
        queries.push_back({m, true, false});
        return (int)queries.size() - 1;
    }
    GX2ContextState *ctx = nullptr;
    // GPU timestamps: [2i] top of pipe before segment i, [2i+1] bottom of pipe after it (written by the GPU)
    static constexpr uint32_t GTS_MAX = 4096;
    uint64_t *gts = nullptr;
    uint32_t gts_n = 0;
    uint64_t gts_dropped = 0;
    bool *enabled = nullptr;  // Gx2Renderer::gpu_timestamps
    void seg_begin()
    {
        if (!enabled || !*enabled) return;
        if (!gts) {
            gts = (uint64_t *)gpu_alloc(GTS_MAX * 16, 64);
            if (!gts) return;
            memset(gts, 0, GTS_MAX * 16);
            DCFlushRange(gts, GTS_MAX * 16);
        }
        if (gts_n < GTS_MAX) GX2SampleTopGPUCycle(&gts[2 * gts_n]);
    }
    void seg_end()
    {
        if (!gts || !enabled || !*enabled) return;
        if (gts_n < GTS_MAX) GX2SampleBottomGPUCycle(&gts[2 * gts_n + 1]), gts_n++;
        else gts_dropped++;
    }
    // after GX2DrawDone: the union of the segments, in CPU ticks
    void seg_collect(uint64_t &busy, uint64_t &segs, uint64_t &invalid, uint64_t &dropped)
    {
        if (!gts || !gts_n) { dropped += gts_dropped; gts_dropped = 0; return; }
        DCInvalidateRange(gts, gts_n * 16);
        uint64_t last_end = 0;
        for (uint32_t i = 0; i < gts_n; i++) {
            uint64_t t = gts[2 * i], b = gts[2 * i + 1];
            if (!t || !b || t == ~0ull || b == ~0ull || b < t) { invalid++; continue; }
            uint64_t s = t > last_end ? t : last_end;
            if (b > s) busy += GX2GPUTimeToCPUTime(b) - GX2GPUTimeToCPUTime(s);
            if (b > last_end) last_end = b;
            segs++;
        }
        memset(gts, 0, gts_n * 16);
        DCFlushRange(gts, gts_n * 16);
        gts_n = 0;
        dropped += gts_dropped;
        gts_dropped = 0;
    }
    uint8_t *stream = nullptr;
    uint32_t stream_size = 8u << 20, stream_off = 0;
    uint64_t stream_too_big = 0;  // draws refused because their data was larger than the stream
    uint64_t stream_wraps = 0;  // blocks in the stream stay valid until it wraps
    // the last translated-program uniform block (c[192] + extras) and its source words: reused while unchanged
    uint8_t *vsblk_at = nullptr;
    uint64_t vsblk_wrap = 0;
    uint32_t vsblk_copy[195 * 4];
    uint32_t vsblk_gen = 0;      // Nv2a::vc_gen_ when vsblk_at was made: unchanged = the same 192 constants
    const Nv2a *vsblk_of = nullptr;  // the Nv2a whose constants vsblk_copy holds (its vc_rows_: rows written since)
    // the last vertex program hash (kept while Nv2a::vp_gen_ and PROGRAM_START stay)
    const Nv2a *vh_of = nullptr;
    uint32_t vh_gen = 0, vh_start = ~0u;
    uint64_t vh = 0;
    uint16_t vh_in = 0;
    bool vh_wc = false;
    uint8_t *psblk_at = nullptr;  // the last pixel-stage block, reused while its 24 vec4 are the same
    uint64_t psblk_wrap = 0;
    float psblk_copy[24][4];
    std::vector<uint16_t> idx_scratch;
    std::unordered_map<std::string, Program> programs;
    // W13: the shader cache file's pairs (by key hash) and the pairs compiled this run (appended at exit)
    struct DiskPair { uint32_t keylen = 0; std::vector<uint8_t> blob; };
    std::unordered_map<uint64_t, DiskPair> disk;
    struct FreshPair { uint64_t hash; uint32_t keylen; std::vector<uint8_t> blob; };
    std::vector<FreshPair> fresh;
    std::mutex fresh_mx;  // the submitter appends, shader_cache_save (another thread) takes
    Gx2Renderer *owner = nullptr;
    std::unordered_map<ShaderKey, Program *, ShaderKeyHash> by_key;  // nullptr: that shader failed to compile
    ShaderKey last_key;
    Program *last_prog = nullptr;
    bool keyed = true;  // false: look programs up by their text every draw (stage 1b A/B)
    Program *program_for(const Nv2a::ShadeSetup &S, const bool rect[4])
    {
        if (!keyed) return program(pixel_shader(S, rect));
        ShaderKey k = shader_key(S, rect);
        if (last_prog && k == last_key) return last_prog;
        auto it = by_key.find(k);
        Program *p = it != by_key.end() ? it->second : (by_key[k] = program(pixel_shader(S, rect)));
        last_key = k;
        last_prog = p;
        return p;
    }
    // translated vertex program + combiner pixel shader, by the program's hash and the combiner key
    struct VpKey {
        uint64_t vh;
        ShaderKey k;
        uint16_t cmp;
        bool operator==(const VpKey &o) const { return vh == o.vh && cmp == o.cmp && k == o.k; }
    };
    struct VpKeyHash {
        size_t operator()(const VpKey &x) const { return ShaderKeyHash()(x.k) ^ (size_t)(x.vh * 0x9E3779B97F4A7C15ull >> 32) ^ x.cmp; }
    };
    std::unordered_map<VpKey, Program *, VpKeyHash> by_vp;
    uint64_t vp_compiles = 0;
    Program *program_vp(uint64_t vh, const uint32_t (*vp)[4], unsigned start, uint16_t in_mask,
                        const Nv2a::ShadeSetup &S, const bool rect[4], uint16_t cmp = 0, bool small_cblk = false)
    {
        VpKey key{vh, shader_key(S, rect), cmp};
        auto it = by_vp.find(key);
        if (it != by_vp.end()) return it->second;
        std::vector<uint8_t> rows;
        const std::string vs = vp_glsl(vp, start, in_mask, cmp, small_cblk ? &rows : nullptr);
        vp_compiles++;
        Program *p = program(pixel_shader(S, rect), &vs, in_mask);
        if (p && !rows.empty() && !p->compact) p->compact = true, p->crow = rows;
        return by_vp[key] = p;
    }
    // a guest colour surface: the GPU renders into a tiled copy (cb); `guest` is the linear view of guest RAM.
    // The first draw after a sync loads the tiled copy from RAM, a sync writes it back.
    struct Target {
        GX2ColorBuffer cb;
        GX2Surface guest;
        uint32_t addr, bytes;
        bool loaded = false, dirty = false;
        uint64_t stamp = 0;  // write-watch stamp of its pages after the last write-back (0: none)
        bool drawn = false;   // rendered since its colour caches were last flushed for texturing (rtt_direct)
        GX2Texture tex[2];    // the tiled copy as a texture: [0] alpha forced to 1 (X8 formats), [1] with alpha
        bool has_tex[2] = {};
        // swizzled (Morton order) guest surfaces: `guest` is a linear staging copy in GPU memory; the CPU swizzles it
        // to and from guest RAM (R5G6B5 packed / unpacked there), and the target has its own depth buffer
        bool swz = false;
        uint32_t cfmt = 0;
        unsigned gbpp = 4, sw = 0, sh = 0;
        GX2DepthBuffer zb{};
        // R5G6B5 swizzled targets read as textures: the texels rounded as the write-back rounds them (rtt_quant)
        GX2ColorBuffer qcb{};
        GX2Texture qtex{};
        bool has_q = false;
    };
    // a dirty target that is exactly this linear 32-bit texture (address, pitch, format), not the one being drawn
    // rt_clean (marker nortclean: off): a linear target written back by a sync and not written since (its write-watch
    // stamp unchanged) is still bound directly: its tiled copy holds the texels the write-back put in RAM (MvC2 samples
    // its 640x480 0x1E target after the present: each use was a 1.2 MB hash plus a decode)
    Target *direct_target(const Nv2a::TexView &t, uint32_t lo, const Target *drawing, bool swz_ok, Nv2a::RamWatch *rw)
    {
        if (t.dxt || t.bpp != 4) return nullptr;
        if (!t.linear_layout) {
            if (!swz_ok) return nullptr;
            // a swizzled A8R8G8B8 / X8R8G8B8 texture over a swizzled 32-bit target of the same size, one mip level:
            // the tiled copy holds the same texels its write-back would give (Halo's render-to-texture; each one
            // was a full sync)
            if (!(t.color == 0x06 || t.color == 0x07) || ((t.t[1] >> 16) & 0xF) > 1) return nullptr;
            for (auto &kv : targets) {
                Target &x = kv.second;
                if (x.dirty && x.swz && x.gbpp == 4 && &x != drawing && x.addr == lo && x.cb.surface.width == t.w &&
                    x.cb.surface.height == t.h)
                    return &x;
            }
            return nullptr;
        }
        if (!(t.color == 0x12 || t.color == 0x1E)) return nullptr;
        for (auto &kv : targets) {
            Target &x = kv.second;
            if (x.swz || &x == drawing || x.addr != lo || x.guest.pitch * 4 != t.pitch || t.w > x.guest.width || t.h > x.guest.height)
                continue;
            if (x.dirty) return &x;
            if (owner->rt_clean && rw && x.stamp && x.stamp == rw->stamp(rw->ctx, x.addr, x.bytes) + 1) { owner->rt_clean_binds++; return &x; }
        }
        return nullptr;
    }
    // a swizzled R5G6B5 texture over a dirty swizzled R5G6B5 target of the same size (one mip level), not the one being
    // drawn: the target's texels rounded to 5-6-5 bits and expanded back exactly as its write-back (swz_store) and the
    // texture decode (texdec Expand) would, drawn into a texture of the target's own, which the draw samples instead
    // of a sync (Halo's 128x128 render-to-texture). Integer steps in floats, each division biased by a quarter (the
    // GPU divides through a reciprocal; every exact quotient is at least 1/255 from the next integer)
    const GX2Texture *rtt_quant(const Nv2a::TexView &t, uint32_t lo, const Target *drawing)
    {
        if (t.linear_layout || t.dxt || t.color != 0x05 || ((t.t[1] >> 16) & 0xF) > 1) return nullptr;
        Target *x = nullptr;
        for (auto &kv : targets) {
            Target &c = kv.second;
            if (c.dirty && c.swz && c.gbpp == 2 && &c != drawing && c.addr == lo && c.cb.surface.width == t.w &&
                c.cb.surface.height == t.h) {
                x = &c;
                break;
            }
        }
        if (!x) return nullptr;
        static const char *QUANT_PS =
            "#version 430 core\nin vec4 v_t0;\nlayout(binding = 0) uniform sampler2D tex0;\nout vec4 color;\n"
            "void main() {\n"
            "    vec3 s = floor(texture(tex0, v_t0.xy).rgb * 255.0 + 0.5);\n"
            "    vec3 k = vec3(31.0, 63.0, 31.0);\n"
            "    vec3 q = floor((s * k + 127.25) / 255.0);\n"
            "    vec3 o = floor((q * 510.0 + k + 0.25) / (2.0 * k));\n"
            "    color = vec4(o / 255.0, 1.0);\n"
            "}\n";
        Program *prog = program(QUANT_PS);
        if (!prog || prog->samplers[0] < 0) return nullptr;
        const unsigned W = t.w, H = t.h;
        if (!x->has_q) {
            memset(&x->qcb, 0, sizeof x->qcb);
            GX2Surface &qs = x->qcb.surface;
            qs = x->cb.surface;
            qs.image = nullptr;
            GX2CalcSurfaceSizeAndAlignment(&qs);
            qs.image = gpu_alloc(qs.imageSize, qs.alignment);
            if (!qs.image) return nullptr;
            x->qcb.viewNumSlices = 1;
            GX2InitColorBufferRegs(&x->qcb);
            memset(&x->qtex, 0, sizeof x->qtex);
            x->qtex.surface = qs;
            x->qtex.viewNumMips = 1;
            x->qtex.viewNumSlices = 1;
            x->qtex.compMap = 0x00010203;  // written R, G, B, A
            GX2InitTextureRegs(&x->qtex);
            x->has_q = true;
        }
        if (!x->has_tex[0]) {  // the target as a texture (stored B, G, R: as rtt_direct's [0])
            GX2Texture &dt = x->tex[0];
            memset(&dt, 0, sizeof dt);
            dt.surface = x->cb.surface;
            dt.viewNumMips = 1;
            dt.viewNumSlices = 1;
            dt.compMap = 0x02010005;
            GX2InitTextureRegs(&dt);
            x->has_tex[0] = true;
        }
        if (x->drawn) {
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE), x->cb.surface.image,
                          x->cb.surface.imageSize);
            x->drawn = false;
        }
        state_valid = false;  // G3: GX2 state changed outside a draw's state block
        GX2SetContextState(ctx);
        GX2SetColorBuffer(&x->qcb, GX2_RENDER_TARGET_0);
        GX2SetViewport(0, 0, (float)W, (float)H, 0.0f, 1.0f);
        GX2SetScissor(0, 0, W, H);
        GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE);
        GX2SetRasterizerClipControlEx(TRUE, TRUE, TRUE);
        GX2SetDepthStencilControl(FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS, FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                                  GX2_COMPARE_FUNC_ALWAYS, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                                  GX2_STENCIL_FUNCTION_KEEP);
        GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
        GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, FALSE, TRUE);
        GX2SetTargetChannelMasks((GX2ChannelMask)0xF, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
        float vs[4] = {2.0f / W, -2.0f / H, 0, 1.0f};
        uint8_t *vb = alloc(16, GX2_UNIFORM_BLOCK_ALIGNMENT);
        float *vtx = (float *)alloc(6 * VTX_BYTES, 256);
        if (!vb || !vtx) return nullptr;
        swap_copy(vb, vs, 16);
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, 16);
        const float corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
        memset(vtx, 0, 6 * VTX_BYTES);
        for (int i = 0; i < 6; i++) {
            float *o = vtx + i * VTX_FLOATS;
            o[0] = corner[i][0] * W, o[1] = corner[i][1] * H, o[2] = 0.0f, o[3] = 1.0f;
            o[16] = corner[i][0], o[17] = corner[i][1];  // t0: texel edges, sampled at the centres
        }
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
        GX2SetShaderMode(GX2_SHADER_MODE_UNIFORM_BLOCK);
        GX2SetFetchShader(&prog->fetch);
        GX2SetVertexShader(prog->vs);
        GX2SetPixelShader(prog->ps);
        if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
        GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
        GX2Sampler smp;
        GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_POINT);
        GX2SetPixelTexture(&x->tex[0], prog->samplers[0]);
        GX2SetPixelSampler(&smp, prog->samplers[0]);
        GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE), x->qcb.surface.image,
                      x->qcb.surface.imageSize);
        pending = true;
        return &x->qtex;
    }
    // stage 1f: the tiled copy still matches guest RAM when nothing wrote the surface's pages since the write-back
    bool unchanged(Nv2a &g, const Target &t) const
    {
        Nv2a::RamWatch *rw = g.ram_watch;
        return rw && t.stamp && t.stamp == rw->stamp(rw->ctx, t.addr, t.bytes) + 1;
    }
    std::unordered_map<uint64_t, Target> targets;
    GX2DepthBuffer depth{};
    unsigned depth_w = 0, depth_h = 0;
    GX2Texture tex[4]{};
    // G3 (marker nogx2cache: off): the GX2 state a draw set last, kept while nothing else touched GX2 (state_valid:
    // cleared by every copy / clear / present / reload outside a draw's state block), so unchanged setters are skipped
    // and the context state is not reloaded every draw
    bool state_valid = false;
    struct PalMemo { uint32_t pa = 0; uint32_t hash = 0; uint64_t stamp = 0; };  // G5: I8 palette hashes by address
    PalMemo pal_memo[64];
    uint32_t scw[16][10]{};
    uint8_t scn[16]{};
    bool sc_ok[16]{};
    // the arguments of setter id: true if they equal the last call's (skip it), else remembered
    bool sc_same(unsigned id, std::initializer_list<uint32_t> w)
    {
        uint32_t *d = scw[id];
        if (sc_ok[id] && scn[id] == w.size()) {
            unsigned i = 0;
            for (uint32_t v : w) if (d[i++] != v) goto differ;
            return true;
        }
    differ:
        unsigned i = 0;
        for (uint32_t v : w) d[i++] = v;
        scn[id] = (uint8_t)w.size(), sc_ok[id] = true;
        return false;
    }
    GX2Texture notex_tex[4]{};  // G ceiling gceilnotex: each stage's first texture
    bool notex_have[4]{};
    // decoded textures (RGBA8, linear): guest texture identity -> GPU copy. Over tex_cache_max, the entries the
    // current draw does not use are freed after the GPU is idle (evict_textures)
    typedef std::array<uint64_t, 6> TexKey;  // base, format, size, bytes hash, image rect, palette (I8: register ^ its bytes' hash)
    struct TexEntry {
        void *mem = nullptr;
        uint32_t size = 0, align = 0;
        uint64_t used = 0;  // draw_no of the last draw that sampled it
        GX2Texture tex;     // its GX2 setup (surface size, registers), once made
        bool has_tex = false;
        uint32_t gen = 0;   // bumped when texinplace re-keys the entry to a newer version (memo / fast pointers check it)
    };
    std::map<TexKey, TexEntry> tex_cache;
    // texinplace (marker notexinplace: off): a guest texture identity (TexKey without the bytes hash and palette: base,
    // format, size, rect) keeps at most TEX_VERSIONS decoded versions. A new version past that takes over the least
    // recently used one's map node (re-keyed, gen bumped). Its old buffer may still be sampled by queued draws, so it
    // waits in tex_pending until the GPU is idle (the next waiting sync or an eviction), then goes to tex_pool (free
    // buffers by size and alignment), where the next decode of that size takes it instead of a heap allocation. A
    // rewritten slot (MvC2's sprite slots and hit-flash palettes) so keeps a bounded set of copies instead of one dead
    // copy per rewrite (the 192 MB budget filled in 17 s of a live fight, then evictions with GX2DrawDone).
    static constexpr unsigned TEX_VERSIONS = 4;
    static constexpr uint64_t TEX_POOL_MAX = 16u << 20;
    typedef std::map<TexKey, TexEntry>::iterator TexIt;
    typedef std::array<uint64_t, 4> TexId;
    struct TexSlot {
        TexIt v[TEX_VERSIONS];
        unsigned n = 0;
    };
    std::map<TexId, TexSlot> tex_slots;
    static TexId tex_id(const TexKey &k) { return TexId{k[0], k[1], k[2], k[4]}; }
    static uint64_t pool_key(uint32_t size, uint32_t align) { return (uint64_t)size << 32 | align; }
    std::vector<std::pair<void *, uint64_t>> tex_pending;  // retired buffers (pool_key) the GPU may still read
    std::map<uint64_t, std::vector<void *>> tex_pool;       // free buffers by pool_key
    uint64_t tex_spare_bytes = 0, tex_pool_bytes = 0;       // spare: pending + pool (counted against the budget)
    // a decoded-copy buffer: a pooled one of that size first (texinplace)
    void *tex_mem(uint32_t size, uint32_t align)
    {
        auto p = tex_pool.find(pool_key(size, align));
        if (p != tex_pool.end() && !p->second.empty()) {
            void *m = p->second.back();
            p->second.pop_back();
            tex_pool_bytes -= size, tex_spare_bytes -= size;
            owner->tex_pool_hits++;
            return m;
        }
        owner->tex_heap_allocs++;
        return gpu_alloc(size, align);
    }
    // the GPU is idle (after GX2DrawDone): retired buffers may be written again
    void tex_release_pending()
    {
        for (auto &b : tex_pending) {
            const uint32_t size = (uint32_t)(b.second >> 32);
            if (tex_pool_bytes + size > TEX_POOL_MAX) {
                MEMFreeToDefaultHeap(b.first);
                tex_spare_bytes -= size;
                continue;
            }
            tex_pool[b.second].push_back(b.first);
            tex_pool_bytes += size;
        }
        tex_pending.clear();
        tex_publish();
    }
    // the GPU is idle: every spare buffer back to the heap (eviction)
    void tex_free_spare()
    {
        for (auto &b : tex_pending) MEMFreeToDefaultHeap(b.first);
        tex_pending.clear();
        for (auto &kv : tex_pool)
            for (void *m : kv.second) MEMFreeToDefaultHeap(m);
        tex_pool.clear();
        tex_spare_bytes = tex_pool_bytes = 0;
    }
    // an entry leaves the cache: forget it in its identity's version list
    void tex_slot_drop(TexIt it)
    {
        auto s = tex_slots.find(tex_id(it->first));
        if (s == tex_slots.end()) return;
        TexSlot &sl = s->second;
        for (unsigned j = 0; j < sl.n; j++)
            if (sl.v[j] == it) {
                sl.v[j] = sl.v[--sl.n];
                break;
            }
        if (!sl.n) tex_slots.erase(s);
    }
    void tex_publish()  // occupancy for the TEXCACHE line (read by the stats thread)
    {
        owner->tex_live_bytes = tex_cache_bytes, owner->tex_live_n = tex_cache.size(), owner->tex_spare_bytes = tex_spare_bytes;
    }
    // a new cache entry for key (not in the cache), its buffer of size / align not yet decoded (has_tex false);
    // tex_cache.end() when out of memory
    TexIt tex_new(const TexKey &key, uint32_t size, uint32_t align)
    {
        const bool inplace = owner->tex_inplace;
        const TexId id = tex_id(key);
        if (inplace) {
            TexSlot &s = tex_slots[id];
            if (s.n == TEX_VERSIONS) {
                // the least recently used version not sampled by this draw (one sampled by an earlier stage of this
                // draw keeps its buffer: queued draws only read the old buffer, which waits in tex_pending)
                unsigned vi = TEX_VERSIONS;
                for (unsigned j = 0; j < s.n; j++)
                    if (s.v[j]->second.used < draw_no && (vi == TEX_VERSIONS || s.v[j]->second.used < s.v[vi]->second.used)) vi = j;
                if (vi < TEX_VERSIONS) {
                    void *m = tex_mem(size, align);
                    if (!m) return tex_cache.end();
                    auto nh = tex_cache.extract(s.v[vi]);
                    TexEntry &e = nh.mapped();
                    tex_pending.push_back({e.mem, pool_key(e.size, e.align)});
                    tex_spare_bytes += e.size;
                    tex_cache_bytes = tex_cache_bytes - e.size + size;
                    e.mem = m, e.size = size, e.align = align, e.used = 0, e.has_tex = false, e.gen++;
                    nh.key() = key;
                    s.v[vi] = tex_cache.insert(std::move(nh)).position;
                    owner->tex_replaced++;
                    tex_publish();
                    return s.v[vi];
                }
            }
        }
        if (tex_cache_bytes + tex_spare_bytes + size > tex_cache_max) evict_textures();
        TexEntry e;
        e.mem = inplace ? tex_mem(size, align) : gpu_alloc(size, align);
        e.size = size, e.align = align;
        if (!e.mem) return tex_cache.end();
        tex_cache_bytes += e.size;
        TexIt it = tex_cache.emplace(key, e).first;
        if (inplace) {
            TexSlot &s = tex_slots[id];  // (again: the eviction may have dropped it)
            if (s.n < TEX_VERSIONS) s.v[s.n++] = it;  // else every version is in this draw: untracked, LRU evicts it
        }
        tex_publish();
        return it;
    }
    // texceil8 (M1 ceiling, timing only): an I8 texture's first decoded copy by address / format / size
    std::map<std::array<uint64_t, 3>, TexKey> ceil8;
    // texture fast map: a watched texture's identity -> its cached copy, valid at a page stamp (as tex_memo, for any
    // texture rather than each stage's last one)
    struct TexFast {
        TexEntry *entry = nullptr;
        uint64_t stamp = 0, evict_gen = 0, targets_gen = 0;
        uint32_t gen = 0;  // entry->gen when it was remembered (texinplace re-keys entries)
    };
    struct ArrHash6 {
        size_t operator()(const std::array<uint64_t, 6> &a) const
        {
            uint64_t h = 1469598103934665603ull;
            for (uint64_t v : a) h = (h ^ v) * 1099511628211ull;
            return (size_t)(h ^ (h >> 32));
        }
    };
    std::unordered_map<std::array<uint64_t, 6>, TexFast, ArrHash6> tex_fast;
    // per texture stage, the cached texture the last draw bound and why it was valid (T5: the same texture with no
    // guest write to its pages, no new render target and no eviction since needs no map lookups or target scan)
    struct TexMemo {
        TexEntry *entry = nullptr;
        std::array<uint64_t, 4> vkey{};
        uint64_t t7 = 0, stamp = 0;  // stamp: the page-watch stamp + 1 it was validated at
        uint64_t pal = 0;            // the palette key it was validated with (I8 textures)
        uint64_t evict_gen = 0, targets_gen = 0;
        uint32_t gen = 0;  // entry->gen when it was remembered
    };
    TexMemo tex_memo[4];
    uint64_t evict_gen = 0, targets_gen = 0;  // bumped by evict_textures / a new render target
    // textures whose bytes were hashed while their pages were watched (stage 1c): same stamp, same bytes
    struct TexValid {
        uint64_t stamp = 0, hash = 0;
    };
    std::map<std::array<uint64_t, 4>, TexValid> tex_valid;
    // direct arrays: persistent GPU copies of vertex ranges the guest left unchanged (page watch), by start << 32 | length;
    // a range that changed twice is dynamic (copied into the stream every draw). Dropped copies are freed after a sync
    struct VbCopy { void *mem = nullptr; uint64_t stamp = 0, used = 0; uint32_t size = 0, changes = 0; };
    std::unordered_map<uint64_t, VbCopy> vb_cache;
    std::vector<void *> vb_free_later;
    uint64_t vb_cache_bytes = 0;
    static constexpr uint64_t VB_CACHE_MAX = 32u << 20;
    bool overlaps_target(uint32_t lo, uint32_t hi) const
    {
        for (auto &kv : targets)
            if (lo < kv.second.addr + kv.second.bytes && kv.second.addr < hi) return true;
        return false;
    }
    uint64_t tex_cache_bytes = 0, draw_no = 0;
    // decoded-texture budget, sized at the first texture from the free heap (was a fixed 48 MB: Halo's face-on
    // Pillar of Autumn shot needs a little more, and LRU at the cap re-decoded ~100 textures a frame, 1.8 fps):
    // free - TEX_HEAP_RESERVE, between 48 and 192 MB; eviction goes down to 3/4 of it
    static constexpr uint64_t TEX_CACHE_MIN = 48u << 20, TEX_CACHE_CAP = 192u << 20, TEX_HEAP_RESERVE = 96u << 20;
    uint64_t tex_cache_max = 0, tex_cache_keep = 0;
    void tex_cache_size()
    {
        if (tex_cache_max) return;
        // wut's sbrk holds all of MEM2 for malloc (the default heap allocates through it), so the MEM2 heap's own free
        // size reads 0: probe the largest block malloc gives instead (16 MB steps, freed at once)
        uint64_t free = 0;
        for (uint64_t t = 512u << 20; t >= 16u << 20 && !free; t -= 16u << 20)
            if (void *m = malloc((size_t)t)) free = t, ::free(m);
        uint64_t m = free > TEX_HEAP_RESERVE ? free - TEX_HEAP_RESERVE : 0;
        m = std::min(std::max(m, TEX_CACHE_MIN), TEX_CACHE_CAP);
        tex_cache_max = m, tex_cache_keep = m / 4 * 3;
        owner->tex_cache_mb = (uint32_t)(m >> 20), owner->tex_heap_free_mb = (uint32_t)(free >> 20);
        olive::log(olive::LogCh::GPU, olive::LogLv::INFO, "[gx2] texture cache %llu MB (heap free %llu MB)\n", (unsigned long long)(m >> 20), (unsigned long long)(free >> 20));
    }
    // no GX2 calls here: the console runner's renderer is a static, destroyed after main returns, when GX2 is
    // already shut down (GX2DrawDone then never returns: the console hung on the exit transition). The owner
    // drains the GPU before shutting GX2 down.
    ~Impl()
    {
        for (auto &kv : tex_cache) MEMFreeToDefaultHeap(kv.second.mem);
        tex_free_spare();
    }
    void evict_textures()
    {
        GX2DrawDone();  // queued draws may still sample what goes
        evict_gen++;
        owner->tex_evictions++;
        tex_free_spare();  // (texinplace) retired and pooled buffers first
        std::vector<std::pair<uint64_t, TexKey>> lru;
        for (auto &kv : tex_cache) lru.push_back({kv.second.used, kv.first});
        std::sort(lru.begin(), lru.end());
        for (auto &e : lru) {
            if (tex_cache_bytes <= tex_cache_keep || e.first >= draw_no) break;
            auto it = tex_cache.find(e.second);
            MEMFreeToDefaultHeap(it->second.mem);
            tex_cache_bytes -= it->second.size;
            owner->tex_evicted++, owner->tex_evicted_kb += it->second.size >> 10;
            tex_slot_drop(it);
            tex_cache.erase(it);
        }
        tex_publish();
    }
    // a texture over guest RAM that a target holds newer pixels for (render to texture): sync first
    bool overlaps_dirty(uint32_t lo, uint32_t hi) const
    {
        for (auto &kv : targets)
            if (kv.second.dirty && lo < kv.second.addr + kv.second.bytes && kv.second.addr < hi) return true;
        return false;
    }
    bool pending = false, failed = false;
    char log[2048];
    std::string *info = nullptr;  // Gx2Renderer::info

    bool init()
    {
        InitGLSLCompiler();
        ctx = (GX2ContextState *)gpu_alloc(sizeof(GX2ContextState), GX2_CONTEXT_STATE_ALIGNMENT);
        memset(ctx, 0, sizeof *ctx);
        GX2SetupContextStateEx(ctx, TRUE);
        stream = (uint8_t *)gpu_alloc(stream_size, 256);
        return ctx && stream;
    }

    // nullptr when the request is larger than the whole stream (the caller refuses the draw before drawing: its
    // fallback path draws it; cleanup audit: a vertex program's packed inputs can reach 16 MB)
    uint8_t *alloc(uint32_t size, uint32_t align)
    {
        if (size > stream_size - 256) { stream_too_big++; return nullptr; }
        uint32_t at = (stream_off + align - 1) & ~(align - 1);
        if (at + size > stream_size) {
            GX2DrawDone();  // everything queued may still read the stream
            stream_wraps++;
            at = 0;
        }
        stream_off = at + size;
        return stream + at;
    }

    // vs_src: VERTEX_SHADER (CPU-transformed vertices), or a translated vertex program reading the inputs in_mask
    // (packed in slot order, 16 bytes each)
    Program *program(const std::string &ps_src, const std::string *vs_src = nullptr, uint16_t in_mask = 0)
    {
        const std::string key = vs_src ? *vs_src + '\x01' + ps_src : ps_src;
        auto it = programs.find(key);
        if (it != programs.end()) return it->second.ps ? &it->second : nullptr;
        Program &p = programs[key];
        log[0] = 0;
        Gx2Renderer &r = *owner;
        const uint64_t kh = r.shader_cache ? shader_key_hash(key) : 0;
        bool loaded = false;
        if (r.shader_cache) {  // W13: a pair compiled by an earlier run
            auto d = disk.find(kh);
            if (d != disk.end() && d->second.keylen == key.size()) {
                const OSTime t0 = OSGetSystemTime();
                loaded = shader_pair_load(d->second.blob.data(), d->second.blob.size(), &p.vs, &p.ps);
                r.shader_load_ticks += OSGetSystemTime() - t0;
                if (loaded) r.shader_loads++;
                else r.shader_load_bad++, p.vs = nullptr, p.ps = nullptr;
            }
        }
        if (!loaded) {
            const OSTime t0 = OSGetSystemTime();
            const bool ok = CompileShaderPair(vs_src ? vs_src->c_str() : VERTEX_SHADER, ps_src.c_str(), GLSL_COMPILE_BLOCK,
                                              &p.vs, &p.ps, log, sizeof log, GLSL_COMPILER_FLAG_NONE) != GLSL_SHADER_MODE_ERROR;
            const uint64_t d = OSGetSystemTime() - t0;
            r.shader_compiles++, r.shader_compile_ticks += d;
            if (d > r.shader_compile_max) r.shader_compile_max = d;
            if (!ok) {
                olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[gx2] shader pair failed: %s\n%s\n%s\n", log, vs_src ? vs_src->c_str() : "", ps_src.c_str());
                p.ps = nullptr;
                return nullptr;
            }
            if (r.shader_cache) {
                FreshPair fp{kh, (uint32_t)key.size(), shader_pair_save(p.vs, p.ps)};
                std::lock_guard<std::mutex> g(fresh_mx);
                fresh.push_back(std::move(fp));
            }
        }
        p.in_mask = in_mask;
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, p.vs->program, p.vs->size);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, p.ps->program, p.ps->size);
        GX2AttribStream streams[16];
        uint32_t n = 0;
        for (unsigned i = 0; i < p.vs->attribVarCount; i++) {
            const char *name = p.vs->attribVars[i].name;
            static const char *names[8] = {"a_pos", "a_d0", "a_d1", "a_fog", "a_t0", "a_t1", "a_t2", "a_t3"};
            int off = -1;
            if (vs_src && name[0] == 'v' && name[1] >= '0' && name[1] <= '9') {
                unsigned slot = (unsigned)atoi(name + 1);
                if (slot < 16 && (in_mask & (1u << slot))) off = 16 * __builtin_popcount(in_mask & ((1u << slot) - 1));
            } else if (!vs_src)
                for (unsigned k = 0; k < 8; k++)
                    if (!strcmp(name, names[k])) off = (int)k * 16;
            if (off >= 0 && n < 16) {
                    GX2AttribStream &st = streams[n++];
                    memset(&st, 0, sizeof st);
                    st.location = p.vs->attribVars[i].location;
                    st.buffer = 0;
                    st.offset = (uint32_t)off;
                    st.format = GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32;
                    st.type = GX2_ATTRIB_INDEX_PER_VERTEX;
                    st.mask = 0x00010203;
                    st.endianSwap = GX2_ENDIAN_SWAP_DEFAULT;
                }
        }
        uint32_t size = GX2CalcFetchShaderSizeEx(n, GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
        p.fetch_mem = gpu_alloc(size, GX2_SHADER_PROGRAM_ALIGNMENT);
        GX2InitFetchShaderEx(&p.fetch, (uint8_t *)p.fetch_mem, n, streams, GX2_FETCH_SHADER_TESSELLATION_NONE,
                             GX2_TESSELLATION_MODE_DISCRETE);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, p.fetch_mem, size);
        for (unsigned i = 0; i < p.vs->uniformBlockCount; i++)
            if (!strcmp(p.vs->uniformBlocks[i].name, "vs_data")) p.vs_block = (int)p.vs->uniformBlocks[i].offset;
        for (unsigned i = 0; i < p.ps->uniformBlockCount; i++)
            if (!strcmp(p.ps->uniformBlocks[i].name, "ps_data")) p.ps_block = (int)p.ps->uniformBlocks[i].offset;
        for (unsigned i = 0; i < p.ps->samplerVarCount; i++) {
            const char *name = p.ps->samplerVars[i].name;
            if (!strncmp(name, "tex", 3) && name[3] >= '0' && name[3] <= '3') p.samplers[name[3] - '0'] = (int)p.ps->samplerVars[i].location;
        }
        if (info && info->empty()) {
            char b[160];
            snprintf(b, sizeof b, "vs_block %d ps_block %d, %u/%u vertex inputs", p.vs_block, p.ps_block, n, p.vs->attribVarCount);
            *info = b;
        }
        return &p;
    }

    Target *target(uint8_t *ram, uint32_t addr, uint32_t pitch, unsigned w, unsigned h)
    {
        uint64_t key = (uint64_t)addr << 32 | (uint64_t)pitch << 16 | h;
        auto it = targets.find(key);
        if (it != targets.end()) return &it->second;
        GX2Surface gs;
        memset(&gs, 0, sizeof gs);
        GX2Surface &sf = gs;
        sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
        sf.width = pitch / 4;
        sf.height = h;
        sf.depth = 1;
        sf.mipLevels = 1;
        sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
        sf.aa = GX2_AA_MODE1X;
        sf.use = (GX2SurfaceUse)(GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_COLOR_BUFFER);
        sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&sf);
        uintptr_t image = (uintptr_t)(ram + addr);
        if (sf.pitch * 4 != pitch || (image & (sf.alignment - 1))) {
            olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[gx2] surface %08x pitch %u: GX2 wants pitch %u px, alignment %u (software path)\n", addr,
                    pitch, sf.pitch, sf.alignment);
            return nullptr;
        }
        sf.image = (void *)image;
        Target &t = targets[key];
        targets_gen++;
        t.guest = gs;
        t.addr = addr;
        t.bytes = pitch * h;
        memset(&t.cb, 0, sizeof t.cb);
        GX2Surface &ts = t.cb.surface;
        ts = gs;
        ts.use = (GX2SurfaceUse)(GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_COLOR_BUFFER);
        ts.tileMode = GX2_TILE_MODE_DEFAULT;
        ts.image = nullptr;
        GX2CalcSurfaceSizeAndAlignment(&ts);
        ts.image = gpu_alloc(ts.imageSize, ts.alignment);
        t.cb.viewNumSlices = 1;
        GX2InitColorBufferRegs(&t.cb);
        (void)w;
        return &t;
    }
    // a swizzled guest surface (power-of-two w x h, A8R8G8B8 / X8R8G8B8 or R5G6B5): tiled copy, linear RGBA8 staging
    // and depth buffer of its own
    Target *target_swz(uint32_t ram_size, uint32_t addr, uint32_t cfmt, unsigned w, unsigned h)
    {
        const unsigned gbpp = cfmt == 3 ? 2 : 4;
        uint64_t key = (uint64_t)addr << 32 | (uint64_t)w << 16 | 0x8000 | (gbpp == 2 ? 0x4000 : 0) | h;
        auto it = targets.find(key);
        if (it != targets.end()) return &it->second;
        if (w > 2048 || h > 2048 || (uint64_t)addr + (uint64_t)w * h * gbpp > ram_size) return nullptr;
        GX2Surface sf;
        memset(&sf, 0, sizeof sf);
        sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
        sf.width = w;
        sf.height = h;
        sf.depth = 1;
        sf.mipLevels = 1;
        sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
        sf.aa = GX2_AA_MODE1X;
        sf.use = (GX2SurfaceUse)(GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_COLOR_BUFFER);
        sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&sf);
        sf.image = gpu_alloc(sf.imageSize, sf.alignment);
        if (!sf.image) return nullptr;
        Target &t = targets[key];
        targets_gen++;
        t.guest = sf;
        t.addr = addr;
        t.bytes = w * h * gbpp;
        t.swz = true, t.cfmt = cfmt, t.gbpp = gbpp, t.sw = w, t.sh = h;
        memset(&t.cb, 0, sizeof t.cb);
        GX2Surface &ts = t.cb.surface;
        ts = sf;
        ts.tileMode = GX2_TILE_MODE_DEFAULT;
        ts.image = nullptr;
        GX2CalcSurfaceSizeAndAlignment(&ts);
        ts.image = gpu_alloc(ts.imageSize, ts.alignment);
        t.cb.viewNumSlices = 1;
        GX2InitColorBufferRegs(&t.cb);
        GX2Surface &zs = t.zb.surface;
        zs.dim = GX2_SURFACE_DIM_TEXTURE_2D;
        zs.width = w;
        zs.height = h;
        zs.depth = 1;
        zs.mipLevels = 1;
        zs.format = GX2_SURFACE_FORMAT_UNORM_R24_X8;
        zs.aa = GX2_AA_MODE1X;
        zs.use = GX2_SURFACE_USE_DEPTH_BUFFER;
        zs.tileMode = GX2_TILE_MODE_DEFAULT;
        GX2CalcSurfaceSizeAndAlignment(&zs);
        zs.image = gpu_alloc(zs.imageSize, zs.alignment);
        t.zb.viewNumSlices = 1;
        t.zb.depthClear = 1.0f;
        GX2InitDepthBufferHiZEnable(&t.zb, FALSE);
        GX2InitDepthBufferRegs(&t.zb);
        state_valid = false;  // G3
        GX2ClearDepthStencilEx(&t.zb, 1.0f, 0, GX2_CLEAR_FLAGS_BOTH);
        return &t;
    }
    // Morton offsets of a swizzled surface: (su[x] | sv[y]) pixels, u first (as Nv2a::surf_offset)
    static void swz_tables(unsigned w, unsigned h, std::vector<uint32_t> &su, std::vector<uint32_t> &sv)
    {
        su.assign(w, 0), sv.assign(h, 0);
        uint32_t bit = 1;
        for (uint32_t m = 1; m < w || m < h; m <<= 1) {
            if (m < w) { for (unsigned x = 0; x < w; x++) if (x & m) su[x] |= bit; bit <<= 1; }
            if (m < h) { for (unsigned y = 0; y < h; y++) if (y & m) sv[y] |= bit; bit <<= 1; }
        }
    }
    // guest RAM (swizzled) -> staging: bytes B, G, R, A as an A8R8G8B8 guest pixel (R5G6B5 widened, alpha 1)
    void swz_load(Target &t, const uint8_t *ram)
    {
        std::vector<uint32_t> su, sv;
        swz_tables(t.sw, t.sh, su, sv);
        uint8_t *st = (uint8_t *)t.guest.image;
        const uint32_t sp = t.guest.pitch * 4;
        const uint8_t *g = ram + t.addr;
        for (unsigned y = 0; y < t.sh; y++) {
            uint8_t *d = st + y * sp;
            for (unsigned x = 0; x < t.sw; x++, d += 4) {
                const uint8_t *s = g + (su[x] | sv[y]) * t.gbpp;
                if (t.gbpp == 4) { memcpy(d, s, 4); continue; }
                uint32_t v = s[0] | s[1] << 8, r = (v >> 11) & 31, gg = (v >> 5) & 63, b = v & 31;
                d[0] = (uint8_t)(b << 3 | b >> 2), d[1] = (uint8_t)(gg << 2 | gg >> 4), d[2] = (uint8_t)(r << 3 | r >> 2), d[3] = 0xFF;
            }
        }
    }
    // staging -> guest RAM (swizzled; R5G6B5 rounded as the software renderer packs it)
    void swz_store(const Target &t, uint8_t *ram)
    {
        std::vector<uint32_t> su, sv;
        swz_tables(t.sw, t.sh, su, sv);
        const uint8_t *st = (const uint8_t *)t.guest.image;
        const uint32_t sp = t.guest.pitch * 4;
        uint8_t *g = ram + t.addr;
        for (unsigned y = 0; y < t.sh; y++) {
            const uint8_t *s = st + y * sp;
            for (unsigned x = 0; x < t.sw; x++, s += 4) {
                uint8_t *d = g + (su[x] | sv[y]) * t.gbpp;
                if (t.gbpp == 4) { memcpy(d, s, 4); continue; }
                uint32_t r = (s[2] * 31u + 127) / 255, gg = (s[1] * 63u + 127) / 255, b = (s[0] * 31u + 127) / 255;
                uint32_t v = r << 11 | gg << 5 | b;
                d[0] = (uint8_t)v, d[1] = (uint8_t)(v >> 8);
            }
        }
    }

    void ensure_depth(unsigned w, unsigned h)
    {
        if (depth_w >= w && depth_h >= h) return;
        GX2DrawDone();
        if (depth.surface.image) MEMFreeToDefaultHeap(depth.surface.image);
        memset(&depth, 0, sizeof depth);
        GX2Surface &sf = depth.surface;
        sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
        sf.width = w;
        sf.height = h;
        sf.depth = 1;
        sf.mipLevels = 1;
        sf.format = GX2_SURFACE_FORMAT_UNORM_R24_X8;
        sf.aa = GX2_AA_MODE1X;
        sf.use = GX2_SURFACE_USE_DEPTH_BUFFER;
        sf.tileMode = GX2_TILE_MODE_DEFAULT;
        GX2CalcSurfaceSizeAndAlignment(&sf);
        sf.image = gpu_alloc(sf.imageSize, sf.alignment);
        depth.viewNumSlices = 1;
        depth.depthClear = 1.0f;
        GX2InitDepthBufferHiZEnable(&depth, FALSE);
        GX2InitDepthBufferRegs(&depth);
        state_valid = false;  // G3
        GX2ClearDepthStencilEx(&depth, 1.0f, 0, GX2_CLEAR_FLAGS_BOTH);
        GX2SetContextState(ctx);
        depth_w = w;
        depth_h = h;
    }
};

}  // namespace olive
#endif
