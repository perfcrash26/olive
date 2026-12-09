// GX2 renderer: draws (immediate, arrays, direct buffers, vertex programs on the GPU)
#ifdef __WIIU__
#include "video/gx2_internal.h"
#include "common/fastcopy.h"

namespace olive {

bool Gx2Renderer::draw(Nv2a &g, const std::vector<Nv2aVtx> &tris) { return draw_impl(g, &tris, nullptr, 0, 0); }

uint64_t Gx2Renderer::vp_compiles() const { return p_->vp_compiles; }

bool Gx2Renderer::draw_program(Nv2a &g, const float *in, size_t n, unsigned prim)
{
    return draw_impl(g, nullptr, in, n, prim);
}

bool Gx2Renderer::draw_arrays(Nv2a &g, const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax)
{
    return draw_impl(g, nullptr, nullptr, n, prim, idx, imin, imax);
}

// an NV2A array attribute (type, size) as a GX2 fetch format over its little-endian bytes: the same values
// decode_attr gives (S1 as SNORM: s / 32767 instead of (2s + 1) / 65535), absent components 0 and w 1; bytes: what
// the fetch reads. False: no such format (CMP: software fetch)
static bool direct_format(unsigned type, unsigned size, GX2AttribFormat &f, uint32_t &mask, uint32_t &bytes)
{
    const unsigned n = size == 7 ? 3 : size;
    if (!n || n > 4) return false;
    static const uint32_t sel[5] = {0, 0x00040405, 0x00010405, 0x00010205, 0x00010203};  // x y z w, 4: 0, 5: 1
    mask = sel[n];
    switch (type) {
    case 2:  // F
        f = n == 1 ? GX2_ATTRIB_FORMAT_FLOAT_32 : n == 2 ? GX2_ATTRIB_FORMAT_FLOAT_32_32
          : n == 3 ? GX2_ATTRIB_FORMAT_FLOAT_32_32_32 : GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32;
        bytes = 4 * n;
        return true;
    case 0: case 4:  // UB_D3D (B G R A bytes when 4) / UB_OGL
        f = n == 1 ? GX2_ATTRIB_FORMAT_UNORM_8 : n == 2 ? GX2_ATTRIB_FORMAT_UNORM_8_8 : GX2_ATTRIB_FORMAT_UNORM_8_8_8_8;
        bytes = n == 3 ? 4 : n;
        if (type == 0 && n == 4) mask = 0x02010003;
        return true;
    case 1: case 5: {  // S1 (normalized) / S32K (as is)
        const uint32_t t = n == 1 ? GX2_ATTRIB_TYPE_16 : n == 2 ? GX2_ATTRIB_TYPE_16_16 : GX2_ATTRIB_TYPE_16_16_16_16;
        f = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | (type == 5 ? GX2_ATTRIB_FLAG_SCALED : 0) | t);
        bytes = n == 3 ? 8 : 2 * n;
        return true;
    }
    case 6:  // CMP: the packed word, unpacked by the vertex shader (vp_glsl cmp)
        f = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32);
        mask = 0x00040405;
        bytes = 4;
        return true;
    default: return false;
    }
}

// tris: CPU-transformed triangles (VERTEX_SHADER); else `in`: n vertices' program inputs (64 floats each) for the
// translated vertex program, assembled as primitive `prim` (BEGIN_END 5..10) into the CPU path's triangle order
// a GX2 call inside draw_impl, timed (DRAWSUB gx2 us/draw per phase)
#define GXT(call) (gx_t0 = __builtin_ppc_get_timebase(), (call), gx_acc += __builtin_ppc_get_timebase() - gx_t0)
bool Gx2Renderer::draw_impl(Nv2a &g, const std::vector<Nv2aVtx> *tris, const float *in, size_t n, unsigned prim,
                            const uint32_t *didx, uint32_t imin, uint32_t imax)
{
    struct Timed {
        uint64_t &sum;
        OSTime t0 = OSGetSystemTime();
        ~Timed() { sum += OSGetSystemTime() - t0; }
    } timed{draw_ticks};
    uint64_t lap = __builtin_ppc_get_timebase();
    uint64_t gx_t0 = 0, gx_acc = 0;  // time inside GX2 calls (GXT), booked to the phase it falls in
    auto phase = [&](int ph) {
        uint64_t n = __builtin_ppc_get_timebase();
        if (n > lap) phase_ticks[ph] += n - lap;
        lap = n;
        gx2_call_ticks[ph] += gx_acc, gx_acc = 0;
    };
    auto tb = [] { return __builtin_ppc_get_timebase(); };  // sub-timers (DRAWSUB)
    Impl &P = *p_;
    if (P.failed) return false;
    uint16_t in_mask = 0;
    uint64_t vh = 0;
    const unsigned vp_start = g.kelvin_[0x1EA0 >> 2];  // PROGRAM_START
    if (!tris) {  // checks before any state changes: a refusal goes back to the CPU transform
        bool writes_c;
        if (vp_start >= 136) return false;
        const uint64_t s0 = tb();
        if (draw_reuse && P.vh_of == &g && P.vh_gen == g.vp_gen_ && P.vh_start == vp_start) {
            vh = P.vh, in_mask = P.vh_in, writes_c = P.vh_wc;  // no program word written since
        } else {
            vh = vp_hash(g.vp_, vp_start, in_mask, writes_c);
            if (vtxprof) vp_rehash++, vp_rehash_same += P.vh_of == &g && P.vh == vh;  // VPROG: the same program pushed again
            P.vh_of = &g, P.vh_gen = g.vp_gen_, P.vh_start = vp_start, P.vh = vh, P.vh_in = in_mask, P.vh_wc = writes_c;
        }
        sub_ticks[SB_VPHASH] += tb() - s0;
        if (vtxprof) vtxprof_vp(vh);
        if (writes_c || !in_mask || n < 3 || n > 65535 || prim < 5 || prim > 10) return false;
    }
    // direct arrays: every input the program reads as a GX2 fetch format (or a constant: no array), the bytes the
    // indices use inside RAM, 4-byte aligned. Planned before any state changes: a refusal fetches as usual
    struct DSlot { unsigned slot; bool konst; GX2AttribFormat fmt; uint32_t mask, lo, hi, stride, mis; };  // mis: fetch offset
    DSlot ds[16];
    unsigned nds = 0;
    uint32_t dmin = 0, dtotal = 0;
    uint16_t dcmp = 0;  // inputs fetched as CMP words
    const uint64_t spl0 = tb();
    if (didx) {
        if (imax - imin >= 65535) { direct_refused[2]++; return false; }
        dmin = imin;
        for (unsigned a = 0; a < 16; a++) {
            if (!(in_mask & (1u << a))) continue;
            DSlot &d = ds[nds++];
            d.slot = a;
            const uint32_t fmt = g.kelvin_[(0x1760 >> 2) + a], off = g.kelvin_[(0x1720 >> 2) + a];
            const unsigned type = fmt & 0xF, size = (fmt >> 4) & 0xF, stride = fmt >> 8;
            d.konst = size == 0;
            d.mis = 0;
            if (d.konst) continue;
            uint32_t bytes, base, limit;
            if (!direct_format(type, size, d.fmt, d.mask, bytes)) { direct_refused[0]++, direct_refused_detail = fmt; return false; }
            if (type == 6) dcmp |= (uint16_t)(1u << a);
            g.dma_object(g.kelvin_[((off & 0x80000000u) ? 0x1A0 : 0x19C) >> 2], base, limit);
            const uint32_t addr = (base + (off & 0x7FFFFFFF)) & (g.ram_size - 1);
            // the buffer starts at the dword below; a 16-bit (8-bit) attribute may sit 2 (1..3) bytes into it
            const uint32_t mis = addr & 3, unit = (type == 1 || type == 5) ? 2 : (type == 0 || type == 4) ? 1 : 4;
            if ((stride & 3) || !stride || (mis % unit)) { direct_refused[1]++, direct_refused_detail = fmt; return false; }
            if (mis) {  // fetched from the dword below, its components moved down by the select (a fetch offset of 2
                // misread: Halo's skinned characters came apart in Cemu)
                const unsigned n = size == 7 ? 3 : size, sh = mis / unit;
                if (unit == 4 || n + sh > 4) { direct_refused[1]++, direct_refused_detail = fmt; return false; }
                d.fmt = unit == 2 ? (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | (type == 5 ? GX2_ATTRIB_FLAG_SCALED : 0) |
                                                      (n + sh <= 2 ? GX2_ATTRIB_TYPE_16_16 : GX2_ATTRIB_TYPE_16_16_16_16))
                                  : GX2_ATTRIB_FORMAT_UNORM_8_8_8_8;
                uint32_t sel = 0;
                for (unsigned c = 0; c < 4; c++) sel = sel << 8 | (c < n ? c + sh : c == 3 ? 5 : 4);
                d.mask = sel;
                bytes = (n + sh <= 2 && unit == 2) ? 4 : (unit == 2 ? 8 : 4);
            }
            d.stride = stride;
            d.mis = 0;
            d.lo = addr - mis + imin * stride;
            d.hi = addr + imax * stride + bytes;
            if (d.hi > g.ram_size || d.hi < d.lo) { direct_refused[2]++; return false; }
            dtotal += d.hi - d.lo;
        }
        if (dtotal > (2u << 20)) { direct_refused[3]++; return false; }
    }
    sub_ticks[SB_PLAN] += tb() - spl0;
    P.draw_no++;
    if (!P.ctx && !P.init()) { P.failed = true; return false; }
    ram_ = g.ram;
    gpu_ = &g;
    const uint32_t *k = g.kelvin_;
    uint32_t fmt = k[0x208 >> 2], cfmt = fmt & 0xF, zfmt = (fmt >> 4) & 0xF;
    // software fallbacks by reason (CPU-transformed draws only: a refused GPU-program draw retries as one)
    auto refuse = [&](int r, uint32_t detail) {
        if (tris) refused[r]++, refused_detail[r] = detail;
        else refused_gpu[r]++;  // program / direct draws (the caller falls back; with gpusplit: late refusals)
        return false;
    };
    const unsigned stype = (fmt >> 8) & 0xF;  // 1 pitched, 2 swizzled
    const bool swz = stype == 2;
    if (stype != 1 && !swz) return refuse(0, fmt);
    if ((fmt >> 12) & 0xF) return refuse(1, fmt);                     // anti-aliased (supersampled) target
    const bool zcount = k[0x17CC >> 2] != 0;
    if (zcount && !P.query_free()) return refuse(2, 0);
    // X8R8G8B8 (Z / O) and A8R8G8B8; R5G6B5 on swizzled targets (the CPU packs it at the write-back)
    if (!(cfmt == 0x4 || cfmt == 0x5 || cfmt == 0x8 || (swz && cfmt == 0x3))) return refuse(3, cfmt);
    uint32_t cbase, lim;
    if (!g.dma_object(k[0x194 >> 2], cbase, lim)) return refuse(4, 0);
    cbase += k[0x210 >> 2];
    uint32_t pitch = k[0x20C >> 2] & 0xFFFF;
    uint32_t ch = k[0x200 >> 2], cv = k[0x204 >> 2];
    unsigned cx = ch & 0xFFFF, cw = ch >> 16, cy = cv & 0xFFFF, chh = cv >> 16;
    unsigned W = cx + cw, H = cy + chh;
    if (swz) W = 1u << ((fmt >> 16) & 0xFF), H = 1u << ((fmt >> 24) & 0xFF);  // the power-of-two surface
    if (!W || !H || (!pitch && !swz)) return refuse(5, pitch);
    const uint64_t stg0 = tb();
    Impl::Target *tg = swz ? P.target_swz(g.ram_size, cbase & (g.ram_size - 1), cfmt, W, H)
                           : P.target(g.ram, cbase & (g.ram_size - 1), pitch, W, H);
    if (!tg) return refuse(6, swz ? 0x10000 | W : pitch);
    GX2ColorBuffer *cb = &tg->cb;
    Nv2a::ShadeSetup S;
    sub_ticks[SB_TARGET] += tb() - stg0;
    const uint64_t ssh0 = tb();
    g.shade_setup(S);
    // texture shader modes: 1 plain 2D, 3 cube map (the format's cube bit, square swizzled faces); others: software
    sub_ticks[SB_SHADE] += tb() - ssh0;
    const uint64_t stv0 = tb();
    if (uint32_t bad = unsupported_stages(S)) return refuse(7, bad);
    bool rect[4] = {};
    Nv2a::TexView tv[4];
    for (unsigned i = 0; i < 4; i++)
        if (tex_kind(S, i)) {
            tv[i] = g.tex_view(i);
            if (S.tex_mode[i] == 2 && tv[i].d <= 1) S.tex_mode[i] = 1;  // PROJECT3D over a 2D texture: a 2D lookup
            rect[i] = S.tex_mode[i] == 1 && tv[i].linear_layout;
            const bool vol = S.tex_mode[i] == 2;
            if (tv[i].border || (tv[i].d > 1 && !vol) || (vol && tv[i].linear_layout) || (tv[i].color >= 0x2A && tv[i].color <= 0x31))
                return refuse(8, tv[i].color | (tv[i].border ? 0x100 : 0) | (tv[i].d > 1 ? 0x200 : 0));  // border / volume / depth
            if (tex_kind(S, i) == 3 && (!(tv[i].t[1] & 4) || tv[i].w != tv[i].h || tv[i].linear_layout))
                return refuse(7, 0x300 | (tv[i].t[1] & 4) | (tv[i].linear_layout ? 0x10 : 0));  // not a cube texture
        }
    Impl::Target *direct[4] = {};
    const GX2Texture *qtex[4] = {};  // rtt_quant: R5G6B5 render-to-texture without a sync
    for (unsigned i = 0; i < 4; i++)
        if (tex_kind(S, i)) {
            const Nv2a::TexView &t = tv[i];
            uint32_t bytes = tex_kind(S, i) == 3 ? 6 * cube_face_stride(t)
                             : (t.dxt ? ((t.w + 3) / 4) * ((t.h + 3) / 4) * (t.color == 0x0C ? 8 : 16)
                                      : (t.linear_layout ? t.pitch * t.h : t.w * t.h * t.bpp)) * (S.tex_mode[i] == 2 ? t.d : 1);
            uint32_t lo = t.base & (g.ram_size - 1);
            if (S.tex_mode[i] == 1 && (direct[i] = P.direct_target(t, lo, tg, rtt_swz, g.ram_watch))) continue;
            if (S.tex_mode[i] == 1 && rtt_swz && (qtex[i] = P.rtt_quant(t, lo, tg))) { rtt_quant_draws++; continue; }
            if (P.overlaps_dirty(lo, lo + bytes)) {
                for (auto &d : direct) d = nullptr;  // the sync writes every target back: decode as before
                for (auto &q : qtex) q = nullptr;
                rtt_syncs++;
                rtt_tex_fmt = t.t[1], rtt_tex_wh = t.w << 16 | t.h;
                rtt_tex_kind = t.color | (t.linear_layout ? 0x100 : 0) | S.tex_mode[i] << 12;
                for (auto &kv : P.targets) {
                    const Impl::Target &x = kv.second;
                    if (x.dirty && lo < x.addr + x.bytes && x.addr < lo + bytes) {
                        rtt_tg = (x.swz ? 0x100 : 0) | x.gbpp | (x.addr == lo ? 0x1000 : 0);
                        rtt_tg_wh = x.cb.surface.width << 16 | x.cb.surface.height;
                        break;
                    }
                }
                sync();  // the pixels the texture reads are still in a GPU copy
                break;
            }
        }
    sub_ticks[SB_TEXV] += tb() - stv0;  // texture views, direct / rounded binds, render-to-texture syncs
    static const char *SOLID_PS = "#version 430 core\nout vec4 color;\nvoid main() { color = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    const uint64_t sp0 = tb();
    Program *prog = debug_solid ? P.program(std::string(SOLID_PS))
                  : !tris ? P.program_vp(vh, g.vp_, vp_start, in_mask, S, rect, dcmp, small_cblk)
                          : (P.keyed = true, P.program_for(S, rect));
    sub_ticks[SB_PROGRAM] += tb() - sp0;
    if (!prog) return refuse(9, 0);
    phase(PH_SETUP);

    if (!gx2_cache || !P.state_valid) {  // G3: else GX2 still holds what the last draw set
        GXT(GX2SetContextState(P.ctx));
        memset(P.sc_ok, 0, sizeof P.sc_ok);
        P.state_valid = gx2_cache;
        ctx_loads++;
    } else ctx_skips++;
    // G3: setter id with its arguments, skipped when they equal the last call's
    auto sc = [&](unsigned id, std::initializer_list<uint32_t> w) {
        state_calls++;
        if (gx2_cache && P.sc_same(id, w)) { state_skips++; return true; }
        return false;
    };
    auto fbits = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    if (!tg->loaded && P.unchanged(g, *tg)) {
        tg->loaded = true;  // nothing wrote it since the write-back: the tiled copy is current (1f)
        reloads_skipped++;
    }
    if (!tg->loaded) {
        reloads++;  // the surface as the CPU left it (clears, text, blits) into the tiled copy
        if (tg->swz) P.swz_load(*tg, g.ram);  // unswizzled into the staging copy first
        const uint32_t gb = tg->swz ? tg->guest.imageSize : tg->bytes;
        DCFlushRange(tg->guest.image, gb);
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), tg->guest.image, gb));
        P.seg_begin();
        GXT(GX2CopySurface(&tg->guest, 0, 0, &cb->surface, 0, 0));
        P.seg_end();
        GXT(GX2SetContextState(P.ctx));
        memset(P.sc_ok, 0, sizeof P.sc_ok);  // the copy changed GX2 state: every setter again
        tg->loaded = true;
    }
    tg->dirty = true, tg->drawn = true;  // drawn: its caches flush before it is sampled (rtt_direct)

    if (debug_clear) {  // diagnostics: paint the target so a GPU-side present shows whether it is reached at all
        GXT(GX2ClearColor(cb, 1.0f, 0.0f, 0.0f, 1.0f));
        GXT(GX2SetContextState(P.ctx));
        memset(P.sc_ok, 0, sizeof P.sc_ok);
    }
    if (!sc(0, {(uint32_t)(uintptr_t)cb, (uint32_t)(uintptr_t)cb->surface.image})) GXT(GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0));
    bool has_z = zfmt != 0 && !debug_nodepth;
    if (has_z) {
        if (tg->swz) {
            if (!sc(1, {(uint32_t)(uintptr_t)&tg->zb, (uint32_t)(uintptr_t)tg->zb.surface.image})) GXT(GX2SetDepthBuffer(&tg->zb));  // its own (the main depth buffer stays the frame's)
        } else {
            P.ensure_depth(W, H);
            if (!P.state_valid) {  // ensure_depth cleared a new buffer: GX2 state changed, every setter again
                memset(P.sc_ok, 0, sizeof P.sc_ok);
                P.state_valid = gx2_cache;
                if (!sc(0, {(uint32_t)(uintptr_t)cb, (uint32_t)(uintptr_t)cb->surface.image})) GXT(GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0));
            }
            if (!sc(1, {(uint32_t)(uintptr_t)&P.depth, (uint32_t)(uintptr_t)P.depth.surface.image})) GXT(GX2SetDepthBuffer(&P.depth));
        }
    }
    if (!sc(2, {W, H})) GXT(GX2SetViewport(0, 0, (float)W, (float)H, 0.0f, 1.0f));
    if (debug_notests) { if (!sc(3, {0, 0, W, H})) GXT(GX2SetScissor(0, 0, W, H)); }
    else if (!sc(3, {cx, cy, cw, chh})) GXT(GX2SetScissor(cx, cy, cw, chh));
    if (tris) { if (!sc(4, {0, 0, 0})) GXT(GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE)); }  // culled on the CPU
    else {  // CULL_ENABLE / CULL_FACE / FRONT_FACE as the CPU path applies them (screen orientation is kept)
        const bool cull = k[0x308 >> 2] != 0;
        const uint32_t face = k[0x39C >> 2];
        const GX2FrontFace ff = k[0x3A0 >> 2] == 0x901 ? GX2_FRONT_FACE_CCW : GX2_FRONT_FACE_CW;
        const bool cf = cull && (face == 0x404 || face == 0x408), cbk = cull && (face == 0x405 || face == 0x408);
        if (!sc(4, {(uint32_t)ff, cf, cbk})) GXT(GX2SetCullOnlyControl(ff, cf, cbk));
    }
    if (!sc(5, {1})) GXT(GX2SetRasterizerClipControlEx(TRUE, TRUE, TRUE));  // z in [0, 1]

    // tests and blending
    bool zt = !debug_notests && has_z && k[0x30C >> 2], zw = zt && k[0x35C >> 2],
         st = !debug_notests && has_z && zfmt == 2 && k[0x32C >> 2];
    {
        const GX2CompareFunction zc = compare(k[0x354 >> 2]), scmp = compare(k[0x364 >> 2]);
        const GX2StencilFunction s1 = stencil_op(k[0x378 >> 2]), s2 = stencil_op(k[0x374 >> 2]), s3 = stencil_op(k[0x370 >> 2]);
        if (!sc(6, {zt, zw, (uint32_t)zc, st, (uint32_t)scmp, (uint32_t)s1, (uint32_t)s2, (uint32_t)s3}))
            GXT(GX2SetDepthStencilControl(zt, zw, zc, st, st, scmp, s1, s2, s3, scmp, s1, s2, s3));
    }
    uint8_t sref = k[0x368 >> 2] & 0xFF, smask = k[0x36C >> 2] & 0xFF, swmask = k[0x360 >> 2] & 0xFF;
    if (!sc(7, {smask, swmask, sref})) GXT(GX2SetStencilMask(smask, swmask, sref, smask, swmask, sref));
    {
        const bool at = S.alpha_test && !debug_notests;
        const GX2CompareFunction af = compare(S.alpha_func);
        const float ar = S.alpha_ref / 255.0f;
        if (!sc(8, {at, (uint32_t)af, fbits(ar)})) GXT(GX2SetAlphaTest(at, af, ar));
    }
    bool blend = k[0x304 >> 2] && !debug_notests;
    if (!sc(9, {blend})) GXT(GX2SetColorControl(GX2_LOGIC_OP_COPY, blend ? 1 : 0, FALSE, TRUE));
    if (blend) {
        GX2BlendMode sf = blend_factor(k[0x344 >> 2]), df = blend_factor(k[0x348 >> 2]);
        GX2BlendCombineMode op = blend_op(k[0x350 >> 2]);
        if (!sc(10, {(uint32_t)sf, (uint32_t)df, (uint32_t)op})) GXT(GX2SetBlendControl(GX2_RENDER_TARGET_0, sf, df, op, TRUE, sf, df, op));
        uint32_t bc = k[0x34C >> 2];
        if (!sc(11, {bc}))
            GXT(GX2SetBlendConstantColor((bc & 0xFF) / 255.0f, ((bc >> 8) & 0xFF) / 255.0f, ((bc >> 16) & 0xFF) / 255.0f,
                                     (bc >> 24) / 255.0f));  // B, G, R, A: the channels are stored swapped
    }
    uint32_t m = k[0x358 >> 2];
    unsigned cm = ((m & 0x01) ? 1 : 0) | ((m & 0x100) ? 2 : 0) | ((m & 0x10000) ? 4 : 0) | ((m & 0x1000000) ? 8 : 0);
    if (cfmt == 0x4 || cfmt == 0x5 || cfmt == 0x3) cm &= 7;  // X8 formats and R5G6B5: alpha not written
    if (debug_notests) cm = 15;
    if (!sc(12, {cm})) GXT(GX2SetTargetChannelMasks((GX2ChannelMask)cm, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0));

    phase(PH_STATE);
    // textures: decoded to RGBA8 (linear) each draw
    for (unsigned i = 0; i < 4; i++) {
        if (!tex_kind(S, i) || prog->samplers[i] < 0) continue;
        const Nv2a::TexView &t = tv[i];
        const bool cube = tex_kind(S, i) == 3;
        const bool vol = S.tex_mode[i] == 2;  // a volume (tv: d > 1)
        const uint32_t face_stride = cube ? cube_face_stride(t) : 0;
        GX2Texture &tx = P.tex[i];
        if (qtex[i]) {  // the R5G6B5 target's rounded copy (rtt_quant)
            tx = *qtex[i];
            GX2Sampler smp;
            unsigned mag = (t.filter >> 24) & 0xF;
            GXT(GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, mag == 1 ? GX2_TEX_XY_FILTER_MODE_POINT : GX2_TEX_XY_FILTER_MODE_LINEAR));
            GXT(GX2InitSamplerClamping(&smp, clamp_mode(t.address & 0xF), clamp_mode((t.address >> 8) & 0xF), GX2_TEX_CLAMP_MODE_CLAMP));
            GXT(GX2SetPixelTexture(&tx, prog->samplers[i]));
            GXT(GX2SetPixelSampler(&smp, prog->samplers[i]));
            continue;
        }
        if (Impl::Target *d = direct[i]) {  // the target's tiled copy itself (rtt_direct)
            const int a = t.color == 0x12 || t.color == 0x06;  // A8R8G8B8 (linear / swizzled): its alpha; X8: one
            if (!d->has_tex[a]) {
                GX2Texture &dt = d->tex[a];
                memset(&dt, 0, sizeof dt);
                dt.surface = d->cb.surface;
                dt.viewNumMips = 1;
                dt.viewNumSlices = 1;
                // stored B, G, R, A (the pixel shader writes res.bgra): R <- Z, G <- Y, B <- X, A <- W or 1
                dt.compMap = a ? 0x02010003 : 0x02010005;
                GXT(GX2InitTextureRegs(&dt));
                d->has_tex[a] = true;
            }
            if (d->drawn) {  // its colour caches out to memory before the texture unit reads it
                GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE),
                              d->cb.surface.image, d->cb.surface.imageSize));
                d->drawn = false;
            }
            tx = d->tex[a];
            rtt_direct_binds++;
            GX2Sampler smp;
            unsigned mag = (t.filter >> 24) & 0xF;
            GXT(GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, mag == 1 ? GX2_TEX_XY_FILTER_MODE_POINT : GX2_TEX_XY_FILTER_MODE_LINEAR));
            GXT(GX2InitSamplerClamping(&smp, clamp_mode(t.address & 0xF), clamp_mode((t.address >> 8) & 0xF), GX2_TEX_CLAMP_MODE_CLAMP));
            GXT(GX2SetPixelTexture(&tx, prog->samplers[i]));
            GXT(GX2SetPixelSampler(&smp, prog->samplers[i]));
            continue;
        }
        // decoded copies are cached by what the guest texture is (where, format, size, palette, and a hash of its
        // bytes): titles switch textures every draw, so one copy per stage missed nearly always (MvC2)
        uint32_t src_bytes = cube ? 6 * face_stride
                             : (t.dxt ? ((t.w + 3) / 4) * ((t.h + 3) / 4) * (t.color == 0x0C ? 8 : 16)
                                      : (t.linear_layout ? t.pitch * t.h : t.w * t.h * t.bpp)) * (vol ? t.d : 1);
        const OSTime th = OSGetSystemTime();
        uint64_t tl = __builtin_ppc_get_timebase();
        auto split = [&](int i) { uint64_t n = __builtin_ppc_get_timebase(); if (n > tl) tex_split[i] += n - tl; tl = n; };
        uint64_t hash = 1469598103934665603ull;
        const uint32_t tb = t.base & (g.ram_size - 1);
        // unchanged since it was last hashed (no write to its pages, not a render target): the same bytes
        Nv2a::RamWatch *rw = g.ram_watch;
        Impl::TexMemo &memo = P.tex_memo[i];
        const std::array<uint64_t, 4> mkey = {tb, (uint64_t)src_bytes, t.t[1], (uint64_t)t.w << 32 | t.h};
        // I8 textures decode through a palette the guest can rewrite without touching the indices: the palette
        // register and a hash of its 256 words key the copy too (before, a palette-only change reused a stale decode)
        uint64_t palkey = 0;
        if (t.color == 0x0B) {
            const uint32_t pa = g.palette_at(t) & (g.ram_size - 1);
            uint32_t h = 2166136261u;
            // G5: the palette's hash kept while no write moved its pages' stamp (watched before hashing)
            Impl::PalMemo *pm = gx2_cache && rw && pa + 1024 <= g.ram_size ? &P.pal_memo[(pa >> 10) & 63] : nullptr;
            if (pm && pm->pa == pa && pm->stamp && pm->stamp == rw->stamp(rw->ctx, pa, 1024) + 1) h = pm->hash, pal_memo_hits++;
            else if (pa + 1024 <= g.ram_size) {
                if (pm) rw->arm(rw->ctx, pa, 1024), pm->pa = pa, pm->stamp = rw->stamp(rw->ctx, pa, 1024) + 1;
                const uint8_t *pp = g.ram + pa;
                for (uint32_t k = 0; k < 1024; k += 4) {
                    uint32_t w;
                    memcpy(&w, pp + k, 4);
                    h = (h ^ w) * 16777619u;
                }
                if (pm) pm->hash = h;
            }
            palkey = (uint64_t)t.t[8] << 32 | h | 1ull << 63;
        }
        const bool notex = gceil_notex && P.notex_have[i];  // G ceiling: no lookups, no decode
        const bool memo_hit = notex || (tex_memo && rw && memo.entry && memo.evict_gen == P.evict_gen && memo.entry->gen == memo.gen && memo.targets_gen == P.targets_gen &&
                              memo.vkey == mkey && memo.t7 == t.t[7] && memo.pal == palkey && memo.stamp == rw->stamp(rw->ctx, tb, src_bytes) + 1);
        // G3 fast map: any watched texture unchanged since it was decoded (same identity, page stamp, no eviction or
        // new render target since): one lookup instead of the bytes-hash and copy-cache lookups
        const std::array<uint64_t, 6> fkey = {tb, (uint64_t)src_bytes, t.t[1], (uint64_t)t.w << 32 | t.h, t.t[7], palkey};
        Impl::TexEntry *fast_e = nullptr;
        if (!memo_hit && gx2_cache && rw) {
            auto f = P.tex_fast.find(fkey);
            if (f != P.tex_fast.end() && f->second.evict_gen == P.evict_gen && f->second.entry->gen == f->second.gen &&
                f->second.targets_gen == P.targets_gen &&
                f->second.stamp == rw->stamp(rw->ctx, tb, src_bytes) + 1)
                fast_e = f->second.entry;
        }
        if (notex) {
            tx = P.notex_tex[i];
            split(0), split(1), split(2);
        } else if (memo_hit || fast_e) {  // T5: the same texture as this stage's last draw, nothing written: no lookups, no target scan
            Impl::TexEntry *e = memo_hit ? memo.entry : fast_e;
            e->used = P.draw_no;
            tx = e->tex;
            if (fast_e) {
                tex_fast_hits++;
                const auto &f = P.tex_fast[fkey];
                memo.entry = fast_e, memo.vkey = mkey, memo.t7 = t.t[7], memo.pal = palkey, memo.stamp = f.stamp,
                memo.evict_gen = P.evict_gen, memo.targets_gen = P.targets_gen, memo.gen = f.gen;
            } else tex_memo_hits++;
            tex_reused++;
            hash_ticks += OSGetSystemTime() - th;
            split(0), split(1), split(2);
        } else {
        const bool watchable = rw && tb + (uint64_t)src_bytes <= g.ram_size && !P.overlaps_target(tb, tb + src_bytes);
        const std::array<uint64_t, 4> vkey = {tb, (uint64_t)src_bytes, t.t[1], (uint64_t)t.w << 32 | t.h};
        Impl::TexValid *valid = nullptr;
        uint64_t armed_stamp = 0;
        if (watchable) {
            Impl::TexValid &v = P.tex_valid[vkey];
            if (v.stamp && v.stamp == rw->stamp(rw->ctx, tb, src_bytes) + 1) { hash = v.hash; valid = &v; tex_reused++; }
            else {  // watch before hashing: a guest write (another core) after this point moves the stamp on
                rw->arm(rw->ctx, tb, src_bytes);
                armed_stamp = rw->stamp(rw->ctx, tb, src_bytes) + 1;
            }
        }
        if (!valid) {
            if (watchable) hashn_written++, hashb_written += src_bytes;
            else hashn_unwatch++, hashb_unwatch += src_bytes;
        }
        if (valid) {
        } else if (hashed_bytes += src_bytes, tb + (uint64_t)src_bytes <= g.ram_size) {
            // two 32-bit FNV lanes, 8 bytes a step: a 64-bit multiply is several instructions on this 32-bit CPU
            // (the hash only keys the texture cache)
            uint32_t h0 = 2166136261u, h1 = 0x811C9DC5u ^ src_bytes, k = 0;
            const uint8_t *src = g.ram + tb;
            for (; k + 8 <= src_bytes; k += 8) {
                uint32_t a, b;
                memcpy(&a, src + k, 4);
                memcpy(&b, src + k + 4, 4);
                h0 = (h0 ^ a) * 16777619u;
                h1 = (h1 ^ b) * 16777619u;
            }
            for (; k < src_bytes; k++) h0 = (h0 ^ src[k]) * 16777619u;
            hash = (uint64_t)h0 << 32 | h1;
        } else {
            for (uint32_t k = 0; k < src_bytes; k++) hash = (hash ^ g.ram[(t.base + k) & (g.ram_size - 1)]) * 1099511628211ull;
        }
        if (watchable && !valid) {  // the stamp from before hashing (stamp + 1: 0 means never validated)
            Impl::TexValid &v = P.tex_valid[vkey];
            v.stamp = armed_stamp;
            v.hash = hash;
        }
        {
            const OSTime dt = OSGetSystemTime() - th;
            hash_ticks += dt;
            if (!valid) (watchable ? hasht_written : hasht_unwatch) += dt;  // G data: the time by reason
            if (texprof && !valid) texprof_hash(t, tb, src_bytes, watchable, tb + (uint64_t)src_bytes <= g.ram_size, rw != nullptr, dt);
        }
        split(0);
        const Impl::TexKey key = {t.base, t.t[1], (uint64_t)t.w << 32 | t.h, hash, t.t[7], palkey};
        auto it = P.tex_cache.find(key);
        // texceil8 (M1 ceiling, timing only): an I8 miss takes the first copy decoded at this address / format / size
        const std::array<uint64_t, 3> ckey = {tb, t.t[1], (uint64_t)t.w << 32 | t.h};
        if (texceil8 && t.color == 0x0B && it == P.tex_cache.end()) {
            auto c = P.ceil8.find(ckey);
            if (c != P.ceil8.end()) {
                auto it2 = P.tex_cache.find(c->second);
                if (it2 != P.tex_cache.end() && it2->second.has_tex) it = it2, texceil8_hits++;
            }
        }
        bool hit = it != P.tex_cache.end();
        if (hit && it->second.has_tex) {
            tx = it->second.tex;  // the same texture as last time: its GX2 setup too
        } else {
            memset(&tx, 0, sizeof tx);
            GX2Surface &sf = tx.surface;
            sf.dim = cube ? GX2_SURFACE_DIM_TEXTURE_CUBE : vol ? GX2_SURFACE_DIM_TEXTURE_3D : GX2_SURFACE_DIM_TEXTURE_2D;
            sf.width = t.w;
            sf.height = t.h;
            sf.depth = cube ? 6 : vol ? t.d : 1;
            sf.mipLevels = 1;
            sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
            sf.aa = GX2_AA_MODE1X;
            sf.use = GX2_SURFACE_USE_TEXTURE;
            sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
            GX2CalcSurfaceSizeAndAlignment(&sf);
            if (!hit) {
                P.tex_cache_size();
                const OSTime tn = OSGetSystemTime();
                it = P.tex_new(key, sf.imageSize, sf.alignment);  // (texinplace: a slot's oldest version re-keyed)
                tex_new_ticks += OSGetSystemTime() - tn, tex_news++;
                if (it == P.tex_cache.end()) return false;  // out of GPU memory: this draw goes to the software renderer
                if (texceil8 && t.color == 0x0B) P.ceil8[ckey] = key;
            }
            sf.image = it->second.mem;
            tx.viewNumMips = 1;
            tx.viewNumSlices = cube ? 6 : 1;
            tx.compMap = 0x00010203;
            GXT(GX2InitTextureRegs(&tx));
            it->second.tex = tx;
            it->second.has_tex = true;
        }
        it->second.used = P.draw_no;
        if (watchable) {  // T5: remember it for this stage (the stamp it was validated at)
            memo.entry = &it->second, memo.vkey = vkey, memo.t7 = t.t[7], memo.stamp = valid ? valid->stamp : armed_stamp,
            memo.evict_gen = P.evict_gen, memo.targets_gen = P.targets_gen, memo.gen = it->second.gen;
            if (gx2_cache) {  // G3: and in the fast map
                if (P.tex_fast.size() > 8192) P.tex_fast.clear();
                P.tex_fast[fkey] = Impl::TexFast{&it->second, memo.stamp, P.evict_gen, P.targets_gen, it->second.gen};
            }
        } else
            memo.entry = nullptr;
        GX2Surface &sf = tx.surface;
        uint8_t *img = (uint8_t *)sf.image;
        split(1);
        if (!hit) {
            const OSTime td = OSGetSystemTime();
            const uint64_t fb = __builtin_ppc_get_timebase();
            const unsigned fc = t.color & 63;
            // a cube's six faces: each from its own base (face_stride apart) into its slice of the surface
            const unsigned faces = cube ? 6 : vol ? t.d : 1;
            const uint32_t slice = sf.imageSize / faces;
            bool fast = true;
            for (unsigned f = 0; vol && f < faces; f++) {  // a volume: slice by slice, per texel
                uint8_t *fimg = img + f * slice;
                for (unsigned y = 0; y < t.h; y++)
                    for (unsigned x = 0; x < t.w; x++) {
                        float c[4];
                        g.tex_texel(t, (int)x, (int)y, c, (int)f);
                        uint8_t *px = fimg + (y * sf.pitch + x) * 4;
                        for (int q = 0; q < 4; q++) px[q] = (uint8_t)(c[q] * 255.0f + 0.5f);
                    }
                fast = false;
            }
            for (unsigned f = 0; !vol && f < faces; f++) {
                Nv2a::TexView fv = t;
                fv.base += f * face_stride;
                uint8_t *fimg = img + f * slice;
                const bool ff = g.tex_decode(fv, fimg, sf.pitch * 4);
                fast &= ff;
                if (!ff) {  // integer fast path; per texel for DXT and the rest
                    for (unsigned y = 0; y < t.h; y++)
                        for (unsigned x = 0; x < t.w; x++) {
                            float c[4];
                            g.tex_texel(fv, (int)x, (int)y, c);
                            uint8_t *px = fimg + (y * sf.pitch + x) * 4;
                            for (int q = 0; q < 4; q++) px[q] = (uint8_t)(c[q] * 255.0f + 0.5f);
                        }
                }
            }
            fmt_path[fc] |= (fast ? 1 : 2) | (t.linear_layout ? 8 : 4);
            GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), img, sf.imageSize));
            tex_uploads++;
            decode_ticks += OSGetSystemTime() - td;
            fmt_miss[fc]++, fmt_texels[fc] += t.w * t.h, fmt_ticks[fc] += __builtin_ppc_get_timebase() - fb;
            if (texprof) texprof_decode(g, t, tb, src_bytes, palkey, __builtin_ppc_get_timebase() - fb);
        }
        split(2);
        if (gceil_notex) P.notex_tex[i] = tx, P.notex_have[i] = true;
        }  // memo_hit
        if (texprof) texprof_bind(t, tb, src_bytes, palkey, S.alpha_test, blend);
        GX2Sampler smp;
        unsigned mag = (t.filter >> 24) & 0xF;
        GXT(GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, mag == 1 ? GX2_TEX_XY_FILTER_MODE_POINT : GX2_TEX_XY_FILTER_MODE_LINEAR));
        GXT(GX2InitSamplerClamping(&smp, clamp_mode(t.address & 0xF), clamp_mode((t.address >> 8) & 0xF),
                               vol ? clamp_mode((t.address >> 16) & 0xF) : GX2_TEX_CLAMP_MODE_CLAMP));
        GXT(GX2SetPixelTexture(&tx, prog->samplers[i]));
        GXT(GX2SetPixelSampler(&smp, prog->samplers[i]));
        split(3);
    }

    phase(PH_TEX);
    // uniforms (blocks are little-endian: swap the words)
    float vs[4] = {2.0f / W, -2.0f / H, 0, 1.0f};
    uint8_t *vb;
    uint32_t vb_size = 16;
    if (tris) {
        vb = P.alloc(16, GX2_UNIFORM_BLOCK_ALIGNMENT);
        if (debug_noswap) memcpy(vb, vs, 16);
        else swap_copy(vb, vs, 16);
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, 16));
    } else {  // c[192], scale, fog (x y kind enabled), misc (zmax, abs, inf result): reused while unchanged
        uint32_t blk[195 * 4];  // c[0..191] copied in only for a full build
        const uint32_t fmode = k[0x29C >> 2];
        auto fb = [](uint32_t u) { float f; memcpy(&f, &u, 4); return f; };
        float fogp[4] = {fb(k[0x9C0 >> 2]), fb(k[(0x9C0 >> 2) + 1]),
                         (fmode == 0x2601 || fmode == 0x804) ? 0.0f : (fmode == 0x800 || fmode == 0x802) ? 1.0f : 2.0f,
                         k[0x2A4 >> 2] ? 1.0f : 0.0f};
        float misc[4] = {zfmt == 2 ? 16777215.0f : 65535.0f, (fmode == 0x802 || fmode == 0x803 || fmode == 0x804) ? 1.0f : 0.0f,
                         (fmode == 0x2601 || fmode == 0x804 || fmode == 0x800) ? 1.0f : 0.0f, 0.0f};
        memcpy(blk + 192 * 4, vs, 16);
        memcpy(blk + 193 * 4, fogp, 16);
        memcpy(blk + 194 * 4, misc, 16);
        if (prog->compact) {
            // the rows this program reads (vp_glsl's compact layout): scale, fogp, misc, then those rows; reused while
            // it is the same as the program's last block (MvC2: the 3 KB block copy was ~17 % of core 0's work)
            const size_t n = prog->crow.size(), words = (3 + n) * 4, bytes = words * 4;
            uint32_t *cb = blk;
            memcpy(cb, vs, 16);
            memcpy(cb + 4, fogp, 16);
            memcpy(cb + 8, misc, 16);
            for (size_t r = 0; r < n; r++) memcpy(cb + 12 + 4 * r, g.vc_[prog->crow[r]], 16);
            vb_size = (uint32_t)bytes;
            vs_compact_draws++;
            if (prog->cblk_at && prog->cblk_wrap == P.stream_wraps && prog->cblk_copy.size() == words &&
                !memcmp(prog->cblk_copy.data(), cb, bytes)) {
                vb = prog->cblk_at;
                vs_blocks_reused++;
            } else {
                vb = P.alloc((uint32_t)bytes, GX2_UNIFORM_BLOCK_ALIGNMENT);
                swap_copy(vb, cb, bytes);
                GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, (uint32_t)bytes));
                if (vtxprof)
                    vtxprof_block(cb, words, !prog->cblk_at ? 0 : prog->cblk_wrap != P.stream_wraps ? 1 : prog->cblk_copy.size() != words ? 2 : 3,
                                  prog->cblk_copy.data(), prog->cblk_copy.size());
                prog->cblk_copy.assign(cb, cb + words);
                prog->cblk_at = vb;
                prog->cblk_wrap = P.stream_wraps;
                vs_blocks_new++;
                vs_compact_bytes += bytes;
            }
        } else {
        vb_size = sizeof blk;
        const bool have = P.vsblk_at && P.vsblk_wrap == P.stream_wraps && P.vsblk_of == &g;
        const bool tail_same = have && !memcmp(P.vsblk_copy + 192 * 4, blk + 192 * 4, 48);
        auto clear_rows = [&] { for (uint32_t &w : g.vc_rows_) w = 0; };
        if (tail_same && P.vsblk_gen == g.vc_gen_) {
            vb = P.vsblk_at;  // no constant written since: only the 3 trailing vec4 compared
            vs_blocks_reused++;
        } else if (have && draw_reuse) {
            // the rows written since the last block are the only ones that can differ from vsblk_copy: compared
            // alone to find an unchanged block (no 3 KB compare)
            bool same = tail_same;
            for (unsigned w = 0; w < 6 && same; w++)
                for (uint32_t bits = g.vc_rows_[w]; bits && same; bits &= bits - 1) {
                    const unsigned row = w * 32 + __builtin_ctz(bits);
                    same = !memcmp(P.vsblk_copy + row * 4, g.vc_[row], 16);
                }
            if (same) {
                vb = P.vsblk_at;
                vs_blocks_reused++;
            } else {
                vb = P.alloc(sizeof blk, GX2_UNIFORM_BLOCK_ALIGNMENT);
                // built whole: copying the previous block and swapping in the written rows was no cheaper on the
                // console (it still moves 3 KB into cold stream memory; batch b1y)
                memcpy(blk, g.vc_, 192 * 16);
                swap_copy(vb, blk, sizeof blk);
                if (vtxprof) vtxprof_block(blk, 195 * 4, 3, P.vsblk_copy, 195 * 4);
                memcpy(P.vsblk_copy, blk, sizeof blk);
                vs_blocks_new++;
                GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, sizeof blk));
                P.vsblk_at = vb;
                P.vsblk_wrap = P.stream_wraps;
            }
            P.vsblk_gen = g.vc_gen_;
        } else if (memcpy(blk, g.vc_, 192 * 16), have && !memcmp(P.vsblk_copy, blk, sizeof blk)) {
            vb = P.vsblk_at;
            P.vsblk_gen = g.vc_gen_;
            vs_blocks_reused++;
        } else {
            P.vsblk_gen = g.vc_gen_;
            vb = P.alloc(sizeof blk, GX2_UNIFORM_BLOCK_ALIGNMENT);
            swap_copy(vb, blk, sizeof blk);
            if (vtxprof)
                vtxprof_block(blk, 195 * 4, !P.vsblk_at || P.vsblk_of != &g ? 0 : P.vsblk_wrap != P.stream_wraps ? 1 : 3, P.vsblk_copy, 195 * 4);
            vs_blocks_new++;
            GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, sizeof blk));
            memcpy(P.vsblk_copy, blk, sizeof blk);
            P.vsblk_at = vb;
            P.vsblk_wrap = P.stream_wraps;
            P.vsblk_of = &g;
        }
        clear_rows();  // vsblk_copy holds g's constants now
        }
    }
    float ps[24][4] = {};
    for (unsigned st = 0; st < 8; st++) {
        if (st < S.stages) {
            memcpy(ps[st], S.c0[st], 16);
            memcpy(ps[8 + st], S.c1[st], 16);
        }
    }
    memcpy(ps[16], S.fc0, 16);
    memcpy(ps[17], S.fc1, 16);
    memcpy(ps[18], S.fog, 16);
    for (unsigned i = 0; i < 4; i++)
        if (S.tex_mode[i] == 1) {  // rect coordinates in texels: over the bound surface's size (a target may be larger)
            const unsigned sw = direct[i] ? direct[i]->cb.surface.width : tv[i].w, sh = direct[i] ? direct[i]->cb.surface.height : tv[i].h;
            ps[19 + i][0] = 1.0f / sw; ps[19 + i][1] = 1.0f / sh;
        }
    memcpy(ps[23], S.eye, 12);  // DOT_RFLCT_SPEC_CONST
    uint8_t *pb;
    if (P.psblk_at && P.psblk_wrap == P.stream_wraps && !debug_noswap && !memcmp(P.psblk_copy, ps, sizeof ps)) {
        pb = P.psblk_at;  // the same pixel-stage constants as the last draw
    } else {
        pb = P.alloc(sizeof ps, GX2_UNIFORM_BLOCK_ALIGNMENT);
        if (debug_noswap) memcpy(pb, ps, sizeof ps);
        else swap_copy(pb, ps, sizeof ps);
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), pb, sizeof ps));
        memcpy(P.psblk_copy, ps, sizeof ps);
        P.psblk_at = pb;
        P.psblk_wrap = P.stream_wraps;
    }

    phase(PH_UNIFORM);
    // vertices
    float zmax = zfmt == 2 ? 16777215.0f : 65535.0f;
    uint32_t vbytes, stride = VTX_BYTES, count = 0;  // set on both paths below (GCC cannot see it)
    float *vtx;
    uint16_t *idx = nullptr;
    uint8_t *dptr[16] = {};  // direct arrays: each input's buffer (ds order)
    const GX2FetchShader *dfetch = nullptr;
    // the fetch shader for this program and direct layout: input k from buffer k (an array in its own format, little
    // endian, or a constant: one big-endian vec4 per instance)
    auto direct_fetch = [&](Program &p) -> const GX2FetchShader * {
        // the layout as packed words (a string built with snprintf cost ~10 us a draw on the console: mk1 DRAWSUB)
        DirectFetchKey key;
        key.n = nds;
        for (unsigned k = 0; k < nds; k++) {
            key.w[3 * k] = ds[k].slot | (ds[k].konst ? 1u : 0u) << 8 | ds[k].mis << 16;
            key.w[3 * k + 1] = ds[k].konst ? 0 : (uint32_t)ds[k].fmt;  // a constant has no array format
            key.w[3 * k + 2] = ds[k].konst ? 0 : ds[k].mask;
        }
        if (p.direct_fetch_last < p.direct_fetch.size() && p.direct_fetch[p.direct_fetch_last]->key == key)
            return &p.direct_fetch[p.direct_fetch_last]->fs;
        for (unsigned i = 0; i < p.direct_fetch.size(); i++)
            if (p.direct_fetch[i]->key == key) return p.direct_fetch_last = i, &p.direct_fetch[i]->fs;
        GX2AttribStream streams[16];
        uint32_t ns = 0;
        for (unsigned i = 0; i < p.vs->attribVarCount && ns < 16; i++) {
            const char *name = p.vs->attribVars[i].name;
            if (name[0] != 'v' || name[1] < '0' || name[1] > '9') continue;
            const unsigned slot = (unsigned)atoi(name + 1);
            for (unsigned k = 0; k < nds; k++)
                if (ds[k].slot == slot) {
                    GX2AttribStream &st = streams[ns++];
                    memset(&st, 0, sizeof st);
                    st.location = p.vs->attribVars[i].location;
                    st.buffer = k;
                    st.offset = 0;
                    if (ds[k].konst) {
                        st.format = GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32;
                        st.type = GX2_ATTRIB_INDEX_PER_INSTANCE;
                        st.aluDivisor = 1;
                        st.mask = 0x00010203;
                        st.endianSwap = GX2_ENDIAN_SWAP_DEFAULT;
                    } else {
                        st.format = ds[k].fmt;
                        st.type = GX2_ATTRIB_INDEX_PER_VERTEX;
                        st.mask = ds[k].mask;
                        st.endianSwap = GX2_ENDIAN_SWAP_NONE;
                    }
                    break;
                }
        }
        const uint32_t size = GX2CalcFetchShaderSizeEx(ns, GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
        void *mem = gpu_alloc(size, GX2_SHADER_PROGRAM_ALIGNMENT);
        if (!mem) return nullptr;
        p.direct_fetch.emplace_back(new DirectFetch{key, {}});
        p.direct_fetch_last = (unsigned)p.direct_fetch.size() - 1;
        GX2FetchShader &fs = p.direct_fetch.back()->fs;
        GXT(GX2InitFetchShaderEx(&fs, (uint8_t *)mem, ns, streams, GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE));
        GXT(GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, mem, size));
        return &fs;
    };
    if (tris) {
        count = (uint32_t)tris->size();
        vbytes = count * VTX_BYTES;
        vtx = (float *)P.alloc(vbytes, 256);
        if (!vtx) return false;
        for (size_t i = 0; i < tris->size(); i++) {
            const Nv2aVtx &v = (*tris)[i];
            float *o = vtx + i * VTX_FLOATS;
            // all 128 bytes are written below: claim the lines without reading them (the ring is cold)
                for (unsigned l = 0; l < VTX_BYTES; l += 32) __asm__ volatile("dcbz %0, %1" : : "b"(o), "r"(l) : "memory");
            o[0] = v.x / 16.0f;
            o[1] = v.y / 16.0f;
            o[2] = v.z / zmax;
            o[3] = v.w;
            memcpy(o + 4, v.a[NV_A_D0], 16);
            memcpy(o + 8, v.a[NV_A_D1], 16);
            memcpy(o + 12, v.a[NV_A_FOG], 16);
            memcpy(o + 16, v.a[NV_A_T0], 64);
            if (i < 3 && first_vertices.size() < 200) {
                char b[80];
                snprintf(b, sizeof b, "(%.1f %.1f %.4g %.4g) ", o[0], o[1], o[2], o[3]);
                first_vertices += b;
            }
        }
    } else if (didx) {  // direct arrays: the used bytes of each array copied as they are (the guest may rewrite them
        // once the pusher moves on, before the GPU reads them); overlapping ranges (interleaved arrays) copied once
        vtx = nullptr, vbytes = 0, stride = 0;
        unsigned ord[16], no = 0;
        for (unsigned k = 0; k < nds; k++)
            if (!ds[k].konst) ord[no++] = k;
        const uint64_t sr0 = tb();
        std::sort(ord, ord + no, [&](unsigned a, unsigned b) { return ds[a].lo < ds[b].lo; });
        uint8_t *blk = P.alloc(dtotal + 64 * nds + 64 * 16, 256), *at = blk;
        for (unsigned i = 0; i < no;) {
            uint32_t glo = ds[ord[i]].lo, ghi = ds[ord[i]].hi;
            unsigned j = i + 1;
            while (j < no && ds[ord[j]].lo <= ghi) ghi = std::max(ghi, ds[ord[j]].hi), j++;
            const uint32_t glen = ghi - glo;
            uint8_t *base = nullptr;
            Nv2a::RamWatch *rw = g.ram_watch;
            int vwhy = !rw ? VBR_NOWATCH : glen < 4096 ? VBR_SMALL : VBR_TARGET;  // vtxprof: why copied (or reused)
            // vbceil (M2 ceiling, timing only): small and target ranges cached too, a cached copy always reused
            if (rw && (glen >= 4096 || vbceil) && (vbceil || !P.overlaps_target(glo, ghi))) {
                const uint64_t key = (uint64_t)glo << 32 | glen;
                Impl::VbCopy &c = P.vb_cache[key];
                if (c.mem && (vbceil || c.stamp == rw->stamp(rw->ctx, glo, glen) + 1)) {
                    base = (uint8_t *)c.mem;  // unchanged since it was copied
                    c.used = P.draw_no;
                    vb_reused_bytes += glen;
                    vwhy = VBR_REUSED;
                } else if (c.changes < 2 || vbceil) {
                    const bool had = c.mem || c.changes;
                    if (c.mem) {  // changed: the GPU may still read the old copy
                        P.vb_free_later.push_back(c.mem);
                        P.vb_cache_bytes -= c.size;
                        c.mem = nullptr;
                        c.changes++;
                    }
                    vwhy = c.changes < 2 ? VBR_FULL : VBR_DYN;
                    if ((c.changes < 2 || vbceil) && P.vb_cache_bytes + glen <= Impl::VB_CACHE_MAX && (c.mem = gpu_alloc(glen, 256))) {
                        rw->arm(rw->ctx, glo, glen);  // watch first: a later guest write moves the stamp on
                        c.stamp = rw->stamp(rw->ctx, glo, glen) + 1;
                        const uint64_t sc0 = tb();
                        olive::fast_copy(c.mem, g.ram + glo, glen);
                        DCFlushRange(c.mem, glen);
                        sub_ticks[SB_RCOPY] += tb() - sc0;
                        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), c.mem, glen));
                        c.size = glen, c.used = P.draw_no;
                        P.vb_cache_bytes += glen;
                        base = (uint8_t *)c.mem;
                        direct_bytes += glen;
                        vwhy = had ? VBR_CHANGED : VBR_NEW;
                    }
                } else
                    vwhy = VBR_DYN;
            }
            if (vtxprof)
                vtxprof_range(g, glo, glen, vwhy, 1u << 31 | (ds[ord[i]].stride & 0x7FFF) << 16 | (j - i) << 8 | ((uint32_t)ds[ord[i]].fmt & 0xFF));
            if (!base) {  // into the stream (this draw only)
                const uint64_t sc1 = tb();
                olive::fast_copy(at, g.ram + glo, glen);
                sub_ticks[SB_RCOPY] += tb() - sc1;
                base = at;
                at += (glen + 63) & ~63u;
                direct_bytes += glen;
            }
            for (unsigned q = i; q < j; q++) dptr[ord[q]] = base + (ds[ord[q]].lo - glo);
            i = j;
        }
        for (unsigned k = 0; k < nds; k++)
            if (ds[k].konst) {  // no array: the current value for every vertex (native floats, one per instance: the
                // fetch uses ENDIAN_SWAP_DEFAULT, which expects native order; byte-swapped they were garbage — cleanup audit)
                memcpy(at, g.inline_attr_[ds[k].slot], 16);
                dptr[k] = at;
                at += 64;
            }
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), blk, (uint32_t)(at - blk)));
        const uint64_t sf0 = tb();
        sub_ticks[SB_RANGES] += sf0 - sr0;
        dfetch = direct_fetch(*prog);
        sub_ticks[SB_FETCH] += tb() - sf0;
        direct_draws++;
    } else {  // the inputs the program reads, packed; triangles indexed in the CPU path's order (flush_prims_sw)
        const unsigned nin = (unsigned)__builtin_popcount(in_mask);
        stride = nin * 16;
        vbytes = (uint32_t)n * stride;
        vtx = (float *)P.alloc(vbytes, 256);
        if (!vtx) return false;
        const uint64_t pk0 = tb();
        if (gx2_cache) {  // G5: the attribute list once, then one 16-byte copy per input
            unsigned sel[16], ns = 0;
            for (unsigned a = 0; a < 16; a++)
                if (in_mask & (1u << a)) sel[ns++] = a * 4;
            float *o = vtx;
            for (size_t v = 0; v < n; v++) {
                const float *s = in + v * 64;
                for (unsigned j = 0; j < ns; j++, o += 4) memcpy(o, s + sel[j], 16);
            }
        } else
            for (size_t v = 0; v < n; v++) {
                float *o = vtx + v * nin * 4;
                const float *s = in + v * 64;
                for (unsigned a = 0; a < 16; a++)
                    if (in_mask & (1u << a)) memcpy(o, s + a * 4, 16), o += 4;
            }
        if (vtxprof) vp_packed++, vp_packed_verts += n, vp_packed_bytes += vbytes, vp_pack_ticks += tb() - pk0;
    }
    GX2PrimitiveMode gmode = GX2_PRIMITIVE_MODE_TRIANGLES;
    if (!tris && didx && (prim == 5 || prim == 6)) {
        // a direct triangle list / strip (checklist B): the rebased indices straight into GPU memory, GX2 assembling the
        // strip (the same triangles and windings as the list built below)
        count = prim == 5 ? (uint32_t)(n - n % 3) : (uint32_t)n;
        if (!count) return true;
        idx = (uint16_t *)P.alloc(count * 2, 256);
        if (!idx) return false;
        const uint64_t si0 = tb();
        for (uint32_t i = 0; i < count; i++) idx[i] = (uint16_t)(didx[i] - dmin);
        sub_ticks[SB_INDICES] += tb() - si0;
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), idx, count * 2));
        if (prim == 6) gmode = GX2_PRIMITIVE_MODE_TRIANGLE_STRIP;
        gpu_vs_draws++, gpu_vs_vertices += n, native_draws++;
    } else if (!tris) {  // triangles indexed in the CPU path's order (flush_prims_sw); direct: by the arrays' indices
        std::vector<uint16_t> &ix = P.idx_scratch;
        ix.clear();
        auto vi = [&](size_t i) { return (uint16_t)(didx ? didx[i] - dmin : i); };
        auto tri = [&](size_t a, size_t b, size_t c) { ix.push_back(vi(a)), ix.push_back(vi(b)), ix.push_back(vi(c)); };
        switch (prim) {
        case 5: for (size_t i = 0; i + 2 < n; i += 3) tri(i, i + 1, i + 2); break;
        case 6: for (size_t i = 0; i + 2 < n; i++) if (i & 1) tri(i + 1, i, i + 2); else tri(i, i + 1, i + 2); break;
        case 7: case 10: for (size_t i = 1; i + 1 < n; i++) tri(0, i, i + 1); break;
        case 8: for (size_t i = 0; i + 3 < n; i += 4) tri(i, i + 1, i + 2), tri(i, i + 2, i + 3); break;
        case 9: for (size_t i = 0; i + 3 < n; i += 2) tri(i, i + 1, i + 3), tri(i, i + 3, i + 2); break;
        }
        count = (uint32_t)ix.size();
        if (!count) return true;  // nothing to draw (the state is set; harmless)
        idx = (uint16_t *)P.alloc(count * 2, 256);
        if (!idx) return false;
        memcpy(idx, ix.data(), count * 2);
        GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), idx, count * 2));
        gpu_vs_draws++, gpu_vs_vertices += n;
    }
    if (vtx) GXT(GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, vbytes));
    if (didx && !dfetch) return true;  // no memory for its fetch shader: not drawn (the state is set)
    phase(PH_VERTEX);

    GXT(GX2SetShaderMode(GX2_SHADER_MODE_UNIFORM_BLOCK));
    GXT(GX2SetFetchShader(dfetch ? dfetch : &prog->fetch));
    GXT(GX2SetVertexShader(prog->vs));
    GXT(GX2SetPixelShader(prog->ps));
    if (prog->vs_block >= 0) GXT(GX2SetVertexUniformBlock(prog->vs_block, vb_size, vb));
    if (prog->ps_block >= 0) GXT(GX2SetPixelUniformBlock(prog->ps_block, sizeof ps, pb));
    if (didx) {
        for (unsigned k = 0; k < nds; k++)
            if (ds[k].konst) GXT(GX2SetAttribBuffer(k, 16, 16, dptr[k]));
            else GXT(GX2SetAttribBuffer(k, ds[k].hi - ds[k].lo, ds[k].stride, dptr[k]));
    } else {
        GXT(GX2SetAttribBuffer(0, vbytes, stride, vtx));
    }
    P.seg_begin();
    const int zquery = zcount ? P.query_get() : -1;  // after every refusal: the slot is used
    if (zquery >= 0) GXT(GX2QueryBegin(0, P.queries[zquery].data));
    if (idx) GXT(GX2DrawIndexedEx(gmode, count, GX2_INDEX_TYPE_U16, idx, 0, 1));
    else GXT(GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, count, 0, 1));
    if (zquery >= 0) GXT(GX2QueryEnd(0, P.queries[zquery].data)), occlusion_queries++;
    P.seg_end();
    if (++since_flush_ >= flush_every) GXT(GX2Flush()), since_flush_ = 0;  // keep the GPU close behind
    P.pending = true;
    draws++;
    phase(PH_SUBMIT);
    return true;
}
#undef GXT


}  // namespace olive
#endif
