// NV2A on the Wii U GPU (GX2). The CPU still transforms vertices (exactly, as the software renderer does); the
// GPU rasterizes, runs the register combiners as a generated pixel shader (CafeGLSL) and blends straight into guest
// RAM: the colour surface is a linear GX2 colour buffer over the guest framebuffer, so the CPU, the display and the
// software paths keep seeing one copy. Depth / stencil live in a GX2 depth buffer. The pusher syncs (GX2DrawDone)
// before the guest can look at the surface again.
// Anything this path does not handle (16-bit or swizzled targets, unusual pitches) returns false and the
// software renderer draws it instead.
// This file: the renderer object, occlusion queries, sync, clears and present (draws: gx2_draw.cpp).
#ifdef __WIIU__
#include "video/gx2_internal.h"

namespace olive {

Gx2Renderer::Gx2Renderer() : p_(new Impl) { p_->info = &info; p_->enabled = &gpu_timestamps; p_->owner = this; }
Gx2Renderer::~Gx2Renderer() { delete p_; }

bool Gx2Renderer::pending() const { return p_->pending; }
bool Gx2Renderer::target_overlap(uint32_t lo, uint32_t hi) const { return p_->overlaps_target(lo, hi); }

// a whole-surface 16-bit clear over exactly the memory of a swizzled R5G6B5 target: one value everywhere is the same
// in either layout, so the tiled copy is cleared (channels expanded as the decode does; the write-back rounds them
// back to c16 exactly) and nothing is written back or filled on the CPU (Halo: 2 a frame, each a full sync)
bool Gx2Renderer::clear_whole16(uint32_t lo, uint32_t hi, uint32_t c16)
{
    Impl &P = *p_;
    if (P.failed || !P.ctx) return false;
    for (auto &kv : P.targets) {
        Impl::Target &t = kv.second;
        if (!t.swz || t.gbpp != 2 || t.addr != lo || t.addr + t.bytes != hi) continue;
        const uint32_t r5 = (c16 >> 11) & 31, g6 = (c16 >> 5) & 63, b5 = c16 & 31;
        const uint32_t r8 = r5 << 3 | r5 >> 2, g8 = g6 << 2 | g6 >> 4, b8 = b5 << 3 | b5 >> 2;
        P.state_valid = false;  // G3
        GX2ClearColor(&t.cb, b8 / 255.0f, g8 / 255.0f, r8 / 255.0f, 1.0f);  // stored B, G, R, A as the draws write it
        GX2SetContextState(P.ctx);
        t.loaded = true, t.dirty = true, t.drawn = true;
        P.pending = true;
        clears++;
        clears16++;
        return true;
    }
    return false;
}

uint32_t Gx2Renderer::occlusion_take()
{
    // a GET_REPORT needs only the queries finished: wait for the GPU without writing the targets back (a full sync
    // per report copied every dirty target and reloaded them after; Halo reports hundreds of times a second)
    bool waiting = false;
    for (Impl::Query &q : p_->queries) {
        uint64_t v;
        if (q.busy && !GX2QueryGetOcclusionResult(q.data, &v)) { waiting = true; break; }
    }
    if (waiting) {
        const OSTime t0 = OSGetSystemTime();
        GX2DrawDone();
        query_waits++;
        query_wait_ticks += OSGetSystemTime() - t0;
    }
    uint64_t sum = 0;
    for (Impl::Query &q : p_->queries) {
        if (!q.busy) continue;
        uint64_t v = 0;
        if (!GX2QueryGetOcclusionResult(q.data, &v)) continue;  // not finished (after GX2DrawDone: should not happen)
        if (!q.discard) sum += v;
        q.busy = false;
    }
    return (uint32_t)std::min<uint64_t>(sum, 0xFFFFFFFFu);
}
void Gx2Renderer::occlusion_clear()
{
    for (Impl::Query &q : p_->queries) {
        if (!q.busy) continue;
        uint64_t v;
        if (GX2QueryGetOcclusionResult(q.data, &v)) q.busy = false;  // finished: free now
        else q.discard = true;                                      // still running: free at the next take
    }
}

void Gx2Renderer::kick() { GX2Flush(); }


const GX2ColorBuffer *Gx2Renderer::target_at(uint32_t addr) const
{
    for (auto &t : p_->targets)
        if ((uint32_t)(t.first >> 32) == addr) return &t.second.cb;  // the tiled copy (debug present)
    return nullptr;
}

std::string Gx2Renderer::targets_desc() const
{
    std::string r;
    for (auto &t : p_->targets) {
        char b[64];
        snprintf(b, sizeof b, "%s%08x/%u/%u", r.empty() ? "" : " ", t.second.addr, (unsigned)((t.first >> 16) & 0xFFFF),
                 (unsigned)(t.first & 0xFFFF));
        r += b;
    }
    return r;
}

void Gx2Renderer::sync()
{
    if (!p_->pending) return;
    p_->state_valid = false;  // G3: the write-back copies change GX2 state
    const OSTime t0 = OSGetSystemTime();
    syncs++;
    // tiled render targets -> guest RAM, wait, then drop stale CPU cache lines (the CPU reads the result next).
    // Only each target's own bytes: one range from the lowest to the highest target also covered the guest's
    // stack and heap between them, and invalidating those dropped its unwritten cache lines (console crash
    // only; Cemu has no caches). The CPU's pending writes there go out first so they cannot land later.
    std::vector<Impl::Target *> copied;
    Nv2a::RamWatch *rw0 = gpu_ ? gpu_->ram_watch : nullptr;
    const uint32_t hold = g_flip_hold.load(std::memory_order_acquire);  // O2b: the frame on screen while a flip is pending
    for (auto &kv : p_->targets) {
        Impl::Target &t = kv.second;
        // O2b: the buffer the screen still shows keeps the old frame in guest RAM until the guest flips; its GPU copy
        // (the next frame being drawn) stays as it is: not written back, not reloaded
        if (hold && t.dirty && hold >= t.addr && hold < t.addr + t.bytes) { held_syncs++; continue; }
        if (t.dirty) {
            const uint32_t gb = t.swz ? t.guest.imageSize : t.bytes;  // swizzled: into the staging copy
            // the CPU's pending writes go out first so they cannot land on the copy later; none if no CPU writer
            // touched the target's pages since the last write-back (the watch stamp; host writers report theirs)
            if (!t.swz) {
                if (sync_noflush && rw0 && t.stamp && t.stamp == rw0->stamp(rw0->ctx, t.addr, t.bytes) + 1) sync_flush_skips++;
                else DCFlushRange(t.guest.image, t.bytes);
            }
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER, t.cb.surface.image, t.cb.surface.imageSize);
            p_->seg_begin();
            GX2CopySurface(&t.cb.surface, 0, 0, &t.guest, 0, 0);
            p_->seg_end();
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER, t.guest.image, gb);
            t.dirty = false;
            copied.push_back(&t);
        }
        t.loaded = false;  // the CPU may change the surface before the next draw
    }
    const OSTime tw = OSGetSystemTime();
    sync_copy_ticks += tw - t0;  // the write-back copies queued (and the CPU cache flushes before them)
    // G ceiling (timing only): most syncs only flush; memory the GPU may still read is freed on the waiting ones
    const bool wait = !gceil_nowait || (++gceil_n & 7) == 0;
    if (wait) GX2DrawDone();
    else GX2Flush();
    sync_wait_ticks += OSGetSystemTime() - tw;  // waiting for the GPU to finish everything queued
    p_->seg_collect(gpu_busy_ticks, gpu_segments, gpu_invalid, gpu_dropped);
    Nv2a::RamWatch *rw = gpu_ ? gpu_->ram_watch : nullptr;
    for (Impl::Target *t : copied) {
        if (t->swz) {  // the CPU swizzles the staging copy into guest RAM
            DCInvalidateRange(t->guest.image, t->guest.imageSize);
            if (ram_) p_->swz_store(*t, ram_);
        } else {
            DCInvalidateRange(t->guest.image, t->bytes);
        }
        // the GPU wrote guest RAM; keep watching it in the same step (the guest may run on another core: a write
        // between a bump and a later arm would be missed)
        if (rw) rw->rearm(rw->ctx, t->addr, t->bytes);
        else if (gpu_) gpu_->ram_written(t->addr, t->bytes);
    }
    // watch the targets' pages: if nothing writes them before the next draw, it need not reload them (1f)
    if (rw)
        for (auto &kv : p_->targets) {
            Impl::Target &t = kv.second;
            rw->arm(rw->ctx, t.addr, t.bytes);
            t.stamp = rw->stamp(rw->ctx, t.addr, t.bytes) + 1;
        }
    if (!wait) {  // the GPU may still read the stream and the dropped vertex copies: keep them (the stream wraps with a wait)
        p_->pending = false;
        sync_ticks += OSGetSystemTime() - t0;
        return;
    }
    p_->stream_off = 0, p_->stream_wraps++;
    // the GPU is done: dropped vertex copies can go, and the cache trimmed to its limit (least recently used first)
    for (void *m : p_->vb_free_later) MEMFreeToDefaultHeap(m);
    p_->vb_free_later.clear();
    p_->tex_release_pending();  // texinplace: retired texture buffers to the pool
    if (p_->vb_cache.size() > 8192)  // dynamic ranges (no copy) pile up: forget them
        for (auto it = p_->vb_cache.begin(); it != p_->vb_cache.end();) it = it->second.mem ? std::next(it) : p_->vb_cache.erase(it);
    if (p_->vb_cache_bytes > Impl::VB_CACHE_MAX * 3 / 4) {
        std::vector<std::pair<uint64_t, uint64_t>> lru;
        for (auto &kv : p_->vb_cache)
            if (kv.second.mem) lru.push_back({kv.second.used, kv.first});
        std::sort(lru.begin(), lru.end());
        for (auto &e : lru) {
            if (p_->vb_cache_bytes <= Impl::VB_CACHE_MAX / 2) break;
            Impl::VbCopy &c = p_->vb_cache[e.second];
            MEMFreeToDefaultHeap(c.mem);
            p_->vb_cache_bytes -= c.size;
            p_->vb_cache.erase(e.second);
        }
    }
    p_->pending = false;
    sync_ticks += OSGetSystemTime() - t0;
}

void Gx2Renderer::clear_zeta(Nv2a &g, uint32_t zs, bool depth, bool stencil)
{
    const uint32_t fmt = g.kelvin_[0x208 >> 2], zfmt = (fmt >> 4) & 0xF, cfmt = fmt & 0xF;
    GX2DepthBuffer *db = &p_->depth;
    if (((fmt >> 8) & 0xF) == 2) {  // a swizzled target's own depth buffer (not the frame's)
        uint32_t cbase, lim;
        if (!p_->ctx || !(cfmt == 0x3 || cfmt == 0x4 || cfmt == 0x5 || cfmt == 0x8) ||
            !g.dma_object(g.kelvin_[0x194 >> 2], cbase, lim))
            return;
        cbase += g.kelvin_[0x210 >> 2];
        Impl::Target *t = p_->target_swz(g.ram_size, cbase & (g.ram_size - 1), cfmt, 1u << ((fmt >> 16) & 0xFF),
                                         1u << ((fmt >> 24) & 0xFF));
        if (!t) return;
        db = &t->zb;
    } else if (!p_->ctx || !p_->depth.surface.image) {
        return;
    }
    float z = zfmt == 2 ? (zs >> 8) / 16777215.0f : (zs & 0xFFFF) / 65535.0f;
    GX2ClearFlags f = (GX2ClearFlags)((depth ? GX2_CLEAR_FLAGS_DEPTH : 0) | (stencil ? GX2_CLEAR_FLAGS_STENCIL : 0));
    p_->state_valid = false;  // G3
    GX2ClearDepthStencilEx(db, z, (uint8_t)(zs & 0xFF), f);
    GX2SetContextState(p_->ctx);
    p_->pending = true;
}

// colour clear as a quad over the rectangle into the tiled copy (no write-back, no reload when it covers the
// whole surface): the channel mask is the guest's byte mask, the colour its bytes (byte 0 = the GPU's red)
bool Gx2Renderer::clear_color(Nv2a &g, int x0, int y0, int x1, int y1, uint32_t c, uint32_t m)
{
    Impl &P = *p_;
    if (P.failed) return false;
    if (!P.ctx && !P.init()) { P.failed = true; return false; }
    ram_ = g.ram;
    gpu_ = &g;
    const uint32_t *k = g.kelvin_;
    uint32_t fmt = k[0x208 >> 2], cfmt = fmt & 0xF;
    const unsigned stype = (fmt >> 8) & 0xF;  // 1 pitched, 2 swizzled (render-to-texture: as the draws take them)
    const bool swz = stype == 2;
    if ((stype != 1 && !swz) || ((fmt >> 12) & 0xF)) return false;
    // (not R5G6B5 swizzled: its clear value is a 16-bit pixel, the GPU path clears 8-bit channels)
    if (!(cfmt == 0x4 || cfmt == 0x5 || cfmt == 0x8)) return false;
    uint32_t cbase, lim;
    if (!g.dma_object(k[0x194 >> 2], cbase, lim)) return false;
    cbase += k[0x210 >> 2];
    uint32_t pitch = k[0x20C >> 2] & 0xFFFF;
    uint32_t ch = k[0x200 >> 2], cv = k[0x204 >> 2];
    unsigned W = (ch & 0xFFFF) + (ch >> 16), H = (cv & 0xFFFF) + (cv >> 16);
    if (swz) W = 1u << ((fmt >> 16) & 0xFF), H = 1u << ((fmt >> 24) & 0xFF);  // the power-of-two surface
    if (!W || !H || (!pitch && !swz)) return false;
    Impl::Target *tg = swz ? P.target_swz(g.ram_size, cbase & (g.ram_size - 1), cfmt, W, H)
                           : P.target(g.ram, cbase & (g.ram_size - 1), pitch, W, H);
    if (!tg) return false;
    static const char *CLEAR_PS = "#version 430 core\nin vec4 v_d0;\nout vec4 color;\nvoid main() { color = v_d0; }\n";
    Program *prog = P.program(CLEAR_PS);
    if (!prog) return false;
    P.state_valid = false;  // G3: the clear's own quad sets GX2 state
    GX2SetContextState(P.ctx);
    const bool whole = x0 == 0 && y0 == 0 && (unsigned)x1 + 1 >= W && (unsigned)y1 + 1 >= H && m == 0xFFFFFFFFu;
    if (!tg->loaded && P.unchanged(g, *tg)) {
        tg->loaded = true;
        reloads_skipped++;
    }
    if (!tg->loaded) {
        if (!whole) {  // the rest of the surface as the CPU left it
            reloads++;
            if (tg->swz) P.swz_load(*tg, g.ram);  // unswizzled into the staging copy first
            const uint32_t gb = tg->swz ? tg->guest.imageSize : tg->bytes;
            DCFlushRange(tg->guest.image, gb);
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), tg->guest.image, gb);
            P.seg_begin();
            GX2CopySurface(&tg->guest, 0, 0, &tg->cb.surface, 0, 0);
            P.seg_end();
            GX2SetContextState(P.ctx);
        }
        tg->loaded = true;
    }
    tg->dirty = true, tg->drawn = true;  // drawn: its caches flush before it is sampled (rtt_direct)

    GX2SetColorBuffer(&tg->cb, GX2_RENDER_TARGET_0);
    GX2SetViewport(0, 0, (float)W, (float)H, 0.0f, 1.0f);
    GX2SetScissor((uint32_t)x0, (uint32_t)y0, (uint32_t)(x1 - x0 + 1), (uint32_t)(y1 - y0 + 1));
    GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE);
    GX2SetRasterizerClipControlEx(TRUE, TRUE, TRUE);
    GX2SetDepthStencilControl(FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS, FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS,
                              GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_COMPARE_FUNC_ALWAYS, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_STENCIL_FUNCTION_KEEP);
    GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, FALSE, TRUE);
    unsigned cm = ((m & 0x000000FFu) ? 1 : 0) | ((m & 0x0000FF00u) ? 2 : 0) | ((m & 0x00FF0000u) ? 4 : 0) |
                  ((m & 0xFF000000u) ? 8 : 0);
    GX2SetTargetChannelMasks((GX2ChannelMask)cm, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
    float vs[4] = {2.0f / W, -2.0f / H, 0, 1.0f};
    uint8_t *vb = P.alloc(16, GX2_UNIFORM_BLOCK_ALIGNMENT);
    swap_copy(vb, vs, 16);
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, 16);
    // two triangles over the rectangle (pixel edges), colour in d0
    const float fx0 = (float)x0, fy0 = (float)y0, fx1 = (float)(x1 + 1), fy1 = (float)(y1 + 1);
    const float corner[6][2] = {{fx0, fy0}, {fx1, fy0}, {fx0, fy1}, {fx1, fy0}, {fx1, fy1}, {fx0, fy1}};
    const float col[4] = {(c & 0xFF) / 255.0f, ((c >> 8) & 0xFF) / 255.0f, ((c >> 16) & 0xFF) / 255.0f, (c >> 24) / 255.0f};
    float *vtx = (float *)P.alloc(6 * VTX_BYTES, 256);
    memset(vtx, 0, 6 * VTX_BYTES);
    for (int i = 0; i < 6; i++) {
        float *o = vtx + i * VTX_FLOATS;
        o[0] = corner[i][0], o[1] = corner[i][1], o[2] = 0.0f, o[3] = 1.0f;
        memcpy(o + 4, col, 16);
    }
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
    GX2SetShaderMode(GX2_SHADER_MODE_UNIFORM_BLOCK);
    GX2SetFetchShader(&prog->fetch);
    GX2SetVertexShader(prog->vs);
    GX2SetPixelShader(prog->ps);
    if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
    GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
    P.seg_begin();
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
    P.seg_end();
    P.pending = true;
    clears++;
    return true;
}

void Gx2Renderer::state_lost() { p_->state_valid = false; }

bool Gx2Renderer::present(const uint8_t *image, unsigned w, unsigned h, unsigned pitch, GX2ColorBuffer *dst, void *dst_ctx, bool again,
                          const Nv2a::Overlay *ov, const uint8_t *ov_image)
{
    Impl &P = *p_;
    if (P.failed || !image || !w || !h || !dst) return false;
    const OSTime pt0 = OSGetSystemTime();
    struct PresentTimer {
        uint64_t &acc; OSTime t0;
        ~PresentTimer() { acc += OSGetSystemTime() - t0; }
    } present_timer{present_ticks, pt0};
    static const uint8_t *last_image = nullptr, *last_src = nullptr;  // the previous call's frame and what was flushed
    again = again && image == last_image && last_src;
    if (!P.ctx && !P.init()) { P.failed = true; return false; }
    static const char *PRESENT_PS =
        // every output of VERTEX_SHADER up to v_t0, in order: the inputs pair up by position
        "#version 430 core\nin vec4 v_d0;\nin vec4 v_d1;\nin vec4 v_fog;\nin vec4 v_t0;\nlayout(binding = 0) uniform sampler2D tex0;\nout vec4 color;\n"
        "void main() { vec4 s = texture(tex0, v_t0.xy); color = vec4(s.b, s.g, s.r, 1.0); }\n";
    Program *prog = P.program(PRESENT_PS);
    if (!prog || prog->samplers[0] < 0) return false;
    // the guest's frame as a linear texture where it lies; else (pitch / alignment GX2 can't take) a copy
    GX2Texture tx;
    memset(&tx, 0, sizeof tx);
    GX2Surface &sf = tx.surface;
    sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
    sf.width = w;
    sf.height = h;
    sf.depth = 1;
    sf.mipLevels = 1;
    sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    sf.aa = GX2_AA_MODE1X;
    sf.use = GX2_SURFACE_USE_TEXTURE;
    sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&sf);
    const uint8_t *src = image;
    if (again) src = last_src, present_reuses++;  // copied and flushed for the first screen just before
    else if (sf.pitch * 4 != pitch || ((uintptr_t)image & (sf.alignment - 1))) {
        static uint8_t *copy = nullptr;
        static uint32_t copy_size = 0;
        if (copy_size < sf.imageSize) {
            GX2DrawDone();
            if (copy) MEMFreeToDefaultHeap(copy);
            copy = (uint8_t *)gpu_alloc(sf.imageSize, sf.alignment);
            copy_size = copy ? sf.imageSize : 0;
            if (!copy) return false;
        }
        for (unsigned y = 0; y < h; y++) memcpy(copy + (size_t)y * sf.pitch * 4, image + (size_t)y * pitch, w * 4);
        src = copy;
        present_copies++;
    }
    sf.image = (void *)src;
    tx.viewFirstMip = 0;
    tx.viewNumMips = 1;
    tx.viewFirstSlice = 0;
    tx.viewNumSlices = 1;
    tx.compMap = 0x00010203;
    GX2InitTextureRegs(&tx);
    if (!again) {
        DCFlushRange((void *)src, sf.imageSize);  // CPU-drawn parts (and the copy) reach memory
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), (void *)src, sf.imageSize);
    }
    last_image = image, last_src = src;
    GX2Sampler smp;
    GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_LINEAR);

    p_->state_valid = false;  // G3: another context (the screen's)
    GX2ContextState *ctx = (GX2ContextState *)dst_ctx;
    GX2ClearColor(dst, 0.0f, 0.0f, present_debug ? 0.5f : 0.0f, 1.0f);  // present_debug: blue bars
    GX2SetContextState(ctx);
    const float W = (float)dst->surface.width, H = (float)dst->surface.height;
    GX2SetColorBuffer(dst, GX2_RENDER_TARGET_0);
    GX2SetViewport(0, 0, W, H, 0.0f, 1.0f);
    GX2SetScissor(0, 0, dst->surface.width, dst->surface.height);
    GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE);
    GX2SetDepthStencilControl(FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS, FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS,
                              GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_COMPARE_FUNC_ALWAYS, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_STENCIL_FUNCTION_KEEP);
    GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, FALSE, TRUE);
    GX2SetTargetChannelMasks(GX2_CHANNEL_MASK_RGBA, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
    float vs[4] = {2.0f / W, -2.0f / H, 0, 1.0f};
    uint8_t *vb = P.alloc(16, GX2_UNIFORM_BLOCK_ALIGNMENT);
    swap_copy(vb, vs, 16);
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, 16);
    const float qw = H * 4.0f / 3.0f, fx0 = (W - qw) / 2, fx1 = fx0 + qw, fy0 = 0, fy1 = H;
    const float corner[6][4] = {{fx0, fy0, 0, 0}, {fx1, fy0, 1, 0}, {fx0, fy1, 0, 1},
                                {fx1, fy0, 1, 0}, {fx1, fy1, 1, 1}, {fx0, fy1, 0, 1}};
    float *vtx = (float *)P.alloc(6 * VTX_BYTES, 256);
    memset(vtx, 0, 6 * VTX_BYTES);
    for (int i = 0; i < 6; i++) {
        float *o = vtx + i * VTX_FLOATS;
        o[0] = corner[i][0], o[1] = corner[i][1], o[2] = 0.0f, o[3] = 1.0f;
        o[16] = corner[i][2], o[17] = corner[i][3], o[19] = 1.0f;  // a_t0 (offset 64)
    }
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
    GX2SetShaderMode(GX2_SHADER_MODE_UNIFORM_BLOCK);
    GX2SetFetchShader(&prog->fetch);
    GX2SetVertexShader(prog->vs);
    GX2SetPixelShader(prog->ps);
    if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
    GX2SetPixelTexture(&tx, prog->samplers[0]);
    GX2SetPixelSampler(&smp, prog->samplers[0]);
    GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
    if (ov && ov_image && ov->active) present_overlay(*ov, ov_image, tx, vb, fx0, qw / w, H / h, again);
    P.pending = true;  // the stream holds this draw's data until the next sync
    presents++;
    return true;
}

// The video overlay (PVIDEO) over the frame just drawn, as scanout composites it: the YUV 4:2:2 surface (two pixels
// per 32-bit texel) sampled nearest at the in-point and steps, BT.601 to RGB, inside the output rectangle (frame
// pixels, placed like the frame: x0 + x * sx, y * sy), and with keying on only where the frame holds the colour key
// (an alpha test). Called by present only while the guest has the overlay running.
void Gx2Renderer::present_overlay(const Nv2a::Overlay &ov, const uint8_t *image, GX2Texture &frame, uint8_t *vb, float x0,
                                  float sx, float sy, bool again)
{
    Impl &P = *p_;
    static const char *OVERLAY_PS =
        "#version 430 core\nin vec4 v_d0;\nin vec4 v_d1;\nin vec4 v_fog;\nin vec4 v_t0;\nin vec4 v_t1;\n"
        "layout(binding = 0) uniform sampler2D tex0;\nlayout(binding = 1) uniform sampler2D tex1;\nout vec4 color;\n"
        "void main() {\n"
        // the texel's bytes as r g b a; v_d1.y 1: UYVY (U Y0 V Y1) -> Y0 U Y1 V (YUY2)
        "  vec4 p = texture(tex0, v_t0.xy);\n  vec4 q = mix(p, p.grab, v_d1.y);\n"
        "  float y = mix(q.r, q.b, step(0.5, fract(v_t0.z * 0.5)));\n"  // v_t0.z: the source pixel's x (Y0 even, Y1 odd)
        "  float yy = 1.164 * (y - 0.0627451), u = q.g - 0.5019608, v = q.a - 0.5019608;\n"
        "  vec3 c = clamp(vec3(yy + 1.596 * v, yy - 0.392 * u - 0.813 * v, yy + 2.017 * u), 0.0, 1.0);\n"
        // the colour key against the frame's texel (B, G, R bytes as r g b); v_d1.x 0: no keying
        "  vec3 d = abs(texture(tex1, v_t1.xy).rgb - v_d0.rgb);\n"
        "  color = vec4(c, mix(1.0, step(max(d.r, max(d.g, d.b)), 0.002), v_d1.x));\n}\n";
    Program *prog = P.program(OVERLAY_PS);
    if (!prog || prog->samplers[0] < 0) return;
    const unsigned tw = std::min(ov.pitch / 4, 2048u), th = std::min(ov.in_h + (ov.t0 >> 3) + 1, 2048u);
    if (!tw) return;
    GX2Texture tx;
    memset(&tx, 0, sizeof tx);
    GX2Surface &sf = tx.surface;
    sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
    sf.width = tw;
    sf.height = th;
    sf.depth = 1;
    sf.mipLevels = 1;
    sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    sf.aa = GX2_AA_MODE1X;
    sf.use = GX2_SURFACE_USE_TEXTURE;
    sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&sf);
    static const uint8_t *last_src = nullptr;
    const uint8_t *src = image;
    if (again && last_src) src = last_src;
    else if (sf.pitch * 4 != ov.pitch || ((uintptr_t)image & (sf.alignment - 1))) {
        static uint8_t *copy = nullptr;
        static uint32_t copy_size = 0;
        if (copy_size < sf.imageSize) {
            GX2DrawDone();
            if (copy) MEMFreeToDefaultHeap(copy);
            copy = (uint8_t *)gpu_alloc(sf.imageSize, sf.alignment);
            copy_size = copy ? sf.imageSize : 0;
            if (!copy) return;
        }
        for (unsigned y = 0; y < th; y++) memcpy(copy + (size_t)y * sf.pitch * 4, image + (size_t)y * ov.pitch, tw * 4);
        src = copy;
        overlay_copies++;
    }
    sf.image = (void *)src;
    tx.viewNumMips = 1;
    tx.viewNumSlices = 1;
    tx.compMap = 0x00010203;
    GX2InitTextureRegs(&tx);
    if (!(again && last_src)) {
        DCFlushRange((void *)src, sf.imageSize);
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), (void *)src, sf.imageSize);
    }
    last_src = src;
    GX2Sampler smp;
    GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_POINT);
    // source pixels (x in Y samples) at the rectangle's edges: in-point plus the steps (20-bit fractions)
    const float s0 = ov.s0 / 16.0f, t0 = ov.t0 / 8.0f, s1 = s0 + ov.out_w * (ov.ds_dx / 1048576.0f),
                t1 = t0 + ov.out_h * (ov.dt_dy / 1048576.0f);
    const float fw = frame.surface.width, fh = frame.surface.height;
    const float ox0 = (float)ov.out_x, oy0 = (float)ov.out_y, ox1 = ox0 + ov.out_w, oy1 = oy0 + ov.out_h;
    const float key[3] = {(ov.key & 0xFF) / 255.0f, ((ov.key >> 8) & 0xFF) / 255.0f, ((ov.key >> 16) & 0xFF) / 255.0f};
    float *vtx = (float *)P.alloc(6 * VTX_BYTES, 256);
    memset(vtx, 0, 6 * VTX_BYTES);
    const int corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
    for (int i = 0; i < 6; i++) {
        float *o = vtx + i * VTX_FLOATS;
        const float fx = corner[i][0] ? ox1 : ox0, fy = corner[i][1] ? oy1 : oy0, sxp = corner[i][0] ? s1 : s0,
                    typ = corner[i][1] ? t1 : t0;
        o[0] = x0 + fx * sx, o[1] = fy * sy, o[2] = 0.0f, o[3] = 1.0f;
        o[4] = key[0], o[5] = key[1], o[6] = key[2], o[7] = 1.0f;     // a_d0: the colour key
        o[8] = ov.keyed ? 1.0f : 0.0f, o[9] = ov.uyvy ? 1.0f : 0.0f;  // a_d1
        o[16] = sxp / (2.0f * tw), o[17] = typ / th, o[18] = sxp, o[19] = 1.0f;  // a_t0: the surface; z: the Y sample
        o[20] = fx / fw, o[21] = fy / fh, o[23] = 1.0f;                       // a_t1: the frame (the key test)
    }
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
    GX2SetFetchShader(&prog->fetch);
    GX2SetVertexShader(prog->vs);
    GX2SetPixelShader(prog->ps);
    if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
    GX2SetPixelTexture(&tx, prog->samplers[0]);
    GX2SetPixelSampler(&smp, prog->samplers[0]);
    if (prog->samplers[1] >= 0) GX2SetPixelTexture(&frame, prog->samplers[1]), GX2SetPixelSampler(&smp, prog->samplers[1]);
    GX2SetAlphaTest(ov.keyed ? TRUE : FALSE, GX2_COMPARE_FUNC_GREATER, 0.5f);
    GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
    GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    overlay_presents++;
}


}  // namespace olive
#endif
