// NV2A hardware renderer on the Wii U GPU (gx2_renderer.cpp, gx2_*.cpp). Use it from the core that owns GX2.
#pragma once
#include <gx2/surface.h>
#include <gx2/texture.h>

#include <string>

#include "hw/nv2a/nv2a.h"

namespace olive {

class Gx2Renderer : public Nv2aBackend {
public:
    Gx2Renderer();
    ~Gx2Renderer() override;
    bool draw(Nv2a &gpu, const std::vector<Nv2aVtx> &tris) override;
    bool draw_program(Nv2a &gpu, const float *in, size_t n, unsigned prim) override;
    // the guest's vertex arrays as GX2 attribute buffers (their used bytes copied as they are), indices only
    bool draw_arrays(Nv2a &gpu, const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax) override;
    uint64_t native_draws = 0;  // direct lists / strips drawn with their own indices (native_prims)
    uint64_t direct_draws = 0, direct_bytes = 0, direct_refused[4] = {};  // refusals: format, alignment, range, size
    uint64_t vb_reused_bytes = 0;   // vertex bytes not copied again
    uint32_t direct_refused_detail = 0;
    // vertex programs as translated GPU vertex shaders (stage 3; marker nogpuvs: the CPU transform)
    uint64_t gpu_vs_draws = 0, gpu_vs_vertices = 0, vs_blocks_reused = 0;
    uint64_t vp_compiles() const;
    void sync() override;
    bool pending() const override;
    void clear_zeta(Nv2a &gpu, uint32_t zstencil, bool depth, bool stencil) override;
    bool clear_color(Nv2a &gpu, int x0, int y0, int x1, int y1, uint32_t c, uint32_t m) override;
    bool target_overlap(uint32_t lo, uint32_t hi) const override;
    bool clear_whole16(uint32_t lo, uint32_t hi, uint32_t c16) override;
    void kick() override;
    uint32_t occlusion_take() override;
    void occlusion_clear() override;
    uint64_t occlusion_queries = 0;  // draws counted by a GX2 occlusion query
    // GX2Flush every n draws (0: only when the pusher stops): the vblank sync waits for what the GPU has not done
    static constexpr unsigned flush_every = 32;  // a GX2Flush every 32 draws: the GPU stays close behind
    uint64_t clears16 = 0;  // whole-surface R5G6B5 clears done on a swizzled target's tiled copy (clear_whole16)
    uint64_t draws = 0, tex_uploads = 0, clears = 0, rtt_syncs = 0;  // rtt_syncs: a texture read a GPU-written surface
    // the last rtt sync: texture format word, size, colour / linear / mode; the dirty target it overlapped (swizzled,
    // bytes per pixel, size, same address)
    uint64_t rtt_quant_draws = 0;  // texture stages served by rtt_quant
    uint32_t rtt_tex_fmt = 0, rtt_tex_wh = 0, rtt_tex_kind = 0, rtt_tg = 0, rtt_tg_wh = 0;
    // profiling (OSGetSystemTime ticks): time in draw() and sync(), syncs, target reloads from guest RAM
    uint64_t draw_ticks = 0, sync_ticks = 0, syncs = 0, reloads = 0;
    uint64_t sync_copy_ticks = 0, sync_wait_ticks = 0;  // sync(): before the GX2DrawDone, in it (the rest: invalidate, watch)
    uint64_t query_waits = 0, query_wait_ticks = 0;  // occlusion_take: GX2DrawDone for unfinished queries
    uint64_t gpu_wait_ticks() const override { return sync_wait_ticks + query_wait_ticks; }
    uint64_t hash_ticks = 0, decode_ticks = 0, hashed_bytes = 0;
    // why textures were hashed (G data): not watchable (overlaps a render target / outside RAM / no watch) or watched
    // but written since the last check; calls and bytes
    uint64_t hashn_unwatch = 0, hashb_unwatch = 0, hashn_written = 0, hashb_written = 0, hasht_unwatch = 0, hasht_written = 0;  // texture cache: validating hashes, decoding misses
    // the texture phase per draw (timebase): 0 watch check + hash, 1 cache lookup + GX2 setup, 2 decode, 3 sampler + bind
    uint64_t tex_split[4] = {};
    // decoded misses by guest color format: count, texels, timebase ticks, path (bit 0 tex_decode, bit 1 per texel,
    // bit 2 swizzled, bit 3 linear)
    uint64_t fmt_miss[64] = {}, fmt_texels[64] = {}, fmt_ticks[64] = {};
    uint8_t fmt_path[64] = {};
    // draw() by phase: shader selection (setup), render target + fixed state, textures (with hash/decode),
    // uniforms, vertex copy, GX2 submission (shaders, buffers, draw, flush)
    enum Phase { PH_SETUP, PH_STATE, PH_TEX, PH_UNIFORM, PH_VERTEX, PH_SUBMIT, PH_N };
    uint64_t phase_ticks[PH_N] = {};
    uint64_t gx2_call_ticks[PH_N] = {};  // of each phase: inside GX2 calls (DRAWSUB gx2)
    // inside setup / vertex (timebase ticks, DRAWSUB line): vp hash, index min / max scan, program lookup, vertex ranges,
    // fetch shader lookup, index rebasing; and vertex-shader constant blocks new / reused
    enum Sub { SB_PLAN, SB_TARGET, SB_SHADE, SB_TEXV, SB_VPHASH, SB_PROGRAM, SB_RANGES, SB_FETCH, SB_INDICES, SB_RCOPY, SB_N };
    uint64_t sub_ticks[SB_N] = {};
    uint64_t vs_blocks_new = 0;
    uint64_t vs_compact_draws = 0, vs_compact_bytes = 0;  // T4: draws with a compact constant block, its bytes uploaded
    // GPU time (OSTime ticks) from top/bottom-of-pipe timestamps around each draw and surface copy, read back at
    // sync(): busy = the union of the segments. Cemu does not write the timestamps (invalid counts them).
    uint64_t gpu_busy_ticks = 0, gpu_segments = 0, gpu_invalid = 0, gpu_dropped = 0;
    bool gpu_timestamps = false;  // record them (profiling builds only)
    uint64_t tex_reused = 0;      // texture hashes reused
    uint64_t reloads_skipped = 0; // target reloads saved (stage 1f)
    // a linear 32-bit texture exactly over a GPU-written target samples the target's tiled copy: no sync, write-back,
    // hash or decode (a game that draws its scene into a 640x480 target and textures from it every frame). A/B: rttnodirect
    uint64_t rtt_direct_binds = 0;
    uint64_t rt_clean_binds = 0;    // binds of clean linear targets unchanged since their write-back (direct_target; RTCLEAN line)
    // draws left to the software rasterizer, by reason: 0 swizzled target, 1 AA target, 2 occlusion query, 3 colour
    // format, 4 no colour DMA, 5 empty surface, 6 target not mappable (pitch / alignment), 7 texture shader mode,
    // 8 border / volume / depth texture, 9 shader compile; detail: the last value that refused
    uint64_t refused[10] = {};
    uint32_t refused_detail[10] = {};
    uint64_t refused_gpu[10] = {};  // the same reasons for program / direct draws
    bool debug_clear = false;  // GX2ClearColor the target red before each draw (diagnostics)
    bool debug_solid = false;  // diagnostics: a pixel shader that outputs green (is anything rasterized?)
    std::string info;  // the first shader pair: uniform block locations, vertex inputs (diagnostics)
    std::string first_vertices;  // the first draw: its first triangle as sent (x, y in pixels, z 0..1, w)
    bool debug_notests = false;
    bool debug_noswap = false;
    uint64_t tex_memo_hits = 0;  // T5: a stage's last cached texture reused without lookups while nothing changed
    bool debug_nodepth = false;  // diagnostics: never bind the depth buffer
    // stage 2a present (GPU thread): draw a guest frame (B,G,R,A bytes, linear rows of `pitch` bytes) into dst,
    // 4:3 letterboxed and cleared black around it, in dst's context state (WHBGfx's TV / DRC one)
    // again: the same image as the previous call (the second screen): its copy and the CPU cache flush are reused
    // ov / ov_image: the video overlay (Nv2a::overlay(), active) and its surface, drawn over the frame; null (every
    // title that never starts the overlay): nothing more than the frame
    bool present(const uint8_t *image, unsigned w, unsigned h, unsigned pitch, GX2ColorBuffer *dst, void *dst_ctx, bool again = false,
                 const Nv2a::Overlay *ov = nullptr, const uint8_t *ov_image = nullptr);
    uint64_t presents = 0, present_copies = 0;  // present_copies: frames copied first (pitch / alignment)
    uint64_t overlay_presents = 0, overlay_copies = 0;  // presents with the video overlay; its surfaces copied first
    uint64_t present_ticks = 0, present_reuses = 0;  // time in present (both screens); second screens that reused the flush
    bool present_once = true;
    void present_overlay(const Nv2a::Overlay &ov, const uint8_t *image, GX2Texture &frame, uint8_t *vb, float x0, float sx,
                         float sy, bool again);
    bool sync_noflush = true;  // marker nosyncnoflush: flush every target before its write-back even when unwritten
    uint64_t sync_flush_skips = 0;  // marker nopresentonce: flush the frame for each screen again (A/B)
    // W13: compiled shader pairs kept across runs (gx2_shader_cache.cpp); counters for the SHADER line
    void shader_cache_load(const std::string &path);  // before any draw
    void shader_cache_save();                         // after the last draw (exit)
    std::string shader_cache_path, shader_cache_state = "off";
    bool shader_cache_rewrite = false;
    uint64_t shader_cache_entries = 0, shader_cache_bytes = 0, shader_cache_saved = 0;
    uint64_t shader_compiles = 0, shader_compile_ticks = 0, shader_compile_max = 0;
    uint64_t shader_loads = 0, shader_load_ticks = 0, shader_load_bad = 0;
    uint64_t held_syncs = 0;  // O2b: write-backs of the frame on screen skipped while a flip was pending
    // G3: per-draw GX2 setters only on change, the context state reloaded only after something else touched GX2; a
    // texture fast map (one lookup for a watched, unchanged texture)
    uint64_t ctx_loads = 0, ctx_skips = 0, state_calls = 0, state_skips = 0, tex_fast_hits = 0, pal_memo_hits = 0;
    uint64_t tex_evictions = 0, tex_evicted = 0, tex_evicted_kb = 0;  // texture cache evictions (passes, textures, KB)
    uint32_t tex_cache_mb = 0, tex_heap_free_mb = 0;                  // its budget, and the heap free when it was sized
    // texinplace: a rewritten texture replaces its identity's oldest of 4 decoded versions in place, its buffer from a
    // pool of retired same-size buffers once the GPU is idle (gx2_internal.h, tex_new)
    uint64_t tex_news = 0, tex_new_ticks = 0;  // cache entries made (misses), OSTime in making them (eviction, allocation)
    uint64_t tex_replaced = 0, tex_pool_hits = 0, tex_heap_allocs = 0;  // of those: re-keyed in place; buffers from the pool / the heap
    uint64_t tex_live_bytes = 0, tex_live_n = 0, tex_spare_bytes = 0;  // occupancy: decoded copies (bytes, count), retired + pooled bytes
    void state_lost();  // GX2 was shut down / re-initialised (park): reload everything at the next draw
    bool present_debug = false;  // clear blue around the frame (is the present drawn at all?)
    std::string targets_desc() const;  // every colour target: guest address, pitch, height (diagnostics)

private:
    struct Impl;
    Impl *p_;
    bool draw_impl(Nv2a &g, const std::vector<Nv2aVtx> *tris, const float *in, size_t n, unsigned prim,
                   const uint32_t *didx = nullptr, uint32_t imin = 0, uint32_t imax = 0);
    uint8_t *ram_ = nullptr;
    Nv2a *gpu_ = nullptr;
    unsigned since_flush_ = 0;
};

}  // namespace olive
