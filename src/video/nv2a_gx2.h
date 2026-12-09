// NV2A hardware renderer on the Wii U GPU (nv2a_gx2.cpp). Use it from the core that owns GX2.
#pragma once
#include <gx2/surface.h>
#include <gx2/texture.h>

#include <string>

#include "video/nv2a.h"

namespace olive {

class Gx2Renderer : public Nv2aHw {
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
    // hash or decode (MvC2 draws its scene into 640x480 at 01ea2000 and textures from it every frame). A/B: rttnodirect
    uint64_t rtt_direct_binds = 0;
    bool rt_clean = true;           // a clean linear target unchanged since its write-back is bound directly (marker nortclean)
    uint64_t rt_clean_binds = 0;    // binds of such targets (RTT line)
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
    bool tex_memo = true;  // T5: a stage's last cached texture reused without lookups while nothing changed (marker notexmemo)
    uint64_t tex_memo_hits = 0;
    bool small_cblk = true;  // translated programs without relative addressing get a block of only the rows they read (marker nosmallcblk)
    bool rtt_swz = true;  // swizzled 32-bit render targets sampled from their tiled copy (false: a sync; marker nortswz)
    bool draw_reuse = true;  // an unchanged constant block found from the rows written since the last one, the program
                             // hash kept while vp_ is unchanged (false: full compares and the hash every draw; marker nodrawreuse)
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
    bool shader_cache = true;  // marker noshadercache: off
    void shader_cache_load(const std::string &path);  // before any draw
    void shader_cache_save();                         // after the last draw (exit)
    std::string shader_cache_path, shader_cache_state = "off";
    bool shader_cache_rewrite = false;
    uint64_t shader_cache_entries = 0, shader_cache_bytes = 0, shader_cache_saved = 0;
    uint64_t shader_compiles = 0, shader_compile_ticks = 0, shader_compile_max = 0;
    uint64_t shader_loads = 0, shader_load_ticks = 0, shader_load_bad = 0;
    uint64_t held_syncs = 0;  // O2b: write-backs of the frame on screen skipped while a flip was pending
    bool gceil_notex = false;
    // G3 (marker nogx2cache: off): per-draw GX2 setters only on change, the context state reloaded only after something
    // else touched GX2; a texture fast map (one lookup for a watched, unchanged texture)
    bool gx2_cache = true;
    uint64_t ctx_loads = 0, ctx_skips = 0, state_calls = 0, state_skips = 0, tex_fast_hits = 0, pal_memo_hits = 0;
    uint64_t tex_evictions = 0, tex_evicted = 0, tex_evicted_kb = 0;  // texture cache evictions (passes, textures, KB)
    uint32_t tex_cache_mb = 0, tex_heap_free_mb = 0;                  // its budget, and the heap free when it was sized
    // texinplace (marker notexinplace: off): a rewritten texture replaces its identity's oldest of 4 decoded versions in
    // place, its buffer from a pool of retired same-size buffers once the GPU is idle (gx2_internal.h, tex_new)
    bool tex_inplace = true;
    uint64_t tex_news = 0, tex_new_ticks = 0;  // cache entries made (misses), OSTime in making them (eviction, allocation)
    uint64_t tex_replaced = 0, tex_pool_hits = 0, tex_heap_allocs = 0;  // of those: re-keyed in place; buffers from the pool / the heap
    uint64_t tex_live_bytes = 0, tex_live_n = 0, tex_spare_bytes = 0;  // occupancy: decoded copies (bytes, count), retired + pooled bytes
    void state_lost();  // GX2 was shut down / re-initialised (park): reload everything at the next draw  // G ceiling (marker gceilnotex): each stage reuses its first texture (timing only)
    bool gceil_nowait = false;  // G ceiling (marker gceilnowait): 7 of 8 syncs skip GX2DrawDone (timing only)
    uint32_t gceil_n = 0;
    // ---- marker texprof (M1 data; gx2_prof.cpp): per guest texture (address, format word, size) in fixed slots that
    // the submitter fills only with the marker on (one bool test per textured stage otherwise); the stats thread reads
    // the plain counters (TEXUNW / TEX1E / TEXI8 / TEXI8F lines). Slots are never reused: the table fills, then texprof_full
    struct TexProf {
        uint32_t addr, fmt, wh, pitch, bytes;  // identity and layout (fmt: the stage's format method word)
        uint8_t color;
        uint8_t unw_why;    // why not watchable: bit 0 overlaps a render target, bit 1 outside RAM, bit 2 no RAM watch
        uint8_t tg_match;   // the overlapping target: 2 same address and size, 1 same address, 0 partial
        uint8_t npal;       // I8: distinct palettes seen (the last 16 remembered)
        uint32_t tg_addr, tg_bytes, tg_fmt;  // the overlapping target (colour format | swizzled 0x100 | bytes per pixel << 12)
        uint64_t uses;                       // stage binds that reached the texture cache (not render-target binds)
        uint64_t unw_n, unw_ticks;           // hashed in full because not watchable (OSTime ticks)
        uint64_t dec_n, dec_ticks, dswz_ticks;  // decodes (timebase ticks); I8: an 8-bit deswizzle of the same indices
        uint64_t why[4];                     // decodes by reason: 0 new, 1 written (CPU / DMA), 2 palette only, 3 over a target
        uint64_t chg_n, chg_bytes;           // I8 rewrites diffed against the last decode's indices, bytes changed
        uint64_t pal_chg;                    // I8: binds with another palette than the texture's previous bind
        uint32_t pal_last, pals[16];
        uint8_t *shadow;                     // I8: the indices of the last decode (linear), for the diff
        volatile uint32_t used;              // set last: the slot's identity is valid
    };
    static constexpr unsigned TEXPROF_N = 1024;
    bool texprof = false;
    TexProf *texprof_tab = nullptr;  // allocated at the first profiled draw (submitter)
    uint64_t texprof_full = 0, texprof_shadow_bytes = 0;
    // TEXI8F: I8 stage binds by filtering / addressing / combiner use: mag point / linear, min point / linear / with mips,
    // mip levels > 1, U address mode 0..7, alpha test, alpha kill, colour key, blending
    uint64_t i8f_binds = 0, i8f_mag[2] = {}, i8f_min[3] = {}, i8f_mips = 0, i8f_addr[8] = {}, i8f_atest = 0, i8f_akill = 0,
             i8f_ckey = 0, i8f_blend = 0;
    // marker texceil8 (M1 ceiling, TIMING ONLY: frames wrong): an I8 texture that misses the cache reuses the first copy
    // decoded for its address / format / size (the watch check and hash stay, the decode goes)
    bool texceil8 = false;
    uint64_t texceil8_hits = 0;
    // ---- marker vtxprof (M2 data; gx2_prof.cpp): direct-array ranges, constant blocks, program records (VBREUSE / VBKIND /
    // VBDYN / VSCONST / VPROG lines)
    bool vtxprof = false;
    // direct-array ranges: [0] reused, copied because [1] new, [2] changed once, [3] dynamic (changed twice), [4] cache
    // full, [5] small (< 4 KB, never cached), [6] over a render target, [7] no RAM watch
    enum { VBR_REUSED, VBR_NEW, VBR_CHANGED, VBR_DYN, VBR_FULL, VBR_SMALL, VBR_TARGET, VBR_NOWATCH, VBR_N };
    uint64_t vbr_n[VBR_N] = {}, vbr_bytes[VBR_N] = {};
    uint64_t vbr_same_n = 0, vbr_same_bytes = 0;  // copied ranges whose bytes equal the previous copy of that range
    struct VbKind { volatile uint32_t key; uint64_t ranges, copied, bytes, same; };  // key: stride << 16 | first array's format word & 0xFF | 1 << 31
    static constexpr unsigned VBKIND_N = 32;
    VbKind vbk[VBKIND_N] = {};
    struct VbDyn {  // a copied range (start, length): copies, copies whose bytes changed, bytes changed
        uint32_t lo, len;
        uint64_t copies, changed, chg_bytes;
        uint8_t *shadow;
        volatile uint32_t used;
    };
    static constexpr unsigned VBDYN_N = 1024;
    VbDyn *vbd_tab = nullptr;
    uint64_t vbd_full = 0, vbd_shadow_bytes = 0;
    // vertex-shader constant blocks: new by reason (0 none for this program / renderer yet, 1 stream wrapped, 2 layout
    // (size), 3 contents), the words built, rows that differed from the last block, new blocks whose contents equal
    // one of the last 64 blocks (a content-keyed block cache would reuse them)
    uint64_t vsc_new[4] = {}, vsc_words = 0, vsc_rows = 0, vsc_seen = 0;
    uint64_t vsc_ring[64] = {};
    unsigned vsc_ring_at = 0;
    // program records: the program hash computed again (program words written), equal to the last hash; program lookups
    // and compiles; draws with packed inputs (the parser's records), their vertices, bytes and packing time (timebase)
    uint64_t vp_rehash = 0, vp_rehash_same = 0, vp_lookups = 0, vp_packed = 0, vp_packed_verts = 0, vp_packed_bytes = 0, vp_pack_ticks = 0;
    struct VpProf { volatile uint64_t vh; uint64_t uses; };
    static constexpr unsigned VPPROF_N = 512;
    VpProf vpp[VPPROF_N] = {};
    // marker vbceil (M2 ceiling, TIMING ONLY: frames wrong): every direct range with a cached copy reuses it, small and
    // target-overlapping ranges are cached too
    bool vbceil = false;
    bool present_debug = false;  // clear blue around the frame (is the present drawn at all?)
    // the GX2 colour buffer over this guest address (nullptr if none was rendered); debug present
    const GX2ColorBuffer *target_at(uint32_t addr) const;
    std::string targets_desc() const;  // every colour target: guest address, pitch, height (diagnostics)

private:
    struct Impl;
    Impl *p_;
    bool draw_impl(Nv2a &g, const std::vector<Nv2aVtx> *tris, const float *in, size_t n, unsigned prim,
                   const uint32_t *didx = nullptr, uint32_t imin = 0, uint32_t imax = 0);
    // texprof / vtxprof (gx2_prof.cpp; only called with the marker on)
    TexProf *texprof_at(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes);
    void texprof_hash(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, bool watchable, bool in_ram, bool has_watch, uint64_t ticks);
    void texprof_decode(Nv2a &g, const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, uint64_t palkey, uint64_t ticks);
    void texprof_bind(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, uint64_t palkey, bool atest, bool blend);
    void vtxprof_range(Nv2a &g, uint32_t lo, uint32_t len, int why, uint32_t kind);
    void vtxprof_vp(uint64_t vh);
    void vtxprof_block(const uint32_t *words, size_t n, int why, const uint32_t *prev, size_t prev_n);
    uint8_t *ram_ = nullptr;
    Nv2a *gpu_ = nullptr;
    unsigned since_flush_ = 0;
};

}  // namespace olive
