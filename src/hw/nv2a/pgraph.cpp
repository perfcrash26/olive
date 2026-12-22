// PGRAPH: graphics object binding and method execution. Kelvin (class 0x97, the 3D engine) keeps every method's last
// value in kelvin_[]; the methods with side effects are implemented here. Rendering is done in software into guest
// RAM, so the results are exact and identical on every host (the reference for a later GX2 backend).
#include <stdio.h>
#include "common/log.h"
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <climits>

#include "hw/nv2a/nv2a.h"

namespace olive {

namespace {
enum : uint32_t {
    PG_NSOURCE = 0x108, PG_CTX_SWITCH1 = 0x14C, PG_CTX_CACHE1 = 0x160, PG_TRAPPED_ADDR = 0x704,
    PG_TRAPPED_DATA_LOW = 0x708, PG_PARAMETER_B = 0x186C, PG_PARAMETER_A = 0x1A88,
};
enum : uint32_t {
    K_NO_OPERATION = 0x100, K_DMA_COLOR = 0x194, K_DMA_ZETA = 0x198, K_DMA_SEMAPHORE = 0x1A4,
    K_CLIP_H = 0x200, K_CLIP_V = 0x204, K_SURFACE_FORMAT = 0x208, K_SURFACE_PITCH = 0x20C,
    K_COLOR_OFFSET = 0x210, K_ZETA_OFFSET = 0x214, K_SEMAPHORE_OFFSET = 0x1D6C, K_SEMAPHORE_RELEASE = 0x1D70,
    K_ZSTENCIL_CLEAR = 0x1D8C, K_COLOR_CLEAR = 0x1D90, K_CLEAR_SURFACE = 0x1D94, K_CLEAR_RECT_H = 0x1D98,
    K_CLEAR_RECT_V = 0x1D9C,
};
// read once at start-up: a plain load per method, not a call with a guarded static (P1a: 1.5 % of the parser)
const bool g_trace_pgraph = getenv("OLIVE_TRACE_PGRAPH") != nullptr;
inline bool trace_methods() { return g_trace_pgraph; }
unsigned color_bpp(unsigned fmt)
{
    switch (fmt) {
    case 0x1: case 0x2: case 0x3: case 0xA: return 2;  // X1R5G5B5 (Z / O), R5G6B5, G8B8
    case 0x9: return 1;                                          // B8
    default: return 4;                                           // X8R8G8B8 / A8R8G8B8 variants
    }
}
}  // namespace

void Nv2a::pgraph_method(unsigned subch, uint32_t method, uint32_t param)
{
    Sub &s = sub_[subch & 7];
    if (method == 0) {
        s.instance = param;
        s.grclass = ramin32(param) & 0xFF;
        for (unsigned i = 0; i < 4; i++) pg(PG_CTX_CACHE1 + i * 0x20 + subch * 4) = ramin32(param + i * 4);
        pg(PG_CTX_CACHE1 + 4 * 0x20 + subch * 4) = param;
        ctx_sub_ = -1;
    }
    ctx_switch(subch);
    if (trace_methods()) olive::log(olive::LogCh::GPU, olive::LogLv::TRACE, "[pgraph] sub %u class %02x method %04x = %08x\n", subch, s.grclass, method, param);
    if (method == 0) return;
    if (s.grclass == 0x97) kelvin_method(subch, method, param);
    else if (s.grclass == 0x62) c62_[(method & 0x7FC) >> 2] = param;  // surfaces 2D
    else if (s.grclass == 0x19 && (method == 0x300 || method == 0x304))  // clip rectangle: point / size
        (method == 0x300 ? clip19_[s.instance].first : clip19_[s.instance].second) = param;
    else if (s.grclass == 0x12 && method == 0x300)                    // beta: sign bit clamps to 0, 8 fraction bits
        beta_ = (param & 0x80000000u) ? 0 : (param & 0x7F800000u);
    else if (s.grclass == 0x9F) {                                     // image blit
        c9f_[(method & 0x7FC) >> 2] = param;
        if (method == 0x308 && (param & 0xFFFF) && (param >> 16)) image_blit();
    }
}

// NV09F image blit between the NV062 surfaces (SRCCOPY, or BLEND_AND with the beta factor)
void Nv2a::image_blit()
{
    hw_sync_if_pending(PS_BLIT);
    apply_zeta_clear();  // the blit may read or write the zeta surface
    uint32_t fmt = c62_[0x300 >> 2], pitch = c62_[0x304 >> 2];
    unsigned bpp = fmt == 0x01 ? 1 : fmt == 0x04 ? 2 : 4;
    uint32_t sp = pitch & 0xFFFF, dp = pitch >> 16;
    uint32_t sbase, dbase, lim;
    dma_object(c62_[0x184 >> 2], sbase, lim);
    dma_object(c62_[0x188 >> 2], dbase, lim);
    sbase += c62_[0x308 >> 2] & 0x07FFFFFF;
    dbase += c62_[0x30C >> 2] & 0x07FFFFFF;
    uint32_t in = c9f_[0x300 >> 2], out = c9f_[0x304 >> 2], size = c9f_[0x308 >> 2], op = c9f_[0x2FC >> 2];
    uint32_t w = size & 0xFFFF, h = size >> 16;
    uint32_t src = sbase + (in >> 16) * sp + (in & 0xFFFF) * bpp, dst = dbase + (out >> 16) * dp + (out & 0xFFFF) * bpp;
    uint32_t row_px = std::min(std::min(sp, dp) / bpp, w), row_bytes = row_px * bpp;
    std::vector<uint8_t> line(row_bytes);
    auto at = [&](uint32_t a) -> uint8_t & { return ram[a & (ram_size - 1)]; };
    if (h) ram_written(dst, (h - 1) * dp + std::max(row_bytes, w * bpp));
    // an NV01 clip rectangle object limits the destination (in destination pixels)
    int32_t cx0 = INT32_MIN, cx1 = INT32_MAX, cy0 = INT32_MIN, cy1 = INT32_MAX;
    uint32_t clip = c9f_[0x188 >> 2];
    if (clip && (ramin32(clip) & 0xFF) == 0x19) {
        auto it = clip19_.find(clip);
        uint32_t pt = it != clip19_.end() ? it->second.first : 0, sz = it != clip19_.end() ? it->second.second : 0;
        cx0 = (int32_t)(pt & 0xFFFF), cy0 = (int32_t)(pt >> 16);
        cx1 = cx0 + (int32_t)(sz & 0xFFFF), cy1 = cy0 + (int32_t)(sz >> 16);
    }
    int32_t ox = (int32_t)(out & 0xFFFF), oy = (int32_t)(out >> 16);
    // a destination inside an active PFB tile is clipped to the tile's end (nxdk_pgraph_tests BlitBeyondWidth)
    uint32_t tail = 0xFFFFFFFFu;
    for (unsigned t = 0; t < 8; t++) {
        uint32_t ta = reg(0x100240 + t * 16), tl = reg(0x100244 + t * 16);
        uint32_t pd = dst & (ram_size - 1);
        if ((ta & 1) && pd >= (ta & ~0x3FFFu) && pd <= tl) { tail = tl + (dst - pd); break; }
    }
    for (uint32_t y = 0; y < h; y++) {
        if (dst + y * dp + row_bytes - 1 > tail) break;
        if (oy + (int32_t)y < cy0 || oy + (int32_t)y >= cy1) continue;
        if (cx0 != INT32_MIN) {  // clipped row: pixel by pixel
            uint32_t d = dst + y * dp;
            for (uint32_t x = 0; x < row_px; x++) {
                int32_t X = ox + (int32_t)x;
                if (X < cx0 || X >= cx1) continue;
                for (unsigned b = 0; b < bpp; b++) {
                    uint8_t sv = at(src + y * sp + x * bpp + b);
                    uint8_t &o = at(d + x * bpp + b);
                    if (op == 2 && b < 3) o = (uint8_t)((sv * (beta_ >> 16) + o * (0x7F80 - (beta_ >> 16))) / 0x7F80);
                    else if (op != 2) o = sv;
                }
                if (fmt == 0x07 || fmt == 0x06) at(d + x * 4 + 3) = fmt == 0x07 ? 0xFF : 0;
            }
            continue;
        }
        for (uint32_t i = 0; i < row_bytes; i++) line[i] = at(src + y * sp + i);  // memmove semantics per row
        uint32_t d = dst + y * dp;
        if (op == 2) {  // BLEND_AND: 3 color channels mixed by beta, alpha kept
            uint32_t bm = beta_ >> 16, ibm = 0x7F80 - bm;
            for (uint32_t x = 0; x < row_px; x++)
                for (unsigned ch = 0; ch < 3; ch++) {
                    uint8_t &o = at(d + x * 4 + ch);
                    o = (uint8_t)((line[x * 4 + ch] * bm + o * ibm) / 0x7F80);
                }
        } else {
            for (uint32_t i = 0; i < row_bytes; i++) at(d + i) = line[i];
        }
        if (fmt == 0x07 || fmt == 0x06)  // X8 formats: alpha forced to 0xFF / 0
            for (uint32_t x = 0; x < row_px; x++) at(d + x * 4 + 3) = fmt == 0x07 ? 0xFF : 0;
    }
}

// the pusher's fast path for a run of vertex-program / constant words (0xB00-0xBFC on the Kelvin object): what
// pgraph_method and kelvin_method do before such a word is stored (the store itself: xform_word_fast). Neither changes
// between the words of one run. false: take the normal path (another class, method tracing)
bool Nv2a::xform_run_begin(unsigned subch)
{
    if (sub_[subch & 7].grclass != 0x97 || trace_methods()) return false;
    if (!vbatch_.empty()) run_vertex_batch();
    ctx_switch(subch & 7);
    return true;
}

void Nv2a::ctx_switch(unsigned subch)
{
    if (ctx_sub_ == (int)subch) return;
    for (unsigned i = 0; i < 5; i++) pg(PG_CTX_SWITCH1 + i * 4) = pg(PG_CTX_CACHE1 + i * 0x20 + subch * 4);
    ctx_sub_ = (int)subch;
}

// D5b: a run of plain state methods (kelvin_method only stores and marks them): the subchannel holds Kelvin,
// nothing traces methods, no vertex batch is pending (anything but vertex data would run it first)
bool Nv2a::plain_run_begin(unsigned subch)
{
    if (sub_[subch & 7].grclass != 0x97 || trace_methods() || !vbatch_.empty()) return false;
    ctx_switch(subch & 7);
    return true;
}

// P1: a kelvin run (run_pusher): the subchannel holds Kelvin and nothing traces methods; the context registers as
// pgraph_method sets them (no method inside a run changes them)
bool Nv2a::kelvin_run_begin(unsigned subch)
{
    if (sub_[subch & 7].grclass != 0x97 || trace_methods()) return false;
    ctx_switch(subch & 7);
    return true;
}

// the index-word fast path (run_pusher): the subchannel holds Kelvin and nothing traces methods; the
// context registers as pgraph_method sets them
bool Nv2a::elem_run_begin(unsigned subch)
{
    if (sub_[subch & 7].grclass != 0x97 || trace_methods()) return false;
    ctx_switch(subch & 7);
    return true;
}

void Nv2a::kelvin_method(unsigned subch, uint32_t method, uint32_t param)
{
    // the depth function only takes GL compare values (0x200..0x207): anything else leaves it as it was
    // (nxdk_pgraph_tests Depth function, hardware goldens)
    if (method == 0x354 && (param & ~7u) != 0x200) return;
    // queued batch vertices are transformed with the state they were sent under: anything but vertex data first
    // runs them (BEGIN_END runs them itself, before the flush)
    if (!vbatch_.empty() && !(method >= 0x1400 && method < 0x1A00)) run_vertex_batch();
    if ((method >= 0x1720 && method < 0x17A0) || method == 0x19C || method == 0x1A0) fetch_dirty_ = true;  // arrays
    kelvin_[(method & 0x1FFC) >> 2] = param;
    sdirty_k(method);
    switch (method) {
    case 0x120: case 0x124: case 0x128: case 0x12C: case 0x130:
        if (getenv("OLIVE_TRACE_FLIP")) olive::log(olive::LogCh::GPU, olive::LogLv::TRACE, "[flip] method %03x = %08x (surface %08x)\n", method, param, pgraph_[0x710 >> 2]);
        break;
    default: break;
    }
    switch (method) {
    case 0x120: flip_set(24, param); break;  // SET_FLIP_READ
    case 0x124: flip_set(20, param); break;  // SET_FLIP_WRITE
    case 0x128: flip_set(28, param); break;  // SET_FLIP_MODULO
    case 0x12C:  // FLIP_INCREMENT_WRITE: the guest finished a frame
        flip_set(20, (flip_get(20) + 1) % std::max(1u, flip_get(28)));
        if (guest_flips.fetch_add(1, std::memory_order_relaxed) + 1 == hash_flip && hash_flip) {  // tests (Q5)
            if (split_) split_sync();
            else if (hw && hw->pending()) hw->sync();
            if (flip_shot_on) surface_shot(flip_shot);  // before the hash is published: a reader of flip_hash sees the shot
            flip_hash.store(surface_hash() | 1u, std::memory_order_release);  // | 1: never 0 (0 = not yet)
        }
        break;
    case 0x130:  // FLIP_STALL: the pusher waits (pusher_stalled)
        if (flip_get(28) == 2 && fb_start()) {  // O2b: run on, hold the buffer on screen instead
            if (flip_get(24) == flip_get(20)) g_flip_hold.store(fb_start() & 0x7FFFFFFFu, std::memory_order_release), flip_holds++;
            break;
        }
        waiting_for_flip_ = true;
        break;
    case K_NO_OPERATION:
        // a nonzero parameter is a software method: trap to the CPU (pbkit's FIRE_INTERRUPT), the pusher waits
        if (!param) break;
        pg(PG_TRAPPED_ADDR) = (pf(0x1204) & 0x1F) << 20 | (subch & 7) << 16 | (method & 0x1FFC);
        pg(PG_TRAPPED_DATA_LOW) = param;
        pg(PG_NSOURCE) = 1;  // notification
        if (split_ && !(trap_nowait && (param == nowait_trap_param || (param & 0x1F) == nowait_trap_cmd))) {  // the CPU handler may look at what was drawn
            const uint64_t t0 = prof_clock ? prof_clock() : 0;
            const uint32_t backlog = trapprof ? split_backlog() : 0;
            if (trapprof) trap_waiting_.store(true, std::memory_order_relaxed);
            split_wait_idle_unlocked();
            if (trapprof) trap_waiting_.store(false, std::memory_order_relaxed);
            psync_n[PS_TRAP]++;
            if (prof_clock) {
                const uint64_t d = prof_clock() - t0;
                if (trapprof) {  // B3: backlog and wait per trap
                    tp_n++, tp_backlog += backlog;
                    if (backlog > tp_backlog_max) tp_backlog_max = backlog;
                    if (backlog) tp_waited++;
                    const uint64_t q = d * 4 / prof_ticks_per_ms;  // quarter ms
                    int b = 0;
                    while (b < 7 && q >= (1ull << b)) b++;
                    tp_hist[b]++, tp_hist_ticks[b] += d;
                }
                psync_ticks[PS_TRAP] += d;
                if (draining_.load(std::memory_order_relaxed)) trap_dr_n++, trap_dr_ticks += d;
            }
        }
        raise_pgraph(1u << 20);
        break;
    case K_ZSTENCIL_CLEAR: pg(PG_PARAMETER_A) = param; break;
    case K_COLOR_CLEAR: pg(PG_PARAMETER_B) = param; break;
    case K_CLEAR_SURFACE: clear_surface(param); break;
    case 0x17C8:  // CLEAR_REPORT_VALUE
        zpass_count_ = 0;
        if (split_) split_occ_clear();
        else if (hw) hw->occlusion_clear();
        break;
    case 0x17D0: {  // GET_REPORT (z-pass pixel count): timestamp, count, 0 at the report DMA object + offset
        if (hw && !split_) zpass_count_ += hw->occlusion_take();  // the draws the GPU counted (it waits for them, no write-back)
        uint32_t base, limit;
        if (dma_object(kelvin_[0x1A8 >> 2], base, limit)) {
            uint32_t at = base + (param & 0xFFFFFF);
            uint64_t ts = report_time();
            if (split_) { split_report(at, ts); break; }  // the submitter counts and writes it, in order
            ram_w32(at, (uint32_t)ts);
            ram_w32(at + 4, (uint32_t)(ts >> 32));
            ram_w32(at + 8, zpass_count_);
            ram_w32(at + 12, 0);
            ram_written(at, 16);
        }
        break;
    }
    case K_SEMAPHORE_RELEASE: {
        uint32_t base, limit;
        if (dma_object(kelvin_[K_DMA_SEMAPHORE >> 2], base, limit)) {
            if (split_) { split_semaphore(base + kelvin_[K_SEMAPHORE_OFFSET >> 2], param); break; }  // after the draws before it
            ram_w32(base + kelvin_[K_SEMAPHORE_OFFSET >> 2], param);
            ram_written(base + kelvin_[K_SEMAPHORE_OFFSET >> 2], 4);
        }
        break;
    }
    default: render_method(method, param); break;
    }
}

// byte offset of pixel (x, y) in the current surfaces: pitched rows, or swizzled (Morton order, u first) over the
// power-of-two size in SET_SURFACE_FORMAT
uint32_t Nv2a::surf_offset(int x, int y, uint32_t pitch, unsigned bpp) const
{
    uint32_t fmt = kelvin_[K_SURFACE_FORMAT >> 2];
    if (((fmt >> 8) & 0xF) != 2) return (uint32_t)y * pitch + (uint32_t)x * bpp;
    uint32_t w = 1u << ((fmt >> 16) & 0xFF), h = 1u << ((fmt >> 24) & 0xFF), o = 0, bit = 1;
    for (uint32_t m = 1; m < w || m < h; m <<= 1) {
        if (m < w) { if ((uint32_t)x & m) o |= bit; bit <<= 1; }
        if (m < h) { if ((uint32_t)y & m) o |= bit; bit <<= 1; }
    }
    return o * bpp;
}

uint32_t Nv2a::surface_span(uint32_t pitch, unsigned bpp, int y1) const
{
    uint32_t fmt = kelvin_[K_SURFACE_FORMAT >> 2];
    if (((fmt >> 8) & 0xF) == 2) return (1u << ((fmt >> 16) & 0xFF)) * (1u << ((fmt >> 24) & 0xFF)) * bpp;
    return pitch * (uint32_t)(y1 + 1);
}

// a pitched rectangle of one 32-bit value (little-endian), row by row
void Nv2a::fill32(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint32_t v)
{
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    uint32_t w;  // the value in guest byte order, as a host word
    memcpy(&w, b, 4);
    for (int y = y0; y <= y1; y++) {
        uint32_t row = at + (uint32_t)y * pitch + (uint32_t)x0 * 4;
        if (((row & (ram_size - 1)) + (uint32_t)(x1 - x0 + 1) * 4) <= ram_size) {
            uint8_t *d = ram + (row & (ram_size - 1));
            for (int x = x0; x <= x1; x++, d += 4) memcpy(d, &w, 4);
        } else {
            for (int x = x0; x <= x1; x++) ram_w32(row + (uint32_t)(x - x0) * 4, v);
        }
    }
}

void Nv2a::fill32m(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint32_t v, uint32_t m)
{
    uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    uint8_t mb[4] = {(uint8_t)m, (uint8_t)(m >> 8), (uint8_t)(m >> 16), (uint8_t)(m >> 24)};
    uint32_t w, mw;  // value and mask in guest byte order, as host words (the bit operations need no swap)
    memcpy(&w, b, 4);
    memcpy(&mw, mb, 4);
    w &= mw;
    for (int y = y0; y <= y1; y++) {
        uint32_t row = at + (uint32_t)y * pitch + (uint32_t)x0 * 4;
        if (((row & (ram_size - 1)) + (uint32_t)(x1 - x0 + 1) * 4) <= ram_size) {
            uint8_t *d = ram + (row & (ram_size - 1));
            for (int x = x0; x <= x1; x++, d += 4) {
                uint32_t o;
                memcpy(&o, d, 4);
                o = (o & ~mw) | w;
                memcpy(d, &o, 4);
            }
        } else {
            for (int x = x0; x <= x1; x++) {
                uint32_t pa = row + (uint32_t)(x - x0) * 4;
                ram_w32(pa, (ram32(pa) & ~m) | (v & m));
            }
        }
    }
}

void Nv2a::fill16(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint16_t v)
{
    for (int y = y0; y <= y1; y++) {
        uint32_t row = at + (uint32_t)y * pitch + (uint32_t)x0 * 2;
        for (int x = x0; x <= x1; x++) {
            uint32_t pa = (row + (uint32_t)(x - x0) * 2) & (ram_size - 1);
            ram[pa] = (uint8_t)v;
            ram[(pa + 1) & (ram_size - 1)] = (uint8_t)(v >> 8);
        }
    }
}

void Nv2a::apply_zeta_clear()
{
    if (zclear_.empty()) return;
    std::vector<ZetaClear> q;
    q.swap(zclear_);
    for (const ZetaClear &c : q) zeta_fill(c);
}

void Nv2a::zeta_fill(const ZetaClear &c)
{
    zeta_fills++;
    struct T { Nv2a &g; uint64_t t0; ~T() { if (g.prof_clock) g.zeta_fill_ticks += g.prof_clock() - t0; } } timed{*this, prof_clock ? prof_clock() : 0};
    const uint32_t zp = c.pitch, z = c.z, at = c.at, param = c.param, fmt = c.fmt;
    const int x0 = c.x0, x1 = c.x1, y0 = c.y0, y1 = c.y1;
    // surf_offset reads the current surface format: the waiting clear's layout is the one it was made with
    const uint32_t cur = kelvin_[K_SURFACE_FORMAT >> 2];
    kelvin_[K_SURFACE_FORMAT >> 2] = fmt;
    ram_written(at, surface_span(zp, ((fmt >> 4) & 0xF) == 2 ? 4 : 2, y1));
    if (((fmt >> 4) & 0xF) == 2) {  // Z24S8
        uint32_t m = ((param & 1) ? 0xFFFFFF00u : 0) | ((param & 2) ? 0xFFu : 0);
        if (m == 0xFFFFFFFFu && ((fmt >> 8) & 0xF) == 1) fill32(at, zp, x0, x1, y0, y1, z);
        else if (((fmt >> 8) & 0xF) != 2) fill32m(at, zp, x0, x1, y0, y1, z, m);  // linear, masked: by rows
        else
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++) {
                    uint32_t pa = at + surf_offset(x, y, zp, 4);
                    ram_w32(pa, (ram32(pa) & ~m) | (z & m));
                }
    } else if ((param & 1) && ((fmt >> 8) & 0xF) != 2) {  // Z16, linear
        fill16(at, zp, x0, x1, y0, y1, (uint16_t)z);
    } else if (param & 1) {  // Z16, swizzled
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                uint32_t pa = (at + surf_offset(x, y, zp, 2)) & (ram_size - 1);
                ram[pa] = (uint8_t)z;
                ram[pa + 1] = (uint8_t)(z >> 8);
            }
    }
    kelvin_[K_SURFACE_FORMAT >> 2] = cur;
}

void Nv2a::clear_surface(uint32_t param)
{
    if (hw && (param & 3)) {
        if (split_) split_clear_zeta(kelvin_[K_ZSTENCIL_CLEAR >> 2], param & 1, param & 2);
        else hw->clear_zeta(*this, kelvin_[K_ZSTENCIL_CLEAR >> 2], param & 1, param & 2);
    }
    uint32_t fmt = kelvin_[K_SURFACE_FORMAT >> 2], pitch = kelvin_[K_SURFACE_PITCH >> 2];
    uint32_t ch = kelvin_[K_CLIP_H >> 2], cv = kelvin_[K_CLIP_V >> 2];
    uint32_t rh = kelvin_[K_CLEAR_RECT_H >> 2], rv = kelvin_[K_CLEAR_RECT_V >> 2];
    // clear rectangle (inclusive) intersected with the surface clip
    unsigned aa = (fmt >> 12) & 0xF;  // anti-aliased surfaces: the rectangles scale onto the supersampled surface
    int sx = aa ? 2 : 1, sy = aa == 2 ? 2 : 1;
    int x0 = (rh & 0xFFFF) * sx, x1 = ((int)(rh >> 16) + 1) * sx - 1, y0 = (rv & 0xFFFF) * sy, y1 = ((int)(rv >> 16) + 1) * sy - 1;
    int cx0 = (ch & 0xFFFF) * sx, cx1 = cx0 + (int)(ch >> 16) * sx - 1, cy0 = (cv & 0xFFFF) * sy, cy1 = cy0 + (int)(cv >> 16) * sy - 1;
    if (x0 < cx0) x0 = cx0;
    if (y0 < cy0) y0 = cy0;
    if (x1 > cx1) x1 = cx1;
    if (y1 > cy1) y1 = cy1;
    if (x0 > x1 || y0 > y1) return;
    uint32_t base, limit;
    // colour: on the GPU when the backend renders this surface (no write-back and reload); else on the CPU, after
    // the backend's results are back in guest RAM. The zeta surface in guest RAM is the software renderer's (the
    // backend keeps its own depth buffer), so it is cleared here either way.
    bool color_done = !(param & 0xF0) || !(fmt & 0xF);
    if (!color_done && hw && !aa) {
        uint32_t c = kelvin_[K_COLOR_CLEAR >> 2];
        switch (fmt & 0xF) {
        case 0x4: c &= 0x00FFFFFFu; break;
        case 0x5: c |= 0xFF000000u; break;
        }
        uint32_t m = ((param & 0x10) ? 0x00FF0000u : 0) | ((param & 0x20) ? 0x0000FF00u : 0) |
                     ((param & 0x40) ? 0x000000FFu : 0) | ((param & 0x80) ? 0xFF000000u : 0);
        const uint64_t h0 = prof_clock ? prof_clock() : 0;
        color_done = split_ ? backend_clear_ok() && split_clear_color(x0, y0, x1, y1, c, m) : hw->clear_color(*this, x0, y0, x1, y1, c, m);
        if (prof_clock) hw_clear_ticks += prof_clock() - h0;
        if (color_done) hw_clears++;
    }
    if (!color_done) {
        sw_clears++;
        sw_clear_fmt = fmt, sw_clear_param = param;
        if (split_ && (param & 0xF0) && (fmt & 0xF)) {
            // on the submitter, in order: after the draws queued before it (they may sample this surface), and with a
            // write-back first only when it overlaps a rendered target; the parser goes on (2 a frame in one game)
            split_clear_cpu(param, x0, y0, x1, y1);
            color_done = true;
        } else {
            hw_sync_if_pending(PS_SWCLEAR);  // the CPU writes the colour surface below
        }
    }
    if ((param & 3) && ((fmt >> 4) & 0xF) && dma_object(kelvin_[K_DMA_ZETA >> 2], base, limit)) {
        ZetaClear c;
        c.on = true;
        c.at = base + kelvin_[K_ZETA_OFFSET >> 2], c.pitch = pitch >> 16, c.fmt = fmt, c.z = kelvin_[K_ZSTENCIL_CLEAR >> 2];
        c.param = param & 3, c.x0 = x0, c.x1 = x1, c.y0 = y0, c.y1 = y1;
        if (!hw) zeta_fill(c);
        else {
            for (size_t i = 0; i < zclear_.size();) {
                const ZetaClear &o = zclear_[i];
                const bool covered = o.at == c.at && o.pitch == c.pitch && o.fmt == c.fmt && (o.param & ~c.param) == 0 &&
                                     c.x0 <= o.x0 && c.y0 <= o.y0 && c.x1 >= o.x1 && c.y1 >= o.y1;
                if (covered) zclear_.erase(zclear_.begin() + i);
                else i++;
            }
            if (zclear_.size() >= 4) {  // the oldest reaches guest RAM
                const ZetaClear o = zclear_.front();
                zclear_.erase(zclear_.begin());
                zeta_fill(o);
            }
            zclear_.push_back(c);
            zeta_deferred++;
        }
    }
    if (!color_done) color_fill(param, x0, y0, x1, y1, nullptr);
}

// the bound colour surface: where it is in RAM (false: none bound)
bool Nv2a::surface_at(uint32_t &at, uint32_t &fmt, uint32_t &pitch, uint32_t &w, uint32_t &h)
{
    fmt = kelvin_[K_SURFACE_FORMAT >> 2], pitch = kelvin_[K_SURFACE_PITCH >> 2] & 0xFFFF;
    const uint32_t cv = kelvin_[K_CLIP_V >> 2], ch = kelvin_[K_CLIP_H >> 2];
    h = (cv & 0xFFFF) + (cv >> 16), w = (ch & 0xFFFF) + (ch >> 16);
    uint32_t base, limit;
    if (!(fmt & 0xF) || !pitch || !h || !dma_object(kelvin_[K_DMA_COLOR >> 2], base, limit)) return false;
    at = (base + kelvin_[K_COLOR_OFFSET >> 2]) & (ram_size - 1);
    return true;
}

uint32_t Nv2a::surface_hash()
{
    uint32_t at, fmt, pitch, w, h;
    if (!surface_at(at, fmt, pitch, w, h)) return 0;
    return surface_fnv(ram + at, shot_span(at, pitch, h, ram_size));
}

void Nv2a::surface_shot(FrameShot &s)
{
    uint32_t at, fmt, pitch, w, h;
    if (!surface_at(at, fmt, pitch, w, h)) return;
    // the clip width can exceed what one row holds (a pitch smaller than the clip): the shot keeps the rows' bytes
    w = std::min(w, pitch / std::max(1u, color_bpp(fmt & 0xF)));
    take_frame_shot(s, ram, ram_size, at, fmt & 0xF, pitch, w, h);
}

void Nv2a::color_fill(uint32_t param, int x0, int y0, int x1, int y1, Nv2aBackend *sync_hw)
{
    const uint32_t fmt = kelvin_[K_SURFACE_FORMAT >> 2], pitch = kelvin_[K_SURFACE_PITCH >> 2];
    uint32_t base, limit;
    if ((param & 0xF0) && (fmt & 0xF) && dma_object(kelvin_[K_DMA_COLOR >> 2], base, limit)) {
        uint32_t cp = pitch & 0xFFFF, c = kelvin_[K_COLOR_CLEAR >> 2], bpp = color_bpp(fmt & 0xF);
        switch (fmt & 0xF) {  // the X formats' padding: Z = zero, O = one
        case 0x4: c &= 0x00FFFFFFu; break;
        case 0x5: c |= 0xFF000000u; break;
        case 0x6: c &= 0x7FFFFFFFu; break;
        case 0x7: c |= 0x80000000u; break;
        case 0x1: c &= ~0x8000u; break;
        case 0x2: c |= 0x8000u; break;
        }
        // the A8R8G8B8 clear value converted to the narrower formats (top bits of each channel)
        uint32_t r8 = (c >> 16) & 0xFF, g8 = (c >> 8) & 0xFF, b8 = c & 0xFF, c16;
        switch (fmt & 0xF) {
        case 0x9: c16 = b8; break;           // B8
        case 0xA: c16 = g8 << 8 | b8; break; // G8B8
        default: c16 = c & 0xFFFF; break;    // 16-bit formats: the raw low half of the clear value
        }
        (void)r8;
        uint32_t at = base + kelvin_[K_COLOR_OFFSET >> 2];
        const uint32_t span = surface_span(cp, bpp, y1);
        const uint32_t lo = at & (ram_size - 1);
        // the whole surface in R5G6B5 over a swizzled R5G6B5 target's memory: cleared on its tiled copy instead
        // (16-bit fills write every byte whatever the mask, as below)
        if (sync_hw && (fmt & 0xF) == 0x3 && x0 == 0 && y0 == 0 && (uint32_t)(x1 + 1) * 2 == cp &&
            sync_hw->clear_whole16(lo, lo + span, c16))
            return;
        if (sync_hw && sync_hw->pending() && sync_hw->target_overlap(at & (ram_size - 1), (at & (ram_size - 1)) + span))
            sync_hw->sync();  // the backend's pixels there reach RAM first (the fill lands on top)
        ram_written(at, span);
        uint32_t m = ((param & 0x10) ? 0x00FF0000u : 0) | ((param & 0x20) ? 0x0000FF00u : 0) |
                     ((param & 0x40) ? 0x000000FFu : 0) | ((param & 0x80) ? 0xFF000000u : 0);
        if (bpp == 4 && m == 0xFFFFFFFFu && ((fmt >> 8) & 0xF) == 1) fill32(at, cp, x0, x1, y0, y1, c);
        else
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                uint32_t pa = (at + surf_offset(x, y, cp, bpp)) & (ram_size - 1);
                if (bpp == 4) ram_w32(pa, (ram32(pa) & ~m) | (c & m));
                else for (unsigned b = 0; b < bpp; b++) ram[pa + b] = (uint8_t)(c16 >> (8 * b));
            }
    }
}

}  // namespace olive
