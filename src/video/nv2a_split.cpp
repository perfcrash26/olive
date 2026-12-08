// B1 (architecture review 2): the hardware backend on its own thread (the submitter, which owns GX2), fed by the
// parser (the GPU thread: pusher, methods, state) through a single-producer / single-consumer ring of records in
// stream order. See nv2a.h ("B1") and scratch/xbox-gpu-split-design.md.
#include "video/nv2a.h"
#include "video/wait_probe.h"
#include "common/fastcopy.h"

#include <stdio.h>
#include <algorithm>
#include <string.h>

namespace olive {

enum : uint32_t {
    R_PAD,           // skip to the ring's start
    R_STATE,         // n, then n (flat index, value) pairs
    R_DRAW_ARRAYS,   // prim, n, smallest / largest index, n indices
    R_DRAW_PROGRAM,  // prim, n, n x 64 floats
    R_DRAW_TRIS,     // n vertices (Nv2aVtx words)
    R_CLEAR_ZETA,    // zstencil, depth, stencil
    R_CLEAR_COLOR,   // x0, y0, x1, y1, c, m
    R_OCC_CLEAR,     //
    R_REPORT,        // address, timestamp low, high
    R_SEMAPHORE,     // address, value
    R_KICK,          //
    R_SYNC,          //
    R_VBLANK,        // vblank number low, high
    R_CLEAR_CPU,     // param, x0, y0, x1, y1: a CPU colour clear (color_fill) on the shadow
};

struct Nv2a::Split {
    Nv2a *shadow = nullptr;
    std::vector<uint32_t> buf;
    uint32_t size = 0;                                // words, a power of two
    std::atomic<uint32_t> head{0}, tail{0};           // free-running word positions
    std::atomic<uint32_t> pushed{0}, done{0};         // records
    std::atomic<bool> c_sleep{false}, p_sleep{false}, running{false};
    std::atomic<int> w_sleep{0};  // waiters in split_wait_done (the emulator's drain and the parser's frame bound: a count)
    std::mutex mx;
    std::condition_variable cv_c, cv_p, cv_w;
    std::mutex pmx;  // producers: the parser, and CPU-side syncs (save states, gates) while it stepped aside
    uint32_t rec_at = 0, rec_len = 0;                 // the record being written
    uint32_t last_vblank_seq = 0;                     // the record count when the previous vblank was queued
    std::atomic<uint32_t> last_completion_seq{0};     // the record count after the last report / semaphore / sync
    std::atomic<uint32_t> swake_t{0}, wdone_t{0};      // F4: stamps of the last submitter wake / waiter notify
};

uint32_t *Nv2a::state_word(uint32_t i)
{
    if (i < SW_VP) return &kelvin_[i];
    if (i < SW_VC) return &vp_[(i - SW_VP) >> 2][(i - SW_VP) & 3];
    if (i < SW_IA) return &vc_[(i - SW_VC) >> 2][(i - SW_VC) & 3];
    return (uint32_t *)&inline_attr_[(i - SW_IA) >> 2][(i - SW_IA) & 3];
}

void Nv2a::split_enable(Nv2a &shadow, uint32_t ring_words)
{
    split_ = new Split;
    split_->shadow = &shadow;
    split_->size = ring_words;
    split_->buf.assign(ring_words, 0);
    shadow.ramin_src = this;
    shadow.ram = ram, shadow.ram_size = ram_size, shadow.ram_watch = ram_watch, shadow.hw = hw;
    shadow.fast_decode = fast_decode, shadow.dxt_fast = dxt_fast;
    // the shadow starts as a copy of the current state
    memcpy(shadow.kelvin_, kelvin_, sizeof kelvin_);
    memcpy(shadow.vp_, vp_, sizeof vp_);
    memcpy(shadow.vc_, vc_, sizeof vc_);
    memcpy(shadow.inline_attr_, inline_attr_, sizeof inline_attr_);
    shadow.vc_wrote_all();
    shadow.vp_gen_++;
    ssent_.resize(SW_N);
    for (uint32_t i = 0; i < SW_N; i++) ssent_[i] = *state_word(i);  // what the shadow holds
}

// parser side ----------------------------------------------------------------------------------------------------
static inline uint32_t hdr(uint32_t type, uint32_t len) { return type | len << 8; }

// reserve `words` payload words (+ the header) contiguously; blocks while the ring is full
static uint32_t *ring_reserve(Nv2a::Split &s, uint32_t len, uint64_t &full_waits)
{
    for (;;) {
        const uint32_t h = s.head.load(std::memory_order_relaxed), t = s.tail.load(std::memory_order_acquire);
        const uint32_t pos = h & (s.size - 1), pad = pos + len > s.size ? s.size - pos : 0;
        if (s.size - (h - t) >= pad + len) {
            if (pad) {  // the record does not fit before the end: a pad record to the start
                s.buf[pos] = hdr(R_PAD, pad);
                s.head.store(h + pad, std::memory_order_release);
            }
            s.rec_at = (h + pad) & (s.size - 1), s.rec_len = len;
            return &s.buf[s.rec_at];
        }
        full_waits++;
        std::unique_lock<std::mutex> lk(s.mx);
        s.p_sleep.store(true);
        // untimed waits only: wut's timed condition waits (an alarm callback) corrupted memory in Cemu
        if (s.size - (s.head.load() - s.tail.load()) < pad + len) s.cv_p.wait(lk);
        s.p_sleep.store(false);
    }
}

static void ring_commit(Nv2a::Split &s, uint64_t &records, uint64_t (*clk)());

uint32_t *Nv2a::split_rec(uint32_t type, uint32_t words)
{
    Split &s = *split_;
    s.pmx.lock();  // until split_commit
    if (sdirty_any_ && dirty_fast) {  // D5b: as below, zero words skipped, popcount / ctz inline (no libgcc calls)
        uint32_t n = 0;
        for (uint32_t w = 0; w < (SW_N + 31) / 32; w++) {
            uint32_t x = sdirty_[w];
            if (!x) continue;
            x = x - ((x >> 1) & 0x55555555u);
            x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
            n += (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
        }
        split_dirty_marked += n;
        uint32_t *r = ring_reserve(s, 2 + 2 * n, split_full_waits);
        uint32_t k = 2;
        for (uint32_t w = 0; w < (SW_N + 31) / 32; w++) {
            uint32_t bits = sdirty_[w];
            if (!bits) continue;
            sdirty_[w] = 0;
            for (; bits; bits &= bits - 1) {
                const uint32_t i = w * 32 + (31 - __builtin_clz(bits & (0u - bits))), v = *state_word(i);
                if (v == ssent_[i]) continue;
                ssent_[i] = v;
                r[k++] = i, r[k++] = v;
            }
        }
        sdirty_any_ = false;
        if (k > 2) {
            r[0] = hdr(R_STATE, k), r[1] = (k - 2) / 2;
            s.rec_len = k;
            split_state_words += (k - 2) / 2;
            ring_commit(s, split_records, prof_clock);
        }
    } else if (sdirty_any_) {  // the state written since the last record goes first
        uint32_t n = 0;
        for (uint32_t w = 0; w < (SW_N + 31) / 32; w++) n += __builtin_popcount(sdirty_[w]);
        split_dirty_marked += n;
        uint32_t *r = ring_reserve(s, 2 + 2 * n, split_full_waits);  // room for all; only changed values go (audit P2)
        uint32_t k = 2;
        for (uint32_t w = 0; w < (SW_N + 31) / 32; w++)
            for (uint32_t bits = sdirty_[w]; bits; bits &= bits - 1) {
                const uint32_t i = w * 32 + __builtin_ctz(bits), v = *state_word(i);
                if (v == ssent_[i]) continue;  // rewritten with the same value: the shadow has it
                ssent_[i] = v;
                r[k++] = i, r[k++] = v;
            }
        memset(sdirty_, 0, sizeof sdirty_);
        sdirty_any_ = false;
        if (k > 2) {
            r[0] = hdr(R_STATE, k), r[1] = (k - 2) / 2;
            s.rec_len = k;
            split_state_words += (k - 2) / 2;
            ring_commit(s, split_records, prof_clock);
        }
    }
    uint32_t *r = ring_reserve(s, 1 + words, split_full_waits);
    r[0] = hdr(type, 1 + words);
    return r + 1;
}

static void ring_commit(Nv2a::Split &s, uint64_t &records, uint64_t (*clk)())
{
    records++;
    s.pushed.fetch_add(1);
    s.head.store(s.head.load(std::memory_order_relaxed) + s.rec_len, std::memory_order_seq_cst);
    if (s.c_sleep.load(std::memory_order_seq_cst)) {
        if (clk) { uint32_t z = 0; s.swake_t.compare_exchange_strong(z, (uint32_t)clk() | 1); }
        std::lock_guard<std::mutex> lk(s.mx);
        s.cv_c.notify_one();
    }
}

void Nv2a::split_commit()
{
    ring_commit(*split_, split_records, prof_clock);
    split_->pmx.unlock();
}

void Nv2a::split_simple(uint32_t type, std::initializer_list<uint32_t> args)
{
    uint32_t *r = split_rec(type, (uint32_t)args.size());
    for (uint32_t v : args) *r++ = v;
    split_commit();
}

bool Nv2a::split_draw_arrays(const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax)
{
    if (n + 5 > split_->size / 2) { split_too_big++; return false; }  // not taken: the parser's CPU path draws it
    uint32_t *r = split_rec(R_DRAW_ARRAYS, 4 + (uint32_t)n);
    r[0] = prim, r[1] = (uint32_t)n, r[2] = imin, r[3] = imax;
    olive::fast_copy(r + 4, idx, n * 4);
    split_commit();
    return true;
}

bool Nv2a::split_draw_program(const float *in, size_t n, unsigned prim)
{
    if (n * 64 + 3 > split_->size / 2) { split_too_big++; return false; }  // not taken: the CPU transform draws it
    uint32_t *r = split_rec(R_DRAW_PROGRAM, 2 + (uint32_t)n * 64);
    r[0] = prim, r[1] = (uint32_t)n;
    olive::fast_copy(r + 2, in, n * 64 * 4);
    split_prog_recs++, split_prog_verts += n, split_prog_inputs += n * (uint64_t)__builtin_popcount(prog_inputs_);
    split_commit();
    return true;
}

// in records of whole triangles that fit the ring (audit C3: never dropped)
bool Nv2a::split_draw_tris(const std::vector<Nv2aVtx> &tris)
{
    static_assert(sizeof(Nv2aVtx) % 4 == 0, "");
    const uint32_t vw = sizeof(Nv2aVtx) / 4, total = (uint32_t)tris.size();
    const uint32_t chunk = (split_->size / 4 / vw) / 3 * 3;
    if ((size_t)total * vw + 2 > split_->size / 4) split_too_big++;  // counted (chunked)
    for (uint32_t at = 0; at < total; at += chunk) {
        const uint32_t n = std::min(chunk, total - at);
        uint32_t *r = split_rec(R_DRAW_TRIS, 1 + n * vw);
        r[0] = n;
        olive::fast_copy(r + 1, tris.data() + at, (size_t)n * sizeof(Nv2aVtx));
        split_commit();
    }
    return true;
}

bool Nv2a::split_busy() const
{
    return split_ && split_->done.load(std::memory_order_acquire) != split_->pushed.load(std::memory_order_acquire);
}

uint32_t Nv2a::split_backlog() const
{
    return split_ ? split_->pushed.load(std::memory_order_acquire) - split_->done.load(std::memory_order_acquire) : 0;
}

void Nv2a::split_wait_idle() { if (split_) split_wait_done(split_->pushed.load()); }

// until `want` records have run (or no submitter runs)
void Nv2a::split_wait_done(uint32_t want, bool from_parser)
{
    if (!split_) return;
    Split &s = *split_;
    if (s.done.load(std::memory_order_acquire) == want) return;
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    split_waits++;
    while ((int32_t)(s.done.load(std::memory_order_acquire) - want) < 0) {
        if (!s.running.load()) break;  // no submitter (parked / stopped): nothing would run them
        std::unique_lock<std::mutex> lk(s.mx);
        s.w_sleep.fetch_add(1);
        if ((int32_t)(s.done.load() - want) < 0 && s.running.load()) {
            s.cv_w.wait(lk);
            if (prof_clock) {  // F4: notify -> this waiter running
                const uint32_t t = s.wdone_t.load(std::memory_order_relaxed), now = (uint32_t)prof_clock();
                if (t && now - t < 0x80000000u) lat_wwake_ticks += now - t, lat_wwake_n++;
            }
        }
        s.w_sleep.fetch_sub(1);
    }
    if (prof_clock) {
        const uint64_t d = prof_clock() - t0;
        split_wait_ticks += d;
        if (from_parser && draining_.load(std::memory_order_relaxed)) lat_pdr_ticks += d, lat_pdr_n++;
    }
}

// waits from inside the pusher drop mx_ meanwhile (audit H2): CPU accesses go on, the submitter never needs it
void Nv2a::split_wait_unlocked(uint32_t want)
{
    if (threaded && parser_in_pusher_) {
        mx_.unlock();
        pstage(6);
        split_wait_done(want, true);
        mx_.lock();
        pstage(4);
    } else split_wait_done(want, true);
}

void Nv2a::split_sync()
{
    split_simple(R_SYNC, {});
    split_->last_completion_seq.store(split_->pushed.load());
    wait_probe().queued(split_->pushed.load(), WaitProbe::K_SYNC);
    split_wait_unlocked(split_->pushed.load());
}

bool Nv2a::split_completions_pending() const
{
    return split_ && (int32_t)(split_->done.load(std::memory_order_acquire) - split_->last_completion_seq.load()) < 0;
}

void Nv2a::split_wait_idle_unlocked() { if (split_) split_wait_unlocked(split_->pushed.load()); }

void Nv2a::split_wait_completions() { if (split_) split_wait_done(split_->last_completion_seq.load()); }

// submitter side -------------------------------------------------------------------------------------------------
void Nv2a::split_submit_loop(volatile bool &stop)
{
    Split &s = *split_;
    Nv2a &S = *s.shadow;
    s.running.store(true);
    uint64_t busy0 = prof_clock ? prof_clock() : 0;
    for (;;) {
        const uint32_t t = s.tail.load(std::memory_order_relaxed);
        if (s.head.load(std::memory_order_acquire) == t) {  // empty
            // stop (a foreground release or quit): park as soon as nothing is queued, whether or not the parser has stopped
            // yet (console mvc2b4: the parser took > 2 s to stop, ProcUI went on and the late park froze the console).
            // What the parser queues later waits in the ring until graphics are back
            if (stop) break;
            if (prof_clock) split_sub_busy_ticks += prof_clock() - busy0;
            std::unique_lock<std::mutex> lk(s.mx);
            s.c_sleep.store(true, std::memory_order_seq_cst);
            // wait, never spin, also while stopping (until the parser ends: its split_wake): a spinning submitter at
            // priority 16 can starve core-0 system work a foreground release needs
            if (s.head.load(std::memory_order_seq_cst) == t && !stop) s.cv_c.wait(lk);
            s.c_sleep.store(false);
            lk.unlock();
            if (prof_clock) {
                busy0 = prof_clock();
                const uint32_t w = s.swake_t.exchange(0);
                if (w && (uint32_t)busy0 - w < 0x80000000u) lat_swake_ticks += (uint32_t)busy0 - w, lat_swake_n++;
            }
            continue;
        }
        const uint32_t *r = &s.buf[t & (s.size - 1)];
        const uint32_t len = r[0] >> 8;
        if ((r[0] & 0xFF) != R_PAD) {
            split_exec_type = r[0] & 0xFF;  // diagnosis (PARK line)
            S.ram_watch = ram_watch, S.fast_decode = fast_decode, S.dxt_fast = dxt_fast;  // configuration set after split_enable (the JIT watch)
            S.gceil_nodraw = gceil_nodraw;  // G ceiling marker (set after split_enable)
            const bool dr = prof_clock && draining_.load(std::memory_order_relaxed);
            const bool tw = prof_clock && trapprof && trap_waiting_.load(std::memory_order_relaxed);
            uint64_t e0 = 0, w0 = 0;
            if (dr || tw) e0 = prof_clock(), w0 = S.hw ? S.hw->gpu_wait_ticks() : 0;
            if (!stop) S.split_exec(r);
            else S.split_exec_stopping(r);  // a foreground release: no GX2 work but the park (audit H1)
            if ((r[0] & 0xFF) == R_VBLANK && on_gpu_vblank && !stop) {  // present on this thread (GX2's); none once stopping
                gpu_vblank_no = (uint64_t)r[2] << 32 | r[1];
                on_gpu_vblank();
            }
            if (dr) {  // the emulator thread is draining meanwhile (DRAINSUB)
                const unsigned ty = r[0] & 15;
                sub_dr_ticks[ty] += prof_clock() - e0, sub_dr_n[ty]++;
                if (S.hw) sub_dr_gpuwait_ticks += S.hw->gpu_wait_ticks() - w0;
            }
            if (tw) {  // the parser waits at a signal trap meanwhile (marker trapprof)
                const unsigned ty = r[0] & 15;
                sub_tw_ticks[ty] += prof_clock() - e0, sub_tw_n[ty]++;
                if (S.hw) sub_tw_gpuwait_ticks += S.hw->gpu_wait_ticks() - w0;
            }
            wait_probe().executed(s.done.fetch_add(1) + 1);  // seq_cst: split_wait_idle's sleep flag
            split_exec_type = 0xFF;
        }
        s.tail.store(t + len, std::memory_order_seq_cst);
        if (s.p_sleep.load() || s.w_sleep.load() > 0) {
            if (prof_clock) s.wdone_t.store((uint32_t)prof_clock() | 1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(s.mx);
            s.cv_p.notify_one();
            s.cv_w.notify_all();
        }
    }
    if (prof_clock) split_sub_busy_ticks += prof_clock() - busy0;
    s.running.store(false);
    split_wake();  // waiters see the submitter gone
}

// while stopping for a park: the state and the guest-visible RAM writes only (a real release may suspend GX2 while
// its callbacks run; the old single GPU thread parked at the next word, so it never called GX2 meanwhile). Draws,
// clears, syncs and presents queued before the release are dropped (at most a frame of picture)
void Nv2a::split_exec_stopping(const uint32_t *r)
{
    switch (r[0] & 0xFF) {
    case R_STATE: split_exec(r); break;
    case R_OCC_CLEAR: zpass_count_ = 0; break;
    case R_REPORT:  // the count so far (no GPU query wait)
        ram_w32(r[1], r[2]);
        ram_w32(r[1] + 4, r[3]);
        ram_w32(r[1] + 8, zpass_count_);
        ram_w32(r[1] + 12, 0);
        ram_written(r[1], 16);
        break;
    case R_SEMAPHORE: split_exec(r); break;
    case R_CLEAR_CPU: color_fill(r[1], (int)r[2], (int)r[3], (int)r[4], (int)r[5], nullptr); break;  // no GX2 while parked
    default: split_dropped++; break;
    }
}

// one record on the shadow (this object), its backend on the submitter's thread
void Nv2a::split_exec(const uint32_t *r)
{
    Nv2aHw *H = hw;
    switch (r[0] & 0xFF) {
    case R_STATE: {
        const uint32_t n = r[1];
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t i = r[2 + 2 * k];
            *state_word(i) = r[3 + 2 * k];
            if (i >= SW_VC && i < SW_IA) vc_wrote((i - SW_VC) >> 2);
            else if (i >= SW_VP && i < SW_VC) vp_gen_++;
        }
        break;
    }
    case R_DRAW_ARRAYS:
        if (gceil_nodraw) break;
        if (!H->draw_arrays(*this, r + 5, r[2], r[1], r[3], r[4])) split_late_refusals++, split_late_by[r[0] & 0xF]++;
        break;
    case R_DRAW_PROGRAM:
        if (gceil_nodraw) break;
        if (!H->draw_program(*this, (const float *)(r + 3), r[2], r[1])) split_late_refusals++, split_late_by[r[0] & 0xF]++;
        break;
    case R_DRAW_TRIS:
        if (gceil_nodraw) break;
        split_tris_.resize(r[1]);
        olive::fast_copy(split_tris_.data(), r + 2, (size_t)r[1] * sizeof(Nv2aVtx));
        if (!H->draw(*this, split_tris_)) split_late_refusals++, split_late_by[r[0] & 0xF]++;
        break;
    case R_CLEAR_ZETA: H->clear_zeta(*this, r[1], r[2] != 0, r[3] != 0); break;
    case R_CLEAR_COLOR:
        if (!H->clear_color(*this, (int)r[1], (int)r[2], (int)r[3], (int)r[4], r[5], r[6])) split_late_refusals++, split_late_by[r[0] & 0xF]++;
        break;
    case R_OCC_CLEAR: zpass_count_ = 0; H->occlusion_clear(); break;
    case R_REPORT: {
        zpass_count_ += H->occlusion_take();
        const uint32_t at = r[1];
        ram_w32(at, r[2]);
        ram_w32(at + 4, r[3]);
        ram_w32(at + 8, zpass_count_);
        ram_w32(at + 12, 0);
        ram_written(at, 16);
        break;
    }
    case R_SEMAPHORE:
        ram_w32(r[1], r[2]);
        ram_written(r[1], 4);
        break;
    case R_KICK: if (H->pending()) H->kick(); break;
    case R_SYNC: if (H->pending()) H->sync(); break;
    case R_VBLANK: if (H->pending()) H->sync(); break;  // the frame's drawing reaches guest RAM (present: the caller)
    case R_CLEAR_CPU: color_fill(r[1], (int)r[2], (int)r[3], (int)r[4], (int)r[5], H); break;
    default: break;
    }
}

}  // namespace olive

namespace olive {

void Nv2a::split_occ_clear() { split_simple(R_OCC_CLEAR, {}); }
void Nv2a::split_report(uint32_t at, uint64_t ts)
{
    split_simple(R_REPORT, {at, (uint32_t)ts, (uint32_t)(ts >> 32)});
    split_->last_completion_seq.store(split_->pushed.load());
    wait_probe().queued(split_->pushed.load(), WaitProbe::K_REPORT);
}
void Nv2a::split_semaphore(uint32_t pa, uint32_t v)
{
    split_simple(R_SEMAPHORE, {pa, v});
    split_->last_completion_seq.store(split_->pushed.load());
    wait_probe().queued(split_->pushed.load(), WaitProbe::K_SEMAPHORE);
}
void Nv2a::split_clear_zeta(uint32_t zs, bool depth, bool stencil) { split_simple(R_CLEAR_ZETA, {zs, depth, stencil}); }
void Nv2a::split_clear_cpu(uint32_t param, int x0, int y0, int x1, int y1)
{
    split_simple(R_CLEAR_CPU, {param, (uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1});
    split_->last_completion_seq.store(split_->pushed.load());  // guest-visible RAM writes: idle drains wait for it
    wait_probe().queued(split_->pushed.load(), WaitProbe::K_CLEAR);
}
bool Nv2a::split_clear_color(int x0, int y0, int x1, int y1, uint32_t c, uint32_t m)
{
    split_simple(R_CLEAR_COLOR, {(uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1, c, m});
    return true;  // the submitter counts a refusal (none seen in the console data)
}
void Nv2a::split_kick() { split_simple(R_KICK, {}); }
// at most one frame in flight: the parser waits here until the submitter finished the previous vblank (its draws,
// write-back and present); without the bound the parser ran seconds ahead (drains waited for all of it, and a
// foreground release could not park in time)
uint32_t Nv2a::split_vblank(uint64_t number)
{
    split_simple(R_VBLANK, {(uint32_t)number, (uint32_t)(number >> 32)});
    const uint32_t prev = split_->last_vblank_seq;
    split_->last_vblank_seq = split_->pushed.load();
    return prev;  // the caller waits for it (split_wait_done) without the lock
}
void Nv2a::split_wake()
{
    if (!split_) return;
    std::lock_guard<std::mutex> lk(split_->mx);
    split_->cv_c.notify_all(), split_->cv_p.notify_all(), split_->cv_w.notify_all();
}

void Nv2a::split_resync()
{
    if (!split_) return;
    for (uint32_t i = 0; i < SW_N; i++) ssent_[i] = ~*state_word(i), sdirty(i);  // every word sent again
}

}  // namespace olive

namespace olive {

// the PARK diagnosis line: where the submitter is, how much is queued, whether the parser still runs
int Nv2a::split_debug(char *b, size_t n) const
{
    if (!split_) return snprintf(b, n, "no split");
    const Split &s = *split_;
    return snprintf(b, n, "submitter %s, record %u, queued %u words / %u records, parser %s at stage %d, CPU accesses waiting %d, waiters %d",
                    s.running.load() ? "running" : "stopped", (unsigned)split_exec_type,
                    (unsigned)(s.head.load() - s.tail.load()), (unsigned)(s.pushed.load() - s.done.load()),
                    __atomic_load_n(&running_, __ATOMIC_ACQUIRE) ? "running" : "stopped", (int)parser_stage_, cpu_wants_.load(), s.w_sleep.load());
}

}  // namespace olive
