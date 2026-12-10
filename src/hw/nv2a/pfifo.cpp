// NV2A PFIFO: the DMA pusher (reads the push buffer: method headers, jumps, calls) and the puller (routes each
// method to its object: kelvin words kept and dispatched to PGRAPH, the fast vertex-data path) (nv2a.h)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include "common/ledger.h"
#include "common/log.h"
#include "hw/nv2a/nv2a_regs.h"

namespace olive {

// ---------------------------------------------------------------- instance memory (RAMHT, DMA objects), guest RAM
uint32_t Nv2a::ramin32(uint32_t a) const
{
    a &= 0xFFFFC;
    const std::vector<uint8_t> &ramin_ = ramin_src ? ramin_src->ramin_ : this->ramin_;  // a shadow: the parser's
    return ramin_[a] | ramin_[a + 1] << 8 | ramin_[a + 2] << 16 | (uint32_t)ramin_[a + 3] << 24;
}

uint32_t Nv2a::ram32(uint32_t pa) const
{
    pa &= (ram_size - 1) & ~3u;
    uint32_t v;
    memcpy(&v, ram + pa, 4);  // one load (lwbrx on the Wii U): the pusher reads every command word through here
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

bool Nv2a::dma_object(uint32_t instance, uint32_t &addr, uint32_t &limit) const
{
    uint32_t flags = ramin32(instance), lim = ramin32(instance + 4), frame = ramin32(instance + 8);
    addr = ((frame & 0xFFFFF000u) | (flags >> 20)) & 0x07FFFFFFu;
    limit = lim;
    return (flags & 0xFFF) != 0;
}

// ---------------------------------------------------------------- the pusher
// a run of vertex-program / constant words (a game sent its program again with nearly every draw: ~45,000
// of its ~63,000 methods a frame): stored here, the same effects as pull -> pgraph_method ->
// kelvin_method -> render_method word by word, without the calls. D5b: bookkeeping once a run; unchanged
// words leave no dirty marks
void Nv2a::push_xform_run(uint32_t &state, uint32_t &get, uint32_t &put, uint32_t word, uint32_t next, unsigned count,
                          uint32_t base, uint32_t limit)
{
    const uint64_t f0 = prof_clock ? prof_clock() : 0;
    uint32_t method = state & 0x1FFC;
    const bool inc = !(state & 1);
    unsigned n = 0;
    const uint32_t mp = mark_put_.load(std::memory_order_relaxed);
    uint32_t g = get, w = word, nx = next;
    bool hit = false;
    for (;;) {
        xform_word_fast(method, w);
        if (method_hist) method_hist_calls[method >> 2]++;
        n++;
        if (inc) method = (method + 4) & 0x1FFC;
        count--;
        g = nx;
        if (g == mp) hit = true;
        if (!count || method < 0xB00 || method >= 0xC00) break;
        if (g == put && (put = put_now()) == g) break;
        if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || g > limit) break;
        w = ram32(base + g), nx = g + 4;
        pushed_words++;
    }
    methods += n, xform_words += n;
    pf(PF_CACHE1_DMA_DATA_SHADOW) = w;
    pf(PF_CACHE1_DMA_DCOUNT) += n;
    __atomic_store_n(&get, g, __ATOMIC_RELAXED);
    if (hit) mark_hit_.store(true, std::memory_order_release);
    state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
    if (prof_clock) method_ticks[MG_XFORM] += prof_clock() - f0, method_calls[MG_XFORM] += n;
}

// a run of index words (non-increasing ARRAY_ELEMENT16 / 32) into a direct batch (one game: ~240 a draw, 2.7 M
// a 5 s): the indices straight into didx_, the same as pull -> pgraph_method -> kelvin_method ->
// render_method -> emit_vertex word by word, without the calls
void Nv2a::push_elem_run(uint32_t &state, uint32_t &get, uint32_t &put, uint32_t word, uint32_t next, unsigned count,
                         uint32_t base, uint32_t limit)
{
    const uint64_t f0 = prof_clock ? prof_clock() : 0;
    const uint32_t em = state & 0x1FFC;
    unsigned n = 0;
    for (;;) {
        pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
        if (em == 0x1800) didx_.push_back(word & 0xFFFF), didx_.push_back(word >> 16);
        else didx_.push_back(word);
        kelvin_[em >> 2] = word;
        methods++;
        if (method_hist) method_hist_calls[em >> 2]++;
        n++;
        count--;
        pf(PF_CACHE1_DMA_DCOUNT)++;
        __atomic_store_n(&get, next, __ATOMIC_RELAXED);
        if (get == mark_put_.load(std::memory_order_relaxed)) mark_hit_.store(true, std::memory_order_release);
        if (!count) break;
        if (get == put && (put = put_now()) == get) break;
        if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || get > limit) break;  // the outer loop handles them
        word = ram32(base + get), next = get + 4;
        pushed_words++;
    }
    state = (state & ~(0x7FFu << 18)) | (count << 18);
    if (prof_clock) method_ticks[MG_ARRAYS] += prof_clock() - f0, method_calls[MG_ARRAYS] += n;
}

// D5b: plain state methods (kelvin_method stores and marks them, nothing else): stored here, the same
// effects as pull -> pgraph_method -> kelvin_method -> render_method, bookkeeping once a run
void Nv2a::push_plain_run(uint32_t &state, uint32_t &get, uint32_t &put, uint32_t word, uint32_t next, unsigned count,
                          uint32_t base, uint32_t limit)
{
    const uint64_t f0 = prof_clock ? prof_clock() : 0;
    uint32_t method = state & 0x1FFC;
    const bool inc = !(state & 1);
    const int grp = prof_clock ? method_group(method) : 0;  // the group only for the profile (P1a)
    const uint32_t mp = mark_put_.load(std::memory_order_relaxed);
    uint32_t g = get, w = word, nx = next;
    unsigned n = 0;
    bool hit = false;
    for (;;) {
        kelvin_[method >> 2] = w;
        sdirty_k(method);
        if (method_hist) method_hist_calls[method >> 2]++;
        n++;
        if (inc) method = (method + 4) & 0x1FFC;
        count--;
        g = nx;
        if (g == mp) hit = true;
        if (!count || !plain_method(method)) break;
        if (g == put && (put = put_now()) == g) break;
        if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || g > limit) break;
        w = ram32(base + g), nx = g + 4;
        pushed_words++;
    }
    methods += n, plain_words += n;
    pf(PF_CACHE1_DMA_DATA_SHADOW) = w;
    pf(PF_CACHE1_DMA_DCOUNT) += n;
    __atomic_store_n(&get, g, __ATOMIC_RELAXED);
    if (hit) mark_hit_.store(true, std::memory_order_release);
    state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
    if (prof_clock) method_ticks[grp] += prof_clock() - f0, method_calls[grp] += n;
}

// P1: the other Kelvin methods of a header, word by word through a kind table instead of pull ->
// pgraph_method -> kelvin_method -> render_method: what those calls check per word and cannot change
// inside a header (class, context switch, tracing, object methods) is checked once here; each kind does
// exactly what kelvin_method / render_method do for it, the rest calls kelvin_method itself. Registers
// and GET advance per word as on the generic path.
void Nv2a::push_kelvin_run(uint32_t &state, uint32_t &get, uint32_t &put, uint32_t word, uint32_t next, unsigned count,
                           uint32_t base, uint32_t limit)
{
    const uint64_t f0 = prof_clock ? prof_clock() : 0;
    const unsigned subch = (state >> 13) & 7;
    uint32_t method = state & 0x1FFC;
    const bool inc = !(state & 1);
    const int grp = prof_clock ? method_group(method) : 0;
    unsigned n = 0;
    for (;;) {
        pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
        methods++;
        if (method_hist) method_hist_calls[method >> 2]++;
        if (prof_clock) method_calls[method_group(method)]++;
        const unsigned kind = kk_[method >> 2];
        if (kind == KK_STORE) {  // P1b: the common kind inline
            if (!vbatch_.empty()) run_vertex_batch();
            kelvin_[method >> 2] = word;
            sdirty_k(method);
        } else {
            kelvin_word(subch, method, word, kind);
        }
        n++;
        if (inc) method = (method + 4) & 0x1FFC;
        count--;
        pf(PF_CACHE1_DMA_DCOUNT)++;
        __atomic_store_n(&get, next, __ATOMIC_RELAXED);
        if (get == mark_put_.load(std::memory_order_relaxed)) mark_hit_.store(true, std::memory_order_release);
        if (!count || kk_[method >> 2] == KK_SPECIAL || pusher_stalled()) break;
        if (get == put && (put = put_now()) == get) break;
        if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || get > limit) break;  // the outer loop handles them
        word = ram32(base + get), next = get + 4;
        pushed_words++;
    }
    kelvin_words += n;
    state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
    if (prof_clock) method_ticks[grp] += prof_clock() - f0;
}

void Nv2a::run_pusher()
{
    if (pusher_busy_ || !ram) return;
    if (waiting_for_flip_ && flip_get(24) != flip_get(20)) waiting_for_flip_ = false;  // the flip happened
    const bool dr0 = draining_.load(std::memory_order_relaxed);
    if (!(pf(PF_CACHE1_PUSH0) & 1) || !(pf(PF_CACHE1_DMA_PUSH) & 1) || (pf(PF_CACHE1_DMA_PUSH) & 0x1000)) {
        push_stop[5]++, push_stop_dr[5] += dr0;  // O1: the DMA pusher is off or suspended
        return;
    }
    unsigned ch = pf(PF_CACHE1_PUSH1) & 0x1F;
    if (!((pf(PF_MODE) >> ch) & 1)) { push_stop[5]++, push_stop_dr[5] += dr0; return; }
    uint32_t base, limit;
    dma_object((pf(PF_CACHE1_DMA_INSTANCE) & 0xFFFF) << 4, base, limit);
    pusher_busy_ = true;
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    const uint64_t w0 = pushed_words;  // O1
    uint64_t mt0[MG_N];
    if (prof_clock) memcpy(mt0, method_ticks, sizeof mt0);
    uint32_t &state = pf(PF_CACHE1_DMA_STATE), &get = pf(PF_CACHE1_DMA_GET), &sub = pf(PF_CACHE1_DMA_SUBROUTINE);
    bool yield = false;
    // PUT read with a full barrier only when GET has caught up with the last value seen, not once a word (a
    // sequentially consistent load is a sync on PowerPC; the guest only moves PUT on, and the sleep handshake in
    // pusher_ready reads it again)
    uint32_t put = put_now();
    while (!pusher_stalled() && (get != put || (put = put_now()) != get)) {
        if (!mark_hit_.load(std::memory_order_relaxed) && get == mark_put_.load(std::memory_order_relaxed))
            mark_hit_.store(true, std::memory_order_release);  // pipelined frames: the marked frame end is reached
        if (threaded && cpu_wants_.load(std::memory_order_relaxed)) { yield = true; break; }  // between words
        if (get > limit) { state |= 3u << 29; break; }  // protection error
        uint32_t word = ram32(base + get), next = get + 4;
        pushed_words++;
        unsigned count = (state >> 18) & 0x7FF;
        if (count && (state & 0x1FFC) >= 0xB00 && (state & 0x1FFC) < 0xC00 && xform_run_begin((state >> 13) & 7)) {
            push_xform_run(state, get, put, word, next, count, base, limit);
            continue;
        }
        if (count && (state & 1) && ((state & 0x1FFC) == 0x1800 || (state & 0x1FFC) == 0x1808) && direct_ &&
            prim_mode_ && vbatch_.empty() && elem_run_begin((state >> 13) & 7)) {
            push_elem_run(state, get, put, word, next, count, base, limit);
            continue;
        }
        if (count && plain_method(state & 0x1FFC) && plain_run_begin((state >> 13) & 7)) {
            push_plain_run(state, get, put, word, next, count, base, limit);
            continue;
        }
        if (count && kk_[(state & 0x1FFC) >> 2] != KK_SPECIAL && kelvin_run_begin((state >> 13) & 7)) {
            push_kelvin_run(state, get, put, word, next, count, base, limit);
            continue;
        }
        if (count) {
            pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
            uint32_t method = (state & 0x1FFC);
            unsigned subch = (state >> 13) & 7;
            if (!pull(subch, method, word)) break;
            if (!(state & 1)) state = (state & ~0x1FFCu) | ((method + 4) & 0x1FFC);  // incrementing
            state = (state & ~(0x7FFu << 18)) | ((count - 1) << 18);
            pf(PF_CACHE1_DMA_DCOUNT)++;
        } else {
            pf(PF_CACHE1_DMA_RSVD_SHADOW) = word;
            {  // T3 offline check: the address range the commands come from (guest reads inside it = push-buffer read-back)
                const uint32_t a = base + get;
                if (a < pb_lo) pb_lo = a;
                if (a > pb_hi) pb_hi = a;
            }
            if ((word & 0xE0000003) == 0x20000000) {  // old jump
                pf(PF_CACHE1_DMA_GET_JMP_SHADOW) = next;
                next = word & 0x1FFFFFFF;
                pb_jumps++;
            } else if ((word & 3) == 1) {  // jump
                pf(PF_CACHE1_DMA_GET_JMP_SHADOW) = next;
                next = word & 0xFFFFFFFC;
                pb_jumps++;
            } else if ((word & 3) == 2) {  // call
                if (sub & 1) { state |= 1u << 29; break; }
                sub = next | 1;
                next = word & 0xFFFFFFFC;
                pb_calls++, pb_sub_start = next;  // T3: a recorded push buffer (D3D RunPushBuffer) or a static one
            } else if (word == 0x00020000) {  // return
                if (!(sub & 1)) { state |= 2u << 29; break; }
                pb_call_words += (get - pb_sub_start) / 4;
                next = sub & 0xFFFFFFFC;
                sub = 0;
            } else if ((word & 0xE0030003) == 0 || (word & 0xE0030003) == 0x40000000) {  // methods (+ non-increasing)
                state = (word & 0x1FFC) | (((word >> 13) & 7) << 13) | (((word >> 18) & 0x7FF) << 18) |
                        ((word >> 30) & 1);
                pf(PF_CACHE1_DMA_DCOUNT) = 0;
            } else {
                state |= 4u << 29;  // reserved command
                olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[nv2a] pusher: reserved command %08x at %08x\n", word, get);
                break;
            }
        }
        __atomic_store_n(&get, next, __ATOMIC_RELAXED);  // read without the lock (GET polls)
    }
    if (yield) yielded_ = true;  // the GPU thread runs it again after the CPU access
    else if (split_) { if (sync_each_kick) split_sync(); else split_kick(); }
    else if (sync_each_kick && hw && hw->pending()) hw->sync();  // the guest may look at what was drawn once the pusher stops
    else if (hw && hw->pending()) hw->kick();
    if (state >> 29) {  // error: suspend the pusher and raise the PFIFO DMA pusher interrupt
        pf(PF_CACHE1_DMA_PUSH) |= 0x1000;
        pfifo_intr_ |= 0x1000;
        if (pfifo_intr_en_ & 0x1000) set_edge(true);
    }
    {  // O1: why this run stopped, and its work when a drain is on at the end
        const bool dr = draining_.load(std::memory_order_relaxed);
        int why = 0;  // caught up with PUT
        if (yield) why = 4;
        else if (waiting_for_flip_ && flip_get(24) == flip_get(20)) why = 1;
        else if (!(pgraph_[PG_FIFO >> 2] & 1)) why = 2;
        else if (pgraph_intr_ & PG_INTR_ERROR) why = 3;
        push_stop[why]++, push_stop_dr[why] += dr;
        if (prof_clock) {  // N5: a stop on a pending interrupt / FIFO off lasts until a run ends for another reason
            const uint32_t now = (uint32_t)prof_clock();
            const uint32_t k = why == 3 ? 2 : why == 2 ? 3 : 0;
            if (k) { if (!stop_kind_) stop_kind_ = k, stop_t_ = now; }
            else if (stop_kind_) stopped_ticks[stop_kind_] += now - stop_t_, stopped_n[stop_kind_]++, stop_kind_ = 0;
        }
        push_runs++, push_runs_dr += dr;
        if (dr) {
            pushed_words_dr += pushed_words - w0;
            if (prof_clock)
                for (int g = 0; g < MG_N; g++) method_ticks_dr[g] += method_ticks[g] - mt0[g];
        }
    }
    if (prof_clock) {
        const uint64_t d = prof_clock() - t0;
        pusher_ticks += d;
        if (draining_.load(std::memory_order_relaxed)) pusher_ticks_dr += d;  // (whether a drain is on at the end)
    }
    pusher_busy_ = false;
}

// D5b: a program / constant word as kelvin_method -> render_method store it, but a word equal to what the slot holds
// marks nothing (a game that sends the same program again with nearly every draw: the split's state scan then compared ~600
// unchanged words a draw)
void Nv2a::xform_word_fast(uint32_t method, uint32_t param)
{
    kelvin_[(method & 0x1FFC) >> 2] = param;
    sdirty_k(method);
    const unsigned c = (method >> 2) & 3;
    if (method < 0xB80) {
        const unsigned row = vp_load_ % 136;
        if (vp_[row][c] != param) vp_[row][c] = param, vp_gen_++, sdirty(SW_VP + row * 4 + c);
        else xform_same++;
        if (c == 3) vp_load_++;
    } else {
        const unsigned row = vc_load_ % 192;
        if (vc_[row][c] != param) vc_[row][c] = param, sdirty(SW_VC + row * 4 + c), vc_wrote(row);
        else xform_same++;
        if (c == 3) vc_load_++;
    }
}

bool Nv2a::pull(unsigned subch, uint32_t method, uint32_t param)
{
    if (method == 0 || (method >= 0x180 && method < 0x200)) {
        // object handle -> instance through the hash table in PRAMIN
        uint32_t ht = pf(PF_RAMHT);
        uint32_t size = 0x1000u << ((ht >> 16) & 3), bits = __builtin_ctz(size) - 1;
        uint32_t h = 0, x = param;
        while (x) { h ^= x & ((1u << bits) - 1); x >>= bits; }
        h ^= (pf(PF_CACHE1_PUSH1) & 0x1F) << (bits - 4);
        uint32_t ent = ((ht & 0x1F0) << 8) + h * 8;
        uint32_t handle = ramin32(ent), ctx = ramin32(ent + 4);
        if (!(ctx & 0x80000000u) || handle != param) {
            olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[nv2a] RAMHT: no object %08x (subchannel %u method %04x)\n", param, subch, method);
            pfifo_intr_ |= 0x10;  // CACHE_ERROR
            if (pfifo_intr_en_ & 0x10) set_edge(true);
            return true;
        }
        param = (ctx & 0xFFFF) << 4;
    }
    methods++;
    if (method_hist) method_hist_calls[(method & 0x1FFC) >> 2]++;
    if (prof_clock) {  // D5b: 1 call in 16 timed (x16); calls all counted
        const int grp = method_group(method);
        method_calls[grp]++;
        const bool exact = method == 0x100;  // traps wait for the submitter: always timed, never scaled
        if (exact || !(++samp_n_ & 15)) {
            const uint64_t t0 = prof_clock();
            pgraph_method(subch, method, param);
            const uint64_t dt = (prof_clock() - t0) * (exact ? 1 : 16);
            method_ticks[grp] += dt;
            if (method_hist) method_hist_ticks[(method & 0x1FFC) >> 2] += dt;
        } else pgraph_method(subch, method, param);
    } else pgraph_method(subch, method, param);
    return true;
}

// P1: what a Kelvin method does after pull / pgraph_method, by kind (table built once). SPECIAL methods end a
// kelvin run (object handles, which pull resolves through RAMHT; NOP / FLIP_STALL, which can stall the pusher):
//   STORE   plain_method (kelvin_method only stores and marks it)
//   ROW     a fixed-function matrix / vector word (render_method's transform-constant rows)
//   ARRAY   vertex array offset / format words (fetch_dirty_, then render_method's direct-batch check)
//   INLINE  INLINE_ARRAY data (render_method's direct-batch check, then inline_array_word)
//   OTHER   kelvin_method itself
int Nv2a::kelvin_kind(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0; k < 0x2000; k += 4) {
            uint8_t v = KK_OTHER;
            if (k == 0 || (k >= 0x180 && k < 0x200) || k == 0x100 || k == 0x130) v = KK_SPECIAL;
            else if (plain_method(k)) v = KK_STORE;
            else if (k >= 0x440 && k < 0xB00 && fixed_row(k) >= 0) v = KK_ROW;
            else if (k >= 0x1720 && k < 0x17A0) v = KK_ARRAY;
            else if (k == 0x1818) v = KK_INLINE;
            t[k >> 2] = v;
        }
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

// one word of a kelvin run: the same effects, in the same order, as kelvin_method (+ render_method) for its kind
void Nv2a::kelvin_word(unsigned subch, uint32_t method, uint32_t param, unsigned kind)
{
    switch (kind) {
    case KK_ROW: {
        if (!vbatch_.empty()) run_vertex_batch();
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        const unsigned row = (unsigned)krow_[method >> 2], slot = (method >> 2) & 3;
        vc_[row][slot] = param;
        vc_wrote(row);
        sdirty(SW_VC + row * 4 + slot);
        return;
    }
    case KK_ARRAY:  // in 0x1400..0x1A00: no vertex-batch run (vertex data)
        fetch_dirty_ = true;
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        if (direct_) undirect();
        return;
    case KK_INLINE:
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        if (direct_) undirect();
        inline_array_word(param);
        return;
    default: kelvin_method(subch, method, param); return;
    }
}

// D5b: methods kelvin_method only stores and marks (no case in kelvin_method / render_method, no side effect)
bool Nv2a::plain_method(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0x200; k < 0x2000; k += 4) {
            bool p = true;
            if (k == 0x354) p = false;                                  // depth function: filtered
            if (k >= 0x440 && k < 0xC00) p = false;                     // matrices / vectors, program, constants
            if (k >= 0x1400 && k < 0x1B00) p = false;                   // vertex data, arrays, begin / end, reports
            if (k == 0x1D70 || (k >= 0x1D8C && k <= 0x1D94)) p = false; // semaphore release, clears
            if (k == 0x1E9C || k == 0x1EA4) p = false;                  // program / constant load pointers
            t[k >> 2] = p;
        }
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

int Nv2a::method_group(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0; k < 0x2000; k += 4) t[k >> 2] = (uint8_t)method_group_slow(k);
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

int Nv2a::method_group_slow(uint32_t m)
{
    if (m == 0 || (m >= 0x180 && m < 0x200)) return MG_OBJECT;
    if (m == 0x17FC) return MG_BEGIN_END;
    if (m >= 0x1800 && m < 0x1820) return MG_ARRAYS;   // array elements, draw arrays, inline arrays
    if (m >= 0x1400 && m < 0x17FC) return MG_VTXDATA;  // immediate vertex data, array offsets / formats
    if ((m >= 0x0B00 && m < 0x0C00) || (m >= 0x1E94 && m < 0x1EAC)) return MG_XFORM;  // programs, constants
    if (m >= 0x1B00 && m < 0x1C00) return MG_TEXTURE;
    return MG_OTHER;
}

const char *Nv2a::method_group_name(int g)
{
    static const char *const n[MG_N] = {"begin_end", "arrays", "vtxdata", "xform", "texture", "object", "other"};
    return g >= 0 && g < MG_N ? n[g] : "?";
}

}  // namespace olive
