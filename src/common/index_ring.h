// D2 (scratch/olive-d2-design.md): the host index ring of index-by-reference draws. A draw call's native copies the
// guest's 16-bit indices here (one memcpy, no guest push-buffer words) and writes one private method word in their
// place; the parser, reading the push buffer in order, takes the same indices back for that word. One producer (the
// emulator thread), one consumer (the parser: the GPU thread, or the emulator thread with the GPU thread off).
//
// Method word: seq << 22 | skip << 20 | n (n < 2^20 indices; seq: 10 bits, counted by both sides; skip: 0..3 ring
// slots left empty before the draw so its copy is aligned like the guest's bytes, mod 8). The parser checks the
// sequence: a word out of order (a push buffer replayed, or a lost word) is counted and its draw dropped, never read
// from the wrong place. Indices are kept as the guest stored them (little-endian bytes).
#pragma once
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <memory>

#include "common/fastcopy.h"

namespace olive {

constexpr uint32_t K_OLIVE_IDXREF = 0x180C;  // NV097: unused between ARRAY_ELEMENT32 (0x1808) and DRAW_ARRAYS (0x1810)

class IndexRing {
public:
    // indices (256 KB): small enough to stay in the emulator core's cache; console ib1p (12-20): a 2 MB ring made the
    // copy's memcpy 2.8x slower than the guest's copy of the same bytes into its push buffer (the windowed title's ship state: -5 %)
    static constexpr uint32_t CAP = 1u << 17;
    static constexpr uint32_t MAX_N = (1u << 20) - 1;  // the method word's count field; a put above CAP is refused

    static constexpr uint32_t ALIGN_MIN = 32;  // indices: smaller draws are copied where they fall (no skip)

    IndexRing() : mem_(new uint8_t[2 * CAP + 32]), buf_(mem_.get() + (-(uintptr_t)mem_.get() & 31)) {}

    // producer: n indices from the guest's little-endian bytes; the method word, or 0 (nothing changed) when n is 0,
    // too large, or does not fit beside what the consumer has not taken yet
    // the copy is fast_copy (Espresso: whole destination lines by dcbz + 8-byte moves when source and destination agree
    // mod 8, else the library memcpy, which console ib2 (12-20) measured 2.8x slower than the guest's own copy)
    uint32_t put(const uint8_t *src, uint32_t n)
    {
        if (!n || n > MAX_N) return 0;
        const uint32_t h = head_.load(std::memory_order_relaxed), t = tail_.load(std::memory_order_acquire);
        const uint32_t skip = n >= ALIGN_MIN && !((uintptr_t)src & 1) ? (((uintptr_t)src - (uintptr_t)(buf_ + 2 * (h & (CAP - 1)))) & 7) >> 1 : 0;
        if (h - t + skip + n > CAP) return refused++, 0;
        const uint32_t at = (h + skip) & (CAP - 1), first = n < CAP - at ? n : CAP - at;
        last_dst_ = buf_ + 2 * at;
        fast_copy(buf_ + 2 * at, src, 2 * first);
        if (first < n) fast_copy(buf_, src + 2 * first, 2 * (n - first));
        head_.store(h + skip + n, std::memory_order_release);
        produced += n;
        const uint32_t w = (seq_put_ & 0x3FF) << 22 | skip << 20 | n;
        seq_put_++;
        return w;
    }

    // consumer: the indices of method word w in order, each through f(uint32_t); false (nothing taken, counted) when
    // w is not the next word or its indices are not all there
    template <class F> bool take(uint32_t w, F &&f)
    {
        const uint32_t n = w & MAX_N, skip = w >> 20 & 3;
        const uint32_t t = tail_.load(std::memory_order_relaxed), h = head_.load(std::memory_order_acquire);
        if ((w >> 22) != (seq_get_ & 0x3FF) || !n || h - t < skip + n) return bad++, false;
        const uint8_t *b = buf_;
        for (uint32_t i = 0, at = (t + skip) & (CAP - 1); i < n; i++, at = (at + 1) & (CAP - 1)) f((uint32_t)(b[2 * at] | b[2 * at + 1] << 8));
        tail_.store(t + skip + n, std::memory_order_release);
        seq_get_++;
        taken += n;
        return true;
    }

    // both sides stopped (a state load, a reset): empty, sequences from 0
    void reset() { head_.store(0), tail_.store(0), seq_put_ = seq_get_ = 0; }
    uint32_t used() const { return head_.load(std::memory_order_acquire) - tail_.load(std::memory_order_acquire); }

    uint64_t produced = 0, refused = 0;  // producer side
    uint64_t taken = 0, bad = 0;         // consumer side
    const uint8_t *last_dst() const { return last_dst_; }  // tests: where the last put's indices went

private:
    std::unique_ptr<uint8_t[]> mem_;
    uint8_t *buf_;  // mem_, 32-byte aligned (whole cache lines for dcbz)
    const uint8_t *last_dst_ = nullptr;
    std::atomic<uint32_t> head_{0}, tail_{0};  // indices put / taken (wrap at 2^32)
    uint32_t seq_put_ = 0, seq_get_ = 0;
};

// the running machine's ring for the draw-call natives (set by the frontend; null: the natives refuse)
inline IndexRing *g_index_ring = nullptr;

}  // namespace olive
