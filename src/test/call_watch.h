// Call watch (API-skip candidates): for every top-level call into a guest code range (a library section such as D3D),
// the guest instructions it ran and whether it changed any memory outside the caller's stack and a push-buffer range.
// A call that changed nothing else only re-set state that was already set: skipping it is a candidate (the push-buffer
// words it wrote then set GPU state that is already set too, which the frames have to confirm). Driven per guest
// instruction by the runner (olive_run OLIVE_CALLWATCH; tests/ppc/callwatch_test.cpp), writes seen through the
// interpreter's code-watch store hook (x86::Memory::code_write, as bench/mix_core.h)
#pragma once
#include "cpu/x86_cpu.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace olive {
namespace callwatch {

struct Entry {
    uint64_t calls = 0, insns = 0;            // top-level calls and their guest instructions (callees included)
    uint64_t same = 0, same_insns = 0;        // of them: calls that changed no memory outside the stack / push buffer
    uint64_t push_bytes = 0, same_push = 0;   // push-buffer bytes changed, all calls / the unchanged ones
};

struct Watch {
    uint32_t lo = 0, hi = 0;              // the watched code: [lo, hi)
    uint32_t push_lo = 0, push_hi = 0;    // RAM offsets of the push buffer: [push_lo, push_hi) (0, 0: none)
    uint32_t stack_window = 64 * 1024;    // RAM below the entry esp's offset counted as the caller's stack
    std::map<uint32_t, Entry> entries;    // by entry eip

    // the runner: before each guest instruction of thread `tid` (eip, esp: the thread's, esp_off: esp as a RAM offset
    // or ~0u)
    void before(uint32_t tid, uint32_t eip, uint32_t esp, uint32_t esp_off)
    {
        Call &c = calls_[tid];
        cur_ = nullptr;
        if (c.on) {
            if (esp > c.esp0) end(c);  // returned (the ret popped the return address)
            else {
                c.n++, cur_ = &c, c.last = eip;
                return;
            }
        }
        if (eip >= lo && eip < hi && !(c.last >= lo && c.last < hi)) {  // entered from outside: a top-level call
            c = Call{};
            c.on = true, c.entry = eip, c.esp0 = esp, c.esp_off = esp_off, c.n = 1;
            cur_ = &c;
        }
        c.last = eip;
    }

    // the store hook: RAM offset and length, called before the store
    static void hook(void *ctx, uint32_t off, uint32_t len)
    {
        Watch &w = *(Watch *)ctx;
        if (w.prev_hook_) w.prev_hook_(w.prev_ctx_, off, len);
        if (!w.cur_ || !w.cur_->on) return;
        for (uint32_t q = off >> 5; q <= (off + len - 1) >> 5 && (q << 5) < w.ram_size_; q++) {
            Gran g;
            g.q = q;
            memcpy(g.d, w.ram_ + (q << 5), 32);
            w.cur_->log.push_back(g);
        }
    }
    // installs the hook on the interpreter's memory (every RAM page watched); keeps a hook already there
    void attach(x86::Memory &mm, uint8_t *ram, uint32_t ram_size)
    {
        ram_ = ram, ram_size_ = ram_size;
        pages_.assign((ram_size >> 12) + 1, 1);
        prev_hook_ = mm.code_write, prev_ctx_ = mm.code_ctx;
        prev_base_ = mm.code_base, prev_pages_ = mm.code_pages, prev_size_ = mm.code_size;
        mm.code_base = ram, mm.code_size = ram_size, mm.code_pages = pages_.data(), mm.code_write = hook, mm.code_ctx = this;
    }
    void detach(x86::Memory &mm)
    {
        mm.code_base = prev_base_, mm.code_size = prev_size_, mm.code_pages = prev_pages_, mm.code_write = prev_hook_, mm.code_ctx = prev_ctx_;
    }
    // the entries by instructions in unchanged calls, most first
    std::vector<std::pair<uint32_t, Entry>> ranked() const
    {
        std::vector<std::pair<uint32_t, Entry>> v(entries.begin(), entries.end());
        std::stable_sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second.same_insns > b.second.same_insns; });
        return v;
    }

private:
    struct Gran {
        uint32_t q;
        uint8_t d[32];
    };
    struct Call {
        bool on = false;
        uint32_t entry = 0, esp0 = 0, esp_off = ~0u, last = 0;
        uint64_t n = 0;
        std::vector<Gran> log;  // granules before their first write in this call (and later ones: the first counts)
    };
    std::map<uint32_t, Call> calls_;
    Call *cur_ = nullptr;
    uint8_t *ram_ = nullptr;
    uint32_t ram_size_ = 0;
    std::vector<uint8_t> pages_;
    void (*prev_hook_)(void *, uint32_t, uint32_t) = nullptr;
    void *prev_ctx_ = nullptr;
    uint8_t *prev_base_ = nullptr, *prev_pages_ = nullptr;
    uint32_t prev_size_ = 0;

    void end(Call &c)
    {
        Entry &e = entries[c.entry];
        e.calls++, e.insns += c.n;
        std::stable_sort(c.log.begin(), c.log.end(), [](const Gran &a, const Gran &b) { return a.q < b.q; });
        bool changed = false;
        uint64_t push = 0;
        const uint32_t s0 = c.esp_off != ~0u && c.esp_off > stack_window ? c.esp_off - stack_window : 0;
        auto in_push = [&](uint32_t off) { return push_hi > push_lo && off >= push_lo && off < push_hi; };
        for (size_t i = 0; i < c.log.size(); i++) {
            if (i && c.log[i].q == c.log[i - 1].q) continue;  // the first logged = the bytes before the call
            for (uint32_t w = 0; w < 32; w += 4) {
                const uint32_t off = (c.log[i].q << 5) + w;
                const uint8_t *was = c.log[i].d + w, *now = ram_ + off;
                if (!memcmp(was, now, 4)) continue;
                if (in_push(off)) { for (int b = 0; b < 4; b++) push += was[b] != now[b]; continue; }
                if (c.esp_off != ~0u && off + 4 > s0 && off < c.esp_off + 64) continue;  // the caller's stack
                // the push-buffer pointer: a word pointing into the push buffer before and after (RAM or its mirror)
                const uint32_t pv = ((uint32_t)was[0] | was[1] << 8 | was[2] << 16 | (uint32_t)was[3] << 24) & 0x7FFFFFFFu,
                               nv = ((uint32_t)now[0] | now[1] << 8 | now[2] << 16 | (uint32_t)now[3] << 24) & 0x7FFFFFFFu;
                if (in_push(pv) && in_push(nv)) continue;
                changed = true;
            }
        }
        e.push_bytes += push;
        if (!changed) e.same++, e.same_insns += c.n, e.same_push += push;
        if (cur_ == &c) cur_ = nullptr;
        c = Call{};
    }
};

}  // namespace callwatch
}  // namespace olive
