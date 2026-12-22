// Off-CPU samples (sampler, kit offcpu): when a core-1 sample is not the emulator thread, where that thread is.
// The OS keeps the thread's registers in its OSThread while it is switched out: srr0 (where it stopped), lr, r1 (its
// stack). Walking the stack's back chain gives the callers, the first one inside our code names the call it waits in
// (or that it was preempted in). The thread's state says which: READY (runnable, the core went to someone else),
// WAITING (blocked), RUNNING (on another core). No OS calls here: tested offline (tests/ppc/offcpu_test.cpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace olive::offcpu {

// PPC EABI back chain: [sp] = the caller's sp, [caller's sp + 4] = the return address saved by the callee. Frames must
// go up within [lo, hi) (the thread's stack), 8-aligned; stops at the first bad one. Returns the saved return addresses
template <class Read>
int walk(uint32_t sp, uint32_t lo, uint32_t hi, uint32_t *out, int max, Read rd)
{
    int n = 0;
    while (n < max) {
        if (sp < lo || sp + 8 > hi || (sp & 7)) break;
        const uint32_t up = rd(sp);
        if (up <= sp || up + 8 > hi || (up & 7)) break;
        out[n++] = rd(up + 4);
        sp = up;
    }
    return n;
}

// our code (the emulator's .text on the console): the first return address inside it
inline uint32_t first_ours(const uint32_t *lr, int n, uint32_t lo = 0x02000000, uint32_t hi = 0x10000000)
{
    for (int i = 0; i < n; i++)
        if (lr[i] >= lo && lr[i] < hi) return lr[i];
    return 0;
}

enum : uint8_t { ST_NONE, ST_READY, ST_RUNNING, ST_WAITING, ST_OTHER, ST_N };
inline uint8_t state_kind(uint32_t os_state)  // OS_THREAD_STATE bits
{
    if (os_state == 0) return ST_NONE;
    if (os_state & 2) return ST_RUNNING;
    if (os_state & 4) return ST_WAITING;
    if (os_state & 1) return ST_READY;
    return ST_OTHER;
}
static const char *const state_name[ST_N] = {"none", "ready", "running", "waiting", "other"};

// one off-CPU sample
struct Rec {
    uint32_t srr0, lr, ours;  // where the thread stopped, its lr, the first return address in our code
    uint32_t ctx;             // the context the core was interrupted in (whose time it was)
    uint8_t state;
};

// the report's counts: by state, by (state, our caller), by stop address, by interrupted context, and per window
struct Tally {
    uint32_t n = 0, by_state[ST_N] = {};
    std::map<std::pair<uint8_t, uint32_t>, uint32_t> by_ours;
    std::map<uint32_t, uint32_t> by_srr0, by_ctx;
    void add(const Rec &r)
    {
        n++, by_state[r.state < ST_N ? r.state : ST_OTHER]++;
        by_ours[{r.state, r.ours}]++, by_srr0[r.srr0 & ~15u]++, by_ctx[r.ctx]++;
    }
    template <class K>
    static std::vector<std::pair<uint32_t, K>> top(const std::map<K, uint32_t> &h, size_t most)
    {
        std::vector<std::pair<uint32_t, K>> v;
        for (auto &kv : h) v.push_back({kv.second, kv.first});
        std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        if (v.size() > most) v.resize(most);
        return v;
    }
};

}  // namespace olive::offcpu
