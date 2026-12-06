// W phase 0: drains and the completions they wait for (wait_probe.h)
#include "video/wait_probe.h"

namespace olive {

WaitProbe &wait_probe()
{
    static WaitProbe p;
    return p;
}

void WaitProbe::queued(uint32_t seq, Kind k)
{
    const uint32_t h = head_.load(std::memory_order_relaxed);
    Entry &e = ring_[h & (N - 1)];
    e.seq = seq;
    e.kind = (uint8_t)k;
    e.ran.store(0, std::memory_order_relaxed);
    e.ran_at = 0;
    head_.store(h + 1, std::memory_order_release);
}

void WaitProbe::executed(uint32_t done)
{
    uint32_t x = xpos_.load(std::memory_order_relaxed);
    const uint32_t h = head_.load(std::memory_order_acquire);
    if (x == h) return;
    const uint64_t now = clock ? clock() : 1;
    while (x != h && (int32_t)(done - ring_[x & (N - 1)].seq) >= 0) {
        Entry &e = ring_[x & (N - 1)];
        e.ran_at = now;
        e.ran.store(1, std::memory_order_release);
        x++;
    }
    xpos_.store(x, std::memory_order_release);
}

void WaitProbe::drain_begin(Why why)
{
    d_why_ = why;
    d_eip_ = why == W_SPIN ? next_eip : 0;
    d_t0_ = clock ? clock() : 0;
    const uint32_t x = xpos_.load(std::memory_order_acquire);
    d_head0_ = head_.load(std::memory_order_acquire);
    d_pending_ = d_head0_ - x;
    d_oldest_ = x;
}

void WaitProbe::drain_end()
{
    Stats &s = stats[d_why_];
    s.drains++;
    s.pending_hist[d_pending_ == 0 ? 0 : d_pending_ == 1 ? 1 : d_pending_ <= 3 ? 2 : 3]++;
    s.parsed_during += head_.load(std::memory_order_acquire) - d_head0_;
    const uint64_t t1 = clock ? clock() : 0, all = t1 > d_t0_ ? t1 - d_t0_ : 0;
    s.ticks_all += all;
    if (d_pending_ && d_pending_ < N) {
        const Entry &e = ring_[d_oldest_ & (N - 1)];
        s.oldest_kind[e.kind < K_N ? e.kind : 0]++;
        const uint64_t ran = e.ran.load(std::memory_order_acquire) ? e.ran_at : 0;
        s.ticks_with_pending += all;
        s.ticks_oldest += ran > d_t0_ ? ran - d_t0_ : 0;
    }
    if (d_why_ == W_SPIN) eip_note(d_eip_, all);
}

void WaitProbe::trap_note(uint32_t subch, uint32_t param)
{
    const uint32_t key = (subch & 7) << 29 | (param & 0x1FFFFFFF);  // the subchannel in the top bits
    unsigned least = 0;
    for (unsigned i = 0; i < TRAPS; i++) {
        if (trap_n[i] && trap_param[i] == key) { trap_n[i]++; return; }
        if (trap_n[i] < trap_n[least]) least = i;
    }
    trap_param[least] = key, trap_n[least] = 1;
}

void WaitProbe::eip_note(uint32_t eip, uint64_t ticks)
{
    unsigned least = 0;
    for (unsigned i = 0; i < EIPS; i++) {
        if (eip_n[i] && eip_pc[i] == eip) { eip_n[i]++, eip_ticks[i] += ticks; return; }
        if (eip_n[i] < eip_n[least]) least = i;
    }
    eip_pc[least] = eip, eip_n[least] = 1, eip_ticks[least] = ticks;  // a new eip replaces the least frequent
}

}  // namespace olive
