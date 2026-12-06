// W phase 0 (scratch/olive-w-design.md): what the guest waits for when the emulator drains the GPU.
// Completion records (reports, semaphores, syncs, in-order CPU clears) are logged when the parser queues them and
// stamped when the submitter runs them. Each idle / spin drain records how many were pending, how long until the
// oldest of them had run and until the drain ended, how many more were parsed meanwhile, and (spins) the waiting
// thread's eip. Diagnostics only: nothing depends on it.
#pragma once
#include <atomic>
#include <cstdint>

namespace olive {

class WaitProbe {
public:
    enum Kind { K_REPORT, K_SEMAPHORE, K_SYNC, K_CLEAR, K_N };
    enum Why { W_IDLE, W_SPIN, W_N };
    uint64_t (*clock)() = nullptr;  // the time base (Nv2a::prof_clock); null: counts only
    uint32_t next_eip = 0;          // the waiting thread's eip, set by the caller just before a spin drain
    // guest reads of the channel's PUT / GET / REF (the lock-free MMIO path; relaxed counts, statistics only)
    std::atomic<uint32_t> reads_put{0}, reads_get{0}, reads_ref{0};

    // parser: a software-method trap (NO_OPERATION with a parameter): counted by parameter value
    void trap_note(uint32_t subch, uint32_t param);
    static constexpr unsigned TRAPS = 12;
    uint32_t trap_param[TRAPS] = {};
    uint64_t trap_n[TRAPS] = {};
    // parser: a completion record was queued; seq = the record count once it is in the ring
    void queued(uint32_t seq, Kind k);
    // submitter: `done` records have run
    void executed(uint32_t done);
    // emulator thread, around Nv2a::quiesce for Q_IDLE / Q_SPIN
    void drain_begin(Why why);
    void drain_end();

    struct Stats {
        uint64_t drains = 0;
        uint64_t pending_hist[4] = {};   // completions pending at the drain's start: 0, 1, 2-3, 4+
        uint64_t parsed_during = 0;      // completions queued while the drain ran
        uint64_t ticks_all = 0;          // drain time
        uint64_t ticks_oldest = 0;       // time until the oldest pending completion had run (drains with one)
        uint64_t ticks_with_pending = 0; // drain time of those drains (the share a precise wait could keep)
        uint64_t oldest_kind[K_N] = {};  // the kind of the oldest pending completion
    };
    Stats stats[W_N];
    static constexpr unsigned EIPS = 16;  // spin drains by eip (the most frequent kept)
    uint32_t eip_pc[EIPS] = {};
    uint64_t eip_n[EIPS] = {}, eip_ticks[EIPS] = {};

private:
    static constexpr unsigned N = 1024;  // a power of two
    struct Entry {
        uint32_t seq = 0;
        uint8_t kind = 0;
        uint64_t ran_at = 0;           // clock when the submitter ran it, valid once `ran` is set (32-bit atomics only:
        std::atomic<uint32_t> ran{0};  // 32-bit PowerPC Linux has no lock-free 64-bit ones)
    };
    Entry ring_[N];
    std::atomic<uint32_t> head_{0};  // entries queued (parser)
    std::atomic<uint32_t> xpos_{0};  // entries known to have run (submitter)
    // the drain in progress (emulator thread)
    Why d_why_ = W_IDLE;
    uint32_t d_eip_ = 0, d_head0_ = 0, d_oldest_ = 0, d_pending_ = 0;
    uint64_t d_t0_ = 0;
    void eip_note(uint32_t eip, uint64_t ticks);
};

WaitProbe &wait_probe();

}  // namespace olive
