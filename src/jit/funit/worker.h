// funit step 5b (design: scratch/olive-tier2-design.md): units built off core 1. Core 1 requests a unit at the hot
// trigger (Tier2::request); the worker thread runs the front half (Tier2::build); core 1 takes finished jobs at the
// dispatcher's safe point and installs them in Jit::compile (Tier2::install). Core 1 never waits: take() only
// try-locks. Mode 2 (OLIVE_FUNIT_ASYNC=2) runs the build on core 1 at the safe point instead: the same path,
// deterministic, for the fuzz and Cemu A/B.
#pragma once
#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <vector>

#include "jit/tier.h"

#ifdef __WIIU__
#include <coreinit/thread.h>
#else
#include <thread>
#endif

namespace x86 {
namespace jit {

class UnitWorker {
public:
    UnitWorker(int mode, unsigned core);  // mode 1: a thread on `core`; 2: built on core 1 at take()
    ~UnitWorker();
    bool pending(uint32_t entry) const { return pending_.count(entry) != 0; }
    void push(Tier2::Job *jb, uint64_t now);
    // finished jobs into ready (by entry); never blocks
    void take(std::vector<std::unique_ptr<Tier2::Job>> &done);
    std::map<uint32_t, std::unique_ptr<Tier2::Job>> ready;  // core 1: built, not installed yet
    std::map<uint32_t, uint64_t> asked;                     // core 1: request time (timebase) by entry
    bool ok() const { return ok_; }
    // core 1's cheap check before take(): finished jobs since the last take (no lock, no allocation)
    bool any_done() const { return mode_ != 1 ? !in_.empty() : done_n_.load(std::memory_order_acquire) != seen_; }

private:
    void loop();
    int mode_;
    bool ok_ = false, stop_ = false;
    std::set<uint32_t> pending_;  // core 1 only
    std::atomic<uint32_t> done_n_{0};  // jobs the worker finished (it increments)
    uint32_t seen_ = 0;                // done_n_ at core 1's last take
    std::mutex mx_;
    std::condition_variable cv_;  // untimed waits only (wut's timed condition waits corrupt memory in Cemu)
    std::deque<Tier2::Job *> in_, out_;
#ifdef __WIIU__
    OSThread th_;
    void *stack_ = nullptr;
    static int entry(int, const char **argv);
#else
    std::thread th_;
#endif
};

}  // namespace jit
}  // namespace x86
