// Core 1 time ledger (measurement plan step 1, I1): every timebase tick of the emulator thread is charged to one
// category, so the categories add up to the thread's wall time. A category is entered with a Scope (RAII); the
// time since the last switch goes to the category that was running. Off unless a frontend sets `on` (marker
// ledger); then each switch costs two clock reads. Header-only (inline variables): every test build that
// compiles a file using it links. Only the owner thread switches categories (Scope checks it
// where other threads can reach the code: ScopeOwner).
#pragma once
#include <cstdint>

namespace olive::led {
enum Cat : uint8_t {
    L_OTHER,     // the emulator loop outside run_until: pacing, the graphics lock, statistics, reports
    L_SCHED,     // run_until's scheduler, idle skips, interrupts (what is left of run_until)
    L_TICK,      // kern::tick: timers, vertical blank, APU tick, audio
    L_DISPATCH,  // Jit::run outside generated code: lookups, linking, slice bookkeeping
    L_COMPILE,   // JIT compilation
    L_GEN,       // generated code (helpers it calls are charged to their own categories)
    L_INTERP,    // interpreter steps from the dispatcher
    L_KCALL,     // kernel HLE calls
    L_H_MEM,     // slow-path loads / stores (MMIO, the HLE window, code pages)
    L_H_X87,     // x87 helpers (h_x87, h_x87sync, h_fnstsw)
    L_H_STR,     // string helper (rep movs / stos outside the inline path)
    L_H_INTERP,  // single instructions through the interpreter from generated code
    L_H_NATIVE,  // native routines
    L_H_MISC,    // materialize, cond, spin, div64, conversions
    L_GPUWAIT,   // waits for the GPU threads (lock contention, drains)
    L_N
};
inline const char *const names[L_N] = {"other", "sched", "tick", "dispatch", "compile", "gen", "interp", "kcall",
                                       "h_mem", "h_x87", "h_str", "h_interp", "h_native", "h_misc", "gpuwait"};
#if OLIVE_RELEASE  // release builds: the ledger is compiled out (every Scope folds away)
constexpr bool on = false;
#else
inline bool on;
#endif
inline uint8_t cur;
inline uint32_t t_last;
inline uint64_t acc[L_N];
inline uint32_t (*clock32)();  // a 32-bit free-running clock (the time base on the Wii U)
inline void *(*self)();        // the current thread, and the ledger's owner
inline void *owner;
inline uint8_t enter(uint8_t c)
{
    if (!on) return 0xFF;
    const uint32_t t = clock32();
    acc[cur] += t - t_last;
    t_last = t;
    const uint8_t p = cur;
    cur = c;
    return p;
}
inline void leave(uint8_t p)
{
    if (p == 0xFF) return;
    const uint32_t t = clock32();
    acc[cur] += t - t_last;
    t_last = t;
    cur = p;
}
struct Scope {
    uint8_t p;
    explicit Scope(uint8_t c) : p(enter(c)) {}
    ~Scope() { leave(p); }
};
struct ScopeOwner {  // for code other threads run too
    uint8_t p;
    explicit ScopeOwner(uint8_t c) : p(on && self && self() == owner ? enter(c) : 0xFF) {}
    ~ScopeOwner() { leave(p); }
};
}  // namespace olive::led
