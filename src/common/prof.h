// olive's profiling timers. The clock is the frontend's (Machine::set_prof_clock: the time base on the Wii U,
// steady_clock on hosts; null = off at run time). Built with -DOLIVE_PROFILE=0, on() is a constant null, so every
// timer site (`if (clk) acc += clk() - t0`) folds away. Counters stay plain fields; the frontends print them.
#pragma once
#include <cstdint>

#ifndef OLIVE_PROFILE
#define OLIVE_PROFILE 1
#endif

namespace olive::prof {
using Clock = uint64_t (*)();
inline Clock on(Clock c) { return OLIVE_PROFILE ? c : nullptr; }
// adds the time from construction to destruction to acc (nothing when the clock is off)
struct Scope {
    Clock c;
    uint64_t &acc;
    uint64_t t0;
    Scope(Clock clock, uint64_t &a) : c(on(clock)), acc(a), t0(c ? c() : 0) {}
    ~Scope() { if (c) acc += c() - t0; }
};
}  // namespace olive::prof
