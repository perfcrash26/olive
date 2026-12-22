// Run key jitflush=<seconds> (bench.cpp): one flush of the JIT's code that long after the first guest slice, so
// blocks and units compile again from what runs from then on. The decision only; tests/flushat
#pragma once
#include <stdint.h>
#include <stdlib.h>

namespace bench_flush {
struct FlushAt {
    uint64_t at_ms = 0;
    bool done = true;  // nothing to do until set() with a value > 0
    // v: the key's value (null: no key); a value that is not a positive whole number of seconds never flushes
    void set(const char *v)
    {
        char *end = nullptr;
        const unsigned long long s = v ? strtoull(v, &end, 10) : 0;
        at_ms = v && end != v && !*end ? s * 1000u : 0;
        done = at_ms == 0;
    }
    // true exactly once: at the first call with ms >= at_ms
    bool due(uint64_t ms)
    {
        if (done || ms < at_ms) return false;
        done = true;
        return true;
    }
};
}  // namespace bench_flush
