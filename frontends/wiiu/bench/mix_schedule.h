// The call order of the cache-pressure mode (blocks.cpp, marker benchmix): routines in the game's proportions,
// interleaved as evenly as their weights allow (smooth weighted round robin), so a routine's calls are spread over
// the schedule as in a frame, not bunched. Deterministic; a routine with weight w gets round(w / sum * total) calls
// (the rounding error is at most one call per routine). Unit test: tests/ppc/mixsched_test.cpp.
#pragma once
#include <stdint.h>

#include <vector>

inline std::vector<uint16_t> mix_schedule(const std::vector<uint64_t> &weight, uint32_t total)
{
    std::vector<uint16_t> out;
    const size_t n = weight.size();
    uint64_t sum = 0;
    for (uint64_t w : weight) sum += w;
    if (!sum || !total || n > 65535) return out;
    std::vector<uint32_t> want(n);  // calls each routine gets
    uint32_t got = 0;
    for (size_t i = 0; i < n; i++) want[i] = (uint32_t)((weight[i] * total * 2 + sum) / (2 * sum)), got += want[i];
    std::vector<int64_t> cur(n, 0);
    out.reserve(got);
    for (uint32_t k = 0; k < got; k++) {
        size_t best = n;
        for (size_t i = 0; i < n; i++) {
            if (!want[i]) continue;
            cur[i] += want[i];
            if (best == n || cur[i] > cur[best]) best = i;
        }
        cur[best] -= got;
        out.push_back((uint16_t)best);
    }
    return out;
}
