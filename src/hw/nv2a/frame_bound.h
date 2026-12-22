// The parser's frame bound (GPU split): at each vblank the parser waits until the submitter has done the records up to
// the vblank `depth` frames back (depth 1: the previous one, one frame in flight). Marker gpuframes2: depth 2 (A/B).
// The decision only; tests/framebound
#pragma once
#include <stdint.h>

namespace olive {
struct FrameBound {
    static constexpr unsigned MAX = 3;
    // the record count at each of the last vblanks (a ring); 0 = no wait
    uint32_t seq[MAX + 1] = {};
    unsigned depth = 1, n = 0;
    void set_depth(unsigned d) { depth = d < 1 ? 1 : d > MAX ? MAX : d; }
    // a vblank queued with `pushed` records so far: returns the count to wait for (0: none yet)
    uint32_t push(uint32_t pushed)
    {
        const uint32_t want = n >= depth ? seq[(n - depth) % (MAX + 1)] : 0;
        seq[n % (MAX + 1)] = pushed;
        n++;
        return want;
    }
};
}  // namespace olive
