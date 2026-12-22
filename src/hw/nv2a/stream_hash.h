// D1a: a hash of what the GPU front end hands its backend (draws, their vertices and state, clears), per guest frame.
// Two runs of the same state must give the same list; a GPU-side change that should be exact (records, traps, frame
// bound, D3D natives) must keep it. The hashing only (no Nv2a): tests/gpustream. The recording backend: olive_run.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace olive {
struct StreamHash {
    enum Kind : uint32_t { DRAW = 1, DRAW_PROGRAM, DRAW_ARRAYS, CLEAR_ZETA, CLEAR_COLOR, STATE };
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the frame's calls so far
    uint32_t calls = 0;
    std::vector<uint64_t> frames;  // one hash per finished frame
    void bytes(const void *p, size_t n)
    {
        const uint8_t *b = (const uint8_t *)p;
        for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    }
    void word(uint32_t w) { bytes(&w, 4); }
    // a call: its kind first, so the same bytes under another kind hash differently
    void call(Kind k, const void *p, size_t n) { word(k), word((uint32_t)n), bytes(p, n), calls++; }
    // the frame ends (the guest's flip): its hash is kept and the next starts fresh; the call count goes in too
    uint64_t end_frame()
    {
        word(calls);
        frames.push_back(h);
        const uint64_t r = h;
        h = 1469598103934665603ull, calls = 0;
        return r;
    }
};
}  // namespace olive
