// How a battery run ends (bench/battery.cpp), without console dependencies (tests/ppc/runend_test.cpp):
// run key hash=a,b,c: display-hash checkpoints (vblanks after the start or the state; the last ends the run);
// walls=<seconds>: the run ends that long after its main loop started, at that vblank; state=boot: no save state
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace olive {
namespace runend {

// hash=a,b,c: the checkpoints, sorted, zeros dropped, at most 16
inline std::vector<uint64_t> parse_hash(const std::string &hs)
{
    std::vector<uint64_t> v;
    for (size_t p = 0; p < hs.size() && v.size() < 16;) {
        const uint64_t x = strtoull(hs.c_str() + p, nullptr, 10);
        if (x) v.push_back(x);
        const size_t c = hs.find(',', p);
        if (c == std::string::npos) break;
        p = c + 1;
    }
    std::sort(v.begin(), v.end());
    return v;
}

// state=boot: this run boots the game in a kit whose runs load a save state
inline bool boot_run(const std::string *state) { return state && *state == "boot"; }

struct Checkpoints {
    std::vector<uint64_t> rel, at;  // relative to base, and absolute vblanks
    uint64_t base = 0;              // the vblank the checkpoints count from (the state's, or 0)
    uint64_t wall_ms = 0;           // walls= in ms (0: off)
    bool wall_hit = false;

    void set(uint64_t b, const std::vector<uint64_t> &r)
    {
        base = b, rel = r, at.clear();
        for (uint64_t x : rel) at.push_back(base + x);
    }
    uint64_t last() const { return at.empty() ? 0 : at.back(); }
    // at every vblank before the checkpoints are taken (n of them taken so far, ms since the main loop started): once
    // past walls, the checkpoints not reached are dropped and this vblank becomes the last; true then (the report
    // vblank moves here). Nothing once every checkpoint was taken (the run ends anyway)
    bool wall_end(uint64_t vb, uint64_t ms, size_t n)
    {
        if (!wall_ms || wall_hit || ms < wall_ms || n >= at.size()) return false;
        wall_hit = true;
        at.resize(n), rel.resize(n);
        at.push_back(vb), rel.push_back(vb - base);
        return true;
    }
};

}  // namespace runend
}  // namespace olive
