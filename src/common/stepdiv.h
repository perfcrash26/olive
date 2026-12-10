// floor(x * num / den) for an x that mostly grows a little between calls, exact: a 32-bit step instead of a 64-bit
// division (__udivdi3, ~5 % of core 1 in Bink videos with ~150 k scheduler loops a 5 s). The guest clocks
// (machine time, tick count, APU frames, ACPI timer) are all instruction counts scaled this way.
#pragma once
#include <stdint.h>

namespace olive {

struct StepDiv {
    uint32_t num, den;
    uint64_t x = 0, q = 0;
    uint32_t r = 0;  // x * num = q * den + r
    uint32_t lim = 0;  // the largest step that fits 32 bits (set at the first call)
    uint64_t at(uint64_t nx)
    {
        if (!lim) lim = (0xFFFFFFFFu - den) / num;
        if (nx >= x && nx - x <= lim) {
            const uint32_t a = r + (uint32_t)(nx - x) * num;
            q += a / den, r = a % den;
        } else {
            const uint64_t p = nx * num;
            q = p / den, r = (uint32_t)(p % den);
        }
        x = nx;
        return q;
    }
};

}  // namespace olive
