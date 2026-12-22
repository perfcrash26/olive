// olive::FrameBound (src/hw/nv2a/frame_bound.h, marker gpuframes2): which vblank the parser waits for.
//   tests/framebound/run.sh     prints "framebound: PASS" / "FAIL"
#include <stdio.h>

#include "../../src/hw/nv2a/frame_bound.h"

static int g_fail;
static void expect(bool ok, const char *what, unsigned i, unsigned got)
{
    if (!ok) printf("framebound FAIL %s (vblank %u: %u)\n", what, i, got), g_fail++;
}

int main()
{
    {  // depth 1 = the old split_vblank: the previous vblank's count (0 at the first)
        olive::FrameBound f;
        uint32_t last = 0;
        for (unsigned i = 0; i < 20; i++) {
            const uint32_t pushed = 100 + 37 * i, w = f.push(pushed);
            expect(w == last, "depth 1: the previous vblank", i, w);
            last = pushed;
        }
    }
    for (unsigned d = 2; d <= 3; d++) {  // depth d: the vblank d back, none before d vblanks
        olive::FrameBound f;
        f.set_depth(d);
        for (unsigned i = 0; i < 20; i++) {
            const uint32_t w = f.push(100 + 37 * i);
            expect(w == (i >= d ? 100 + 37 * (i - d) : 0), d == 2 ? "depth 2: two back" : "depth 3: three back", i, w);
        }
    }
    {  // depth clamped to 1..MAX
        olive::FrameBound f;
        f.set_depth(0);
        expect(f.depth == 1, "depth 0 -> 1", 0, f.depth);
        f.set_depth(9);
        expect(f.depth == olive::FrameBound::MAX, "depth 9 -> MAX", 0, f.depth);
    }
    {  // the record count wraps (uint32): passed through as is
        olive::FrameBound f;
        f.set_depth(2);
        f.push(0xFFFFFFF0u), f.push(0xFFFFFFFFu);
        const uint32_t w = f.push(5);
        expect(w == 0xFFFFFFF0u, "wrapping counts", 2, w);
    }
    printf("framebound: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
