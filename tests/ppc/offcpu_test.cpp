// Off-CPU sample decoding (frontends/wiiu/bench/off_cpu.h): the back-chain walk on a made-up big-endian stack, the first
// return address in our code, the thread-state kinds, the tally.
//   tests/ppc/run.sh offcpu      prints "OFFCPU: PASS" / "FAIL"
#include "../../frontends/wiiu/bench/off_cpu.h"
#include <cstdio>
#include <cstring>

using namespace olive::offcpu;

static int g_fails;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("OFFCPU FAIL %s\n", what), g_fails++;
}

// a stack at guest-like addresses [LO, HI): words read big-endian as on the console (the test runs on ppc)
static const uint32_t LO = 0x10000, HI = 0x11000;
static uint32_t g_stack[(HI - LO) / 4];
static uint32_t rd(uint32_t a) { return g_stack[(a - LO) / 4]; }
static void wr(uint32_t a, uint32_t v) { g_stack[(a - LO) / 4] = v; }

int main()
{
    // frames: sp0 = 0x10100 -> 0x10180 -> 0x10200 -> 0x10300 -> end (0); return addresses saved at frame + 4
    memset(g_stack, 0, sizeof g_stack);
    wr(0x10100, 0x10180), wr(0x10184, 0x01040000);  // the OS wait routine's caller (an OS address)
    wr(0x10180, 0x10200), wr(0x10204, 0x0c0b08f0);  // our code
    wr(0x10200, 0x10300), wr(0x10304, 0x0c027000);
    wr(0x10300, 0);                                  // the end
    uint32_t lr[8];
    int n = walk(0x10100, LO, HI, lr, 8, rd);
    expect(n == 3, "three frames");
    expect(n >= 3 && lr[0] == 0x01040000 && lr[1] == 0x0c0b08f0 && lr[2] == 0x0c027000, "the return addresses in order");
    expect(first_ours(lr, n) == 0x0c0b08f0, "the first return address in our code");
    expect(walk(0x10100, LO, HI, lr, 2, rd) == 2, "max frames");

    // bad chains stop: a loop, a frame going down, outside the stack, misaligned
    wr(0x10300, 0x10200);
    expect(walk(0x10100, LO, HI, lr, 8, rd) == 3, "a chain going down stops");
    wr(0x10300, 0x10300);
    expect(walk(0x10100, LO, HI, lr, 8, rd) == 3, "a self loop stops");
    wr(0x10300, 0x20000);
    expect(walk(0x10100, LO, HI, lr, 8, rd) == 3, "a frame outside the stack stops");
    wr(0x10300, 0x10404);
    expect(walk(0x10100, LO, HI, lr, 8, rd) == 3, "a misaligned frame stops");
    expect(walk(0x0f000, LO, HI, lr, 8, rd) == 0, "a start outside the stack");
    expect(walk(HI - 4, LO, HI, lr, 8, rd) == 0, "a start at the stack's end");
    wr(0x10ff8, 0x10ff8 + 8);  // up + 8 > hi: its lr word would be outside
    expect(walk(0x10ff8, LO, HI, lr, 8, rd) == 0, "a frame whose lr word is past the end");

    expect(first_ours(lr, 0) == 0, "no frames: none of ours");
    const uint32_t os_only[2] = {0x01040000, 0x0103d2f0};
    expect(first_ours(os_only, 2) == 0, "OS addresses are not ours");

    // states (OS_THREAD_STATE bits)
    expect(state_kind(0) == ST_NONE && state_kind(1) == ST_READY && state_kind(2) == ST_RUNNING && state_kind(4) == ST_WAITING &&
               state_kind(8) == ST_OTHER, "state kinds");

    Tally t;
    t.add({0x0103d2f4, 0, 0x0c0b08f0, 0x100, ST_WAITING});
    t.add({0x0103d2f8, 0, 0x0c0b08f0, 0x100, ST_WAITING});
    t.add({0x0103a7d0, 0, 0x0c0a0000, 0x200, ST_READY});
    expect(t.n == 3 && t.by_state[ST_WAITING] == 2 && t.by_state[ST_READY] == 1, "tally by state");
    auto o = Tally::top(t.by_ours, 4);
    expect(o.size() == 2 && o[0].first == 2 && o[0].second.second == 0x0c0b08f0 && o[0].second.first == ST_WAITING, "tally by our caller");
    auto s = Tally::top(t.by_srr0, 4);
    expect(s.size() == 2 && s[0].first == 2 && s[0].second == 0x0103d2f0, "stop addresses in 16-byte buckets");
    expect(Tally::top(t.by_ctx, 1).size() == 1 && Tally::top(t.by_ctx, 1)[0].second == 0x100, "top context");

    printf("OFFCPU: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails != 0;
}
