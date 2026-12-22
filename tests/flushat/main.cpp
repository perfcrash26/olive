// bench_flush::FlushAt (frontends/wiiu/bench/flush_at.h, run key jitflush): when the one flush happens.
//   tests/flushat/run.sh     prints "flushat: PASS" / "FAIL"
#include <stdio.h>

#include "../../frontends/wiiu/bench/flush_at.h"

static int g_fail;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("flushat FAIL %s\n", what), g_fail++;
}

// how many times due() says yes over 0 .. max_ms (1 ms steps), and the first ms it did
static int count(const char *v, uint64_t max_ms, uint64_t *first)
{
    bench_flush::FlushAt f;
    f.set(v);
    int n = 0;
    *first = ~0ull;
    for (uint64_t ms = 0; ms <= max_ms; ms++)
        if (f.due(ms)) { if (!n) *first = ms; n++; }
    return n;
}

int main()
{
    uint64_t first;
    expect(count(nullptr, 100000, &first) == 0, "no key: never");
    expect(count("20", 100000, &first) == 1 && first == 20000, "20: once, at 20000 ms");
    expect(count("1", 5000, &first) == 1 && first == 1000, "1: once, at 1000 ms");
    expect(count("20", 19999, &first) == 0, "20: not before 20000 ms");
    expect(count("0", 100000, &first) == 0, "0: never");
    expect(count("", 100000, &first) == 0, "empty: never");
    expect(count("abc", 100000, &first) == 0, "not a number: never");
    expect(count("20s", 100000, &first) == 0, "trailing text: never");
    {  // a late first call (a long slice): still once
        bench_flush::FlushAt f;
        f.set("20");
        const bool a = f.due(5000), b = f.due(45000), c = f.due(46000);
        expect(!a && b && !c, "a late call: once");
    }
    printf("flushat: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
