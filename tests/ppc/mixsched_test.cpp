// mix_schedule (frontends/wiiu/bench/mix_schedule.h): every routine gets its share of the calls, the calls are spread
// out (no gap over twice the average, total / calls), the result is the same every time. Prints "MIXSCHED: PASS" / "FAIL".
//   tests/ppc/run.sh mixsched
#include <stdio.h>

#include "../../frontends/wiiu/bench/mix_schedule.h"

static int g_fail;
static void check(bool ok, const char *what)
{
    if (!ok) printf("MIXSCHED FAIL %s\n", what), g_fail++;
}

int main()
{
    const std::vector<std::vector<uint64_t>> cases = {
        {1}, {5, 5}, {1000, 1}, {3, 0, 7}, {120000, 45000, 7000, 300, 12, 1}, {0, 0}, {},
    };
    for (const auto &w : cases)
        for (uint32_t total : {1u, 7u, 100u, 2000u}) {
            const std::vector<uint16_t> s = mix_schedule(w, total), s2 = mix_schedule(w, total);
            check(s == s2, "not deterministic");
            uint64_t sum = 0;
            for (uint64_t x : w) sum += x;
            if (!sum) { check(s.empty(), "calls without weight"); continue; }
            std::vector<uint32_t> n(w.size(), 0), last(w.size(), 0), gap(w.size(), 0);
            for (uint32_t k = 0; k < s.size(); k++) {
                const uint16_t i = s[k];
                check(i < w.size(), "index out of range");
                if (i >= w.size()) break;
                if (n[i] && k - last[i] > gap[i]) gap[i] = k - last[i];
                n[i]++, last[i] = k;
            }
            for (size_t i = 0; i < w.size(); i++) {
                const double share = (double)w[i] * total / sum;
                check(n[i] + 1 > share && n[i] < share + 1, "share off by more than one call");
                check(!w[i] || n[i] || share < 0.5, "a routine with weight got no call");
                if (n[i] > 1) check(gap[i] <= 2 * s.size() / n[i] + 1, "calls bunched (a gap over twice the average)");
            }
        }
    printf("MIXSCHED: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
