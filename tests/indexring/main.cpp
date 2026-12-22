// D2 step 1a: the host index ring (src/common/index_ring.h) alone. Order and values (little-endian bytes in,
// indices out), wrap-around at the end of the ring, a full ring refused with nothing changed, the method word's
// sequence (a word out of order or with indices missing: refused, nothing taken, the next good word still works;
// sequences past 4095), n = 0 / too large refused, and a producer thread racing a lagging consumer thread over
// thousands of draws (every draw's indices checked). Prints INDEXRING: PASS / FAIL.
//   tests/indexring/run.sh
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <thread>
#include <vector>

#include "common/index_ring.h"

using olive::IndexRing;

static int g_bad;
static void check(bool ok, const char *what)
{
    if (!ok) g_bad++;
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
}
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd()
{
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static std::vector<uint8_t> le_bytes(const std::vector<uint16_t> &v)
{
    std::vector<uint8_t> b(2 * v.size());
    for (size_t i = 0; i < v.size(); i++) b[2 * i] = (uint8_t)v[i], b[2 * i + 1] = (uint8_t)(v[i] >> 8);
    return b;
}
static std::vector<uint16_t> random_idx(uint32_t n)
{
    std::vector<uint16_t> v(n);
    for (auto &x : v) x = (uint16_t)rnd();
    return v;
}
static bool take_eq(IndexRing &r, uint32_t w, const std::vector<uint16_t> &want)
{
    std::vector<uint32_t> got;
    if (!r.take(w, [&](uint32_t x) { got.push_back(x); })) return false;
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); i++)
        if (got[i] != want[i]) return false;
    return true;
}

int main()
{
    setvbuf(stdout, nullptr, _IONBF, 0);
    {
        IndexRing r;
        const auto a = random_idx(7), b = random_idx(240);
        const uint32_t wa = r.put(le_bytes(a).data(), 7), wb = r.put(le_bytes(b).data(), 240);
        // b's bytes (malloc: 8-aligned) go to ring slot 7 (byte 14): one slot skipped, the copy agrees mod 8
        check(wa == (0u << 22 | 7) && wb == (1u << 22 | 1u << 20 | 240) && ((uintptr_t)r.last_dst() & 7) == 0, "method words: seq << 22 | skip << 20 | n");
        check(take_eq(r, wa, a) && take_eq(r, wb, b) && r.used() == 0, "two draws back in order, values from little-endian bytes");
        const uint8_t be[4] = {0x34, 0x12, 0xcd, 0xab};
        std::vector<uint32_t> got;
        const uint32_t w = r.put(be, 2);
        r.take(w, [&](uint32_t x) { got.push_back(x); });
        check(got.size() == 2 && got[0] == 0x1234 && got[1] == 0xabcd, "byte order: bytes 34 12 -> index 0x1234");
    }
    {
        IndexRing r;
        const auto fill = random_idx(IndexRing::CAP - 100);
        const uint32_t w0 = r.put(le_bytes(fill).data(), (uint32_t)fill.size());
        take_eq(r, w0, fill);
        const auto c = random_idx(300);  // starts 100 before the end: wraps
        const uint32_t wc = r.put(le_bytes(c).data(), 300);
        check(wc && take_eq(r, wc, c), "a draw across the end of the ring (wrap-around)");
    }
    {
        IndexRing r;
        const auto big = random_idx(IndexRing::CAP - 10);
        const uint32_t w0 = r.put(le_bytes(big).data(), (uint32_t)big.size());
        const auto x = random_idx(11);
        const uint32_t used = r.used();
        const uint32_t wx = r.put(le_bytes(x).data(), 11);
        const auto y = random_idx(10);
        const uint32_t wy = r.put(le_bytes(y).data(), 10);
        check(w0 && !wx && r.used() == used + 10 && r.refused == 1 && wy == (1u << 22 | 10), "full ring: refused (nothing changed, counted), an exact fit still goes in");
        check(take_eq(r, w0, big) && take_eq(r, wy, y), "after a refusal the sequence continues");
    }
    {
        IndexRing r;
        const auto a = random_idx(5), b = random_idx(6);
        const uint32_t wa = r.put(le_bytes(a).data(), 5), wb = r.put(le_bytes(b).data(), 6);
        int calls = 0;
        const bool out_of_order = r.take(wb, [&](uint32_t) { calls++; });
        const bool too_many = r.take((wa & ~IndexRing::MAX_N) | 12, [&](uint32_t) { calls++; });  // right seq, 12 of 11 there
        check(!out_of_order && !too_many && calls == 0 && r.bad == 2 && r.used() == 11, "a word out of order / with indices missing: refused, nothing taken, counted");
        check(take_eq(r, wa, a) && take_eq(r, wb, b), "the right words still work after refusals");
        check(!r.put(le_bytes(a).data(), 0) && !r.put(le_bytes(a).data(), IndexRing::MAX_N + 1), "n = 0 / n >= 2^20: refused");
        {
            IndexRing e;
            const auto huge = random_idx(IndexRing::CAP + 1);
            check(!e.put(le_bytes(huge).data(), IndexRing::CAP + 1) && e.refused == 1 && e.used() == 0, "a draw larger than the whole ring: refused");
        }
    }
    {
        IndexRing r;
        bool ok = true;
        for (uint32_t i = 0; i < 5000 && ok; i++) {
            const auto v = random_idx(1 + rnd() % 8);
            const uint32_t w = r.put(le_bytes(v).data(), (uint32_t)v.size());
            ok = (w >> 22) == (i & 0x3FF) && take_eq(r, w, v);
        }
        check(ok, "5000 draws: sequences wrap past 1023");
    }
    {  // a producer racing a lagging consumer: draws of 1..5000 indices, about 60 MB through the 256 KB ring
        IndexRing r;
        const uint32_t N = 25000;
        std::vector<uint32_t> words(N);
        std::vector<uint32_t> sums(N);
        std::atomic<uint32_t> ready{0};
        std::thread prod([&] {
            uint64_t s = 0x1234;
            for (uint32_t i = 0; i < N; i++) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                const uint32_t n = 1 + (uint32_t)(s >> 40) % 5000;
                std::vector<uint8_t> b(2 * n);
                uint32_t sum = 0;
                for (uint32_t k = 0; k < n; k++) {
                    const uint16_t x = (uint16_t)(s >> (k & 31)) ^ (uint16_t)(k * 2654435761u);
                    b[2 * k] = (uint8_t)x, b[2 * k + 1] = (uint8_t)(x >> 8);
                    sum = sum * 31 + x;
                }
                uint32_t w;
                while (!(w = r.put(b.data(), n))) std::this_thread::yield();
                words[i] = w, sums[i] = sum;
                ready.store(i + 1, std::memory_order_release);
            }
        });
        uint32_t good = 0;
        for (uint32_t i = 0; i < N; i++) {
            while (ready.load(std::memory_order_acquire) <= i) std::this_thread::yield();
            if (i % 50 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(3));  // lag: the ring fills
            uint32_t sum = 0;
            if (r.take(words[i], [&](uint32_t x) { sum = sum * 31 + x; }) && sum == sums[i]) good++;
        }
        prod.join();
        char w[128];
        snprintf(w, sizeof w, "producer / lagging consumer threads: %u of %u draws exact, %llu refusals waited out", good, N, (unsigned long long)r.refused);
        check(good == N && r.used() == 0 && r.bad == 0 && r.refused > 0, w);
    }
    {  // a loaded save state: the ring starts empty at sequence 0, an old word is refused
        IndexRing r;
        auto a = random_idx(9), b = random_idx(5);
        const uint32_t w0 = r.put(le_bytes(a).data(), 9); r.put(le_bytes(b).data(), 5);
        r.reset();
        const uint32_t w1 = r.put(le_bytes(b).data(), 5);
        check(r.used() == 5 && w1 == (0u << 20 | 5) && take_eq(r, w1, b) && !r.take(w0, [](uint32_t) {}), "reset: empty, sequence 0, an old word refused");
    }
    {  // alignment: every source offset mod 8 at every ring offset mod 8; small draws and odd sources are not moved
        bool aligned = true, values = true, small = true, odd = true;
        std::vector<uint8_t> raw(2 * 4096 + 16);
        for (uint32_t ro = 0; ro < 4; ro++)
            for (uint32_t so = 0; so < 8; so++) {
                IndexRing r;
                if (ro) { const auto p = random_idx(ro); r.take(r.put(le_bytes(p).data(), ro), [](uint32_t) {}); }
                const auto v = random_idx(64 + so * 37);
                const auto b = le_bytes(v);
                uint8_t *s = raw.data() + ((-(uintptr_t)raw.data()) & 7) + so;
                memcpy(s, b.data(), b.size());
                const uint32_t w = r.put(s, (uint32_t)v.size());
                if (so & 1) odd &= (w >> 20 & 3) == 0; else aligned &= (((uintptr_t)r.last_dst() - (uintptr_t)s) & 7) == 0;
                values &= take_eq(r, w, v);
                const auto m = random_idx(IndexRing::ALIGN_MIN - 1);
                small &= (r.put(le_bytes(m).data(), (uint32_t)m.size()) >> 20 & 3) == 0;
            }
        check(aligned, "draws of 32+ indices: the ring copy agrees with the source mod 8 (skip 0..3 slots)");
        check(values && small && odd, "skipped slots: values exact; small draws and odd sources not skipped");
    }
    printf("INDEXRING: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
