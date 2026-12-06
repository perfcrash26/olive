// fast_copy / fast_move against memcpy / memmove (checklist F2a): sizes, every source / destination alignment mod 32,
// overlap both ways, guard bytes around the destination, both line methods, and NaN / denormal bit patterns.
#include "common/fastcopy.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace olive;

static uint32_t rng = 12345;
static uint8_t rnd() { rng = rng * 1103515245u + 12345u; return (uint8_t)(rng >> 16); }

int main()
{
    const size_t BUF = 1 << 16, PAD = 64;
    std::vector<uint8_t> src(BUF + 2 * PAD), dst(BUF + 2 * PAD), ref(BUF + 2 * PAD);
    unsigned long checks = 0, fails = 0;
    auto fill_src = [&] {
        for (auto &b : src) b = rnd();
        // signalling NaN, quiet NaN, denormal and -0 doubles at 8-byte steps (lfd / stfd must keep them)
        static const uint64_t pat[] = {0x7FF0000000000001ull, 0x7FF8000000000001ull, 0x0000000000000001ull,
                                       0x8000000000000000ull, 0xFFF7FFFFFFFFFFFFull};
        for (size_t i = 0; i + 8 <= src.size(); i += 40) {
            const uint64_t p = pat[(i / 40) % 5];
            for (int k = 0; k < 8; k++) src[i + k] = (uint8_t)(p >> (56 - 8 * k));
        }
    };
    std::vector<size_t> sizes;
    for (size_t n = 0; n <= 300; n++) sizes.push_back(n);
    for (size_t n : {511, 512, 513, 1000, 4095, 4096, 4097, 8191, 20000, 65536 - 64}) sizes.push_back(n);
    for (int mode : {FASTCOPY_FPR, FASTCOPY_GPR}) {
        g_fastcopy = mode;
        fill_src();
        for (size_t n : sizes)
            for (unsigned sa = 0; sa < 32; sa++)
                for (unsigned da = 0; da < 32; da++) {
                    if (n > 4096 && (sa % 7 || da % 5)) continue;  // big sizes: a subset of alignments
                    if (n + PAD + 32 > BUF) continue;
                    for (size_t i = 0; i < dst.size(); i++) dst[i] = ref[i] = (uint8_t)(i * 7);
                    memcpy(&ref[PAD + da], &src[PAD + sa], n);
                    fast_copy(&dst[PAD + da], &src[PAD + sa], n);
                    checks++;
                    if (memcmp(dst.data(), ref.data(), dst.size())) {
                        if (fails++ < 10) printf("FAIL copy mode %d n %zu sa %u da %u\n", mode, n, sa, da);
                    }
                }
        // overlap: fast_move must equal memmove
        for (size_t n : {1, 31, 32, 33, 64, 100, 257, 1000, 4096})
            for (int off : {-65, -33, -32, -8, -1, 1, 8, 32, 33, 65})
                for (unsigned a = 0; a < 32; a += 3) {
                    for (size_t i = 0; i < dst.size(); i++) dst[i] = ref[i] = (uint8_t)(i * 13 + 1);
                    const size_t base = 2 * PAD + a, to = base + off;
                    if (to + n > dst.size() || base + n > dst.size()) continue;
                    memmove(&ref[to], &ref[base], n);
                    fast_move(&dst[to], &dst[base], n);
                    checks++;
                    if (memcmp(dst.data(), ref.data(), dst.size())) {
                        if (fails++ < 10) printf("FAIL move mode %d n %zu off %d a %u\n", mode, n, off, a);
                    }
                }
    }
    printf("FASTCOPY %lu checks, %lu fail\n", checks, fails);
    return fails ? 1 : 0;
}
