// E2: sqrt_exact against softfloat's f64_sqrt (round to nearest): result bits, inexact and rounded-up flags, for
// random doubles over the whole accepted exponent range, perfect squares and neighbours. Run: tests/ppc/run.sh sqrt
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "jit/x87_fast.h"
extern "C" {
#include "platform.h"
#include "softfloat.h"
}

int main()
{
    x86::jit::x87_fast_enter();
    uint64_t seed = 0x9E3779B97F4A7C15ull, n = 0, bad = 0, refused = 0;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
    auto check = [&](double a) {
        double r;
        bool inx, up;
        if (!x86::jit::sqrt_exact(a, r, inx, up)) { refused++; return; }
        float64_t A, R, Z;
        memcpy(&A.v, &a, 8);
        softfloat_roundingMode = softfloat_round_near_even;
        softfloat_exceptionFlags = 0;
        R = f64_sqrt(A);
        const bool sinx = (softfloat_exceptionFlags & softfloat_flag_inexact) != 0;
        softfloat_roundingMode = softfloat_round_minMag;
        Z = f64_sqrt(A);
        softfloat_roundingMode = softfloat_round_near_even;
        const bool sup = sinx && R.v != Z.v;
        uint64_t rb;
        memcpy(&rb, &r, 8);
        n++;
        if (rb != R.v || inx != sinx || up != sup) {
            if (bad++ < 10) printf("a %a: ours %a inexact %d up %d, softfloat %016llx inexact %d up %d\n", a, r, inx, up, (unsigned long long)R.v, sinx, sup);
        }
    };
    for (int i = 0; i < 3000000; i++) {
        uint64_t b = rnd();
        const uint64_t e = 1023 - 1000 + (rnd() % 2000);  // exponents 2^-1000 .. 2^999
        b = (b & 0x000FFFFFFFFFFFFFull) | (e << 52);
        double a;
        memcpy(&a, &b, 8);
        check(a);
    }
    for (uint64_t k = 1; k < 200000; k++) {  // perfect squares and their neighbours
        const double q = (double)k * (double)k;
        check(q), check(nextafter(q, 0.0)), check(nextafter(q, 1e300));
        const double f = (double)(k | 1) * 0x1p-40;
        check(f * f);
    }
    printf("sqrt: %llu values checked, %llu differ, %llu refused: %s\n", (unsigned long long)n, (unsigned long long)bad,
           (unsigned long long)refused, bad ? "FAIL" : "PASS");
    return bad != 0;
}
