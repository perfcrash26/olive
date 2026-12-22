// Step 6b unit test (tests/ppc/run.sh x87sw [cases] [seed]): the lazy x87 status word against the per-op rule it
// replaces. The old path: each rounding op sets sw = (sw & ~C1) | ferr(kind, a, b, r) (PE sticky, C1 from the op);
// a non-rounding op clears C1; a compare sets C3 C2 C0 and clears C1. The new path keeps {b, s, v, e} (ir_interp.h
// X87Lazy) and builds the word once with x87_sw_make. Random chains of ops over random and edge operands (exact
// results, ties, tiny / huge exponents within the guards' band) must give the same word after every step.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jit/funit/ir.h"
#include "jit/funit/ir_interp.h"

using namespace x86::funit;

static uint32_t rs = 1;
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return rs >> 8; }

// an operand: small integers / fractions (exact results, ties), random mantissas, exponents across the band
static double operand()
{
    switch (rnd() % 5) {
    case 0: return (double)(int32_t)(rnd() % 2001 - 1000);
    case 1: return (double)(int32_t)(rnd() % 20001 - 10000) / 8.0;
    case 2: return ldexp((double)(rnd() | 1) / 16777216.0, (int)(rnd() % 400) - 200) * ((rnd() & 1) ? -1 : 1);
    case 3: return ldexp(1.0 + (double)rnd() / 16777216.0, (int)(rnd() % 1600) - 800) * ((rnd() & 1) ? -1 : 1);
    default: return (double)(int32_t)rnd() / (double)(1 + (rnd() & 0xFFFF));
    }
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 200000;
    rs = argc > 2 ? (uint32_t)atol(argv[2]) : 1;
    long steps = 0, fails = 0, c1s = 0, pes = 0;
    static const unsigned kinds[] = {FK_ADD, FK_SUB, FK_MUL, FK_DIV, FK_SQRT, FK_TOF32, FK_TOINT};
    for (long it = 0; it < cases; it++) {
        uint32_t old_sw = rnd() & 0x47FF & ~0x3800u;  // the incoming word (no TOP bits): any C1 / PE / C3 C2 C0
        X87Lazy lz = x87_lazy_fresh(old_sw);
        const unsigned n = 1 + rnd() % 8;
        for (unsigned j = 0; j < n; j++) {
            const unsigned what = rnd() % 10;
            if (what < 6) {  // a rounding op
                const unsigned k = kinds[rnd() % 7];
                double a = operand(), b = operand(), r = 0;
                switch (k) {
                case FK_ADD: r = a + b; break;
                case FK_SUB: r = a - b; break;
                case FK_MUL: r = a * b; break;
                case FK_DIV: if (b == 0) b = 3; r = a / b; break;
                case FK_SQRT: a = fabs(a); r = sqrt(a); b = 0; break;
                case FK_TOF32: r = (double)(float)a; b = 0; break;
                default: r = nearbyint(a); b = 0; break;  // TOINT: nearest (the run's control word)
                }
                if (!(fabs(r) > 0x1p-900 && fabs(r) < 0x1p900) && r != 0) continue;  // outside the guards' band
                if (ir_fbad(k, a, b, r) && k != FK_TOF32 && k != FK_TOINT) continue;  // the guard traps: not run
                old_sw = (old_sw & ~0x200u) | ir_ferr(k, a, b, r);
                double ref;
                const double e = ir_ferr_value(k, a, b, r, &ref);
                lz = x87_lazy_round(lz, e, ref);
            } else if (what < 9) {  // a non-rounding op (fld, fxch, fchs, fst m64 ...)
                old_sw &= ~0x200u;
                lz = x87_lazy_plain(lz);
            } else {  // a compare: C3 C2 C0
                static const uint32_t ccs[4] = {0, 0x100, 0x4000, 0x4500};
                const uint32_t cc = ccs[rnd() % 4];
                old_sw = (old_sw & ~0x4700u) | cc;
                lz = x87_lazy_cc(lz, cc);
            }
            steps++;
            const uint32_t new_sw = x87_sw_make(lz);
            c1s += (old_sw >> 9) & 1, pes += (old_sw >> 5) & 1;
            if (new_sw != old_sw) {
                if (++fails <= 10) printf("X87SW FAIL case %ld step %u: old %04x new %04x (b %04x s %g v %g e %g)\n", it, j, old_sw, new_sw,
                                          lz.b, lz.s, lz.v, lz.e);
                break;
            }
        }
    }
    printf("X87SW %ld chains, %ld steps (C1 set in %ld, PE in %ld), %ld differ\n", cases, steps, c1s, pes, fails);
    printf("X87SW: %s\n", fails || !c1s || !pes ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
