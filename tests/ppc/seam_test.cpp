// Tier 1 <-> tier 2 boundaries (scratch/olive-tier2-design.md item 6): the seam programs (seam_progs.h) on the Jit
// against the interpreter from random states, whole Cpu state and data memory compared.
//   tests/ppc/run.sh seam [cases]     prints "SEAM: PASS" / "SEAM: FAIL"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "seam_progs.h"
#include "cpu/x86_lazyflags.h"
#include "cpu/x86_cpu_eq.h"

using namespace x86;
using namespace seam;

static jit::Jit J;

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 300;
    map_ram();
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("SEAM: FAIL (jit init)\n"); return 2; }
    J.funit = J.funit_ir = true;
    const std::vector<Prog> &ps = progs();
    J.install_natives(&native_desc, 1);
    long fails = 0, ran = 0;
    for (const Prog &p : ps) {
        const uint64_t units0 = J.stats.unit_ir, drops0 = J.stats.drop_write;
        const long nat0 = g_native_calls;
        long pf = 0;
        for (long it = 0; it < cases; it++) {
            load(J, p);
            Cpu st;
            random_state(st, p);
            static uint8_t data0[0x200], fcode0[16];
            memcpy(data0, ram + DATA, 0x200);
            memcpy(fcode0, ram + F, 16);
            // the Jit (F hot: a unit; the caller tier 1)
            Cpu a = st;
            J.fu_refused_.clear();
            J.fu_hot_.insert(F);
            for (int k = 0; k < 20 && a.eip != STOP && a.fault == Fault::None; k++) J.run(a, 1000);
            static uint8_t data_a[0x200], fcode_a[16];
            memcpy(data_a, ram + DATA, 0x200);
            memcpy(fcode_a, ram + F, 16);
            // the interpreter from the same start
            memcpy(ram + DATA, data0, 0x200);
            memcpy(ram + F, fcode0, 16);
            J.invalidate(F, 16);
            put_le(ram + STACK, STOP);
            Cpu b = st;
            for (int k = 0; k < 2000 && b.eip != STOP && b.fault == Fault::None; k++) step(b);
            ran++;
            if (a.eip == STOP) a.fault = Fault::None;
            if (b.eip == STOP) b.fault = Fault::None;
            jit::materialize(a), jit::materialize(b);
            a.tsc = b.tsc;
            char why[200] = "";
            const bool same = cpu_state_eq(a, b, why, sizeof why) && !memcmp(data_a, ram + DATA, 0x200) && !memcmp(fcode_a, ram + F, 16);
            if (!same && ++pf <= 3) printf("SEAM FAIL %s case %ld: %s%s\n", p.name, it, why[0] ? why : "memory", b.eip == STOP ? "" : " (interpreter did not finish)");
        }
        const uint64_t units = J.stats.unit_ir - units0, drops = J.stats.drop_write - drops0;
        printf("SEAM %-18s %ld cases, F compiled as a unit %llu times, units dropped by writes %llu%s\n", p.name, cases,
               (unsigned long long)units, (unsigned long long)drops, pf ? " FAIL" : "");
        fails += pf;
        if (!units) printf("SEAM FAIL %s: F never ran as a unit\n", p.name), fails++;
        if (!strcmp(p.name, "native in F")) {  // every call of F reaches the native (tier 1 and the unit alike)
            const long nc = g_native_calls - nat0;
            printf("SEAM %-18s native called %ld times in %ld cases%s\n", p.name, nc, cases, nc < cases ? " FAIL" : "");
            if (nc < cases) fails++;
        }
    }
    printf("SEAM %ld cases, %ld failures\n", ran, fails);
    printf("SEAM: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
