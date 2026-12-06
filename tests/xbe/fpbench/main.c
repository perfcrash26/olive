// x87 gate and benchmark in the precision game code uses (control word 0x27F: 53-bit, round to nearest, all
// exceptions masked). Double math compiles to x87 on the Pentium III target. Prints checksums of the raw bits;
// cross-checked against native x87 (gcc -m32 -mfpmath=387 -DHOST).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifndef HOST
#include <xboxkrnl/xboxkrnl.h>
#define OUT(...) DbgPrint(__VA_ARGS__)
#else
#define OUT(...) printf(__VA_ARGS__)
#endif

static uint32_t h32(const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    while (n--) h = (h ^ *b++) * 16777619u;
    return h;
}
static uint32_t rng = 777;
static double rndd(void) { rng = rng * 1103515245u + 12345u; return (double)((rng >> 8) & 0xFFFF) / 4096.0 - 8.0; }

static double ma[24][24], mb[24][24], mc[24][24];
struct body { double x, y, z, vx, vy, vz, m; };
static struct body bodies[16];
static int ints[4000];

int main(void)
{
    unsigned short cw = 0x27F;
    __asm__ volatile("fldcw %0" : : "m"(cw));

    // matrix multiply
    for (int i = 0; i < 24; i++)
        for (int j = 0; j < 24; j++) { ma[i][j] = rndd(); mb[i][j] = rndd(); }
    for (int r = 0; r < 30; r++)
        for (int i = 0; i < 24; i++)
            for (int j = 0; j < 24; j++) {
                double s = r * 0.25;
                for (int k = 0; k < 24; k++) s += ma[i][k] * mb[k][j];
                mc[i][j] = s;
            }
    OUT("fpbench: dmatmul %08x\n", (unsigned)h32(mc, sizeof mc));

    // n-body (sqrt, divide, compare)
    for (int i = 0; i < 16; i++) {
        bodies[i].x = rndd(); bodies[i].y = rndd(); bodies[i].z = rndd();
        bodies[i].vx = rndd() * 0.01; bodies[i].vy = rndd() * 0.01; bodies[i].vz = rndd() * 0.01;
        bodies[i].m = 1.0 + (rndd() + 8.0) * 0.1;
    }
    for (int step = 0; step < 1000; step++) {
        for (int i = 0; i < 16; i++)
            for (int j = i + 1; j < 16; j++) {
                double dx = bodies[i].x - bodies[j].x, dy = bodies[i].y - bodies[j].y, dz = bodies[i].z - bodies[j].z;
                double d2 = dx * dx + dy * dy + dz * dz + 0.01;
                double mag = 0.001 / (d2 * sqrt(d2));
                bodies[i].vx -= dx * bodies[j].m * mag; bodies[i].vy -= dy * bodies[j].m * mag; bodies[i].vz -= dz * bodies[j].m * mag;
                bodies[j].vx += dx * bodies[i].m * mag; bodies[j].vy += dy * bodies[i].m * mag; bodies[j].vz += dz * bodies[i].m * mag;
            }
        for (int i = 0; i < 16; i++) {
            bodies[i].x += bodies[i].vx; bodies[i].y += bodies[i].vy; bodies[i].z += bodies[i].vz;
            if (bodies[i].x > 20.0 || bodies[i].x < -20.0) bodies[i].vx = -bodies[i].vx;
        }
    }
    OUT("fpbench: nbody %08x\n", (unsigned)h32(bodies, sizeof bodies));

    // polynomial (Horner) and conversions double <-> int (fild / fistp with truncation)
    double acc = 0;
    int64_t isum = 0;
    uint32_t swh = 2166136261u;  // x87 status word after every iteration (C0-C3, C1 rounding, PE, TOP)
    for (int i = 0; i < 100000; i++) {
        double x = (double)(i % 1000) * 0.001 - 0.5;
        double p = ((((x * 0.008333333 - 0.166666667) * x * x) + 1.0) * x);
        acc += p;
        int v = (int)(p * 100000.0);
        isum += v;
        unsigned short fsw;
        __asm__ volatile("fnstsw %0" : "=m"(fsw));
        swh = (swh ^ fsw) * 16777619u;
        ints[i % 4000] = v;
    }
    OUT("fpbench: poly %08x %d %08x\n", (unsigned)h32(&acc, 8), (int)isum, (unsigned)h32(ints, sizeof ints));

    // float <-> double, abs, negate, comparisons, min/max selection
    float fv = 1.0f;
    double best = -1e30, worst = 1e30;
    for (int i = 0; i < 20000; i++) {
        double v = rndd();
        double a = fabs(v) * (i & 1 ? -1.0 : 1.0);
        if (a > best) best = a;
        if (a < worst) worst = a;
        fv = fv * 0.999f + (float)a * 0.001f;
    }
    OUT("fpbench: misc %08x %08x %08x\n", (unsigned)h32(&best, 8), (unsigned)h32(&worst, 8), (unsigned)h32(&fv, 4));
    unsigned char env[28];
    __asm__ volatile("fnstenv %0" : "=m"(env));
    OUT("fpbench: fsw %08x env %08x\n", (unsigned)swh, (unsigned)h32(env + 4, 4));
    OUT("fpbench: fenv %08x\n", (unsigned)h32(env, 28));
    OUT("fpbench: DONE\n");
#ifndef HOST
    HalReturnToFirmware(HalQuickRebootRoutine);
#endif
    return 0;
}
