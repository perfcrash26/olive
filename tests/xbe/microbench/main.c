// Micro-benchmarks, one kernel per run: D:\kernel.txt names it (each gate has its own file tree). The gate checks
// the checksum; the suite's per-gate times give the cost of each JIT path on the hardware.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <xboxkrnl/xboxkrnl.h>

#define N 400000
static volatile uint32_t sink;
static uint32_t arr[4096], arr2[4096];
static uint8_t big[1 << 16], big2[1 << 16];

__attribute__((noinline)) static uint32_t f_add(uint32_t a, uint32_t b) { return a * 3 + b; }
__attribute__((noinline)) static uint32_t f_xor(uint32_t a, uint32_t b) { return (a ^ b) + 7; }
typedef uint32_t (*fn)(uint32_t, uint32_t);

static uint32_t k_alu(void)
{
    uint32_t a = 1, b = 2, c = 3;
    for (int i = 0; i < N * 4; i++) { a += b ^ c; b = (b << 3) | (b >> 29); c -= a >> 2; }
    return a ^ b ^ c;
}
static uint32_t k_mem(void)
{
    uint32_t s = 0;
    for (int r = 0; r < N / 512; r++)
        for (int i = 0; i < 4096; i++) { arr2[i] = arr[i] + r; s += arr2[(i * 7) & 4095]; }
    return s;
}
static uint32_t k_call(void)
{
    fn t[2] = {f_add, f_xor};
    uint32_t v = 1;
    for (int i = 0; i < N; i++) v = t[i & 1](v, (uint32_t)i);
    return v;
}
static uint32_t k_switch(void)
{
    uint32_t v = 7;
    for (int i = 0; i < N * 2; i++) {
        switch ((v >> 3) % 7) {
        case 0: v = v * 5 + 1; break;
        case 1: v ^= v << 7; break;
        case 2: v += 0x9E3779B9u; break;
        case 3: v = (v >> 11) | (v << 21); break;
        case 4: v -= i; break;
        case 5: v = ~v; break;
        default: v += v >> 3; break;
        }
    }
    return v;
}
static uint32_t k_sse(void)
{
    float a = 1.0f, b = 0.999f, c = 0.5f;
    for (int i = 0; i < N * 2; i++) { a = a * b + c; c = c * 0.75f + 0.125f; }
    uint32_t r;
    memcpy(&r, &a, 4);
    return r;
}
static uint32_t k_x87(void)
{
    unsigned short cw = 0x27F;
    __asm__ volatile("fldcw %0" : : "m"(cw));
    double a = 1.0, b = 0.999, c = 0.5;
    for (int i = 0; i < N * 2; i++) { a = a * b + c; c = c * 0.75 + 0.125; }
    uint64_t r;
    memcpy(&r, &a, 8);
    return (uint32_t)(r ^ (r >> 32));
}
static uint32_t k_rep(void)
{
    uint32_t s = 0;
    for (int r = 0; r < 100; r++) {
        memcpy(big2, big, sizeof big);
        memset(big + (r & 1023), r, 1024);
        s += big2[r & 0xFFFF];
    }
    return s;
}
static uint32_t k_adc(void)
{
    uint64_t a = 1, b = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < N * 2; i++) { a += b; b ^= a << 1; a -= (uint64_t)i; }
    return (uint32_t)(a ^ (a >> 32) ^ b);
}

int main(void)
{
    for (int i = 0; i < 4096; i++) arr[i] = (uint32_t)i * 2654435761u;
    for (int i = 0; i < (int)sizeof big; i++) big[i] = (uint8_t)(i * 7);
    char name[32] = "";
    FILE *f = fopen("D:\\kernel.txt", "r");
    if (f) { if (!fgets(name, sizeof name, f)) name[0] = 0; fclose(f); }
    for (char *p = name; *p; p++) if (*p == '\n' || *p == '\r') *p = 0;
    static const struct { const char *n; uint32_t (*k)(void); } ks[] = {
        {"alu", k_alu}, {"mem", k_mem}, {"call", k_call}, {"switch", k_switch},
        {"sse", k_sse}, {"x87", k_x87}, {"rep", k_rep}, {"adc", k_adc},
    };
    for (unsigned i = 0; i < sizeof ks / sizeof ks[0]; i++)
        if (!strcmp(name, ks[i].n)) {
            uint32_t r = ks[i].k();
            DbgPrint("microbench: %s %08x\n", name, (unsigned)r);
            HalReturnToFirmware(HalQuickRebootRoutine);
        }
    DbgPrint("microbench: unknown kernel '%s'\n", name);
    HalReturnToFirmware(HalQuickRebootRoutine);
    return 1;
}
