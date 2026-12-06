// jitbench live (scratch/olive-ir4-x87-regions.md, IR4 slice 1a): two linked guest blocks whose x87 runs hand values
// to each other, A: fld [esi] / fld [esi+4] / test eax, eax / jz B; B: fmulp / fadd [esi+8] / fstp [esi+12] /
// test eax, eax / jz A. One run() call executes 1000 iterations, so the x87 live copy works across the A -> B and
// B -> A edges. Rows: the JIT with the live copy on and off (cycles per iteration), each checked against the
// interpreter (registers, the guest FPU after the exit sync, the stored value). Results over UDP ("[olive] JITBENCHL
// ...") and to sd:/wiiu/olive/battery-jitbenchl-results.txt; back to the Wii U Menu by itself after a 30 s hold.
#include <coreinit/codegen.h>
#include <coreinit/core.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <sysapp/launch.h>
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>
#include <whb/proc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu/x86_cpu.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/jit.h"

static const uint32_t RAM = 16u << 20, CODE_A = 0x00100000, CODE_B = 0x00100100, DATA = 0x00200000, STACK = 0x00300000;
static const unsigned ITERS = 1000, INSNS = 9 * ITERS, REPS = 200;
static const double CYC_PER_TICK = 20.0;  // Espresso: core 1243.125 MHz, time base 62.15625 MHz
static uint8_t *g_ram;
static FILE *g_res;

#define LOG(...)                                                                         \
    do {                                                                                 \
        char b_[320];                                                                    \
        snprintf(b_, sizeof b_, __VA_ARGS__);                                            \
        WHBLogPrintf("[olive] JITBENCHL %s", b_);                                        \
        if (g_res) fprintf(g_res, "JITBENCHL %s\n", b_), fflush(g_res);                  \
        OSSleepTicks(OSMillisecondsToTicks(20));                                         \
    } while (0)

static inline uint64_t tb() { return __builtin_ppc_get_timebase(); }
static void w32(uint32_t a, uint32_t v) { g_ram[a] = (uint8_t)v, g_ram[a + 1] = (uint8_t)(v >> 8), g_ram[a + 2] = (uint8_t)(v >> 16), g_ram[a + 3] = (uint8_t)(v >> 24); }
static void wf(uint32_t a, float f) { uint32_t u; memcpy(&u, &f, 4); w32(a, u); }
static uint32_t fnv(uint32_t h, const void *p, size_t n) { const uint8_t *b = (const uint8_t *)p; for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u; return h; }

static void setup(x86::Cpu &c, x86::Memory *mem)
{
    static const uint8_t a[] = {0xD9, 0x06, 0xD9, 0x46, 0x04, 0x85, 0xC0, 0x0F, 0x84};  // fld [esi]; fld [esi+4]; test; jz rel32
    static const uint8_t b[] = {0xDE, 0xC9, 0xD8, 0x46, 0x08, 0xD9, 0x5E, 0x0C, 0x85, 0xC0, 0x0F, 0x84};  // fmulp; fadd; fstp; test; jz
    memcpy(g_ram + CODE_A, a, sizeof a);
    w32(CODE_A + sizeof a, CODE_B - (CODE_A + sizeof a + 4));
    memcpy(g_ram + CODE_B, b, sizeof b);
    w32(CODE_B + sizeof b, CODE_A - (CODE_B + sizeof b + 4));
    wf(DATA, 1.5f), wf(DATA + 4, 2.0f), wf(DATA + 8, 0.25f), w32(DATA + 12, 0);
    memset(&c, 0, sizeof c);
    c.eflags = 2;
    c.fpu.cw = 0x027F;  // 53-bit precision, nearest, masked: the x87 runs' condition
    c.fpu.empty = 0xFF;
    c.r[x86::ESI] = DATA, c.r[x86::ESP] = STACK, c.r[x86::EAX] = 0;
    c.eip = CODE_A;
    c.mem = mem;
}
// registers, eip, the guest FPU, the stored value; not EFLAGS (the loop's test flags are dead, so the JIT does not
// store them: the interpreter's EFLAGS are not comparable)
static uint32_t state_hash(x86::Cpu c)
{
    uint32_t h = 2166136261u;
    h = fnv(h, c.r, sizeof c.r), h = fnv(h, &c.eip, 4);
    const uint32_t f[3] = {c.fpu.sw, c.fpu.top, c.fpu.empty};
    h = fnv(h, f, sizeof f);
    for (int i = 0; i < 8; i++)
        if (!(c.fpu.empty & (1u << i))) h = fnv(h, &c.fpu.st[i].sig, 8), h = fnv(h, &c.fpu.st[i].se, 2);
    return fnv(h, g_ram + DATA, 16);
}

static int bench_thread(int, const char **)
{
    const OSTime t0 = OSGetSystemTime();
    g_ram = (uint8_t *)aligned_alloc(0x20000, RAM + 64);
    if (!g_ram) { LOG("RESULT FAIL no memory"); return 0; }
    memset(g_ram, 0, RAM);
    static x86::Memory mem;
    mem.map(0, RAM, g_ram);
    static x86::jit::Jit jit;
    if (!jit.init(mem, g_ram, 0, RAM, 4u << 20)) { LOG("RESULT FAIL jit init"); return 0; }
    jit.x87_runs = true;  // the console runner's JIT settings
    jit.overrun = true;
    LOG("start: %u iterations a run() call (%u guest instructions), %u calls, core %d", ITERS, INSNS, REPS, (int)OSGetCoreId());
    double cyc[2] = {};
    for (int live = 1; live >= 0; live--) {
        jit.x87_live = live != 0;
        jit.flush_all();
        x86::Cpu c;
        setup(c, &mem);
        jit.run(c, INSNS);  // compiles, then the checked run
        setup(c, &mem);
        const uint64_t ran = jit.run(c, INSNS);  // the slice may end past INSNS (overrun: at a block end)
        const uint32_t hj = state_hash(c);
        x86::Cpu ci;  // the interpreter, the same number of instructions
        setup(ci, &mem);
        for (uint64_t i = 0; i < ran; i++) x86::step(ci);
        const uint32_t hi = state_hash(ci);
        const uint64_t s = tb();
        for (unsigned r = 0; r < REPS; r++) {
            setup(c, &mem);
            jit.run(c, INSNS);
        }
        cyc[live] = (double)(tb() - s) * CYC_PER_TICK / ((double)REPS * ITERS);
        if (hj != hi) {
            x86::Cpu a = c, b = ci;
            x86::jit::materialize(a), x86::jit::materialize(b);
            LOG("  jit:  eip %08x eax %08x esi %08x efl %03x sw %04x top %u empty %02x st %016llx/%04x mem %08x %08x",
                (unsigned)a.eip, (unsigned)a.r[0], (unsigned)a.r[6], (unsigned)(a.eflags & 0x8D5), a.fpu.sw, a.fpu.top, a.fpu.empty,
                (unsigned long long)a.fpu.st[a.fpu.top].sig, a.fpu.st[a.fpu.top].se, *(uint32_t *)(g_ram + DATA + 12), *(uint32_t *)(g_ram + DATA + 8));
            LOG("  int:  eip %08x eax %08x esi %08x efl %03x sw %04x top %u empty %02x st %016llx/%04x", (unsigned)b.eip, (unsigned)b.r[0],
                (unsigned)b.r[6], (unsigned)(b.eflags & 0x8D5), b.fpu.sw, b.fpu.top, b.fpu.empty, (unsigned long long)b.fpu.st[b.fpu.top].sig,
                b.fpu.st[b.fpu.top].se);
        }
        LOG("live copy %s: %.1f cycles an iteration (two x87 runs, 9 guest instructions) | check %s (jit %08x interpreter %08x)",
            live ? "on" : "off", cyc[live], hj == hi ? "MATCH" : "DIFF", (unsigned)hj, (unsigned)hi);
    }
    LOG("live copy saves %.1f cycles an iteration (%.0f %%)", cyc[0] - cyc[1], cyc[0] > 0 ? 100.0 * (cyc[0] - cyc[1]) / cyc[0] : 0.0);
    LOG("RESULT done in %llu ms", (unsigned long long)OSTicksToMilliseconds(OSGetSystemTime() - t0));
    return 0;
}

int main()
{
    WHBProcInit();
    WHBLogUdpInit();
    WHBLogCafeInit();
    g_res = fopen("/vol/external01/wiiu/olive/battery-jitbenchl-results.txt", "a");
    static OSThread th;
    static uint8_t stack[1 << 20] __attribute__((aligned(16)));
    if (OSCreateThread(&th, bench_thread, 0, nullptr, stack + sizeof stack, sizeof stack, 16,
                       (OSThreadAttributes)(1u << OSGetCodegenCore()))) {
        OSResumeThread(&th);
        int rc;
        OSJoinThread(&th, &rc);
    } else {
        LOG("RESULT FAIL no thread");
    }
    if (g_res) fclose(g_res), g_res = nullptr;
    WHBLogPrintf("[olive] JITBENCHL back to the menu in 30 s");
    for (int i = 0; i < 300 && WHBProcIsRunning(); i++) OSSleepTicks(OSMillisecondsToTicks(100));
    SYSLaunchMenu();
    while (WHBProcIsRunning()) OSSleepTicks(OSMillisecondsToTicks(100));
    WHBLogUdpDeinit();
    WHBProcShutdown();
    return 0;
}
