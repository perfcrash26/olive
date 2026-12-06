// Espresso microbenchmarks (measurement plan step 1, I6): the cost model's constants on the console, measured on
// core 1 (the core that runs the guest). Each test reports ns and cycles (1.243 GHz) per operation over UDP
// ("[espbench] ...") and into sd:/wiiu/olive/espbench-results.txt; the app returns to the Wii U Menu by itself.
// Tests: load latency by working-set size (dependent chase), TLB misses (one line per 4 KB page, heap vs an
// OSMapMemory window like olive's fastmem window), lwbrx / stwbrx, indirect calls, branch mispredicts, mffs /
// mtfsf, FP latency, store misses with and without dcbz, dcbt issue cost, mftb, and stores to lines another core
// is reading (core 2 reader thread).
#include <coreinit/cache.h>
#include <coreinit/memdefaultheap.h>
#include <coreinit/memorymap.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <sysapp/launch.h>
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>
#include <whb/proc.h>
#include <initializer_list>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static FILE *g_out;
static void out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void out(const char *fmt, ...)
{
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    WHBLogPrintf("[espbench] %s", b);
    if (g_out) fprintf(g_out, "%s\n", b), fflush(g_out);
    OSSleepTicks(OSMillisecondsToTicks(20));  // UDP drops bursts
}
static inline uint32_t tb()
{
    uint32_t t;
    __asm__ volatile("mftb %0" : "=r"(t));
    return t;
}
// timebase 62.15 MHz, core clock 1.243 GHz: 20 cycles a tick
static void report(const char *what, uint32_t ticks, uint64_t ops)
{
    const double ns = (double)ticks * 1e9 / 62150000.0 / (double)ops;
    out("%-44s %8.2f ns %7.1f cycles  (%llu ops)", what, ns, ns * 1.243, (unsigned long long)ops);
}

// ---- dependent load chase over `bytes` (one pointer a 32-byte line, random order, `stride` between lines)
static uint32_t chase(uint8_t *buf, uint32_t lines, uint32_t stride, uint32_t steps)
{
    // build a random cycle through the lines
    static uint32_t idx[1 << 16];
    for (uint32_t i = 0; i < lines; i++) idx[i] = i;
    uint32_t s = 12345;
    for (uint32_t i = lines - 1; i > 0; i--) {
        s = s * 1103515245u + 12345u;
        const uint32_t j = (s >> 8) % (i + 1), t = idx[i];
        idx[i] = idx[j], idx[j] = t;
    }
    for (uint32_t i = 0; i < lines; i++) *(uint8_t **)(buf + idx[i] * stride) = buf + idx[(i + 1) % lines] * stride;
    DCFlushRange(buf, lines * stride);
    uint8_t *p = buf + idx[0] * stride;
    for (uint32_t i = 0; i < lines; i++) p = *(uint8_t **)p;  // warm (caches / TLB as far as they hold)
    const uint32_t t0 = tb();
    for (uint32_t i = 0; i < steps; i++) p = *(uint8_t **)p;
    const uint32_t t1 = tb();
    if (!p) out("(never)");
    return t1 - t0;
}

static volatile uint32_t g_reader_on, g_reader_stop, g_sink;
static uint8_t *g_shared;
static int reader_main(int, const char **)
{
    while (!g_reader_stop) {
        if (!g_reader_on) { OSSleepTicks(OSMicrosecondsToTicks(100)); continue; }
        uint32_t a = 0;
        for (uint32_t k = 0; k < 4096; k += 32) a += *(volatile uint32_t *)(g_shared + k);
        g_sink = a;
    }
    return 0;
}
static uint8_t g_reader_stack[64 << 10] __attribute__((aligned(16)));
static OSThread g_reader;

static void __attribute__((noinline)) empty_fn() { __asm__ volatile("" ::: "memory"); }

static void run_all()
{
    out("start: core %u", (unsigned)OSGetThreadAffinity(OSGetCurrentThread()));
    uint8_t *buf = (uint8_t *)MEMAllocFromDefaultHeapEx(16u << 20, 0x20000);
    if (!buf) { out("alloc failed"); return; }

    // mftb itself
    {
        uint32_t t0 = tb(), x = 0;
        for (int i = 0; i < 100000; i++) x += tb();
        g_sink = x;
        report("mftb", tb() - t0, 100000);
    }
    // load latency by working set (dependent chase, random line order, 32-byte stride: few pages)
    for (uint32_t kb : {8u, 24u, 64u, 256u, 1024u, 1536u, 4096u, 12288u}) {
        const uint32_t lines = kb * 1024 / 32;
        char w[64];
        snprintf(w, sizeof w, "load chase %5u KB (32 B stride)", kb);
        report(w, chase(buf, lines > 65536 ? 65536 : lines, 32 * (lines > 65536 ? lines / 65536 : 1), 2000000), 2000000);
    }
    // TLB: one line per page (stride 4 KB + 64 so lines spread over cache sets); the lines fit the caches up to
    // 1024 pages, so the time above the L1 / L2 chase is the page translation
    for (uint32_t pages : {16u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        char w[64];
        snprintf(w, sizeof w, "TLB chase heap %4u pages (4 KB + 64)", pages);
        report(w, chase(buf, pages, 4096 + 64, 1000000), 1000000);
    }
    // the same through an OSMapMemory window over the same physical memory (olive's fastmem window is one)
    {
        const uint32_t phys = OSEffectiveToPhysical((uint32_t)buf);
        const uint32_t win = OSAllocVirtAddr(0, 16u << 20, 0);
        if (win && OSMapMemory(win, phys, 16u << 20, OS_MAP_MEMORY_READ_WRITE)) {
            for (uint32_t pages : {16u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
                char w[64];
                snprintf(w, sizeof w, "TLB chase window %4u pages (4 KB + 64)", pages);
                report(w, chase((uint8_t *)win, pages, 4096 + 64, 1000000), 1000000);
            }
            OSUnmapMemory(win, 16u << 20);
            OSFreeVirtAddr(win, 16u << 20);
        } else
            out("window map failed (win %08x)", (unsigned)win);
    }
    // lwz vs lwbrx / stw vs stwbrx throughput (independent, L1 hits)
    {
        volatile uint32_t *p = (volatile uint32_t *)buf;
        uint32_t t0 = tb(), a = 0;
        for (int i = 0; i < 1000000; i++) a += p[i & 1023];
        report("lwz (L1, independent)", tb() - t0, 1000000);
        t0 = tb();
        for (int i = 0; i < 1000000; i++) {
            uint32_t v;
            __asm__ volatile("lwbrx %0,%1,%2" : "=r"(v) : "b"(buf), "r"((i & 1023) * 4) : "memory");
            a += v;
        }
        report("lwbrx (L1, independent)", tb() - t0, 1000000);
        t0 = tb();
        for (int i = 0; i < 1000000; i++) p[i & 1023] = i;
        report("stw (L1)", tb() - t0, 1000000);
        t0 = tb();
        for (int i = 0; i < 1000000; i++) __asm__ volatile("stwbrx %0,%1,%2" : : "r"(i), "b"(buf), "r"((i & 1023) * 4) : "memory");
        report("stwbrx (L1)", tb() - t0, 1000000);
        g_sink = a;
    }
    // indirect call (mtctr + bctrl to an empty function)
    {
        void (*volatile f)() = empty_fn;
        uint32_t t0 = tb();
        for (int i = 0; i < 1000000; i++) f();
        report("indirect call + return (empty)", tb() - t0, 1000000);
    }
    // branches: predictable vs random (data-dependent)
    {
        uint32_t s = 1, a = 0, t0 = tb();
        for (int i = 0; i < 1000000; i++) { if (i & 0x40000) a++; else a += 3; }
        const uint32_t pred = tb() - t0;
        t0 = tb();
        for (int i = 0; i < 1000000; i++) {
            s = s * 1103515245u + 12345u;
            if (s & 0x10000) a++; else a += 3;
        }
        const uint32_t rnd = tb() - t0;
        t0 = tb();
        for (int i = 0; i < 1000000; i++) { s = s * 1103515245u + 12345u; a += (s & 0x10000) ? 1 : 3; }
        const uint32_t base = tb() - t0;
        g_sink = a;
        report("branch loop, predictable", pred, 1000000);
        report("branch loop, random (incl. LCG)", rnd, 1000000);
        report("same LCG loop, branch-free (baseline)", base, 1000000);
    }
    // FPSCR: mffs, mtfsf, mtfsb0
    {
        double f = 0;
        uint32_t t0 = tb();
        for (int i = 0; i < 100000; i++) __asm__ volatile("mffs %0" : "=f"(f));
        report("mffs", tb() - t0, 100000);
        t0 = tb();
        for (int i = 0; i < 100000; i++) __asm__ volatile("mtfsf 0xff,%0" : : "f"(f));
        report("mtfsf 0xff", tb() - t0, 100000);
        t0 = tb();
        for (int i = 0; i < 100000; i++) __asm__ volatile("mtfsb0 6");
        report("mtfsb0", tb() - t0, 100000);
    }
    // FP latency (dependent fadd / fmul chains)
    {
        double x = 1.0000001, y = 1.0;
        uint32_t t0 = tb();
        for (int i = 0; i < 1000000; i++) __asm__ volatile("fadd %0,%0,%1" : "+f"(y) : "f"(x));
        report("fadd dependent", tb() - t0, 1000000);
        t0 = tb();
        for (int i = 0; i < 1000000; i++) __asm__ volatile("fmul %0,%0,%1" : "+f"(y) : "f"(x));
        report("fmul dependent", tb() - t0, 1000000);
        g_sink = (uint32_t)y;
    }
    // store misses: one word a line into a flushed 4 MB buffer, with and without dcbz first
    {
        const uint32_t B = 4u << 20;
        DCFlushRange(buf, B);
        uint32_t t0 = tb();
        for (uint32_t k = 0; k < B; k += 32) *(volatile uint32_t *)(buf + k) = k;
        report("store miss (one word a cold line)", tb() - t0, B / 32);
        DCFlushRange(buf, B);
        t0 = tb();
        for (uint32_t k = 0; k < B; k += 32) {
            __asm__ volatile("dcbz 0,%0" : : "r"(buf + k) : "memory");
            *(volatile uint32_t *)(buf + k) = k;
        }
        report("dcbz + store (a cold line)", tb() - t0, B / 32);
        DCFlushRange(buf, B);
        t0 = tb();
        for (uint32_t k = 0; k < 32 * 64; k += 32) __asm__ volatile("dcbt 0,%0" : : "r"(buf + k) : "memory");
        const uint32_t issue = tb() - t0;
        report("dcbt issue x64 (cold lines), each", issue, 64);
        t0 = tb();
        uint32_t a = 0;
        for (uint32_t k = 0; k < 32 * 64; k += 32) a += *(volatile uint32_t *)(buf + k);
        report("loads after those dcbt, each", tb() - t0, 64);
        DCFlushRange(buf, B);
        t0 = tb();
        for (uint32_t k = 0; k < 32 * 64; k += 32) a += *(volatile uint32_t *)(buf + k);
        report("loads of cold lines (no dcbt), each", tb() - t0, 64);
        g_sink = a;
    }
    // stores to lines core 2 keeps reading (coherence), against the same stores with the reader idle
    {
        g_shared = buf + (8u << 20);
        memset(g_shared, 0, 4096);
        OSCreateThread(&g_reader, reader_main, 0, nullptr, g_reader_stack + sizeof g_reader_stack, sizeof g_reader_stack, 16,
                       OS_THREAD_ATTRIB_AFFINITY_CPU2);
        OSResumeThread(&g_reader);
        OSSleepTicks(OSMillisecondsToTicks(10));
        uint32_t t0 = tb();
        for (int r = 0; r < 2000; r++)
            for (uint32_t k = 0; k < 4096; k += 32) *(volatile uint32_t *)(g_shared + k) = r;
        report("store, 4 KB lines, reader idle", tb() - t0, 2000 * 128);
        g_reader_on = 1;
        OSSleepTicks(OSMillisecondsToTicks(5));
        t0 = tb();
        for (int r = 0; r < 2000; r++)
            for (uint32_t k = 0; k < 4096; k += 32) *(volatile uint32_t *)(g_shared + k) = r;
        report("store, 4 KB lines, core 2 reading them", tb() - t0, 2000 * 128);
        g_reader_on = 0, g_reader_stop = 1;
        OSJoinThread(&g_reader, nullptr);
    }
    MEMFreeToDefaultHeap(buf);
    out("done");
}

static int bench_main(int, const char **)
{
    run_all();
    return 0;
}
static uint8_t g_stack[256 << 10] __attribute__((aligned(16)));
static OSThread g_thread;

int main()
{
    WHBProcInit();
    WHBLogUdpInit();
    WHBLogCafeInit();
    g_out = fopen("fs:/vol/external01/wiiu/olive/espbench-results.txt", "w");
    // run on core 1, as the emulator's guest thread does
    OSCreateThread(&g_thread, bench_main, 0, nullptr, g_stack + sizeof g_stack, sizeof g_stack, 16, OS_THREAD_ATTRIB_AFFINITY_CPU1);
    OSResumeThread(&g_thread);
    OSJoinThread(&g_thread, nullptr);
    if (g_out) fclose(g_out);
    for (int i = 0; i < 300 && WHBProcIsRunning(); i++) OSSleepTicks(OSMillisecondsToTicks(100));
    SYSLaunchMenu();
    while (WHBProcIsRunning()) OSSleepTicks(OSMillisecondsToTicks(100));
    WHBLogUdpDeinit();
    WHBProcShutdown();
    return 0;
}
