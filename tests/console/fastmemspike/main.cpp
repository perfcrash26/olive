// Fastmem spike (architecture review 2, option A): can a 64 MB heap buffer (the guest RAM) be mapped at a fixed
// virtual window (plus aliases) with OSMapMemory, can a DSI handler emulate a load from an unmapped address and
// resume, does a read-only alias trap stores, and what do the accesses cost? Results over UDP ("[fastmem] ...");
// the app returns to the Wii U Menu by itself.
#include <coreinit/cache.h>
#include <coreinit/context.h>
#include <coreinit/exception.h>
#include <coreinit/memdefaultheap.h>
#include <coreinit/memorymap.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <proc_ui/procui.h>
#include <sysapp/launch.h>
#include <whb/log.h>
#include <whb/log_udp.h>
#include <whb/log_cafe.h>
#include <whb/proc.h>
#include <stdint.h>
#include <string.h>

#define LOG(...) do { WHBLogPrintf("[fastmem] " __VA_ARGS__); OSSleepTicks(OSMillisecondsToTicks(30)); } while (0)

static const uint32_t RAM = 64u << 20;
static volatile uint32_t g_faults, g_last_dar, g_last_dsisr;
static volatile bool g_trap_on;

// a DSI on a load from the window's unmapped part: put a known value in the target register, step over the
// instruction, resume (the emulator would do the MMIO read here)
static BOOL dsi_cb(OSContext *ctx)
{
    if (!g_trap_on) return FALSE;  // not ours: the OS default (crash screen)
    g_faults++;
    g_last_dar = ctx->dar, g_last_dsisr = ctx->dsisr;
    const uint32_t insn = *(const uint32_t *)ctx->srr0;
    const uint32_t op = insn >> 26, rd = (insn >> 21) & 31, xo = (insn >> 1) & 0x3FF;
    const bool is_store = (ctx->dsisr & 0x02000000u) != 0;
    if (!is_store) {
        if ((op == 31 && (xo == 534 || xo == 23)) || op == 32) ctx->gpr[rd] = 0x12345678;  // lwbrx / lwzx / lwz
    }
    ctx->srr0 += 4;
    return TRUE;
}

static uint32_t __attribute__((noinline)) ld_brx(const uint8_t *base, uint32_t off)
{
    uint32_t v;
    __asm__ volatile("lwbrx %0, %1, %2" : "=r"(v) : "b"(base), "r"(off) : "memory");
    return v;
}

int main()
{
    WHBProcInit();
    WHBLogUdpInit();
    WHBLogCafeInit();
    LOG("start");
    uint32_t vlo = 0, vsize = 0;
    OSGetMapVirtAddrRange(&vlo, &vsize);
    LOG("map virt range %08x size %08x (%u MB)", (unsigned)vlo, (unsigned)vsize, (unsigned)(vsize >> 20));
    uint32_t plo = 0, psize = 0;
    OSGetAvailPhysAddrRange(&plo, &psize);
    LOG("avail phys range %08x size %08x", (unsigned)plo, (unsigned)psize);

    uint8_t *ram = (uint8_t *)MEMAllocFromDefaultHeapEx(RAM, 0x20000);
    uint8_t *hle = (uint8_t *)MEMAllocFromDefaultHeapEx(1u << 20, 0x20000);
    LOG("heap ram %p hle %p", ram, hle);
    if (!ram || !hle) { LOG("RESULT FAIL no heap"); goto out; }
    {
        // physical contiguity of the 64 MB buffer: every 1 MB step's physical address
        const uint32_t p0 = OSEffectiveToPhysical((uint32_t)ram);
        uint32_t breaks = 0;
        for (uint32_t off = 0; off < RAM; off += 0x100000)
            if (OSEffectiveToPhysical((uint32_t)ram + off) != p0 + off) breaks++;
        LOG("ram phys %08x, contiguity breaks %u (of 64 MB steps)", (unsigned)p0, (unsigned)breaks);
        const uint32_t ph = OSEffectiveToPhysical((uint32_t)hle);
        // the window: 256 MB of virtual space (guest address & 0x0FFFFFFF lands here); align 0 (Cemu traps on others)
        const uint32_t win = OSAllocVirtAddr(0, 0x10000000u, 0);
        LOG("OSAllocVirtAddr 256 MB -> %08x", (unsigned)win);
        if (!win) { LOG("RESULT FAIL no 256 MB window"); goto out; }
        // design 1 (no aliasing): guest RAM and the HLE pool ARE fresh mappings in the window, physical pages from
        // the available range
        BOOL f1 = OSMapMemory(win, plo, RAM, OS_MAP_MEMORY_READ_WRITE);
        BOOL f2 = OSMapMemory(win + 0x0F000000u, plo + RAM, 1u << 20, OS_MAP_MEMORY_READ_WRITE);
        LOG("design 1: fresh map ram -> %08x: %d, hle -> %08x: %d", (unsigned)win, (int)f1, (unsigned)(win + 0x0F000000u), (int)f2);
        bool aliased = false;  // the window holds the heap buffer's own pages (design 2): RAM accesses go through either
        if (!f1) {  // the console has almost no free physical memory: map the heap buffer's pages instead
            const BOOL a1 = OSMapMemory(win, p0, RAM, OS_MAP_MEMORY_READ_WRITE);
            const BOOL a2 = OSMapMemory(win + 0x0F000000u, ph, 1u << 20, OS_MAP_MEMORY_READ_WRITE);
            uint32_t bad = 0;
            if (a1)
                for (uint32_t off = 0; off < RAM; off += 0x100000 + 4) {
                    *(volatile uint32_t *)(ram + off) = off ^ 0xA5A5A5A5u;
                    DCFlushRange(ram + off, 4);
                    if (*(volatile uint32_t *)(win + off) != (off ^ 0xA5A5A5A5u)) bad++;
                }
            LOG("design 2 at the window: ram map %d hle map %d, alias mismatches %u", (int)a1, (int)a2, (unsigned)bad);
            if (a2) {
                *(volatile uint32_t *)(hle + 64) = 0xC0FFEE11u;
                DCFlushRange(hle + 64, 4);
                LOG("hle alias read %08x (want c0ffee11)", (unsigned)*(volatile uint32_t *)(win + 0x0F000000u + 64));
            }
            if (!a1 || bad) { LOG("RESULT FAIL both designs"); goto out; }
            aliased = true;
        }
        {
            uint32_t bad = 0;
            for (uint32_t off = 0; off < RAM; off += 0x100000 + 4) *(volatile uint32_t *)(win + off) = off ^ 0x5A5A5A5Au;
            for (uint32_t off = 0; off < RAM; off += 0x100000 + 4) if (*(volatile uint32_t *)(win + off) != (off ^ 0x5A5A5A5Au)) bad++;
            LOG("design 1 write/read check: %u mismatches; phys of win %08x", (unsigned)bad, (unsigned)OSEffectiveToPhysical(win));
        }
        // access cost: today's checked access (heap RAM) vs fastmem (the window), 16 M loads, a 4 KB-stride walk
        {
            const uint32_t N = 16u << 20;
            uint32_t s1 = 0, s2 = 0, a = 0, slow = 0;
            OSTime t0 = OSGetTime();
            for (uint32_t i = 0; i < N; i++) {  // the JIT today: RAM range check (bits 1-5), mask, lwbrx
                a = (a + 4100) & 0x83FFFFFCu;
                if (a & 0x7C000000u) { slow++; continue; }
                s1 += ld_brx(ram, a & 0x03FFFFFFu);
            }
            OSTime t1 = OSGetTime();
            a = 0;
            for (uint32_t i = 0; i < N; i++) {  // fastmem: mask, lwbrx through the window
                a = (a + 4100) & 0x83FFFFFCu;
                s2 += ld_brx((const uint8_t *)win, a & 0x0FFFFFFFu);
            }
            OSTime t2 = OSGetTime();
            LOG("16M loads: checked %llu ms, fastmem %llu ms (sums %08x %08x, slow %u)",
                (unsigned long long)OSTicksToMilliseconds(t1 - t0), (unsigned long long)OSTicksToMilliseconds(t2 - t1),
                (unsigned)s1, (unsigned)s2, (unsigned)slow);
        }
        LOG("RESULT %s OK", aliased ? "design2" : "design1");
        // design 2 (aliasing, optional): the heap buffer's physical pages mapped at a second window
        {
            const uint32_t win2 = aliased ? 0 : OSAllocVirtAddr(0, RAM, 0);
            BOOL m = win2 ? OSMapMemory(win2, p0, RAM, OS_MAP_MEMORY_READ_WRITE) : FALSE;
            uint32_t bad = 0;
            if (m)
                for (uint32_t off = 0; off < RAM; off += 0x100000 + 4) {
                    *(volatile uint32_t *)(ram + off) = off ^ 0xA5A5A5A5u;
                    DCFlushRange(ram + off, 4);
                    if (*(volatile uint32_t *)(win2 + off) != (off ^ 0xA5A5A5A5u)) bad++;
                }
            LOG("design 2: heap alias at %08x map %d, %u mismatches", (unsigned)win2, (int)m, (unsigned)bad);
            (void)ph; (void)hle;
        }
        // a read-only alias of design 1's RAM (store trapping for code pages); stores are tested with the handler
        const uint32_t rowin = OSAllocVirtAddr(0, 0x20000, 0);
        const BOOL m3 = rowin ? OSMapMemory(rowin, aliased ? p0 : plo, 0x20000, OS_MAP_MEMORY_READ_ONLY) : FALSE;
        LOG("read-only alias %08x: %d, reads %08x (want %08x)", (unsigned)rowin, (int)m3,
            m3 ? (unsigned)*(volatile uint32_t *)(rowin + 0) : 0u, (unsigned)*(volatile uint32_t *)(win + 0));
        LOG("RESULT mapping OK; fault tests next (may crash in Cemu)");

        // DSI handler: a load from the unmapped part of the window (MMIO in the guest) emulated and resumed
        OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_DSI, dsi_cb);
        g_trap_on = true;
        LOG("load from unmapped %08x ...", (unsigned)(win + 0x0D000000u));
        uint32_t v = ld_brx((const uint8_t *)win, 0x0D000000u);
        LOG("resumed: value %08x faults %u dar %08x dsisr %08x", (unsigned)v, (unsigned)g_faults, (unsigned)g_last_dar,
            (unsigned)g_last_dsisr);
        if (m3) {
            LOG("store to the read-only alias ...");
            const uint32_t f0 = g_faults;
            *(volatile uint32_t *)(rowin + 16) = 1;
            LOG("store resumed: faults +%u dsisr %08x", (unsigned)(g_faults - f0), (unsigned)g_last_dsisr);
        }
        {
            const OSTime t0 = OSGetTime();
            uint32_t s = 0;
            for (int i = 0; i < 1000; i++) s += ld_brx((const uint8_t *)win, 0x0D000000u + 4 * i);
            const OSTime t1 = OSGetTime();
            LOG("1000 trapped loads: %llu us (%llu ns each), sum %08x", (unsigned long long)OSTicksToMicroseconds(t1 - t0),
                (unsigned long long)(OSTicksToNanoseconds(t1 - t0) / 1000), (unsigned)s);
        }
        g_trap_on = false;
        LOG("RESULT OK");
    }
out:
    LOG("done; back to the menu in 30 s");
    for (int i = 0; i < 300 && WHBProcIsRunning(); i++) OSSleepTicks(OSMillisecondsToTicks(100));
    SYSLaunchMenu();
    while (WHBProcIsRunning()) OSSleepTicks(OSMillisecondsToTicks(100));
    WHBLogUdpDeinit();
    WHBProcShutdown();
    return 0;
}
