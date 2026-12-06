// Fastmem spike 2 (scratch/olive-fastmem-design.md, v2): can the fastmem window be assembled from adjacent pieces
// that point at different physical pages, at 64 KB and at 4 KB granularity? Halo's image sits at guest 0x10000 on
// 64 KB-aligned pages elsewhere in RAM (xbe_remap), so the window would be: [0, 0x10000) RAM, then the image's
// range -> its own pages, then the rest of RAM. Results over UDP ("[olive] SPIKE2 ..."); back to the menu by itself.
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
#include <stdint.h>

#define LOG(...) do { WHBLogPrintf("[olive] SPIKE2 " __VA_ARGS__); OSSleepTicks(OSMillisecondsToTicks(30)); } while (0)

static const uint32_t RAM = 64u << 20;

// map [win + voff, +size) -> phys; true if OSMapMemory took it
static bool map(uint32_t win, uint32_t voff, uint32_t phys, uint32_t size)
{
    return OSMapMemory(win + voff, phys, size, OS_MAP_MEMORY_READ_WRITE) != 0;
}

// bytes written through the heap at `hoff` read back through the window at `voff` (every 4 KB of `size`)
static uint32_t mismatches(uint8_t *heap, uint32_t win, uint32_t voff, uint32_t hoff, uint32_t size)
{
    uint32_t bad = 0;
    for (uint32_t o = 0; o < size; o += 0x1000) {
        volatile uint32_t *h = (volatile uint32_t *)(heap + hoff + o), *w = (volatile uint32_t *)(win + voff + o);
        const uint32_t v = 0xC0DE0000u ^ (hoff + o);
        *h = v;
        DCFlushRange((void *)h, 4);
        if (*w != v) bad++;
    }
    return bad;
}

// one layout at granularity g: [0, g) RAM identity, [g, g + span) -> RAM at `remap`, the rest identity
static void layout(uint8_t *ram, uint32_t p0, uint32_t g, uint32_t span, uint32_t remap)
{
    const uint32_t win = OSAllocVirtAddr(0, 0x10000000u, 0);
    if (!win) { LOG("g %05x: no window", (unsigned)g); return; }
    const bool a = map(win, 0, p0, g);
    const bool b = map(win, g, p0 + remap, span);
    const bool c = map(win, g + span, p0 + g + span, RAM - g - span);
    const uint32_t ma = a ? mismatches(ram, win, 0, 0, g) : 0;
    const uint32_t mb = b ? mismatches(ram, win, g, remap, span) : 0;
    const uint32_t mc = c ? mismatches(ram, win, g + span, g + span, 0x400000) : 0;
    LOG("g %05x span %07x remap %07x: maps %d %d %d, mismatches %u %u %u -> %s", (unsigned)g, (unsigned)span,
        (unsigned)remap, (int)a, (int)b, (int)c, (unsigned)ma, (unsigned)mb, (unsigned)mc,
        a && b && c && !ma && !mb && !mc ? "OK" : "FAIL");
    if (c) OSUnmapMemory(win + g + span, RAM - g - span);
    if (b) OSUnmapMemory(win + g, span);
    if (a) OSUnmapMemory(win, g);
    OSFreeVirtAddr(win, 0x10000000u);
}

int main()
{
    WHBProcInit();
    WHBLogUdpInit();
    WHBLogCafeInit();
    LOG("start");
    uint8_t *ram = (uint8_t *)MEMAllocFromDefaultHeapEx(RAM, 0x20000);
    if (!ram) { LOG("RESULT FAIL no heap"); goto out; }
    {
        const uint32_t p0 = OSEffectiveToPhysical((uint32_t)ram);
        uint32_t breaks = 0;
        for (uint32_t o = 0; o < RAM; o += 0x10000)
            if (OSEffectiveToPhysical((uint32_t)ram + o) != p0 + o) breaks++;
        LOG("heap %p phys %08x, contiguity breaks %u", ram, (unsigned)p0, (unsigned)breaks);
        // Halo-like: a 2.5 MB image at 0x10000 on pages at 40 MB (64 KB granularity), then the same at 4 KB, and an
        // odd 64 KB remap target (not 128 KB-aligned) to check the physical side too
        layout(ram, p0, 0x20000, 0x280000, 0x2800000);  // control: 128 KB pieces (the granularity spike 1 used)
        layout(ram, p0, 0x10000, 0x280000, 0x2800000);
        layout(ram, p0, 0x10000, 0x280000, 0x2810000);
        layout(ram, p0, 0x1000, 0x281000, 0x2801000);
        LOG("RESULT done");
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
