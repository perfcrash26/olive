// fastmem (olive A): the guest RAM window and the DSI handler that resumes faults in the JIT's slow paths
#include "app/app.h"

volatile uint32_t g_fastmem_faults;  // DSI faults resumed in a slow path (FASTMEM line)
volatile uint32_t g_fastmem_emul, g_protect_fail;  // W5: window accesses emulated in the handler, failed remaps
static bool g_code_protect;
// a fast guest access that hit an unmapped window address (MMIO, open bus): resume in its slow path, which reads the
// guest address register again and calls the C helper. Exception context: a table lookup only. Anything else is a
// genuine fault (FALSE: the system's handler)
BOOL fastmem_dsi(OSContext *ctx)
{
    olive::Machine *mm = g_m;
    if (!mm || !mm->jit) return FALSE;
    const uint32_t stub = mm->jit->fault_stub(ctx->srr0);
    if (stub) {
        g_fastmem_faults++;
        // a site that keeps faulting gets patched to its stub (marker nomask: told apart when it was the RAM mirror)
        mm->jit->note_fault(ctx->srr0, (ctx->dar - (uint32_t)(uintptr_t)mm->fast_window) >> 28 == 8);
        ctx->srr0 = stub;
        return TRUE;
    }
    // W5: a window access without a slow path (x87 / SSE / cold-path forms) into a read-only granule, or one being
    // remapped: do it here through the heap mapping and step over it. Generated code reaches the window only with
    // these six byte-reversed / byte X-forms
    if (!g_code_protect || !mm->fast_window || !mm->jit->in_code(ctx->srr0)) return FALSE;
    const uint32_t off = ctx->dar - (uint32_t)(uintptr_t)mm->fast_window;
    if (off >= olive::RAM_SIZE) return FALSE;
    const uint32_t insn = *(const uint32_t *)(uintptr_t)ctx->srr0;
    if ((insn >> 26) != 31) return FALSE;
    const uint32_t r = (insn >> 21) & 31, v = ctx->gpr[r];
    uint8_t *h = mm->ram_host() + off;
    switch ((insn >> 1) & 0x3FF) {
    case 662: h[0] = (uint8_t)v, h[1] = (uint8_t)(v >> 8), h[2] = (uint8_t)(v >> 16), h[3] = (uint8_t)(v >> 24); break;  // stwbrx
    case 918: h[0] = (uint8_t)v, h[1] = (uint8_t)(v >> 8); break;                                                     // sthbrx
    case 215: h[0] = (uint8_t)v; break;                                                                                // stbx
    case 534: ctx->gpr[r] = h[0] | (uint32_t)h[1] << 8 | (uint32_t)h[2] << 16 | (uint32_t)h[3] << 24; break;          // lwbrx
    case 790: ctx->gpr[r] = h[0] | (uint32_t)h[1] << 8; break;                                                         // lhbrx
    case 87: ctx->gpr[r] = h[0]; break;                                                                                // lbzx
    default: return FALSE;
    }
    g_fastmem_emul = g_fastmem_emul + 1;
    ctx->srr0 += 4;
    return TRUE;
}

// W5 (O9 S2): one 128 KB granule of the window read-only or read / write again (Jit::set_code_protect; kit U: 0.8 us).
// Between the unmap and the map the granule faults: the handler above covers it
static void fastmem_protect(void *ctx, uint32_t off, bool ro)
{
    olive::Machine &m = *(olive::Machine *)ctx;
    if (!m.fast_window || off >= olive::RAM_SIZE) return;
    const uint32_t va = (uint32_t)(uintptr_t)m.fast_window + off;
    const uint32_t pa = OSEffectiveToPhysical((uint32_t)(uintptr_t)m.ram_host()) + off;
    OSUnmapMemory(va, 0x20000);
    if (!OSMapMemory(va, pa, 0x20000, ro ? OS_MAP_MEMORY_READ_ONLY : OS_MAP_MEMORY_READ_WRITE)) g_protect_fail = g_protect_fail + 1;
}
bool code_protect_on(olive::Machine &m)
{
    g_code_protect = true;
    if (m.jit->set_code_protect(fastmem_protect, &m)) return true;
    g_code_protect = false;
    return false;
}

// olive A (fastmem, scratch/olive-fastmem-design.md): guest RAM and the HLE pool aliased into one 256 MB virtual
// window (RAM at +0, the pool at +0x0F000000, everything else unmapped), so generated code can reach any guest RAM
// address as window + (address & 0x0FFFFFFF). Needs both buffers physically contiguous and 128 KB-aligned, and a
// working alias (Cemu maps fresh memory instead): any failure leaves fastmem off (the checked path, as before).
uint8_t *fastmem_window(olive::Machine &m, std::string &why)
{
    const uint32_t ram = (uint32_t)(uintptr_t)m.ram_host(), hle = (uint32_t)(uintptr_t)m.hle_host();
    const uint32_t pram = OSEffectiveToPhysical(ram), phle = OSEffectiveToPhysical(hle);
    for (uint32_t off = 0; off < olive::RAM_SIZE; off += 0x20000)
        if (OSEffectiveToPhysical(ram + off) != pram + off) { why = "guest RAM not physically contiguous"; return nullptr; }
    for (uint32_t off = 0; off < olive::HLE_SIZE; off += 0x20000)
        if (OSEffectiveToPhysical(hle + off) != phle + off) { why = "HLE pool not physically contiguous"; return nullptr; }
    if ((pram | phle) & 0x1FFFF) { why = "buffers not 128 KB-aligned physically"; return nullptr; }
    const uint32_t win = OSAllocVirtAddr(0, 0x10000000u, 0);  // alignment 0: Cemu traps on any other
    if (!win) { why = "no 256 MB of virtual space"; return nullptr; }
    const bool m1 = OSMapMemory(win, pram, olive::RAM_SIZE, OS_MAP_MEMORY_READ_WRITE);
    const bool m2 = m1 && OSMapMemory(win + 0x0F000000u, phle, olive::HLE_SIZE, OS_MAP_MEMORY_READ_WRITE);
    // H1: the physical view (RAM identity at +0x08000000) for window views; without it, views stay off
    const bool m3 = m2 && OSMapMemory(win + 0x08000000u, pram, olive::RAM_SIZE, OS_MAP_MEMORY_READ_WRITE);
    bool alias = m2;
    if (alias) {  // the same bytes both ways (written through the heap, read through the window), restored after
        uint8_t *const bufs[2] = {m.ram_host(), m.hle_host()};
        const uint32_t base[2] = {0, 0x0F000000u}, size[2] = {olive::RAM_SIZE, olive::HLE_SIZE};
        for (int b = 0; b < 2 && alias; b++)
            for (uint32_t off = 0; off < size[b] && alias; off += 0x100000) {
                volatile uint32_t *h = (volatile uint32_t *)(bufs[b] + off), *w = (volatile uint32_t *)(win + base[b] + off);
                const uint32_t keep = *h;
                *h = 0x5A17E000u ^ off ^ (uint32_t)b;
                DCFlushRange((void *)h, 4);
                alias = *w == (0x5A17E000u ^ off ^ (uint32_t)b);
                *h = keep;
                DCFlushRange((void *)h, 4);
            }
    }
    if (!alias) {
        if (m3) OSUnmapMemory(win + 0x08000000u, olive::RAM_SIZE);
        if (m2) OSUnmapMemory(win + 0x0F000000u, olive::HLE_SIZE);
        if (m1) OSUnmapMemory(win, olive::RAM_SIZE);
        OSFreeVirtAddr(win, 0x10000000u);
        why = !m1 ? "mapping guest RAM failed" : !m2 ? "mapping the HLE pool failed" : "no alias (Cemu)";
        return nullptr;
    }
    if (m3)  // H1: granules of the virtual view onto other RAM (the remapped XBE image); the window is not live yet
        m.fast_remap = [win, pram](uint32_t off, uint32_t ram_off, uint32_t size) {
            if (((off | ram_off | size) & 0x1FFFF) || off + size > olive::RAM_SIZE || ram_off + size > olive::RAM_SIZE) return false;
            for (uint32_t i = 0; i < size; i += 0x20000) {
                OSUnmapMemory(win + off + i, 0x20000);
                if (!OSMapMemory(win + off + i, pram + ram_off + i, 0x20000, OS_MAP_MEMORY_READ_WRITE)) return false;
            }
            return true;
        };
    // marker nomask: where the RAM mirror (guest 0x80000000, the HLE pool at 0x8F000000) lands without the mask
    const uint32_t hole = win + 0x80000000u;
    m.fast_mirror_hole = true;
    for (uint32_t off = 0; off < 0x10000000u && m.fast_mirror_hole; off += 0x20000) m.fast_mirror_hole = !OSIsAddressValid(hole + off);
    char b[160];
    snprintf(b, sizeof b, "window %08x (RAM phys %08x, HLE phys %08x%s), mirror at %08x %s", (unsigned)win, (unsigned)pram, (unsigned)phle,
             m3 ? ", physical view" : "", (unsigned)hole, m.fast_mirror_hole ? "unmapped" : "in use");
    why = b;
    return (uint8_t *)(uintptr_t)win;
}
