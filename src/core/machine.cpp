#include "core/machine.h"
#include "common/ledger.h"
#include "core/kernel_internal.h"  // export_info (fast kernel calls)
#include "common/log.h"
#include "common/prof.h"

#include "jit/jit.h"
#include "video/wait_probe.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace olive {

Machine::Machine() : ram_(RAM_SIZE + RAM_ALIGN + 16, 0), hle_(HLE_SIZE + 16 + RAM_ALIGN, 0), page_used_(RAM_SIZE / PAGE, 0)
{
    // guest RAM starts on a 128 KB boundary, so guest surfaces keep their alignment for a host GPU (GX2)
    ram_base_ = ram_.data() + ((RAM_ALIGN - ((uintptr_t)ram_.data() & (RAM_ALIGN - 1))) & (RAM_ALIGN - 1));
    hle_base_ = hle_.data() + ((RAM_ALIGN - ((uintptr_t)hle_.data() & (RAM_ALIGN - 1))) & (RAM_ALIGN - 1));
    mem.map(0, RAM_SIZE, ram_base_);
    mem.map(CONTIG_BASE, RAM_SIZE, ram_base_);  // contiguous-memory alias
    mem.map(FB_APERTURE, RAM_SIZE, ram_base_);  // GPU aperture alias (linear: tile regions are not modelled)
    mem.map(HLE_BASE, HLE_SIZE, hle_base_);
    mem.io_ctx = this;  // port I/O callbacks (port_in / port_out)
    gpu.ram = ram_base_;
    gpu.ram_size = RAM_SIZE;
    gpu.now_ns = [this] { return time_100ns() * 100; };
    ac97.ram = ram_base_;
    if (const char *s = getenv("OLIVE_AC97STA")) ac97.sta_irq = atoi(s) != 0;  // host A/B (0: as marker noac97sta)
    if (const char *s = getenv("OLIVE_WAITFAST")) wait_fast = atoi(s) != 0;  // host A/B (0: as marker nowaitfast)
    usb.ram = ram_base_;
    usb.ram_size = RAM_SIZE;
    usb.hle = hle_base_;
    usb.hle_phys = HLE_BASE & 0x7FFFFFFFu;
    usb.hle_size = HLE_SIZE;
    ac97.ram_size = RAM_SIZE;
    mem.map_mmio({NV2A_BASE, NV2A_SIZE, &gpu,
                  [](void *g, uint32_t a, unsigned n) { return static_cast<Nv2a *>(g)->read(a - NV2A_BASE, n); },
                  [](void *g, uint32_t a, unsigned n, uint32_t v) { static_cast<Nv2a *>(g)->write(a - NV2A_BASE, n, v); }});
    // MCPX devices (APU 0xFE800000, AC97 0xFEC00000, USB 0xFED00000/0xFED08000, NIC 0xFEF00000): not emulated
    // yet. Reads return 0 (no device revision, no status), so drivers find nothing; writes are dropped.
    mem.map_mmio({0xFE800000u, 0x00800000u, this,
                  [](void *mm, uint32_t a, unsigned n) {
                      Machine &m = *static_cast<Machine *>(mm);
                      if (a - Ac97::BASE < Ac97::SIZE) return m.ac97.read(a - Ac97::BASE, n);
                      if (a - Ohci::BASE < Ohci::SIZE) {
                          uint32_t v = m.usb.read((a - Ohci::BASE) & ~3u);
                          return n == 4 ? v : (v >> (8 * (a & 3))) & (n == 2 ? 0xFFFFu : 0xFFu);
                      }
                      if (a - 0xFE800000u < 0x80000u) return m.apu_read(a - 0xFE800000u, n);
                      m.mcpx_note(a, false);
                      return 0u;
                  },
                  [](void *mm, uint32_t a, unsigned n, uint32_t v) {
                      Machine &m = *static_cast<Machine *>(mm);
                      if (a - Ac97::BASE < Ac97::SIZE) m.ac97.write(a - Ac97::BASE, n, v);
                      else if (a - Ohci::BASE < Ohci::SIZE) m.usb.write((a - Ohci::BASE) & ~3u, v);
                      else if (a - 0xFE800000u < 0x80000u) m.apu_write(a - 0xFE800000u, n, v);
                      else m.mcpx_note(a, true);
                  }});
    // kernel thunks: "ud2; dw ordinal" so the interpreter stops on entry
    for (uint32_t o = 0; o <= MAX_ORDINAL + 1; o++) {
        uint8_t *p = hle_base_ + 4 * o;
        p[0] = 0x0F;
        p[1] = 0x0B;
        p[2] = (uint8_t)o;
        p[3] = (uint8_t)(o >> 8);
    }
    phys_reserve(0, 0x10000);  // low memory: never handed out
    boot_time = 0x01D5000000000000ull;  // a fixed, recent-looking FILETIME so runs are reproducible
    setup_kernel_data();
    // no drive letters at boot: like the retail kernel, the title (XAPI / nxdk) mounts D:, C:, E:
}

Machine::~Machine() = default;


bool Machine::enable_jit()
{
#if defined(__powerpc__) || defined(__PPC__)
    if (jit) return true;
    jit.reset(new x86::jit::Jit());
    uint32_t code_bytes = 32u << 20;  // the whole codegen area on the console (32 MB; Cemu gives 16)
    if (const char *s = getenv("OLIVE_JIT_CODE_KB")) code_bytes = (uint32_t)atoi(s) << 10;  // debugging: force flushes
    if (!jit->init(mem, ram_base_, 0, RAM_SIZE, code_bytes)) { jit.reset(); return false; }
    if (fast_window) jit->set_rram(fast_window);  // the same bytes through the fastmem window
    // the JIT's write watch for the GPU backend's texture cache (stage 1c)
    static Nv2a::RamWatch watch;
    watch.ctx = jit.get();
    watch.arm = [](void *c, uint32_t o, uint32_t l) { ((x86::jit::Jit *)c)->arm(o, l); };
    watch.stamp = [](void *c, uint32_t o, uint32_t l) { return ((x86::jit::Jit *)c)->stamp(o, l); };
    watch.bump = [](void *c, uint32_t o, uint32_t l) { ((x86::jit::Jit *)c)->bump(o, l); };
    watch.rearm = [](void *c, uint32_t o, uint32_t l) { ((x86::jit::Jit *)c)->bump(o, l, true); };
    gpu.ram_watch = &watch;
    jit->set_seg_window(hle_base_, HLE_BASE, HLE_SIZE);  // FS: the KPCR and TLS-related kernel data
    if (xbe_remap) xbe_window();  // the image is not at its RAM offset
    {  // fast kernel calls: the handlers that only change state (no guest code, no host I/O)
        static const char *const fast[] = {"KeQueryPerformanceCounter", "KeQueryPerformanceFrequency", "KeQuerySystemTime",
                                           "KeQueryInterruptTime", "KfRaiseIrql", "KfLowerIrql", "KeRaiseIrqlToDpcLevel",
                                           "KeGetCurrentIrql", "NtReleaseMutant", "NtWaitForSingleObject", "NtWaitForSingleObjectEx",
                                           "NtWaitForMultipleObjectsEx", "KeWaitForSingleObject", "KeWaitForMultipleObjects",
                                           "RtlEnterCriticalSection", "RtlLeaveCriticalSection", "RtlTryEnterCriticalSection"};
        kcall_fast_ok_.assign(MAX_ORDINAL + 1, 0);
        for (uint32_t o = 0; o <= MAX_ORDINAL; o++)
            if (const kern::Export *e = kern::export_info(o))
                for (const char *n : fast)
                    if (!strcmp(e->name, n)) kcall_fast_ok_[o] = 1;
        jit->set_kcall([](void *ctx, x86::Cpu &c, uint32_t o, uint64_t ran) { return ((Machine *)ctx)->kcall_fast(c, o, ran); },
                       this, THUNK_BASE, MAX_ORDINAL + 1);
    }
    if (const char *s = getenv("OLIVE_JIT_MAXBLOCK")) jit->max_block_insns = (unsigned)atoi(s);  // debugging
    jit->overrun = !getenv("OLIVE_JIT_NOOVERRUN");  // slices may end a block late (timing only)
    jit->profile = getenv("OLIVE_JIT_PROFILE") != nullptr;
    if (const char *s = getenv("OLIVE_JIT_DUMP")) jit->dump_eip = (uint32_t)strtoul(s, nullptr, 16);
    install_title();
    return true;
#else
    return false;  // the JIT emits PowerPC code
#endif
}

void Machine::install_title()
{
    if (!jit || !title) return;
    jit->install_natives(title->natives, title->natives_n);
    jit->install_api_skips(title->api_skips, title->api_skips_n, title->api_skip_default);
}

void Machine::logf(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (log) log(buf);
}

// ---------------------------------------------------------------- memory access
uint8_t Machine::rd8(uint32_t a) { uint8_t *p = ptr(a, 1); return p ? *p : 0; }
uint16_t Machine::rd16(uint32_t a) { uint8_t *p = ptr(a, 2); return p ? x86::ld16(p) : 0; }
uint32_t Machine::rd32(uint32_t a) { uint8_t *p = ptr(a, 4); return p ? x86::ld32(p) : 0; }
void Machine::wr8(uint32_t a, uint8_t v) { if (uint8_t *p = ptr(a, 1)) { *p = v; wrote(p, 1); } }
void Machine::wr16(uint32_t a, uint16_t v) { if (uint8_t *p = ptr(a, 2)) { x86::st16(p, v); wrote(p, 2); } }
void Machine::wr32(uint32_t a, uint32_t v) { if (uint8_t *p = ptr(a, 4)) { x86::st32(p, v); wrote(p, 4); } }
void Machine::zero(uint32_t a, uint32_t len) { if (uint8_t *p = ptr(a, len)) { memset(p, 0, len); wrote(p, len); } }
std::string Machine::rdstr(uint32_t a, size_t max)
{
    std::string s;
    for (size_t i = 0; i < max; i++) {
        uint8_t *p = ptr(a + (uint32_t)i, 1);
        if (!p || !*p) break;
        s += (char)*p;
    }
    return s;
}

// ---------------------------------------------------------------- physical pages
bool Machine::phys_reserve(uint32_t addr, uint32_t size)
{
    uint32_t a = addr & ~(PAGE - 1), end = (addr + size + PAGE - 1) & ~(PAGE - 1);
    if (end > RAM_SIZE || end <= a) return false;
    for (uint32_t p = a; p < end; p += PAGE)
        if (page_used_[p / PAGE]) return false;
    for (uint32_t p = a; p < end; p += PAGE) page_used_[p / PAGE] = 1;
    phys_blocks_[a] = end - a;
    return true;
}

uint32_t Machine::phys_alloc(uint32_t size, uint32_t align, uint32_t lo, uint32_t hi, bool virt)
{
    if (!size) return 0;
    size = (size + PAGE - 1) & ~(PAGE - 1);
    if (align < PAGE) align = PAGE;
    if (hi > RAM_SIZE) hi = RAM_SIZE;
    if (size > hi || hi - size < lo) return 0;  // does not fit (a guest-sized request larger than the range wrapped `top`)
    // allocate from the top down, as the Xbox kernel does for contiguous memory; leaves low memory to the XBE
    uint32_t top = (hi - size) & ~(align - 1);
    for (int64_t a = top; a >= (int64_t)lo; a -= align) {
        uint32_t base = (uint32_t)a, n = size / PAGE, i = 0;
        if (virt && xbe_remap && base < xbe.base + xbe_span && base + size > xbe.base) continue;  // aliases the image
        for (; i < n; i++)
            if (page_used_[base / PAGE + i]) break;
        if (i == n) {
            for (i = 0; i < n; i++) page_used_[base / PAGE + i] = 1;
            phys_blocks_[base] = size;
            zero(CONTIG_BASE | base, size);  // physical pages (low virtual addresses may be the remapped image)
            static const bool trace = getenv("OLIVE_TRACE_ALLOC") != nullptr;
            if (trace) olive::log(olive::LogCh::KERNEL, olive::LogLv::TRACE, "[alloc] %08x +%x\n", base, size);
            return base;
        }
    }
    return 0;
}

void Machine::phys_free(uint32_t addr)
{
    auto it = phys_blocks_.find(addr & ~(PAGE - 1));
    if (it == phys_blocks_.end()) return;
    static const bool trace = getenv("OLIVE_TRACE_ALLOC") != nullptr;
    if (trace) olive::log(olive::LogCh::KERNEL, olive::LogLv::TRACE, "[free] %08x +%x\n", it->first, it->second);
    for (uint32_t p = it->first; p < it->first + it->second; p += PAGE) page_used_[p / PAGE] = 0;
    phys_blocks_.erase(it);
}

uint32_t Machine::phys_size(uint32_t addr)
{
    auto it = phys_blocks_.upper_bound(addr);
    if (it == phys_blocks_.begin()) return 0;
    --it;
    return addr < it->first + it->second ? it->second : 0;
}

// ---------------------------------------------------------------- kernel pool (first fit, 16-byte granules)
uint32_t Machine::pool_alloc(uint32_t size)
{
    size = (size + 15) & ~15u;
    if (!size) size = 16;
    uint32_t a = POOL_BASE;
    for (auto &b : pool_blocks_) {
        if (b.first - a >= size) break;
        a = b.first + b.second;
    }
    if (a + size > HLE_BASE + HLE_SIZE) return 0;
    pool_blocks_[a] = size;
    zero(a, size);
    return a;
}

void Machine::pool_free(uint32_t addr) { pool_blocks_.erase(addr); }
uint32_t Machine::pool_size(uint32_t addr) const
{
    auto it = pool_blocks_.find(addr);
    return it == pool_blocks_.end() ? 0 : it->second;
}

// ---------------------------------------------------------------- handles
uint32_t Machine::handle_new(uint32_t object)
{
    uint32_t h = next_handle_;
    next_handle_ += 4;
    handles_[h] = object;
    return h;
}
uint32_t Machine::handle_object(uint32_t h)
{
    if (h == 0xFFFFFFFEu && cur) return cur->ethread;  // NtCurrentThread()
    auto it = handles_.find(h);
    return it == handles_.end() ? 0 : it->second;
}
bool Machine::handle_close(uint32_t h) { return handles_.erase(h) != 0; }

// ---------------------------------------------------------------- XBE
// H1: with fastmem, the window's virtual view gets the image's 128 KB granules (from 0 to the image end: the null
// pages below the image alias RAM below its pages, which the Xbox never lets a title touch) and generated code reads
// the image without the exclude window's inline redirect. Needs the image end and its RAM offset granule-aligned
void Machine::xbe_window()
{
    const uint32_t lo = xbe.base & ~0x1FFFFu, hi = xbe.base + xbe_span, ram_off = xbe_phys - (xbe.base - lo);
    if (fm_views && jit->fastmem() && fast_remap && !(hi & 0x1FFFF) && !(ram_off & 0x1FFFF) && xbe_phys >= xbe.base - lo &&
        fast_remap(lo, ram_off, hi - lo)) {
        if (jit->set_views(lo, hi, ram_off)) {
            logf("[xbe] window views: virtual %08x-%08x on RAM %08x, the mirror at +0x08000000", lo, hi, ram_off);
            return;
        }
        fast_remap(lo, lo, hi - lo);  // identity again
    }
    jit->exclude_window(xbe.base, xbe_span, xbe_phys);
}

bool Machine::load_xbe(const uint8_t *d, size_t n, std::string &err)
{
    if (n < 0x178 || memcmp(d, "XBEH", 4) != 0) { err = "not an XBE (no XBEH magic)"; return false; }
    auto u32 = [&](size_t off) { return off + 4 <= n ? x86::ld32(d + off) : 0u; };
    xbe.base = u32(0x104);
    uint32_t hdr_size = u32(0x108);
    xbe.image_size = u32(0x10C);
    uint32_t nsect = u32(0x11C), sect_hdrs = u32(0x120);
    xbe.tls_dir = u32(0x12C);
    xbe.stack_size = u32(0x130);
    if (xbe.base != 0x10000 || hdr_size > n || xbe.image_size > RAM_SIZE / 2) { err = "unexpected XBE layout"; return false; }
    {
        // titles that claim fixed physical memory under their image get the image on other pages (xbe_remap)
        const size_t cert_off = (size_t)(u32(0x118) - xbe.base);
        title_id = u32(cert_off + 8);
        title = olive::hle::find_title(title_id);
        const char *env = getenv("OLIVE_XBE_REMAP");
        xbe_remap = xbe_remap_force >= 0 ? xbe_remap_force != 0 : env ? atoi(env) != 0 : title && title->xbe_remap;
        install_title();
        if (xbe_remap) {
            xbe_span = (xbe.image_size + 0xFFFF) & ~0xFFFFu;
            xbe_phys = phys_alloc(xbe_span, 0x10000, 0, RAM_SIZE);
            if (!xbe_phys) { err = "no pages for the XBE image"; return false; }
            mem.map_front(xbe.base, xbe_span, ram_base_ + xbe_phys);
            if (jit) xbe_window();
            logf("[xbe] title %08x: image %08x-%08x on physical pages %08x (low physical memory left to the title)",
                 title_id, xbe.base, xbe.base + xbe_span, xbe_phys);
        } else if (!phys_reserve(xbe.base, xbe.image_size)) { err = "XBE does not fit"; return false; }
    }
    memcpy(ptr(xbe.base, hdr_size), d, hdr_size);
    if (!xbe_remap) {
        // 0x80010000 is the kernel's PE image on a real Xbox; later XDK startups (Fable, Half-Life 2, KOTOR) read its
        // e_lfanew at 0x8001003c and check whether the last section is INIT. Here that address aliases the XBE header's
        // signature bytes (0x04..0x103, read by nobody else), so a minimal header goes there: e_lfanew 0x40, "PE",
        // one section ".text", no optional header.
        uint8_t *h = ptr(xbe.base, 0x80);
        memset(h + 0x3C, 0, 0x44);
        h[0x3C] = 0x40;
        memcpy(h + 0x40, "PE\0\0", 4);
        h[0x46] = 1;                     // NumberOfSections
        memcpy(h + 0x58, ".text", 5);   // section 0 name (SizeOfOptionalHeader 0)
    }

    // section headers: flags, vaddr, vsize, raw addr, raw size, name addr, ...
    for (uint32_t i = 0; i < nsect; i++) {
        size_t h = sect_hdrs - xbe.base + 56 * i;
        uint32_t vaddr = u32(h + 4), vsize = u32(h + 8), raw = u32(h + 12), rsize = u32(h + 16);
        if (raw + (uint64_t)rsize > n || vaddr < xbe.base || vaddr + (uint64_t)vsize > xbe.base + (uint64_t)xbe.image_size) {
            err = "bad section " + std::to_string(i);
            return false;
        }
        uint8_t *dst = ptr(vaddr, vsize);
        memset(dst, 0, vsize);
        memcpy(dst, d + raw, rsize < vsize ? rsize : vsize);
        logf("[xbe] section %u %-8s %08x size %06x raw %06x", i, rdstr(u32(h + 20)).c_str(), vaddr, vsize, rsize);
        xbe.sections.push_back({rdstr(u32(h + 20)), vaddr, vsize});
    }

    // entry point and kernel thunk table are XOR-encoded with the retail or the debug key
    uint32_t e_enc = u32(0x128), k_enc = u32(0x158);
    auto in_image = [&](uint32_t a) { return a >= xbe.base && a < xbe.base + xbe.image_size; };
    xbe.entry = e_enc ^ 0xA8FC57ABu;
    xbe.thunk_table = k_enc ^ 0x5B6D40B6u;
    if (!in_image(xbe.entry)) {
        xbe.entry = e_enc ^ 0x94859D4Bu;
        xbe.thunk_table = k_enc ^ 0xEFB1F152u;
        xbe.debug_keys = true;
    }
    if (!in_image(xbe.entry) || !in_image(xbe.thunk_table)) { err = "cannot decode entry point / thunk table"; return false; }

    uint32_t cert = u32(0x118);
    for (int i = 0; i < 40; i++) {
        uint16_t c = rd16(cert + 0x0C + 2 * i);
        if (!c) break;
        xbe.title += c < 128 ? (char)c : '?';
    }
    logf("[xbe] '%s' entry %08x thunks %08x tls %08x stack %u (%s keys)", xbe.title.c_str(), xbe.entry,
         xbe.thunk_table, xbe.tls_dir, xbe.stack_size, xbe.debug_keys ? "debug" : "retail");

    // link the kernel imports
    extern uint32_t kernel_import_address(Machine & m, uint32_t ordinal);
    unsigned nimp = 0;
    for (uint32_t a = xbe.thunk_table; rd32(a); a += 4, nimp++) {
        uint32_t ord = rd32(a) & 0x7FFFFFFFu;
        wr32(a, kernel_import_address(*this, ord));
    }
    logf("[xbe] %u kernel imports linked", nimp);

    // the boot thread runs the entry point; TLS sized like nxdk/XAPI (data + zero fill, 16-aligned, + self pointer)
    uint32_t tls = 0;
    if (xbe.tls_dir) {
        uint32_t start = rd32(xbe.tls_dir), end = rd32(xbe.tls_dir + 4), zf = rd32(xbe.tls_dir + 16);
        tls = (((end - start) + zf + 15) & ~15u) + 4;
    }
    Thread *t = create_thread(xbe.stack_size ? xbe.stack_size : 64 * 1024, tls, xbe.entry, 0, 0, false, false);
    if (!t) { err = "cannot create the boot thread"; return false; }
    return true;
}

// ---------------------------------------------------------------- threads
Thread *Machine::create_thread(uint32_t stack_size, uint32_t tls_size, uint32_t start, uint32_t arg1, uint32_t arg2,
                               bool system_routine_call, bool suspended)
{
    stack_size = (stack_size + PAGE - 1) & ~(PAGE - 1);
    if (stack_size < 16 * 1024) stack_size = 16 * 1024;
    uint32_t tls = (tls_size + 15) & ~15u;
    uint32_t total = stack_size + tls + PAGE;  // a guard-ish page of slack at the bottom
    uint32_t lo = phys_alloc(total, PAGE, 0, RAM_SIZE, true);
    uint32_t eth = pool_alloc(off::ETHREAD_size);
    if (!lo || !eth) return nullptr;

    auto t = std::make_unique<Thread>();
    t->stack_lo = lo + PAGE;
    t->stack_hi = lo + total;  // StackBase
    uint32_t tls_data = t->stack_hi - tls_size;  // nxdk: (TlsData + 4) must be 16-byte aligned
    t->ethread = eth;
    t->id = next_thread_id_++;
    t->handle = handle_new(eth);
    t->suspend = suspended ? 1 : 0;

    wr8(eth + off::DH_Type, ThreadObject);
    wr8(eth + 2, (uint8_t)(off::KTHREAD_size / 4));
    wr32(eth + off::DH_WaitListHead, eth + off::DH_WaitListHead);
    wr32(eth + off::DH_WaitListHead + 4, eth + off::DH_WaitListHead);
    wr32(eth + off::KTHREAD_StackBase, t->stack_hi);
    wr32(eth + off::KTHREAD_StackLimit, t->stack_lo);
    wr32(eth + off::KTHREAD_TlsData, tls_size ? tls_data : 0);
    wr8(eth + off::KTHREAD_Priority, 8);
    wr64(eth + off::ETHREAD_CreateTime, time_100ns());
    wr32(eth + off::ETHREAD_UniqueThread, t->id);
    wr32(eth + off::ETHREAD_StartAddress, start);

    x86::Cpu &c = t->cpu;
    c.reset();
    attach_cpu(c);
    c.sel[x86::CS] = 0x08;
    c.sel[x86::DS] = c.sel[x86::ES] = c.sel[x86::SS] = 0x10;
    c.sel[x86::FS] = 0x20;
    c.segbase[x86::FS] = KPCR_ADDR;
    c.eflags = 0x202;
    uint32_t sp = (tls_size ? tls_data : t->stack_hi) & ~15u;
    // system routine: SystemRoutine(StartRoutine, StartContext) (stdcall); plain start: start()
    auto push = [&](uint32_t v) { sp -= 4; wr32(sp, v); };
    if (system_routine_call) { push(arg2); push(arg1); }
    push(THUNK_THREAD_EXIT);
    c.r[x86::ESP] = sp;
    c.eip = start;

    Thread *raw = t.get();
    raw->start_addr = start, raw->start_arg = arg1;
    threads.push_back(std::move(t));
    logf("[kernel] thread %u created: start %08x stack %08x-%08x tls %08x", raw->id, start, raw->stack_lo, raw->stack_hi,
         tls_size ? tls_data : 0);
    return raw;
}

void Machine::attach_cpu(x86::Cpu &c)
{
    c.mem = &mem;
    c.io_in = [](x86::Cpu *cpu, uint16_t port, int size) { return ((Machine *)cpu->mem->io_ctx)->port_in(port, size); };
    c.io_out = [](x86::Cpu *cpu, uint16_t port, int size, uint32_t v) { ((Machine *)cpu->mem->io_ctx)->port_out(port, size, v); };
    c.rdmsr = [](x86::Cpu *cpu, uint32_t idx, uint64_t *v) {
        switch (idx) {
        case 0x10: *v = cpu->tsc; return true;            // TSC
        case 0x2A: *v = 0x01000000ull; return true;       // EBL_CR_POWERON: bus ratio 5.5 (733 MHz on a 133 MHz bus)
        case 0x17: *v = 0; return true;                   // IA32_PLATFORM_ID
        case 0x1B: *v = 0xFEE00900ull; return true;       // IA32_APIC_BASE
        case 0xFE: *v = 0x508; return true;               // IA32_MTRRCAP
        default: return false;
        }
    };
    c.wrmsr = [](x86::Cpu *, uint32_t idx, uint64_t) { return idx >= 0x200 && idx < 0x300; };  // MTRR writes ignored
}

// INT 2Dh: the kernel debug services (eax 1 = print, 2 = prompt, 3 / 4 = load / unload symbols). A retail kernel with
// no debugger returns at once and skips the INT 3 that follows the INT 2Dh. The first prints are logged (PGR's debug
// output). Returns false for any other fault.
bool Machine::debug_service(Thread &t)
{
    x86::Cpu &c = t.cpu;
    if (c.fault != x86::Fault::INT || c.int_no != 0x2D) return false;
    static unsigned printed;
    if (c.r[x86::EAX] == 1 && printed < 50 && c.r[x86::EDX] && c.r[x86::EDX] < 512) {
        std::string s;
        for (uint32_t i = 0; i < c.r[x86::EDX]; i++) {
            const char ch = (char)rd8(c.r[x86::ECX] + i);
            if (ch != '\n' && ch != '\r') s += ch;
        }
        logf("[dbg] %s", s.c_str());
        if (++printed == 50) logf("[dbg] (further debug prints not logged)");
    }
    c.fault = x86::Fault::None;
    c.eip += 2;                      // past CD 2D
    if (rd8(c.eip) == 0xCC) c.eip++;  // and the INT 3 the kernel skips
    return true;
}

void Machine::terminate_thread(Thread *t, uint32_t status)
{
    t->terminated = true;
    t->wait = Thread::Wait::None;
    wr32(t->ethread + off::ETHREAD_ExitStatus, status);
    wr8(t->ethread + off::KTHREAD_HasTerminated, 1);
    wr32(t->ethread + off::DH_SignalState, 1);  // waiters on the thread object are released
    logf("[kernel] thread %u exited (status %08x)", t->id, status);
}

void Machine::switch_to(Thread *t)
{
    if (cur == t) return;
    if (cur) cur->seh = rd32(KPCR_ADDR + off::KPCR_ExceptionList);
    cur = t;
    wr32(KPCR_ADDR + off::KPCR_ExceptionList, t->seh);
    wr32(KPCR_ADDR + off::KPCR_StackBase, t->stack_hi);
    wr32(KPCR_ADDR + off::KPCR_StackLimit, t->stack_lo);
    wr32(KPCR_ADDR + off::KPCR_CurrentThread, t->ethread);
}

// ---------------------------------------------------------------- run loop
int Machine::run(uint64_t max_instructions)
{
    run_until(max_instructions);
    if (!stopped) logf("[kernel] instruction limit reached");
    logf("[kernel] stopped after %llu instructions, %llu vblanks, exit code %d", (unsigned long long)instructions,
         (unsigned long long)vblanks, exit_code);
    return exit_code;
}

int Machine::kcall_fast(x86::Cpu &c, uint32_t ordinal, uint64_t ran)
{
    if (!kcall_fast_on || !cur || &cur->cpu != &c || ordinal > MAX_ORDINAL || !kcall_fast_ok_[ordinal]) return 0;
    Thread &t = *cur;
    if (!t.user_apcs.empty()) return 0;  // an alertable wait would run the APC routines (guest code)
    const uint64_t at = instructions;
    instructions += ran;  // the time the handler sees, as after run() returned on run_until's path
    uint64_t (*const clk)() = prof::on(gpu.prof_clock);
    const uint64_t t_k = clk ? clk() : 0;
    kernel_call(t, ordinal);
    if (clk) {
        const uint64_t d = clk() - t_k;
        kcall_ticks += d;
        kcall_ord_ticks[ordinal] += d, kcall_ord_calls[ordinal]++;
    }
    instructions = at;
    if (t.yield || t.wait != Thread::Wait::None || t.terminated || t.suspend || stopped || cur != &t) return 2;
    return 1;
}

bool Machine::run_until(uint64_t max_instructions)
{
    olive::led::Scope led_s(olive::led::L_SCHED);
    const uint32_t SLICE = 20000;
    size_t &rr = rr_;
    while (!stopped && instructions < max_instructions) {
        extern void kernel_tick(Machine & m);
        uint64_t (*const clk)() = prof::on(gpu.prof_clock);
        const uint64_t t_tick = clk ? clk() : 0;
        {
            olive::led::Scope led_t(olive::led::L_TICK);
            kernel_tick(*this);
        }
        if (clk) tick_ticks += clk() - t_tick;
        sched_loops++;
        if (stopped) break;  // e.g. a vertical-blank hook ended the run
        // pick the next thread: waits are re-checked first (a satisfied wait makes its thread ready), then the
        // highest priority ready thread runs. Among equals the running one keeps the CPU for its quantum, then
        // they take turns (round robin). No switch at all at DISPATCH_LEVEL or above.
        Thread *next = nullptr;
        uint64_t soonest = UINT64_MAX;
        const bool cur_ready = cur && cur != irq_ctx_.get() && !cur->terminated && !cur->suspend && cur->wait == Thread::Wait::None;
        if (cur_ready && irql() >= 2) next = cur;
        int32_t best = -1;
        for (size_t k = 0; k < threads.size() && !next; k++) {
            Thread *t = threads[(rr + k) % threads.size()].get();
            if (t->terminated || t->suspend) continue;
            if (t->wait != Thread::Wait::None) {
                uint32_t status;
                if (wait_satisfied(*t, status)) {
                    t->wait = Thread::Wait::None;
                    switch_to(t);
                    finish_call(*t, status, t->pending_pop);
                } else {
                    if (t->wake_at < soonest) soonest = t->wake_at;
                    continue;
                }
            }
            if (t->priority > best) best = t->priority;
        }
        if (!next && best >= 0) {
            const uint64_t QUANTUM = 7330000;  // 10 ms of the 733 MHz CPU
            if (cur_ready && cur->priority == best && instructions < quantum_end_) next = cur;
            for (size_t k = 0; k < threads.size() && !next; k++) {
                Thread *t = threads[(rr + k) % threads.size()].get();
                if (t->terminated || t->suspend || t->wait != Thread::Wait::None || t->priority != best) continue;
                next = t;
                rr = (rr + k + 1) % threads.size();
            }
            if (next != cur || instructions >= quantum_end_) quantum_end_ = instructions + QUANTUM;
        }
        // priority donation: a thread that retries a contended critical section (RtlEnterCriticalSection) would
        // otherwise spin above a lower-priority owner that never runs to leave it, with guest time crawling one
        // instruction a loop (Halo's Bink intro: stalls of 5-15 s). The Xbox kernel blocks on the section's event
        // instead; here the ready owner runs first
        if (next && next->cs_owner && cs_donate)
            for (auto &t : threads)
                if (t->ethread == next->cs_owner && t.get() != next && !t->terminated && !t->suspend &&
                    t->wait == Thread::Wait::None) {
                    next = t.get();
                    break;
                }
        uint64_t wake = soonest;  // earliest thread timeout
        // idle skips stop at every vertical blank, and every millisecond while USB or audio run (their frames and
        // interrupts), so results do not depend on how callers slice the run
        if (!next && next_vblank < soonest) soonest = next_vblank;
        if (!next && next_timer() < soonest) soonest = next_timer();
        if (!next && (usb.running() || ac97.running())) {
            uint64_t now = time_100ns(), ms = now - (now - boot_time) % 10000 + 10000;
            if (ms < soonest) soonest = ms;
        }
        if (!next) {
            bool any = false;
            for (auto &t : threads) any |= !t->terminated;
            if (!any) { logf("[kernel] all threads exited"); stopped = true; break; }
            if (wake == UINT64_MAX && interrupts.empty() && timers.empty() && pending_reads.empty()) { logf("[kernel] deadlock: every thread waits forever"); stopped = true; exit_code = 2; break; }
            // threaded GPU still drawing: wait for it first (what it finishes may wake a thread); skipping ahead
            // instead would let vertical blanks pass while the frame is still being drawn
            const unsigned ik = soonest == next_vblank ? 0 : soonest == next_timer() ? 1 : soonest == wake ? 3 : 2;
            if (gpu.gpu_busy() && !(gpu_pipeline && gpu.pipeline_skip_ok(Nv2a::Q_IDLE, vblanks))) { idle_drain_n[ik]++; gpu.quiesce(Nv2a::Q_IDLE); continue; }
            idle_skip_n[ik]++;
            // idle: skip virtual time to the first timeout
            uint64_t need = (soonest - boot_time) * 733 / 10 + 1;
            if (need > max_instructions) need = max_instructions;  // a caller pacing in real time sees every frame
            if (need > instructions) instructions = need;
            continue;
        }
        switch_to(next);
        x86::Cpu &c = next->cpu;
        for (uint32_t i = 0; i < SLICE && !stopped && cur == next && next->wait == Thread::Wait::None && !next->terminated;) {
            // the JIT runs up to the end of the slice or the next fault (kernel thunk); the interpreter one step
            uint64_t n = 1;
            const uint64_t t_cpu = clk ? clk() : 0;
            if (jit) { n = jit->run(c, SLICE - i); if (clk) { const uint64_t d = clk() - t_cpu; cpu_ticks += d, next->run_ticks += d; } }
            else {
                if (on_step) on_step(*next);  // host debugging (xbox_run OLIVE_TRACE_FN)
                x86::step(c);
            }
            i += (uint32_t)n;
            instructions += n;
            next->executed += n;
            if (c.fault == x86::Fault::None) {
                if (next->yield) { next->yield = false; break; }  // a fast kernel call (Jit::set_kcall) yielded
                continue;
            }
            if (c.fault == x86::Fault::UD && c.eip >= THUNK_BASE && c.eip < THUNK_BASE + 4 * MAX_ORDINAL) {
                const uint64_t t_k = clk ? clk() : 0;
                const uint32_t ord = (c.eip - THUNK_BASE) / 4;
                {
                    olive::led::Scope led_k(olive::led::L_KCALL);
                    kernel_call(*next, ord);
                }
                if (clk) {
                    const uint64_t d = clk() - t_k;
                    kcall_ticks += d;
                    kcall_ord_ticks[ord] += d, kcall_ord_calls[ord]++;
                }
                if (next->yield) { next->yield = false; break; }
                if (next->wait != Thread::Wait::None || next->terminated || next->suspend) break;
                continue;
            }
            if (c.fault == x86::Fault::UD && c.eip == THUNK_THREAD_EXIT) {
                terminate_thread(next, c.r[x86::EAX]);
                break;
            }
            if (debug_service(*next)) continue;
            const char *why = c.fault == x86::Fault::UNIMPL ? "unimplemented instruction" : "fault";
            uint8_t b[8] = {};
            for (int k = 0; k < 8; k++) b[k] = rd8(c.eip + k);
            logf("[cpu] thread %u: %s %d at %08x (bytes %02x %02x %02x %02x %02x %02x) addr %08x | eax=%08x ebx=%08x "
                 "ecx=%08x edx=%08x esi=%08x edi=%08x ebp=%08x esp=%08x",
                 next->id, why, (int)c.fault, c.eip, b[0], b[1], b[2], b[3], b[4], b[5], c.fault_addr, c.r[0], c.r[3],
                 c.r[1], c.r[2], c.r[6], c.r[7], c.r[5], c.r[4]);
            {  // the call chain by frame pointers (return addresses), as far as ebp frames go
                std::string s;
                uint32_t fp = c.r[x86::EBP];
                for (int n = 0; n < 16 && fp >= next->stack_lo && fp + 8 <= next->stack_hi; n++) {
                    char t[12];
                    snprintf(t, sizeof t, " %08x", rd32(fp + 4));
                    s += t;
                    const uint32_t up = rd32(fp);
                    if (up <= fp) break;
                    fp = up;
                }
                logf("[cpu] thread %u: frames (return addresses):%s", next->id, s.c_str());
            }
            stopped = true;
            exit_code = 3;
            break;
        }
        // spin skip (Machine::spin_skip): the thread ended this slice exactly as its last one (eip, registers, flags,
        // the lazy flag record), so it made no progress in SLICE instructions: a busy wait on memory something else
        // changes (an interrupt handler, a timer, the GPU). With no other thread ready, guest time skips to the next
        // event as when every thread waits (Halo's menu: a frame limiter polling a tick counter). Off by default:
        // tests keep their exact timing.
        const bool hint = jit && jit->spin_hint;  // the JIT saw the busy wait itself (Jit::spin_detect): skip at once
        if (jit) jit->spin_hint = false;
        if (spin_skip && !stopped && cur == next && next->wait == Thread::Wait::None && !next->terminated && !next->suspend) {
            const uint32_t snap[14] = {c.eip, c.r[0], c.r[1], c.r[2], c.r[3], c.r[4], c.r[5], c.r[6], c.r[7], c.eflags,
                                       c.lf_kind, c.lf_a, c.lf_b, c.lf_r};
            if (hint) memcpy(next->spin_snap, snap, sizeof snap);
            if (!hint && memcmp(snap, next->spin_snap, sizeof snap)) {
                memcpy(next->spin_snap, snap, sizeof snap);
                next->spin_hits = 0;
            } else if (hint || ++next->spin_hits >= 2) {
                bool other = false;
                for (auto &t : threads)
                    other |= t.get() != next && !t->terminated && !t->suspend && t->wait == Thread::Wait::None;
                if (!other) {
                    if (gpu.gpu_busy() && !(gpu_pipeline && gpu.pipeline_skip_ok(Nv2a::Q_SPIN, vblanks))) {
                        wait_probe().next_eip = c.eip;  // W phase 0: the busy-wait's address
                        gpu.quiesce(Nv2a::Q_SPIN);  // waiting for the GPU thread: let it finish rather than skip frames
                    } else {
                        uint64_t soon = next_vblank;
                        if (next_timer() < soon) soon = next_timer();
                        for (auto &t : threads)
                            if (!t->terminated && t->wait != Thread::Wait::None && t->wake_at < soon) soon = t->wake_at;
                        if (usb.running() || ac97.running()) {
                            const uint64_t now = time_100ns(), ms = now - (now - boot_time) % 10000 + 10000;
                            if (ms < soon) soon = ms;
                        }
                        uint64_t need = (soon - boot_time) * 733 / 10 + 1;
                        if (need > max_instructions) need = max_instructions;
                        if (need > instructions) spin_skipped += need - instructions, instructions = need;
                    }
                    next->spin_hits = 0;
                }
            }
        }
    }
    return !stopped;
}

// ---------------------------------------------------------------- interrupts, vertical blank, display
namespace {
constexpr unsigned APU_IRQ_LEVEL = 5;  // the APU's bus interrupt (apu.cpp)
}  // namespace

uint8_t *Machine::phys_ptr(uint32_t pa, uint32_t len)
{
    if (pa < RAM_SIZE && pa + len <= RAM_SIZE) return ram_base_ + pa;
    uint32_t hp = HLE_BASE & 0x7FFFFFFFu;  // the kernel pool's "physical" addresses (MmGetPhysicalAddress)
    if (pa - hp < HLE_SIZE && pa - hp + len <= HLE_SIZE) return hle_base_ + (pa - hp);
    return nullptr;
}

void Machine::mcpx_note(uint32_t addr, bool write)
{
    static const struct { uint32_t base; const char *name; } devs[] = {
        {0xFE800000u, "APU"}, {0xFEC00000u, "AC97"}, {0xFED00000u, "USB0"}, {0xFED08000u, "USB1"}, {0xFEF00000u, "NIC"}};
    const char *name = "MCPX";
    unsigned k = 0;
    for (unsigned i = 0; i < sizeof devs / sizeof devs[0]; i++)
        if (addr >= devs[i].base) name = devs[i].name, k = i;
    if (!(mcpx_seen_ & (1u << k))) {
        mcpx_seen_ |= 1u << k;
        logf("[mcpx] %s %s %08x: device not emulated (reads 0, writes dropped)", name, write ? "write" : "read", addr);
    }
}

bool Machine::call_guest(uint32_t fn, const std::vector<uint32_t> &args)
{
    // statistics (checklist N4.1): guest callbacks (ISRs, DPCs, timer routines) run from the tick on the emulator thread
    bool r;
    {
        prof::Scope s(gpu.prof_clock, callg_ticks);
        r = call_guest_run(fn, args);
    }
    if (prof::on(gpu.prof_clock)) callg_n++;
    return r;
}

bool Machine::call_guest_run(uint32_t fn, const std::vector<uint32_t> &args)
{
    if (!irq_ctx_) {
        irq_ctx_ = std::make_unique<Thread>();
        uint32_t lo = phys_alloc(64 * 1024, PAGE, 0, RAM_SIZE, true);
        irq_ctx_->stack_lo = lo;
        irq_ctx_->stack_hi = lo + 64 * 1024;
        irq_ctx_->id = 0;
    }
    Thread &t = *irq_ctx_;
    Thread *prev = cur;
    x86::Cpu &c = t.cpu;
    // nested (a kernel call made from an ISR / DPC runs a guest routine, e.g. KeSynchronizeExecution, IoStartPacket):
    // the running routine keeps its registers and stack; the call goes below its stack pointer
    const bool nested = prev == &t;
    x86::Cpu outer;
    uint32_t sp;
    if (nested) {
        outer = c;
        sp = (c.r[x86::ESP] - 64) & ~3u;
    } else {
        t.ethread = prev ? prev->ethread : 0;  // KeGetCurrentThread() in an ISR: the interrupted thread
        c.reset();
        attach_cpu(c);
        c.sel[x86::CS] = 0x08;
        c.sel[x86::DS] = c.sel[x86::ES] = c.sel[x86::SS] = 0x10;
        c.sel[x86::FS] = 0x20;
        c.segbase[x86::FS] = KPCR_ADDR;
        c.eflags = 0x002;
        sp = t.stack_hi;
    }
    for (size_t i = args.size(); i-- > 0;) { sp -= 4; wr32(sp, args[i]); }
    sp -= 4;
    wr32(sp, THUNK_IRQ_DONE);
    c.r[x86::ESP] = sp;
    c.eip = fn;
    cur = &t;
    bool ok = false;
    for (uint32_t n = 0; n < 50000000 && !stopped; n++) {
        if (on_step) on_step(t);  // host debugging (xbox_run OLIVE_TRACE_FN)
        x86::step(c);
        instructions++;
        if (c.fault == x86::Fault::None) continue;
        if (c.fault == x86::Fault::UD && c.eip == THUNK_IRQ_DONE) { ok = true; guest_ret = c.r[x86::EAX]; break; }
        if (debug_service(t)) continue;
        if (c.fault == x86::Fault::UD && c.eip >= THUNK_BASE && c.eip < THUNK_BASE + 4 * MAX_ORDINAL) {
            kernel_call(t, (c.eip - THUNK_BASE) / 4);
            if (t.wait != Thread::Wait::None || t.yield) { logf("[kernel] an ISR/DPC tried to block"); break; }
            continue;
        }
        logf("[cpu] interrupt context: fault %d at %08x addr %08x (routine %08x, esp %08x: %08x %08x %08x %08x %08x %08x)",
             (int)c.fault, c.eip, c.fault_addr, fn, c.r[x86::ESP], rd32(c.r[x86::ESP]), rd32(c.r[x86::ESP] + 4),
             rd32(c.r[x86::ESP] + 8), rd32(c.r[x86::ESP] + 12), rd32(c.r[x86::ESP] + 16), rd32(c.r[x86::ESP] + 20));
        stopped = true;
        exit_code = 3;
        break;
    }
    cur = prev;
    if (nested && !stopped) c = outer;  // back to the routine that made the call
    return ok;
}

uint32_t Machine::port_in(uint16_t port, int size)
{
    if (port >= 0x8008 && port < 0x800C) {  // ACPI PM timer: 24-bit, 3.579545 MHz
        const uint64_t t = acpi_.at(time_100ns() - boot_time);
        return (uint32_t)(t & 0xFFFFFF) >> ((port - 0x8008) * 8);
    }
    if (port >= 0x80C0 && port < 0x80E0) {
        uint32_t v = 0;
        for (int i = 0; i < size && port - 0x80C0 + i < 32; i++) v |= (uint32_t)gpio_[port - 0x80C0 + i] << (8 * i);
        // GPIO 0 bit 5 is an input: the video encoder's field, which alternates every vblank (D3D's vblank handler
        // reads it in interlaced modes; a stuck field kept XMV playback, which starts on an even field, waiting)
        if (port == 0x80C0) v = (v & ~0x20u) | (vblanks & 1 ? 0x20u : 0);
        return v;
    }
    if (!ports_seen_[port]) { ports_seen_[port] = true; logf("[io] port %04x read (%d bytes): 0", port, size); }
    return 0;
}

void Machine::port_out(uint16_t port, int size, uint32_t val)
{
    if (port >= 0x80C0 && port < 0x80E0) {
        for (int i = 0; i < size && port - 0x80C0 + i < 32; i++) gpio_[port - 0x80C0 + i] = (uint8_t)(val >> (8 * i));
        return;
    }
    if (!ports_seen_[port]) { ports_seen_[port] = true; logf("[io] port %04x write %08x (%d bytes): ignored", port, val, size); }
}

void Machine::hardware_tick()
{
    const uint64_t period = 166833;  // 59.94 Hz in 100 ns units
    uint64_t now = time_100ns();
    if (pending_irqs_) { deliver_pending_irqs(); run_dpcs(); }
    // audio: the AC97 bus masters play up to now; its interrupt is bus level 6
    if (ac97.tick(now)) { deliver_irq(6); run_dpcs(); }
    // USB frames (1 ms); the OHCI interrupt is bus level 1
    if (usb.tick(now)) { deliver_irq(1); run_dpcs(); }
    {  // voice processor frames up to now
        prof::Scope s(gpu.prof_clock, apu_ticks);
        apu_tick(now);
    }
    if (apu_irq_) { deliver_irq(APU_IRQ_LEVEL); run_dpcs(); }  // level-triggered: until the ISR clears ISTS
    if (stop_on_pcm && ac97.hash_done) { stopped = true; return; }
    if (!next_vblank) next_vblank = now + period;
    if (now < next_vblank) {
        // an interrupt raised by the GPU itself (PGRAPH software method, FIFO error) since the last check
        if (gpu.take_irq_edge()) { deliver_gpu_irq(); run_dpcs(); }
        return;
    }
    uint64_t missed = (now - next_vblank) / period;  // idle time skipping can jump over several
    vblanks += 1 + missed;
    static const bool trace = getenv("OLIVE_TRACE_VBLANK") != nullptr;
    if (trace) logf("[trace] vblank %llu at %llu instr (missed %llu)", (unsigned long long)vblanks, (unsigned long long)instructions, (unsigned long long)missed);
    next_vblank += (1 + missed) * period;
    bool irq = gpu.vblank(vblanks);
    if (on_vblank) on_vblank(*this);
    if (irq) deliver_gpu_irq();
    run_dpcs();
}

uint32_t Machine::irql() { return rd8(KPCR_ADDR + off::KPCR_Irql); }

Thread *Machine::thread_of(uint32_t kthread)
{
    for (auto &t : threads)
        if (t->ethread == kthread) return t.get();
    return nullptr;
}

void Machine::deliver_irq(uint32_t level)
{
    // the ISR acknowledges the device and queues DPCs, which run after it (run_dpcs). It runs at its interrupt's
    // IRQL; while the current IRQL is that high or higher (KeRaiseIrql, KeSynchronizeExecution) it stays pending.
    auto it = interrupts.find(level);
    if (it == interrupts.end()) return;
    uint32_t obj = it->second, at = rd32(obj + 12) & 0xFF, was = irql();
    if (was >= at) { pending_irqs_ |= 1u << (level & 31); return; }
    pending_irqs_ &= ~(1u << (level & 31));
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)at);
    call_guest(rd32(obj + 0), {obj, rd32(obj + 4)});
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)was);
}

// interrupts held back by a raised IRQL, delivered once it is low enough
void Machine::deliver_pending_irqs()
{
    for (uint32_t level = 0; pending_irqs_ && level < 32; level++)
        if (pending_irqs_ & (1u << level)) deliver_irq(level);
}

void Machine::run_dpcs()
{
    // DPCs run at DISPATCH_LEVEL, so not while the current IRQL is that high (they stay queued)
    const uint32_t was = irql();
    if (was >= 2) return;
    wr8(KPCR_ADDR + off::KPCR_Irql, 2);
    for (size_t i = 0; i < dpc_queue.size() && !stopped; i++) {
        uint32_t d = dpc_queue[i];
        wr8(d + 2, 0);  // no longer inserted
        call_guest(rd32(d + 12), {d, rd32(d + 16), rd32(d + 20), rd32(d + 24)});
    }
    dpc_queue.clear();
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)was);
}

bool Machine::display(uint32_t &addr, unsigned &w, unsigned &h, unsigned &pitch, unsigned &bpp)
{
    uint32_t fb = gpu.fb_start() ? gpu.fb_start() : av.fb;
    if (!av.pitch || !fb) return false;
    pitch = av.pitch;
    // 32-bit: LIN_A8R8G8B8 0x12, LIN_X8R8G8B8 0x1E (and the swizzled 0x06 / 0x07); else 16-bit (R5G6B5 0x11, X1R5G5B5)
    bpp = (av.format == 0x12 || av.format == 0x1E || av.format == 0x06 || av.format == 0x07) ? 4 : 2;
    w = pitch / bpp;
    h = w == 1280 ? 720 : w == 1920 ? 1080 : 480;
    addr = fb & 0x7FFFFFFFu;
    return true;
}

uint32_t Machine::display_hash()
{
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!display(fb, w, h, pitch, bpp)) return 0;
    uint32_t hash = 2166136261u;
    for (unsigned y = 0; y < h; y++) {
        const uint8_t *row = ptr(fb + y * pitch, w * bpp);
        if (!row) return 0;
        for (unsigned i = 0; i < w * bpp; i++) hash = (hash ^ row[i]) * 16777619u;
    }
    return hash;
}

// one overlay pixel at (dx, dy) inside its output rectangle: nearest texel of the YUV 4:2:2 surface, BT.601
void Machine::overlay_pixel(const Nv2a::Overlay &ov, uint32_t dx, uint32_t dy, uint8_t rgb[3])
{
    uint32_t sx = (uint32_t)((((uint64_t)ov.s0 << 16) + (uint64_t)dx * ov.ds_dx) >> 20);  // S is 12.4: << 16 = 20-bit fraction
    uint32_t sy = (uint32_t)((((uint64_t)ov.t0 << 17) + (uint64_t)dy * ov.dt_dy) >> 20);  // T is 12.3
    if (sx >= ov.in_w) sx = ov.in_w - 1;
    if (sy >= ov.in_h) sy = ov.in_h - 1;
    const uint32_t a = ov.addr + sy * ov.pitch + (sx & ~1u) * 2;
    const uint8_t *p = ptr(a, 4);
    if (!p) { rgb[0] = rgb[1] = rgb[2] = 0; return; }
    // YUY2 (Y0 U Y1 V) or UYVY (U Y0 V Y1)
    const int yv = ov.uyvy ? p[(sx & 1) ? 3 : 1] : p[(sx & 1) ? 2 : 0];
    const int u = (ov.uyvy ? p[0] : p[1]) - 128, v = (ov.uyvy ? p[2] : p[3]) - 128;
    const float yy = 1.164f * (float)(yv - 16);
    const float c[3] = {yy + 1.596f * (float)v, yy - 0.392f * (float)u - 0.813f * (float)v, yy + 2.017f * (float)u};
    for (int i = 0; i < 3; i++) rgb[i] = (uint8_t)(c[i] < 0 ? 0 : c[i] > 255 ? 255 : (int)c[i]);
}

bool Machine::screenshot_ppm(const char *path)
{
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!display(fb, w, h, pitch, bpp)) return false;
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    const Nv2a::Overlay ov = gpu.overlay();
    static const bool ov_trace = getenv("OLIVE_TRACE_OVERLAY") != nullptr;
    if (ov_trace)
    {
        uint32_t nz = 0;
        for (uint32_t i = 0; ov.active && i < ov.pitch * ov.in_h; i += 4) nz += rd32(ov.addr + i) != 0;
        logf("[video] overlay surface: %u non-zero words, first %08x %08x", nz, rd32(ov.addr), rd32(ov.addr + 4));
        logf("[video] overlay %d: addr %08x pitch %u %s in %ux%u at %u/16,%u/8 step %08x %08x out %u,%u %ux%u key %d %08x", ov.active, ov.addr,
             ov.pitch, ov.uyvy ? "UYVY" : "YUY2", ov.in_w, ov.in_h, ov.s0, ov.t0, ov.ds_dx, ov.dt_dy, ov.out_x, ov.out_y, ov.out_w, ov.out_h,
             ov.keyed, ov.key);
    }
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            uint32_t a = (fb & 0x7FFFFFFFu) + y * pitch + x * bpp;
            uint8_t rgb[3];
            const uint32_t raw = bpp == 4 ? rd32(a) & 0xFFFFFFu : rd16(a);
            if (ov.active && x - ov.out_x < ov.out_w && y - ov.out_y < ov.out_h && (!ov.keyed || raw == (ov.key & (bpp == 4 ? 0xFFFFFFu : 0xFFFFu)))) {
                overlay_pixel(ov, x - ov.out_x, y - ov.out_y, rgb);  // the video overlay, composited at scanout
                fwrite(rgb, 1, 3, f);
                continue;
            }
            if (bpp == 4) { uint32_t p = rd32(a); rgb[0] = (uint8_t)(p >> 16); rgb[1] = (uint8_t)(p >> 8); rgb[2] = (uint8_t)p; }
            else {
                uint16_t p = rd16(a);
                if (av.format == 0x11) { rgb[0] = (uint8_t)((p >> 11) << 3); rgb[1] = (uint8_t)(((p >> 5) & 63) << 2); rgb[2] = (uint8_t)((p & 31) << 3); }
                else { rgb[0] = (uint8_t)(((p >> 10) & 31) << 3); rgb[1] = (uint8_t)(((p >> 5) & 31) << 3); rgb[2] = (uint8_t)((p & 31) << 3); }
            }
            fwrite(rgb, 1, 3, f);
        }
    fclose(f);
    return true;
}

}  // namespace olive
