// Machine: construction, the JIT and title modules, guest memory allocation (physical pages, pool), handles and objects,
// and the per-machine log hook
#include "machine/machine.h"
#include "common/ledger.h"
#include "kernel/kernel.h"
#include "common/log.h"
#include "common/prof.h"

#include "jit/jit.h"
#include "hle/bink_natives.h"
#include "hle/bink_rows.h"
#include "hle/bink_idct.h"
#include "hle/bink_wait.h"
#include "hle/xmv_natives.h"
#include "hle/jcalg_natives.h"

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
    smbus.log = [](void *m, const char *line) { static_cast<Machine *>(m)->logf("%s", line); };
    smbus.log_ctx = this;
    gpu.ram = ram_base_;
    gpu.ram_size = RAM_SIZE;
    gpu.now_ns = [this] { return time_100ns() * 100; };
    ac97.ram = ram_base_;
    usb.ram = ram_base_;
    apu.ram = ram_base_, apu.ram_size = RAM_SIZE;
    apu.hle = hle_base_, apu.hle_phys = HLE_BASE & 0x7FFFFFFFu, apu.hle_size = HLE_SIZE;
    apu.log = [](void *m, const char *line) { static_cast<Machine *>(m)->logf("%s", line); };
    apu.log_ctx = this;
    usb.ram_size = RAM_SIZE;
    usb.hle = hle_base_;
    usb.hle_phys = HLE_BASE & 0x7FFFFFFFu;
    usb.hle_size = HLE_SIZE;
    ac97.ram_size = RAM_SIZE;
    map_devices();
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
    kern::setup_data(*this);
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
    kern::enable_fast_calls(*this);
    if (const char *s = getenv("OLIVE_JIT_MAXBLOCK")) jit->max_block_insns = (unsigned)atoi(s);  // debugging
    jit->overrun = !getenv("OLIVE_JIT_EXACT");  // slices may end a block late (timing only; tests keep exact slices)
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
    if (title) gpu.nowait_trap_param = title->signal_traps.param, gpu.nowait_trap_cmd = title->signal_traps.cmd;
    if (!jit) return;
    if (title || !lib_natives.empty()) {  // the title's natives, then the libraries found in its XBE
        std::vector<x86::jit::NativeDesc> all;
        if (title) all.assign(title->natives, title->natives + title->natives_n);
        all.insert(all.end(), lib_natives.begin(), lib_natives.end());
        jit->install_natives(all.data(), all.size());
    }
    if (title) jit->install_api_skips(title->api_skips, title->api_skips_n, title->api_skip_default);
}

// libraries the natives know, found by their code in the loaded image (not by title id): Bink 1, XMV, JCALG1
void Machine::detect_libraries()
{
    lib_natives.clear();
    std::vector<x86::hle::BinkRange> exec;
    for (const XbeInfo::Section &s : xbe.sections)
        if (s.flags & 4) exec.push_back({s.vaddr, s.vaddr + s.vsize});
    auto rd = [](void *ctx, uint32_t va, uint32_t len) -> const uint8_t * { return ((Machine *)ctx)->ptr(va, len); };
    x86::hle::BinkBuild b;
    if (x86::hle::bink_detect(rd, this, exec.data(), exec.size(), b)) {
        x86::jit::NativeDesc d[x86::hle::BINK_NATIVES];
        lib_natives.insert(lib_natives.end(), d, d + x86::hle::bink_native_descs(b, rd, this, d));
        logf("[xbe] Bink 1 at %08x (ExpandBink), BINK32 copy %08x, BinkOpen %08x: native Bink possible (marker binknative)", b.expand,
             b.copy32, b.open);
        x86::jit::NativeDesc r[x86::hle::BINK_ROW_NATIVES];
        const size_t nr = x86::hle::bink_row_descs(b, rd, this, r);
        lib_natives.insert(lib_natives.end(), r, r + nr);
        logf("[xbe] Bink row loops at %08x / %08x: %zu exact natives (marker binkrows)", b.row[0], b.row[1], nr);
        x86::jit::NativeDesc id[2];
        const size_t ni = x86::hle::bink_idct_descs(b, rd, this, id);
        lib_natives.insert(lib_natives.end(), id, id + ni);
        if (ni) logf("[xbe] Bink IDCTs at %08x / %08x: %zu exact natives (marker binkidct)", b.idct, b.idct_put, ni);
        x86::jit::NativeDesc wd[1];
        if (x86::hle::bink_wait_descs(b, rd, this, wd)) {
            lib_natives.push_back(wd[0]);
            logf("[xbe] BinkWait at %08x: its wait as a native (marker binkwait)", b.wait);
        }
    } else if (b.why) {
        logf("[xbe] Bink at %08x (ExpandBink), another build: %s (the guest decodes)", b.expand, b.why);
    }
    x86::hle::bink_set_build(b);
    x86::hle::XmvBuild xb;
    if (x86::hle::xmv_detect(rd, this, exec.data(), exec.size(), xb)) {
        x86::jit::NativeDesc d[x86::hle::XMV_NATIVES];
        lib_natives.insert(lib_natives.end(), d, d + x86::hle::xmv_native_descs(xb, rd, this, d));
        logf("[xbe] XMV colour converters at %08x / %08x: exact natives possible (marker xmvconv)", xb.conv[0], xb.conv[1]);
    }
    x86::hle::xmv_set_build(xb);
    const char *xwhy;
    if (const uint32_t ret = x86::hle::xmv_detect_decode(rd, this, exec.data(), exec.size(), &xwhy)) {  // X2a check (host)
        x86::jit::NativeDesc d[1];
        lib_natives.insert(lib_natives.end(), d, d + x86::hle::xmv_check_desc(ret, rd, this, d));
        logf("[xbe] XMV frame decode returns at %08x: WMV2 check possible (OLIVE_XMVCHECK)", ret);
    }
    x86::hle::XmvSite site;
    if (x86::hle::xmv_detect_site(rd, this, exec.data(), exec.size(), site, &xwhy)) {  // X2b
        x86::jit::NativeDesc d[1];
        lib_natives.insert(lib_natives.end(), d, d + x86::hle::xmv_decode_desc(site, rd, this, d));
        logf("[xbe] XMV frame decode at %08x: native WMV2 possible (marker xmvnative)", site.entry);
    } else if (xwhy)
        logf("[xbe] XMV frame decode: no native (%s)", xwhy);
    x86::hle::xmv_set_site(site);
    x86::hle::JcalgBuild jb;
    if (x86::hle::jcalg_detect(rd, this, exec.data(), exec.size(), jb)) {
        x86::jit::NativeDesc d[1];
        lib_natives.insert(lib_natives.end(), d, d + x86::hle::jcalg_native_descs(jb, rd, this, d));
        logf("[xbe] JCALG1 depacker at %08x: exact native possible (marker jcalg)", jb.fn);
    }
    x86::hle::jcalg_set_build(jb);
}

#if !OLIVE_RELEASE
void Machine::logf(const char *fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (log) log(buf);
}
#endif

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
    if (jit->fastmem() && fast_remap && !(hi & 0x1FFFF) && !(ram_off & 0x1FFFF) && xbe_phys >= xbe.base - lo &&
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
        title = olive::titles::find_title(title_id);
        const char *env = getenv("OLIVE_XBE_REMAP");
        xbe_remap = xbe_remap_force >= 0 ? xbe_remap_force != 0 : env ? atoi(env) != 0 : title && title->has(olive::titles::Q_XBE_REMAP);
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
        xbe.sections.push_back({rdstr(u32(h + 20)), vaddr, vsize, u32(h)});
    }
    detect_libraries();
    install_title();  // again: with the libraries found (the first call, before the image was in memory, had none)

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
    unsigned nimp = 0;
    for (uint32_t a = xbe.thunk_table; rd32(a); a += 4, nimp++) {
        uint32_t ord = rd32(a) & 0x7FFFFFFFu;
        wr32(a, kern::import_address(*this, ord));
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

// pick the next thread: waits are re-checked first (a satisfied wait makes its thread ready), then the
// highest priority ready thread runs. Among equals the running one keeps the CPU for its quantum, then
// they take turns (round robin). No switch at all at DISPATCH_LEVEL or above.
Thread *Machine::pick_thread(uint64_t &soonest)
{
    size_t &rr = rr_;
    Thread *next = nullptr;
    soonest = UINT64_MAX;
    const bool cur_ready = cur && cur != irq_ctx_.get() && !cur->terminated && !cur->suspend && cur->wait == Thread::Wait::None;
    if (cur_ready && irql() >= 2) next = cur;
    int32_t best = -1;
    for (size_t k = 0; k < threads.size() && !next; k++) {
        Thread *t = threads[(rr + k) % threads.size()].get();
        if (t->terminated || t->suspend) continue;
        if (t->wait != Thread::Wait::None) {
            uint32_t status;
            if (kern::wait_satisfied(*this, *t, status)) {
                t->wait = Thread::Wait::None;
                switch_to(t);
                kern::finish_call(*this, *t, status, t->pending_pop);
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
    return next;
}

// no thread ready: wait for the GPU thread if it is drawing, else skip guest time to the first event (a thread's
// timeout, a vertical blank, a timer; with USB or audio running the next millisecond); false: the run ends
bool Machine::idle_skip(uint64_t wake, uint64_t max_instructions)
{
    uint64_t soonest = wake;  // earliest thread timeout
    // idle skips stop at every vertical blank, and every millisecond while USB or audio run (their frames and
    // interrupts), so results do not depend on how callers slice the run
    if (next_vblank < soonest) soonest = next_vblank;
    if (kern::next_timer(*this) < soonest) soonest = kern::next_timer(*this);
    if (usb.running() || ac97.running()) {
        uint64_t now = time_100ns(), ms = now - (now - boot_time) % 10000 + 10000;
        if (ms < soonest) soonest = ms;
    }
    bool any = false;
    for (auto &t : threads) any |= !t->terminated;
    if (!any) { logf("[kernel] all threads exited"); stopped = true; return false; }
    if (wake == UINT64_MAX && interrupts.empty() && timers.empty() && pending_reads.empty()) { logf("[kernel] deadlock: every thread waits forever"); stopped = true; exit_code = 2; return false; }
    // threaded GPU still drawing: wait for it first (what it finishes may wake a thread); skipping ahead
    // instead would let vertical blanks pass while the frame is still being drawn
    const unsigned ik = soonest == next_vblank ? 0 : soonest == kern::next_timer(*this) ? 1 : soonest == wake ? 3 : 2;
    if (gpu.gpu_busy() && !(gpu_pipeline && gpu.pipeline_skip_ok(Nv2a::Q_IDLE, vblanks))) { idle_drain_n[ik]++; gpu.quiesce(Nv2a::Q_IDLE); return true; }
    idle_skip_n[ik]++;
    // idle: skip virtual time to the first timeout
    uint64_t need = (soonest - boot_time) * 733 / 10 + 1;
    if (need > max_instructions) need = max_instructions;  // a caller pacing in real time sees every frame
    if (need > instructions) instructions = need;
    return true;
}

// a guest fault or unimplemented instruction: logged with the bytes at eip, the registers and the call chain;
// the run stops (exit code 3)
void Machine::report_fault(Thread &th)
{
    const x86::Cpu &c = th.cpu;
    const char *why = c.fault == x86::Fault::UNIMPL ? "unimplemented instruction" : "fault";
    uint8_t b[8] = {};
    for (int k = 0; k < 8; k++) b[k] = rd8(c.eip + k);
    logf("[cpu] thread %u: %s %d at %08x (bytes %02x %02x %02x %02x %02x %02x) addr %08x | eax=%08x ebx=%08x "
         "ecx=%08x edx=%08x esi=%08x edi=%08x ebp=%08x esp=%08x",
         th.id, why, (int)c.fault, c.eip, b[0], b[1], b[2], b[3], b[4], b[5], c.fault_addr, c.r[0], c.r[3],
         c.r[1], c.r[2], c.r[6], c.r[7], c.r[5], c.r[4]);
    {  // the call chain by frame pointers (return addresses), as far as ebp frames go
        std::string s;
        uint32_t fp = c.r[x86::EBP];
        for (int n = 0; n < 16 && fp >= th.stack_lo && fp + 8 <= th.stack_hi; n++) {
            char t[12];
            snprintf(t, sizeof t, " %08x", rd32(fp + 4));
            s += t;
            const uint32_t up = rd32(fp);
            if (up <= fp) break;
            fp = up;
        }
        logf("[cpu] thread %u: frames (return addresses):%s", th.id, s.c_str());
    }
    stopped = true;
    exit_code = 3;
}

// one slice (up to SLICE instructions) of thread next: guest code through the JIT or the interpreter, kernel calls
// at the thunks, thread exit, debug services; ends early when the thread waits, yields or ends
void Machine::run_slice(Thread *next, uint64_t (*clk)())
{
    const uint32_t SLICE = 20000;
    x86::Cpu &c = next->cpu;
    // the TSC is the machine's: guest time (733 MHz, KeQueryPerformanceCounter's clock), not this thread's own
    // instruction count (a thread that slept would see time stand still; the XDK movie player paces by RDTSC)
    c.tsc = instructions;
    for (uint32_t i = 0; i < SLICE && !stopped && cur == next && next->wait == Thread::Wait::None && !next->terminated;) {
        // the JIT runs up to the end of the slice or the next fault (kernel thunk); the interpreter one step
        uint64_t n = 1;
        const uint64_t t_cpu = clk ? clk() : 0;
        if (jit) { n = jit_run ? jit_run(*next, SLICE - i) : jit->run(c, SLICE - i); if (clk) { const uint64_t d = clk() - t_cpu; cpu_ticks += d, next->run_ticks += d; } }
        else {
            if (on_step) on_step(*next);  // host debugging (olive_run OLIVE_TRACE_FN)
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
                kern::call(*this, *next, ord);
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
        report_fault(*next);
        break;
    }
}

// spin skip (Machine::spin_skip): the thread ended this slice exactly as its last one (eip, registers, flags,
// the lazy flag record), so it made no progress in SLICE instructions: a busy wait on memory something else
// changes (an interrupt handler, a timer, the GPU). With no other thread ready, guest time skips to the next
// event as when every thread waits (e.g. a menu's frame limiter polling a tick counter). Off by default:
// tests keep their exact timing.
void Machine::spin_check(Thread *next, uint64_t max_instructions)
{
    const x86::Cpu &c = next->cpu;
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
                    gpu.quiesce(Nv2a::Q_SPIN);  // waiting for the GPU thread: let it finish rather than skip frames
                } else {
                    uint64_t soon = next_vblank;
                    if (kern::next_timer(*this) < soon) soon = kern::next_timer(*this);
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

bool Machine::run_until(uint64_t max_instructions)
{
    olive::led::Scope led_s(olive::led::L_SCHED);
    while (!stopped && instructions < max_instructions) {
        uint64_t (*const clk)() = prof::on(prof_clock);
        const uint64_t t_tick = clk ? clk() : 0;
        {
            olive::led::Scope led_t(olive::led::L_TICK);
            kern::tick(*this);
        }
        if (clk) tick_ticks += clk() - t_tick;
        sched_loops++;
        if (stopped) break;  // e.g. a vertical-blank hook ended the run
        uint64_t soonest;
        Thread *next = pick_thread(soonest);
        if (!next) {
            if (!idle_skip(soonest, max_instructions)) break;
            continue;
        }
        switch_to(next);
        run_slice(next, clk);
        spin_check(next, max_instructions);
    }
    return !stopped;
}

Thread *Machine::thread_of(uint32_t kthread)
{
    for (auto &t : threads)
        if (t->ethread == kthread) return t.get();
    return nullptr;
}

}  // namespace olive
