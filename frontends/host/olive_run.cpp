// Host runner: olive_run <file.xbe> [max-million-instructions] [--shot <vblanks> <out.ppm>] [--fs <root>]
//   [--every <vblanks> <dir>] (a PPM every N vblanks, keeps running) [--press <vblank>:<BUTTON>] (held 10 vblanks,
//   or <vblank>:<BUTTON>:<len>; START BACK UP DOWN LEFT RIGHT A B X Y BLACK WHITE LT RT, sticks LX- LX+ LY- LY+ RX- RX+
//   RY- RY+; repeatable)
//   [--save-at <vblank> <file>] (save state there, keep running) [--load <file>] (start from a saved state;
//   the instruction limit then counts from there) [--wav <file>] (the APU mix as a 48 kHz stereo WAV)
// --fs: file-system root (cdrom0/ = D:, hdd0/pN/ = partitions; default /tmp/olive-fs)
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <thread>
#include <unordered_map>
#include <string.h>

#include <string>
#include <vector>

#include "machine/machine.h"
#include "jit/jit.h"
#include "jit/funit/discover.h"
#include "jit/funit/ir_interp.h"
#include "jit/funit/lift.h"
#include "jit/funit/lower.h"
#include "jit/funit/promote.h"
#include "cpu/x86_interp.h"
#include "test/call_watch.h"
#include "titles/title.h"
#include "cpu/x86_lazyflags.h"
#include "hw/nv2a/stream_hash.h"
#include "hle/bink_natives.h"
#include "hle/jcalg_natives.h"
#include "hle/xmv_natives.h"
#include "host/xmv/xmv_check.h"
#include "host/bink/bink_native.h"
#include "host/xmv/xmv_native.h"
#include "cpu/x86_interp.h"
#include "kernel/kernel.h"

namespace {

// the machine: one per run, constructed on first use; the hooks below are plain function pointers or capture nothing
olive::Machine &machine()
{
    static olive::Machine m;
    return m;
}

void log_line(const char *s) { puts(s); fflush(stdout); }
uint64_t host_ns()
{
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------- the command line
struct Press { uint64_t at, len; std::string name; };
struct Options {
    uint64_t limit = 2000;
    uint64_t shot_at = 0;
    std::string shot_path;
    std::string fs_root = "/tmp/olive-fs";
    std::vector<std::pair<uint64_t, std::string>> saves;  // --save-at (repeatable)
    std::string load_path, wav_path;
    uint64_t every = 0, next_shot = 0;
    std::string every_dir;
    std::vector<Press> presses;
    bool gpu_thread = getenv("OLIVE_GPU_THREAD") != nullptr;  // stage 2a: the GPU on its own thread
};

void parse_args(int argc, char **argv, Options &o)
{
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--shot") && i + 2 < argc) { o.shot_at = strtoull(argv[i + 1], 0, 0); o.shot_path = argv[i + 2]; i += 2; }
        else if (!strcmp(argv[i], "--fs") && i + 1 < argc) o.fs_root = argv[++i];
        else if (!strcmp(argv[i], "--gpu-thread")) o.gpu_thread = true;
        else if (!strcmp(argv[i], "--save-at") && i + 2 < argc) { o.saves.push_back({strtoull(argv[i + 1], 0, 0), argv[i + 2]}); i += 2; }
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) o.load_path = argv[++i];
        else if (!strcmp(argv[i], "--wav") && i + 1 < argc) o.wav_path = argv[++i];
        else if (!strcmp(argv[i], "--every") && i + 2 < argc) { o.every = strtoull(argv[i + 1], 0, 0); o.every_dir = argv[i + 2]; i += 2; }
        else if (!strcmp(argv[i], "--press") && i + 1 < argc) {
            const char *a = argv[++i], *c = strchr(a, ':');
            if (c) {
                std::string n = c + 1;
                uint64_t len = 10;
                size_t d = n.find(':');
                if (d != std::string::npos) { len = strtoull(n.c_str() + d + 1, 0, 0); n.resize(d); }
                o.presses.push_back({strtoull(a, 0, 0), len, n});
            }
        }
        else o.limit = strtoull(argv[i], 0, 0);
}
}

bool read_file(const char *path, std::vector<uint8_t> &d)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return false; }
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    return true;
}

// ---------------------------------------------------------------- OLIVE_NULLHW / OLIVE_TEXSTAT / OLIVE_MODESTAT
// OLIVE_NULLHW: a hardware backend that takes every draw and draws nothing: the GPU thread's command work as on
// the console, minus GX2 (profiling the pusher, methods and vertex stage; the frame comes out unrendered)
// OLIVE_TEXSTAT (with OLIVE_NULLHW): the GX2 renderer's texture cache replayed (same key, 48 MB / keep 32 MB LRU);
// its misses decoded through tex_decode and counted by guest format, printed at the end
struct TexStat {
    std::map<std::array<uint64_t, 5>, std::pair<uint64_t, uint32_t>> cache;  // key -> last draw, bytes
    std::map<std::array<uint64_t, 4>, uint64_t> last_hash;
    uint64_t bytes = 0, draw_no = 0, evictions = 0;
    struct Fmt { uint64_t miss = 0, texels = 0, ns = 0, changed = 0, evicted = 0, fresh = 0; unsigned path = 0; };
    std::map<unsigned, Fmt> fmt;
    std::map<std::array<uint64_t, 4>, uint64_t> seen;  // stage identity -> misses
    std::vector<uint8_t> img;
};
TexStat ts;

// ---- X2b harness (OLIVE_XMVNATIVE, OLIVE_XMVSTATE; tests/xmv/x2b.sh)
// OLIVE_XMVSTATE: at every return of the XMV frame decode, a digest of the whole guest state but the exempt parts
// (src/hle/xmv_natives.h): RAM and the HLE region except the decode's dead stack (the 32 KB below the call's esp) and
// the decoder contexts' private ranges (XMV_CTX_PRIVATE),
// every thread's registers (the decoding thread's eax, ecx, edx and flags dead there; its xmm and x87 / MMX data
// registers left out: the decode leaves MMX / SSE values there, volatile across a call, tags unchanged), FPU / SSE state, segment bases,
// time (instructions, vblanks), audio and GPU counters, timers and pending reads. Two runs that should match print the
// same XMVSTATE lines. With OLIVE_XMVSTATE=planes the context's six plane buffers are left out too.
struct XmvState {
    bool on = false, planes = false;
    uint64_t frames = 0;
    uint32_t dead_hi = 0;  // the decode's esp at its entry (dead stack: [dead_hi - 0x8000, dead_hi))
    const olive::Thread *dec = nullptr;  // the decoding thread
    std::vector<std::pair<uint32_t, uint32_t>> plane_ranges, private_ranges;
} xs;
uint32_t fnv_add(uint32_t h, const void *p, size_t n)
{
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}
uint32_t xmv_digest(olive::Machine &m, const olive::Thread *dec, uint32_t *ram_h)
{
    uint8_t *ram = m.ram_host();
    std::vector<std::pair<uint32_t, uint32_t>> skip;  // physical [lo, hi)
    if (xs.dead_hi) skip.push_back({(xs.dead_hi - 0x8000) & 0x0FFFFFFF, xs.dead_hi & 0x0FFFFFFF});
    if (xs.planes) skip.insert(skip.end(), xs.plane_ranges.begin(), xs.plane_ranges.end());
    skip.insert(skip.end(), xs.private_ranges.begin(), xs.private_ranges.end());
    std::sort(skip.begin(), skip.end());
    uint32_t h = 2166136261u, at = 0;
    for (auto &r : skip) {
        if (r.first > at) h = fnv_add(h, ram + at, r.first - at);
        at = std::max(at, r.second);
    }
    if (at < olive::RAM_SIZE) h = fnv_add(h, ram + at, olive::RAM_SIZE - at);
    if (ram_h) *ram_h = h;
    h = fnv_add(h, m.hle_host(), olive::HLE_SIZE);
    for (auto &tp : m.threads) {
        x86::Cpu c = tp->cpu;
        x86::jit::materialize(c);
        uint32_t r[8];
        memcpy(r, c.r, sizeof r);
        uint32_t fl = c.eflags & ~c.undef_flags;
        if (tp.get() == dec) r[x86::EAX] = r[x86::ECX] = r[x86::EDX] = 0, fl &= ~0x8D5u;  // dead at the return
        const uint32_t w[5] = {c.eip, fl, c.mxcsr, (uint32_t)tp->terminated, (uint32_t)tp->wait};
        h = fnv_add(h, r, sizeof r), h = fnv_add(h, w, sizeof w), h = fnv_add(h, c.segbase, sizeof c.segbase);
        if (tp.get() != xs.dec) {
            h = fnv_add(h, c.xmm, sizeof c.xmm);
            for (int i = 0; i < 8; i++) h = fnv_add(h, &c.fpu.st[i].sig, 8), h = fnv_add(h, &c.fpu.st[i].se, 2);
        }
        const uint32_t fw[4] = {c.fpu.top, c.fpu.empty, c.fpu.cw, c.fpu.sw};
        h = fnv_add(h, fw, sizeof fw);
        h = fnv_add(h, &tp->executed, 8);
    }
    const uint64_t t[6] = {m.instructions, m.vblanks, m.ac97.words, m.ac97.hash, m.gpu.methods, (uint64_t)m.pending_reads.size()};
    h = fnv_add(h, t, sizeof t);
    for (auto &kv : m.timers) h = fnv_add(h, &kv.first, 4), h = fnv_add(h, &kv.second.due, 8);
    for (auto &pr : m.pending_reads) h = fnv_add(h, &pr.due, 8), h = fnv_add(h, &pr.pos, 8);
    return h;
}
void xmv_state_line(olive::Machine &m, uint32_t ctx, uint32_t data, uint32_t size)
{
    xs.frames++;
    const uint8_t *c = m.ptr(ctx, 0x108);
    if (c && std::none_of(xs.private_ranges.begin(), xs.private_ranges.end(), [&](auto &r) { return r.first == (ctx & 0x0FFFFFFF); }))
    {
        for (auto &r : x86::hle::XMV_CTX_PRIVATE) xs.private_ranges.push_back({(ctx & 0x0FFFFFFF) + r[0], (ctx & 0x0FFFFFFF) + r[1]});
        xs.private_ranges.push_back({ctx & 0x0FFFFFFF, (ctx & 0x0FFFFFFF) + x86::hle::XMV_CTX_READER_DEAD});
    }
    if (c && xs.plane_ranges.empty()) {
        const uint32_t mb = x86::ld32(c + x86::hle::XMV_CTX_MBW) * x86::ld32(c + x86::hle::XMV_CTX_MBH);
        for (int s = 0; s < 2; s++)
            for (int p = 0; p < 3; p++) {
                const uint32_t a = x86::ld32(c + (s ? x86::hle::XMV_CTX_BACK : x86::hle::XMV_CTX_SHOWN) + 4 * p) & 0x0FFFFFFF;
                xs.plane_ranges.push_back({a, a + (p ? 64 : 256) * mb});
            }
    }
    // the return: esp = the call's esp + 8 (ret 4)
    xs.dead_hi = m.cur ? m.cur->cpu.r[x86::ESP] - 8 : 0;
    xs.dec = m.cur;
    uint32_t rh = 0;
    const uint32_t h = xmv_digest(m, m.cur, &rh);
    printf("[host] XMVSTATE %llu instr %llu vbl %llu data %08x size %u | ram %08x all %08x\n", (unsigned long long)xs.frames,
           (unsigned long long)m.instructions, (unsigned long long)m.vblanks, data, size, rh, h);
    // OLIVE_XMVRAM=<frame>:<file>: RAM at that frame's return (a divergence's search)
    if (const char *e = getenv("OLIVE_XMVRAM"))
        if (strtoull(e, nullptr, 10) == xs.frames)
            if (FILE *f = fopen(strchr(e, ':') ? strchr(e, ':') + 1 : "xmvram.bin", "wb")) fwrite(m.ram_host(), 1, olive::RAM_SIZE, f), fclose(f);
    if (getenv("OLIVE_XMVRAM"))
        for (auto &tp : m.threads) printf("[host] XMVSTATE   thread eip %08x executed %llu\n", tp->cpu.eip, (unsigned long long)tp->executed);
}

// OLIVE_XMVNATIVE=shadow: the harness's hook. The guest's own decode runs to its return on a private copy of RAM
// (interpreter); its back planes are copied in and its instruction count is charged in slices (the native stays at
// the entry, nothing changed, until the last slice), so the run's timing, thread switches and interrupts are the
// guest's. With OLIVE_JIT_OVERRUN=0 in both runs, an off run and a shadow run must print the same XMVSTATE lines: the
// native's own handling (arguments, return, registers, stack, the double buffer, the stream position) is then exact.
// The copy's writes outside the back planes, the dead stack and the private ranges are reported (XMVSHADOW lines): they
// would break the exempt-range definition. As with the native, guest RAM's private ranges stay as they are and the
// thread's xmm / x87 data registers too: the decode's private state is kept on the side and put into the next
// frame's copy, so a reader of the private ranges outside the decode would make the runs differ. A write to them from
// outside the decode (between two frames) is reported and taken over.
struct Shadow {
    bool active = false;
    uint32_t ctx = 0, data = 0;
    uint64_t left = 0, frames = 0, outside = 0, regs_bad = 0, faults = 0, instr = 0, state_bad = 0;  // instr: the guest decodes' total count
    std::vector<uint8_t> planes[3];
    std::map<uint32_t, std::pair<std::vector<uint8_t>, std::vector<uint8_t>>> priv;  // ctx -> the decode's, guest RAM's
    uint64_t priv_outside = 0;
    std::vector<uint8_t> snap;
} sh;
int xmv_shadow(x86::Cpu &c, const x86::hle::XmvFrame &f, uint32_t budget, uint32_t &charge)
{
    olive::Machine &m = machine();
    if (!sh.active || sh.ctx != f.ctx) {
        x86::Memory &me = *c.mem;
        uint8_t *ram = me.code_base;
        sh.snap.assign(ram, ram + me.code_size);
        x86::Memory::Region saved[8];
        memcpy(saved, me.regions, sizeof saved);
        for (int i = 0; i < me.nregions; i++)
            if (me.regions[i].host >= ram && me.regions[i].host < ram + me.code_size) me.regions[i].host = sh.snap.data() + (me.regions[i].host - ram);
        const uint32_t pc = f.ctx & 0x0FFFFFFF, plen = x86::hle::XMV_CTX_PRIVATE_END;
        auto pv = sh.priv.find(f.ctx);
        if (pv != sh.priv.end()) {
            uint32_t d = 0;  // a byte written from outside the decode is taken over, the others are the decode's
            for (auto &r : x86::hle::XMV_CTX_PRIVATE)
                for (uint32_t o = r[0]; o < r[1]; o++)
                    if (pv->second.second[o] != ram[pc + o]) d = d ? d : o;
                    else sh.snap[pc + o] = pv->second.first[o];
            if (d && sh.priv_outside++ < 5)
                printf("[host] XMVSHADOW frame %llu: the private ranges written outside the decode (context +%x)\n", (unsigned long long)sh.frames + 1, d);
        }
        x86::Cpu k = c;
        k.eip = x86::hle::xmv_site().entry;  // (generated code does not store eip before a native)
        x86::jit::materialize(k);
        const uint32_t esp0 = k.r[x86::ESP];
        uint64_t n = 0;
        while (k.fault == x86::Fault::None && !(k.eip == x86::hle::xmv_site().ret && k.r[x86::ESP] == esp0 + 8) && n < 400000000) x86::step(k), n++;
        memcpy(me.regions, saved, sizeof saved);
        if (k.fault != x86::Fault::None || n >= 400000000) {
            if (sh.faults++ < 5) printf("[host] XMVSHADOW frame %llu: the guest decode did not return (fault %d at %08x)\n", (unsigned long long)sh.frames + 1, (int)k.fault, k.eip);
            return 0;
        }
        const uint32_t back[3] = {x86::ld32(m.ptr(f.ctx + x86::hle::XMV_CTX_BACK, 4)), x86::ld32(m.ptr(f.ctx + x86::hle::XMV_CTX_BACK + 4, 4)),
                                  x86::ld32(m.ptr(f.ctx + x86::hle::XMV_CTX_BACK + 8, 4))};
        uint32_t out_n = 0, out_lo = 0, out_hi = 0;
        for (uint32_t o = 0; o < me.code_size; o++) {
            if (sh.snap[o] == ram[o]) continue;
            bool ok = o < (esp0 & 0x0FFFFFFF) && o >= (esp0 & 0x0FFFFFFF) - 0x8000;
            for (int p = 0; p < 3 && !ok; p++) ok = o >= (back[p] & 0x0FFFFFFF) && o < (back[p] & 0x0FFFFFFF) + f.plane_len[p];
            for (auto &r : x86::hle::XMV_CTX_PRIVATE) ok |= o >= (f.ctx & 0x0FFFFFFF) + r[0] && o < (f.ctx & 0x0FFFFFFF) + r[1];
            ok |= o >= (f.ctx & 0x0FFFFFFF) && o < (f.ctx & 0x0FFFFFFF) + x86::hle::XMV_CTX_READER_DEAD + 4;  // the reader (+8: the native's)
            if (o >= (f.ctx & 0x0FFFFFFF) + 8 && o < (f.ctx & 0x0FFFFFFF) + 12 && x86::ld32(sh.snap.data() + (f.ctx & 0x0FFFFFFF) + 8) != x86::ld32(ram + pc + 8) + f.size)
                ok = false;
            if (!ok) {  // every such byte: the first and the last
                out_lo = out_n++ ? out_lo : o, out_hi = o;
            }
        }
        if (out_n && sh.outside++ < 5)
            printf("[host] XMVSHADOW frame %llu: the guest decode wrote %u bytes in %08x..%08x (context %+d..%+d) outside the back planes, its stack and the private ranges\n",
                   (unsigned long long)sh.frames + 1, out_n, out_lo, out_hi, (int)(out_lo - (f.ctx & 0x0FFFFFFF)), (int)(out_hi - (f.ctx & 0x0FFFFFFF)));
        if (k.r[x86::EBX] != c.r[x86::EBX] || k.r[x86::ESI] != c.r[x86::ESI] || k.r[x86::EDI] != c.r[x86::EDI] || k.r[x86::EBP] != c.r[x86::EBP])
            if (sh.regs_bad++ < 5) printf("[host] XMVSHADOW frame %llu: the guest decode changed ebx / esi / edi / ebp\n", (unsigned long long)sh.frames + 1);
        {  // the rest of the thread's state the decode may leave changed (the native does not)
            x86::Cpu c0 = c;
            x86::jit::materialize(c0);
            std::string d;
            if (memcmp(k.xmm, c0.xmm, sizeof k.xmm)) d += " xmm";
            if (k.mxcsr != c0.mxcsr) d += " mxcsr";
            if (k.fpu.top != c0.fpu.top || k.fpu.empty != c0.fpu.empty) d += " fpu-tags(" + std::to_string(c0.fpu.top) + "/" + std::to_string(c0.fpu.empty) + ">" + std::to_string(k.fpu.top) + "/" + std::to_string(k.fpu.empty) + ")";
            if (k.fpu.cw != c0.fpu.cw || k.fpu.sw != c0.fpu.sw) d += " fpu-cw-sw";
            for (int i = 0; i < 8; i++)
                if (k.fpu.st[i].sig != c0.fpu.st[i].sig || k.fpu.st[i].se != c0.fpu.st[i].se) { d += " st" + std::to_string(i); }
            if (memcmp(k.segbase, c0.segbase, sizeof k.segbase)) d += " segbase";
            if ((k.eflags ^ c0.eflags) & ~0x8D5u & ~c0.undef_flags) d += " eflags";
            if (!d.empty() && sh.state_bad++ < 5) printf("[host] XMVSHADOW frame %llu: the guest decode also changed%s\n", (unsigned long long)sh.frames + 1, d.c_str());
        }
        for (int p = 0; p < 3; p++) {
            const uint8_t *src = sh.snap.data() + (back[p] & 0x0FFFFFFF);
            sh.planes[p].assign(src, src + f.plane_len[p]);
        }
        if (getenv("OLIVE_XMVSHADOW_CTX")) {  // the context's head (the bit reader) at the entry and as the decode leaves it
            printf("[host] XMVSHADOW frame %llu ctx head in ", (unsigned long long)sh.frames + 1);
            for (int i = 0; i < 0x10; i += 4) printf(" %08x", x86::ld32(ram + pc + i));
            printf(" | out");
            for (int i = 0; i < 0x10; i += 4) printf(" %08x", x86::ld32(sh.snap.data() + pc + i));
            printf(" | data %08x size %u\n", f.data ? (uint32_t)x86::ld32(ram + pc + 8) : 0, f.size);
        }
        sh.priv[f.ctx] = {std::vector<uint8_t>(sh.snap.begin() + pc, sh.snap.begin() + pc + plen), std::vector<uint8_t>(ram + pc, ram + pc + plen)};
        sh.active = true, sh.ctx = f.ctx, sh.left = n, sh.frames++, sh.instr += n;
    }
    if (sh.left > budget) {  // not yet: this slice's share of the guest's count
        charge = budget, sh.left -= budget;
        return 2;
    }
    charge = (uint32_t)sh.left;
    sh.active = false;
    for (int p = 0; p < 3; p++) memcpy(f.plane[p], sh.planes[p].data(), f.plane_len[p]);
    return charge ? 1 : 0;
}
bool texstat = getenv("OLIVE_TEXSTAT") != nullptr, nullhw = getenv("OLIVE_NULLHW") != nullptr;
// OLIVE_MODESTAT: draws counted by texture-stage modes, dot mappings, stage inputs and target format (the software
// renderer still draws them), printed at the end
bool modestat = getenv("OLIVE_MODESTAT") != nullptr;
std::map<uint64_t, std::pair<uint64_t, uint64_t>> modes;  // key -> draws, triangles
struct NullHw : olive::Nv2aBackend {
    bool draw(olive::Nv2a &g, const std::vector<olive::Nv2aVtx> &v) override
    {
        if (modestat) {
            olive::Nv2a::ShadeSetup S;
            g.shade_setup(S);
            uint64_t k = 0;
            for (unsigned i = 0; i < 4; i++) k |= (uint64_t)S.tex_mode[i] << (5 * i);
            k |= (uint64_t)(g.kelvin(0x1E74) & 0xFFF) << 20 | (uint64_t)((g.kelvin(0x1E78) >> 16) & 0xFF) << 32;
            k |= (uint64_t)(g.kelvin(0x208) & 0xFFFF) << 40;
            auto &e = modes[k];
            e.first++, e.second += v.size() / 3;
            if (!texstat) return false;
        }
        if (!texstat) return true;
        olive::Nv2a::ShadeSetup S;
        g.shade_setup(S);
        ts.draw_no++;
        for (unsigned i = 0; i < 4; i++) {
            if (S.tex_mode[i] != 1) continue;
            olive::Nv2a::TexView t = g.tex_view(i);
            if (t.border || t.d > 1 || (t.color >= 0x2A && t.color <= 0x31)) continue;
            uint32_t src = t.dxt ? ((t.w + 3) / 4) * ((t.h + 3) / 4) * (t.color == 0x0C ? 8 : 16)
                                 : (t.linear_layout ? t.pitch * t.h : t.w * t.h * t.bpp);
            uint64_t h = 1469598103934665603ull;
            for (uint32_t k = 0; k < src; k++) h = (h ^ g.ram[(t.base + k) & (g.ram_size - 1)]) * 1099511628211ull;
            std::array<uint64_t, 5> key = {t.base, t.t[1], (uint64_t)t.w << 32 | t.h, h, t.t[7]};
            std::array<uint64_t, 4> id = {t.base, t.t[1], (uint64_t)t.w << 32 | t.h, t.t[7]};
            auto it = ts.cache.find(key);
            if (it != ts.cache.end()) { it->second.first = ts.draw_no; continue; }
            TexStat::Fmt &f = ts.fmt[t.color];
            auto lh = ts.last_hash.find(id);
            if (lh == ts.last_hash.end()) f.fresh++;
            else if (lh->second != h) f.changed++;
            else f.evicted++;
            ts.last_hash[id] = h;
            uint32_t sz = ((t.w + 63) & ~63u) * t.h * 4;
            if (ts.bytes + sz > (48u << 20)) {
                std::vector<std::pair<uint64_t, std::array<uint64_t, 5>>> lru;
                for (auto &kv : ts.cache) lru.push_back({kv.second.first, kv.first});
                std::sort(lru.begin(), lru.end());
                for (auto &e : lru) {
                    if (ts.bytes <= (32u << 20) || e.first >= ts.draw_no) break;
                    ts.bytes -= ts.cache[e.second].second;
                    ts.cache.erase(e.second);
                    ts.evictions++;
                }
            }
            ts.cache[key] = {ts.draw_no, sz};
            ts.bytes += sz;
            ts.img.resize((size_t)t.w * t.h * 4);
            auto t0 = std::chrono::steady_clock::now();
            bool fast = g.tex_decode(t, ts.img.data(), t.w * 4);
            if (!fast)
                for (unsigned y = 0; y < t.h; y++)
                    for (unsigned x = 0; x < t.w; x++) {
                        float c[4];
                        g.tex_texel(t, (int)x, (int)y, c);
                        for (int q = 0; q < 4; q++) ts.img[(y * t.w + x) * 4 + q] = (uint8_t)(c[q] * 255.0f + 0.5f);
                    }
            f.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            f.miss++, f.texels += t.w * t.h;
            f.path |= (fast ? 1 : 2) | (t.linear_layout ? 8 : 4) | (t.dxt ? 16 : 0);
            ts.seen[id]++;
        }
        return nullhw;  // texstat alone: the software renderer draws it (render targets change as on the console)
    }
    void sync() override {}
    bool pending() const override { return false; }
    void clear_zeta(olive::Nv2a &, uint32_t, bool, bool) override {}
    bool clear_color(olive::Nv2a &, int, int, int, int, uint32_t, uint32_t) override { return true; }
};
NullHw null_hw;

// ---------------------------------------------------------------- OLIVE_GPUSTREAM (D1a)
// a backend that draws nothing and hashes every call it gets (src/hw/nv2a/stream_hash.h): the triangles and the whole
// NV097 state of each draw, clears; one hash per 10 emulated vblanks (not the guest's flips: titles flip in different
// ways). Two runs of a state must print the same list (GPU thread off: deterministic); an exact GPU-side change must
// keep it. Printed at the end (GPUSTREAM lines)
bool gpustream = getenv("OLIVE_GPUSTREAM") != nullptr;
struct GpuStreamHw : olive::Nv2aBackend {
    olive::StreamHash s;
    uint64_t at = 0, calls = 0;
    void frame(olive::Nv2a &)
    {
        const uint64_t f = machine().vblanks / 10;
        if (!calls) at = f;  // buckets from the first call (a loaded state starts at its own vblank count)
        while (at < f) s.end_frame(), at++;
        calls++;
    }
    // OLIVE_GPUSTREAM_DUMP=N: the first N calls' state and data hashes (GSDUMP lines; where two streams part);
    // OLIVE_GPUSTREAM_DUMPAT=k: call k's whole state (GSSTATE lines, non-zero words)
    long dump = getenv("OLIVE_GPUSTREAM_DUMP") ? atol(getenv("OLIVE_GPUSTREAM_DUMP")) : 0;
    long dump_at = getenv("OLIVE_GPUSTREAM_DUMPAT") ? atol(getenv("OLIVE_GPUSTREAM_DUMPAT")) : -1;
    static uint64_t fnv(const void *p, size_t n)
    {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ull;
        return h;
    }
    uint64_t st_h = 0;
    void state(olive::Nv2a &g)
    {
        static uint32_t k[0x2000 / 4];
        for (uint32_t i = 0; i < 0x2000 / 4; i++) k[i] = g.kelvin(i * 4);
        // not state: ARRAY_ELEMENT16 / 32 carry index data (used as it comes, primitives.cpp; no renderer reads the
        // last value) and the element fast path writes them without telling the split, so the shadow's copy lags
        k[0x1800 / 4] = k[0x1808 / 4] = 0;
        k[olive::K_OLIVE_IDXREF / 4] = 0;  // D2: index data too (a ring word, not state)
        // nor the semaphore release value: it counts D3D's fences, which follow push-buffer space (MakeSpace), not
        // what is drawn (D2 ibr: fewer index words, fewer fences, the same draws)
        k[0x1D70 / 4] = 0;
        s.call(olive::StreamHash::STATE, k, sizeof k);
        if ((long)calls <= dump) st_h = fnv(k, sizeof k);
        if ((long)calls == dump_at)
            for (uint32_t i = 0; i < 0x2000 / 4; i++)
                if (k[i]) printf("GSSTATE %04x %08x\n", i * 4, k[i]);
    }
    void note(const char *kind, const void *p, size_t n)
    {
        if ((long)calls <= dump) printf("GSDUMP %llu %s state %016llx data %016llx n %zu\n", (unsigned long long)calls, kind, (unsigned long long)st_h, (unsigned long long)fnv(p, n), n);
    }
    bool draw(olive::Nv2a &g, const std::vector<olive::Nv2aVtx> &v) override
    {
        frame(g);
        state(g);
        s.call(olive::StreamHash::DRAW, v.data(), v.size() * sizeof v[0]);
        note("tris", v.data(), v.size() * sizeof v[0]);
        return true;
    }
    // taken as the GX2 backend takes them (the split queues them, so a refusal would lose the draw there): the
    // program inputs, or the indices (the arrays themselves are guest RAM, not hashed)
    bool draw_program(olive::Nv2a &g, const float *in, size_t n, unsigned prim) override
    {
        frame(g);
        state(g);
        s.word(prim);
        s.call(olive::StreamHash::DRAW_PROGRAM, in, n * 64 * sizeof(float));
        note("prog", in, n * 64 * sizeof(float));
        return true;
    }
    bool draw_arrays(olive::Nv2a &g, const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax) override
    {
        frame(g);
        state(g);
        s.word(prim), s.word(imin), s.word(imax);
        s.call(olive::StreamHash::DRAW_ARRAYS, idx, n * 4);
        note("arrays", idx, n * 4);
        return true;
    }
    void sync() override {}
    bool pending() const override { return false; }
    void clear_zeta(olive::Nv2a &g, uint32_t z, bool d, bool st) override
    {
        frame(g);
        const uint32_t w[3] = {z, d, st};
        s.call(olive::StreamHash::CLEAR_ZETA, w, sizeof w);
        note("zclear", w, sizeof w);
    }
    bool clear_color(olive::Nv2a &g, int x0, int y0, int x1, int y1, uint32_t c, uint32_t m) override
    {
        frame(g);
        const uint32_t w[6] = {(uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1, c, m};
        s.call(olive::StreamHash::CLEAR_COLOR, w, sizeof w);
        note("cclear", w, sizeof w);
        return true;
    }
};
GpuStreamHw gpustream_hw;
// OLIVE_GPUSPLIT: the GPU split (records -> shadow -> backend) inline on the emulator thread (D1a: with OLIVE_GPUSTREAM
// the stream must equal the direct path's; tools/gamerun.sh --split)
olive::Nv2a split_shadow;
void gpustream_report()
{
    gpustream_hw.s.end_frame();  // the frame in progress
    const auto &f = gpustream_hw.s.frames;
    uint64_t all = 1469598103934665603ull;
    for (uint64_t x : f) all = (all ^ x) * 1099511628211ull;
    printf("GPUSTREAM %zu frames, %llu calls, all %016llx\n", f.size(), (unsigned long long)gpustream_hw.calls, (unsigned long long)all);
    for (size_t i = 0; i < f.size(); i++) printf("GPUSTREAM frame %zu %016llx\n", i, (unsigned long long)f[i]);
}

// OLIVE_FLIPSHOT=N:path (D1d): the colour surface of the guest's Nth finished frame after the start (or the loaded state)
// into path (FrameShot, tools/frame-compare.py); FLIPSHOT line: the flip hash and the shot's own FNV must be equal
std::string flipshot_path;
void flipshot_setup(olive::Machine &m)
{
    const char *v = getenv("OLIVE_FLIPSHOT");
    if (!v) return;
    const char *c = strchr(v, ':');
    const uint32_t n = (uint32_t)strtoul(v, nullptr, 10);
    if (!c || !n) { fprintf(stderr, "OLIVE_FLIPSHOT=N:path\n"); exit(2); }
    flipshot_path = c + 1;
    m.gpu.hash_flip = m.gpu.guest_flips.load() + n;
    m.gpu.flip_shot_on = true;
}
void flipshot_report(olive::Machine &m)
{
    if (flipshot_path.empty()) return;
    const olive::FrameShot &s = m.gpu.flip_shot;
    if (!s.taken()) { printf("FLIPSHOT none (flip %u not reached, %u flips)\n", m.gpu.hash_flip, m.gpu.guest_flips.load()); return; }
    const uint32_t fh = m.gpu.flip_hash.load(), fnv = olive::surface_fnv(s.bytes.data(), (uint32_t)s.bytes.size()) | 1u;
    const bool ok = olive::write_frame_shot(flipshot_path.c_str(), s);
    printf("FLIPSHOT flip %u fmt %x %ux%u pitch %u hash %08x shot %08x %s, %s %s\n", m.gpu.hash_flip, s.fmt, s.w, s.h, s.pitch,
           fh, fnv, fh == fnv ? "equal" : "DIFFER", ok ? "written" : "NOT written", flipshot_path.c_str());
}

void modestat_report()
{
    std::vector<std::pair<uint64_t, uint64_t>> top;
    for (auto &kv : modes) top.push_back({kv.second.second, kv.first});
    std::sort(top.rbegin(), top.rend());
    for (auto &t : top)
        printf("[host] modes %02x %02x %02x %02x dotmap %03x inputs %02x surface %04x: %llu draws, %llu triangles\n",
               (unsigned)(t.second & 31), (unsigned)((t.second >> 5) & 31), (unsigned)((t.second >> 10) & 31),
               (unsigned)((t.second >> 15) & 31), (unsigned)((t.second >> 20) & 0xFFF), (unsigned)((t.second >> 32) & 0xFF),
               (unsigned)((t.second >> 40) & 0xFFFF), (unsigned long long)modes[t.second].first, (unsigned long long)t.first);
}

void texstat_report()
{
    printf("[host] texstat: %llu draws, %llu evictions, %zu cached, %llu KB\n", (unsigned long long)ts.draw_no,
           (unsigned long long)ts.evictions, ts.cache.size(), (unsigned long long)(ts.bytes >> 10));
    for (auto &kv : ts.fmt)
        printf("[host] texfmt %02x: %llu misses (fresh %llu, changed %llu, evicted %llu), %llu ktexels, %.1f ms, path %x\n",
               kv.first, (unsigned long long)kv.second.miss, (unsigned long long)kv.second.fresh,
               (unsigned long long)kv.second.changed, (unsigned long long)kv.second.evicted,
               (unsigned long long)(kv.second.texels / 1000), kv.second.ns / 1e6, kv.second.path);
    std::vector<std::pair<uint64_t, std::array<uint64_t, 4>>> top;
    for (auto &kv : ts.seen) top.push_back({kv.second, kv.first});
    std::sort(top.rbegin(), top.rend());
    for (size_t i = 0; i < top.size() && i < 12; i++)
        printf("[host] texmiss %llu x base %08llx fmt %08llx %llux%llu\n", (unsigned long long)top[i].first,
               (unsigned long long)top[i].second[0], (unsigned long long)top[i].second[1],
               (unsigned long long)(top[i].second[2] >> 32), (unsigned long long)(top[i].second[2] & 0xFFFFFFFF));
}

// ---------------------------------------------------------------- --wav: the APU mix as a WAV file
FILE *wav = nullptr;
uint64_t wav_bytes = 0;
void wav_header(FILE *f, uint64_t bytes)  // RIFF / WAVE, PCM 16-bit stereo 48 kHz
{
    auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    fseek(f, 0, SEEK_SET);
    fwrite("RIFF", 1, 4, f); w32((uint32_t)(36 + bytes)); fwrite("WAVEfmt ", 1, 8, f);
    w32(16); w16(1); w16(2); w32(48000); w32(48000 * 4); w16(4); w16(16);
    fwrite("data", 1, 4, f); w32((uint32_t)bytes);
}
void wav_drain(olive::Machine &mm)
{
    if (!wav || mm.apu.out.empty()) return;
    fwrite(mm.apu.out.data(), 2, mm.apu.out.size(), wav);  // little-endian host
    wav_bytes += mm.apu.out.size() * 2;
    mm.apu.out.clear();
}

// ---------------------------------------------------------------- per vblank
// OLIVE_IOSTAT=N: every N vblanks, the guest instructions executed (idle time skipped excluded) and the
// file calls in the window (transition load analysis)
void iostat_line(olive::Machine &mm)
{
    static const uint64_t iostat = getenv("OLIVE_IOSTAT") ? strtoull(getenv("OLIVE_IOSTAT"), 0, 0) : 0;
    if (!iostat || mm.vblanks % iostat != 0) return;
    static uint64_t pex, pins, pr, pb;
    static uint32_t pc[olive::MAX_ORDINAL];
    uint64_t ex = 0;
    for (auto &t : mm.threads) ex += t->executed;
    char cb[200];
    int k = 0;
    static const uint32_t ords[] = {190, 202, 210, 211, 219, 236, 207, 187};  // create open attr qinfo read setinfo dir close
    for (uint32_t o : ords) k += snprintf(cb + k, sizeof cb - k, " %u:%u", o, mm.kcall_ord_calls[o] - pc[o]);
    printf("[iostat] vblank %llu executed %llu M time %llu M | reads %llu %llu KB |%s\n", (unsigned long long)mm.vblanks,
           (unsigned long long)((ex - pex) / 1000000), (unsigned long long)((mm.instructions - pins) / 1000000),
           (unsigned long long)(mm.file_reads - pr), (unsigned long long)((mm.file_read_bytes - pb) >> 10), cb);
    pex = ex, pins = mm.instructions, pr = mm.file_reads, pb = mm.file_read_bytes;
    memcpy(pc, mm.kcall_ord_calls, sizeof pc);
}

// --press: the pad state for this vblank
void press_pad(olive::Machine &mm, const std::vector<Press> &presses)
{
    olive::GuestPad pad;
    for (auto &p : presses)
        if (mm.vblanks >= p.at && mm.vblanks < p.at + p.len) {
            static const char *dig[8] = {"UP", "DOWN", "LEFT", "RIGHT", "START", "BACK", "LTHUMB", "RTHUMB"};
            static const char *ana[8] = {"A", "B", "X", "Y", "BLACK", "WHITE", "LT", "RT"};
            for (int k = 0; k < 8; k++) {
                if (p.name == dig[k]) pad.digital |= (uint8_t)(1u << k);
                if (p.name == ana[k]) pad.analog[k] = 255;
            }
            static const char *stk[8] = {"LX-", "LX+", "LY-", "LY+", "RX-", "RX+", "RY-", "RY+"};
            for (int k = 0; k < 8; k++)
                if (p.name == stk[k]) pad.thumb[k / 2] = (k & 1) ? 32767 : -32768;
        }
    mm.usb.pad = pad;
}

// the WAV, iostat, scripted presses, --every frames and the --shot screenshot (which stops the run)
void set_vblank_hook(Options &o)
{
    if (!(o.shot_at || o.every || !o.presses.empty() || wav)) return;
    o.next_shot = o.every;
    machine().on_vblank = [&o](olive::Machine &mm) {
        wav_drain(mm);
        iostat_line(mm);
        press_pad(mm, o.presses);
        if ((o.every && mm.vblanks >= o.next_shot) || (o.shot_at && mm.vblanks >= o.shot_at)) mm.gpu.quiesce();  // the frame as drawn so far
        if (o.every && mm.vblanks >= o.next_shot) {
            o.next_shot = (mm.vblanks / o.every + 1) * o.every;
            std::string path = o.every_dir + "/f" + std::to_string(mm.vblanks) + ".ppm";
            mm.logf("[host] frame %llu -> %s (hash %08x)", (unsigned long long)mm.vblanks, path.c_str(),
                    mm.screenshot_ppm(path.c_str()) ? mm.display_hash() : 0u);
            // OLIVE_RAMHASH: all guest RAM hashed at each frame too (RAMHASH lines; tools/gamerun.sh --ramhash): an exact
            // native must leave every byte as the guest code does, the bytes no frame or GPU call shows included
            if (getenv("OLIVE_RAMHASH")) {
                const uint8_t *r = mm.ram_host();
                uint64_t h = 1469598103934665603ull;
                for (uint32_t i = 0; i < olive::RAM_SIZE; i += 8) {
                    uint64_t w;
                    memcpy(&w, r + i, 8);
                    h = (h ^ w) * 1099511628211ull;
                }
                printf("RAMHASH %llu %016llx\n", (unsigned long long)mm.vblanks, (unsigned long long)h);
            }
        }
        if (!o.shot_at) return;
        if (mm.vblanks < o.shot_at || mm.stopped) return;
        mm.logf("[host] screenshot at vblank %llu -> %s: %s, display hash %08x", (unsigned long long)mm.vblanks,
                o.shot_path.c_str(), mm.screenshot_ppm(o.shot_path.c_str()) ? "ok" : "no framebuffer", mm.display_hash());
        mm.stopped = true;
    };
}

// ---------------------------------------------------------------- guest tracing (interpreter; the last one set owns on_step)
// OLIVE_TRACE_RANGE=lo-hi (hex): the last 400 instructions executed in [lo, hi) with registers, printed at exit
struct TraceRow { uint32_t tid, eip, r[8], efl; };
std::vector<TraceRow> trace_ring;
size_t trace_at = 0;
uint32_t trace_lo = 0, trace_hi = 0;
void trace_range(const char *tr)
{
    trace_lo = (uint32_t)strtoul(tr, nullptr, 16);
    if (const char *dash = strchr(tr, '-')) trace_hi = (uint32_t)strtoul(dash + 1, nullptr, 16);
    trace_ring.resize(400);
    machine().on_step = [](olive::Thread &t) {
        const uint32_t eip = t.cpu.eip;
        if (eip < trace_lo || eip >= trace_hi) return;
        TraceRow &r = trace_ring[trace_at++ % trace_ring.size()];
        r.tid = t.id, r.eip = eip, r.efl = t.cpu.eflags;
        for (int i = 0; i < 8; i++) r.r[i] = t.cpu.r[i];
    };
    atexit([] {
        const size_t n = std::min(trace_at, trace_ring.size());
        for (size_t i = trace_at - n; i < trace_at; i++) {
            const TraceRow &r = trace_ring[i % trace_ring.size()];
            printf("[trace] t%u %08x eax=%08x ecx=%08x edx=%08x ebx=%08x esp=%08x ebp=%08x esi=%08x edi=%08x efl=%08x\n", r.tid,
                   r.eip, r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6], r.r[7], r.efl);
        }
    });
}

// OLIVE_WATCH=addr (hex): report each change of the guest dword at addr (thread, eip after the change)
uint32_t watch_at = 0, watch_val = 0;
void trace_watch(const char *w)
{
    olive::Machine &m = machine();
    watch_at = (uint32_t)strtoul(w, nullptr, 16);
    watch_val = m.rd32(watch_at);
    printf("[watch] %08x = %08x at start\n", watch_at, watch_val);
    m.on_step = [](olive::Thread &t) {
        olive::Machine &m = machine();
        const uint32_t v = m.rd32(watch_at);
        if (v == watch_val) return;
        printf("[watch] %08x: %08x -> %08x, thread %u eip %08x, instruction %llu\n", watch_at, watch_val, v, t.id, t.cpu.eip,
               (unsigned long long)m.instructions);
        watch_val = v;
    };
}

// OLIVE_TRACE_FN=addr=name,addr=name: log calls (4 stack arguments) and returns (EAX); for a name containing
// "GetState" also the 22 bytes its second argument points to (XINPUT_STATE). Interpreter only.
std::map<uint32_t, std::string> fns;
struct Pending { uint32_t ret, esp, arg1; std::string name; };
std::map<uint32_t, std::vector<Pending>> pending;  // per thread id
std::map<std::string, uint64_t> calls;
void trace_fn(const char *tf)
{
    std::string s = tf;
    for (size_t a = 0; a < s.size();) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        std::string item = s.substr(a, b - a);
        size_t eq = item.find('=');
        if (eq != std::string::npos) fns[(uint32_t)strtoul(item.c_str(), 0, 16)] = item.substr(eq + 1);
        a = b + 1;
    }
    machine().on_step = [](olive::Thread &t) {
        olive::Machine &mm = machine();
        uint32_t eip = t.cpu.eip, esp = t.cpu.r[x86::ESP];
        auto &pv = pending[t.id];
        if (!pv.empty() && eip == pv.back().ret && esp > pv.back().esp) {
            Pending p = pv.back();
            pv.pop_back();
            uint64_t n = calls[p.name];
            static std::map<std::string, uint32_t> last_packet;
            bool state = p.name.find("GetStat") != std::string::npos && p.arg1;
            bool changed = state && mm.rd32(p.arg1) != last_packet[p.name];
            if (state) last_packet[p.name] = mm.rd32(p.arg1);
            if (n <= 20 || n % 500 == 0 || changed) {
                char extra[120] = "";
                if (p.name.find("GetStat") != std::string::npos && p.arg1) {
                    int k = snprintf(extra, sizeof extra, " state");
                    for (int i = 0; i < 22 && k < 110; i++) k += snprintf(extra + k, sizeof extra - k, " %02x", mm.rd8(p.arg1 + i));
                }
                mm.logf("[fn] %s -> %08x (call %llu, vblank %llu)%s", p.name.c_str(), t.cpu.r[x86::EAX],
                        (unsigned long long)n, (unsigned long long)mm.vblanks, extra);
            }
        }
        auto it = fns.find(eip);
        if (it == fns.end()) return;
        uint64_t n = ++calls[it->second];
        if (n <= 20 || n % 500 == 0)
            mm.logf("[fn] %s(%08x, %08x, %08x, %08x) thread %u", it->second.c_str(), mm.rd32(esp + 4), mm.rd32(esp + 8),
                    mm.rd32(esp + 12), mm.rd32(esp + 16), t.id);
        pv.push_back({mm.rd32(esp), esp, mm.rd32(esp + 8), it->second});
    };
}

// OLIVE_FUNCPROF=<file>: the exact guest profile function discovery reads (src/jit/funit, tools/funcs.sh): executions
// per instruction address (from vblank OLIVE_FUNCPROF_FROM on, default 0) and calls per call target, direct and
// indirect, as the JIT would see them ("I <addr> <n>" / "C <addr> <n>" lines, written at exit). Interpreter only; it
// replaces the step hook of OLIVE_TRACE_FN / OLIVE_WATCH.
std::unordered_map<uint32_t, uint64_t> fp_insn, fp_call;
std::map<uint32_t, bool> fp_after_call;  // per thread: the instruction it ran last was a call
uint64_t fp_from = 0;
std::string fp_path;
void funcprof(const char *path)
{
    fp_path = path;
    if (const char *f = getenv("OLIVE_FUNCPROF_FROM")) fp_from = strtoull(f, nullptr, 10);
    machine().on_step = [](olive::Thread &t) {
        olive::Machine &mm = machine();
        const uint32_t eip = t.cpu.eip;
        if (mm.vblanks < fp_from) return;
        bool &after = fp_after_call[t.id];
        if (after) fp_call[eip]++, after = false;
        fp_insn[eip]++;
        const uint8_t *p = mm.ptr(eip, 2);
        after = p && (p[0] == 0xE8 || (p[0] == 0xFF && ((p[1] >> 3) & 7) >= 2 && ((p[1] >> 3) & 7) <= 3));
    };
    atexit([] {
        FILE *f = fopen(fp_path.c_str(), "w");
        if (!f) { fprintf(stderr, "funcprof: cannot write %s\n", fp_path.c_str()); return; }
        for (auto &kv : fp_insn) fprintf(f, "I %08x %llu\n", kv.first, (unsigned long long)kv.second);
        for (auto &kv : fp_call) fprintf(f, "C %08x %llu\n", kv.first, (unsigned long long)kv.second);
        fclose(f);
        printf("[host] funcprof: %zu instruction addresses, %zu call targets -> %s\n", fp_insn.size(), fp_call.size(), fp_path.c_str());
    });
}

// OLIVE_CALLWATCH=<section>[:<push lo>-<push hi>] (RAM offsets, hex): API-skip candidates (src/test/call_watch.h):
// every top-level call into the XBE section, its guest instructions, and whether it changed memory outside the
// caller's stack and the push buffer; from vblank OLIVE_CALLWATCH_FROM on (default 0). CALLWATCH lines at exit, by
// instructions in calls that changed nothing. Interpreter only; it replaces the step hook of the other traces.
olive::callwatch::Watch cw;
std::string cw_sec;
uint64_t cw_from = 0, cw_insns = 0;
bool cw_on = false;
void callwatch(const char *spec)
{
    olive::Machine &m = machine();
    std::string s = spec;
    cw_sec = s.substr(0, s.find(':'));
    if (s.find(':') != std::string::npos) {
        const std::string r = s.substr(s.find(':') + 1);
        cw.push_lo = (uint32_t)strtoul(r.c_str(), nullptr, 16);
        if (r.find('-') != std::string::npos) cw.push_hi = (uint32_t)strtoul(r.c_str() + r.find('-') + 1, nullptr, 16);
    }
    if (const char *f = getenv("OLIVE_CALLWATCH_FROM")) cw_from = strtoull(f, nullptr, 10);
    m.on_step = [](olive::Thread &t) {
        olive::Machine &mm = machine();
        if (mm.vblanks < cw_from) return;
        if (!cw_on) {  // the XBE is loaded by now: its section
            for (const auto &x : mm.xbe.sections)
                if (x.name == cw_sec) cw.lo = x.vaddr, cw.hi = x.vaddr + x.vsize;
            if (!cw.hi) { fprintf(stderr, "callwatch: no section %s\n", cw_sec.c_str()); exit(2); }
            printf("[host] callwatch: %s %08x-%08x, push buffer %08x-%08x, from vblank %llu\n", cw_sec.c_str(), cw.lo, cw.hi,
                   cw.push_lo, cw.push_hi, (unsigned long long)cw_from);
            cw.attach(mm.mem, mm.ram_host(), olive::RAM_SIZE), cw_on = true;
        }
        cw_insns++;
        const uint32_t esp = t.cpu.r[x86::ESP];
        const uint8_t *h = mm.ptr(esp, 4);
        const uint32_t off = h && h >= mm.ram_host() && h < mm.ram_host() + olive::RAM_SIZE ? (uint32_t)(h - mm.ram_host()) : ~0u;
        cw.before(t.id, t.cpu.eip, esp, off);
    };
    atexit([] {
        uint64_t calls = 0, insns = 0, same = 0, same_insns = 0;
        for (const auto &kv : cw.entries) calls += kv.second.calls, insns += kv.second.insns, same += kv.second.same, same_insns += kv.second.same_insns;
        printf("CALLWATCH total: %llu guest instructions watched, %llu calls into the section (%llu instructions, %.1f %%), "
               "%llu changed nothing (%llu instructions, %.1f %%)\n", (unsigned long long)cw_insns, (unsigned long long)calls,
               (unsigned long long)insns, cw_insns ? 100.0 * insns / cw_insns : 0.0, (unsigned long long)same,
               (unsigned long long)same_insns, cw_insns ? 100.0 * same_insns / cw_insns : 0.0);
        int k = 0;
        for (const auto &kv : cw.ranked()) {
            if (k++ == 40) break;
            const auto &e = kv.second;
            printf("CALLWATCH %08x calls %llu insns %llu (%.2f %%) same %llu (%.1f %% of calls) same-insns %llu (%.2f %% of all) "
                   "push bytes %llu (same %llu)\n", kv.first, (unsigned long long)e.calls, (unsigned long long)e.insns,
                   cw_insns ? 100.0 * e.insns / cw_insns : 0.0, (unsigned long long)e.same, e.calls ? 100.0 * e.same / e.calls : 0.0,
                   (unsigned long long)e.same_insns, cw_insns ? 100.0 * e.same_insns / cw_insns : 0.0,
                   (unsigned long long)e.push_bytes, (unsigned long long)e.same_push);
        }
    });
}

// OLIVE_FUNIT_CHECK=<funcprof.txt>: differential test of the function-unit lift (src/jit/funit). Functions come from
// the XBE entry and the call targets in the file (an OLIVE_FUNCPROF output). When a thread reaches a function's
// entry (its first 3 entries, then every 256th; OLIVE_FUNIT_CHECK_MAX tests at most, default 4000), the function's IR
// runs from that state (src/jit/funit/ir_interp) until it leaves the function; its register, flag, x87 / SSE and
// memory results are kept, memory is put back, the x86 interpreter runs the same number of instructions, and the
// two results are compared. The game continues from the interpreter's result. Interpreter only.
struct FuState {
    x86::funit::FunctionMap map;
    std::map<uint32_t, x86::funit::IrFunc> irs;
    std::map<uint32_t, bool> lift_ok;
    std::map<uint32_t, uint64_t> hits, fails_by;
    std::vector<std::pair<uint32_t, uint32_t>> code;
    std::vector<std::vector<uint8_t>> snap;  // per memory region
    uint64_t tests = 0, pass = 0, fail = 0, skip_mmio = 0, skip_fault = 0, skip_lift = 0, ref_fault = 0, max = 4000;
    uint64_t insns = 0, interp = 0, verify_fail = 0, promote_fail = 0;
    uint64_t st_before[3] = {}, st_after[3] = {};  // instructions, Gets, Puts (static) before / after promotion
    bool promote = getenv("OLIVE_FUNIT_PROMOTE") && atoi(getenv("OLIVE_FUNIT_PROMOTE")) != 0;
    bool lower = getenv("OLIVE_FUNIT_PROMOTE") && atoi(getenv("OLIVE_FUNIT_PROMOTE")) == 2;
    std::vector<std::string> details;
    std::string seeds;
    bool built = false;
};
FuState *fu;

void fu_build(olive::Machine &m)
{
    fu->built = true;
    for (auto &s : m.xbe.sections) {
        const std::string &n = s.name;
        const bool code = n == ".text" || (!n.empty() && n[0] != '.' && n.compare(0, 2, "$$") != 0 && n != "DOLBY" && n != "XON_RD");
        if (code) fu->code.push_back({s.vaddr, s.vaddr + s.vsize});
    }
    std::vector<uint32_t> seeds = {m.xbe.entry};
    if (FILE *f = fopen(fu->seeds.c_str(), "r")) {
        char kind;
        unsigned a;
        unsigned long long n;
        while (fscanf(f, " %c %x %llu", &kind, &a, &n) == 3)
            if (kind == 'C') seeds.push_back(a);
        fclose(f);
    }
    fu->map.build([&m](uint32_t a, uint32_t n) -> const uint8_t * {
        for (auto &c : fu->code)
            if (a >= c.first && a + n <= c.second) return machine().ptr(a, n);
        return nullptr;
    }, seeds);
    printf("[funit] %zu functions from %zu seeds\n", fu->map.functions().size(), seeds.size());
}

// pages of every memory region that differ from the snapshot: (region, page offset) -> current bytes
std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> fu_dirty(olive::Machine &m)
{
    std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> d;
    for (int r = 0; r < m.mem.nregions; r++) {
        const auto &rg = m.mem.regions[r];
        for (uint32_t o = 0; o < rg.size; o += 4096) {
            const uint32_t n = std::min<uint32_t>(4096, rg.size - o);
            if (memcmp(rg.host + o, fu->snap[r].data() + o, n)) d[{r, o}] = std::vector<uint8_t>(rg.host + o, rg.host + o + n);
        }
    }
    return d;
}

void fu_restore(olive::Machine &m, const std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &d)
{
    for (auto &kv : d) memcpy(m.mem.regions[kv.first.first].host + kv.first.second, fu->snap[kv.first.first].data() + kv.first.second, kv.second.size());
}

void fu_test(olive::Machine &m, olive::Thread &t, const x86::funit::IrFunc &f)
{
    fu->tests++;
    fu->snap.resize(m.mem.nregions);
    for (int r = 0; r < m.mem.nregions; r++) fu->snap[r].assign(m.mem.regions[r].host, m.mem.regions[r].host + m.mem.regions[r].size);
    const x86::Cpu c0 = t.cpu;
    x86::Cpu ci = c0;
    const x86::funit::IrRun res = x86::funit::run_ir(f, ci, 5000);
    auto dirty_ir = fu_dirty(m);
    fu_restore(m, dirty_ir);
    if (res.why == x86::funit::IrRun::MMIO || res.why == x86::funit::IrRun::FAULT || res.why == x86::funit::IrRun::UNSUPPORTED || res.insns == 0) {
        (res.why == x86::funit::IrRun::FAULT ? fu->skip_fault : fu->skip_mmio)++;
        return;
    }
    x86::Cpu cr = c0;
    for (uint64_t i = 0; i < res.insns; i++) {
        x86::step(cr);
        if (cr.fault != x86::Fault::None) { fu->ref_fault++; t.cpu = c0; return; }  // memory: interpreter's partial run stays
    }
    x86::jit::materialize(ci);
    std::string why;
    char b[200];
    for (int r = 0; r < 8; r++)
        if (ci.r[r] != cr.r[r]) snprintf(b, sizeof b, " r%d %08x/%08x", r, ci.r[r], cr.r[r]), why += b;
    if (ci.eip != cr.eip) snprintf(b, sizeof b, " eip %08x/%08x", ci.eip, cr.eip), why += b;
    if ((ci.eflags ^ cr.eflags) & x86::F_ARITH) snprintf(b, sizeof b, " eflags %03x/%03x", ci.eflags & x86::F_ARITH, cr.eflags & x86::F_ARITH), why += b;
    if (memcmp(&ci.fpu, &cr.fpu, sizeof ci.fpu) || memcmp(ci.xmm, cr.xmm, sizeof ci.xmm) || ci.mxcsr != cr.mxcsr) why += " x87/sse";
    auto dirty_ref = fu_dirty(m);
    std::map<std::pair<int, uint32_t>, bool> pages;
    for (auto &kv : dirty_ir) pages[kv.first] = true;
    for (auto &kv : dirty_ref) pages[kv.first] = true;
    for (auto &kv : pages) {
        const auto &rg = m.mem.regions[kv.first.first];
        const uint32_t o = kv.first.second, n = std::min<uint32_t>(4096, rg.size - o);
        const uint8_t *pi = dirty_ir.count(kv.first) ? dirty_ir[kv.first].data() : fu->snap[kv.first.first].data() + o;
        if (memcmp(pi, rg.host + o, n)) {
            uint32_t at = 0;
            while (at < n && pi[at] == rg.host[o + at]) at++;
            snprintf(b, sizeof b, " mem %08x", rg.base + o + at), why += b;
            break;
        }
    }
    fu->insns += res.insns;
    if (why.empty()) fu->pass++;
    else {
        fu->fail++, fu->fails_by[f.entry]++;
        if (fu->details.size() < 40) {
            snprintf(b, sizeof b, "fn %08x from %08x, %llu insns:", f.entry, c0.eip, (unsigned long long)res.insns);
            fu->details.push_back(b + why);
        }
    }
    t.cpu = cr;  // the game continues from the interpreter's result (memory already holds it)
}

// OLIVE_JIT_CHECK=<n>: lockstep differential of the JIT against the interpreter (PowerPC hosts; the IR backend too:
// OLIVE_FUNIT=2 OLIVE_FUNIT_HOT=1 makes every function an IR unit at its first entry). Every n-th JIT run gets a
// random budget (half the time a small one: budget exits everywhere) and runs twice from the same state: the JIT,
// then the interpreter; registers, eip, EFLAGS, x87 / SSE and memory must agree. Runs that touch MMIO, I/O ports or
// run kernel calls in the dispatcher are not compared. A mismatch is narrowed to the first instruction whose result
// differs. OLIVE_JIT_CHECK_MAX: comparisons at most (default 3000). The game continues from the interpreter's result.
struct JitCheck {
    uint64_t every = 1, max = 3000, calls = 0, checks = 0, pass = 0, fail = 0, skip_dev = 0, insns = 0, settled = 0, settled_dev = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    std::vector<std::vector<uint8_t>> snap;
    std::vector<std::string> details;
    bool wrapped = false;
};
JitCheck *jc;
uint64_t g_dev_n;  // MMIO and port accesses
struct DevWrap {
    void *ctx;
    uint32_t (*rd)(void *, uint32_t, unsigned);
    void (*wr)(void *, uint32_t, unsigned, uint32_t);
} g_devw[8];
uint32_t (*g_io_in)(x86::Cpu *, uint16_t, int);
void (*g_io_out)(x86::Cpu *, uint16_t, int, uint32_t);
uint32_t dev_rd(void *p, uint32_t a, unsigned n) { g_dev_n++; DevWrap *w = (DevWrap *)p; return w->rd(w->ctx, a, n); }
void dev_wr(void *p, uint32_t a, unsigned n, uint32_t v) { g_dev_n++; DevWrap *w = (DevWrap *)p; w->wr(w->ctx, a, n, v); }
uint32_t io_in_w(x86::Cpu *c, uint16_t port, int n) { g_dev_n++; return g_io_in(c, port, n); }
void io_out_w(x86::Cpu *c, uint16_t port, int n, uint32_t v) { g_dev_n++; g_io_out(c, port, n, v); }

void jc_snapshot(olive::Machine &m)
{
    jc->snap.resize(m.mem.nregions);
    for (int r = 0; r < m.mem.nregions; r++) jc->snap[r].assign(m.mem.regions[r].host, m.mem.regions[r].host + m.mem.regions[r].size);
}
// pages differing from the snapshot: (region, offset) -> their bytes now
std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> jc_dirty(olive::Machine &m)
{
    std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> d;
    for (int r = 0; r < m.mem.nregions; r++) {
        const auto &rg = m.mem.regions[r];
        for (uint32_t o = 0; o < rg.size; o += 4096) {
            const uint32_t n = std::min<uint32_t>(4096, rg.size - o);
            if (memcmp(rg.host + o, jc->snap[r].data() + o, n)) d[{r, o}] = std::vector<uint8_t>(rg.host + o, rg.host + o + n);
        }
    }
    return d;
}
void jc_restore(olive::Machine &m, const std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &d)
{
    for (auto &kv : d) memcpy(m.mem.regions[kv.first.first].host + kv.first.second, jc->snap[kv.first.first].data() + kv.first.second, kv.second.size());
}
// the differences of two results ("" = none)
std::string jc_diff(olive::Machine &m, x86::Cpu a, x86::Cpu b, std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &ja,
                    std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &ib)
{
    const x86::Cpu a0 = a, b0 = b;
    x86::jit::materialize(a), x86::jit::materialize(b);
    std::string why;
    char t[120];
    if ((a.eflags ^ b.eflags) & x86::F_ARITH)
        snprintf(t, sizeof t, " lazy %x %08x %08x %08x %03x/%x %08x %08x %08x %03x", a0.lf_kind, a0.lf_a, a0.lf_b, a0.lf_r, a0.eflags & 0xFFF, b0.lf_kind,
                 b0.lf_a, b0.lf_b, b0.lf_r, b0.eflags & 0xFFF), why += t;
    if ((a.eflags ^ b.eflags) & x86::F_ARITH)
        for (int r = 0; r < 8; r++) snprintf(t, sizeof t, " %c%08x", "acdbspio"[r], b.r[r]), why += t;
    for (int r = 0; r < 8; r++)
        if (a.r[r] != b.r[r]) snprintf(t, sizeof t, " r%d %08x/%08x", r, a.r[r], b.r[r]), why += t;
    if (a.eip != b.eip) snprintf(t, sizeof t, " eip %08x/%08x", a.eip, b.eip), why += t;
    if ((a.eflags ^ b.eflags) & (x86::F_ARITH | 0x400)) snprintf(t, sizeof t, " eflags %03x/%03x", a.eflags & 0xFFF, b.eflags & 0xFFF), why += t;
    for (int k = 0; k < 8; k++)
        if (a.fpu.st[k].sig != b.fpu.st[k].sig || a.fpu.st[k].se != b.fpu.st[k].se) { snprintf(t, sizeof t, " st-phys%d", k), why += t; break; }
    if (a.fpu.top != b.fpu.top || a.fpu.empty != b.fpu.empty) snprintf(t, sizeof t, " top/tags %u %02x/%u %02x", a.fpu.top, a.fpu.empty, b.fpu.top, b.fpu.empty), why += t;
    if (a.fpu.cw != b.fpu.cw || a.fpu.sw != b.fpu.sw) snprintf(t, sizeof t, " cw/sw %04x %04x/%04x %04x", a.fpu.cw, a.fpu.sw, b.fpu.cw, b.fpu.sw), why += t;
    if (memcmp(a.xmm, b.xmm, sizeof a.xmm) || a.mxcsr != b.mxcsr) why += " sse";
    std::map<std::pair<int, uint32_t>, bool> pages;
    for (auto &kv : ja) pages[kv.first] = true;
    for (auto &kv : ib) pages[kv.first] = true;
    for (auto &kv : pages) {
        const auto &rg = m.mem.regions[kv.first.first];
        const uint32_t o = kv.first.second, n = std::min<uint32_t>(4096, rg.size - o);
        const uint8_t *pa = ja.count(kv.first) ? ja[kv.first].data() : jc->snap[kv.first.first].data() + o;
        const uint8_t *pb = ib.count(kv.first) ? ib[kv.first].data() : jc->snap[kv.first.first].data() + o;
        if (memcmp(pa, pb, n)) {
            uint32_t at = 0;
            while (at < n && pa[at] == pb[at]) at++;
            snprintf(t, sizeof t, " mem %08x %02x/%02x", rg.base + o + at, pa[at], pb[at]), why += t;
            break;
        }
    }
    return why;
}
// from c0 (memory = the snapshot): b instructions through the JIT and through the interpreter; their differences.
// Memory is left at the snapshot. eip_last: the address of the interpreter's last instruction
void jc_apply(olive::Machine &m, const std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &d)
{
    for (auto &kv : d) memcpy(m.mem.regions[kv.first.first].host + kv.first.second, kv.second.data(), kv.second.size());
}
// results that differ only in EFLAGS: the JIT may leave dead flags stale at an exit (the next code writes them before
// reading; inc / dec loops carry a dead CF a long way). Both go on in the interpreter (from the memory state "base")
// to the first step where they are the same again (4096 at most); they pass when memory agrees there too. Memory ends as base. "" = the same.
std::string jc_compare(olive::Machine &m, const x86::Cpu &cj, const x86::Cpu &ci, std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &dj,
                       std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &di, const std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> &base)
{
    std::string why = jc_diff(m, cj, ci, dj, di);
    if (why.empty()) return why;
    x86::Cpu a = cj, b = ci;
    x86::jit::materialize(a), x86::jit::materialize(b);
    a.eflags = (a.eflags & ~x86::F_ARITH) | (b.eflags & x86::F_ARITH);
    if (!jc_diff(m, a, b, dj, di).empty()) return why;  // more than flags
    // where they converge: the JIT side's registers / EFLAGS / eip per step, then the interpreter side step by step
    // until it equals the same step (stopping there keeps the replays clear of kernel calls and devices further on,
    // whose host state the first replay would change for the second)
    const uint64_t dev0 = g_dev_n;
    struct St { uint32_t r[8], eip, efl; };
    auto st = [](x86::Cpu c) { x86::jit::materialize(c); St t; memcpy(t.r, c.r, 32); t.eip = c.eip, t.efl = c.eflags & x86::F_ARITH; return t; };
    auto same = [](const St &x, const St &y) { return !memcmp(x.r, y.r, 32) && x.eip == y.eip && x.efl == y.efl; };
    std::vector<St> trace;
    x86::Cpu s0 = cj;
    for (int i = 0; i < 4096 && s0.fault == x86::Fault::None; i++) x86::step(s0), trace.push_back(st(s0));
    jc_restore(m, jc_dirty(m)), jc_apply(m, base);
    x86::Cpu s1 = ci;
    size_t at = 0;
    for (; at < trace.size() && s1.fault == x86::Fault::None; at++) {
        x86::step(s1);
        if (same(st(s1), trace[at])) break;
    }
    std::map<std::pair<int, uint32_t>, std::vector<uint8_t>> d1 = jc_dirty(m), d0;
    jc_restore(m, d1), jc_apply(m, base);
    if (at == trace.size()) return why + " | no convergence in 4096";
    s0 = cj;
    for (size_t i = 0; i <= at; i++) x86::step(s0);
    d0 = jc_dirty(m);
    jc_restore(m, d0), jc_apply(m, base);
    jc->settled_dev += g_dev_n != dev0;
    const std::string w = jc_diff(m, s0, s1, d0, d1);
    if (w.empty()) { jc->settled++; return w; }
    char t[48];
    snprintf(t, sizeof t, " | after %zu more:", at + 1);
    return why + t + w;
}

std::string jc_pair(olive::Machine &m, const x86::Cpu &c0, uint64_t b, uint64_t &ran, uint32_t &eip_last)
{
    x86::Cpu cj = c0;
    ran = m.jit->run(cj, b);
    auto dj = jc_dirty(m);
    jc_restore(m, dj);
    x86::Cpu ci = c0;
    eip_last = ci.eip;
    for (uint64_t i = 0; i < ran; i++) {
        eip_last = ci.eip;
        x86::step(ci);
        if (ci.fault != x86::Fault::None) break;
    }
    auto di = jc_dirty(m);
    const std::string w = jc_compare(m, cj, ci, dj, di, di);
    jc_restore(m, di);
    return w;
}

void jit_check(const char *every)
{
    jc = new JitCheck;
    jc->every = std::max<uint64_t>(1, strtoull(every, nullptr, 10));
    if (const char *mx = getenv("OLIVE_JIT_CHECK_MAX")) jc->max = strtoull(mx, nullptr, 10);
    machine().jit_run = [](olive::Thread &t, uint64_t budget) -> uint64_t {
        olive::Machine &m = machine();
        x86::Cpu &c = t.cpu;
        if (!jc->wrapped) {  // count device accesses (before anything is compiled)
            jc->wrapped = true;
            for (int k = 0; k < m.mem.nmmio; k++) {
                auto &mm = m.mem.mmios[k];
                g_devw[k] = {mm.ctx, mm.read, mm.write};
                mm.ctx = &g_devw[k], mm.read = dev_rd, mm.write = dev_wr;
            }
        }
        if (c.io_in && c.io_in != io_in_w) g_io_in = c.io_in, c.io_in = io_in_w;
        if (c.io_out && c.io_out != io_out_w) g_io_out = c.io_out, c.io_out = io_out_w;
        if (jc->checks >= jc->max || ++jc->calls % jc->every) return m.jit->run(c, budget);
        jc->rng = jc->rng * 6364136223846793005ull + 1442695040888963407ull;
        uint64_t b = (jc->rng >> 33) % budget + 1;
        if ((jc->rng >> 20) & 1) b = std::min<uint64_t>(b, 1 + (jc->rng >> 40) % 64);
        jc_snapshot(m);
        const x86::Cpu c0 = c;
        // natives (host code for guest routines) charge their own counts (some only the entry block): checked by
        // nativecheck, not here; API skips leave a call's work out by design (judged by frame hashes)
        auto nat = [&] {
            uint64_t n = m.jit->stats.native_calls - m.jit->stats.native_refused;
            for (uint32_t k : m.jit->stats.api_skips) n += k;
            return n;
        };
        const uint64_t d0 = g_dev_n, k0 = m.jit->stats.kcalls_fast, n0 = nat();
        const uint64_t n = m.jit->run(c, b);
        if (g_dev_n != d0 || m.jit->stats.kcalls_fast != k0 || nat() != n0 || n == 0) { jc->skip_dev += n != 0; return n; }  // goes on from the JIT
        const x86::Cpu cj = c;
        auto dj = jc_dirty(m);
        jc_restore(m, dj);
        x86::Cpu ci = c0;
        for (uint64_t i = 0; i < n; i++) {
            x86::step(ci);
            if (ci.fault != x86::Fault::None) break;
        }
        auto di = jc_dirty(m);
        const std::string why = jc_compare(m, cj, ci, dj, di, di);
        jc->checks++, jc->insns += n;
        if (why.empty()) { jc->pass++; c = cj; return n; }  // memory: the interpreter's (the same)
        jc->fail++;
        if (jc->details.size() < 20) {
            // narrow: the smallest budget whose results differ
            jc_restore(m, di);
            uint64_t lo = 0, hi = n, ran = 0;
            uint32_t at = 0;
            std::string w = why;
            while (hi - lo > 1) {
                const uint64_t mid = (lo + hi) / 2;
                const std::string d = jc_pair(m, c0, mid, ran, at);
                if (d.empty()) lo = mid; else hi = mid, w = d;
            }
            jc_pair(m, c0, hi, ran, at);
            char s[400];
            snprintf(s, sizeof s, "from %08x (budget %llu): first difference after %llu instructions, the last at %08x:", c0.eip, (unsigned long long)b,
                     (unsigned long long)hi, at);
            jc->details.push_back(s + w);
            fprintf(stderr, "[jitcheck] FAIL %s\n", jc->details.back().c_str());
            if (jc->details.size() <= 8) {  // the JIT near the difference: budget -> instructions reported, eip, esp
                std::string tr = "[jitcheck]   jit steps:";
                for (uint64_t k = hi > 12 ? hi - 12 : 1; k <= hi + 2; k++) {
                    x86::Cpu t = c0;
                    const uint64_t r = m.jit->run(t, k);
                    jc_restore(m, jc_dirty(m));
                    snprintf(s, sizeof s, " %llu:%llu@%08x/%08x", (unsigned long long)k, (unsigned long long)r, t.eip, t.r[4]), tr += s;
                }
                fprintf(stderr, "%s\n", tr.c_str());
            }
            // the interpreter's result: run it again from the snapshot
            ci = c0;
            for (uint64_t i = 0; i < n; i++) {
                x86::step(ci);
                if (ci.fault != x86::Fault::None) break;
            }
            di = jc_dirty(m);
        }
        // the interpreter's writes did not go through the JIT: compiled code on those pages is dropped
        for (auto &kv : di) m.mem.note_write(m.mem.regions[kv.first.first].host + kv.first.second, (uint32_t)kv.second.size());
        for (auto &kv : dj) m.mem.note_write(m.mem.regions[kv.first.first].host + kv.first.second, (uint32_t)kv.second.size());
        c = ci;
        return n;
    };
    atexit([] {
        printf("[jitcheck] %llu runs compared, %llu pass (%llu after stale dead flags, %llu of those touching devices), %llu FAIL; %llu not compared "
               "(devices / kernel calls / natives / API skips); %llu guest instructions\n",
               (unsigned long long)jc->checks, (unsigned long long)jc->pass, (unsigned long long)jc->settled, (unsigned long long)jc->settled_dev,
               (unsigned long long)jc->fail, (unsigned long long)jc->skip_dev, (unsigned long long)jc->insns);
        for (auto &d : jc->details) printf("[jitcheck]   %s\n", d.c_str());
    });
}

void funit_check(const char *seeds)
{
    fu = new FuState;
    fu->seeds = seeds;
    if (const char *mx = getenv("OLIVE_FUNIT_CHECK_MAX")) fu->max = strtoull(mx, nullptr, 10);
    machine().on_step = [](olive::Thread &t) {
        olive::Machine &mm = machine();
        if (!fu->built) fu_build(mm);
        if (fu->tests >= fu->max) return;
        const auto &fns = fu->map.functions();
        auto it = fns.find(t.cpu.eip);
        if (it == fns.end()) return;
        const uint64_t h = ++fu->hits[it->first];
        if (h > 3 && h % 256) return;
        if (!fu->lift_ok.count(it->first)) {
            x86::funit::CodeBytes cb = [](uint32_t a, uint32_t n) -> const uint8_t * {
                for (auto &c : fu->code)
                    if (a >= c.first && a + n <= c.second) return machine().ptr(a, n);
                return nullptr;
            };
            fu->lift_ok[it->first] = x86::funit::lift(it->second, cb, fu->irs[it->first]);
            if (fu->lift_ok[it->first]) {  // every lifted unit must verify
                const std::string e = x86::funit::verify(fu->irs[it->first]);
                if (!e.empty()) {
                    fu->verify_fail++, fu->lift_ok[it->first] = false;
                    if (fu->details.size() < 40) fu->details.push_back("verify " + std::to_string(it->first) + ": " + e);
                }
            }
            if (fu->lift_ok[it->first] && fu->promote) {  // the tests run the promoted (SSA) form
                x86::funit::IrFunc &ir = fu->irs[it->first];
                auto count = [](const x86::funit::IrFunc &g, uint64_t *s) {
                    for (auto &b : g.blocks)
                        for (auto v : b.body) {
                            const auto op = g.at(v).op;
                            s[0]++, s[1] += op == x86::funit::Op::Get, s[2] += op == x86::funit::Op::Put;
                        }
                };
                count(ir, fu->st_before);
                std::string e;
                if (!x86::funit::promote(ir, &e)) {
                    fu->promote_fail++, fu->lift_ok[it->first] = false;
                    if (fu->details.size() < 40) fu->details.push_back("promote " + std::to_string(it->first) + ": " + e);
                } else if (fu->lower && (!x86::funit::lower_flags(ir, &e) || !x86::funit::lower_x87(ir, &e))) {  // OLIVE_FUNIT_PROMOTE=2: lowered too
                    fu->promote_fail++, fu->lift_ok[it->first] = false;
                    if (fu->details.size() < 40) fu->details.push_back("lower " + std::to_string(it->first) + ": " + e);
                } else count(ir, fu->st_after);
            }
            fu->interp += fu->irs[it->first].interp_insns;
        }
        if (!fu->lift_ok[it->first]) { fu->skip_lift++; return; }
        fu_test(mm, t, fu->irs[it->first]);
    };
    atexit([] {
        uint64_t gi = 0, ii = 0;
        for (auto &kv : fu->irs) gi += kv.second.guest_insns, ii += kv.second.interp_insns;
        printf("[funit] check: %llu tests, %llu pass, %llu FAIL; skipped: mmio %llu, fault %llu, lift %llu, reference fault %llu; "
               "%llu guest instructions compared\n", (unsigned long long)fu->tests, (unsigned long long)fu->pass,
               (unsigned long long)fu->fail, (unsigned long long)fu->skip_mmio, (unsigned long long)fu->skip_fault,
               (unsigned long long)fu->skip_lift, (unsigned long long)fu->ref_fault, (unsigned long long)fu->insns);
        printf("[funit] verify failures %llu\n", (unsigned long long)fu->verify_fail);
        if (fu->promote)
            printf("[funit] promoted: %llu failures; instructions %llu -> %llu, gets %llu -> %llu, puts %llu -> %llu\n",
                   (unsigned long long)fu->promote_fail, (unsigned long long)fu->st_before[0], (unsigned long long)fu->st_after[0],
                   (unsigned long long)fu->st_before[1], (unsigned long long)fu->st_after[1], (unsigned long long)fu->st_before[2],
                   (unsigned long long)fu->st_after[2]);
        printf("[funit] lifted %zu functions: %llu guest instructions, %llu (%.1f %%) left to the interpreter\n", fu->irs.size(),
               (unsigned long long)gi, (unsigned long long)ii, gi ? 100.0 * (double)ii / (double)gi : 0.0);
        {  // the instructions the tests ran in the interpreter, by opcode (dynamic counts)
            std::vector<std::pair<uint64_t, unsigned>> h;
            uint64_t tot = 0;
            for (unsigned q = 0; q < 8192; q++)
                if (x86::funit::ir_interp_hist[q]) h.push_back({x86::funit::ir_interp_hist[q], q}), tot += x86::funit::ir_interp_hist[q];
            std::sort(h.begin(), h.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            printf("[funit] interpreted in the tests: %llu of %llu (%.1f %%)\n", (unsigned long long)tot,
                   (unsigned long long)fu->insns, fu->insns ? 100.0 * (double)tot / (double)fu->insns : 0.0);
            for (size_t q = 0; q < h.size() && q < 40; q++) {
                x86::Insn x{};
                x.op = h[q].second >> 3, x.reg = h[q].second & 7;
                printf("[funit] interp %6llu %5.2f %%  op %03x /%u %s\n", (unsigned long long)h[q].first,
                       100.0 * (double)h[q].first / (double)(fu->insns ? fu->insns : 1), x.op, x.reg, x86::op_name(x));
            }
        }
        {  // executed IR ops per guest instruction (the tests)
            using x86::funit::Op;
            const double n = fu->insns ? (double)fu->insns : 1.0;
            auto c = [](Op o) { return (double)x86::funit::ir_op_counts[(uint8_t)o]; };
            double all = 0;
            for (unsigned q = 0; q < 256; q++) all += (double)x86::funit::ir_op_counts[q];
            all -= c(Op::Mark) + c(Op::Param);
            printf("[funit] per guest instruction: ops %.2f, gets %.2f, puts %.2f, flags records %.2f, loads %.2f, stores %.2f\n",
                   all / n, c(Op::Get) / n, c(Op::Put) / n, (c(Op::Flags) + c(Op::FlagsBits)) / n,
                   (c(Op::Load) + c(Op::VLoad)) / n, (c(Op::Store) + c(Op::VStore)) / n);
        }
        {  // failed guards by opcode
            uint64_t tot = 0;
            std::vector<std::pair<uint64_t, unsigned>> h;
            for (unsigned q = 0; q < 8192; q++)
                if (x86::funit::ir_traps_hist[q]) h.push_back({x86::funit::ir_traps_hist[q], q}), tot += x86::funit::ir_traps_hist[q];
            std::sort(h.begin(), h.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            printf("[funit] guards failed in the tests: %llu\n", (unsigned long long)tot);
            for (size_t q = 0; q < h.size() && q < 15; q++) {
                x86::Insn x{};
                x.op = h[q].second >> 3, x.reg = h[q].second & 7;
                printf("[funit] trap %6llu  op %03x /%u %s\n", (unsigned long long)h[q].first, x.op, x.reg, x86::op_name(x));
            }
        }
        for (auto &d : fu->details) printf("[funit] FAIL %s\n", d.c_str());
    });
}

// ---------------------------------------------------------------- devices and switches from the environment
void env_switches(olive::Machine &m, const Options &o)
{
    if (nullhw) m.gpu.hw = &null_hw;
    else if (texstat || modestat) m.gpu.hw = &null_hw;
    m.gpu.method_hist = getenv("OLIVE_METHODHIST") != nullptr;  // per-method call counts, printed at the end
    m.trace_io = getenv("OLIVE_TRACE_IO") != nullptr;  // log every file open
    m.async_reads = getenv("OLIVE_ASYNCREAD") != nullptr;  // marker asyncread's guest timing, reads done at once
    if (getenv("OLIVE_IOSTAT") && !m.prof_clock)  // the kernel-call counters need a profiling clock
        m.set_prof_clock(host_ns);
    m.vfs.root = o.fs_root;
    if (!o.wav_path.empty()) {
        wav = fopen(o.wav_path.c_str(), "wb");
        if (wav) { wav_header(wav, 0); m.apu.keep_output = true; }
    }
    if (const char *tr = getenv("OLIVE_TRACE_RANGE")) trace_range(tr);
    if (const char *w = getenv("OLIVE_WATCH")) trace_watch(w);
    if (const char *tf = getenv("OLIVE_TRACE_FN")) trace_fn(tf);
    if (const char *fp = getenv("OLIVE_FUNCPROF")) funcprof(fp);
    if (const char *cwv = getenv("OLIVE_CALLWATCH")) callwatch(cwv);
    if (const char *fc = getenv("OLIVE_FUNIT_CHECK")) funit_check(fc);
    if (const char *jcv = getenv("OLIVE_JIT_CHECK")) jit_check(jcv);
    // OLIVE_VTXPROF: time the vertex stage (host ns)
    if (getenv("OLIVE_VTXPROF"))
        m.set_prof_clock(host_ns);
    if (getenv("OLIVE_PCM_HASH")) m.ac97.hash_limit = strtoull(getenv("OLIVE_PCM_HASH"), 0, 0);
    // OLIVE_APU_LAG=N: the APU split as on the Wii U's core-0 render thread, deterministically: each frame's voice jobs
    // are rendered N frames (32 samples each) after the walk; the Wii U ring lets the render lag up to 32 frames, and
    // voice_render reads guest sample memory when it runs. 0 = rendered at once (the same samples as unsplit)
    if (getenv("OLIVE_APU_NOCAP")) m.apu.capture = false;
    if (const char *lag = getenv("OLIVE_APU_LAG")) {
        static size_t lag_n = strtoull(lag, 0, 0);
        static std::deque<std::vector<olive::Apu::VoiceJob>> lagq;
        m.apu.split = true;
        m.apu.handoff = [](std::vector<olive::Apu::VoiceJob> &jobs) {
            olive::Machine &m = machine();
            lagq.emplace_back();
            std::swap(lagq.back(), jobs);
            while (lagq.size() > lag_n) {
                m.apu.render_frame(lagq.front(), m.apu.keep_output ? &m.apu.out : nullptr);
                lagq.pop_front();
            }
            return true;
        };
        printf("[host] APU render lag %zu frames\n", lag_n);
    }
    // OLIVE_JIT: the x86 -> PowerPC JIT (PowerPC hosts, e.g. qemu-ppc)
    if (getenv("OLIVE_JIT")) printf("[host] JIT: %s\n", m.enable_jit() ? "on" : "unavailable");
    if (getenv("OLIVE_FUNIT_COUNT") && *getenv("OLIVE_FUNIT_COUNT") && m.jit) m.jit->fu_count = true;  // JITIRC / JITGUARD at the end
    if (const char *mk = getenv("OLIVE_MARKERS"))  // a title's own markers (comma list): their native groups on
        if (m.jit) {
            static std::string g_markers;
            g_markers = std::string(",") + mk + ",";
            olive::titles::apply_switches(*m.jit, [](const char *n) { return g_markers.find(std::string(",") + n + ",") != std::string::npos; });
            if (g_markers.find(",xmvconv,") != std::string::npos) m.jit->native_switch("xmv", true);  // library natives
            if (g_markers.find(",binkrows,") != std::string::npos) m.jit->native_switch("binkrow", true);
            if (g_markers.find(",binkidct,") != std::string::npos) m.jit->native_switch("binkidct", true);
            if (g_markers.find(",binkwait,") != std::string::npos) m.jit->native_switch("binkwait", true);
            if (g_markers.find(",jcalg,") != std::string::npos) m.jit->native_switch("jcalg", true);
            printf("[host] markers: %s\n", mk);
        }
    olive::g_index_ring = &m.gpu.idx_ring;  // D2: the draw-call natives' index ring (they run only when switched on)
    if (getenv("OLIVE_NONATIVE") && m.jit) m.jit->native_on = false;  // as the run marker nonative: recognized routines run as guest code
    if (getenv("OLIVE_SPINSKIP")) m.spin_skip = true, m.jit && (m.jit->spin_detect = true);  // as the marker spinskip (play timing)
    if (getenv("OLIVE_NATIVECHECK") && m.jit) {  // as the marker nativecheck: NATCHECK lines at the end; a number = calls checked
        m.jit->native_check = true;
        m.jit->native_check_calls = (uint32_t)strtoul(getenv("OLIVE_NATIVECHECK"), nullptr, 10) > 1 ? (uint32_t)strtoul(getenv("OLIVE_NATIVECHECK"), nullptr, 10) : 0;
    }
    if (const char *off = getenv("OLIVE_NATIVEOFF"))  // as the run key nativeoff: natives off by name or group (comma list)
        if (m.jit)
            for (const char *p = off; *p;) {
                const char *e = strchr(p, ',');
                const std::string n(p, e ? (size_t)(e - p) : strlen(p));
                if (!n.empty()) m.jit->native_switch(n, false);
                p = e ? e + 1 : p + n.size();
            }
    // OLIVE_XMVCHECK: X2a, the guest's WMV2 frames decoded again by FFmpeg and compared (a build with FFmpeg);
    // OLIVE_XMVSTATE: the X2b state digests (xmv_digest) at the same point, the frame decode's return
    // OLIVE_XMVDUMP=<dir>: every frame's packet and geometry as <dir>/NNNNN.xpk (tests/xmv/x2b_host.cpp reads them)
    static bool xmvcheck = getenv("OLIVE_XMVCHECK") != nullptr;
    static const char *xmvdump = getenv("OLIVE_XMVDUMP");
    if (const char *st = getenv("OLIVE_XMVSTATE")) xs.on = true, xs.planes = !strcmp(st, "planes");
    if ((xmvcheck || xs.on || xmvdump) && m.jit) {
        x86::hle::xmv_set_decoded_hook([](uint32_t ctx, uint32_t data, uint32_t size) {
            olive::Machine &mm = machine();
            if (xs.on) xmv_state_line(mm, ctx, data, size);
            if (xmvdump) {
                static unsigned n;
                const uint8_t *c = mm.ptr(ctx, 0x110), *d = mm.ptr(data, size);
                char path[512];
                snprintf(path, sizeof path, "%s/%05u.xpk", xmvdump, n++);
                if (FILE *f = c && d ? fopen(path, "wb") : nullptr) {
                    uint32_t ext = 0;
                    for (int b = 0; b < 6; b++) ext |= (uint32_t)(c[x86::hle::XMV_CTX_EXT + b] & 1) << b;
                    ext |= (x86::ld32(c + x86::hle::XMV_CTX_SLICES) & 7) << 6;
                    const uint32_t hd[8] = {0x4b505858u, ctx, x86::ld32(c + x86::hle::XMV_CTX_W), x86::ld32(c + x86::hle::XMV_CTX_H),
                                            x86::ld32(c + x86::hle::XMV_CTX_MBW), x86::ld32(c + x86::hle::XMV_CTX_MBH), ext, size};
                    uint8_t le[32];
                    for (int i = 0; i < 8; i++) x86::st32(le + 4 * i, hd[i]);
                    fwrite(le, 1, 32, f), fwrite(d, 1, size, f), fclose(f);
                }
            }
            if (!xmvcheck) return;
            const uint8_t *c = mm.ptr(ctx, 0x110);
            if (!c) return;
            olive::xmvchk::Frame f;
            f.size = size, f.data = mm.ptr(data, size);
            f.w = (int)x86::ld32(c + x86::hle::XMV_CTX_W), f.h = (int)x86::ld32(c + x86::hle::XMV_CTX_H);
            for (int b = 0; b < 6; b++) f.ext |= (uint32_t)(c[x86::hle::XMV_CTX_EXT + b] & 1) << b;
            f.ext |= (x86::ld32(c + x86::hle::XMV_CTX_SLICES) & 7) << 6;
            f.ypitch = 16 * (int)x86::ld32(c + x86::hle::XMV_CTX_MBW), f.uvpitch = 8 * (int)x86::ld32(c + x86::hle::XMV_CTX_MBW);
            if (f.w <= 0 || f.h <= 0 || f.ypitch < f.w || f.uvpitch < f.w / 2 || !f.data) {
                static int said;
                if (said++ < 3)
                    printf("[host] XMVCHECK skipped: context %08x size %u (data %s) w %d h %d pitches %d / %d\n", ctx, size, f.data ? "ok" : "not in RAM", f.w, f.h,
                           f.ypitch, f.uvpitch);
                return;
            }
            for (int s = 0; s < 2; s++)
                for (int p = 0; p < 3; p++) {
                    const uint32_t a = x86::ld32(c + (s ? x86::hle::XMV_CTX_BACK : x86::hle::XMV_CTX_SHOWN) + 4 * p);
                    f.plane[s][p] = mm.ptr(a, (uint32_t)(p ? f.uvpitch * (f.h / 2) : f.ypitch * f.h));
                }
            olive::xmvchk::frame(f);
        });
        m.jit->native_switch("xmvchk", true);
        if (xmvcheck) printf("[host] xmv check: %s\n", olive::xmvchk::available() ? "on" : "a build without FFmpeg (nothing compared)");
    }
    // OLIVE_XMVNATIVE=1: X2b as the marker xmvnative (FFmpeg's wmv2; a build with FFmpeg: tests/xmv/qemu.sh);
    // =shadow: the harness hook (xmv_shadow); OLIVE_JIT_OVERRUN=0: slices end exactly at their budget (as the tests)
    if (const char *xn = getenv("OLIVE_XMVNATIVE"))
        if (m.jit) {
            const bool shadow = !strcmp(xn, "shadow");
            x86::hle::xmv_set_decode_hook(shadow ? xmv_shadow : olive::xmvnat::decode);
            m.jit->native_switch("xmvnative", true);
            printf("[host] xmvnative: %s\n", shadow ? "shadow (the guest's planes and count)" : olive::xmvnat::available() ? "FFmpeg wmv2" : "a build without FFmpeg (the guest decodes)");
        }
    if (const char *ov = getenv("OLIVE_JIT_OVERRUN"))
        if (m.jit) m.jit->overrun = atoi(ov) != 0;
    // OLIVE_BINK=native | check: as the markers binknative / binkcheck (the Bink 1 build the XBE links, found at load;
    // the decoder needs bink_native.cpp built with FFmpeg: tests/bink/qemu.sh)
    if (const char *bk = getenv("OLIVE_BINK"))
        if (m.jit) {
            olive::bink::Config bc;
            bc.check = !strcmp(bk, "check");
            bc.resolve = [](const std::string &g) { return olive::kern::host_path_of(machine(), g); };
            bc.clock_us = [] { return host_ns() / 1000; };
            bc.open_bik = [] {  // a video joined mid-way (--load): the .bik the guest has open, the newest (as the Wii U)
                std::string found;
                unsigned n = 0;
                for (auto &kv : machine().vfs.files) {
                    const std::string &p = kv.second.host_path;
                    if (kv.second.dir || p.size() < 4) continue;
                    std::string ext = p.substr(p.size() - 4);
                    for (auto &ch : ext) ch = (char)tolower((unsigned char)ch);
                    if (ext == ".bik" && p != found) n++, found = p;
                }
                return found;
            };
            if (const char *sh = getenv("OLIVE_BINK_SHOW")) bc.show = (uint32_t)strtoul(sh, nullptr, 10);
            olive::bink::configure(bc);
            x86::hle::bink_set_hooks(&olive::bink::hooks());
            m.jit->native_switch("bink", true);
            printf("[host] bink: %s%s\n", bc.check ? "check" : "native", olive::bink::available() ? "" : " (a build without FFmpeg: the guest decodes)");
        }
}

// OLIVE_PROFILE=N: from vblank N on, every thread's eip sampled each million instructions; the hottest addresses,
// the display and interrupt state and each thread's state
void run_profile(olive::Machine &m, uint64_t base, uint64_t end)
{
    std::map<uint32_t, uint64_t> hits;
    // OLIVE_PROFILE_STEP: instructions between samples (default 1000000); OLIVE_PROFILE_TOP: addresses listed (20)
    const uint64_t step = getenv("OLIVE_PROFILE_STEP") ? strtoull(getenv("OLIVE_PROFILE_STEP"), 0, 0) : 1000000;
    const size_t top = getenv("OLIVE_PROFILE_TOP") ? strtoull(getenv("OLIVE_PROFILE_TOP"), 0, 0) : 20;
    for (uint64_t at = base + step; at <= end && !m.stopped; at += step) {
        m.run_until(at);
        if (m.vblanks < (uint64_t)atoll(getenv("OLIVE_PROFILE"))) continue;  // OLIVE_PROFILE=N: from vblank N on
        for (auto &t : m.threads)
            if (!t->terminated) hits[t->cpu.eip] += t->wait == olive::Thread::Wait::None ? 1 : 0;
    }
    std::vector<std::pair<uint64_t, uint32_t>> v;
    for (auto &h : hits) if (h.second) v.push_back({h.second, h.first});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < top; i++) printf("[profile] %08x %llu\n", v[i].second, (unsigned long long)v[i].first);
    {
        uint32_t fb;
        unsigned w, h, pitch, bpp;
        bool d = m.display(fb, w, h, pitch, bpp);
        printf("[profile] display %s %08x %ux%u pitch %u bpp %u; av fb %08x format %#x pitch %u; PCRTC_START %08x\n", d ? "on" : "off",
               fb, w, h, pitch, bpp, m.av.fb, m.av.format, m.av.pitch, m.gpu.read(0x600800, 4));
    }
    printf("[profile] gpu PMC_INTR %08x PMC_INTR_EN %08x PCRTC_INTR %08x PCRTC_INTR_EN %08x PGRAPH_INTR %08x/%08x PFIFO_INTR %08x/%08x\n",
           m.gpu.read(0x100, 4), m.gpu.read(0x140, 4), m.gpu.read(0x600100, 4), m.gpu.read(0x600140, 4),
           m.gpu.read(0x400100, 4), m.gpu.read(0x400140, 4), m.gpu.read(0x2100, 4), m.gpu.read(0x2140, 4));
    for (auto &t : m.threads) {
        printf("[profile] thread %u eip %08x wait %d objs %zu terminated %d return %08x executed %.1f%%\n", t->id, t->cpu.eip,
               (int)t->wait, t->wait_objs.size(), t->terminated, m.rd32(t->cpu.r[x86::ESP]),
               100.0 * t->executed / (double)(m.instructions - base + 1));
        for (uint32_t o : t->wait_objs)
            printf("[profile]   waits on %08x type %u signal %d\n", o, m.rd8(o), (int)m.rd32(o + 4));
    }
}

// OLIVE_JIT_STATS: the JIT's compile activity every 2G guest instructions (churn)
void run_jit_stats(olive::Machine &m, uint64_t end)
{
    x86::jit::Stats p = m.jit->stats;
    for (uint64_t at = m.instructions + 2000000000ull; at < end && !m.stopped; at += 2000000000ull) {
        m.run_until(at);
        const x86::jit::Stats &s = m.jit->stats;
        printf("[jit] vblank %llu: blocks +%llu (recompiles +%llu) insns +%llu code +%llu KB flushes +%llu (last at %llu KB, "
               "%llu blocks) largest %llu B at %08llx\n",
               (unsigned long long)m.vblanks, (unsigned long long)(s.blocks - p.blocks),
               (unsigned long long)(s.recompiles - p.recompiles), (unsigned long long)(s.block_insns - p.block_insns),
               (unsigned long long)((s.code_bytes - p.code_bytes) >> 10), (unsigned long long)(s.flushes - p.flushes),
               (unsigned long long)(s.flush_used >> 10), (unsigned long long)s.flush_blocks,
               (unsigned long long)s.max_block_bytes, (unsigned long long)s.max_block_eip);
        fflush(stdout);
        p = s;
    }
}

// the counters at the end of the run
void end_report(olive::Machine &m)
{
    if (m.jit) m.jit->report_unit_counts([](const char *l) { printf("[jit] %s\n", l); });  // OLIVE_FUNIT_COUNT
    if (m.jit) {  // item 7: the dispatcher's lookups by why it ran x (direct, map, none); map hits' direct slots
        const x86::jit::Stats &t = m.jit->stats;
        static const char *const wn[6] = {"slice", "static", "dynamic", "hot", "kcall", "interp"};
        for (int i = 0; i < 6; i++)
            printf("[jit] LOOKUP %-7s direct %llu map %llu none %llu\n", wn[i], (unsigned long long)t.lk_why[i][0],
                   (unsigned long long)t.lk_why[i][1], (unsigned long long)t.lk_why[i][2]);
        printf("[jit] LOOKUP map hits: collision %llu, empty or dropped %llu; dispatches %llu, kcalls %llu, interpreter steps %llu\n",
               (unsigned long long)t.lk_coll, (unsigned long long)t.lk_stale, (unsigned long long)t.dispatches,
               (unsigned long long)t.kcalls_fast, (unsigned long long)t.interp_steps);
    }
    for (uint32_t i = 0; i < x86::jit::g_natcheck_n; i++) printf("[jit] %s\n", x86::jit::g_natcheck_msg[i]);  // OLIVE_NATIVECHECK
    if (getenv("OLIVE_VTXPROF"))
        printf("[host] vertex stage split: fetch %.0f ns, transform %.0f ns per vertex\n",
               m.gpu.vertices ? (double)m.gpu.fetch_ticks / m.gpu.vertices : 0.0, m.gpu.vertices ? (double)m.gpu.program_ticks / m.gpu.vertices : 0.0);
    if (getenv("OLIVE_VTXPROF"))
        printf("[host] vertex stage: %llu vertices (%llu program, %llu insns each) in %.1f ms = %.0f ns each\n",
               (unsigned long long)m.gpu.vertices, (unsigned long long)m.gpu.vp_vertices,
               (unsigned long long)(m.gpu.vp_vertices ? m.gpu.vp_insns / m.gpu.vp_vertices : 0), m.gpu.vertex_ticks / 1e6,
               m.gpu.vertices ? (double)m.gpu.vertex_ticks / m.gpu.vertices : 0.0);
    if (m.jit && m.jit->funit && m.jit->profile) m.jit->funit_report([](const char *s) { printf("[jit] %s\n", s); });
    if (m.jit && m.jit->funit)
        printf("[jit] funit: %llu units (%llu basic blocks, %llu instructions, %llu not run left out), %llu aliases, %llu refused, "
               "%zu entries seen, %zu hot\n",
               (unsigned long long)m.jit->stats.units, (unsigned long long)m.jit->stats.unit_blocks,
               (unsigned long long)m.jit->stats.unit_insns, (unsigned long long)m.jit->stats.unit_skipped_bbs,
               (unsigned long long)m.jit->stats.unit_aliases, (unsigned long long)m.jit->stats.unit_refused, m.jit->fu_seeds_.size(),
               m.jit->fu_hot_.size());
    if (m.jit && m.jit->funit_ir) {
        const uint32_t *w = m.jit->stats.unit_ir_why;
        printf("[jit] funit ir: %llu units (%llu instructions); refused: entry hook %u, lift %u, promote %u, lower %u, backend %u, alloc %u, emit %u, decode %u\n",
               (unsigned long long)m.jit->stats.unit_ir, (unsigned long long)m.jit->stats.unit_ir_insns, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
        const uint64_t *t = m.jit->stats.unit_ir_ticks;
        printf("[jit] funit ir time base ticks: scan %llu, lift %llu, verify %llu, promote %llu, lower %llu, backend %llu\n",
               (unsigned long long)t[0], (unsigned long long)t[1], (unsigned long long)t[2], (unsigned long long)t[3],
               (unsigned long long)t[4], (unsigned long long)t[5]);
    }
    printf("[host] apu: %llu frames, %llu samples mixed, %llu non-zero, %zu voices seen\n", (unsigned long long)m.apu.frames_run(),
           (unsigned long long)m.apu.words, (unsigned long long)m.apu.nonzero, m.apu.voices_seen());
    printf("[host] apu capture: %llu jobs, %llu bytes, %llu runs not fitting, %llu bytes read live\n", (unsigned long long)m.apu.cap_jobs,
           (unsigned long long)m.apu.cap_bytes, (unsigned long long)m.apu.cap_full, (unsigned long long)m.apu.cap_miss);
    if (m.gpu.method_hist) {  // OLIVE_METHODHIST: the most called methods
        std::vector<std::pair<uint64_t, uint32_t>> top;
        for (uint32_t i = 0; i < 0x800; i++)
            if (m.gpu.method_hist_calls[i]) top.push_back({m.gpu.method_hist_calls[i], i << 2});
        std::sort(top.rbegin(), top.rend());
        for (size_t i = 0; i < top.size() && i < 30; i++)
            printf("[host] method %04x %llu calls\n", top[i].second, (unsigned long long)top[i].first);
    }
    if (modestat) modestat_report();
    if (gpustream) gpustream_report();
    flipshot_report(m);
    if (texstat) texstat_report();
    if (m.jit) {  // natives taken / refused, the nativecheck lines, the JCALG1 native's tokens by path and its stops
        for (uint32_t i = 0; i < x86::jit::g_natcheck_n && i < 64; i++) printf("[host] %s\n", x86::jit::g_natcheck_msg[i]);
        for (size_t i = 0; i < x86::jit::MAX_NATIVES; i++)
            if (m.jit->stats.native_by[i])
                printf("[host] native %s: %llu calls, %llu refused\n", m.jit->native_desc((int)i).name,
                       (unsigned long long)m.jit->stats.native_by[i], (unsigned long long)m.jit->stats.native_ref_by[i]);
        if (x86::hle::jcalg_build().found()) {
            const uint64_t *p = x86::hle::jcalg_paths(), *q = x86::hle::jcalg_stops();
            printf("[host] jcalg tokens: lit %llu zero %llu short %llu w8 %llu w7 %llu near %llu farbits %llu rep %llu far %llu | stops: budget %llu "
                   "end %llu block %llu count %llu mem %llu\n",
                   (unsigned long long)p[0], (unsigned long long)p[1], (unsigned long long)p[2], (unsigned long long)p[3], (unsigned long long)p[4],
                   (unsigned long long)p[5], (unsigned long long)p[6], (unsigned long long)p[7], (unsigned long long)p[8], (unsigned long long)q[0],
                   (unsigned long long)q[1], (unsigned long long)q[2], (unsigned long long)q[3], (unsigned long long)q[4]);
        }
    }
    if (xs.on) {  // X2b: the end state (the same exempt parts)
        uint32_t rh = 0;
        const uint32_t h = xmv_digest(m, nullptr, &rh);
        printf("[host] XMVSTATE end frames %llu instr %llu vbl %llu | ram %08x all %08x\n", (unsigned long long)xs.frames, (unsigned long long)m.instructions,
               (unsigned long long)m.vblanks, rh, h);
    }
    if (getenv("OLIVE_XMVNATIVE")) {
        for (std::string l; olive::xmvnat::next_line(l);) printf("[host] %s\n", l.c_str());
        olive::xmvnat::Stats x;
        olive::xmvnat::stats(x);
        printf("[host] XMVNATIVE frames %llu skips %llu held %llu refused %llu breaks %llu errors %llu opens %llu | shadow frames %llu (guest decode %llu instructions) outside %llu regs %llu faults %llu private-written %llu\n",
               (unsigned long long)x.frames, (unsigned long long)x.skips, (unsigned long long)x.held, (unsigned long long)x.refused, (unsigned long long)x.breaks,
               (unsigned long long)x.errors, (unsigned long long)x.opens, (unsigned long long)sh.frames, (unsigned long long)sh.instr, (unsigned long long)sh.outside,
               (unsigned long long)sh.regs_bad, (unsigned long long)sh.faults, (unsigned long long)sh.priv_outside);
    }
    if (getenv("OLIVE_XMVCHECK")) {  // X2a: XMVCHECK lines and the totals
        for (std::string l; olive::xmvchk::next_line(l);) printf("[host] %s\n", l.c_str());
        olive::xmvchk::Stats x;
        olive::xmvchk::stats(x);
        printf("[host] XMVCHECK frames %llu differ %llu errors %llu | rows differ Y %llu U %llu V %llu, max %u | set shown %llu back %llu\n",
               (unsigned long long)x.frames, (unsigned long long)x.bad, (unsigned long long)x.errors, (unsigned long long)x.rows_bad[0],
               (unsigned long long)x.rows_bad[1], (unsigned long long)x.rows_bad[2], x.max_diff, (unsigned long long)x.set_hits[0],
               (unsigned long long)x.set_hits[1]);
    }
    if (getenv("OLIVE_BINK")) {  // the native Bink path's lines and counters
        for (std::string l; olive::bink::next_line(l);) printf("[host] %s\n", l.c_str());
        olive::bink::Stats b;
        olive::bink::stats(b);
        printf("[host] bink: frames native %llu guest %llu | decoded %llu shown %llu (sequence %08x) dropped %llu | check frames %llu differ %llu | "
               "restarts %llu errors %llu\n",
               (unsigned long long)b.expands, (unsigned long long)b.guest, (unsigned long long)b.decoded, (unsigned long long)b.shown, b.shown_seq,
               (unsigned long long)b.dropped, (unsigned long long)b.check_frames, (unsigned long long)b.check_bad,
               (unsigned long long)b.restarts, (unsigned long long)b.errors);
        olive::bink::shutdown();  // the decoder thread, before the exit
    }
    printf("[host] gpu: %llu methods, %llu triangles, %llu pixels; pcm: %llu samples, hash %08x\n",
           (unsigned long long)m.gpu.methods, (unsigned long long)m.gpu.triangles, (unsigned long long)m.gpu.pixels,
           (unsigned long long)m.ac97.words, m.ac97.hash);
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: olive_run file.xbe [max-million-instructions] [--shot vblanks out.ppm]\n"); return 2; }
    std::vector<uint8_t> d;
    if (!read_file(argv[1], d)) return 2;
    Options o;
    parse_args(argc, argv, o);
    olive::Machine &m = machine();
    m.log = log_line;
    if (nullhw || texstat || modestat) m.gpu.hw = &null_hw;
    env_switches(m, o);
    if (gpustream) m.gpu.hw = &gpustream_hw;  // after env_switches (OLIVE_NULLHW sets its own there)
    set_vblank_hook(o);
    std::string err;
    if (!m.load_xbe(d.data(), d.size(), err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }
    if (!o.load_path.empty() && !m.load_state(o.load_path.c_str(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    flipshot_setup(m);  // after the state: N counts from its flips
    if (getenv("OLIVE_GPUSPLIT")) {  // after the state: the shadow starts as a copy of it
        if (o.gpu_thread) { fprintf(stderr, "OLIVE_GPUSPLIT: not with the GPU thread\n"); return 2; }
        m.gpu.split_enable_inline(split_shadow);
        printf("[host] GPU split inline\n");
    }
    const uint64_t base = m.instructions, end = base + o.limit * 1000000ull;
    std::thread gpu;
    if (o.gpu_thread) {
        m.gpu.threaded = true;
        gpu = std::thread([] { machine().gpu.gpu_thread_loop(); });
        printf("[host] GPU thread on\n");
    }
    if (getenv("OLIVE_PROFILE")) run_profile(m, base, end);
    std::sort(o.saves.begin(), o.saves.end());
    for (auto &sv : o.saves) {  // run to the vblank, then save at a clean point (between scheduler slices)
        while (!m.stopped && m.vblanks < sv.first && m.instructions < end) m.run_until(std::min(m.instructions + 1000000, end));
        if (m.vblanks >= sv.first && !m.save_state(sv.second.c_str(), err)) fprintf(stderr, "%s\n", err.c_str());
    }
    if (getenv("OLIVE_JIT_STATS") && m.jit) run_jit_stats(m, end);
    int rc = m.run(end);
    if (getenv("OLIVE_MXCSR"))
        for (auto &t : m.threads) printf("[host] thread %u mxcsr %08x fcw %04x\n", t->id, t->cpu.mxcsr, t->cpu.fpu.cw);
    if (o.gpu_thread) {
        m.gpu.quiesce();
        m.gpu.gpu_thread_stop();
        gpu.join();
        printf("[host] GPU thread: %llu runs, %llu yields, %llu vblanks, %llu CPU lock waits\n", (unsigned long long)m.gpu.gpu_runs,
               (unsigned long long)m.gpu.gpu_yields, (unsigned long long)m.gpu.gpu_vblanks, (unsigned long long)m.gpu.cpu_lock_waits);
    }
    if (wav) { wav_drain(m); wav_header(wav, wav_bytes); fclose(wav); printf("[host] wav: %llu bytes -> %s\n", (unsigned long long)wav_bytes, o.wav_path.c_str()); }
    end_report(m);
    return rc;
}
