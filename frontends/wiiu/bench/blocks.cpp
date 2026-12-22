// I5 isolation harness (measurement plan step 4; content marker blockbench). After the game has run for a while
// (run key benchat=<vblanks after start>, default 120), the guest addresses in the content files bench.txt (blocks)
// and benchfn.txt (routine entries, native or not, optionally "<entry> <exit>" for routines that end at a fixed address
// rather than by returning) get a capture call at their block entry. The game runs on (up to benchcap steps of 2 M
// guest instructions, default 300); the first time a listed address is entered, the JIT leaves run() right there,
// before the block runs, and every replay of it happens at that moment, on exactly the memory the game had (HF3:
// before, replays ran after the whole capture phase, on memory the game had rewritten since: stale inputs). The
// memory a replay writes is logged once through the interpreter (the code-watch hook, called before each store, keeps
// the old bytes) and put back before every run and at the end, so the game then continues as if nothing happened.
//
// Blocks: replayed alone through Jit::run with a budget of exactly their instructions, for each code-generation
// variant (run key benchvar), timing only the generated code (enter() in Jit::run). Line per block and variant:
//   BENCHB <variant> eip:insns:code words:warm:cold:code-cold:data-cold:l1i:l1d:l1:l1d-guest
// cycles (medians; a time base tick = 20 cycles): warm back to back; cold after reading 4 MB; code-cold the block's
// code flushed; data-cold everything flushed but the block's code read back; l1i the block's code out of the L1-I
// only; l1d 64 KB read first (twice the L1-D); l1 both; l1d-guest as l1d but the Cpu struct and the JIT context read
// back after (our own state warm: l1d minus l1d-guest is what our state traffic costs). BENCHSUM per variant.
// A block whose trial run touches GPU registers or faults is skipped.
//
// Routines: through every engine (jit/engine_select.h: tier 1, tier 2, each with all natives), the same engines and the
// same checks as tests/ppc/jit_block_check.cpp, for the same guest work (the interpreter's instructions from the entry
// to its return, or to the exit address given): cycles of the whole Jit::run (its empty-run cost removed), warm / L1
// caches emptied / from memory. A BENCHF line per engine; for a native also its body called directly. Every engine's
// end state and the memory the interpreter wrote are compared with the interpreter's first. Flags: 1 registers / FPU /
// SSE differ, 2 stopped elsewhere, 4 memory differs, 8 GPU registers touched or a fault (not timed),
// 16 the instructions charged are not the interpreter's. An engine's time
// counts only with flags 0, tier 2's only with "tier2 unit", a native's only with "refused 0". The run stops after the
// report (its RESULT line is not a speed measurement).
#include "bench/internal.h"
#include "bench/mix_core.h"
#include "bench/mix_schedule.h"
#include "common/ledger.h"
#include "cpu/x86_cpu_eq.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/engine_select.h"
#include "jit/sse_ops.h"
#include "jit/x87_ops.h"
#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {
const uint32_t STK = 1024;  // above esp at capture: return address, arguments, the caller's frame
struct Cap {
    uint32_t eip, exit;  // exit: routines that end at a fixed address (0: they return)
    bool have, fn;
    x86::Cpu cpu;
    uint8_t *stk_host;
    uint8_t stk[STK];
    const char *x87 = nullptr;  // marker x87bench: the operation (no natives to time)
    uint64_t calls = 0;         // marker benchmix: the game's calls counted
};
std::vector<Cap> g_caps;
olive::Machine *g_bm;
Cap *g_hit;
extern bool g_counting;
bool cap_cb(x86::Cpu &c, uint32_t eip)
{
    if (g_counting) {  // marker benchmix: count, let the call run
        for (auto &k : g_caps) k.calls += k.eip == eip;
        return false;
    }
    if (g_hit) return false;
    for (auto &k : g_caps)
        if (k.eip == eip && !k.have) {
            k.cpu = c, k.have = true;
            x86::jit::materialize(k.cpu);  // no pending flag record: the interpreter writes eflags directly
            k.stk_host = c.mem ? c.mem->translate(c.r[4], STK) : nullptr;
            if (k.stk_host) memcpy(k.stk, k.stk_host, STK);
            g_hit = &k;
            g_bm->stopped = true;  // run_until returns; the replays run now
            return true;
        }
    return false;
}
inline uint32_t tb()
{
    uint32_t t;
    __asm__ volatile("mftb %0" : "=r"(t));
    return t;
}
uint8_t *g_thrash;
void thrash()
{
    uint32_t a = 0;
    for (uint32_t k = 0; k < (4u << 20); k += 32) a += *(volatile uint32_t *)(g_thrash + k);
    (void)a;
}
uint8_t g_l1buf[64 << 10] __attribute__((aligned(32)));
void l1d_out()
{
    uint32_t a = 0;
    for (uint32_t q = 0; q < sizeof g_l1buf; q += 32) a += *(volatile const uint32_t *)(g_l1buf + q);
    (void)a;
}
void touch(const void *p, uint32_t n)
{
    uint32_t a = 0;
    for (uint32_t q = 0; q < n; q += 32) a += *(volatile const uint8_t *)((const uint8_t *)p + q);
    (void)a;
}
void icbi_range(const uint8_t *p, uint32_t n)
{
    for (uint32_t q = 0; q < n; q += 32) __asm__ volatile("icbi 0,%0" : : "r"(p + q) : "memory");
    __asm__ volatile("sync\n\tisync" : : : "memory");
}
uint32_t median(std::vector<uint32_t> &v)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// the guest RAM a replay writes, with the bytes it had at the capture (32-byte granules)
struct Gran {
    uint32_t g;
    uint8_t d[32];
};
std::vector<Gran> *g_wlog;
uint8_t *g_ram;
void wlog(void *, uint32_t off, uint32_t len)  // the code-watch hook: called before the store
{
    for (uint32_t q = off >> 5; q <= (off + len - 1) >> 5 && q < (olive::RAM_SIZE >> 5); q++) {
        Gran x;
        x.g = q;
        memcpy(x.d, g_ram + q * 32, 32);
        g_wlog->push_back(x);
    }
}
struct WriteSet {
    std::vector<Gran> v;  // the bytes before
    std::vector<Gran> after;  // the same granules when the interpreter finished
    const Cap *cap = nullptr;
    bool as_after() const
    {
        for (const Gran &x : after)
            if (memcmp(g_ram + x.g * 32, x.d, 32)) return false;
        return true;
    }
    void put_back() const
    {
        if (cap && cap->stk_host) memcpy(cap->stk_host, cap->stk, STK);
        for (const Gran &x : v) memcpy(g_ram + x.g * 32, x.d, 32);
    }
};
// the interpreter from the capture, writes logged: `count` instructions, or (count 0) to the routine's return / exit.
// Memory is put back afterwards (it is the capture's again). Returns the instructions run (0: did not get there).
uint32_t learn(olive::Machine &m, const Cap &cap, uint32_t count, WriteSet &ws, x86::Cpu &end)
{
    x86::Memory &mm = m.mem;
    uint8_t *const cb0 = mm.code_base, *const cp0 = mm.code_pages;
    const uint32_t cs0 = mm.code_size;
    void (*const cw0)(void *, uint32_t, uint32_t) = mm.code_write;
    void *const cx0 = mm.code_ctx;
    static uint8_t allpages[olive::RAM_SIZE >> 12];
    memset(allpages, 1, sizeof allpages);
    std::vector<Gran> log;
    g_wlog = &log, g_ram = m.ram_host();
    mm.code_base = g_ram, mm.code_size = olive::RAM_SIZE, mm.code_pages = allpages, mm.code_write = wlog, mm.code_ctx = nullptr;
    ws.cap = &cap;
    if (cap.stk_host) memcpy(cap.stk_host, cap.stk, STK);
    x86::Cpu ci = cap.cpu;
    const uint32_t esp0 = cap.cpu.r[4];
    uint32_t n = 0;
    bool done = false;
    while (n < 2000000 && ci.fault == x86::Fault::None) {
        if (count) { if (n == count) { done = true; break; } }
        else if (n && (cap.exit ? ci.eip == cap.exit : ci.r[4] > esp0)) { done = true; break; }
        x86::step(ci), n++;
    }
    mm.code_base = cb0, mm.code_size = cs0, mm.code_pages = cp0, mm.code_write = cw0, mm.code_ctx = cx0;
    g_wlog = nullptr;
    std::stable_sort(log.begin(), log.end(), [](const Gran &a, const Gran &b) { return a.g < b.g; });
    ws.v.clear();
    for (const Gran &x : log)
        if (ws.v.empty() || ws.v.back().g != x.g) ws.v.push_back(x);  // the first logged = the capture's bytes
    ws.after = ws.v;
    for (Gran &x : ws.after) memcpy(x.d, g_ram + x.g * 32, 32);
    ws.put_back();
    end = ci;
    return done && ci.fault == x86::Fault::None ? n : 0;
}

struct Variant {
    const char *name;
    void (*set)(x86::jit::Jit &j, bool on);
};
const Variant g_variants[] = {
    {"base", [](x86::jit::Jit &, bool) {}},
    {"nox87runs", [](x86::jit::Jit &j, bool on) { j.x87_runs = !on; }},
};
const unsigned NV = sizeof g_variants / sizeof g_variants[0];
struct VarSum {
    uint64_t warm = 0, cold = 0, ins = 0;
    unsigned done = 0, skipped = 0;
};
VarSum g_vs[NV];
uint32_t g_over;

void block_replay(olive::Machine &m, Cap &cap, const std::string &vlist)
{
    x86::jit::Jit &j = *m.jit;
    for (unsigned vi = 0; vi < NV; vi++) {
        const Variant &v = g_variants[vi];
        if (vlist.find(v.name) == std::string::npos) continue;
        v.set(j, true);
        j.flush_all();
        x86::Cpu c = cap.cpu;
        uint32_t ex = 0, ni = 0, wd = 0;
        if (!j.bench_compile(c) || !j.block_info(cap.eip, ex, ni, wd) || !ni) { g_vs[vi].skipped++; v.set(j, false); continue; }
        WriteSet ws;
        x86::Cpu end;
        const uint64_t mr0 = m.gpu.mmio_reads, mw0 = m.gpu.mmio_writes;
        if (!learn(m, cap, ni, ws, end) || m.gpu.mmio_reads != mr0 || m.gpu.mmio_writes != mw0) { g_vs[vi].skipped++; v.set(j, false); continue; }
        const uint64_t mr = m.gpu.mmio_reads, mw = m.gpu.mmio_writes;
        c = cap.cpu, ws.put_back();
        j.run(c, ni);
        if (c.fault != x86::Fault::None || m.gpu.mmio_reads != mr || m.gpu.mmio_writes != mw) { g_vs[vi].skipped++; ws.put_back(); v.set(j, false); continue; }
        const uint8_t *code = (const uint8_t *)j.block_code(cap.eip);
        const uint32_t bytes = wd * 4;
        const void *ctxp;
        uint32_t ctxn;
        j.ctx_area(ctxp, ctxn);
        // mode: 0 warm, 1 cold (4 MB read), 2 code-cold, 3 data-cold, 4 l1i, 5 l1d, 6 l1, 7 l1d with our state warm
        auto timed = [&](int mode) {
            c = cap.cpu;
            ws.put_back();
            switch (mode) {
            case 1: thrash(); break;
            case 2:
                for (uint32_t q = 0; q < bytes; q += 32) __asm__ volatile("dcbf 0,%0\n\ticbi 0,%0" : : "r"(code + q) : "memory");
                __asm__ volatile("sync\n\tisync" : : : "memory");
                break;
            case 3: thrash(), touch(code, bytes); break;
            case 4: icbi_range(code, bytes); break;
            case 5: l1d_out(); break;
            case 6: l1d_out(), icbi_range(code, bytes); break;
            case 7: l1d_out(), touch(&c, sizeof c), touch(ctxp, ctxn); break;
            }
            j.bench_ticks = 0;
            j.run(c, ni);
            return (uint32_t)j.bench_ticks;
        };
        j.bench_timing = true;
        uint64_t led0[olive::led::L_N];
        for (int i = 0; i < olive::led::L_N; i++) led0[i] = olive::led::acc[i];
        const uint64_t is0 = j.stats.interp_steps;
        std::vector<uint32_t> w;
        for (int r = 0; r < 300; r++) w.push_back(timed(0));
        if (olive::led::on) {
            olive::led::leave(olive::led::enter(olive::led::cur));
            auto d = [&](int i) { return (unsigned)((olive::led::acc[i] - led0[i]) * 20 / 300); };  // cycles a replay
            using namespace olive::led;
            const unsigned helpers = d(L_H_MEM) + d(L_H_X87) + d(L_H_STR) + d(L_H_INTERP) + d(L_H_NATIVE) + d(L_H_MISC);
            if (helpers > 200 || j.stats.interp_steps != is0)
                WHBLogPrintf("[olive] BENCHD %s %08x: a replay gen %u, h_x87 %u, h_interp %u, h_native %u, h_mem %u, other helpers %u, dispatch %u, interp steps %llu",
                             v.name, cap.eip, d(L_GEN), d(L_H_X87), d(L_H_INTERP), d(L_H_NATIVE), d(L_H_MEM), d(L_H_STR) + d(L_H_MISC),
                             d(L_DISPATCH), (unsigned long long)((j.stats.interp_steps - is0) / 300));
        }
        uint32_t med[8];
        med[0] = median(w) * 20;
        for (int mode = 1; mode < 8; mode++) {
            std::vector<uint32_t> t;
            for (int r = 0; code && r < 30; r++) t.push_back(timed(mode));
            med[mode] = median(t) * 20;
        }
        j.bench_timing = false;
        ws.put_back();
        g_vs[vi].warm += med[0], g_vs[vi].cold += med[1], g_vs[vi].ins += ni, g_vs[vi].done++;
        WHBLogPrintf("[olive] BENCHB %s %08x:%u:%u:%u:%u:%u:%u:%u:%u:%u:%u", v.name, cap.eip, ni, wd, med[0], med[1], med[2], med[3], med[4], med[5],
                     med[6], med[7]);
        v.set(j, false);
    }
}

void fn_replay(olive::Machine &m, Cap &cap)
{
    using namespace x86::jit;
    Jit &j = *m.jit;
    const int exclude = j.native_exclude;
    j.native_exclude = -1;
    const EngineSave all = engine_set(j, Engine::T1N, cap.eip);  // every installed native, whatever the switches
    const int idx = j.native_index(cap.eip);
    engine_restore(j, all);
    const char *name = cap.x87 ? cap.x87 : idx >= 0 ? j.native_desc(idx).name : "-";
    WriteSet ws;
    x86::Cpu end;
    const uint64_t lr0 = m.gpu.mmio_reads, lw0 = m.gpu.mmio_writes;
    const uint32_t n = learn(m, cap, 0, ws, end);
    if (!n || m.gpu.mmio_reads != lr0 || m.gpu.mmio_writes != lw0) {
        WHBLogPrintf("[olive] BENCHF %08x %s: %s (eip %08x esp %08x, entry esp %08x, fault %d)", cap.eip, name,
                     n ? "touches GPU registers, not timed" : "the interpreter did not reach the end", end.eip, end.r[4], cap.cpu.r[4], (int)end.fault);
        j.native_exclude = exclude;
        return;
    }
    materialize(end);
    // ud2 at the return address (or exit) stops every run, so the budget can be large: natives refuse a budget below
    // their longest path. Its cost is part of the empty run taken off the times
    uint8_t *const stop = m.mem.translate(end.eip, 2);
    if (!stop) {
        WHBLogPrintf("[olive] BENCHF %08x %s: no memory at the return address %08x", cap.eip, name, end.eip);
        j.native_exclude = exclude;
        return;
    }
    const uint8_t stop0[2] = {stop[0], stop[1]};
    const uint32_t budget = n + 100000;
    auto stopped = [&](const x86::Cpu &s) { return s.eip == end.eip && s.r[4] == end.r[4] && s.fault == x86::Fault::UD; };
    const uint8_t *nf = idx >= 0 ? (const uint8_t *)((uintptr_t)j.native_fn(idx) & ~31u) : nullptr;
    x86::Cpu c;
    const uint8_t *cb;
    uint32_t cu;
    for (const Engine e : ENGINES) {
        if (cap.x87 && engine_natives(e)) continue;
        stop[0] = 0x0F, stop[1] = 0x0B;
        const EngineSave save = engine_set(j, e, cap.eip);
        uint32_t over;
        {
            std::vector<uint32_t> t;
            for (int r = 0; r < 101; r++) {
                c = end;
                const uint32_t t0 = tb();
                j.run(c, budget);
                t.push_back(tb() - t0);
            }
            over = median(t);
        }
        const UnitStats us(j);
        uint32_t flags = 0, res[3] = {};
        uint64_t calls = 0, refused = 0;
        char why[200] = "";
        for (int run = 0; run < 2; run++) {  // the first compiles; both are checked against the interpreter
            const uint64_t mr = m.gpu.mmio_reads, mw = m.gpu.mmio_writes, c0 = j.stats.native_calls, r0 = j.stats.native_refused;
            c = cap.cpu, ws.put_back();
            const uint64_t ran = j.run(c, budget);
            materialize(c);
            const bool at_stop = stopped(c);
            if (at_stop) c.fault = x86::Fault::None;
            calls = j.stats.native_calls - c0, refused = j.stats.native_refused - r0;
            if (c.fault != x86::Fault::None || m.gpu.mmio_reads != mr || m.gpu.mmio_writes != mw) flags |= 8;
            if (!at_stop) flags |= 2, snprintf(why, sizeof why, "stopped at %08x esp %08x, the interpreter at %08x esp %08x", c.eip, c.r[4], end.eip, end.r[4]);
            else if (ran != n + 1) flags |= 16;
            if (at_stop && !cpu_state_matches(c, end, why, sizeof why)) flags |= 1;
            if (!ws.as_after()) flags |= 4;
        }
        const UnitResult u = engine_unit_result(j, us);
        if (!(flags & 8)) {
            j.code_area(cb, cu);
            auto timed = [&](int mode) {  // 0 warm, 1 L1 emptied, 2 from memory
                c = cap.cpu;
                ws.put_back();
                if (mode) {
                    mode == 1 ? l1d_out() : thrash();
                    icbi_range(cb, cu);
                    if (nf) icbi_range(nf - (128u << 10), 256u << 10);
                }
                const uint32_t t0 = tb();
                j.run(c, budget);
                const uint32_t t = tb() - t0;
                return t > over ? t - over : 0;
            };
            for (int mode = 0; mode < 3; mode++) {
                std::vector<uint32_t> t;
                for (int r = 0; r < (mode ? 30 : 100); r++) t.push_back(timed(mode));
                res[mode] = median(t) * 20;
            }
        }
        static const char *const un[] = {"none", "unit", "leaf", "refused"};
        WHBLogPrintf("[olive] BENCHF %08x %s %s insns %u warm %u l1 %u mem %u tier2 %s natives %u refused %u granules %u flags %u %s", cap.eip, name,
                     engine_name(e), n, res[0], res[1], res[2], un[(int)u], (unsigned)(calls - refused), (unsigned)refused, (unsigned)ws.v.size(), flags,
                     !flags ? "ok" : flags & 3 ? why : "see the flags");
        stop[0] = stop0[0], stop[1] = stop0[1];
        engine_restore(j, save);
    }
    if (idx >= 0) {  // the native's body alone, called directly (no block entry, register sync, h_native or reload)
        auto fn = (uint32_t(*)(x86::Cpu &, uint32_t))j.native_fn(idx);
        uint32_t dres[2] = {}, drefused = 0;
        j.code_area(cb, cu);
        for (int mode = 0; mode < 2; mode++) {
            std::vector<uint32_t> d;
            for (int r = 0; r < (mode ? 30 : 100); r++) {
                c = cap.cpu;
                ws.put_back();
                if (mode) l1d_out(), icbi_range(cb, cu), icbi_range(nf - (128u << 10), 256u << 10);
                const uint32_t t0 = tb();
                const uint32_t got = fn(c, 1u << 20);
                d.push_back(tb() - t0);
                drefused += !got;
            }
            dres[mode] = median(d) * 20;
        }
        WHBLogPrintf("[olive] BENCHF %08x %s body insns %u warm %u l1 %u refused %u", cap.eip, name, n, dres[0], dres[1], drefused);
    }
    ws.put_back();
    j.native_exclude = exclude;
}

// marker x87bench (with blockbench, after its replays): every operation of jit/x87_ops.h and jit/sse_ops.h as a routine
// of its own through tier 1 and tier 2, checked against the interpreter like the captured routines (BENCHF lines, names
// x87:<operation>, sse:<operation>). Code: the XBE header's page in RAM; stack and data: below the captured stack. Both
// are put back.
void op_replay(olive::Machine &m, const x86::Cpu &from)
{
    using namespace x86::jit;
    const uint32_t code = 0x10400, frame = (from.r[4] - 0x1000) & ~31u, data = frame + 0x100;
    uint8_t *const C = m.mem.translate(code, 0x100), *const F = m.mem.translate(frame, STK);
    if (!C || !F) { WHBLogPrint("[olive] BENCH ops: no room"); return; }
    const std::vector<uint8_t> c0(C, C + 0x100), f0(F, F + STK);
    auto w32 = [](uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); };
    auto w64 = [&](uint8_t *p, double d) { uint64_t b; memcpy(&b, &d, 8); w32(p, (uint32_t)b), w32(p + 4, (uint32_t)(b >> 32)); };
    auto wf = [&](uint8_t *p, float f) { uint32_t b; memcpy(&b, &f, 4); w32(p, b); };
    uint8_t *const D = F + 0x100;
    auto replay = [&](const char *set, const char *op) {
        char name[32];
        snprintf(name, sizeof name, "%s:%s", set, op);
        w32(F, code + 0xC0);  // the return address: the stop goes there
        Cap k{};
        k.eip = code, k.have = k.fn = true, k.cpu = from, k.x87 = name;
        k.cpu.eip = code, k.cpu.r[4] = frame, k.cpu.r[3] = data;
        k.cpu.fpu.cw = 0x027F, k.cpu.fpu.sw = 0, k.cpu.fpu.top = 0, k.cpu.fpu.empty = 0xFF;
        k.stk_host = F, memcpy(k.stk, F, STK);
        fn_replay(m, k);
    };
    for (const X87Op &op : X87_OPS) {
        x87_routine(op, C);
        memset(D, 0, X87_DATA);
        w64(D, 1.3717421), w64(D + 8, 0.7312345), wf(D + 0x10, 0.4567891f), wf(D + 0x14, 1.0625123f);
        w32(D + 0x18, 3), D[0x1C] = 3, w64(D + 0x38, 1.0625123456789);
        replay("x87", op.name);
    }
    for (const SseOp &op : SSE_OPS) {
        sse_routine(op, C);
        memset(D, 0, SSE_DATA);
        const float v[8] = {1.3717421f, -0.7312345f, 2.4567891f, 100.0625f, 0.4567891f, 3.1415926f, -1.0625123f, 0.3333333f};
        for (int i = 0; i < 8; i++) wf(D + 4 * i, v[i]);
        replay("sse", op.name);
    }
    memcpy(C, c0.data(), c0.size()), memcpy(F, f0.data(), f0.size());
    m.jit->flush_all();
}

// marker apubench (with blockbench, after its replays): our own audio work on the emulator thread, Apu::frame up to the
// hand-off to the render (voice lists, envelopes, the walk, the sample capture), on a copy of the game's Apu. Each mode
// runs the same 64 frames from the same state three times. Line per mode, cycles a frame (median) and a voice:
//   BENCHA <warm|l1d|mem> frames <n> voices <per frame x 10> cycles <a frame> voice <a voice> jobs <hash>
// The hash covers the jobs handed over and the voice structs: a changed implementation must keep it. Guest memory is
// not put back (the run ends after this).
void apu_replay(olive::Machine &m)
{
    using olive::Apu;
    const uint32_t size = 256 * 0x80;  // the voice structs: 256 x 0x80 bytes at VPVADDR (0x202C)
    uint8_t *vs = m.apu.phys_ptr(m.apu.read(0x202C, 4), size);
    if (!vs) { WHBLogPrint("[olive] BENCHA no voice memory"); return; }
    const std::vector<uint8_t> v0(vs, vs + size);
    static const char *const names[3] = {"warm", "l1d", "mem"};
    for (int mode = 0; mode < 3; mode++) {
        std::vector<uint32_t> t;
        uint32_t hash = 2166136261u;
        uint64_t voices = 0;
        auto add = [&](const void *p, size_t n) {
            for (size_t i = 0; i < n; i++) hash = (hash ^ ((const uint8_t *)p)[i]) * 16777619u;
        };
        for (int rep = 0; rep < 3; rep++) {
            memcpy(vs, v0.data(), size);
            std::vector<Apu::VoiceJob> got;
            std::unique_ptr<Apu> a(new Apu(m.apu));
            a->split = true, a->keep_output = false, a->log = nullptr;
            a->handoff = [&](std::vector<Apu::VoiceJob> &j) { got.swap(j); return true; };
            for (int f = 0; f < 64; f++) {
                if (mode) mode == 1 ? l1d_out() : thrash();
                const uint32_t t0 = tb();
                a->frame();
                t.push_back(tb() - t0);
                voices += got.size();
                for (const Apu::VoiceJob &j : got) {
                    add(&j.v, 4), add(&j.kind, 1), add(&j.nsamp, 1), add(&j.mp_bin, 1), add(&j.cap_used, 2);
                    if (j.kind) add(j.bins, sizeof j.bins), add(j.gain, sizeof j.gain);
                    if (j.kind == 1 && j.gen) add(&j.cbo0, 4), add(&j.frac0, 8), add(&j.step, 8);
                    if (j.kind == 1) add(j.cap, j.cap_used);
                }
            }
            add(vs, size);
        }
        const uint32_t cyc = median(t) * 20, n = (uint32_t)t.size();
        WHBLogPrintf("[olive] BENCHA %s frames %u voices %u cycles %u voice %u jobs %08x", names[mode], (unsigned)n, (unsigned)(voices * 10 / n),
                     (unsigned)cyc, voices ? (unsigned)(cyc * (uint64_t)n / voices) : 0, (unsigned)hash);
        OSSleepTicks(OSMillisecondsToTicks(20));
    }
}

// marker benchmix (with blockbench): the cache-pressure mode. The routines of benchfn.txt are captured as usual (no
// replay each), then counted: for run key mixcount (M guest instructions, default 400) the capture hooks count every
// call the game makes to them. Each routine is learned again on the memory of that moment (the interpreter: its end
// state and writes), a ud2 put at its return address, and every variant of run key mixvar runs the routines in the
// game's proportions (mix_schedule.h, run key mixcalls calls, default 2000) one after another: the code and data of
// the others are what each call finds in the caches, as in the game. Variant tokens: t1 / t2 (no natives), t1g / t2g
// (the game's natives), t1n / t2n (every native); "+m" the address mask on, "+s" marker slowmirror's paths.
// A first pass of the schedule per variant compares every call with the interpreter (registers, stop, instructions,
// memory); a routine that fails in any variant is left out of every timing (a stop inside another listed routine's
// path, a stack window another overwrote). Lines:
//   BENCHM <variant> routines <k> calls <n> insns <guest instructions a pass> mix <cycles a pass> alone <the same calls
//   each timed warm alone> ratio <mix / alone> cpi <mix cycles a guest instruction>
//   BENCHMR <eip> calls <counted> insns <a call> alone <variant:cycles ...> (a line per routine kept)
// Guest memory and the stack windows are put back after; the run then ends (as blockbench).
bool g_counting;
struct MixR {  // a routine of the mix: its learning, stop and per-call check are olive::mix::Mix (bench/mix_core.h,
    Cap *cap;    // PC test: tests/ppc/mixrun_test.cpp), index for index
    uint32_t bad = 0;
    std::vector<uint32_t> alone;  // a variant's warm time alone
};
struct MixVar {
    std::string name;
    bool t2, mask, slow;
    int natives;  // 0 none, 1 the game's, 2 all
};
std::vector<MixVar> mix_vars(const std::string &list)
{
    std::vector<MixVar> v;
    size_t p = 0;
    while (p < list.size()) {
        size_t q = list.find(',', p);
        if (q == std::string::npos) q = list.size();
        const std::string t = list.substr(p, q - p);
        p = q + 1;
        if (t.size() < 2 || t[0] != 't' || (t[1] != '1' && t[1] != '2')) continue;
        MixVar x{t, t[1] == '2', t.find("+m") != std::string::npos, t.find("+s") != std::string::npos, 0};
        if (t.size() > 2 && t[2] == 'g') x.natives = 1;
        if (t.size() > 2 && t[2] == 'n') x.natives = 2;
        v.push_back(x);
    }
    return v;
}
void mix_run(olive::Machine &m, const std::vector<uint32_t> &targets)
{
    using namespace x86::jit;
    Jit &j = *m.jit;
    auto num = [](const char *v, unsigned d) { return v ? (unsigned)strtoul(v, nullptr, 10) : d; };
    // 1. the game's calls
    for (Cap &k : g_caps) k.calls = 0;
    g_counting = true;
    j.bench_targets = targets, j.bench_cap = cap_cb;
    j.flush_all();
    const uint64_t i0 = m.instructions;
    m.run_until(m.instructions + (uint64_t)num(g_run_keys.count("mixcount") ? g_run_keys["mixcount"].c_str() : nullptr, 400) * 1000000u);
    const uint64_t counted = m.instructions - i0;
    g_counting = false;
    j.bench_targets.clear(), j.bench_cap = nullptr;
    j.flush_all();
    // 2. each routine on this memory (bench/mix_core.h); the stack windows as they are now, to put back at the end
    std::vector<std::pair<uint8_t *, std::vector<uint8_t>>> stacks;
    for (Cap &k : g_caps)
        if (k.have && k.stk_host) stacks.push_back({k.stk_host, std::vector<uint8_t>(k.stk_host, k.stk_host + STK)});
    olive::mix::Mix mx;
    std::vector<MixR> rs;
    for (Cap &k : g_caps) {
        if (!k.have || !k.calls) continue;
        olive::mix::Routine rt;
        rt.start = k.cpu, rt.exit = k.exit, rt.ram = m.ram_host(), rt.ram_size = olive::RAM_SIZE, rt.stk_host = k.stk_host;
        memcpy(rt.stk, k.stk, STK);
        const uint64_t mr = m.gpu.mmio_reads, mw = m.gpu.mmio_writes;
        olive::mix::learn(m.mem, rt);
        if (!rt.n || m.gpu.mmio_reads != mr || m.gpu.mmio_writes != mw || !olive::mix::place_stop(m.mem, rt)) {
            WHBLogPrintf("[olive] BENCHMR %08x left out: %s", k.eip, rt.n ? "GPU registers or no return address" : "the interpreter did not reach the end");
            continue;
        }
        mx.rs.push_back(std::move(rt));
        MixR r;
        r.cap = &k;
        rs.push_back(r);
    }
    mx.finish();  // the ud2s in
    const std::vector<MixVar> vars = mix_vars(g_run_keys.count("mixvar") ? g_run_keys["mixvar"] : std::string("t1g,t2g"));
    const bool direct0 = j.fm_direct, inline0 = j.mirror_inline;
    auto set = [&](const MixVar &v) {
        const EngineSave s = engine_set(j, v.t2 ? Engine::T2 : Engine::T1, rs.empty() ? 0 : rs[0].cap->eip);
        if (v.natives == 1) j.native_on = s.native_on, j.native_all = s.native_all;
        if (v.natives == 2) j.native_on = j.native_all = true;
        j.fm_direct = direct0 && !v.mask;
        j.mirror_inline = !v.slow;
        j.flush_all();
        if (v.t2)
            for (MixR &r : rs) j.fu_hot_.insert(r.cap->eip);
        return s;
    };
    // a routine listed n times (n captures of later calls) counts each call n times: each copy weighs calls / n
    std::vector<uint64_t> weight(rs.size());
    for (size_t i = 0; i < rs.size(); i++) {
        uint32_t n = 0;
        for (MixR &q : rs) n += q.cap->eip == rs[i].cap->eip;
        weight[i] = rs[i].cap->calls / (n ? n : 1);
    }
    auto schedule = [&]() {
        std::vector<uint64_t> w;
        for (size_t i = 0; i < rs.size(); i++) w.push_back(rs[i].bad ? 0 : weight[i]);
        return mix_schedule(w, num(g_run_keys.count("mixcalls") ? g_run_keys["mixcalls"].c_str() : nullptr, 2000));
    };
    // 3. every call of a pass checked against the interpreter, per variant
    for (size_t vi = 0; vi < vars.size(); vi++) {
        const EngineSave s = set(vars[vi]);
        for (const uint16_t i : schedule()) {
            MixR &r = rs[i];
            char why[160];
            const bool ok = mx.check(j, i, why, sizeof why);
            if (!ok && !r.bad) WHBLogPrintf("[olive] BENCHMR %08x left out: %s in the mix: %s", r.cap->eip, vars[vi].name.c_str(), why);
            if (!ok) r.bad |= 1u << vi;
        }
        engine_restore(j, s);
    }
    {  // how much of the game's guest work the kept routines are (their calls x instructions a call, callees included)
        uint64_t cov = 0;
        unsigned kept = 0;
        for (size_t i = 0; i < rs.size(); i++)
            if (!rs[i].bad) cov += weight[i] * mx.rs[i].n, kept++;
        WHBLogPrintf("[olive] BENCHM %u of %u routines kept, %.1f percent of the %llu M guest instructions counted (callees counted in each caller)", kept,
                     (unsigned)g_caps.size(), counted ? 100.0 * cov / counted : 0.0, (unsigned long long)(counted / 1000000));
    }
    // 4. timed: a warm-up pass, then 15 passes; each routine alone (warm, 30 runs). A call's time includes the
    // other routines' stops it steps over (steps a pass: the BENCHM line)
    const std::vector<uint16_t> sched = schedule();
    uint64_t insns = 0;
    for (const uint16_t i : sched) insns += mx.rs[i].n;
    for (size_t vi = 0; vi < vars.size() && !sched.empty(); vi++) {
        const EngineSave s = set(vars[vi]);
        std::vector<uint32_t> o;
        for (int k = 0; k < 101; k++) {  // a run that stops at once: the cost taken off each call
            x86::Cpu c = mx.rs[sched[0]].end;
            const uint32_t t0 = tb();
            j.run(c, 100);
            o.push_back(tb() - t0);
        }
        const uint32_t over = median(o);
        uint32_t steps_pass = 0;
        auto call = [&](size_t i) {
            mx.put_back(i);
            x86::Cpu c;
            uint32_t steps;
            const uint32_t t0 = tb();
            mx.run(j, i, c, steps);
            const uint32_t t = tb() - t0;
            steps_pass += steps;
            return t > over ? t - over : 0;
        };
        for (const uint16_t i : sched) call(i);
        std::vector<uint32_t> passes;
        for (int p = 0; p < 15; p++) {
            uint32_t sum = 0;
            steps_pass = 0;
            for (const uint16_t i : sched) sum += call(i);
            passes.push_back(sum);
        }
        const uint64_t mix = (uint64_t)median(passes) * 20;
        uint64_t alone = 0;
        for (size_t i = 0; i < rs.size(); i++) {
            if (rs[i].bad) continue;
            std::vector<uint32_t> t;
            for (int k = 0; k < 30; k++) t.push_back(call(i));
            rs[i].alone.push_back(median(t) * 20);
        }
        for (const uint16_t i : sched) alone += rs[i].alone.back();
        unsigned kept = 0;
        for (MixR &r : rs) kept += !r.bad;
        WHBLogPrintf("[olive] BENCHM %s routines %u calls %u insns %llu mix %llu alone %llu ratio %.3f cpi %.2f steps %u", vars[vi].name.c_str(), kept,
                     (unsigned)sched.size(), (unsigned long long)insns, (unsigned long long)mix, (unsigned long long)alone, alone ? (double)mix / alone : 0.0,
                     insns ? (double)mix / insns : 0.0, steps_pass);
        engine_restore(j, s);
        OSSleepTicks(OSMillisecondsToTicks(20));
    }
    for (size_t i = 0; i < rs.size(); i++) {
        const MixR &r = rs[i];
        if (r.bad) continue;
        char line[400];
        int k = snprintf(line, sizeof line, "[olive] BENCHMR %08x calls %llu (of %llu M instructions) insns %u alone", r.cap->eip, (unsigned long long)weight[i],
                         (unsigned long long)(counted / 1000000), mx.rs[i].n);
        for (size_t vi = 0; vi < r.alone.size() && k < (int)sizeof line - 32; vi++) k += snprintf(line + k, sizeof line - k, " %s:%u", vars[vi].name.c_str(), r.alone[vi]);
        WHBLogPrint(line);
    }
    // 5. the game's memory back
    mx.stops_on(false);
    if (!mx.rs.empty()) mx.put_back(0);
    for (auto &sw : stacks) memcpy(sw.first, sw.second.data(), STK);
    j.fm_direct = direct0, j.mirror_inline = inline0;
    j.flush_all();
}
}  // namespace

void blockbench_run(olive::Machine &m)
{
    x86::jit::Jit &j = *m.jit;
    g_bm = &m;
    std::vector<std::pair<uint32_t, uint32_t>> list, fl;
    auto read_list = [](const char *path, std::vector<std::pair<uint32_t, uint32_t>> &v) {
        if (FILE *f = fopen(path, "r")) {
            char line[64];
            while (fgets(line, sizeof line, f) && v.size() < 256) {
                char *e;
                const uint32_t a = (uint32_t)strtoul(line, &e, 16), x = (uint32_t)strtoul(e, nullptr, 16);
                if (a) v.push_back({a, x});
            }
            fclose(f);
        }
    };
    read_list("/vol/content/bench.txt", list);
    read_list("/vol/content/benchfn.txt", fl);
    WHBLogPrintf("[olive] BENCH %u blocks and %u routines listed, capturing (replays at the capture)", (unsigned)list.size(), (unsigned)fl.size());
    if (!olive::led::on) {  // the BENCHD diagnostics use the ledger (its clock is set by the frontend when marker ledger is on)
        olive::led::clock32 = []() -> uint32_t { uint32_t t; __asm__ volatile("mftb %0" : "=r"(t)); return t; };
        olive::led::self = []() -> void * { return OSGetCurrentThread(); };
        olive::led::owner = OSGetCurrentThread();
        olive::led::t_last = olive::led::clock32();
        olive::led::on = true;
    }
    if (list.empty() && fl.empty()) return;
    g_thrash = (uint8_t *)memalign(64, 4u << 20);
    g_caps.clear();
    g_caps.reserve(list.size() + fl.size());  // (g_hit points into it)
    std::vector<uint32_t> targets;
    for (auto &a : list) g_caps.push_back({a.first, 0, false, false, {}, nullptr, {}}), targets.push_back(a.first);
    for (auto &a : fl) g_caps.push_back({a.first, a.second, false, true, {}, nullptr, {}}), targets.push_back(a.first);
    // Jit::run's own cost (budget 0: in and out), removed from the routine timings
    {
        std::vector<uint32_t> ov;
        x86::Cpu c0 = {};
        c0.mem = &m.mem;
        for (int r = 0; r < 200; r++) {
            x86::Cpu c = c0;
            const uint32_t t0 = tb();
            j.run(c, 0);
            ov.push_back(tb() - t0);
        }
        g_over = median(ov);
    }
    const std::string vlist = g_run_keys.count("benchvar") ? g_run_keys["benchvar"] : std::string("base");
    const unsigned steps = g_run_keys.count("benchcap") ? (unsigned)strtoul(g_run_keys["benchcap"].c_str(), nullptr, 10) : 300;
    const bool overrun = j.overrun, mix = marker("benchmix");
    for (auto &s : g_vs) s = VarSum();
    j.bench_targets = targets;
    j.bench_cap = cap_cb;
    j.flush_all();
    unsigned have = 0, used = 0;
    while (used < steps && have < g_caps.size()) {
        g_hit = nullptr;
        m.run_until(m.instructions + 2000000);
        if (!g_hit) {
            if (m.stopped) break;  // the run ended for its own reasons
            used++;  // a step of 2 M instructions without a capture
            continue;
        }
        m.stopped = false;
        have++;
        // the replays: no capture hooks, exact budgets (no slice overrun), then the game's own state and code back
        j.bench_targets.clear();
        j.bench_cap = nullptr;
        j.overrun = false;
        if (mix) {}  // the mix replays them all at the end
        else if (g_hit->fn) fn_replay(m, *g_hit);
        else block_replay(m, *g_hit, vlist);
        OSSleepTicks(OSMillisecondsToTicks(20));
        j.overrun = overrun;
        j.bench_targets = targets;
        j.bench_cap = cap_cb;
        j.flush_all();
    }
    g_hit = nullptr;
    j.bench_targets.clear();
    j.bench_cap = nullptr;
    if (mix && have) {
        j.overrun = false;
        mix_run(m, targets);
        j.overrun = overrun;
    }
    if (marker("x87bench"))
        for (const Cap &k : g_caps)
            if (k.have) { op_replay(m, k.cpu); break; }
    if (marker("apubench")) apu_replay(m);
    WHBLogPrintf("[olive] BENCH captured %u of %u", have, (unsigned)g_caps.size());
    for (unsigned vi = 0; vi < NV; vi++)
        if (g_vs[vi].done)
            WHBLogPrintf("[olive] BENCHSUM %s: %u blocks timed, %u skipped (GPU registers / faults); per guest instruction warm %.1f, cold %.1f cycles; run() overhead %u cycles",
                         g_variants[vi].name, g_vs[vi].done, g_vs[vi].skipped, (double)g_vs[vi].warm / g_vs[vi].ins, (double)g_vs[vi].cold / g_vs[vi].ins,
                         g_over * 20);
    j.flush_all();
    free(g_thrash);
    m.stopped = true;  // end the run: the report is done
}
