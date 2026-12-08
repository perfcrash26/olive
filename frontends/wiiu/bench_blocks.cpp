// I5 isolation harness (measurement plan step 4; content marker blockbench). After the game has run for a while
// (run key benchat=<vblanks after start>, default 120), the guest addresses in the content files bench.txt (blocks)
// and benchfn.txt (native routine entries, optionally "<entry> <exit>" for routines that end at a fixed address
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
// Routines (B spike): run as the JIT's compiled blocks (that native off) and as the native, for the same guest work
// (the interpreter's instructions from the entry to its return, or to the exit address given), warm / L1 caches
// emptied / from memory, cycles of the whole Jit::run (its empty-run cost removed); then the native body called
// directly (no JIT entry / exit). Line:
//   BENCHF <name> eip:insns:exit:jit warm:jit l1:jit mem:native warm:native l1:native mem:flags:granules written:
//          jit end eip:native end eip:body warm:body l1:body refusals
// Flags: 1 the two ways end in different registers, 2 a way stopped elsewhere, 4 the native refused its direct call,
// 8 GPU registers touched or a fault (not timed), 16 the native refused inside the timed run (that way timed the
// compiled code). The run stops after the report (its RESULT line is not a speed measurement).
#include "app.h"
#include "common/ledger.h"
#include "cpu/x86_interp.h"
#include <algorithm>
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
};
std::vector<Cap> g_caps;
olive::Machine *g_bm;
Cap *g_hit;
bool cap_cb(x86::Cpu &c, uint32_t eip)
{
    if (g_hit) return false;
    for (auto &k : g_caps)
        if (k.eip == eip && !k.have) {
            k.cpu = c, k.have = true;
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
    std::vector<Gran> v;
    const Cap *cap = nullptr;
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
    {"nox87block", [](x86::jit::Jit &j, bool on) { j.x87_block = !on; }},
    {"nox87runs", [](x86::jit::Jit &j, bool on) { j.x87_runs = !on; }},
    {"nox87lean", [](x86::jit::Jit &j, bool on) { j.x87_lean = !on; }},
    {"nox87div", [](x86::jit::Jit &j, bool on) { j.x87_div = !on; }},
    {"x87noerr", [](x86::jit::Jit &j, bool on) { j.x87_noerr = on; }},      // measurement only (not exact)
    {"x87fdpdrop", [](x86::jit::Jit &j, bool on) { j.x87_fdp_drop = on; }},  // measurement only (not exact)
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
    x86::jit::Jit &j = *m.jit;
    j.native_all = true, j.native_exclude = -1;  // every installed native, whatever the switches
    const int idx = j.native_index(cap.eip);
    const char *name = idx >= 0 ? j.native_desc(idx).name : "?";
    WriteSet ws;
    x86::Cpu end;
    uint32_t n = 0;
    if (idx < 0) WHBLogPrintf("[olive] BENCHF %08x not a native here", cap.eip);
    else if (!(n = learn(m, cap, 0, ws, end)))
        WHBLogPrintf("[olive] BENCHF %s %08x: the interpreter did not reach the %s (eip %08x esp %08x, entry esp %08x, fault %d)", name, cap.eip,
                     cap.exit ? "exit" : "return", end.eip, end.r[4], cap.cpu.r[4], (int)end.fault);
    if (idx < 0 || !n) {
        j.native_all = false;
        return;
    }
    const uint32_t exit = end.eip;
    uint32_t res[2][3] = {}, flags = 0, regs[2][9] = {};
    const uint8_t *cb;
    uint32_t cu;
    const uint8_t *nf = (const uint8_t *)((uintptr_t)j.native_fn(idx) & ~31u);
    x86::Cpu c;
    for (int way = 0; way < 2; way++) {  // 0: compiled blocks, 1: the native
        j.native_exclude = way ? -1 : idx;
        j.flush_all();
        c = cap.cpu, ws.put_back();
        j.run(c, n);  // compiles (and runs once)
        const uint64_t mr = m.gpu.mmio_reads, mw = m.gpu.mmio_writes;
        c = cap.cpu, ws.put_back();
        const uint64_t ref0 = idx < (int)x86::jit::MAX_NATIVES ? j.stats.native_ref_by[idx] : 0;
        j.run(c, n);
        if (way && idx < (int)x86::jit::MAX_NATIVES && j.stats.native_ref_by[idx] != ref0) flags |= 16;
        if (c.fault != x86::Fault::None || m.gpu.mmio_reads != mr || m.gpu.mmio_writes != mw) { flags |= 8; break; }
        if (c.eip != exit) flags |= 2;
        for (int q = 0; q < 8; q++) regs[way][q] = c.r[q];
        regs[way][8] = c.eip;
        j.code_area(cb, cu);
        auto timed = [&](int mode) {  // 0 warm, 1 L1 emptied, 2 from memory
            c = cap.cpu;
            ws.put_back();
            if (mode) (mode == 1 ? l1d_out() : thrash()), icbi_range(cb, cu), icbi_range(nf - (128u << 10), 256u << 10);
            const uint32_t t0 = tb();
            j.run(c, n);
            const uint32_t t = tb() - t0;
            return t > g_over ? t - g_over : 0;
        };
        std::vector<uint32_t> w, l1, mem;
        for (int r = 0; r < 100; r++) w.push_back(timed(0));
        for (int r = 0; r < 30; r++) l1.push_back(timed(1));
        for (int r = 0; r < 30; r++) mem.push_back(timed(2));
        res[way][0] = median(w) * 20, res[way][1] = median(l1) * 20, res[way][2] = median(mem) * 20;
    }
    if (!(flags & 8) && memcmp(regs[0], regs[1], sizeof regs[0])) flags |= 1;
    // the native's body alone, called directly (no block entry, register sync, h_native or reload)
    uint32_t dres[2] = {}, drefused = 0;
    if (!(flags & 8)) {
        auto fn = (uint32_t(*)(x86::Cpu &, uint32_t))j.native_fn(idx);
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
        if (drefused) flags |= 4;
    }
    ws.put_back();
    WHBLogPrintf("[olive] BENCHF %s %08x:%u:%08x:%u:%u:%u:%u:%u:%u:%u:%u:%08x:%08x:%u:%u:%u", name, cap.eip, n, exit, res[0][0], res[0][1], res[0][2],
                 res[1][0], res[1][1], res[1][2], flags, (unsigned)ws.v.size(), regs[0][8], regs[1][8], dres[0], dres[1], drefused);
    j.native_all = false, j.native_exclude = -1;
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
    WHBLogPrintf("[olive] BENCH %u blocks and %u native routines listed, capturing (replays at the capture)", (unsigned)list.size(), (unsigned)fl.size());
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
    const std::string vlist = g_bat_keys.count("benchvar") ? g_bat_keys["benchvar"] : std::string("base");
    const unsigned steps = g_bat_keys.count("benchcap") ? (unsigned)strtoul(g_bat_keys["benchcap"].c_str(), nullptr, 10) : 300;
    const bool overrun = j.overrun;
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
        if (g_hit->fn) fn_replay(m, *g_hit);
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
