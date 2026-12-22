// The cache-pressure mode's core (marker benchmix, bench/blocks.cpp), with no console dependency so the PC tests run
// it (tests/ppc/mixrun_test.cpp): a routine learned on the interpreter from a captured state (its end state, the guest
// RAM it writes before / after, the stack window above esp), a ud2 put at its stop, and one call of it through the
// JIT checked against what the interpreter did. The timing stays in blocks.cpp (the console's time base).
#pragma once
#include <string.h>

#include <algorithm>
#include <vector>

#include "cpu/x86_cpu_eq.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/jit.h"

namespace olive {
namespace mix {

constexpr uint32_t STK = 1024;  // above esp at capture: return address, arguments, the caller's frame

struct Gran {  // 32 guest bytes at granule g
    uint32_t g;
    uint8_t d[32];
};

struct Routine {
    x86::Cpu start;                 // the captured state at the entry
    uint32_t exit = 0;              // 0: it ends at its return (esp above the entry's), else at this address
    uint8_t *ram = nullptr;         // guest RAM (host), ram_size bytes
    uint32_t ram_size = 0;
    uint8_t *stk_host = nullptr;    // the stack window (host), STK bytes from start esp
    uint8_t stk[STK];               // its bytes at the capture
    std::vector<Gran> before, after;  // the RAM the routine writes: at the capture, when the interpreter finished
    x86::Cpu end;
    uint32_t n = 0;                 // guest instructions a call (0: not learned)
    uint8_t *stop = nullptr, stop0[2] = {};

    // the capture's memory: the stack window and the written granules (before every call)
    void put_back() const
    {
        if (stk_host) memcpy(stk_host, stk, STK);
        for (const Gran &x : before) memcpy(ram + x.g * 32, x.d, 32);
    }
    bool as_after() const
    {
        for (const Gran &x : after)
            if (memcmp(ram + x.g * 32, x.d, 32)) return false;
        return true;
    }
};

// takes the capture: the state (flags folded in) and the stack window
inline void capture(Routine &r, const x86::Cpu &c, uint8_t *ram, uint32_t ram_size, uint32_t exit)
{
    r.start = c, r.exit = exit, r.ram = ram, r.ram_size = ram_size;
    x86::jit::materialize(r.start);  // no pending flag record: the interpreter writes eflags directly
    r.stk_host = c.mem ? c.mem->translate(c.r[4], STK) : nullptr;
    if (r.stk_host) memcpy(r.stk, r.stk_host, STK);
}

namespace detail {
struct Log {
    std::vector<Gran> *v;
    const uint8_t *ram;
    uint32_t size;
};
inline void wlog(void *ctx, uint32_t off, uint32_t len)  // the code-watch hook: called before the store
{
    Log &l = *(Log *)ctx;
    for (uint32_t q = off >> 5; q <= (off + len - 1) >> 5 && q < (l.size >> 5); q++) {
        Gran x;
        x.g = q;
        memcpy(x.d, l.ram + q * 32, 32);
        l.v->push_back(x);
    }
}
}  // namespace detail

// the interpreter from the capture, writes logged: `count` instructions, or (count 0) to the routine's return / exit.
// Memory is put back afterwards (it is the capture's again). Sets before / after / end; returns the instructions run
// (0: did not get there)
inline uint32_t learn(x86::Memory &mm, Routine &r, uint32_t count = 0)
{
    uint8_t *const cb0 = mm.code_base, *const cp0 = mm.code_pages;
    const uint32_t cs0 = mm.code_size;
    void (*const cw0)(void *, uint32_t, uint32_t) = mm.code_write;
    void *const cx0 = mm.code_ctx;
    std::vector<uint8_t> allpages((r.ram_size >> 12) + 1, 1);
    std::vector<Gran> log;
    detail::Log l{&log, r.ram, r.ram_size};
    mm.code_base = r.ram, mm.code_size = r.ram_size, mm.code_pages = allpages.data(), mm.code_write = detail::wlog, mm.code_ctx = &l;
    if (r.stk_host) memcpy(r.stk_host, r.stk, STK);
    x86::Cpu ci = r.start;
    const uint32_t esp0 = r.start.r[4];
    uint32_t n = 0;
    bool done = false;
    while (n < 2000000 && ci.fault == x86::Fault::None) {
        if (count) { if (n == count) { done = true; break; } }
        else if (n && (r.exit ? ci.eip == r.exit : ci.r[4] > esp0)) { done = true; break; }
        x86::step(ci), n++;
    }
    mm.code_base = cb0, mm.code_size = cs0, mm.code_pages = cp0, mm.code_write = cw0, mm.code_ctx = cx0;
    std::stable_sort(log.begin(), log.end(), [](const Gran &a, const Gran &b) { return a.g < b.g; });
    r.before.clear();
    for (const Gran &x : log)
        if (r.before.empty() || r.before.back().g != x.g) r.before.push_back(x);  // the first logged = the capture's bytes
    r.after = r.before;
    for (Gran &x : r.after) memcpy(x.d, r.ram + x.g * 32, 32);
    r.put_back();
    r.end = ci;
    x86::jit::materialize(r.end);
    r.n = done && ci.fault == x86::Fault::None ? n : 0;
    return r.n;
}

// a learned routine's stop (where the interpreter ended) and its original bytes (Mix::finish puts the ud2s in)
inline bool place_stop(x86::Memory &mm, Routine &r)
{
    if (!r.n || !(r.stop = mm.translate(r.end.eip, 2))) return false;
    r.stop0[0] = r.stop[0], r.stop0[1] = r.stop[1];
    return true;
}

// the routines of one mix, learned on the same memory. Before each call every routine's written RAM is put back to
// that memory (a routine may read what another one writes), then the caller's own written RAM as its learning saw it
// (stack windows captured at other times differ: a granule the caller writes in part keeps its other bytes), then
// the caller's stack window. A call ends at its own
// stop (its end eip and esp); another routine's stop on its path (a listed routine it calls) is stepped over: the
// original bytes back, that instruction on the interpreter, the ud2 again
struct Mix {
    std::vector<Routine> rs;
    std::vector<Gran> base;  // every written granule as the learning found it
    struct Stop { uint32_t eip; uint8_t *host, orig[2]; };
    std::vector<Stop> stops;
    // tests: planted bugs (only the caller's RAM put back; no stepping over; the shared RAM without the caller's own)
    bool own_only = false, no_step = false, base_only = false;

    // after learn / place_stop of every routine: the base and the stop table; the ud2s go in
    void finish()
    {
        base.clear(), stops.clear();
        for (const Routine &r : rs)
            if (r.n) base.insert(base.end(), r.before.begin(), r.before.end());
        std::stable_sort(base.begin(), base.end(), [](const Gran &a, const Gran &b) { return a.g < b.g; });
        base.erase(std::unique(base.begin(), base.end(), [](const Gran &a, const Gran &b) { return a.g == b.g; }), base.end());
        for (const Routine &r : rs) {
            if (!r.stop) continue;
            bool have = false;
            for (const Stop &x : stops) have |= x.eip == r.end.eip;
            if (!have) stops.push_back({r.end.eip, r.stop, {r.stop0[0], r.stop0[1]}});
        }
        stops_on(true);
    }
    void stops_on(bool on)
    {
        for (Stop &x : stops) x.host[0] = on ? 0x0F : x.orig[0], x.host[1] = on ? 0x0B : x.orig[1];
    }
    void put_back(size_t i) const
    {
        const Routine &r = rs[i];
        if (own_only) { r.put_back(); return; }
        for (const Gran &x : base) memcpy(r.ram + x.g * 32, x.d, 32);
        if (!base_only) r.put_back();  // its own granules, then its stack window
    }
    // the call from its capture (memory as put_back left it) to its own stop; instructions run (the ud2 counted, as
    // each stepped stop stands for its instruction); steps: the stops of other routines stepped over
    uint64_t run(x86::jit::Jit &j, size_t i, x86::Cpu &c, uint32_t &steps) const
    {
        const Routine &r = rs[i];
        c = r.start, steps = 0;
        uint64_t ran = 0;
        for (;;) {
            ran += j.run(c, r.n + 100000);
            x86::jit::materialize(c);
            if (c.fault != x86::Fault::UD || (c.eip == r.end.eip && c.r[4] == r.end.r[4]) || no_step || steps > 100000) return ran;
            const Stop *s = nullptr;
            for (const Stop &x : stops) if (x.eip == c.eip) s = &x;
            if (!s) return ran;
            // the stopped instruction, and the next one too while it starts inside the ud2's two bytes (a one-byte
            // instruction at the stop); the JIT counted the ud2 as the first
            s->host[0] = s->orig[0], s->host[1] = s->orig[1];
            c.fault = x86::Fault::None;
            x86::step(c);
            while (c.fault == x86::Fault::None && c.eip == s->eip + 1) x86::step(c), ran++;
            s->host[0] = 0x0F, s->host[1] = 0x0B;
            steps++;
            if (c.fault != x86::Fault::None) return ran;
        }
    }
    // one call checked against the interpreter: its own stop after exactly the learned instructions, the
    // interpreter's state and RAM. why: the first difference
    bool check(x86::jit::Jit &j, size_t i, char *why, size_t wn) const
    {
        const Routine &r = rs[i];
        put_back(i);
        x86::Cpu c;
        uint32_t steps;
        const uint64_t ran = run(j, i, c, steps);
        if (c.eip != r.end.eip || c.r[4] != r.end.r[4] || c.fault != x86::Fault::UD)
            return snprintf(why, wn, "stopped at %08x esp %08x fault %d, want %08x", c.eip, c.r[4], (int)c.fault, r.end.eip), false;
        if (ran != r.n + 1) return snprintf(why, wn, "%llu instructions, want %u", (unsigned long long)ran, r.n + 1), false;  // + the ud2
        c.fault = x86::Fault::None;
        if (!cpu_state_matches(c, r.end, why, wn)) return false;
        if (!r.as_after()) return snprintf(why, wn, "memory differs"), false;
        return true;
    }
};

}  // namespace mix
}  // namespace olive
