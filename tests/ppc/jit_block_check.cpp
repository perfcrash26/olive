// Guest routines through every engine and through the interpreter from the same random states, compared bit for bit:
//   jit_block_check <default.xbe> <eip-hex> <args> [cases] [option...]     one routine
//   jit_block_check <default.xbe> @<list> [cases]                          a list: lines "<eip> <args> [option...]", # comments
// args: the routine's stack arguments as a letter string: a letter is a buffer of random floats (BUF + 0x100 k, k its
// position), a digit that number itself, "-" no arguments; e.g. "oab" for stdcall (pOut, pA, pB). The return address
// points at ud2, which stops every run.
// options:
//   engines=t1,t2,t1n,t2n  which engines (jit/engine_select.h; default all): tier 1, tier 2, each with every native of
//                          the title (found by the XBE's title id)
//   expect=unit|leaf|refused  what tier 2 does with the routine (default unit): an IR unit, one basic block (left to
//                          tier 1 by policy), or refused. Anything else fails, so a change of coverage is seen
//   exit=ADDR              the routine ends there (a loop inside a routine) instead of by returning
//   ADDR=VAL               pokes a 32-bit word before each run (hex; or @k[+off]: buffer k's address + off)
//   eax=VAL ... edi=VAL    a register at the entry (as VAL above), instead of a random one
//   x87=N                  N doubles on the x87 stack at the entry (default none)
//   fcw=HEX                the x87 control word at the entry (default 27f: PC 64, RC nearest, exceptions masked)
//   rnd:ADDR:LEN[:MASK[+ADD]]  fills memory (ADDR as VAL) with random words per case, (word & MASK) + ADD (e.g. lookup tables)
// The list line "x87ops" / "sseops" (or it as the eip) stands for one routine per operation of jit/x87_ops.h /
// jit/sse_ops.h on random data; "sseops:NAME" for those whose name starts with NAME.
// Every other case has only plain values (2^-30 .. 2^29), so natives that refuse extreme inputs run too.
// Memory (the XBE's image, the buffers and the stack) starts the same for every engine and is compared whole, and so are
// the instructions charged (a native's count included: guest timing follows it). A row per
// engine, then BLOCKCHECK <n> routines: PASS / FAIL. A native routine whose native never ran in t1n fails.
#include <ctype.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <iterator>
#include <string>
#include <vector>

#include "cpu/x86_cpu.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "cpu/x86_cpu_eq.h"
#include "jit/engine_select.h"
#include "jit/jit.h"
#include "jit/sse_ops.h"
#include "jit/x87_ops.h"
#include "titles/title.h"

using x86::jit::Engine;
using x86::jit::UnitResult;

static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static void st32le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }
static uint32_t rng;
static uint32_t rnd() { rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5; return rng; }
static uint32_t rfloat(bool plain)  // plain values, or also zero / -0 / denormal / tiny / huge
{
    const uint32_t s = (rnd() & 1) << 31, m = rnd() & 0x7FFFFF, kind = rnd() % 12;
    if (!plain) switch (kind) {
    case 0: return s;
    case 1: return s | m;                     // denormal
    case 2: return s | ((rnd() % 20 + 1) << 23) | m;
    case 3: return s | ((rnd() % 20 + 230) << 23) | m;
    }
    return s | ((rnd() % 60 + 97) << 23) | m;
}

static const uint32_t RAM = 64u << 20, STOP = 0x03ff0000, SP = 0x03fe0000, BUF = 0x03f00000;
static const uint32_t TOP0 = BUF, TOP1 = STOP + 16;  // buffers, stack, the stop
static const size_t JOBS = 8;
static const uint32_t STEPS = 200000;                // instructions at most (interpreter steps, JIT budget)
static uint8_t ram[(64u << 20) + 64];
static uint32_t g_image;                             // the XBE's image ends here
static std::vector<uint8_t> g_xbe_image;             // [0, g_image) as loaded
static x86::Memory mem;
static x86::jit::Jit jit;

static const char *const REGS[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
static const char *result_name(UnitResult r)
{
    return r == UnitResult::UNIT ? "unit" : r == UnitResult::LEAF ? "leaf" : r == UnitResult::REFUSED ? "refused" : "none";
}

struct Word { uint32_t a, v, mask = ~0u, add = 0; };
struct Spec {
    uint32_t eip;
    std::string args;
    std::vector<Word> pokes, fills, regs;
    std::vector<Engine> engines{std::begin(x86::jit::ENGINES), std::end(x86::jit::ENGINES)};
    UnitResult expect = UnitResult::UNIT;
    int x87 = 0;
    uint16_t fcw = 0x027F;  // the x87 control word at the entry
    uint32_t exit = 0;  // 0: returns to STOP
    std::string name;   // x87ops: the operation
};

static uint32_t value(const char *s)
{
    if (*s != '@') return (uint32_t)strtoul(s, nullptr, 16);
    char *e;
    uint32_t v = BUF + 0x100 * (uint32_t)strtoul(s + 1, &e, 10);
    if (*e == '+') v += (uint32_t)strtoul(e + 1, nullptr, 16);
    return v;
}
static bool guest_ok(uint32_t a, uint32_t n) { return a + (uint64_t)n <= g_image || (a >= TOP0 && a + (uint64_t)n <= TOP1); }
static bool option(Spec &sp, const std::string &w)
{
    const size_t eq = w.find('=');
    const std::string key = w.substr(0, eq), val = eq == std::string::npos ? "" : w.substr(eq + 1);
    if (key == "engines") {
        sp.engines.clear();
        for (Engine e : x86::jit::ENGINES)
            if (("," + val + ",").find(std::string(",") + x86::jit::engine_name(e) + ",") != std::string::npos) sp.engines.push_back(e);
        return !sp.engines.empty();
    }
    if (key == "expect") {
        for (UnitResult r : {UnitResult::UNIT, UnitResult::LEAF, UnitResult::REFUSED})
            if (val == result_name(r)) { sp.expect = r; return true; }
        return false;
    }
    if (key == "exit") return sp.exit = value(val.c_str()), sp.exit && sp.exit + 2 <= g_image;
    if (key == "x87") return sp.x87 = atoi(val.c_str()), sp.x87 >= 0 && sp.x87 <= 8;
    if (key == "fcw") return sp.fcw = (uint16_t)strtoul(val.c_str(), nullptr, 16), (sp.fcw & 0x1F7F) == sp.fcw;
    if (!w.compare(0, 4, "rnd:")) {
        char *e = nullptr;
        const size_t c1 = w.find(':', 4), c2 = c1 == std::string::npos ? c1 : w.find(':', c1 + 1);
        if (c1 == std::string::npos) return false;
        const uint32_t a = value(w.substr(4, c1 - 4).c_str()), n = (uint32_t)strtoul(w.c_str() + c1 + 1, nullptr, 16) & ~3u;
        const uint32_t mask = c2 == std::string::npos ? ~0u : (uint32_t)strtoul(w.c_str() + c2 + 1, &e, 16);
        const uint32_t add = e && *e == '+' ? (uint32_t)strtoul(e + 1, nullptr, 16) : 0;
        if (!n || !guest_ok(a, n)) return false;
        sp.fills.push_back({a, n, mask, add});
        return true;
    }
    if (eq == std::string::npos) return false;
    for (uint32_t r = 0; r < 8; r++)
        if (key == REGS[r]) { sp.regs.push_back({r, value(val.c_str())}); return r != 4; }
    const uint32_t a = value(key.c_str());
    if (!a || !guest_ok(a, 4)) return false;
    sp.pokes.push_back({a, value(val.c_str())});
    return true;
}

// the compared state after a run, against the interpreter's; prints the first differences
static int differ(int k, const char *en, const x86::Cpu &cj, const x86::Cpu &ci, const std::vector<uint8_t> &img, const std::vector<uint8_t> &top)
{
    int d = 0;
    auto memory = [&](const uint8_t *want, uint32_t a, uint32_t n) {
        if (!memcmp(ram + a, want, n)) return;
        for (uint32_t i = 0; i < n; i += 4)
            if (memcmp(ram + a + i, want + i, 4) && d++ < 4) printf("case %d %s: [%08x] %08x interp %08x\n", k, en, a + i, le32(ram + a + i), le32(want + i));
    };
    memory(img.data(), 0, (uint32_t)img.size());
    memory(top.data(), TOP0, TOP1 - TOP0);
    char why[200];
    if (!cpu_state_matches(cj, ci, why, sizeof why) && ++d) printf("case %d %s: %s (engine / interp)\n", k, en, why);
    return d;
}

static bool check(const Spec &s, int cases)
{
    rng = 0x2468ace1u;
    const uint32_t stop = s.exit ? s.exit : STOP;
    jit.native_on = jit.native_all = true;
    const bool is_native = jit.native_index(s.eip) >= 0;
    struct Tally { int ran = 0, bad = 0, unit[4] = {}; uint64_t done = 0, refused = 0; };
    std::vector<Tally> tally(s.engines.size());
    int lost = 0;  // cases the interpreter did not finish
    static std::vector<uint8_t> img0, top0(TOP1 - TOP0), img1, top1(TOP1 - TOP0);  // before the run, after the interpreter's
    for (int k = 0; k < cases; k++) {
        const bool plain = k & 1;
        const uint32_t nimg = s.name.empty() || !k ? g_image : 0;  // an operation has no use for the image: its first case only
        if (nimg) img0 = g_xbe_image;
        memset(top0.data(), 0, top0.size());
        for (uint32_t i = 0; i < 0x2000; i += 4) st32le(&top0[i], rfloat(plain));
        top0[STOP - TOP0] = 0x0F, top0[STOP + 1 - TOP0] = 0x0B;  // ud2
        st32le(&top0[SP - TOP0], STOP);
        for (size_t a = 0; a < s.args.size(); a++)
            st32le(&top0[SP + 4 + 4 * a - TOP0], isdigit((unsigned char)s.args[a]) ? (uint32_t)(s.args[a] - '0') : BUF + 0x100 * (uint32_t)a);
        auto put = [&](uint32_t a, uint32_t v) { st32le(a >= TOP0 ? &top0[a - TOP0] : &img0[a], v); };
        for (const Word &f : s.fills)
            for (uint32_t i = 0; i < f.v; i += 4) put(f.a + i, (rnd() & f.mask) + f.add);
        for (const Word &p : s.pokes) put(p.a, p.v);
        if (s.exit) img0[s.exit] = 0x0F, img0[s.exit + 1] = 0x0B;
        x86::Cpu c0;
        memset(&c0, 0, sizeof c0);
        c0.eflags = 2;
        c0.mxcsr = 0x1F80;
        c0.fpu.cw = s.fcw, c0.fpu.empty = 0xFF;
        for (int i = 0; i < 8; i++) c0.r[i] = rnd();
        for (const Word &r : s.regs) c0.r[r.a] = r.v;
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 4; l++) c0.xmm[r][l] = rfloat(plain);
        for (int i = 0; i < 8; i++) c0.fpu.st[i].sig = (uint64_t)rnd() << 32 | rnd(), c0.fpu.st[i].se = (uint16_t)rnd();
        c0.fpu.top = (uint8_t)((8 - s.x87) & 7);
        for (int i = 0; i < s.x87; i++) {  // 2^-20 .. 2^19, 53-bit
            x86::F80 &f = c0.fpu.st[(c0.fpu.top + i) & 7];
            f.sig = ((uint64_t)1 << 63 | f.sig) & ~(uint64_t)0x7FF, f.se = (uint16_t)((f.se & 0x8000) | (16383 - 20 + rnd() % 40));
            c0.fpu.empty &= (uint8_t)~(1u << ((c0.fpu.top + i) & 7));
        }
        c0.r[4] = SP;
        c0.eip = s.eip;
        c0.mem = &mem;
        auto setup = [&]() { memcpy(ram, img0.data(), nimg), memcpy(ram + TOP0, top0.data(), top0.size()); };
        setup();
        x86::Cpu ci = c0;  // the interpreter: the reference
        uint32_t steps = 0;
        for (; steps < STEPS && ci.eip != stop && ci.fault == x86::Fault::None; steps++) x86::step(ci);
        x86::jit::materialize(ci);
        if (ci.eip != stop) { if (lost++ < 5) printf("case %d: the interpreter did not reach the stop (eip %08x)\n", k, ci.eip); continue; }
        img1.assign(ram, ram + nimg), memcpy(top1.data(), ram + TOP0, top1.size());
        for (size_t ei = 0; ei < s.engines.size(); ei++) {
            const Engine e = s.engines[ei];
            Tally &t = tally[ei];
            setup();
            const x86::jit::EngineSave save = x86::jit::engine_set(jit, e, s.eip);
            const x86::jit::UnitStats us(jit);
            const uint64_t calls0 = jit.stats.native_calls, ref0 = jit.stats.native_refused;
            x86::Cpu cj = c0;
            const uint64_t charged = jit.run(cj, STEPS);
            x86::jit::materialize(cj);
            const uint64_t ref = jit.stats.native_refused - ref0;
            t.done += jit.stats.native_calls - calls0 - ref, t.refused += ref;
            t.unit[(int)x86::jit::engine_unit_result(jit, us)]++;
            if (cj.eip != stop) {
                if (t.bad++ < 5) printf("case %d %s: did not reach the stop (eip %08x)\n", k, x86::jit::engine_name(e), cj.eip);
            } else {
                t.ran++;
                cj.fault = x86::Fault::None;  // the stop's ud2
                int d = differ(k, x86::jit::engine_name(e), cj, ci, img1, top1);
                if (charged != steps + 1 && ++d)  // (the stop's ud2 is charged too)
                    printf("case %d %s: charged %llu instructions, interp %u\n", k, x86::jit::engine_name(e), (unsigned long long)charged - 1, steps);
                t.bad += d != 0;
            }
            x86::jit::engine_restore(jit, save);
        }
    }
    bool ok = !lost;
    if (lost) printf("BLOCKCHECK %08x: the interpreter did not finish %d of %d cases\n", s.eip, lost, cases);
    for (size_t ei = 0; ei < s.engines.size(); ei++) {
        const Engine e = s.engines[ei];
        const Tally &t = tally[ei];
        bool good = !t.bad && t.ran == cases - lost && t.ran;
        printf("BLOCKCHECK %08x%s%s %-3s: %d cases ran, %d differ", s.eip, s.name.empty() ? "" : " ", s.name.c_str(), x86::jit::engine_name(e), t.ran, t.bad);
        if (x86::jit::engine_tier2(e) && !(is_native && x86::jit::engine_natives(e))) {  // (a native entry is never a unit)
            for (int r = 0; r < 4; r++)
                if (t.unit[r]) printf(", %s %d", result_name((UnitResult)r), t.unit[r]);
            const bool as_expected = t.unit[(int)s.expect] == cases - lost;
            if (!as_expected) printf(" (expected %s)", result_name(s.expect));
            good &= as_expected;
        }
        if (x86::jit::engine_natives(e)) {
            printf(", natives ran %llu, refused %llu", (unsigned long long)t.done, (unsigned long long)t.refused);
            if (is_native && !t.done) printf(" (never ran)"), good = false;
        }
        printf("%s\n", good ? "" : "  FAIL");
        ok &= good;
    }
    return ok;
}

static bool parse(Spec &s, const std::vector<std::string> &w, size_t opts)
{
    s.eip = (uint32_t)strtoul(w[0].c_str(), nullptr, 16);
    s.args = w[1] == "-" ? "" : w[1];
    for (size_t i = opts; i < w.size(); i++)
        if (!option(s, w[i])) { printf("BLOCKCHECK %08x: bad option %s\n", s.eip, w[i].c_str()); return false; }
    return s.eip != 0;
}

// an operation of jit/x87_ops.h or jit/sse_ops.h as a routine: the code at @200 (poked), the data at @0 (random floats,
// so also random integers)
static void add_op(std::vector<Spec> &specs, const char *name, const uint8_t *code, uint32_t len)
{
    Spec s;
    s.name = name, s.eip = value("@200"), s.engines = {Engine::T1, Engine::T2};
    s.regs.push_back({3, BUF});  // ebx
    for (uint32_t i = 0; i < len; i += 4) s.pokes.push_back({s.eip + i, le32(code + i)});
    specs.push_back(s);
}
// "x87ops" / "sseops": every operation; "sseops:NAME" those whose name starts with NAME; false: not such a word
static bool add_ops(std::vector<Spec> &specs, const std::string &w)
{
    const std::string kind = w.substr(0, w.find(':')), only = w.size() > kind.size() ? w.substr(kind.size() + 1) : "";
    uint8_t code[256] = {};
    if (kind == "x87ops") {
        for (const x86::jit::X87Op &op : x86::jit::X87_OPS)
            if (!strncmp(op.name, only.c_str(), only.size())) add_op(specs, op.name, code, x86::jit::x87_routine(op, code));
    } else if (kind == "sseops") {
        for (const x86::jit::SseOp &op : x86::jit::SSE_OPS)
            if (!strncmp(op.name, only.c_str(), only.size())) add_op(specs, op.name, code, x86::jit::sse_routine(op, code));
    } else return false;
    return true;
}

// a crash: the PowerPC state, and where the JIT's code area is
static void on_crash(int sig, siginfo_t *si, void *uc)
{
    const ucontext_t *u = (const ucontext_t *)uc;
    const auto *g = u->uc_mcontext.uc_regs->gregs;
    fprintf(stderr, "CRASH signal %d at address %p, pc %08lx lr %08lx ctr %08lx\n", sig, si->si_addr, (unsigned long)g[32], (unsigned long)g[36], (unsigned long)g[35]);
    for (int i = 0; i < 32; i++) fprintf(stderr, "r%-2d %08lx%s", i, (unsigned long)g[i], i % 8 == 7 ? "\n" : " ");
    const uint32_t *pc = (const uint32_t *)g[32];
    if (si->si_addr != (void *)pc) for (int i = -12; i <= 4; i++) fprintf(stderr, "%08x ", pc[i]);
    fprintf(stderr, "\n");
    _exit(139);
}

int main(int argc, char **argv)
{
    struct sigaction crash;
    memset(&crash, 0, sizeof crash), crash.sa_sigaction = on_crash, crash.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &crash, nullptr), sigaction(SIGILL, &crash, nullptr), sigaction(SIGBUS, &crash, nullptr);
    if (argc < 3 || (argv[2][0] != '@' && argc < 4)) { fprintf(stderr, "usage: jit_block_check default.xbe eip args [cases] [option...] | default.xbe @list [cases]\n"); return 2; }
    setvbuf(stdout, nullptr, _IOLBF, 0);  // (a crash keeps what ran before it)
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> x;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) x.insert(x.end(), buf, buf + n);
    fclose(f);
    if (x.size() < 0x200) { fprintf(stderr, "%s: not an XBE\n", argv[1]); return 2; }
    const uint32_t base = le32(&x[0x104]), nsec = le32(&x[0x11C]), sec = le32(&x[0x120]), cert = le32(&x[0x118]) - base;
    for (uint32_t i = 0; i < nsec; i++) {
        const uint8_t *h = &x[sec - base + i * 0x38];
        const uint32_t va = le32(h + 4), vsize = le32(h + 8), raw = le32(h + 12), rsize = le32(h + 16);
        if (va + (uint64_t)rsize > BUF || va + (uint64_t)vsize > BUF || raw + (uint64_t)rsize > x.size()) continue;
        memcpy(ram + va, &x[raw], rsize);
        g_image = std::max(g_image, va + std::max(vsize, rsize));
    }
    g_image = (g_image + 31) & ~31u;
    g_xbe_image.assign(ram, ram + g_image);
    mem.map(0, RAM, ram);
    mem.map(0x80000000u, RAM, ram);
    std::vector<Spec> specs;
    int cases = 2000;
    bool ok = true;
    if (argv[2][0] == '@') {
        if (argc > 3) cases = atoi(argv[3]);
        FILE *l = fopen(argv[2] + 1, "r");
        if (!l) { perror(argv[2] + 1); return 2; }
        char line[1024];
        while (fgets(line, sizeof line, l)) {
            std::vector<std::string> w;
            for (char *t = strtok(line, " \t\r\n"); t && *t != '#'; t = strtok(nullptr, " \t\r\n")) w.push_back(t);
            if (w.empty()) continue;
            if (add_ops(specs, w[0])) continue;
            Spec s;
            if (w.size() < 2 || !parse(s, w, 2)) { ok = false; continue; }
            specs.push_back(s);
        }
        fclose(l);
    } else {
        std::vector<std::string> w(argv + 2, argv + argc);
        if (w.size() > 2) cases = atoi(w[2].c_str());
        Spec s;
        if (add_ops(specs, w[0])) {}
        else if (!parse(s, w, 3)) return 2;
        else specs.push_back(s);
    }
    // a list runs in JOBS processes (each with its own copy of the memory and its own JIT), every JOBS-th routine each
    const size_t jobs = std::min<size_t>(JOBS, specs.size());
    size_t job = 0, failed = 0;
    std::vector<pid_t> pids;
    fflush(stdout);
    for (; job + 1 < jobs; job++) {
        const pid_t pid = fork();
        if (pid < 0) { perror("fork"); return 2; }
        if (!pid) break;
        pids.push_back(pid);
    }
    const bool child = job + 1 < jobs;
    if (!jit.init(mem, ram, 0, RAM, 8u << 20)) { fprintf(stderr, "jit init failed\n"); return 2; }
    jit.x87_runs = true;
    jit.overrun = true;
    const uint32_t title_id = cert + 12 <= x.size() ? le32(&x[cert + 8]) : 0;
    const olive::titles::TitleProfile *title = olive::titles::find_title(title_id);
    if (title) jit.install_natives(title->natives, title->natives_n);

    if (!child) printf("BLOCKCHECK title %08x, %zu natives, image to %08x, %d cases\n", title_id, jit.native_count(), g_image, cases);
    for (size_t i = job; i < specs.size(); i += jobs) failed += !check(specs[i], cases);
    if (child) { fflush(stdout); _exit(failed ? 1 : 0); }
    for (pid_t pid : pids) {  // (a child that crashed counts as a failure too)
        int st = 0;
        if (waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st)) failed++;
    }
    ok &= !failed && !specs.empty() && cases > 1;
    printf("BLOCKCHECK %zu routines, %zu failed: %s\n", specs.size(), failed, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
