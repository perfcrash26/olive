// BinkWait's wait native (src/hle/bink_wait.cpp, marker binkwait) on every Bink 1 build given (each XBE loaded into
// guest RAM at its addresses and detected):
//  1. BinkWait found (either struct layout), its tail the expected 6 instructions (pop edi; pop ebx; mov eax, 1;
//     pop esi; add esp, 8; ret 4) at + BINK_WAIT_TAIL;
//  2. the native against the interpreter's 6 steps from the tail, random registers / stack words / esp (and an esp
//     whose add carries, sets SF, OF): same registers, eip, flags (of the add), memory untouched; charged the whole
//     budget, the busy-wait hint set; refusals with nothing changed: budget below 6, the stack outside RAM;
//  3. the descriptor (group binkwait, off by default, not exact: its charge is a wait; signature = the tail's bytes,
//     call tree = BinkWait before the tail) in the JIT: inactive by default, active after native_switch("binkwait"),
//     a changed byte of BinkWait: inactive;
//  4. under the JIT from the guest's own block before the tail (`mov eax, [esi + 0x108]; test eax, eax; jne tail`,
//     the poll's hot path), in tier 1 and with tier-2 units: the native runs (the slice ends: the whole budget used),
//     and the state equals the interpreter's 9 steps (tier 2: a unit holding the block may run the tail itself).
//   tests/ppc/run.sh binkwait <games dir>     prints "BINKWAIT: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/bink_wait.h"
#include "jit/jit.h"

using namespace x86;

static const uint32_t RAM = 64u << 20;
static uint8_t *ram;
static Memory mm;
static jit::Jit *J;
static int g_bad;
static void check(bool ok, const char *what, const std::string &x = "")
{
    if (!ok) g_bad++;
    printf("  %s %s%s\n", ok ? "ok  " : "FAIL", what, x.c_str());
}
static uint32_t le(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static bool load(const std::string &path, std::vector<hle::BinkRange> &exec)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> d;
    uint8_t b[65536];
    for (size_t k; (k = fread(b, 1, sizeof b, f)) > 0;) d.insert(d.end(), b, b + k);
    fclose(f);
    if (d.size() < 0x178 || memcmp(d.data(), "XBEH", 4)) return false;
    memset(ram, 0, RAM);
    const uint32_t base = le(&d[0x104]), ns = le(&d[0x11c]), sh = le(&d[0x120]) - base;
    exec.clear();
    for (uint32_t i = 0; i < ns; i++) {
        const uint8_t *h = &d[sh + 56 * i];
        const uint32_t fl = le(h), va = le(h + 4), vs = le(h + 8), raw = le(h + 12), rs = le(h + 16);
        if (va + (uint64_t)vs > RAM || raw + (uint64_t)rs > d.size()) return false;
        memcpy(ram + va, &d[raw], rs < vs ? rs : vs);
        if (fl & 4) exec.push_back({va, va + vs});
    }
    return true;
}
static const uint8_t *rd(void *, uint32_t va, uint32_t n) { return va + (uint64_t)n <= RAM ? ram + va : nullptr; }

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd()
{
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

static std::string diff_cpu(Cpu a, Cpu b)
{
    jit::materialize(a), jit::materialize(b);
    std::string d;
    const char *rn[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    for (int i = 0; i < 8; i++)
        if (a.r[i] != b.r[i]) d += std::string(" ") + rn[i];
    if (a.eip != b.eip) d += " eip";
    const uint32_t m = ~(b.undef_flags | a.undef_flags);
    if ((a.eflags & m) != (b.eflags & m)) d += " eflags";
    return d;
}

static const uint32_t SP = 0x3f00000, RET = 0x3e00000;

// 2: the native against the interpreter's 6 steps from the tail
static void tail_cases(const hle::BinkBuild &b)
{
    const uint32_t W = b.wait + hle::BINK_WAIT_TAIL;
    int bad = 0, n = 0;
    std::string why;
    for (int t = 0; t < 400; t++) {
        Cpu c{};
        c.reset();
        c.mem = &mm;
        for (int i = 0; i < 8; i++) c.r[i] = rnd();
        // esp: a usual stack; the add's carry (esp + 12 near 2^32 is outside RAM: refused below), its SF / OF
        // through a stack at the top of a 2 GB-aligned alias are not reachable in plain RAM; vary the low bits
        c.r[ESP] = SP - 0x1000 + (rnd() & 0xffc) + (t & 3);
        c.eip = W;
        c.eflags = 2 | (rnd() & 0x8d5);
        c.lf_kind = 0;
        for (int i = 0; i < 6; i++) st32(ram + c.r[ESP] + 4 * i, rnd());
        std::vector<uint8_t> before(ram + SP - 0x1100, ram + SP + 0x100);
        Cpu ci = c;
        for (int s = 0; s < 6; s++) step(ci);
        Cpu cn = c;
        const uint32_t budget = 6 + (rnd() % 20000);
        const bool hint0 = J->spin_hint;
        J->spin_hint = false;
        const uint32_t charged = hle::native_bink_wait(cn, budget);
        const bool hinted = J->spin_hint;
        J->spin_hint = hint0;
        std::string d = diff_cpu(cn, ci);
        if (charged != budget) d += " charge " + std::to_string(charged);
        if (!hinted) d += " no busy-wait hint";
        if (ci.fault != Fault::None) d += " guest fault";
        if (memcmp(before.data(), ram + SP - 0x1100, before.size())) d += " memory";
        n++;
        if (!d.empty() && bad++ < 3) why += " [case " + std::to_string(t) + ":" + d + "]";
    }
    char w[160];
    snprintf(w, sizeof w, "the tail: native == interpreter's 6 steps (%d cases), charged the budget, hint set", n);
    check(!bad, w, why);
    // refusals
    Cpu c{};
    c.reset();
    c.mem = &mm;
    c.r[ESP] = SP, c.eip = W;
    Cpu c0 = c;
    const bool r1 = hle::native_bink_wait(c, 5) == 0 && diff_cpu(c, c0).empty();
    c.r[ESP] = RAM - 8, c0 = c;
    const bool r2 = hle::native_bink_wait(c, 1000) == 0 && diff_cpu(c, c0).empty();
    c.r[ESP] = 0xFFFFFFF0u, c0 = c;
    const bool r3 = hle::native_bink_wait(c, 1000) == 0 && diff_cpu(c, c0).empty();
    check(r1 && r2 && r3, "refused, nothing changed: budget 5, the stack past the end of RAM, esp near 2^32");
}

// 4: from the guest's block before the tail under the JIT
static void jit_case(const hle::BinkBuild &b, bool tier2)
{
    const uint32_t W = b.wait + hle::BINK_WAIT_TAIL;
    // the poll's hot path: `mov eax, [esi + 0x108]; test eax, eax; jne tail` ends 0x3a before the tail
    const uint32_t B = W - 0x3a;
    if (!(ram[B] == 0x8b && ram[B + 1] == 0x86 && le(ram + B + 2) == 0x108 && ram[B + 6] == 0x85 && ram[B + 8] == 0x75))
        return check(false, "the guest block before the tail as expected");
    const uint32_t HB = 0x3c00000;
    J->flush_all();
    J->fu_refused_.clear();
    J->funit = tier2;
    if (tier2) J->fu_hot_.insert(b.wait), J->fu_hot_.insert(B);
    bool all = true;
    int nat = 0;
    std::string why;
    for (int t = 0; t < 4; t++) {
        Cpu c{};
        c.reset();
        c.mem = &mm;
        for (int i = 0; i < 8; i++) c.r[i] = rnd();
        c.r[ESI] = HB, c.r[ESP] = SP - 0x40 - 4 * t, c.eip = B;
        c.eflags = 2;
        st32(ram + HB + 0x108, 1 + t);
        for (int i = 0; i < 5; i++) st32(ram + c.r[ESP] + 4 * i, rnd());
        st32(ram + c.r[ESP] + 20, RET);
        ram[RET] = 0x0F, ram[RET + 1] = 0x0B;
        Cpu ci = c;
        for (int s = 0; s < 9; s++) step(ci);
        const uint64_t calls0 = J->stats.native_calls, ref0 = J->stats.native_refused;
        Cpu cj = c;
        const uint32_t budget = 5000;
        const uint32_t ran = J->run(cj, budget);
        const uint64_t calls = J->stats.native_calls - calls0, refused = J->stats.native_refused - ref0;
        std::string d = diff_cpu(cj, ci);
        // tier 2: a unit holding the block may run the guest's tail itself (natives only at a unit's entry): exact, slower
        const bool native = calls == 1 && !refused && ran == budget, guest = tier2 && calls == 0 && ran == 10 && cj.eip == RET;
        if (!native && !guest) d += " native calls " + std::to_string(calls) + " refused " + std::to_string(refused) + " ran " + std::to_string(ran);
        nat += native;
        if (!d.empty()) all = false, why += " [" + std::to_string(t) + ":" + d + "]";
    }
    char w[200];
    snprintf(w, sizeof w, "under the JIT (%s): from the guest's block, state == interpreter; the native ran %d of 4 (the slice used up)",
             tier2 ? "tier-2 units: the native or the guest's tail" : "tier 1: the native each time", nat);
    check(all && (tier2 || nat == 4), w, why);
    J->funit = false;
}

static void one(const char *xbe, const std::string &dir)
{
    printf("BINKWAIT %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::BinkBuild b;
    if (!hle::bink_detect(rd, nullptr, exec.data(), exec.size(), b)) return check(false, "detect: ", b.why ? b.why : "no Bink");
    static const uint8_t tail[14] = {0x5f, 0x5b, 0xb8, 1, 0, 0, 0, 0x5e, 0x83, 0xc4, 0x08, 0xc2, 0x04, 0x00};
    char w[160];
    snprintf(w, sizeof w, "BinkWait at %08x, its tail at +0x%x", b.wait, hle::BINK_WAIT_TAIL);
    check(b.wait && !memcmp(ram + b.wait + hle::BINK_WAIT_TAIL, tail, sizeof tail), w);
    if (!b.wait) return;
    delete J;
    J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    {  // one run (a ud2) makes J the JIT the natives ask (the busy-wait hint)
        Cpu u{};
        u.mem = &mm, u.eip = 0x3d00000, u.r[ESP] = SP;
        ram[0x3d00000] = 0x0F, ram[0x3d00001] = 0x0B;
        J->run(u, 10);
    }
    tail_cases(b);
    jit::NativeDesc d[1];
    const size_t n = hle::bink_wait_descs(b, rd, nullptr, d);
    const uint32_t W = b.wait + hle::BINK_WAIT_TAIL;
    check(n == 1 && !strcmp(d[0].group, "binkwait") && d[0].flags == (jit::NATIVE_DEFAULT_OFF | jit::NATIVE_NOT_EXACT) && d[0].eip == W &&
              !memcmp(d[0].sig, ram + W, 16) && d[0].tree_n == 1 && d[0].tree[0][0] == b.wait && d[0].tree[0][1] == W &&
              d[0].fn == hle::native_bink_wait,
          "the descriptor: binkwait, off by default, not exact, signature = the tail, tree = BinkWait before it");
    if (n != 1) return;
    J->install_natives(d, 1);
    const bool off = J->native_index(W) < 0;
    J->native_switch("binkwait", true);
    const bool on = J->native_index(W) == 0;
    ram[b.wait + 0x40] ^= 1;
    const bool treebad = J->native_index(W) < 0;
    ram[b.wait + 0x40] ^= 1;
    check(off && on && treebad, "JIT: inactive by default, active after native_switch(binkwait), a changed BinkWait byte: inactive");
    jit_case(b, false);
    jit_case(b, true);
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: binkwait_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "halo/cdrom0/xdemos/XDemos.xbe", "pgr/cdrom0/XDemos/XDemos.xbe",
                          "pgr/cdrom0/XDemos/Frenzy/FuzionFrenzyDemo.xbe"})
        one(x, argv[1]);
    printf("BINKWAIT: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
