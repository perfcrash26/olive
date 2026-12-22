// The Bink 1 IDCT natives (src/hle/bink_idct.cpp: idct adds to a prediction, idct_put stores) against the x86
// interpreter on each build's own code: every XBE given is loaded into guest RAM at its addresses and detected
// (bink_detect: both IDCTs known whole). Then, for each (put: no prediction, the tables' address not in its code):
//  1. calls from the same state at the entry (return address and 5 arguments on the stack), once through the
//     interpreter to the return and once through the native: the native's charge must equal the interpreter's
//     instructions, and both must leave the same registers, eip, flags, the stack frame below esp (the locals the
//     function leaves), the pixels and every other byte around them. Data: coefficients sparse / all zero / all
//     nonzero / full range / per column mixed, random dequant rows (products that wrap), random predictions; pitches
//     640, 8, 0, 1, -640; the destination over the prediction, the coefficients or the table (the guest's order of
//     reads and writes); the tables' address changed in the code (the native reads it there); a budget of exactly the
//     charge;
//  2. refusals, nothing changed: a budget one short, the coefficients / prediction / table / a destination row over
//     the stack frame, a destination row or the table outside RAM;
//  3. the descriptors (group binkidct, off by default, exact, signature and the rest of the function, idct's without
//     the tables' address) in the JIT: inactive by default, active after native_switch(binkidct), idct still active
//     with another tables' address, inactive with a changed byte elsewhere;
//  4. a guest caller of 24 calls of each with the native on, in one run and in slices of 997 and 4000
//     instructions, against the interpreter: same state, all guest RAM, same instruction count; the native ran.
//   tests/ppc/run.sh binkidct <games dir>     prints "BINKIDCT: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/bink_idct.h"
#include "hle/bink_natives.h"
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

// guest layout of a case: stack, return (ud2), coefficients, prediction, destination, a table area for moved tables
static const uint32_t SP = 0x3f00000, RET = 0x3e00000, CB = 0x3000000, PB = 0x3100000, DB = 0x3280000, TB = 0x3400000;
static hle::BinkBuild g_b;
static uint32_t g_q;   // the build's tables' address (+0x1d)
static bool g_put;     // the cases below on idct_put

enum Coefs { SPARSE, ZERO, FULL, WIDE, MIXED };
static void coefs(uint32_t at, Coefs k)
{
    for (int i = 0; i < 64; i++) {
        int16_t v = 0;
        switch (k) {
        case SPARSE: v = (rnd() % 5 == 0) ? (int16_t)((int)(rnd() % 512) - 256) : 0; break;
        case ZERO: v = (i % 8 == i) ? (int16_t)rnd() : 0; break;  // row 0 only: every column takes the short path
        case FULL: v = (int16_t)((int)(rnd() % 2048) - 1024) | 1; break;
        case WIDE: v = (int16_t)rnd(); break;
        case MIXED: v = (rnd() & 1) ? (int16_t)((int)(rnd() % 512) - 256) : 0; break;
        }
        st16(ram + at + 2 * i, (uint16_t)v);
    }
    if (k == MIXED)  // whole columns zero below row 0, chosen at random
        for (int c = 0; c < 8; c++)
            if (rnd() & 1)
                for (int r = 1; r < 8; r++) st16(ram + at + 2 * (8 * r + c), 0);
}
static void table_row(uint32_t at, bool wide)
{
    for (int i = 0; i < 64; i++) st32(ram + at + 4 * i, wide ? rnd() : rnd() % 0x20000);
}
// the state at the entry: [esp] = RET, then dst, pitch, coefficients, quantiser index, prediction
// (idct_put: eax = coefficients, edx = the dequant row (q + qi << 8), [esp] = RET, then dst, pitch)
static Cpu entry_state(uint32_t dst, uint32_t pitch, uint32_t cf, uint32_t qi, uint32_t pred)
{
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP;
    c.eflags = 2 | (rnd() & 0x8D5);
    c.eip = g_put ? g_b.idct_put : g_b.idct;
    const uint32_t a[6] = {RET, dst, pitch, cf, qi, pred};
    for (int i = 0; i < 6; i++) st32(ram + SP + 4 * i, a[i]);
    if (g_put) c.r[EAX] = cf, c.r[EDX] = (qi << 8) + le(ram + g_b.idct + 0x1d), st32(ram + SP + 12, rnd()), st32(ram + SP + 16, rnd());
    for (uint32_t i = 0; i < 0x200; i++) ram[SP - 0x200 + i] = (uint8_t)rnd();  // the locals' old bytes
    return c;
}
static std::string diff_cpu(Cpu a, Cpu b)
{
    jit::materialize(a), jit::materialize(b);
    std::string d;
    char w[96];
    const char *rn[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    for (int i = 0; i < 8; i++)
        if (a.r[i] != b.r[i]) snprintf(w, sizeof w, " %s %08x/%08x", rn[i], a.r[i], b.r[i]), d += w;
    if (a.eip != b.eip) snprintf(w, sizeof w, " eip %08x/%08x", a.eip, b.eip), d += w;
    if ((a.eflags & ~b.undef_flags) != (b.eflags & ~b.undef_flags)) snprintf(w, sizeof w, " eflags %08x/%08x", a.eflags, b.eflags), d += w;
    for (int i = 0; i < 8; i++)
        if (a.fpu.st[i].sig != b.fpu.st[i].sig || a.fpu.st[i].se != b.fpu.st[i].se) d += " mm/st";
    if (a.fpu.top != b.fpu.top || a.fpu.empty != b.fpu.empty) d += " fpu top/tags";
    return d;
}
// the bytes a call may touch, with margins: stack, coefficients, prediction, destination (rows of a pitch up to
// +-640 around DB), the table area and the build's tables
struct Snap {
    std::vector<uint8_t> v[6];
    bool operator==(const Snap &o) const
    {
        for (int i = 0; i < 6; i++)
            if (v[i] != o.v[i]) return false;
        return true;
    }
};
static const uint32_t SNAP_AT[6] = {SP - 0x400, CB - 0x100, PB - 0x100, DB - 0x1800, TB - 0x100, 0};
static const uint32_t SNAP_N[6] = {0x500, 0x300, 0x300, 0x3000, 0x1600, 0x1200};
static Snap snap()
{
    Snap s;
    for (int i = 0; i < 6; i++) {
        const uint32_t a = i == 5 ? g_q - 0x100 : SNAP_AT[i];
        s.v[i].assign(ram + a, ram + a + SNAP_N[i]);
    }
    return s;
}
static void unsnap(const Snap &s)
{
    for (int i = 0; i < 6; i++) memcpy(ram + (i == 5 ? g_q - 0x100 : SNAP_AT[i]), s.v[i].data(), SNAP_N[i]);
}
// the interpreter from c to the return: steps (0 = it did not get there)
static uint32_t interp(Cpu &c)
{
    uint32_t steps = 0;
    while (c.fault == Fault::None && c.eip != RET && steps < 100000) step(c), steps++;
    return c.eip == RET ? steps : 0;
}

static void cases()
{
    struct Case {
        const char *what;
        Coefs cf;
        bool wide;        // the table: full 32-bit words (products wrap)
        int32_t pitch;
        int alias;        // 0 none, 1 destination = prediction, 2 destination over the coefficients, 3 over the table
        bool moved;       // the tables' address in the code changed (to TB)
        bool tight;       // budget = the charge exactly
    } ks[] = {
        {"sparse coefficients, pitch 640", SPARSE, false, 640, 0, false, false},
        {"row 0 only: every column short", ZERO, false, 640, 0, false, false},
        {"every coefficient nonzero", FULL, false, 640, 0, false, false},
        {"full-range coefficients, wide table (wrapping products)", WIDE, true, 640, 0, false, false},
        {"columns zero or not at random", MIXED, false, 640, 0, false, false},
        {"pitch 8", MIXED, false, 8, 0, false, false},
        {"pitch 0 (every row the same bytes)", FULL, false, 0, 0, false, false},
        {"pitch 1 (rows overlapping)", MIXED, true, 1, 0, false, false},
        {"pitch -640", MIXED, false, -640, 0, false, false},
        {"destination = prediction, pitch 8 (in place)", MIXED, false, 8, 1, false, false},
        {"destination over the coefficients", FULL, false, 8, 2, false, false},
        {"destination over the table row", FULL, true, 8, 3, false, false},
        {"tables' address moved in the code", MIXED, true, 640, 0, true, false},
        {"budget = the charge", MIXED, false, 640, 0, false, true},
    };
    int n = 0, bad = 0;
    std::string first;
    const uint32_t q0 = g_q;
    for (int rep = 0; rep < 12; rep++)
        for (const Case &cs : ks) {
            if (g_put && (cs.alias == 1 || cs.moved)) continue;  // no prediction; its table row comes in edx
            const uint32_t qi = rnd() % 16;
            uint32_t q = q0;
            if (cs.moved) q = TB + 0x100 * (rnd() % 4), st32(ram + g_b.idct + 0x1d, q);
            const uint32_t trow = (qi << 8) + q;
            uint32_t cf = CB, pred = PB, dst = DB + 64;
            if (cs.alias == 1) dst = pred;
            if (cs.alias == 2) dst = cf + 8 * (rnd() % 8);
            const Snap keep_t = snap();  // (the build's tables back after the case)
            table_row(trow, cs.wide);
            if (cs.alias == 3) dst = trow + 4 * (rnd() % 40);
            coefs(cf, cs.cf);
            for (int i = 0; i < 64; i++) ram[pred + i] = (uint8_t)rnd();
            for (int r = -8; r < 16; r++)
                for (int i = 0; i < 8; i++) {
                    const uint32_t a = DB + 64 + (uint32_t)(r * 640) + i;
                    if (cs.alias != 3) ram[a] = (uint8_t)rnd();
                }
            const Cpu c0 = entry_state(dst, (uint32_t)cs.pitch, cf, qi, pred);
            const Snap before = snap();
            Cpu ci = c0;
            const uint32_t steps = interp(ci);
            const Snap after_i = snap();
            unsnap(before);
            Cpu cn = c0;
            const uint32_t charged = (g_put ? hle::native_bink_idct_put : hle::native_bink_idct)(cn, cs.tight ? steps : 1u << 30);
            const Snap after_n = snap();
            std::string d = charged ? diff_cpu(cn, ci) : " refused";
            if (!steps) d += " (interpreter did not return)";
            if (charged && charged != steps) d += " charge " + std::to_string(charged) + ", interpreter " + std::to_string(steps);
            if (charged && !(after_n == after_i)) d += " memory";
            n++;
            if (!d.empty() && !bad++) first = std::string(cs.what) + ":" + d;
            unsnap(keep_t);
            st32(ram + g_b.idct + 0x1d, q0);
        }
    char w[160];
    snprintf(w, sizeof w, "%s: %d calls, native == interpreter (registers, flags, frame, pixels, charge)", g_put ? "idct_put" : "idct", n);
    check(!bad, w, bad ? " -- first: " + first : "");

    // refusals: nothing changes
    struct R {
        const char *what;
        uint32_t dst, pitch, cf, qi, pred, budget_less;
    } rs[] = {{"budget one short of the charge", DB, 640, CB, 0, PB, 1},
              {"coefficients over the stack frame", DB, 640, SP - 0x90, 0, PB, 0},
              {"prediction over the stack frame", DB, 640, CB, 0, SP + 0x10, 0},
              {"a destination row over the stack frame", SP - 0x13c - 7 * 640 - 4, 640, CB, 0, PB, 0},
              {"a destination row outside RAM", RAM - 3 * 640, 640, CB, 0, PB, 0},
              {"the table row outside RAM", DB, 640, CB, 0x00400000, PB, 0},
              {"the table row over the stack frame", DB, 640, CB, 0x00ffffff, PB, 0}};
    for (const R &x : rs) {
        if (!g_put && !strcmp(x.what, "the table row over the stack frame")) continue;  // (idct: q + qi << 8 from its code)
        if (g_put && !strcmp(x.what, "prediction over the stack frame")) continue;
        coefs(CB, MIXED);
        Cpu c = entry_state(x.dst, x.pitch, x.cf, x.qi, x.pred);
        if (g_put && x.qi == 0x00ffffff) c.r[EDX] = SP - 0x80;
        uint32_t budget = 1u << 30;
        if (x.budget_less) {
            Cpu ci = c;
            const Snap s = snap();
            budget = interp(ci) - x.budget_less;
            unsnap(s);
        }
        const Cpu c0 = c;
        std::vector<uint8_t> image(ram, ram + RAM);
        const uint32_t got = (g_put ? hle::native_bink_idct_put : hle::native_bink_idct)(c, budget);
        check(!got && diff_cpu(c, c0).empty() && !memcmp(image.data(), ram, RAM), g_put ? "idct_put refused, nothing changed: " : "idct refused, nothing changed: ", x.what);
    }
}

// a guest caller: 24 calls (push the 5 arguments, call), then ud2; under the JIT against the interpreter
static void caller(uint32_t slice)
{
    static uint32_t code = 0x3d10000;  // a new place each time: the JIT keeps what it compiled (written behind its back)
    const uint32_t CODE = code;
    code += 0x1000;
    uint8_t *p = ram + CODE;
    for (int k = 0; k < 24; k++) {
        const uint32_t cf = CB + 0x80 * k, pred = PB + 0x40 * k, dst = DB + 64 + 8 * (k % 8) + 640 * 8 * (k / 8), qi = rnd() % 16;
        coefs(cf, (Coefs)(k % 5));
        for (int i = 0; i < 64; i++) ram[pred + i] = (uint8_t)rnd();
        const uint32_t args[5] = {pred, qi, cf, 640, dst};  // pushed last to first
        if (g_put) {  // mov eax, cf; mov edx, row; push 640; push dst; call; add esp, 8
            *p++ = 0xB8, st32(p, cf), p += 4;
            *p++ = 0xBA, st32(p, (qi << 8) + g_q), p += 4;
            for (uint32_t a : {640u, dst}) *p++ = 0x68, st32(p, a), p += 4;
        } else {
            for (uint32_t a : args) *p++ = 0x68, st32(p, a), p += 4;
        }
        const uint32_t next = CODE + (uint32_t)(p - (ram + CODE)) + 5;
        *p++ = 0xE8, st32(p, (g_put ? g_b.idct_put : g_b.idct) - next), p += 4;
        if (g_put) *p++ = 0x83, *p++ = 0xC4, *p++ = 0x08;
    }
    const uint32_t END = CODE + (uint32_t)(p - (ram + CODE));
    *p++ = 0x0F, *p++ = 0x0B;
    for (uint32_t i = 0; i < 640 * 32; i++) ram[DB + i] = (uint8_t)rnd();
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP, c.eip = CODE, c.eflags = 2;
    std::vector<uint8_t> image(ram, ram + RAM);
    Cpu ci = c;
    uint64_t steps = 0;
    while (ci.fault == Fault::None && ci.eip != END && steps < 200000) step(ci), steps++;
    std::vector<uint8_t> ref(ram, ram + RAM);
    memcpy(ram, image.data(), RAM);
    const uint64_t calls0 = J->stats.native_calls, ref0 = J->stats.native_refused;
    Cpu cj = c;
    uint64_t ran = 0;
    for (int i = 0; i < 100000 && cj.eip != END && cj.fault == Fault::None; i++) ran += J->run(cj, slice);
    const uint64_t calls = J->stats.native_calls - calls0, refused = J->stats.native_refused - ref0;
    std::string d = diff_cpu(cj, ci);
    if (memcmp(ref.data(), ram, RAM)) d += " memory";
    if (cj.fault != Fault::None && cj.eip == END) ran--;  // the ud2 counts in run()
    if (ran != steps) d += " instructions " + std::to_string(ran) + " / " + std::to_string(steps);
    char w[200];
    snprintf(w, sizeof w, "%s: 24 calls under the JIT in slices of %u: == interpreter (%llu instructions; native %llu calls, %llu refused)",
             g_put ? "idct_put" : "idct", slice,
             (unsigned long long)steps, (unsigned long long)calls, (unsigned long long)refused);
    // slices of 997 never hold a whole call (at least 1214 / 1065 instructions): every call refused, the guest code runs
    check(d.empty() && (slice < 1065 ? calls == refused : calls > refused), w, d);
}

static void one(const char *xbe, const std::string &dir)
{
    printf("BINKIDCT %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::BinkBuild &b = g_b;
    if (!hle::bink_detect(rd, nullptr, exec.data(), exec.size(), b)) return check(false, "detect: ", b.why ? b.why : "no Bink");
    char w[160];
    snprintf(w, sizeof w, "both IDCTs known whole: %08x (tables at %08x), %08x", b.idct, b.idct ? le(ram + b.idct + 0x1d) : 0, b.idct_put);
    check(b.idct && b.idct_put, w);
    if (!b.idct || !b.idct_put) return;
    g_q = le(ram + b.idct + 0x1d);
    hle::bink_set_build(b);
    jit::NativeDesc d[2];
    const size_t n = hle::bink_idct_descs(b, rd, nullptr, d);
    const bool ok = n == 2 && !strcmp(d[1].group, "binkidct") && d[1].flags == jit::NATIVE_DEFAULT_OFF && d[1].eip == b.idct_put &&
                    !memcmp(d[1].sig, ram + b.idct_put, 16) && d[1].tree_n == 1 && d[1].tree[0][0] == b.idct_put + 16 &&
                    d[1].tree[0][1] == b.idct_put + hle::BINK_IDCT_PUT_LEN && d[1].fn == hle::native_bink_idct_put &&
                    ram[b.idct_put + hle::BINK_IDCT_PUT_LEN - 1] == 0xC3 && !strcmp(d[0].group, "binkidct") && d[0].flags == jit::NATIVE_DEFAULT_OFF && d[0].eip == b.idct &&
                    !memcmp(d[0].sig, ram + b.idct, 16) && d[0].tree_n == 2 && d[0].tree[0][0] == b.idct + 16 &&
                    d[0].tree[0][1] == b.idct + 0x1d && d[0].tree[1][0] == b.idct + 0x21 &&
                    d[0].tree[1][1] == b.idct + hle::BINK_IDCT_LEN && d[0].fn == hle::native_bink_idct &&
                    ram[b.idct + hle::BINK_IDCT_LEN - 3] == 0xC2;  // ret 0x14
    check(ok, "two descriptors: binkidct, off by default, exact, signature and the function (idct: but the tables' address)");
    delete J;
    J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    {  // one run (a ud2) makes J the JIT the natives' store checks ask (native_page_kind)
        Cpu u{};
        u.mem = &mm, u.eip = 0x3d00000, u.r[ESP] = SP;
        ram[0x3d00000] = 0x0F, ram[0x3d00001] = 0x0B;
        J->run(u, 10);
    }
    J->install_natives(d, n);
    const bool off = J->native_index(b.idct) < 0 && J->native_index(b.idct_put) < 0;
    J->native_switch("binkidct", true);
    const bool on = J->native_index(b.idct) == 0 && J->native_index(b.idct_put) == 1;
    ram[b.idct + 0x1e] ^= 0x10;  // the tables' address: not part of the check
    const bool qfree = J->native_index(b.idct) == 0;
    ram[b.idct + 0x1e] ^= 0x10;
    ram[b.idct + 0x400] ^= 1;  // the row pass
    const bool treebad = J->native_index(b.idct) < 0;
    ram[b.idct_put + 0x300] ^= 1;
    const bool treebad2 = J->native_index(b.idct_put) < 0;
    ram[b.idct_put + 0x300] ^= 1;
    ram[b.idct + 0x400] ^= 1;  // (switches only accumulate: the group stays on for the runs below)
    check(off && on && qfree && treebad && treebad2,
          "JIT: inactive by default, active after native_switch(binkidct), with another tables' address too; a changed byte: inactive");
    for (int put = 0; put < 2; put++) {
        g_put = put;
        cases();
        caller(1u << 30), caller(997), caller(4000);
    }
    g_put = false;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: binkidct_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "halo/cdrom0/xdemos/XDemos.xbe", "pgr/cdrom0/XDemos/XDemos.xbe",
                          "pgr/cdrom0/XDemos/Frenzy/FuzionFrenzyDemo.xbe"})
        one(x, argv[1]);
    printf("BINKIDCT: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
