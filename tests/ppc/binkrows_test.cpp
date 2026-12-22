// The Bink 1 row-loop natives (src/hle/bink_rows.cpp) against the x86 interpreter on each build's own code: every XBE
// given is loaded into guest RAM at its addresses and detected (bink_detect: both row functions known whole, one pointer
// block). Then, for each of the four loop heads (function 1 / 2, row 0 / 1):
//  1. passes from the same state at the head, once through the interpreter and once through the native: the native's
//     charge must be min(passes left, budget / pass) x the loop's instructions a pass, and the interpreter, run that many
//     instructions, must leave the same registers, eip (head or exit), flags (cmp edi, eax), mm0-mm7 with their tag
//     state, pointer block, pixels and every other byte around them. Data: random planes; the build's tables (word
//     twice) and constants, random table words and per-lane constants, extremes that saturate; pass counts 1 .. 160,
//     an end that is not a multiple of 16 past edi, edi already at or past the end (one pass), budgets that end a call
//     mid-loop;
//  2. refusals, nothing changed: budget below one pass, the destination over Y / U / V / the pointer word / a table /
//     a constant (function 2 also over the chroma byte past the pass), outside RAM;
//  3. the descriptors (group binkrow, off by default, exact, signature and loop = the image's bytes) in the JIT: none
//     active by default, all four after native_switch("binkrow"), a changed loop byte: inactive;
//  4. the whole function from its entry (a row pair) under the JIT with the natives on, in one run and in slices of 997
//     instructions, against the interpreter: same state and memory at the return, and the natives ran.
//   tests/ppc/run.sh binkrows <games dir>     prints "BINKROWS: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/bink_natives.h"
#include "hle/bink_rows.h"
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

// guest layout of a case
static const uint32_t SP = 0x3f00000, RET = 0x3e00000, YB = 0x3000000, UB = 0x3100000, VB = 0x3180000, DB = 0x3200000;
static hle::BinkBuild g_b;
static uint64_t g_ks0, g_km0, g_kb0;  // the build's constants as the image holds them (ysub, ymul, bias)

enum Data { REAL, RANDOM_TABLES, RANDOM_ALL, EXTREME };
static void tables(Data dt)
{
    for (int i = 0; i < 256; i++) {
        auto w2 = [&](uint32_t t, int v) { st32(ram + t + 4 * i, (uint32_t)(uint16_t)v | (uint32_t)(uint16_t)v << 16); };
        if (dt == REAL) {
            w2(g_b.ub, (i - 128) * 66101 / 32768), w2(g_b.ug, (128 - i) * 12837 / 32768), w2(g_b.vg, (128 - i) * 26639 / 32768),
                w2(g_b.vr, (i - 128) * 52299 / 32768);
        } else if (dt == EXTREME) {  // sums past the signed range: paddw wraps, paddsw saturates
            const uint32_t big[4] = {0x7fff8000u, 0x80007fffu, 0x7fff7fffu, 0x80008000u};
            for (uint32_t t : {g_b.ub, g_b.ug, g_b.vg, g_b.vr}) st32(ram + t + 4 * i, big[(i + (t >> 4)) & 3] ^ (rnd() & 0x00030003));
        } else {
            for (uint32_t t : {g_b.ub, g_b.ug, g_b.vg, g_b.vr}) st32(ram + t + 4 * i, rnd() << 16 | (rnd() & 0xFFFF));
        }
    }
    uint64_t ks = g_ks0, km = g_km0;
    if (dt == RANDOM_ALL || dt == EXTREME) ks = (uint64_t)rnd() << 32 | rnd(), km = (uint64_t)rnd() << 32 | rnd();
    if (dt == RANDOM_ALL) ks &= 0x00FF00FF00FF00FFull;  // Y - ysub inside the byte range now and then
    st32(ram + g_b.ysub, (uint32_t)ks), st32(ram + g_b.ysub + 4, (uint32_t)(ks >> 32));
    st32(ram + g_b.ymul, (uint32_t)km), st32(ram + g_b.ymul + 4, (uint32_t)(km >> 32));
}
static void planes(uint32_t passes, int fill)
{
    for (uint32_t i = 0; i < 4 * passes + 16; i++) ram[YB + i] = fill == 1 ? 255 : fill == 2 ? 0 : (uint8_t)rnd();
    for (uint32_t i = 0; i < 2 * passes + 16; i++) ram[UB + i] = (uint8_t)rnd(), ram[VB + i] = (uint8_t)rnd();
    for (uint32_t i = 0; i < 16 * passes + 64; i++) ram[DB + i] = (uint8_t)rnd();
}
// the state at the head of function k's row-r loop: dst, Y, U, V, mm7 = bias, the row's end in the pointer block
static Cpu head_state(int k, int r, uint32_t dst, uint32_t end, uint64_t bias)
{
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP, c.r[EDI] = dst, c.r[EDX] = YB, c.r[EBP] = UB, c.r[EBX] = VB;
    c.eflags = 2 | (rnd() & 0x8D5);
    for (int i = 0; i < 8; i++) c.fpu.st[i].se = 0xFFFF, c.fpu.st[i].sig = (uint64_t)rnd() << 32 | rnd();
    c.fpu.top = 0, c.fpu.empty = 0;
    c.fpu.st[7].sig = bias;
    for (int i = 0; i < 6; i++) st32(ram + g_b.rowg + 4 * i, rnd());
    st32(ram + g_b.rowg + 4 * r, end);
    c.eip = g_b.row[k] + hle::BINK_ROW_HEAD[k][r];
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
        if (a.fpu.st[i].sig != b.fpu.st[i].sig || a.fpu.st[i].se != b.fpu.st[i].se)
            snprintf(w, sizeof w, " mm%d %016llx/%016llx", i, (unsigned long long)a.fpu.st[i].sig, (unsigned long long)b.fpu.st[i].sig), d += w;
    if (a.fpu.top != b.fpu.top || a.fpu.empty != b.fpu.empty || a.fpu.cw != b.fpu.cw || a.fpu.sw != b.fpu.sw) d += " fpu top/tags/cw/sw";
    if (a.fpu.fop != b.fpu.fop || a.fpu.fip != b.fpu.fip || a.fpu.fdp != b.fpu.fdp) d += " fpu fop/fip/fdp";
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++)
            if (a.xmm[r][l] != b.xmm[r][l]) d += " xmm";
    if (a.mxcsr != b.mxcsr) d += " mxcsr";
    return d;
}
// the bytes a pass may touch: destination (+ 64 past), the pointer block, the planes (+ 16 past), the stack
struct Snap {
    std::vector<uint8_t> d, g, y, u, v, s;
    bool operator==(const Snap &o) const { return d == o.d && g == o.g && y == o.y && u == o.u && v == o.v && s == o.s; }
};
static Snap snap(uint32_t dst, uint32_t passes)
{
    Snap s;
    auto cp = [](std::vector<uint8_t> &v, uint32_t a, uint32_t n) { v.assign(ram + a, ram + a + n); };
    cp(s.d, dst - 64, 16 * passes + 128), cp(s.g, g_b.rowg, 0x18), cp(s.y, YB, 4 * passes + 16), cp(s.u, UB, 2 * passes + 16),
        cp(s.v, VB, 2 * passes + 16), cp(s.s, SP - 64, 128);
    return s;
}
static void unsnap(uint32_t dst, const Snap &s)
{
    memcpy(ram + dst - 64, s.d.data(), s.d.size()), memcpy(ram + g_b.rowg, s.g.data(), 0x18), memcpy(ram + YB, s.y.data(), s.y.size()),
        memcpy(ram + UB, s.u.data(), s.u.size()), memcpy(ram + VB, s.v.data(), s.v.size()), memcpy(ram + SP - 64, s.s.data(), 128);
}

static jit::NativeFn fn_of(int k, int r)
{
    static const jit::NativeFn f[4] = {hle::native_bink_row_10, hle::native_bink_row_11, hle::native_bink_row_20, hle::native_bink_row_21};
    return f[2 * k + r];
}

static void cases(int k, int r)
{
    const uint32_t pass = hle::BINK_ROW_PASS[k];
    const uint64_t bias_real = g_kb0;
    struct Case {
        const char *what;
        Data dt;
        int fill;          // planes: 0 random, 1 Y 255, 2 Y 0
        uint32_t passes;   // edi .. end in passes of 16 bytes
        int end_adj;       // end - (edi + 16 passes): 0, or -8 (not a multiple of 16), or the end at / before edi
        uint32_t budget;   // 0: all passes fit
        bool rnd_bias;
    } ks[] = {
        {"640 pixels, the build's tables and constants", REAL, 0, 160, 0, 0, false},
        {"640 pixels, Y 255", REAL, 1, 160, 0, 0, false},
        {"640 pixels, Y 0", REAL, 2, 160, 0, 0, false},
        {"1 pass", REAL, 0, 1, 0, 0, false},
        {"3 passes, end 8 bytes short of a pass", REAL, 0, 3, -8, 0, false},
        {"edi at the end: one pass", REAL, 0, 0, 0, 0, false},
        {"edi past the end: one pass", REAL, 0, 0, -32, 0, false},
        {"640 pixels, budget for 37 passes and part of one (stops at the head)", REAL, 0, 160, 0, 37, false},
        {"random table words (lanes differ)", RANDOM_TABLES, 0, 50, 0, 0, false},
        {"random tables, constants and bias lanes", RANDOM_ALL, 0, 50, 0, 0, true},
        {"extreme tables (wrapping sums, saturation), random constants and bias", EXTREME, 0, 50, 0, 0, true},
        {"extreme tables, the build's bias", EXTREME, 0, 50, 0, 0, false},
    };
    int n = 0, bad = 0;
    std::string first;
    for (int rep = 0; rep < 6; rep++)
        for (const Case &cs : ks) {
            if (rep && cs.dt == REAL && cs.fill) continue;
            tables(cs.dt);
            const uint32_t dst = DB + 64;
            const uint32_t end = dst + 16 * cs.passes + (uint32_t)cs.end_adj;
            planes(cs.passes + 2, cs.fill);
            const uint64_t bias = cs.rnd_bias ? (uint64_t)rnd() << 32 | rnd() : bias_real;
            const Cpu c0 = head_state(k, r, dst, end, bias);
            const uint32_t left = dst < end ? (end - dst + 15) / 16 : 1;
            const uint32_t budget = cs.budget ? cs.budget * pass + (rnd() % pass) : 1u << 30;
            const uint32_t want = (left < budget / pass ? left : budget / pass) * pass;
            const Snap before = snap(dst, cs.passes + 2);
            Cpu cn = c0;
            cn.eip = 0xdead0000;  // generated code does not store eip before a native: the native must not read it
            const uint32_t charged = fn_of(k, r)(cn, budget);
            const Snap after_n = snap(dst, cs.passes + 2);
            unsnap(dst, before);
            Cpu ci = c0;
            uint32_t steps = 0;
            while (ci.fault == Fault::None && steps < charged) step(ci), steps++;
            const Snap after_i = snap(dst, cs.passes + 2);
            std::string d = diff_cpu(cn, ci);
            if (ci.fault != Fault::None) d += " (interpreter fault)";
            if (charged != want) {
                char w[64];
                snprintf(w, sizeof w, " charge %u, want %u", charged, want);
                d += w;
            }
            if (!(after_n == after_i)) d += " memory";
            n++;
            if (!d.empty() && !bad++) first = std::string(cs.what) + ":" + d;
        }
    char w[160];
    snprintf(w, sizeof w, "function %d row %d: %d cases (%u instructions a pass), native == interpreter", k + 1, r, n, pass);
    check(!bad, w, bad ? " -- first: " + first : "");

    // refusals: nothing changes
    struct R {
        const char *what;
        int32_t dst_from;  // destination start relative to a read (an address): set below
        uint32_t at;
        uint32_t budget;
    } rs[] = {{"budget below one pass", 0, DB + 64, pass - 1},
              {"destination over Y", 0, YB + 8, 1u << 30},
              {"destination over U", 0, UB + 4, 1u << 30},
              {"destination over V", 0, VB + 4, 1u << 30},
              {"destination over the row's end word", 0, g_b.rowg + 4 * r - 8, 1u << 30},
              {"destination over the ub table", 0, g_b.ub + 0x3f8, 1u << 30},
              {"destination over the vr table", 0, g_b.vr + 0x100, 1u << 30},
              {"destination over ysub", 0, g_b.ysub - 4, 1u << 30},
              {"destination over ymul", 0, g_b.ymul, 1u << 30},
              {"destination outside RAM", 0, RAM - 32, 1u << 30}};
    for (const R &x : rs) {
        tables(REAL);
        planes(12, 0);
        Cpu c = head_state(k, r, x.at, x.at + 16 * 10, bias_real);
        if (!strcmp(x.what, "destination over the row's end word")) st32(ram + g_b.rowg + 4 * r, x.at + 16 * 10);
        const Cpu c0 = c;
        std::vector<uint8_t> image(ram, ram + RAM);
        const uint32_t got = fn_of(k, r)(c, x.budget);
        check(!got && diff_cpu(c, c0).empty() && !memcmp(image.data(), ram, RAM), "refused, nothing changed: ", x.what);
    }
    if (k == 1) {  // function 2 reads the chroma byte past its last pass: a destination right there is refused
        tables(REAL);
        planes(12, 0);
        const uint32_t passes = 4;
        Cpu c = head_state(k, r, UB + 2 * passes, UB + 2 * passes + 16 * passes, bias_real);
        const Cpu c0 = c;
        const uint32_t got = fn_of(k, r)(c, 1u << 30);
        check(!got && diff_cpu(c, c0).empty(), "refused: destination at the chroma byte past the last pass (function 2)");
    }
}

// the whole function from its entry: the pointer block for one row pair, [esp + 4] = passes, ret 4 to RET
static void whole(int k, bool slices)
{
    tables(REAL);
    const uint32_t passes = 160, d0 = DB + 64, d1 = DB + 64 + 2560 + 64;
    planes(2 * passes + 8, 0);
    for (uint32_t i = 0; i < 16 * passes + 2560 + 256; i++) ram[DB + i] = (uint8_t)rnd();
    const uint32_t blk[6] = {d0, d1, YB, YB + 640, UB, VB};
    for (int i = 0; i < 6; i++) st32(ram + g_b.rowg + 4 * i, blk[i]);
    st32(ram + g_b.ysub, (uint32_t)g_ks0), st32(ram + g_b.ysub + 4, (uint32_t)(g_ks0 >> 32));
    st32(ram + g_b.ymul, (uint32_t)g_km0), st32(ram + g_b.ymul + 4, (uint32_t)(g_km0 >> 32));
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP, c.eip = g_b.row[k];
    c.eflags = 2;
    st32(ram + SP, RET), st32(ram + SP + 4, passes);
    ram[RET] = 0x0F, ram[RET + 1] = 0x0B;  // ud2: the JIT stops at the return
    std::vector<uint8_t> image(ram, ram + RAM);
    Cpu ci = c;
    uint64_t steps = 0;
    while (ci.fault == Fault::None && steps < 200000 && ci.eip != RET) step(ci), steps++;
    std::vector<uint8_t> ref(ram, ram + RAM);
    memcpy(ram, image.data(), RAM);
    const uint64_t calls0 = J->stats.native_calls, ref0 = J->stats.native_refused;
    Cpu cj = c;
    uint64_t ran = 0;
    for (int i = 0; i < 100000 && cj.eip != RET && cj.fault == Fault::None; i++) ran += J->run(cj, slices ? 997 : (1u << 30));
    const uint64_t calls = J->stats.native_calls - calls0, refused = J->stats.native_refused - ref0;
    std::string d = diff_cpu(cj, ci);
    if (memcmp(ref.data(), ram, RAM)) d += " memory";
    if (cj.fault != Fault::None && cj.eip == RET) ran--;  // the ud2 at the return counts in run()
    if (ran != steps) d += " instructions " + std::to_string(ran) + " / " + std::to_string(steps);
    char w[200];
    snprintf(w, sizeof w, "function %d whole (row pair, 640 pixels) under the JIT%s: == interpreter (%llu instructions; natives %llu calls, %llu refused)",
             k + 1, slices ? " in slices of 997" : "", (unsigned long long)steps, (unsigned long long)calls, (unsigned long long)refused);
    check(d.empty() && calls > refused, w, d);
}

static void one(const char *xbe, const std::string &dir)
{
    printf("BINKROWS %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::BinkBuild &b = g_b;
    if (!hle::bink_detect(rd, nullptr, exec.data(), exec.size(), b)) return check(false, "detect: ", b.why ? b.why : "no Bink");
    char w[160];
    snprintf(w, sizeof w, "both row functions known whole: %08x, %08x; pointer block %08x", b.row[0], b.row[1], b.rowg);
    check(b.row_exact[0] && b.row_exact[1] && b.rowg, w);
    if (!b.row_exact[0] || !b.row_exact[1]) return;
    hle::bink_set_build(b);
    g_ks0 = (uint64_t)le(ram + b.ysub) | (uint64_t)le(ram + b.ysub + 4) << 32;
    g_km0 = (uint64_t)le(ram + b.ymul) | (uint64_t)le(ram + b.ymul + 4) << 32;
    g_kb0 = (uint64_t)le(ram + b.bias) | (uint64_t)le(ram + b.bias + 4) << 32;
    jit::NativeDesc d[hle::BINK_ROW_NATIVES];
    const size_t n = hle::bink_row_descs(b, rd, nullptr, d);
    bool ok = n == 4;
    for (size_t i = 0; ok && i < n; i++) {
        const int k = (int)i / 2, r = (int)i % 2;
        const uint32_t head = b.row[k] + hle::BINK_ROW_HEAD[k][r], exit = b.row[k] + hle::BINK_ROW_EXIT[k][r];
        ok = !strcmp(d[i].group, "binkrow") && d[i].flags == jit::NATIVE_DEFAULT_OFF && d[i].eip == head && !memcmp(d[i].sig, ram + head, 16) &&
             d[i].tree_n == 1 && d[i].tree[0][0] == head + 16 && d[i].tree[0][1] == exit && d[i].fn == fn_of(k, r) &&
             ram[exit - 6] == 0x0F && ram[exit - 5] == 0x82;  // the loop ends with its jb
    }
    check(ok, "four descriptors: binkrow, off by default, exact, signature and loop = the image's bytes, each its loop's function");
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
    bool off = true, on = true;
    for (size_t i = 0; i < n; i++) off = off && J->native_index(d[i].eip) < 0;
    J->native_switch("binkrow", true);
    for (size_t i = 0; i < n; i++) on = on && J->native_index(d[i].eip) == (int)i;
    ram[d[3].eip + 0x40] ^= 1;  // inside the loop, past the signature
    const bool treebad = J->native_index(d[3].eip) < 0;
    ram[d[3].eip + 0x40] ^= 1;  // (switches only accumulate: the group stays on for the runs below)
    check(off && on && treebad, "JIT: none active by default, all four after native_switch(binkrow), a changed loop byte: inactive");
    for (int k = 0; k < 2; k++)
        for (int r = 0; r < 2; r++) cases(k, r);
    for (int k = 0; k < 2; k++) whole(k, false), whole(k, true);
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: binkrows_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "halo/cdrom0/xdemos/XDemos.xbe", "pgr/cdrom0/XDemos/XDemos.xbe",
                          "pgr/cdrom0/XDemos/Frenzy/FuzionFrenzyDemo.xbe"})
        one(x, argv[1]);
    printf("BINKROWS: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
