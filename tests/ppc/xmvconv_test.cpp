// The XMV colour-converter natives (src/hle/xmv_natives.cpp) against the x86 interpreter: every XBE given is loaded
// into guest RAM at its addresses and scanned (xmv_detect); for each converter found, macroblocks (random, plus the
// edges: Y / U / V at 0 and 255, a blue sum that rounds in single precision, odd pitches, a negative pitch) run twice
// from the same state, once through the interpreter from the routine's entry to its return and once through the
// native, and everything is compared: the 16x16 pixels, the stack words, every register, the lazy flags (folded), the
// x87 / MMX state, XMM, MXCSR, and the native's charge with the interpreter's instruction count. Then the refusals
// (state untouched): other constants, MXCSR rounding / FTZ, the charge not fitting, the destination over the
// routine's frame or outside RAM; the native called with a stale eip (as from generated code); the descriptors (each its
// variant's function) in the JIT (off until
// native_switch("xmv"); a changed byte in the routine: inactive).
//   tests/ppc/run.sh xmvconv <games dir>     prints "XMVCONV: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/xmv_natives.h"
#include "jit/jit.h"

using namespace x86;

static const uint32_t RAM = 64u << 20;
static uint8_t *ram;
static Memory mm;
static jit::Jit *J;
static int g_bad;
static void check(bool ok, const char *what, const char *x = "")
{
    if (!ok) g_bad++;
    printf("  %s %s%s\n", ok ? "ok  " : "FAIL", what, x);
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

// guest layout of one case
static const uint32_t SP = 0x3f00000, RET = 0x3e00000, YB = 0x3a00000, UB = 0x3b00000, VB = 0x3b80000, DB = 0x3c00000;
struct Case {
    const char *what;
    int32_t yp, uvp, dp;  // pitches
    int fill;             // 0 random, 1 all 255, 2 all 0, 3 Y 255 U 255 (B rounds), 4 Y 0 U 0 V 255
};
static uint32_t at(uint32_t base, int32_t pitch, int rows) { return pitch < 0 ? base + (uint32_t)(-pitch) * (rows - 1) : base; }
static void fill_case(const Case &k)
{
    auto px = [&](int ch) -> uint8_t {
        switch (k.fill) {
        case 1: return 255;
        case 2: return 0;
        case 3: return ch == 2 ? (uint8_t)(rnd() & 0xFF) : 255;
        case 4: return ch == 2 ? 255 : 0;
        default: return (uint8_t)rnd();
        }
    };
    for (int r = 0; r < 16; r++)
        for (int x = 0; x < 16; x++) ram[at(YB, k.yp, 16) + (uint32_t)(r * k.yp) + x] = px(0);
    for (int r = 0; r < 8; r++)
        for (int x = 0; x < 8; x++) ram[at(UB, k.uvp, 8) + (uint32_t)(r * k.uvp) + x] = px(1), ram[at(VB, k.uvp, 8) + (uint32_t)(r * k.uvp) + x] = px(2);
    for (int r = 0; r < 16; r++)
        for (int x = 0; x < 64; x++) ram[at(DB, k.dp, 16) + (uint32_t)(r * k.dp) + x] = (uint8_t)rnd();
}
static void set_consts(Cpu &c)
{
    const uint64_t k[4] = {0, 0x400054fb400054fbull, 0xffffff80ffffff80ull, 0xfff0fff0fff0fff0ull};
    const uint32_t kx[4] = {0x47812700, 0xc6d02000, 0xc6483000, 0x474c4a00};
    for (int i = 0; i < 8; i++) c.fpu.st[i].se = 0xFFFF, c.fpu.st[i].sig = i < 4 ? ((uint64_t)rnd() << 32 | rnd()) : k[i - 4];
    c.fpu.top = 0, c.fpu.empty = 0;
    for (int r = 0; r < 4; r++)
        for (int l = 0; l < 4; l++) c.xmm[r][l] = rnd(), c.xmm[4 + r][l] = kx[r];
}
static Cpu state(uint32_t conv, const Case &k)
{
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP, c.eip = conv, c.mxcsr = 0x1F80 | (rnd() & 0x3F);
    c.eflags = 2 | (rnd() & 0x8D5);
    if (k.fill == 3) c.mxcsr = 0x1F80;  // flags clear: the rounding sets PE
    set_consts(c);
    const uint32_t a[8] = {RET, at(YB, k.yp, 16), at(UB, k.uvp, 8), at(VB, k.uvp, 8), (uint32_t)k.yp, (uint32_t)k.uvp, at(DB, k.dp, 16), (uint32_t)k.dp};
    for (int i = 0; i < 8; i++) st32(ram + SP + 4 * i, a[i]);
    for (int i = 1; i <= 8; i++) st32(ram + SP - 4 * i, rnd());
    return c;
}
// the bytes a call may change: the destination rows and the stack around the frame
static std::vector<uint8_t> snap(const Case &k)
{
    std::vector<uint8_t> s;
    for (int r = 0; r < 16; r++) {
        const uint8_t *p = ram + at(DB, k.dp, 16) + (uint32_t)(r * k.dp);
        s.insert(s.end(), p, p + 64);
    }
    s.insert(s.end(), ram + SP - 32, ram + SP + 32);
    return s;
}
static void unsnap(const Case &k, const std::vector<uint8_t> &s)
{
    for (int r = 0; r < 16; r++) memcpy(ram + at(DB, k.dp, 16) + (uint32_t)(r * k.dp), &s[64 * r], 64);
    memcpy(ram + SP - 32, &s[1024], 64);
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
        if (a.fpu.st[i].sig != b.fpu.st[i].sig || a.fpu.st[i].se != b.fpu.st[i].se) snprintf(w, sizeof w, " st%d", i), d += w;
    if (a.fpu.top != b.fpu.top || a.fpu.empty != b.fpu.empty || a.fpu.cw != b.fpu.cw || a.fpu.sw != b.fpu.sw) d += " fpu top/tags/cw/sw";
    if (a.fpu.fop != b.fpu.fop || a.fpu.fip != b.fpu.fip || a.fpu.fdp != b.fpu.fdp) d += " fpu fop/fip/fdp";
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++)
            if (a.xmm[r][l] != b.xmm[r][l]) snprintf(w, sizeof w, " xmm%d[%d] %08x/%08x", r, l, a.xmm[r][l], b.xmm[r][l]), d += w;
    if (a.mxcsr != b.mxcsr) snprintf(w, sizeof w, " mxcsr %08x/%08x", a.mxcsr, b.mxcsr), d += w;
    return d;
}

static uint32_t g_count[2];
static void cases(uint32_t conv, int v)
{
    uint32_t (*const fn)(Cpu &, uint32_t) = v ? hle::native_xmv_rgb32_aff : hle::native_xmv_rgb32_a0;
    const Case ks[] = {{"random, pitches 720 / 360 / 2560", 720, 360, 2560, 0},
                       {"random, odd pitches 723 / 365 / 2564", 723, 365, 2564, 0},
                       {"random, negative pitches (bottom-up)", -720, -360, -2560, 0},
                       {"all 255", 640, 320, 2560, 1},
                       {"all 0", 640, 320, 2560, 2},
                       {"Y 255, U 255: the blue sum passes 2^24 (rounds, PE)", 640, 320, 2560, 3},
                       {"Y 0, U 0, V 255", 640, 320, 2560, 4}};
    int n = 0, bad = 0;
    std::string first;
    for (int rep = 0; rep < 24; rep++)
        for (const Case &k : ks) {
            if (rep && k.fill) continue;
            fill_case(k);
            const Cpu c0 = state(conv, k);
            const std::vector<uint8_t> before = snap(k);
            Cpu ci = c0;
            uint32_t steps = 0;
            while (ci.fault == Fault::None && steps < 100000 && !(ci.eip == RET && ci.r[ESP] == SP + 0x20)) step(ci), steps++;
            const std::vector<uint8_t> after_i = snap(k);
            unsnap(k, before);
            Cpu cn = c0;
            cn.eip = 0xdead0000;  // generated code does not store eip before a native: the native must not read it
            const uint32_t charged = fn(cn, 1u << 30);
            const std::vector<uint8_t> after_n = snap(k);
            std::string d = diff_cpu(cn, ci);
            if (ci.fault != Fault::None) d += " (interpreter fault)";
            if (charged != steps) {
                char w[64];
                snprintf(w, sizeof w, " charge %u / interpreter %u", charged, steps);
                d += w;
            }
            if (after_n != after_i) d += " memory";
            if (k.fill == 3 && !(ci.mxcsr & 0x20)) d += " (the case did not round)";
            if (!rep) g_count[v] = steps;
            n++;
            if (!d.empty() && !bad++) first = std::string(k.what) + ":" + d;
        }
    char w[160];
    snprintf(w, sizeof w, "%s: %d macroblocks (%u guest instructions each), native == interpreter", v ? "alpha 0xFF" : "alpha 0", n, g_count[v]);
    check(!bad, w, bad ? (" -- first: " + first).c_str() : "");

    // refusals: nothing changes
    struct R {
        const char *what;
        void (*edit)(Cpu &);
        uint32_t budget;
    } rs[] = {{"mm5 not the driver's constant", [](Cpu &c) { c.fpu.st[5].sig ^= 1; }, 1u << 30},
              {"xmm7 lane 2 not the driver's constant", [](Cpu &c) { c.xmm[7][2] ^= 0x100; }, 1u << 30},
              {"MXCSR rounding toward zero", [](Cpu &c) { c.mxcsr |= 0x6000; }, 1u << 30},
              {"MXCSR FTZ", [](Cpu &c) { c.mxcsr |= 0x8000; }, 1u << 30},
              {"MXCSR precision exception unmasked", [](Cpu &c) { c.mxcsr &= ~0x1000u; }, 1u << 30},
              {"charge does not fit", [](Cpu &) {}, 100},
              {"destination over the routine's frame", [](Cpu &c) { st32(ram + SP + 24, SP - 0x20); }, 1u << 30},
              {"destination outside RAM", [](Cpu &c) { st32(ram + SP + 24, RAM - 0x100); }, 1u << 30}};
    const Case k = ks[0];
    for (const R &r : rs) {
        fill_case(k);
        Cpu c = state(conv, k);
        r.edit(c);
        const Cpu c0 = c;
        const std::vector<uint8_t> before = snap(k);
        const uint32_t got = fn(c, r.budget);
        check(!got && diff_cpu(c, c0).empty() && snap(k) == before, "refused, nothing changed: ", r.what);
    }
}

static void one(const char *xbe, const std::string &dir, bool want)
{
    printf("XMVCONV %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::XmvBuild b;
    const bool found = hle::xmv_detect(rd, nullptr, exec.data(), exec.size(), b);
    if (!want) return check(!found && !b.why, "no XMV converter");
    char w[96];
    snprintf(w, sizeof w, "both converters found: alpha 0 at %08x, alpha 0xFF at %08x", b.conv[0], b.conv[1]);
    check(found && b.conv[0] && b.conv[1] && !b.why, w);
    if (!found) return;
    hle::xmv_set_build(b);
    // the descriptors in a fresh JIT
    jit::NativeDesc d[hle::XMV_NATIVES];
    const size_t n = hle::xmv_native_descs(b, rd, nullptr, d);
    bool ok = n == 2 && d[0].eip == b.conv[0] && d[1].eip == b.conv[1] && d[0].fn == hle::native_xmv_rgb32_a0 && d[1].fn == hle::native_xmv_rgb32_aff;
    for (size_t i = 0; ok && i < n; i++)
        ok = !strcmp(d[i].group, "xmv") && d[i].flags == jit::NATIVE_DEFAULT_OFF && !memcmp(d[i].sig, ram + d[i].eip, 16) && d[i].tree_n == 1 &&
             d[i].tree[0][0] == d[i].eip + 16 && d[i].tree[0][1] == d[i].eip + hle::XMV_CONV_LEN[i];
    check(ok, "two descriptors: xmv, each its variant's function, off by default, exact, signature and call tree = the routine's bytes");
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
    bool off = J->native_index(b.conv[0]) < 0 && J->native_index(b.conv[1]) < 0;
    J->native_switch("xmv", true);
    bool on = J->native_index(b.conv[0]) == 0 && J->native_index(b.conv[1]) == 1;
    ram[b.conv[1] + 0x1a0] ^= 1;  // inside the inner pixel routine (past the signature)
    const bool treebad = J->native_index(b.conv[1]) < 0;
    ram[b.conv[1] + 0x1a0] ^= 1;
    check(off && on && treebad, "JIT: inactive by default, both after native_switch(xmv), a changed routine byte: inactive");
    for (int v = 0; v < 2; v++) cases(b.conv[v], v);
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: xmvconv_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    for (const char *x : {"hl2/cdrom0/default.xbe", "kotor/cdrom0/default.xbe", "fable/cdrom0/default.xbe", "fable/cdrom0/cdx.xbe"}) one(x, argv[1], true);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "mvc2/cdrom0/default.xbe", "doa3/cdrom0/default.xbe",
                          "jsrf/cdrom0/default.xbe", "hl2/cdrom0/hl2_xbox.xbe"})
        one(x, argv[1], false);
    printf("XMVCONV counts: alpha 0 %u, alpha 0xFF %u (XMV_CONV_COUNT)\n", g_count[0], g_count[1]);
    printf("XMVCONV: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
