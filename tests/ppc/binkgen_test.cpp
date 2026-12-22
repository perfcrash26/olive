// The Bink natives on any Bink 1 build (src/hle/bink_natives.cpp with src/hle/bink_detect.cpp): every XBE given is
// loaded into guest RAM at its addresses, detected, and its natives built (bink_native_descs) and run on crafted
// guest states with recording hooks (no decoder):
//  1. the descriptors: four, group bink, off by default, not exact, signatures = the image's bytes; in the JIT
//     (install_natives) none is active until native_switch("bink"), then all four; a changed signature byte: none;
//  2. ExpandBink from DoFrame's return site: the hook gets (HBINK, HBINK + 0x0c, width, height); taken: the change mask
//     all 1, eax 0, the stdcall pop (0x38), eip = the return site. Refused (state untouched, hook not called or its
//     refusal kept): another return address; the hook says no;
//  3. the BINK32 copy from CopyToBuffer's return site: the hook gets (HBINK, HBINK + frame_off, the destination, pitch,
//     size) and the tables and constants as the guest holds them (its builder's values, written here); taken: eax 0,
//     pop 0x30, eip = the return site. Refused: tables not built (flag 0), a row loop byte changed, x != 0, another
//     return address;
//  4. BinkOpen: the name (or none for an in-memory header), always refused; BinkClose: the HBINK, always refused.
//   tests/ppc/run.sh binkgen <games dir>     prints "BINKGEN: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "hle/bink_natives.h"
#include "jit/jit.h"

using namespace x86;

static const uint32_t RAM = 64u << 20;
static uint8_t *ram;
static Memory mm;
static jit::Jit *J;  // a new one per XBE (switches only accumulate)
static int g_bad;
static void check(bool ok, const char *what, const char *x = "")
{
    if (!ok) g_bad++;
    printf("  %s %s%s\n", ok ? "ok  " : "FAIL", what, x);
}
static uint32_t le(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static void wr32(uint32_t a, uint32_t v) { st32(ram + a, v); }


// the image as Machine::load_xbe lays it out (identity: guest address = RAM offset)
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

// recording hooks
static struct {
    int expands, copies, opens, closes, copieds;
    uint32_t hb, frame, w, h, pitch;
    uint8_t *dst;
    olive::bink::Tables t;
    std::string name;
    bool named, answer;
} H;
static bool h_expand(uint32_t hb, uint32_t frame, uint32_t w, uint32_t h)
{
    H.expands++, H.hb = hb, H.frame = frame, H.w = w, H.h = h;
    return H.answer;
}
static bool h_copy(uint32_t hb, uint32_t frame, uint8_t *dst, uint32_t pitch, uint32_t w, uint32_t h, const olive::bink::Tables &t, const uint8_t *)
{
    H.copies++, H.hb = hb, H.frame = frame, H.dst = dst, H.pitch = pitch, H.w = w, H.h = h, H.t = t;
    return H.answer;
}
static void h_close(uint32_t hb) { H.closes++, H.hb = hb; }
static void h_open(const char *n)
{
    H.opens++, H.named = n != nullptr, H.name = n ? n : "";
}
static void h_copied() { H.copieds++; }
static const olive::bink::Hooks HOOKS = {h_expand, h_copy, h_close, h_open, h_copied};

static const uint32_t SP = 0x3f00000, HB = 0x3e00000, MASK = 0x3d00000, DST = 0x3000000, NAME = 0x3c00000;
static bool same_cpu(const Cpu &a, const Cpu &b) { return !memcmp(a.r, b.r, sizeof a.r) && a.eip == b.eip; }

static void one(const char *xbe, const std::string &dir)
{
    printf("BINKGEN %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::BinkBuild b;
    if (!hle::bink_detect(rd, nullptr, exec.data(), exec.size(), b)) return check(false, "detect: ", b.why ? b.why : "no Bink");
    hle::bink_set_build(b);
    hle::bink_set_hooks(&HOOKS);
    // 1. descriptors, JIT switch
    jit::NativeDesc d[hle::BINK_NATIVES];
    const size_t n = hle::bink_native_descs(b, rd, nullptr, d);
    bool ok = n == 5;
    for (size_t i = 0; ok && i < n; i++)
        ok = !strcmp(d[i].group, "bink") && d[i].flags == (jit::NATIVE_DEFAULT_OFF | jit::NATIVE_NOT_EXACT) && !memcmp(d[i].sig, ram + d[i].eip, 16);
    ok = ok && d[0].eip == b.expand && d[1].eip == b.copy32 && d[2].eip == b.close && d[3].eip == b.open && d[4].eip == b.copy32_ret;
    check(ok, "five descriptors: bink, off by default, not exact, signatures = the image's bytes");
    delete J;
    J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    {  // one run (a ud2) makes J the JIT the natives' store checks ask (native_page_kind)
        Cpu u{};
        u.mem = &mm, u.eip = 0x3b00000, u.r[ESP] = SP;
        const uint8_t keep[2] = {ram[0x3b00000], ram[0x3b00001]};
        ram[0x3b00000] = 0x0F, ram[0x3b00001] = 0x0B;
        J->run(u, 10);
        ram[0x3b00000] = keep[0], ram[0x3b00001] = keep[1];
    }
    jit::Jit &j = *J;
    j.install_natives(d, n);
    bool off = true, on = true;
    for (size_t i = 0; i < n; i++) off = off && j.native_index(d[i].eip) < 0;
    j.native_switch("bink", true);
    for (size_t i = 0; i < n; i++) on = on && j.native_index(d[i].eip) == (int)i;
    ram[b.copy32 + 5] ^= 1;
    const bool sigbad = j.native_index(b.copy32) < 0;
    ram[b.copy32 + 5] ^= 1;
    check(off && on && sigbad, "JIT: none active by default, all four after native_switch(bink), a changed signature byte: none");
    j.native_switch("bink", false);

    // 2. ExpandBink
    Cpu c{};
    c.mem = &mm;
    auto expand_state = [&](uint32_t ret) {
        memset(&c.r, 0, sizeof c.r);
        c.r[ESP] = SP, c.r[EBX] = HB, c.r[EAX] = 0x1234, c.eip = b.expand;
        wr32(SP, ret);
        for (int a = 1; a <= 14; a++) wr32(SP + 4 * a, 0);
        wr32(SP + 20, MASK), wr32(SP + 32, 640), wr32(SP + 36, 480);
        wr32(HB + 0x0c, 77);
        memset(ram + MASK, 0, 40 * 30);
    };
    H = {}, H.answer = true;
    expand_state(b.expand_ret);
    uint32_t r = hle::native_bink_expand(c, 100000);
    bool mask1 = true;
    for (int i = 0; i < 40 * 30; i++) mask1 = mask1 && ram[MASK + i] == 1;
    check(r && H.expands == 1 && H.hb == HB && H.frame == 77 && H.w == 640 && H.h == 480 && mask1 && c.r[EAX] == 0 &&
              c.r[ESP] == SP + 4 + 0x38 && c.eip == b.expand_ret,
          "ExpandBink taken: hook (HBINK, frame, 640x480), mask all 1, eax 0, ret 0x38 to the return site");
    H = {}, H.answer = true;
    expand_state(b.expand_ret + 1);
    Cpu c0 = c;
    r = hle::native_bink_expand(c, 100000);
    check(!r && !H.expands && same_cpu(c, c0) && !ram[MASK], "ExpandBink from another return address: refused, hook not called");
    H = {}, H.answer = false;
    expand_state(b.expand_ret);
    c0 = c;
    r = hle::native_bink_expand(c, 100000);
    check(!r && H.expands == 1 && same_cpu(c, c0) && !ram[MASK], "ExpandBink the hook refuses: refused, state and mask untouched");

    // 3. the BINK32 copy: the guest's tables as its builder writes them, flag set
    for (int i = 0; i < 256; i++) {
        auto w2 = [&](uint32_t t, int v) { wr32(t + 4 * i, (uint32_t)(uint16_t)v | (uint32_t)(uint16_t)v << 16); };
        w2(b.ub, (i - 128) * 66101 / 32768), w2(b.ug, (128 - i) * 12837 / 32768), w2(b.vg, (128 - i) * 26639 / 32768),
            w2(b.vr, (i - 128) * 52299 / 32768);
    }
    auto copy_state = [&](uint32_t ret, uint32_t x) {
        memset(&c.r, 0, sizeof c.r);
        c.r[ESP] = SP, c.r[ESI] = HB, c.r[EAX] = 0x1234, c.eip = b.copy32;
        wr32(SP, ret);
        for (int a = 1; a <= 12; a++) wr32(SP + 4 * a, 0);
        wr32(SP + 4, DST), wr32(SP + 8, x), wr32(SP + 16, 640 * 4), wr32(SP + 20, 0x3800000), wr32(SP + 40, 640), wr32(SP + 44, 480);
        wr32(HB + b.frame_off, 76), wr32(HB + 0x0c, 77);
        wr32(b.tables_flag, 1);
    };
    H = {}, H.answer = true;
    copy_state(b.copy32_ret, 0);
    r = hle::native_bink_copy32(c, 100000);
    bool tabs = true;
    for (int i = 0; i < 256; i++)
        tabs = tabs && H.t.ub[i][0] == (int16_t)((i - 128) * 66101 / 32768) && H.t.ub[i][1] == H.t.ub[i][0] &&
               H.t.ug[i][0] == (int16_t)((128 - i) * 12837 / 32768) && H.t.vg[i][1] == (int16_t)((128 - i) * 26639 / 32768) &&
               H.t.vr[i][0] == (int16_t)((i - 128) * 52299 / 32768);
    for (int l = 0; l < 4; l++) tabs = tabs && H.t.ysub[l] == 0x10 && H.t.ymul[l] == 0x4a85 && H.t.bias[l] == 0x7f00;
    check(r && H.copies == 1 && H.hb == HB && H.frame == 76 && H.dst == ram + DST && H.pitch == 2560 && H.w == 640 && H.h == 480 && tabs &&
              c.r[EAX] == 0 && c.r[ESP] == SP + 4 + 0x30 && c.eip == b.copy32_ret,
          "BINK32 copy taken: hook (HBINK, the decoded frame, destination, pitch, 640x480), the guest's tables and constants, ret 0x30");
    struct Refuse {
        const char *what;
        uint32_t ret, x, flag;
        int row;
    } refusals[] = {
        {"another return address", b.copy32_ret + 2, 0, 1, -1},
        {"tables not built (flag 0)", b.copy32_ret, 0, 0, -1},
        {"x != 0", b.copy32_ret, 4, 1, -1},
        {"row loop 1 byte changed", b.copy32_ret, 0, 1, 0},
        {"row loop 2 byte changed", b.copy32_ret, 0, 1, 1},
    };
    for (const Refuse &f : refusals) {
        H = {}, H.answer = true;
        copy_state(f.ret, f.x);
        wr32(b.tables_flag, f.flag);
        if (f.row >= 0) ram[b.row[f.row] + 0x100] ^= 0x10;
        c0 = c;
        r = hle::native_bink_copy32(c, 100000);
        if (f.row >= 0) ram[b.row[f.row] + 0x100] ^= 0x10;
        check(!r && !H.copies && same_cpu(c, c0), "BINK32 copy refused: ", f.what);
    }

    // 4. BinkOpen / BinkClose: hooks only
    memcpy(ram + NAME, "d:\\fmv\\intro.bik", 17);
    for (uint32_t flags : {0u, 0x1000000u, 0x4000000u}) {
        H = {};
        memset(&c.r, 0, sizeof c.r);
        c.r[ESP] = SP, c.eip = b.open;
        wr32(SP, 0x12345), wr32(SP + 4, NAME), wr32(SP + 8, flags);
        c0 = c;
        r = hle::native_bink_open(c, 100000);
        const bool named = !(flags & 0x4000000);
        check(!r && H.opens == 1 && H.named == named && (!named || H.name == "d:\\fmv\\intro.bik") && same_cpu(c, c0),
              named ? "BinkOpen: the name to the hook, refused" : "BinkOpen with a header in memory: no name, refused");
    }
    H = {};
    c.r[ESP] = SP, c.eip = b.close;
    wr32(SP + 4, HB);
    c0 = c;
    r = hle::native_bink_close(c, 100000);
    check(!r && H.closes == 1 && H.hb == HB && same_cpu(c, c0), "BinkClose: the HBINK to the hook, refused");

    // 5. the converter's return site: the copied hook, refused
    H = {};
    c.eip = b.copy32_ret;
    c0 = c;
    r = hle::native_bink_copied(c, 100000);
    check(!r && H.copieds == 1 && same_cpu(c, c0), "converter return site: the copied hook, refused");
    H = {};
    c.eip = b.copy32_ret + 1;
    r = hle::native_bink_copied(c, 100000);
    check(!r && !H.copieds, "another eip: no copied hook");
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: binkgen_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "halo/cdrom0/xdemos/XDemos.xbe", "pgr/cdrom0/XDemos/XDemos.xbe",
                          "pgr/cdrom0/XDemos/Frenzy/FuzionFrenzyDemo.xbe"})
        one(x, argv[1]);
    // no build (an XBE without Bink): the natives refuse, no descriptors
    hle::bink_set_build(hle::BinkBuild());
    jit::NativeDesc d[hle::BINK_NATIVES];
    Cpu c{};
    c.mem = &mm, c.r[ESP] = SP;
    check(!hle::bink_native_descs(hle::BinkBuild(), rd, nullptr, d) && !hle::native_bink_expand(c, 1000) && !hle::native_bink_copy32(c, 1000),
          "no build: no descriptors, the natives refuse");
    printf("BINKGEN: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
