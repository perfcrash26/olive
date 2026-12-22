// X2b, the native frame decode's guest side (the FFmpeg part: tests/xmv/x2b_host.cpp; the whole game: tests/xmv/x2b.sh):
//   - the site: the frame decode found by its call's code, the bytes after the return and the clock's head checked (the
//     proof that eax, ecx, edx and the flags are dead at the return) in every XMV build, in no other XBE; plants: a byte
//     after the return, a checked byte of the clock (refused), a masked operand of the clock (still found);
//   - the descriptor (group xmvnative, off by default, not exact, call tree = the checked bytes) and the JIT switch;
//   - the native on a frame set up in guest RAM: the hook gets the packet, the geometry, the flags and both plane sets;
//     taken: only the back planes written, the return (esp + 8, eip = the return site, ebx / esi / edi / ebp kept,
//     eax / ecx / edx 0), charged as the hook says; "not yet": nothing changed but eip = the entry; refused cases
//     (no hook, another return address, a size that is not the header's, planes over the stack, over the context or
//     over each other, a width over the macroblocks, a charge over the budget, a zero charge): nothing changed;
//   - through the JIT: the call at the real call site runs the native and stops at the return site, charged exactly.
//   tests/ppc/run.sh xmvnat <games dir>     prints "XMVNAT: PASS" / "FAIL"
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


// the frame in guest RAM: context, packet (header word before it), planes, the caller's frame and the stack
static const uint32_t CTX = 0x2000000, PKT = 0x2100000, YB = 0x2200000, YS = 0x2300000, SP = 0x3f00000, EBP_ = 0x3f00100, W = 64, H = 48;
static uint32_t g_ret, g_entry;
static void frame_setup(Cpu &c, uint32_t words)
{
    memset(ram + CTX, 0, 0x200);
    st32(ram + CTX + 8, PKT);
    st32(ram + PKT - 4, (words - 1) | 0x420000u);  // size = (header & 0x1ffff) * 4 + 4
    for (uint32_t i = 0; i < words * 4; i++) ram[PKT + i] = (uint8_t)(i * 37 + 5);
    st32(ram + CTX + hle::XMV_CTX_W, W), st32(ram + CTX + hle::XMV_CTX_H, H);
    st32(ram + CTX + hle::XMV_CTX_MBW, W / 16), st32(ram + CTX + hle::XMV_CTX_MBH, H / 16);
    ram[CTX + hle::XMV_CTX_EXT] = 1, ram[CTX + hle::XMV_CTX_EXT + 3] = 1, st32(ram + CTX + hle::XMV_CTX_SLICES, 3);
    const uint32_t yl = W * H, cl = yl / 4;
    const uint32_t back[3] = {YB, YB + 0x10000, YB + 0x20000}, shown[3] = {YS, YS + 0x10000, YS + 0x20000};
    for (int p = 0; p < 3; p++) {
        st32(ram + CTX + hle::XMV_CTX_BACK + 4 * p, back[p]), st32(ram + CTX + hle::XMV_CTX_SHOWN + 4 * p, shown[p]);
        memset(ram + back[p], 0x11, p ? cl : yl), memset(ram + shown[p], 0x22 + p, p ? cl : yl);
    }
    st32(ram + SP, g_ret), st32(ram + SP + 4, CTX);
    st32(ram + EBP_ + 8, words * 4);
    c = Cpu{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = 0x1000 * (i + 1) + 0x77;
    c.r[ESP] = SP, c.r[EBP] = EBP_, c.eip = 0xdead0000, c.eflags = 0x893;
}
static int g_mode = 1, g_calls;
static uint32_t g_charge = 1234;
static hle::XmvFrame g_f;
static int dec_hook(Cpu &, const hle::XmvFrame &f, uint32_t budget, uint32_t &charge)
{
    g_calls++, g_f = f;
    charge = g_charge;
    if (g_mode == 1)
        for (int p = 0; p < 3; p++) memset(f.plane[p], 0x40 + p, f.plane_len[p]);
    return g_mode;
}
static void native_tests()
{
    printf("XMVNAT native\n");
    Cpu c;
    std::vector<uint8_t> before(RAM);
    auto same_ram = [&](std::vector<std::pair<uint32_t, uint32_t>> allowed) {
        for (uint32_t o = 0; o < RAM; o++)
            if (ram[o] != before[o]) {
                bool ok = false;
                for (auto &a : allowed) ok |= o >= a.first && o < a.second;
                if (!ok) return false;
            }
        return true;
    };
    // taken
    frame_setup(c, 30);
    memcpy(before.data(), ram, RAM);
    hle::xmv_set_decode_hook(dec_hook);
    g_mode = 1, g_calls = 0, g_charge = 1234;
    Cpu c0 = c;
    uint32_t r = hle::native_xmv_decode(c, 20000);
    bool planes = true;
    for (int p = 0; p < 3; p++)
        for (uint32_t i = 0; i < (p ? W * H / 4 : W * H); i++) planes &= ram[YB + 0x10000 * p + i] == 0x40 + p;
    check(r == 1234 && g_calls == 1 && c.r[ESP] == SP + 8 && c.eip == g_ret && c.r[EBX] == c0.r[EBX] && c.r[ESI] == c0.r[ESI] &&
              c.r[EDI] == c0.r[EDI] && c.r[EBP] == c0.r[EBP] && !c.r[EAX] && !c.r[ECX] && !c.r[EDX] && planes &&
              same_ram({{YB, YB + 0x30000}, {CTX + 8, CTX + 12}}) && ld32(ram + CTX + 8) == PKT + 120,
          "taken: charged as the hook says, the return (esp + 8, eip, kept registers), only the back planes and the reader's position (data + size) written");
    check(g_f.ctx == CTX && g_f.data == ram + PKT && g_f.size == 120 && g_f.w == (int)W && g_f.h == (int)H && g_f.mbw == 4 && g_f.mbh == 3 &&
              g_f.ypitch == 64 && g_f.uvpitch == 32 && g_f.ext == (1u | 8u | 3u << 6) && g_f.plane[0] == ram + YB && g_f.ref[1] == ram + YS + 0x10000 &&
              g_f.plane_len[0] == W * H && g_f.plane_len[2] == W * H / 4,
          "the hook gets the packet, its size, the geometry, the flags and both plane sets");
    // not yet
    frame_setup(c, 30);
    memcpy(before.data(), ram, RAM);
    g_mode = 2, g_charge = 20000;
    c0 = c;
    r = hle::native_xmv_decode(c, 20000);
    Cpu ce = c0;
    ce.eip = g_entry;
    check(r == 20000 && !memcmp(&c, &ce, sizeof c) && same_ram({}), "not yet: charged, nothing changed but eip = the entry");
    // refused cases
    struct R { const char *what; void (*f)(Cpu &); int mode; uint32_t charge; } rs[] = {
        {"another return address", [](Cpu &) { st32(ram + SP, g_ret + 1); }, 1, 100},
        {"a size that is not the header's", [](Cpu &) { st32(ram + EBP_ + 8, 124); }, 1, 100},
        {"a back plane over the stack", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_BACK, SP - 0x800); }, 1, 100},
        {"a back plane over the context", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_BACK + 8, CTX - 0x100); }, 1, 100},
        {"back planes over each other", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_BACK + 4, YB + 0x100); }, 1, 100},
        {"a width over the macroblocks", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_W, W + 1); }, 1, 100},
        {"over 1200 macroblocks (656x480)", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_W, 656), st32(ram + CTX + hle::XMV_CTX_H, 480), st32(ram + CTX + hle::XMV_CTX_MBW, 41), st32(ram + CTX + hle::XMV_CTX_MBH, 30);
                                                 for (int p = 0; p < 3; p++)  // planes far apart: only the size refuses
                                                     st32(ram + CTX + hle::XMV_CTX_BACK + 4 * p, 0x2400000 + 0x80000 * p), st32(ram + CTX + hle::XMV_CTX_SHOWN + 4 * p, 0x2600000 + 0x80000 * p); }, 1, 100},
        {"a back plane over the context's private tables", [](Cpu &) { st32(ram + CTX + hle::XMV_CTX_BACK + 8, CTX + 0x1000); }, 1, 100},
        {"the hook refuses", [](Cpu &) {}, 0, 100},
        {"a charge over the budget", [](Cpu &) {}, 1, 20001},
        {"a zero charge", [](Cpu &) {}, 1, 0},
    };
    for (const R &x : rs) {
        frame_setup(c, 30);
        x.f(c);
        memcpy(before.data(), ram, RAM);
        g_mode = x.mode, g_charge = x.charge;
        c0 = c;
        const uint32_t rr = hle::native_xmv_decode(c, 20000);
        // a hook that writes and then the native refuses (charge cases): the planes may hold its bytes, never the state
        const bool st = !memcmp(&c, &c0, sizeof c);
        check(!rr && st && (x.mode == 0 || x.charge == 20001 || x.charge == 0 ? true : same_ram({})), "refused, state unchanged: ", x.what);
    }
    hle::xmv_set_decode_hook(nullptr);
    frame_setup(c, 30);
    c0 = c;
    check(!hle::native_xmv_decode(c, 20000) && !memcmp(&c, &c0, sizeof c), "no hook: refused");
}

static void one(const char *xbe, const std::string &dir, uint32_t want_ret, bool jit_run)
{
    printf("XMVNAT %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    const char *why;
    hle::XmvSite s;
    const bool found = hle::xmv_detect_site(rd, nullptr, exec.data(), exec.size(), s, &why);
    if (!want_ret) return check(!found && !why, "no XMV frame decode");
    char w[128];
    snprintf(w, sizeof w, "the frame decode at %08x, return %08x (expected), clock %08x", s.entry, s.ret, s.clock);
    check(found && s.ret == want_ret && s.entry == want_ret + ld32(ram + want_ret - 4) && s.clock, w);
    if (!found) return;
    struct P { const char *what; uint32_t at; bool still; } ps[] = {{"a byte after the return (mov edi)", s.ret + 13, false},
                                                                    {"the push before the clock call", s.ret + 17, false},
                                                                    {"the clock's mov ecx, [esp+4]", s.clock + 13, false},
                                                                    {"the clock's test", s.clock + 18, false},
                                                                    {"the clock's first operand (masked)", s.clock + 2, true}};
    for (const P &p : ps) {
        ram[p.at] ^= 0x01;
        hle::XmvSite s2;
        const bool f2 = hle::xmv_detect_site(rd, nullptr, exec.data(), exec.size(), s2, &why);
        ram[p.at] ^= 0x01;
        check(f2 == p.still, p.still ? "plant: still found: " : "plant: not found: ", p.what);
    }
    {  // every byte: the 19 bytes after the return (to the clock call's operand) and the clock head's opcode bytes are
       // checked, the clock's operands are not
        static const uint8_t fixed[hle::XMV_CLOCK_HEAD] = {1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        std::string bad;
        for (uint32_t i = 0; i < 0x13 + hle::XMV_CLOCK_HEAD; i++) {
            const uint32_t at = i < 0x13 ? s.ret + i : s.clock + (i - 0x13);
            const bool want = i < 0x13 ? false : !fixed[i - 0x13];
            ram[at] ^= 0x10;
            hle::XmvSite s2;
            const bool f2 = hle::xmv_detect_site(rd, nullptr, exec.data(), exec.size(), s2, &why);
            ram[at] ^= 0x10;
            if (f2 != want) bad += " " + std::to_string(i);
        }
        check(bad.empty(), "every byte after the return and of the clock's head: checked exactly where it should be", bad);
    }
    jit::NativeDesc d[1];
    const size_t n = hle::xmv_decode_desc(s, rd, nullptr, d);
    check(n == 1 && d[0].eip == s.entry && d[0].fn == hle::native_xmv_decode && !strcmp(d[0].group, "xmvnative") &&
              d[0].flags == (jit::NATIVE_NOT_EXACT | jit::NATIVE_DEFAULT_OFF) && !memcmp(d[0].sig, ram + s.entry, 16) && d[0].tree_n == 2 &&
              d[0].tree[0][0] == s.ret && d[0].tree[0][1] == s.ret + hle::XMV_SITE_POST && d[0].tree[1][0] == s.clock,
          "descriptor: xmvnative, off by default, not exact, at the entry, call tree = the checked bytes");
    if (!jit_run) return;
    // through the JIT: from the call instruction; the native returns to the return site (budget: the call + the charge)
    g_ret = s.ret, g_entry = s.entry;
    hle::xmv_set_site(s);
    jit::Jit *J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    J->install_natives(d, n);
    const bool off = J->native_index(s.entry) < 0;
    J->native_switch("xmvnative", true);
    check(off && J->native_index(s.entry) == 0, "JIT: inactive by default, active after native_switch(xmvnative)");
    Cpu c;
    frame_setup(c, 30);
    c.r[ESP] = SP + 4;  // the call pushes the return address: [esp] = ret, [esp+4] = the context
    st32(ram + SP + 4, CTX);
    c.r[ESI] = CTX;  // the call site's push esi happened before (the stack holds it)
    c.eip = s.ret - 5;
    hle::xmv_set_decode_hook(dec_hook);
    g_mode = 1, g_calls = 0, g_charge = 2000;
    const uint64_t ran = J->run(c, 2001);
    jit::materialize(c);
    check(g_calls == 1 && ran == 2001 && c.eip == s.ret && c.r[ESP] == SP + 8, "JIT: the call runs the native, which returns to the return site, charged 1 + 2000");
    delete J;
    // installed but off (a fresh JIT: switches apply to blocks compiled after them): the guest's own decode runs
    J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    J->install_natives(d, n);
    frame_setup(c, 30);
    c.r[ESP] = SP + 4, st32(ram + SP + 4, CTX), c.r[ESI] = CTX, c.eip = s.ret - 5;
    g_calls = 0;
    J->run(c, 50);
    char w2[96];
    snprintf(w2, sizeof w2, " (hook calls %d, eip %08x)", g_calls, c.eip);
    check(g_calls == 0 && c.eip != s.ret, "JIT, native off: the guest's decode runs", g_calls || c.eip == s.ret ? w2 : "");
    hle::xmv_set_decode_hook(nullptr);
    delete J;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: xmvnat_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    one("hl2/cdrom0/default.xbe", argv[1], 0x39622, false);
    one("kotor/cdrom0/default.xbe", argv[1], 0x3622f6, false);
    one("fable/cdrom0/default.xbe", argv[1], 0x7b89fa, false);
    one("fable/cdrom0/cdx.xbe", argv[1], 0xe39e0, false);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "mvc2/cdrom0/default.xbe", "doa3/cdrom0/default.xbe",
                          "jsrf/cdrom0/default.xbe", "hl2/cdrom0/hl2_xbox.xbe"})
        one(x, argv[1], 0, false);
    // the native on a frame in RAM, with the HL2 loader's site (its code stays loaded for the JIT run)
    one("hl2/cdrom0/default.xbe", argv[1], 0x39622, false);
    {
        std::vector<hle::BinkRange> exec;
        load(argv[1] + std::string("/hl2/cdrom0/default.xbe"), exec);
        hle::XmvSite s;
        hle::xmv_detect_site(rd, nullptr, exec.data(), exec.size(), s, nullptr);
        hle::xmv_set_site(s);
        g_ret = s.ret, g_entry = s.entry;
        native_tests();
    }
    one("hl2/cdrom0/default.xbe", argv[1], 0x39622, true);
    printf("XMVNAT: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
