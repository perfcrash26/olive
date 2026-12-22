// X2a, the WMV2 check's guest side and its compare (no FFmpeg here; the whole check runs in tests/xmv/qemu.sh):
//   - the frame decode's return site found by its call's code in every XMV build and in no other XBE; plants: a changed
//     byte before and after the call, a callee that is not the frame decode, a second copy (refused);
//   - the descriptor (group xmvchk, off by default, not exact, call tree = the call) and the JIT switch;
//   - the native: always refused, nothing changed, the hook gets the context (esi), the data (edi) and the size
//     ([ebp+8]); no hook: refused;
//   - the plane compare on host buffers (rows, max difference, pitches) and the extradata mapping (as FFmpeg's demuxer).
//   tests/ppc/run.sh xmvchk <games dir>     prints "XMVCHK: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/xmv_natives.h"
#include "host/xmv/xmv_check.h"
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

static uint32_t g_hctx, g_hdata, g_hsize, g_hcalls;
static void hook(uint32_t ctx, uint32_t data, uint32_t size) { g_hctx = ctx, g_hdata = data, g_hsize = size, g_hcalls++; }

static void one(const char *xbe, const std::string &dir, uint32_t want)
{
    printf("XMVCHK %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    const char *why;
    const uint32_t ret = hle::xmv_detect_decode(rd, nullptr, exec.data(), exec.size(), &why);
    if (!want) return check(!ret && !why, "no XMV frame decode call");
    char w[96];
    snprintf(w, sizeof w, "the frame decode returns at %08x (expected %08x)", ret, want);
    check(ret == want, w);
    if (ret != want) return;
    struct P { const char *what; uint32_t off; } ps[] = {{"a byte before the call", (uint32_t)-21 + 3}, {"a byte after the call", 5},
                                                         {"the call's target moved", (uint32_t)-4}};
    for (const P &p : ps) {
        ram[ret + p.off] ^= 0x01;
        const uint32_t r2 = hle::xmv_detect_decode(rd, nullptr, exec.data(), exec.size(), &why);
        ram[ret + p.off] ^= 0x01;
        check(!r2, "plant: not found: ", p.what);
    }
    {
        const uint32_t lo = exec[0].lo + 0x40;
        std::vector<uint8_t> keep(ram + lo, ram + lo + 40);
        memcpy(ram + lo, ram + ret - 21, 33);
        st32(ram + lo + 17, ld32(ram + ret - 4) + (ret - 21) - lo);  // the same callee
        const uint32_t r2 = hle::xmv_detect_decode(rd, nullptr, exec.data(), exec.size(), &why);
        memcpy(ram + lo, keep.data(), keep.size());
        check(!r2 && why, "plant: a second copy of the call: refused");
    }
    jit::NativeDesc d[1];
    const size_t n = hle::xmv_check_desc(ret, rd, nullptr, d);
    check(n == 1 && d[0].eip == ret && d[0].fn == hle::native_xmv_decoded && !strcmp(d[0].group, "xmvchk") &&
              d[0].flags == (jit::NATIVE_NOT_EXACT | jit::NATIVE_DEFAULT_OFF) && !memcmp(d[0].sig, ram + ret, 16) && d[0].tree_n == 1 &&
              d[0].tree[0][0] == ret - 21 && d[0].tree[0][1] == ret,
          "descriptor: xmvchk, off by default, not exact, at the return site, call tree = the call");
    jit::Jit *J = new jit::Jit();
    if (J->init(mm, ram, 0, RAM, 8u << 20)) {
        J->install_natives(d, n);
        const bool off = J->native_index(ret) < 0;
        J->native_switch("xmvchk", true);
        check(off && J->native_index(ret) == 0, "JIT: inactive by default, active after native_switch(xmvchk)");
    }
    delete J;
    // the native: refused, the hook gets esi / edi / [ebp+8]
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = 0x1000 * (i + 1) + 0x123;
    c.r[EBP] = 0x3f00000, c.r[ESI] = 0x2000000, c.r[EDI] = 0x2100004, c.eip = 0xdead0000;
    st32(ram + 0x3f00008, 0x1a2c);
    const Cpu c0 = c;
    hle::xmv_set_decoded_hook(nullptr);
    const uint32_t r0 = hle::native_xmv_decoded(c, 20000);
    hle::xmv_set_decoded_hook(hook);
    g_hcalls = 0;
    const uint32_t r1 = hle::native_xmv_decoded(c, 20000);
    check(!r0 && !r1 && !memcmp(&c, &c0, sizeof c) && g_hcalls == 1 && g_hctx == 0x2000000 && g_hdata == 0x2100004 && g_hsize == 0x1a2c,
          "native: refused, state unchanged; the hook gets context, data and size");
    hle::xmv_set_decoded_hook(nullptr);
}

static void compare_tests()
{
    printf("XMVCHK compare\n");
    std::vector<uint8_t> a(64 * 40), b(80 * 40);
    for (int y = 0; y < 40; y++)
        for (int x = 0; x < 64; x++) a[y * 64 + x] = (uint8_t)(x * 7 + y * 13), b[y * 80 + x] = a[y * 64 + x];
    for (int y = 0; y < 40; y++) b[y * 80 + 70] = 0xEE;  // beyond the width: not compared
    uint64_t rows;
    unsigned md;
    olive::xmvchk::compare(a.data(), 64, b.data(), 80, 64, 40, rows, md);
    check(!rows && !md, "equal planes with different pitches: 0 rows differ");
    b[7 * 80 + 63] += 3, b[30 * 80] -= 9;
    olive::xmvchk::compare(a.data(), 64, b.data(), 80, 64, 40, rows, md);
    check(rows == 2 && md == 9, "two changed samples (last column, first column): 2 rows, max 9");
    // extradata: xmv.c's mapping (bits 0-5 -> 15..10, slices 6-8 -> 9..7)
    check(olive::xmvchk::wmv2_extradata(0x01) == 0x8000 && olive::xmvchk::wmv2_extradata(0x20) == 0x400 &&
              olive::xmvchk::wmv2_extradata(0x1c0) == 0x380 && olive::xmvchk::wmv2_extradata(0x3f | 0x40) == 0xfc80,
          "extradata mapping as FFmpeg's XMV demuxer");
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: xmvchk_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    one("hl2/cdrom0/default.xbe", argv[1], 0x39622);
    one("kotor/cdrom0/default.xbe", argv[1], 0x3622f6);
    one("fable/cdrom0/default.xbe", argv[1], 0x7b89fa);
    one("fable/cdrom0/cdx.xbe", argv[1], 0xe39e0);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "mvc2/cdrom0/default.xbe", "doa3/cdrom0/default.xbe",
                          "jsrf/cdrom0/default.xbe", "hl2/cdrom0/hl2_xbox.xbe"})
        one(x, argv[1], 0);
    compare_tests();
    printf("XMVCHK: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
