// Unit test of the Bink 1 detector (src/hle/bink_detect.cpp) on real XBEs: every XBE given is loaded the way
// Machine::load_xbe lays out its sections, then scanned (executable sections only).
//  - the builds listed below must be found with exactly these addresses (Halo's: the addresses its title table held
//    before, and its row loop's FNV the one bink_natives.cpp checked; the others: found with capstone,
//    scratch/olive-bink-generic-report.md);
//  - an XBE with ExpandBink but another build (Fable's cdx.xbe, Bink 2002) must be refused with a reason;
//  - every other XBE: no Bink;
//  - plants on Halo's image: one byte changed in each piece (outside its wildcards) must make the detector refuse or
//    miss; a byte changed inside a wildcard that only holds an address the natives do not use must not.
//   tests/bink/detect.sh <games dir>      prints "BINKDETECT: PASS" / "FAIL"
#include "hle/bink_detect.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using x86::hle::BinkBuild;
using x86::hle::BinkRange;

struct Image {
    uint32_t base = 0x10000, size = 0;
    std::vector<uint8_t> mem;
    std::vector<BinkRange> exec;
};
static uint32_t le(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static bool load(const std::string &path, Image &im)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> d;
    uint8_t b[65536];
    for (size_t k; (k = fread(b, 1, sizeof b, f)) > 0;) d.insert(d.end(), b, b + k);
    fclose(f);
    if (d.size() < 0x178 || memcmp(d.data(), "XBEH", 4)) return false;
    im.base = le(&d[0x104]), im.size = le(&d[0x10c]);
    im.mem.assign(im.size, 0);
    const uint32_t ns = le(&d[0x11c]), sh = le(&d[0x120]) - im.base;
    for (uint32_t i = 0; i < ns; i++) {
        const uint8_t *h = &d[sh + 56 * i];
        const uint32_t fl = le(h), va = le(h + 4), vs = le(h + 8), raw = le(h + 12), rs = le(h + 16);
        if (va - im.base + (uint64_t)vs > im.size || raw + (uint64_t)rs > d.size()) return false;
        memcpy(&im.mem[va - im.base], &d[raw], rs < vs ? rs : vs);
        if (fl & 4) im.exec.push_back({va, va + vs});  // executable
    }
    return true;
}
static const uint8_t *rd(void *ctx, uint32_t va, uint32_t n)
{
    Image &im = *(Image *)ctx;
    return va >= im.base && va - im.base + (uint64_t)n <= im.size ? &im.mem[va - im.base] : nullptr;
}
static bool detect(Image &im, BinkBuild &b) { return x86::hle::bink_detect(rd, &im, im.exec.data(), im.exec.size(), b); }

struct Want {
    const char *xbe;
    uint32_t expand, expand_ret, copy32, copy32_ret, open, close, frame_off, flag, ub, ug, vg, vr, ysub, ymul, bias, row0, row1, fnv0;
    uint32_t rowg;  // the row functions' pointer block (both known whole: their exact natives)
    uint32_t idct, idct_put;  // the IDCTs (known whole: their exact natives)
};
// fnv0: Halo's is the constant bink_natives.cpp checked over 0x1c8ec0..0x1c90ea; others 0 (not compared)
static const Want WANT[] = {
    {"halo/cdrom0/default.xbe", 0x1bf9c0, 0x1b7e29, 0x1c8e20, 0x1b7675, 0x1b83c0, 0x1b9180, 0x2ac, 0x3b0908, 0x26f5c0, 0x26fdc0,
     0x26f9c0, 0x2701c0, 0x1f2578, 0x1f2580, 0x1f2588, 0x1c8ec0, 0x1c9110, 0x4440bb55, 0x26e578, 0x1c6890, 0x1c5830},
    {"pgr/cdrom0/default.xbe", 0x1279a0, 0x120489, 0x1316e0, 0x11fcd5, 0x120a20, 0x1217e0, 0x2ac, 0, 0, 0, 0, 0, 0, 0, 0, 0x131780, 0x1319d0, 0, 0x2aad10, 0x12f160, 0x12e100},
    {"halo/cdrom0/xdemos/XDemos.xbe", 0x03be10, 0x02f179, 0x034d60, 0x02e9c5, 0x030500, 0x031390, 0x2ac, 0, 0, 0, 0, 0, 0, 0, 0, 0x0462d0, 0x046520, 0, 0x0f3f18, 0x047aa0, 0x046a10},
    {"pgr/cdrom0/XDemos/XDemos.xbe", 0x03b840, 0x02eba9, 0x034790, 0x02e3f5, 0x02ff30, 0x030dc0, 0x2ac, 0, 0, 0, 0, 0, 0, 0, 0, 0x045d00, 0x045f50, 0, 0x0f5478, 0x0474d0, 0x046440},
    {"pgr/cdrom0/XDemos/Frenzy/FuzionFrenzyDemo.xbe", 0x0647c0, 0x058b09, 0x05d830, 0x058355, 0x059270, 0x05a030, 0x2ac, 0, 0, 0, 0, 0, 0, 0, 0,
     0x06d560, 0x06d7b0, 0, 0x2e7968, 0x06eb70, 0x06db10},
};
static const char *REFUSED[] = {"fable/cdrom0/cdx.xbe"};
static const char *NONE[] = {"fable/cdrom0/default.xbe", "kotor/cdrom0/default.xbe", "hl2/cdrom0/default.xbe", "hl2/cdrom0/hl2_xbox.xbe",
                             "mvc2/cdrom0/default.xbe", "jsrf/cdrom0/default.xbe", "doa3/cdrom0/default.xbe"};

static int g_bad;
static void check(bool ok, const char *what)
{
    if (!ok) g_bad++;
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
}
static void print(const BinkBuild &b)
{
    printf("  expand %06x ret %06x | copy32 %06x ret %06x | open %06x close %06x | frame +%x flag %06x\n", b.expand, b.expand_ret, b.copy32,
           b.copy32_ret, b.open, b.close, b.frame_off, b.tables_flag);
    printf("  tables ub %06x ug %06x vg %06x vr %06x | ysub %06x ymul %06x bias %06x | rows %06x (fnv %08x) %06x (fnv %08x)\n", b.ub, b.ug,
           b.vg, b.vr, b.ysub, b.ymul, b.bias, b.row[0], b.row_fnv[0], b.row[1], b.row_fnv[1]);
}
static bool eq_or_any(uint32_t got, uint32_t want) { return !want || got == want; }

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: detect_test <games dir>\n"), 2;
    const std::string dir = argv[1];
    Image halo;
    for (const Want &w : WANT) {
        Image im;
        printf("BINKDETECT %s\n", w.xbe);
        if (!load(dir + "/" + w.xbe, im)) { check(false, "load"); continue; }
        BinkBuild b;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = detect(im, b);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        print(b);
        printf("  scan %.1f ms (%zu executable sections)\n", ms, im.exec.size());
        check(ok && b.found(), b.why ? b.why : "found");
        check(b.expand == w.expand && b.expand_ret == w.expand_ret && b.copy32 == w.copy32 && b.copy32_ret == w.copy32_ret && b.open == w.open &&
                  b.close == w.close && b.frame_off == w.frame_off && b.row[0] == w.row0 && b.row[1] == w.row1,
              "entry points, return sites, frame field, row loops as expected");
        check(eq_or_any(b.tables_flag, w.flag) && eq_or_any(b.ub, w.ub) && eq_or_any(b.ug, w.ug) && eq_or_any(b.vg, w.vg) && eq_or_any(b.vr, w.vr) &&
                  eq_or_any(b.ysub, w.ysub) && eq_or_any(b.ymul, w.ymul) && eq_or_any(b.bias, w.bias) && eq_or_any(b.row_fnv[0], w.fnv0),
              "tables, constants, flag (Halo: the old title table's)");
        // the tables and constants are in the image's data, the flag too; the constants hold Halo's values
        const uint8_t *ys = rd(&im, b.ysub, 8), *ym = rd(&im, b.ymul, 8), *bi = rd(&im, b.bias, 8);
        check(ys && ym && bi && le(ys) == 0x00100010 && le(ym) == 0x4a854a85 && le(bi) == 0x7f007f00, "constants 0x10, 0x4a85, 0x7f00 in the image");
        check(rd(&im, b.ub, 1024) && rd(&im, b.ug, 1024) && rd(&im, b.vg, 1024) && rd(&im, b.vr, 1024) && rd(&im, b.tables_flag, 4),
              "tables and flag inside the image");
        check(b.row_exact[0] && b.row_exact[1] && b.rowg == w.rowg, "row functions known whole, pointer block as expected (row natives)");
        check(b.idct == w.idct && b.idct_put == w.idct_put, "both IDCTs known whole where expected (their natives)");
        if (w.fnv0 == 0x4440bb55) halo = im;
    }
    for (const char *x : REFUSED) {
        Image im;
        printf("BINKDETECT %s\n", x);
        if (!load(dir + "/" + x, im)) { check(false, "load"); continue; }
        BinkBuild b;
        const bool ok = detect(im, b);
        printf("  expand %06x: %s\n", b.expand, b.why ? b.why : "-");
        check(!ok && b.expand && b.why, "refused: ExpandBink present, another build");
    }
    for (const char *x : NONE) {
        Image im;
        printf("BINKDETECT %s\n", x);
        if (!load(dir + "/" + x, im)) { check(false, "load"); continue; }
        BinkBuild b;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = detect(im, b);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("  scan %.1f ms\n", ms);
        check(!ok && !b.expand && !b.why, "no Bink");
    }
    // plants on Halo's image: a byte outside the wildcards of each piece (refused or not found), then one inside a
    // wildcard nobody uses (still found)
    if (!halo.size) check(false, "Halo's image for the plants");
    else {
        struct Plant {
            uint32_t va;
            const char *what;
            bool still_found;
        };
        const Plant plants[] = {
            {0x1bf9c0 + 0x10, "ExpandBink byte", false},
            {0x1b7990 + 0x12, "BinkDoFrame's frame field offset", false},
            {0x1b7dd0 + 0x02, "DoFrame call site: FrameNum offset", false},
            {0x1b7dd0 + 0x56, "DoFrame call site: the call's offset (wildcard, used)", false},
            {0x1b7635 + 0x10, "CopyToBuffer call site byte", false},
            {0x1b7635 + 0x3d, "CopyToBuffer call site: the call's offset (wildcard, used)", false},
            {0x1c8e20 + 0x20, "BINK32 converter byte", false},
            {0x1c8e20 + 0x0e, "BINK32 descriptor address (wildcard, used)", false},
            {0x1bae80 + 0x30, "converter setup byte", false},
            {0x1c8ec0 + 0x1fe, "row loop 1 byte (deep in the loop)", false},
            {0x1c8ec0 + 0x4f, "row loop 1: a table reference (wildcard, used: tables differ)", false},
            {0x1c9110 + 0x240, "row loop 2 byte", false},
            {0x1c9110 + 0x14e, "row loop 2: a row pointer reference made a stray address", false},
            {0x1bbb50 + 0x08, "table builder byte", false},
            {0x1b83c0 + 0x30, "BinkOpen byte", false},
            {0x1b9180 + 0x20, "BinkClose byte", false},
            {0x1b83c0 + 0x13, "BinkOpen clear count (wildcard, unused)", true},
            {0x1b9180 + 0x15, "BinkClose call offset (wildcard, unused)", true},
            {0x1bbb50 + 0x02, "table builder: its other global (wildcard, unused)", true},
        };
        for (const Plant &p : plants) {
            Image im = halo;
            uint8_t &x = im.mem[p.va - im.base];
            x ^= p.va == 0x1c9110 + 0x14e ? 0x40 : 0x01;
            BinkBuild b;
            const bool ok = detect(im, b);
            char line[200];
            snprintf(line, sizeof line, "plant %s at %06x: %s (%s)", p.what, p.va, p.still_found ? "still found" : "refused / missed",
                     ok ? "found" : b.why ? b.why : "no Bink");
            check(ok == p.still_found, line);
        }
        // the row functions whole (their exact natives only): a byte past the old row-loop pieces or an operand naming
        // another pointer word / a stray address leaves the build found, that function not exact, the other one exact
        const Plant rowplants[] = {
            {0x1c8ec0 + 0x238, "row function 1 tail: the V pointer word made the U one", true},
            {0x1c8ec0 + 0x241, "row function 1: its ret 4's count", true},
            {0x1c8ec0 + 0x22e, "row function 1 tail: a stray address", true},
            {0x1c9110 + 0x2c4, "row function 2 tail: the U pointer word made the V one", true},
            {0x1c9110 + 0x2b0, "row function 2: a byte in its second loop past the old piece", true},
        };
        for (const Plant &p : rowplants) {
            Image im = halo;
            uint8_t &x = im.mem[p.va - im.base];
            x ^= p.va == 0x1c8ec0 + 0x22e ? 0x40 : 0x04;
            BinkBuild b;
            const bool ok = detect(im, b);
            const int k = p.va >= 0x1c9110;
            char line[200];
            snprintf(line, sizeof line, "plant %s at %06x: build found, function %d not exact, the other exact (%s, exact %d %d)", p.what, p.va,
                     k + 1, ok ? "found" : b.why ? b.why : "no Bink", b.row_exact[0], b.row_exact[1]);
            check(ok && !b.row_exact[k] && b.row_exact[!k], line);
        }
        // the IDCT whole (its exact native only): a changed byte leaves the build found, the IDCT out; its tables'
        // address (+0x1d) is free
        for (uint32_t off : {0x1du, 0x1fu, 0x400u, 0x7a1u}) {
            Image im = halo;
            im.mem[0x1c6890 + off - im.base] ^= 0x08;
            BinkBuild b;
            const bool ok = detect(im, b), free = off < 0x21;
            char line[200];
            snprintf(line, sizeof line, "plant IDCT byte +%x: build found, IDCT %s (%s, idct %06x)", off, free ? "still found (the tables' address)" : "out",
                     ok ? "found" : b.why ? b.why : "no Bink", b.idct);
            check(ok && (free ? b.idct == 0x1c6890 : b.idct == 0) && b.idct_put == 0x1c5830, line);
        }
        {  // the storing IDCT: any byte
            Image im = halo;
            im.mem[0x1c5830 + 0x300 - im.base] ^= 0x08;
            BinkBuild b;
            const bool ok = detect(im, b);
            check(ok && b.idct_put == 0 && b.idct == 0x1c6890, "plant storing IDCT byte +300: build found, it out, the other IDCT found");
        }
        // a second copy of a piece elsewhere in the code (BinkClose, ExpandBink): ambiguous, refused
        for (uint32_t src : {0x1b9180u, 0x1bf9c0u}) {
            Image im = halo;
            memcpy(&im.mem[0x20000 - im.base], &im.mem[src - im.base], 0x40);
            BinkBuild b;
            const bool ok = detect(im, b);
            char line[200];
            snprintf(line, sizeof line, "plant a second copy of %06x at 020000: refused (%s)", src, ok ? "found" : b.why ? b.why : "no Bink");
            check(!ok && b.why, line);
        }
    }
    printf("BINKDETECT: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
