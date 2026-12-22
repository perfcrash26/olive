// D2 step 0 (scratch/olive-d2-design.md): Halo's ceiling native ibrceil (src/titles/halo/natives.cpp, TIMING ONLY)
// against the x86 interpreter on the game's own DrawIndexedVertices code. Halo's XBE is loaded into guest RAM at its
// addresses; a fake device (put, reserve limit, flags) and the call's frame as the SetStateVB call leaves it; then
// from 0x1842f0 to the return, once through the interpreter and once through the native, for index counts that take
// each path of the copy (even, odd: the ARRAY_ELEMENT32 tail, below / above the MMX pass size, two 0x3FE-word chunks).
//   - the interpreter's push words are BEGIN(prim), the chunk headers with exactly the indices, END(0) (the setup is
//     right; the words D2's private method must stand for);
//   - the native writes BEGIN(prim), END(0) only (4 words, put + 16);
//   - both leave the same eip, esp, ebx / esi / edi / ebp, eax, flags word (+0xc, 0x1800 cleared) and ZF / SF / PF /
//     CF / OF; the charge (ibr_charge) within 25 % of the interpreter's instruction count;
//   - refusals change nothing: fence flag (0x1000), ring full, charge does not fit, frame / device outside RAM;
//   - the JIT: off by default, on with native_switch("halo.ibrceil"), a changed byte in the call: inactive.
//   tests/ppc/run.sh ibr <games dir>     prints "IBR: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/jit.h"
#include "titles/halo/halo.h"
#include "common/index_ring.h"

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
static void sle(uint32_t a, uint32_t v) { ram[a] = (uint8_t)v, ram[a + 1] = (uint8_t)(v >> 8), ram[a + 2] = (uint8_t)(v >> 16), ram[a + 3] = (uint8_t)(v >> 24); }
static uint32_t gle(uint32_t a) { return le(ram + a); }
static bool load(const std::string &path)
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
    for (uint32_t i = 0; i < ns; i++) {
        const uint8_t *h = &d[sh + 56 * i];
        const uint32_t va = le(h + 4), vs = le(h + 8), raw = le(h + 12), rs = le(h + 16);
        if (va + (uint64_t)vs > RAM || raw + (uint64_t)rs > d.size()) return false;
        memcpy(ram + va, &d[raw], rs < vs ? rs : vs);
    }
    return true;
}
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd()
{
    g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}

static const uint32_t ENTRY = 0x1842f0, DEV = 0x3800000, PB = 0x3900000, IDX = 0x3a00000, FRAME = 0x3f00000, RET = 0x3e00000;
static const uint32_t PRIM = 5;  // triangle list
// the state at 0x1842f0 for `count` indices; lim: the device's reserve limit
static Cpu state(uint32_t count, uint32_t flags, uint32_t lim)
{
    memset(ram + PB - 0x1000, 0xCD, 0x20000);
    for (uint32_t i = 0; i < count; i++) ram[IDX + 2 * i] = (uint8_t)rnd(), ram[IDX + 2 * i + 1] = (uint8_t)rnd();
    sle(DEV, PB), sle(DEV + 4, lim), sle(DEV + 0xc, flags);
    const uint32_t saved[3] = {rnd(), rnd(), rnd()};  // edi, esi, ebx as the call's caller had them
    sle(FRAME - 0x14, saved[0]), sle(FRAME - 0x10, saved[1]), sle(FRAME - 0xc, saved[2]), sle(FRAME - 8, DEV), sle(FRAME - 4, rnd());
    sle(FRAME, FRAME + 0x100), sle(FRAME + 4, RET), sle(FRAME + 8, PRIM), sle(FRAME + 0xc, count), sle(FRAME + 0x10, IDX);
    Cpu c{};
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESI] = DEV, c.r[EBP] = FRAME, c.r[ESP] = FRAME - 0x14, c.eip = ENTRY;
    c.mxcsr = 0x1F80;
    return c;
}
// the guest's push words from PB to put: BEGIN(prim), the indices (chunk headers 0x40001800 | n << 18 and the
// ARRAY_ELEMENT32 tail), END(0); "" when they are exactly that with these indices
static std::string guest_words(uint32_t count)
{
    const uint32_t put = gle(DEV);
    std::vector<uint32_t> w;
    for (uint32_t a = PB; a < put; a += 4) w.push_back(gle(a));
    std::vector<uint16_t> got;
    size_t i = 0;
    if (w.size() < 4 || w[0] != 0x417fc || w[1] != PRIM) return " no BEGIN(prim)";
    for (i = 2; i + 2 < w.size();) {
        const uint32_t h = w[i];
        if ((h & 0xE003FFFF) == 0x40001800) {  // non-increasing ARRAY_ELEMENT16, n words
            const uint32_t n = (h >> 18) & 0x7FF;
            if (i + 1 + n > w.size()) return " chunk past put";
            for (uint32_t k = 0; k < n; k++) got.push_back((uint16_t)w[i + 1 + k]), got.push_back((uint16_t)(w[i + 1 + k] >> 16));
            i += 1 + n;
        } else if (h == 0x41808) {  // one ARRAY_ELEMENT32
            got.push_back((uint16_t)w[i + 1]);
            i += 2;
        } else
            return " unexpected word";
    }
    if (i + 2 != w.size() || w[i] != 0x417fc || w[i + 1] != 0) return " no END(0)";
    if (got.size() != count) return " " + std::to_string(got.size()) + " indices";
    for (uint32_t k = 0; k < count; k++)
        if (got[k] != (uint16_t)(ram[IDX + 2 * k] | ram[IDX + 2 * k + 1] << 8)) return " index " + std::to_string(k);
    return "";
}
static std::string diff(Cpu a, Cpu b)  // the state both must agree on
{
    jit::materialize(a), jit::materialize(b);
    std::string d;
    char w[96];
    const char *rn[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    for (int i : {EAX, EBX, ESP, EBP, ESI, EDI})
        if (a.r[i] != b.r[i]) snprintf(w, sizeof w, " %s %08x/%08x", rn[i], a.r[i], b.r[i]), d += w;
    if (a.eip != b.eip) snprintf(w, sizeof w, " eip %08x/%08x", a.eip, b.eip), d += w;
    const uint32_t fl = 0x8D5 & ~0x10u;  // CF PF ZF SF OF (AF undefined after and)
    if ((a.eflags & fl) != (b.eflags & fl)) snprintf(w, sizeof w, " eflags %08x/%08x", a.eflags, b.eflags), d += w;
    return d;
}

static olive::IndexRing g_ring;
// ibr 0: the ceiling ibrceil, 1: ibr (indices through the ring)
static void cases(int ibr)
{
    const uint32_t counts[] = {6, 7, 30, 64, 65, 200, 480, 481, 0x7FC, 0x7FD, 0x1000, 0x1003};
    for (uint32_t count : counts) {
        const uint32_t flags = (rnd() & ~0x1000u) | 0x800;
        const uint64_t seed = g_rng;
        const Cpu c0 = state(count, flags, PB + 0x10000);
        Cpu ci = c0;
        uint32_t steps = 0;
        while (ci.fault == Fault::None && steps < 200000 && !(ci.eip == RET && ci.r[ESP] == FRAME + 0x14)) step(ci), steps++;
        std::string d = ci.fault != Fault::None ? " interpreter fault" : "";
        d += guest_words(count);
        const uint32_t gflags = gle(DEV + 0xc);
        if (gflags != (flags & ~0x1800u)) d += " guest flags word";
        // the native from the same state
        g_rng = seed;  // the same indices and saved registers
        const Cpu cs = state(count, flags, PB + 0x10000);
        Cpu cn = cs;
        cn.r[EAX] = ci.r[EAX] ^ 1;  // must be the native's own result
        cn.eip = 0xdead0000;        // generated code does not store eip before a native
        const uint32_t charged = ibr ? titles::halo::native_ibr(cn, 1u << 30) : titles::halo::native_ibrceil(cn, 1u << 30);
        if (!charged) d += " native refused";
        d += diff(ci, cn);
        if (!ibr) {
            if (gle(DEV) != PB + 16 || gle(PB) != 0x417fc || gle(PB + 4) != PRIM || gle(PB + 8) != 0x417fc || gle(PB + 12) != 0) d += " native words";
            if (gle(PB + 16) != 0xCDCDCDCD) d += " native wrote past put";
        } else {  // BEGIN(prim), IDXREF(word), END(0); the ring gives back exactly the guest's indices
            const uint32_t w = gle(PB + 12);
            if (gle(DEV) != PB + 24 || gle(PB) != 0x417fc || gle(PB + 4) != PRIM || gle(PB + 8) != (1u << 18 | olive::K_OLIVE_IDXREF) ||
                gle(PB + 16) != 0x417fc || gle(PB + 20) != 0)
                d += " native words";
            if (gle(PB + 24) != 0xCDCDCDCD) d += " native wrote past put";
            std::vector<uint32_t> got;
            if (!g_ring.take(w, [&](uint32_t x) { got.push_back(x); })) d += " ring word refused";
            bool same = got.size() == count;
            for (uint32_t k = 0; same && k < count; k++) same = got[k] == (uint32_t)(ram[IDX + 2 * k] | ram[IDX + 2 * k + 1] << 8);
            if (!same) d += " ring indices";
        }
        if (gle(DEV + 0xc) != gflags) d += " native flags word";
        const double r = (double)charged / (steps ? steps : 1);
        if (r < 0.75 || r > 1.25) d += " charge";
        char w[160];
        snprintf(w, sizeof w, "%s count %u: guest words exact, native %s, same registers / flags (charge %u, interpreter %u)", ibr ? "ibr" : "ibrceil", count,
                 ibr ? "BEGIN / ring word / END, ring = the guest's indices" : "BEGIN / END", charged, steps);
        check(d.empty(), w, d);
    }
}

static void refusals(int ibr)
{
    struct R {
        const char *what;
        uint32_t flags, lim, budget;
        uint32_t ebp;  // 0: the frame at FRAME
        uint32_t esi;  // 0: DEV
    } rs[] = {{"fence flag (0x1000)", 0x1800, PB + 0x10000, 1u << 30, 0, 0},
              {"ring full (put + 16 >= limit + 0x200)", 0x800, PB - 0x1F0, 1u << 30, 0, 0},
              {"charge does not fit", 0x800, PB + 0x10000, 50, 0, 0},
              {"frame outside RAM", 0x800, PB + 0x10000, 1u << 30, RAM + 0x100, 0},
              {"device outside RAM", 0x800, PB + 0x10000, 1u << 30, 0, RAM + 0x40},
              {"ibr: no index ring", 0x800, PB + 0x10000, 1u << 30, 0, 0},
              {"ibr: the index ring full", 0x800, PB + 0x10000, 1u << 30, 0, 0},
              {"ibr: count 0", 0x800, PB + 0x10000, 1u << 30, 0, 0}};
    for (const R &k : rs) {
        const bool only_ibr = !strncmp(k.what, "ibr:", 4);
        if (only_ibr && !ibr) continue;
        Cpu c = state(strstr(k.what, "count 0") ? 0 : 64, k.flags, k.lim);
        olive::IndexRing full;
        if (strstr(k.what, "no index ring")) olive::g_index_ring = nullptr;
        if (strstr(k.what, "ring full")) {
            static std::vector<uint8_t> z(2 * (olive::IndexRing::CAP - 10));
            full.put(z.data(), olive::IndexRing::CAP - 10);
            olive::g_index_ring = &full;
        }
        const uint32_t used = olive::g_index_ring ? olive::g_index_ring->used() : 0;
        if (k.ebp) c.r[EBP] = k.ebp;
        if (k.esi) c.r[ESI] = k.esi;
        const Cpu c0 = c;
        std::vector<uint8_t> dev(ram + DEV, ram + DEV + 16), pb(ram + PB - 64, ram + PB + 64);
        const uint32_t n = ibr ? titles::halo::native_ibr(c, k.budget) : titles::halo::native_ibrceil(c, k.budget);
        const bool same = !memcmp(&c, &c0, sizeof c) && !memcmp(dev.data(), ram + DEV, 16) && !memcmp(pb.data(), ram + PB - 64, 128) &&
                          (!olive::g_index_ring || olive::g_index_ring->used() == used);
        olive::g_index_ring = &g_ring;
        check(n == 0 && same, (std::string(ibr ? "ibr" : "ibrceil") + " refused, nothing changed: " + k.what).c_str());
    }
}

static void jit_descs()
{
    jit::Jit *J = new jit::Jit();
    if (!J->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
    {  // one run (a ud2) makes J the JIT the natives' store checks ask (native_page_kind)
        Cpu u{};
        u.mem = &mm, u.eip = 0x3d00000, u.r[ESP] = FRAME;
        ram[0x3d00000] = 0x0F, ram[0x3d00001] = 0x0B;
        J->run(u, 10);
    }
    J->install_natives(titles::halo::g_halo_natives, titles::halo::g_halo_natives_n);
    const bool off = J->native_index(ENTRY) < 0;
    J->native_switch("halo.ibr", true);
    const int ix = J->native_index(ENTRY);
    const bool ibr_on = ix >= 0 && titles::halo::g_halo_natives[ix].fn == titles::halo::native_ibr;
    J->native_switch("halo.ibr", false);
    J->native_switch("halo.ibrceil", true);
    const bool on = J->native_index(ENTRY) >= 0;
    ram[0x184400] ^= 1;  // inside the call, past the signature (the MMX pass)
    const bool treebad = J->native_index(ENTRY) < 0;
    ram[0x184400] ^= 1;
    check(off && on && treebad && ibr_on, "JIT: off by default, on after native_switch(halo.ibrceil) / (halo.ibr), a changed byte in the call: inactive");
    delete J;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: ibr_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    if (!load(std::string(argv[1]) + "/halo/cdrom0/default.xbe")) return printf("IBR: FAIL (no halo/cdrom0/default.xbe)\n"), 1;
    static const uint8_t sig[16] = {0x8b, 0x46, 0x0c, 0x68, 0x09, 0x02, 0x00, 0x00, 0x0d, 0x00, 0x08, 0x00, 0x00, 0x56, 0x89, 0x46};
    check(!memcmp(ram + ENTRY, sig, 16), "Halo's DrawIndexedVertices at 0x1842f0 (its signature)");
    olive::g_index_ring = &g_ring;
    for (int ibr = 0; ibr < 2; ibr++) cases(ibr), refusals(ibr);
    jit_descs();
    printf("IBR: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
