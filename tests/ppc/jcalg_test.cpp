// The JCALG1 depacker native (src/hle/jcalg_natives.cpp) against the x86 interpreter. Every XBE given is loaded into
// guest RAM at its addresses and scanned (jcalg_detect); in the XBEs that have the depacker:
//   - detector plants: a changed byte in the anchor and past it, a second copy (refused);
//   - the descriptor in the JIT: off until native_switch("jcalg"), a changed routine byte: inactive;
//   - token streams from the loop head (directed: every token form, the far-offset length classes, refills, mode
//     changes; and random bits), each from random registers and frame locals with a random budget: the native runs, then
//     the interpreter runs as many instructions from the same state; registers, eip, folded flags, the frame, the output
//     window must be equal, and every path must have been taken;
//   - refusals (nothing changed): DF set, the budget below one token, a zero literal width or far-bits count, the end
//     token, the 256-literal block, the output outside RAM or over the frame;
//   - real blocks (the games' packed data, "JC" blocks): the whole call from the entry to its return, once on the
//     interpreter alone and once with the native at the loop head in 20000-instruction slices: the same output, the
//     same end state, the same instruction count.
//   tests/ppc/run.sh jcalg <games dir>     prints "JCALG: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "hle/jcalg_natives.h"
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
static std::vector<uint8_t> slurp(const std::string &path, size_t max = ~(size_t)0)
{
    std::vector<uint8_t> d;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return d;
    uint8_t b[65536];
    for (size_t k; d.size() < max && (k = fread(b, 1, sizeof b, f)) > 0;) d.insert(d.end(), b, b + k);
    fclose(f);
    return d;
}
static bool load(const std::string &path, std::vector<hle::BinkRange> &exec)
{
    const std::vector<uint8_t> d = slurp(path);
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

// guest layout: stack (frame at SP: [SP+0xc] base byte, [SP+0x10] literal bits, [SP+0x14] far bits), the bit stream,
// the output (history below it is random bytes)
static const uint32_t SP = 0x3f00000, STREAM = 0x2000000, OUT = 0x2800000, WIN = 0x800000;

struct Bits {  // MSB first in 32-bit little-endian words (the depacker's order)
    std::vector<uint32_t> w;
    unsigned k = 32;
    void put(uint32_t b)
    {
        if (k == 32) w.push_back(0), k = 0;
        w.back() |= (b & 1) << (31 - k++);
    }
    void put(uint32_t v, unsigned n) { while (n--) put(v >> n); }
    void gamma(uint32_t v)  // v >= 2: the bits after the leading 1, each followed by "more"
    {
        int top = 31;
        while (!(v >> top)) top--;
        for (int i = top - 1; i >= 0; i--) put(v >> i), put(i > 0);
    }
};
// a stream of random token forms (every form, offsets at the length-class edges); l10 / l14 follow the stream's own
// mode changes
static void directed(Bits &b, uint32_t l10, uint32_t l14, int tokens)
{
    for (int t = 0; t < tokens; t++) {
        switch (rnd() % 10) {
        case 0: case 1: b.put(1), b.put(rnd(), l10); break;  // literal
        case 2: b.put(1, 3), b.put(1, 4); break;  // 001 0001: a zero byte
        case 3: b.put(1, 3), b.put(2 + rnd() % 14, 4); break;   // 001 vvvv: one byte back
        case 4: {  // 001 0000 0 w: literal width
            const uint32_t w8 = rnd() & 1;
            b.put(1, 3), b.put(0, 4), b.put(0), b.put(w8);
            if (w8) l10 = 8;
            else b.put(rnd(), 8), l10 = 7;
            break;
        }
        case 5: b.put(0, 3), b.put(1 + rnd() % 127, 7), b.put(rnd(), 2); break;  // near match
        case 6: {  // 000 0000000 ll: new far bits (ll + 3 of them)
            const uint32_t ll = 1 + rnd() % 3;
            b.put(0, 3), b.put(0, 7), b.put(ll, 2);
            const uint32_t v = 1 + rnd() % 12;
            b.put(v, ll + 3);
            if (v) l14 = v;
            break;
        }
        case 7: b.put(0), b.put(1), b.gamma(2), b.gamma(2 + rnd() % 40); break;  // the last offset again
        default: {  // far match: offset near a length-class edge
            static const uint32_t edges[] = {0x7e, 0x7f, 0x80, 0x27e, 0x27f, 0x280, 0x37fe, 0x37ff, 0x3800, 0xffff, 0x10000, 0x10001, 0x5};
            const uint32_t off = edges[rnd() % 13] + (rnd() % 3 == 0 ? rnd() % 64 : 0);
            const uint32_t hi = off >> l14, lo = off & ((1u << l14) - 1);
            b.put(0), b.put(1), b.gamma(hi + 3), b.put(lo, l14), b.gamma(2 + rnd() % 30);
            break;
        }
        }
    }
}

struct St {
    Cpu c;
};
static uint32_t g_head;
static Cpu head_state(uint32_t l10, uint32_t l14)
{
    Cpu c{};
    c.reset();
    c.mem = &mm;
    for (int i = 0; i < 8; i++) c.r[i] = rnd();
    c.r[ESP] = SP, c.eip = g_head, c.r[ESI] = STREAM, c.r[EDI] = OUT + (rnd() & 0xFFFF);
    c.r[EDX] = (rnd() & 3) ? 0x80000000u : (rnd() | 1) << (rnd() % 8);  // a refill first, or bits left over
    if (!c.r[EDX]) c.r[EDX] = 0x80000000u;
    c.r[EBX] = rnd() % 0x2000 + 1;
    c.eflags = 2 | (rnd() & 0x8D5);
    ram[SP + 0xc] = (uint8_t)rnd();
    st32(ram + SP + 0x10, l10), st32(ram + SP + 0x14, l14);
    return c;
}
static void fill_history()
{
    for (uint32_t a = OUT - 0x20000; a < OUT + WIN; a += 4) st32(ram + a, rnd());
}
static void put_stream(const Bits &b, uint32_t pad_words)
{
    for (size_t i = 0; i < b.w.size(); i++) st32(ram + STREAM + 4 * i, b.w[i]);
    for (uint32_t i = 0; i < pad_words; i++) st32(ram + STREAM + 4 * (b.w.size() + i), rnd());
}
static std::vector<uint8_t> snap()
{
    std::vector<uint8_t> s(ram + OUT - 0x20000, ram + OUT + WIN);
    s.insert(s.end(), ram + SP - 0x40, ram + SP + 0x40);
    return s;
}
static void unsnap(const std::vector<uint8_t> &s)
{
    memcpy(ram + OUT - 0x20000, s.data(), 0x20000 + WIN);
    memcpy(ram + SP - 0x40, s.data() + 0x20000 + WIN, 0x80);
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
    return d;
}

// native from c0 with budget, then the interpreter for the charge; "" = equal
static std::string compare(const Cpu &c0, uint32_t budget, uint32_t &charged)
{
    const std::vector<uint8_t> before = snap();
    Cpu cn = c0;
    cn.eip = 0xdead0000;  // generated code does not store eip before a native: the native must not read it
    charged = hle::native_jcalg_loop(cn, budget);
    const std::vector<uint8_t> after_n = snap();
    unsnap(before);
    Cpu ci = c0;
    if (!charged) {
        std::string d = diff_cpu(cn, c0);
        if (after_n != before) d += " memory changed on a refusal";
        return d;
    }
    uint32_t steps = 0;
    while (ci.fault == Fault::None && steps < charged) step(ci), steps++;
    std::string d = diff_cpu(cn, ci);
    if (ci.fault != Fault::None) d += " (interpreter fault)";
    if (charged > budget) d += " (over budget)";
    if (snap() != after_n) d += " memory";
    return d;
}

static void streams()
{
    uint64_t paths0[hle::JC_PATHS];
    memcpy(paths0, hle::jcalg_paths(), sizeof paths0);
    int n = 0, bad = 0, refused = 0;
    uint64_t tok_instr = 0;
    std::string first;
    for (int k = 0; k < 400; k++) {
        const bool random_bits = k % 4 == 3;
        const uint32_t l10 = k % 5 == 4 ? 1 + rnd() % 32 : 7 + (rnd() & 1), l14 = 1 + rnd() % 12;
        Bits b;
        if (!random_bits) directed(b, l10, l14, 20 + rnd() % 300);
        put_stream(b, 4096);
        if (random_bits)
            for (uint32_t i = 0; i < 4096; i++) st32(ram + STREAM + 4 * i, rnd());
        fill_history();
        const Cpu c0 = head_state(l10, l14);
        const uint32_t budget = k % 7 == 0 ? 20000 : 30 + rnd() % 30000;
        uint32_t charged;
        const std::string d = compare(c0, budget, charged);
        n++, refused += !charged, tok_instr += charged;
        if (!d.empty() && !bad++) {
            char w[64];
            snprintf(w, sizeof w, "case %d budget %u charged %u:", k, budget, charged);
            first = w + d;
        }
    }
    char w[160];
    snprintf(w, sizeof w, "%d token streams from the loop head (%d refused at once, %llu instructions run): native == interpreter", n,
             refused, (unsigned long long)tok_instr);
    check(!bad, w, bad ? " -- first: " + first : "");
    static const char *pn[] = {"literal", "zero byte", "short", "width 8", "width 7", "near", "far bits", "last offset", "far"};
    std::string missing;
    for (unsigned p = 0; p < hle::JC_PATHS; p++)
        if (hle::jcalg_paths()[p] == paths0[p]) missing += std::string(" ") + pn[p];
    std::string counts;
    for (unsigned p = 0; p < hle::JC_PATHS; p++) counts += " " + std::to_string(hle::jcalg_paths()[p] - paths0[p]);
    check(missing.empty(), "every token path taken:", counts + (missing.empty() ? "" : " -- missing:" + missing));
}

static void refusals()
{
    struct R {
        const char *what;
        void (*make)(Bits &);
        void (*edit)(Cpu &);
        uint32_t budget;
    } rs[] = {
        {"DF set", [](Bits &b) { directed(b, 8, 8, 50); }, [](Cpu &c) { c.eflags |= F_DF; }, 20000},
        {"budget below the first token", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &) {}, 20},
        {"literal width 0", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &) { st32(ram + SP + 0x10, 0); }, 20000},
        {"literal width 33", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &) { st32(ram + SP + 0x10, 33); }, 20000},
        {"far bits 0", [](Bits &b) { b.put(0), b.put(1), b.gamma(4), b.gamma(3); }, [](Cpu &) { st32(ram + SP + 0x14, 0); }, 20000},
        {"the end token", [](Bits &b) { b.put(0, 3), b.put(0, 7), b.put(0, 2); }, [](Cpu &) {}, 20000},
        {"the 256-literal block", [](Bits &b) { b.put(1, 3), b.put(0, 4), b.put(1); }, [](Cpu &) {}, 20000},
        {"output outside RAM", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &c) { c.r[EDI] = RAM + 0x1000; }, 20000},
        {"output over the frame", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &c) { c.r[EDI] = SP + 0x10; }, 20000},
        {"stream outside RAM", [](Bits &b) { b.put(1), b.put(0x5a, 8); }, [](Cpu &c) { c.r[ESI] = RAM - 2; }, 20000},
        {"copy source outside RAM", [](Bits &b) { b.put(0), b.put(1), b.gamma(2), b.gamma(5); }, [](Cpu &c) { c.r[EBX] = c.r[EDI] + 0x100; }, 20000},
    };
    for (const R &r : rs) {
        Bits b;
        r.make(b);
        put_stream(b, 64);
        fill_history();
        Cpu c = head_state(8, 8);
        c.r[EDX] = 0x80000000u;
        r.edit(c);
        const Cpu c0 = c;
        const std::vector<uint8_t> before = snap();
        const uint32_t got = hle::native_jcalg_loop(c, r.budget);
        check(!got && diff_cpu(c, c0).empty() && snap() == before, "refused, nothing changed: ", r.what);
    }
    // stopping before a token the guest runs, after some it ran: exact up to there
    Bits b;
    directed(b, 8, 8, 30);
    b.put(0, 3), b.put(0, 7), b.put(0, 2);  // the end
    put_stream(b, 64);
    fill_history();
    uint32_t charged;
    const uint64_t end0 = hle::jcalg_stops()[hle::JC_S_END];
    const std::string d = compare(head_state(8, 8), 1u << 30, charged);
    check(d.empty() && charged && hle::jcalg_stops()[hle::JC_S_END] == end0 + 1, "30 tokens then the end: stops at the head before the end token", d);
}

// the games' packed data: "JC" blocks, whole calls
static void real_blocks(const std::string &games)
{
    const std::vector<uint8_t> f = slurp(games + "/hl2/cdrom0/GameMedia/zip0_xbox_english.xz_", 8u << 20);
    std::vector<size_t> at;
    for (size_t i = 0; i + 10 < f.size() && at.size() < 12; i++)
        if (f[i] == 'J' && f[i + 1] == 'C' && le(&f[i + 2]) && le(&f[i + 2]) <= 0x40000) at.push_back(i), i += 64;
    if (at.empty()) return check(false, "no JC block in the packed data");
    const uint32_t SRC = 0x1000000, DST = 0x1800000, RET = 0x3e00000;
    int n = 0, bad = 0;
    uint64_t all = 0, natv = 0;
    std::string first;
    for (size_t k = 0; k < at.size(); k++) {
        const size_t len = std::min<size_t>(f.size() - at[k], 0x40000);
        const uint32_t usize = le(&f[at[k] + 2]);
        auto setup = [&]() {
            memset(ram + SRC, 0, 0x80000), memcpy(ram + SRC, &f[at[k]], len);
            memset(ram + DST, 0xcc, 0x80000);
            Cpu c{};
            c.reset();
            c.mem = &mm;
            c.r[ESP] = SP, c.eip = g_head - hle::JCALG_HEAD, c.eflags = 2;
            st32(ram + SP, RET), st32(ram + SP + 4, SRC), st32(ram + SP + 8, DST);
            return c;
        };
        Cpu ci = setup();
        uint64_t si = 0;
        while (ci.fault == Fault::None && ci.eip != RET && si < 100000000) step(ci), si++;
        const std::vector<uint8_t> out_i(ram + DST, ram + DST + 0x80000);
        Cpu cn = setup();
        uint64_t sn = 0, nat = 0;
        uint32_t slice = 20000;
        while (cn.fault == Fault::None && cn.eip != RET && sn < 100000000) {
            if (!slice) slice = 20000;
            if (cn.eip == g_head) {
                const uint32_t q = hle::native_jcalg_loop(cn, slice);
                if (q) { sn += q, nat += q, slice -= q, jit::materialize(cn); continue; }  // the interpreter reads EFLAGS
            }
            step(cn), sn++, slice--;
        }
        std::string d = diff_cpu(cn, ci);
        if (memcmp(out_i.data(), ram + DST, 0x80000)) d += " output";
        if (sn != si) d += " instructions " + std::to_string(sn) + " / " + std::to_string(si);
        if (ci.fault != Fault::None || ci.r[EAX] != usize) d += " (the guest did not unpack it: eax " + std::to_string(ci.r[EAX]) + ")";
        n++, all += si, natv += nat;
        if (!d.empty() && !bad++) first = "block at " + std::to_string(at[k]) + ":" + d;
    }
    char w[200];
    snprintf(w, sizeof w, "%d real JC blocks, whole calls: same output, end state and count (%llu instructions, %.1f %% in the native)", n,
             (unsigned long long)all, all ? 100.0 * natv / all : 0.0);
    check(!bad, w, bad ? " -- first: " + first : "");

    // the same blocks through the JIT with the native on (jmps into the loop head must reach it, not a superblock):
    // the same output and count as the interpreter, and the native runs most tokens
    if (!J) return;
    bad = 0, first.clear();
    uint64_t tok_slices = 0, tok_jit = 0;
    for (size_t k = 0; k < at.size() && k < 4; k++) {
        const size_t len = std::min<size_t>(f.size() - at[k], 0x40000);
        auto setup = [&]() {
            memset(ram + SRC, 0, 0x80000), memcpy(ram + SRC, &f[at[k]], len);
            memset(ram + DST, 0xcc, 0x80000);
            ram[RET] = 0x0F, ram[RET + 1] = 0x0B;  // ud2: the JIT stops there
            Cpu c{};
            c.reset();
            c.mem = &mm;
            c.r[ESP] = SP, c.eip = g_head - hle::JCALG_HEAD, c.eflags = 2;
            st32(ram + SP, RET), st32(ram + SP + 4, SRC), st32(ram + SP + 8, DST);
            return c;
        };
        Cpu ci = setup();
        uint64_t si = 0;
        while (ci.fault == Fault::None && ci.eip != RET && si < 100000000) step(ci), si++;
        const std::vector<uint8_t> out_i(ram + DST, ram + DST + 0x80000);
        uint64_t t0 = 0;
        for (unsigned p = 0; p < hle::JC_PATHS; p++) t0 += hle::jcalg_paths()[p];
        {  // the token count when every pass enters the native (slices as above)
            Cpu cs = setup();
            uint32_t slice = 20000;
            for (uint64_t q = 0; cs.fault == Fault::None && cs.eip != RET && q < 100000000;) {
                if (!slice) slice = 20000;
                if (cs.eip == g_head)
                    if (const uint32_t r = hle::native_jcalg_loop(cs, slice)) { q += r, slice -= r, jit::materialize(cs); continue; }
                step(cs), q++, slice--;
            }
        }
        uint64_t t1 = 0;
        for (unsigned p = 0; p < hle::JC_PATHS; p++) t1 += hle::jcalg_paths()[p];
        Cpu cj = setup();
        uint64_t sj = 0;
        while (cj.fault == Fault::None && cj.eip != RET && sj < 100000000) sj += J->run(cj, 20000);
        uint64_t t2 = 0;
        for (unsigned p = 0; p < hle::JC_PATHS; p++) t2 += hle::jcalg_paths()[p];
        tok_slices += t1 - t0, tok_jit += t2 - t1;
        jit::materialize(cj);
        std::string d;
        if (cj.eip != RET) d += " did not return";
        if (memcmp(out_i.data(), ram + DST, 0x80000)) d += " output";
        if (sj != si + 1) d += " instructions " + std::to_string(sj) + " / " + std::to_string(si);  // + the ud2 at the return address
        for (int r = 0; r < 8; r++)
            if (r != ESP && cj.r[r] != ci.r[r]) d += " reg" + std::to_string(r);
        if (!d.empty() && !bad++) first = "block " + std::to_string(k) + ":" + d;
    }
    snprintf(w, sizeof w, "JIT with the native on, 4 blocks: same output, registers and count; tokens in the native %llu of %llu", (unsigned long long)tok_jit,
             (unsigned long long)tok_slices);
    check(!bad && tok_jit * 10 >= tok_slices * 9, w, bad ? " -- first: " + first : "");
    // slices: the JIT with the native installed but off, and on: every run() of the same budget ends at the same
    // instruction and eip (the same block shapes: a slice's last block overruns alike), the same output
    jit::NativeDesc d[1];
    hle::jcalg_native_descs(hle::jcalg_build(), rd, nullptr, d);
    bad = 0, first.clear();
    unsigned slices = 0;
    for (size_t k = 0; k < at.size() && k < 3; k++) {
        const size_t len = std::min<size_t>(f.size() - at[k], 0x40000);
        std::vector<uint64_t> seq[2];
        std::vector<uint8_t> out[2];
        for (int on = 0; on < 2; on++) {
            jit::Jit *K = new jit::Jit();
            if (!K->init(mm, ram, 0, RAM, 8u << 20)) return check(false, "JIT init");
            K->install_natives(d, 1);
            K->overrun = true;  // as the machine runs: a slice's last block runs whole, so block shapes decide where it ends
            if (on) K->native_switch("jcalg", true);
            memset(ram + SRC, 0, 0x80000), memcpy(ram + SRC, &f[at[k]], len);
            memset(ram + DST, 0xcc, 0x80000);
            ram[RET] = 0x0F, ram[RET + 1] = 0x0B;
            Cpu c{};
            c.reset();
            c.mem = &mm;
            c.r[ESP] = SP, c.eip = g_head - hle::JCALG_HEAD, c.eflags = 2;
            st32(ram + SP, RET), st32(ram + SP + 4, SRC), st32(ram + SP + 8, DST);
            uint64_t g = 0x1234567;
            for (int i = 0; c.fault == Fault::None && c.eip != RET && i < 200000; i++) {
                g = g * 6364136223846793005ull + 1442695040888963407ull;
                const uint32_t q = i % 3 == 0 ? 20000 : 50 + (uint32_t)(g >> 33) % 5000;
                const uint64_t ran = K->run(c, q);
                seq[on].push_back(ran << 32 | c.eip);
            }
            out[on].assign(ram + DST, ram + DST + 0x80000);
            delete K;
        }
        slices += (unsigned)seq[0].size();
        std::string dd;
        if (seq[0] != seq[1]) {
            size_t i = 0;
            while (i < seq[0].size() && i < seq[1].size() && seq[0][i] == seq[1][i]) i++;
            char x[96];
            snprintf(x, sizeof x, " slice %zu: off %llu at %08x, on %llu at %08x", i, i < seq[0].size() ? (unsigned long long)(seq[0][i] >> 32) : 0ull,
                     i < seq[0].size() ? (unsigned)seq[0][i] : 0u, i < seq[1].size() ? (unsigned long long)(seq[1][i] >> 32) : 0ull,
                     i < seq[1].size() ? (unsigned)seq[1][i] : 0u);
            dd += x;
        }
        if (out[0] != out[1]) dd += " output";
        if (!dd.empty() && !bad++) first = "block " + std::to_string(k) + ":" + dd;
    }
    snprintf(w, sizeof w, "JIT slices (random budgets, overrun as in the machine), native installed off vs on, 3 blocks: %u slices end alike, same output", slices);
    check(!bad, w, bad ? " -- first: " + first : "");
    delete J;  // the deep tests' JIT is gone with its natives (K was the last one run)
    J = nullptr;
}

static void one(const char *xbe, const std::string &dir, uint32_t want, bool deep)
{
    printf("JCALG %s\n", xbe);
    std::vector<hle::BinkRange> exec;
    if (!load(dir + "/" + xbe, exec)) return check(false, "load");
    hle::JcalgBuild b;
    const bool found = hle::jcalg_detect(rd, nullptr, exec.data(), exec.size(), b);
    if (!want) return check(!found && !b.why, "no JCALG1 depacker");
    char w[96];
    snprintf(w, sizeof w, "found at %08x (expected %08x)", b.fn, want);
    check(found && b.fn == want, w);
    if (!found) return;
    // detector plants
    for (uint32_t off : {0x15u, 0x100u, hle::JCALG_LEN - 1}) {
        ram[b.fn + off] ^= 0x10;
        hle::JcalgBuild p;
        const bool f2 = hle::jcalg_detect(rd, nullptr, exec.data(), exec.size(), p);
        ram[b.fn + off] ^= 0x10;
        snprintf(w, sizeof w, "plant: a changed byte at +%x: not found", off);
        check(!f2, w);
    }
    {
        const uint32_t lo = exec[0].lo + 0x10;  // a second copy inside the first executable section
        std::vector<uint8_t> keep(ram + lo, ram + lo + hle::JCALG_LEN);
        memcpy(ram + lo, ram + b.fn, hle::JCALG_LEN);
        hle::JcalgBuild p;
        const bool f2 = hle::jcalg_detect(rd, nullptr, exec.data(), exec.size(), p);
        memcpy(ram + lo, keep.data(), keep.size());
        check(!f2 && p.why, "plant: a second copy: refused");
    }
    hle::jcalg_set_build(b);
    jit::NativeDesc d[1];
    const size_t n = hle::jcalg_native_descs(b, rd, nullptr, d);
    g_head = b.fn + hle::JCALG_HEAD;
    check(n == 1 && d[0].eip == g_head && d[0].fn == hle::native_jcalg_loop && !strcmp(d[0].group, "jcalg") && d[0].flags == (jit::NATIVE_DEFAULT_OFF | jit::NATIVE_JUMP_TARGET) &&
              !memcmp(d[0].sig, ram + g_head, 16) && d[0].tree_n == 1 && d[0].tree[0][0] == b.fn && d[0].tree[0][1] == b.fn + hle::JCALG_LEN,
          "descriptor: jcalg, off by default, exact, at the loop head, call tree = the routine");
    if (!deep) return;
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
    const bool off = J->native_index(g_head) < 0;
    J->native_switch("jcalg", true);
    const bool on = J->native_index(g_head) == 0;
    ram[b.fn + 0x200] ^= 1;
    const bool treebad = J->native_index(g_head) < 0;
    ram[b.fn + 0x200] ^= 1;
    check(off && on && treebad, "JIT: inactive by default, active after native_switch(jcalg), a changed routine byte: inactive");
    streams();
    refusals();
    real_blocks(dir);
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: jcalg_test <games dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram);
    one("hl2/cdrom0/hl2_xbox.xbe", argv[1], 0x5ad3a4, false);
    one("hl2/cdrom0/default.xbe", argv[1], 0x1ce74, true);
    for (const char *x : {"halo/cdrom0/default.xbe", "pgr/cdrom0/default.xbe", "mvc2/cdrom0/default.xbe", "doa3/cdrom0/default.xbe",
                          "jsrf/cdrom0/default.xbe", "kotor/cdrom0/default.xbe", "fable/cdrom0/default.xbe", "fable/cdrom0/cdx.xbe"})
        one(x, argv[1], 0, false);
    printf("JCALG: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
