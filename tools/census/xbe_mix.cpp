// Static census of x87 / MMX / SSE use per function in an XBE (host tool, no emulation): which functions tier 2 would
// see as x87-only, MMX-only or mixed (the backend refuses mixed x87 + MMX units: scratch/olive-tier2-design.md
// finding P). Functions: tier 2's own scanner (funit/discover) from the entry point and every direct call target in
// the executable sections, plus every pointer into them from the other sections (vtables, callbacks).
//   xbe_mix default.xbe [top-n]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "cpu/x86_decode.h"
#include "jit/funit/discover.h"

using namespace x86;

static std::vector<uint8_t> img;  // the image from base
static uint32_t base;
struct Sect { std::string name; uint32_t va, size; bool exec; };
static std::vector<Sect> sects;

static uint32_t rd32(const std::vector<uint8_t> &d, size_t o) { return o + 4 <= d.size() ? d[o] | d[o + 1] << 8 | d[o + 2] << 16 | (uint32_t)d[o + 3] << 24 : 0; }
static bool in_exec(uint32_t a, uint32_t n)
{
    for (const Sect &s : sects)
        if (s.exec && a >= s.va && (uint64_t)a + n <= (uint64_t)s.va + s.size) return true;  // 64-bit: no wrap
    return false;
}

enum Kind { K_X87 = 1, K_MMX = 2, K_SSE = 4 };
static int kind_of(const Insn &in)
{
    const unsigned o = in.op;
    if (o >= 0xD8 && o <= 0xDF) return K_X87;
    if ((o >= 0x160 && o <= 0x17F) || o == 0x1C4 || o == 0x1C5 || (o >= 0x1D0 && o <= 0x1FF)) return K_MMX;
    if ((o >= 0x110 && o <= 0x117) || (o >= 0x128 && o <= 0x12F) || (o >= 0x150 && o <= 0x15F) || o == 0x1C2 || o == 0x1C6 || o == 0x1AE)
        return K_SSE;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: xbe_mix default.xbe [top-n]\n"); return 2; }
    const int top = argc > 2 ? atoi(argv[2]) : 15;
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> d;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    if (d.size() < 0x178 || memcmp(d.data(), "XBEH", 4)) { fprintf(stderr, "not an XBE\n"); return 2; }
    base = rd32(d, 0x104);
    const uint32_t image_size = rd32(d, 0x10C), nsect = rd32(d, 0x11C), sh = rd32(d, 0x120), ep_enc = rd32(d, 0x128);
    img.assign(image_size, 0);
    memcpy(img.data(), d.data(), std::min<size_t>(rd32(d, 0x108), image_size));
    for (uint32_t i = 0; i < nsect; i++) {
        const size_t h = sh - base + 56 * i;
        const uint32_t flags = rd32(d, h), va = rd32(d, h + 4), vs = rd32(d, h + 8), raw = rd32(d, h + 12), rs = rd32(d, h + 16), na = rd32(d, h + 20);
        if (va < base || va + (uint64_t)vs > base + (uint64_t)image_size || raw + (uint64_t)rs > d.size()) continue;
        memcpy(img.data() + (va - base), d.data() + raw, std::min(rs, vs));
        std::string name;
        for (uint32_t p = na - base; p < img.size() && p < d.size() && d[p]; p++) name += (char)d[p];
        sects.push_back({name, va, vs, (flags & 4) != 0});  // flag 4: executable
    }
    const uint32_t ep = (ep_enc ^ 0xA8FC57ABu) >= base && (ep_enc ^ 0xA8FC57ABu) < base + image_size ? ep_enc ^ 0xA8FC57ABu : ep_enc ^ 0x94859D4Bu;
    const funit::CodeBytes cb = [](uint32_t a, uint32_t n) -> const uint8_t * {
        return in_exec(a, n) ? img.data() + (a - base) : nullptr;
    };
    // seeds: the entry point and every E8 rel32 target that lands in an executable section at a decodable start
    std::vector<uint32_t> seeds = {ep};
    for (const Sect &s : sects) {
        if (!s.exec) continue;
        for (uint32_t a = s.va; a + 5 <= s.va + s.size; a++) {
            const uint8_t *p = img.data() + (a - base);
            if (p[0] != 0xE8) continue;
            const uint32_t t = a + 5 + (p[1] | p[2] << 8 | p[3] << 16 | (uint32_t)p[4] << 24);
            if (in_exec(t, 16)) seeds.push_back(t);
        }
    }
    // and every aligned dword in the other sections that points into an executable one (vtables, callbacks)
    for (const Sect &s : sects) {
        if (s.exec) continue;
        for (uint32_t a = s.va & ~3u; a + 4 <= s.va + s.size; a += 4) {
            const uint32_t t = rd32(img, a - base);
            if (in_exec(t, 16)) seeds.push_back(t);
        }
    }
    std::sort(seeds.begin(), seeds.end());
    seeds.erase(std::unique(seeds.begin(), seeds.end()), seeds.end());
    funit::FunctionMap fm;
    std::map<uint32_t, funit::Function> fns;
    for (uint32_t s : seeds) {  // each alone (a false seed's garbage stays in its own function)
        funit::Function fn;
        fm.scan_function(cb, s, fn);
        if (!fn.truncated && fn.ninsn) fns[s] = fn;
    }
    struct Row { uint32_t entry, ninsn, x87, mmx, sse; };
    std::vector<Row> rows;
    for (auto &kv : fns) {
        Row r{kv.first, 0, 0, 0, 0};
        for (const funit::Block &b : kv.second.blocks)
            for (uint32_t a = b.start; a < b.end;) {
                Insn in{};
                const uint8_t *p = cb(a, 1);
                if (!p || decode(p, std::min<uint32_t>(15, b.end - a), in) != DecodeResult::OK) break;
                const int k = kind_of(in);
                r.ninsn++, r.x87 += k == K_X87, r.mmx += k == K_MMX, r.sse += k == K_SSE;
                a += in.len;
            }
        rows.push_back(r);
    }
    uint64_t cnt[4] = {}, ins[4] = {}, sse_f = 0;  // 0 neither, 1 x87 only, 2 MMX only, 3 mixed
    for (const Row &r : rows) {
        const int c = (r.x87 ? 1 : 0) | (r.mmx ? 2 : 0);
        cnt[c]++, ins[c] += r.ninsn, sse_f += r.sse != 0;
    }
    printf("XBEMIX %s: entry %08x, %zu seeds, %zu functions (truncated scans dropped)\n", argv[1], ep, seeds.size(), rows.size());
    static const char *const N[4] = {"neither", "x87 only", "MMX only", "x87 + MMX (tier 2 refuses)"};
    for (int c = 0; c < 4; c++)
        printf("XBEMIX %-28s %6llu functions %8llu instructions\n", N[c], (unsigned long long)cnt[c], (unsigned long long)ins[c]);
    printf("XBEMIX functions with SSE: %llu\n", (unsigned long long)sse_f);
    std::vector<Row> mixed;
    for (const Row &r : rows)
        if (r.x87 && r.mmx) mixed.push_back(r);
    std::sort(mixed.begin(), mixed.end(), [](const Row &a, const Row &b) { return a.ninsn > b.ninsn; });
    printf("XBEMIX largest mixed functions (entry, instructions, x87, MMX, SSE):\n");
    for (int i = 0; i < top && i < (int)mixed.size(); i++)
        printf("  %08x %6u %5u %5u %5u\n", mixed[i].entry, mixed[i].ninsn, mixed[i].x87, mixed[i].mmx, mixed[i].sse);
    return 0;
}
