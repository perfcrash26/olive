// The 5 s lines of the measurement markers texprof (TEXUNW, TEX1E, TEXI8, TEXI8F): bench_stats.cpp calls it.
// The tables are read as plain counters (the submitter writes them); the previous values are kept here for the window deltas.
#include "app.h"
#include "bench_stats.h"
#include <algorithm>
#include <vector>

typedef unsigned long long ull;

static void stats_texprof(olive::Machine &m, olive::Gx2Renderer &gx2)
{
    typedef olive::Gx2Renderer::TexProf TP;
    const TP *tab = gx2.texprof_tab;
    if (!tab) return;
    const unsigned N = olive::Gx2Renderer::TEXPROF_N;
    static TP *prev;
    if (!prev) prev = (TP *)calloc(N, sizeof(TP));
    if (!prev) return;
    static uint32_t pflips;
    const uint32_t flips = m.gpu.guest_flips.load(), nfr = flips - pflips;
    pflips = flips;
    struct D { unsigned i; uint64_t uses, unw_n, unw_t, dec_n, dec_t, dswz_t, why[4], chg_n, chg_b, pal; };
    std::vector<D> d;
    for (unsigned i = 0; i < N; i++) {
        const TP &e = tab[i], &p = prev[i];
        if (!e.used) continue;
        D x{i, e.uses - p.uses, e.unw_n - p.unw_n, e.unw_ticks - p.unw_ticks, e.dec_n - p.dec_n, e.dec_ticks - p.dec_ticks,
            e.dswz_ticks - p.dswz_ticks, {}, e.chg_n - p.chg_n, e.chg_bytes - p.chg_bytes, e.pal_chg - p.pal_chg};
        for (int k = 0; k < 4; k++) x.why[k] = e.why[k] - p.why[k];
        if (x.uses || x.unw_n || x.dec_n) d.push_back(x);
    }
    auto tbms = [](uint64_t t) { return (ull)OSTicksToMicroseconds(t) / 1000; };  // timebase / OSTime ticks: the same clock
    char b[300];
    {  // TEXUNW: the not-watchable textures hashed in full at every use, most hash time first (2 lines of 4)
        std::sort(d.begin(), d.end(), [](const D &a, const D &c) { return a.unw_t > c.unw_t; });
        uint64_t tn = 0, tt = 0;
        for (const D &x : d) tn += x.unw_n, tt += x.unw_t;
        for (int line = 0; line < 2; line++) {
            if (line && (d.size() <= 4 || !d[4].unw_n)) break;  // nothing for a second line
            int k = snprintf(b, sizeof b, "[olive] TEXUNW%s", line ? " (2)" : "");
            if (!line) k += snprintf(b + k, sizeof b - k, " %llu hashes %llu ms:", (ull)tn, tbms(tt));
            for (size_t n = line * 4; n < d.size() && n < line * 4u + 4 && d[n].unw_n; n++) {
                const TP &e = tab[d[n].i];
                // address fmt w x h pitch KB / uses ms / target address fmt match(E exact, A same address, P partial) why
                k += snprintf(b + k, sizeof b - k, " %x:%02x:%ux%u:p%u:%uK/%llu/%llu tg%x:%x:%c:%x", e.addr, e.color, e.wh >> 16, e.wh & 0xFFFF,
                              e.pitch, e.bytes >> 10, (ull)d[n].unw_n, tbms(d[n].unw_t), e.tg_addr, e.tg_fmt,
                              e.tg_match == 2 ? 'E' : e.tg_match == 1 ? 'A' : 'P', e.unw_why);
            }
            WHBLogPrintf("%s", b);
        }
    }
    {  // TEX1E: the 0x1E (linear X8R8G8B8) decodes, most time first: why (new / written / palette / over a target)
        std::sort(d.begin(), d.end(), [](const D &a, const D &c) { return a.dec_t > c.dec_t; });
        int k = snprintf(b, sizeof b, "[olive] TEX1E %u frames:", nfr);
        int shown = 0;
        for (const D &x : d) {
            const TP &e = tab[x.i];
            if (e.color != 0x1E || !x.dec_n) continue;
            if (shown++ == 4) break;
            // address w x h KB / decodes (per 100 frames) ms / why new:written:target / unwatched hashes
            k += snprintf(b + k, sizeof b - k, " %x:%ux%u:%uK/%llu(%llu)/%llu/n%llu:w%llu:t%llu/u%llu", e.addr, e.wh >> 16, e.wh & 0xFFFF,
                          e.bytes >> 10, (ull)x.dec_n, nfr ? (ull)(x.dec_n * 100 / nfr) : 0ull, tbms(x.dec_t), (ull)x.why[0], (ull)x.why[1],
                          (ull)x.why[3], (ull)x.unw_n);
        }
        WHBLogPrintf("%s", b);
        // TEXI8: the I8 textures, most decode time first (4 lines of 4): w x h, decodes, bytes changed per diffed rewrite
        // of the bytes, palette changes / distinct palettes, decode ms / 8-bit deswizzle ms
        uint64_t i8n = 0, i8t = 0, i8s = 0;
        int line = 0;
        shown = 0;
        k = 0;
        for (const D &x : d) {
            const TP &e = tab[x.i];
            if (e.color != 0x0B) continue;
            i8n += x.dec_n, i8t += x.dec_t, i8s += x.dswz_t;
            if (!x.dec_n || shown >= 16) continue;
            if (shown % 4 == 0) k = snprintf(b, sizeof b, "[olive] TEXI8 (%d)", ++line);
            k += snprintf(b + k, sizeof b - k, " %x:%ux%u/d%llu/c%llu:%u/p%llu:%u/%llu.%llu:%llu.%llu", e.addr, e.wh >> 16, e.wh & 0xFFFF,
                          (ull)x.dec_n, x.chg_n ? (ull)(x.chg_b / x.chg_n) : 0ull, e.bytes, (ull)x.pal, e.npal,
                          (ull)OSTicksToMicroseconds(x.dec_t) / 1000, (ull)OSTicksToMicroseconds(x.dec_t) / 100 % 10,
                          (ull)OSTicksToMicroseconds(x.dswz_t) / 1000, (ull)OSTicksToMicroseconds(x.dswz_t) / 100 % 10);
            if (++shown % 4 == 0) WHBLogPrintf("%s", b);
        }
        if (shown % 4) WHBLogPrintf("%s", b);
        static uint64_t pb, pm[2], pn[3], pmip, pad[8], pat, pak, pck, pbl;
        WHBLogPrintf("[olive] TEXI8F binds %llu | mag point %llu linear %llu | min point %llu linear %llu mip %llu | mips %llu | "
                     "addr u wrap %llu mirror %llu clamp %llu border %llu ogl %llu | atest %llu akill %llu ckey %llu blend %llu | "
                     "I8 decodes %llu %llu ms deswz8 %llu ms | full %llu shadow %llu KB",
                     (ull)(gx2.i8f_binds - pb), (ull)(gx2.i8f_mag[0] - pm[0]), (ull)(gx2.i8f_mag[1] - pm[1]), (ull)(gx2.i8f_min[0] - pn[0]),
                     (ull)(gx2.i8f_min[1] - pn[1]), (ull)(gx2.i8f_min[2] - pn[2]), (ull)(gx2.i8f_mips - pmip), (ull)(gx2.i8f_addr[1] - pad[1]),
                     (ull)(gx2.i8f_addr[2] - pad[2]), (ull)(gx2.i8f_addr[3] - pad[3]), (ull)(gx2.i8f_addr[4] - pad[4]),
                     (ull)(gx2.i8f_addr[5] - pad[5]), (ull)(gx2.i8f_atest - pat), (ull)(gx2.i8f_akill - pak), (ull)(gx2.i8f_ckey - pck),
                     (ull)(gx2.i8f_blend - pbl), (ull)i8n, tbms(i8t), tbms(i8s), (ull)gx2.texprof_full, (ull)(gx2.texprof_shadow_bytes >> 10));
        pb = gx2.i8f_binds, pm[0] = gx2.i8f_mag[0], pm[1] = gx2.i8f_mag[1];
        for (int i = 0; i < 3; i++) pn[i] = gx2.i8f_min[i];
        for (int i = 0; i < 8; i++) pad[i] = gx2.i8f_addr[i];
        pmip = gx2.i8f_mips, pat = gx2.i8f_atest, pak = gx2.i8f_akill, pck = gx2.i8f_ckey, pbl = gx2.i8f_blend;
    }
    memcpy(prev, tab, N * sizeof(TP));
}

void stats_prof(olive::Machine &m)
{
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    if (gx2.texprof) stats_texprof(m, gx2);
}
