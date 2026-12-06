// The 5 s lines of the measurement markers texprof (TEXUNW, TEX1E, TEXI8, TEXI8F) and vtxprof (VBREUSE, VBKIND, VBDYN,
// VSCONST, VPROG): bench_stats.cpp calls it. Each marker's tables are read as plain counters (the submitter writes
// them); the previous values are kept here for the window deltas.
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

static void stats_vtxprof(olive::Gx2Renderer &gx2)
{
    typedef olive::Gx2Renderer G;
    char b[300];
    {  // VBREUSE: direct-array ranges reused / copied by reason (n/KB), copied ranges whose bytes did not change
        static uint64_t pn[G::VBR_N], pb[G::VBR_N], psn, psb;
        static const char *const wn[G::VBR_N] = {"reused", "new", "changed", "dyn", "full", "small", "target", "nowatch"};
        int k = snprintf(b, sizeof b, "[olive] VBREUSE ranges n/KB:");
        for (int i = 0; i < G::VBR_N; i++) {
            k += snprintf(b + k, sizeof b - k, " %s %llu/%llu", wn[i], (ull)(gx2.vbr_n[i] - pn[i]), (ull)((gx2.vbr_bytes[i] - pb[i]) >> 10));
            pn[i] = gx2.vbr_n[i], pb[i] = gx2.vbr_bytes[i];
        }
        k += snprintf(b + k, sizeof b - k, " | copied but unchanged %llu/%llu | table full %llu shadow %llu KB", (ull)(gx2.vbr_same_n - psn),
                      (ull)((gx2.vbr_same_bytes - psb) >> 10), (ull)gx2.vbd_full, (ull)(gx2.vbd_shadow_bytes >> 10));
        psn = gx2.vbr_same_n, psb = gx2.vbr_same_bytes;
        WHBLogPrintf("%s", b);
    }
    {  // VBKIND: by draw kind (stride, arrays in the range, the first array's GX2 format), most bytes copied first
        static G::VbKind pk[G::VBKIND_N];
        std::vector<std::pair<uint64_t, unsigned>> v;
        for (unsigned i = 0; i < G::VBKIND_N; i++)
            if (gx2.vbk[i].key && gx2.vbk[i].ranges != pk[i].ranges) v.push_back({gx2.vbk[i].bytes - pk[i].bytes, i});
        std::sort(v.rbegin(), v.rend());
        int k = snprintf(b, sizeof b, "[olive] VBKIND stride:arrays:fmt ranges/copied/KB/unchanged:");
        for (size_t n = 0; n < v.size() && n < 6; n++) {
            const G::VbKind &x = gx2.vbk[v[n].second], &p = pk[v[n].second];
            k += snprintf(b + k, sizeof b - k, " %u:%u:%02x %llu/%llu/%llu/%llu", (x.key >> 16) & 0x7FFF, (x.key >> 8) & 0xFF, x.key & 0xFF,
                          (ull)(x.ranges - p.ranges), (ull)(x.copied - p.copied), (ull)((x.bytes - p.bytes) >> 10), (ull)(x.same - p.same));
        }
        memcpy(pk, gx2.vbk, sizeof pk);
        WHBLogPrintf("%s", b);
    }
    if (const G::VbDyn *t = gx2.vbd_tab) {  // VBDYN: copied ranges, most copies first: start+length copies/changed/bytes per change
        static G::VbDyn *pd;
        if (!pd) pd = (G::VbDyn *)calloc(G::VBDYN_N, sizeof(G::VbDyn));
        if (pd) {
            std::vector<std::pair<uint64_t, unsigned>> v;
            for (unsigned i = 0; i < G::VBDYN_N; i++)
                if (t[i].used && t[i].copies != pd[i].copies) v.push_back({t[i].copies - pd[i].copies, i});
            std::sort(v.rbegin(), v.rend());
            for (int line = 0; line < 2; line++) {
                if (line && v.size() <= 4) break;
                int k = snprintf(b, sizeof b, "[olive] VBDYN%s", line ? " (2)" : " start+len copies/changed/bytes a change:");
                for (size_t n = line * 4; n < v.size() && n < line * 4u + 4; n++) {
                    const G::VbDyn &x = t[v[n].second], &p = pd[v[n].second];
                    const uint64_t ch = x.changed - p.changed;
                    k += snprintf(b + k, sizeof b - k, " %x+%u %llu/%llu/%llu", x.lo, x.len, (ull)(x.copies - p.copies), (ull)ch,
                                  ch ? (ull)((x.chg_bytes - p.chg_bytes) / ch) : 0ull);
                }
                WHBLogPrintf("%s", b);
            }
            memcpy(pd, t, G::VBDYN_N * sizeof(G::VbDyn));
        }
    }
    {  // VSCONST: new blocks by reason, reused, words per new block, rows changed per contents block, seen recently
        static uint64_t pn[4], pw, pr, ps, pre;
        uint64_t nn = 0;
        for (int i = 0; i < 4; i++) nn += gx2.vsc_new[i] - pn[i];
        const uint64_t cn = gx2.vsc_new[3] - pn[3];
        WHBLogPrintf("[olive] VSCONST new %llu (none %llu wrap %llu layout %llu contents %llu) reused %llu | words a new block %llu | "
                     "rows changed a contents block %llu.%llu | new equal to one of the last 64 %llu",
                     (ull)nn, (ull)(gx2.vsc_new[0] - pn[0]), (ull)(gx2.vsc_new[1] - pn[1]), (ull)(gx2.vsc_new[2] - pn[2]), (ull)cn,
                     (ull)(gx2.vs_blocks_reused - pre), nn ? (ull)((gx2.vsc_words - pw) / nn) : 0ull,
                     cn ? (ull)((gx2.vsc_rows - pr) / cn) : 0ull, cn ? (ull)((gx2.vsc_rows - pr) * 10 / cn % 10) : 0ull, (ull)(gx2.vsc_seen - ps));
        for (int i = 0; i < 4; i++) pn[i] = gx2.vsc_new[i];
        pw = gx2.vsc_words, pr = gx2.vsc_rows, ps = gx2.vsc_seen, pre = gx2.vs_blocks_reused;
    }
    {  // VPROG: distinct programs drawn in the window, program words rewritten / the same program again, packed records
        static uint64_t pu[G::VPPROF_N], prh, prs, ppk, ppv, ppb, ppt, pdr;
        unsigned distinct = 0;
        uint64_t draws = 0;
        for (unsigned i = 0; i < G::VPPROF_N; i++)
            if (gx2.vpp[i].vh && gx2.vpp[i].uses != pu[i]) distinct++, draws += gx2.vpp[i].uses - pu[i], pu[i] = gx2.vpp[i].uses;
        WHBLogPrintf("[olive] VPROG distinct programs %u in %llu program draws | program words rewritten %llu, same program again %llu | "
                     "compiles %llu | packed-input draws %llu, %llu vertices, %llu KB, %llu ms",
                     distinct, (ull)draws, (ull)(gx2.vp_rehash - prh), (ull)(gx2.vp_rehash_same - prs), (ull)(gx2.vp_compiles() - pdr),
                     (ull)(gx2.vp_packed - ppk), (ull)(gx2.vp_packed_verts - ppv), (ull)((gx2.vp_packed_bytes - ppb) >> 10),
                     (ull)OSTicksToMicroseconds(gx2.vp_pack_ticks - ppt) / 1000);
        prh = gx2.vp_rehash, prs = gx2.vp_rehash_same, ppk = gx2.vp_packed, ppv = gx2.vp_packed_verts, ppb = gx2.vp_packed_bytes;
        ppt = gx2.vp_pack_ticks, pdr = gx2.vp_compiles();
    }
}

void stats_prof(olive::Machine &m)
{
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    if (gx2.texprof) stats_texprof(m, gx2);
    if (gx2.vtxprof) stats_vtxprof(gx2);
}
