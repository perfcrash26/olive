// The 5 s lines of the measurement markers texprof (TEXUNW, TEX1E, TEXI8, TEXI8F), vtxprof (VBREUSE, VBKIND, VBDYN,
// VSCONST, VPROG) and x87flow (X87EDGE, X87TRACE, X87SPILL): bench_stats.cpp calls it. Each marker's tables are read as
// plain counters (the submitter / generated code writes them); the previous values are kept here for the window deltas.
#include "app.h"
#include "bench_stats.h"
#include <algorithm>
#include <vector>
#include "jit/x87_flow.h"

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

static void stats_x87flow()
{
    using namespace x86::jit;
    static X87FlowCount *ps, *pc;
    if (!ps) ps = (X87FlowCount *)calloc(X87FLOW_N, sizeof(X87FlowCount)), pc = (X87FlowCount *)calloc(X87FLOW_N, sizeof(X87FlowCount));
    if (!ps || !pc) return;
    const uint32_t ns = std::min(g_x87f_nstart + 1, X87FLOW_N), nc = std::min(g_x87f_ncommit + 1, X87FLOW_N);
    std::vector<X87FlowCount> dS(ns), dC(nc);  // window deltas
    for (uint32_t i = 0; i < ns; i++) {
        const X87FlowCount &e = g_x87f_start[i];
        dS[i] = {e.execs - ps[i].execs, e.live_static - ps[i].live_static, e.live_dyn - ps[i].live_dyn, e.last};
        ps[i] = e;
    }
    for (uint32_t i = 0; i < nc; i++) {
        const X87FlowCount &e = g_x87f_commit[i];
        dC[i] = {e.execs - pc[i].execs, e.live_static - pc[i].live_static, e.live_dyn - pc[i].live_dyn, e.last};
        pc[i] = e;
    }
    char b[300];
    {  // X87EDGE: what follows each commit: a run start with the state still live (static / dynamic edge), a break, nothing
        static uint32_t pbr[7];
        uint64_t commits = 0, st = 0, dy = 0, tail = 0, tail_st = 0, depth[5] = {}, intra = 0, first = 0, load[4] = {}, starts = 0;
        for (uint32_t i = 1; i < nc; i++) {
            const X87FlowCount &c = dC[i];
            commits += c.execs, st += c.live_static, dy += c.live_dyn;
            if (g_x87f_cfact[i].tail) tail += c.execs, tail_st += c.live_static;
            depth[std::min<unsigned>(g_x87f_cfact[i].depth, 4)] += c.live_static;
        }
        commits += dC[0].execs;  // untracked sites (table full)
        for (uint32_t i = 1; i < ns; i++) {
            const X87FlowCount &s = dS[i];
            const X87FlowFact &f = g_x87f_sfact[i];
            starts += s.execs;
            if (!s.live_static) continue;
            load[std::min<unsigned>(f.load, 3)] += s.live_static;
            if (f.item == 0) first += s.live_static;
            const uint32_t pred = s.last & 0xFFFF;
            if (pred && pred < nc && g_x87f_cfact[pred].eip == f.eip && g_x87f_cfact[pred].item <= f.item) intra += s.live_static;
        }
        uint32_t br[7];
        uint64_t brs = 0;
        for (int i = 0; i < 7; i++) br[i] = g_x87ch[3 + i] - pbr[i], pbr[i] = g_x87ch[3 + i], brs += br[i];
        WHBLogPrintf("[olive] X87EDGE commits %llu: into a run static %llu (intra-block %llu, at a block's first insn %llu) dynamic %llu, "
                     "broken %llu (fb %u helper %u mmx %u fsave %u disp %u exit %u inline %u) | starts %llu",
                     (ull)commits, (ull)st, (ull)intra, (ull)first, (ull)dy, (ull)brs, br[0], br[1], br[2], br[3], br[4], br[5], br[6], (ull)starts);
        WHBLogPrintf("[olive] X87EDGE (2) static edges by registers written back 0:%llu 1:%llu 2:%llu 3:%llu 4+:%llu, by registers the "
                     "next run loads 0:%llu 1:%llu 2:%llu 3+:%llu | tail-static commits %llu (static edges from them %llu) | sites %u/%u",
                     (ull)depth[0], (ull)depth[1], (ull)depth[2], (ull)depth[3], (ull)depth[4], (ull)load[0], (ull)load[1], (ull)load[2],
                     (ull)load[3], (ull)tail, (ull)tail_st, ns - 1, nc - 1);
    }
    {  // X87TRACE: chains of runs joined by static edges (each commit's usual next start), heads by executions
        std::vector<std::pair<uint64_t, uint32_t>> heads;
        for (uint32_t i = 1; i < ns; i++)
            if (dS[i].execs && dS[i].live_static * 2 < dS[i].execs) heads.push_back({dS[i].execs, i});
        std::sort(heads.rbegin(), heads.rend());
        int k = 0, shown = 0;
        for (size_t h = 0; h < heads.size() && shown < 16; h++) {
            uint32_t s = heads[h].second, eips[8], len = 0, nx = 0;
            while (s && s < ns && len < 8) {
                bool seen = false;
                for (uint32_t q = 0; q < len; q++) seen |= eips[q] == s;
                if (seen) break;
                eips[len++] = s;
                nx += g_x87f_sfact[s].nx;
                const uint32_t c = g_x87f_sfact[s].pair;
                if (!c || c >= nc || !dC[c].execs || dC[c].live_static * 2 < dC[c].execs) break;
                s = dC[c].last;
            }
            if (shown % 2 == 0) k = snprintf(b, sizeof b, "[olive] X87TRACE (%d) execs/runs/x87 insns a pass:", shown / 2 + 1);
            k += snprintf(b + k, sizeof b - k, " x%llu/%u/%u", (ull)heads[h].first, len, nx);
            for (uint32_t q = 0; q < len; q++) k += snprintf(b + k, sizeof b - k, "%c%x", q ? '>' : ' ', g_x87f_sfact[eips[q]].eip);
            if (++shown % 2 == 0) WHBLogPrintf("%s", b);
        }
        if (shown % 2) WHBLogPrintf("%s", b);
    }
    {  // X87SPILL: FPR pressure inside runs (by executions): most value FPRs at once, loads at entry, write-backs, ends
        uint64_t n = 0, mx[4] = {}, ld = 0, nx = 0, model = 0, blk = 0, wb = 0, wn = 0;
        for (uint32_t i = 1; i < ns; i++) {
            const uint64_t e = dS[i].execs;
            if (!e) continue;
            const X87FlowFact &f = g_x87f_sfact[i];
            n += e, ld += e * f.load, nx += e * f.nx, blk += f.block ? e : 0, model += f.why == 4 ? e : 0;
            mx[f.maxfpr <= 2 ? 0 : f.maxfpr <= 4 ? 1 : f.maxfpr <= 6 ? 2 : 3] += e;
        }
        for (uint32_t i = 1; i < nc; i++) wb += dC[i].execs * g_x87f_cfact[i].depth, wn += dC[i].execs;
        auto t10 = [](uint64_t a, uint64_t d) { return d ? (ull)(a * 10 / d) : 0ull; };
        WHBLogPrintf("[olive] X87SPILL runs %llu (block runs %llu) | most FPRs live 1-2:%llu 3-4:%llu 5-6:%llu 7-8:%llu | loaded at entry %llu.%llu, "
                     "written back %llu.%llu, x87 insns %llu.%llu a run | ended by the stack model %llu (no spills: a run ends instead)",
                     (ull)n, (ull)blk, (ull)mx[0], (ull)mx[1], (ull)mx[2], (ull)mx[3], t10(ld, n) / 10, t10(ld, n) % 10, t10(wb, wn) / 10,
                     t10(wb, wn) % 10, t10(nx, n) / 10, t10(nx, n) % 10, (ull)model);
    }
}

// marker trapprof (B3): signal traps per 5 s, the submitter backlog at each, the wait histogram (count / ms per bucket:
// < 0.25, 0.5, 1, 2, 4, 8, 16, >= 16 ms) and the submitter's work by record type while the parser waited
static void stats_trapprof(olive::Machine &m)
{
    olive::Nv2a &g = m.gpu;
    static uint64_t pn, pw, pb, ph[8], pht[8], pst[16], psn[16], psg;
    static const char *rn[16] = {"pad", "state", "arrays", "program", "tris", "zeta", "colour", "occ",
                                 "report", "sem", "kick", "sync", "vblank", "cpuclear", "?", "?"};
    const uint64_t n = g.tp_n - pn;
    char b[480];
    int k = snprintf(b, sizeof b, "[olive] TRAPPROF traps %llu (with backlog %llu), backlog avg %llu.%llu max %llu records | wait n/ms:",
                     (ull)n, (ull)(g.tp_waited - pw), (ull)(n ? (g.tp_backlog - pb) / n : 0),
                     (ull)(n ? (g.tp_backlog - pb) * 10 / n % 10 : 0), (ull)g.tp_backlog_max);
    for (int i = 0; i < 8; i++) {
        k += snprintf(b + k, sizeof b - k, " %llu/%llu", (ull)(g.tp_hist[i] - ph[i]), (ull)OSTicksToMilliseconds(g.tp_hist_ticks[i] - pht[i]));
        ph[i] = g.tp_hist[i], pht[i] = g.tp_hist_ticks[i];
    }
    k += snprintf(b + k, sizeof b - k, " | sub (ms/n, GPU waits %llu ms):", (ull)OSTicksToMilliseconds(g.sub_tw_gpuwait_ticks - psg));
    for (int t = 0; t < 16; t++) {
        const uint64_t d = g.sub_tw_ticks[t] - pst[t], c = g.sub_tw_n[t] - psn[t];
        if (c && k < 440) k += snprintf(b + k, sizeof b - k, " %s %llu/%llu", rn[t], (ull)OSTicksToMilliseconds(d), (ull)c);
        pst[t] = g.sub_tw_ticks[t], psn[t] = g.sub_tw_n[t];
    }
    WHBLogPrintf("%s", b);
    pn = g.tp_n, pw = g.tp_waited, pb = g.tp_backlog, psg = g.sub_tw_gpuwait_ticks;
    g.tp_backlog_max = 0;
}

void stats_prof(olive::Machine &m)
{
    if (m.gpu.trapprof) stats_trapprof(m);
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    if (gx2.texprof) stats_texprof(m, gx2);
    if (gx2.vtxprof) stats_vtxprof(gx2);
    if (m.jit && m.jit->x87flow) stats_x87flow();
}
