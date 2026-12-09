// The 5 s statistics lines of the GPU front end and the GX2 renderer (PUSH, DRAW, GX2CACHE, TEXCACHE, TEXFMT, ...): bench_stats.cpp calls it
#include "hle/titles/mvc2.h"
#include "app.h"
#include "bench_stats.h"
#include <map>
#include "jit/x87_fast.h"
#include "common/ledger.h"
#include "video/wait_probe.h"
#include "video/bink_native.h"

void stats_video(olive::Machine &m, PerfState &ps)
{
    uint64_t &ppush = ps.ppush;
    olive::Gx2Renderer &gx2 = *gx2_renderer();
            {  // P0: inside the pusher (method groups), inside draw() (phases), core and GPU load
                static uint64_t pmt[olive::Nv2a::MG_N], pmc[olive::Nv2a::MG_N], pph[olive::Gx2Renderer::PH_N];
                static uint64_t pidle[3], pbusy, psegs, pinv, pdrop, pdraws, putil_at;
                char b[640];
                int k = snprintf(b, sizeof b, "[olive] PUSH ms (calls):");
                uint64_t in_methods = 0;
                for (int g = 0; g < olive::Nv2a::MG_N; g++) {
                    uint64_t dt = m.gpu.method_ticks[g] - pmt[g];
                    in_methods += dt;
                    k += snprintf(b + k, sizeof b - k, " %s %llu (%llu)", olive::Nv2a::method_group_name(g),
                                  (unsigned long long)OSTicksToMilliseconds(dt), (unsigned long long)(m.gpu.method_calls[g] - pmc[g]));
                    pmt[g] = m.gpu.method_ticks[g], pmc[g] = m.gpu.method_calls[g];
                }
                static uint64_t ppw, pxw, pxs, piw, piv, pkw;  // D5b fast paths, O6 inline arrays, P1 kelvin runs
                WHBLogPrintf("[olive] PUSHFAST plain-run words %llu | xform-run words %llu, unchanged %llu | inline words %llu, vertices %llu | kelvin-run words %llu", (unsigned long long)(m.gpu.plain_words - ppw),
                             (unsigned long long)(m.gpu.xform_words - pxw), (unsigned long long)(m.gpu.xform_same - pxs),
                             (unsigned long long)(m.gpu.inline_words - piw), (unsigned long long)(m.gpu.inline_verts - piv),
                             (unsigned long long)(m.gpu.kelvin_words - pkw));
                pkw = m.gpu.kelvin_words;
                ppw = m.gpu.plain_words, pxw = m.gpu.xform_words, pxs = m.gpu.xform_same, piw = m.gpu.inline_words, piv = m.gpu.inline_verts;
                static uint64_t phwc, pswc, pfb, prtt, pzf, pzd, prd, phct, pzft;
                snprintf(b + k, sizeof b - k, " | loop %llu | clears gpu %llu cpu %llu (last fmt %08x param %02x), zeta %llu of %llu | sw fallbacks %llu | rtt syncs %llu direct %llu", (unsigned long long)OSTicksToMilliseconds(m.gpu.pusher_ticks - ppush > in_methods ? m.gpu.pusher_ticks - ppush - in_methods : 0),
                         (unsigned long long)(m.gpu.hw_clears - phwc), (unsigned long long)(m.gpu.sw_clears - pswc),
                         (unsigned)m.gpu.sw_clear_fmt, (unsigned)(m.gpu.sw_clear_param & 0xFF),
                         (unsigned long long)(m.gpu.zeta_fills - pzf), (unsigned long long)(m.gpu.zeta_deferred - pzd),
                         (unsigned long long)(m.gpu.sw_fallbacks - pfb), (unsigned long long)(gx2.rtt_syncs - prtt),
                         (unsigned long long)(gx2.rtt_direct_binds - prd));
                {  // rt_clean: clean linear targets bound directly (instead of hashed / decoded)
                    static uint64_t prc;
                    if (gx2.rt_clean_binds != prc) WHBLogPrintf("[olive] RTCLEAN binds %llu", (unsigned long long)(gx2.rt_clean_binds - prc));
                    prc = gx2.rt_clean_binds;
                }
                static uint64_t prq, pc16;
                if (gx2.rtt_syncs != prtt || gx2.rtt_quant_draws != prq || gx2.clears16 != pc16)  // render-to-texture: syncs, the rounded copies, the last sync's texture / target
                    WHBLogPrintf("[olive] RTT syncs %llu quant %llu clears16 %llu | last tex fmt %08x %ux%u kind %04x | target %04x %ux%u",
                                 (unsigned long long)(gx2.rtt_syncs - prtt), (unsigned long long)(gx2.rtt_quant_draws - prq),
                                 (unsigned long long)(gx2.clears16 - pc16), (unsigned)gx2.rtt_tex_fmt,
                                 (unsigned)(gx2.rtt_tex_wh >> 16), (unsigned)(gx2.rtt_tex_wh & 0xFFFF), (unsigned)gx2.rtt_tex_kind,
                                 (unsigned)gx2.rtt_tg, (unsigned)(gx2.rtt_tg_wh >> 16), (unsigned)(gx2.rtt_tg_wh & 0xFFFF));
                prq = gx2.rtt_quant_draws, pc16 = gx2.clears16;
                phwc = m.gpu.hw_clears, pswc = m.gpu.sw_clears, pfb = m.gpu.sw_fallbacks, prtt = gx2.rtt_syncs, prd = gx2.rtt_direct_binds;
                pzf = m.gpu.zeta_fills, pzd = m.gpu.zeta_deferred;
                WHBLogPrintf("%s", b);
                {
                    static uint64_t psct, pswt, pst, ppt, ppr, psfs;
                    WHBLogPrintf("[olive] CLEAR ms: gpu colour %llu, guest zeta fills %llu | SYNC ms: total %llu, copies queued %llu, GPU wait %llu | PRESENT ms %llu (reused flushes %llu) | sync flushes skipped %llu",
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.hw_clear_ticks - phct),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.zeta_fill_ticks - pzft),
                                 (unsigned long long)OSTicksToMilliseconds(gx2.sync_ticks - pst),
                                 (unsigned long long)OSTicksToMilliseconds(gx2.sync_copy_ticks - psct),
                                 (unsigned long long)OSTicksToMilliseconds(gx2.sync_wait_ticks - pswt),
                                 (unsigned long long)OSTicksToMilliseconds(gx2.present_ticks - ppt), (unsigned long long)(gx2.present_reuses - ppr),
                                 (unsigned long long)(gx2.sync_flush_skips - psfs));
                    ppt = gx2.present_ticks, ppr = gx2.present_reuses, psfs = gx2.sync_flush_skips;
                    phct = m.gpu.hw_clear_ticks, pzft = m.gpu.zeta_fill_ticks;
                    pst = gx2.sync_ticks, psct = gx2.sync_copy_ticks, pswt = gx2.sync_wait_ticks;
                }
                {  // draws left to the software rasterizer by reason (Gx2Renderer::refused): reason:count/last detail
                    static uint64_t prf[10];
                    static const char *why[10] = {"swizzled", "aa", "occlusion", "cfmt", "nodma", "empty", "target", "texmode", "texkind", "shader"};
                    char rb[300];
                    int rk = snprintf(rb, sizeof rb, "[olive] REFUSE");
                    for (int r = 0; r < 10; r++)
                        if (gx2.refused[r] != prf[r])
                            rk += snprintf(rb + rk, sizeof rb - rk, " %s:%llu/%x", why[r], (unsigned long long)(gx2.refused[r] - prf[r]), gx2.refused_detail[r]);
                    for (int r = 0; r < 10; r++) prf[r] = gx2.refused[r];
                    static uint64_t poq;
                    if (gx2.occlusion_queries != poq)  // draws counted by GX2 occlusion queries
                        rk += snprintf(rb + rk, sizeof rb - rk, " | gpu queries %llu", (unsigned long long)(gx2.occlusion_queries - poq));
                    static uint64_t pqw, pqt;
                    if (gx2.query_waits != pqw)
                        rk += snprintf(rb + rk, sizeof rb - rk, ", waits %llu (%llu ms)", (unsigned long long)(gx2.query_waits - pqw),
                                       (unsigned long long)OSTicksToMilliseconds(gx2.query_wait_ticks - pqt));
                    pqw = gx2.query_waits, pqt = gx2.query_wait_ticks;
                    poq = gx2.occlusion_queries;
                    if (rk > 14) WHBLogPrintf("%s", rb);
                }
                if (m.gpu.method_hist) {  // the methods that took the most time (method: ms, calls)
                    static uint64_t pht[0x800], phc[0x800];
                    std::vector<std::pair<uint64_t, uint32_t>> top;
                    for (uint32_t i = 0; i < 0x800; i++) {
                        uint64_t dt = m.gpu.method_hist_ticks[i] - pht[i];
                        if (dt) top.push_back({dt, i});
                    }
                    std::sort(top.rbegin(), top.rend());
                    k = snprintf(b, sizeof b, "[olive] METHODS top ms (calls):");
                    for (size_t i = 0; i < top.size() && i < 10; i++) {
                        uint32_t mi = top[i].second;
                        k += snprintf(b + k, sizeof b - k, " %04x %llu (%llu)", mi << 2,
                                      (unsigned long long)OSTicksToMilliseconds(top[i].first),
                                      (unsigned long long)(m.gpu.method_hist_calls[mi] - phc[mi]));
                    }
                    WHBLogPrintf("%s", b);
                    {  // P0 (parser plan): the most called methods (calls), with the ms the sampled timing gives them
                        // the xform words (0xB00-0xBFC) only as a total: they fill any top list and take their own run
                        std::vector<std::pair<uint64_t, uint32_t>> tc;
                        uint64_t by_path[4] = {};  // p x e g
                        for (uint32_t i = 0; i < 0x800; i++) {
                            const uint64_t c = m.gpu.method_hist_calls[i] - phc[i];
                            if (!c) continue;
                            const uint32_t mt = i << 2;
                            const int pi = (mt >= 0xB00 && mt < 0xC00) ? 1 : (mt == 0x1800 || mt == 0x1808) ? 2 : olive::Nv2a::plain_method(mt) ? 0 : 3;
                            by_path[pi] += c;
                            if (pi != 1) tc.push_back({c, i});
                        }
                        std::sort(tc.rbegin(), tc.rend());
                        WHBLogPrintf("[olive] METHODC calls by path: plain %llu xform %llu element %llu chain %llu", (unsigned long long)by_path[0],
                                     (unsigned long long)by_path[1], (unsigned long long)by_path[2], (unsigned long long)by_path[3]);
                        for (size_t i0 = 0; i0 < tc.size() && i0 < 40; i0 += 8) {
                            k = snprintf(b, sizeof b, "[olive] METHODC top calls (ms; p plain x xform e element g chain):");
                            for (size_t i = i0; i < tc.size() && i < i0 + 8; i++) {
                                const uint32_t mi = tc[i].second;
                                const uint32_t mt = mi << 2;  // the path it takes: p plain run, x xform run, e element run, g the chain
                                const char path = (mt >= 0xB00 && mt < 0xC00) ? 'x' : (mt == 0x1800 || mt == 0x1808) ? 'e'
                                                : olive::Nv2a::plain_method(mt) ? 'p' : 'g';
                                k += snprintf(b + k, sizeof b - k, " %04x%c %llu (%llu)", mt, path, (unsigned long long)tc[i].first,
                                              (unsigned long long)OSTicksToMilliseconds(m.gpu.method_hist_ticks[mi] - pht[mi]));
                            }
                            WHBLogPrintf("%s", b);
                        }
                    }
                    for (uint32_t i = 0; i < 0x800; i++) pht[i] = m.gpu.method_hist_ticks[i], phc[i] = m.gpu.method_hist_calls[i];
                }
                static const char *const ph[olive::Gx2Renderer::PH_N] = {"setup", "state", "tex", "uniform", "vertex", "submit"};
                const uint64_t nd = gx2.draws - pdraws;
                k = snprintf(b, sizeof b, "[olive] DRAW %llu draws, us/draw:", (unsigned long long)nd);
                for (int i = 0; i < olive::Gx2Renderer::PH_N; i++) {
                    uint64_t dt = gx2.phase_ticks[i] - pph[i];
                    k += snprintf(b + k, sizeof b - k, " %s %llu", ph[i], nd ? (unsigned long long)(OSTicksToMicroseconds(dt) / nd) : 0ull);
                    pph[i] = gx2.phase_ticks[i];
                }
                {  // inside the setup / vertex phases (us per draw) and the vertex-shader constant blocks
                    static uint64_t psb[olive::Gx2Renderer::SB_N], pgx[olive::Gx2Renderer::PH_N], pnew, pdr2, pcd, pcb;
                    static const char *const sn[olive::Gx2Renderer::SB_N] = {"plan", "target", "shade", "texv", "vphash", "program", "ranges", "fetch", "indices", "rcopy"};
                    const uint64_t nd2 = gx2.draws - pdr2;
                    char b2[460];
                    int k2 = snprintf(b2, sizeof b2, "[olive] DRAWSUB %llu draws, us/draw:", (unsigned long long)nd2);
                    for (int i = 0; i < olive::Gx2Renderer::SB_N; i++) {
                        k2 += snprintf(b2 + k2, sizeof b2 - k2, " %s %llu.%llu", sn[i],
                                       nd2 ? (unsigned long long)(OSTicksToMicroseconds(gx2.sub_ticks[i] - psb[i]) / nd2) : 0ull,
                                       nd2 ? (unsigned long long)(OSTicksToMicroseconds((gx2.sub_ticks[i] - psb[i]) * 10) / nd2 % 10) : 0ull);
                        psb[i] = gx2.sub_ticks[i];
                    }
                    k2 += snprintf(b2 + k2, sizeof b2 - k2, " | vs constant blocks new %llu compact draws %llu KB %llu", (unsigned long long)(gx2.vs_blocks_new - pnew),
                                   (unsigned long long)(gx2.vs_compact_draws - pcd), (unsigned long long)((gx2.vs_compact_bytes - pcb) >> 10));
                    WHBLogPrintf("%s", b2);  // (log lines are cut near 256 characters: the GX2 call times get their own)
                    {  // G3: GX2 state cache and the texture fast map
                        static uint64_t pcl, pcs, psc, pss, ptf, ppm;
                        WHBLogPrintf("[olive] GX2CACHE context loads %llu skipped %llu | setters %llu skipped %llu | texture fast hits %llu | palette memo hits %llu",
                                     (unsigned long long)(gx2.ctx_loads - pcl), (unsigned long long)(gx2.ctx_skips - pcs),
                                     (unsigned long long)(gx2.state_calls - psc), (unsigned long long)(gx2.state_skips - pss),
                                     (unsigned long long)(gx2.tex_fast_hits - ptf), (unsigned long long)(gx2.pal_memo_hits - ppm));
                        ppm = gx2.pal_memo_hits;
                        static uint64_t pev, pet, pek;
                        WHBLogPrintf("[olive] TEXCACHE budget %u MB (heap free %u MB at sizing) | evictions %llu, textures %llu, %llu KB",
                                     gx2.tex_cache_mb, gx2.tex_heap_free_mb, (unsigned long long)(gx2.tex_evictions - pev),
                                     (unsigned long long)(gx2.tex_evicted - pet), (unsigned long long)(gx2.tex_evicted_kb - pek));
                        pev = gx2.tex_evictions, pet = gx2.tex_evicted, pek = gx2.tex_evicted_kb;
                        static uint64_t pnw, pnt, prp, pph, pha;  // texinplace: occupancy now, entries made in this window
                        WHBLogPrintf("[olive] TEXOCC %s | live %llu KB in %llu copies, spare %llu KB | new %llu (%llu us): in place %llu, pool %llu, heap %llu",
                                     gx2.tex_inplace ? "inplace" : "notexinplace", (unsigned long long)(gx2.tex_live_bytes >> 10),
                                     (unsigned long long)gx2.tex_live_n, (unsigned long long)(gx2.tex_spare_bytes >> 10),
                                     (unsigned long long)(gx2.tex_news - pnw), (unsigned long long)OSTicksToMicroseconds(gx2.tex_new_ticks - pnt),
                                     (unsigned long long)(gx2.tex_replaced - prp), (unsigned long long)(gx2.tex_pool_hits - pph),
                                     (unsigned long long)(gx2.tex_heap_allocs - pha));
                        pnw = gx2.tex_news, pnt = gx2.tex_new_ticks, prp = gx2.tex_replaced, pph = gx2.tex_pool_hits, pha = gx2.tex_heap_allocs;
                        pcl = gx2.ctx_loads, pcs = gx2.ctx_skips, psc = gx2.state_calls, pss = gx2.state_skips, ptf = gx2.tex_fast_hits;
                    }
                    {  // W13: shader pairs compiled (CafeGLSL) vs loaded from the cache file in this window
                        static uint64_t pcn, pct, pln, plt, plb;
                        WHBLogPrintf("[olive] SHADER compiled %llu (%llu ms, max %llu us so far) | loaded %llu (%llu ms, bad %llu) | cache %s, %llu pairs at start",
                                     (unsigned long long)(gx2.shader_compiles - pcn), (unsigned long long)OSTicksToMilliseconds(gx2.shader_compile_ticks - pct),
                                     (unsigned long long)OSTicksToMicroseconds(gx2.shader_compile_max), (unsigned long long)(gx2.shader_loads - pln),
                                     (unsigned long long)OSTicksToMilliseconds(gx2.shader_load_ticks - plt), (unsigned long long)(gx2.shader_load_bad - plb),
                                     gx2.shader_cache_state.c_str(), (unsigned long long)gx2.shader_cache_entries);
                        pcn = gx2.shader_compiles, pct = gx2.shader_compile_ticks, pln = gx2.shader_loads, plt = gx2.shader_load_ticks, plb = gx2.shader_load_bad;
                    }
                    k2 = snprintf(b2, sizeof b2, "[olive] DRAWGX2 gx2 calls us/draw:");
                    for (int i = 0; i < olive::Gx2Renderer::PH_N; i++) {
                        const uint64_t dt = gx2.gx2_call_ticks[i] - pgx[i];
                        k2 += snprintf(b2 + k2, sizeof b2 - k2, " %s %llu.%llu", ph[i], nd2 ? (unsigned long long)(OSTicksToMicroseconds(dt) / nd2) : 0ull,
                                       nd2 ? (unsigned long long)(OSTicksToMicroseconds(dt * 10) / nd2 % 10) : 0ull);
                        pgx[i] = gx2.gx2_call_ticks[i];
                    }
                    WHBLogPrintf("%s", b2);
                    pnew = gx2.vs_blocks_new, pdr2 = gx2.draws, pcd = gx2.vs_compact_draws, pcb = gx2.vs_compact_bytes;
                }
                {
                    static uint64_t pvv, pvi, pfv, pft, ppt, pfin, pgv, pgd, pbr;
                    uint64_t vv = m.gpu.vp_vertices - pvv, vi = m.gpu.vp_insns - pvi, fv = m.gpu.ff_vertices - pfv;
                    // ms: attribute fetch, the program's instructions, the per-vertex finish (batched programs)
                    WHBLogPrintf("[olive] VTX program %llu vertices (%llu insns each), fixed-function %llu | ms: fetch %llu program %llu finish %llu | gpu vs %llu vertices %llu draws, %llu compiles, blocks reused %llu",
                                 (unsigned long long)vv, (unsigned long long)(vv ? vi / vv : 0), (unsigned long long)fv,
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.fetch_ticks - pft),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.program_ticks - ppt),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.finish_ticks - pfin),
                                 (unsigned long long)(m.gpu.gpu_vs_vertices - pgv), (unsigned long long)(gx2.gpu_vs_draws - pgd),
                                 (unsigned long long)gx2.vp_compiles(), (unsigned long long)(gx2.vs_blocks_reused - pbr));
                    pgv = m.gpu.gpu_vs_vertices, pgd = gx2.gpu_vs_draws, pbr = gx2.vs_blocks_reused;
                    static uint64_t pdd, pdv, pdf, pdb, pdu, pdr[4], pnd;
                    WHBLogPrintf("[olive] DIRECT %llu draws (%llu native), %llu vertices, %llu KB copied, %llu KB reused | fallbacks %llu (refused: format %llu /%x, align %llu, range %llu, size %llu)",
                                 (unsigned long long)(m.gpu.direct_draws - pdd), (unsigned long long)(gx2.native_draws - pnd), (unsigned long long)(m.gpu.direct_vertices - pdv),
                                 (unsigned long long)((gx2.direct_bytes - pdb) >> 10), (unsigned long long)((gx2.vb_reused_bytes - pdu) >> 10),
                                 (unsigned long long)(m.gpu.direct_fallbacks - pdf),
                                 (unsigned long long)(gx2.direct_refused[0] - pdr[0]), gx2.direct_refused_detail,
                                 (unsigned long long)(gx2.direct_refused[1] - pdr[1]), (unsigned long long)(gx2.direct_refused[2] - pdr[2]),
                                 (unsigned long long)(gx2.direct_refused[3] - pdr[3]));
                    pdd = m.gpu.direct_draws, pdv = m.gpu.direct_vertices, pdf = m.gpu.direct_fallbacks, pdb = gx2.direct_bytes, pdu = gx2.vb_reused_bytes;
                    for (int r = 0; r < 4; r++) pdr[r] = gx2.direct_refused[r];
                    pnd = gx2.native_draws;
                    pvv = m.gpu.vp_vertices, pvi = m.gpu.vp_insns, pfv = m.gpu.ff_vertices;
                    pft = m.gpu.fetch_ticks, ppt = m.gpu.program_ticks, pfin = m.gpu.finish_ticks;
                }
                {  // W phase 0: per drain kind, the completions pending at its start and the time to the oldest of them
                    olive::WaitProbe &wp = olive::wait_probe();
                    static olive::WaitProbe::Stats pw[olive::WaitProbe::W_N];
                    static const char *const wn[olive::WaitProbe::W_N] = {"idle", "spin"};
                    char b3[256];
                    int k3 = snprintf(b3, sizeof b3, "[olive] WAITP");
                    for (int w = 0; w < olive::WaitProbe::W_N; w++) {
                        const olive::WaitProbe::Stats &c = wp.stats[w], &p = pw[w];
                        k3 += snprintf(b3 + k3, sizeof b3 - k3, " | %s %llu: pending 0/1/2-3/4+ %llu/%llu/%llu/%llu, parsed %llu, ms all %llu, with pending %llu, to oldest %llu",
                                       wn[w], (unsigned long long)(c.drains - p.drains),
                                       (unsigned long long)(c.pending_hist[0] - p.pending_hist[0]), (unsigned long long)(c.pending_hist[1] - p.pending_hist[1]),
                                       (unsigned long long)(c.pending_hist[2] - p.pending_hist[2]), (unsigned long long)(c.pending_hist[3] - p.pending_hist[3]),
                                       (unsigned long long)(c.parsed_during - p.parsed_during),
                                       (unsigned long long)OSTicksToMilliseconds(c.ticks_all - p.ticks_all),
                                       (unsigned long long)OSTicksToMilliseconds(c.ticks_with_pending - p.ticks_with_pending),
                                       (unsigned long long)OSTicksToMilliseconds(c.ticks_oldest - p.ticks_oldest));
                        pw[w] = c;
                    }
                    WHBLogPrintf("%s", b3);
                    char b4[256];
                    int k4 = snprintf(b4, sizeof b4, "[olive] WAITPEIP spin drains by eip (n/ms):");
                    for (unsigned i = 0; i < olive::WaitProbe::EIPS; i++)
                        if (wp.eip_n[i]) k4 += snprintf(b4 + k4, sizeof b4 - k4, " %08x:%llu/%llu", (unsigned)wp.eip_pc[i], (unsigned long long)wp.eip_n[i],
                                                        (unsigned long long)OSTicksToMilliseconds(wp.eip_ticks[i]));
                    WHBLogPrintf("%s", b4);
                    static uint32_t prp, prg, prr;
                    const uint32_t rp = wp.reads_put.load(), rg = wp.reads_get.load(), rr = wp.reads_ref.load();
                    WHBLogPrintf("[olive] WAITPRD guest reads of PUT %u GET %u REF %u", rp - prp, rg - prg, rr - prr);
                    char b5[256];
                    int k5 = snprintf(b5, sizeof b5, "[olive] WAITPTRAP traps by subch:param (total n):");
                    for (unsigned i = 0; i < olive::WaitProbe::TRAPS; i++)
                        if (wp.trap_n[i]) k5 += snprintf(b5 + k5, sizeof b5 - k5, " %u:%x/%llu", (unsigned)(wp.trap_param[i] >> 29),
                                                         (unsigned)(wp.trap_param[i] & 0x1FFFFFFF), (unsigned long long)wp.trap_n[i]);
                    WHBLogPrintf("%s", b5);
                    prp = rp, prg = rg, prr = rr;
                }
                static uint64_t preuse, pmemo;
                static uint64_t prs;
                static uint64_t pts[4];
                snprintf(b + k, sizeof b - k, " | tex hashes reused %llu (memo %llu) | reloads skipped %llu | tex ms: check %llu setup %llu decode %llu bind %llu",
                         (unsigned long long)(gx2.tex_reused - preuse), (unsigned long long)(gx2.tex_memo_hits - pmemo), (unsigned long long)(gx2.reloads_skipped - prs),
                         (unsigned long long)OSTicksToMilliseconds(gx2.tex_split[0] - pts[0]),
                         (unsigned long long)OSTicksToMilliseconds(gx2.tex_split[1] - pts[1]),
                         (unsigned long long)OSTicksToMilliseconds(gx2.tex_split[2] - pts[2]),
                         (unsigned long long)OSTicksToMilliseconds(gx2.tex_split[3] - pts[3]));
                preuse = gx2.tex_reused, prs = gx2.reloads_skipped, pmemo = gx2.tex_memo_hits;
                for (int i = 0; i < 4; i++) pts[i] = gx2.tex_split[i];
                WHBLogPrintf("%s", b);
                {  // decoded misses by guest format, most time first: format:misses/ktexels/ms/path
                    static uint64_t pfm[64], pft2[64], pftk[64];
                    uint64_t dt[64];
                    for (int f = 0; f < 64; f++) dt[f] = gx2.fmt_ticks[f] - pftk[f];
                    int k2 = snprintf(b, sizeof b, "[olive] TEXFMT");
                    for (int n = 0; n < 6; n++) {
                        int best = -1;
                        for (int f = 0; f < 64; f++)
                            if (dt[f] && (best < 0 || dt[f] > dt[best])) best = f;
                        if (best < 0) break;
                        k2 += snprintf(b + k2, sizeof b - k2, " %02x:%llu/%llu/%llu/%x", best,
                                       (unsigned long long)(gx2.fmt_miss[best] - pfm[best]),
                                       (unsigned long long)((gx2.fmt_texels[best] - pft2[best]) / 1000),
                                       (unsigned long long)OSTicksToMilliseconds(dt[best]), gx2.fmt_path[best]);
                        dt[best] = 0;
                    }
                    for (int f = 0; f < 64; f++)
                        pfm[f] = gx2.fmt_miss[f], pft2[f] = gx2.fmt_texels[f], pftk[f] = gx2.fmt_ticks[f];
                    WHBLogPrintf("%s", b);
                }
                pdraws = gx2.draws;
                const uint64_t now = OSGetSystemTime(), win = putil_at ? now - putil_at : 0;
                k = snprintf(b, sizeof b, "[olive] UTIL");
                if (g_coreutil && win)
                    for (int c = 0; c < 3; c++) {
                        uint64_t idle = g_idle_ticks[c] - pidle[c];
                        k += snprintf(b + k, sizeof b - k, " core%d=%llu", c, (unsigned long long)(idle >= win ? 0 : 100 - idle * 100 / win));
                    }
                else k += snprintf(b + k, sizeof b - k, " cores n/a");
                for (int c = 0; c < 3; c++) pidle[c] = g_idle_ticks[c];
                const uint64_t busy = gx2.gpu_busy_ticks - pbusy, segs = gx2.gpu_segments - psegs, inv = gx2.gpu_invalid - pinv;
                snprintf(b + k, sizeof b - k, " (percent) | gpu busy=%llu percent (%llu ms, %llu segments, %llu invalid, %llu dropped)",
                         win ? (unsigned long long)(busy * 100 / win) : 0ull, (unsigned long long)OSTicksToMilliseconds(busy),
                         (unsigned long long)segs, (unsigned long long)inv, (unsigned long long)(gx2.gpu_dropped - pdrop));
                WHBLogPrintf("%s", b);
                pbusy = gx2.gpu_busy_ticks, psegs = gx2.gpu_segments, pinv = gx2.gpu_invalid, pdrop = gx2.gpu_dropped;
                putil_at = now;
            }
}
