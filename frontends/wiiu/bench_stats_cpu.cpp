// The 5 s statistics lines of the guest CPU side (JIT, natives, API skips, fallbacks, frames, APU generation, ...): bench_stats.cpp calls it
#include "hle/titles/mvc2.h"
#include "app.h"
#include "bench_stats.h"
#include <map>
#include "jit/x87_fast.h"
#include "common/ledger.h"
#include "video/wait_probe.h"
#include "video/bink_native.h"

void stats_cpu(olive::Machine &m, PerfState &ps)
{
    x86::jit::Stats &pjs = ps.pjs;
            if (m.jit) {  // JIT churn: new blocks, code-write invalidations, full flushes, interpreter fallbacks
                const x86::jit::Stats &st = m.jit->stats;
                WHBLogPrintf("[olive] JIT blocks=+%llu insns=+%llu invalidations=+%llu flushes=+%llu fallback=+%llu interp=+%llu overruns=+%llu dispatches=+%llu links=+%llu code=+%llu KB for %llu insns, largest %llu bytes at %08llx",
                             (unsigned long long)(st.blocks - pjs.blocks), (unsigned long long)(st.insns - pjs.insns),
                             (unsigned long long)(st.invalidations - pjs.invalidations), (unsigned long long)(st.flushes - pjs.flushes),
                             (unsigned long long)(st.fallback_insns - pjs.fallback_insns), (unsigned long long)(st.interp_steps - pjs.interp_steps), (unsigned long long)(st.overruns - pjs.overruns),
                             (unsigned long long)(st.dispatches - pjs.dispatches), (unsigned long long)(st.links - pjs.links),
                             (unsigned long long)((st.code_bytes - pjs.code_bytes) >> 10), (unsigned long long)(st.block_insns - pjs.block_insns),
                             (unsigned long long)st.max_block_bytes, (unsigned long long)st.max_block_eip);
                {  // E1: the dispatcher's block lookups (direct table / hash map / none: compile or interpreter)
                    static uint64_t plf, plm, pln;
                    WHBLogPrintf("[olive] LOOKUP direct %llu, map %llu, none %llu", (unsigned long long)(st.lk_fast - plf),
                                 (unsigned long long)(st.lk_map - plm), (unsigned long long)(st.lk_none - pln));
                    plf = st.lk_fast, plm = st.lk_map, pln = st.lk_none;
                }
                if (m.jit->profile) {  // the guest string-op histogram (jitprof runs): calls / KB per size bucket, movs and stos
                    static uint64_t pc[2][8], pb[2][8], pa[2], pe[2][3];
                    static const char *const bn[8] = {"0", "<16", "<64", "<256", "<1K", "<4K", "<16K", "big"};
                    for (int k = 0; k < 2; k++) {
                        char b[400];
                        int n = snprintf(b, sizeof b, "[olive] STRHIST %s calls/KB:", k ? "stos" : "movs");
                        uint64_t tc = 0;
                        for (int i = 0; i < 8; i++) {
                            const uint64_t c = st.str_calls[k][i] - pc[k][i], by = st.str_bytes[k][i] - pb[k][i];
                            tc += c;
                            n += snprintf(b + n, sizeof b - n, " %s %llu/%llu", bn[i], (unsigned long long)c, (unsigned long long)(by >> 10));
                            pc[k][i] = st.str_calls[k][i], pb[k][i] = st.str_bytes[k][i];
                        }
                        n += snprintf(b + n, sizeof b - n, " | 32-aligned %llu of %llu | elem 1/2/4 %llu/%llu/%llu", (unsigned long long)(st.str_aligned32[k] - pa[k]),
                                      (unsigned long long)tc, (unsigned long long)(st.str_elem[k][0] - pe[k][0]), (unsigned long long)(st.str_elem[k][1] - pe[k][1]),
                                      (unsigned long long)(st.str_elem[k][2] - pe[k][2]));
                        pa[k] = st.str_aligned32[k];
                        for (int e = 0; e < 3; e++) pe[k][e] = st.str_elem[k][e];
                        WHBLogPrintf("%s", b);
                    }
                }
                static uint64_t prc;
                WHBLogPrintf("[olive] JITC compile %llu ms, flush %llu ms, hot code %llu KB of %llu KB (code area %u KB) | recompiles +%llu, last flush at %llu KB with %llu blocks",
                             (unsigned long long)OSTicksToMilliseconds(st.compile_ticks - pjs.compile_ticks),
                             (unsigned long long)OSTicksToMilliseconds(st.flush_ticks - pjs.flush_ticks),
                             (unsigned long long)((st.hot_bytes - pjs.hot_bytes) >> 10),
                             (unsigned long long)((st.code_bytes - pjs.code_bytes) >> 10), m.jit->code_area_size() >> 10,
                             (unsigned long long)(st.recompiles - prc), (unsigned long long)(st.flush_used >> 10), (unsigned long long)st.flush_blocks);
                prc = st.recompiles;
                WHBLogPrintf("[olive] CMPFOLLOW (H1, totals) side jccs compiled %llu, probing blocks %llu, decided taken %llu fall-through %llu neither %llu",
                             (unsigned long long)st.cmp_side, (unsigned long long)st.cmp_probe, (unsigned long long)st.cmp_decided[0],
                             (unsigned long long)st.cmp_decided[1], (unsigned long long)st.cmp_decided[2]);
                {  // loads / stores that took the slow path, by 64 KB region (top 6 each), then reset
                    char sb[512];
                    int sk = snprintf(sb, sizeof sb, "[olive] SLOWMEM rd");
                    for (int pass = 0; pass < 2; pass++) {
                        uint32_t *cnt = pass ? x86::jit::g_slow_wr : x86::jit::g_slow_rd;
                        uint64_t tot = 0;
                        for (int r = 0; r < 65536; r++) tot += cnt[r];
                        sk += snprintf(sb + sk, sizeof sb - sk, "%s %llu:", pass ? " | wr" : "", (unsigned long long)tot);
                        for (int t = 0; t < 6; t++) {
                            int best = -1;
                            for (int r = 0; r < 65536; r++)
                                if (cnt[r] && (best < 0 || cnt[r] > cnt[best])) best = r;
                            if (best < 0) break;
                            sk += snprintf(sb + sk, sizeof sb - sk, " %04x:%u", best, cnt[best]);
                            cnt[best] = 0;
                        }
                        memset(cnt, 0, 65536 * sizeof(uint32_t));
                    }
                    static uint64_t pft;
                    uint32_t tp = 0, tg = 0;
                    m.jit->trap_counts(tp, tg);
                    sk += snprintf(sb + sk, sizeof sb - sk, " | false traps %llu, trapped pages %u granules %u",
                                   (unsigned long long)(st.false_traps - pft), tp, tg);
                    pft = st.false_traps;
                    static uint64_t ppc, psp;
                    static uint32_t pem;
                    if (m.jit->code_protect()) {
                        const uint32_t em = g_fastmem_emul;
                        sk += snprintf(sb + sk, sizeof sb - sk, " | protect changes %llu, patched %llu (sites %llu), emulated %u, failed %u",
                                       (unsigned long long)(st.protect_changes - ppc), (unsigned long long)(st.store_patches - psp),
                                       (unsigned long long)st.store_patches, em - pem, (unsigned)g_protect_fail);
                        ppc = st.protect_changes, psp = st.store_patches, pem = em;
                    }
                    WHBLogPrintf("%s", sb);
                    if (st.false_traps) {  // W5 trapgranule: top granules (code pages / watched pages in it), distinct sites
                        char fb[400];
                        int fk = snprintf(fb, sizeof fb, "[olive] FALSETRAP sites %u |", (unsigned)m.jit->ft_sites.size());
                        std::vector<uint32_t> &fg = m.jit->ft_gran;
                        for (int t = 0; t < 8; t++) {
                            int best = -1;
                            for (int g = 0; g < (int)fg.size(); g++)
                                if (fg[g] && (best < 0 || fg[g] > fg[best])) best = g;
                            if (best < 0) break;
                            uint32_t cp = 0, wp = 0;
                            m.jit->granule_info((uint32_t)best, cp, wp);
                            fk += snprintf(fb + fk, sizeof fb - fk, " %07x:%u(c%u w%u)", (unsigned)best << 17, fg[best], cp, wp);
                            fg[best] = 0;
                        }
                        std::fill(fg.begin(), fg.end(), 0u);
                        WHBLogPrintf("%s", fb);
                    }
                }
                {  // block sizes over the run so far: blocks (KB) per bin
                    WHBLogPrintf("[olive] JITSZ <256B %llu (%llu KB), <1K %llu (%llu KB), <4K %llu (%llu KB), <16K %llu (%llu KB), more %llu (%llu KB)",
                                 (unsigned long long)st.size_n[0], (unsigned long long)(st.size_bytes[0] >> 10),
                                 (unsigned long long)st.size_n[1], (unsigned long long)(st.size_bytes[1] >> 10),
                                 (unsigned long long)st.size_n[2], (unsigned long long)(st.size_bytes[2] >> 10),
                                 (unsigned long long)st.size_n[3], (unsigned long long)(st.size_bytes[3] >> 10),
                                 (unsigned long long)st.size_n[4], (unsigned long long)(st.size_bytes[4] >> 10));
                }
                {  // body words by x86 opcode (decoder op: 0x0xx one-byte map, 0x1xx 0F map), most first: op:insns/words per insn
                    std::vector<std::pair<uint64_t, uint32_t>> top;
                    for (uint32_t o = 0; o < 0x200; o++)
                        if (st.op_words[o]) top.push_back({st.op_words[o], o});
                    std::sort(top.rbegin(), top.rend());
                    char b2[400];
                    int k2 = snprintf(b2, sizeof b2, "[olive] JITOP");
                    for (size_t i = 0; i < top.size() && i < 14; i++) {
                        const uint32_t o = top[i].second;
                        k2 += snprintf(b2 + k2, sizeof b2 - k2, " %03x:%llu/%llu", o, (unsigned long long)st.op_n[o],
                                       (unsigned long long)(st.op_words[o] / st.op_n[o]));
                    }
                    WHBLogPrintf("%s", b2);
                }
                pjs.compile_ticks = st.compile_ticks, pjs.flush_ticks = st.flush_ticks, pjs.hot_bytes = st.hot_bytes;
                {  // executed interpreter fallbacks by opcode (decoder op: 0x0xx one-byte map, 0x1xx 0F map), top 10
                    std::vector<std::pair<uint64_t, uint32_t>> top;
                    for (uint32_t o = 0; o < 0x200; o++)
                        if (st.fallback_ops[o] != pjs.fallback_ops[o]) top.push_back({st.fallback_ops[o] - pjs.fallback_ops[o], o});
                    std::sort(top.rbegin(), top.rend());
                    char fb[256];
                    int k = snprintf(fb, sizeof fb, "[olive] FALLBACK ops executed:");
                    for (size_t i = 0; i < top.size() && i < 10; i++)
                        k += snprintf(fb + k, sizeof fb - k, " %03x:%llu", top[i].second, (unsigned long long)top[i].first);
                    WHBLogPrintf("%s", fb);
                    memcpy(pjs.fallback_ops, st.fallback_ops, sizeof pjs.fallback_ops);
                    // the same by form (checklist C: which group members fall back): op/reg, m = memory operand
                    std::vector<std::pair<uint32_t, uint32_t>> tf;
                    for (uint32_t f = 0; f < 0x200 * 16; f++)
                        if (st.fallback_forms[f] != pjs.fallback_forms[f]) tf.push_back({st.fallback_forms[f] - pjs.fallback_forms[f], f});
                    std::sort(tf.rbegin(), tf.rend());
                    k = snprintf(fb, sizeof fb, "[olive] FALLBACK forms:");
                    for (size_t i = 0; i < tf.size() && i < 12; i++)
                        k += snprintf(fb + k, sizeof fb - k, " %03x/%u%s:%u", tf[i].second >> 4, (tf[i].second >> 1) & 7,
                                      (tf[i].second & 1) ? "m" : "", (unsigned)tf[i].first);
                    WHBLogPrintf("%s", fb);
                    memcpy(pjs.fallback_forms, st.fallback_forms, sizeof pjs.fallback_forms);
                    {  // E2: the fast fsqrt's start-up self-test (once): off if this machine's fmadd is not exact (Cemu)
                        static bool told;
                        if (!told && x86::jit::g_x87_fast_sqrt_selftest >= 0) {
                            told = true;
                            WHBLogPrintf("[olive] FASTSQRT self-test %s: fast fsqrt %s", x86::jit::g_x87_fast_sqrt_selftest ? "passed" : "FAILED",
                                         x86::jit::g_x87_fast_sqrt ? "on" : "off (softfloat)");
                        }
                    }
                    if (m.jit->fb_time) {  // E0: x87 forms by time (ms in this window): interpreter fallback all / exec, C helper
                        static uint32_t pn[0x800], phn[0x800];
                        static uint64_t pa[0x800], pe[0x800], ph[0x800];
                        std::vector<std::pair<uint64_t, uint32_t>> tx;
                        for (uint32_t f = 0; f < 0x800; f++) {
                            const uint64_t t = (st.fbx_all[f] - pa[f]) + (st.hx_all[f] - ph[f]);
                            if (t) tx.push_back({t, f});
                        }
                        std::sort(tx.rbegin(), tx.rend());
                        char xb[400];
                        int xk = snprintf(xb, sizeof xb, "[olive] FBX87 form:interp n/ms all/ms exec, helper n/ms:");
                        for (size_t i = 0; i < tx.size() && i < 10; i++) {
                            const uint32_t f = tx[i].second;
                            xk += snprintf(xb + xk, sizeof xb - xk, " %03x:%u/%.1f/%.1f,%u/%.1f", 0xD8 | f >> 8 << 0, st.fbx_n[f] - pn[f],
                                           (st.fbx_all[f] - pa[f]) / 62150.0, (st.fbx_exec[f] - pe[f]) / 62150.0, st.hx_n[f] - phn[f],
                                           (st.hx_all[f] - ph[f]) / 62150.0);
                            xk += snprintf(xb + xk, sizeof xb - xk, "@%02x", f & 0xFF);
                        }
                        WHBLogPrintf("%s", xb);
                        memcpy(pn, st.fbx_n, sizeof pn), memcpy(phn, st.hx_n, sizeof phn);
                        memcpy(pa, st.fbx_all, sizeof pa), memcpy(pe, st.fbx_exec, sizeof pe), memcpy(ph, st.hx_all, sizeof ph);
                        // E0b: the fallback sites by time in this window: eip:op(i interpreter / h x87 helper):calls/ms
                        static x86::jit::Stats::FbEip pfe[512];
                        std::vector<std::pair<uint64_t, uint32_t>> te;
                        for (uint32_t i = 0; i < 512; i++)
                            if (st.fb_eip[i].n) te.push_back({st.fb_eip[i].ticks - (pfe[i].eip == st.fb_eip[i].eip ? pfe[i].ticks : 0), i});
                        std::sort(te.rbegin(), te.rend());
                        char eb[400];
                        int ek = snprintf(eb, sizeof eb, "[olive] FBEIP sites eip:op/kind:n/ms:");
                        for (size_t i = 0; i < te.size() && i < 14; i++) {
                            const auto &e = st.fb_eip[te[i].second];
                            const auto &p = pfe[te[i].second];
                            ek += snprintf(eb + ek, sizeof eb - ek, " %08x:%03x%c:%u/%.1f", e.eip, e.op, e.helper == 2 ? 's' : e.helper ? 'h' : 'i',
                                           e.n - (p.eip == e.eip ? p.n : 0), te[i].first / 62150.0);
                        }
                        WHBLogPrintf("%s", eb);
                        memcpy(pfe, st.fb_eip, sizeof pfe);
                        static uint64_t psb, psc;
                        WHBLogPrintf("[olive] FBSTR string helper calls %llu, bytes %llu (%.1f per call)", (unsigned long long)(st.fb_str_calls - psc),
                                     (unsigned long long)(st.fb_str_bytes - psb), st.fb_str_calls != psc ? (double)(st.fb_str_bytes - psb) / (st.fb_str_calls - psc) : 0.0);
                        psb = st.fb_str_bytes, psc = st.fb_str_calls;
                    }
                    static uint64_t pnc, pnr, pnb[x86::jit::MAX_NATIVES], pnrb[x86::jit::MAX_NATIVES];
                    char nb[600];
                    int nk = snprintf(nb, sizeof nb, "[olive] NATIVE calls %llu, refused %llu | by routine (calls/refused):",
                                      (unsigned long long)(st.native_calls - pnc), (unsigned long long)(st.native_refused - pnr));
                    for (size_t i = 0; i < m.jit->native_count() && nk < (int)sizeof nb - 40; i++) {  // the title's natives, installed order
                        nk += snprintf(nb + nk, sizeof nb - nk, " %s %llu/%llu", m.jit->native_desc((int)i).name, (unsigned long long)(st.native_by[i] - pnb[i]),
                                       (unsigned long long)(st.native_ref_by[i] - pnrb[i]));
                        pnb[i] = st.native_by[i], pnrb[i] = st.native_ref_by[i];
                    }
                    WHBLogPrintf("%s", nb);
                    pnc = st.native_calls, pnr = st.native_refused;
                    {  // B1: SetVertexShader native stops (cumulative)
                        char sb[200];
                        int sk = snprintf(sb, sizeof sb, "[olive] SETVS calls %u, budget < 1200 %u, stopped %u:", x86::hle::g_setvs_calls, x86::hle::g_setvs_low, x86::hle::g_setvs_stops);
                        for (int i = 0; i < 8 && x86::hle::g_setvs_stop_n[i]; i++)
                            sk += snprintf(sb + sk, sizeof sb - sk, " %06x/%u", x86::hle::g_setvs_stop_ip[i], x86::hle::g_setvs_stop_n[i]);
                        WHBLogPrintf("%s", sb);
                        const uint64_t *tb = x86::hle::g_setvs_tb;  // timebase: 62.15 MHz on the console
                        WHBLogPrintf("[olive] SETVS time ms (cumulative): h_native %llu, setup %llu, body %llu (viewport %llu); guest insns %llu",
                                     (unsigned long long)(tb[0] / 62150), (unsigned long long)(tb[1] / 62150), (unsigned long long)(tb[2] / 62150),
                                     (unsigned long long)(tb[3] / 62150), (unsigned long long)tb[4]);
                        frames_report();
                        d3dwatch_report();
                        {  // K data: voice frames by fast-path outcome
                            static uint64_t pg[7];
                            char gb[300];
                            int gk = snprintf(gb, sizeof gb, "[olive] APUGEN voice frames: fast %llu | not: off %llu, no fetch %llu, step %llu, loop %llu, end %llu, stream %llu",
                                              (unsigned long long)(m.apu_gen_why[0] - pg[0]), (unsigned long long)(m.apu_gen_why[1] - pg[1]),
                                              (unsigned long long)(m.apu_gen_why[2] - pg[2]), (unsigned long long)(m.apu_gen_why[3] - pg[3]),
                                              (unsigned long long)(m.apu_gen_why[4] - pg[4]), (unsigned long long)(m.apu_gen_why[5] - pg[5]),
                                              (unsigned long long)(m.apu_gen_why[6] - pg[6]));
                            (void)gk;
                            WHBLogPrintf("%s", gb);
                            memcpy(pg, m.apu_gen_why, sizeof pg);
                        }
                        d3dtrace_report(m);
                        {  // G data: why textures were hashed this window
                            olive::Gx2Renderer &gx = *gx2_renderer();
                            static uint64_t a, b2, c2, d2, e2, f2;
                            WHBLogPrintf("[olive] TEXHASH not watchable %llu (%llu KB, %llu ms), watched but written %llu (%llu KB, %llu ms)",
                                         (unsigned long long)(gx.hashn_unwatch - a), (unsigned long long)((gx.hashb_unwatch - b2) >> 10),
                                         (unsigned long long)OSTicksToMilliseconds(gx.hasht_unwatch - e2),
                                         (unsigned long long)(gx.hashn_written - c2), (unsigned long long)((gx.hashb_written - d2) >> 10),
                                         (unsigned long long)OSTicksToMilliseconds(gx.hasht_written - f2));
                            a = gx.hashn_unwatch, b2 = gx.hashb_unwatch, c2 = gx.hashn_written, d2 = gx.hashb_written, e2 = gx.hasht_unwatch, f2 = gx.hasht_written;
                        }
                        if (m.gpu.pstate_count) {  // option 2 sizing: state writes that restate the value, and the top methods
                            static uint64_t pw, ps;
                            static uint32_t pb[0x800];
                            std::vector<std::pair<uint32_t, uint32_t>> v;
                            for (uint32_t q = 0; q < 0x800; q++)
                                if (m.gpu.pstate_same_by[q] != pb[q]) v.push_back({m.gpu.pstate_same_by[q] - pb[q], q});
                            std::sort(v.rbegin(), v.rend());
                            char pbuf[400];
                            const uint64_t dw = m.gpu.pstate_writes - pw, ds = m.gpu.pstate_same - ps;
                            int pk = snprintf(pbuf, sizeof pbuf, "[olive] PSTATE state writes %llu, same value %llu (%llu permille) | top methods:", (unsigned long long)dw,
                                              (unsigned long long)ds, dw ? (unsigned long long)(ds * 1000 / dw) : 0ull);
                            for (size_t q = 0; q < v.size() && q < 12; q++) pk += snprintf(pbuf + pk, sizeof pbuf - pk, " %04x:%u", v[q].second << 2, v[q].first);
                            WHBLogPrintf("%s", pbuf);
                            pw = m.gpu.pstate_writes, ps = m.gpu.pstate_same;
                            memcpy(pb, m.gpu.pstate_same_by, sizeof pb);
                        }
                        if (m.jit && m.jit->api_skip) {  // T3a
                            static uint32_t pc[x86::jit::API_SKIP_SLOTS], pk2[x86::jit::API_SKIP_SLOTS];
                            const auto &st = m.jit->stats;
                            char ab[300];
                            int ak = snprintf(ab, sizeof ab, "[olive] APISKIP calls/skipped:");
                            for (const auto &e : m.jit->api_skip_table()) {  // the title's entries whose bit is on
                                if (!(m.jit->api_skip & e.bit)) continue;
                                unsigned q = 0;
                                while (q < x86::jit::API_SKIP_SLOTS - 1 && !((e.bit >> q) & 1)) q++;
                                ak += snprintf(ab + ak, sizeof ab - ak, " %s %u/%u", e.name, st.api_calls[q] - pc[q], st.api_skips[q] - pk2[q]);
                                if (ak > (int)sizeof ab - 40) break;
                            }
                            WHBLogPrintf("%s", ab);
                            for (unsigned q = 0; q < x86::jit::API_SKIP_SLOTS; q++) pc[q] = st.api_calls[q], pk2[q] = st.api_skips[q];
                        }
                        {  // T3 offline check: push-buffer jumps / subroutine calls / words inside called buffers, the command range
                            static uint64_t pj, pc, pw;
                            WHBLogPrintf("[olive] PBUF jumps %llu, calls %llu, words in called buffers %llu (of %llu pushed in all); commands read from %08x-%08x",
                                         (unsigned long long)(m.gpu.pb_jumps - pj), (unsigned long long)(m.gpu.pb_calls - pc),
                                         (unsigned long long)(m.gpu.pb_call_words - pw), (unsigned long long)m.gpu.pushed_words, m.gpu.pb_lo, m.gpu.pb_hi);
                            pj = m.gpu.pb_jumps, pc = m.gpu.pb_calls, pw = m.gpu.pb_call_words;
                        }
                        if (m.count_kcalls) {  // T1: per guest thread: instructions, core-1 time in run(), kernel calls by ordinal
                            static std::map<uint32_t, std::pair<uint64_t, uint64_t>> pth;  // ethread -> executed, run ticks
                            static std::map<uint32_t, std::vector<uint32_t>> pkc;
                            uint64_t tot_i = 0, tot_t = 0;
                            for (auto &t : m.threads) tot_i += t->executed - pth[t->ethread].first, tot_t += t->run_ticks - pth[t->ethread].second;
                            for (auto &t : m.threads) {
                                auto &p = pth[t->ethread];
                                const uint64_t di = t->executed - p.first, dt = t->run_ticks - p.second;
                                p = {t->executed, t->run_ticks};
                                if (!di && !dt) continue;
                                char tb2[400];
                                int tk = snprintf(tb2, sizeof tb2, "[olive] GTHREAD %08x start %08x arg %08x prio %d: instructions %llu permille, run time %llu permille (%llu ms) | kcalls (ord:n)",
                                                  t->ethread, t->start_addr, t->start_arg, t->priority, tot_i ? di * 1000 / tot_i : 0ull,
                                                  tot_t ? dt * 1000 / tot_t : 0ull, (unsigned long long)OSTicksToMilliseconds(dt));
                                auto &pk = pkc[t->ethread];
                                if (!t->kcalls.empty()) {
                                    if (pk.size() != t->kcalls.size()) pk.assign(t->kcalls.size(), 0);
                                    std::vector<std::pair<uint32_t, uint32_t>> kv;
                                    for (uint32_t o = 0; o < t->kcalls.size(); o++)
                                        if (t->kcalls[o] != pk[o]) kv.push_back({t->kcalls[o] - pk[o], o});
                                    std::sort(kv.rbegin(), kv.rend());
                                    for (size_t q = 0; q < kv.size() && q < 10; q++) tk += snprintf(tb2 + tk, sizeof tb2 - tk, " %u:%u", kv[q].second, kv[q].first);
                                    pk = t->kcalls;
                                }
                                WHBLogPrintf("%s", tb2);
                            }
                        }
                        if (olive::led::on) {  // I1: core 1 ledger, ms in the last report interval; the sum is the thread's wall time
                            static uint64_t prev[olive::led::L_N];
                            char lb[400];
                            int lk = snprintf(lb, sizeof lb, "[olive] LEDGER ms:");
                            uint64_t sum = 0;
                            for (int i = 0; i < olive::led::L_N; i++) {
                                const uint64_t d = olive::led::acc[i] - prev[i];
                                prev[i] = olive::led::acc[i], sum += d;
                                lk += snprintf(lb + lk, sizeof lb - lk, " %s %llu", olive::led::names[i], (unsigned long long)(d / 62150));
                            }
                            snprintf(lb + lk, sizeof lb - lk, " | sum %llu", (unsigned long long)(sum / 62150));
                            WHBLogPrintf("%s", lb);
                        }
                        WHBLogPrintf("[olive] SETVS callee ms (inclusive): fvf 287620 %llu, upload 287e00 %llu, consts 287810 %llu, view 2843a0 %llu, cblock 288040 %llu",
                                     (unsigned long long)(tb[5] / 62150), (unsigned long long)(tb[6] / 62150), (unsigned long long)(tb[7] / 62150),
                                     (unsigned long long)(tb[8] / 62150), (unsigned long long)(tb[9] / 62150));
                    }
                    for (uint32_t i = 0; i < x86::jit::g_natcheck_n; i++) WHBLogPrintf("[olive] %s", x86::jit::g_natcheck_msg[i]);
                    x86::jit::g_natcheck_n = 0;
                    static uint32_t pcl[6];
                    const uint32_t *cl = m.jit->slow_cls;
                    WHBLogPrintf("[olive] SLOWCLS rd RAM %u MMIO %u | wr RAM %u code page %u watched page %u MMIO %u", cl[0] - pcl[0],
                                 cl[1] - pcl[1], cl[2] - pcl[2], cl[3] - pcl[3], cl[4] - pcl[4], cl[5] - pcl[5]);
                    memcpy(pcl, cl, sizeof pcl);
                    static uint32_t psr[5];
                    const uint32_t *sr = m.jit->str_refused;
                    WHBLogPrintf("[olive] STRREFUSED size %u, destination outside RAM %u, code page %u, source outside RAM %u",
                                 sr[0] - psr[0], sr[1] - psr[1], sr[2] - psr[2], sr[3] - psr[3]);
                    memcpy(psr, sr, sizeof psr);
                }
                {  // x87 forms the fast helper left to the interpreter (D8+op: op << 8 | modrm-ish; C0+ = register forms)
                    std::vector<std::pair<uint64_t, uint32_t>> top;
                    for (uint32_t o = 0; o < 0x800; o++)
                        if (st.x87_fb[o] != pjs.x87_fb[o]) top.push_back({st.x87_fb[o] - pjs.x87_fb[o], o});
                    std::sort(top.rbegin(), top.rend());
                    char fb[400];
                    int k = snprintf(fb, sizeof fb, "[olive] X87FB");
                    for (size_t i = 0; i < top.size() && i < 10; i++)
                        k += snprintf(fb + k, sizeof fb - k, " %x:%02x:%llu", 0xD8 + (top[i].second >> 8), top[i].second & 0xFF,
                                      (unsigned long long)top[i].first);
                    {
                        static uint64_t pw[4];
                        const uint64_t *w = x86::jit::g_x87_fld32_why;
                        k += snprintf(fb + k, sizeof fb - k, " | fld m32 why: masks %llu stack %llu ram %llu value %llu",
                                      (unsigned long long)(w[0] - pw[0]), (unsigned long long)(w[1] - pw[1]),
                                      (unsigned long long)(w[2] - pw[2]), (unsigned long long)(w[3] - pw[3]));
                        memcpy(pw, w, sizeof pw);
                        static uint64_t prs[3];
                        const uint64_t *rs = x86::jit::g_x87_run_stats;
                        k += snprintf(fb + k, sizeof fb - k, " | runs: commits %llu bails %llu refused %llu",
                                      (unsigned long long)(rs[0] - prs[0]), (unsigned long long)(rs[1] - prs[1]), (unsigned long long)(rs[2] - prs[2]));
                        memcpy(prs, rs, sizeof prs);
                    }
                    WHBLogPrintf("%s", fb);
                    memcpy(pjs.x87_fb, st.x87_fb, sizeof pjs.x87_fb);
                    // every x87 instruction outside compiled runs (one helper call each), top 12 by form
                    top.clear();
                    for (uint32_t o = 0; o < 0x800; o++)
                        if (st.x87_calls[o] != pjs.x87_calls[o]) top.push_back({st.x87_calls[o] - pjs.x87_calls[o], o});
                    std::sort(top.rbegin(), top.rend());
                    k = snprintf(fb, sizeof fb, "[olive] X87C outside runs:");
                    for (size_t i = 0; i < top.size() && i < 12; i++)
                        k += snprintf(fb + k, sizeof fb - k, " %x:%02x:%llu", 0xD8 + (top[i].second >> 8), top[i].second & 0xFF,
                                      (unsigned long long)top[i].first);
                    WHBLogPrintf("%s", fb);
                    memcpy(pjs.x87_calls, st.x87_calls, sizeof pjs.x87_calls);
                }
                pjs.code_bytes = st.code_bytes, pjs.block_insns = st.block_insns;
                pjs.blocks = st.blocks, pjs.insns = st.insns, pjs.invalidations = st.invalidations, pjs.flushes = st.flushes;
                pjs.fallback_insns = st.fallback_insns, pjs.interp_steps = st.interp_steps, pjs.dispatches = st.dispatches, pjs.links = st.links;
            }
}
