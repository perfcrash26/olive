// The 5 s statistics lines of the GPU thread and the split (GPUT, WAITS, DRAINSPLIT, KICK, SPLIT, ...): bench_stats.cpp calls it
#include "hle/titles/mvc2.h"
#include "app.h"
#include "bench_stats.h"
#include <map>
#include "jit/x87_fast.h"
#include "common/ledger.h"
#include "video/wait_probe.h"
#include "video/bink_native.h"

void stats_gpu(olive::Machine &m, PerfState &ps)
{
    olive::Gx2Renderer &gx2 = *gx2_renderer();
            if (m.gpu.threaded) {  // stage 2a: GPU thread activity
                static uint64_t pr, py, pvb, plw, ppres, pskip, pbusy, plock, pq, psw, pvs, ppt2, pcw;
                // busy: the GPU thread's ms out of its idle wait; cpu waits: the guest thread's ms waiting for the
                // lock and for the GPU to drain (idle guest, status registers). Guest-limited: GPU busy < 5000 and
                // few waits; GPU-limited: GPU busy near 5000 and the waits large
                WHBLogPrintf("[olive] GPUT busy %llu ms (vblank sync %llu present %llu cpu-wait spin %llu) | cpu waits: drain %llu ms (%llu status), lock %llu ms (%llu) | runs %llu yields %llu vblanks %llu presents %llu skipped %llu",
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.gpu_busy_ticks - pbusy),
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.gpu_vsync_ticks - pvs),
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.gpu_present_ticks - ppt2),
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.gpu_cpuwait_ticks - pcw),
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.cpu_quiesce_ticks - pq),
                             (unsigned long long)(m.gpu.status_waits - psw),
                             (unsigned long long)OSTicksToMilliseconds(m.gpu.cpu_lock_ticks - plock),
                             (unsigned long long)(m.gpu.cpu_lock_waits - plw),
                             (unsigned long long)(m.gpu.gpu_runs - pr), (unsigned long long)(m.gpu.gpu_yields - py),
                             (unsigned long long)(m.gpu.gpu_vblanks - pvb),
                             (unsigned long long)(gx2.presents - ppres), (unsigned long long)(g_present_skips - pskip));
                pr = m.gpu.gpu_runs, py = m.gpu.gpu_yields, pvb = m.gpu.gpu_vblanks, plw = m.gpu.cpu_lock_waits;
                ppres = gx2.presents, pskip = g_present_skips;
                pbusy = m.gpu.gpu_busy_ticks, plock = m.gpu.cpu_lock_ticks, pq = m.gpu.cpu_quiesce_ticks, psw = m.gpu.status_waits;
                pvs = m.gpu.gpu_vsync_ticks, ppt2 = m.gpu.gpu_present_ticks, pcw = m.gpu.gpu_cpuwait_ticks;
                {  // checklist N1.1 / N4.1 / N5.1: where the emulator thread's time goes besides running guest code
                    static uint64_t ppace, pgl, pcg, pcgn, ptk, pap, pdw, pfd, ppd, pgk;
                    const uint64_t tk = m.tick_ticks - ptk, ap = m.apu_ticks - pap, cg = m.callg_ticks - pcg;
                    WHBLogPrintf("[olive] WAITS pace %llu ms, g_lock %llu ms, drain %llu ms, gpu lock %llu ms | tick %llu ms = apu %llu + guest callbacks %llu (%llu) + other %llu",
                                 (unsigned long long)OSTicksToMilliseconds(g_wait_pace_ticks - ppace),
                                 (unsigned long long)OSTicksToMilliseconds(g_wait_glock_ticks - pgl),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.drain_wall_ticks - pdw),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.cpu_lock_ticks - pgk),
                                 (unsigned long long)OSTicksToMilliseconds(tk), (unsigned long long)OSTicksToMilliseconds(ap),
                                 (unsigned long long)OSTicksToMilliseconds(cg), (unsigned long long)(m.callg_n - pcgn),
                                 (unsigned long long)OSTicksToMilliseconds(tk > ap + cg ? tk - ap - cg : 0));
                    WHBLogPrintf("[olive] DRAINSPLIT drain %llu ms: GPU thread meanwhile in the pusher %llu ms, of that in draws %llu ms",
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.drain_wall_ticks - pdw),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.pusher_ticks_dr - ppd),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.flush_ticks_dr - pfd));
                    {  // idle: skips and drains by the event the skip goes to (W1: which drains could skip without the GPU)
                        static uint64_t pis[4], pid[4];
                        WHBLogPrintf("[olive] IDLE skips vblank %llu timer %llu tick %llu thread %llu | drains vblank %llu timer %llu tick %llu thread %llu",
                                     (unsigned long long)(m.idle_skip_n[0] - pis[0]), (unsigned long long)(m.idle_skip_n[1] - pis[1]),
                                     (unsigned long long)(m.idle_skip_n[2] - pis[2]), (unsigned long long)(m.idle_skip_n[3] - pis[3]),
                                     (unsigned long long)(m.idle_drain_n[0] - pid[0]), (unsigned long long)(m.idle_drain_n[1] - pid[1]),
                                     (unsigned long long)(m.idle_drain_n[2] - pid[2]), (unsigned long long)(m.idle_drain_n[3] - pid[3]));
                        for (int i = 0; i < 4; i++) pis[i] = m.idle_skip_n[i], pid[i] = m.idle_drain_n[i];
                    }
                    {  // GPU split: where a drain's time goes (parser catching up, then the submitter: by record type,
                       // and its waits on the GPU hardware)
                        static uint64_t pdp, pds, psg, pst[16], psn[16];
                        static const char *rn[16] = {"pad", "state", "arrays", "program", "tris", "zeta", "colour", "occ",
                                                     "report", "sem", "kick", "sync", "vblank", "cpuclear", "?", "?"};
                        char b[400];
                        int k = snprintf(b, sizeof b, "[olive] DRAINSUB parser %llu ms, submitter %llu ms (GPU waits %llu ms) | submitter work by record (ms/n):",
                                         (unsigned long long)OSTicksToMilliseconds(m.gpu.drain_parser_ticks - pdp),
                                         (unsigned long long)OSTicksToMilliseconds(m.gpu.drain_sub_ticks - pds),
                                         (unsigned long long)OSTicksToMilliseconds(m.gpu.sub_dr_gpuwait_ticks - psg));
                        for (int t = 0; t < 16; t++) {
                            const uint64_t d = m.gpu.sub_dr_ticks[t] - pst[t], n = m.gpu.sub_dr_n[t] - psn[t];
                            if (n && k < 360) k += snprintf(b + k, sizeof b - k, " %s %llu/%llu", rn[t], (unsigned long long)OSTicksToMilliseconds(d), (unsigned long long)n);
                            pst[t] = m.gpu.sub_dr_ticks[t], psn[t] = m.gpu.sub_dr_n[t];
                        }
                        WHBLogPrintf("%s", b);
                        pdp = m.gpu.drain_parser_ticks, pds = m.gpu.drain_sub_ticks, psg = m.gpu.sub_dr_gpuwait_ticks;
                    }
                    ppace = g_wait_pace_ticks, pgl = g_wait_glock_ticks, pcg = m.callg_ticks, pcgn = m.callg_n, ptk = m.tick_ticks;
                    pap = m.apu_ticks, pdw = m.gpu.drain_wall_ticks, pfd = m.gpu.flush_ticks_dr, ppd = m.gpu.pusher_ticks_dr;
                    pgk = m.gpu.cpu_lock_ticks;
                }
                {  // checklist 0.1 / 0.2: guest kicks, and the drain waits by cause (ms, count, average KB queued at the start)
                    static uint64_t pk, pkb, pqt[4], pqn[4], pqb[4];
                    char wb[256];
                    int o = 0;
                    static const char *const qn[4] = {"idle", "spin", "status", "other"};
                    for (int q = 0; q < 4; q++) {
                        const uint64_t n = m.gpu.q_n[q] - pqn[q];
                        o += snprintf(wb + o, sizeof wb - o, " %s %llu ms /%llu (%llu KB)", qn[q],
                                      (unsigned long long)OSTicksToMilliseconds(m.gpu.q_ticks[q] - pqt[q]), (unsigned long long)n,
                                      (unsigned long long)(n ? (m.gpu.q_bytes[q] - pqb[q]) / n / 1024 : 0));
                        pqt[q] = m.gpu.q_ticks[q], pqn[q] = m.gpu.q_n[q], pqb[q] = m.gpu.q_bytes[q];
                    }
                    static uint64_t ppw, pgs, pps, ppwn, ppwt;
                    static uint64_t ppc, ppsh, ppsa, ppd;
                    WHBLogPrintf("[olive] PIPE skips %llu, waits %llu (%llu ms) | calls %llu: same frame done %llu, same frame ahead %llu, drains %llu, new frames %llu",
                                 (unsigned long long)(m.gpu.pipe_skips - pps), (unsigned long long)(m.gpu.pipe_waits - ppwn),
                                 (unsigned long long)OSTicksToMilliseconds(m.gpu.pipe_wait_ticks - ppwt), (unsigned long long)(m.gpu.pipe_calls - ppc),
                                 (unsigned long long)(m.gpu.pipe_same_hit - ppsh), (unsigned long long)(m.gpu.pipe_same_ahead - ppsa),
                                 (unsigned long long)(m.gpu.pipe_drains - ppd),
                                 (unsigned long long)((m.gpu.pipe_calls - ppc) - (m.gpu.pipe_same_hit - ppsh) - (m.gpu.pipe_same_ahead - ppsa) - (m.gpu.pipe_drains - ppd)));
                    ppc = m.gpu.pipe_calls, ppsh = m.gpu.pipe_same_hit, ppsa = m.gpu.pipe_same_ahead, ppd = m.gpu.pipe_drains;
                    pps = m.gpu.pipe_skips, ppwn = m.gpu.pipe_waits, ppwt = m.gpu.pipe_wait_ticks;
                    WHBLogPrintf("[olive] KICK %llu kicks, %llu KB (max %llu KB), %llu woke the GPU thread, %llu GPU sleeps | put range %08x-%08x | drain by cause:%s",
                                 (unsigned long long)(m.gpu.kicks - pk), (unsigned long long)((m.gpu.kick_bytes - pkb) / 1024),
                                 (unsigned long long)(m.gpu.kick_max / 1024), (unsigned long long)(m.gpu.put_wakes - ppw),
                                 (unsigned long long)(m.gpu.gpu_sleeps - pgs), (unsigned)m.gpu.put_lo, (unsigned)m.gpu.put_hi, wb);
                    m.gpu.put_lo = ~0u, m.gpu.put_hi = 0;
                    pk = m.gpu.kicks, pkb = m.gpu.kick_bytes, m.gpu.kick_max = 0, ppw = m.gpu.put_wakes, pgs = m.gpu.gpu_sleeps;
                    if (m.jit && m.jit->fastmem()) {  // olive A: faults resumed in slow paths, fast sites compiled
                        static uint32_t pf;
                        const uint32_t f = g_fastmem_faults;
                        WHBLogPrintf("[olive] FASTMEM %u faults, %u fast sites, %llu MMIO sites patched", (unsigned)(f - pf), (unsigned)m.jit->fault_sites(),
                                     (unsigned long long)m.jit->stats.mmio_patches);
                        pf = f;
                    }
                    if (g_split) {  // B1: records, state words sent, parser waits for the submitter, submitter busy
                        static uint64_t sr, ssw, swn, swt, sfw, sbt;
                        const uint64_t ssw0 = ssw;
                        WHBLogPrintf("[olive] SPLIT %llu records, %llu state words, %llu waits (%llu ms), %llu full-ring waits, submitter busy %llu ms | late refusals %llu, too big %llu",
                                     (unsigned long long)(m.gpu.split_records - sr), (unsigned long long)(m.gpu.split_state_words - ssw),
                                     (unsigned long long)(m.gpu.split_waits - swn), (unsigned long long)OSTicksToMilliseconds(m.gpu.split_wait_ticks - swt),
                                     (unsigned long long)(m.gpu.split_full_waits - sfw), (unsigned long long)OSTicksToMilliseconds(m.gpu.split_sub_busy_ticks - sbt),
                                     (unsigned long long)g_shadow.split_late_refusals, (unsigned long long)m.gpu.split_too_big);
                        sr = m.gpu.split_records, ssw = m.gpu.split_state_words, swn = m.gpu.split_waits, swt = m.gpu.split_wait_ticks;
                        sfw = m.gpu.split_full_waits, sbt = m.gpu.split_sub_busy_ticks;
                        {  // P0 (parser plan): dirty-state words a record scan finds, draw-program vertices and the inputs read
                            static uint64_t pdm, ppr, ppv, ppi;
                            const uint64_t dm = m.gpu.split_dirty_marked - pdm, pr = m.gpu.split_prog_recs - ppr;
                            const uint64_t pv = m.gpu.split_prog_verts - ppv, pi = m.gpu.split_prog_inputs - ppi;
                            WHBLogPrintf("[olive] SPLITREC dirty words marked %llu (sent %llu) | program records %llu, vertices %llu (%llu a record), inputs read %llu.%llu of 16 a vertex",
                                         (unsigned long long)dm, (unsigned long long)(m.gpu.split_state_words - ssw0),
                                         (unsigned long long)pr, (unsigned long long)pv, (unsigned long long)(pr ? pv / pr : 0),
                                         (unsigned long long)(pv ? pi / pv : 0), (unsigned long long)(pv ? pi * 10 / pv % 10 : 0));
                            pdm = m.gpu.split_dirty_marked, ppr = m.gpu.split_prog_recs, ppv = m.gpu.split_prog_verts, ppi = m.gpu.split_prog_inputs;
                        }
                        {  // B2b: why the parser waited for the submitter (n / ms), and its frame bound
                            static uint64_t pn[olive::Nv2a::PS_N], pt[olive::Nv2a::PS_N], pvs, ptdn, ptdt;
                            static const char *const pw[olive::Nv2a::PS_N] = {"blit", "swclear", "swtris", "trap", "other"};
                            char pb[380];
                            int pk = snprintf(pb, sizeof pb, "[olive] PSYNC parser waits for the submitter (n/ms):");
                            for (int i = 0; i < olive::Nv2a::PS_N; i++) {
                                pk += snprintf(pb + pk, sizeof pb - pk, " %s %llu/%llu", pw[i], (unsigned long long)(m.gpu.psync_n[i] - pn[i]),
                                               (unsigned long long)OSTicksToMilliseconds(m.gpu.psync_ticks[i] - pt[i]));
                                pn[i] = m.gpu.psync_n[i], pt[i] = m.gpu.psync_ticks[i];
                            }
                            snprintf(pb + pk, sizeof pb - pk, " | frame bound %llu ms | traps in drains %llu/%llu", (unsigned long long)OSTicksToMilliseconds(m.gpu.gpu_vsync_ticks - pvs),
                                     (unsigned long long)(m.gpu.trap_dr_n - ptdn), (unsigned long long)OSTicksToMilliseconds(m.gpu.trap_dr_ticks - ptdt));
                            pvs = m.gpu.gpu_vsync_ticks, ptdn = m.gpu.trap_dr_n, ptdt = m.gpu.trap_dr_ticks;
                            WHBLogPrintf("%s", pb);
                            // F4: hand-off latency per round-trip hop (n / average us) and the parser's waits while draining
                            static uint64_t l[10];
                            const olive::Nv2a &G = m.gpu;
                            const uint64_t c[10] = {G.lat_pwake_n, G.lat_pwake_ticks, G.lat_back_n, G.lat_back_ticks, G.lat_swake_n,
                                                    G.lat_swake_ticks, G.lat_wwake_n, G.lat_wwake_ticks, G.lat_pdr_n, G.lat_pdr_ticks};
                            auto avg = [&](int i) { const uint64_t n = c[i] - l[i]; return n ? (unsigned long long)(OSTicksToMicroseconds(c[i + 1] - l[i + 1]) / n) : 0ull; };
                            WHBLogPrintf("[olive] LAT n/avg us: parser wake %llu/%llu | drain hand-back %llu/%llu | submitter wake %llu/%llu | waiter wake %llu/%llu | parser waits in drains %llu/%llu ms",
                                         (unsigned long long)(c[0] - l[0]), avg(0), (unsigned long long)(c[2] - l[2]), avg(2),
                                         (unsigned long long)(c[4] - l[4]), avg(4), (unsigned long long)(c[6] - l[6]), avg(6),
                                         (unsigned long long)(c[8] - l[8]), (unsigned long long)OSTicksToMilliseconds(c[9] - l[9]));
                            for (int i = 0; i < 10; i++) l[i] = c[i];
                            // G1: the parser's time by stage inside drains, the drain's wait for the lock, what it found
                            static uint64_t pds[10], pdq[5], pdl;
                            static const char *const dsn[10] = {"none", "cpuwait", "frame", "relock", "pusher", "idle", "sync", "vblank", "loop", "woken"};
                            char db[360];
                            int dk = snprintf(db, sizeof db, "[olive] DRAINSTAGE parser ms:");
                            for (int i = 0; i < 10; i++) {
                                dk += snprintf(db + dk, sizeof db - dk, " %s %llu", dsn[i], (unsigned long long)OSTicksToMilliseconds(G.dstage_ticks[i] - pds[i]));
                                pds[i] = G.dstage_ticks[i];
                            }
                            const uint64_t dq[5] = {G.dq_n, G.dq_busy0, G.dq_work0, G.dq_vbl0, 0};
                            snprintf(db + dk, sizeof db - dk, " | lock wait %llu ms | drains %llu: parser busy %llu, work queued %llu, vblank queued %llu",
                                     (unsigned long long)OSTicksToMilliseconds(G.dq_lock_ticks - pdl), (unsigned long long)(dq[0] - pdq[0]),
                                     (unsigned long long)(dq[1] - pdq[1]), (unsigned long long)(dq[2] - pdq[2]), (unsigned long long)(dq[3] - pdq[3]));
                            for (int i = 0; i < 5; i++) pdq[i] = dq[i];
                            pdl = G.dq_lock_ticks;
                            WHBLogPrintf("%s", db);
                            // O1: the pusher inside drains (words, method ms by class) and why runs stop (all / in drains)
                            static uint64_t pwd, pwall, pmd[8], pst[6], pstd[6], prn, prnd;
                            char pb2[640];
                            int pk2 = snprintf(pb2, sizeof pb2, "[olive] DRAINPUSH words %llu in drains of %llu, runs %llu of %llu | ms in drains:",
                                               (unsigned long long)(G.pushed_words_dr - pwd), (unsigned long long)(G.pushed_words - pwall),
                                               (unsigned long long)(G.push_runs_dr - prnd), (unsigned long long)(G.push_runs - prn));
                            for (int i = 0; i < olive::Nv2a::MG_N; i++) {
                                pk2 += snprintf(pb2 + pk2, sizeof pb2 - pk2, " %s %llu", olive::Nv2a::method_group_name(i),
                                                (unsigned long long)OSTicksToMilliseconds(G.method_ticks_dr[i] - pmd[i]));
                                pmd[i] = G.method_ticks_dr[i];
                            }
                            static const char *const psn[6] = {"caughtup", "flip", "fifooff", "error", "yield", "off"};
                            pk2 += snprintf(pb2 + pk2, sizeof pb2 - pk2, " | stops (all/in drains):");
                            for (int i = 0; i < 6; i++) {
                                pk2 += snprintf(pb2 + pk2, sizeof pb2 - pk2, " %s %llu/%llu", psn[i], (unsigned long long)(G.push_stop[i] - pst[i]),
                                                (unsigned long long)(G.push_stop_dr[i] - pstd[i]));
                                pst[i] = G.push_stop[i], pstd[i] = G.push_stop_dr[i];
                            }
                            static uint64_t pfh, pfr;
                            pk2 += snprintf(pb2 + pk2, sizeof pb2 - pk2, " | flip holds %llu releases %llu", (unsigned long long)(G.flip_holds - pfh),
                                            (unsigned long long)(G.flip_releases - pfr));
                            pfh = G.flip_holds, pfr = G.flip_releases;
                            static uint64_t pil, pin, pst2[4], psn2[4];  // N5
                            const uint64_t iln = G.irq_lat_n - pin;
                            pk2 += snprintf(pb2 + pk2, sizeof pb2 - pk2, " | irq edge->delivery %llu/%llu us | stopped (n/ms): irq %llu/%llu fifooff %llu/%llu",
                                            (unsigned long long)iln, iln ? (unsigned long long)(OSTicksToMicroseconds(G.irq_lat_ticks - pil) / iln) : 0ull,
                                            (unsigned long long)(G.stopped_n[2] - psn2[2]), (unsigned long long)OSTicksToMilliseconds(G.stopped_ticks[2] - pst2[2]),
                                            (unsigned long long)(G.stopped_n[3] - psn2[3]), (unsigned long long)OSTicksToMilliseconds(G.stopped_ticks[3] - pst2[3]));
                            pil = G.irq_lat_ticks, pin = G.irq_lat_n;
                            for (int i = 0; i < 4; i++) pst2[i] = G.stopped_ticks[i], psn2[i] = G.stopped_n[i];
                            pwd = G.pushed_words_dr, pwall = G.pushed_words, prn = G.push_runs, prnd = G.push_runs_dr;
                            WHBLogPrintf("%s", pb2);
                        }
                        static const char *why[10] = {"swizzled", "aa", "occlusion", "cfmt", "nodma", "empty", "target", "texmode", "texkind", "shader"};
                        static uint64_t prg[10];
                        char rb[200];
                        int rk = 0;
                        rb[0] = 0;
                        olive::Gx2Renderer &gx = *gx2_renderer();
                        for (int r = 0; r < 10; r++)
                            if (gx.refused_gpu[r] != prg[r]) rk += snprintf(rb + rk, sizeof rb - rk, " %s:%llu", why[r], (unsigned long long)(gx.refused_gpu[r] - prg[r])), prg[r] = gx.refused_gpu[r];
                        if (rk) WHBLogPrintf("[olive] SPLITREFUSED program / direct draws by reason:%s", rb);
                        {  // late refusals by record type (cumulative)
                            char lb[120];
                            int lk = 0;
                            lb[0] = 0;
                            for (int t = 0; t < 16; t++)
                                if (g_shadow.split_late_by[t]) lk += snprintf(lb + lk, sizeof lb - lk, " type%d:%llu", t, (unsigned long long)g_shadow.split_late_by[t]);
                            if (lk) WHBLogPrintf("[olive] SPLITLATE by record type (total):%s", lb);
                        }
                    }
                }
                {  // which CPU accesses waited for the lock (top 5 by time; W = write, 1 vblank, 2 irq check)
                    std::vector<std::pair<uint64_t, uint32_t>> top;
                    for (auto &kv : m.gpu.lock_waits_at) top.push_back({kv.second.second, kv.first});
                    std::sort(top.rbegin(), top.rend());
                    char lb[200];
                    int k = snprintf(lb, sizeof lb, "[olive] LOCKWAIT");
                    for (size_t i = 0; i < top.size() && i < 5; i++)
                        k += snprintf(lb + k, sizeof lb - k, " %s%06x:%llu/%llums", (top[i].second >> 31) ? "W" : "",
                                      top[i].second & 0x7FFFFFFFu, (unsigned long long)m.gpu.lock_waits_at[top[i].second].first,
                                      (unsigned long long)OSTicksToMilliseconds(top[i].first));
                    WHBLogPrintf("%s", lb);
                    m.gpu.lock_waits_at.clear();
                }
            }
}
