// The 5 s statistics lines of the guest CPU side, one function per group of lines: the JIT (JIT, LOOKUP, STRHIST,
// JITC, CMPFOLLOW, SLOWMEM, JITSZ, JITOP), interpreter fallbacks (FALLBACK, FASTSQRT), natives (NATIVE, NATCHECK,
// SLOWCLS, STRREFUSED), the title and the guest (title lines, FRAMES, APUGEN, TEXHASH, APISKIP, PBUF, LEDGER) and the
// x87 fast path (X87FB, X87C). stats.cpp calls stats_cpu.
#include "bench/internal.h"
#include "bench/stats.h"
#include <string.h>
#include <algorithm>
#include <vector>
#include <map>
#include "jit/x87/fast.h"
#include "common/ledger.h"
#include "host/bink/bink_native.h"

// JIT churn: new blocks, code-write invalidations, full flushes, interpreter fallbacks; the dispatcher's lookups
static void stats_jit_blocks(olive::Machine &m, const x86::jit::Stats &st, const x86::jit::Stats &pjs)
{
    WHBLogPrintf("[olive] JIT blocks=+%llu insns=+%llu invalidations=+%llu flushes=+%llu fallback=+%llu interp=+%llu overruns=+%llu dispatches=+%llu links=+%llu code=+%llu KB for %llu insns, largest %llu bytes at %08llx",
                 (unsigned long long)(st.blocks - pjs.blocks), (unsigned long long)(st.insns - pjs.insns),
                 (unsigned long long)(st.invalidations - pjs.invalidations), (unsigned long long)(st.flushes - pjs.flushes),
                 (unsigned long long)(st.fallback_insns - pjs.fallback_insns), (unsigned long long)(st.interp_steps - pjs.interp_steps), (unsigned long long)(st.overruns - pjs.overruns),
                 (unsigned long long)(st.dispatches - pjs.dispatches), (unsigned long long)(st.links - pjs.links),
                 (unsigned long long)((st.code_bytes - pjs.code_bytes) >> 10), (unsigned long long)(st.block_insns - pjs.block_insns),
                 (unsigned long long)st.max_block_bytes, (unsigned long long)st.max_block_eip);
    // the dispatcher's block lookups (direct table / hash map / none: compile or interpreter)
    static uint64_t plf, plm, pln;
    WHBLogPrintf("[olive] LOOKUP direct %llu, map %llu, none %llu", (unsigned long long)(st.lk_fast - plf),
                 (unsigned long long)(st.lk_map - plm), (unsigned long long)(st.lk_none - pln));
    plf = st.lk_fast, plm = st.lk_map, pln = st.lk_none;
    {  // item 7: why the dispatcher ran (slice start, static exit not linked, dynamic exit, hot, kernel call, interpreter step):
       // direct / map / none each; the map hits' direct slots (another eip / empty or dropped)
        static uint64_t pw[6][3], pc, ps;
        uint64_t d[6][3];
        for (int i = 0; i < 6; i++)
            for (int k = 0; k < 3; k++) d[i][k] = st.lk_why[i][k] - pw[i][k], pw[i][k] = st.lk_why[i][k];
        WHBLogPrintf("[olive] LOOKUP why slice %llu/%llu/%llu static %llu/%llu/%llu dynamic %llu/%llu/%llu hot %llu/%llu/%llu "
                     "kcall %llu/%llu/%llu interp %llu/%llu/%llu | map hits: collision %llu, empty %llu",
                     (unsigned long long)d[0][0], (unsigned long long)d[0][1], (unsigned long long)d[0][2], (unsigned long long)d[1][0],
                     (unsigned long long)d[1][1], (unsigned long long)d[1][2], (unsigned long long)d[2][0], (unsigned long long)d[2][1],
                     (unsigned long long)d[2][2], (unsigned long long)d[3][0], (unsigned long long)d[3][1], (unsigned long long)d[3][2],
                     (unsigned long long)d[4][0], (unsigned long long)d[4][1], (unsigned long long)d[4][2], (unsigned long long)d[5][0],
                     (unsigned long long)d[5][1], (unsigned long long)d[5][2], (unsigned long long)(st.lk_coll - pc),
                     (unsigned long long)(st.lk_stale - ps));
        pc = st.lk_coll, ps = st.lk_stale;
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
}

// compile and flush time, code growth; compare-idiom superblocks (totals)
static void stats_jit_code(olive::Machine &m, const x86::jit::Stats &st, const x86::jit::Stats &pjs)
{
    static uint64_t prc;
    WHBLogPrintf("[olive] JITC compile %llu ms, flush %llu ms, hot code %llu KB of %llu KB (code area %u KB) | recompiles +%llu, last flush at %llu KB with %llu blocks",
                 (unsigned long long)OSTicksToMilliseconds(st.compile_ticks - pjs.compile_ticks),
                 (unsigned long long)OSTicksToMilliseconds(st.flush_ticks - pjs.flush_ticks),
                 (unsigned long long)((st.hot_bytes - pjs.hot_bytes) >> 10),
                 (unsigned long long)((st.code_bytes - pjs.code_bytes) >> 10), m.jit->code_area_size() >> 10,
                 (unsigned long long)(st.recompiles - prc), (unsigned long long)(st.flush_used >> 10), (unsigned long long)st.flush_blocks);
    prc = st.recompiles;
    {
        static uint64_t pt[6];
        const uint64_t *t = st.unit_ir_ticks;
        WHBLogPrintf("[olive] JITIR ms by stage: scan %llu lift %llu verify %llu promote %llu lower %llu backend %llu | units %llu"
                     " | async installed %llu stale %llu, hot to installed avg %llu ms",
                     (unsigned long long)OSTicksToMilliseconds(t[0] - pt[0]), (unsigned long long)OSTicksToMilliseconds(t[1] - pt[1]),
                     (unsigned long long)OSTicksToMilliseconds(t[2] - pt[2]), (unsigned long long)OSTicksToMilliseconds(t[3] - pt[3]),
                     (unsigned long long)OSTicksToMilliseconds(t[4] - pt[4]), (unsigned long long)OSTicksToMilliseconds(t[5] - pt[5]),
                     (unsigned long long)st.unit_ir, (unsigned long long)st.unit_async, (unsigned long long)st.unit_stale,
                     (unsigned long long)(st.unit_async ? OSTicksToMilliseconds(st.unit_async_lat / st.unit_async) : 0));
        memcpy(pt, t, sizeof pt);
        static uint64_t pw[6];
        const uint64_t *wt = st.unit_ir_wticks;
        if (wt[1] || wt[3])
            WHBLogPrintf("[olive] JITIRWK worker ms: lift %llu verify %llu promote %llu lower %llu backend phases %llu",
                         (unsigned long long)OSTicksToMilliseconds(wt[1] - pw[1]), (unsigned long long)OSTicksToMilliseconds(wt[2] - pw[2]),
                         (unsigned long long)OSTicksToMilliseconds(wt[3] - pw[3]), (unsigned long long)OSTicksToMilliseconds(wt[4] - pw[4]),
                         (unsigned long long)OSTicksToMilliseconds(st.unit_ir_wbticks[0] + st.unit_ir_wbticks[1] + st.unit_ir_wbticks[2] + st.unit_ir_wbticks[3] - pw[5]));
        memcpy(pw, wt, sizeof pw);
        pw[5] = st.unit_ir_wbticks[0] + st.unit_ir_wbticks[1] + st.unit_ir_wbticks[2] + st.unit_ir_wbticks[3];
        static uint64_t pb[6];
        const uint64_t *bt = st.unit_ir_bticks;
        WHBLogPrintf("[olive] JITIRB backend ms: layout %llu liveness %llu fuse %llu allocate %llu emit %llu rest %llu",
                     (unsigned long long)OSTicksToMilliseconds(bt[0] - pb[0]), (unsigned long long)OSTicksToMilliseconds(bt[1] - pb[1]),
                     (unsigned long long)OSTicksToMilliseconds(bt[2] - pb[2]), (unsigned long long)OSTicksToMilliseconds(bt[3] - pb[3]),
                     (unsigned long long)OSTicksToMilliseconds(bt[4] - pb[4]), (unsigned long long)OSTicksToMilliseconds(bt[5] - pb[5]));
        memcpy(pb, bt, sizeof pb);
        const uint64_t *sw = st.unit_ir_stubw;
        WHBLogPrintf("[olive] JITIRW words %llu, out of line: slow memory %llu, trap %llu, kind3 %llu, interp %llu, budget %llu",
                     (unsigned long long)st.unit_ir_words, (unsigned long long)(sw[0] + sw[1]), (unsigned long long)sw[2],
                     (unsigned long long)sw[3], (unsigned long long)sw[4], (unsigned long long)sw[5]);
    }
    m.jit->report_unit_counts([](const char *l) { WHBLogPrintf("[olive] %s", l); });  // fu_count: JITIRC, JITGUARD
    WHBLogPrintf("[olive] JITDROP drops +%llu: by a write %llu (units %llu), replaced by a unit's alias %llu, aliases with their unit %llu",
                 (unsigned long long)(st.invalidations - pjs.invalidations), (unsigned long long)(st.drop_write - pjs.drop_write),
                 (unsigned long long)(st.drop_write_units - pjs.drop_write_units), (unsigned long long)(st.drop_replaced - pjs.drop_replaced),
                 (unsigned long long)(st.drop_alias - pjs.drop_alias));
    WHBLogPrintf("[olive] CMPFOLLOW (H1, totals) side jccs compiled %llu, probing blocks %llu, decided taken %llu fall-through %llu neither %llu",
                 (unsigned long long)st.cmp_side, (unsigned long long)st.cmp_probe, (unsigned long long)st.cmp_decided[0],
                 (unsigned long long)st.cmp_decided[1], (unsigned long long)st.cmp_decided[2]);
}

// loads / stores that took the slow path, by 64 KB region (top 6 each), then reset; trapped pages, code protection
static void stats_slow_memory(olive::Machine &m, const x86::jit::Stats &st)
{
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
    uint32_t tp = 0, tg = 0;
    m.jit->trap_counts(tp, tg);
    sk += snprintf(sb + sk, sizeof sb - sk, " | trapped pages %u granules %u", tp, tg);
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
}

// block sizes over the run so far (blocks, KB per bin); body words by x86 opcode (decoder op: 0x0xx one-byte map,
// 0x1xx 0F map), most first: op:insns/words per insn
static void stats_code_shape(const x86::jit::Stats &st)
{
    WHBLogPrintf("[olive] JITSZ <256B %llu (%llu KB), <1K %llu (%llu KB), <4K %llu (%llu KB), <16K %llu (%llu KB), more %llu (%llu KB)",
                 (unsigned long long)st.size_n[0], (unsigned long long)(st.size_bytes[0] >> 10),
                 (unsigned long long)st.size_n[1], (unsigned long long)(st.size_bytes[1] >> 10),
                 (unsigned long long)st.size_n[2], (unsigned long long)(st.size_bytes[2] >> 10),
                 (unsigned long long)st.size_n[3], (unsigned long long)(st.size_bytes[3] >> 10),
                 (unsigned long long)st.size_n[4], (unsigned long long)(st.size_bytes[4] >> 10));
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

// executed interpreter fallbacks by opcode (top 10) and by form (op/reg, m = memory operand; top 12); the fast
// fsqrt's start-up self-test (once: off if this machine's fmadd is not exact, as in Cemu)
static void stats_fallbacks(const x86::jit::Stats &st, x86::jit::Stats &pjs)
{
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
    // item 5: the x87 register forms by instruction (d9/6.2 = fptan: op / reg . rm)
    tf.clear();
    for (uint32_t f = 0; f < 8 * 64; f++)
        if (st.fallback_x87r[f] != pjs.fallback_x87r[f]) tf.push_back({st.fallback_x87r[f] - pjs.fallback_x87r[f], f});
    std::sort(tf.rbegin(), tf.rend());
    k = snprintf(fb, sizeof fb, "[olive] FALLBACK x87 forms:");
    for (size_t i = 0; i < tf.size() && i < 12; i++)
        k += snprintf(fb + k, sizeof fb - k, " %02x/%u.%u:%u", 0xD8 + (tf[i].second >> 6), (tf[i].second >> 3) & 7, tf[i].second & 7, (unsigned)tf[i].first);
    WHBLogPrintf("%s", fb);
    memcpy(pjs.fallback_x87r, st.fallback_x87r, sizeof pjs.fallback_x87r);
    static bool told;
    if (!told && x86::jit::g_x87_fast_sqrt_selftest >= 0) {
        told = true;
        WHBLogPrintf("[olive] FASTSQRT self-test %s: fast fsqrt %s", x86::jit::g_x87_fast_sqrt_selftest ? "passed" : "FAILED",
                     x86::jit::g_x87_fast_sqrt ? "on" : "off (softfloat)");
    }
}

// the title's natives (calls / refused, installed order)
static void stats_natives(olive::Machine &m, const x86::jit::Stats &st)
{
    static uint64_t pnc, pnr, pnb[x86::jit::MAX_NATIVES], pnrb[x86::jit::MAX_NATIVES];
    char nb[600];
    int nk = snprintf(nb, sizeof nb, "[olive] NATIVE calls %llu, refused %llu | by routine (calls/refused):",
                      (unsigned long long)(st.native_calls - pnc), (unsigned long long)(st.native_refused - pnr));
    for (size_t i = 0; i < m.jit->native_count() && nk < (int)sizeof nb - 40; i++) {
        nk += snprintf(nb + nk, sizeof nb - nk, " %s %llu/%llu", m.jit->native_desc((int)i).name, (unsigned long long)(st.native_by[i] - pnb[i]),
                       (unsigned long long)(st.native_ref_by[i] - pnrb[i]));
        pnb[i] = st.native_by[i], pnrb[i] = st.native_ref_by[i];
    }
    WHBLogPrintf("%s", nb);
    pnc = st.native_calls, pnr = st.native_refused;
}

// the title's own lines (TitleProfile::report; time base 62.15 MHz on the console), guest frame times, APU voice
// frames by fast-path outcome, why textures were hashed, API skips, push-buffer calls, the core-1 ledger
static void stats_guest(olive::Machine &m)
{
    if (m.title && m.title->report) m.title->report([](const char *line) { WHBLogPrintf("%s", line); }, 62150);
    frames_report();
    {
        static uint64_t pg[7];
        char gb[300];
        snprintf(gb, sizeof gb, "[olive] APUGEN voice frames: fast %llu | not: off %llu, no fetch %llu, step %llu, loop %llu, end %llu, stream %llu",
                 (unsigned long long)(m.apu.gen_why[0] - pg[0]), (unsigned long long)(m.apu.gen_why[1] - pg[1]),
                 (unsigned long long)(m.apu.gen_why[2] - pg[2]), (unsigned long long)(m.apu.gen_why[3] - pg[3]),
                 (unsigned long long)(m.apu.gen_why[4] - pg[4]), (unsigned long long)(m.apu.gen_why[5] - pg[5]),
                 (unsigned long long)(m.apu.gen_why[6] - pg[6]));
        WHBLogPrintf("%s", gb);
        memcpy(pg, m.apu.gen_why, sizeof pg);
    }
    {
        olive::Gx2Renderer &gx = *gx2_renderer();
        static uint64_t a, b2, c2, d2, e2, f2;
        WHBLogPrintf("[olive] TEXHASH not watchable %llu (%llu KB, %llu ms), watched but written %llu (%llu KB, %llu ms)",
                     (unsigned long long)(gx.hashn_unwatch - a), (unsigned long long)((gx.hashb_unwatch - b2) >> 10),
                     (unsigned long long)OSTicksToMilliseconds(gx.hasht_unwatch - e2),
                     (unsigned long long)(gx.hashn_written - c2), (unsigned long long)((gx.hashb_written - d2) >> 10),
                     (unsigned long long)OSTicksToMilliseconds(gx.hasht_written - f2));
        a = gx.hashn_unwatch, b2 = gx.hashb_unwatch, c2 = gx.hashn_written, d2 = gx.hashb_written, e2 = gx.hasht_unwatch, f2 = gx.hasht_written;
    }
    if (m.jit && m.jit->api_skip) {  // the title's API skip entries whose bit is on: calls / skipped
        static uint32_t pc[x86::jit::API_SKIP_SLOTS], pk2[x86::jit::API_SKIP_SLOTS];
        const auto &st = m.jit->stats;
        char ab[300];
        int ak = snprintf(ab, sizeof ab, "[olive] APISKIP calls/skipped:");
        for (const auto &e : m.jit->api_skip_table()) {
            if (!(m.jit->api_skip & e.bit)) continue;
            unsigned q = 0;
            while (q < x86::jit::API_SKIP_SLOTS - 1 && !((e.bit >> q) & 1)) q++;
            ak += snprintf(ab + ak, sizeof ab - ak, " %s %u/%u", e.name, st.api_calls[q] - pc[q], st.api_skips[q] - pk2[q]);
            if (ak > (int)sizeof ab - 40) break;
        }
        WHBLogPrintf("%s", ab);
        for (unsigned q = 0; q < x86::jit::API_SKIP_SLOTS; q++) pc[q] = st.api_calls[q], pk2[q] = st.api_skips[q];
    }
    {  // push-buffer jumps / subroutine calls / words inside called buffers, the command range
        static uint64_t pj, pc, pw;
        WHBLogPrintf("[olive] PBUF jumps %llu, calls %llu, words in called buffers %llu (of %llu pushed in all); commands read from %08x-%08x",
                     (unsigned long long)(m.gpu.pb_jumps - pj), (unsigned long long)(m.gpu.pb_calls - pc),
                     (unsigned long long)(m.gpu.pb_call_words - pw), (unsigned long long)m.gpu.pushed_words, m.gpu.pb_lo, m.gpu.pb_hi);
        pj = m.gpu.pb_jumps, pc = m.gpu.pb_calls, pw = m.gpu.pb_call_words;
    }
    if (olive::led::on) {  // core-1 ledger, ms in the last report interval; the sum is the thread's wall time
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
}

// queued native checks (marker nativecheck), slow memory accesses by class, string ops the JIT refused
static void stats_checks(olive::Machine &m)
{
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

// x87 forms the fast helper left to the interpreter (D8+op: op << 8 | modrm-ish; C0+ = register forms), why fld m32
// stayed out, the compiled runs; then every x87 instruction outside compiled runs (one helper call each), top 12
static void stats_x87(const x86::jit::Stats &st, x86::jit::Stats &pjs)
{
    std::vector<std::pair<uint64_t, uint32_t>> top;
    for (uint32_t o = 0; o < 0x800; o++)
        if (st.x87_fb[o] != pjs.x87_fb[o]) top.push_back({st.x87_fb[o] - pjs.x87_fb[o], o});
    std::sort(top.rbegin(), top.rend());
    char fb[400];
    int k = snprintf(fb, sizeof fb, "[olive] X87FB");
    for (size_t i = 0; i < top.size() && i < 10; i++)
        k += snprintf(fb + k, sizeof fb - k, " %x:%02x:%llu", 0xD8 + (top[i].second >> 8), top[i].second & 0xFF,
                      (unsigned long long)top[i].first);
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
    WHBLogPrintf("%s", fb);
    memcpy(pjs.x87_fb, st.x87_fb, sizeof pjs.x87_fb);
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

void stats_cpu(olive::Machine &m, PerfState &ps)
{
    if (!m.jit) return;
    x86::jit::Stats &pjs = ps.pjs;
    const x86::jit::Stats &st = m.jit->stats;
    stats_jit_blocks(m, st, pjs);
    stats_jit_code(m, st, pjs);
    stats_slow_memory(m, st);
    stats_code_shape(st);
    pjs.compile_ticks = st.compile_ticks, pjs.flush_ticks = st.flush_ticks, pjs.hot_bytes = st.hot_bytes;
    stats_fallbacks(st, pjs);
    stats_natives(m, st);
    stats_guest(m);
    stats_checks(m);
    stats_x87(st, pjs);
    pjs.code_bytes = st.code_bytes, pjs.block_insns = st.block_insns;
    pjs.blocks = st.blocks, pjs.insns = st.insns, pjs.invalidations = st.invalidations, pjs.flushes = st.flushes;
    pjs.fallback_insns = st.fallback_insns, pjs.interp_steps = st.interp_steps, pjs.dispatches = st.dispatches, pjs.links = st.links;
}
