// The 5 s statistics lines (PERF, WAITS, KICK, SPLIT, FASTMEM, JIT, ...)
#include "hle/titles/mvc2.h"
#include "app.h"
#include "bench_stats.h"
#include <map>
#include "jit/x87_fast.h"
#include "common/ledger.h"

// ---- I9 (measurement plan step 2): guest frame times on the emulator thread. A frame ends at the first vertical
// blank that sees a new guest flip; its time is the emulator thread's wall time since the previous one (time base).
// Histogram per report interval and, with the ledger on, the ledger split of the slowest frame in the interval.
static uint32_t g_fr_flips, g_fr_t, g_fr_hist[8], g_fr_n, g_fr_max;
static bool g_fr_skip;  // the frame that contains a statistics report (its printing) is not counted
static uint64_t g_fr_led[olive::led::L_N], g_fr_max_led[olive::led::L_N];
// T3b (marker d3dwatch, content file d3dwatch.txt: guest addresses in hex, up to 32): at each listed entry the
// call's eax / ecx / edx and the first three stack arguments are compared with the previous call of the same entry:
// calls, repeats of the previous call's values, repeats with no other listed call in between, distinct value sets
// (up to 64). Pointer arguments compare by address only. D3DW lines every report window (cumulative).
struct D3dW {
    uint32_t eip, key[6], dk[64];
    bool have;
    uint64_t calls, same_prev, same_consec, slot_same[6];
    uint32_t nd;
    int kslot, vslot;  // keyed mode (both >= 0): the value repeats the last value seen for the same key
    uint32_t maddr;    // bits mode ("m <addr>"): how often each bit of the word at this guest address is set at entry
    uint64_t bitn[32];
    // inputs mode ("h <term>..."): a hash of the listed inputs, repeats of the previous call's counted; terms: ADDR:LEN
    // (guest memory, hex), aN+OFF:LEN (memory at slot N's value + OFF), sN (slot N's value); slots 0-5 eax ecx edx a1 a2 a3
    struct Term { int slot; uint32_t addr, len; };
    std::vector<Term> *terms;
    uint32_t last_hash;
    uint64_t hash_same;
    uint64_t keyed_same;
    std::map<uint32_t, uint32_t> *last;
};
static std::vector<D3dW> g_dw;
static int g_dw_last = -1;
static bool d3dwatch_cb(x86::Cpu &c, uint32_t eip)
{
    for (size_t i = 0; i < g_dw.size(); i++) {
        D3dW &w = g_dw[i];
        if (w.eip != eip) continue;
        if (w.terms) {
            uint32_t k[6] = {c.r[0], c.r[1], c.r[2], 0, 0, 0};
            if (const uint8_t *st = c.mem ? c.mem->translate(c.r[4] + 4, 12) : nullptr)
                for (int q = 0; q < 3; q++) k[3 + q] = (uint32_t)st[4 * q] | st[4 * q + 1] << 8 | st[4 * q + 2] << 16 | (uint32_t)st[4 * q + 3] << 24;
            uint32_t h = 2166136261u;
            for (const auto &t : *w.terms) {
                if (t.slot >= 0 && !t.len) { h = (h ^ k[t.slot]) * 16777619u; continue; }
                const uint32_t a = (t.slot >= 0 ? k[t.slot] : 0) + t.addr;
                const uint8_t *p = c.mem ? c.mem->translate(a, t.len) : nullptr;
                if (!p) { h = (h ^ 0xDEADu) * 16777619u; continue; }
                for (uint32_t q = 0; q < t.len; q++) h = (h ^ p[q]) * 16777619u;
            }
            w.calls++;
            if (w.have && h == w.last_hash) w.hash_same++;
            w.last_hash = h, w.have = true;
            continue;
        }
        if (w.maddr) {
            w.calls++;
            if (const uint8_t *p = c.mem ? c.mem->translate(w.maddr, 4) : nullptr) {
                const uint32_t v = (uint32_t)p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
                for (int q = 0; q < 32; q++) w.bitn[q] += (v >> q) & 1;
            }
            continue;
        }
        if (w.kslot >= 0) {  // keyed: per key, does the value repeat the key's last value
            uint32_t k[6] = {c.r[0], c.r[1], c.r[2], 0, 0, 0};
            if (const uint8_t *st = c.mem ? c.mem->translate(c.r[4] + 4, 12) : nullptr)
                for (int q = 0; q < 3; q++) k[3 + q] = (uint32_t)st[4 * q] | st[4 * q + 1] << 8 | st[4 * q + 2] << 16 | (uint32_t)st[4 * q + 3] << 24;
            w.calls++;
            auto it = w.last->find(k[w.kslot]);
            if (it != w.last->end() && it->second == k[w.vslot]) w.keyed_same++;
            if (w.last->size() < 4096 || it != w.last->end()) (*w.last)[k[w.kslot]] = k[w.vslot];
            w.nd = (uint32_t)w.last->size();
            continue;
        }
        uint32_t k[6] = {c.r[0], c.r[1], c.r[2], 0, 0, 0};
        if (const uint8_t *st = c.mem ? c.mem->translate(c.r[4] + 4, 12) : nullptr)
            for (int q = 0; q < 3; q++) k[3 + q] = (uint32_t)st[4 * q] | st[4 * q + 1] << 8 | st[4 * q + 2] << 16 | (uint32_t)st[4 * q + 3] << 24;
        w.calls++;
        if (w.have)
            for (int q = 0; q < 6; q++) w.slot_same[q] += k[q] == w.key[q];
        if (w.have && !memcmp(k, w.key, sizeof k)) {
            w.same_prev++;
            if (g_dw_last == (int)i) w.same_consec++;
        }
        uint32_t h = 2166136261u;
        for (int q = 0; q < 6; q++) h = (h ^ k[q]) * 16777619u;
        bool seen = false;
        for (uint32_t q = 0; q < w.nd && q < 64; q++) seen |= w.dk[q] == h;
        if (!seen && w.nd < 65) { if (w.nd < 64) w.dk[w.nd] = h; w.nd++; }
        memcpy(w.key, k, sizeof k);
        w.have = true;
        g_dw_last = (int)i;
    }
    return false;
}
void d3dwatch_start(olive::Machine &m)
{
    if (!m.jit) return;
    if (FILE *f = fopen("/vol/content/d3dwatch.txt", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f) && g_dw.size() < 32) {  // "<eip hex> [key slot] [value slot]" (slots 0-5: eax ecx edx a1 a2 a3)
            char *e;
            const uint32_t a = (uint32_t)strtoul(line, &e, 16);
            if (!a) continue;
            D3dW w{};
            w.eip = a, w.kslot = w.vslot = -1;
            int ks, vs;
            unsigned ma;
            if (sscanf(e, " m %x", &ma) == 1) w.maddr = ma;
            else if (strstr(e, " h ")) {
                w.terms = new std::vector<D3dW::Term>();
                char *q = strstr(e, " h ") + 3;
                for (char *tok = strtok(q, " \t\r\n"); tok; tok = strtok(nullptr, " \t\r\n")) {
                    D3dW::Term t{-1, 0, 0};
                    unsigned sl, off, len;
                    if (sscanf(tok, "a%u+%x:%x", &sl, &off, &len) == 3) t.slot = (int)sl, t.addr = off, t.len = len;
                    else if (sscanf(tok, "s%u", &sl) == 1) t.slot = (int)sl;
                    else if (sscanf(tok, "%x:%x", &off, &len) == 2) t.addr = off, t.len = len;
                    else continue;
                    w.terms->push_back(t);
                }
            }
            else if (sscanf(e, "%d %d", &ks, &vs) == 2 && ks >= 0 && ks < 6 && vs >= 0 && vs < 6) w.kslot = ks, w.vslot = vs, w.last = new std::map<uint32_t, uint32_t>();
            g_dw.push_back(w);
        }
        fclose(f);
    }
    for (auto &w : g_dw) m.jit->bench_targets.push_back(w.eip);
    m.jit->bench_cap = d3dwatch_cb;
    m.jit->flush_all();
    WHBLogPrintf("[olive] D3DW watching %u entries", (unsigned)g_dw.size());
}
void d3dwatch_report()
{
    if (g_dw.empty()) return;
    char b[400];
    // one line per entry: calls, all six repeated, distinct sets, and per value (eax ecx edx [esp+4] [esp+8] [esp+12])
    // the permille of calls that repeat the previous call's value
    for (auto &w : g_dw) {
        if (w.terms) {
            WHBLogPrintf("[olive] D3DW %08x inputs (%u terms): calls %llu, all inputs as the previous call %llu permille", w.eip, (unsigned)w.terms->size(),
                         (unsigned long long)w.calls, w.calls ? (unsigned long long)(w.hash_same * 1000 / w.calls) : 0ull);
            continue;
        }
        if (w.maddr) {
            int k = snprintf(b, sizeof b, "[olive] D3DW %08x calls %llu, bits of [%08x] set at entry (bit:permille):", w.eip, (unsigned long long)w.calls, w.maddr);
            for (int q = 0; q < 32; q++)
                if (w.bitn[q]) k += snprintf(b + k, sizeof b - k, " %d:%llu", q, (unsigned long long)(w.bitn[q] * 1000 / w.calls));
            WHBLogPrintf("%s", b);
            continue;
        }
        if (w.kslot >= 0) {
            WHBLogPrintf("[olive] D3DW %08x keyed slot %d by slot %d: calls %llu, value repeats its key's last value %llu permille, keys %u", w.eip,
                         w.vslot, w.kslot, (unsigned long long)w.calls, w.calls ? (unsigned long long)(w.keyed_same * 1000 / w.calls) : 0ull, w.nd);
            continue;
        }
        int k = snprintf(b, sizeof b, "[olive] D3DW %08x calls %llu all-repeat %llu distinct %u | per value permille eax/ecx/edx/a1/a2/a3:", w.eip,
                         (unsigned long long)w.calls, (unsigned long long)w.same_prev, w.nd);
        for (int q = 0; q < 6; q++) k += snprintf(b + k, sizeof b - k, " %llu", w.calls ? (unsigned long long)(w.slot_same[q] * 1000 / w.calls) : 0ull);
        WHBLogPrintf("%s", b);
    }
}

// T3b step 1 (marker d3dtrace, content file d3dtrace.txt: guest addresses in hex, up to 1024): every call into a listed
// entry during 2 vblanks (from 120 vblanks after the first one seen) is logged: vblank, eip, caller (return address),
// eax ecx edx, the first three stack arguments (D3DT lines, 3 calls a line; use cardlog on the console)
static std::vector<uint32_t> g_dt_list;
static std::vector<uint32_t> g_dt_buf;  // 9 words a call
static uint64_t g_dt_first;
static bool g_dt_done;
// T3b step 2: with a "d <addr>" line in d3dtrace.txt (the guest address holding the D3D device pointer), every
// traced call also logs the push put pointer (device +0) and, for the first DTW_CALLS calls, the words written since
// the previous traced call (what that call and its callees pushed)
static uint32_t g_dt_dev, g_dt_prev_put;
static std::vector<uint32_t> g_dt_words;  // per dumped call: eip, put0, n, then n words
constexpr unsigned DTW_CALLS = 60, DTW_MAX = 160;
static bool d3dtrace_cb(x86::Cpu &c, uint32_t eip)
{
    olive::Machine *m = g_m;
    if (!m || g_dt_done) return false;
    if (!g_dt_first) g_dt_first = m->vblanks;
    if (m->vblanks < g_dt_first + 120 || m->vblanks >= g_dt_first + 122 || g_dt_buf.size() >= 9 * 60000) return false;
    uint32_t w[6] = {0, 0, 0, 0, 0, 0};
    if (const uint8_t *st = c.mem ? c.mem->translate(c.r[4], 16) : nullptr)
        for (int q = 0; q < 4; q++) w[q] = (uint32_t)st[4 * q] | st[4 * q + 1] << 8 | st[4 * q + 2] << 16 | (uint32_t)st[4 * q + 3] << 24;
    uint32_t put = 0;
    if (g_dt_dev && c.mem) {
        const uint8_t *dp = c.mem->translate(g_dt_dev, 4);
        const uint32_t dev = dp ? (uint32_t)dp[0] | dp[1] << 8 | dp[2] << 16 | (uint32_t)dp[3] << 24 : 0;
        const uint8_t *pp = dev ? c.mem->translate(dev, 4) : nullptr;
        put = pp ? (uint32_t)pp[0] | pp[1] << 8 | pp[2] << 16 | (uint32_t)pp[3] << 24 : 0;
        static unsigned dumped;
        if (dumped < DTW_CALLS && g_dt_prev_put && put > g_dt_prev_put) {
            const uint32_t n = std::min<uint32_t>((put - g_dt_prev_put) / 4, DTW_MAX);
            g_dt_words.push_back(g_dt_buf.size() >= 9 ? g_dt_buf[g_dt_buf.size() - 8] : 0);  // the previous call's eip
            g_dt_words.push_back(g_dt_prev_put), g_dt_words.push_back(n);
            for (uint32_t k = 0; k < n; k++) {
                const uint8_t *q = c.mem->translate(g_dt_prev_put + 4 * k, 4);
                g_dt_words.push_back(q ? (uint32_t)q[0] | q[1] << 8 | q[2] << 16 | (uint32_t)q[3] << 24 : 0xdeadbeef);
            }
            dumped++;
        }
        g_dt_prev_put = put;
    }
    const uint32_t rec[9] = {(uint32_t)m->vblanks, eip, w[0], c.r[0], g_dt_dev ? put : c.r[1], c.r[2], w[1], w[2], w[3]};
    g_dt_buf.insert(g_dt_buf.end(), rec, rec + 9);
    return false;
}
void d3dtrace_start(olive::Machine &m)
{
    if (!m.jit) return;
    if (FILE *f = fopen("/vol/content/d3dtrace.txt", "r")) {
        char line[64];
        while (fgets(line, sizeof line, f) && g_dt_list.size() < 1024)
            if (line[0] == 'd') g_dt_dev = (uint32_t)strtoul(line + 1, nullptr, 16);
            else if (uint32_t a = (uint32_t)strtoul(line, nullptr, 16)) g_dt_list.push_back(a);
        fclose(f);
    }
    g_dt_buf.reserve(9 * 60000);
    m.jit->bench_targets.insert(m.jit->bench_targets.end(), g_dt_list.begin(), g_dt_list.end());
    m.jit->bench_cap = d3dtrace_cb;
    m.jit->flush_all();
    WHBLogPrintf("[olive] D3DT tracing %u entries", (unsigned)g_dt_list.size());
}
void d3dtrace_report(olive::Machine &m)
{
    if (g_dt_list.empty() || g_dt_done || !g_dt_first || m.vblanks < g_dt_first + 123) return;
    g_dt_done = true;
    const size_t n = g_dt_buf.size() / 9;
    WHBLogPrintf("[olive] D3DT %u calls (vblank:eip:caller:eax:%s:edx:a1:a2:a3)", (unsigned)n, g_dt_dev ? "put" : "ecx");
    for (size_t i = 0; i + 3 <= g_dt_words.size();) {  // the words pushed between traced calls (T3b step 2)
        const uint32_t ceip = g_dt_words[i], put0 = g_dt_words[i + 1], nw = g_dt_words[i + 2];
        i += 3;
        char wb[420];
        for (uint32_t k = 0; k < nw; k += 24) {
            int wk = snprintf(wb, sizeof wb, "[olive] D3DW %x %x +%u:", ceip, put0, k);
            for (uint32_t q = k; q < nw && q < k + 24; q++) wk += snprintf(wb + wk, sizeof wb - wk, " %x", g_dt_words[i + q]);
            WHBLogPrintf("%s", wb);
        }
        i += nw;
    }
    char b[400];
    for (size_t i = 0; i < n; i += 3) {
        int k = snprintf(b, sizeof b, "[olive] D3DT");
        for (size_t j = i; j < n && j < i + 3; j++) {
            const uint32_t *r = &g_dt_buf[9 * j];
            k += snprintf(b + k, sizeof b - k, " %u:%x:%x:%x:%x:%x:%x:%x:%x", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]);
        }
        WHBLogPrintf("%s", b);
    }
}

// T2 (marker frametl): per vblank, what each core did: core 1 instructions (k), core 1 in run() / draining the GPU
// side, the parser's pusher time and its software-method (trap) time, the submitter's draw + sync time, in us; a
// line every 10 vblanks (FTL v:kinsn:run:drain:pusher:trap:draw)
void ftl_vblank(olive::Machine &mm)
{
    static uint64_t pi, pr, pdq, ppu, ptr, pdr, n;
    static char line[400];
    static int k;
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    const uint64_t ins = mm.instructions, run = mm.cpu_ticks, dq = mm.gpu.cpu_quiesce_ticks, pu = mm.gpu.pusher_ticks,
                   tr = mm.gpu.method_ticks[olive::Nv2a::MG_OTHER], dr = gx2.draw_ticks + gx2.sync_ticks;
    if (n++) {
        if (!k) k = snprintf(line, sizeof line, "[olive] FTL");
        auto us = [](uint64_t t) { return (unsigned long long)OSTicksToMicroseconds(t); };
        k += snprintf(line + k, sizeof line - k, " %llu:%llu:%llu:%llu:%llu:%llu:%llu", (unsigned long long)(mm.vblanks % 100000),
                      (unsigned long long)((ins - pi) / 1000), us(run - pr), us(dq - pdq), us(pu - ppu), us(tr - ptr), us(dr - pdr));
        if (n % 10 == 0) { WHBLogPrintf("%s", line); k = 0; }
    }
    pi = ins, pr = run, pdq = dq, ppu = pu, ptr = tr, pdr = dr;
}

void frames_vblank(olive::Machine &mm)
{
    const uint32_t f = mm.gpu.guest_flips.load();
    uint32_t t;
    __asm__ volatile("mftb %0" : "=r"(t));
    if (f == g_fr_flips) return;
    g_fr_flips = f;
    if (olive::led::on) olive::led::leave(olive::led::enter(olive::led::cur));  // bring the ledger up to now
    if (g_fr_t && g_fr_skip) g_fr_skip = false;
    else if (g_fr_t) {
        const uint32_t us = (uint32_t)((uint64_t)(t - g_fr_t) * 1000 / 62150);
        static const uint32_t edges[7] = {16700, 20000, 25000, 33400, 50000, 100000, 200000};
        int b = 0;
        while (b < 7 && us >= edges[b]) b++;
        g_fr_hist[b]++, g_fr_n++;
        if (us > g_fr_max) {
            g_fr_max = us;
            for (int i = 0; i < olive::led::L_N; i++) g_fr_max_led[i] = olive::led::acc[i] - g_fr_led[i];
        }
    }
    g_fr_t = t;
    for (int i = 0; i < olive::led::L_N; i++) g_fr_led[i] = olive::led::acc[i];
}
void frames_report()
{
    if (!g_fr_n) return;
    WHBLogPrintf("[olive] FRAMES %u frames: <16.7ms %u, 16.7-20 %u, 20-25 %u, 25-33.4 %u, 33.4-50 %u, 50-100 %u, 100-200 %u, 200+ %u | slowest %u.%u ms",
                 g_fr_n, g_fr_hist[0], g_fr_hist[1], g_fr_hist[2], g_fr_hist[3], g_fr_hist[4], g_fr_hist[5], g_fr_hist[6], g_fr_hist[7],
                 g_fr_max / 1000, (g_fr_max % 1000) / 100);
    if (olive::led::on) {
        char b[400];
        int k = snprintf(b, sizeof b, "[olive] FRAMES slowest frame ledger (us):");
        for (int i = 0; i < olive::led::L_N; i++)
            if (g_fr_max_led[i] * 1000 / 62150) k += snprintf(b + k, sizeof b - k, " %s %llu", olive::led::names[i], (unsigned long long)(g_fr_max_led[i] * 1000 / 62150));
        WHBLogPrintf("%s", b);
    }
    memset(g_fr_hist, 0, sizeof g_fr_hist), g_fr_n = 0, g_fr_max = 0;
    g_fr_skip = true;
}
#include "video/wait_probe.h"
#include "video/bink_native.h"

// the 5 s statistics lines (emulator thread, between runs): guest progress, GPU, JIT, waits, the split, fastmem
void stats_report(olive::Machine &m, PerfState &ps)
{
    uint64_t &perf_at = ps.perf_at, &pv = ps.pv, &pi = ps.pi, &pt = ps.pt, &pp = ps.pp;
    uint64_t &pdraw = ps.pdraw, &psync = ps.psync, &psyncs = ps.psyncs, &preloads = ps.preloads, &run_ticks = ps.run_ticks;
    uint64_t &pexec = ps.pexec, &pmr = ps.pmr, &pmw = ps.pmw, &papu = ps.papu;
    uint64_t &pvert = ps.pvert, &pverts = ps.pverts, &pflush = ps.pflush, &ppush = ps.ppush, &ptick = ps.ptick, &pcpu = ps.pcpu;
    uint64_t &pkc = ps.pkc, &ploops = ps.ploops, &phash = ps.phash, &phb = ps.phb, &pdec = ps.pdec;
    const uint64_t t0 = ps.t0;
    auto executed_now = [&m] { uint64_t n = 0; for (auto &t : m.threads) n += t->executed; return n; };
    olive::Gx2Renderer &gx2 = *gx2_renderer();
            WHBLogPrintf("[olive] PERF t=%llus vblanks=%llu (+%llu) Minstr=+%llu triangles=+%llu pixels=+%llu gx2draws=%llu texuploads=%llu"
                         " | ms: draw %llu sync %llu (%llu syncs, %llu reloads) vertex %llu (%llu) flush %llu pusher %llu run %llu hash %llu (%llu KB) decode %llu",
                         (unsigned long long)(ms_since(t0) / 1000), (unsigned long long)m.vblanks,
                         (unsigned long long)(m.vblanks - pv), (unsigned long long)((m.instructions - pi) / 1000000),
                         (unsigned long long)(m.gpu.triangles - pt), (unsigned long long)(m.gpu.pixels - pp),
                         (unsigned long long)gx2.draws, (unsigned long long)gx2.tex_uploads,
                         (unsigned long long)OSTicksToMilliseconds(gx2.draw_ticks - pdraw),
                         (unsigned long long)OSTicksToMilliseconds(gx2.sync_ticks - psync),
                         (unsigned long long)(gx2.syncs - psyncs), (unsigned long long)(gx2.reloads - preloads),
                         (unsigned long long)OSTicksToMilliseconds(m.gpu.vertex_ticks - pvert),
                         (unsigned long long)(m.gpu.vertices - pverts),
                         (unsigned long long)OSTicksToMilliseconds(m.gpu.flush_ticks - pflush),
                         (unsigned long long)OSTicksToMilliseconds(m.gpu.pusher_ticks - ppush),
                         (unsigned long long)OSTicksToMilliseconds(run_ticks),
                         (unsigned long long)OSTicksToMilliseconds(gx2.hash_ticks - phash), (unsigned long long)((gx2.hashed_bytes - phb) >> 10),
                         (unsigned long long)OSTicksToMilliseconds(gx2.decode_ticks - pdec));
            {  // the game's own frame rate: finished frames (flips, else scanout changes) over this window
                static uint32_t pgf, psc;
                const uint32_t gf = m.gpu.guest_flips.load(), sc = m.gpu.scanout_changes.load();
                const uint64_t win = ms_since(perf_at), fr = (uint32_t)(gf - pgf) ? (uint32_t)(gf - pgf) : (uint32_t)(sc - psc);
                WHBLogPrintf("[olive] FPS game %llu.%llu (flips +%llu, scanouts +%llu, %llu ms)", (unsigned long long)(fr * 1000 / (win ? win : 1)),
                             (unsigned long long)(fr * 10000 / (win ? win : 1) % 10), (unsigned long long)(uint32_t)(gf - pgf), (unsigned long long)(uint32_t)(sc - psc),
                             (unsigned long long)win);
                pgf = gf, psc = sc;
            }
            if (m.jit && m.jit->nenv.bink) {  // native Bink (marker binknative): video frames per window, decoder time
                static olive::bink::Stats pb;
                olive::bink::Stats b;
                olive::bink::stats(b);
                const uint64_t dec = b.decoded - pb.decoded;
                if (b.expands != pb.expands || b.guest != pb.guest || dec)
                    WHBLogPrintf("[olive] BINK frames native %llu guest %llu | decoded %llu shown %llu dropped %llu | waits %llu (%llu ms) |"
                                 " decode %llu ms (%llu us/frame) convert %llu ms copy %llu ms | restarts %llu errors %llu | check %llu/%llu bad",
                                 (unsigned long long)(b.expands - pb.expands), (unsigned long long)(b.guest - pb.guest), (unsigned long long)dec,
                                 (unsigned long long)(b.shown - pb.shown), (unsigned long long)(b.dropped - pb.dropped),
                                 (unsigned long long)(b.waits - pb.waits), (unsigned long long)((b.wait_us - pb.wait_us) / 1000),
                                 (unsigned long long)((b.decode_us - pb.decode_us) / 1000),
                                 (unsigned long long)(dec ? (b.decode_us - pb.decode_us) / dec : 0),
                                 (unsigned long long)((b.convert_us - pb.convert_us) / 1000), (unsigned long long)((b.copy_us - pb.copy_us) / 1000),
                                 (unsigned long long)(b.restarts - pb.restarts), (unsigned long long)(b.errors - pb.errors),
                                 (unsigned long long)b.check_bad, (unsigned long long)b.check_frames);
                pb = b;
            }
            for (std::string l; olive::bink::next_line(l);) WHBLogPrintf("[olive] %s", l.c_str());
            {  // GPU register traffic: the most read offsets
                std::vector<std::pair<uint64_t, uint32_t>> top;
                for (auto &kv : m.gpu.read_offsets) top.push_back({kv.second, kv.first});
                std::sort(top.rbegin(), top.rend());
                char tb[160] = "";
                int k = 0;
                for (size_t i = 0; i < top.size() && i < 4; i++) k += snprintf(tb + k, sizeof tb - k, " %06x:%llu", top[i].second, (unsigned long long)top[i].first);
                WHBLogPrintf("[olive] MMIO reads=+%llu writes=+%llu top%s", (unsigned long long)(m.gpu.mmio_reads - pmr),
                             (unsigned long long)(m.gpu.mmio_writes - pmw), tb);
                pmr = m.gpu.mmio_reads, pmw = m.gpu.mmio_writes;
                m.gpu.read_offsets.clear();
            }
            static uint64_t pspin, pafr, pavo;
            WHBLogPrintf("[olive] PROF ms: tick %llu (apu %llu: %llu frames, %llu voices) cpu %llu kcall %llu | loops %llu executed %llu M | spin skipped %llu M",
                         (unsigned long long)OSTicksToMilliseconds(m.tick_ticks - ptick), (unsigned long long)OSTicksToMilliseconds(m.apu_ticks - papu),
                         (unsigned long long)(m.apu_frames - pafr), (unsigned long long)(m.apu_voices - pavo),
                         (unsigned long long)OSTicksToMilliseconds(m.cpu_ticks - pcpu),
                         (unsigned long long)OSTicksToMilliseconds(m.kcall_ticks - pkc), (unsigned long long)(m.sched_loops - ploops), (unsigned long long)((executed_now() - pexec) / 1000000), (unsigned long long)((m.spin_skipped - pspin) / 1000000));
            pspin = m.spin_skipped, pafr = m.apu_frames, pavo = m.apu_voices;
            papu = m.apu_ticks;
            stats_gpu(m, ps);  // bench_stats_gpu.cpp
            pexec = executed_now();
            {  // the kernel calls that took the most time (ordinal: ms / calls)
                static uint64_t pot[olive::MAX_ORDINAL];
                static uint32_t poc[olive::MAX_ORDINAL];
                std::vector<std::pair<uint64_t, uint32_t>> top;
                for (uint32_t o = 0; o < olive::MAX_ORDINAL; o++)
                    if (m.kcall_ord_ticks[o] != pot[o]) top.push_back({m.kcall_ord_ticks[o] - pot[o], o});
                std::sort(top.rbegin(), top.rend());
                char kb[300];
                int kk = snprintf(kb, sizeof kb, "[olive] KCALL");
                for (size_t i = 0; i < top.size() && i < 6; i++)
                    kk += snprintf(kb + kk, sizeof kb - kk, " %u:%llu/%u", top[i].second, (unsigned long long)OSTicksToMilliseconds(top[i].first),
                                   m.kcall_ord_calls[top[i].second] - poc[top[i].second]);
                static uint64_t pfr, pfb, pfh;
                kk += snprintf(kb + kk, sizeof kb - kk, " | reads %llu (host %llu), %llu KB", (unsigned long long)(m.file_reads - pfr),
                               (unsigned long long)(m.file_host_reads - pfh), (unsigned long long)((m.file_read_bytes - pfb) >> 10));
                static uint64_t pfw, pfwb, pfx;
                kk += snprintf(kb + kk, sizeof kb - kk, " | writes %llu, %llu KB, gaps %llu KB", (unsigned long long)(m.file_writes - pfw),
                               (unsigned long long)((m.file_write_bytes - pfwb) >> 10), (unsigned long long)((m.file_extend_bytes - pfx) >> 10));
                pfw = m.file_writes, pfwb = m.file_write_bytes, pfx = m.file_extend_bytes;
                pfr = m.file_reads, pfb = m.file_read_bytes, pfh = m.file_host_reads;
                static uint64_t pkf;
                kk += snprintf(kb + kk, sizeof kb - kk, " | fast %llu", (unsigned long long)(m.jit ? m.jit->stats.kcalls_fast - pkf : 0));
                if (m.jit) pkf = m.jit->stats.kcalls_fast;
                if (m.async_reads) {  // marker asyncread: reads that completed later, and the emulator's waits for the worker
                    static uint64_t par, pwt, pw;
                    kk += snprintf(kb + kk, sizeof kb - kk, " | async %llu, waited %llu ms (%llu)", (unsigned long long)(m.io_async_reads - par),
                                   (unsigned long long)OSTicksToMilliseconds(m.io_wait_ticks - pwt), (unsigned long long)(m.io_waits - pw));
                    par = m.io_async_reads, pwt = m.io_wait_ticks, pw = m.io_waits;
                }
                if (!top.empty()) WHBLogPrintf("%s", kb);
                memcpy(pot, m.kcall_ord_ticks, sizeof pot);
                memcpy(poc, m.kcall_ord_calls, sizeof poc);
            }
            ptick = m.tick_ticks, pcpu = m.cpu_ticks, pkc = m.kcall_ticks, ploops = m.sched_loops;
            stats_cpu(m, ps);  // bench_stats_cpu.cpp
            stats_video(m, ps);  // bench_stats_video.cpp
            stats_prof(m);       // bench_stats_prof.cpp
            phash = gx2.hash_ticks, phb = gx2.hashed_bytes, pdec = gx2.decode_ticks;
            pvert = m.gpu.vertex_ticks, pverts = m.gpu.vertices, pflush = m.gpu.flush_ticks, ppush = m.gpu.pusher_ticks;
            pdraw = gx2.draw_ticks, psync = gx2.sync_ticks, psyncs = gx2.syncs, preloads = gx2.reloads, run_ticks = 0;
            pv = m.vblanks, pi = m.instructions, pt = m.gpu.triangles, pp = m.gpu.pixels;
            perf_at = OSGetSystemTime();
}
