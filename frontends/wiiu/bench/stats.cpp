// The 5 s statistics lines (PERF, FPS, BINK, MMIO, PROF, KCALL here; the CPU, GPU and video lines in stats_cpu.cpp,
// stats_gpu.cpp, stats_video.cpp), guest frame times (FRAMES) and the main thread's audio lines (AUDIO, PACE, APUCAP)
#include "bench/internal.h"
#include "bench/stats.h"
#include <map>
#include "jit/x87/fast.h"
#include "common/ledger.h"

// ---- I9 (measurement plan step 2): guest frame times on the emulator thread. A frame ends at the first vertical
// blank that sees a new guest flip; its time is the emulator thread's wall time since the previous one (time base).
// Histogram per report interval and, with the ledger on, the ledger split of the slowest frame in the interval.
static uint32_t g_fr_flips, g_fr_t, g_fr_hist[8], g_fr_n, g_fr_max;
static bool g_fr_skip;  // the frame that contains a statistics report (its printing) is not counted
static uint64_t g_fr_led[olive::led::L_N], g_fr_max_led[olive::led::L_N];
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
#include "hle/bink_natives.h"
#include "host/bink/bink_native.h"
#include "host/xmv/xmv_native.h"

// the game's own frame rate: finished frames (flips, else scanout changes) over this window
static void stats_game_fps(olive::Machine &m, uint64_t perf_at)
{
    static uint32_t pgf, psc;
    const uint32_t gf = m.gpu.guest_flips.load(), sc = m.gpu.scanout_changes.load();
    const uint64_t win = ms_since(perf_at), fr = (uint32_t)(gf - pgf) ? (uint32_t)(gf - pgf) : (uint32_t)(sc - psc);
    WHBLogPrintf("[olive] FPS game %llu.%llu (flips +%llu, scanouts +%llu, %llu ms)", (unsigned long long)(fr * 1000 / (win ? win : 1)),
                 (unsigned long long)(fr * 10000 / (win ? win : 1) % 10), (unsigned long long)(uint32_t)(gf - pgf), (unsigned long long)(uint32_t)(sc - psc),
                 (unsigned long long)win);
    pgf = gf, psc = sc;
}

// native Bink (marker binknative): video frames per window, decoder time; the decoder's own lines
static void stats_bink(olive::Machine &m)
{
    if (m.jit && x86::hle::bink_hooks()) {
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
    // native XMV (marker xmvnative): frames per window
    static olive::xmvnat::Stats px;
    olive::xmvnat::Stats x;
    olive::xmvnat::stats(x);
    if (x.frames != px.frames || x.refused != px.refused || x.skips != px.skips || x.held != px.held)
        WHBLogPrintf("[olive] XMVNATIVE frames %llu skips %llu held %llu refused %llu breaks %llu errors %llu | decode %llu ms (%llu us/frame)",
                     (unsigned long long)(x.frames - px.frames), (unsigned long long)(x.skips - px.skips), (unsigned long long)(x.held - px.held),
                     (unsigned long long)(x.refused - px.refused),
                     (unsigned long long)(x.breaks - px.breaks), (unsigned long long)(x.errors - px.errors), (unsigned long long)((x.us - px.us) / 1000),
                     (unsigned long long)(x.frames > px.frames ? (x.us - px.us) / (x.frames - px.frames) : 0));
    px = x;
    for (std::string l; olive::xmvnat::next_line(l);) WHBLogPrintf("[olive] %s", l.c_str());
}

// GPU register traffic: the most read offsets
static void stats_mmio(olive::Machine &m, uint64_t &pmr, uint64_t &pmw)
{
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

// the kernel calls that took the most time (ordinal: ms / calls), file reads and writes, asynchronous reads
static void stats_kernel_calls(olive::Machine &m)
{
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
    stats_game_fps(m, perf_at);
    stats_bink(m);
    stats_mmio(m, pmr, pmw);
    static uint64_t pspin, pafr, pavo;
    WHBLogPrintf("[olive] PROF ms: tick %llu (apu %llu: %llu frames, %llu voices) cpu %llu kcall %llu | loops %llu executed %llu M | spin skipped %llu M",
                 (unsigned long long)OSTicksToMilliseconds(m.tick_ticks - ptick), (unsigned long long)OSTicksToMilliseconds(m.apu_ticks - papu),
                 (unsigned long long)(m.apu.mixed_frames - pafr), (unsigned long long)(m.apu.mixed_voices - pavo),
                 (unsigned long long)OSTicksToMilliseconds(m.cpu_ticks - pcpu),
                 (unsigned long long)OSTicksToMilliseconds(m.kcall_ticks - pkc), (unsigned long long)(m.sched_loops - ploops), (unsigned long long)((executed_now() - pexec) / 1000000), (unsigned long long)((m.spin_skipped - pspin) / 1000000));
    pspin = m.spin_skipped, pafr = m.apu.mixed_frames, pavo = m.apu.mixed_voices;
    papu = m.apu_ticks;
    stats_gpu(m, ps);  // stats_gpu.cpp
    pexec = executed_now();
    stats_kernel_calls(m);
    ptick = m.tick_ticks, pcpu = m.cpu_ticks, pkc = m.kcall_ticks, ploops = m.sched_loops;
    stats_cpu(m, ps);  // stats_cpu.cpp
    stats_video(m, ps);  // stats_video.cpp
    if (m.gpu.trapprof) stats_trapprof(m);  // stats_gpu.cpp
    phash = gx2.hash_ticks, phb = gx2.hashed_bytes, pdec = gx2.decode_ticks;
    pvert = m.gpu.vertex_ticks, pverts = m.gpu.vertices, pflush = m.gpu.flush_ticks, ppush = m.gpu.pusher_ticks;
    pdraw = gx2.draw_ticks, psync = gx2.sync_ticks, psyncs = gx2.syncs, preloads = gx2.reloads, run_ticks = 0;
    pv = m.vblanks, pi = m.instructions, pt = m.gpu.triangles, pp = m.gpu.pixels;
    perf_at = OSGetSystemTime();
}

// the main thread's lines every 5 s: the audio output (AUDIO), the pacing (PACE) and the APU's input capture (APUCAP)
void bench::audio_stats(olive::Machine &m)
{
    static uint64_t at = OSGetSystemTime();
    if (ms_since(at) < 5000) return;
    char b[200];
    if (audio_ax::stats(b, sizeof b) > 0) WHBLogPrintf("[olive] AUDIO%s", b);
    static uint64_t pcj, pcb, pcf, pcm;
    static uint64_t pfg;
    WHBLogPrintf("[olive] PACE forgiven %llu ms", (unsigned long long)(g_pace_forgiven_ms - pfg));
    pfg = g_pace_forgiven_ms;
    WHBLogPrintf("[olive] APUCAP jobs %llu, bytes %llu, runs not fitting %llu, bytes read live %llu", (unsigned long long)(m.apu.cap_jobs - pcj),
                 (unsigned long long)(m.apu.cap_bytes - pcb), (unsigned long long)(m.apu.cap_full - pcf), (unsigned long long)(m.apu.cap_miss - pcm));
    pcj = m.apu.cap_jobs, pcb = m.apu.cap_bytes, pcf = m.apu.cap_full, pcm = m.apu.cap_miss;
    at = OSGetSystemTime();
}
