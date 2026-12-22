// The emulator thread's and the GPU threads' bench hooks (bench/bench.h): JIT profiles, the samplers, the card log,
// the block bench, scripted input and the 5 s statistics
#include "bench/internal.h"
#include "bench/flush_at.h"

static bool g_jitprof;                       // marker jitprof: block executions counted, hottest blocks reported
static bool g_samp_wanted;                   // marker sampler (with the JIT): the PC sampler report is due
static bool g_hot_logged, g_samp_logged;
static PerfState g_ps;                       // the 5 s statistics' previous values (stats.cpp)

// run key gsample=parser: the GPU-side sampler on the parser (core 2, push-buffer parsing) instead of the GX2 thread
static bool gsample_parser()
{
    auto it = g_run_keys.find("gsample");
    return it != g_run_keys.end() && it->second == "parser";
}

// after the engine and its switches are set up, before the guest runs
void bench::engine_ready(olive::Machine &m)
{
    // marker jitprof: count block executions; the hottest blocks (executions x length) are logged after the test frame
    g_jitprof = g_jit && marker("jitprof");
    if (g_jitprof) m.jit->profile = true;
    if (g_jit && marker("sampler")) m.jit->pc_map = true;  // the cycle breakdown by guest opcode (SAMPLE ops)
    if (g_run_keys.count("parkat")) g_parktest_at = strtoull(g_run_keys["parkat"].c_str(), nullptr, 10);
    // the main loop leaves only after these reports are out (a sampler report can take ~30 s after RESULT)
    g_samp_wanted = g_jit && marker("sampler");
    g_reports_pending = g_samp_wanted || g_jitprof;
    if (marker("sampler") || marker("cardlog")) cardlog_open(g_bat_id, g_bat_name);  // before the export table
    if (g_jit && marker("sampler")) log_os_exports();  // before the guest runs (the lines take ~3 s)
    if (g_run_keys.count("sampleat")) g_samp_at = strtoull(g_run_keys["sampleat"].c_str(), nullptr, 10);
    if (g_jit && marker("sampler") && !g_samp_at) sampler_start();
    if (marker("frames")) {  // per guest frame times (FRAMES lines); with marker ledger also the slowest frame's split
        auto prev = m.on_vblank;
        m.on_vblank = [prev](olive::Machine &mm) {
            if (prev) prev(mm);
            frames_vblank(mm);
        };
    }
}

void bench::loop_start(uint64_t t0) { g_ps.t0 = t0, g_ps.perf_at = t0; }

// marker blockbench: the isolation harness, once, after benchat vblanks of play (blocks.cpp)
static void block_bench(olive::Machine &m)
{
    static int state = -1;  // -1 not decided, 1 waiting for its vblank, 0 done or off
    static uint64_t bench_at;
    if (state < 0) {
        state = g_jit && marker("blockbench") ? 1 : 0;
        bench_at = m.vblanks + (g_run_keys.count("benchat") ? strtoull(g_run_keys["benchat"].c_str(), nullptr, 10) : 120);
    }
    if (state == 1 && m.vblanks >= bench_at) state = 0, blockbench_run(m);
}

// run key jitflush=<seconds> (measurement): flush the JIT's code once, that long after the first guest slice, so
// blocks and units compile again from what runs from then on (gameplay instead of the state load; bench/flush_at.h)
static void jit_flush_at(olive::Machine &m)
{
    static bench_flush::FlushAt fa;
    static uint64_t t0;
    if (!t0) {
        t0 = OSGetSystemTime();
        const auto it = g_run_keys.find("jitflush");
        fa.set(it == g_run_keys.end() || !m.jit ? nullptr : it->second.c_str());
    }
    const uint64_t ms = OSTicksToMilliseconds(OSGetSystemTime() - t0);
    if (!fa.due(ms)) return;
    m.jit->flush_all();
    WHBLogPrintf("[olive] JITFLUSH at %llu ms (run key jitflush)", (unsigned long long)ms);
}

void bench::after_run(olive::Machine &m, uint64_t run_t0)
{
    block_bench(m);
    jit_flush_at(m);
    g_ps.run_ticks += OSGetSystemTime() - run_t0;
}

// after the report frame: the sampler and jitprof reports (under the machine lock)
void bench::reports(olive::Machine &m)
{
    if (g_sampling && g_report_hash) sampler_report(m), g_samp_logged = true;
    if (g_jitprof && !g_hot_logged && g_report_hash) {
        m.jit->report_hot(log_line, 40);
        for (const auto &s : m.xbe.sections)  // the XDK libraries' blocks (D3D first), for native pricing
            if (s.name == "D3D" || s.name == "D3DX" || s.name == "XGRPH") m.jit->report_blocks(s.vaddr, s.vaddr + s.vsize, [](const char *l) { WHBLogPrintf("[olive] %s", l); OSSleepTicks(OSMillisecondsToTicks(20)); });  // paced: UDP drops bursts
        g_hot_logged = true;
    }
    if (g_reports_pending && (g_samp_logged || !g_samp_wanted) && (g_hot_logged || !g_jitprof)) g_reports_pending = false;
}

// scripted pad input and events, the sampler window (run key sampleat); under g_io, after the pad is copied in
void bench::io(olive::Machine &m)
{
    if (!g_presses.empty()) script_pad(m.usb.pad, m.vblanks), script_events(m.vblanks);
    if (g_samp_at && m.vblanks >= g_samp_at) {
        g_samp_at = 0;
        if (g_jit && marker("sampler")) sampler_start();
        WHBLogPrintf("[olive] SAMPLE window from vblank %llu", (unsigned long long)m.vblanks);
    }
}

void bench::periodic(olive::Machine &m)
{
    if (ms_since(g_ps.perf_at) >= 5000) stats_report(m, g_ps);  // the 5 s statistics lines (stats.cpp)
}

void bench::emu_end()
{
    sampler_stop();
    gsampler_stop();
}

void bench::gpu_thread_start()
{
    if (marker("sampler") && !(g_split && gsample_parser())) gsampler_start();
}

void bench::parser_thread_start()
{
    if (marker("sampler") && gsample_parser()) gsampler_start();
}
