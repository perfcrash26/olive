// The bench code's shared state and functions (bench/*.cpp only; the app sees bench/bench.h)
#pragma once
#include "app/app.h"
#include "bench/bench.h"

// ---- battery.cpp: batteries, the card log, checkpoints, the test report
extern std::string g_bat_id, g_bat_name;
extern std::string g_bat_pending;
extern int g_bat_run, g_bat_n;
extern volatile uint32_t g_report_hash;  // the display hash at the report vblank (0 until then)
extern uint64_t g_report_at;             // the report vblank
extern volatile bool g_reports_pending;  // sampler / jitprof reports still to be written (the run waits, up to 2 min)
void cardlog_open(const std::string &id, const std::string &run);
void cardlog_close();
void bat_result_to_card(const std::string &line);
bool battery_more();
void leave_app();
uint64_t hold_ms();

// ---- script.cpp: scripted pad input and events (presses.txt)
struct ScriptPress { uint64_t at, len; std::string name; int kind = 0; bool fired = false; };  // kind: 0 pad 1 log 2 shot 3 exit
extern std::vector<ScriptPress> g_presses;
void script_load(const std::string &file);
void script_pad(olive::GuestPad &pad, uint64_t vb);
void script_events(uint64_t vb);

// ---- probes.cpp: the per-core load spinners, the park test
extern volatile uint64_t g_idle_ticks[3];
extern bool g_coreutil;
extern uint64_t g_parktest_at;
void parktest_start(olive::Machine &m);

// ---- sampler.cpp: the PC samplers
extern OSAlarm g_samp_alarm, g_gsamp_alarm;
extern uint32_t *g_samples, *g_gsamples;
extern volatile uint32_t g_nsamp, g_samp_other, g_ngsamp, g_gsamp_other;
extern OSThread *g_emu_os_thread, *g_gpu_os_thread;
extern bool g_sampling;
extern volatile bool g_gsampling;
extern uint64_t g_samp_at;
void samp_cb(OSAlarm *, OSContext *c);
void sampler_start();
void log_os_exports();
void sampler_stop();
void gsamp_cb(OSAlarm *, OSContext *c);
void gsampler_start();
void gsampler_stop();
void gsampler_report();
void sampler_report(olive::Machine &m);

// ---- stats.cpp: the 5 s statistics lines; the previous values they subtract
struct PerfState {
    uint64_t t0 = 0, perf_at = 0, pv = 0, pi = 0, pt = 0, pp = 0;
    uint64_t pdraw = 0, psync = 0, psyncs = 0, preloads = 0, run_ticks = 0;
    x86::jit::Stats pjs;
    uint64_t pexec = 0, pmr = 0, pmw = 0, papu = 0;
    uint64_t pvert = 0, pverts = 0, pflush = 0, ppush = 0, ptick = 0, pcpu = 0, pkc = 0, ploops = 0, phash = 0, phb = 0, pdec = 0;
};
void stats_report(olive::Machine &m, PerfState &ps);
void frames_vblank(olive::Machine &mm);  // marker frames: guest frame times

// ---- blocks.cpp: the block / routine isolation harness (marker blockbench)
void blockbench_run(olive::Machine &m);
