// The Wii U app's shared state and functions.
// Thread / core map: emulator thread on the codegen core (1); GX2 owner (submitter, present, park) on core 0 with
// the GPU split, else core 2; GPU parser on core 2; APU render on core 0; watchdog on core 2; main thread (ProcUI).
#pragma once
#include <coreinit/alarm.h>
#include <coreinit/codegen.h>
#include <coreinit/exception.h>
#include <coreinit/memorymap.h>
#include <coreinit/context.h>
#include <coreinit/core.h>
#include <coreinit/dynload.h>
#include <coreinit/mutex.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <sysapp/launch.h>
#include <atomic>
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>
#include <whb/gfx.h>
#include <whb/proc.h>
#include <gx2/display.h>
#include <gx2/event.h>
#include <gx2/state.h>
#include <gx2/swap.h>
#include <proc_ui/procui.h>

#include <malloc.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>
#include <unistd.h>

#include "jit/jit.h"
#include "jit/x87_fast.h"
#include "core/gate.h"
#include "core/machine.h"
#include "video/nv2a_gx2.h"
#include "../wiiu_common/audio_ax.h"
#include "../wiiu_common/pad_wiiu.h"

#include <coreinit/cache.h>
#include <gx2/mem.h>
#include <gx2/texture.h>


inline void log_line(const char *s) { WHBLogPrintf("[olive] %s", s); }
inline uint64_t ms_since(uint64_t t) { return OSTicksToMilliseconds(OSGetSystemTime() - t); }

// ---- main.cpp: the machine, the emulator thread's state, the layout
extern OSMutex g_lock, g_io;
extern olive::GuestPad g_pad_in;
extern std::vector<int16_t> g_pcm_out, g_mix_out;
extern olive::Machine *g_m;
extern volatile bool g_quit, g_done;
extern volatile int g_emu_stage, g_main_stage;
extern volatile uint64_t g_emu_runs;
extern volatile uint64_t g_idle_ticks[3];
extern volatile bool g_spin_stop;
extern bool g_coreutil;
extern volatile uint32_t g_hash361;
extern uint32_t g_flips0, g_scan0;
extern std::vector<uint64_t> g_ck_rel, g_ck_at;
extern uint32_t g_ck_val[16], g_ck_flips[16];
extern uint64_t g_ck_time[16];
extern volatile unsigned g_ck_n;
extern uint64_t g_report_at;
extern bool g_jit;
extern bool g_gpu_thread;
extern volatile bool g_want_park, g_parked, g_gpu_quit, g_gpu_up;
extern bool g_split;
extern volatile int g_gfx_stage;
extern int g_gfx_core;
extern uint64_t g_parktest_at;
extern bool g_pace_rebase;  // marker nopacerebase
extern uint64_t g_pace_forgiven_ms;
extern bool g_audio_dump;  // marker audiodump (main.cpp writes the files)
extern volatile bool g_reports_pending;
int emu_thread(int, const char **);

// ---- bench_battery.cpp: batteries, the card log, markers, checkpoints, the test report
extern std::string g_bat_id, g_bat_name;
extern FILE *g_cardlog;
extern OSMutex g_cardlog_mx;
extern std::vector<std::string> g_bat_markers;
extern std::map<std::string, std::string> g_bat_keys;
extern std::string g_bat_pending;
extern int g_bat_run, g_bat_n;
void cardlog_handler(const char *msg);
void cardlog_open(const std::string &id, const std::string &run);
void cardlog_close();
void bat_result_to_card(const std::string &line);
bool marker(const char *name);
// switches.cpp: markers and run keys applied, in main.cpp's startup order
void apply_jit_switches(olive::Machine &m);
void apply_bink_switches(olive::Machine &m);
void apply_jit_report_switches(olive::Machine &m);
void apply_device_switches(olive::Machine &m);
void frames_vblank(olive::Machine &mm);
void ftl_vblank(olive::Machine &mm);
void d3dwatch_start(olive::Machine &m);
void d3dtrace_start(olive::Machine &m);  // T3b step 1 call trace (bench_stats.cpp)  // T3b call watch (bench_stats.cpp)  // T2 per-vblank timeline (bench_stats.cpp)  // I9 (bench_stats.cpp)
void blockbench_run(olive::Machine &m);  // I5 harness (bench_blocks.cpp)
void battery_setup();
bool battery_more();
void leave_app();
uint64_t hold_ms();
void checkpoints(olive::Machine &mm, uint64_t vb);
void report_frame(olive::Machine &mm);

// ---- bench_script.cpp: scripted pad input and events (presses.txt)
struct ScriptPress { uint64_t at, len; std::string name; int kind = 0; bool fired = false; };  // kind: 0 pad 1 log 2 shot 3 exit
extern std::vector<ScriptPress> g_presses;
extern uint64_t g_rep_from, g_rep_period;
void script_pad(olive::GuestPad &pad, uint64_t vb);
void script_events(uint64_t vb);

// ---- bench_sampler.cpp: the PC samplers
extern OSAlarm g_samp_alarm, g_gsamp_alarm;
extern uint32_t *g_samples, *g_gsamples;
extern volatile uint32_t g_nsamp, g_samp_other, g_ngsamp, g_gsamp_other;
extern OSThread *g_emu_os_thread, *g_gpu_os_thread;
extern bool g_sampling;
extern volatile bool g_gsampling;
extern uint64_t g_samp_at;
extern uint64_t g_wait_pace_ticks, g_wait_glock_ticks;
void samp_cb(OSAlarm *, OSContext *c);
void sampler_start();
void log_os_exports();
void sampler_stop();
void gsamp_cb(OSAlarm *, OSContext *c);
void gsampler_start();
void gsampler_stop();
void gsampler_report();
void sampler_report(olive::Machine &m);

// ---- bench_stats.cpp: the 5 s statistics lines; the previous values they subtract
struct PerfState {
    uint64_t t0 = 0, perf_at = 0, pv = 0, pi = 0, pt = 0, pp = 0;
    uint64_t pdraw = 0, psync = 0, psyncs = 0, preloads = 0, run_ticks = 0;
    x86::jit::Stats pjs;
    uint64_t pexec = 0, pmr = 0, pmw = 0, papu = 0;
    uint64_t pvert = 0, pverts = 0, pflush = 0, ppush = 0, ptick = 0, pcpu = 0, pkc = 0, ploops = 0, phash = 0, phb = 0, pdec = 0;
};
void stats_report(olive::Machine &m, PerfState &ps);

// ---- apu_thread.cpp: the APU render thread on core 0
extern std::atomic<unsigned> g_apu_head, g_apu_tail;
extern volatile bool g_apu_stop;
extern olive::Machine *g_apu_m;
extern uint64_t g_apu_waits;
extern bool g_apu_sync;
extern OSThread g_apu_thread;
extern bool g_apu_started;
int apu_render_thread(int, const char **);
bool apu_handoff(std::vector<olive::Machine::VoiceJob> &jobs);

// ---- platform_memory.cpp: fastmem
extern volatile uint32_t g_fastmem_faults;
BOOL fastmem_dsi(OSContext *ctx);
bool code_protect_on(olive::Machine &m);  // W5: code granules read-only, bare fastmem stores (marker nocodeprotect: off)
extern volatile uint32_t g_fastmem_emul, g_protect_fail;
uint8_t *fastmem_window(olive::Machine &m, std::string &why);

// ---- present_gx2.cpp: graphics ownership, present, park, the GPU threads
extern volatile bool g_sub_stop, g_parser_up;
extern olive::Nv2a g_shadow;
extern volatile uint64_t g_present_skips;
olive::Gx2Renderer *gx2_renderer();
void gpu_setup(olive::Machine &m);
void present_frame(olive::Machine &m);
uint32_t gfx_release(void *);
uint32_t gfx_acquire(void *);
void gfx_callbacks();
void gfx_start(const char *who);
bool gfx_park_if_asked(volatile bool &quit);
void gfx_end();
int parktest_thread(int, const char **);
int parser_thread(int, const char **);
int gpu_thread(int, const char **);

// ---- threads.cpp
int spinner_thread(int core, const char **);
int watchdog_thread(int, const char **);
void io_worker_start(olive::Machine &m);  // marker asyncread: the host reads of asynchronous disc reads (core 2)
void io_worker_stop();
