// The Wii U app's shared state and functions (app/*.cpp, main.cpp; the bench code sees them too, the app sees the
// bench only through bench/bench.h).
// Thread / core map (main.cpp starts them): emulator thread on the codegen core (1); GX2 owner (submitter, present,
// park) on core 0 with the GPU split, else core 2; GPU parser on core 2; APU render on core 0; watchdog and the disc
// read worker on core 2; the main thread runs ProcUI, the pads and the audio dump.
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
#include "app/log.h"  // WHBLog* (no-ops in release builds)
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
#include "jit/x87/fast.h"
#include "test/gate.h"
#include "machine/machine.h"
#include "host/gx2/gx2_renderer.h"
#include "wiiu_common/audio_ax.h"
#include "wiiu_common/pad_wiiu.h"

#include <coreinit/cache.h>
#include <gx2/mem.h>
#include <gx2/texture.h>


#include "app/config.h"

inline void log_line(const char *s) { WHBLogPrintf("[olive] %s", s); }
inline uint64_t ms_since(uint64_t t) { return OSTicksToMilliseconds(OSGetSystemTime() - t); }

// ---- main.cpp: the machine, the layout, the threads' stages
extern OSMutex g_lock;  // the machine: held by the emulator thread while the guest runs
// the pad and the audio pass through here, between the emulator's runs (the main thread runs ProcUI and must never
// wait for a whole run_until)
extern OSMutex g_io;
extern olive::GuestPad g_pad_in;
extern std::vector<int16_t> g_pcm_out, g_mix_out;  // marker audiodump: the device outputs for the dump files
extern olive::Machine *g_m;
extern volatile bool g_quit, g_done;  // g_quit: ProcUI says exit; g_done: the guest stopped
// the watchdog's view (WDOG lines): where the emulator thread and the main loop are
extern volatile int g_emu_stage, g_main_stage;
extern volatile uint64_t g_emu_runs;  // run_until calls finished
extern bool g_jit;
extern bool g_gpu_thread;  // the GPU on its own thread (default; marker nogputhread: on the emulator thread)
extern volatile bool g_want_park, g_parked, g_gpu_quit, g_gpu_up;
extern bool g_split;  // the GPU split: GX2 submitter (core 0) and parser (core 2) threads (marker nogpusplit: off)
extern volatile int g_gfx_stage;  // the GX2 thread: 1 submitting, 2 parking (PARK line)
extern int g_gfx_core;            // the core that owns GX2
extern std::string g_save_dir;    // the game folder: save states, the shader cache, audio dumps
extern volatile bool g_save_req;  // the save-state hotkey was pressed: the emulator thread saves at its next safe point
extern bool g_pace_rebase;        // marker nopacerebase
extern uint64_t g_pace_forgiven_ms;
extern bool g_audio_dump;         // marker audiodump

// ---- emu_loop.cpp: the emulator thread
extern uint64_t g_wait_pace_ticks, g_wait_glock_ticks;  // its own waits (WAITS line)
int emu_thread(int, const char **);

// ---- game_load.cpp: the game folder, the XBE, the save state for marker loadstate
bool load_game(olive::Machine &m, bool &state_loaded);

// ---- switches.cpp: markers and run keys applied, in the emulator thread's startup order
void apply_jit_switches(olive::Machine &m);
void apply_bink_switches(olive::Machine &m);
void apply_jit_report_switches(olive::Machine &m);
void apply_device_switches(olive::Machine &m);

// ---- apu_thread.cpp: the APU render thread on core 0
void apu_thread_start(olive::Machine &m);
void apu_thread_drain();
void apu_thread_stop();

// ---- platform_memory.cpp: fastmem
extern volatile uint32_t g_fastmem_faults;
BOOL fastmem_dsi(OSContext *ctx);
bool code_protect_on(olive::Machine &m);  // code granules read-only, bare fastmem stores (marker nocodeprotect: off)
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
int parser_thread(int, const char **);
int gpu_thread(int, const char **);
void shader_cache_save(bool at_exit);

// ---- threads.cpp
int watchdog_thread(int, const char **);
void io_worker_start(olive::Machine &m);  // marker asyncread: the host reads of asynchronous disc reads (core 2)
void io_worker_stop();
