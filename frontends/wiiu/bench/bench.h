// The bench hooks the app calls: batteries and their test report, scripted input, statistics lines, samplers and
// measurement harnesses (docs/BENCHES.md). Each hook does nothing unless its marker or run key is set, apart from the
// test report (OLIVE DONE / RESULT lines), which every run writes.
#pragma once
#include <stdint.h>

namespace olive { class Machine; }

#if OLIVE_RELEASE
// Release builds (CMake OLIVE_RELEASE): no bench code is built (no batteries, test reports, statistics, samplers or
// card log); every hook is an empty inline function.
namespace bench {
inline void battery_setup() {}
inline bool in_battery() { return false; }
inline void test_setup(olive::Machine &, bool, bool) {}
inline void counters_setup(olive::Machine &) {}
inline void threads_start() {}
inline void threads_stop() {}
inline void main_start(olive::Machine &) {}
inline void audio_stats(olive::Machine &) {}
inline void main_tick(olive::Machine &, bool) {}
inline void main_quit(olive::Machine &, bool) {}
inline void emu_start() {}
inline void engine_ready(olive::Machine &) {}
inline void loop_start(uint64_t) {}
inline void after_run(olive::Machine &, uint64_t) {}
inline void reports(olive::Machine &) {}
inline void io(olive::Machine &) {}
inline void periodic(olive::Machine &) {}
inline void emu_end() {}
inline void frame(olive::Machine &, uint64_t) {}
inline void gpu_thread_start() {}
inline void parser_thread_start() {}
}  // namespace bench
#else
namespace bench {
// ---- main thread, startup (main.cpp)
void battery_setup();                                          // this launch's battery run; before any marker is read
bool in_battery();                                             // a battery run (speed): not a hash check
void test_setup(olive::Machine &m, bool loaded, bool state_loaded);  // report vblank, hash checkpoints, presses.txt
void counters_setup(olive::Machine &m);                        // GPU busy time and method counters (coreutil)
void threads_start();                                          // the per-core load spinners (coreutil)
void threads_stop();
// ---- main thread, main loop (main.cpp)
void main_start(olive::Machine &m);                            // the run's clock and frame counters
void audio_stats(olive::Machine &m);                           // AUDIO / PACE / APUCAP lines every 5 s
void main_tick(olive::Machine &m, bool play);                  // OLIVE DONE / RESULT, park test, leaving the app
void main_quit(olive::Machine &m, bool loaded);                // RESULT status=QUIT for a run left before its end; the card log
// ---- emulator thread (app/emu_loop.cpp)
void emu_start();                                              // the core-1 time ledger (marker ledger)
void engine_ready(olive::Machine &m);                          // profiles, samplers, the card log, vblank hooks
void loop_start(uint64_t t0);                                  // the statistics clock
void after_run(olive::Machine &m, uint64_t run_t0);             // after each run_until: block bench, run time
void reports(olive::Machine &m);                               // after the report frame: sampler / jitprof reports
void io(olive::Machine &m);                                    // scripted pad input and events (under g_io)
void periodic(olive::Machine &m);                              // the 5 s statistics lines
void emu_end();
// ---- vertical blanks (the thread that presents) and the GPU threads (app/present_gx2.cpp)
void frame(olive::Machine &m, uint64_t vb);                    // hash checkpoints and the report frame
void gpu_thread_start();                                       // the GPU-side sampler (marker sampler)
void parser_thread_start();
}  // namespace bench
#endif
