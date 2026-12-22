// Wii U audio out through AX: 48 kHz interleaved stereo int16 from up to SOURCES producers, see audio_ax.cpp
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace audio_ax {
constexpr int SOURCES = 2;  // 0: the APU mix (DirectSound titles), 1: AC97 PCM out
enum { SRC_APU = 0, SRC_AC97 = 1 };
// after WHBProcInit. core 0..2: AX initialised from a thread on that core (its interrupt thread and alarms run there;
// a failed thread start falls back to the caller's core); -1: the caller's core. *ran_on: where it ran (-1: here)
bool init(int core = -1, int *ran_on = nullptr);
void shutdown();                                           // after ProcUI said exit (the foreground is released)
void push(int source, const int16_t *data, size_t frames); // one producer thread per source; a full FIFO drops (counted)
void set_limits(float min_ratio, float max_ratio);         // the playback ratio's range (default 0.99 .. 1.01)
void set_stretch(bool on);  // D2: the time stretcher (off: tempo 1, the ratio down to 0.97, silence when dry)
int stats(char *out, int size);  // " aud in= fifo= lead_min= total_max= dry= overtaken= drops= ratio=pct peak=", resets
}  // namespace audio_ax
