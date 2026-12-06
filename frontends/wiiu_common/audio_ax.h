// Wii U audio out through AX (replaces SDL audio): 48 kHz interleaved stereo int16, see audio_ax.cpp
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace audio_ax {
bool init();                                   // after WHBProcInit
void shutdown();                               // after ProcUI said exit (the foreground is released)
void push(const int16_t *data, size_t frames); // drops what doesn't fit (the emulator paces itself by the clock)
void set_limits(float max_speed, uint32_t max_queued);  // the fastest playback ratio, the most queued before dropping
int stats(char *out, int size);                // " aud q= qmin= qmax= underruns= drops= stalls= speed=pct peak=", resets
}  // namespace audio_ax
