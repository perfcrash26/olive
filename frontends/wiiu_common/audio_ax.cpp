// Wii U audio out through AX, from our pcsx port's wiiu_common/audio_ax.c (itself from the nullDC port; both
// console-proven, exit order included): two AX voices, left and right, each looping over a ring of 16-bit samples.
// The writer stays ahead of the play position in small cache-flushed blocks; the AX frame callback (every 3 ms)
// tracks the play position and steers the resampling ratio by how much is queued, so playback follows the rate the
// emulator really produces. The emulator paces itself by the wall clock, so a full ring drops instead of waiting.
#include "audio_ax.h"

#include <coreinit/cache.h>
#include <sndcore2/core.h>
#include <sndcore2/device.h>
#include <sndcore2/voice.h>

#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {
constexpr uint32_t RING = 8192;          // samples per channel in each voice's loop (170 ms at 48 kHz), a power of two
uint32_t MAX_QUEUED = 6144;              // at most this much unplayed (128 ms); more is dropped (was 4096: marker noaudiofast)
constexpr uint32_t TARGET_QUEUED = 2400; // what the rate steering aims for (50 ms)
constexpr uint32_t MIN_QUEUED = 256;     // below this (5 ms) the voices stop
constexpr uint32_t START_QUEUED = 960;   // and start again from this much (20 ms)
constexpr uint32_t BLOCK = 64;           // samples written and flushed at a time
constexpr float MIN_SPEED = 0.60f;
float MAX_SPEED = 1.03f;  // playback may run 3 % fast to drain bursts at full speed (was 1.005: drops, console gceil2)

int16_t *ring[2];
AXVoice *voice[2];
volatile uint32_t write_pos, play_pos;
volatile bool playing, ax_ready;
int16_t block[2][BLOCK];
uint32_t block_fill;
float speed = 1.0f, applied = 1.0f;
volatile float speed_sum;
volatile uint32_t speed_n;
volatile uint32_t st_underruns, st_drops, st_stalls, st_qmin = RING, st_qmax;
uint32_t st_peak;

inline uint32_t queued() { return (write_pos - play_pos) & (RING - 1); }

void start_voices()
{
    const uint32_t p = play_pos;
    for (int ch = 0; ch < 2; ch++) {
        AXVoiceBegin(voice[ch]);
        AXSetVoiceCurrentOffset(voice[ch], p);
        AXSetVoiceState(voice[ch], AX_VOICE_STATE_PLAYING);
        AXVoiceEnd(voice[ch]);
    }
    playing = true;
}

void frame_callback()
{
    static uint32_t still;
    if (!ax_ready) return;
    AXVoiceOffsets o;
    AXGetVoiceOffsets(voice[0], &o);
    const uint32_t pos = o.currentOffset & (RING - 1);
    still = playing && pos == play_pos ? still + 1 : 0;
    play_pos = pos;
    const uint32_t q = queued();
    if (playing) {
        if (q < st_qmin) st_qmin = q;
        if (q > st_qmax) st_qmax = q;
    }
    if (still >= 30) st_stalls++;
    if (playing && (q < MIN_QUEUED || still >= 30)) {
        AXSetVoiceState(voice[0], AX_VOICE_STATE_STOPPED);
        AXSetVoiceState(voice[1], AX_VOICE_STATE_STOPPED);
        playing = false;
        st_underruns++;
        return;
    }
    if (!playing) return;
    // proportional steering toward TARGET_QUEUED, smoothed so the pitch glides
    float want = 1.0f + 0.5f * ((float)q - (float)TARGET_QUEUED) / (float)TARGET_QUEUED;
    want = want < MIN_SPEED ? MIN_SPEED : want > MAX_SPEED ? MAX_SPEED : want;
    speed += (want - speed) * 0.02f;
    if (speed - applied > 0.0005f || applied - speed > 0.0005f) {
        applied = speed;
        for (int ch = 0; ch < 2; ch++) {
            AXVoiceBegin(voice[ch]);
            AXSetVoiceSrcRatio(voice[ch], speed);  // 48 kHz in, 48 kHz out: the ratio is the speed
            AXVoiceEnd(voice[ch]);
        }
    }
    speed_sum = speed_sum + speed;
    speed_n = speed_n + 1;
}

void write_block()
{
    if (!playing && queued() >= START_QUEUED) start_voices();  // a stall stops the voices with the ring full
    if (queued() + BLOCK > MAX_QUEUED) {
        st_drops++;
        return;
    }
    const uint32_t w = write_pos;
    for (int ch = 0; ch < 2; ch++) {  // BLOCK divides RING: a block never wraps
        memcpy(&ring[ch][w], block[ch], BLOCK * sizeof(int16_t));
        DCFlushRange(&ring[ch][w], BLOCK * sizeof(int16_t));
    }
    write_pos = (w + BLOCK) & (RING - 1);
    if (!playing && queued() >= START_QUEUED) start_voices();
}
}  // namespace

namespace audio_ax {
void set_limits(float max_speed, uint32_t max_queued) { MAX_SPEED = max_speed, MAX_QUEUED = max_queued < RING - 256 ? max_queued : RING - 256; }

bool init()
{
    AXInitParams init;
    memset(&init, 0, sizeof init);
    init.renderer = AX_INIT_RENDERER_48KHZ;
    AXInitWithParams(&init);
    for (int ch = 0; ch < 2; ch++) {
        ring[ch] = (int16_t *)memalign(0x100, RING * sizeof(int16_t));
        voice[ch] = AXAcquireVoice(31, nullptr, nullptr);
        if (!ring[ch] || !voice[ch]) return false;
        memset(ring[ch], 0, RING * sizeof(int16_t));
        DCFlushRange(ring[ch], RING * sizeof(int16_t));
        AXVoiceVeData ve = {0x8000, 0};
        AXVoiceDeviceMixData mix[6];
        memset(mix, 0, sizeof mix);
        mix[ch].bus[0].volume = 0x8000;  // left voice to channel 0, right to 1, TV and GamePad
        AXVoiceOffsets o;
        memset(&o, 0, sizeof o);
        o.dataType = AX_VOICE_FORMAT_LPCM16;
        o.loopingEnabled = AX_VOICE_LOOP_ENABLED;
        o.endOffset = RING - 1;
        o.data = ring[ch];
        AXVoiceBegin(voice[ch]);
        AXSetVoiceType(voice[ch], 0);
        AXSetVoiceVe(voice[ch], &ve);
        AXSetVoiceDeviceMix(voice[ch], AX_DEVICE_TYPE_TV, 0, mix);
        AXSetVoiceDeviceMix(voice[ch], AX_DEVICE_TYPE_DRC, 0, mix);
        AXSetVoiceOffsets(voice[ch], &o);
        AXSetVoiceSrcType(voice[ch], AX_VOICE_SRC_TYPE_LINEAR);
        AXSetVoiceSrcRatio(voice[ch], 1.0f);
        AXSetVoiceState(voice[ch], AX_VOICE_STATE_STOPPED);
        AXVoiceEnd(voice[ch]);
    }
    AXRegisterAppFrameCallback(frame_callback);
    ax_ready = true;
    return true;
}

void shutdown()
{
    if (!ax_ready) return;
    ax_ready = false;
    AXDeregisterAppFrameCallback(frame_callback);
    for (int ch = 0; ch < 2; ch++) {
        AXSetVoiceState(voice[ch], AX_VOICE_STATE_STOPPED);
        AXFreeVoice(voice[ch]);
    }
    AXQuit();
    for (int ch = 0; ch < 2; ch++) free(ring[ch]);
}

void push(const int16_t *data, size_t frames)
{
    if (!ax_ready) return;
    for (size_t i = 0; i < frames; i++) {
        const int16_t l = data[2 * i], r = data[2 * i + 1];
        const uint32_t al = l < 0 ? -l : l, ar = r < 0 ? -r : r;
        if (al > st_peak) st_peak = al;
        if (ar > st_peak) st_peak = ar;
        block[0][block_fill] = l;
        block[1][block_fill] = r;
        if (++block_fill == BLOCK) {
            block_fill = 0;
            write_block();
        }
    }
}

int stats(char *out, int size)
{
    if (!ax_ready) return 0;
    const uint32_t n = speed_n;
    const int len = snprintf(out, size, " aud q=%u qmin=%u qmax=%u underruns=%u drops=%u stalls=%u speed=%.1fpct peak=%u",
                             (unsigned)queued(), (unsigned)(st_qmin == RING ? 0 : st_qmin), (unsigned)st_qmax,
                             (unsigned)st_underruns, (unsigned)st_drops, (unsigned)st_stalls,
                             n ? speed_sum / n * 100.0f : 100.0f, (unsigned)st_peak);
    st_underruns = st_drops = st_stalls = st_qmax = 0;
    st_qmin = RING;
    st_peak = 0;
    speed_sum = 0;
    speed_n = 0;
    return len;
}

}  // namespace audio_ax
