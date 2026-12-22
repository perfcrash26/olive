// Wii U audio out through AX (D1, 2026-12-08; after the Citra port's sink, citra_wiiu wiiu_ax_sink.cpp): two AX voices,
// left and right, looping over a ring of 16-bit samples, started once and never stopped. Each sound source (0 the APU
// mix, 1 AC97 PCM out) pushes into its own lock-free single-producer FIFO (about 340 ms) from the thread that makes
// the samples (the APU render thread, the emulator thread); nothing goes through the main thread. The AX frame
// callback (every 3 ms) is the only consumer: it keeps the voices' ring LEAD frames ahead of playback from the FIFOs
// (the sources summed), writes silence only when everything ran dry (counted), and steers the playback ratio slowly
// within 0.97..1.01 by the total buffered, so a game producing 98.8 % of real time plays slightly low instead of
// with gaps. A full FIFO drops the newest samples (counted; the pacing rebase keeps the emulator from sprinting).
#include "audio_ax.h"
#include "audio_stretch.h"
#include "on_core.h"

#include <coreinit/cache.h>
#include <coreinit/thread.h>
#include <sndcore2/core.h>
#include <sndcore2/device.h>
#include <sndcore2/voice.h>

#include <atomic>
#include <malloc.h>
#include <new>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {
constexpr uint32_t RING = 8192;    // frames per channel in each voice's loop (170 ms), a power of two
constexpr uint32_t LEAD = 2880;    // frames the callback keeps written ahead of playback (60 ms)
constexpr uint32_t LOW = 480;      // below this lead (10 ms) with nothing queued: silence is written (a gap)
constexpr uint32_t START = 1440;   // the voices start once this much is written (30 ms)
constexpr uint32_t FIFO = 16384;   // frames per source FIFO (341 ms), a power of two
constexpr uint32_t T_IN = 6144;    // D2: stretcher input the tempo control aims for (128 ms; 64 ms ran dry in a game's
                                   // bursts at 12-20 fps); less: slower tempo
constexpr uint32_t TARGET = LEAD + T_IN;  // total buffered (ring lead + stretcher input) the steering aims for
float MIN_RATIO = 0.99f, MAX_RATIO = 1.01f;  // D2: the stretcher takes the rest (was 0.97 without it)
constexpr uint32_t FADE = 128;     // frames of fade out before a gap and fade in after it (2.7 ms): no click
constexpr int RESUME = 3072;       // after a gap, output resumes once the stretcher holds this much (64 ms): one clean
                                   // pause instead of a crackle of 3 ms gaps while the game trickles in during loads
bool refill = false;               // in a gap: silence until the stretcher holds RESUME frames
uint32_t fade_in = 0;              // frames of the fade in still to apply
volatile uint32_t st_gaps;
bool stretch_on = true;            // marker nostretch: tempo stays 1 (gaps of silence when the game runs slow)
constexpr float TSMOOTH = 0.01f;   // tempo per callback: ~0.3 s time constant
audio_stretch::Stretch *stretch;
float tempo = 1.0f;
volatile float tempo_sum;
int16_t mixbuf[512 * 2], outbuf[512 * 2];
constexpr float GAIN = 0.03f;      // ratio change per unit of relative error
constexpr float SMOOTH = 0.0015f;  // per callback (3 ms): a ~2 s time constant, so the pitch glides

struct Fifo {
    int16_t buf[FIFO * 2];  // L, R interleaved
    std::atomic<uint32_t> w{0}, r{0};  // frame counters (wrap)
    uint32_t level() const { return w.load(std::memory_order_acquire) - r.load(std::memory_order_acquire); }
};
Fifo *fifo[audio_ax::SOURCES];

int16_t *ring[2];
AXVoice *voice[2];
uint32_t write_pos;  // callback only
volatile bool playing, ax_ready;
float ratio = 1.0f, applied = 1.0f;
volatile float ratio_sum;
volatile uint32_t ratio_n;
volatile uint32_t st_dry, st_dry_frames, st_overtaken, st_lead_min = RING, st_total_max;
std::atomic<uint32_t> st_drops{0};
uint32_t st_peak;

void flush_ring(uint32_t from, uint32_t n)
{
    const uint32_t first = n < RING - from ? n : RING - from;
    for (int ch = 0; ch < 2; ch++) {
        DCFlushRange(&ring[ch][from], first * sizeof(int16_t));
        if (first < n) DCFlushRange(&ring[ch][0], (n - first) * sizeof(int16_t));
    }
}

void start_voices(uint32_t at)
{
    AXVoiceBegin(voice[0]);
    AXVoiceBegin(voice[1]);
    for (int ch = 0; ch < 2; ch++) {
        AXSetVoiceCurrentOffset(voice[ch], at);
        AXSetVoiceState(voice[ch], AX_VOICE_STATE_PLAYING);
    }
    AXVoiceEnd(voice[1]);
    AXVoiceEnd(voice[0]);
    playing = true;
}

void frame_callback()
{
    if (!ax_ready) return;
    uint32_t play = 0;
    if (playing) {
        AXVoiceOffsets o;
        AXGetVoiceOffsets(voice[0], &o);
        play = o.currentOffset & (RING - 1);
    } else {
        play = 0;  // not started: the ring is written from 0 and the voices start there
    }
    uint32_t lead = (write_pos - play) & (RING - 1);
    if (playing && lead > RING - LEAD) {  // playback passed the write position (should not happen: silence keeps it ahead)
        st_overtaken++;
        write_pos = play, lead = 0;
    }
    if (playing && lead < st_lead_min) st_lead_min = lead;
    uint32_t avail[audio_ax::SOURCES], most = 0;
    for (int s = 0; s < audio_ax::SOURCES; s++) {
        avail[s] = fifo[s]->level();
        if (avail[s] > most) most = avail[s];
    }
    // D2: the sources, summed, into the stretcher (a source with less contributes silence past its end)
    for (uint32_t done = 0; done < most;) {
        uint32_t n = most - done < 512 ? most - done : 512;
        if ((int)n > stretch->space()) n = (uint32_t)stretch->space();
        if (!n) break;
        for (uint32_t i = 0; i < n; i++) {
            int l = 0, r = 0;
            for (int s = 0; s < audio_ax::SOURCES; s++) {
                if (done + i >= avail[s]) continue;
                const int16_t *f = &fifo[s]->buf[((fifo[s]->r.load(std::memory_order_relaxed) + i) & (FIFO - 1)) * 2];
                l += f[0], r += f[1];
            }
            mixbuf[i * 2] = (int16_t)(l > 32767 ? 32767 : l < -32768 ? -32768 : l);
            mixbuf[i * 2 + 1] = (int16_t)(r > 32767 ? 32767 : r < -32768 ? -32768 : r);
        }
        stretch->push(mixbuf, (int)n);
        for (int s = 0; s < audio_ax::SOURCES; s++) {
            const uint32_t left = done < avail[s] ? avail[s] - done : 0, take = n < left ? n : left;
            fifo[s]->r.store(fifo[s]->r.load(std::memory_order_relaxed) + take, std::memory_order_release);
        }
        done += n;
    }
    // the tempo: below T_IN frames of input the stretcher plays slower (same pitch); 1 (the input as it is) above
    const int level = stretch->level();
    if (stretch_on) {
        float want = 1.0f + ((float)level - (float)T_IN) / (float)T_IN;
        want = want < 0.5f ? 0.5f : want > 1.0f ? 1.0f : want;
        tempo += (want - tempo) * TSMOOTH;
        if (tempo > 0.9995f && want == 1.0f) tempo = 1.0f;  // exactly the input when not stretching
    }
    // refill the voices' ring to LEAD from the stretcher (after a gap only once it holds RESUME frames)
    if (refill && level >= RESUME) refill = false, fade_in = FADE;
    while (!refill && lead < LEAD) {
        const uint32_t want = LEAD - lead < 512 ? LEAD - lead : 512, w0 = write_pos;
        const int got = stretch->produce(outbuf, (int)want, tempo);
        if (got <= 0) break;
        for (int i = 0; i < got; i++) {
            int16_t l = outbuf[i * 2], r = outbuf[i * 2 + 1];
            if (fade_in) {
                const int g = (int)(FADE - fade_in);
                l = (int16_t)(l * g / (int)FADE), r = (int16_t)(r * g / (int)FADE);
                fade_in--;
            }
            const uint32_t al = l < 0 ? -l : l, ar = r < 0 ? -r : r;
            if (al > st_peak) st_peak = al;
            if (ar > st_peak) st_peak = ar;
            ring[0][(w0 + i) & (RING - 1)] = l;
            ring[1][(w0 + i) & (RING - 1)] = r;
        }
        flush_ring(w0, (uint32_t)got);
        write_pos = (w0 + got) & (RING - 1);
        lead += got;
        if ((uint32_t)got < want) break;
    }
    // nothing left and the voices about to run out: silence keeps them ahead (a gap, but no stop / restart click)
    if (playing && lead < LOW) {
        if (!refill) {  // a new gap: fade out the frames still ahead of playback, then wait for RESUME frames
            const uint32_t k = lead < FADE ? lead : FADE, from = (write_pos - k) & (RING - 1);
            for (uint32_t i = 0; i < k; i++) {
                const int g = (int)(k - 1 - i);
                int16_t &l = ring[0][(from + i) & (RING - 1)], &r = ring[1][(from + i) & (RING - 1)];
                l = (int16_t)(l * g / (int)k), r = (int16_t)(r * g / (int)k);
            }
            if (k) flush_ring(from, k);
            refill = true, fade_in = 0;
            st_gaps++;
        }
        const uint32_t n = LOW - lead, w0 = write_pos;
        for (uint32_t i = 0; i < n; i++) ring[0][(w0 + i) & (RING - 1)] = ring[1][(w0 + i) & (RING - 1)] = 0;
        flush_ring(w0, n);
        write_pos = (w0 + n) & (RING - 1);
        lead += n;
        st_dry++, st_dry_frames += n;
    }
    if (!playing) {
        if (lead >= START) start_voices(0);
        return;
    }
    // the ratio: slowly toward 1 + GAIN x the relative error of the total buffered
    const uint32_t total = lead + (uint32_t)stretch->level();
    if (total > st_total_max) st_total_max = total;
    float want = 1.0f + GAIN * ((float)total - (float)TARGET) / (float)TARGET;
    want = want < MIN_RATIO ? MIN_RATIO : want > MAX_RATIO ? MAX_RATIO : want;
    ratio += (want - ratio) * SMOOTH;
    if (ratio - applied > 0.0002f || applied - ratio > 0.0002f) {
        applied = ratio;
        for (int ch = 0; ch < 2; ch++) {
            AXVoiceBegin(voice[ch]);
            AXSetVoiceSrcRatio(voice[ch], ratio);  // 48 kHz in, 48 kHz out: the ratio is the speed
            AXVoiceEnd(voice[ch]);
        }
    }
    ratio_sum = ratio_sum + ratio;
    tempo_sum = tempo_sum + tempo;
    ratio_n = ratio_n + 1;
}
}  // namespace

namespace audio_ax {
void set_limits(float min_ratio, float max_ratio) { MIN_RATIO = min_ratio, MAX_RATIO = max_ratio; }
void set_stretch(bool on) { stretch_on = on; if (!on) MIN_RATIO = 0.97f; }

namespace {
int ax_core = -1;  // the core AX was initialised on (-1: the caller's)

// on_core spawner: a thread on that core runs the job; waits for it
bool spawn_on(int core, on_core::Job *job)
{
    static OSThread t;
    alignas(16) static uint8_t stack[16 * 1024];
    static const OSThreadAttributes aff[3] = {OS_THREAD_ATTRIB_AFFINITY_CPU0, OS_THREAD_ATTRIB_AFFINITY_CPU1,
                                              OS_THREAD_ATTRIB_AFFINITY_CPU2};
    if (core > 2) return false;
    auto entry = [](int, const char **argv) -> int {
        on_core::job_entry((on_core::Job *)argv);
        return 0;
    };
    if (!OSCreateThread(&t, entry, 0, (char *)job, stack + sizeof stack, sizeof stack, 16, aff[core])) return false;
    OSSetThreadName(&t, "olive AX init");
    OSResumeThread(&t);
    int r;
    OSJoinThread(&t, &r);
    return true;
}

bool init_here()
{
    AXInitParams init;
    memset(&init, 0, sizeof init);
    init.renderer = AX_INIT_RENDERER_48KHZ;
    AXInitWithParams(&init);
    for (int s = 0; s < SOURCES; s++) {
        void *m = memalign(64, sizeof(Fifo));
        if (!m) return false;
        fifo[s] = new (m) Fifo;
    }
    {
        void *m = memalign(64, sizeof(audio_stretch::Stretch));
        if (!m) return false;
        stretch = new (m) audio_stretch::Stretch;
    }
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

bool quit_here()
{
    AXDeregisterAppFrameCallback(frame_callback);
    for (int ch = 0; ch < 2; ch++) {
        AXSetVoiceState(voice[ch], AX_VOICE_STATE_STOPPED);
        AXFreeVoice(voice[ch]);
    }
    AXQuit();
    return true;
}
}  // namespace

bool init(int core, int *ran_on)
{
    int on;
    const bool ok = on_core::run(core, init_here, spawn_on, &on);
    ax_core = on;
    if (ran_on) *ran_on = on;
    return ok;
}

void shutdown()
{
    if (!ax_ready) return;
    ax_ready = false;
    int on;
    on_core::run(ax_core, quit_here, spawn_on, &on);  // AXQuit on the core AX was initialised on
    for (int ch = 0; ch < 2; ch++) free(ring[ch]);
    for (int s = 0; s < SOURCES; s++) free(fifo[s]);  // (Fifo and Stretch are trivially destructible)
    free(stretch);
}

void push(int source, const int16_t *data, size_t frames)
{
    if (!ax_ready || source < 0 || source >= SOURCES || !frames) return;
    Fifo &f = *fifo[source];
    const uint32_t w = f.w.load(std::memory_order_relaxed), free_frames = FIFO - (w - f.r.load(std::memory_order_acquire));
    uint32_t n = (uint32_t)frames;
    if (n > free_frames) st_drops.fetch_add(n - free_frames, std::memory_order_relaxed), n = free_frames;
    for (uint32_t i = 0; i < n; i++) {
        int16_t *d = &f.buf[((w + i) & (FIFO - 1)) * 2];
        d[0] = data[2 * i], d[1] = data[2 * i + 1];
    }
    f.w.store(w + n, std::memory_order_release);
}

int stats(char *out, int size)
{
    if (!ax_ready) return 0;
    const uint32_t n = ratio_n;
    const int len = snprintf(out, size,
                             " aud in=%u fifo=%u/%u lead_min=%u total_max=%u dry=%u (%u frames, %u gaps) overtaken=%u drops=%u ratio=%.2fpct tempo=%.1fpct peak=%u",
                             (unsigned)stretch->level(), (unsigned)fifo[0]->level(), (unsigned)fifo[1]->level(), (unsigned)(st_lead_min == RING ? 0 : st_lead_min),
                             (unsigned)st_total_max, (unsigned)st_dry, (unsigned)st_dry_frames, (unsigned)st_gaps, (unsigned)st_overtaken,
                             (unsigned)st_drops.load(), n ? ratio_sum / n * 100.0f : 100.0f, n ? tempo_sum / n * 100.0f : 100.0f, (unsigned)st_peak);
    st_dry = st_dry_frames = st_gaps = st_overtaken = st_total_max = 0;
    st_drops.store(0);
    st_lead_min = RING;
    st_peak = 0;
    ratio_sum = 0;
    tempo_sum = 0;
    ratio_n = 0;
    return len;
}

}  // namespace audio_ax
