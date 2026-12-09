// The APU render thread on core 0 (the emulator hands each frame's voice jobs over a ring)
#include "app.h"

// checklist N4 step 2 (marker apucore0): the APU's sample work on a core-0 thread. The emulator thread hands each
// frame's voice jobs over (a ring of 32 frames, about 21 ms; swapped vectors, no copies); this thread renders them in
// order and appends the samples to g_mix_out, which the AX callback plays
static const unsigned APU_RING = 32;
std::vector<olive::Machine::VoiceJob> g_apu_ring[APU_RING];
std::atomic<unsigned> g_apu_head{0}, g_apu_tail{0};  // head: the next slot the emulator fills; tail: the next to render
volatile bool g_apu_stop;
olive::Machine *g_apu_m;
uint64_t g_apu_waits;  // hand-offs that waited for a free slot
bool g_apu_sync;  // debug (marker apusync): wait for each frame to be rendered (no lag: output must equal the inline mix)
OSThread g_apu_thread;
bool g_apu_started;
int apu_render_thread(int, const char **)
{
    std::vector<int16_t> buf;
    buf.reserve(64);
    for (;;) {
        const unsigned t = g_apu_tail.load(std::memory_order_relaxed);
        if (t == g_apu_head.load(std::memory_order_acquire)) {
            if (g_apu_stop) break;
            OSSleepTicks(OSMicrosecondsToTicks(500));
            continue;
        }
        buf.clear();
        g_apu_m->apu_render_frame(g_apu_ring[t % APU_RING], g_apu_m->apu_keep_output ? &buf : nullptr);
        if (!buf.empty()) {
            audio_ax::push(audio_ax::SRC_APU, buf.data(), buf.size() / 2);  // D1: straight to the output FIFO
            if (g_audio_dump) {  // marker audiodump: a copy for the main thread's dump file
                OSLockMutex(&g_io);
                if (g_mix_out.size() < 48000 * 2) g_mix_out.insert(g_mix_out.end(), buf.begin(), buf.end());
                OSUnlockMutex(&g_io);
            }
        }
        g_apu_tail.store(t + 1, std::memory_order_release);
    }
    return 0;
}
bool apu_handoff(std::vector<olive::Machine::VoiceJob> &jobs)
{
    const unsigned h = g_apu_head.load(std::memory_order_relaxed);
    if (h - g_apu_tail.load(std::memory_order_acquire) >= APU_RING) {  // full: wait (frames must stay in order)
        g_apu_waits++;
        while (h - g_apu_tail.load(std::memory_order_acquire) >= APU_RING && !g_apu_stop) OSSleepTicks(OSMicrosecondsToTicks(100));
        if (g_apu_stop) return false;
    }
    std::swap(g_apu_ring[h % APU_RING], jobs);
    g_apu_head.store(h + 1, std::memory_order_release);
    if (g_apu_sync)
        while (g_apu_tail.load(std::memory_order_acquire) != h + 1 && !g_apu_stop) OSSleepTicks(OSMicrosecondsToTicks(50));
    return true;
}
