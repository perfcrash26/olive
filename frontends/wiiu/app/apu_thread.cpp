// The APU render thread on core 0 (the emulator hands each frame's voice jobs over a ring)
#include "app/app.h"
#include "bench/bench.h"

// The APU's sample work on a core-0 thread (default; marker noapucore0: inline). The emulator thread hands each
// frame's voice jobs over (a ring of 32 frames, about 21 ms; swapped vectors, no copies); this thread renders them in
// order and appends the samples to g_mix_out, which the AX callback plays
static const unsigned APU_RING = 32;
static std::vector<olive::Apu::VoiceJob> g_apu_ring[APU_RING];
static std::atomic<unsigned> g_apu_head{0}, g_apu_tail{0};  // head: the next slot the emulator fills; tail: the next to render
static volatile bool g_apu_stop;
static olive::Machine *g_apu_m;
static uint64_t g_apu_waits;  // hand-offs that waited for a free slot
static bool g_apu_sync;  // debug (marker apusync): wait for each frame to be rendered (no lag: output must equal the inline mix)
static OSThread g_apu_thread;
static bool g_apu_started;
static int apu_render_thread(int, const char **)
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
        g_apu_m->apu.render_frame(g_apu_ring[t % APU_RING], g_apu_m->apu.keep_output ? &buf : nullptr);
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
static bool apu_handoff(std::vector<olive::Apu::VoiceJob> &jobs)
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

// the APU's sample work on a core-0 thread, by default (console -2.3 %; marker noapucore0: inline on the emulator
// thread). Marker noapucapture: no capture of the voices' input (A/B)
void apu_thread_start(olive::Machine &m)
{
    if (marker("noapucapture")) m.apu.capture = false, WHBLogPrint("[olive] noapucapture on (A/B)");
    if (marker("noapucore0")) return;
    static uint8_t apu_stack[64 * 1024] __attribute__((aligned(16)));
    m.apu.split = true;
    g_apu_m = &m;
    g_apu_stop = false;
    if (!OSCreateThread(&g_apu_thread, apu_render_thread, 0, nullptr, apu_stack + sizeof apu_stack, sizeof apu_stack, 16,
                        OS_THREAD_ATTRIB_AFFINITY_CPU0))
        return;
    OSSetThreadName(&g_apu_thread, "olive APU");
    OSResumeThread(&g_apu_thread);
    g_apu_started = true;
    // batteries (speed) run it asynchronously (the mix up to 32 frames behind the guest); other runs, e.g. the Cemu
    // hash checks, stay exact (apusync) unless marker apuasync
    g_apu_sync = marker("apusync") || (!bench::in_battery() && !marker("play") && !marker("apuasync"));
    m.apu.handoff = apu_handoff;
    WHBLogPrintf("[olive] APU rendering on core 0 (%s)", g_apu_sync ? "in step" : "asynchronous");
}

// the render thread drains its ring, then ends
void apu_thread_stop()
{
    if (!g_apu_started) return;
    g_apu_stop = true;
    int r;
    OSJoinThread(&g_apu_thread, &r);
    g_apu_started = false;
    WHBLogPrintf("[olive] exit: APU thread joined (%llu hand-offs waited)", (unsigned long long)g_apu_waits);
}

// wait (up to 1 s) until the queued frames are rendered: the APU hash and counters are final
void apu_thread_drain()
{
    for (int w = 0; w < 1000 && g_apu_started && g_apu_tail.load() != g_apu_head.load(); w++) OSSleepTicks(OSMillisecondsToTicks(1));
}
