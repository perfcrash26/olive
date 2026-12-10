// Probes: the core-1 time ledger, the per-core load spinners (coreutil) and the park test (run key parkat)
#include "bench/internal.h"
#include "common/ledger.h"

// marker ledger: the emulator thread's time by activity (LEDGER lines, common/ledger.h), on the time base
void bench::emu_start()
{
    if (!marker("ledger")) return;
    olive::led::clock32 = []() -> uint32_t { uint32_t t; __asm__ volatile("mftb %0" : "=r"(t)); return t; };
    olive::led::self = []() -> void * { return OSGetCurrentThread(); };
    olive::led::owner = OSGetCurrentThread();
    olive::led::t_last = olive::led::clock32();
    olive::led::on = true;
}

// ---- per-core load (marker coreutil): lowest-priority spinners on each core add up the time they get (a gap over
// 20 us means something else ran); logged as UTIL every 5 s with the GPU's busy time
volatile uint64_t g_idle_ticks[3];
bool g_coreutil;
static volatile bool g_spin_stop;
static OSThread g_spin[3];
static bool g_spin_started;

static int spinner_thread(int core, const char **)
{
    OSTime last = OSGetSystemTime();
    const OSTime gap = OSMicrosecondsToTicks(20);
    while (!g_spin_stop) {
        OSTime t = OSGetSystemTime();
        if (t - last < gap) g_idle_ticks[core] += t - last;
        last = t;
    }
    return 0;
}

// before the GPU threads start: GPU busy time (GX2 timestamps) and the METHODS line's per-method counters (they cost
// cache space: only when asked for)
void bench::counters_setup(olive::Machine &m)
{
    g_coreutil = marker("coreutil");
    gx2_renderer()->gpu_timestamps = g_coreutil;
    m.gpu.method_hist = g_coreutil || marker("methodhist");
}

void bench::threads_start()
{
    if (!g_coreutil) return;
    for (int c = 0; c < 3; c++) {
        static const OSThreadAttributes aff[3] = {OS_THREAD_ATTRIB_AFFINITY_CPU0, OS_THREAD_ATTRIB_AFFINITY_CPU1,
                                                  OS_THREAD_ATTRIB_AFFINITY_CPU2};
        const uint32_t ss = 16 << 10;
        void *st = memalign(16, ss);
        OSCreateThread(&g_spin[c], spinner_thread, c, nullptr, (uint8_t *)st + ss, ss, 31, aff[c]);
        OSResumeThread(&g_spin[c]);
        g_spin_started = true;
    }
}

void bench::threads_stop()
{
    g_spin_stop = true;
    if (!g_spin_started) return;
    for (int c = 0; c < 3; c++) {
        int ret;
        OSJoinThread(&g_spin[c], &ret);
    }
}

// ---- run key parkat=<vblank>: a foreground release and acquire mid-run through the same callbacks, from a thread on
// the GX2 core below the GX2 thread's priority (Cemu's battery relaunch never releases the foreground)
uint64_t g_parktest_at;

static int parktest_thread(int, const char **)
{
    const OSTime t0 = OSGetSystemTime();
    gfx_release(nullptr);
    WHBLogPrintf("[olive] PARKTEST release took %llu ms: graphics %s", (unsigned long long)OSTicksToMilliseconds(OSGetSystemTime() - t0),
                 g_parked ? "parked" : "NOT parked");
    OSSleepTicks(OSMillisecondsToTicks(1000));
    gfx_acquire(nullptr);
    for (int i = 0; i < 3000 && g_parked; i++) OSSleepTicks(OSMillisecondsToTicks(1));
    WHBLogPrintf("[olive] PARKTEST after acquire: graphics %s", g_parked ? "STILL PARKED" : "back");
    return 0;
}

void parktest_start(olive::Machine &m)
{
    g_parktest_at = 0;
    static OSThread pt;
    const uint32_t ss = 64 << 10;
    void *st = memalign(16, ss);
    OSCreateThread(&pt, parktest_thread, 0, nullptr, (uint8_t *)st + ss, ss, 20,
                   g_gfx_core == 0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0 : OS_THREAD_ATTRIB_AFFINITY_CPU2);
    OSResumeThread(&pt);
    WHBLogPrintf("[olive] PARKTEST at vblank %llu on core %d", (unsigned long long)m.vblanks, g_gfx_core);
}
