// Helper threads: the per-core load spinners and the watchdog
#include "app.h"

// per-core load: lowest-priority spinners on each core add up the time they get (a gap over 20 us means something
// else ran). Content marker "coreutil"; logged as UTIL every 5 s with the GPU's busy time.
int spinner_thread(int core, const char **)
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

int watchdog_thread(int, const char **)
{
    uint64_t last_runs = 0, last_change = OSGetSystemTime();
    while (!g_quit) {
        for (int i = 0; i < 50 && !g_quit; i++) OSSleepTicks(OSMillisecondsToTicks(100));
        if (g_quit || !g_m) break;
        olive::Machine &m = *g_m;
        uint64_t runs = g_emu_runs;
        if (runs != last_runs) last_runs = runs, last_change = OSGetSystemTime();
        // racy reads on purpose (the emulator may hold the lock forever): good enough to see where it is
        const olive::Thread *t = m.cur;
        WHBLogPrintf("[olive] WDOG emu stage %d runs %llu (no progress %llu ms) main stage %d | instr %llu vblanks %llu"
                     " thread %u eip %08x irql %u",
                     g_emu_stage, (unsigned long long)runs, (unsigned long long)ms_since(last_change), g_main_stage,
                     (unsigned long long)m.instructions, (unsigned long long)m.vblanks, t ? t->id : 0u,
                     t ? t->cpu.eip : 0u, (unsigned)m.irql());
    }
    return 0;
}
