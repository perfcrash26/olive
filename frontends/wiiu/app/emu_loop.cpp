// The emulator thread (codegen core): engine setup (fastmem, the JIT, the APU render thread, switches), then slices of
// run_until under the machine lock, the pad / audio exchange with the main thread, the save-state hotkey and pacing
// to real time (virtual time = instructions at 733 MHz: the emulator never runs ahead of the wall clock)
#include "app/app.h"
#include "bench/bench.h"

uint64_t g_wait_pace_ticks, g_wait_glock_ticks;  // the emulator thread's own waits (OSTime; WAITS line)

// the fastmem window and the JIT, with the fault handler and code protection that go with them
static void engine_setup(olive::Machine &m)
{
    if (!marker("interp")) {  // the fastmem window before the JIT starts (marker nofastmem: off, A/B)
        std::string why = "marker nofastmem";
        if (!marker("nofastmem")) m.fast_window = fastmem_window(m, why);
        WHBLogPrintf("[olive] FASTMEM %s: %s", m.fast_window ? "on" : "off", why.c_str());
    }
    g_jit = !marker("interp") && m.enable_jit();
    if (g_jit && m.jit->fastmem()) {  // unmapped window accesses resume in their slow paths
        OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_DSI, fastmem_dsi);
        WHBLogPrint("[olive] FASTMEM fault handler on");
        if (marker("slowmirror")) {
            m.jit->mirror_inline = false;
            WHBLogPrint("[olive] FASTMEM mirror stores through C (slowmirror)");
        }
        // unmasked loads (kit nm1, docs/BENCHES.md: tier 1 +2.0 %, tier 2 +0.6 %); with window views tier 1 only (Jit::direct_default)
        m.jit->fm_direct = x86::jit::Jit::direct_default(m.fast_mirror_hole, m.jit->views());
        m.jit->fm_direct_t2 = x86::jit::Jit::direct_default_t2(m.jit->views());
        // marker viewsdirect (A/B, checklist item 8): unmasked loads with window views too (stores there stay masked;
        // mirror loads fault and are masked again, tests/ppc memfast nomask views); kit hp1 predates those fixes
        if (marker("mirrorkeep")) {
            m.jit->mirror_drop = false;
            WHBLogPrint("[olive] FASTMEM mirror loads: patched only, no recompile (mirrorkeep)");
        }
        if (m.fast_mirror_hole && m.jit->views() && marker("viewsdirect")) {
            m.jit->fm_direct = m.jit->fm_direct_t2 = true;
            WHBLogPrint("[olive] FASTMEM loads unmasked with window views in tier 2 too (viewsdirect)");
        }
        WHBLogPrint(m.jit->fm_direct && !m.jit->fm_direct_t2 ? "[olive] FASTMEM loads unmasked in tier 1, masked in tier 2 (window views)"
                    : m.jit->fm_direct ? "[olive] FASTMEM loads and stores unmasked"
                    : !m.fast_mirror_hole ? "[olive] FASTMEM masked: the mirror's place is in use"
                                          : "[olive] FASTMEM masked: window views (mirror stores would fault)");
        if (m.fast_window && !marker("nocodeprotect"))  // code granules read-only: bare fastmem stores
            WHBLogPrint(code_protect_on(m) ? "[olive] code protection on" : "[olive] code protection off: no fastmem stores (window)");
    }
    if (g_jit) WHBLogPrintf("[olive] jit code area %u KB", m.jit->code_area_size() >> 10);
}

// play (marker spinskip / play: busy waits skip guest time): guest time no faster than real time, since skipped busy
// waits could run ahead of it
static void pace_play(olive::Machine &m, uint64_t t0, uint64_t i0)
{
    static uint64_t play_t0;
    if (!play_t0) play_t0 = t0;
    const uint64_t guest_us = (m.instructions - i0) / 733, host_us = OSTicksToMicroseconds(OSGetSystemTime() - play_t0);
    if (guest_us > host_us + 2000) {
        const OSTime s0 = OSGetSystemTime();
        OSSleepTicks(OSMicrosecondsToTicks(std::min<uint64_t>(guest_us - host_us, 20000)));
        g_wait_pace_ticks += OSGetSystemTime() - s0;
    }
    else if (host_us > guest_us + 50000)  // fell behind (a slow stretch): no fast-forward burst to catch up
        play_t0 += OSMicrosecondsToTicks(host_us - guest_us - 50000);
}

// the save-state hotkey: a new file each time (never state.xst), between slices (no guest code running)
static void save_state_now(olive::Machine &m)
{
    g_save_req = false;
    char path[200];
    snprintf(path, sizeof path, "%s/save-%llu.xst", g_save_dir.c_str(), (unsigned long long)m.vblanks);
    std::string err;
    const bool ok = m.save_state(path, err);
    WHBLogPrintf("[olive] SAVESTATE %s %s%s", ok ? "written" : "failed:", path, ok ? "" : (" " + err).c_str());
}

// the pad in, scripted input, and the sound devices' output straight to the AX FIFOs from this thread (the APU mix
// comes from here only when the APU renders inline)
static void exchange_io(olive::Machine &m)
{
    OSLockMutex(&g_io);
    m.usb.pad = g_pad_in;
    bench::io(m);
    auto take = [](std::vector<int16_t> &from, std::vector<int16_t> &to) {
        if (to.size() < 48000 * 2) to.insert(to.end(), from.begin(), from.end());  // at most ~1 s waiting
        from.clear();
    };
    if (g_audio_dump) take(m.ac97.out, g_pcm_out), take(m.apu.out, g_mix_out);  // copies for the dump files
    OSUnlockMutex(&g_io);
    if (!m.ac97.out.empty()) audio_ax::push(audio_ax::SRC_AC97, m.ac97.out.data(), m.ac97.out.size() / 2), m.ac97.out.clear();
    if (!m.apu.out.empty()) audio_ax::push(audio_ax::SRC_APU, m.apu.out.data(), m.apu.out.size() / 2), m.apu.out.clear();
}

// pace: virtual time must not run ahead of the wall clock. More than 1 s behind (a load, a long stall) is forgiven
// (marker nopacerebase: not): no long burst above real time to catch up (it would overfill the audio FIFOs). Smaller
// deficits are caught up: forgiving from 100 ms cost 1.0..1.8 % in the fight batteries (kit mvc2aud1) and the 341 ms
// FIFOs absorb the bursts
static void pace(olive::Machine &m, uint64_t t0, uint64_t i0)
{
    static uint64_t forgiven_ms;
    const uint64_t virt_ms = (m.instructions - i0) / 733333, wall_ms = ms_since(t0) - forgiven_ms;
    g_emu_stage = 4;  // pacing sleep
    if (virt_ms > wall_ms + 2) OSSleepTicks(OSMillisecondsToTicks(std::min<uint64_t>(virt_ms - wall_ms, 50)));
    else {
        if (g_pace_rebase && wall_ms > virt_ms + 1000) forgiven_ms += wall_ms - virt_ms - 1000, g_pace_forgiven_ms += wall_ms - virt_ms - 1000;
        OSYieldThread();
    }
}

int emu_thread(int, const char **)
{
    olive::Machine &m = *g_m;
    bench::emu_start();
    engine_setup(m);
    // busy waits skip guest time to the next event (Machine::spin_skip): for play (marker play or spinskip), not tests
    if (marker("spinskip") || marker("play")) m.spin_skip = true, WHBLogPrint("[olive] spin skip on");
    apply_jit_switches(m);  // switches.cpp
    apply_bink_switches(m);
    apu_thread_start(m);
    // the audio hash over a fixed stretch (OLIVE DONE): to the end of the run it stopped at a wall-clock-dependent
    // 64-word chunk (the Cemu gate's audio flake); 576000 words is below the shortest Cemu gate run
    m.apu.hash_limit = 576000;
    if (marker("asyncread")) io_worker_start(m);  // threads.cpp
    apply_jit_report_switches(m);
    apply_device_switches(m);
    if (g_run_keys.count("pipevb")) m.gpu.pipe_vblanks = (unsigned)atoi(g_run_keys["pipevb"].c_str());  // run key: the run-ahead bound
    WHBLogPrintf("[olive] engine %s, renderer %s, core %u, GPU %s", g_jit ? "jit" : "interp", m.gpu.hw ? "gx2" : "software",
                 OSGetCoreId(), m.gpu.threaded ? "thread" : "inline");
    // one-core layout: this thread owns graphics and presents at every vertical blank (a new picture only appears
    // there), after the GX2 results are back in guest RAM
    const bool gfx_owner = !m.gpu.threaded;
    if (gfx_owner) {
        gfx_start("emulator thread");
        m.on_vblank = [](olive::Machine &mm) {
            if (mm.gpu.hw && mm.gpu.hw->pending()) mm.gpu.hw->sync();
            bench::frame(mm, mm.vblanks);
            present_frame(mm);
        };
    }
    bench::engine_ready(m);
    const uint64_t t0 = OSGetSystemTime();
    const uint64_t i0 = m.instructions;  // a loaded state starts far into virtual time: pace from here
    bench::loop_start(t0);
    while (!g_quit && !m.stopped) {
        if (m.spin_skip) pace_play(m, t0, i0);
        g_emu_stage = 1;  // waiting for the lock
        const OSTime l0 = OSGetSystemTime();
        OSLockMutex(&g_lock);
        g_wait_glock_ticks += OSGetSystemTime() - l0;
        if (g_quit) { OSUnlockMutex(&g_lock); break; }  // the main loop left the foreground meanwhile
        g_emu_stage = 2;  // running the guest
        const OSTime r0 = OSGetSystemTime();
        m.run_until(m.instructions + 2000000);
        bench::after_run(m, r0);
        g_emu_runs++;
        if (g_save_req) save_state_now(m);
        bench::reports(m);
        g_emu_stage = 3;  // profile / pacing
        OSUnlockMutex(&g_lock);
        if (gfx_owner && !gfx_park_if_asked(g_quit)) break;  // a foreground release: graphics down before it completes
        exchange_io(m);
        bench::periodic(m);
        pace(m, t0, i0);
    }
    g_done = true;
    bench::emu_end();
    if (gfx_owner) gfx_end();
    return 0;
}
