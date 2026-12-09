// Wii U runner: boots /vol/content/default.xbe with the JIT (on a thread on the codegen core; the interpreter if
// /vol/content/interp exists or the JIT cannot start) and shows the guest framebuffer. Paced to real time: the
// emulator never runs ahead of the wall clock (virtual time = instructions at 733 MHz).
// Logs over UDP ([olive] tag). Content marker loadstate: start from sd:/wiiu/olive/state.xst. Test mode: at vblank 361
// (361 frames after a loaded state) it logs the display hash (compare with tools/run-xbe.sh
// --shot 361) and returns to the Wii U Menu 30 s later; HOME also exits.
#include <malloc.h>
#include "app.h"
#include "game_select.h"
#include "common/fastcopy.h"
#include "common/ledger.h"
#include "video/bink_native.h"

OSMutex g_lock;
// threaded layout: the pad and the audio pass through here, between the emulator's runs (the main thread runs
// ProcUI and must never wait for a whole run_until)
OSMutex g_io;
olive::GuestPad g_pad_in;
std::string g_save_dir = "/vol/external01/wiiu/olive";
bool g_pace_rebase = true;  // marker nopacerebase (D1)
uint64_t g_pace_forgiven_ms;  // pacing: time behind that was forgiven (AUDIO line)
bool g_audio_dump = false;  // marker audiodump  // the save-state hotkey writes save-<vblank>.xst here
volatile bool g_save_req;  // the hotkey was pressed: the emulator thread saves at its next safe point
std::vector<int16_t> g_pcm_out, g_mix_out;
olive::Machine *g_m;
volatile bool g_quit, g_done;
// watchdog (a thread on core 2 logs WDOG every 5 s): where the emulator thread and the main loop are
volatile int g_emu_stage, g_main_stage;
volatile uint64_t g_emu_runs;  // run_until calls finished
volatile uint64_t g_idle_ticks[3];
volatile bool g_spin_stop;
bool g_coreutil;
volatile uint32_t g_hash361;
uint32_t g_flips0, g_scan0;  // the game-frame counters when the main loop's clock started (RESULT frames=)
// hash checkpoints (absolute vblanks; the last is the report vblank): the display hash at each, for the RESULT line
std::vector<uint64_t> g_ck_rel, g_ck_at;
uint32_t g_ck_val[16], g_ck_flips[16];  // display hash and the game-frame counter at each checkpoint
uint64_t g_ck_time[16];                  // and the time (fps_win: the game fps between the last two)
volatile unsigned g_ck_n;
uint64_t g_report_at = 361;  // vblank of the test-mode report (361 frames after a loaded state)
bool g_jit;
// stage 2a (default; content marker nogputhread: the old layout, everything on the codegen core): the GPU
// (pusher, PGRAPH, GX2 renderer) and the present run on a GPU thread on core 2, which owns GX2. The main thread
// only runs ProcUI (WHBProc), the pads (VPAD/KPAD) and audio (AX); the emulator thread stays on the codegen core.
bool g_gpu_thread;
volatile bool g_want_park, g_parked, g_gpu_quit, g_gpu_up;
// B1 (content marker gpusplit): the GX2 thread (core 0) is the submitter, a parser thread on core 2 runs the pusher
bool g_split;
volatile int g_gfx_stage;  // the GX2 thread: 1 submitting, 2 parking (PARK line)
int g_gfx_core = 2;        // the core that owns GX2 (parktest runs its release there)
uint64_t g_parktest_at;  // run key parkat: the vblank of the park test (0: none)
volatile bool g_reports_pending;  // sampler / jitprof reports still to be written (the run waits for them, up to 2 min)

// ---- C1 cache study (marker cacheprobe): how much of core 1's caches survives a stretch of guest execution.
// Every 40th loop pass: a probe buffer of S bytes is read (warm), timed again (hot), the guest runs N instructions,
// then the buffer is timed again (after); a flushed copy gives the cold time. Per line: hot / after / cold ns, and
// survival = (cold - after) / (cold - hot). With jitprof also on: the compiled code those N instructions ran.
static bool g_cacheprobe;
static uint8_t *g_probe_buf;
static uint32_t probe_read(const uint8_t *p, uint32_t bytes)  // one word a 32-byte line; returns timebase ticks
{
    uint32_t t0, t1, acc = 0;
    __asm__ volatile("mftb %0" : "=r"(t0));
    for (uint32_t k = 0; k < bytes; k += 32) acc += *(volatile const uint32_t *)(p + k);
    __asm__ volatile("mftb %0" : "=r"(t1));
    (void)acc;
    return t1 - t0;
}
static void probe_flush(uint8_t *p, uint32_t bytes)
{
    for (uint32_t k = 0; k < bytes; k += 32) __asm__ volatile("dcbf 0,%0" : : "r"(p + k) : "memory");
    __asm__ volatile("sync" : : : "memory");
}
static bool cache_probe_step(olive::Machine &m)
{
    static uint32_t pass, cfg;
    if (!g_probe_buf) g_probe_buf = (uint8_t *)memalign(64, 2u << 20);
    if (!g_probe_buf || (++pass % 40) != 0) return false;
    static const uint32_t sizes[] = {128u << 10, 512u << 10, 1u << 20, 1792u << 10};
    static const uint32_t gaps[] = {20000, 200000, 2000000};
    const uint32_t S = sizes[cfg % 4], N = gaps[(cfg / 4) % 3];
    cfg++;
    uint8_t *b = g_probe_buf;
    probe_flush(b, S);
    const uint32_t cold = probe_read(b, S);   // all from memory
    probe_read(b, S);                          // warm
    const uint32_t hot = probe_read(b, S);    // all cached
    const bool foot = m.jit && m.jit->profile;
    if (foot) m.jit->footprint_mark();
    const uint64_t jit0 = m.jit ? m.jit->stats.dispatches : 0;  // (debug: did the stretch run compiled code at all?)
    const uint64_t i0 = m.instructions;
    m.run_until(m.instructions + N);
    const uint32_t after = probe_read(b, S);
    const uint32_t lines = S / 32;
    auto ns = [&](uint32_t t) { return (unsigned)((uint64_t)t * 1000000 / 62150 / lines); };  // ns a line (x1000)
    const int surv = cold > hot ? (int)(((int64_t)cold - (int64_t)after) * 100 / ((int64_t)cold - (int64_t)hot)) : -1;
    char fb[160] = "";
    if (foot) {
        uint32_t blocks;
        uint64_t bytes, b10, b100, cache, ex;
        m.jit->footprint_since(blocks, bytes, b10, b100, cache, ex);
        snprintf(fb, sizeof fb, " | code ran: %u blocks %llu KB (>=10 execs %llu KB, >=100 %llu KB), cache %llu KB; block entries %llu, dispatches %llu",
                 blocks, (unsigned long long)(bytes >> 10), (unsigned long long)(b10 >> 10), (unsigned long long)(b100 >> 10),
                 (unsigned long long)(cache >> 10), (unsigned long long)ex, (unsigned long long)(m.jit->stats.dispatches - jit0));
    }
    WHBLogPrintf("[olive] CPROBE S %u KB after %llu insns: ns a line: hot %u after %u cold %u, survival %d %%%s", S >> 10,
                 (unsigned long long)(m.instructions - i0), ns(hot), ns(after), ns(cold), surv, fb);
    return true;
}


int emu_thread(int, const char **)
{
    olive::Machine &m = *g_m;
    if (marker("ledger")) {  // I1: core 1 time ledger (LEDGER lines)
        olive::led::clock32 = []() -> uint32_t { uint32_t t; __asm__ volatile("mftb %0" : "=r"(t)); return t; };
        olive::led::self = []() -> void * { return OSGetCurrentThread(); };
        olive::led::owner = OSGetCurrentThread();
        olive::led::t_last = olive::led::clock32();
        olive::led::on = true;
    }
    m.vfs.ro_cache = !marker("nodisccache");  // the disc's metadata cached (stat results, folder listings)
    if (!marker("interp")) {  // olive A: the fastmem window before the JIT starts (marker nofastmem: off)
        // by default (console MvC2 -2.1 %, hashes identical); marker nofastmem: off (A/B)
        std::string why = "marker nofastmem";
        if (!marker("nofastmem")) m.fast_window = fastmem_window(m, why);
        m.fm_views = !marker("nofmviews");  // H1: fastmem window views for a remapped XBE image (Halo)
        m.cs_donate = !marker("nocsdonate");  // critical-section priority donation (Bink intro stalls)
        m.kcall_fast_on = !marker("nokcallfast");  // state-only kernel calls from the JIT's dispatcher
        WHBLogPrintf("[olive] FASTMEM %s: %s", m.fast_window ? "on" : "off", why.c_str());
    }
    g_jit = !marker("interp") && m.enable_jit();
    if (g_jit && m.jit->fastmem()) {  // olive A: unmapped window accesses resume in their slow paths
        OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_DSI, fastmem_dsi);
        WHBLogPrint("[olive] FASTMEM fault handler on");
        if (m.fast_window && !marker("nocodeprotect"))  // W5
            WHBLogPrint(code_protect_on(m) ? "[olive] code protection on" : "[olive] code protection off: no fastmem stores (window)");
    }
    if (g_jit) WHBLogPrintf("[olive] jit code area %u KB", m.jit->code_area_size() >> 10);
    // content marker jitprof: count block executions; the hottest blocks (executions x length) are logged after the
    // test frame (stage 4 data: where the guest's time goes)
    const bool jitprof = g_jit && marker("jitprof");
    g_cacheprobe = marker("cacheprobe");
    if (jitprof) m.jit->profile = true;
    if (g_jit && marker("sampler")) m.jit->pc_map = true;  // the cycle breakdown by guest opcode (SAMPLE ops)
    // busy waits skip guest time to the next event (Machine::spin_skip): for play (marker play or spinskip), not tests
    if (marker("spinskip") || marker("play")) m.spin_skip = true, WHBLogPrint("[olive] spin skip on");
    apply_jit_switches(m);  // switches.cpp
    apply_bink_switches(m);
    // step 2: the sample work on a core-0 thread, by default (console MvC2 -2.3 %; marker noapucore0:
    // off). The listening check waits for full speed (scratch/xbox-followups.md)
    if (marker("noapucapture")) m.apu_capture = false, WHBLogPrint("[olive] noapucapture on (A/B)");
    if (!marker("noapucore0")) {
        static uint8_t apu_stack[64 * 1024] __attribute__((aligned(16)));
        m.apu_split = true;
        g_apu_m = &m;
        g_apu_stop = false;
        if (OSCreateThread(&g_apu_thread, apu_render_thread, 0, nullptr, apu_stack + sizeof apu_stack, sizeof apu_stack, 16,
                           OS_THREAD_ATTRIB_AFFINITY_CPU0)) {
            OSSetThreadName(&g_apu_thread, "xbox apu");
            OSResumeThread(&g_apu_thread);
            g_apu_started = true;
            // batteries (speed) run it asynchronously (the mix up to 32 frames behind the guest); other runs, e.g. the Cemu
            // hash checks, stay exact (apusync) unless marker apuasync
            g_apu_sync = marker("apusync") || (g_bat_run < 0 && !marker("play") && !marker("apuasync"));
            m.apu_handoff = apu_handoff;
            WHBLogPrintf("[olive] APU rendering on core 0 (%s)", g_apu_sync ? "in step" : "asynchronous");
        }
    }
    // the audio hash over a fixed stretch (OLIVE DONE): to the end of the run it stopped at a wall-clock-dependent
    // 64-word chunk (the Cemu gate's audio flake); 576000 words is below the shortest MvC2 gate run
    m.apu_hash_limit = 576000;
    if (marker("asyncread")) io_worker_start(m);  // threads.cpp
    apply_jit_report_switches(m);
    apply_device_switches(m);
    if (g_bat_keys.count("parkat")) g_parktest_at = strtoull(g_bat_keys["parkat"].c_str(), nullptr, 10);
    if (g_bat_keys.count("pipevb")) m.gpu.pipe_vblanks = (unsigned)atoi(g_bat_keys["pipevb"].c_str());  // run key: the run-ahead bound
    bool hot_logged = false;
    // the main loop leaves only after these reports are out (Halo's sampler report takes ~30 s after RESULT)
    const bool samp_wanted = g_jit && marker("sampler");
    bool samp_logged = false;
    g_reports_pending = samp_wanted || jitprof;
    if (marker("sampler") || marker("cardlog")) cardlog_open(g_bat_id, g_bat_name);  // before the export table
    if (g_jit && marker("sampler")) log_os_exports();  // before the guest runs (the lines take ~3 s)
    if (g_bat_keys.count("sampleat")) g_samp_at = strtoull(g_bat_keys["sampleat"].c_str(), nullptr, 10);
    if (g_jit && marker("sampler") && !g_samp_at) sampler_start();
    WHBLogPrintf("[olive] engine %s, renderer %s, core %u, GPU %s", g_jit ? "jit" : "interp", m.gpu.hw ? "gx2" : "software",
                 OSGetCoreId(), m.gpu.threaded ? "thread" : "inline");
    // one-core layout: this thread owns graphics and presents at every vertical blank (stage 1e: a new picture
    // only appears there), after the GX2 results are back in guest RAM
    const bool gfx_owner = !m.gpu.threaded;
    if (gfx_owner) {
        gfx_start("emulator thread");
        m.on_vblank = [](olive::Machine &mm) {
            if (mm.gpu.hw && mm.gpu.hw->pending()) mm.gpu.hw->sync();
            checkpoints(mm, mm.vblanks);
            if (!g_hash361 && mm.vblanks >= g_report_at) report_frame(mm);
            present_frame(mm);
        };
    }
    if (marker("frametl")) {  // T2: per-vblank timeline of the three cores (FTL lines)
        auto prev = m.on_vblank;
        m.on_vblank = [prev](olive::Machine &mm) {
            if (prev) prev(mm);
            ftl_vblank(mm);
        };
    }
    if (marker("gthreads")) m.count_kcalls = true;  // T1: per guest thread time and kernel calls (GTHREAD lines)
    if (marker("d3dwatch")) d3dwatch_start(m);
    if (marker("d3dtrace")) d3dtrace_start(m);  // T3b step 1: the D3D call sequence of 2 vblanks (D3DT lines)
    if (marker("pstate")) m.gpu.pstate_count = true;  // option 2 sizing: state writes that restate the value (PSTATE lines)
    if (m.jit && g_bat_keys.count("apiskip")) m.jit->api_skip = (unsigned)strtoul(g_bat_keys["apiskip"].c_str(), nullptr, 0);  // T3a (not hash-exact)  // T3b: repeated arguments at listed D3D entries (D3DW lines)
    if (marker("frames")) {  // I9: per guest frame times (FRAMES lines); with marker ledger also the slowest frame's split
        auto prev = m.on_vblank;
        m.on_vblank = [prev](olive::Machine &mm) {
            if (prev) prev(mm);
            frames_vblank(mm);
        };
    }
    const uint64_t t0 = OSGetSystemTime();
    const uint64_t i0 = m.instructions;  // a loaded state starts far into virtual time: pace from here
    static PerfState ps;  // the 5 s statistics' previous values (bench_stats.cpp)
    ps.t0 = t0, ps.perf_at = t0;
    while (!g_quit && !m.stopped) {
        if (m.spin_skip) {  // play: guest time no faster than real time (skipped busy waits could run ahead of it)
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
        g_emu_stage = 1;  // waiting for the lock
        const OSTime l0 = OSGetSystemTime();
        OSLockMutex(&g_lock);
        g_wait_glock_ticks += OSGetSystemTime() - l0;
        if (g_quit) { OSUnlockMutex(&g_lock); break; }  // the main loop left the foreground meanwhile
        g_emu_stage = 2;  // running the guest
        const OSTime r0 = OSGetSystemTime();
        if (g_cacheprobe && cache_probe_step(m)) {}  // C1: the probe runs its own short guest stretches
        else m.run_until(m.instructions + 2000000);
        {  // I5: the isolation harness, once, after benchat vblanks of play (marker blockbench)
            static int bench = -1;
            static uint64_t bench_at;
            if (bench < 0) {
                bench = g_jit && marker("blockbench") ? 1 : 0;
                bench_at = m.vblanks + (g_bat_keys.count("benchat") ? strtoull(g_bat_keys["benchat"].c_str(), nullptr, 10) : 120);
            }
            if (bench == 1 && m.vblanks >= bench_at) bench = 0, blockbench_run(m);
        }
        ps.run_ticks += OSGetSystemTime() - r0;
        g_emu_runs++;
        if (g_save_req) {  // the save-state hotkey: a new file each time (never state.xst), between slices (no guest code running)
            g_save_req = false;
            char path[200];
            snprintf(path, sizeof path, "%s/save-%llu.xst", g_save_dir.c_str(), (unsigned long long)m.vblanks);
            std::string err;
            const bool ok = m.save_state(path, err);
            WHBLogPrintf("[olive] SAVESTATE %s %s%s", ok ? "written" : "failed:", path, ok ? "" : (" " + err).c_str());
        }
        if (g_sampling && g_hash361) sampler_report(m), samp_logged = true;
        if (jitprof && !hot_logged && g_hash361) {
            m.jit->report_hot(log_line, 40);
            for (const auto &s : m.xbe.sections)  // N0: the XDK libraries' blocks (D3D first), for native pricing
                if (s.name == "D3D" || s.name == "D3DX" || s.name == "XGRPH") m.jit->report_blocks(s.vaddr, s.vaddr + s.vsize, [](const char *l) { WHBLogPrintf("[olive] %s", l); OSSleepTicks(OSMillisecondsToTicks(20)); });  // paced: UDP drops bursts
            hot_logged = true;
        }
        if (g_reports_pending && (samp_logged || !samp_wanted) && (hot_logged || !jitprof)) g_reports_pending = false;
        g_emu_stage = 3;  // profile / pacing
        OSUnlockMutex(&g_lock);
        if (gfx_owner && !gfx_park_if_asked(g_quit)) break;  // a foreground release: graphics down before it completes
        {
            OSLockMutex(&g_io);
            m.usb.pad = g_pad_in;
            if (!g_presses.empty()) script_pad(m.usb.pad, m.vblanks), script_events(m.vblanks);
            if (g_samp_at && m.vblanks >= g_samp_at) {
                g_samp_at = 0;
                if (g_jit && marker("sampler")) sampler_start();
                WHBLogPrintf("[olive] SAMPLE window from vblank %llu", (unsigned long long)m.vblanks);
            }
            auto take = [](std::vector<int16_t> &from, std::vector<int16_t> &to) {
                if (to.size() < 48000 * 2) to.insert(to.end(), from.begin(), from.end());  // at most ~1 s waiting
                from.clear();
            };
            if (g_audio_dump) take(m.ac97.out, g_pcm_out), take(m.apu_out, g_mix_out);  // copies for the dump files
            OSUnlockMutex(&g_io);
            // D1: straight to the output FIFOs from this thread (the APU mix comes from here only without apucore0)
            if (!m.ac97.out.empty()) audio_ax::push(audio_ax::SRC_AC97, m.ac97.out.data(), m.ac97.out.size() / 2), m.ac97.out.clear();
            if (!m.apu_out.empty()) audio_ax::push(audio_ax::SRC_APU, m.apu_out.data(), m.apu_out.size() / 2), m.apu_out.clear();
        }
        if (ms_since(ps.perf_at) >= 5000) stats_report(m, ps);  // the 5 s statistics lines (bench_stats.cpp)
        // pace: virtual time must not run ahead of the wall clock
        // D1 (marker nopacerebase): more than 1 s behind (a load, a long stall) is forgiven: no long burst above real
        // time to catch up (it would overfill the audio FIFOs). Smaller deficits are caught up as before: forgiving
        // from 100 ms cost 1.0..1.8 % in the fight batteries (kit mvc2aud1) and the 341 ms FIFOs absorb the bursts
        static uint64_t forgiven_ms;
        const uint64_t virt_ms = (m.instructions - i0) / 733333, wall_ms = ms_since(t0) - forgiven_ms;
        g_emu_stage = 4;  // pacing sleep
        if (virt_ms > wall_ms + 2) OSSleepTicks(OSMillisecondsToTicks(std::min<uint64_t>(virt_ms - wall_ms, 50)));
        else {
            if (g_pace_rebase && wall_ms > virt_ms + 1000) forgiven_ms += wall_ms - virt_ms - 1000, g_pace_forgiven_ms += wall_ms - virt_ms - 1000;
            OSYieldThread();
        }
    }
    g_done = true;
    sampler_stop();
    gsampler_stop();
    if (gfx_owner) gfx_end();
    return 0;
}

int main(int, char **)
{
    WHBLogUdpInit();
    WHBLogCafeInit();
    log_line("olive start");
    battery_setup();  // before any marker is read
    g_gpu_thread = !marker("nogputhread");
    WHBProcInit();
    pad_wiiu::init();
    const bool audio = audio_ax::init();
    if (!audio) WHBLogPrint("[olive] no audio (AX init failed)");

    static olive::Machine m;  // 64 MB guest RAM: keep it off the stack
    m.log = log_line;
    m.ac97.keep_output = audio;
    m.apu_keep_output = audio;  // the APU voice mix (DirectSound titles) goes out too
    m.vfs.root = "/vol/external01/wiiu/olive/fs";  // cdrom0/ = D:, hdd0/pN/ = partitions
    // the save state for marker loadstate: sd:/wiiu/olive/state.xst, or the title folder's state.xst with fsroot.txt
    std::string state_path = "/vol/external01/wiiu/olive/state.xst";
    {  // content file fsroot.txt: this title's folder under sd:/wiiu/olive/ instead of fs (one folder per game)
        std::vector<uint8_t> fr;
        if (olive::read_file("/vol/content/fsroot.txt", fr) && !fr.empty()) {
            std::string name((const char *)fr.data(), fr.size());
            while (!name.empty() && (name.back() == '\n' || name.back() == '\r' || name.back() == ' ')) name.pop_back();
            if (!name.empty() && name.find('/') == std::string::npos && name.find("..") == std::string::npos)
            {
                m.vfs.root = "/vol/external01/wiiu/olive/" + name;
                state_path = m.vfs.root + "/state.xst";
                g_save_dir = m.vfs.root;
            }
        }
        // battery key game=<folder>: this run's game from sd:/wiiu/olive/<folder>/ (cdrom0/default.xbe), so one kit
        // can cover several games
        auto g = g_bat_keys.find("game");
        if (g != g_bat_keys.end() && !g->second.empty() && g->second.find('/') == std::string::npos &&
            g->second.find("..") == std::string::npos) {
            m.vfs.root = "/vol/external01/wiiu/olive/" + g->second;
            state_path = m.vfs.root + "/state.xst";
            g_save_dir = m.vfs.root;
        }
        WHBLogPrintf("[olive] game files: %s", m.vfs.root.c_str());
    }
    {  // battery key state=<file>: another save state in the same folder (e.g. a hotkey capture save-<vblank>.xst)
        auto it = g_bat_keys.find("state");
        if (it != g_bat_keys.end() && !it->second.empty() && it->second.find('/') == std::string::npos &&
            it->second.find("..") == std::string::npos)
            state_path = g_save_dir + "/" + it->second;
    }
    bool loaded = false;
    {
        std::vector<uint8_t> d;
        std::string err;
        if (marker("xberemap")) m.xbe_remap_force = 1;  // test: the XBE image on other pages for any title
        // a play build without a bundled game: choose one of the game folders on the SD card (Exp4)
        std::string xbe_path = "/vol/content/default.xbe";
        if (g_bat_keys.count("game")) xbe_path = m.vfs.root + "/cdrom0/default.xbe";  // the run's own game
        if (!olive::Vfs::stat(xbe_path.c_str()).exists) {
            std::string folder, title;
            if (game_select(folder, title)) {
                m.vfs.root = std::string("/vol/external01/wiiu/olive/") + folder;
                state_path = m.vfs.root + "/state.xst";
                g_save_dir = m.vfs.root;  // save states and the shader cache (olive-shaders.bin) go with the game
                xbe_path = m.vfs.root + "/cdrom0/default.xbe";
                // the game folder's markers.txt: per-game settings (one marker per line, e.g. spinskip for Halo)
                std::vector<uint8_t> mk;
                if (olive::read_file(m.vfs.root + "/markers.txt", mk)) {
                    std::string s((const char *)mk.data(), mk.size()), cur;
                    for (char ch : s + "\n") {
                        if (ch == '\n' || ch == '\r' || ch == ' ') {
                            if (!cur.empty()) g_bat_markers.push_back(cur), cur.clear();
                        } else cur += ch;
                    }
                }
                WHBLogPrintf("[olive] game chosen: %s (%s), %zu markers", title.c_str(), m.vfs.root.c_str(), g_bat_markers.size());
            }
        }
        loaded = olive::read_file(xbe_path, d) && m.load_xbe(d.data(), d.size(), err);
        // content marker "loadstate": start from state_path (a save state, e.g. made on the PC with xbox_run --save-at),
        // then report 361 frames later
        if (loaded && marker("loadstate")) {
            if (m.load_state(state_path.c_str(), err)) g_report_at = m.vblanks + 361, WHBLogPrintf("[olive] state loaded: %s, vblank %llu", state_path.c_str(), (unsigned long long)m.vblanks);
            else WHBLogPrintf("[olive] load state %s: %s", state_path.c_str(), err.c_str());
        }
        if (!loaded) WHBLogPrintf("[olive] load failed: %s", d.empty() ? "no /vol/content/default.xbe" : err.c_str());
        // content file reportat.txt: the report vblank (counted like the state's: from boot, or after the state)
        std::vector<uint8_t> ra;
        const uint64_t base = marker("loadstate") ? m.vblanks : 0;
        if (loaded && g_bat_keys.count("reportat")) {  // a battery run's own report vblank
            if (const uint64_t at = strtoull(g_bat_keys["reportat"].c_str(), nullptr, 10)) g_report_at = base + at;
        } else if (loaded && olive::read_file("/vol/content/reportat.txt", ra) && !ra.empty()) {
            ra.push_back(0);
            const uint64_t at = strtoull((const char *)ra.data(), nullptr, 10);
            if (at) g_report_at = base + at;
        }
        // hash=a,b,c: display hashes at those vblanks (counted as the report vblank); the last ends the run
        if (g_bat_keys.count("hash")) {
            const std::string &hs = g_bat_keys["hash"];
            for (size_t p = 0; p < hs.size() && g_ck_rel.size() < 16;) {
                const uint64_t v = strtoull(hs.c_str() + p, nullptr, 10);
                if (v) g_ck_rel.push_back(v);
                const size_t c = hs.find(',', p);
                if (c == std::string::npos) break;
                p = c + 1;
            }
            std::sort(g_ck_rel.begin(), g_ck_rel.end());
            if (!g_ck_rel.empty()) g_report_at = base + g_ck_rel.back();
        }
        if (g_ck_rel.empty()) g_ck_rel.push_back(g_report_at - base);
        for (uint64_t r : g_ck_rel) g_ck_at.push_back(base + r);
        std::vector<uint8_t> ps;
        const std::string pfile = "/vol/content/" + (g_bat_keys.count("presses") ? g_bat_keys["presses"] : std::string("presses.txt"));
        if (loaded && olive::read_file(pfile.c_str(), ps) && !ps.empty()) {
            std::string txt((const char *)ps.data(), ps.size()), line;
            size_t at = 0;
            int line_no = 0;
            while (at < txt.size()) {
                size_t e = txt.find('\n', at);
                line = txt.substr(at, e == std::string::npos ? std::string::npos : e - at);
                at = e == std::string::npos ? txt.size() : e + 1;
                if (size_t h = line.find('#'); h != std::string::npos) line.resize(h);  // comments
                char name[64] = {};
                unsigned long long vb = 0, len = 10, rf = 0, rp = 0;
                line_no++;
                if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
                if (sscanf(line.c_str(), " repeat %llu %llu", &rf, &rp) == 2) { g_rep_from = rf, g_rep_period = rp; continue; }
                if (sscanf(line.c_str(), "%llu %63s %llu", &vb, name, &len) < 2) {
                    WHBLogPrintf("[olive] presses: bad line %d: %s", line_no, line.c_str());
                    continue;
                }
                const std::string w = name;
                if (w == "log" || w == "shot" || w == "exit") {  // the rest of the line is its text / name
                    ScriptPress e{vb, 0, "", w == "log" ? 1 : w == "shot" ? 2 : 3};
                    const size_t at_w = line.find(w);
                    size_t t = line.find_first_not_of(" \t", at_w + w.size());
                    if (t != std::string::npos) e.name = line.substr(t);
                    while (!e.name.empty() && (e.name.back() == '\r' || e.name.back() == ' ')) e.name.pop_back();
                    g_presses.push_back(e);
                    continue;
                }
                std::string names = name;  // A+B: several buttons at once (as pcsx_rearmed's bench scripts)
                for (size_t p = 0; p <= names.size();) {
                    size_t q = names.find('+', p);
                    if (q == std::string::npos) q = names.size();
                    if (q > p) g_presses.push_back({vb, len, names.substr(p, q - p)});
                    p = q + 1;
                }
            }
            WHBLogPrintf("[olive] %zu scripted presses (%s)", g_presses.size(), pfile.c_str());
        }
    }
    g_m = &m;
    gpu_setup(m);
    m.gpu.threaded = g_gpu_thread;
    // B1: by default (console MvC2 -10.5 %, Halo -4..5 %, parks on relaunch / HOME / quit); marker
    // nogpusplit: the single GPU thread (A/B). The old opt-in marker gpusplit is still accepted
    g_split = g_gpu_thread && !marker("nogpusplit");
    if (g_split && m.gpu.hw) {
        m.gpu.split_enable(g_shadow);
        WHBLogPrintf("[olive] GPU split: submitter (GX2) on core %d, parser on core %d", 0, 2);
    } else g_split = false;
    OSInitMutex(&g_io);
    g_coreutil = marker("coreutil");
    gx2_renderer()->gpu_timestamps = g_coreutil;  // GPU busy time (profiling builds)
    m.gpu.method_hist = g_coreutil || marker("methodhist");  // METHODS line (per-method counters cost cache space)
    OSInitMutex(&g_lock);
    static OSThread gth, th, wd, spin[3];
    if (g_gpu_thread && loaded) {
        // the GX2 thread: core 0 with the split (the parser on core 2), else core 2 (core 0 when the codegen core is 2)
        const bool core0 = OSGetCodegenCore() == 2 || g_split;
        const uint32_t gss = 256 << 10;
        void *gstack = memalign(16, gss);
        OSCreateThread(&gth, gpu_thread, 0, nullptr, (uint8_t *)gstack + gss, gss, 16,
                       core0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0 : OS_THREAD_ATTRIB_AFFINITY_CPU2);
        g_gfx_core = core0 ? 0 : 2;
        OSSetThreadName(&gth, "xbox GPU");
        OSResumeThread(&gth);
        for (int i = 0; i < 2000 && !g_gpu_up; i++) OSSleepTicks(OSMillisecondsToTicks(1));
        if (g_split) {
            static OSThread pth;
            void *pstack = memalign(16, gss);
            OSCreateThread(&pth, parser_thread, 0, nullptr, (uint8_t *)pstack + gss, gss, 16,
                           OS_THREAD_ATTRIB_AFFINITY_CPU2);
            OSSetThreadName(&pth, "xbox GPU parser");
            OSResumeThread(&pth);
        }
    }
    const uint32_t stack_size = 1 << 20;
    void *stack = memalign(16, stack_size);
    if (loaded) {
        OSCreateThread(&th, emu_thread, 0, nullptr, (uint8_t *)stack + stack_size, stack_size, 16,
                       (OSThreadAttributes)(1u << OSGetCodegenCore()));
        OSSetThreadName(&th, "xbox CPU");
        OSResumeThread(&th);
    }
    if (g_coreutil)
        for (int c = 0; c < 3; c++) {
            static const OSThreadAttributes aff[3] = {OS_THREAD_ATTRIB_AFFINITY_CPU0, OS_THREAD_ATTRIB_AFFINITY_CPU1,
                                                      OS_THREAD_ATTRIB_AFFINITY_CPU2};
            const uint32_t ss = 16 << 10;
            void *st = memalign(16, ss);
            OSCreateThread(&spin[c], spinner_thread, c, nullptr, (uint8_t *)st + ss, ss, 31, aff[c]);
            OSResumeThread(&spin[c]);
        }
    void *wd_stack = memalign(16, 64 << 10);
    if (loaded) {
        OSCreateThread(&wd, watchdog_thread, 0, nullptr, (uint8_t *)wd_stack + (64 << 10), 64 << 10, 20,
                       OS_THREAD_ATTRIB_AFFINITY_CPU2);
        OSResumeThread(&wd);
    }
    const uint64_t t0 = OSGetSystemTime();
    uint64_t done_at = 0, menu_at = 0, aud_at = t0;
    if (loaded) g_flips0 = m.gpu.guest_flips.load(), g_scan0 = m.gpu.scanout_changes.load();
    const bool play = marker("play");  // content marker play: keep running after the report (quit with HOME)
    bool reported = false, menu = false;
    while (WHBProcIsRunning()) {
        g_main_stage = 1;  // events: ProcUI (above), pad
        const olive::GuestPad x = pad_wiiu::read();
        if (pad_wiiu::save_hotkey() && loaded) g_save_req = true;  // the emulator thread writes it (save-<vblank>.xst)
        if (loaded) {
            g_main_stage = 2;  // pad + audio (g_io)
            OSLockMutex(&g_io);
            g_pad_in = x;
            std::vector<int16_t> pcm, mix;
            pcm.swap(g_pcm_out);
            mix.swap(g_mix_out);
            OSUnlockMutex(&g_io);
            // marker audiodump: each sound device's output as it is made (48 kHz stereo s16, native byte order), before
            // the Wii U playback: audio-ac97.raw (AC97 PCM out) and audio-apu.raw (the APU mix) in the save folder
            if (g_audio_dump) {
                static FILE *fa, *fp;
                if (!fa) fa = fopen((g_save_dir + "/audio-ac97.raw").c_str(), "wb"), fp = fopen((g_save_dir + "/audio-apu.raw").c_str(), "wb");
                if (fa && !pcm.empty()) fwrite(pcm.data(), 2, pcm.size(), fa);
                if (fp && !mix.empty()) fwrite(mix.data(), 2, mix.size(), fp);
                static unsigned flushes;
                if (++flushes % 64 == 0) { if (fa) fflush(fa); if (fp) fflush(fp); }
            }
            // (D1: the sources go to the AX FIFOs from the threads that make them; the AX callback sums them)
        }
        if (audio && ms_since(aud_at) >= 5000) {
            char b[200];
            if (audio_ax::stats(b, sizeof b) > 0) WHBLogPrintf("[olive] AUDIO%s", b);
            static uint64_t pcj, pcb, pcf, pcm;
            static uint64_t pfg;
            WHBLogPrintf("[olive] PACE forgiven %llu ms", (unsigned long long)(g_pace_forgiven_ms - pfg));
            pfg = g_pace_forgiven_ms;
            WHBLogPrintf("[olive] APUCAP jobs %llu, bytes %llu, runs not fitting %llu, bytes read live %llu", (unsigned long long)(g_m->apu_cap_jobs - pcj),
                         (unsigned long long)(g_m->apu_cap_bytes - pcb), (unsigned long long)(g_m->apu_cap_full - pcf), (unsigned long long)(g_m->apu_cap_miss - pcm));
            pcj = g_m->apu_cap_jobs, pcb = g_m->apu_cap_bytes, pcf = g_m->apu_cap_full, pcm = g_m->apu_cap_miss;
            aud_at = OSGetSystemTime();
        }
        g_main_stage = 3;
        if (loaded && !reported && (g_hash361 || g_done)) {
            for (int w = 0; w < 1000 && g_apu_started && g_apu_tail.load() != g_apu_head.load(); w++)
                OSSleepTicks(OSMillisecondsToTicks(1));  // APU on core 0: its queued frames rendered (hash / counters final)
            WHBLogPrintf("[olive] OLIVE DONE engine=%s exit=%d vblanks=%llu instructions=%llu wall=%llu ms display hash@361 %08x apu %08x (%llu words)",
                         g_jit ? "jit" : "interp", m.exit_code, (unsigned long long)m.vblanks,
                         (unsigned long long)m.instructions, (unsigned long long)ms_since(t0), (unsigned)g_hash361,
                         (unsigned)m.apu_hash, (unsigned long long)m.apu_words);
            reported = true;
            {  // W13: pairs compiled so far go to the cache file now (the Cemu harness ends the app after RESULT)
                olive::Gx2Renderer &gx2 = *gx2_renderer();
                if (gx2.shader_cache && !gx2.shader_cache_path.empty()) {
                    gx2.shader_cache_save();
                    WHBLogPrintf("[olive] SHADERCACHE %llu new pairs saved", (unsigned long long)gx2.shader_cache_saved);
                }
            }
            {  // the stable per-run line for scripts (tools/gate-check.py): status, the checkpoint hashes, audio, draws
                __sync_synchronize();
                // STOPPED: the guest ended before every checkpoint (a bugcheck, a deadlock): not a pass (gate-check)
                std::string rl = "[olive] RESULT " + (g_bat_name.empty() ? std::string("run") : g_bat_name) +
                                 (g_ck_n < g_ck_at.size() ? " status=STOPPED" : " status=OK");
                char b[96];
                snprintf(b, sizeof b, " vblanks=%llu wall=%llu", (unsigned long long)m.vblanks, (unsigned long long)ms_since(t0));
                rl += b;
                for (unsigned i = 0; i < g_ck_n && i < g_ck_rel.size(); i++) {
                    snprintf(b, sizeof b, " v%llu=%08x", (unsigned long long)g_ck_rel[i], g_ck_val[i]);
                    rl += b;
                }
                snprintf(b, sizeof b, " audio_samples=%llu audio_nonzero=%llu draws=%llu", (unsigned long long)m.apu_words,
                         (unsigned long long)m.apu_nonzero, (unsigned long long)gx2_renderer()->draws);
                rl += b;
                {  // game frames over the run (flips, else scanout changes) and their rate over its wall time
                    const uint32_t df = m.gpu.guest_flips.load() - g_flips0, ds = m.gpu.scanout_changes.load() - g_scan0;
                    const uint64_t fr = df ? df : ds;
                    const uint64_t ms = ms_since(t0);
                    snprintf(b, sizeof b, " frames=%llu fps=%llu.%llu", (unsigned long long)fr, (unsigned long long)(fr * 1000 / (ms ? ms : 1)),
                             (unsigned long long)(fr * 10000 / (ms ? ms : 1) % 10));
                    rl += b;
                    if (g_ck_n >= 2) {  // the game fps between the last two checkpoints (a scene, without the load before it)
                        const unsigned a = g_ck_n - 2, z = g_ck_n - 1;
                        const uint64_t wf = (uint32_t)(g_ck_flips[z] - g_ck_flips[a]);
                        const uint64_t wms = OSTicksToMilliseconds(g_ck_time[z] - g_ck_time[a]);
                        snprintf(b, sizeof b, " fps_win=%llu.%llu", (unsigned long long)(wf * 1000 / (wms ? wms : 1)),
                                 (unsigned long long)(wf * 10000 / (wms ? wms : 1) % 10));
                        rl += b;
                    }
                }
                WHBLogPrintf("%s", rl.c_str());
                bat_result_to_card(rl.substr(8));  // without "[olive] "
                if (!g_bat_pending.empty()) remove(g_bat_pending.c_str());  // it ended: no crash marker
            }
            done_at = OSGetSystemTime();
        }
        if (done_at && ms_since(done_at) > 2000) {
            WHBLogPrint("CEMU_RUN_DONE");  // after 2 s of steady frames, so a harness screenshot shows the picture
            done_at = 0;
            menu_at = OSGetSystemTime();
        }
        if (g_parktest_at && m.vblanks >= g_parktest_at) {
            g_parktest_at = 0;
            static OSThread pt;
            const uint32_t ss = 64 << 10;
            void *st = memalign(16, ss);
            OSCreateThread(&pt, parktest_thread, 0, nullptr, (uint8_t *)st + ss, ss, 20,
                           g_gfx_core == 0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0 : OS_THREAD_ATTRIB_AFFINITY_CPU2);
            OSResumeThread(&pt);
            WHBLogPrintf("[olive] PARKTEST at vblank %llu on core %d", (unsigned long long)m.vblanks, g_gfx_core);
        }
        if (menu_at && !menu && ms_since(menu_at) > hold_ms() && !play && (!g_reports_pending || ms_since(menu_at) > 120000)) {
            leave_app();  // test app: the next battery run or the Wii U Menu; ProcUI then releases and exits
            menu = true;
        }
        g_main_stage = 4;
        OSSleepTicks(OSMillisecondsToTicks(16));
    }
    if (loaded && !reported) {  // left before its last checkpoint (HOME): not a crash
        WHBLogPrintf("[olive] RESULT %s status=QUIT vblanks=%llu", g_bat_name.empty() ? "run" : g_bat_name.c_str(), (unsigned long long)m.vblanks);
        bat_result_to_card("RESULT " + (g_bat_name.empty() ? std::string("run") : g_bat_name) + " status=QUIT vblanks=" + std::to_string(m.vblanks));
        if (!g_bat_pending.empty()) remove(g_bat_pending.c_str());
    }
    // ProcUI said exit: the foreground is already released, so graphics are parked (no GX2 from here on)
    g_quit = true;
    cardlog_close();
    g_main_stage = 8;
    WHBLogPrintf("[olive] exit: ProcUI says exit, emulator stage %d, graphics %s", g_emu_stage,
                 g_parked ? "parked" : g_gpu_up ? "running" : "down");
    if (loaded) {
        int ret;
        // the emulator may be waiting for the GPU lock or for a busy GPU: the GPU thread is parked (not running),
        // so neither waits
        OSJoinThread(&th, &ret);
        WHBLogPrint("[olive] exit: emulator thread joined");
        io_worker_stop();  // marker asyncread
        if (g_apu_started) {  // the render thread drains its ring, then ends
            g_apu_stop = true;
            int r;
            OSJoinThread(&g_apu_thread, &r);
            g_apu_started = false;
            WHBLogPrintf("[olive] exit: APU thread joined (%llu hand-offs waited)", (unsigned long long)g_apu_waits);
        }
        if (g_gpu_thread) {
            g_gpu_quit = true;
            g_sub_stop = true;
            m.gpu.gpu_thread_stop();
            m.gpu.split_wake();
            for (int i = 0; i < 3000 && g_gpu_up; i++) OSSleepTicks(OSMillisecondsToTicks(1));
            WHBLogPrintf("[olive] exit: GPU thread %s", g_gpu_up ? "NOT FINISHED" : "finished");
            if (g_split) {
                for (int i = 0; i < 3000 && g_parser_up; i++) OSSleepTicks(OSMillisecondsToTicks(1));
                WHBLogPrintf("[olive] exit: GPU parser %s", g_parser_up ? "NOT FINISHED" : "finished");
            }
        }
        OSJoinThread(&wd, &ret);
    }
    {  // W13: pairs compiled this run go to the cache file (no draws run any more)
        olive::Gx2Renderer &gx2 = *gx2_renderer();
        if (gx2.shader_cache && !gx2.shader_cache_path.empty()) {
            gx2.shader_cache_save();
            WHBLogPrintf("[olive] exit: shader cache, %llu new pairs saved in all", (unsigned long long)gx2.shader_cache_saved);
        }
    }
    g_spin_stop = true;
    if (g_coreutil)
        for (int c = 0; c < 3; c++) {
            int ret;
            OSJoinThread(&spin[c], &ret);
        }
    audio_ax::shutdown();
    pad_wiiu::shutdown();
    WHBLogPrint("[olive] exit: audio and pads down");
    WHBProcShutdown();
    WHBLogUdpDeinit();
    return 0;
}
