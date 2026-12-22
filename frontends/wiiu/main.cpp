// olive on the Wii U: boots the game's XBE (bundled as /vol/content/default.xbe, a game folder chosen on the SD card,
// or a battery run's game=) and runs it with the JIT (the interpreter with marker interp or if the JIT cannot start).
// main() sets up the machine and starts the threads (the thread / core map below and in app/app.h), then runs ProcUI,
// the pads and the audio dump until HOME or the end of a test run. Logs over UDP ([olive] tag).
#include <malloc.h>
#include <string.h>
#include <string>
#include "app/app.h"
#include "common/log.h"
#include "bench/bench.h"

OSMutex g_lock, g_io;
olive::GuestPad g_pad_in;
std::string g_save_dir = "/vol/external01/wiiu/olive";
bool g_pace_rebase = true;
uint64_t g_pace_forgiven_ms;  // pacing: time behind that was forgiven (PACE line)
bool g_audio_dump = false;
volatile bool g_save_req;
std::vector<int16_t> g_pcm_out, g_mix_out;
olive::Machine *g_m;
volatile bool g_quit, g_done;
volatile int g_emu_stage, g_main_stage;
volatile uint64_t g_emu_runs;
bool g_jit;
bool g_gpu_thread;
volatile bool g_want_park, g_parked, g_gpu_quit, g_gpu_up;
bool g_split;
volatile int g_gfx_stage;
int g_gfx_core = 2;

// a thread with its stack on the heap (memalign: 16-byte aligned), started at once
static void start_thread(OSThread &t, OSThreadEntryPointFn entry, uint32_t stack, int prio, OSThreadAttributes cores, const char *name)
{
    void *s = memalign(16, stack);
    OSCreateThread(&t, entry, 0, nullptr, (uint8_t *)s + stack, stack, prio, cores);
    if (name) OSSetThreadName(&t, name);
    OSResumeThread(&t);
}

// the GPU layout: the GPU on a thread of its own (default; marker nogputhread: on the emulator thread), split into a
// GX2 submitter on core 0 and a parser on core 2 (default; marker nogpusplit: one GPU thread on core 2: console
// -10.5 % and -4..5 % in the two titles' kits for the split)
static void gpu_layout(olive::Machine &m)
{
    gpu_setup(m);
    m.gpu.threaded = g_gpu_thread;
    g_split = g_gpu_thread && !marker("nogpusplit");
    if (g_split && m.gpu.hw) {
        m.gpu.split_enable(g_shadow);
        WHBLogPrintf("[olive] GPU split: submitter (GX2) on core %d, parser on core %d", 0, 2);
    } else g_split = false;
}

// the threads, one per line: name, entry, stack, priority, cores
static OSThread g_gpu_os, g_parser_os, g_emu_os, g_wdog_os;
static void start_threads()
{
    if (g_gpu_thread) {
        // the GX2 thread: core 0 with the split (the parser on core 2), else core 2 (core 0 when the codegen core is 2)
        const bool core0 = OSGetCodegenCore() == 2 || g_split;
        g_gfx_core = core0 ? 0 : 2;
        start_thread(g_gpu_os, gpu_thread, 256 << 10, 16, core0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0 : OS_THREAD_ATTRIB_AFFINITY_CPU2, "olive GPU");
        for (int i = 0; i < 2000 && !g_gpu_up; i++) OSSleepTicks(OSMillisecondsToTicks(1));
        if (g_split) start_thread(g_parser_os, parser_thread, 256 << 10, 16, OS_THREAD_ATTRIB_AFFINITY_CPU2, "olive GPU parser");
    }
    start_thread(g_emu_os, emu_thread, 1 << 20, 16, (OSThreadAttributes)(1u << OSGetCodegenCore()), "olive CPU");
    bench::threads_start();
    start_thread(g_wdog_os, watchdog_thread, 64 << 10, 20, OS_THREAD_ATTRIB_AFFINITY_CPU2, nullptr);
}

// the emulator thread first (it may wait for the GPU lock or a busy GPU: the GPU thread is parked, not running, so
// neither waits), then the workers it feeds, then the GPU threads
static void stop_threads(olive::Machine &m)
{
    int ret;
    OSJoinThread(&g_emu_os, &ret);
    WHBLogPrint("[olive] exit: emulator thread joined");
    io_worker_stop();  // marker asyncread
    apu_thread_stop();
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
    OSJoinThread(&g_wdog_os, &ret);
}

// marker audiodump: each sound device's output as it is made (48 kHz stereo s16, native byte order), before the
// Wii U playback: audio-ac97.raw (AC97 PCM out) and audio-apu.raw (the APU mix) in the save folder
static void audio_dump_write(const std::vector<int16_t> &pcm, const std::vector<int16_t> &mix)
{
    static FILE *fa, *fp;
    if (!fa) fa = fopen((g_save_dir + "/audio-ac97.raw").c_str(), "wb"), fp = fopen((g_save_dir + "/audio-apu.raw").c_str(), "wb");
    if (fa && !pcm.empty()) fwrite(pcm.data(), 2, pcm.size(), fa);
    if (fp && !mix.empty()) fwrite(mix.data(), 2, mix.size(), fp);
    static unsigned flushes;
    if (++flushes % 64 == 0) { if (fa) fflush(fa); if (fp) fflush(fp); }
}

int main(int, char **)
{
    WHBLogUdpInit();
    WHBLogCafeInit();
    // olive::log lines go to stderr by default (not captured here): the IR debugging lines (run keys funitirmax,
    // funitdump, t1dump) to the log; the rest stay off, as before
    olive::log_set_sink([](olive::LogCh, olive::LogLv, const char *line) {
        // the IR debugging lines and the code dumps (t1dump / funitdump: [t1..], [ir..], [gbytes])
        if (strncmp(line, "[funit]", 7) && strncmp(line, "[ir", 3) && strncmp(line, "[t1", 3) && strncmp(line, "[gbytes]", 8)) return;
        std::string t(line);
        if (!t.empty() && t.back() == '\n') t.pop_back();
        log_line(t.c_str());
    });
    log_line("olive start");
    bench::battery_setup();  // a battery run's markers and keys: before any marker is read
    g_gpu_thread = !marker("nogputhread");
    WHBProcInit();
    pad_wiiu::init();
    // marker noaudioout (A/B): no audio output at all (no AX, so no AX interrupt thread and no output callback on this
    // core); the emulated sound hardware still runs
    const bool audio_off = marker("noaudioout");
    // AX is initialised from a thread on core 2, so its interrupt thread and alarms leave the emulator's core (console
    // ax2: +13-17 % on tier 1 in both kit titles, identical hashes; core 0 changed a title's hashes and draws)
    const int ax_core = 2;
    int ax_ran = -1;
    const bool audio = !audio_off && audio_ax::init(ax_core, &ax_ran);
    if (audio_off) WHBLogPrint("[olive] noaudioout: no audio output (AX not started)");
    else if (!audio) WHBLogPrint("[olive] no audio (AX init failed)");
    else if (ax_core >= 0) WHBLogPrintf("[olive] AX initialised on core %d (-1: no thread, the caller's)", ax_ran);

    static olive::Machine m;  // 64 MB guest RAM: keep it off the stack
    m.log = log_line;
    m.ac97.keep_output = audio;
    m.apu.keep_output = audio;  // the APU voice mix (DirectSound titles) goes out too
    bool state_loaded;
    const bool loaded = load_game(m, state_loaded);
    bench::test_setup(m, loaded, state_loaded);
    g_m = &m;
    gpu_layout(m);
    OSInitMutex(&g_io);
    bench::counters_setup(m);
    OSInitMutex(&g_lock);
    if (loaded) start_threads();

    if (loaded) bench::main_start(m);
    const bool play = marker("play");  // content marker play: keep running after the report (quit with HOME)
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
            if (g_audio_dump) audio_dump_write(pcm, mix);
            // (the sources go to the AX FIFOs from the threads that make them; the AX callback sums them)
        }
        if (audio) bench::audio_stats(m);
        g_main_stage = 3;
        if (loaded) bench::main_tick(m, play);
        g_main_stage = 4;
        OSSleepTicks(OSMillisecondsToTicks(16));
    }
    bench::main_quit(m, loaded);
    // ProcUI said exit: the foreground is already released, so graphics are parked (no GX2 from here on)
    g_quit = true;
    g_main_stage = 8;
    WHBLogPrintf("[olive] exit: ProcUI says exit, emulator stage %d, graphics %s", g_emu_stage,
                 g_parked ? "parked" : g_gpu_up ? "running" : "down");
    if (loaded) stop_threads(m);
    shader_cache_save(true);
    bench::threads_stop();
    audio_ax::shutdown();
    pad_wiiu::shutdown();
    WHBLogPrint("[olive] exit: audio and pads down");
    WHBProcShutdown();
    WHBLogUdpDeinit();
    return 0;
}
