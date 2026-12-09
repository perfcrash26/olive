// Graphics ownership (WHBGfx / GX2): setup, present, foreground release / acquire (park), the GX2 (submitter),
// GPU parser and park-test threads
#include "app.h"
#include "video/wait_probe.h"

volatile bool g_sub_stop, g_parser_up;
olive::Nv2a g_shadow;  // the submitter's copy of the PGRAPH state
volatile uint64_t g_present_skips;  // a frame not shown: the previous swap had not flipped yet

olive::Gx2Renderer *gx2_renderer()
{
    static olive::Gx2Renderer r;
    return &r;
}

// GPU options from the content markers, set before any thread starts
void gpu_setup(olive::Machine &m)
{
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    // GX2 renderer when the content has a "gx2" file (else the software renderer)
    if (marker("gx2")) m.gpu.hw = &gx2;
    gx2.debug_clear = marker("gx2red");
    gx2.draw_reuse = !marker("nodrawreuse");  // B2a A/B
    gx2.rtt_swz = !marker("nortswz");          // B2d A/B
    gx2.small_cblk = !marker("nosmallcblk");   // T4 A/B
    gx2.tex_memo = !marker("notexmemo");       // T5 A/B
    gx2.tex_inplace = !marker("notexinplace");  // texinplace A/B
    if (!gx2.tex_inplace) WHBLogPrint("[olive] notexinplace: a rewritten texture adds a decoded copy (LRU at the budget)");
    gx2.shader_cache = !marker("noshadercache");  // W13 A/B
    if (gx2.shader_cache && m.gpu.hw == &gx2) {
        gx2.shader_cache_load(m.vfs.root + "/olive-shaders.bin");
        WHBLogPrintf("[olive] SHADERCACHE %s: %s, %llu pairs (%llu KB)", gx2.shader_cache_path.c_str(), gx2.shader_cache_state.c_str(),
                     (unsigned long long)gx2.shader_cache_entries, (unsigned long long)(gx2.shader_cache_bytes >> 10));
    }
    m.gpu.sync_each_kick = false;  // GX2 results back in guest RAM once per vertical blank (see Nv2a::sync_each_kick)
    gx2.present_debug = marker("presentdebug");
    // the time base itself (OSGetSystemTime's unit): OSGetSystemTime is a slow import call in Cemu, and the method
    // timers call this twice per GPU method
    m.gpu.prof_clock = [] { return (uint64_t)__builtin_ppc_get_timebase(); };
    m.gpu.prof_ticks_per_ms = OSMillisecondsToTicks(1);
    olive::wait_probe().clock = m.gpu.prof_clock;  // W phase 0 timings
}

// ---- graphics (WHBGfx, no SDL). One thread owns GX2: the GPU thread (core 2) in the threaded layout, the emulator
// thread (codegen core) in the one-core layout (content marker nogputhread). ProcUI's foreground release runs on the
// main thread, away from GX2, so WHBGfx's callbacks are replaced: the release callback asks the owner to park, and
// the owner shuts graphics down itself before the release completes (GX2DrawDone never returns once the foreground
// is gone), then starts them again on acquire. nullDC's and our pcsx port's console-proven layout.
void present_frame(olive::Machine &m)
{
    uint32_t swaps = 0, flips = 0;
    OSTime last_flip = 0, last_vsync = 0;
    GX2GetSwapStatus(&swaps, &flips, &last_flip, &last_vsync);
    if (flips < swaps) { g_present_skips++; return; }  // the last frame is not on screen yet: never wait here
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!m.display(fb, w, h, pitch, bpp) || bpp != 4) return;
    const uint8_t *p = m.ptr(fb, pitch * h);
    if (!p) return;
    olive::Gx2Renderer &gx2 = *gx2_renderer();
    static bool logged;
    if (!logged) {
        GX2ColorBuffer *tv = WHBGfxGetTVColourBuffer();
        WHBLogPrintf("[olive] present: frame %08x %ux%u pitch %u -> TV %ux%u", fb, w, h, pitch, tv ? tv->surface.width : 0,
                     tv ? tv->surface.height : 0);
        logged = true;
    }
    // the video overlay (XMV movies): only while the guest runs it; otherwise ov stays null and present draws the frame alone
    const olive::Nv2a::Overlay ovd = m.gpu.overlay();
    const uint8_t *ovp = ovd.active ? m.ptr(ovd.addr, ovd.pitch * (ovd.in_h + (ovd.t0 >> 3) + 1)) : nullptr;
    const olive::Nv2a::Overlay *ov = ovp ? &ovd : nullptr;
    static bool ov_logged;
    if (ov && !ov_logged) {
        WHBLogPrintf("[olive] overlay: %08x %ux%u pitch %u %s -> %u,%u %ux%u step %08x %08x key %08x keyed %d", ovd.addr, ovd.in_w,
                     ovd.in_h, ovd.pitch, ovd.uyvy ? "UYVY" : "YUY2", ovd.out_x, ovd.out_y, ovd.out_w, ovd.out_h, ovd.ds_dx,
                     ovd.dt_dy, ovd.key, (int)ovd.keyed);
        ov_logged = true;
    }
    const bool tv = gx2.present(p, w, h, pitch, WHBGfxGetTVColourBuffer(), WHBGfxGetTVContextState(), false, ov, ovp);
    if (tv) WHBGfxFinishRenderTV();
    // the GamePad: the same frame, no CPU writes in between (this thread): the TV's flush covers it
    if (gx2.present(p, w, h, pitch, WHBGfxGetDRCColourBuffer(), WHBGfxGetDRCContextState(), tv && gx2.present_once, ov, ovp))
        WHBGfxFinishRenderDRC();
    GX2SwapScanBuffers();
    GX2Flush();
    static bool on;
    if (!on) GX2SetTVEnable(TRUE), GX2SetDRCEnable(TRUE), on = true;
}

uint32_t gfx_release(void *)
{
    g_want_park = true;
    g_sub_stop = true;  // the submitter runs what is queued, then parks
    if (g_m && g_m->gpu.threaded) g_m->gpu.gpu_thread_stop();  // the pusher yields within a command word
    if (g_m) g_m->gpu.split_wake();
    for (int i = 0; i < 2000 && !g_parked && g_gpu_up; i++) OSSleepTicks(OSMillisecondsToTicks(1));
    WHBLogPrintf("[olive] foreground release: graphics %s", g_parked ? "parked" : g_gpu_up ? "NOT parked" : "not running");
    if (!g_parked && g_gpu_up && g_m) {  // where the threads are (B1 audit H1)
        char pb[200];
        g_m->gpu.split_debug(pb, sizeof pb);
        WHBLogPrintf("[olive] PARK timeout: %s, GPU thread stage %d", pb, (int)g_gfx_stage);
    }
    return 0;
}
uint32_t gfx_acquire(void *)
{
    g_want_park = false;
    g_sub_stop = false;  // here, not in the submitter: a second release between its park and its restart is kept
    return 0;
}
void gfx_callbacks()
{
    ProcUIClearCallbacks();
    ProcUIRegisterCallback(PROCUI_CALLBACK_RELEASE, gfx_release, nullptr, 200);
    ProcUIRegisterCallback(PROCUI_CALLBACK_ACQUIRE, gfx_acquire, nullptr, 50);
}

// the graphics owner's start and its check between work: true = carry on, false = quitting (graphics stay down:
// nothing may touch GX2 any more)
void gfx_start(const char *who)
{
    WHBGfxInit();
    gfx_callbacks();
    WHBLogPrintf("[olive] graphics on the %s, core %u", who, OSGetCoreId());
    g_gpu_up = true;
}
bool gfx_park_if_asked(volatile bool &quit)
{
    if (!g_want_park) return true;
    GX2DrawDone();
    WHBGfxShutdown();
    g_parked = true;
    WHBLogPrint("[olive] graphics parked");
    while (g_want_park && !quit) OSSleepTicks(OSMillisecondsToTicks(5));
    if (quit) return false;
    WHBGfxInit();
    gfx_callbacks();
    g_parked = false;
    gx2_renderer()->state_lost();
    WHBLogPrint("[olive] graphics back");
    return true;
}
void gfx_end()
{
    if (!g_parked) {  // quitting without a release first (the guest stopped): graphics down here, on their own core
        GX2DrawDone();
        WHBGfxShutdown();
        g_parked = true;
    }
    g_gpu_up = false;
}

// run key parkat=<vblank> (B1 audit T1): a foreground release and acquire mid-run through the same callbacks, from a
// thread on the GX2 core below the GX2 thread's priority (Cemu's battery relaunch never releases the foreground)
int parktest_thread(int, const char **)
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

// B1: the parser (pusher, methods) without GX2; it waits out a park (the submitter parks GX2)
// run key gsample=parser: the GPU-side sampler on the parser (core 2, push-buffer parsing) instead of the GX2 thread
static bool gsample_parser()
{
    auto it = g_bat_keys.find("gsample");
    return it != g_bat_keys.end() && it->second == "parser";
}

int parser_thread(int, const char **)
{
    olive::Machine &m = *g_m;
    if (marker("sampler") && gsample_parser()) gsampler_start();
    g_parser_up = true;
    while (!g_gpu_quit) {
        m.gpu.gpu_thread_loop();
        m.gpu.split_wake();  // the submitter may stop or park now
        while ((g_want_park || g_parked) && !g_gpu_quit) OSSleepTicks(OSMillisecondsToTicks(5));
    }
    g_parser_up = false;
    return 0;
}

int gpu_thread(int, const char **)
{
    olive::Machine &m = *g_m;
    gfx_start("GPU thread");
    if (marker("sampler") && !(g_split && gsample_parser())) gsampler_start();
    m.gpu.on_gpu_vblank = [] {
        checkpoints(*g_m, g_m->gpu.gpu_vblank_no);
        if (!g_hash361 && g_m->gpu.gpu_vblank_no >= g_report_at) report_frame(*g_m);
        present_frame(*g_m);
    };
    if (g_split) {
        while (!g_gpu_quit) {
            g_gfx_stage = 1;
            m.gpu.split_submit_loop(g_sub_stop);
            WHBLogPrintf("[olive] submitter stopped (%llu GX2 records dropped)", (unsigned long long)g_shadow.split_dropped);
            g_gfx_stage = 2;
            if (g_gpu_quit || !gfx_park_if_asked(g_gpu_quit)) break;
            g_gfx_stage = 1;
        }
    } else
    while (!g_gpu_quit) {
        m.gpu.gpu_thread_loop();
        if (g_gpu_quit || !gfx_park_if_asked(g_gpu_quit)) break;
    }
    gfx_end();
    return 0;
}
