// Batteries (battery.cfg: runs, one per launch), the card log, hash checkpoints and the test report (OLIVE DONE,
// RESULT and THUMB lines: tools/gate-check.py parses RESULT, so its format must not change)
#include "bench/internal.h"
#include "bench/run_end.h"

// ---- battery: /vol/content/battery.cfg lists runs, one per launch (fresh process each, scratch/battery-apps-howto.md):
//   battery=<id>
//   run=<name> <marker> <marker> ...
// A run's markers act like content marker files. sd:/wiiu/olive/<id>.nxt holds the next run's number,
// written before the run starts (a run that hangs is skipped on the next launch). After a run: SYSRelaunchTitle for
// the next one, SYSLaunchMenu after the last (or always, with sd:/wiiu/olive/battery-norelaunch: Cemu harness).
std::string g_bat_id, g_bat_name;
// every RESULT line also goes to the card (<id>.res; short distinct names: FAT 8.3 aliases): a dead UDP listener loses nothing
// a profiling run's whole log also goes to the card (<id>-<run>.log): UDP drops lines under load
// (the sampler reports were lost in two console runs). Markers sampler / cardlog
static FILE *g_cardlog;
static OSMutex g_cardlog_mx;
static void cardlog_handler(const char *msg)
{
    if (!g_cardlog) return;
    OSLockMutex(&g_cardlog_mx);
    if (g_cardlog) {
        fputs(msg, g_cardlog);
        const size_t n = strlen(msg);
        if (!n || msg[n - 1] != '\n') fputc('\n', g_cardlog);
    }
    OSUnlockMutex(&g_cardlog_mx);
}
void cardlog_open(const std::string &id, const std::string &run)
{
    OSInitMutex(&g_cardlog_mx);
    g_cardlog = fopen(("/vol/external01/wiiu/olive/" + (id.empty() ? std::string("x") : id) + "-" + (run.empty() ? std::string("run") : run) + ".log").c_str(), "w");
    if (g_cardlog) WHBAddLogHandler(cardlog_handler);
}
void cardlog_close()
{
    if (!g_cardlog) return;
    WHBRemoveLogHandler(cardlog_handler);
    OSLockMutex(&g_cardlog_mx);
    fclose(g_cardlog);
    g_cardlog = nullptr;
    OSUnlockMutex(&g_cardlog_mx);
}
void bat_result_to_card(const std::string &line)
{
    if (g_bat_id.empty()) return;
    if (FILE *f = fopen(("/vol/external01/wiiu/olive/" + g_bat_id + ".res").c_str(), "a")) {
        fputs(line.c_str(), f);
        fputc('\n', f);
        fclose(f);
    }
}
std::string g_bat_pending;  // the crash marker: written before a run, removed when it ends (RESULT CRASH if left)
int g_bat_run = -1, g_bat_n = 0;

// a small file written before the run goes on (a crash must not lose it)
static void write_synced(const std::string &path, const std::string &text)
{
    if (FILE *f = fopen(path.c_str(), "w")) {
        fputs(text.c_str(), f);
        fflush(f);
        fsync(fileno(f));
        fclose(f);
    }
}

void bench::battery_setup()
{
    FILE *f = fopen("/vol/content/battery.cfg", "r");
    if (!f) return;
    std::vector<std::string> runs;
    // whole lines however long (a 512-byte buffer cut om2's u12s run after its address lists: no sampler, no card log)
    std::string s;
    for (int c; (c = fgetc(f)) != EOF || !s.empty();) {
        if (c != EOF && c != '\n') { s += (char)c; continue; }
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.compare(0, 8, "battery=") == 0) g_bat_id = s.substr(8);
        else if (s.compare(0, 4, "run=") == 0) runs.push_back(s.substr(4));
        s.clear();
        if (c == EOF) break;
    }
    fclose(f);
    if (g_bat_id.empty() || runs.empty()) return;
    g_bat_n = (int)runs.size();
    const std::string state = "/vol/external01/wiiu/olive/" + g_bat_id + ".nxt";
    int next = 0;
    if (FILE *s = fopen(state.c_str(), "r")) {
        if (fscanf(s, "%d", &next) != 1) next = 0;
        fclose(s);
    }
    if (next < 0 || next >= g_bat_n) next = 0;
    g_bat_run = next;
    // a run that left its crash marker never ended: crashed or hung (as pcsx_rearmed's bench and citra's battery)
    g_bat_pending = "/vol/external01/wiiu/olive/" + g_bat_id + ".pnd";
    if (FILE *pf = fopen(g_bat_pending.c_str(), "r")) {
        char was[128] = {};
        if (fgets(was, sizeof was, pf)) {
            for (char *e = was; *e; e++) if (*e == '\n') *e = 0;
            WHBLogPrintf("[olive] RESULT %s status=CRASH (no end: crashed or hung, skipped)", was);
            bat_result_to_card(std::string("RESULT ") + was + " status=CRASH");
        }
        fclose(pf);
    }
    write_synced(state, std::to_string((next + 1) % g_bat_n) + "\n");  // before the run: a hang moves on to the next run
    const std::string &r = runs[next];
    g_bat_name = config_add_run(r);
    WHBLogPrintf("[olive] [battery] %s run %d/%d: %s |%s", g_bat_id.c_str(), next + 1, g_bat_n, g_bat_name.c_str(),
                 r.size() > g_bat_name.size() ? r.c_str() + g_bat_name.size() : "");
    write_synced(g_bat_pending, g_bat_name + "\n");
}

bool bench::in_battery() { return g_bat_run >= 0; }
bool battery_more() { return g_bat_run >= 0 && g_bat_run + 1 < g_bat_n; }

// end of a test run: the next battery run, else the Wii U Menu. ProcUI then releases the foreground and exits.
void leave_app()
{
    if (battery_more() && !olive::Vfs::stat("/vol/external01/wiiu/olive/battery-norelaunch").exists) {
        WHBLogPrintf("[olive] [battery] %s relaunching for run %d/%d", g_bat_id.c_str(), g_bat_run + 2, g_bat_n);
        SYSRelaunchTitle(0, nullptr);
    } else {
        if (g_bat_run >= 0) WHBLogPrintf("[olive] [battery] %s run %d/%d was the last here: Wii U Menu", g_bat_id.c_str(), g_bat_run + 1, g_bat_n);
        SYSLaunchMenu();
    }
}

// the hold after the result before leaving: 28 s at the end (UDP lines and a look at the picture), 3 s between runs
uint64_t hold_ms() { return battery_more() ? 3000 : 28000; }

// ---- the test report: the display hash at the report vblank (OLIVE DONE) and at hash checkpoints (RESULT)
volatile uint32_t g_report_hash;
uint64_t g_report_at = 361;  // vblank of the test-mode report (361 frames after a loaded state)
volatile bool g_reports_pending;
// hash checkpoints (absolute vblanks; the last is the report vblank): the display hash at each, for the RESULT line
static olive::runend::Checkpoints g_ck;  // (bench/run_end.h)
static uint64_t g_main_t0;
static uint32_t g_ck_val[16], g_ck_flips[16];  // display hash and the game-frame counter at each checkpoint
static uint64_t g_ck_time[16];                  // and the time (fps_win: the game fps between the last two)
static volatile unsigned g_ck_n;

// the report vblank: 361 after a loaded state, or the run key reportat / content file reportat.txt (counted like the
// state's: from boot, or after the state); run key hash=a,b,c: display hashes at those vblanks (the last ends the run)
void bench::test_setup(olive::Machine &m, bool loaded, bool state_loaded)
{
    if (state_loaded) g_report_at = m.vblanks + 361;
    // Q5: the colour surface of the guest's 120th finished frame after the load (deterministic, unlike the screen at
    // the report vblank: which frame is up then depends on how far the GPU thread got)
    if (state_loaded) m.gpu.hash_flip = m.gpu.guest_flips.load() + 120;
    // D1d, marker flipshot: that frame's colour surface also goes to the card (<id>-<run>.frm; tools/frame-compare.py)
    if (state_loaded && marker("flipshot")) m.gpu.flip_shot_on = true;
    std::vector<uint8_t> ra;
    const uint64_t base = marker("loadstate") ? m.vblanks : 0;
    if (loaded && g_run_keys.count("reportat")) {  // a battery run's own report vblank
        if (const uint64_t at = strtoull(g_run_keys["reportat"].c_str(), nullptr, 10)) g_report_at = base + at;
    } else if (loaded && olive::read_file("/vol/content/reportat.txt", ra) && !ra.empty()) {
        ra.push_back(0);
        const uint64_t at = strtoull((const char *)ra.data(), nullptr, 10);
        if (at) g_report_at = base + at;
    }
    if (g_run_keys.count("hash")) {
        const std::string &hs = g_run_keys["hash"];
        g_ck.rel = olive::runend::parse_hash(hs);
        if (!g_ck.rel.empty()) g_report_at = base + g_ck.rel.back();
    }
    if (g_ck.rel.empty()) g_ck.rel.push_back(g_report_at - base);
    g_ck.set(base, std::vector<uint64_t>(g_ck.rel));
    if (g_run_keys.count("walls")) g_ck.wall_ms = strtoull(g_run_keys["walls"].c_str(), nullptr, 10) * 1000u;
    if (loaded) script_load("/vol/content/" + (g_run_keys.count("presses") ? g_run_keys["presses"] : std::string("presses.txt")));
}

static void checkpoints(olive::Machine &mm, uint64_t vb)
{
    while (g_ck_n < g_ck.at.size() && vb >= g_ck.at[g_ck_n]) {
        g_ck_val[g_ck_n] = mm.display_hash();
        g_ck_flips[g_ck_n] = mm.gpu.guest_flips.load() ? mm.gpu.guest_flips.load() : mm.gpu.scanout_changes.load();
        g_ck_time[g_ck_n] = OSGetSystemTime();
        __sync_synchronize();
        g_ck_n = g_ck_n + 1;
    }
}

// test mode: the display hash and a thumbnail of the frame (pixels already in guest RAM)
static void report_frame(olive::Machine &mm)
{
    g_report_hash = mm.display_hash();
    // a 16x12 thumbnail (block averages, RRGGBB) of the frame: compare GX2 with the software renderer
    // (tools/thumb-compare.py) without bringing a screenshot back from the console
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (mm.display(fb, w, h, pitch, bpp) && bpp == 4) {
        const uint8_t *p = mm.ptr(fb, pitch * h);
        for (unsigned by = 0; p && by < 12; by++) {
            char line[16 * 7 + 1];
            for (unsigned bx = 0; bx < 16; bx++) {
                unsigned sum[3] = {};
                unsigned x0 = bx * w / 16, x1 = (bx + 1) * w / 16, y0 = by * h / 12, y1 = (by + 1) * h / 12;
                for (unsigned y = y0; y < y1; y++)
                    for (unsigned x = x0; x < x1; x++)
                        for (int c = 0; c < 3; c++) sum[c] += p[y * pitch + x * 4 + 2 - c];  // B,G,R -> R,G,B
                unsigned n = (x1 - x0) * (y1 - y0);
                snprintf(line + bx * 7, 8, "%02x%02x%02x ", sum[0] / n, sum[1] / n, sum[2] / n);
            }
            WHBLogPrintf("[olive] THUMB %02u %s", by, line);
        }
    }
}


// at every vertical blank, on the thread that presents (before the present)
void bench::frame(olive::Machine &m, uint64_t vb)
{
    // run key walls=<seconds>: the run ends that long after the main loop started (wall time), with a last display
    // hash at this vblank; checkpoints not reached by then are dropped (the RESULT line's vblanks= shows how far it got)
    if (g_main_t0 && g_ck.wall_end(vb, ms_since(g_main_t0), g_ck_n)) g_report_at = vb;
    checkpoints(m, vb);
    if (!g_report_hash && vb >= g_report_at) report_frame(m);
}

// ---- the main loop's part: the report once the run reached its report vblank (or the guest stopped), then
// CEMU_RUN_DONE, the hold, and leaving the app
static uint32_t g_flips0, g_scan0;  // the game-frame counters when the main loop's clock started (RESULT frames=)
static uint64_t g_done_at, g_menu_at;
static bool g_reported, g_left;

void bench::main_start(olive::Machine &m)
{
    g_main_t0 = OSGetSystemTime();
    g_flips0 = m.gpu.guest_flips.load(), g_scan0 = m.gpu.scanout_changes.load();
}

// the stable per-run line for scripts (tools/gate-check.py): status, the checkpoint hashes, audio, draws, frames
static std::string result_line(olive::Machine &m)
{
    __sync_synchronize();
    // STOPPED: the guest ended before every checkpoint (a bugcheck, a deadlock): not a pass (gate-check)
    std::string rl = "[olive] RESULT " + (g_bat_name.empty() ? std::string("run") : g_bat_name) +
                     (g_ck_n < g_ck.at.size() ? " status=STOPPED" : " status=OK");
    char b[96];
    snprintf(b, sizeof b, " vblanks=%llu wall=%llu", (unsigned long long)m.vblanks, (unsigned long long)ms_since(g_main_t0));
    rl += b;
    for (unsigned i = 0; i < g_ck_n && i < g_ck.rel.size(); i++) {
        snprintf(b, sizeof b, " v%llu=%08x", (unsigned long long)g_ck.rel[i], g_ck_val[i]);
        rl += b;
    }
    snprintf(b, sizeof b, " audio_samples=%llu audio_nonzero=%llu draws=%llu", (unsigned long long)m.apu.words,
             (unsigned long long)m.apu.nonzero, (unsigned long long)gx2_renderer()->draws);
    rl += b;
    // game frames over the run (flips, else scanout changes) and their rate over its wall time
    const uint32_t df = m.gpu.guest_flips.load() - g_flips0, ds = m.gpu.scanout_changes.load() - g_scan0;
    const uint64_t fr = df ? df : ds;
    const uint64_t ms = ms_since(g_main_t0);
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
    return rl;
}

static void report_run(olive::Machine &m)
{
    apu_thread_drain();  // APU on core 0: its queued frames rendered (hash / counters final)
    WHBLogPrintf("[olive] OLIVE DONE engine=%s exit=%d vblanks=%llu instructions=%llu wall=%llu ms display hash@361 %08x apu %08x (%llu words) flip hash@120 %08x",
                 g_jit ? "jit" : "interp", m.exit_code, (unsigned long long)m.vblanks,
                 (unsigned long long)m.instructions, (unsigned long long)ms_since(g_main_t0), (unsigned)g_report_hash,
                 (unsigned)m.apu.hash, (unsigned long long)m.apu.words, (unsigned)m.gpu.flip_hash.load());
    if (m.gpu.flip_shot.taken()) {  // marker flipshot (D1d)
        const std::string path = "/vol/external01/wiiu/olive/" + (g_bat_id.empty() ? std::string("x") : g_bat_id) + "-" +
                                 (g_bat_name.empty() ? std::string("run") : g_bat_name) + ".frm";
        WHBLogPrintf("[olive] FLIPSHOT %s %s", path.c_str(), olive::write_frame_shot(path.c_str(), m.gpu.flip_shot) ? "written" : "NOT written");
    }
    shader_cache_save(false);  // the Cemu harness ends the app after RESULT
    const std::string rl = result_line(m);
    WHBLogPrintf("%s", rl.c_str());
    bat_result_to_card(rl.substr(8));  // without "[olive] "
    if (!g_bat_pending.empty()) remove(g_bat_pending.c_str());  // it ended: no crash marker
}

void bench::main_tick(olive::Machine &m, bool play)
{
    if (!g_reported && (g_report_hash || g_done)) {
        report_run(m);
        g_reported = true;
        g_done_at = OSGetSystemTime();
    }
    if (g_done_at && ms_since(g_done_at) > 2000) {
        WHBLogPrint("CEMU_RUN_DONE");  // after 2 s of steady frames, so a harness screenshot shows the picture
        g_done_at = 0;
        g_menu_at = OSGetSystemTime();
    }
    if (g_parktest_at && m.vblanks >= g_parktest_at) parktest_start(m);
    if (g_menu_at && !g_left && ms_since(g_menu_at) > hold_ms() && !play && (!g_reports_pending || ms_since(g_menu_at) > 120000)) {
        leave_app();  // test app: the next battery run or the Wii U Menu; ProcUI then releases and exits
        g_left = true;
    }
}

void bench::main_quit(olive::Machine &m, bool loaded)
{
    if (loaded && !g_reported) {  // left before its last checkpoint (HOME): not a crash
        WHBLogPrintf("[olive] RESULT %s status=QUIT vblanks=%llu", g_bat_name.empty() ? "run" : g_bat_name.c_str(), (unsigned long long)m.vblanks);
        bat_result_to_card("RESULT " + (g_bat_name.empty() ? std::string("run") : g_bat_name) + " status=QUIT vblanks=" + std::to_string(m.vblanks));
        if (!g_bat_pending.empty()) remove(g_bat_pending.c_str());
    }
    cardlog_close();
}
