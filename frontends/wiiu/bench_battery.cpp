// Batteries (battery.cfg: runs, one per launch), the card log, content markers, checkpoints and the test report
#include "app.h"

// ---- battery: /vol/content/battery.cfg lists runs, one per launch (fresh process each, scratch/battery-apps-howto.md):
//   battery=<id>
//   run=<name> <marker> <marker> ...
// A run's markers act like content marker files. sd:/wiiu/olive/battery-<id>.txt holds the next run's number,
// written before the run starts (a run that hangs is skipped on the next launch). After a run: SYSRelaunchTitle for
// the next one, SYSLaunchMenu after the last (or always, with sd:/wiiu/olive/battery-norelaunch: Cemu harness).
std::string g_bat_id, g_bat_name;
// every RESULT line also goes to the card (battery-<id>-results.txt): a dead UDP listener loses nothing
// a profiling run's whole log also goes to the card (battery-<id>-<run>-log.txt): UDP drops lines under load
// (the sampler reports were lost in two console runs). Markers sampler / cardlog
FILE *g_cardlog;
OSMutex g_cardlog_mx;
void cardlog_handler(const char *msg)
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
    g_cardlog = fopen(("/vol/external01/wiiu/olive/battery-" + (id.empty() ? std::string("x") : id) + "-" + (run.empty() ? std::string("run") : run) + "-log.txt").c_str(), "w");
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
    if (FILE *f = fopen(("/vol/external01/wiiu/olive/battery-" + g_bat_id + "-results.txt").c_str(), "a")) {
        fputs(line.c_str(), f);
        fputc('\n', f);
        fclose(f);
    }
}
std::vector<std::string> g_bat_markers;
std::map<std::string, std::string> g_bat_keys;  // run= words with "=": presses=, reportat=, hash= (the rest are markers)
std::string g_bat_pending;  // the crash marker: written before a run, removed when it ends (RESULT CRASH if left)
int g_bat_run = -1, g_bat_n = 0;

bool marker(const char *name)
{
    for (const std::string &s : g_bat_markers)
        if (s == name) return true;
    char path[96];
    snprintf(path, sizeof path, "/vol/content/%s", name);
    return olive::Vfs::stat(path).exists;
}

void battery_setup()
{
    FILE *f = fopen("/vol/content/battery.cfg", "r");
    if (!f) return;
    std::vector<std::string> runs, names;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.compare(0, 8, "battery=") == 0) g_bat_id = s.substr(8);
        else if (s.compare(0, 4, "run=") == 0) runs.push_back(s.substr(4));
    }
    fclose(f);
    if (g_bat_id.empty() || runs.empty()) return;
    g_bat_n = (int)runs.size();
    const std::string state = "/vol/external01/wiiu/olive/battery-" + g_bat_id + ".txt";
    int next = 0;
    if (FILE *s = fopen(state.c_str(), "r")) {
        if (fscanf(s, "%d", &next) != 1) next = 0;
        fclose(s);
    }
    if (next < 0 || next >= g_bat_n) next = 0;
    g_bat_run = next;
    // a run that left its crash marker never ended: crashed or hung (as pcsx_rearmed's bench and citra's battery)
    g_bat_pending = "/vol/external01/wiiu/olive/battery-" + g_bat_id + "-pending.txt";
    if (FILE *pf = fopen(g_bat_pending.c_str(), "r")) {
        char was[128] = {};
        if (fgets(was, sizeof was, pf)) {
            for (char *e = was; *e; e++) if (*e == '\n') *e = 0;
            WHBLogPrintf("[olive] RESULT %s status=CRASH (no end: crashed or hung, skipped)", was);
            bat_result_to_card(std::string("RESULT ") + was + " status=CRASH");
        }
        fclose(pf);
    }
    if (FILE *s = fopen(state.c_str(), "w")) {  // before the run: a hang moves on to the next run
        fprintf(s, "%d\n", (next + 1) % g_bat_n);
        fflush(s);
        fsync(fileno(s));
        fclose(s);
    }
    std::string r = runs[next];
    size_t p = 0;
    while (p < r.size()) {
        size_t q = r.find(' ', p);
        if (q == std::string::npos) q = r.size();
        if (q > p) {
            const std::string w = r.substr(p, q - p);
            const size_t eq = w.find('=');
            if (g_bat_name.empty()) g_bat_name = w;
            else if (eq != std::string::npos) g_bat_keys[w.substr(0, eq)] = w.substr(eq + 1);
            else g_bat_markers.push_back(w);
        }
        p = q + 1;
    }
    WHBLogPrintf("[olive] [battery] %s run %d/%d: %s |%s", g_bat_id.c_str(), next + 1, g_bat_n, g_bat_name.c_str(),
                 r.size() > g_bat_name.size() ? r.c_str() + g_bat_name.size() : "");
    if (FILE *pf = fopen(g_bat_pending.c_str(), "w")) {
        fprintf(pf, "%s\n", g_bat_name.c_str());
        fflush(pf);
        fsync(fileno(pf));
        fclose(pf);
    }
}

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

void checkpoints(olive::Machine &mm, uint64_t vb)
{
    while (g_ck_n < g_ck_at.size() && vb >= g_ck_at[g_ck_n]) {
        g_ck_val[g_ck_n] = mm.display_hash();
        g_ck_flips[g_ck_n] = mm.gpu.guest_flips.load() ? mm.gpu.guest_flips.load() : mm.gpu.scanout_changes.load();
        g_ck_time[g_ck_n] = OSGetSystemTime();
        __sync_synchronize();
        g_ck_n = g_ck_n + 1;
    }
}

// test mode: the display hash and a thumbnail of the frame (pixels already in guest RAM)
void report_frame(olive::Machine &mm)
{
    g_hash361 = mm.display_hash();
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
