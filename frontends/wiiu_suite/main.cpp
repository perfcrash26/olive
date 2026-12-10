// Wii U gate suite: runs every gate in /vol/content/gates.txt back to back (test/gate.h), first with the JIT, then
// with the interpreter, plus the Wii U-only gates in gates-wiiu.txt (GX2 renderer, JIT pass only). Logs one GATE
// line per gate and engine over UDP ([olive] tag), then "SUITE p/n passed". The gates run on a thread on the codegen
// core (JIT code may only run there); the main thread shows the running gate's framebuffer (WHBGfx, no SDL).
//
// Checkpoints: sd:/wiiu/olivesuite/progress.txt gets "BEGIN engine gate" before and "RESULT engine gate ..." after
// each gate (flushed and synced). A relaunch skips every gate with a result; a gate that began but has no result
// (the console froze or was powered off) is recorded as HUNG and skipped. When the suite completes, the file becomes
// results.txt (the full log of that suite, all launches) and the next launch starts over. HOME quits after the
// running gate's current slice; that gate runs again on the next launch.
//
// Writable work folder: sd:/wiiu/olivesuite/work (wiped per gate). Returns to the Wii U Menu 30 s after the summary.
#include <coreinit/codegen.h>
#include <coreinit/core.h>
#include <coreinit/mutex.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <sysapp/launch.h>
#include <unistd.h>
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>
#include <whb/gfx.h>
#include <whb/proc.h>
#include <gx2/draw.h>
#include <gx2/event.h>
#include <gx2/display.h>
#include <gx2/state.h>
#include <gx2/swap.h>
#include <proc_ui/procui.h>

#include <malloc.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "jit/jit.h"
#include "test/gate.h"
#include "machine/machine.h"
#include "host/gx2/gx2_renderer.h"

static void guest_log(const char *) {}
static uint64_t ms_since(uint64_t t) { return OSTicksToMilliseconds(OSGetSystemTime() - t); }

static const char *const kDir = "/vol/external01/wiiu/olivesuite";
static const std::string kProgress = std::string(kDir) + "/progress.txt", kResults = std::string(kDir) + "/results.txt";

// shared between the gate thread and the display
static OSMutex g_lock;
static olive::GateRun *g_run;  // running gate (under g_lock)
static volatile bool g_finished, g_quit;

// ---------------------------------------------------------------- checkpoint file
static void cp_append(const std::string &line)
{
    FILE *f = fopen(kProgress.c_str(), "a");
    if (!f) return;
    fputs(line.c_str(), f);
    fputc('\n', f);
    fflush(f);
    fsync(fileno(f));
    fclose(f);
}

struct Saved {
    std::map<std::string, std::string> results;  // "engine gate" -> result text (PASS ... / FAIL ... / HUNG ...)
};

static Saved cp_load()
{
    Saved s;
    std::vector<uint8_t> txt;
    if (!olive::read_file(kProgress, txt)) return s;
    std::string all(txt.begin(), txt.end()), open;  // open: the last BEGIN without a RESULT or QUIT
    std::vector<std::string> hung;
    size_t a = 0;
    while (a < all.size()) {
        size_t b = all.find('\n', a);
        if (b == std::string::npos) b = all.size();
        std::string l = all.substr(a, b - a);
        a = b + 1;
        auto key_of = [&](size_t from, std::string &rest) {
            size_t s1 = l.find(' ', from), s2 = s1 == std::string::npos ? s1 : l.find(' ', s1 + 1);
            if (s1 == std::string::npos) return std::string();
            rest = s2 == std::string::npos ? "" : l.substr(s2 + 1);
            return l.substr(from, s2 == std::string::npos ? std::string::npos : s2 - from);
        };
        std::string rest, k;
        if (l.compare(0, 6, "BEGIN ") == 0) {
            k = key_of(6, rest);
            if (!open.empty()) hung.push_back(open);
            open = k;
        } else if (l.compare(0, 7, "RESULT ") == 0) {
            k = key_of(7, rest);
            s.results[k] = rest;
            if (k == open) open.clear();
        } else if (l.compare(0, 5, "QUIT ") == 0) {
            k = key_of(5, rest);
            if (k == open) open.clear();
        }
    }
    if (!open.empty()) hung.push_back(open);
    for (auto &k : hung)
        if (!s.results.count(k)) {
            std::string r = "HUNG  no result: the console froze or was powered off during this gate";
            s.results[k] = r;
            cp_append("RESULT " + k + " " + r);
        }
    return s;
}

// ---------------------------------------------------------------- GX2 gates
static olive::Gx2Renderer *g_gx2;  // the running gx2 gate's renderer (one per machine: it caches guest addresses)

static void gate_setup(olive::Machine &m, const olive::Gate &g)
{
    if (g.get("renderer") != "gx2") return;
    g_gx2 = new olive::Gx2Renderer();
    g_gx2->debug_clear = g.get("gx2red") == "1";
    g_gx2->debug_solid = g.get("gx2solid") == "1";
    g_gx2->debug_notests = g.get("gx2nz") == "1";
    g_gx2->debug_noswap = g.get("gx2noswap") == "1";
    g_gx2->debug_nodepth = g.get("gx2nodepth") == "1";
    m.gpu.hw = g_gx2;
}

// what the guest frame holds: percent black / red / blue / other pixels (no percent signs: OSReport formats), and the centre pixel (B,G,R,A bytes in RAM)
static std::string frame_diag(olive::Machine &m)
{
    if (m.gpu.hw && m.gpu.hw->pending()) m.gpu.hw->sync();
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!m.display(fb, w, h, pitch, bpp) || bpp != 4) return "no 32-bit display";
    const uint8_t *p = m.ptr(fb, pitch * h);
    if (!p) return "framebuffer not in RAM";
    unsigned black = 0, red = 0, blue = 0, other = 0;
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            const uint8_t *q = p + y * pitch + x * 4;
            if (!q[0] && !q[1] && !q[2]) black++;
            else if (q[2] > 200 && q[1] < 60 && q[0] < 60) red++;
            else if (q[0] > 200 && q[1] < 60 && q[2] < 60) blue++;
            else other++;
        }
    const uint8_t *c = p + (h / 2) * pitch + (w / 2) * 4;
    char dfb[32];
    snprintf(dfb, sizeof dfb, "%08x/%u/%u", fb & 0x03FFFFFF, pitch, h);
    const double n = (double)w * h / 100.0;
    char b[200];
    snprintf(b, sizeof b, "%ux%u percent black %.1f red %.1f blue %.1f other %.1f, centre RGB %02x%02x%02x, %llu GPU draws",
             w, h, black / n, red / n, blue / n, other / n, c[2], c[1], c[0], (unsigned long long)(g_gx2 ? g_gx2->draws : 0));
    return std::string(b) + (g_gx2 && !g_gx2->info.empty() ? "; " + g_gx2->info : "") +
           (g_gx2 && !g_gx2->first_vertices.empty() ? "; first triangle " + g_gx2->first_vertices : "") +
           (g_gx2 ? "; display " + std::string(dfb) + " targets " + g_gx2->targets_desc() : "");
}

// ---------------------------------------------------------------- gate thread
static int gate_thread(int, const char **)
{
    const std::string content = "/vol/content", work = std::string(kDir) + "/work";
    olive::Vfs::mkdirs(work);
    std::vector<olive::Gate> gates, wiiu_gates;
    for (int i = 0; i < 2; i++) {
        std::vector<uint8_t> txt;
        std::string err, name = i ? "/gates-wiiu.txt" : "/gates.txt";
        if (!olive::read_file(content + name, txt)) {
            if (!i) WHBLogPrint("[olive] no gates.txt");
        } else if (!olive::parse_gates(std::string(txt.begin(), txt.end()), i ? wiiu_gates : gates, err)) {
            WHBLogPrintf("[olive] %s: %s", name.c_str(), err.c_str());
        }
    }
    // engines: /vol/content/engines.txt (e.g. "jit"), default both
    std::vector<std::string> engines = {"jit", "interp"};
    {
        std::vector<uint8_t> e;
        if (olive::read_file(content + "/engines.txt", e)) {
            engines.clear();
            std::string w;
            for (uint8_t ch : e) {
                if (ch > ' ') w += (char)ch;
                else if (!w.empty()) { engines.push_back(w); w.clear(); }
            }
            if (!w.empty()) engines.push_back(w);
        }
    }
    // the run order: each engine's gates; the GX2 gates after the JIT's (they need the JIT's core and GX2)
    std::vector<std::pair<std::string, const olive::Gate *>> order;
    for (const std::string &eng : engines) {
        for (auto &g : gates) order.push_back({eng, &g});
        if (eng == "jit")
            for (auto &g : wiiu_gates) order.push_back({eng, &g});
    }
    Saved saved = cp_load();
    unsigned resumed = 0;
    for (auto &o : order) resumed += saved.results.count(o.first + " " + o.second->name);
    WHBLogPrintf("[olive] %u gates (%u Wii U), %u runs, gate thread on core %u (codegen core %u)", (unsigned)gates.size(),
                 (unsigned)wiiu_gates.size(), (unsigned)order.size(), OSGetCoreId(), OSGetCodegenCore());
    if (resumed) WHBLogPrintf("[olive] RESUME: %u of %u runs already have a result (%s), skipping them", resumed,
                              (unsigned)order.size(), kProgress.c_str());
    else cp_append("SUITE START " + std::to_string(order.size()) + " runs");
    olive::GateRun::setup = gate_setup;
    if (olive::Vfs::stat(content + "/shots").exists) {  // diagnostics: hash gates save a PPM of the hashed frame
        olive::GateRun::shot_dir = std::string(kDir) + "/shots";
        olive::Vfs::mkdirs(olive::GateRun::shot_dir);
    }

    unsigned passed = 0, total = 0;
    std::vector<std::string> failed;
    uint64_t t_suite = OSGetSystemTime();
    std::string last_engine;
    for (auto &o : order) {
        if (g_quit) break;
        const std::string &eng = o.first;
        const olive::Gate &g = *o.second;
        const std::string key = eng + " " + g.name;
        if (eng != last_engine) {
            if (!last_engine.empty()) WHBLogPrintf("[olive] ENGINE %s done", last_engine.c_str());
            last_engine = eng;
        }
        auto sv = saved.results.find(key);
        if (sv != saved.results.end()) {  // from an earlier launch
            bool ok = sv->second.compare(0, 4, "PASS") == 0;
            passed += ok;
            total++;
            if (!ok) failed.push_back(key);
            WHBLogPrintf("[olive] GATE %-6s %-20s (saved) %s", eng.c_str(), g.name.c_str(), sv->second.c_str());
            continue;
        }
        cp_append("BEGIN " + key);
        uint64_t t_gate = OSGetSystemTime();
        OSLockMutex(&g_lock);
        g_run = new olive::GateRun(g, content, work, guest_log, eng);
        OSUnlockMutex(&g_lock);
        bool quit = false;
        for (;;) {
            OSLockMutex(&g_lock);
            bool done = g_run->step(2000000);
            OSUnlockMutex(&g_lock);
            if (done) break;
            if (g_quit) { quit = true; break; }
            OSYieldThread();
        }
        if (quit) {
            cp_append("QUIT " + key);
            WHBLogPrintf("[olive] HOME: stopped during %s; it runs again on the next launch", key.c_str());
        } else {
            char ms[32];
            snprintf(ms, sizeof ms, "  [%llu ms]", (unsigned long long)ms_since(t_gate));
            std::string res = std::string(g_run->pass ? "PASS" : "FAIL") + "  " + g_run->detail + ms;
            WHBLogPrintf("[olive] GATE %-6s %-20s %s", eng.c_str(), g.name.c_str(), res.c_str());
            if (!g_run->pass) {
                const auto &l = g_run->lines();
                for (size_t i = l.size() > 15 ? l.size() - 15 : 0; i < l.size(); i++) {
                    WHBLogPrintf("[olive]   | %s", l[i].c_str());
                    cp_append("  | " + l[i]);
                }
            }
            if (g.get("renderer") == "gx2" && g_run->machine()) {
                std::string d = frame_diag(*g_run->machine());
                WHBLogPrintf("[olive] GX2DIAG %-20s %s", g.name.c_str(), d.c_str());
                cp_append("GX2DIAG " + g.name + " " + d);
            }
            cp_append("RESULT " + key + " " + res);
            passed += g_run->pass;
            total++;
            if (!g_run->pass) failed.push_back(key);
        }
        OSLockMutex(&g_lock);
        if (g_run->machine()) g_run->machine()->gpu.hw = nullptr;
        delete g_run;
        g_run = nullptr;
        if (g_gx2) GX2DrawDone();  // queued draws may still read its textures (the destructor makes no GX2 calls)
        delete g_gx2;
        g_gx2 = nullptr;
        OSUnlockMutex(&g_lock);
    }
    if (!g_quit) {
        if (!last_engine.empty()) WHBLogPrintf("[olive] ENGINE %s done", last_engine.c_str());
        std::string fl;
        for (auto &f : failed) fl += (fl.empty() ? "" : ", ") + f;
        char b[200];
        snprintf(b, sizeof b, "SUITE %u/%u passed (%llu ms this launch)%s", passed, total,
                 (unsigned long long)ms_since(t_suite), resumed ? ", resumed" : "");
        WHBLogPrintf("[olive] %s%s%s", b, fl.empty() ? "" : "; failed: ", fl.c_str());
        cp_append(std::string(b) + (fl.empty() ? "" : "; failed: ") + fl);
        ::remove(kResults.c_str());
        ::rename(kProgress.c_str(), kResults.c_str());  // the next launch starts a new suite
    }
    g_finished = true;
    return 0;
}

// HOME / exit: ProcUI's foreground release runs on the main thread. The gates stop after their current slice (the
// running gate runs again on the next launch) and graphics go down before the release completes: GX2DrawDone never
// returns once the foreground is gone. Coming back from the HOME Menu returns to the Wii U Menu.
static volatile bool g_gfx_down, g_back;
static uint32_t suite_release(void *)
{
    g_quit = true;
    for (int i = 0; i < 5000 && !g_finished; i++) OSSleepTicks(OSMillisecondsToTicks(1));
    GX2DrawDone();
    WHBGfxShutdown();
    g_gfx_down = true;
    WHBLogPrintf("[olive] foreground release: gates %s, graphics down", g_finished ? "stopped" : "STILL RUNNING");
    return 0;
}
static uint32_t suite_acquire(void *)
{
    g_back = true;
    return 0;
}

int main(int, char **)
{
    WHBLogUdpInit();
    WHBLogCafeInit();
    WHBLogPrint("[olive] olivesuite start");
    olive::Vfs::mkdirs(kDir);
    WHBProcInit();
    WHBGfxInit();  // on this core (the codegen core's main thread), like the GX2 gates' renderers on the gate thread
    ProcUIClearCallbacks();
    ProcUIRegisterCallback(PROCUI_CALLBACK_RELEASE, suite_release, nullptr, 200);
    ProcUIRegisterCallback(PROCUI_CALLBACK_ACQUIRE, suite_acquire, nullptr, 50);
    static olive::Gx2Renderer show;  // only presents the running gate's framebuffer (its own GX2 state)

    OSInitMutex(&g_lock);
    // the gate thread lives on the codegen core: generated code only runs there (and the RW/RX switch only works
    // there); a thread has to be created with that affinity, moving one does not work on hardware
    static OSThread th;
    const uint32_t stack_size = 1 << 20;
    void *stack = memalign(16, stack_size);
    OSCreateThread(&th, gate_thread, 0, nullptr, (uint8_t *)stack + stack_size, stack_size, 16,
                   (OSThreadAttributes)(1u << OSGetCodegenCore()));
    OSResumeThread(&th);

    uint64_t done_at = 0, menu_at = 0;
    bool menu = false, on = false;
    while (WHBProcIsRunning()) {
        if (g_back && !menu) {
            SYSLaunchMenu();  // back from the HOME Menu after a stop: the suite continues on the next launch
            menu = true;
        }
        if (!g_gfx_down) {
            // the running gate's framebuffer (a GX2 gate's GPU-drawn pixels show once its renderer syncs them back);
            // never interleaved with a gate slice: both draw with GX2 on this core
            OSLockMutex(&g_lock);
            uint32_t swaps = 0, flips = 0;
            OSTime lf = 0, lv = 0;
            GX2GetSwapStatus(&swaps, &flips, &lf, &lv);
            olive::Machine *m = g_run ? g_run->machine() : nullptr;
            uint32_t fb;
            unsigned w, h, pitch, bpp;
            const uint8_t *p = m && flips >= swaps && m->display(fb, w, h, pitch, bpp) && bpp == 4 ? m->ptr(fb, pitch * h) : nullptr;
            if (p) {
                if (show.present(p, w, h, pitch, WHBGfxGetTVColourBuffer(), WHBGfxGetTVContextState())) WHBGfxFinishRenderTV();
                if (show.present(p, w, h, pitch, WHBGfxGetDRCColourBuffer(), WHBGfxGetDRCContextState())) WHBGfxFinishRenderDRC();
                GX2SwapScanBuffers();
                GX2Flush();
                if (!on) GX2SetTVEnable(TRUE), GX2SetDRCEnable(TRUE), on = true;
            }
            OSUnlockMutex(&g_lock);
        }
        OSSleepTicks(OSMillisecondsToTicks(16));
        if (g_finished && !g_quit && !done_at && !menu_at) done_at = OSGetSystemTime();
        if (done_at && ms_since(done_at) > 2000) {
            WHBLogPrint("CEMU_RUN_DONE");
            done_at = 0;
            menu_at = OSGetSystemTime();
        }
        if (menu_at && !menu && ms_since(menu_at) > 28000) {
            SYSLaunchMenu();  // test app: back to the Wii U Menu; ProcUI then releases and exits
            menu = true;
        }
    }
    // ProcUI said exit: the release already stopped the gates and took graphics down
    g_quit = true;
    int ret;
    OSJoinThread(&th, &ret);
    WHBLogPrint("[olive] exit: gate thread joined");
    WHBProcShutdown();
    WHBLogUdpDeinit();
    return 0;
}
