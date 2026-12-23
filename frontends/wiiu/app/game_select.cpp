// Game selection for play builds (Exp4): when the app carries no game of its own (no /vol/content/default.xbe), list
// the game folders on the SD card (sd:/wiiu/olive/<folder>/cdrom0/default.xbe), let the player pick one with the
// D-pad / stick and A, then show a loading notice (the first start of a game builds its shader cache on the card).
//
// Drawn the way the nullDC port's picker is: text (Roboto, third_party/roboto) into a 640x480 image on the CPU, shown
// through GX2 by the renderer's own present path, on both screens. No OSScreen: switching from OSScreen to GX2 in
// one process left both screens black on the console (Exp4 test). GX2 is started here on the main thread and shut
// down again before the emulator's GPU thread starts it (the same down / up cycle as a foreground park).
#include "app/game_select.h"

#include "app/app.h"
#include "app/splash_text.h"

#include "../../../third_party/roboto/font_roboto.h"

#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <gx2/display.h>
#include <gx2/event.h>
#include <gx2/state.h>
#include <whb/gfx.h>
#include <whb/proc.h>

#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#include <algorithm>
#include <string>
#include <vector>

namespace {
const char *const ROOT = "/vol/external01/wiiu/olive";
constexpr unsigned W = 640, H = 480, MARGIN = 28;
constexpr uint32_t BG = 0x101830, FG = 0xE8E8F0, DIM = 0x8890A8, SEL_BG = 0x2C4A88, ACCENT = 0xF0C040;

struct Game {
    std::string folder, title;
};

// the title from the XBE certificate (UTF-16 name, 40 characters); the folder name if it cannot be read
std::string xbe_title(const std::string &path, const std::string &fallback)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return fallback;
    std::vector<uint8_t> h(0x3000);
    const size_t n = fread(h.data(), 1, h.size(), f);
    fclose(f);
    auto le = [&](size_t o) -> uint32_t { return o + 4 <= n ? (uint32_t)h[o] | h[o + 1] << 8 | h[o + 2] << 16 | (uint32_t)h[o + 3] << 24 : 0; };
    if (n < 0x180 || memcmp(h.data(), "XBEH", 4)) return fallback;
    const uint32_t base = le(0x104), cert = le(0x118) - base;
    if (cert + 0x0C + 80 > n) return fallback;
    std::string t;
    for (unsigned i = 0; i < 40; i++) {
        const uint32_t c = h[cert + 0x0C + 2 * i] | h[cert + 0x0C + 2 * i + 1] << 8;
        if (!c) break;
        t += c >= 32 && c < 127 ? (char)c : '?';
    }
    return t.empty() ? fallback : t;
}

std::vector<Game> scan()
{
    std::vector<Game> games;
    DIR *d = opendir(ROOT);
    if (!d) return games;
    while (dirent *e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string folder = e->d_name, xbe = std::string(ROOT) + "/" + folder + "/cdrom0/default.xbe";
        struct stat st;
        if (stat(xbe.c_str(), &st) == 0 && S_ISREG(st.st_mode)) games.push_back({folder, xbe_title(xbe, folder)});
    }
    closedir(d);
    std::sort(games.begin(), games.end(), [](const Game &a, const Game &b) { return a.title < b.title; });
    return games;
}

// the picture: 0xRRGGBB per pixel while drawing; out holds it in the guest framebuffer layout present() reads
// (X8R8G8B8 little-endian: B, G, R, X bytes)
struct Canvas {
    std::vector<uint32_t> px = std::vector<uint32_t>(W * H);
    std::vector<uint8_t> out = std::vector<uint8_t>(W * H * 4);
    void clear() { std::fill(px.begin(), px.end(), BG); }
    void rect(unsigned x, unsigned y, unsigned w, unsigned h, uint32_t c)
    {
        for (unsigned j = y; j < y + h && j < H; j++)
            for (unsigned i = x; i < x + w && i < W; i++) px[j * W + i] = c;
    }
    // one line of text with its top at pixel y; cut at the right margin (as the nullDC picker's text())
    void text(unsigned x, unsigned y, const std::string &s, uint32_t color)
    {
        const int cr = color >> 16, cg = (color >> 8) & 255, cb = color & 255;
        for (char ch : s) {
            if (ch < 32 || ch >= 127) continue;
            const FontGlyph &g = font_glyphs[ch - 32];
            if (x + g.advance > W - MARGIN / 2) break;
            const unsigned char *a = &font_alpha[g.offset];
            for (int gy = 0; gy < g.h; gy++)
                for (int gx = 0; gx < g.w; gx++) {
                    const int c = *a++;
                    const int dx = (int)x + g.x + gx, dy = (int)y + g.y + gy;
                    if (!c || dx < 0 || dy < 0 || dx >= (int)W || dy >= (int)H) continue;
                    uint32_t &d = px[dy * W + dx];
                    const int dr = d >> 16, dg = (d >> 8) & 255, db = d & 255;
                    d = (uint32_t)(dr + (cr - dr) * c / 255) << 16 | (uint32_t)(dg + (cg - dg) * c / 255) << 8 |
                        (uint32_t)(db + (cb - db) * c / 255);
                }
            x += g.advance;
        }
    }
    void show()
    {
        for (unsigned i = 0; i < W * H; i++) {
            const uint32_t c = px[i];
            out[4 * i] = c & 255, out[4 * i + 1] = (c >> 8) & 255, out[4 * i + 2] = c >> 16, out[4 * i + 3] = 255;
        }
        olive::Gx2Renderer &gx2 = *gx2_renderer();
        if (gx2.present(out.data(), W, H, W * 4, WHBGfxGetTVColourBuffer(), WHBGfxGetTVContextState())) WHBGfxFinishRenderTV();
        if (gx2.present(out.data(), W, H, W * 4, WHBGfxGetDRCColourBuffer(), WHBGfxGetDRCContextState())) WHBGfxFinishRenderDRC();
        GX2SwapScanBuffers();
        GX2Flush();
        static bool on;
        if (!on) GX2SetTVEnable(TRUE), GX2SetDRCEnable(TRUE), on = true;
        GX2WaitForVsync();
    }
};

// the splash (as the Citra port's): about 3 s before the menu, A skips it (an A held since the launch counts only once
// released); text in splash_text.h
void splash(Canvas &cv)
{
    using namespace olive::splash;
    cv.clear();
    for (const Line &l : lines(OLIVE_VERSION, OLIVE_COMMIT)) {
        unsigned w = 0;
        for (char c : l.text) w += c >= 32 && c < 127 ? font_glyphs[c - 32].advance : 0;
        const uint32_t color = l.kind == TITLE ? ACCENT : l.kind == WARNING ? 0xF0785A : l.kind == HINT ? DIM : FG;
        cv.text(w < W ? (W - w) / 2 : 0, l.y, l.text, color);
    }
    olive::GuestPad last = pad_wiiu::read();
    // test kits: content file splashshot holds the splash 20 s, for the Cemu battery's screenshot (SHOT splash)
    struct stat st;
    const unsigned ms = stat("/vol/content/splashshot", &st) == 0 ? 20000 : 3000;
    cv.show();
    WHBLogPrint("[olive] SHOT splash");
    const OSTime t0 = OSGetSystemTime();
    while (WHBProcIsRunning() && OSTicksToMilliseconds(OSGetSystemTime() - t0) < ms) {
        cv.show();
        const olive::GuestPad p = pad_wiiu::read();
        const bool a = p.analog[0] > 128 && last.analog[0] <= 128;
        last = p;
        if (a) break;
    }
}

void header(Canvas &cv)
{
    cv.clear();
    cv.text(MARGIN, 14, "olive  -  Xbox emulator (" OLIVE_VERSION ")", ACCENT);  // CMake OLIVE_VERSION (build-wiiu.sh VERSION=)
    cv.rect(MARGIN, 50, W - 2 * MARGIN, 2, DIM);
}
}  // namespace

bool game_select(std::string &folder_out, std::string &title_out)
{
    std::vector<Game> games = scan();
    // tests (Cemu has no player): content file autoselect.txt names a folder, chosen after ~1 s of the list
    std::string autosel;
    if (FILE *f = fopen("/vol/content/autoselect.txt", "r")) {
        char b[64] = {};
        if (fgets(b, sizeof b, f)) autosel = b;
        fclose(f);
        while (!autosel.empty() && (autosel.back() == '\n' || autosel.back() == '\r' || autosel.back() == ' ')) autosel.pop_back();
    }
    WHBGfxInit();
    Canvas cv;
    if (autosel.empty()) splash(cv);  // not in tests (autoselect)
    bool chosen = false;
    if (games.empty()) {
        while (WHBProcIsRunning()) {
            header(cv);
            cv.text(MARGIN, 80, "No games found.", FG);
            cv.text(MARGIN, 130, "Put each game in its own folder on the SD card:", FG);
            cv.text(MARGIN, 165, "  sd:/wiiu/olive/<game>/cdrom0/default.xbe", DIM);
            cv.text(MARGIN, 200, "(the whole disc goes in cdrom0/)", DIM);
            cv.text(MARGIN, 420, "HOME: quit", DIM);
            cv.show();
        }
    } else {
        size_t sel = 0;
        olive::GuestPad last = pad_wiiu::read();
        unsigned frames = 0;
        const size_t rows = std::min<size_t>(games.size(), 9);
        while (WHBProcIsRunning()) {
            header(cv);
            cv.text(MARGIN, 66, "Choose a game:", DIM);
            for (size_t i = 0; i < rows; i++) {
                const unsigned y = 104 + (unsigned)i * 34;
                if (i == sel) cv.rect(MARGIN - 8, y - 4, W - 2 * (MARGIN - 8), 32, SEL_BG);
                cv.text(MARGIN, y, games[i].title, i == sel ? 0xFFFFFF : FG);
                cv.text(W - 150, y, "[" + games[i].folder + "]", DIM);
            }
            cv.rect(MARGIN, 416, W - 2 * MARGIN, 2, DIM);
            cv.text(MARGIN, 426, "Up / down to choose,  A to start,  HOME to quit", DIM);
            cv.show();
            const olive::GuestPad p = pad_wiiu::read();
            auto pressed = [&](int bit) { return (p.digital & (1 << bit)) && !(last.digital & (1 << bit)); };
            const bool up = pressed(0) || (p.thumb[1] > 16000 && last.thumb[1] <= 16000);
            const bool down = pressed(1) || (p.thumb[1] < -16000 && last.thumb[1] >= -16000);
            const bool a = p.analog[0] > 128 && last.analog[0] <= 128;
            last = p;
            if (up && sel > 0) sel--;
            if (down && sel + 1 < rows) sel++;
            if (a || pressed(4)) {
                chosen = true;
                break;
            }
            if (!autosel.empty() && ++frames > 60) {
                for (size_t i = 0; i < games.size(); i++)
                    if (games[i].folder == autosel) sel = i, chosen = true;
                if (chosen) break;
                autosel.clear();
            }
        }
        if (chosen) {
            folder_out = games[sel].folder, title_out = games[sel].title;
            const OSTime t0 = OSGetSystemTime();
            while (WHBProcIsRunning() && OSTicksToMilliseconds(OSGetSystemTime() - t0) < 3000) {
                header(cv);
                cv.text(MARGIN, 80, "Loading " + games[sel].title + " ...", 0xFFFFFF);
                cv.text(MARGIN, 140, "The first start of a game builds its shader cache on", FG);
                cv.text(MARGIN, 172, "the SD card (" + games[sel].folder + "/olive-shaders.bin).", FG);
                cv.text(MARGIN, 220, "The first minutes of play can stutter while new", FG);
                cv.text(MARGIN, 252, "effects are compiled; later starts run smoothly.", FG);
                cv.text(MARGIN, 330, "Please wait.", DIM);
                cv.show();
            }
        }
    }
    // hand graphics over: the emulator's GPU thread starts GX2 again (as after a park)
    GX2DrawDone();
    gx2_renderer()->state_lost();
    WHBGfxShutdown();
    return chosen && WHBProcIsRunning();
}
