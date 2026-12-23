// The splash text (frontends/wiiu/app/splash_text.h): the version line for release / diag / dev builds, the fixed
// lines, and every line fits between the menu's margins in the Roboto 24 px font the screen draws with.
#include "app/splash_text.h"
#include "../../third_party/roboto/font_roboto.h"
#include <cstdio>

static int fails;
static void eq(const std::string &got, const std::string &want, const char *what)
{
    if (got != want) printf("FAIL %s: got \"%s\", want \"%s\"\n", what, got.c_str(), want.c_str()), fails++;
}
static unsigned width(const std::string &s)
{
    unsigned w = 0;
    for (char c : s) w += c >= 32 && c < 127 ? font_glyphs[c - 32].advance : 0;
    return w;
}

int main()
{
    using namespace olive::splash;
    eq(version_line("Exp6.1", "1abc916"), "Exp6.1  (1abc916)", "release");
    eq(version_line("Exp6.1_diag", "1abc916"), "Exp6.1 diag  (1abc916)", "diag");
    eq(version_line("dev", ""), "dev", "dev, no commit");
    eq(version_line("Exp6.1", "1abc916-dirty"), "Exp6.1  (1abc916-dirty)", "dirty tree");
    const std::vector<Line> l = lines("Exp6.1_diag", "1abc916-dirty");
    if (l.size() != 5) printf("FAIL %zu lines\n", l.size()), fails++;
    else {
        eq(l[0].text, "olive Xbox Emulator for Wii U", "title");
        eq(l[1].text, "Exp6.1 diag  (1abc916-dirty)", "version line");
        eq(l[2].text, "Credits: perfcrash using Claude", "credits");
        eq(l[3].text, "Experimental build. Not ready for release.", "warning");
        eq(l[4].text, "A: continue", "hint");
    }
    const unsigned W = 640, H = 480, MARGIN = 28;  // game_select.cpp
    unsigned prev = 0;
    for (const Line &x : l) {
        if (width(x.text) > W - 2 * MARGIN) printf("FAIL too wide (%u px): %s\n", width(x.text), x.text.c_str()), fails++;
        if (x.y + FONT_LINE > H || x.y < prev) printf("FAIL position %u: %s\n", x.y, x.text.c_str()), fails++;
        prev = x.y + FONT_LINE;
    }
    printf(fails ? "splash: FAIL\n" : "splash: PASS\n");
    return fails != 0;
}
