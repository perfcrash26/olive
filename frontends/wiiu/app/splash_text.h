// The splash screen's text (game_select.cpp shows it before the game menu in play builds): pure, so the host test
// tests/splash checks the lines for release / diag / dev builds and that each fits the screen.
#pragma once
#include <string>
#include <vector>

namespace olive::splash {

enum Kind { TITLE, VERSION, TEXT, WARNING, HINT };
struct Line {
    std::string text;
    Kind kind;
    unsigned y;  // top of the line in the 640x480 picture
};

// "Exp6.1  (1abc916)", "Exp6.1 diag  (1abc916)" (CMake shows a diag build's version as Exp6.1_diag), "dev"
inline std::string version_line(const std::string &version, const std::string &commit)
{
    std::string v = version;
    const std::string diag = "_diag";
    if (v.size() > diag.size() && v.compare(v.size() - diag.size(), diag.size(), diag) == 0)
        v = v.substr(0, v.size() - diag.size()) + " diag";
    if (!commit.empty()) v += "  (" + commit + ")";
    return v;
}

inline std::vector<Line> lines(const std::string &version, const std::string &commit)
{
    return {
        {"olive Xbox Emulator for Wii U", TITLE, 140},
        {version_line(version, commit), VERSION, 184},
        {"Credits: perfcrash using Claude", TEXT, 224},
        {"Experimental build. Not ready for release.", WARNING, 290},
        {"A: continue", HINT, 420},
    };
}

}  // namespace olive::splash
