// Scripted pad input and events (content file presses.txt; Cemu tests and console batteries)
#include "bench/internal.h"

// content file presses.txt: scripted pad input (Cemu tests), one "<vblank> <BUTTON>[+BUTTON..] [vblanks held, default 10]" per line
// (# comments),
// absolute vblanks; names as olive_run --press (START BACK UP DOWN LEFT RIGHT A B X Y BLACK WHITE LT RT, LX- .. RY+)
// more lines: "repeat <from> <period>" (presses at or after <from> repeat every <period> vblanks), "<vblank> log <text>"
// (SCRIPT <vblank> <text>), "<vblank> shot <name>" (SHOT <name>: tools/cemu-battery.sh takes a screenshot), "<vblank> exit"
// (ends the run as if its last checkpoint was reached)
std::vector<ScriptPress> g_presses;
static uint64_t g_rep_from = ~0ull, g_rep_period = 0;  // "repeat <from> <period>"

// read a presses file (the run key presses=<file>, default presses.txt)
void script_load(const std::string &pfile)
{
    std::vector<uint8_t> ps;
    if (!olive::read_file(pfile.c_str(), ps) || ps.empty()) return;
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
void script_pad(olive::GuestPad &pad, uint64_t vb)
{
    static const char *dig[8] = {"UP", "DOWN", "LEFT", "RIGHT", "START", "BACK", "LTHUMB", "RTHUMB"};
    static const char *ana[8] = {"A", "B", "X", "Y", "BLACK", "WHITE", "LT", "RT"};
    static const char *stk[8] = {"LX-", "LX+", "LY-", "LY+", "RX-", "RX+", "RY-", "RY+"};
    for (const ScriptPress &p : g_presses) {
        if (p.kind || vb < p.at) continue;
        uint64_t d = vb - p.at;
        if (g_rep_period && p.at >= g_rep_from) d %= g_rep_period;  // the gameplay loop
        if (d >= p.len) continue;
        for (int k = 0; k < 8; k++) {
            if (p.name == dig[k]) pad.digital |= (uint8_t)(1u << k);
            if (p.name == ana[k]) pad.analog[k] = 255;
            if (p.name == stk[k]) pad.thumb[k / 2] = (k & 1) ? 32767 : -32768;
        }
    }
}

// the script's one-shot lines at their vblank (emulator thread)
void script_events(uint64_t vb)
{
    for (ScriptPress &p : g_presses) {
        if (!p.kind || p.fired || vb < p.at) continue;
        p.fired = true;
        if (p.kind == 1) WHBLogPrintf("[olive] SCRIPT %llu %s", (unsigned long long)p.at, p.name.c_str());
        if (p.kind == 2) WHBLogPrintf("[olive] SHOT %s", p.name.c_str());
        if (p.kind == 3) WHBLogPrintf("[olive] SCRIPT %llu exit", (unsigned long long)p.at), g_done = true;
    }
}
