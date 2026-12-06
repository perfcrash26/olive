// Scripted pad input and events (content file presses.txt; Cemu tests and console batteries)
#include "app.h"

// content file presses.txt: scripted pad input (Cemu tests), one "<vblank> <BUTTON>[+BUTTON..] [vblanks held, default 10]" per line
// (# comments),
// absolute vblanks; names as xbox_run --press (START BACK UP DOWN LEFT RIGHT A B X Y BLACK WHITE LT RT, LX- .. RY+)
// more lines: "repeat <from> <period>" (presses at or after <from> repeat every <period> vblanks), "<vblank> log <text>"
// (SCRIPT <vblank> <text>), "<vblank> shot <name>" (SHOT <name>: tools/cemu-battery.sh takes a screenshot), "<vblank> exit"
// (ends the run as if its last checkpoint was reached)
std::vector<ScriptPress> g_presses;
uint64_t g_rep_from = ~0ull, g_rep_period = 0;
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
