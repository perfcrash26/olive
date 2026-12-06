// Game selection screen for play builds without a bundled game (game_select.cpp)
#pragma once
#include <string>

// lists sd:/wiiu/olive/<folder>/cdrom0/default.xbe, lets the player choose, shows the loading / shader-cache notice
// (drawn through GX2, started and shut down here); false if nothing was chosen (no games, or the app is quitting).
// After WHBProcInit and pad_wiiu::init, before the emulator's GPU thread starts graphics.
bool game_select(std::string &folder_out, std::string &title_out);
