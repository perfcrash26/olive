// Wii U controllers -> the Xbox gamepad on port 1 (replaces SDL's game controller): the GamePad (VPAD) and any Pro
// Controller or Classic Controller (KPAD), merged. Face buttons by label (Wii U A = Xbox A).
#pragma once
#include "hw/usb/xid_pad.h"

namespace pad_wiiu {
void init();               // after WHBProcInit
olive::GuestPad read();      // polls every controller once
// the save-state hotkey, pressed since the last read: the GamePad's TV button, or L3 + R3 + Minus held together on
// any controller (none of these is mapped to the Xbox pad's own buttons except L3 / R3 / Back, held all at once)
bool save_hotkey();
void shutdown();
}  // namespace pad_wiiu
