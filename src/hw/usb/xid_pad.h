// The original Xbox gamepad's input state (an XID "Duke" report): what frontends fill from host pads and the OHCI
// controller (ohci.h) hands to the guest.
#pragma once
#include <stdint.h>

namespace olive {

struct GuestPad {
    uint8_t digital = 0;      // bit 0 up, 1 down, 2 left, 3 right, 4 start, 5 back, 6 left thumb, 7 right thumb
    uint8_t analog[8] = {};  // A, B, X, Y, black, white, left trigger, right trigger (0..255)
    int16_t thumb[4] = {};    // left x, left y, right x, right y
    bool operator==(const GuestPad &o) const;
};

}  // namespace olive
