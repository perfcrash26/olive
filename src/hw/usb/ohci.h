// MCPX USB: an OHCI host controller (MMIO 0xFED00000, IRQ 1) with an original Xbox gamepad (XID "Duke") on root
// port 3 (controller port 1). Frames run every millisecond of virtual time, so enumeration and input polling are deterministic.
// Frontends set `pad` (the 20-byte XID input report fields); the next interrupt-IN poll after a change returns it.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "hw/device.h"
#include "hw/usb/xid_pad.h"

namespace olive {

class Ohci {
public:
    static constexpr uint32_t BASE = 0xFED00000u, SIZE = 0x1000u;
    static constexpr unsigned IRQ = IRQ_USB0;
    uint8_t *ram = nullptr;
    uint32_t ram_size = 0;
    // the emulator's kernel pool lives outside RAM (HLE area); XAPI hands the controller physical addresses of pool
    // buffers (MmGetPhysicalAddress strips the top bit), so DMA to [hle_phys, hle_phys + hle_size) goes there
    uint8_t *hle = nullptr;
    uint32_t hle_phys = 0, hle_size = 0;
    uint8_t &mem8(uint32_t pa) { return pa - hle_phys < hle_size && hle ? hle[pa - hle_phys] : ram[pa & (ram_size - 1)]; }
    GuestPad pad;               // current controller state (frontend input)
    bool pad_connected = true;
    uint16_t rumble[2] = {};   // last rumble strengths the guest sent (left, right)

    // the registers are 32-bit: narrower reads take their lanes, writes go to the whole register
    uint32_t read(uint32_t off, unsigned size)
    {
        const uint32_t v = read32(off & ~3u);
        return size == 4 ? v : (v >> (8 * (off & 3))) & (size == 2 ? 0xFFFFu : 0xFFu);
    }
    void write(uint32_t off, unsigned size, uint32_t val) { (void)size; write32(off & ~3u, val); }
    bool tick(uint64_t now_100ns);  // true while the interrupt line is asserted
    bool running() const { return r_[0] && ((r_[1] >> 6) & 3) == 2; }  // operational
    uint64_t frames = 0, reports = 0;
    template <class A> void state(A &a);  // save states (savestate.cpp)

private:
    uint32_t r_[0x60 / 4] = {};
    uint32_t port_[4] = {};
    uint32_t done_head_ = 0;
    uint64_t last_ = 0;
    bool started_ = false;
    // the gamepad
    uint8_t dev_addr_ = 0, pending_addr_ = 0, config_ = 0;
    std::vector<uint8_t> ctrl_in_;  // control IN data stage
    size_t ctrl_in_pos_ = 0;
    uint8_t setup_[8] = {};
    GuestPad sent_;
    bool sent_once_ = false;

    uint32_t read32(uint32_t off);
    void write32(uint32_t off, uint32_t val);
    uint32_t rd32(uint32_t pa) const;
    void wr32(uint32_t pa, uint32_t v);
    void reset();
    void frame();
    bool process_ed(uint32_t ed, bool periodic);  // false: stop the list (nothing done)
    // the device side of one packet: returns bytes moved, or -1 for NAK
    int device_packet(unsigned ep, unsigned pid, uint8_t *data, unsigned len);
    void setup(const uint8_t *s);
    bool irq() const;
};

}  // namespace olive
