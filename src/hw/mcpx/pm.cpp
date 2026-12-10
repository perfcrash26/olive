// MCPX ACPI power-management block: PM timer and GPIO (pm.h)
#include "hw/mcpx/pm.h"

namespace olive {

uint32_t Pm::gpio_in(uint16_t port, int size, uint64_t vblanks) const
{
    uint32_t v = 0;
    for (int i = 0; i < size && port - 0x80C0 + i < 32; i++) v |= (uint32_t)gpio_[port - 0x80C0 + i] << (8 * i);
    // GPIO 0 bit 5 is an input: the video encoder's field, which alternates every vblank (D3D's vblank handler
    // reads it in interlaced modes; a stuck field kept XMV playback, which starts on an even field, waiting)
    if (port == 0x80C0) v = (v & ~0x20u) | (vblanks & 1 ? 0x20u : 0);
    return v;
}

void Pm::gpio_out(uint16_t port, int size, uint32_t val)
{
    for (int i = 0; i < size && port - 0x80C0 + i < 32; i++) gpio_[port - 0x80C0 + i] = (uint8_t)(val >> (8 * i));
}

}  // namespace olive
