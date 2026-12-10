// MCPX ACPI power-management block in port I/O space (0x8000): the PM timer (0x8008, 24-bit, 3.579545 MHz; what
// QueryPerformanceCounter reads) and the GPIO bytes (0x80C0-0x80DF). Other ports are the machine's (bus.cpp).
#pragma once
#include <stdint.h>

#include "common/stepdiv.h"

namespace olive {

class Pm {
public:
    static bool is_timer(uint16_t port) { return port >= 0x8008 && port < 0x800C; }
    static bool is_gpio(uint16_t port) { return port >= 0x80C0 && port < 0x80E0; }
    // the timer's byte lane at port, uptime_100ns after boot
    uint32_t timer(uint16_t port, uint64_t uptime_100ns)
    {
        const uint64_t t = acpi_.at(uptime_100ns);
        return (uint32_t)(t & 0xFFFFFF) >> ((port - 0x8008) * 8);
    }
    uint32_t gpio_in(uint16_t port, int size, uint64_t vblanks) const;
    void gpio_out(uint16_t port, int size, uint32_t val);
    template <class A> void state(A &a) { a.io(gpio_); }  // save states (the timer is time itself)

private:
    StepDiv acpi_{3579545, 10000000};
    uint8_t gpio_[32] = {};
};

}  // namespace olive
