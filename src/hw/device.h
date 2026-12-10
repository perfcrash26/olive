// The shape every emulated device in src/hw has, so the machine wires them all the same way (machine/bus.cpp maps
// the windows, machine/interrupts.cpp ticks the devices and delivers their interrupts, machine/savestate.cpp saves
// them in a fixed order). A device is a plain class the machine holds by value and calls directly: no virtual
// dispatch, because MMIO and the tick run per guest access and per scheduler loop.
//
//   static constexpr uint32_t BASE, SIZE;        its MMIO window (guest physical)
//   static constexpr unsigned IRQ;               its bus interrupt level (Irq below)
//   uint32_t read(uint32_t off, unsigned size);  a register read, off from BASE, size 1 / 2 / 4
//   void write(uint32_t off, unsigned size, uint32_t v);
//   bool tick(uint64_t now_100ns);               advance to guest time now; true while its interrupt line is asserted
//   template <class A> void state(A &a);         save states: load and save through one function
//
// Guest memory for DMA: `ram` / `ram_size` (guest RAM at physical 0), and for devices that DMA from kernel pool
// buffers also `hle` / `hle_phys` / `hle_size` (the emulator's HLE area, see machine.h). Devices without a window
// (Smbus, Pm) keep the parts that apply. A device never includes machine.h: what it needs from the machine (time,
// a log) comes in as arguments or callbacks.
#pragma once
#include <stdint.h>

namespace olive {

// bus interrupt levels (the KINTERRUPT vectors the kernel connects; HalGetInterruptVector)
enum Irq : unsigned { IRQ_USB0 = 1, IRQ_GPU = 3, IRQ_APU = 5, IRQ_AC97 = 6 };

}  // namespace olive
