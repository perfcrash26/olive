// The machine's buses: the devices' MMIO windows, guest physical memory for DMA, port I/O (the ACPI PM block and
// the ports nobody models) and the CPU's model-specific registers.
#include "machine/machine.h"
#include "common/log.h"

namespace olive {

void Machine::map_devices()
{
    mem.map_mmio({Nv2a::BASE, Nv2a::SIZE, &gpu,
                  [](void *g, uint32_t a, unsigned n) { return static_cast<Nv2a *>(g)->read(a - Nv2a::BASE, n); },
                  [](void *g, uint32_t a, unsigned n, uint32_t v) { static_cast<Nv2a *>(g)->write(a - Nv2a::BASE, n, v); }});
    // the MCPX window: APU 0xFE800000, AC97 0xFEC00000, USB0 0xFED00000; the rest (USB1 0xFED08000, NIC 0xFEF00000)
    // is not emulated: reads return 0 (no device revision, no status), so drivers find nothing; writes are dropped
    mem.map_mmio({0xFE800000u, 0x00800000u, this,
                  [](void *mm, uint32_t a, unsigned n) {
                      Machine &m = *static_cast<Machine *>(mm);
                      if (a - Ac97::BASE < Ac97::SIZE) return m.ac97.read(a - Ac97::BASE, n);
                      if (a - Ohci::BASE < Ohci::SIZE) return m.usb.read(a - Ohci::BASE, n);
                      if (a - Apu::BASE < Apu::SIZE) return m.apu.read(a - Apu::BASE, n);
                      m.mcpx_note(a, false);
                      return 0u;
                  },
                  [](void *mm, uint32_t a, unsigned n, uint32_t v) {
                      Machine &m = *static_cast<Machine *>(mm);
                      if (a - Ac97::BASE < Ac97::SIZE) m.ac97.write(a - Ac97::BASE, n, v);
                      else if (a - Ohci::BASE < Ohci::SIZE) m.usb.write(a - Ohci::BASE, n, v);
                      else if (a - Apu::BASE < Apu::SIZE) m.apu.write(a - Apu::BASE, n, v);
                      else m.mcpx_note(a, true);
                  }});
}

uint8_t *Machine::phys_ptr(uint32_t pa, uint32_t len)
{
    if (pa < RAM_SIZE && pa + len <= RAM_SIZE) return ram_base_ + pa;
    uint32_t hp = HLE_BASE & 0x7FFFFFFFu;  // the kernel pool's "physical" addresses (MmGetPhysicalAddress)
    if (pa - hp < HLE_SIZE && pa - hp + len <= HLE_SIZE) return hle_base_ + (pa - hp);
    return nullptr;
}

void Machine::mcpx_note(uint32_t addr, bool write)
{
    static const struct { uint32_t base; const char *name; } devs[] = {
        {0xFE800000u, "APU"}, {0xFEC00000u, "AC97"}, {0xFED00000u, "USB0"}, {0xFED08000u, "USB1"}, {0xFEF00000u, "NIC"}};
    const char *name = "MCPX";
    unsigned k = 0;
    for (unsigned i = 0; i < sizeof devs / sizeof devs[0]; i++)
        if (addr >= devs[i].base) name = devs[i].name, k = i;
    if (!(mcpx_seen_ & (1u << k))) {
        mcpx_seen_ |= 1u << k;
        logf("[mcpx] %s %s %08x: device not emulated (reads 0, writes dropped)", name, write ? "write" : "read", addr);
    }
}

uint32_t Machine::port_in(uint16_t port, int size)
{
    if (Pm::is_timer(port)) return pm.timer(port, time_100ns() - boot_time);
    if (Pm::is_gpio(port)) return pm.gpio_in(port, size, vblanks);
    if (!ports_seen_[port]) { ports_seen_[port] = true; logf("[io] port %04x read (%d bytes): 0", port, size); }
    return 0;
}

void Machine::port_out(uint16_t port, int size, uint32_t val)
{
    if (Pm::is_gpio(port)) { pm.gpio_out(port, size, val); return; }
    if (!ports_seen_[port]) { ports_seen_[port] = true; logf("[io] port %04x write %08x (%d bytes): ignored", port, val, size); }
}

void Machine::attach_cpu(x86::Cpu &c)
{
    c.mem = &mem;
    c.io_in = [](x86::Cpu *cpu, uint16_t port, int size) { return ((Machine *)cpu->mem->io_ctx)->port_in(port, size); };
    c.io_out = [](x86::Cpu *cpu, uint16_t port, int size, uint32_t v) { ((Machine *)cpu->mem->io_ctx)->port_out(port, size, v); };
    c.rdmsr = [](x86::Cpu *cpu, uint32_t idx, uint64_t *v) {
        switch (idx) {
        case 0x10: *v = cpu->tsc; return true;            // TSC
        case 0x2A: *v = 0x01000000ull; return true;       // EBL_CR_POWERON: bus ratio 5.5 (733 MHz on a 133 MHz bus)
        case 0x17: *v = 0; return true;                   // IA32_PLATFORM_ID
        case 0x1B: *v = 0xFEE00900ull; return true;       // IA32_APIC_BASE
        case 0xFE: *v = 0x508; return true;               // IA32_MTRRCAP
        default: return false;
        }
    };
    c.wrmsr = [](x86::Cpu *, uint32_t idx, uint64_t) { return idx >= 0x200 && idx < 0x300; };  // MTRR writes ignored
}

}  // namespace olive
