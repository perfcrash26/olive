// MCPX SMBus devices: SMC, ADM1032, Conexant (smbus.h)
#include "hw/smbus/smbus.h"

#include <stdarg.h>
#include <stdio.h>

namespace olive {

uint32_t Smbus::read(uint32_t dev, uint32_t reg, bool &ok)
{
    ok = true;
    switch (dev) {
    case SMC:
        switch (reg) {
        case 0x01: { static const char v[] = "P01"; return (uint8_t)v[smc_ver_index_++ % 3]; }  // version string
        case 0x03: return 0x60;  // tray closed, media detected
        case 0x04: return 0x06;  // AV pack: composite (standard AV cable)
        case 0x09: return 40;    // CPU temperature, deg C
        case 0x0A: return 32;    // board temperature
        case 0x11: return 0;     // no interrupt pending
        default: return regs_[dev][reg & 0xFF];
        }
    case ADM1032:
        return reg == 0x00 ? 32 : reg == 0x01 ? 40 : regs_[dev][reg & 0xFF];
    case CONEXANT:
        return regs_[dev][reg & 0xFF];
    default:
        ok = false;
        return 0;
    }
}

bool Smbus::write(uint32_t dev, uint32_t reg, uint32_t v, bool word)
{
    if (dev != SMC && dev != ADM1032 && dev != CONEXANT) return false;
    regs_[dev][reg] = (uint8_t)v;
    if (word) regs_[dev][(reg + 1) & 0xFF] = (uint8_t)(v >> 8);
    if (dev != SMC) return true;
    switch (reg) {
    case 0x01: smc_ver_index_ = v & 0xFF; break;
    case 0x02:
        note("[smc] power register %#x: %s", v, (v & 1) ? "reset" : (v & 0x40) ? "cycle" : (v & 0x80) ? "off" : "?");
        if (v & 0xC1) power_off_ = true;
        break;
    case 0x07: note("[smc] LED mode %s", v ? "manual" : "automatic"); break;
    case 0x08: {
        // bits 0-3 green, 4-7 red; bit 3 / 7 is the first step of the 4-step cycle (nxdk hal/led.c)
        char seq[5] = {};
        for (int i = 0; i < 4; i++) {
            bool g = v & (8u >> i), r = v & (0x80u >> i);
            seq[i] = g && r ? 'O' : g ? 'G' : r ? 'R' : '-';
        }
        note("[smc] LED sequence %s", seq);
        break;
    }
    default: break;
    }
    return true;
}

void Smbus::note(const char *fmt, ...)
{
    if (!log) return;
    char buf[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log(log_ctx, buf);
}

}  // namespace olive
