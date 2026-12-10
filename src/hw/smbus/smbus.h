// MCPX SMBus devices behind HalReadSMBusValue / HalWriteSMBusValue: the system management controller (SMC, a PIC at
// 0x20: version, tray, AV pack, temperatures, power, LEDs), the ADM1032 temperature sensor (0x98) and the Conexant
// video encoder (0x8A). Register maps after xemu (hw/xbox/smbus_xbox_smc.c). The EEPROM (0xA8) is eeprom.h.
#pragma once
#include <stdint.h>

namespace olive {

class Smbus {
public:
    enum : uint32_t { SMC = 0x20, CONEXANT = 0x8A, ADM1032 = 0x98 };
    // one register byte of device dev; ok = false: no device there
    uint32_t read(uint32_t dev, uint32_t reg, bool &ok);
    // a byte (word: two bytes, reg and reg + 1) written to device dev; false: no device there
    bool write(uint32_t dev, uint32_t reg, uint32_t v, bool word);
    // the SMC power register asked for a reset, power cycle or power off (the machine stops); cleared by reading
    bool take_power_off() { const bool p = power_off_; power_off_ = false; return p; }
    void (*log)(void *ctx, const char *line) = nullptr;  // SMC power / LED messages ([smc] lines)
    void *log_ctx = nullptr;
    template <class A> void state(A &a);  // save states (machine/savestate.cpp)

private:
    uint8_t regs_[256][256] = {};  // the last value written per device / register
    unsigned smc_ver_index_ = 0;   // the next character of the SMC version string ("P01")
    bool power_off_ = false;
    void note(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
};

}  // namespace olive
