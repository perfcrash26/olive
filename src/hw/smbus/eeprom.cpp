// The Xbox EEPROM image (eeprom.h)
#include "hw/smbus/eeprom.h"

#include <string.h>

namespace olive {

void eeprom_image(uint8_t e[256])
{
    memset(e, 0, 256);
    static const char serial[] = "000000000000";
    memcpy(e + 0x34, serial, 12);
    static const uint8_t mac[6] = {0x00, 0x50, 0xF2, 0x00, 0x00, 0x01};
    memcpy(e + 0x40, mac, 6);
    auto put = [&](int off, uint32_t v) { e[off] = (uint8_t)v; e[off + 1] = (uint8_t)(v >> 8); e[off + 2] = (uint8_t)(v >> 16); e[off + 3] = (uint8_t)(v >> 24); };
    put(0x58, 0x00400100);  // NTSC-M
    put(0x90, 1);           // English
    // the factory and user sections' checksums (the first dword of each): the complement of the 64-bit sum of the
    // section's other dwords folded to 32 bits, as the kernel / dashboard compute it
    auto crc = [&](int from, int len) {
        uint32_t high = 0, low = 0;
        for (int i = from; i < from + len; i += 4) {
            const uint32_t v = e[i] | e[i + 1] << 8 | e[i + 2] << 16 | (uint32_t)e[i + 3] << 24;
            const uint64_t sum = ((uint64_t)high << 32 | low) + v;
            high = (uint32_t)(sum >> 32), low = (uint32_t)sum;
        }
        return ~(high + low);
    };
    put(0x30, crc(0x34, 0x2C));
    put(0x60, crc(0x64, 0x5C));
}

}  // namespace olive
