// The Xbox EEPROM (SMBus 0xA8): a synthetic 256-byte image with the real layout (NTSC-M, North America, English),
// so whole-block reads (XC_MAX_ALL, nxdk's rand_s seed) and single settings (ExQueryNonVolatileSetting) agree.
//   0x30 factory: 0x34 serial[12], 0x40 MAC[6], 0x48 online key[16], 0x58 AV region
//   0x60 user: 0x64 timezone bias, ..., 0x90 language, 0x94 video, 0x98 audio, 0x9C/0xA0/0xA4 parental, 0xBC misc
#pragma once
#include <stdint.h>

namespace olive {

void eeprom_image(uint8_t e[256]);

}  // namespace olive
