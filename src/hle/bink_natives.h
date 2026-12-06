// Library natives, Bink 1 (API level, not exact; group bink, off by default): bink_natives.cpp
#pragma once
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_bink_expand(Cpu &c, uint32_t budget);  // ExpandBink from BinkDoFrame
uint32_t native_bink_copy32(Cpu &c, uint32_t budget);  // the 32-bit full-frame copy
uint32_t native_bink_open(Cpu &c, uint32_t budget);    // BinkOpen (observed: the decoder opens the same file)
uint32_t native_bink_close(Cpu &c, uint32_t budget);   // BinkClose
}  // namespace hle
}  // namespace x86
