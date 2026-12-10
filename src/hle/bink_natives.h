// Library natives, Bink 1 (API level, not exact; group bink, off by default): bink_natives.cpp
#pragma once
#include "common/bink_api.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_bink_expand(Cpu &c, uint32_t budget);  // ExpandBink from BinkDoFrame
uint32_t native_bink_copy32(Cpu &c, uint32_t budget);  // the 32-bit full-frame copy
uint32_t native_bink_open(Cpu &c, uint32_t budget);    // BinkOpen (observed: the decoder opens the same file)
uint32_t native_bink_close(Cpu &c, uint32_t budget);   // BinkClose
// the native Bink decoder the natives call (the frontend sets it with marker binknative); nullptr: the natives refuse
void bink_set_hooks(const olive::bink::Hooks *hooks);
const olive::bink::Hooks *bink_hooks();
}  // namespace hle
}  // namespace x86
