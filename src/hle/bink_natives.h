// Library natives, Bink 1 (API level, not exact; group bink, off by default): bink_natives.cpp. The build comes from
// bink_detect (any XBE that links Bink 1, found by its code): bink_set_build, then bink_native_descs for the JIT
#pragma once
#include "common/bink_api.h"
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_bink_expand(Cpu &c, uint32_t budget);  // ExpandBink from BinkDoFrame
uint32_t native_bink_copy32(Cpu &c, uint32_t budget);  // the 32-bit full-frame copy
uint32_t native_bink_open(Cpu &c, uint32_t budget);    // BinkOpen (observed: the decoder opens the same file)
uint32_t native_bink_close(Cpu &c, uint32_t budget);   // BinkClose
uint32_t native_bink_copied(Cpu &c, uint32_t budget);  // the converter's return site (check mode compares there)
// the native Bink decoder the natives call (the frontend sets it with marker binknative); nullptr: the natives refuse
void bink_set_hooks(const olive::bink::Hooks *hooks);
const olive::bink::Hooks *bink_hooks();
// the running XBE's Bink build (Machine::load_xbe); not found(): the natives refuse
void bink_set_build(const BinkBuild &b);
const BinkBuild &bink_build();
// the natives of a found build (BINK_NATIVES entries: group "bink", off by default, not exact; each signature the 16
// bytes at its entry, read through rd); 0 when the build is not found or a signature is not readable
constexpr size_t BINK_NATIVES = 5;
size_t bink_native_descs(const BinkBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[BINK_NATIVES]);
}  // namespace hle
}  // namespace x86
