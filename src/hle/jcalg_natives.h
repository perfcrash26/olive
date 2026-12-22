// Library natives, JCALG1 (an LZ77 depacker statically linked into some XBEs; blocks start "JC", the unpacked size at
// +2, a checksum at +6, the bit stream at +10): its token loop as an exact native, found by its code in any XBE
// (jcalg_detect), group jcalg, off by default (marker jcalg). Exact: guest RAM, registers, the three frame locals and
// the folded flags as the guest's loop leaves them at its head, charged the guest instructions of the tokens it ran.
#pragma once
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
struct JcalgBuild {
    uint32_t fn = 0;            // the depacker's entry (stdcall: source, destination; returns the unpacked size)
    const char *why = nullptr;  // found more than once (not used)
    bool found() const { return fn != 0; }
};
constexpr uint32_t JCALG_LEN = 0x32e;   // the routine's bytes (entry to `ret 8`)
constexpr uint32_t JCALG_HEAD = 0x3c;   // the token loop's head (entry + 0x3c): where the native is installed
bool jcalg_detect(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, JcalgBuild &out);
void jcalg_set_build(const JcalgBuild &b);  // the running XBE's (Machine::detect_libraries)
const JcalgBuild &jcalg_build();
uint32_t native_jcalg_loop(Cpu &c, uint32_t budget);
// the native's descriptor (group jcalg, off by default, exact; signature = the loop head's 16 bytes, call tree = the
// whole routine); 0 when none is found
size_t jcalg_native_descs(const JcalgBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[1]);
// tokens the native ran, by path (tests: every path covered); refusals by reason
enum JcalgPath : unsigned { JC_LIT, JC_ZERO, JC_SHORT, JC_E8, JC_E7, JC_NEAR, JC_C0, JC_REP, JC_FAR, JC_PATHS };
enum JcalgStop : unsigned { JC_S_BUDGET, JC_S_END, JC_S_BLOCK, JC_S_COUNT, JC_S_MEM, JC_STOPS };
const uint64_t *jcalg_paths();
const uint64_t *jcalg_stops();
}  // namespace hle
}  // namespace x86
