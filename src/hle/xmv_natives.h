// Library natives, the XDK movie player (XMV, statically linked): its YUV 4:2:0 -> 32-bit RGB macroblock converters,
// found by their code in any XBE (xmv_detect), exact (bit for bit with the guest, charged its instruction count), group
// xmv, off by default (marker xmvconv). scratch/olive-xmv-design.md
#pragma once
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
// the two converters of one XMV build: [0] alpha byte 0, [1] alpha byte 0xFF (stdcall, 7 arguments: Y, U, V, Y pitch,
// UV pitch, destination, destination pitch; one 16x16 macroblock; constants in mm4-mm7 / xmm4-xmm7, set by the caller)
struct XmvBuild {
    uint32_t conv[2] = {0, 0};
    uint32_t fnv[2] = {0, 0};  // FNV-1a of each routine's bytes as loaded (the native's call tree)
    const char *why = nullptr;  // a converter found more than once (not used)
    bool found() const { return conv[0] || conv[1]; }
};
constexpr uint32_t XMV_CONV_LEN[2] = {0x1eb, 0x1ff};  // each routine's bytes, its inner pixel routine and exit included
constexpr uint32_t XMV_CONV_COUNT[2] = {5388, 5772};  // guest instructions per call (no data-dependent branch)
bool xmv_detect(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, XmvBuild &out);
uint32_t native_xmv_rgb32_a0(Cpu &c, uint32_t budget);   // alpha 0 (conv[0])
uint32_t native_xmv_rgb32_aff(Cpu &c, uint32_t budget);  // alpha 0xFF (conv[1])
void xmv_set_build(const XmvBuild &b);  // the running XBE's (Machine::load_xbe)
const XmvBuild &xmv_build();
constexpr size_t XMV_NATIVES = 2;
// the natives of a build's converters (group xmv, off by default, exact; signature = the image's first 16 bytes, call
// tree = the whole routine); 0 when none is found or a signature is not readable
size_t xmv_native_descs(const XmvBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[XMV_NATIVES]);
}  // namespace hle
}  // namespace x86
