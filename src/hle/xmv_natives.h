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

// X2a, WMV2 check (diagnostics, host only): the return site of the player's one call to its frame decode (WMV2 packet ->
// the decoder's YUV 4:2:0 planes), found by the call's code; a native there (group xmvchk, off by default, always
// refused) hands the decoder context (esi), the frame's data (edi) and size ([ebp+8]) to a hook that decodes the
// same packet with FFmpeg and compares the planes (src/host/xmv/xmv_check.cpp)
uint32_t xmv_detect_decode(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, const char **why);
using XmvDecodedHook = void (*)(uint32_t ctx, uint32_t data, uint32_t size);
void xmv_set_decoded_hook(XmvDecodedHook h);
uint32_t native_xmv_decoded(Cpu &c, uint32_t budget);
size_t xmv_check_desc(uint32_t ret, BinkRead rd, void *ctx, jit::NativeDesc out[1]);
// decoder context fields (byte-identical player code in every build seen); the planes are rasters, pitch 16 x the
// macroblock width (Y) and 8 x (U, V), as the RGB32 frame driver reads them
constexpr uint32_t XMV_CTX_W = 0x40, XMV_CTX_H = 0x44, XMV_CTX_EXT = 0xa0, XMV_CTX_SLICES = 0xa8, XMV_CTX_MBW = 0xdc,
                   XMV_CTX_MBH = 0xe0, XMV_CTX_SHOWN = 0xec, XMV_CTX_BACK = 0xfc;  // planes: Y, U, V pointers
}  // namespace hle
}  // namespace x86
