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
// X2b, native frame decode (marker xmvnative, off by default; not exact: the decoded planes come from FFmpeg's wmv2,
// everything else the game can observe stays as the guest's decode leaves it). Measured with the guest decoder run to
// its return on a private RAM copy at every frame (qemu XMVTRACE, HL2 loader and KOTOR, 12-21): it writes the context's
// back plane set (+0xfc Y, +0x100 U, +0x104 V; a size-8 skip frame copies the shown set there), its own stack below the
// call's esp and its private state in the context (XMV_CTX_PRIVATE: the bit reader, a frame toggle, macroblock
// tables); ebx, esi, edi and ebp are kept; it returns with `ret 4`. The native writes the back planes only. Exempt from
// "exact" (what may differ from a run where the guest decodes; tests/xmv/x2b.sh checks everything else):
//   - the six plane buffers (both sets);
//   - the decode's stack below the call's esp (32 KB; dead at the return);
//   - eax, ecx, edx and the flags at the return: dead there: the caller's next bytes (checked) load eax and call the
//     player's clock, whose head (checked) loads eax, edx and ecx and runs `test` before any of them is read;
//   - the thread's xmm and x87 / MMX data registers: the decode leaves MMX / SSE values there (tags, top, control and
//     status words, mxcsr unchanged; measured); volatile across a call, the native leaves them as they were;
//   - the bit reader's cache and bit count at the return (context +0, +4; XMV_CTX_READER_DEAD); its position (+8)
//     is the guest's: data + size;
//   - the context's private ranges (XMV_CTX_PRIVATE): only the guest's decode reads them (with the native on the
//     guest's decode never runs: every frame is the native's, a frame without a reference copies the shown set).
// Videos over 1200 macroblocks (640x480) are refused: the private tables were measured at that size.
struct XmvSite {
    uint32_t ret = 0, entry = 0, clock = 0;  // the call's return site, the frame decode, the clock the caller calls next
    uint32_t tree[2][3] = {};                // FNV of [ret, ret + 0x17) and of the clock's head, as loaded
};
bool xmv_detect_site(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, XmvSite &out, const char **why);
constexpr uint32_t XMV_SITE_POST = 0x17, XMV_CLOCK_HEAD = 0x1b;
// one frame for the hook: the packet (the guest's little-endian words), the context's geometry and both plane sets
struct XmvFrame {
    uint32_t ctx = 0;
    const uint8_t *data = nullptr;
    uint32_t size = 0;
    int w = 0, h = 0, mbw = 0, mbh = 0, ypitch = 0, uvpitch = 0;
    uint32_t ext = 0;              // the context's six flag bytes (bits 0-5) and slice count (bits 6-8), as X2a
    uint8_t *plane[3] = {};        // the back set: the decode's output (Y, U, V rasters)
    const uint8_t *ref[3] = {};    // the shown set: the last frame
    uint32_t plane_len[3] = {};
};
// 0: refused (the guest decodes); 1: the frame is in plane[] (written only there): the native returns, charged `charge`;
// 2: not yet: charge `charge` (at most budget) and stay at the entry with nothing changed (harness slicing)
using XmvDecodeHook = int (*)(Cpu &c, const XmvFrame &f, uint32_t budget, uint32_t &charge);
void xmv_set_decode_hook(XmvDecodeHook h);
void xmv_set_site(const XmvSite &s);
const XmvSite &xmv_site();
// the native (group xmvnative, off by default, not exact; signature = the decode's first 16 bytes; call tree = the
// checked bytes after the return and the clock's head)
size_t xmv_decode_desc(const XmvSite &s, BinkRead rd, void *ctx, jit::NativeDesc out[1]);
uint32_t native_xmv_decode(Cpu &c, uint32_t budget);
constexpr uint32_t XMV_DECODE_CHARGE = 2000;
constexpr uint32_t XMV_CTX_PRIVATE[4][2] = {{0x114, 0x118}, {0x160, 0x1f0}, {0x220, 0x1610}, {0x1620, 0x1710}};  // [lo, hi)
constexpr uint32_t XMV_CTX_PRIVATE_END = 0x1710;
// the decode's bit reader at the context's head: +0 the cache, +4 its bit count, +8 the position (XMV_CTX_DATA). The
// player sets them to 0, 0 and the packet before every decode (measured at every frame); the decode leaves the
// position at the packet's end (data + size, measured at every frame), which the native writes; the cache and bit
// count it leaves are exempt (rewritten before any read)
constexpr uint32_t XMV_CTX_READER_DEAD = 0x8;
constexpr uint32_t XMV_MAX_MBS = 1200;  // guest instructions a native frame costs (as binknative's ExpandBink)
// decoder context fields (byte-identical player code in every build seen); the planes are rasters, pitch 16 x the
// macroblock width (Y) and 8 x (U, V), as the RGB32 frame driver reads them
constexpr uint32_t XMV_CTX_DATA = 0x08;  // the packet (after its header word); the bit reader's position
constexpr uint32_t XMV_CTX_W = 0x40, XMV_CTX_H = 0x44, XMV_CTX_EXT = 0xa0, XMV_CTX_SLICES = 0xa8, XMV_CTX_MBW = 0xdc,
                   XMV_CTX_MBH = 0xe0, XMV_CTX_SHOWN = 0xec, XMV_CTX_BACK = 0xfc;  // planes: Y, U, V pointers
}  // namespace hle
}  // namespace x86
