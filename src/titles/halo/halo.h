// Halo module internals (included only inside src/titles/halo): the natives table and the native routines it lists
#pragma once
#include "jit/native_api.h"

#include <stddef.h>

namespace x86 {
namespace titles {
namespace halo {
extern const jit::NativeDesc g_halo_natives[];  // natives.cpp: the library natives of this build, then its own
extern const size_t g_halo_natives_n;
uint32_t native_hsearch(Cpu &c, uint32_t budget);   // sorted-array scan 0x54132
uint32_t native_hsetrs(Cpu &c, uint32_t budget);    // SetRenderState-style 0x1820f0
uint32_t native_hmat(Cpu &c, uint32_t budget);      // real_matrix4x3 multiply 0xb5b40
uint32_t native_hfrustum(Cpu &c, uint32_t budget);  // box-corner / frustum-plane loop 0x5c3f2
uint32_t native_hvcopy(Cpu &c, uint32_t budget);    // masked 6-byte vertex copy 0x53ed0
}  // namespace halo
}  // namespace titles
}  // namespace x86
