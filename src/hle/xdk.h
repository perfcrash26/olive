// Library natives (XDK code: Direct3D / D3DX, XGRAPHICS), listed by the title profiles (src/titles) with their builds' entries
#pragma once
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_matmul4(Cpu &c, uint32_t budget);     // D3DX 4x4 multiply, SSE (XDK 5028)
uint32_t native_matmul4b(Cpu &c, uint32_t budget);    // its second copy inside D3D (other registers left, 68 instructions)
uint32_t native_svsc4(Cpu &c, uint32_t budget);       // D3D SetVertexShaderConstant4 (XDK 5028)
uint32_t native_transpose4(Cpu &c, uint32_t budget);  // D3D internal 4x4 transpose into the push buffer (XDK 5028)
extern const uint32_t g_xgcopy64_tree[1][3], g_xgloop_dq_tree[1][3], g_xgloop_wd_tree[1][3];  // their loops (NativeDesc::tree)
uint32_t native_xgcopy64(Cpu &c, uint32_t budget);    // D3D 64-byte movq / movntq copy loop (the other XDK build)
uint32_t native_xgloop_dq(Cpu &c, uint32_t budget);   // XGRAPHICS swizzle loop, 4-byte texels (XDK 5028)
uint32_t native_xgloop_wd(Cpu &c, uint32_t budget);   // XGSwizzleRect loop, 2-byte texels (XDK 5028)
}  // namespace hle
}  // namespace x86
