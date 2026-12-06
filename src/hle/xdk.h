// Library natives (XDK code: Direct3D / D3DX, XGRAPHICS), listed by the title profiles with their builds' entries
#pragma once
#include "jit/native_api.h"

namespace x86 {
namespace hle {
uint32_t native_matmul4(Cpu &c, uint32_t budget);     // D3DX 4x4 multiply, SSE (MvC2 build 0x2127a7)
uint32_t native_svsc4(Cpu &c, uint32_t budget);       // D3D SetVertexShaderConstant4 (MvC2 build 0x287cc0)
uint32_t native_transpose4(Cpu &c, uint32_t budget);  // D3D internal 4x4 transpose into the push buffer (MvC2 0x2890c0)
uint32_t native_xgcopy64(Cpu &c, uint32_t budget);    // D3D 64-byte movq / movntq copy loop (Halo build 0x184420)
uint32_t native_xgloop_dq(Cpu &c, uint32_t budget);   // XGRAPHICS swizzle loop, 4-byte texels (MvC2 0x2b1ec6)
uint32_t native_xgloop_wd(Cpu &c, uint32_t budget);   // XGSwizzleRect loop, 2-byte texels (MvC2 0x2b304a)
}  // namespace hle
}  // namespace x86
