// The code area (Wii U codegen region / host mmap): allocation and W^X switching
#include <stdint.h>


#if defined(__WIIU__)
#include <coreinit/cache.h>
#include <coreinit/codegen.h>
#else
#include <sys/mman.h>
#endif

#include "jit/jit.h"

namespace x86 {
namespace jit {

// ================================================================ code area
#if defined(__WIIU__)
static bool g_cg_rw = true;  // the codegen area starts writable
bool CodeArea::init(uint32_t want)
{
    void *a = nullptr;
    uint32_t s = 0;
    OSGetCodegenVirtAddrRange(&a, &s);
    if (!a || !s) return false;
    base = (uint8_t *)a;
    size = s < want ? s : want;
    used = 0;
    return true;
}
void CodeArea::release() { base = nullptr; }  // the codegen area belongs to the process
void CodeArea::writable()
{
    if (!g_cg_rw) {
        OSSwitchSecCodeGenMode(CODEGEN_RW_);
        g_cg_rw = true;
    }
}
void CodeArea::executable(void *p, uint32_t n)
{
    uintptr_t s = (uintptr_t)p & ~31u, e = ((uintptr_t)p + n + 31) & ~31u;
    DCFlushRange((void *)s, e - s);
    if (g_cg_rw) {
        OSSwitchSecCodeGenMode(CODEGEN_R_X);
        g_cg_rw = false;
    }
    ICInvalidateRange((void *)s, e - s);
}
void CodeArea::seal()
{
    if (g_cg_rw) {
        OSSwitchSecCodeGenMode(CODEGEN_R_X);
        g_cg_rw = false;
    }
}
#else
bool CodeArea::init(uint32_t want)
{
    void *p = mmap(nullptr, want, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    base = (uint8_t *)p;
    size = want;
    used = 0;
    return true;
}
void CodeArea::writable() {}
void CodeArea::seal() {}
void CodeArea::release()
{
    if (base) munmap(base, size);
    base = nullptr;
}
void CodeArea::executable(void *p, uint32_t n) { __builtin___clear_cache((char *)p, (char *)p + n); }
#endif


}  // namespace jit
}  // namespace x86
