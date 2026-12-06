// Copies for cached memory on Espresso (checklist F2): each whole destination line is zeroed with dcbz first, so the
// store does not read the line from memory, then filled with 8-byte FPR moves (lfd / stfd move bit patterns as they
// are) or 4-byte GPR moves. Only for cached memory (heap, guest RAM, the split ring), never write-combined GX2
// buffers. Other hosts: memcpy / memmove.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace olive {

enum : int { FASTCOPY_OFF = 0, FASTCOPY_FPR = 1, FASTCOPY_GPR = 2 };
extern int g_fastcopy;  // marker nofastcopy -> FASTCOPY_OFF; run key copymode=1|2

void *fast_copy_lines(void *d, const void *s, size_t n, int mode);  // n >= 64; dcbz path

// memcpy semantics (the ranges must not overlap)
inline void *fast_copy(void *d, const void *s, size_t n)
{
#if defined(__powerpc__) || defined(__PPC__)
    if (g_fastcopy != FASTCOPY_OFF && n >= 64) return fast_copy_lines(d, s, n, g_fastcopy);
#endif
    return memcpy(d, s, n);
}

// memmove semantics: the fast path when the ranges do not overlap
inline void *fast_move(void *d, const void *s, size_t n)
{
    const uintptr_t a = (uintptr_t)d, b = (uintptr_t)s;
    if (a + n <= b || b + n <= a) return fast_copy(d, s, n);
    return memmove(d, s, n);
}

}  // namespace olive
