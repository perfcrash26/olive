// Cached-memory copies on Espresso (common/fastcopy.h): dcbz each whole destination line, then 8- or 4-byte moves
#include "common/fastcopy.h"

namespace olive {

int g_fastcopy = FASTCOPY_FPR;

void *fast_copy_lines(void *dv, const void *sv, size_t n, int mode)
{
#if defined(__powerpc__) || defined(__PPC__)
    uint8_t *d = (uint8_t *)dv;
    const uint8_t *s = (const uint8_t *)sv;
    const size_t head = (size_t)(-(uintptr_t)d) & 31;  // up to the first whole destination line
    if (head) memcpy(d, s, head), d += head, s += head, n -= head;
    size_t lines = n >> 5;
    if (mode == FASTCOPY_FPR && !((uintptr_t)s & 7)) {  // lfd / stfd need word alignment; 8 keeps them fast
        for (; lines; lines--, d += 32, s += 32) {
            double a, b, c, e;
            __asm__ volatile("lfd %0,0(%4)\n\tlfd %1,8(%4)\n\tlfd %2,16(%4)\n\tlfd %3,24(%4)"
                             : "=&d"(a), "=&d"(b), "=&d"(c), "=&d"(e)
                             : "b"(s)
                             : "memory");
            __asm__ volatile("dcbz 0,%4\n\tstfd %0,0(%4)\n\tstfd %1,8(%4)\n\tstfd %2,16(%4)\n\tstfd %3,24(%4)"
                             :
                             : "d"(a), "d"(b), "d"(c), "d"(e), "b"(d)
                             : "memory");
        }
    } else if (!((uintptr_t)s & 3)) {
        for (; lines; lines--, d += 32, s += 32) {
            uint32_t w[8];
            memcpy(w, s, 32);  // read before the dcbz (no overlap, but keep the order plain)
            __asm__ volatile("dcbz 0,%0" : : "b"(d) : "memory");
            memcpy(d, w, 32);
        }
    } else {
        memcpy(d, s, lines << 5);  // unaligned source: the library copy
        d += lines << 5, s += lines << 5;
    }
    if (n & 31) memcpy(d, s, n & 31);
    return dv;
#else
    (void)mode;
    return memcpy(dv, sv, n);
#endif
}

}  // namespace olive
