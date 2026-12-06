/* Shared by the native oracle (gen.c, i386 Linux) and the replay test (any host, incl. Wii U).
 * vectors.bin: "XV02" then records, all little-endian:
 *   u16 form, u32 seed, u8 len, len bytes, u32 pre[10], u8 npatch, npatch*(u16 off, u8 val),
 *   u32 post[10], u8 fault (VF_*), u8 trapno, u8 hasfx, [FX_REC bytes FXSAVE before, FX_REC after],
 *   u16 ndiff, ndiff*(u16 off, u8 val)
 * FXSAVE image prefix: control/status/tags/MXCSR (32 bytes), ST0-ST7 (8 x 16), XMM0-XMM7 (8 x 16).
 * pre/post: eax ecx edx ebx esp ebp esi edi eip eflags. Scratch memory is vec_fill(seed) plus the patches. */
#pragma once
#include <stdint.h>
#include <stddef.h>

#define FX_REC 288u

#define SCR 0x20000000u
#define SCR_SIZE 0x10000u
#define CODE 0x30000000u
#define CODE_SIZE 0x1000u
#define INSN_AT (CODE + 0x100u)

enum { EAX_, ECX_, EDX_, EBX_, ESP_, EBP_, ESI_, EDI_, EIP_, EFL_ };
enum { VF_NONE, VF_SEGV, VF_FPE, VF_ILL, VF_TRAP };
enum {
    F_CF = 1u << 0, F_PF = 1u << 2, F_AF = 1u << 4, F_ZF = 1u << 6, F_SF = 1u << 7, F_TF = 1u << 8,
    F_IF = 1u << 9, F_DF = 1u << 10, F_OF = 1u << 11, F_AC = 1u << 18,
};

static inline void vec_fill(uint8_t *p, size_t n, uint32_t seed)
{
    uint32_t x = seed | 1;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = (uint8_t)(x >> 24);
    }
}
