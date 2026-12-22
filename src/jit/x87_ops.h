// x87 operations one by one, as small guest routines for like-for-like checks and timings of both tiers: run bit for
// bit against the interpreter offline (tests/ppc/jit_block_check.cpp, list line "x87ops") and timed on the console
// (frontends/wiiu/bench/blocks.cpp, marker x87bench). A routine is
//   fld m64 b; fld m64 a; mov ecx, LOOPS; L: the operation UNROLL times; dec ecx; jne L; fnstsw ax;
//   fstp m64; fstp m64; ret
// (ax: the last operation's C1, which the stores clear), so it has more than one block (tier 2 takes it) and a loop.
// The data is at ebx (X87_DATA bytes).
#pragma once
#include <stdint.h>
#include <string.h>

namespace x86 {
namespace jit {

struct X87Op {
    const char *name;
    const char *base;  // the row whose time is taken off (loop, operand load and pop), "": this is one
    uint8_t len, code[12];
    uint16_t cw;  // not 0: the control word of the routine (fldcw before the loads)
};
enum { X87_LOOPS = 4, X87_UNROLL = 8, X87_DATA = 0x40, X87_CODE = 0x80 };
// data: 00 a (m64), 08 b (m64), 10 m32 addend, 14 m32 factor, 18 i32, 1c i16, 20 / 28 results, 30 spare, 38 m64 factor
const X87Op X87_OPS[] = {
    {"loop", "", 0, {}, 0},
    {"fld_pop", "", 5, {0xDD, 0x43, 0x08, 0xDD, 0xD8}, 0},
    {"fadd_m32", "loop", 3, {0xD8, 0x43, 0x10}, 0},
    {"fsub_m32", "loop", 3, {0xD8, 0x63, 0x10}, 0},
    {"fmul_m32", "loop", 3, {0xD8, 0x4B, 0x14}, 0},
    {"fdiv_m32", "loop", 3, {0xD8, 0x73, 0x14}, 0},
    {"fadd_m64", "loop", 3, {0xDC, 0x43, 0x08}, 0},
    {"fmul_m64", "loop", 3, {0xDC, 0x4B, 0x38}, 0},
    {"fdiv_m64", "loop", 3, {0xDC, 0x73, 0x38}, 0},
    {"fiadd_m32", "loop", 3, {0xDA, 0x43, 0x18}, 0},
    {"fisub_m32", "loop", 3, {0xDA, 0x63, 0x18}, 0},
    {"fimul_m32", "loop", 3, {0xDA, 0x4B, 0x18}, 0},
    {"fidiv_m32", "loop", 3, {0xDA, 0x73, 0x18}, 0},
    {"fiadd_m16", "loop", 3, {0xDE, 0x43, 0x1C}, 0},
    {"fidiv_m16", "loop", 3, {0xDE, 0x73, 0x1C}, 0},
    {"ficom_m32", "loop", 5, {0xDA, 0x53, 0x18, 0xDF, 0xE0}, 0},
    {"fadd_st1", "loop", 2, {0xD8, 0xC1}, 0},
    {"fmul_st1", "loop", 2, {0xD8, 0xC9}, 0},
    {"fxch", "loop", 2, {0xD9, 0xC9}, 0},
    {"fchs", "loop", 2, {0xD9, 0xE0}, 0},
    {"fsqrt", "loop", 2, {0xD9, 0xFA}, 0},
    {"frndint", "loop", 2, {0xD9, 0xFC}, 0},
    // fld m64 b; frndint; fnstsw ax; add edx, eax; fstp m64: a value to round each time, its C1 kept, in every mode
    {"rnd_near", "fld_pop", 12, {0xDD, 0x43, 0x08, 0xD9, 0xFC, 0xDF, 0xE0, 0x01, 0xC2, 0xDD, 0x5B, 0x30}, 0x023F},
    {"rnd_down", "fld_pop", 12, {0xDD, 0x43, 0x08, 0xD9, 0xFC, 0xDF, 0xE0, 0x01, 0xC2, 0xDD, 0x5B, 0x30}, 0x063F},
    {"rnd_up", "fld_pop", 12, {0xDD, 0x43, 0x08, 0xD9, 0xFC, 0xDF, 0xE0, 0x01, 0xC2, 0xDD, 0x5B, 0x30}, 0x0A3F},
    {"rnd_chop", "fld_pop", 12, {0xDD, 0x43, 0x08, 0xD9, 0xFC, 0xDF, 0xE0, 0x01, 0xC2, 0xDD, 0x5B, 0x30}, 0x0E3F},
    {"fcom_fnstsw", "loop", 5, {0xD8, 0x53, 0x10, 0xDF, 0xE0}, 0},
    {"fld_fstp_m32", "loop", 6, {0xD9, 0x43, 0x10, 0xD9, 0x5B, 0x20}, 0},
    {"fild_fistp", "loop", 6, {0xDB, 0x43, 0x18, 0xDB, 0x5B, 0x20}, 0},
    {"fld_fsubp", "loop", 5, {0xDD, 0x43, 0x08, 0xDE, 0xE9}, 0},
    {"fsin", "fld_pop", 7, {0xDD, 0x43, 0x08, 0xD9, 0xFE, 0xDD, 0xD8}, 0},
    {"fcos", "fld_pop", 7, {0xDD, 0x43, 0x08, 0xD9, 0xFF, 0xDD, 0xD8}, 0},
    {"fsincos", "fld_pop", 9, {0xDD, 0x43, 0x08, 0xD9, 0xFB, 0xDD, 0xD8, 0xDD, 0xD8}, 0},
    {"fptan", "fld_pop", 9, {0xDD, 0x43, 0x08, 0xD9, 0xF2, 0xDD, 0xD8, 0xDD, 0xD8}, 0},
    {"f2xm1", "fld_pop", 7, {0xDD, 0x43, 0x08, 0xD9, 0xF0, 0xDD, 0xD8}, 0},
    {"fyl2x", "fld_pop", 9, {0xD9, 0xE8, 0xDD, 0x43, 0x08, 0xD9, 0xF1, 0xDD, 0xD8}, 0},
    {"fpatan", "fld_pop", 10, {0xDD, 0x43, 0x00, 0xDD, 0x43, 0x08, 0xD9, 0xF3, 0xDD, 0xD8}, 0},
};

// the routine's bytes (at most X87_CODE); returns their number
inline uint32_t x87_routine(const X87Op &op, uint8_t *out)
{
    static const uint8_t head[] = {0xDD, 0x43, 0x08, 0xDD, 0x43, 0x00, 0xB9, X87_LOOPS, 0, 0, 0};
    static const uint8_t tail[] = {0xDF, 0xE0, 0xDD, 0x5B, 0x20, 0xDD, 0x5B, 0x28, 0xC3};
    uint8_t *p = out;
    if (op.cw) {  // mov word [ebx + 30], cw; fldcw [ebx + 30]
        const uint8_t set[] = {0x66, 0xC7, 0x43, 0x30, (uint8_t)op.cw, (uint8_t)(op.cw >> 8), 0xD9, 0x6B, 0x30};
        memcpy(p, set, sizeof set), p += sizeof set;
    }
    memcpy(p, head, sizeof head), p += sizeof head;
    uint8_t *const loop = p;
    for (int i = 0; i < X87_UNROLL; i++) memcpy(p, op.code, op.len), p += op.len;
    *p++ = 0x49;  // dec ecx
    *p = 0x75, p[1] = (uint8_t)(loop - (p + 2)), p += 2;
    memcpy(p, tail, sizeof tail), p += sizeof tail;
    return (uint32_t)(p - out);
}

}  // namespace jit
}  // namespace x86
