// Lazy EFLAGS records (Cpu::lf_kind / lf_a / lf_b / lf_r), shared by the JIT tiers: the last flag-producing
// operation and its operands, folded into EFLAGS only when something reads them.
#pragma once
#include "cpu/x86_cpu.h"

namespace x86 {
namespace jit {

// lazy flag kinds (Cpu::lf_kind): op << 2 | log2(size); 0 = EFLAGS is up to date
enum : uint32_t { LF_NONE = 0, LF_ADD = 1, LF_SUB = 2, LF_LOGIC = 3, LF_INC = 4, LF_DEC = 5, LF_SHL = 6, LF_SHR = 7,
                  LF_SAR = 8, LF_ADC = 9, LF_SBB = 10,  // ADC/SBB: carry in = 1 (ADD/SUB + 8)
                  LF_SHLD = 11, LF_SHRD = 12 };          // 32-bit double shifts: a = destination, b = count

// fold a lazy record into EFLAGS (same values as the interpreter, undefined flags included)
inline void materialize(Cpu &c)
{
    // PF: even parity of the low byte; 0x6996 holds the parity of each nibble (__builtin_parity is a libgcc call here)
    auto parity8 = [](uint32_t v) { v = (v ^ (v >> 4)) & 0xF; return !((0x6996u >> v) & 1); };
    uint32_t k = c.lf_kind;
    if (!k) return;
    const unsigned op = k >> 2, size = 1u << (k & 3), bits = size * 8;
    const uint32_t m = size == 4 ? 0xFFFFFFFFu : (1u << bits) - 1, sb = 1u << (bits - 1);
    const uint32_t a = c.lf_a & m, b = c.lf_b & m, r = c.lf_r & m;
    uint32_t f = 0, mask = F_ARITH;
    switch (op) {
    case LF_ADD:
        f = (r < a ? F_CF : 0) | (((a ^ r) & (b ^ r) & sb) ? F_OF : 0) | ((a ^ b ^ r) & 0x10 ? F_AF : 0);
        break;
    case LF_SUB:
        f = (a < b ? F_CF : 0) | (((a ^ b) & (a ^ r) & sb) ? F_OF : 0) | ((a ^ b ^ r) & 0x10 ? F_AF : 0);
        break;
    case LF_ADC:  // add with carry in = 1
        f = (r <= a ? F_CF : 0) | (((a ^ r) & (b ^ r) & sb) ? F_OF : 0) | ((a ^ b ^ r) & 0x10 ? F_AF : 0);
        break;
    case LF_SBB:  // subtract with borrow in = 1
        f = (a <= b ? F_CF : 0) | (((a ^ b) & (a ^ r) & sb) ? F_OF : 0) | ((a ^ b ^ r) & 0x10 ? F_AF : 0);
        break;
    case LF_SHLD: case LF_SHRD: {
        bool cf = op == LF_SHLD ? (a >> (32 - b)) & 1 : (a >> (b - 1)) & 1;
        f = (cf ? F_CF : 0) | (((r ^ a) >> 31) & 1 ? F_OF : 0);
        break;
    }
    case LF_LOGIC: break;
    case LF_INC:
        f = ((a ^ r) & 0x10 ? F_AF : 0) | (r == sb ? F_OF : 0);
        mask = F_ARITH & ~F_CF;
        break;
    case LF_DEC:
        f = ((a ^ r) & 0x10 ? F_AF : 0) | (a == sb ? F_OF : 0);
        mask = F_ARITH & ~F_CF;
        break;
    case LF_SHL: {  // b = count, 1..31
        bool cf = b <= bits ? (a >> (bits - b)) & 1 : 0;
        f = (cf ? F_CF : 0) | ((((r >> (bits - 1)) & 1) ^ cf) ? F_OF : 0);
        break;
    }
    case LF_SHR:
        f = (b <= 32 && ((uint64_t)a >> (b - 1)) & 1 ? F_CF : 0) | ((a >> (bits - 1)) & 1 ? F_OF : 0);
        break;
    case LF_SAR: {
        int32_t sv = size == 4 ? (int32_t)a : size == 2 ? (int16_t)a : (int8_t)a;
        f = ((sv >> (b - 1)) & 1) ? F_CF : 0;
        break;
    }
    default: break;
    }
    f |= (r == 0 ? F_ZF : 0) | ((r & sb) ? F_SF : 0) | (parity8(r) ? F_PF : 0);
    c.eflags = (c.eflags & ~mask) | (f & mask);
    c.lf_kind = 0;
}

}  // namespace jit
}  // namespace x86
