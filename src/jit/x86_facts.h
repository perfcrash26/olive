// Facts about x86 instructions the compilers use, with no PowerPC in them: which flags an instruction reads and
// writes (the flag liveness pass and FlagScan), which instructions end a block, and condition evaluation on
// EFLAGS (the dispatcher and the helpers).
#pragma once
#include <stdint.h>

#include "cpu/x86_cpu.h"
#include "cpu/x86_decode.h"

namespace x86 {
namespace jit {

// condition code cc (the low nibble of jcc / setcc / cmovcc) on EFLAGS
inline bool eval_cc(const Cpu &c, unsigned cc)
{
    auto fl = [&](uint32_t f) { return (c.eflags & f) != 0; };
    bool r;
    switch (cc >> 1) {
    case 0: r = fl(F_OF); break;
    case 1: r = fl(F_CF); break;
    case 2: r = fl(F_ZF); break;
    case 3: r = fl(F_CF) || fl(F_ZF); break;
    case 4: r = fl(F_SF); break;
    case 5: r = fl(F_PF); break;
    case 6: r = fl(F_SF) != fl(F_OF); break;
    default: r = fl(F_ZF) || (fl(F_SF) != fl(F_OF)); break;
    }
    return (cc & 1) ? !r : r;
}

struct FlagUse {
    uint32_t reads, writes;
};
inline uint32_t cc_reads(unsigned cc)
{
    static const uint32_t t[8] = {F_OF, F_CF, F_ZF, F_CF | F_ZF, F_SF, F_PF, F_SF | F_OF, F_ZF | F_SF | F_OF};
    return t[(cc >> 1) & 7];
}
// the MMX integer forms Compiler::mmx_ext compiles: movd, padd / psub (plain and
// saturating), shifts, logic, punpcklbw / punpckhbw, packs, compares, pmullw / pmulhw / pmulhuw / pmaddwd
inline bool mmx_ext_op(unsigned o)
{
    switch (o) {
    case 0x160: case 0x163: case 0x164: case 0x165: case 0x166: case 0x167: case 0x168: case 0x16B: case 0x16E:
    case 0x171: case 0x172: case 0x173: case 0x174: case 0x175: case 0x176: case 0x17E:
    case 0x1D1: case 0x1D2: case 0x1D3: case 0x1D5: case 0x1D8: case 0x1D9: case 0x1DB: case 0x1DC: case 0x1DD: case 0x1DF:
    case 0x1E1: case 0x1E2: case 0x1E4: case 0x1E5: case 0x1E8: case 0x1E9: case 0x1EB: case 0x1EC: case 0x1ED: case 0x1EF:
    case 0x1F1: case 0x1F2: case 0x1F3: case 0x1F5: case 0x1F8: case 0x1F9: case 0x1FA: case 0x1FC: case 0x1FD: case 0x1FE:
        return true;
    default: return false;
    }
}
// fcomi / fucomi and their popping forms (helpers.cpp)
bool x87_writes_eflags(const Insn &in);
inline FlagUse flag_use(const Insn &in)
{
    const unsigned o = in.op;
    if (mmx_ext_op(o)) return {0, 0};  // MMX: no flags
    if (o < 0x40 && (o & 7) < 6 && o != 0x0F) {  // ALU forms
        unsigned a = o >> 3;
        return {a == 2 || a == 3 ? F_CF : 0u, F_ARITH};
    }
    if (o >= 0x40 && o <= 0x4F) return {0, F_ARITH & ~F_CF};
    if (o >= 0x70 && o <= 0x7F) return {cc_reads(o & 15), 0};
    if (o >= 0x180 && o <= 0x18F) return {cc_reads(o & 15), 0};
    if (o >= 0x190 && o <= 0x19F) return {cc_reads(o & 15), 0};
    if (o >= 0x140 && o <= 0x14F) return {cc_reads(o & 15), 0};
    switch (o) {
    case 0x80: case 0x81: case 0x83: return {in.reg == 2 || in.reg == 3 ? F_CF : 0u, F_ARITH};
    case 0x84: case 0x85: case 0xA8: case 0xA9: return {0, F_ARITH};
    case 0xF6: case 0xF7:
        if (in.reg == 0 || in.reg == 1) return {0, F_ARITH};  // test
        if (in.reg == 2) return {0, 0};                       // not
        if (in.reg == 3) return {0, F_ARITH};                 // neg
        // mul/imul/div; div and idiv read everything: a divide error (#DE) sees exact flags
        return {F_ARITH, F_ARITH};
    case 0xFE: case 0xFF:
        if (in.reg <= 1) return {0, F_ARITH & ~F_CF};
        return {0, 0};  // call / jmp / push
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
        bool imm = o == 0xC0 || o == 0xC1, one = o == 0xD0 || o == 0xD1;
        unsigned cnt = one ? 1 : imm ? (in.imm & 31) : 32;  // CL: unknown, may be 0 (flags kept)
        if (in.reg >= 4) {
            if (cnt == 0) return {0, 0};
            if (cnt == 32) return {F_ARITH, F_ARITH};  // keeps flags when CL & 31 == 0
            return {0, F_ARITH};
        }
        return {F_ARITH, F_CF | F_OF};  // rotates
    }
    case 0x1AF: case 0x69: case 0x6B: return {0, F_CF | F_OF};
    case 0x1BC: case 0x1BD: return {0, F_ZF};
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB: case 0x1BA: return {0, F_CF};
    case 0x82: return {in.reg == 2 || in.reg == 3 ? F_CF : 0u, F_ARITH};
    case 0x1A4: case 0x1AC: return {0, (in.imm & 31) ? F_ARITH : 0u};
    case 0x1A5: case 0x1AD: return {F_ARITH, F_ARITH};  // CL may be 0 (flags kept)
    case 0x150: case 0x151: case 0x152: case 0x153: case 0x154: case 0x155: case 0x156: case 0x157: return {0, 0};
    case 0x112: case 0x113: case 0x114: case 0x115: case 0x116: case 0x117: case 0x1C6: return {0, 0};
    case 0x12A: case 0x12C: case 0x12D: case 0x15D: case 0x15F: case 0x1C2: return {0, 0};
    case 0x12E: case 0x12F: return {0, F_ARITH};
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        if (in.mod == 3 && (o == 0xDA || o == 0xDB) && in.reg < 4) return {F_ARITH, 0};  // fcmov
        if (x87_writes_eflags(in)) return {0, F_ARITH};                                // fcomi / fucomi
        return {0, 0};
    case 0x98: return {0, 0};
    case 0x9B: return {0, 0};  // fwait
    // no flag effects
    case 0x88: case 0x89: case 0x8A: case 0x8B: case 0x8D: case 0xC6: case 0xC7: case 0x1B6: case 0x1B7: case 0x1BE:
    case 0x1BF: case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57: case 0x58:
    case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0x68: case 0x6A: case 0x8F:
    case 0x90: case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: case 0x87: case 0x99:
    case 0xC2: case 0xC3: case 0xC9: case 0xE8: case 0xE9: case 0xEB: case 0xA0: case 0xA1: case 0xA2: case 0xA3:
    case 0x110: case 0x111: case 0x128: case 0x129: case 0x12B: case 0xA4: case 0xA5: case 0xAA: case 0xAB:
    case 0x158: case 0x159: case 0x15C: case 0x15E:
    case 0x16F: case 0x17F: case 0x170: case 0x161: case 0x162: case 0x169: case 0x16A:  // MMX (mmx_op)
    case 0x1E7: case 0x177: case 0x118:  // movntq, emms, prefetch
    case 0x1AE:  // sfence, ldmxcsr, stmxcsr, fxsave, fxrstor
        return {0, 0};
    default:
        if (o >= 0xB0 && o <= 0xBF) return {0, 0};
        return {F_ARITH, 0};  // unknown: assume it reads everything, writes nothing
    }
}

inline bool is_control_flow(const Insn &in)
{
    const unsigned o = in.op;
    if ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F) || (o >= 0xE0 && o <= 0xE3)) return true;
    switch (o) {
    case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xC2: case 0xC3: case 0xCA: case 0xCB: case 0xCC: case 0xCD:
    case 0xCE: case 0xCF: case 0x9A: case 0xF4: case 0x10B: case 0x1A2: case 0x130: case 0x132:
        return true;  // + ud2, cpuid, wrmsr/rdmsr: end the block (rare, may stop the machine)
    case 0xFF: return in.reg >= 2 && in.reg <= 5;
    default: return false;
    }
}

}  // namespace jit
}  // namespace x86
