// Compiler: the instruction forms of x87 runs (x87_form) and the lean plan (shared range checks of the loads).
// One instruction of a run: x87/run_step.cpp; entering and leaving runs: x87/comp_run.cpp
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>

#include "common/log.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/compiler.h"
#include "jit/emit_exits.h"
#include "jit/emit_flags.h"
#include "jit/emit_mem.h"
#include "jit/helpers.h"
#include "jit/jit_prof.h"
#include "jit/x87/fast.h"
#include "jit/x87/run_forms.h"

#include <cmath>

namespace x86 {
namespace jit {
// the division / square root forms (k: 6 dst / src, 7 src / dst, as x87_fast's arith)
static int x87_div_kind(const Insn &in, unsigned &k, bool &pop)
{
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7, reg = in.reg;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if ((op == 0 || op == 4) && (reg == 6 || reg == 7)) { k = reg; return op == 0 ? XR_DIV32 : XR_DIV64; }
        if ((op == 2 || op == 6) && (reg == 6 || reg == 7)) { k = reg; return op == 2 ? XR_IDIV32 : XR_IDIV16; }
        return XR_NONE;
    }
    if ((op == 0 || op == 4 || op == 6) && (reg == 6 || reg == 7)) { k = op == 0 ? reg : swap_k[reg]; pop = op == 6; return XR_DIVREG; }
    if (op == 1 && reg == 7 && in.rm == 2) return XR_SQRT;
    return XR_NONE;
}
// the coverage forms (k: pops of a compare; pop: FISTP). fcom / fcomp m32 / m64 / st(i), fcompp, fucom(p) st(i), fucompp,
// fnstsw ax, fild m16 / m32 / m64, fist(p) m16 / m32, fistp m64
static int x87_cover_kind(const Insn &in, unsigned &k, bool &pop)
{
    const unsigned op = in.op & 7, reg = in.reg;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if ((op == 0 || op == 4) && (reg == 2 || reg == 3)) { k = reg - 2; return op == 0 ? XR_COMM32 : XR_COMM64; }
        if ((op == 2 || op == 6) && (reg == 2 || reg == 3)) { k = reg - 2; return op == 2 ? XR_ICOM32 : XR_ICOM16; }
        if (op == 7 && reg == 0) return XR_FILD16;
        if (op == 3 && reg == 0) return XR_FILD32;
        if (op == 7 && reg == 5) return XR_FILD64;
        if (op == 7 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FIST16; }
        if (op == 3 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FIST32; }
        if (op == 7 && reg == 7) { pop = true; return XR_FIST64; }
        return XR_NONE;
    }
    if (op == 0 && (reg == 2 || reg == 3)) { k = reg - 2; return XR_COMREG; }
    if (op == 6 && reg == 3 && in.rm == 1) { k = 2; return XR_COMREG; }  // fcompp
    if (op == 5 && (reg == 4 || reg == 5)) { k = reg - 4; return XR_COMREG; }
    if (op == 2 && reg == 5 && in.rm == 1) { k = 2; return XR_COMREG; }  // fucompp
    if (op == 7 && reg == 4 && in.rm == 0) return XR_FNSTSW;
    if (op == 1 && reg == 7 && in.rm == 4) return XR_RNDINT;
    return XR_NONE;
}
static int x87_run_kind(const Insn &in, unsigned &k, bool &pop)
{
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7, reg = in.reg;
    const bool arith = reg == 0 || reg == 1 || reg == 4 || reg == 5;
    pop = false;
    k = 0;
    if (in.op < 0xD8 || in.op > 0xDF || in.adsize != 4 || in.lock) return XR_NONE;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return XR_NONE;
        if (op == 1 && reg == 0) return XR_LD32;
        if (op == 1 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_ST32; }
        if (op == 5 && reg == 0) return XR_LD64;
        if (op == 5 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_ST64; }
        if ((op == 0 || op == 4) && arith) { k = reg; return op == 0 ? XR_AR32 : XR_AR64; }
        if ((op == 2 || op == 6) && arith) { k = reg; return op == 2 ? XR_IAR32 : XR_IAR16; }
        return XR_NONE;
    }
    if ((op == 0 || op == 4 || op == 6) && arith) { k = op == 0 ? reg : swap_k[reg]; pop = op == 6; return XR_ARREG; }
    if (op == 1 && reg == 0) return XR_FLDREG;
    if (op == 1 && reg == 1) return XR_FXCH;
    if (op == 1 && reg == 4 && in.rm == 0) return XR_CHS;
    if (op == 1 && reg == 4 && in.rm == 1) return XR_ABS;
    if (op == 5 && (reg == 2 || reg == 3)) { pop = reg == 3; return XR_FSTREG; }
    return XR_NONE;
}

// the run form of an x87 instruction (XR_NONE: not one), k and pop as the kind functions above
int x87_form(const Insn &in, unsigned &k, bool &pop)
{
    int kind = x87_run_kind(in, k, pop);
    if (kind == XR_NONE) kind = x87_cover_kind(in, k, pop);
    if (kind == XR_NONE) kind = x87_div_kind(in, k, pop);
    return kind;
}

// the guest registers an integer item of a block run may write (conservative: unknown forms say all)
static uint8_t int_writes(const Insn &in)
{
    const unsigned op = in.op, rmw = in.mod == 3 ? 1u << in.rm : 0, rg = 1u << in.reg;
    const unsigned r8 = in.mod == 3 ? 1u << (in.rm & 3) : 0, g8 = 1u << (in.reg & 3);  // AL..BH: their register
    if (op < 0x40) {
        if ((op & 0x38) == 0x38) return 0;  // cmp
        switch (op & 7) {
        case 0: return (uint8_t)r8;
        case 1: return (uint8_t)rmw;
        case 2: return (uint8_t)g8;
        case 3: return (uint8_t)rg;
        case 4: case 5: return 1;
        default: return 0xFF;
        }
    }
    if (op >= 0x40 && op <= 0x4F) return (uint8_t)(1u << (op & 7));
    if ((op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F) || op == 0xEB || op == 0xE9) return 0;  // H1: side jccs, followed jmps
    if (op >= 0x50 && op <= 0x57) return 1u << 4;
    if (op >= 0x58 && op <= 0x5F) return (uint8_t)(1u << 4 | 1u << (op & 7));
    if (op == 0x68 || op == 0x6A) return 1u << 4;
    if (op == 0x69 || op == 0x6B || op == 0x8A || op == 0x8B || op == 0x8D) return (uint8_t)(op == 0x8A ? g8 : rg);
    if (op == 0x80 || op == 0x82) return in.reg == 7 ? 0 : (uint8_t)r8;
    if (op == 0x81 || op == 0x83) return in.reg == 7 ? 0 : (uint8_t)rmw;
    if (op == 0x84 || op == 0x85 || op == 0x90 || op == 0x9E || op == 0xA2 || op == 0xA3) return 0;
    if (op == 0x86) return (uint8_t)(g8 | r8);
    if (op == 0x87) return (uint8_t)(rg | rmw);
    if (op == 0x88 || op == 0xC6 || op == 0xC0 || op == 0xD0 || op == 0xD2 || op == 0xFE) return (uint8_t)r8;
    if (op == 0x89 || op == 0xC7 || op == 0xC1 || op == 0xD1 || op == 0xD3) return (uint8_t)rmw;
    if (op >= 0x91 && op <= 0x97) return (uint8_t)(1u | 1u << (op & 7));
    if (op == 0x98 || op == 0x9F || op == 0xA0 || op == 0xA1) return 1;
    if (op == 0x99) return 1u << 2;
    if (op >= 0xB0 && op <= 0xB7) return (uint8_t)(1u << (op & 3));
    if (op >= 0xB8 && op <= 0xBF) return (uint8_t)(1u << (op & 7));
    if (op == 0xF6 || op == 0xF7) {
        if (in.reg <= 1) return 0;
        if (in.reg <= 3) return (uint8_t)(op == 0xF6 ? r8 : rmw);
        return op == 0xF6 ? 1 : 5;  // mul / div: eax (edx)
    }
    if (op == 0xFF) return (uint8_t)rmw;
    if (op >= 0x140 && op <= 0x14F) return (uint8_t)rg;
    if (op >= 0x190 && op <= 0x19F) return (uint8_t)r8;
    if (op == 0x1A3) return 0;
    if (op == 0x1BA) return in.reg >= 5 ? (uint8_t)rmw : 0;
    if (op == 0x1AB || op == 0x1B3 || op == 0x1BB || op == 0x1A4 || op == 0x1A5 || op == 0x1AC || op == 0x1AD) return (uint8_t)rmw;
    if (op == 0x1AF || op == 0x1B6 || op == 0x1B7 || op == 0x1BE || op == 0x1BF || op == 0x1BC || op == 0x1BD) return (uint8_t)rg;
    if (op == 0x1C0 || op == 0x1C1) return (uint8_t)(rg | (op == 0x1C0 ? r8 : rmw));
    if (op >= 0x1C8 && op <= 0x1CF) return (uint8_t)(1u << (op & 7));
    return 0xFF;
}

// x87 runs without fastmem: loads with the same base register and no write to it between them share one
// range check at the group's first load (its bail covers the group: nothing of the group has run yet there)
void Compiler::x87_lean_plan(size_t k0, size_t n)
{
    x87_hoist.assign(n, 0), x87_hlo.assign(n, 0), x87_hspan.assign(n, 0);
    if (fastmem_on() || j.excl_redirect_ || j.ram_guest_ != 0) return;
    struct Grp { size_t first; int64_t lo, hi; unsigned cnt; };
    std::vector<std::pair<unsigned, Grp>> grps;  // key: base * 4096 + writes to the base so far
    unsigned wcount[8] = {};
    std::vector<unsigned> key_of(n, ~0u);
    for (size_t i = 0; i < n; i++) {
        const Insn &in = items[k0 + i].in;
        if (in.op >= 0xD8 && in.op <= 0xDF) {
            unsigned k;
            bool pop;
            const int kind = x87_form(in, k, pop);
            if (kind == XR_FNSTSW) { wcount[0]++; continue; }
            unsigned len = 0;
            if (kind == XR_LD32 || kind == XR_AR32 || kind == XR_COMM32 || kind == XR_FILD32 || kind == XR_DIV32 ||
                kind == XR_IAR32 || kind == XR_IDIV32 || kind == XR_ICOM32) len = 4;
            else if (kind == XR_LD64 || kind == XR_AR64 || kind == XR_COMM64 || kind == XR_FILD64 || kind == XR_DIV64) len = 8;
            else if (kind == XR_FILD16 || kind == XR_IAR16 || kind == XR_IDIV16 || kind == XR_ICOM16) len = 2;
            if (!len || in.mod == 3 || in.base < 0 || in.index >= 0 || in.seg != SEG_NONE) continue;
            const unsigned key = (unsigned)in.base * 4096 + wcount[in.base];
            Grp *g = nullptr;
            for (auto &e : grps) if (e.first == key) g = &e.second;
            const int64_t lo = in.disp, hi = (int64_t)in.disp + len;
            if (!g) grps.push_back({key, {i, lo, hi, 1}});
            else g->lo = std::min(g->lo, lo), g->hi = std::max(g->hi, hi), g->cnt++;
            key_of[i] = key;
        } else {
            const uint8_t w = int_writes(in);
            for (unsigned r = 0; r < 8; r++) if ((w >> r) & 1) wcount[r]++;
        }
    }
    for (auto &e : grps) {
        const Grp &g = e.second;
        const int64_t span = g.hi - g.lo;
        if (g.cnt < 2 || span > 32768 || (j.excl_pages_ && span >= (int64_t)j.excl_pages_ * 4096)) continue;
        for (size_t i = 0; i < n; i++) if (key_of[i] == e.first) x87_hoist[i] = 1;
        x87_hoist[g.first] = 2, x87_hlo[g.first] = (int32_t)g.lo, x87_hspan[g.first] = (uint32_t)span;
    }
}

}  // namespace jit
}  // namespace x86
