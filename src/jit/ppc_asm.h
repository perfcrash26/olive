// PowerPC code emission for the x86 JIT: the nullDCe encoders (third_party/ppcemit) writing into a code buffer,
// plus the pseudo-instructions and branch fixups the JIT needs. Encodings used here are checked against GNU as
// (tests/ppc/encodings.cpp).
#pragma once
#include <stdint.h>

typedef uint32_t u32;

namespace x86 {
namespace jit {
extern uint32_t *g_emit;  // next instruction slot of the code being emitted
extern bool g_range_error; // a branch did not reach its target (the block is discarded)
// debugging (code dumps, Jit::purp_on): what emitted words are for, both tiers (the sampler books time by it)
enum Purp : uint8_t {
    P_BODY = 0,       // the guest instruction's own work
    P_BUDGET,         // the slice budget check at a block start and its stub
    P_REENTRY,        // tier 2: a fresh entry (entry block, return site): its extra budget check, cr7, the x87 base
    P_COMMIT_GPR,     // guest state into its canonical place before an exit / helper: GPRs (r14-r21)
    P_COMMIT_FLAGS,   //   the flags record / EFLAGS
    P_COMMIT_FPU,     //   x87 (F80 slots, TOP, tags, sw, last-instruction fields) and MMX
    P_RELOAD_GPR,     // guest state from its canonical place after an entry / helper: GPRs
    P_RELOAD_FLAGS,   //   flags
    P_RELOAD_FPU,     //   x87 (F80 -> double, TOP, tags, cw) and MMX; tier 1: x87 run enter
    P_EXIT,           // a static exit (linked branch) and its stub, leave()
    P_RET_LOOKUP,     // a dynamic exit: the fast[] lookup (ret, indirect jumps / calls)
    P_HELPER,         // a host helper call (arguments, call, saves around it)
    P_INTERP,         // an interpreter fallback (h_interp / h_string) and its leave
    P_GUARD,          // a guard's check (value / range tests that send the instruction to the interpreter)
    P_X87_STATUS,     // x87 status bookkeeping: rounding errors (PE / C1), cw checks
    P_N
};
// recorded as (word offset from the block's code, purpose) at each change while g_purp is set (core 1 only, as g_emit)
struct PurpRec {
    uint32_t w;
    uint8_t p;
};
struct PurpLog;
extern PurpLog *g_purp;
void purp_set(uint8_t p);  // jit.cpp; no-op while g_purp is null
uint8_t purp_cur();
// the words emitted in this scope have purpose p (nested scopes restore the outer purpose)
struct PurpScope {
    uint8_t old;
    explicit PurpScope(uint8_t p) : old(purp_cur()) { purp_set(p); }
    ~PurpScope() { purp_set(old); }
};
}  // namespace jit
}  // namespace x86

static inline void ppc_emit(u32 insn) { *x86::jit::g_emit++ = insn; }

#include "../../third_party/ppcemit/ppc_emit.h"

namespace x86 {
namespace jit {

// register names
enum : u32 { R0 = 0, SP = 1, R3 = 3, R4, R5, R6, R7, R8, R9, R10, R11, R12 };
// SPR fields as the encoders take them (the two 5-bit halves swapped)
enum : u32 { SPR_XER = 1 << 5, SPR_LR = 8 << 5, SPR_CTR = 9 << 5 };
// BO values
enum : u32 { BO_FALSE = 4, BO_TRUE = 12, BO_ALWAYS = 20 };
// CR0 bits
enum : u32 { CR_LT = 0, CR_GT = 1, CR_EQ = 2, CR_SO = 3 };

inline void li(u32 d, int32_t v) { ppc_addi(d, 0, (u32)v); }
inline void li32(u32 d, uint32_t v)
{
    if ((int32_t)v >= -32768 && (int32_t)v < 32768) { li(d, (int32_t)v); return; }
    ppc_addis(d, 0, v >> 16);
    if (v & 0xFFFF) ppc_ori(d, d, v & 0xFFFF);
}
inline void mr(u32 d, u32 s) { if (d != s) ppc_orx(d, s, s, 0); }
inline void addi32(u32 d, u32 a, int32_t v)  // d = a + v (a != r0)
{
    if (v >= -32768 && v < 32768) { if (v || d != a) ppc_addi(d, a, (u32)v); return; }
    int32_t hi = (v + 0x8000) >> 16;
    ppc_addis(d, a, (u32)hi);
    if ((int16_t)(v & 0xFFFF)) ppc_addi(d, d, (u32)(v & 0xFFFF));
}
inline void rlwinm(u32 a, u32 s, u32 sh, u32 mb, u32 me) { ppc_rlwinmx(a, s, sh, mb, me, 0); }
inline void mtctr(u32 s) { ppc_mtspr(SPR_CTR, s); }
inline void bctrl() { ppc_bcctrx(BO_ALWAYS, 0, 1); }
inline void bctr() { ppc_bcctrx(BO_ALWAYS, 0, 0); }
inline void blr() { ppc_bclrx(BO_ALWAYS, 0, 0); }
inline void mflr(u32 d) { ppc_mfspr(d, SPR_LR); }
inline void mtlr(u32 s) { ppc_mtspr(SPR_LR, s); }

// call a host function by absolute address (code areas are far from the executable: no bl)
inline void call(const void *fn)
{
    PurpScope ps(P_HELPER);
    li32(R12, (uint32_t)(uintptr_t)fn);
    mtctr(R12);
    bctrl();
}

// forward / backward branches inside one block
struct Label {
    uint32_t *at = nullptr;  // bound position
};
inline uint32_t *here() { return g_emit; }
// conditional branch to a label bound later: returns the slot to patch
inline uint32_t *bc_fwd(u32 bo, u32 bi)
{
    uint32_t *p = g_emit;
    ppc_bcx(bo, bi, 0, 0, 0);
    return p;
}
inline uint32_t *b_fwd()
{
    uint32_t *p = g_emit;
    ppc_bx(0, 0, 0);
    return p;
}
// point a branch at `target`
inline void patch(uint32_t *br, const uint32_t *target)
{
    int32_t d = (int32_t)((const uint8_t *)target - (const uint8_t *)br);
    if ((*br >> 26) == 18) {
        if (d < -(1 << 25) || d >= (1 << 25)) g_range_error = true;
        *br = (*br & 0xFC000003u) | ((uint32_t)d & 0x03FFFFFCu);
    } else {
        if (d < -32768 || d >= 32768) g_range_error = true;
        *br = (*br & 0xFFFF0003u) | ((uint32_t)d & 0xFFFCu);
    }
}
inline void bind(uint32_t *br) { patch(br, g_emit); }
inline void b_to(const uint32_t *target)
{
    uint32_t *p = b_fwd();
    patch(p, target);
}

}  // namespace jit
}  // namespace x86
