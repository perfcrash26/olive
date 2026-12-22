// The generated-code ABI: the PowerPC registers generated code keeps the guest state in, the Cpu / Ctx field offsets
// baked into it, and the block-boundary contract every compiled block (tier 1, or a later tier) keeps:
//  - on entry and at every exit the x86 GPRs are in r14-r21 (Cpu::r is stale while generated code runs: the entry
//    trampoline loads them, the exit trampoline stores them); RBUDGET holds the instructions left in the slice,
//    already charged for the block being entered (its entry check subtracts its own count);
//  - the flags are in Cpu::eflags / lf_* (a lazy record, cpu/x86_lazyflags.h) whenever a successor may read them;
//  - the x87 stack is in Cpu::fpu (x87 runs keep it in FPRs inside a block only and commit it at every way out);
//    XMM / MMX are in Cpu; r22-r26 and the FPRs are not live across a boundary;
//  - exits branch to the exit trampoline (Jit::exit_) with r3 = EXIT_*, Cpu::eip set, and Ctx::last_exit = the
//    Jit::Block::Exit to link (static exits) or 0.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "jit/jit.h"
#include "jit/ppc_asm.h"

namespace x86 {
namespace jit {

// why generated code returned to the dispatcher (r3 at the exit trampoline)
enum : uint32_t { EXIT_DISPATCH = 0, EXIT_FAULT = 1, EXIT_BUDGET = 2 };

// generated-code register assignment
enum : u32 {
    RG0 = 14,            // x86 EAX..EDI cached in r14..r21
    T0 = 22, T1 = 23, T2 = 24, T3 = 25, T4 = 26,  // temporaries that survive helper calls
    RCTX = 27, RPAGES = 28, RRAM = 29, RBUDGET = 30, RCPU = 31,
};

#define CPU_OFF(f) ((uint32_t)offsetof(Cpu, f))
static const uint32_t OFF_R = CPU_OFF(r), OFF_EIP = CPU_OFF(eip), OFF_EFLAGS = CPU_OFF(eflags),
                      OFF_LFK = CPU_OFF(lf_kind), OFF_LFA = CPU_OFF(lf_a), OFF_LFB = CPU_OFF(lf_b),
                      OFF_LFR = CPU_OFF(lf_r), OFF_FAULT = CPU_OFF(fault), OFF_SEGBASE = CPU_OFF(segbase),
                      OFF_XMM = CPU_OFF(xmm), OFF_MXCSR = CPU_OFF(mxcsr), OFF_FST = CPU_OFF(fpu.st),
                      OFF_FCW = CPU_OFF(fpu.cw), OFF_FSW = CPU_OFF(fpu.sw), OFF_FTOP = CPU_OFF(fpu.top),
                      OFF_FEMPTY = CPU_OFF(fpu.empty), OFF_FOP = CPU_OFF(fpu.fop), OFF_FCS = CPU_OFF(fpu.fcs),
                      OFF_FDS = CPU_OFF(fpu.fds), OFF_FIP = CPU_OFF(fpu.fip), OFF_FDP = CPU_OFF(fpu.fdp),
                      OFF_SEL = CPU_OFF(sel);
static_assert(sizeof(F80) == 16, "F80 layout: sig at 0, se at 8");
static const uint32_t CTX_BUDGET = offsetof(Jit::Ctx, budget), CTX_LAST = offsetof(Jit::Ctx, last_exit), CTX_HOT = offsetof(Jit::Ctx, hot),
                      CTX_SCR = offsetof(Jit::Ctx, scratch), CTX_X87 = offsetof(Jit::Ctx, x87),
                      CTX_SPIN = offsetof(Jit::Ctx, spin_ctr), CTX_RRAM = offsetof(Jit::Ctx, rram),
                      CTX_RPAGES = offsetof(Jit::Ctx, rpages);
// x87 run constants, kept in f14-f18 while generated code runs (the trampoline loads them): result range limits
// (inside them the fused error terms are exact and nothing overflows or underflows), 0, the float range
extern const double g_x87k[5];

}  // namespace jit
}  // namespace x86
