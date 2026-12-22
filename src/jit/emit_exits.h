// Compiler: block exits (inline bodies). A static exit is a patchable branch (linked to its target block by the
// dispatcher) whose fallback stub stores eip and returns to the dispatcher; a dynamic exit looks its target up in
// Jit::fast_ inline.
#pragma once
#include "jit/compiler.h"
#include "jit/block.h"
#include "jit/jit_prof.h"

namespace x86 {
namespace jit {

inline void Compiler::static_exit(uint32_t target)
{
    if (unit && unit->end_of.count(target)) { unit_branch(target); return; }
    PurpScope ps(P_EXIT);
    if (unit && j.profile) fu_left();
    Jit::Block::Exit &e = b->exits[b->nexits++];
    e.owner = b;
    e.target = target;
    e.slot = b_fwd();
    e.stub = here();
    patch(e.slot, e.stub);
    li32(R0, target);
    ppc_stw(R0, RCPU, OFF_EIP);
    li32(R4, (uint32_t)(uintptr_t)&e);
    ppc_stw(R4, RCTX, CTX_LAST);
    li(R3, EXIT_DISPATCH);
    b_to(j.exit_);
}

// funit 3a (jitprof): control leaves the unit, its x87 state can no longer be carried (R0 / R11)
inline void Compiler::fu_left()
{
    li32(R11, (uint32_t)(uintptr_t)g_fu_x87);
    li(R0, 0);
    ppc_stw(R0, R11, 0);
}

// a direct branch to a basic block of the unit (its budget check), patched when it is compiled
inline void Compiler::unit_branch(uint32_t target)
{
    auto l = unit->label.find(target);
    if (l != unit->label.end()) b_to(l->second);
    else unit->fwd[target].push_back(b_fwd());
}

// eip in a register: look the block up inline (Jit::fast_), else the dispatcher
inline void Compiler::dynamic_exit_reg(u32 eipreg)
{
    PurpScope ps(P_RET_LOOKUP);
    if (unit && j.profile) fu_left();
    ppc_stw(eipreg, RCPU, OFF_EIP);
    rlwinm(R3, eipreg, 20, 12, 31);
    ppc_xorx(R3, R3, eipreg, 0);
    static_assert(Jit::fast_mask == 16383, "the dispatcher's lookup index");
    rlwinm(R3, R3, 2, 16, 29);  // (eip ^ eip >> 12) & 16383, times 4
    li32(R4, (uint32_t)(uintptr_t)j.fast_);
    ppc_lwzx(R4, R4, R3);
    ppc_cmpi(0, R4, 0, 0);
    uint32_t *miss1 = bc_fwd(BO_TRUE, CR_EQ);
    ppc_lwz(R5, R4, BLOCK_EIP);
    ppc_cmpl(0, R5, eipreg, 0);
    uint32_t *miss2 = bc_fwd(BO_FALSE, CR_EQ);
    ppc_lwz(R12, R4, BLOCK_CODE);
    mtctr(R12);
    bctr();
    bind(miss1);
    bind(miss2);
    // item 7: the pair's other way (ix ^ 1)
    ppc_xori(R3, R3, 4);
    li32(R4, (uint32_t)(uintptr_t)j.fast_);
    ppc_lwzx(R4, R4, R3);
    ppc_cmpi(0, R4, 0, 0);
    uint32_t *miss3 = bc_fwd(BO_TRUE, CR_EQ);
    ppc_lwz(R5, R4, BLOCK_EIP);
    ppc_cmpl(0, R5, eipreg, 0);
    uint32_t *miss4 = bc_fwd(BO_FALSE, CR_EQ);
    ppc_lwz(R12, R4, BLOCK_CODE);
    mtctr(R12);
    bctr();
    bind(miss3);
    bind(miss4);
    li(R3, EXIT_DISPATCH);
    b_to(j.exit_);
}

}  // namespace jit
}  // namespace x86
