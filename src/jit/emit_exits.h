// Compiler: block exits (inline bodies). A static exit is a patchable branch (linked to its target block by the
// dispatcher) whose fallback stub stores eip and returns to the dispatcher; a dynamic exit looks its target up in
// Jit::fast_ inline.
#pragma once
#include "jit/compiler.h"
#include "jit/block.h"

namespace x86 {
namespace jit {

inline void Compiler::static_exit(uint32_t target)
{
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

// eip in a register: look the block up inline (Jit::fast_), else the dispatcher
inline void Compiler::dynamic_exit_reg(u32 eipreg)
{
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
    li(R3, EXIT_DISPATCH);
    b_to(j.exit_);
}

}  // namespace jit
}  // namespace x86
