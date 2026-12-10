// The tier seam: where compiled code comes from. Jit (jit.cpp) owns the code area, the block map (lookup), page
// tracking (invalidate), links between blocks (link / drop) and the dispatcher (Jit::run); a tier turns the guest
// code at one eip into a Block in the code area. Tier 1 (Compiler, one block at a time: compile.cpp and the comp_*
// files) is the only tier; Jit::compile calls it and then registers the block.
// A second tier would plug in next to Tier1::compile and keep to:
//  - abi.h: the block-boundary contract (guest registers in r14-r21, flags as live_out says, x87 state, exits
//    through Jit::exit_ with an EXIT_* code);
//  - block.h: what a Block fills in (code, words, ninsn, end, first_end, dep_ranges, exits);
//  - the code area: code from j.code_.base + j.code_.used; the tier advances code_.used by what it keeps.
// There are no hotness counters and no EXIT_HOT yet: they would change the generated code.
#pragma once

#include "jit/jit.h"

namespace x86 {
namespace jit {

struct Tier1 {
    // compile the block at b->eip into the code area; false: nothing kept (the interpreter runs the instruction)
    static bool compile(Jit &j, Cpu &c, Jit::Block *b);
};

}  // namespace jit
}  // namespace x86
