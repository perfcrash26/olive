// Flags lowering (lower.cpp): an SSA-form unit's FLAGS values become I32 components (the lazy record's kind, a, b, r
// and the arithmetic EFLAGS bits under it; locations L_LFK..L_EFL), conditions on a known kind CondK. After it the
// unit has no FLAGS value: what the backend allocates is I32, F64 and V128.
#pragma once
#include <string>

#include "jit/funit/ir.h"

namespace x86 {
namespace funit {

// false (*err: why): the result did not verify
bool lower_flags(IrFunc &f, std::string *err);
// step 6b: the lazy x87 status word (X87S) -> L_FSWI's word and three F64 parts (lower.cpp LowerX87); after lower_flags
bool lower_x87(IrFunc &f, std::string *err);
// parameters with one value or one constant as every argument replaced by it, then dead code removed (SSA form)
void cleanup(IrFunc &f);
// step 6a (opt.cpp): value numbering, FOk facts from earlier guards, folding, repeated traps dropped; then cleanup
void optimize(IrFunc &f);
// F1a.2 (opt.cpp rule 5): value checks the x87 value ranges prove; off with env OLIVE_FUNIT_NORANGES (A/B, tests).
// g_range_drops counts the checks dropped (tests; not thread-safe, statistics only)
extern bool g_opt_ranges;
extern uint32_t g_range_drops;
// F1b (opt.cpp rule 6): known-zero bits through block parameters, dominator-scoped numbering and trap dedup; off with
// env OLIVE_FUNIT_NOGLOBAL. g_global_drops counts Traps dropped across blocks (tests; statistics only)
extern bool g_opt_global;
extern uint32_t g_global_drops;

}  // namespace funit
}  // namespace x86
