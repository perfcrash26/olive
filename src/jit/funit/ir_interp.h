// A plain interpreter for the function-unit IR (ir.h): the reference the lift is tested with (olive_run
// OLIVE_FUNIT_CHECK compares it with the x86 interpreter on the same guest state). Host tests only; slow.
#pragma once
#include <stdint.h>

#include "cpu/x86_cpu.h"
#include "jit/funit/ir.h"

namespace x86 {
namespace funit {

struct IrRun {
    enum Why { EXIT, LIMIT, FAULT, MMIO, UNSUPPORTED } why = EXIT;  // MMIO: a load / store outside guest RAM; UNSUPPORTED: a location the interpreter does not model yet (the test skips both)
    uint64_t insns = 0;  // guest instructions run (Marks passed)
};

// run f from c.eip (one of its blocks) until it leaves the function, max_insns guest instructions ran, or an
// interpreted instruction faulted. c.eip is the next instruction; the lazy flag record may be pending (lf_kind)
// executions of Op::Interp by opcode: index (op & 0x3FF) << 3 | modrm reg (the Interp's imm)
extern uint64_t ir_interp_hist[8192];
extern uint64_t ir_traps_hist[8192];  // guards that failed (Op::Trap), by opcode as ir_interp_hist
extern uint64_t ir_op_counts[256];   // executions by Op (statistics: work per guest instruction)
IrRun run_ir(const IrFunc &f, Cpu &c, uint64_t max_insns);

// the IR's x87 rounding semantics (the backend calls these): FErr and FBad of r as a op b (FK_*)
uint32_t ir_ferr(unsigned k, double a, double b, double r);
uint32_t ir_fbad(unsigned k, double a, double b, double r);

// step 6b: the lazy x87 status word. b: the word without the run's PE / C1; s: the sum of |errors| (PE when nonzero);
// e, v: the last rounding error and its reference (C1 when e is nonzero and its sign differs from v's). An x87 op
// that does not round clears C1 (e = 0); a compare sets C3 C2 C0 (b). x87_sw_make is the word: ir_ferr's rule once
struct X87Lazy { uint32_t b; double s, v, e; };
inline X87Lazy x87_lazy_fresh(uint32_t w) { return {w, 0.0, 0.0, 0.0}; }
inline X87Lazy x87_lazy_plain(X87Lazy x) { return {x.b & ~0x200u, x.s, 0.0, 0.0}; }
inline X87Lazy x87_lazy_cc(X87Lazy x, uint32_t cc) { return {(x.b & ~0x4700u) | cc, x.s, 0.0, 0.0}; }
X87Lazy x87_lazy_round(X87Lazy x, double e, double ref);
uint32_t x87_sw_make(const X87Lazy &x);
// the rounding error of r as a op b (FK_*: ir_ferr's formulas) and *ref, the value whose sign C1 compares with:
// r (add, sub, mul, fst m32), a (div, fist), +1 (sqrt: C1 when the error is negative)
// a rounded to an integer by the control word's RC (FRoundI)
double ir_fround(double a, uint32_t cw);
double ir_ferr_value(unsigned k, double a, double b, double r, double *ref);

}  // namespace funit
}  // namespace x86
