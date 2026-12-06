// x87 fast path (cpu/jit/x87_fast.cpp): true if the instruction ran with the interpreter's exact results,
// false if a guard failed and nothing changed (the caller runs the interpreter).
#pragma once
#include <stdint.h>

#include "cpu/x86_decode.h"

namespace x86 {
struct Cpu;
namespace jit {
// addr: effective address of a memory operand (segment base 0); eip: the instruction (FPU last-instruction pointer)
bool x87_fast(Cpu &c, const Insn &in, uint32_t addr, uint32_t eip);
extern uint64_t g_x87_fld32_why[4];  // fld m32 refusals: unmasked exceptions, stack full, not RAM, NaN / inf / denormal
// x87 runs (Jit::x87_runs): the prologue check (control word 53-bit nearest masked, tags; masks = need full | need
// empty << 8 | load << 16, slots relative to TOP; loaded values to s[3 + r]) and the commit of a run's state (desc: 2 bits a
// slot 1 write s[3 + r] 2 empty, << 16 TOP delta, bit 19 C1 from s[1] / s[2], bit 20 a guard bailed; ptr = fop | has a memory
// operand << 16 | SS << 17; s[0] != 0: PE). Stats: commits, bails, prologue refusals
uint32_t x87_run_enter(Cpu &c, uint32_t masks, double *s);
extern uint32_t g_x87_check_bad, g_x87_live_syncs, g_x87_live_slots;  // IR4 slice 1a check mode: syncs that found a different F80
void x87_live_sync(Cpu &c, double *s, bool check);  // the live copy folded back into Cpu.fpu.st
void x87_run_commit(Cpu &c, uint32_t desc, uint32_t ptr, uint32_t fip, uint32_t fdp, const double *s);
extern uint64_t g_x87_run_stats[3];
// put the host FPU in the mode the fast paths assume (round to nearest); call on the JIT thread before running
void x87_fast_enter();
// E2: the correctly rounded double square root of a positive normal double in [2^-1000, 2^1000] (frsqrte, Newton
// steps with fmadd, then the exact residual a - c * c picks among the three neighbours; sqrt never lands on a
// midpoint), with inexact and rounded-up flags as softfloat's f64_sqrt would give. false: out of range (the caller
// uses softfloat). g_x87_fast_sqrt off (marker nofastsqrt): fsqrt keeps the softfloat path.
bool sqrt_exact(double a, double &r, bool &inexact, bool &up);
extern bool g_x87_fast_sqrt;
// once, before the first use (x87_fast_enter): sqrt_exact against softfloat on 4096 values; any difference (an
// emulator whose fmadd is not fused, e.g. Cemu) turns it off. 1 passed, 0 failed (off), -1 not run
extern int g_x87_fast_sqrt_selftest;
}  // namespace jit
}  // namespace x86
