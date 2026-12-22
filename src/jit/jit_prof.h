// Profile-mode counters that generated code and the C helpers bump (Jit::profile, the jitprof reports in
// jit.cpp): x87 state chains between runs and flag materializations by cause.
#pragma once
#include <stdint.h>

#include "cpu/x86_decode.h"

namespace x86 {
namespace jit {

// IR4 step 0 (jitprof): would the x87 state stay live from one run's commit to the next run's start?
// [0] live flag (set by a run's commit, cleared by the first reader of Cpu.fpu), [1] run starts with it set,
// [2] run starts without it, [3 + kind] chain breaks by kind (X87CH_*), [14] prologue / [15] commit instructions
// executed (low words; the high words in g_x87ch_hi)
enum { X87CH_FALLBACK, X87CH_HELPER, X87CH_MMX, X87CH_FSAVE, X87CH_DISPATCH, X87CH_RUNEXIT, X87CH_INLINE, X87CH_N };
extern uint32_t g_x87ch[16];
// funit step 3a (jitprof): [0] the unit whose x87 run committed last (0: none, or control left that unit since),
// [1] that commit's instructions, [2] run starts in the same unit with that state still live, [3] their prologue +
// the previous commit's instructions (what carrying the model across the edge would save); low words
extern uint32_t g_fu_x87[4];
void x87ch_break(int kind);
int x87ch_reader_kind(const Insn &in, bool interp);  // -1: does not read Cpu.fpu
// flag folding by cause (jitprof, FLAGMAT lines): [0] emitted call_materialize by consuming opcode, [1] emitted h_cond
// by consuming opcode, [2] C folds of a pending record by opcode (x87 helper / interpreter; 510 run() exit, 511
// dispatcher), [3] the record folded: 0..15 its kind >> 2, 16 EFLAGS current, 17 unknown (+32: the h_cond sites)
extern uint32_t g_flagprof[4][512];

}  // namespace jit
}  // namespace x86
