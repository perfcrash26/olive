// The C functions generated code calls (helpers.cpp, natives.cpp), and the context they share with the
// dispatcher (one Jit per process: g_h.jit).
#pragma once
#include <stdint.h>

#include "cpu/x86_decode.h"
#include "jit/block.h"

namespace x86 {
namespace jit {

struct HelperCtx {
    Jit *jit;
    Jit::Block *running;   // block whose store is in progress (self-modification check)
    bool hit_running;
    uint64_t tsc_base;     // c.tsc + budget at run() entry: tsc = tsc_base - exact budget left
};
extern HelperCtx g_h;

// the C helpers (helpers.cpp, natives.cpp): Cpu * first, results in r3 (r3:r4 for 64 bits)
uint32_t h_read(Cpu *c, uint32_t a, uint32_t n);
uint32_t h_write(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running);
// E1: an MMX 8-byte store (movq m64, mm / movntq) off the fast path: as h_interp's result (0 done, 1 fault with eip at
// the instruction, 2 done but the running block was dropped, eip = next); TOP = 0, all tags valid as any MMX op
uint32_t h_store64(Cpu *c, uint32_t a, uint32_t hi, uint32_t lo, Jit::Block *running, uint32_t next);
// W5: a bare store site faulted: patch it to its checked copy, then h_write
uint32_t h_write_patch(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running, uint32_t site, uint32_t checked, uint32_t eip);
uint32_t h_div64(Cpu *c, uint32_t v, uint32_t sign);  // EDX:EAX / v without the interpreter; 0: #DE (the interpreter's path)
uint32_t h_interp(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in);
// funit step 5a (funit/backend.cpp): the deopt routine's C part. site: a Jit::Block::DeoptSite; writes the site's
// state map into Cpu from the saved registers (Ctx::dsave / dfsave / spill / fspill), runs its instruction if it
// has one, sets Cpu::eip and the budget; returns the exit code
uint32_t h_deopt(Cpu *c, Jit::Ctx *x, const void *site);
// emits the slow-memory routine of IR units at g_emit (jit.cpp)
void emit_slow_routine(bool wr, const Jit::SegWindow &seg, uint32_t ram_size = 0, bool views = false);
uint32_t h_string(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in, uint32_t len_rep);
uint32_t h_cond(Cpu *c, uint32_t cc);
void h_materialize(Cpu *c);
uint32_t h_spin(Cpu *c, Jit::Ctx *x, uint32_t eip);
uint32_t h_bench_cap(Cpu *c, uint32_t eip);  // I5 harness capture (Jit::bench_targets); nonzero: leave run() at this block's entry
uint32_t h_x87(Cpu *c, const Insn *in, uint32_t addr, uint32_t eip);
uint64_t h_cvt_f2i(Cpu *c, uint32_t bits, uint32_t trunc);
uint32_t h_cvtsi2ss(Cpu *c, uint32_t iv, uint32_t xreg);
uint32_t h_sse_un(Cpu *c, const uint32_t *src, uint32_t desc);
uint32_t h_fnstsw(Cpu *c);
uint32_t h_native(Cpu *c, uint32_t idx, uint32_t budget);  // 0: refused; ~0: done (entry block charged); else instructions

}  // namespace jit
}  // namespace x86
