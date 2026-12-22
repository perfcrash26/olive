// Compiler: SSE (Cpu::xmm) through the emitter both tiers share (sse_emit.h)
#include "jit/compiler.h"
#include "jit/emit_mem.h"
#include "jit/jit_prof.h"
#include "jit/sse_emit.h"

namespace x86 {
namespace jit {

struct Compiler::SseHost {
    Compiler &c;
    const Item &it;
    static constexpr u32 A = T0, D = T1;
    void ea(const Insn &in) { c.ea(in); }
    void fast_range(u32 a, unsigned n, bool store, std::vector<uint32_t *> &slow) { c.fast_range(a, n, store, slow); }
    void load4(std::vector<uint32_t *> &) { c.load(4, T0, T1); }  // its own slow path (deferred)
    void store4(std::vector<uint32_t *> &) { c.store(4, T0, T1); }
    u32 def(unsigned n) { return c.def(n); }
    void flags_set() { c.fstate = F_EFLAGS; }
    void call(const void *fn) { jit::call(fn); }
    void interp(const Insn &in)
    {
        c.sync();
        c.interp_call(it);
        const unsigned o = in.op;
        if (o == 0x12C || o == 0x12D || o == 0x150) c.reload();  // the others leave the general registers alone
    }
};

// false: the interpreter runs the instruction (emit routes every SSE opcode here)
bool Compiler::sse(const Item &it)
{
    SseHost h{*this, it};
    return SseEmit<SseHost>(h).emit(it.in);
}

}  // namespace jit
}  // namespace x86
