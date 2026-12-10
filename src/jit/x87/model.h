// The x87 run model: what a run (consecutive x87 instructions, and in block runs the integer code between them)
// knows at each instruction while it is compiled: which stack slots are in FPRs, the virtual TOP, the value ranges
// the lean code relies on, and the cold-path records (bails, small results, refusals) emitted after the block body.
// Used by the run compilers (x87/comp_run.cpp, x87/comp_block.cpp) and the stubs (compile.cpp).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <vector>

#include "jit/ppc_asm.h"

namespace x86 {
namespace jit {

// ---- x87 runs (x87_run): consecutive x87 instructions with the register stack as doubles in f1-f8.
// Slots are relative to TOP at the start of the run. f0, f9, f10 temporaries; f11 / f12 the last rounded value
// and its exact error (C1); f13 the sum of |errors| (PE); f14-f18 constants (g_x87k).
struct X87Model {
    uint8_t state[8] = {};  // 0 untouched (in memory), 1 value in fpr[], 2 empty, 3 empty with its old value in fpr[]
    // (a pop leaves the register's contents: FSAVE / FXSAVE see them)
    uint8_t fpr[8] = {};
    unsigned vt = 0;        // virtual TOP
    uint32_t pool = 0;      // bit n: fN in use (f19-f26)
    static constexpr uint8_t base = 19;  // the first value FPR (f19-f26: callee-saved, helper calls keep them)
    uint8_t need_full = 0, need_empty = 0, load = 0;
    bool c1_pair = false, has_mem = false, mem_ss = false, any = false;
    bool cc_set = false;    // a compare ran: C3 C2 C0 are in the context slot (CTX_X87 + 100)
    bool rc_dep = false;    // a form whose result depends on the rounding control / precision (arithmetic, m32 stores,
                            // fist, fild m64): the entry needs the standard control word; else masked exceptions do
    uint32_t fop = 0, fip = 0;
    // lean code (x87/comp_run.cpp): each value FPR's range, nonzero values only (a value may always be
    // zero): 2^lo <= |v| <= 2^hi, v a multiple of 2^q. Default: any normal double (a preloaded register)
    int16_t lo[8] = {-1022, -1022, -1022, -1022, -1022, -1022, -1022, -1022};
    int16_t hi[8] = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
    int16_t q[8] = {-1074, -1074, -1074, -1074, -1074, -1074, -1074, -1074};
    uint8_t c1v = 0;        // lean: the FPR holding the C1 value (0: fval()); kept allocated while it is
    unsigned slot(unsigned i) const { return (vt + i) & 7; }
    int alloc()
    {
        for (unsigned n = base; n < base + 8u; n++)
            if (!((pool >> n) & 1) && !(c1_pair && n == c1v)) { pool |= 1u << n; return (int)n; }
        return -1;
    }
    u32 c1val() const { return c1v ? c1v : fval(); }
    void release(unsigned n) { pool &= ~(1u << n); }
    // the run's status registers: the inexact sum (PE), the last rounded value and its error (C1), callee-saved
    // (helper calls in integer code keep them)
    u32 fsum() const { return 27; }
    u32 fval() const { return 28; }
    u32 ferr() const { return 29; }
};
struct X87Bail {  // a guard of instruction idx failed: commit the state before it, then the chain from idx
    X87Model m;
    size_t idx;
    std::vector<uint32_t *> br;
    std::vector<uint32_t *> sites;  // fastmem accesses of the instruction: a fault resumes in this bail
};
struct X87Small {  // |result| below the range limit: allowed only for an exact zero
    uint32_t *br, *back;
    int kind;      // 0 add (v == 0), 1 mul (v == 0 and a or b zero), 2 store m32 (source == 0), 3 int bits R9 == 0, 4 m64 bits,
                   // 5 div (v == 0 and a == 0), 6 sqrt of +-0 (v = a, error 0)
    u32 v, a, b;
    size_t bail;   // index into bails
};
struct X87RunCold {
    size_t k0, n;
    uint32_t dirty;
    uint32_t *back;  // after the run (hot path)
    std::vector<X87Bail> bails;
    std::vector<X87Small> smalls;
    std::vector<uint32_t *> to_chain0;  // prologue refused
    std::vector<uint32_t> dirty_at;     // the dirty registers before each item
};

// why the last x87_block_run stopped where it did (profile report): the stopping item and the candidate length
enum { X87W_BLOCKEND, X87W_FOLLOWED, X87W_NONX87, X87W_FORM, X87W_MODEL, X87W_N };

}  // namespace jit
}  // namespace x86
