// The x87 run forms (internal to x87/run_plan.cpp and x87/run_step.cpp): which instructions a run holds, and the
// value ranges the run model tracks
#pragma once
#include "cpu/x86_decode.h"

namespace x86 {
namespace jit {

// The forms a run holds (the same results as x87/fast.cpp under its arith_ok control word): loads and stores of
// m32 / m64, add / mul / sub / subr with m32 / m64 / st(i) (and the ...p forms), fld st(i), fxch, fst(p) st(i),
// fchs, fabs. k: 0 add, 1 mul, 4 dst - src, 5 src - dst.
enum { XR_NONE, XR_LD32, XR_LD64, XR_ST32, XR_ST64, XR_AR32, XR_AR64, XR_ARREG, XR_FLDREG, XR_FXCH, XR_FSTREG, XR_CHS, XR_ABS,
       // the coverage batch: compares, FNSTSW AX, integer loads / stores
       XR_COMM32, XR_COMM64, XR_COMREG, XR_FNSTSW, XR_FILD16, XR_FILD32, XR_FILD64, XR_FIST16, XR_FIST32, XR_FIST64,
       // B4 (x87_div): fdiv / fdivr m32 / m64 / st(i) (and fdiv(r)p), fsqrt
       XR_DIV32, XR_DIV64, XR_DIVREG, XR_SQRT,
       // integer memory operands (m32 / m16, exact): fiadd / fimul / fisub(r), fidiv(r), ficom(p)
       XR_IAR32, XR_IAR16, XR_IDIV32, XR_IDIV16, XR_ICOM32, XR_ICOM16,
       XR_RNDINT };  // frndint, any rounding control


// the value range of a run register: 2^lo <= |v| <= 2^hi, v a multiple of 2^q (X87Model lo / hi / q, clamped)
struct Iv { int lo, hi, q; };
static const Iv IV_ANY = {-1022, 1024, -1074}, IV_M32 = {-126, 128, -149};
static const Iv IV_BAND = {-900, 900, -952};  // the guard band (g_x87k: 2^-900 .. 2^900)

// the run form of an x87 instruction (XR_NONE: not one); k: the operation, pop: the form pops (x87/run_plan.cpp)
int x87_form(const Insn &in, unsigned &k, bool &pop);

}  // namespace jit
}  // namespace x86
