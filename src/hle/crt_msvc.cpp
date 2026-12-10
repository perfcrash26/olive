// Library natives, the MSVC C runtime of one build (src/titles/halo lists it): floor (0x19e7b). The routine sets the x87 control word to
// [0x1f2840] (round down) through _controlfp (0x1ec1f), rounds with frndint (0x1eaba), compares the result with the
// argument (inexact: the precision-exception check) and restores the caller's control word: 81 guest instructions
// (83 when inexact) over 7 blocks and 5 short x87 runs, two control-word switches. One game's screen-tile query in a
// cut scene calls it ~17 k times a frame (kit rcf2: 6.1 M calls a pass, ~20 % of the guest instructions).
// Exact: every register, flag record, x87 register / tag / TOP / status / control word / last-instruction pointer
// and every stack word is left as the guest code leaves it (nativecheck compares it with the interpreter).
#include "hle/native_util.h"
#include "hle/crt.h"

#include <cmath>

namespace x86 {
namespace hle {
using namespace x86::jit;

const uint32_t g_crt_floor_tree[3][3] = {{0x19e7b, 0x19f49, 0x5715603au}, {0x1ec1f, 0x1ec43, 0xc2fea2cdu}, {0x1eaba, 0x1eacd, 0xa74ad982u}};

namespace {
inline uint64_t d64(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }
}

uint32_t native_crt_floor(Cpu &c, uint32_t budget)
{
    if (budget < 83) return 0;
    Fpu &f = c.fpu;
    const uint16_t C = f.cw;  // the caller's control word (always stored normalized)
    if ((C & 0x3F) != 0x3F) return 0;  // every exception masked (else the inexact path raises)
    const unsigned T = f.top & 7, p = (T - 1) & 7;
    if (!((f.empty >> p) & 1)) return 0;  // the slot fld pushes into must be free
    Memory &m = *c.mem;
    const uint8_t *cwp = m.translate(0x1f2840, 4);
    if (!cwp) return 0;
    const uint32_t newcw = ld32(cwp);
    if ((newcw & 0x0C3F) != 0x043F) return 0;  // round down, every exception masked
    const uint16_t F = (uint16_t)((newcw & 0x1F3F) | 0x40);  // the control word fldcw makes of it
    const uint32_t sp = c.r[ESP], E = sp - 4;  // E: ebp inside floor
    uint8_t *S = m.translate(E - 36, 36 + 22);  // the frames below, the return address, x and the word read past it
    if (!S || watched(m, S, 40)) return 0;
    uint8_t *const B = S + 36;  // B = [E]
    const uint32_t xlo = ld32(B + 8), xhi = ld32(B + 12);
    const unsigned ex = (xhi >> 20) & 0x7FF;
    if (ex == 0x7FF) return 0;                       // NaN / infinity: the other path
    if (ex == 0 && ((xhi & 0xFFFFF) | xlo)) return 0;  // denormal: fld sets DE
    double x;
    const uint64_t xb = (uint64_t)xhi << 32 | xlo;
    memcpy(&x, &xb, 8);
    const double r = std::floor(x);  // exact (floor of a double is a double); keeps -0.0
    const bool exact = r == x;
    F80 r80;
    if (!f80_of(r, r80)) return 0;
    const uint64_t rb = d64(r);
    const uint32_t rlo = (uint32_t)rb, rhi = (uint32_t)(rb >> 32);
    // the stack words as the guest leaves them (lowest first), see the trace in the header
    st32(B - 36, (xhi & 0xFFFF0000u) | F);  // the second _controlfp's push ecx (x high) with fnstcw's word
    st32(B - 32, E);                        // its push ebp
    st32(B - 28, 0x19f1c);                  // its return address
    st32(B - 24, C);                        // push ebx (the caller's control word, sign-extended: bit 15 is 0)
    const uint32_t comb = (xhi & 0xFFFF0000u) | C;
    st32(B - 20, comb);                     // _controlfp's combined word
    st32(B - 16, c.r[ESI]);
    st32(B - 12, c.r[EBX]);
    st32(B - 8, rlo), st32(B - 4, rhi);     // fst qword [ebp - 8]
    st32(B, c.r[EBP]);
    // x87: floor(x) pushed (the slot's leftovers are the same value); C3 / C0 from fcomp, C1 = 0 (the last fld),
    // PE when inexact (frndint), ES / B cleared by the two fldcw (every exception masked)
    f.st[p] = r80;
    f.empty = (uint8_t)(f.empty & ~(1u << p));
    f.top = (uint8_t)p;
    uint16_t sw = (uint16_t)(f.sw & ~(0x4000 | 0x0400 | 0x0200 | 0x0100 | 0x0080 | 0x8000));
    sw |= exact ? 0x4000 : 0x0100;  // equal: C3; floor < x: C0
    if (!exact) sw |= 0x20;
    f.sw = sw;
    f.cw = C;
    f.fop = 0x545, f.fip = 0x19f1c, f.fcs = c.sel[CS], f.fdp = E - 8, f.fds = c.sel[SS];  // fld qword [ebp - 8]
    // registers: eax = fnstcw's word in the second _controlfp (movsx), ecx = its combined word, flags of its or
    c.r[EAX] = F;
    c.r[ECX] = comb;
    c.lf_kind = LF_LOGIC << 2 | 2, c.lf_a = 0, c.lf_b = 0, c.lf_r = comb;
    c.r[ESP] = sp + 4;
    c.eip = ld32(B + 4);
    return exact ? 81 : 83;
}

}  // namespace hle
}  // namespace x86
