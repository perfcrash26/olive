// Block-level differential fuzzer: random blocks of instructions taken from the oracle vectors (forms that ran
// without faulting natively), run by the interpreter and by the JIT from the same state; every bit of the final
// state must agree (registers, EFLAGS, x87 / SSE state, memory, fault, instruction count). One documented
// exception: when an instruction faults, EFLAGS may differ. The JIT drops the flags of a producer that a later
// instruction overwrites, so a fault in between (fatal on the Xbox, except #DE, which stays exact) can see them.
//   jit_fuzz vectors.bin [iterations] [seed] [branches 0|1, default 1]
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <vector>

#include "jit/jit.h"
#include "jit/x86_facts.h"
#include "jit/x87/fast.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_cpu_eq.h"
#include "fastmem_window.h"

static const uint32_t RAM = 16u << 20, CODE_AT = 0x100000, DATA_LO = 0x400000, DATA_HI = 0xC00000;
static uint32_t rs = 1;
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return rs >> 8; }

static bool usable(const uint8_t *b, unsigned len)
{
    x86::Insn in;
    if (x86::decode(b, len, in) != x86::DecodeResult::OK || in.len != len) return false;
    const unsigned o = in.op;
    if ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F) || (o >= 0xE0 && o <= 0xEF)) return false;
    switch (o) {
    case 0xC2: case 0xC3: case 0xCA: case 0xCB: case 0xCC: case 0xCD: case 0xCE: case 0xCF: case 0x9A: case 0xF4:
    case 0x10B: case 0x8E: case 0x17: case 0x1F: case 0x07: case 0x1A1: case 0x1A9: case 0xFA: case 0xFB:
        return false;
    case 0xFF: return in.reg < 2 || in.reg == 6;
    default: break;
    }
    if (o >= 0x100 && o < 0x110) return false;  // system instructions
    if (o == 0x130 || o == 0x132 || o == 0x1A2) return false;  // wrmsr / rdmsr / cpuid (host dependent)
    // memory operands near a base register (which points into RAM): most blocks then run to the end
    if (in.has_modrm && in.mod != 3 && (in.base < 0 || in.disp < -65536 || in.disp > 65536 || in.seg != x86::SEG_NONE))
        return false;
    if ((o >= 0xA0 && o <= 0xA3)) return false;  // moffs: absolute addresses
    return true;
}

// OLIVE_FUZZ_VIEWS (H1) / OLIVE_FUZZ_FASTMEM: the console's fastmem window (fastmem_window.h)
static const uint32_t VLO = FW_VLO, VHI = FW_VHI, VRAM = FW_VRAM;


int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: jit_fuzz vectors.bin [iterations] [seed]\n"); return 2; }
    const long iters = argc > 2 ? atol(argv[2]) : 20000;
    rs = argc > 3 ? (uint32_t)atol(argv[3]) : 1;
    const bool branches = argc > 4 ? atoi(argv[4]) != 0 : true;
    // instruction encodings from the vectors (records: see tests/replay/replay.cpp)
    std::vector<std::vector<uint8_t>> pool;
    {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror(argv[1]); return 2; }
        std::vector<uint8_t> d;
        static uint8_t buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
        fclose(f);
        size_t p = 4;
        auto take = [&](size_t k) { const uint8_t *q = p + k <= d.size() ? &d[p] : nullptr; p += k; return q; };
        while (p < d.size()) {
            take(2); take(4);
            const uint8_t *lenp = take(1);
            if (!lenp) break;
            unsigned len = *lenp;
            const uint8_t *bytes = take(len);
            take(40);
            const uint8_t *np = take(1);
            if (!np) break;
            take((size_t)*np * 3);
            take(40);
            const uint8_t *vf = take(1);
            take(1);
            const uint8_t *hasfx = take(1);
            if (!hasfx) break;
            if (*hasfx) take(2 * 288);
            const uint8_t *nd = take(2);
            if (!nd) break;
            take((size_t)(nd[0] | nd[1] << 8) * 3);
            if (bytes && vf && *vf == 0 && usable(bytes, len) && pool.size() < 200000) pool.emplace_back(bytes, bytes + len);
        }
    }
    // OLIVE_FUZZ_X87=1: x87 instructions only, data words that are floats, the 53-bit control word: the JIT's x87 runs
    const bool x87_mode = getenv("OLIVE_FUZZ_X87") != nullptr;
    const bool stale_mode = getenv("OLIVE_FUZZ_STALE") != nullptr;
    const long only = getenv("OLIVE_FUZZ_ONLY") ? atol(getenv("OLIVE_FUZZ_ONLY")) : -1;
    // OLIVE_FUZZ_MIX=1 (with X87): also the integer forms block runs hold, 3 picks in 8; OLIVE_FUZZ_COVER=1: the
    // coverage forms (compares, fnstsw ax, sahf, fild / fist(p)) 2 picks in 8
    const bool mix = x87_mode && getenv("OLIVE_FUZZ_MIX"), cover = x87_mode && getenv("OLIVE_FUZZ_COVER");
    // OLIVE_FUZZ_EDGE=1 (with X87): half the data floats and x87 registers at the range edges: random mantissas
    // (inexact products / sums), exponents near the float / double limits and the guard band, denormals, NaN / inf
    const bool edge = x87_mode && getenv("OLIVE_FUZZ_EDGE");
    // OLIVE_FUZZ_LEAN=1 (with X87): half the picks from the forms lean block runs prove ranges for (m32 / integer loads,
    // m32 arithmetic, register arithmetic, m32 / integer stores) through a few base registers at small displacements
    std::vector<std::vector<uint8_t>> leans;
    if (x87_mode && getenv("OLIVE_FUZZ_LEAN")) {
        static const uint8_t mem[][2] = {{0xD9, 0}, {0xD8, 0}, {0xD8, 1}, {0xD8, 4}, {0xD8, 5}, {0xD8, 2}, {0xD8, 3},
                                         {0xD9, 2}, {0xD9, 3}, {0xDB, 0}, {0xDF, 0}, {0xDB, 2}, {0xDB, 3}, {0xDF, 3}};
        static const uint8_t bases[] = {0, 1, 2, 3, 6, 7};
        for (auto &f : mem)
            for (uint8_t b : bases)
                for (int d = 0; d < 64; d += 12) leans.push_back({f[0], (uint8_t)(0x40 | f[1] << 3 | b), (uint8_t)d});
        static const uint8_t regs[][2] = {{0xD8, 0xC1}, {0xD8, 0xC9}, {0xD8, 0xE1}, {0xD8, 0xE9}, {0xDC, 0xC1}, {0xDC, 0xC9},
                                          {0xDE, 0xC1}, {0xDE, 0xC9}, {0xDE, 0xE9}, {0xDE, 0xE1}, {0xD9, 0xC0}, {0xD9, 0xC1},
                                          {0xD9, 0xC9}, {0xDD, 0xD9}, {0xD9, 0xE0}, {0xD8, 0xD9}, {0xDF, 0xE0}};
        for (auto &r : regs) leans.push_back({r[0], r[1]});
    }
    // OLIVE_FUZZ_IDIOM=1 (with X87): 2 picks in 8 are the x87 compare idiom (H1, Jit::cmp_follow_mode): a compare (fcom / fcomp
    // m32 / m64 / st(i), fcompp, fucom(p) st(i), fucompp, ficom(p) m16 / m32, ftst; some on equal operands), sometimes an
    // integer instruction, FNSTSW AX, then TEST AH, mask (0x01 0x04 0x05 0x40 0x41 0x44 0x45, sometimes any) with jp / jnp /
    // je / jne (sometimes any jcc) over a short arm or with setcc, or SAHF with a jcc; OLIVE_JIT_CMPFOLLOW 2 / 3 make the
    // JIT follow the taken / fall-through side of every such jcc (the other one a side exit)
    std::vector<std::vector<uint8_t>> idioms;
    if (x87_mode && getenv("OLIVE_FUZZ_IDIOM")) {
        static const uint8_t bases[] = {0, 1, 2, 3, 6, 7};
        static const uint8_t masks[] = {0x01, 0x04, 0x05, 0x40, 0x41, 0x44, 0x45};
        static const uint8_t ccs[] = {0xA, 0xB, 0x4, 0x5};
        for (int n = 0; n < 1500; n++) {
            std::vector<uint8_t> e;
            const uint8_t b = bases[rnd() % 6], d = (uint8_t)((rnd() % 6) * 4);
            const unsigned f = rnd() % 16;
            switch (f) {
            case 0: e = {0xD8, (uint8_t)(0x50 | b), d}; break;   // fcom m32
            case 1: e = {0xD8, (uint8_t)(0x58 | b), d}; break;   // fcomp m32
            case 2: e = {0xDC, (uint8_t)(0x50 | b), d}; break;   // fcom m64
            case 3: e = {0xDC, (uint8_t)(0x58 | b), d}; break;   // fcomp m64
            case 4: e = {0xD8, (uint8_t)(0xD0 | (rnd() % 8))}; break;  // fcom st(i) (st(0): equal)
            case 5: e = {0xD8, (uint8_t)(0xD8 | (rnd() % 8))}; break;  // fcomp st(i)
            case 6: e = {0xDE, 0xD9}; break;                            // fcompp
            case 7: e = {0xDD, (uint8_t)(0xE0 | (rnd() % 8))}; break;  // fucom st(i)
            case 8: e = {0xDD, (uint8_t)(0xE8 | (rnd() % 8))}; break;  // fucomp st(i)
            case 9: e = {0xDA, 0xE9}; break;                            // fucompp
            case 10: e = {(uint8_t)((rnd() & 1) ? 0xDE : 0xDA), (uint8_t)(((rnd() & 1) ? 0x50 : 0x58) | b), d}; break;  // ficom(p) m16 / m32
            case 11: e = {0xD9, 0xE4}; break;                           // ftst
            case 12: e = {0xD9, (uint8_t)(0x40 | b), d, 0xD8, (uint8_t)(0x58 | b), d}; break;  // fld m32; fcomp the same m32: equal
            case 13: e = {0xD9, 0xC0, 0xDE, 0xD9}; break;               // fld st(0); fcompp: equal
            case 14: e = {0xD9, 0xEE, 0xD8, (uint8_t)(0x58 | b), d}; break;  // fldz; fcomp m32 (zero data: equal)
            default: e = {0xD9, (uint8_t)(0x40 | b), d, 0xDC, (uint8_t)(0x58 | b), (uint8_t)(d + 8)}; break;  // fld m32; fcomp m64
            }
            if (rnd() % 4 == 0) e.insert(e.end(), {0x81, 0xE7, 0xFF, 0x07, 0, 0});  // and edi, 0x7ff (between: Halo)
            e.insert(e.end(), {0xDF, 0xE0});  // fnstsw ax
            static const std::vector<uint8_t> arms[] = {{0xD9, 0xC0}, {0xDD, 0xD8}, {0xD9, 0x46, 0x08}, {0xD9, 0xE8}, {0x89, 0xC8}, {0xD9, 0xC9}};
            const std::vector<uint8_t> &arm = arms[rnd() % 6];
            const unsigned k = rnd() % 8;
            const uint8_t m = (rnd() % 8) ? masks[rnd() % 7] : (uint8_t)rnd();
            const uint8_t cc = (rnd() % 4) ? ccs[rnd() % 4] : (uint8_t)(rnd() % 16);
            if (k < 5) {  // test ah, m; jcc over the arm (k 4: over nothing)
                e.insert(e.end(), {0xF6, 0xC4, m, (uint8_t)(0x70 | cc), (uint8_t)(k == 4 ? 0 : arm.size())});
                if (k != 4) e.insert(e.end(), arm.begin(), arm.end());
            } else if (k == 5) {  // test ah, m; setcc
                e.insert(e.end(), {0xF6, 0xC4, m, 0x0F, (uint8_t)(0x90 | cc), (uint8_t)(0xC0 | (rnd() % 4))});
            } else {  // sahf; jcc over the arm
                e.insert(e.end(), {0x9E, (uint8_t)(0x70 | (rnd() % 16)), (uint8_t)arm.size()});
                e.insert(e.end(), arm.begin(), arm.end());
            }
            idioms.push_back(e);
        }
    }
    // B4 (with X87): 1 pick in 8 is a division / square root form (x87 runs hold them, Jit::x87_div): fdiv / fdivr m32 / m64
    // through a few bases, st(i) forms and the p forms, fsqrt; and short sequences with exact quotients / roots (x / x,
    // x / 2x, sqrt(x * x)), zeros (x - x: 0 / y, y / 0, sqrt(+-0)) and negative operands (sqrt(-x)); the edge values come
    // from OLIVE_FUZZ_EDGE (data and registers near the guard band, denormals, huge / tiny)
    std::vector<std::vector<uint8_t>> divs;
    if (x87_mode) {
        static const uint8_t bases[] = {0, 1, 2, 3, 6, 7};
        for (uint8_t op : {0xD8, 0xDC})
            for (unsigned reg : {6u, 7u})
                for (uint8_t b : bases)
                    for (int d = 0; d < 64; d += 12) divs.push_back({op, (uint8_t)(0x40 | reg << 3 | b), (uint8_t)d});
        for (uint8_t op : {0xD8, 0xDC, 0xDE})
            for (unsigned rm = 0; rm < 8; rm++) divs.push_back({op, (uint8_t)(0xF0 | rm)}), divs.push_back({op, (uint8_t)(0xF8 | rm)});
        for (int n = 0; n < 24; n++) divs.push_back({0xD9, 0xFA});  // fsqrt
        const std::vector<std::vector<uint8_t>> seqs = {
            {0xD9, 0xC0, 0xD8, 0xC8, 0xD9, 0xFA},              // fld st0; fmul st0, st0; fsqrt: an exact root (mostly)
            {0xD9, 0xC0, 0xDE, 0xF9},                          // fld st0; fdivp: x / x
            {0xD9, 0xC0, 0xD8, 0xC0, 0xDE, 0xF9},              // fld st0; fadd st0, st0; fdivp: x / 2x
            {0xD9, 0xC0, 0xD8, 0xC0, 0xDE, 0xF1},              // ... fdivrp: 2x / x
            {0xD9, 0xC0, 0xD8, 0xE0, 0xD9, 0xFA},              // fld st0; fsub st0, st0; fsqrt: sqrt(+0)
            {0xD9, 0xC0, 0xD8, 0xE0, 0xD9, 0xE0, 0xD9, 0xFA},  // ... fchs; fsqrt: sqrt(-0)
            {0xD9, 0xC0, 0xD8, 0xE0, 0xDE, 0xF1},              // fld st0; fsub st0, st0; fdivrp: 0 / x
            {0xD9, 0xC0, 0xD8, 0xE0, 0xDE, 0xF9},              // ... fdivp: x / 0 (zero divide)
            {0xD9, 0xC0, 0xD8, 0xE0, 0xD8, 0xF0},              // fld st0; fsub st0, st0; fdiv st0, st0: 0 / 0
            {0xD9, 0xE1, 0xD9, 0xE0, 0xD9, 0xFA},              // fabs; fchs; fsqrt: a negative operand
            {0xD9, 0xE1, 0xD9, 0xFA, 0xD8, 0xC8},              // fabs; fsqrt; fmul st0, st0
            {0xD9, 0xE1, 0xD9, 0xFA, 0xD8, 0xF9},              // fabs; fsqrt; fdivr st0, st1 (the normalize: 1 / len)
        };
        for (auto &e : seqs) for (int n = 0; n < 6; n++) divs.push_back(e);
        for (uint8_t b : bases) {  // fld m32; fdiv / fdivr the same m32 (an exact 1, or 0 / 0); fld m32; fsqrt
            divs.push_back({0xD9, (uint8_t)(0x40 | b), 8, 0xD8, (uint8_t)(0x70 | b), 8});
            divs.push_back({0xD9, (uint8_t)(0x40 | b), 4, 0xD8, (uint8_t)(0x78 | b), 4});
            divs.push_back({0xD9, (uint8_t)(0x40 | b), 12, 0xD9, 0xFA});
            divs.push_back({0xDD, (uint8_t)(0x40 | b), 16, 0xD9, 0xFA, 0xDC, (uint8_t)(0x78 | b), 24});  // fld m64; fsqrt; fdivr m64
        }
    }
    std::vector<std::vector<uint8_t>> ints, covers;
    if (x87_mode) {
        std::vector<std::vector<uint8_t>> x;
        for (auto &e : pool) {
            size_t i = 0;
            while (i < e.size() && (e[i] == 0x66 || e[i] == 0x67 || e[i] == 0xF2 || e[i] == 0xF3 || e[i] == 0x2E || e[i] == 0x36 || e[i] == 0x3E || e[i] == 0x26 || e[i] == 0x64 || e[i] == 0x65)) i++;
            if (i >= e.size()) continue;
            const unsigned op = e[i], m = i + 1 < e.size() ? e[i + 1] : 0, mod = m >> 6, reg = (m >> 3) & 7, rm = m & 7;
            if (i == 0 && (op == 0x9E || op == 0x9F)) covers.push_back(e), ints.push_back(e);
            if (op >= 0xD8 && op <= 0xDF) {
                x.push_back(e);
                const unsigned o = op & 7;
                const bool c = mod != 3 ? (((o == 0 || o == 4) && (reg == 2 || reg == 3)) || (o == 7 && (reg == 0 || reg == 2 || reg == 3 || reg == 5 || reg == 7)) ||
                                           (o == 3 && (reg == 0 || reg == 2 || reg == 3)))
                                        : ((o == 0 && (reg == 2 || reg == 3)) || (o == 6 && reg == 3 && rm == 1) || (o == 5 && (reg == 4 || reg == 5)) ||
                                           (o == 2 && reg == 5 && rm == 1) || (o == 7 && reg == 4 && rm == 0));
                if (c) covers.push_back(e);
            } else if (i == 0 && ((op <= 0x3F && (op & 7) <= 5) || (op >= 0x40 && op <= 0x5F) || (op >= 0x80 && op <= 0x8B) || op == 0x8D ||
                                  (op >= 0xB0 && op <= 0xBF) || op == 0xC1 || op == 0xD1 || op == 0xF6 || (op == 0xF7 && reg <= 3))) {
                ints.push_back(e);
            }
        }
        pool.swap(x);
    }
    // OLIVE_FUZZ_FLAGS=1 (integer): most picks as producer -> plain store(s) -> consumer chains (ALU / inc / dec; mov m, r /
    // mov m, imm / push; setcc / cmov / adc / sbb), the pending-record-across-store cases (G6)
    // OLIVE_FUZZ_COND16=1 (integer): 6 picks in 8 from 16- and 8-bit compare / sub / add / logic / test / inc / dec forms
    // and setcc / cmov (the fuzzer's inserted jcc cover every condition, jp / jnp included): records read inline
    std::vector<std::vector<uint8_t>> c16s;
    const bool c16_mode = !x87_mode && getenv("OLIVE_FUZZ_COND16");
    if (c16_mode)
        for (auto &e : pool) {
            if (e.empty()) continue;
            size_t i = 0;
            const bool p66 = e[0] == 0x66;
            if (p66) i = 1;
            if (i >= e.size()) continue;
            const unsigned op = e[i], m = i + 1 < e.size() ? e[i + 1] : 0, reg = (m >> 3) & 7;
            bool f = false;
            if (op == 0x0F && i + 2 < e.size()) {
                const unsigned o2 = e[i + 1];
                f = (o2 >= 0x90 && o2 <= 0x9F) || (o2 >= 0x40 && o2 <= 0x4F);
            } else if (p66) {
                f = (op < 0x40 && (op & 7) <= 5 && (op >> 3) != 2 && (op >> 3) != 3) || ((op == 0x81 || op == 0x83) && reg != 2 && reg != 3) ||
                    op == 0x85 || op == 0xA9 || (op == 0xF7 && reg == 0) || (op >= 0x40 && op <= 0x4F) || (op == 0xFF && reg <= 1);
            } else {
                f = (op < 0x40 && ((op & 7) == 0 || (op & 7) == 2 || (op & 7) == 4) && (op >> 3) != 2 && (op >> 3) != 3) ||
                    (op == 0x80 && reg != 2 && reg != 3) || op == 0x84 || op == 0xA8 || (op == 0xF6 && reg == 0) || (op == 0xFE && reg <= 1);
            }
            if (f) c16s.push_back(e);
        }
    // OLIVE_FUZZ_STRING=1 (integer): 3 picks in 8 are short string ops (S1 inline path): mov ecx, 0..80; cld (mostly)
    // or std; rep / single movs / stos, byte or dword; some with esi = edi +- a few bytes (overlapping copies both ways)
    std::vector<std::vector<uint8_t>> strs;
    const bool str_mode = !x87_mode && getenv("OLIVE_FUZZ_STRING");
    if (str_mode)
        for (unsigned n : {0u, 1u, 2u, 3u, 7u, 16u, 24u, 63u, 64u, 65u, 80u})
            for (uint8_t op : {0xA4, 0xA5, 0xAA, 0xAB})
                for (int v = 0; v < 6; v++) {
                    std::vector<uint8_t> e = {0xB9, (uint8_t)n, 0, 0, 0};
                    if (v == 2 || v == 3) {  // lea esi, [edi + d]: overlaps
                        const int8_t d = v == 2 ? (int8_t)(op & 1 ? 4 : 1) : (int8_t)(op & 1 ? -4 : -1);
                        e.insert(e.end(), {0x8D, 0x77, (uint8_t)d});
                    }
                    e.push_back(v == 4 ? 0xFD : 0xFC);
                    if (v != 5) e.push_back(0xF3);  // v 5: a single element
                    e.push_back(op);
                    if (v == 4) e.push_back(0xFC);  // cld again
                    strs.push_back(e);
                }
    // OLIVE_FUZZ_X87LIVE=1 (with X87): 1 pick in 8 is a reader of the x87 register stack outside the runs (FNSTENV /
    // FNSAVE / FRSTOR / FXSAVE, MMX moves / pxor / emms, transcendentals that fall back, fnstsw ax, fldcw): the IR4
    // live copy must be folded back first; the inserted branches split runs into back-to-back blocks
    std::vector<std::vector<uint8_t>> x87readers;
    if (x87_mode && getenv("OLIVE_FUZZ_X87LIVE"))
        for (int d = 0; d <= 32; d += 16) {
            const uint8_t b = (uint8_t)d;
            const std::vector<std::vector<uint8_t>> g = {
                {0xD9, 0x76, b}, {0xDD, 0x76, b}, {0xDD, 0x66, b}, {0x0F, 0xAE, 0x46, b}, {0x0F, 0x6F, 0x46, b}, {0x0F, 0x7F, 0x46, b},
                {0x0F, 0xEF, 0xC0}, {0x0F, 0x77}, {0xD9, 0xFE}, {0xD9, 0xF2}, {0xD9, 0xFC}, {0xDF, 0xE0}, {0xD9, 0x6E, b}, {0xD9, 0x7E, b}};
            for (auto &e : g) x87readers.push_back(e);
        }
    // OLIVE_FUZZ_MMX=1 (integer): 7 picks in 8 are MMX forms (register, [base + disp8], [base + index * s + disp8]; the
    // shifts by immediate with edge counts), MMX registers and half the data words with lane edge values (Compiler::mmx_ext)
    std::vector<std::vector<uint8_t>> mmxs;
    const bool mmx_mode = !x87_mode && getenv("OLIVE_FUZZ_MMX");
    if (mmx_mode) {
        static const uint8_t ops[] = {0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6E, 0x6F, 0x70,
                                      0x74, 0x75, 0x76, 0x7E, 0x7F, 0xD1, 0xD2, 0xD3, 0xD5, 0xD8, 0xD9, 0xDB, 0xDC, 0xDD, 0xDF,
                                      0xE1, 0xE2, 0xE4, 0xE5, 0xE7, 0xE8, 0xE9, 0xEB, 0xEC, 0xED, 0xEF, 0xF1, 0xF2, 0xF3, 0xF5,
                                      0xF8, 0xF9, 0xFA, 0xFC, 0xFD, 0xFE};
        static const uint8_t bases[] = {0, 1, 2, 3, 5, 6, 7};
        for (uint8_t op : ops)
            for (unsigned reg = 0; reg < 8; reg++) {
                const bool imm = op == 0x70;
                for (unsigned rm = 0; rm < 8; rm++)
                    if (op != 0xE7) {
                        std::vector<uint8_t> e = {0x0F, op, (uint8_t)(0xC0 | reg << 3 | rm)};
                        if (imm) e.push_back((uint8_t)(reg * 37 + rm * 11));
                        mmxs.push_back(e);
                    }
                for (uint8_t b : bases)
                    for (int d = 0; d < 64; d += 20) {
                        std::vector<uint8_t> e = {0x0F, op, (uint8_t)(0x40 | reg << 3 | b), (uint8_t)d};
                        if (imm) e.push_back((uint8_t)(d * 3 + b));
                        mmxs.push_back(e);
                    }
                std::vector<uint8_t> e = {0x0F, op, (uint8_t)(0x44 | reg << 3), (uint8_t)(0x40 | (reg & 3) << 3 | 6), 8};  // [esi + r*2 + 8]
                if (imm) e.push_back(0x1B);
                mmxs.push_back(e);
            }
        static const uint8_t cnts[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 63, 64, 65, 128, 255};
        for (uint8_t op : {0x71, 0x72, 0x73})
            for (unsigned sub : {2u, 4u, 6u})
                for (unsigned rm = 0; rm < 8; rm++)
                    for (uint8_t c : cnts) mmxs.push_back({0x0F, op, (uint8_t)(0xC0 | sub << 3 | rm), c});
        mmxs.push_back({0x0F, 0x77});
    }
    std::vector<std::vector<uint8_t>> prods, stores, conss;
    const bool flags_mode = !x87_mode && getenv("OLIVE_FUZZ_FLAGS");
    if (flags_mode)
        for (auto &e : pool) {
            if (e.empty() || e[0] == 0x66 || e[0] == 0x67 || e[0] == 0xF2 || e[0] == 0xF3) continue;
            const unsigned op = e[0], m = e.size() > 1 ? e[1] : 0, mod = m >> 6, reg = (m >> 3) & 7;
            if (op == 0x0F && e.size() > 2) {
                const unsigned o2 = e[1], m2 = e[2];
                if (((o2 >= 0x90 && o2 <= 0x9F) || (o2 >= 0x40 && o2 <= 0x4F)) && (m2 >> 6) == 3) conss.push_back(e);
                continue;
            }
            if (op <= 0x3D && (op & 7) <= 5 && (op & 7) != 2 && ((op & 7) >= 4 || mod == 3)) {
                if ((op & 0x38) == 0x10 || (op & 0x38) == 0x18) conss.push_back(e);  // adc / sbb read CF
                else prods.push_back(e);
            } else if ((op >= 0x40 && op <= 0x4F) || ((op == 0x83 || op == 0x81) && mod == 3)) prods.push_back(e);
            else if (((op == 0x88 || op == 0x89) && mod != 3) || ((op == 0xC6 || op == 0xC7) && mod != 3 && reg == 0) ||
                     (op >= 0x50 && op <= 0x57) || op == 0x68 || op == 0x6A) stores.push_back(e);
        }
    printf("fuzz: %zu instruction encodings (%zu integer, %zu coverage, flags %zu / %zu / %zu)\n", pool.size(), ints.size(), covers.size(),
           prods.size(), stores.size(), conss.size());
    static uint8_t ram_a[RAM + 16], ram_b_buf[RAM + 16], tmpl[RAM];
    // OLIVE_FUZZ_FASTMEM: the plain fastmem window (identity); OLIVE_FUZZ_VIEWS: with the H1 window views
    const bool views = getenv("OLIVE_FUZZ_VIEWS") != nullptr, fm = views || getenv("OLIVE_FUZZ_FASTMEM") != nullptr;
    static x86::jit::Jit jit;
    uint8_t *ram_b = ram_b_buf;
    if (fm && !(ram_b = fastmem_window(jit, RAM, views))) { fprintf(stderr, "fuzz: memfd window setup failed\n"); return 2; }
    x86::Memory ma, mb;
    ma.map(0, RAM, ram_a);
    ma.map(0x80000000u, RAM, ram_a);  // the RAM mirror, as on the Xbox (the JIT's fast path assumes it)
    mb.map(0, RAM, ram_b);
    mb.map(0x80000000u, RAM, ram_b);
    if (views) ma.map_front(VLO, VHI - VLO, ram_a + VRAM), mb.map_front(VLO, VHI - VLO, ram_b + VRAM);
    if (!jit.init(mb, ram_b, 0, RAM, 8u << 20)) { fprintf(stderr, "jit init failed\n"); return 2; }
    if (fm) jit.set_rram(g_fw_win);  // after init (init points RRAM at the heap)
    if (getenv("OLIVE_FUZZ_PROTECT") && !jit.set_code_protect(fw_no_protect, nullptr)) { fprintf(stderr, "fuzz: code protection refused\n"); return 2; }
    if (jit.fm_direct) jit.mirror_hot = 1;  // (one run of a block is enough to find its mirror loads)
    // OLIVE_FUZZ_IR: every block is a hot function entry, compiled as a unit through the IR backend (OLIVE_FUNIT=2);
    // more branches (more basic blocks). With OLIVE_FUNIT_STRESS: its stress modes
    const bool ir_mode = getenv("OLIVE_FUZZ_IR") != nullptr;
    if (ir_mode) jit.funit = jit.funit_ir = true;
    if (views) {
        if (!jit.set_views(VLO, VHI, VRAM)) { fprintf(stderr, "fuzz views: set_views refused\n"); return 2; }
        printf("fuzz: window views on (virtual %06x-%06x on RAM %06x, the mirror through the physical view)\n", VLO, VHI, VRAM);
    }
    unsigned long again = 0, nkept = 0;
    long fails = 0, jit_insns = 0, complete = 0, aliased = 0;
    for (long it = 0; it < iters; it++) {
        // memory: random data, the block, ud2
        for (uint32_t i = 0; i < RAM; i += 4) { uint32_t v = rnd(); memcpy(tmpl + i, &v, 4); }
        if (x87_mode)
            for (uint32_t i = DATA_LO; i < DATA_HI; i += 4) {
                const unsigned c = rnd() & 7;
                float fv = c == 0 ? 0.0f : (float)(int32_t)(rnd() & 0xFFFF) / (float)(1 + (rnd() & 0xFF));
                if (c == 1) fv = -fv;
                if (c < 6) memcpy(tmpl + i, &fv, 4);
                if (edge && (rnd() & 1)) {
                    static const unsigned ex[] = {1, 2, 3, 20, 60, 100, 127, 160, 200, 240, 252, 253, 254, 0, 255};
                    const unsigned e = ex[rnd() % 15];
                    uint32_t bits = (rnd() & 0x807FFFFFu) | (e << 23);
                    if (e == 255 && (rnd() & 1)) bits &= 0xFF800000u;  // infinity
                    memcpy(tmpl + i, &bits, 4);
                }
            }
        const unsigned k = 2 + rnd() % 23;
        uint32_t pc = CODE_AT;
        std::vector<const std::vector<uint8_t> *> seq;
        for (unsigned i = 0; i < k; i++) {
            const unsigned r = rnd() & 7;
            if (!divs.empty() && (rnd() & 7) == 0) seq.push_back(&divs[rnd() % divs.size()]);
            else             if (str_mode && r < 3) seq.push_back(&strs[rnd() % strs.size()]);
            else if (mix && r < 3 && !ints.empty()) seq.push_back(&ints[rnd() % ints.size()]);
            else if (cover && (r == 3 || r == 4) && !covers.empty()) seq.push_back(&covers[rnd() % covers.size()]);
            else if (!idioms.empty() && (r == 5 || r == 6)) seq.push_back(&idioms[rnd() % idioms.size()]);
            else if (!leans.empty() && (rnd() & 1)) seq.push_back(&leans[rnd() % leans.size()]);
            else if (c16_mode && !c16s.empty() && r < 6) seq.push_back(&c16s[rnd() % c16s.size()]);
            else if (mmx_mode && r < 7) seq.push_back(&mmxs[rnd() % mmxs.size()]);
            else if (!x87readers.empty() && r == 7) seq.push_back(&x87readers[rnd() % x87readers.size()]);
            else if (flags_mode && !prods.empty() && !stores.empty() && !conss.empty() && r != 7) {
                const unsigned ph = i % 4;  // producer, store, store or producer, consumer
                auto &v = ph == 0 ? prods : ph == 1 ? stores : ph == 2 ? ((rnd() & 1) ? stores : prods) : conss;
                seq.push_back(&v[rnd() % v.size()]);
            }
            else seq.push_back(&pool[rnd() % pool.size()]);
        }
        bool skipped = false;  // the branch before skips this instruction: none here (it would land inside one)
        for (unsigned i = 0; i < k; i++) {
            // sometimes a forward branch over the next instruction (jcc rel8, jmp rel8 or jcc rel32): splits the
            // run into linked blocks and exercises flag liveness across exits
            const bool br_here = !skipped && branches && i + 1 < k && (rnd() % (ir_mode ? 3 : 5) == 0 || (ir_mode && i == 0));  // IR: at least one
            skipped = br_here && ir_mode;  // (the old mode keeps its sequence: its seeds stay comparable)
            if (br_here) {
                // the branch goes before seq[i] and skips it (the old mode used seq[i + 1]'s length, landing inside or
                // past an instruction: kept so its seeds stay comparable; the IR mode needs whole functions)
                const unsigned skip = (unsigned)seq[ir_mode ? i : i + 1]->size(), kind = rnd() % 4;
                if (kind == 0) { tmpl[pc++] = 0xEB; tmpl[pc++] = (uint8_t)skip; }
                else if (kind == 1) { tmpl[pc++] = 0x0F; tmpl[pc++] = (uint8_t)(0x80 + rnd() % 16); uint32_t r = skip; memcpy(tmpl + pc, &r, 4); pc += 4; }
                else { tmpl[pc++] = (uint8_t)(0x70 + rnd() % 16); tmpl[pc++] = (uint8_t)skip; }
            }
            memcpy(tmpl + pc, seq[i]->data(), seq[i]->size());
            pc += (uint32_t)seq[i]->size();
        }
        tmpl[pc] = 0x0F;
        tmpl[pc + 1] = 0x0B;
        memcpy(ram_a, tmpl, RAM);
        memcpy(ram_b, tmpl, RAM);
        x86::Cpu a;
        a.reset();
        for (int r = 0; r < 8; r++) a.r[r] = (rnd() & 3) ? DATA_LO + rnd() % (DATA_HI - DATA_LO) : rnd() * 977u;
        if (fm)  // fastmem ignores the top address bits (unmapped guest space may alias RAM): random bases are RAM, the
            for (int r = 0; r < 8; r++)  // mirror, the remapped range (views) or MMIO-like space that the window does not map
                if (r != 4) {
                    const unsigned k = rnd() & 7;
                    if (k == 0) a.r[r] = 0xFD000000u + (rnd() & 0xFFFFF) * 4;
                    else if (k == 1) a.r[r] = 0x80000000u | (DATA_LO + rnd() % (DATA_HI - DATA_LO));
                    else if (k == 2 && views) a.r[r] = ((rnd() & 1) ? 0x80000000u : 0) | (VLO + rnd() % (VHI - VLO));
                    else if (a.r[r] < DATA_LO || a.r[r] >= DATA_HI) a.r[r] = DATA_LO + rnd() % (DATA_HI - DATA_LO);
                }
        a.r[4] = DATA_LO + 0x20000 + (rnd() % 0x1000) * 4;  // esp in RAM
        a.eip = CODE_AT;
        a.eflags = 2 | (rnd() & 0x8D5);
        if (x87_mode ? (rnd() & 7) != 0 : (rnd() & 1)) a.fpu.cw = 0x027F;
        else if (x87_mode && (rnd() & 1)) a.fpu.cw = (uint16_t)(0x007F | (rnd() & 0xF) << 8);  // any RC / PC (RC-free runs, MSVC floor)
        for (int s = 0; s < 4; s++) {  // a few x87 registers with exact doubles
            double v = (double)(int32_t)rnd() / (double)(1 + (rnd() & 0xFF));
            uint64_t bits;
            memcpy(&bits, &v, 8);
            if (edge && (rnd() & 1)) {  // a random mantissa at an edge exponent (unbiased -1022..1023)
                static const int ex[] = {-1022, -1000, -969, -900, -537, -500, -451, -450, -449, -300, -126, -100, -1, 0, 1,
                                         100, 127, 128, 300, 449, 450, 451, 500, 900, 1000, 1019, 1020, 1023};
                const int e = ex[rnd() % 28];
                bits = ((uint64_t)(rnd() & 1) << 63) | ((uint64_t)(e + 1023) << 52) | (((uint64_t)rnd() << 20 ^ rnd()) & 0xFFFFFFFFFFFFFull);
            }
            unsigned e = (unsigned)(bits >> 52) & 0x7FF;
            x86::F80 x{0, 0};
            if (e) x = x86::F80{(1ull << 63) | ((bits & 0xFFFFFFFFFFFFFull) << 11), (uint16_t)((bits >> 63 ? 0x8000 : 0) | (e - 1023 + 16383))};
            a.fpu.top = (uint8_t)((a.fpu.top - 1) & 7);
            a.fpu.st[a.fpu.top] = x;
            a.fpu.empty &= (uint8_t)~(1u << a.fpu.top);
        }
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 4; l++) {
                float fv = (float)(int32_t)(rnd() & 0xFFFF) / (float)(1 + (rnd() & 0xFF));
                memcpy(&a.xmm[r][l], &fv, 4);
            }
        // zero lanes (+-0) and lanes equal in magnitude across registers (exact cancellation, zero products)
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 4; l++) {
                unsigned k = rnd() & 15;
                if (k == 0) a.xmm[r][l] = (rnd() & 1) ? 0x80000000u : 0;
                else if (k == 1 && r) a.xmm[r][l] = a.xmm[r - 1][l] ^ ((rnd() & 1) ? 0x80000000u : 0);
                else if (k == 2 && r) a.xmm[r][l] = a.xmm[0][l] ^ ((rnd() & 1) ? 0x80000000u : 0);
            }
        if (mmx_mode) {  // MMX registers: lanes at the saturation edges, small shift counts; data words likewise
            for (int r = 0; r < 8; r++)  // data pointers (1 in 16 not: the slow paths), esp kept
                if (r != 4) a.r[r] = (rnd() & 15) ? DATA_LO + rnd() % 0x100000 : rnd() * 977u;
            static const uint16_t ev[] = {0, 1, 2, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0xFFFE, 0x00FF, 0xFF00};
            auto lanes = [&]() {
                const unsigned k = rnd() & 7;
                if (k == 0) return (uint64_t)(rnd() % 70);  // a shift count
                if (k == 1) return (uint64_t)rnd() << 40 ^ (uint64_t)rnd() << 16 ^ rnd();
                uint64_t v = 0;
                for (int l = 0; l < 4; l++) v |= (uint64_t)((rnd() & 1) ? ev[rnd() % 14] : (uint16_t)rnd()) << (16 * l);
                return v;
            };
            for (int i = 0; i < 8; i++) {
                a.fpu.st[i].sig = lanes();
                a.fpu.st[i].se = (rnd() & 1) ? 0xFFFF : (uint16_t)rnd();
            }
            a.fpu.top = (uint8_t)(rnd() & 7);
            a.fpu.empty = (uint8_t)rnd();
            for (int r = 0; r < 8; r++) {  // around the registers that point at data
                if (a.r[r] < DATA_LO + 0x100 || a.r[r] >= DATA_HI - 0x200) continue;
                for (uint32_t i = (a.r[r] - 0x100) & ~7u; i < a.r[r] + 0x200; i += 8)
                    if (rnd() & 1) {
                        const uint64_t v = lanes();
                        memcpy(tmpl + i, &v, 8);
                        memcpy(ram_a + i, &v, 8);
                        memcpy(ram_b + i, &v, 8);
                    }
            }
        }
        x86::Cpu b = a;
        const x86::Cpu b0 = a;
        if (only >= 0 && it != only) continue;  // OLIVE_FUZZ_ONLY: this iteration only (the setup above keeps the random sequence)
        a.mem = &ma;
        b.mem = &mb;
        // interpreter
        long na = 0;
        while (na < 200) {
            x86::step(a);
            na++;
            if (a.fault != x86::Fault::None) break;
        }
        // JIT
        // unmasked: a third of the blocks as they are (loads and stores that meet the mirror fault and resume); for the
        // others a first run from the same state. again: its loads are masked when compiled for the compared run; kept:
        // the compared run is on the first one's code (its faulted stores patched), when that run left the code alone
        bool kept = false;
        if (fm) jit.forget_faults();
        if (jit.fm_direct) {
            if (it % 3) {
                jit.flush_all();
                if (ir_mode) jit.fu_refused_.clear(), jit.fu_hot_.insert(CODE_AT);
                x86::Cpu b1 = b;
                jit.run(b1, 200);
                kept = it % 3 == 2 && b1.eip == pc && !memcmp(ram_b + CODE_AT, tmpl + CODE_AT, pc + 2 - CODE_AT);
                if (!kept) jit.patch_hot_sites();
                again += jit.masked_again(), nkept += kept;
                memcpy(ram_b, tmpl, RAM);
            }
        }
        if (!kept) jit.flush_all();
        if (ir_mode && !kept) {
            jit.fu_refused_.clear();
            if (jit.fu_async && jit.funit_ir) {  // step 5b: the worker's path
                // OLIVE_FUZZ_STALE: every other request copies a padding byte past the terminator (inside the copied
                // range, never decoded) that changes back before the run: install must find it stale, keep tier 1
                const bool stale = stale_mode && (it & 1);
                if (stale) ram_b[pc + 6] ^= 0x5A;
                jit.fu_request_wait(b, CODE_AT);
                if (stale) ram_b[pc + 6] ^= 0x5A;
            }
            else jit.fu_hot_.insert(CODE_AT);
        }
        long nb = (long)jit.run(b, 200);
        jit_insns += (long)jit.stats.insns;
        char why[200] = "";
        complete += a.eip == pc;
        const bool faulted_mid = a.eip != pc;  // the ud2 terminator ends a complete run
        bool same = a.fault == b.fault && a.eip == b.eip && na == nb && !memcmp(a.r, b.r, 32) &&
                    (faulted_mid ? true : a.eflags == b.eflags) &&
                    fpu_eq(a.fpu, b.fpu, why, sizeof why) && !memcmp(a.xmm, b.xmm, sizeof a.xmm) && a.mxcsr == b.mxcsr &&
                    a.tsc == b.tsc && !memcmp(ram_a, ram_b, RAM);
        if (!same && fm && a.fault == x86::Fault::PF && (b.fault != x86::Fault::PF || nb > na)) {
            aliased++;  // fastmem by design: an unmapped guest address (top bits) aliased RAM where the interpreter faults
            continue;
        }
        if (!same) {
            fails++;
            if (fails <= 10) {
                printf("FUZZ FAIL iter %ld: fault %d/%d eip %08x/%08x count %ld/%ld efl %08x/%08x\n", it, (int)a.fault,
                       (int)b.fault, a.eip, b.eip, na, nb, a.eflags, b.eflags);
                for (int r = 0; r < 8; r++)
                    if (a.r[r] != b.r[r]) printf("   r%d %08x / %08x\n", r, a.r[r], b.r[r]);
                if (why[0]) printf("   fpu: %s\n", why);
                if (getenv("OLIVE_FUZZ_DUMP")) {
                    printf("   code:");
                    for (uint32_t q = CODE_AT; q < pc + 2; q++) printf(" %02x", tmpl[q]);
                    printf("\n   fpu in: top %u empty %02x cw %04x sw %04x\n", b0.fpu.top, b0.fpu.empty, b0.fpu.cw, b0.fpu.sw);
                }
                if (a.tsc != b.tsc) printf("   tsc %llu / %llu\n", (unsigned long long)a.tsc, (unsigned long long)b.tsc);
                if (memcmp(a.xmm, b.xmm, sizeof a.xmm) || a.mxcsr != b.mxcsr) printf("   xmm/mxcsr differ (%08x/%08x)\n", a.mxcsr, b.mxcsr);
                if (memcmp(ram_a, ram_b, RAM)) {
                    for (uint32_t i = 0; i < RAM; i++)
                        if (ram_a[i] != ram_b[i]) { printf("   memory differs at %06x: %02x / %02x\n", i, ram_a[i], ram_b[i]); break; }
                }
                // the same block with one-instruction blocks: instruction-level or block-level difference?
                {
                    memcpy(ram_b, tmpl, RAM);
                    x86::Cpu b1 = b0;
                    b1.mem = &mb;
                    jit.flush_all();
                    jit.max_block_insns = 1;
                    jit.run(b1, 200);
                    jit.max_block_insns = 64;
                    printf("   with 1-instruction blocks: efl %08x (%s)\n", b1.eflags, b1.eflags == a.eflags ? "matches: block-level" : "still differs");
                    for (unsigned cap = 2; cap <= 24; cap++) {
                        memcpy(ram_b, tmpl, RAM);
                        x86::Cpu bk = b0;
                        bk.mem = &mb;
                        jit.flush_all();
                        jit.max_block_insns = cap;
                        jit.run(bk, 200);
                        jit.max_block_insns = 64;
                        if (bk.eflags != a.eflags || memcmp(bk.r, a.r, 32)) { printf("   smallest failing block cap %u\n", cap); break; }
                    }
                }
                if (only >= 0) {  // the JIT one instruction at a time (1-instruction blocks, budget 1): eip and EFLAGS
                    memcpy(ram_b, tmpl, RAM);
                    x86::Cpu t = b0;
                    t.mem = &mb;
                    jit.flush_all();
                    jit.max_block_insns = 1;
                    for (int i = 0; i < 30; i++) {
                        uint32_t e0 = t.eip;
                        jit.run(t, 1);
                        x86::jit::materialize(t);
                        printf("   jit    %08x -> efl %08x fault %d eip %08x\n", e0, t.eflags, (int)t.fault, t.eip);
                        if (t.fault != x86::Fault::None) break;
                    }
                    jit.max_block_insns = 64;
                }
                // per instruction: interpreter state after each step
                {
                    memcpy(ram_a, tmpl, RAM);
                    x86::Cpu t = b0;
                    t.mem = &ma;
                    for (int i = 0; i < 30; i++) {
                        uint32_t e0 = t.eip;
                        x86::step(t);
                        printf("   interp %08x -> efl %08x fault %d\n", e0, t.eflags, (int)t.fault);
                        if (t.fault != x86::Fault::None) break;
                    }
                }
                if (only >= 0) {  // guest RAM after the two traces (interpreter: ram_a, JIT: ram_b): where they differ
                    int nd = 0;
                    for (uint32_t q = 0; q < RAM && nd < 16; q++)
                        if (ram_a[q] != ram_b[q]) printf("   ram %08x interp %02x jit %02x (start %02x)\n", q, ram_a[q], ram_b[q], tmpl[q]), nd++;
                    printf("   regs at start: eax %08x ecx %08x edx %08x ebx %08x esp %08x ebp %08x esi %08x edi %08x efl %08x\n",
                           b0.r[0], b0.r[1], b0.r[2], b0.r[3], b0.r[4], b0.r[5], b0.r[6], b0.r[7], b0.eflags);
                }
                printf("   block:");
                for (uint32_t i = CODE_AT; i < pc + 2; i++) printf(" %02x", tmpl[i]);
                printf("\n");
            }
        }
        (void)jit_insns;
    }
    if (fm) printf("FUZZ fastmem: %ld blocks where the interpreter faulted on an address the window aliases to RAM (not compared)\n", aliased);
    if (jit.fm_direct) printf("FUZZ nomask: %lu mirror faults, %lu loads masked again, %lu blocks run twice on the same code (%llu stores patched)\n", g_fw_mirror_faults, again, nkept,
                              (unsigned long long)jit.stats.store_patches);
    printf("FUZZ %ld blocks (%ld ran to the end), %ld differ\n", iters, complete, fails);
    if (ir_mode)
        printf("FUZZ ir: %llu units compiled (%llu instructions); refused: hook %u lift %u promote %u lower %u backend %u alloc %u emit %u decode %u; "
               "not units %llu\n", (unsigned long long)jit.stats.unit_ir, (unsigned long long)jit.stats.unit_ir_insns, jit.stats.unit_ir_why[0],
               jit.stats.unit_ir_why[1], jit.stats.unit_ir_why[2], jit.stats.unit_ir_why[3], jit.stats.unit_ir_why[4], jit.stats.unit_ir_why[5],
               jit.stats.unit_ir_why[6], jit.stats.unit_ir_why[7], (unsigned long long)jit.stats.unit_refused);
    if (ir_mode)
        if (jit.fu_async) printf("FUZZ ir async (mode %d): installed %llu, stale %llu\n", jit.fu_async, (unsigned long long)jit.stats.unit_async, (unsigned long long)jit.stats.unit_stale);
        printf("FUZZ ir: not units: truncated %u, one block %u, too long %u, code room %u, one block ran %u, compile failed %u\n", jit.stats.unit_why[0],
               jit.stats.unit_why[1], jit.stats.unit_why[2], jit.stats.unit_why[3], jit.stats.unit_why[4], jit.stats.unit_why[5]);
    printf("FUZZ x87 runs: %llu compiled (%llu instructions), commits %llu, bails %llu, prologue refusals %llu\n",
           (unsigned long long)jit.stats.x87_runs, (unsigned long long)jit.stats.x87_run_insns, (unsigned long long)x86::jit::g_x87_run_stats[0],
           (unsigned long long)x86::jit::g_x87_run_stats[1], (unsigned long long)x86::jit::g_x87_run_stats[2]);
    if (mmx_mode) {
        unsigned long long em = 0, fb = 0;
        for (unsigned op = 0x160; op < 0x200; op++) if (x86::jit::mmx_ext_op(op)) em += jit.stats.op_n[op], fb += jit.stats.fallback_ops[op];
        printf("FUZZ mmx: %llu MMX items emitted, %llu interpreter runs (slow paths and fallbacks)\n", em, fb);
    }
    printf("FUZZ cond: %zu 16 / 8-bit forms in the pool\n", c16s.size());
    printf("FUZZ G6: %llu flag records kept across stores, %llu store exits in the slow path\n", (unsigned long long)jit.stats.rec_kept,
           (unsigned long long)jit.stats.inval_moved);
    printf("FUZZ H1: %llu side jccs compiled, %llu probing blocks, decisions taken %llu fall-through %llu neither %llu (%zu idiom forms)\n",
           (unsigned long long)jit.stats.cmp_side, (unsigned long long)jit.stats.cmp_probe, (unsigned long long)jit.stats.cmp_decided[0],
           (unsigned long long)jit.stats.cmp_decided[1], (unsigned long long)jit.stats.cmp_decided[2], idioms.size());
    printf("FUZZ x87 lean: %llu unguarded arith, %llu unguarded m32 stores, %llu hoisted load groups\n",
           (unsigned long long)jit.stats.x87_lean_ops, (unsigned long long)jit.stats.x87_lean_st, (unsigned long long)jit.stats.x87_hoist_groups);
    printf("FUZZ x87 div: %llu fdiv / fdivr and %llu fsqrt compiled in runs (%zu forms)\n", (unsigned long long)jit.stats.x87_div_ops,
           (unsigned long long)jit.stats.x87_sqrt_ops, divs.size());
    return fails ? 1 : 0;
}
