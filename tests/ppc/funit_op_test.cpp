// Level-2 tests (scratch/olive-tier2-design.md "Test structure"): one tier-2 backend op at a time. A hand-built IR
// unit (jit::g_funit_test_ir instead of the lift) goes through promote, the lowerings and the real backend, then runs
// under the Jit for every pair of an edge-value table; each result is compared with the reference function.
// Operands come from GPR pairs through FFromF64, so any double (zeros, denormals, infinities, NaN) reaches the op.
//   tests/ppc/run.sh optest [group]    groups: fbad, ops, flags, mem, mech, guards, ranges, global (default: all)
// The memory paths: OLIVE_FUNIT_STRESS=2 forces the slow path; OLIVE_OPTEST_WINDOW=fastmem / views runs on the
// console's fastmem window (fastmem_window.h), views adding the H1 window views.
// Group ops: every op as a one-op unit, the backend against run_ir on the same IR and inputs (ir_interp is the
// reference; irpass checks it against the x86 interpreter). Inputs: edge tables per type, filtered to the domain the
// lift guards (FToI32 integral in range, divisions without faults, ...).
// Prints "OPTEST: PASS" or "OPTEST: FAIL".
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <functional>
#include <map>
#include <vector>

#include "jit/jit.h"
#include "jit/tier.h"
#include "jit/funit/ir.h"
#include "jit/funit/ir_interp.h"
#include "jit/funit/lower.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "cpu/x86_cpu_eq.h"
#include "fastmem_window.h"

using namespace x86;
using namespace x86::funit;

static const uint32_t RAM = 16u << 20, CODE_AT = 0x100000, STACK = 0x300000;

// ---- building a unit's IR (state form)
struct Build {
    IrFunc &f;
    Val br = 0;  // set: the block ends in Branch on br (true: exit entry + 0x10, false: entry + 0x20)
    size_t blk = 0;  // the block emit() appends to
    Val emit(Op op, uint32_t aux = 0, Val a = 0, Val b = 0, Val c = 0, Val d = 0, uint32_t imm = 0)
    {
        Inst i;
        i.op = op, i.aux = aux, i.a = a, i.b = b, i.c = c, i.d = d, i.imm = imm;
        i.ty = result_type(op, aux);
        const Val v = f.add(i);
        f.blocks[blk].body.push_back(v);
        return v;
    }
    Val get(uint32_t loc) { Val v = emit(Op::Get, loc); f.at(v).ty = location_type(loc); return v; }
    void put(uint32_t loc, Val x) { emit(Op::Put, loc, x); }
};
// one block at entry: Mark, body(b), Exit to entry + 0x10 (ud2 there)
static void one_block(uint32_t entry, IrFunc &f, const std::function<void(Build &)> &body)
{
    f = IrFunc();
    f.entry = entry;
    f.blocks.resize(1);
    IrBlock &blk = f.blocks[0];
    blk.eip = entry, blk.ninsn = 1;
    f.block_at[entry] = 0;
    f.guest_insns = 1;
    Build b{f};
    b.emit(Op::Mark, entry);
    body(b);
    if (!b.br) {
        f.blocks[0].term.end = End::Exit;
        f.blocks[0].term.target = entry + 0x10;
        return;
    }
    for (int k = 1; k <= 2; k++) {  // two empty Exit blocks
        IrBlock x;
        x.eip = entry + 0x10 * (uint32_t)k;
        x.term.end = End::Exit;
        x.term.target = x.eip;
        f.blocks.push_back(x);
    }
    Term &t = f.blocks[0].term;
    t.end = End::Branch, t.v = b.br, t.t = 1, t.f = 2, t.target = entry + 0x10;
}

// ---- the Jit and a unit per entry
static uint8_t ram_buf[RAM + 16], *ram = ram_buf;  // or the fastmem window's heap
static bool g_views = false;
static Memory mem;
static jit::Jit J;
static std::map<uint32_t, std::function<void(Build &)>> g_units;
static std::map<uint32_t, std::function<void(IrFunc &)>> g_funcs;  // whole functions (several blocks)
static bool test_ir(uint32_t entry, IrFunc &f)
{
    auto fi = g_funcs.find(entry);
    if (fi != g_funcs.end()) {
        f = IrFunc();
        f.entry = entry;
        fi->second(f);
        return verify(f).empty();
    }
    auto it = g_units.find(entry);
    if (it == g_units.end()) return false;
    one_block(entry, f, it->second);
    return verify(f).empty();
}
static uint32_t g_next = CODE_AT;
static uint32_t add_unit(const std::function<void(Build &)> &body)
{
    const uint32_t e = g_next;
    g_next += 0x100;
    static const uint8_t code[] = {0x74, 0x00, 0xC3};  // jz +0; ret: two basic blocks (the function scan's minimum)
    memcpy(ram + e, code, sizeof code);
    ram[e + 0x10] = 0x0F, ram[e + 0x11] = 0x0B;  // ud2: where the unit exits (a branch's false side: + 0x20)
    ram[e + 0x20] = 0x0F, ram[e + 0x21] = 0x0B;
    g_units[e] = body;
    return e;
}
static long g_runs = 0, g_not_unit = 0;
static bool g_miss_quiet = false;  // group mech counts refusals itself
// run the unit at entry on c (state set by the caller); false: it did not run as an IR unit to its exit
static bool run(uint32_t entry, Cpu &c)
{
    c.mem = &mem;
    c.eip = entry;
    c.fault = Fault::None;
    c.r[4] = STACK;
    J.fu_refused_.clear();
    J.fu_hot_.insert(entry);
    J.run(c, 50);
    g_runs++;
    // tier 1 would run the guest bytes (jz; ret) and never reach entry + 0x10: there means the hand-built unit ran
    const bool ok = c.eip == entry + 0x10 || c.eip == entry + 0x20;
    if (!ok && !g_not_unit++ && !g_miss_quiet)  // the first time: where it ended and the unit counters
        printf("OPTEST first miss: entry %08x eip %08x fault %d units %llu ir refusals %u %u %u %u %u %u %u %u why %u %u %u %u %u %u\n",
               entry, c.eip, (int)c.fault, (unsigned long long)J.stats.unit_ir, J.stats.unit_ir_why[0], J.stats.unit_ir_why[1],
               J.stats.unit_ir_why[2], J.stats.unit_ir_why[3], J.stats.unit_ir_why[4], J.stats.unit_ir_why[5], J.stats.unit_ir_why[6],
               J.stats.unit_ir_why[7], J.stats.unit_why[0], J.stats.unit_why[1], J.stats.unit_why[2], J.stats.unit_why[3],
               J.stats.unit_why[4], J.stats.unit_why[5]),
        printf("OPTEST   blocks %llu refused %llu\n", (unsigned long long)J.stats.blocks, (unsigned long long)J.stats.unit_refused);
    return ok;
}

// ---- edge values
static std::vector<double> edge_values()
{
    const double p126 = ldexp(1.0, -126), p900 = ldexp(1.0, 900);
    std::vector<double> v = {0.0, 1.0, 1.5, 3.0, 1.0 / 3.0, 7.25, 1e10, 1e-10, 1e300, 1e-300,
                             4.9e-324, 1e-310, 2.2250738585072014e-308,  // smallest denormal, a denormal, DBL_MIN
                             p126, nextafter(p126, 0), nextafter(p126, 1), ldexp(1.0, -127), ldexp(1.0, -63),
                             p900, nextafter(p900, 0), nextafter(p900, INFINITY), ldexp(1.0, 450), ldexp(1.0, -450),
                             ldexp(1.0, -500), ldexp(1.0, 1000), 1.7976931348623157e308, INFINITY, NAN};
    const size_t n = v.size();
    for (size_t i = 0; i < n; i++) v.push_back(-v[i]);
    return v;
}
static void set_d(Cpu &c, int hi, int lo, double x)
{
    uint64_t u;
    memcpy(&u, &x, 8);
    c.r[hi] = (uint32_t)(u >> 32), c.r[lo] = (uint32_t)u;
}
static uint64_t bits(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }

// ---- groups
static long g_fail = 0;
static void fail(const char *what, double a, double b, uint32_t got, uint32_t want)
{
    if (++g_fail <= 20) printf("OPTEST FAIL %s: a %a b %a: got %u want %u\n", what, a, b, got, want);
}

// FBad (FK_ADD / SUB / MUL / DIV): the backend's fast test, zero path and helper against ir_fbad
static void group_fbad()
{
    static const struct { unsigned k; Op op; const char *name; } K[] = {
        {FK_ADD, Op::FAdd, "fbad add"}, {FK_SUB, Op::FSub, "fbad sub"}, {FK_MUL, Op::FMul, "fbad mul"}, {FK_DIV, Op::FDiv, "fbad div"}};
    const std::vector<double> v = edge_values();
    for (auto &k : K) {
        const unsigned kk = k.k;
        const Op op = k.op;
        const uint32_t e = add_unit([kk, op](Build &b) {
            const Val a = b.emit(Op::FFromF64, 0, b.get(L_GPR + 3), b.get(L_GPR + 1));  // ebx:ecx
            const Val y = b.emit(Op::FFromF64, 0, b.get(L_GPR + 6), b.get(L_GPR + 7));  // esi:edi
            const Val r = b.emit(op, 0, a, y);
            b.put(L_GPR + 0, b.emit(Op::FBad, kk, a, y, r));  // eax
            b.put(L_GPR + 2, b.emit(Op::FHi, 0, r));          // edx:ebp = r
            b.put(L_GPR + 5, b.emit(Op::FLo, 0, r));
        });
        long n = 0, set = 0;
        for (double a : v)
            for (double y : v) {
                Cpu c;
                c.reset();
                set_d(c, 3, 1, a), set_d(c, 6, 7, y);
                c.r[0] = 0xDEADBEEF;
                if (!run(e, c)) { fail(k.name, a, y, 99, 0); continue; }
                const double r = kk == FK_ADD ? a + y : kk == FK_SUB ? a - y : kk == FK_MUL ? a * y : a / y;
                const uint32_t want = ir_fbad(kk, a, y, r);
                const uint64_t rb = (uint64_t)c.r[2] << 32 | c.r[5];
                if (c.r[0] != want) fail(k.name, a, y, c.r[0], want);
                else if (rb != bits(r) && !(isnan(r) && (rb & 0x7FF0000000000000ull) == 0x7FF0000000000000ull)) fail(k.name, a, y, 98, 0);
                n++, set += want;
            }
        printf("OPTEST %s: %ld pairs (%ld bad)\n", k.name, n, set);
    }
}

// ---- group ops
static const uint32_t I32E[] = {0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000,
                                0x12345678, 0x7FFFFFFF, 0x80000000u, 0x80000001u, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xDEADBEEFu};
// F64 inputs: the edge table plus integral values (conversions) and the half-way cases of rounding
static std::vector<double> f64_values()
{
    std::vector<double> v = edge_values();
    const double ints[] = {2.0, 0.5, 2.5, 3.5, -0.5, 1e15, 4503599627370496.0, 9007199254740992.0, 2147483647.0, 2147483648.0,
                           -2147483648.0, 9.2233720368547748e18, 65535.0, 32767.5, 1.0 / 1024};
    for (double x : ints) v.push_back(x), v.push_back(-x);
    return v;
}
struct In { Ty t; };
struct OpCase {
    const char *name;
    Op op;
    uint32_t aux;
    std::vector<Ty> in;                                  // operand types (a, b, c, d)
    std::function<bool(const uint64_t *)> ok = nullptr;  // the domain (inputs as I32 or F64 bits)
};
static double d_of(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
static void group_ops()
{
    using T = Ty;
    auto integral = [](double x, double lim) { return x == x && x == trunc(x) && fabs(x) < lim; };
    std::vector<OpCase> cases = {
        {"add", Op::Add, 0, {T::I32, T::I32}}, {"sub", Op::Sub, 0, {T::I32, T::I32}}, {"and", Op::And, 0, {T::I32, T::I32}},
        {"or", Op::Or, 0, {T::I32, T::I32}}, {"xor", Op::Xor, 0, {T::I32, T::I32}}, {"shl", Op::Shl, 0, {T::I32, T::I32}},
        {"shr", Op::Shr, 0, {T::I32, T::I32}}, {"sar", Op::Sar, 0, {T::I32, T::I32}}, {"rol", Op::Rol, 0, {T::I32, T::I32}},
        {"ror", Op::Ror, 0, {T::I32, T::I32}}, {"mul", Op::Mul, 0, {T::I32, T::I32}}, {"mulhu", Op::MulHU, 0, {T::I32, T::I32}},
        {"mulhs", Op::MulHS, 0, {T::I32, T::I32}}, {"not", Op::Not, 0, {T::I32}}, {"neg", Op::Neg, 0, {T::I32}},
        {"zx8", Op::Zx8, 0, {T::I32}}, {"zx16", Op::Zx16, 0, {T::I32}}, {"sx8", Op::Sx8, 0, {T::I32}}, {"sx16", Op::Sx16, 0, {T::I32}},
        {"eq", Op::Eq, 0, {T::I32, T::I32}}, {"ne", Op::Ne, 0, {T::I32, T::I32}}, {"ltu", Op::LtU, 0, {T::I32, T::I32}},
        {"lts", Op::LtS, 0, {T::I32, T::I32}}, {"leu", Op::LeU, 0, {T::I32, T::I32}}, {"clz", Op::Clz, 0, {T::I32}},
        {"ctz", Op::Ctz, 0, {T::I32}}, {"bswap", Op::Bswap, 0, {T::I32}},
        {"divu", Op::DivU, 0, {T::I32, T::I32, T::I32}, [](const uint64_t *x) { return x[2] && x[0] < x[2]; }},
        {"remu", Op::RemU, 0, {T::I32, T::I32, T::I32}, [](const uint64_t *x) { return x[2] && x[0] < x[2]; }},
        {"divs", Op::DivS, 0, {T::I32, T::I32, T::I32}, [](const uint64_t *x) {
             const int64_t n = (int64_t)(x[0] << 32 | x[1]), d = (int32_t)(uint32_t)x[2];
             if (!d || (n == INT64_MIN && d == -1)) return false;
             const int64_t q = n / d;
             return q >= INT32_MIN && q <= INT32_MAX; }},
        {"rems", Op::RemS, 0, {T::I32, T::I32, T::I32}, [](const uint64_t *x) {
             const int64_t n = (int64_t)(x[0] << 32 | x[1]), d = (int32_t)(uint32_t)x[2];
             if (!d || (n == INT64_MIN && d == -1)) return false;
             const int64_t q = n / d;
             return q >= INT32_MIN && q <= INT32_MAX; }},
        {"divsbad", Op::DivSBad, 0, {T::I32, T::I32, T::I32}},
        {"select i32", Op::Select, 0, {T::I32, T::I32, T::I32}},
        {"select f64", Op::Select, 0, {T::I32, T::F64, T::F64}},
        {"fadd", Op::FAdd, 0, {T::F64, T::F64}}, {"fsub", Op::FSub, 0, {T::F64, T::F64}}, {"fmul", Op::FMul, 0, {T::F64, T::F64}},
        {"fdiv", Op::FDiv, 0, {T::F64, T::F64}}, {"fsqrt", Op::FSqrt, 0, {T::F64}}, {"fneg", Op::FNeg, 0, {T::F64}},
        {"fabs", Op::FAbs, 0, {T::F64}},
        {"ferrv add", Op::FErrV, FK_ADD, {T::F64, T::F64, T::F64}}, {"ferrv sub", Op::FErrV, FK_SUB, {T::F64, T::F64, T::F64}},
        {"ferrv mul", Op::FErrV, FK_MUL, {T::F64, T::F64, T::F64}}, {"ferrv div", Op::FErrV, FK_DIV, {T::F64, T::F64, T::F64}},
        {"ferrv sqrt", Op::FErrV, FK_SQRT, {T::F64, T::None, T::F64}}, {"ferrv tof32", Op::FErrV, FK_TOF32, {T::F64, T::None, T::F64}},
        {"ferrv toint", Op::FErrV, FK_TOINT, {T::F64, T::None, T::F64}},
        {"fbad add", Op::FBad, FK_ADD, {T::F64, T::F64, T::F64}}, {"fbad mul", Op::FBad, FK_MUL, {T::F64, T::F64, T::F64}},
        {"fbad div", Op::FBad, FK_DIV, {T::F64, T::F64, T::F64}}, {"fbad sqrt", Op::FBad, FK_SQRT, {T::F64, T::None, T::F64}},
        {"ffromf32", Op::FFromF32, 0, {T::I32}}, {"ffromf64", Op::FFromF64, 0, {T::I32, T::I32}},
        {"ffromi32", Op::FFromI32, 0, {T::I32}},
        {"ffromi64", Op::FFromI64, 0, {T::I32, T::I32}, [](const uint64_t *x) { const int64_t v = (int64_t)(x[0] << 32 | x[1]); return v <= (1ll << 53) && v >= -(1ll << 53); }},
        {"ftof32", Op::FToF32, 0, {T::F64}}, {"fhi", Op::FHi, 0, {T::F64}}, {"flo", Op::FLo, 0, {T::F64}},
        {"froundi", Op::FRoundI, 0, {T::F64, T::I32}},
        {"ftoi32", Op::FToI32, 0, {T::F64}, [=](const uint64_t *x) { return integral(d_of(x[0]), 2147483648.0); }},
        {"ftoi64hi", Op::FToI64Hi, 0, {T::F64}, [=](const uint64_t *x) { return integral(d_of(x[0]), 9.2233720368547758e18); }},
        {"ftoi64lo", Op::FToI64Lo, 0, {T::F64}, [=](const uint64_t *x) { return integral(d_of(x[0]), 9.2233720368547758e18); }},
        {"fcmp sw", Op::FCmp, 0, {T::F64, T::F64}}, {"fcmp efl", Op::FCmp, 1, {T::F64, T::F64}},
        {"fok", Op::FOk, 0, {T::F64}}, {"f32bad", Op::F32Bad, 0, {T::I32}}, {"f64bad", Op::F64Bad, 0, {T::I32, T::I32}},
        {"f32stbad", Op::F32StBad, 0, {T::F64, T::I32}}, {"i64big", Op::I64Big, 0, {T::I32, T::I32}},
        {"frangebad 2", Op::FRangeBad, 2, {T::F64}}, {"frangebad 4", Op::FRangeBad, 4, {T::F64}}, {"frangebad 8", Op::FRangeBad, 8, {T::F64}},
        {"x87mat", Op::X87Mat, 1, {T::I32, T::F64, T::F64, T::F64}},
    };
    // control words for FRoundI (every RC), F32 bit patterns for the single-precision inputs
    static const uint32_t CW[] = {0x037F, 0x027F, 0x0F7F, 0x0E7F, 0x077F, 0x0B7F};
    static const uint32_t F32E[] = {0, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x7F7FFFFFu,
                                    0x7F800000u, 0xFF800000u, 0x7FC00000u, 0x40490FDBu, 0x33800000u};
    const std::vector<double> fv = f64_values();
    for (const OpCase &k : cases) {
        // the operand values: a list per operand
        std::vector<std::vector<uint64_t>> lists;
        for (size_t q = 0; q < k.in.size(); q++) {
            std::vector<uint64_t> l;
            if (k.in[q] == Ty::None) l.push_back(0);
            else if (k.in[q] == Ty::F64) for (double x : fv) l.push_back(bits(x));
            else if (k.op == Op::FRoundI) for (uint32_t x : CW) l.push_back(x);
            else if (k.op == Op::FFromF32 || k.op == Op::F32Bad || k.op == Op::F32StBad) for (uint32_t x : F32E) l.push_back(x);
            else if (k.op == Op::Select && q == 0) l = {0, 1};
            else for (uint32_t x : I32E) l.push_back(x);
            lists.push_back(l);
        }
        // the unit: operands from GPRs (F64: a pair), the result in eax (I32) or edx:ebp (F64)
        const Op op = k.op;
        const uint32_t aux = k.aux;
        const std::vector<Ty> in = k.in;
        static const int regs[] = {3, 1, 6, 7, 0, 2, 5};  // ebx ecx esi edi eax edx ebp
        const uint32_t e = add_unit([op, aux, in](Build &b) {
            Val opd[4] = {0, 0, 0, 0};
            int r = 0;
            for (size_t q = 0; q < in.size(); q++) {
                if (in[q] == Ty::None) continue;
                if (in[q] == Ty::F64) {
                    const Val hi = b.get(L_GPR + regs[r]), lo = b.get(L_GPR + regs[r + 1]);
                    opd[q] = b.emit(Op::FFromF64, 0, hi, lo), r += 2;
                } else opd[q] = b.get(L_GPR + regs[r++]);
            }
            const Val v = b.emit(op, aux, opd[0], opd[1], opd[2], opd[3]);
            if (op == Op::Select) b.f.at(v).ty = in[1];
            if (b.f.at(v).ty == Ty::F64) b.put(L_GPR + 2, b.emit(Op::FHi, 0, v)), b.put(L_GPR + 5, b.emit(Op::FLo, 0, v));
            else b.put(L_GPR + 0, v);
        });
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        // every combination, or a fixed sample of them when there are many
        size_t total = 1;
        for (auto &l : lists) total *= l.size();
        const size_t n = total < 6000 ? total : 6000;
        uint32_t rs = 12345;
        long ran = 0, fails0 = g_fail;
        for (size_t it = 0; it < n; it++) {
            uint64_t x[4] = {0, 0, 0, 0};
            size_t idx = total < 6000 ? it : 0;
            for (size_t q = 0; q < lists.size(); q++) {
                size_t pick;
                if (total < 6000) pick = idx % lists[q].size(), idx /= lists[q].size();
                else rs = rs * 1103515245u + 12345u, pick = (rs >> 8) % lists[q].size();
                x[q] = lists[q][pick];
            }
            if (k.op == Op::FErrV || k.op == Op::FBad) {  // c is r = a op b (the lift's only form)
                const double a = d_of(x[0]), y = d_of(x[1]);
                const double r = aux == FK_ADD ? a + y : aux == FK_SUB ? a - y : aux == FK_MUL ? a * y : aux == FK_DIV ? a / y :
                                 aux == FK_SQRT ? sqrt(a) : aux == FK_TOF32 ? (double)(float)a : nearbyint(a);
                x[2] = bits(r);
                // FErrV: only where FBad passed (the lift traps before it otherwise)
                if (k.op == Op::FErrV && aux <= FK_SQRT && ir_fbad(aux, a, y, r)) continue;
                if (k.op == Op::FErrV && aux > FK_SQRT && !(r == r && fabs(r) < 1e300)) continue;
            }
            if (k.op == Op::X87Mat) {  // e finite; e != 0: v finite and nonzero (a zero / NaN r with an error fails FBad)
                const double ev = d_of(x[3]), vv = d_of(x[2]);
                if (!(fabs(ev) < INFINITY) || (ev != 0 && !(vv != 0 && fabs(vv) < INFINITY))) continue;
            }
            if (k.ok && !k.ok(x)) continue;
            Cpu c;
            c.reset();
            int r = 0;
            for (size_t q = 0; q < in.size(); q++) {
                if (in[q] == Ty::None) continue;
                if (in[q] == Ty::F64) c.r[regs[r]] = (uint32_t)(x[q] >> 32), c.r[regs[r + 1]] = (uint32_t)x[q], r += 2;
                else c.r[regs[r++]] = (uint32_t)x[q];
            }
            Cpu w = c;  // the reference
            w.mem = &mem, w.eip = e, w.r[4] = STACK;
            const IrRun rr = run_ir(ref, w, 10);
            if (rr.why != IrRun::EXIT) continue;
            if (!run(e, c)) { fail(k.name, d_of(x[0]), d_of(x[1]), 99, 0); continue; }
            ran++;
            bool same = c.eip == w.eip;
            for (int q = 0; q < 8; q++) same &= c.r[q] == w.r[q];
            if (!same && ++g_fail && g_fail - fails0 <= 3)
                printf("OPTEST FAIL %s: in %016llx %016llx %016llx %016llx: eax %08x/%08x edx:ebp %08x%08x/%08x%08x\n", k.name,
                       (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3],
                       c.r[0], w.r[0], c.r[2], c.r[5], w.r[2], w.r[5]);
        }
        printf("OPTEST ops %-12s %5ld cases%s\n", k.name, ran, g_fail > fails0 ? " FAIL" : "");
    }
}

// ---- group flags: CondK (value and fused branch), CondE (both), FlagsMat, on consistent lazy records
using jit::LF_ADD; using jit::LF_SUB; using jit::LF_LOGIC; using jit::LF_INC; using jit::LF_DEC; using jit::LF_SHL;
using jit::LF_SHR; using jit::LF_SAR; using jit::LF_ADC; using jit::LF_SBB; using jit::LF_SHLD; using jit::LF_SHRD;
struct Rec { uint32_t k, a, b, r, e; };
static uint32_t g_rs = 777;
static uint32_t rnd32() { g_rs = g_rs * 1103515245u + 12345u; return (g_rs >> 8) ^ (g_rs << 20); }
static uint32_t pick_i32() { return (rnd32() & 3) ? I32E[rnd32() % (sizeof I32E / 4)] : rnd32(); }
// a record as the lift makes it: a, b, r masked to the size, r = a op b; e: the arithmetic bits under it
static Rec make_rec(uint32_t op, unsigned lsz)
{
    const unsigned bits = 8u << lsz;
    const uint32_t m = bits == 32 ? 0xFFFFFFFFu : (1u << bits) - 1;
    uint32_t a = pick_i32() & m, b = pick_i32() & m, r = 0;
    static const uint32_t EP[] = {0, F_ARITH, F_CF, F_ZF | F_SF, F_OF | F_CF, F_PF | F_AF};
    const uint32_t e = (rnd32() & 1) ? EP[rnd32() % 6] : rnd32() & F_ARITH;
    switch (op) {
    case LF_ADD: r = a + b; break;
    case LF_SUB: r = a - b; break;
    case LF_LOGIC: r = (rnd32() & 1) ? a & b : a ^ b; break;
    case LF_INC: b = 1, r = a + 1; break;
    case LF_DEC: b = 1, r = a - 1; break;
    case LF_SHL: b = 1 + rnd32() % (bits - 1), r = a << b; break;
    case LF_SHR: b = 1 + rnd32() % (bits - 1), r = a >> b; break;
    case LF_SAR: b = 1 + rnd32() % (bits - 1), r = (uint32_t)(((int32_t)(a << (32 - bits))) >> (32 - bits + b)); break;
    case LF_ADC: r = a + b + 1; break;
    case LF_SBB: r = a - b - 1; break;
    case LF_SHLD: b = 1 + rnd32() % 31, r = (a << b) | (rnd32() >> (32 - b)); break;
    case LF_SHRD: b = 1 + rnd32() % 31, r = (a >> b) | (rnd32() << (32 - b)); break;
    }
    return Rec{op << 2 | lsz, a, b, r & m, e};
}
static long g_flag_cases = 0;
static void compare_regs(const char *name, const Cpu &c, const Cpu &w, const uint32_t *in, long fails0)
{
    bool same = c.eip == w.eip;
    for (int q = 0; q < 8; q++) same &= c.r[q] == w.r[q];
    if (!same && ++g_fail && g_fail - fails0 <= 3)
        printf("OPTEST FAIL %s: in %08x %08x %08x %08x %08x: eax %08x/%08x eip %08x/%08x\n", name, in[0], in[1], in[2], in[3], in[4],
               c.r[0], w.r[0], c.eip, w.eip);
}
// one unit body per form; inputs in ebx ecx esi edi ebp (kind / a / b / r / e as the op takes them)
static void flags_case(const char *name, const std::function<void(Build &)> &body, const std::function<bool(uint32_t *)> &gen, int n)
{
    const uint32_t e = add_unit(body);
    IrFunc ref;
    one_block(e, ref, g_units[e]);
    const long fails0 = g_fail;
    long ran = 0;
    for (int it = 0; it < n; it++) {
        uint32_t in[5];
        if (!gen(in)) continue;
        Cpu c;
        c.reset();
        c.r[3] = in[0], c.r[1] = in[1], c.r[6] = in[2], c.r[7] = in[3], c.r[5] = in[4];
        Cpu w = c;
        w.mem = &mem, w.eip = e, w.r[4] = STACK;
        if (run_ir(ref, w, 10).why != IrRun::EXIT) continue;
        if (!run(e, c)) { if (++g_fail - fails0 <= 3) printf("OPTEST FAIL %s: did not run\n", name); continue; }
        ran++;
        compare_regs(name, c, w, in, fails0);
    }
    if (g_fail > fails0) printf("OPTEST flags %-24s %5ld cases FAIL\n", name, ran);
    g_flag_cases += ran;
}
static void group_flags()
{
    struct K { uint32_t op; const char *n; };
    static const K ops[] = {{LF_ADD, "add"}, {LF_SUB, "sub"}, {LF_LOGIC, "logic"}, {LF_INC, "inc"}, {LF_DEC, "dec"}, {LF_SHL, "shl"},
                            {LF_SHR, "shr"}, {LF_SAR, "sar"}, {LF_ADC, "adc"}, {LF_SBB, "sbb"}, {LF_SHLD, "shld"}, {LF_SHRD, "shrd"}};
    char name[64];
    long kinds = 0;
    for (const K &o : ops)
        for (unsigned lsz = 0; lsz < 3; lsz++) {
            if ((o.op == LF_SHLD || o.op == LF_SHRD) && lsz != 2) continue;
            const uint32_t op = o.op;
            kinds++;
            for (unsigned cc = 0; cc < 16; cc++)
                for (int form = 0; form < 2; form++) {
                    const uint32_t aux = cc | (op << 2 | lsz) << 4;
                    snprintf(name, sizeof name, "condk %s%u cc%u %s", o.n, 8u << lsz, cc, form ? "branch" : "value");
                    flags_case(name, [aux, form](Build &b) {
                        const Val v = b.emit(Op::CondK, aux, b.get(L_GPR + 1), b.get(L_GPR + 6), b.get(L_GPR + 7), b.get(L_GPR + 5));
                        if (form) b.br = v; else b.put(L_GPR + 0, v);
                    }, [op, lsz](uint32_t *in) {
                        const Rec r = make_rec(op, lsz);
                        in[0] = r.k, in[1] = r.a, in[2] = r.b, in[3] = r.r, in[4] = r.e;
                        return true;
                    }, 60);
                }
        }
    for (unsigned cc = 0; cc < 16; cc++)
        for (int form = 0; form < 2; form++) {
            snprintf(name, sizeof name, "conde cc%u %s", cc, form ? "branch" : "value");
            static uint32_t combo;
            combo = 0;
            flags_case(name, [cc, form](Build &b) {
                const Val v = b.emit(Op::CondE, cc, b.get(L_GPR + 5));
                if (form) b.br = v; else b.put(L_GPR + 0, v);
            }, [](uint32_t *in) {  // every combination of the six arithmetic bits
                static const uint32_t bit[6] = {F_CF, F_PF, F_AF, F_ZF, F_SF, F_OF};
                uint32_t e = 0;
                for (int k = 0; k < 6; k++)
                    if ((combo >> k) & 1) e |= bit[k];
                combo++;
                in[0] = in[1] = in[2] = in[3] = 0, in[4] = e;
                return true;
            }, 64);
        }
    for (unsigned aux = 0; aux < 2; aux++) {
        snprintf(name, sizeof name, "flagsmat aux%u", aux);
        flags_case(name, [aux](Build &b) {
            const Val k = b.get(L_GPR + 3), a = b.get(L_GPR + 1), y = b.get(L_GPR + 6), r = b.get(L_GPR + 7), e = b.get(L_GPR + 5);
            Val v = b.emit(Op::FlagsMat, aux, k, a, y, r, e);
            if (aux == 1) v = b.emit(Op::And, 0, v, b.emit(Op::Const, 0, 0, 0, 0, 0, F_CF));  // only CF is defined
            b.put(L_GPR + 0, v);
        }, [](uint32_t *in) {
            static const uint32_t ops2[] = {0, LF_ADD, LF_SUB, LF_LOGIC, LF_INC, LF_DEC, LF_SHL, LF_SHR, LF_SAR, LF_ADC, LF_SBB, LF_SHLD, LF_SHRD};
            const uint32_t op = ops2[rnd32() % 13];
            const unsigned lsz = (op == LF_SHLD || op == LF_SHRD) ? 2 : rnd32() % 3;
            Rec r = op ? make_rec(op, lsz) : Rec{0, pick_i32(), pick_i32(), pick_i32(), rnd32() & F_ARITH};
            in[0] = r.k, in[1] = r.a, in[2] = r.b, in[3] = r.r, in[4] = r.e;
            return true;
        }, 3000);
    }
    printf("OPTEST flags: %ld kinds x 16 conditions x value / branch, CondE, FlagsMat: %ld cases\n", kinds, g_flag_cases);
}

// ---- group mem: Load / Store, sizes 1 2 4, classes any / stack, aligned / unaligned / page-crossing, the mirror
static const uint32_t DATA = 0x200000;
static void group_mem()
{
    static const uint32_t offs[] = {0, 1, 2, 3, 4, 5, 6, 7, 0xFFD, 0xFFE, 0xFFF, 0x1000, 0x7FFE, 0x7FFF};
    long ran = 0;
    for (unsigned size : {1u, 2u, 4u})
        for (unsigned cls : {(unsigned)M_ANY, (unsigned)M_STACK})
            for (int store = 0; store < 2; store++) {
                const uint32_t aux = size | cls << 8;
                const uint32_t e = add_unit([aux, store](Build &b) {
                    const Val a = b.get(L_GPR + 3);
                    if (store) b.emit(Op::Store, aux, a, b.get(L_GPR + 1));
                    else b.put(L_GPR + 0, b.emit(Op::Load, aux, a));
                });
                IrFunc ref;
                one_block(e, ref, g_units[e]);
                char name[48];
                snprintf(name, sizeof name, "%s%u %s", store ? "store" : "load", size * 8, cls == M_STACK ? "stack" : "any");
                const long fails0 = g_fail;
                // (guest address, RAM offset): RAM, the mirror; with views the virtual view and the mirror's physical view
                std::vector<std::pair<uint32_t, uint32_t>> bases = {{DATA, DATA}, {0x80000000u | DATA, DATA}};
                if (g_views) bases.push_back({FW_VLO + 0x800, FW_VRAM + 0x800}), bases.push_back({0x80000000u | (FW_VLO + 0x800), FW_VLO + 0x800});
                for (uint32_t o : offs)
                    for (size_t bi = 0; bi < bases.size(); bi++)
                        for (int vi = 0; vi < 6; vi++) {
                            if (cls == M_STACK && bi) continue;  // stack addresses are plain RAM
                            const uint32_t addr = bases[bi].first + o, val = I32E[(vi * 7 + o) % (sizeof I32E / 4)];
                            const uint32_t DATA_O = bases[bi].second;
                            for (uint32_t q = 0; q < 16; q++) ram[DATA_O + o - 4 + q] = (uint8_t)(0xA0 + q * 13 + vi);
                            uint8_t orig[16], after_ref[16];
                            memcpy(orig, ram + DATA_O + o - 4, 16);
                            Cpu c;
                            c.reset();
                            c.r[3] = addr, c.r[1] = val;
                            Cpu w = c;
                            w.mem = &mem, w.eip = e, w.r[4] = STACK;
                            if (run_ir(ref, w, 10).why != IrRun::EXIT) continue;
                            memcpy(after_ref, ram + DATA_O + o - 4, 16);
                            memcpy(ram + DATA_O + o - 4, orig, 16);
                            if (!run(e, c)) { if (++g_fail - fails0 <= 3) printf("OPTEST FAIL %s: did not run\n", name); continue; }
                            ran++;
                            const bool same = c.r[0] == w.r[0] && c.eip == w.eip && !memcmp(after_ref, ram + DATA_O + o - 4, 16);
                            if (!same && ++g_fail - fails0 <= 3)
                                printf("OPTEST FAIL %s: addr %08x val %08x: eax %08x/%08x mem %s\n", name, addr, val, c.r[0], w.r[0],
                                       memcmp(after_ref, ram + DATA_O + o - 4, 16) ? "differs" : "same");
                        }
                if (g_fail > fails0) printf("OPTEST mem %-14s FAIL\n", name);
            }
    printf("OPTEST mem (%s%s): %ld cases\n", getenv("OLIVE_OPTEST_WINDOW") ? getenv("OLIVE_OPTEST_WINDOW") : "no window",
           getenv("OLIVE_FUNIT_STRESS") ? ", stress" : "", ran);
}

// ---- group mech: writeback, spills, deopt, Interp calls, block parameters; whole Cpu state against run_ir
static uint32_t mrnd() { return rnd32(); }
// a random architectural state (finite x87 values, a valid TOP / tags, lazy flags folded)
static void random_state(Cpu &c)
{
    c = Cpu();
    c.reset();
    c.fault = Fault::None;  // reset() leaves it
    for (int q = 0; q < 8; q++) c.r[q] = pick_i32();
    c.eflags = 0x202 | (mrnd() & F_ARITH) | (mrnd() & 1) << 10;
    for (int k = 0; k < 8; k++) c.fpu.st[k].sig = 0x8000000000000000ull | ((uint64_t)mrnd() << 32 | mrnd()), c.fpu.st[k].se = (uint16_t)(0x3FFF - 20 + mrnd() % 40) | (uint16_t)((mrnd() & 1) << 15);
    static const uint16_t CWS[] = {0x037F, 0x027F, 0x0F7F, 0x0E7F, 0x077F, 0x0B7F};
    c.fpu.cw = CWS[mrnd() % 6];
    c.fpu.sw = (uint16_t)(mrnd() & 0xC7FF & ~0x3800);
    c.fpu.top = (uint8_t)(mrnd() & 7);
    c.fpu.empty = (uint8_t)mrnd();
    c.fpu.fop = (uint16_t)(mrnd() & 0x7FF), c.fpu.fcs = (uint16_t)mrnd(), c.fpu.fds = (uint16_t)mrnd();
    c.fpu.fip = mrnd(), c.fpu.fdp = mrnd();
}
// run the unit at e from state c under the Jit and run_ir; compare the whole state. false: a failure was counted
static bool mech_compare(const char *name, uint32_t e, const IrFunc &ref, const Cpu &start, long fails0, long &ran, long &refused)
{
    Cpu c = start, w = start;
    w.mem = &mem, w.eip = e, w.r[4] = STACK;
    c.r[4] = STACK;
    const IrRun rr = run_ir(ref, w, 100);
    if (rr.why != IrRun::EXIT && rr.why != IrRun::FAULT) return true;
    const long miss0 = g_not_unit;
    if (!run(e, c)) {
        if (c.fault != Fault::None && c.eip == w.eip) g_not_unit = miss0;  // a deopt to the ud2 at + 0x10: it faulted there
        else { refused++, g_not_unit = miss0; return true; }
    }
    ran++;
    jit::materialize(c), jit::materialize(w);
    c.tsc = w.tsc;
    if (c.eip == e + 0x10) c.fault = Fault::None;  // the ud2 end marker (the Jit runs it; run_ir stops at the exit)
    if (w.eip == e + 0x10) w.fault = Fault::None;
    char why[200] = "";
    if (cpu_state_eq(c, w, why, sizeof why)) return true;
    if (++g_fail - fails0 <= 3) printf("OPTEST FAIL mech %s: %s\n", name, why);
    return false;
}
static void group_mech()
{
    char name[64];
    long ran = 0, refused = 0;
    g_miss_quiet = true;
    // 1. writeback: every I32 / F64 location read into the IR (to eax / edx:ebp) and written back from ecx / ebx:ecx
    for (uint32_t loc = 0; loc < L_N; loc++) {
        const Ty t = location_type(loc);
        if (loc == L_X87TOP || loc == L_FLAGS || loc == L_GPR + 4 || (t != Ty::I32 && t != Ty::F64)) continue;
        if (loc >= L_XMM && loc < L_XMM + 8) continue;
        const uint32_t e = add_unit([loc, t](Build &b) {
            const Val g = b.get(loc);
            Val v;
            if (t == Ty::F64) {
                b.put(L_GPR + 2, b.emit(Op::FHi, 0, g)), b.put(L_GPR + 5, b.emit(Op::FLo, 0, g));
                v = b.emit(Op::FFromF64, 0, b.get(L_GPR + 3), b.get(L_GPR + 1));
            } else {
                if (loc != L_GPR) b.put(L_GPR + 0, g);
                v = b.get(L_GPR + 1);
            }
            b.put(loc, v);
        });
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        snprintf(name, sizeof name, "writeback loc %u", loc);
        const long fails0 = g_fail, r0 = ran, f0 = refused;
        const std::vector<double> fv = f64_values();
        for (int it = 0; it < 200; it++) {
            Cpu st;
            random_state(st);
            uint32_t x = pick_i32();  // ecx: the value written, in the location's domain
            if (loc == L_DF) x &= 1;
            else if (loc == L_FCW) x = (x & 0x0F3F) | 0x0040;
            else if (loc == L_X87TAG || loc == L_MMSE) x &= 0xFF;
            else if (loc == L_FSW || loc == L_FSWI) x &= 0xC7FF;
            else if (loc == L_FOP) x &= 0x7FF;
            else if (loc == L_FCS || loc == L_FDS) x &= 0xFFFF;
            else if (loc == L_EFL) x &= F_ARITH;
            else if (loc == L_MMXS) x = (x & 1) ? 0xFF00 : 0;
            else if (loc == L_MXCSR) x = 0x1F80 | (x & 0x6000);
            else if (loc == L_LFK) x = (1 + x % 10) << 2 | x % 3;
            st.r[1] = x;
            if (t == Ty::F64) {
                double d = fv[mrnd() % fv.size()];
                if (loc >= L_XSS && loc <= L_XSV && !(fabs(d) < 1e300)) d = 0.5;
                if (loc == L_XSS) d = fabs(d);
                set_d(st, 3, 1, d);
            }
            mech_compare(name, e, ref, st, fails0, ran, refused);
        }
        if (g_fail > fails0 || refused - f0) printf("OPTEST mech %-20s %4ld ran %4ld refused%s\n", name, ran - r0, refused - f0, g_fail > fails0 ? " FAIL" : "");
    }
    // 2. spills: 40 I32 and 24 F64 values live at once, summed at the end
    {
        const uint32_t e = add_unit([](Build &b) {
            std::vector<Val> iv, fvv;
            for (int k = 0; k < 40; k++) {
                const Val g = b.get(L_GPR + (k % 8 == 4 ? 0 : k % 8));
                iv.push_back(b.emit(Op::Xor, 0, g, b.emit(Op::Const, 0, 0, 0, 0, 0, 0x9E3779B1u * (k + 1))));
            }
            const Val x = b.emit(Op::FFromF64, 0, b.get(L_GPR + 3), b.get(L_GPR + 1));
            for (int k = 0; k < 24; k++) fvv.push_back(b.emit(Op::FMul, 0, x, b.emit(Op::FFromI32, 0, iv[k])));
            Val s = iv[0];
            for (int k = 1; k < 40; k++) s = b.emit(k & 1 ? Op::Add : Op::Xor, 0, s, iv[k]);
            Val fs = fvv[0];
            for (int k = 1; k < 24; k++) fs = b.emit(Op::FAdd, 0, fs, fvv[k]);
            b.put(L_GPR + 0, s), b.put(L_GPR + 2, b.emit(Op::FHi, 0, fs)), b.put(L_GPR + 5, b.emit(Op::FLo, 0, fs));
        });
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        const long fails0 = g_fail;
        for (int it = 0; it < 300; it++) {
            Cpu st;
            random_state(st);
            set_d(st, 3, 1, (double)(int32_t)pick_i32() / 8.0);
            mech_compare("spills", e, ref, st, fails0, ran, refused);
        }
    }
    // 3. deopt: dirty GPR / x87 / FCW locations and live values, then a Trap (taken when ecx is odd) to the ud2 at
    // + 0x10: the interpreter faults there with the state written back; else the unit goes on and exits there
    // 4. Interp: the same, with an Interp of "inc eax" (at + 0x30) between: values live across the call, eax reloaded
    for (int kind = 0; kind < 2; kind++) {
        const uint32_t e = add_unit([kind](Build &b) {
            const uint32_t at = b.f.entry + (kind ? 0x30 : 0x10);
            const Val a = b.get(L_GPR + 1), y = b.get(L_GPR + 3);
            const Val s1 = b.emit(Op::Add, 0, a, y), s2 = b.emit(Op::Xor, 0, a, b.emit(Op::Const, 0, 0, 0, 0, 0, 0x5555AAAAu));
            const Val x = b.emit(Op::FFromI32, 0, a);
            b.put(L_GPR + 6, s1), b.put(L_X87 + 0, x), b.put(L_FCW, b.emit(Op::Const, 0, 0, 0, 0, 0, 0x027F));
            b.emit(Op::Mark, at);
            if (kind) b.emit(Op::Interp, at);
            else b.emit(Op::Trap, at, b.emit(Op::And, 0, a, b.emit(Op::Const, 0, 0, 0, 0, 0, 1)));
            const Val e2 = b.get(L_GPR + 0);
            b.put(L_GPR + 7, b.emit(Op::Add, 0, s2, e2));
            b.put(L_X87 + 1, b.emit(Op::FAdd, 0, x, b.emit(Op::FFromI32, 0, s1)));
            b.put(L_GPR + 2, b.emit(Op::Sub, 0, s1, s2));
        });
        ram[e + 0x30] = 0x40;  // inc eax
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        const long fails0 = g_fail;
        for (int it = 0; it < 300; it++) {
            Cpu st;
            random_state(st);
            mech_compare(kind ? "interp" : "deopt", e, ref, st, fails0, ran, refused);
        }
    }
    // 5. block parameters: a loop (ecx & 15) + 1 times: eax += ecx, ecx -= 1, an F64 sum through the back edge
    {
        const uint32_t e = add_unit([](Build &) {});
        g_funcs[e] = [e](IrFunc &f) {
            f.blocks.resize(3);
            for (int k = 0; k < 3; k++) f.blocks[(size_t)k].eip = e + 0x40 * (uint32_t)k + (k ? 0x40 : 0), f.block_at[f.blocks[(size_t)k].eip] = k;
            f.blocks[0].eip = e, f.block_at.erase(e + 0x40 * 0 + 0), f.block_at[e] = 0;
            f.guest_insns = 3;
            Build b{f};
            b.emit(Op::Mark, e);
            b.put(L_GPR + 1, b.emit(Op::Add, 0, b.emit(Op::And, 0, b.get(L_GPR + 1), b.emit(Op::Const, 0, 0, 0, 0, 0, 15)), b.emit(Op::Const, 0, 0, 0, 0, 0, 1)));
            b.put(L_X87 + 0, b.emit(Op::FFromI32, 0, b.get(L_GPR + 3)));
            f.blocks[0].ninsn = 1, f.blocks[0].term.end = End::Jump, f.blocks[0].term.t = 1, f.blocks[0].term.target = f.blocks[1].eip;
            b.blk = 1;
            b.emit(Op::Mark, f.blocks[1].eip);
            const Val n = b.get(L_GPR + 1), acc = b.get(L_GPR + 0);
            b.put(L_GPR + 0, b.emit(Op::Add, 0, acc, n));
            b.put(L_X87 + 0, b.emit(Op::FAdd, 0, b.get(L_X87 + 0), b.emit(Op::FFromI32, 0, n)));
            const Val n1 = b.emit(Op::Sub, 0, n, b.emit(Op::Const, 0, 0, 0, 0, 0, 1));
            b.put(L_GPR + 1, n1);
            f.blocks[1].ninsn = 1;
            Term &t = f.blocks[1].term;
            t.end = End::Branch, t.v = b.emit(Op::Ne, 0, n1, b.emit(Op::Const, 0, 0, 0, 0, 0, 0)), t.t = 1, t.f = 2, t.target = f.blocks[1].eip;
            f.blocks[2].ninsn = 0, f.blocks[2].term.end = End::Exit, f.blocks[2].term.target = e + 0x10;
        };
        IrFunc ref;
        test_ir(e, ref);
        const long fails0 = g_fail;
        for (int it = 0; it < 300; it++) {
            Cpu st;
            random_state(st);
            mech_compare("loop params", e, ref, st, fails0, ran, refused);
        }
        // 6. budget exits: the same loop under budgets 1..24; run_ir gets the count the Jit ran and must stop at the
        // same block start with the same state
        long mid = 0, budget_cases = 0;
        for (uint64_t B = 1; B <= 24; B++)
            for (int it = 0; it < 12; it++) {
                Cpu st;
                random_state(st);
                st.r[1] |= 8;  // at least 9 iterations: most budgets end inside the loop
                Cpu c = st, w = st;
                c.mem = &mem, c.eip = e, c.fault = Fault::None, c.r[4] = STACK;
                J.fu_refused_.clear();
                J.fu_hot_.insert(e);
                const uint64_t n = J.run(c, B);
                g_runs++, budget_cases++;
                mid += c.eip != e + 0x10;
                w.mem = &mem, w.eip = e, w.r[4] = STACK;
                const IrRun rr = run_ir(ref, w, n);
                (void)rr;
                ran++;
                jit::materialize(c), jit::materialize(w);
                c.tsc = w.tsc;
                if (c.eip == e + 0x10) c.fault = Fault::None;
                if (w.eip == e + 0x10) w.fault = Fault::None;
                char why[200] = "";
                if (!cpu_state_eq(c, w, why, sizeof why) && ++g_fail - fails0 <= 3)
                    printf("OPTEST FAIL mech budget %llu (ran %llu): %s\n", (unsigned long long)B, (unsigned long long)n, why);
            }
        printf("OPTEST mech budget: %ld cases, %ld stopped inside the loop\n", budget_cases, mid);
    }
    // 7. a store into the unit's own guest bytes (+ 1: the jz displacement): the state as run_ir has it, the unit
    // dropped (drop_write), recompiled on the next run
    {
        const uint32_t e = add_unit([](Build &b) {
            const Val a = b.get(L_GPR + 1);
            b.emit(Op::Store, 1 | M_ANY << 8, b.emit(Op::Const, 0, 0, 0, 0, 0, b.f.entry + 1), a);
            b.put(L_GPR + 0, b.emit(Op::Add, 0, a, b.get(L_GPR + 3)));
        });
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        const long fails0 = g_fail;
        for (int it = 0; it < 20; it++) {
            Cpu st;
            random_state(st);
            ram[e + 1] = 0x00;
            Cpu w = st;
            w.mem = &mem, w.eip = e, w.r[4] = STACK;
            run_ir(ref, w, 100);
            const uint8_t want = ram[e + 1];
            ram[e + 1] = 0x00;
            J.invalidate(e, 16);  // the reference's write is not the Jit's: start from a fresh unit
            const uint64_t drops0 = J.stats.drop_write, units0 = J.stats.unit_ir;
            Cpu c = st;
            if (!run(e, c)) { if (++g_fail - fails0 <= 3) printf("OPTEST FAIL mech code store: did not run\n"); continue; }
            ran++;
            jit::materialize(c), jit::materialize(w);
            c.tsc = w.tsc, c.fault = w.fault = Fault::None;
            char why[200] = "";
            const bool dropped = J.stats.drop_write > drops0 && J.stats.unit_ir > units0;
            if ((!cpu_state_eq(c, w, why, sizeof why) || ram[e + 1] != want || !dropped) && ++g_fail - fails0 <= 3)
                printf("OPTEST FAIL mech code store: %s byte %02x/%02x drops %llu units %llu\n", why, ram[e + 1], want,
                       (unsigned long long)(J.stats.drop_write - drops0), (unsigned long long)(J.stats.unit_ir - units0));
        }
        ram[e + 1] = 0x00;
        printf("OPTEST mech code store: %llu units dropped by guest writes in all\n", (unsigned long long)J.stats.drop_write);
    }
    g_miss_quiet = false;
    printf("OPTEST mech: %ld cases, %ld refused (MXCSR: SSE)%s\n", ran, refused, g_fail ? " (failures above)" : "");
}

// ---- group guards (F1a.1): each value check as the lift emits it, its Trap right after it (the backend sends the
// check's "not bad" paths past the Trap): taken -> the interpreter runs the ud2 at + 0x10 (a fault there, nothing
// of the rest done); not taken -> eax = 0x600D and the exit. Backend against run_ir, whole state, edge inputs
static void group_guards()
{
    using T = Ty;
    struct G { const char *name; Op op; uint32_t aux; std::vector<Ty> in; };
    const std::vector<G> cases = {
        {"f32bad", Op::F32Bad, 0, {T::I32}}, {"f64bad", Op::F64Bad, 0, {T::I32, T::I32}},
        {"f32stbad", Op::F32StBad, 0, {T::F64}}, {"i64big", Op::I64Big, 0, {T::I32, T::I32}},
        {"frangebad 2", Op::FRangeBad, 2, {T::F64}}, {"frangebad 4", Op::FRangeBad, 4, {T::F64}},
        {"frangebad 8", Op::FRangeBad, 8, {T::F64}}, {"fbad add", Op::FBad, FK_ADD, {T::F64, T::F64}},
        {"fbad sub", Op::FBad, FK_SUB, {T::F64, T::F64}}, {"fbad mul", Op::FBad, FK_MUL, {T::F64, T::F64}},
        {"fbad div", Op::FBad, FK_DIV, {T::F64, T::F64}}};
    // I32 inputs: the edge table, single-precision classes, double high words and the 2^53 edge of I64Big
    std::vector<uint32_t> iv(I32E, I32E + sizeof I32E / 4);
    const uint32_t more[] = {0x3F800000u, 0x00000001u, 0x007FFFFFu, 0x00800000u, 0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                             0x000FFFFFu, 0x00100000u, 0x7FEFFFFFu, 0x7FF00000u, 0xFFF00000u, 0x7FF80000u, 0x001FFFFFu, 0x00200000u,
                             0xFFE00000u, 0xFFDFFFFFu, 0x00200001u, 0xFFE00001u};
    for (uint32_t x : more) iv.push_back(x);
    const std::vector<double> fv = f64_values();
    long ran = 0, refused = 0;
    const long fails0 = g_fail;
    g_miss_quiet = true;
    for (const G &k : cases) {
        const Op op = k.op;
        const uint32_t aux = k.aux;
        const std::vector<Ty> in = k.in;
        static const int regs[] = {3, 1, 6, 7};  // ebx ecx esi edi
        const uint32_t e = add_unit([op, aux, in](Build &b) {
            Val opd[2] = {0, 0};
            int r = 0;
            for (size_t q = 0; q < in.size(); q++) {
                if (in[q] == Ty::F64) {
                    const Val hi = b.get(L_GPR + regs[r]), lo = b.get(L_GPR + regs[r + 1]);
                    opd[q] = b.emit(Op::FFromF64, 0, hi, lo), r += 2;
                } else opd[q] = b.get(L_GPR + regs[r++]);
            }
            const uint32_t at = b.f.entry + 0x10;
            Val chk;
            if (op == Op::FBad) {  // c = r = a op b (the lift's form)
                static const Op ar[8] = {Op::FAdd, Op::FMul, Op::FAdd, Op::FAdd, Op::FSub, Op::FSub, Op::FDiv, Op::FDiv};
                const Val rr = b.emit(ar[aux], 0, opd[0], opd[1]);
                b.emit(Op::Mark, at);
                chk = b.emit(Op::FBad, aux, opd[0], opd[1], rr);
            } else if (op == Op::F32StBad) {  // b = the value's single bits (the lift's form)
                const Val bits = b.emit(Op::FToF32, 0, opd[0]);
                b.emit(Op::Mark, at);
                chk = b.emit(Op::F32StBad, 0, opd[0], bits);
            } else {
                b.emit(Op::Mark, at);
                chk = b.emit(op, aux, opd[0], opd[1]);
            }
            b.emit(Op::Trap, at, chk);
            b.put(L_GPR + 0, b.emit(Op::Const, 0, 0, 0, 0, 0, 0x600D));
        });
        IrFunc ref;
        one_block(e, ref, g_units[e]);
        std::vector<std::vector<uint64_t>> lists;
        for (Ty t : in) {
            std::vector<uint64_t> l;
            if (t == Ty::F64) for (double x : fv) l.push_back(bits(x));
            else for (uint32_t x : iv) l.push_back(x);
            lists.push_back(l);
        }
        const size_t total = lists.size() == 1 ? lists[0].size() : lists[0].size() * lists[1].size();
        long taken = 0;
        for (size_t it = 0; it < total; it++) {
            const uint64_t x0 = lists[0][it % lists[0].size()], x1 = lists.size() > 1 ? lists[1][it / lists[0].size()] : 0;
            Cpu st;
            st.reset();
            const uint64_t xs[2] = {x0, x1};
            int r = 0;
            for (size_t q = 0; q < in.size(); q++) {
                if (in[q] == Ty::F64) st.r[regs[r]] = (uint32_t)(xs[q] >> 32), st.r[regs[r + 1]] = (uint32_t)xs[q], r += 2;
                else st.r[regs[r++]] = (uint32_t)xs[q];
            }
            st.r[0] = 0xDEADBEEF;
            const long ran0 = ran;
            mech_compare(k.name, e, ref, st, fails0, ran, refused);
            if (ran > ran0) {  // which way it went (run_ir: eax untouched = taken)
                Cpu w = st;
                w.mem = &mem, w.eip = e, w.r[4] = STACK;
                run_ir(ref, w, 100);
                taken += w.r[0] != 0x600D;
            }
        }
        printf("OPTEST guards %-12s %5zu inputs, %ld taken%s\n", k.name, total, taken, g_fail > fails0 ? " FAIL" : "");
    }
    g_miss_quiet = false;
    printf("OPTEST guards: %ld cases, %ld refused%s\n", ran, refused, g_fail > fails0 ? " (failures above)" : "");
}

// ---- group ranges (F1a.2): an x87 chain as the lift emits it, from four m32 values (ebx ecx esi edi as single bits,
// each F32Bad-guarded): p = a * b, s = p + c * d, products of up to eight factors (the 8th's FBad cannot be dropped:
// 8 x 2^-126 < 2^-900), an fst m32 of s (F32StBad) and a fist m32 of a (FRangeBad 4). The optimizer drops the checks
// the ranges prove; (m + m) + m of the 8-factor product overflows near 2^1023 (its checks stay). The backend against
// run_ir on the unoptimized IR, whole state, every m32 edge class per operand
static void group_ranges()
{
    static const uint32_t F[] = {0, 0x80000000u, 0x3F800000u, 0xBF800000u, 0x00800000u, 0x80800000u, 0x7F7FFFFFu, 0xFF7FFFFFu,
                                 0x00000001u, 0x7F800000u, 0x7FC00000u, 0x4E800000u, 0x3F000000u, 0x7F3504F3u};
    const uint32_t e = add_unit([](Build &b) {
        const int regs[4] = {3, 1, 6, 7};
        Val x[4];
        uint32_t at = b.f.entry + 0x10;
        b.emit(Op::Mark, at);
        auto trap = [&](Val c) { b.emit(Op::Trap, at, c); };
        for (int k = 0; k < 4; k++) {
            const Val v = b.get(L_GPR + regs[k]);
            trap(b.emit(Op::F32Bad, 0, v));
            x[k] = b.emit(Op::FFromF32, 0, v);
        }
        auto ar = [&](Op op, unsigned kk, Val p, Val q) { const Val r = b.emit(op, 0, p, q); trap(b.emit(Op::FBad, kk, p, q, r)); return r; };
        const Val p = ar(Op::FMul, FK_MUL, x[0], x[1]);
        const Val s = ar(Op::FAdd, FK_ADD, p, ar(Op::FMul, FK_MUL, x[2], x[3]));
        Val m = p;
        for (int k = 2; k < 8; k++) m = ar(Op::FMul, FK_MUL, m, x[k & 3]);  // a b c d a b c d
        const Val t3 = ar(Op::FAdd, FK_ADD, ar(Op::FAdd, FK_ADD, m, m), m);  // overflows from ~2^1023: kept
        b.put(L_X87 + 1, t3);  // a second guest instruction from here: t3 is state at its checks
        at = b.f.entry + 0x20;
        b.emit(Op::Mark, at);
        const Val d = ar(Op::FSub, FK_SUB, s, x[0]);
        const Val sb = b.emit(Op::FToF32, 0, s);
        trap(b.emit(Op::F32StBad, 0, s, sb));
        trap(b.emit(Op::FRangeBad, 4, x[0]));
        b.put(L_GPR + 0, sb);
        b.put(L_GPR + 2, b.emit(Op::FHi, 0, m)), b.put(L_GPR + 5, b.emit(Op::FLo, 0, m));
        b.put(L_X87 + 0, d);
    });
    IrFunc ref;
    one_block(e, ref, g_units[e]);
    long ran = 0, refused = 0;
    const long fails0 = g_fail;
    const uint32_t drops0 = g_range_drops;
    g_miss_quiet = true;
    const size_t n = sizeof F / 4;
    for (size_t it = 0; it < n * n * n * n; it++) {
        Cpu st;
        st.reset();
        st.r[3] = F[it % n], st.r[1] = F[it / n % n], st.r[6] = F[it / (n * n) % n], st.r[7] = F[it / (n * n * n)];
        st.fpu.cw = 0x027F;
        mech_compare("ranges", e, ref, st, fails0, ran, refused);
    }
    g_miss_quiet = false;
    const uint32_t drops = g_range_drops - drops0;
    printf("OPTEST ranges: %ld cases, %ld refused, %u checks dropped by ranges%s\n", ran, refused, drops, g_fail > fails0 ? " (failures above)" : "");
    if (g_opt_ranges && !drops && ++g_fail) printf("OPTEST FAIL ranges: no check dropped\n");
}

// ---- group global (F1b): a diamond. B0 checks the control word, computes bad = ecx & 2 and branches on ecx & 1 to
// B1 / B2; each repeats the control-word check (dominated: dropped); B1 alone traps on bad. B3 joins, checks the
// control word again (dominated by B0: dropped) and traps on bad (B1 does not dominate it: kept, the B2 path needs
// it). Every block's start holds a ud2 (a taken Trap faults there). Backend against run_ir, whole state, random
// states (control words of every class). Mutation: dominators as the union over predecessors -> FAIL
static void group_global()
{
    const uint32_t e = add_unit([](Build &) {});
    const uint32_t B[4] = {e, e + 0x40, e + 0x60, e + 0x80};
    for (int k = 1; k < 4; k++) ram[B[k]] = 0x0F, ram[B[k] + 1] = 0x0B;
    g_funcs[e] = [e, B](IrFunc &f) {
        f.blocks.resize(4);
        for (int k = 0; k < 4; k++) f.blocks[(size_t)k].eip = B[k], f.block_at[B[k]] = k, f.blocks[(size_t)k].ninsn = 1;
        f.guest_insns = 4;
        Build b{f};
        auto K = [&](uint32_t x) { return b.emit(Op::Const, 0, 0, 0, 0, 0, x); };
        auto cw_check = [&](uint32_t at) {
            b.emit(Op::Trap, at, b.emit(Op::Ne, 0, b.emit(Op::And, 0, b.get(L_FCW), K(0x0F3F)), K(0x023F)));
        };
        b.emit(Op::Mark, B[0]);
        b.emit(Op::Mark, e + 0x10);  // B0 checks as the instruction at the ud2
        cw_check(e + 0x10);
        const Val bad = b.emit(Op::And, 0, b.get(L_GPR + 1), K(2));
        b.put(L_GPR + 6, bad);  // esi: carried to the blocks through state
        Term &t0 = f.blocks[0].term;
        t0.end = End::Branch, t0.v = b.emit(Op::And, 0, b.get(L_GPR + 1), K(1)), t0.t = 1, t0.f = 2, t0.target = B[1];
        for (int k = 1; k <= 2; k++) {
            b.blk = (size_t)k;
            b.emit(Op::Mark, B[k]);
            cw_check(B[k]);
            if (k == 1) b.emit(Op::Trap, B[k], b.get(L_GPR + 6));
            b.put(L_GPR + 0, b.emit(Op::Add, 0, b.get(L_GPR + 0), K((uint32_t)k)));
            Term &t = f.blocks[(size_t)k].term;
            t.end = End::Jump, t.t = 3, t.target = B[3];
        }
        b.blk = 3;
        b.emit(Op::Mark, B[3]);
        cw_check(B[3]);
        b.emit(Op::Trap, B[3], b.get(L_GPR + 6));
        b.put(L_GPR + 2, b.get(L_GPR + 0));
        f.blocks[3].term.end = End::Exit, f.blocks[3].term.target = e + 0x10;
    };
    IrFunc ref;
    if (!test_ir(e, ref)) { printf("OPTEST FAIL global: the IR does not verify\n"), g_fail++; return; }
    long ran = 0, refused = 0;
    const long fails0 = g_fail;
    const uint32_t drops0 = g_global_drops;
    g_miss_quiet = true;
    for (int it = 0; it < 2000; it++) {
        Cpu st;
        random_state(st);
        mech_compare("global", e, ref, st, fails0, ran, refused);
    }
    g_miss_quiet = false;
    const uint32_t drops = g_global_drops - drops0;
    printf("OPTEST global: %ld cases, %ld refused, %u traps dropped across blocks%s\n", ran, refused, drops, g_fail > fails0 ? " (failures above)" : "");
    if (g_opt_global && !drops && ++g_fail) printf("OPTEST FAIL global: no trap dropped\n");
}

int main(int argc, char **argv)
{
    const char *only = argc > 1 ? argv[1] : nullptr;
    const char *win = getenv("OLIVE_OPTEST_WINDOW");
    g_views = win && !strcmp(win, "views");
    if (win && !(ram = fastmem_window(J, RAM, g_views))) { printf("OPTEST: FAIL (fastmem window)\n"); return 2; }
    mem.map(0, RAM, ram);
    mem.map(0x80000000u, RAM, ram);
    if (g_views) mem.map_front(FW_VLO, FW_VHI - FW_VLO, ram + FW_VRAM);
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("OPTEST: FAIL (jit init)\n"); return 2; }
    if (win) J.set_rram(g_fw_win);
    if (J.fm_direct) J.mirror_hot = 0xFFFF;  // the loads stay unmasked: every mirror address faults
    if (g_views && !J.set_views(FW_VLO, FW_VHI, FW_VRAM)) { printf("OPTEST: FAIL (set_views)\n"); return 2; }
    J.funit = J.funit_ir = true;
    jit::g_funit_test_ir = test_ir;
    if (!only || !strcmp(only, "fbad")) group_fbad();
    if (!only || !strcmp(only, "ops")) group_ops();
    if (!only || !strcmp(only, "flags")) group_flags();
    if (!only || !strcmp(only, "mem")) group_mem();
    if (!only || !strcmp(only, "mech")) group_mech();
    if (!only || !strcmp(only, "guards")) group_guards();
    if (!only || !strcmp(only, "ranges")) group_ranges();
    if (!only || !strcmp(only, "global")) group_global();
    printf("OPTEST %ld runs, %ld not as an IR unit, %ld failures\n", g_runs, g_not_unit, g_fail);
    const bool ok = !g_fail && !g_not_unit && g_runs;
    printf("OPTEST: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
