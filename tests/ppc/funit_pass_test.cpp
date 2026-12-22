// IR pass test (tests/ppc/run.sh irpass [cases] [seed]): the tier-2 front end's passes in isolation, no backend.
// Random guest functions (x87, integer, MMX; forward branches and counted loops) are lifted, promoted and their flags
// lowered (lower.h); a copy then gets funit::optimize (step 6a). Both IR forms run in the IR interpreter (ir_interp)
// from the same random state and must agree with each other and with the x86 interpreter: registers, eip, EFLAGS,
// x87 / MMX, memory. The pass must also remove work: the totals of the checks it targets are printed and compared.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <string>
#include <vector>

#include "cpu/x86_cpu.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/funit/discover.h"
#include "jit/funit/ir_interp.h"
#include "jit/funit/lift.h"
#include "jit/funit/lower.h"
#include "jit/funit/promote.h"

using namespace x86;

static const uint32_t RAM = 16u << 20, CODE_AT = 0x100000, DATA_LO = 0x400000, DATA_SPAN = 0x1000;
static uint32_t rs = 1;
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return rs >> 8; }

static bool g_mmx_fn;  // an MMX function: integer and MMX pieces, no x87 (one in three; OLIVE_IRPASS_NOMMX=1: none). A
                       // function never holds both (verify: finding P)
// the guest code pieces: x87 runs over [esi / edi + d] (d < 0x40), integer ALU, MMX
static std::vector<uint8_t> piece()
{
    const unsigned b = (rnd() & 1) ? 6 : 7, d = (rnd() % 12) * 4, r = rnd() % 8;
    if (g_mmx_fn) {  // integer (19, 20) and MMX (21..23) pieces
        const unsigned c = 19 + rnd() % 5;
        if (c == 19) return {(uint8_t)(0x01 + 8 * (rnd() % 8)), (uint8_t)(0xC0 | (rnd() % 4) << 3 | (rnd() % 4))};
        if (c == 20) return {0x83, (uint8_t)(0xC0 | (rnd() % 8) << 3 | (rnd() % 4)), (uint8_t)rnd()};
        if (c == 21) return {0x0F, (uint8_t)(0xFC + rnd() % 3), (uint8_t)(0xC0 | (rnd() % 4) << 3 | (rnd() % 4))};
        if (c == 22) return {0x0F, 0x6F, (uint8_t)(0x40 | (rnd() % 4) << 3 | b), (uint8_t)(0x80 + (d & ~7))};
        return {0x0F, 0xD5, (uint8_t)(0xC0 | (rnd() % 4) << 3 | (rnd() % 4))};
    }
    const unsigned extra = rnd() % 16;  // control-word changes and interpreted x87 forms (value numbering's state reads)
    if (extra == 0) return {0xD9, (uint8_t)(0x68 | b), (uint8_t)(0xC0 + 2 * (rnd() % 8))};  // fldcw [b + 0xC0..]: CW_TABLE
    if (extra == 1) return {0xD9, 0xFE};                                                     // fsin (the interpreter)
    if (extra == 2) return {0xD9, (uint8_t)(0x78 | b), (uint8_t)0xE0};                       // fnstcw [b + 0xE0]
    switch (rnd() % 21) {
    case 0: return {0xD9, (uint8_t)(0x40 | b), (uint8_t)d};                             // fld m32
    case 1: return {0xDD, (uint8_t)(0x40 | b), (uint8_t)(d & ~7)};                      // fld m64
    case 2: return {0xD8, (uint8_t)(0x40 | (rnd() % 2) << 3 | b), (uint8_t)d};          // fadd / fmul m32
    case 3: return {0xD8, (uint8_t)(0x60 | (rnd() % 2) << 3 | b), (uint8_t)d};          // fsub / fsubr m32
    case 4: return {0xD8, (uint8_t)(0xC0 | (rnd() % 2) << 3 | r % 4)};                  // fadd / fmul st0, st(i)
    case 5: return {0xDC, (uint8_t)(0xC0 | (rnd() % 2) << 3 | (1 + r % 3))};            // fadd / fmul st(i), st0
    case 6: return {0xDE, (uint8_t)(0xC1 | (rnd() % 2) << 3)};                          // faddp / fmulp
    case 7: return {0xDE, (uint8_t)(0xE1 | (rnd() % 2) << 3)};                          // fsubrp / fsubp
    case 8: return {0xD8, (uint8_t)(0xF0 | (rnd() % 2) << 3 | (1 + r % 3))};            // fdiv / fdivr st0, st(i)
    case 9: return {0xD9, (uint8_t)(0x58 | b), (uint8_t)d};                             // fstp m32
    case 10: return {0xDD, (uint8_t)(0x58 | b), (uint8_t)(d & ~7)};                     // fstp m64
    case 11: return {0xD9, (uint8_t)(0xC0 | r % 4)};                                    // fld st(i)
    case 12: return {0xD9, (uint8_t)(0xC9 + r % 3)};                                    // fxch st(i)
    case 13: return {0xD9, (uint8_t)((rnd() & 1) ? 0xE0 : 0xE1)};                       // fchs / fabs
    case 14: return {0xDF, 0xE0};                                                       // fnstsw ax
    case 15: return {0xD8, (uint8_t)(0x50 | b), (uint8_t)d};                            // fcom m32
    case 16: return {0xDB, (uint8_t)(0x40 | b), (uint8_t)d};                            // fild m32
    case 17: return {0xDB, (uint8_t)(0x58 | b), (uint8_t)(0x40 + d)};                   // fistp m32 (above the floats)
    case 18: return {0xD9, 0xFA};                                                       // fsqrt
    case 19: return {(uint8_t)(0x01 + 8 * (rnd() % 8)), (uint8_t)(0xC0 | (rnd() % 4) << 3 | (rnd() % 4))};  // ALU r, r (eax..ebx)
    case 20: return {0x83, (uint8_t)(0xC0 | (rnd() % 8) << 3 | (rnd() % 4)), (uint8_t)rnd()};               // ALU r, imm8
    default: return {0x83, (uint8_t)(0xC0 | (rnd() % 8) << 3 | (rnd() % 4)), (uint8_t)rnd()};              // (unused)
    }
}

// the function holds MMX and x87 pieces: the reference comparison is skipped (finding P: the IR keeps the x87 TOP / tags
// / registers an MMX instruction changed; OLIVE_IRPASS_MIXED=1 compares anyway). The pass comparison always runs
static bool g_has_mmx, g_has_x87;
// a function: pieces, some forward branches over a piece, sometimes a counted loop (ecx 1..4) around a part, ret
static uint32_t make_code(uint8_t *ram)
{
    uint32_t pc = CODE_AT;
    auto put = [&](const std::vector<uint8_t> &v) { memcpy(ram + pc, v.data(), v.size()); pc += (uint32_t)v.size(); };
    const unsigned n = 3 + rnd() % 14;
    const bool loop = rnd() % 3 == 0;
    const unsigned lo = loop ? rnd() % n : n, hi = loop ? lo + 1 + rnd() % (n - lo) : n;
    uint32_t head = 0;
    g_has_mmx = g_has_x87 = false;
    g_mmx_fn = !getenv("OLIVE_IRPASS_NOMMX") && rnd() % 3 == 0;
    for (unsigned i = 0; i < n; i++) {
        if (loop && i == lo) { put({0xB9, (uint8_t)(1 + rnd() % 4), 0, 0, 0}); head = pc; }  // mov ecx, k
        const std::vector<uint8_t> p = piece();
        g_has_mmx |= p[0] == 0x0F, g_has_x87 |= p[0] >= 0xD8 && p[0] <= 0xDF;
        if (rnd() % 5 == 0) put({(uint8_t)(0x70 + rnd() % 16), (uint8_t)p.size()});  // jcc over it
        put(p);
        if (loop && i + 1 == hi) {  // dec ecx; jnz head (ecx is not a piece operand: the loop ends)
            put({0x49});
            const int32_t rel = (int32_t)head - (int32_t)(pc + 2);
            if (rel >= -128) put({0x75, (uint8_t)(int8_t)rel});
            else { put({0x0F, 0x85}); const int32_t r4 = (int32_t)head - (int32_t)(pc + 4); put({(uint8_t)r4, (uint8_t)(r4 >> 8), (uint8_t)(r4 >> 16), (uint8_t)(r4 >> 24)}); }
        }
    }
    put({0xC3});  // ret: leaves the unit
    return pc;
}

static void random_state(Cpu &c, uint8_t *ram)
{
    c.reset();
    for (int r = 0; r < 4; r++) c.r[r] = rnd();
    c.r[4] = DATA_LO + 0x20000;
    c.r[5] = rnd();
    c.r[6] = DATA_LO + (rnd() % 16) * 0x100, c.r[7] = DATA_LO + 0x800 + (rnd() % 16) * 0x100;
    c.eip = CODE_AT;
    c.eflags = 2 | (rnd() & 0x8D5);
    c.fpu.cw = (rnd() & 7) ? 0x027F : (uint16_t)(0x007F | (rnd() & 0xF) << 8);  // mostly nearest / 53-bit
    c.fpu.sw = (uint16_t)(rnd() & 0x4721);
    const unsigned nst = rnd() % 6;
    for (unsigned s = 0; s < nst; s++) {
        const double v = (double)(int32_t)rnd() / (double)(1 + (rnd() & 0xFF));
        uint64_t bits;
        memcpy(&bits, &v, 8);
        const unsigned e = (unsigned)(bits >> 52) & 0x7FF;
        F80 x{0, 0};
        if (e) x = F80{(1ull << 63) | ((bits & 0xFFFFFFFFFFFFFull) << 11), (uint16_t)((bits >> 63 ? 0x8000 : 0) | (e - 1023 + 16383))};
        // one in three: an edge value (not a double exactly: the IR's x87 Get makes it a NaN, every guard must hold)
        switch ((rnd() % 3) ? 99 : rnd() % 7) {
        case 0: x.sig |= 1 + (rnd() & 0x3FF); break;                                    // precision past a double
        case 1: x.se = (uint16_t)((x.se & 0x8000) | (16383 + 1100 + rnd() % 3000)); break;  // past the double's range
        case 2: x.se = (uint16_t)((x.se & 0x8000) | (16383 - 1030 - rnd() % 40)); break;    // a double denormal / below
        case 3: x = F80{0xC000000000000000ull, 0xFFFF}; break;                          // the indefinite NaN
        case 4: x = F80{0x8000000000000000ull, (uint16_t)(0x7FFF | (rnd() & 1) << 15)}; break;  // +-infinity
        case 5: x = F80{(uint64_t)rnd() << 20, 0}; break;                                // an F80 denormal
        case 6: x = F80{(uint64_t)rnd() << 30, (uint16_t)(1 + rnd() % 30000)}; break;   // unnormal (no integer bit)
        default: break;
        }
        c.fpu.top = (uint8_t)((c.fpu.top - 1) & 7);
        c.fpu.st[c.fpu.top] = x;
        c.fpu.empty &= (uint8_t)~(1u << c.fpu.top);
    }
    // data: floats (some zero, some negative, some at the edges), doubles, MMX lanes
    for (uint32_t i = DATA_LO; i < DATA_LO + 0x2000; i += 4) {
        const unsigned k = rnd() & 15;
        float fv = k == 0 ? 0.0f : (float)(int32_t)(rnd() & 0xFFFF) / (float)(1 + (rnd() & 0xFF));
        if (k == 1) fv = -fv;
        uint32_t bits;
        memcpy(&bits, &fv, 4);
        if (k == 2) bits = (rnd() & 0x807FFFFFu) | ((rnd() & 1) ? 0u : 0x7F800000u);  // denormal / NaN / infinity
        if (k == 3) bits = rnd();
        memcpy(ram + i, &bits, 4);
    }
    // CW_TABLE: control words at base + 0xC0 for every 0x100 step the bases take (nearest / truncate / 24-bit / unmasked)
    static const uint16_t cws[8] = {0x027F, 0x027F, 0x0F7F, 0x007F, 0x037F, 0x0A7F, 0x0272, 0x067F};
    for (uint32_t base = DATA_LO; base < DATA_LO + 0x2000; base += 0x100)
        for (int j = 0; j < 8; j++) memcpy(ram + base + 0xC0 + 2 * j, &cws[j], 2);
}

// the x87 state field by field (F80 has padding bytes: memcmp would compare them); "" when equal
static std::string fpu_diff(const Fpu &a, const Fpu &b)
{
    char t[200];
    std::string w;
    for (int i = 0; i < 8; i++)
        if (a.st[i].sig != b.st[i].sig || a.st[i].se != b.st[i].se)
            snprintf(t, sizeof t, " st%d %04x:%016llx/%04x:%016llx", i, a.st[i].se, (unsigned long long)a.st[i].sig, b.st[i].se,
                     (unsigned long long)b.st[i].sig), w += t;
    if (a.cw != b.cw || a.sw != b.sw || a.top != b.top || a.empty != b.empty)
        snprintf(t, sizeof t, " cw %04x/%04x sw %04x/%04x top %u/%u empty %02x/%02x", a.cw, b.cw, a.sw, b.sw, a.top, b.top, a.empty, b.empty), w += t;
    if (a.fop != b.fop || a.fcs != b.fcs || a.fds != b.fds || a.fip != b.fip || a.fdp != b.fdp)
        snprintf(t, sizeof t, " fop %03x/%03x fip %08x/%08x fdp %08x/%08x", a.fop, b.fop, a.fip, b.fip, a.fdp, b.fdp), w += t;
    return w;
}

struct Counts { unsigned insts = 0, traps = 0, fok = 0, cw = 0; };  // cw: tests of the control word (And on its value)
static Counts count(const funit::IrFunc &f)
{
    Counts n;
    auto is_cw = [&](funit::Val v) { return v && f.at(v).op == funit::Op::Get && f.at(v).aux == funit::L_FCW; };
    for (auto &b : f.blocks)
        for (funit::Val v : b.body) {
            const funit::Inst &i = f.at(v);
            n.insts++;
            n.traps += i.op == funit::Op::Trap;
            n.fok += i.op == funit::Op::FOk;
            n.cw += i.op == funit::Op::And && (is_cw(i.a) || is_cw(i.b));
        }
    return n;
}

// a guard's kind derived from its raw (lifted, unoptimized) condition: the lift's GuardKind tag must agree
static int kind_of(const funit::IrFunc &f, funit::Val c)
{
    using funit::Op;
    const funit::Inst &i = f.at(c);
    auto get = [&](funit::Val v, uint32_t loc) { return v && f.at(v).op == Op::Get && f.at(v).aux == loc; };
    auto and_get = [&](funit::Val v, uint32_t loc) {
        return v && f.at(v).op == Op::And && (get(f.at(v).a, loc) || get(f.at(v).b, loc));
    };
    switch (i.op) {
    case Op::FBad: return funit::G_RESULT;
    case Op::F32Bad: case Op::F64Bad: return funit::G_LOAD;
    case Op::F32StBad: return funit::G_STORE;
    case Op::I64Big: case Op::FRangeBad: return funit::G_INT64;
    case Op::DivSBad: case Op::LeU: return funit::G_DIV;
    case Op::VFBad: return funit::G_VF;
    case Op::Ne:
        if (get(i.a, funit::L_X87TOP)) return funit::G_TOP;
        if (and_get(i.a, funit::L_FCW)) return funit::G_CW;
        if (and_get(i.a, funit::L_MXCSR)) return funit::G_MXCSR;
        if (i.a && f.at(i.a).op == Op::And) return funit::G_ALIGN;  // (a & 15) != 0
        return funit::G_DIV;                                           // sx(q) != q
    case Op::And: return funit::G_CW;   // need_cw_int: (x != 3F) & (x != C3F)
    case Op::Or: return funit::G_FULL;  // tag empty | !FOk
    case Op::Eq: return funit::G_TAG;   // push: slot -1 not empty
    default: return -1;
    }
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 3000;
    rs = argc > 2 ? (uint32_t)atol(argv[2]) : 1;
    static uint8_t ram[RAM], code_only[RAM], ram_b[RAM], ram_r[RAM];
    Memory m;
    m.map(0, RAM, ram);
    long ran = 0, skipped = 0, refused = 0, fails = 0, ref_skipped = 0, stage_runs = 0, stage_mixed = 0;
    Counts before, after;
    long kinds[funit::G_N] = {}, kind_fails = 0;  // guards by GuardKind (lifted IR)
    const long only = getenv("OLIVE_IRPASS_ONLY") ? atol(getenv("OLIVE_IRPASS_ONLY")) : -1;  // one case (the random sequence kept)
    for (long it = 0; it < cases; it++) {
        memset(code_only + CODE_AT, 0xCC, 0x1000);
        const uint32_t end = make_code(code_only);
        Cpu c0;
        memcpy(ram + CODE_AT, code_only + CODE_AT, end - CODE_AT + 1);
        random_state(c0, ram);
        const funit::CodeBytes cb = [&](uint32_t a, uint32_t n) -> const uint8_t * {
            return a >= CODE_AT && a + n <= end + 1 ? ram + a : nullptr;
        };
        if (only >= 0 && it != only) continue;
        funit::Function fn;
        funit::FunctionMap fm;
        fm.scan_function(cb, CODE_AT, fn);
        funit::IrFunc a;
        std::string e;
        // the IR after each pass (lift, promote, lower_flags): every stage runs from the same state as the final one
        funit::IrFunc st[3];
        if (fn.truncated || !funit::lift(fn, cb, a) || !funit::verify(a).empty()) { refused++; continue; }
        st[0] = a;
        for (auto &bk : a.blocks)  // every guard's kind tag agrees with its condition
            for (funit::Val v : bk.body) {
                const funit::Inst &t = a.at(v);
                if (t.op != funit::Op::Trap) continue;
                const int want = kind_of(a, t.a), got = (int)(t.imm >> 16);
                kinds[got < funit::G_N ? got : 0]++;
                if (got == funit::G_OTHER || got != want) {
                    if (++kind_fails <= 10) printf("IRPASS FAIL case %ld: guard at %08x tagged kind %d, its condition says %d\n", it, t.aux, got, want);
                }
            }
        if (!funit::promote(a, &e)) { refused++; continue; }
        st[1] = a;
        if (!funit::lower_flags(a, &e)) { refused++; continue; }
        st[2] = a;
        if (!funit::lower_x87(a, &e)) { refused++; continue; }
        funit::IrFunc b = a;
        funit::optimize(b);
        const std::string vb = funit::verify(b);
        if (!vb.empty()) {
            fails++;
            if (fails <= 10) printf("PASS FAIL case %ld: verify after optimize: %s\n", it, vb.c_str());
            continue;
        }
        // three runs from the same state: IR without the pass, IR with it, the x86 interpreter
        memcpy(ram_b, ram, RAM);  // the start image (data + code)
        Cpu ca = c0, cbx = c0;
        ca.mem = &m;
        const funit::IrRun ra = funit::run_ir(a, ca, 400);
        memcpy(ram_r, ram, RAM);   // after run a
        memcpy(ram, ram_b, RAM);   // back to the start
        cbx.mem = &m;
        const funit::IrRun rb = funit::run_ir(b, cbx, 400);
        if (ra.why == funit::IrRun::UNSUPPORTED || ra.why == funit::IrRun::MMIO || ra.why == funit::IrRun::FAULT || ra.insns == 0) {
            skipped++;
            continue;
        }
        ran++;
        Counts ka = count(a), kb = count(b);
        before.insts += ka.insts, before.traps += ka.traps, before.fok += ka.fok, before.cw += ka.cw;
        after.insts += kb.insts, after.traps += kb.traps, after.fok += kb.fok, after.cw += kb.cw;
        std::string why;
        char t[160];
        jit::materialize(ca);
        jit::materialize(cbx);
        if (ra.why != rb.why || ra.insns != rb.insns) snprintf(t, sizeof t, " run %d/%d insns %llu/%llu", (int)ra.why, (int)rb.why, (unsigned long long)ra.insns, (unsigned long long)rb.insns), why += t;
        if (memcmp(ca.r, cbx.r, 32) || ca.eip != cbx.eip) why += " regs/eip";
        if ((ca.eflags ^ cbx.eflags) & F_ARITH) why += " eflags";
        const std::string fd = fpu_diff(ca.fpu, cbx.fpu);
        if (!fd.empty()) why += " fpu:" + fd;
        if (memcmp(ram, ram_r, RAM)) why += " memory";
        // each earlier stage against the final one (a): a difference names the pass that made it (the first stage that
        // agrees with a after one that does not: that pass)
        {
            // the window the cases write (data + stack); the final check above compares all of RAM
            const uint32_t WLO = DATA_LO, WN = 0x21000;
            static uint8_t ram_keep[WN];
            memcpy(ram_keep, ram + WLO, WN);
            static const char *const STAGE[3] = {"lift", "promote", "lower_flags"};
            // mixed x87 / MMX units (the backend refuses them): run_ir differs between stages there (finding P)
            const bool mixed_s = g_has_mmx && g_has_x87 && !getenv("OLIVE_IRPASS_MIXED");
            stage_mixed += mixed_s;
            for (int k = 0; k < 3 && !mixed_s; k++) {
                memcpy(ram + WLO, ram_b + WLO, WN);
                Cpu cs = c0;
                cs.mem = &m;
                const funit::IrRun rs = funit::run_ir(st[k], cs, 400);
                jit::materialize(cs);
                const bool same = rs.why == ra.why && rs.insns == ra.insns && !memcmp(cs.r, ca.r, 32) && cs.eip == ca.eip &&
                                  !((cs.eflags ^ ca.eflags) & F_ARITH) && fpu_diff(cs.fpu, ca.fpu).empty() &&
                                  !memcmp(ram + WLO, ram_r + WLO, WN);
                if (!same) {
                    why += std::string(" (stage ") + STAGE[k] + " differs from lower_x87:";
                    if (rs.why != ra.why || rs.insns != ra.insns) snprintf(t, sizeof t, " run %d/%d insns %llu/%llu", (int)rs.why, (int)ra.why, (unsigned long long)rs.insns, (unsigned long long)ra.insns), why += t;
                    if (memcmp(cs.r, ca.r, 32) || cs.eip != ca.eip) why += " regs/eip";
                    if ((cs.eflags ^ ca.eflags) & F_ARITH) snprintf(t, sizeof t, " eflags %03x/%03x", cs.eflags & F_ARITH, ca.eflags & F_ARITH), why += t;
                    const std::string sf = fpu_diff(cs.fpu, ca.fpu);
                    if (!sf.empty()) why += " fpu:" + sf;
                    if (memcmp(ram + WLO, ram_r + WLO, WN)) why += " memory";
                    why += ")";
                }
                stage_runs++;
            }
            memcpy(ram + WLO, ram_keep, WN);
        }
        // the reference: the x86 interpreter for as many instructions (the unpassed IR against it: the harness itself)
        Cpu cr = c0;
        memcpy(ram_r, ram, RAM);
        memcpy(ram, ram_b, RAM);
        cr.mem = &m;
        for (uint64_t i = 0; i < ra.insns; i++) {
            step(cr);
            if (cr.fault != Fault::None) break;
        }
        const bool mixed = g_has_mmx && g_has_x87 && !getenv("OLIVE_IRPASS_MIXED");
        ref_skipped += mixed;
        if (cr.fault == Fault::None && !mixed) {
            if (memcmp(ca.r, cr.r, 32)) why += " (ref: regs)";
            if (ca.eip != cr.eip) snprintf(t, sizeof t, " (ref: eip %08x/%08x)", ca.eip, cr.eip), why += t;
            if ((ca.eflags ^ cr.eflags) & F_ARITH) why += " (ref: eflags)";
            const std::string fr = fpu_diff(ca.fpu, cr.fpu);
            if (!fr.empty()) why += " (ref: fpu" + fr + ")";
        }
        if (!why.empty()) {
            fails++;
            if (fails <= 10) {
                printf("PASS FAIL case %ld:%s\n   code:", it, why.c_str());
                for (uint32_t q = CODE_AT; q < end; q++) printf(" %02x", code_only[q]);
                printf("\n   fpu in: top %u empty %02x cw %04x sw %04x\n", c0.fpu.top, c0.fpu.empty, c0.fpu.cw, c0.fpu.sw);
                printf("   run %d, %llu instructions; reference fault %d, eip %08x/%08x\n", (int)ra.why, (unsigned long long)ra.insns, (int)cr.fault, ca.eip, cr.eip);
                if (getenv("OLIVE_IRPASS_DUMP")) printf("--- without\n%s--- with\n%s", funit::to_text(a).c_str(), funit::to_text(b).c_str());
            }
        }
    }
    printf("IRPASS stages: %ld runs of the lift / promote / lower_flags IR against lower_x87's (%ld mixed x87 / MMX cases skipped)\n",
           stage_runs, stage_mixed);
    printf("IRPASS %ld cases: %ld ran, %ld skipped (fault / mmio / unsupported), %ld refused by the front end, %ld differ\n", cases, ran, skipped, refused, fails);
    printf("IRPASS reference (x86 interpreter) comparison skipped in %ld mixed x87 / MMX cases (finding P)\n", ref_skipped);
    printf("IRPASS work (ran cases): instructions %u -> %u, traps %u -> %u, FOk %u -> %u, control-word tests %u -> %u\n", before.insts,
           after.insts, before.traps, after.traps, before.fok, after.fok, before.cw, after.cw);
    printf("IRPASS guard kinds (lifted):");
    for (int g = 0; g < funit::G_N; g++) printf(" %d:%ld", g, kinds[g]);
    printf(", %ld disagree with their condition\n", kind_fails);
    const bool removed = after.traps < before.traps && after.fok < before.fok && after.cw < before.cw;
    if (!removed) printf("IRPASS FAIL: the pass removed none of a check kind\n");
    printf("IRPASS: %s\n", fails || kind_fails || !removed ? "FAIL" : "PASS");
    return fails || kind_fails || !removed ? 1 : 0;
}
