// Checklist item 5 (interpreter fallbacks): the instruction forms the console's FALLBACK lines name (kit d3d1, 12-19:
// the two benchmark titles), each run in tier 1 and as a tier-2 unit from random states against the interpreter.
// Checks:
//  - the end state (registers, flags the interpreter defines, x87, memory) is the interpreter's, always;
//  - the forms in INLINE_T1 / INLINE_T2 (built) run there without an interpreter fallback: falling back again fails;
//  - every other form is listed as still falling back (the work list: a form moves to INLINE when it is built).
//   tests/ppc/run.sh fbforms [cases [form_name]]     prints "FBFORMS: PASS" / "FAIL"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <set>
#include <string>
#include <vector>

#include "jit/jit.h"
#include "jit/x87/fast.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "cpu/x86_cpu_eq.h"

using namespace x86;

static const uint32_t RAM = 4u << 20, CODE = 0x10000, STOP = 0x20000, DATA = 0x40000, STACK = 0x80000;
static uint8_t ram[RAM];
static Memory mem;
static jit::Jit J;

// esi = DATA (two floats the prologue loads), ebx = DATA + 0x100 (memory operand / xlat table), edi = DATA + 0x80
// x87: values the prologue pushes first (0-2); count: the opcode whose fallbacks count (0: the form's first)
struct Form { const char *name; std::vector<uint8_t> op; int x87; unsigned count = 0; };
static const std::vector<Form> forms = {
    // the windowed title, ship and glitch: D9 reg /4, xlat, rol r/m8 1, D9 /6 /7, sahf, xchg r/m8, movsx
    {"fchs", {0xD9, 0xE0}, 1}, {"fabs", {0xD9, 0xE1}, 1}, {"ftst", {0xD9, 0xE4}, 1}, {"fxam", {0xD9, 0xE5}, 1},
    {"fxam (empty)", {0xD9, 0xE5}, 0}, {"ftst; fnstsw ax", {0xD9, 0xE4, 0xDF, 0xE0}, 1, 0xD9}, {"fxam; fnstsw ax", {0xD9, 0xE5, 0xDF, 0xE0}, 1, 0xD9},
    {"xlat", {0xD7}, 0}, {"xlat; xlat", {0xD7, 0xD7}, 0},
    {"rol al, 1", {0xD0, 0xC0}, 0}, {"rol byte [ebx], 1", {0xD0, 0x03}, 0},
    {"ror al, 1", {0xD0, 0xC8}, 0}, {"rol bh, 1", {0xD0, 0xC7}, 0}, {"rol al, cl", {0xD2, 0xC0}, 0},
    {"ror byte [ebx], cl", {0xD2, 0x0B}, 0}, {"rol eax, cl", {0xD3, 0xC0}, 0}, {"ror dword [ebx], 1", {0xD1, 0x0B}, 0}, {"rol dl, 3", {0xC0, 0xC2, 0x03}, 0}, {"ror byte [ebx], 9", {0xC0, 0x0B, 0x09}, 0},
    {"f2xm1", {0xD9, 0xF0}, 1}, {"fyl2x", {0xD9, 0xF1}, 2}, {"fptan", {0xD9, 0xF2}, 1}, {"fpatan", {0xD9, 0xF3}, 2},
    {"fxtract", {0xD9, 0xF4}, 1}, {"fprem1", {0xD9, 0xF5}, 2}, {"fdecstp", {0xD9, 0xF6}, 1}, {"fincstp", {0xD9, 0xF7}, 1},
    {"fprem", {0xD9, 0xF8}, 2}, {"fyl2xp1", {0xD9, 0xF9}, 2}, {"fsqrt", {0xD9, 0xFA}, 1}, {"fsincos", {0xD9, 0xFB}, 1},
    {"frndint", {0xD9, 0xFC}, 1}, {"fscale", {0xD9, 0xFD}, 2}, {"fsin", {0xD9, 0xFE}, 1}, {"fcos", {0xD9, 0xFF}, 1},
    {"sahf", {0x9E}, 0}, {"sahf; setz / setc / setp", {0x9E, 0x0F, 0x94, 0xC1, 0x0F, 0x92, 0xC2, 0x0F, 0x9A, 0xC3}, 0},
    {"add; sahf; adc", {0x01, 0xD8, 0x9E, 0x11, 0xCA}, 0, 0x9E},
    {"xchg bl, al", {0x86, 0xC3}, 0}, {"xchg [ebx], al", {0x86, 0x03}, 0}, {"xchg ah, bl", {0x86, 0xDC}, 0},
    {"xchg al, al", {0x86, 0xC0}, 0}, {"xchg [ebx], bh", {0x86, 0x3B}, 0}, {"xchg [ebx], ecx", {0x87, 0x0B}, 0},
    {"xchg [ebx], ebx", {0x87, 0x1B}, 0},
    {"movsx eax, bl", {0x0F, 0xBE, 0xC3}, 0}, {"movsx eax, byte [ebx]", {0x0F, 0xBE, 0x03}, 0},
    // the fighting title: movzx (0F B6), the register and high-byte forms
    {"movzx eax, bl", {0x0F, 0xB6, 0xC3}, 0}, {"movzx eax, ah", {0x0F, 0xB6, 0xC4}, 0},
    {"movzx ax, bl", {0x66, 0x0F, 0xB6, 0xC3}, 0}, {"movzx cx, byte [ebx]", {0x66, 0x0F, 0xB6, 0x0B}, 0},
    {"movsx dx, ah", {0x66, 0x0F, 0xBE, 0xD4}, 0}, {"movsx bx, byte [ebx]", {0x66, 0x0F, 0xBE, 0x1B}, 0},
    {"movzx ax, word [ebx]", {0x66, 0x0F, 0xB7, 0x03}, 0}, {"movzx eax, byte [ebx]", {0x0F, 0xB6, 0x03}, 0},
    // tier 2: fwait; glitch: shifts
    // full-width operands (item 5, 12-21): st1 / st0 rounded to 53 bits, then a float under it
    {"fdivp; fld; fpatan", {0xDE, 0xF9, 0xD9, 0x06, 0xD9, 0xF3}, 2, 0xD9}, {"fdivp; fld; fprem", {0xDE, 0xF9, 0xD9, 0x06, 0xD9, 0xF8}, 2, 0xD9},
    {"fdivp; fld; fprem1", {0xDE, 0xF9, 0xD9, 0x06, 0xD9, 0xF5}, 2, 0xD9}, {"fdivp; fld; fxch; fprem", {0xDE, 0xF9, 0xD9, 0x06, 0xD9, 0xC9, 0xD9, 0xF8}, 2, 0xD9},
    {"fdivp; fsincos", {0xDE, 0xF9, 0xD9, 0xFB}, 2, 0xD9}, {"fdivp; fptan", {0xDE, 0xF9, 0xD9, 0xF2}, 2, 0xD9},
    {"fwait", {0x9B}, 1},
    {"sar eax, 1", {0xD1, 0xF8}, 0}, {"sar eax, cl", {0xD3, 0xF8}, 0}, {"shr eax, 5", {0xC1, 0xE8, 0x05}, 0},
    {"sar eax, 5", {0xC1, 0xF8, 0x05}, 0}, {"sar dword [ebx], cl", {0xD3, 0x3B}, 0},
};
// forms inline per tier (12-20 baseline; a form joins its tier's set when built there): falling back again fails
static const std::set<std::string> INLINE_T1 = {
    "fchs", "fabs", "fsqrt", "frndint", "fsin", "fcos", "fsincos", "fptan", "fpatan", "fprem", "fprem1", "fwait", "fdivp; fld; fpatan", "fdivp; fld; fprem", "fdivp; fld; fprem1", "fdivp; fld; fxch; fprem", "fdivp; fsincos", "fdivp; fptan", "sahf", "sahf; setz / setc / setp", "add; sahf; adc", "xlat", "xlat; xlat", "ftst", "fxam", "ftst; fnstsw ax", "fxam; fnstsw ax", "rol al, 1", "rol byte [ebx], 1", "ror al, 1",
    "rol bh, 1", "rol al, cl", "ror byte [ebx], cl", "rol dl, 3", "ror byte [ebx], 9", "rol eax, cl", "ror dword [ebx], 1",
    "xchg bl, al", "xchg [ebx], al", "xchg ah, bl", "xchg al, al", "xchg [ebx], bh", "xchg [ebx], ecx", "xchg [ebx], ebx",
    "movsx eax, bl", "movsx eax, byte [ebx]", "movzx eax, bl", "movzx eax, ah",
    "movzx ax, bl", "movzx cx, byte [ebx]", "movsx dx, ah", "movsx bx, byte [ebx]", "movzx ax, word [ebx]",
    "movzx eax, byte [ebx]", "sar eax, 1", "sar eax, cl", "shr eax, 5", "sar eax, 5", "sar dword [ebx], cl",
};
static const std::set<std::string> INLINE_T2 = {
    "fchs", "fabs", "fsqrt", "frndint", "fwait", "rol al, 1", "rol byte [ebx], 1", "ror al, 1", "rol bh, 1", "rol dl, 3",
    "ror byte [ebx], 9", "rol eax, cl", "ror dword [ebx], 1",
    "xchg bl, al", "xchg [ebx], al", "xchg ah, bl", "xchg al, al", "xchg [ebx], bh", "xchg [ebx], ecx", "xchg [ebx], ebx", "movsx eax, bl", "movsx eax, byte [ebx]",
    "movzx eax, bl", "movzx eax, ah", "movzx ax, bl", "movzx cx, byte [ebx]", "movsx dx, ah", "movsx bx, byte [ebx]", "movzx ax, word [ebx]", "movzx eax, byte [ebx]", "sar eax, 1", "sar eax, cl", "shr eax, 5",
    "sar eax, 5", "sar dword [ebx], cl",
};

static uint32_t rs = 1;
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return rs >> 8; }
// plain: ordinary nonzero values (no guard of tier 2's x87 entry trips on them: the inline check uses only these)
static float operand(bool plain)
{
    if (plain) return (float)(int32_t)(rnd() % 2000 + 1) / 8.0f * ((rnd() & 1) ? -1.f : 1.f);
    static const float edge[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.0f, -2.5f, 1e-30f, 1e30f, 0.75f, 100.0f, 1.0e-3f};
    switch (rnd() % 4) {
    case 0: return edge[rnd() % (sizeof edge / sizeof edge[0])];
    case 1: return (float)(int32_t)(rnd() % 2001 - 1000) / 8.0f;
    case 2: return ldexpf((float)(rnd() | 1) / 16777216.0f, (int)(rnd() % 60) - 30) * ((rnd() & 1) ? -1.f : 1.f);
    default: return (float)(int32_t)(rnd() % 200 - 100);
    }
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 64;
    mem.map(0, RAM, ram);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("FBFORMS: FAIL (jit init)\n"); return 2; }
    J.funit_ir = true;
    J.count_forms = true;  // the FALLBACK x87 forms counters (item 5 instrumentation) are checked below
    long fails = 0, still = 0;
    // one form by name, '_' for a space (run.sh splits arguments at spaces; diagnosis: the unit's guard counts too)
    std::string only_s = argc > 2 ? argv[2] : "";
    for (char &ch : only_s) if (ch == '_') ch = ' ';
    const char *only = argc > 2 ? only_s.c_str() : nullptr;
    J.fu_count = only != nullptr;
    for (const Form &f : forms) {
        if (only && strcmp(only, f.name)) continue;
        // the code: jz +0 (two blocks: a unit), the x87 prologue, the form, ret (to STOP)
        memset(ram + CODE, 0xCC, 0x40);
        uint8_t *c = ram + CODE;
        *c++ = 0x74, *c++ = 0x00;
        if (f.x87 >= 1) *c++ = 0xD9, *c++ = 0x06;              // fld dword [esi]
        if (f.x87 >= 2) *c++ = 0xD9, *c++ = 0x46, *c++ = 0x04;  // fld dword [esi + 4]
        memcpy(c, f.op.data(), f.op.size()), c += f.op.size();
        *c++ = 0xC3;
        // the form's opcode as the fallback counters index it (Jit::stats.fallback_ops: op & 0x1FF, 0F xx = 0x100 | xx)
        size_t o = 0;
        while (f.op[o] == 0x66) o++;
        const unsigned opi = f.count ? f.count : f.op[o] == 0x0F ? 0x100u | f.op[o + 1] : f.op[o];
        unsigned long fb[3] = {}, units = 0;
        long ff = 0;
        for (int tier = 1; tier <= 2; tier++) {
            J.flush_all();
            J.fu_refused_.clear();
            J.funit = tier == 2;
            const uint64_t u0 = J.stats.unit_ir;
            rs = 1;
            for (long it = 0; it < cases; it++) {
                for (int k = 0; k < 0x200; k++) ram[DATA + k] = (uint8_t)rnd();
                const bool plain = it & 1;  // odd cases: plain operands, counted for the inline check
                for (int k = 0; k < 2; k++) {  // little-endian guest memory (the host is big-endian)
                    float v = operand(plain);
                    if (plain && !strcmp(f.name, "fsqrt")) v = fabsf(v);  // in its domain (a negative one is a slow path)
                    uint32_t bits;
                    memcpy(&bits, &v, 4);
                    for (int i = 0; i < 4; i++) ram[DATA + 4 * k + i] = (uint8_t)(bits >> (8 * i));
                }
                static Cpu zero;  // static: every field zero (reset() clears only those before mem; fault is after it)
                Cpu st = zero;
                st.reset();
                st.eip = CODE;
                for (int r = 0; r < 8; r++) st.r[r] = rnd() ^ rnd() << 16;
                st.r[ESP] = STACK, st.r[ESI] = DATA, st.r[EBX] = DATA + 0x100, st.r[EDI] = DATA + 0x80;
                st.r[ECX] = (st.r[ECX] & ~0xFFu) | (rnd() % 40);  // shift counts, masked and not
                st.eflags = 2 | (rnd() & 0x8D5);
                st.fpu.cw = 0x027F;  // the games' control word (53-bit precision; tier 2's x87 guards expect it)
                for (int k = 0; k < 4; k++) ram[STACK + k] = (uint8_t)(STOP >> (8 * k));
                static uint8_t data0[0x200], data_a[0x200];
                memcpy(data0, ram + DATA, 0x200);
                Cpu a = st, b = st;
                a.mem = b.mem = &mem;
                if (tier == 2) J.fu_hot_.insert(CODE);
                const unsigned long f0 = (unsigned long)J.stats.fallback_ops[opi];
                for (int k = 0; k < 20 && a.eip != STOP && a.fault == Fault::None; k++) J.run(a, 1000);
                const unsigned long f1 = (unsigned long)J.stats.fallback_ops[opi];
                if (it > 1 && plain) fb[tier] += f1 - f0;  // the first runs may compile through the interpreter
                memcpy(data_a, ram + DATA, 0x200);
                memcpy(ram + DATA, data0, 0x200);
                for (int k = 0; k < 4; k++) ram[STACK + k] = (uint8_t)(STOP >> (8 * k));
                for (int k = 0; k < 200 && b.eip != STOP && b.fault == Fault::None; k++) step(b);
                if (a.eip == STOP) a.fault = Fault::None;
                if (b.eip == STOP) b.fault = Fault::None;
                jit::materialize(a), jit::materialize(b);
                a.tsc = b.tsc;
                char why[200] = "";
                if (b.eip != STOP || !cpu_state_matches(a, b, why, sizeof why) || memcmp(data_a, ram + DATA, 0x200)) {
                    if (++ff <= 3) printf("FBFORMS FAIL %-22s tier %d case %ld: %s\n", f.name, tier, it, b.eip != STOP ? "interpreter did not finish" : why[0] ? why : "memory");
                }
            }
            if (tier == 2) units = (unsigned long)(J.stats.unit_ir - u0);
            if (tier == 2 && only) J.report_unit_counts([](const char *l) { printf("%s\n", l); });
        }
        if (!units) printf("FBFORMS FAIL %-22s never ran as a unit\n", f.name), ff++;
        // the x87 register-form counter names the instruction: d9/6.2 for fptan (tier 2 still falls back there)
        if (!strcmp(f.name, "fptan") && J.stats.fallback_x87r[1 * 64 + 6 * 8 + 2] == 0)
            printf("FBFORMS FAIL fptan: the x87 form counter d9/6.2 stayed 0\n"), ff++;
        if (!strcmp(f.name, "fptan") && J.stats.fallback_x87r[1 * 64 + 6 * 8 + 3] != 0)
            printf("FBFORMS FAIL fptan: counted as d9/6.3\n"), ff++;
        const bool t1i = fb[1] == 0, t2i = fb[2] == 0;
        if (INLINE_T1.count(f.name) && !t1i) printf("FBFORMS FAIL %-22s inline in tier 1, falls back again (%lu)\n", f.name, fb[1]), ff++;
        if (INLINE_T2.count(f.name) && !t2i) printf("FBFORMS FAIL %-22s inline in tier 2, falls back again (%lu)\n", f.name, fb[2]), ff++;
        if (!t1i || !t2i) still++;
        printf("FBFORMS %-22s t1 %-8s t2 %-8s%s\n", f.name, t1i ? "inline" : "fallback", t2i ? "inline" : "fallback", ff ? " FAIL" : "");
        fails += ff;
    }
    printf("FBFORMS %zu forms, %ld still fall back in a tier, %ld failures\n", forms.size(), still, fails);
    printf("FBFORMS: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
