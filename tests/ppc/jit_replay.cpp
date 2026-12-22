// Oracle vectors (tests/oracle: single x86 instructions recorded on a real CPU) through either tier, one instruction
// per block or unit, compared with the recorded result (tests/replay):
//   jit_replay vectors.bin [mode] [max-fail-logs]
// mode t1: tier 1, every vector as a block of one instruction ("REPLAY"). Tier 2 (scratch/olive-tier2-design.md "IR
// unit-test scope"): the function as the scanner sees it, lifted, then cut to the instruction under test (block 0
// exits after it; every other block is an exit to its guest address), so both modes run exactly one instruction.
// mode interp (default): verify -> promote -> lower_flags -> lower_x87 -> optimize -> run_ir (no backend: a failure is
//   a lift or pass bug).
// mode jit: the same state-form IR through the real Jit (jit::g_funit_test_ir instead of its lift): promote, the
//   lowerings, optimize, the backend, run as a hot unit for one instruction. A failure only here: a backend bug.
//   jit:N: at most N vectors per form (default 10; 0: all 60,475, ~7 min under qemu).
// mode edges: hand-picked instructions and register values the oracle vectors may lack (division boundaries ...)
//   through the interp-mode unit and through the x86 interpreter (the oracle validates it), whole state compared.
// mode dump:OP/REG (interp): prints the IR of the first units of that form.
// Per x86 form: native (IR only), interp (an Interp / Helper does the instruction), trapped (a guard sent it to the
// interpreter), refused (the front end or the Jit refused: the interpreter or tier 1 ran it). Prints
// "REPLAY: PASS" (t1), "REPLAYIR: PASS" (interp) or "REPLAYJIT: PASS" (jit) when every vector passed.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/jit.h"
#include "jit/tier.h"
#include "jit/x87/fast.h"
#include "jit/funit/discover.h"
#include "jit/funit/ir.h"
#include "jit/funit/ir_interp.h"
#include "jit/funit/lift.h"
#include "jit/funit/lower.h"
#include "jit/funit/promote.h"
#include "../oracle/vectors.h"
#include "../replay/replay.h"

using namespace x86;

struct FormUse { uint64_t native = 0, interp = 0, trapped = 0, refused = 0, unsupported = 0; std::string name; };
static std::map<uint32_t, FormUse> g_use;  // by opcode (0x1xx: 0F map) << 3 | modrm reg (group opcodes apart)
static std::map<std::string, uint64_t> g_why;
static bool g_jit_mode = false;
static const char *g_tag = "REPLAYIR";

static int g_dump_op = -1, g_dump_reg = -1, g_dumped = 0;

static uint64_t traps_total()
{
    uint64_t s = 0;
    for (uint64_t x : funit::ir_traps_hist) s += x;
    return s;
}

// the unit of the instruction at eip in state form (lifted and cut to it), or false (why: the reason)
static bool build_one(Memory &mem, uint32_t eip, funit::IrFunc &ir, std::string &why)
{
    // outside the vector's code window (jump targets): int3 filler, never run
    static uint8_t filler[64];
    if (!filler[0]) memset(filler, 0xCC, sizeof filler);
    const funit::CodeBytes cb = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        const uint8_t *p = mem.translate(a, n);
        return p ? p : n <= sizeof filler ? filler : nullptr;
    };
    funit::Function fn;
    funit::FunctionMap fm;
    fm.scan_function(cb, eip, fn);
    if (fn.truncated || fn.blocks.empty()) {  // tier 2 takes no such function (tier 1 runs it)
        char w[48];
        snprintf(w, sizeof w, "scan truncated at +%d", (int)(fn.trunc_at - eip));
        why = w;
        return false;
    }
    ir = funit::IrFunc();
    if (!funit::lift(fn, cb, ir)) return why = "lift", false;
    // cut: block 0 ends at its second Mark (the next instruction), the other blocks are exits
    for (size_t b = 0; b < ir.blocks.size(); b++) {
        funit::IrBlock &blk = ir.blocks[b];
        if (b == 0) {
            size_t k = 0;
            int marks = 0;
            for (; k < blk.body.size(); k++)
                if (ir.at(blk.body[k]).op == funit::Op::Mark && ++marks == 2) break;
            if (k == blk.body.size()) continue;  // the instruction ends the block: its own terminator
            const uint32_t next = ir.at(blk.body[k]).aux;
            blk.body.resize(k);
            blk.term = funit::Term();
            blk.term.end = funit::End::Exit, blk.term.target = next;
            blk.ninsn = 1;
        } else {
            blk.body.clear(), blk.params.clear();
            blk.term = funit::Term();
            blk.term.end = funit::End::Exit, blk.term.target = blk.eip;
            blk.ninsn = 0;
        }
    }
    ir.guest_insns = 1;
    const std::string e = funit::verify(ir);
    if (!e.empty()) return why = "verify: " + e.substr(0, 60), false;
    return true;
}

static FormUse &form_of(Cpu &c, Insn &in)
{
    const uint8_t *h = c.mem->translate(c.eip, 15);
    if (!h || decode(h, 15, in) != DecodeResult::OK) in = Insn{};
    FormUse &u = g_use[(uint32_t)in.op << 3 | (in.has_modrm ? in.reg : 0)];
    if (u.name.empty()) u.name = op_name(in);
    return u;
}
static void refused(FormUse &u, const std::string &why)
{
    u.refused++, g_why[why + " (" + u.name + ")"]++;
}
static bool has_interp_at(const funit::IrFunc &ir, uint32_t eip)
{
    for (const funit::IrBlock &blk : ir.blocks)
        for (funit::Val v : blk.body) {
            const funit::Inst &i = ir.at(v);
            if ((i.op == funit::Op::Interp && i.aux == eip) || (i.op == funit::Op::Helper && i.imm == eip)) return true;
        }
    return false;
}

// ---- mode interp
static void engine_interp(Cpu &c)
{
    c.fault = Fault::None;  // as Jit::run does (run_ir leaves it; Cpu::reset does not clear it)
    const uint32_t eip = c.eip;
    Insn in{};
    FormUse &u = form_of(c, in);
    funit::IrFunc ir;
    std::string e;
    if (!build_one(*c.mem, eip, ir, e)) { refused(u, e); step(c); return; }
    const char *stage = nullptr;
    if (!funit::promote(ir, &e)) stage = "promote";
    else if (!funit::lower_flags(ir, &e)) stage = "lower_flags";
    else if (!funit::lower_x87(ir, &e)) stage = "lower_x87";
    if (stage) { refused(u, std::string(stage) + (e.empty() ? "" : ": " + e.substr(0, 60))); step(c); return; }
    funit::optimize(ir);
    const bool dump = (int)in.op == g_dump_op && (g_dump_reg < 0 || (int)in.reg == g_dump_reg) && g_dumped < 3;
    if (dump) {
        g_dumped++;
        printf("DUMP %08x len %u, pre:", eip, in.len);
        for (int q = 0; q < 8; q++) printf(" %08x", c.r[q]);
        printf("\n%s", funit::to_text(ir).c_str());
    }
    const uint64_t t0 = traps_total();
    const funit::IrRun r = funit::run_ir(ir, c, 1);
    if (dump) {
        printf("DUMP after: why %d fault %d eip %08x:", (int)r.why, (int)c.fault, c.eip);
        for (int q = 0; q < 8; q++) printf(" %08x", c.r[q]);
        printf("\n");
    }
    if (r.why == funit::IrRun::UNSUPPORTED || r.why == funit::IrRun::MMIO) { u.unsupported++; return; }
    jit::materialize(c);  // the replay compares EFLAGS: fold a pending lazy record
    if (traps_total() != t0) u.trapped++;
    else if (has_interp_at(ir, eip)) u.interp++;
    else u.native++;
}

// ---- mode jit
static jit::Jit g_jit;
static Memory *g_mem;
static bool g_seam_ok;
static std::string g_seam_why;
static bool g_seam_interp;
static bool seam(uint32_t entry, funit::IrFunc &f)
{
    g_seam_ok = build_one(*g_mem, entry, f, g_seam_why);
    g_seam_interp = g_seam_ok && has_interp_at(f, entry);
    return g_seam_ok;
}
// tier 2 takes RAM at guest 0 with the code inside it: one 1 GB RAM (sparse) holds the replay's scratch area and code
static const uint32_t JRAM = 1u << 30;
static uint8_t *g_jram;
static uint8_t *backing(uint32_t guest, uint32_t size)
{
    if (!g_jram) {
        void *p = mmap(nullptr, JRAM, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "1 GB RAM reservation failed\n"); exit(2); }
        g_jram = (uint8_t *)p;
    }
    return guest + (uint64_t)size <= JRAM ? g_jram + guest : nullptr;
}
static void setup_jit(Memory &mem, uint8_t *, uint32_t, uint32_t)
{
    mem.map(0, JRAM, g_jram);  // the same bytes as the replay's regions (they map first and win)
    if (!g_jit.init(mem, g_jram, 0, JRAM, 4u << 20)) { fprintf(stderr, "jit init failed\n"); exit(2); }
    g_jit.max_block_insns = 1;
    g_jit.allow_outside_ram = true;
    g_jit.funit = g_jit.funit_ir = true;
    g_mem = &mem;
    jit::g_funit_test_ir = seam;
}
static const char *const WHY_SLOT[8] = {"entry hook", "lift", "promote", "lower", "backend", "alloc", "emit", "decode"};
// jump targets outside the replay's regions: int3 there, as the interp mode's scan sees them (the 1 GB RAM is zeros
// elsewhere, and the Jit's scanner would run through them to its size limit). Only taken / not taken is recorded.
static void fill_targets(uint32_t eip)
{
    static uint8_t filler[64];
    if (!filler[0]) memset(filler, 0xCC, sizeof filler);
    const auto in_regions = [](uint32_t a, uint32_t n) {
        return (a >= SCR && a + n <= SCR + SCR_SIZE) || (a >= CODE && a + n <= CODE + CODE_SIZE);
    };
    const funit::CodeBytes cb = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        return in_regions(a, n) ? g_jram + a : n <= sizeof filler ? filler : nullptr;
    };
    funit::Function fn;
    funit::FunctionMap fm;
    fm.scan_function(cb, eip, fn);
    for (const funit::Block &b : fn.blocks)
        if (!in_regions(b.start, 1) && (uint64_t)b.start + 16 <= JRAM) memset(g_jram + b.start, 0xCC, 16);
}
// mode t1: no tier 2, so the RAM is the replay's own scratch area
static void setup_t1(Memory &mem, uint8_t *scr, uint32_t base, uint32_t size)
{
    if (!g_jit.init(mem, scr, base, size, 4u << 20)) { fprintf(stderr, "jit init failed\n"); exit(2); }
    g_jit.max_block_insns = 1;
    g_jit.allow_outside_ram = true;
}
static void engine_t1(Cpu &c)
{
    g_jit.flush_all();  // the replay rewrites the code bytes for every vector
    g_jit.run(c, 1);
}
static void report_t1()
{
    const auto &s = g_jit.stats;
    printf("jit: %llu blocks, %llu instructions translated, %llu through the interpreter, %llu dispatcher steps\n",
           (unsigned long long)s.blocks, (unsigned long long)s.insns, (unsigned long long)s.fallback_insns, (unsigned long long)s.interp_steps);
    printf("jit x87 runs: %llu compiled (%llu instructions), commits %llu, bails %llu, prologue refusals %llu\n",
           (unsigned long long)s.x87_runs, (unsigned long long)s.x87_run_insns, (unsigned long long)jit::g_x87_run_stats[0],
           (unsigned long long)jit::g_x87_run_stats[1], (unsigned long long)jit::g_x87_run_stats[2]);
    std::vector<std::pair<uint64_t, int>> v;  // opcodes still run by the interpreter
    for (int o = 0; o < 0x200; o++)
        if (s.fallback_ops[o]) v.push_back({s.fallback_ops[o], o});
    std::sort(v.rbegin(), v.rend());
    printf("jit fallbacks by opcode:");
    for (auto &x : v) printf(" %03x:%llu", x.second, (unsigned long long)x.first);
    printf("\n");
}
static unsigned g_per_form = 10;  // mode jit:N: at most N vectors per form through the Jit (0: all), the rest stepped
static uint64_t g_sampled_out = 0;
static void engine_jit(Cpu &c)
{
    Insn in{};
    FormUse &u = form_of(c, in);
    if (g_per_form && u.native + u.interp + u.refused >= g_per_form) { g_sampled_out++; step(c); return; }
    fill_targets(c.eip);
    g_jit.flush_all();  // the replay rewrites the code bytes for every vector
    g_jit.fu_refused_.clear();
    g_jit.fu_hot_.insert(c.eip);
    const uint64_t units0 = g_jit.stats.unit_ir;
    uint32_t why0[8];
    memcpy(why0, g_jit.stats.unit_ir_why, sizeof why0);
    uint64_t uw0[6];
    for (int s = 0; s < 6; s++) uw0[s] = g_jit.stats.unit_why[s];
    g_seam_ok = false, g_seam_why = "the Jit did not ask for the unit";
    const uint64_t t0 = traps_total();
    const uint64_t fb0 = g_jit.stats.fallback_insns;
    g_jit.run(c, 1);
    if (g_jit.stats.unit_ir == units0) {
        static const char *const UW[6] = {"scan truncated", "leaf", "over 4000 instructions", "no code room", "unit why 4", "unit why 5"};
        std::string w = g_seam_ok ? "" : g_seam_why;
        for (int s = 0; s < 6; s++)
            if (g_jit.stats.unit_why[s] != uw0[s]) w = std::string("jit scan: ") + UW[s];
        for (int s = 0; s < 8; s++)
            if (g_jit.stats.unit_ir_why[s] != why0[s] && g_seam_ok) w = std::string("jit: ") + WHY_SLOT[s];
        refused(u, w.empty() ? "jit: not compiled" : w);
        return;
    }
    (void)fb0, (void)t0;
    if (g_seam_interp) u.interp++;
    else u.native++;
}

#include "cpu/x86_cpu_eq.h"
// ---- mode edges
static int run_edges()
{
    struct E { std::vector<uint8_t> code; uint32_t eax, ecx, edx; uint64_t mm0 = 0, mm1 = 0; };
    std::vector<E> es;
    // div / idiv r8 (cl) and r16 (cx) at their #DE and overflow boundaries
    const uint32_t ax8[] = {0x0000, 0x00FF, 0x7F00, 0x7FFF, 0x8000, 0xFF80, 0xFFFF, 0x0100, 0x00FE};
    const uint32_t c8[] = {0x00, 0x01, 0xFF, 0x80, 0x7F, 0x02};
    for (uint8_t modrm : {0xF1, 0xF9})  // div cl, idiv cl
        for (uint32_t a : ax8)
            for (uint32_t cl : c8) es.push_back({{0xF6, modrm}, 0x12340000u | a, 0x5600u | cl, 0x9ABC0000u});
    const uint32_t dxax[][2] = {{0x8000, 0x0000}, {0x7FFF, 0xFFFF}, {0xFFFF, 0x8000}, {0x0000, 0x8000}, {0xFFFF, 0xFFFF}, {0x0001, 0x0000}, {0, 0}};
    const uint32_t c16[] = {0x0000, 0x0001, 0xFFFF, 0x8000, 0x7FFF, 0x0002};
    for (uint8_t modrm : {0xF1, 0xF9})  // div cx, idiv cx
        for (auto &v : dxax)
            for (uint32_t cx : c16) es.push_back({{0x66, 0xF7, modrm}, 0x11110000u | v[1], 0x22220000u | cx, 0x33330000u | v[0]});
    g_per_form = 0;  // every case through the Jit
    // cmpxchg eax, ecx / cmpxchg al, cl (the destination is the accumulator: always equal) and cmpxchg ecx, edx
    for (uint32_t v : {0u, 1u, 0x80000000u, 0xFFFFFFFFu}) {
        es.push_back({{0x0F, 0xB1, 0xC8}, v, 0x13572468u, 0x2468ACE0u});
        es.push_back({{0x0F, 0xB0, 0xC8}, v, 0x13572468u, 0x2468ACE0u});
        es.push_back({{0x0F, 0xB1, 0xD1}, v, v, 0x2468ACE0u});           // ecx == eax: equal
        es.push_back({{0x0F, 0xB1, 0xD1}, v, v ^ 1, 0x2468ACE0u});       // not equal
    }
    // psrlw / psraw / psllw mm0, imm8 (0F 71 /2 /4 /6) at in-range counts, values with lane-crossing bits
    for (uint8_t modrm : {0xD0, 0xE0, 0xF0})
        for (uint8_t cnt : {0, 1, 7, 8, 15, 16, 255})
            for (uint64_t v : {0x8001FFFF7FFE0001ull, 0x00FF8000FFFF0000ull, 0x123456789ABCDEF0ull})
                es.push_back({{0x0F, 0x71, modrm, cnt}, 0, 0, 0, v});
    // shld / shrd eax, edx, cl at counts 0 1 31 32 33 (mod 32); xadd ecx, ecx / xadd eax, ecx; bswap eax
    for (uint8_t op : {0xA5, 0xAD})
        for (uint32_t cl : {0u, 1u, 31u, 32u, 33u, 0x41u})
            es.push_back({{0x0F, op, 0xD0}, 0x80000001u, 0x1200u | cl, 0x7FFFFFFEu});
    for (uint32_t v : {1u, 0x7FFFFFFFu, 0xFFFFFFFFu}) {
        es.push_back({{0x0F, 0xC1, 0xC9}, 0x5u, v, 0x9u});
        es.push_back({{0x0F, 0xC1, 0xC8}, 0x80000000u, v, 0x9u});
        es.push_back({{0x0F, 0xC8}, v * 0x01020304u, 0, 0});
    }
    // MMX shifts by mm1 (psrlw/d/q, psraw/d, psllw/d/q mm0, mm1) at count boundaries incl. a non-zero high dword;
    // pcmpgtb/w/d and pmulhw mm0, mm1 on sign boundaries
    for (uint8_t op : {0xD1, 0xD2, 0xD3, 0xE1, 0xE2, 0xF1, 0xF2, 0xF3})
        for (uint64_t c : {0ull, 1ull, 15ull, 16ull, 31ull, 32ull, 33ull, 63ull, 64ull, 0x100000001ull})
            es.push_back({{0x0F, op, 0xC1}, 0, 0, 0, 0x8001FFFF7FFE0001ull, c});
    for (uint8_t op : {0x64, 0x65, 0x66, 0xE5, 0xE4, 0xD5, 0xFC, 0xF9})
        for (uint64_t b : {0x8000000080000000ull, 0x7F7F7F7F7FFF7FFFull, 0xFFFFFFFF00000000ull})
            es.push_back({{0x0F, op, 0xC1}, 0, 0, 0, 0x807F00FF7FFF8000ull, b});
    // saturating / average / min-max / packs / pmaddwd / psadbw mm0, mm1 at lane boundaries; pmovmskb eax, mm0;
    // pextrw eax, mm0, j; pinsrw mm0, ecx, j
    for (uint8_t op : {0xEC, 0xED, 0xDC, 0xDD, 0xE8, 0xE9, 0xD8, 0xD9, 0xE0, 0xE3, 0xDA, 0xDE, 0xEA, 0xEE,
                       0x63, 0x67, 0x6B, 0xF5, 0xF6})
        for (uint64_t b : {0x8000800080008000ull, 0x7FFF7FFF7F7F7F7Full, 0x00FF00FF0180FF7Full, 0xFFFFFFFF00000000ull})
            es.push_back({{0x0F, op, 0xC1}, 0, 0, 0, 0x807F00FF7FFF8001ull, b});
    es.push_back({{0x0F, 0xD7, 0xC0}, 0x12345678u, 0, 0, 0x807F00FF7FFF8001ull});
    for (uint8_t j = 0; j < 5; j++) {
        es.push_back({{0x0F, 0xC5, 0xC0, j}, 0x12345678u, 0, 0, 0x807F00FF7FFF8001ull});
        es.push_back({{0x0F, 0xC4, 0xC1, j}, 0, 0xABCD1234u, 0, 0x807F00FF7FFF8001ull});
    }
    // the jit mode's RAM at guest 0: code at INSN_AT, the stack in the scratch area
    Memory mem;
    uint8_t *code = backing(CODE, CODE_SIZE);
    backing(SCR, SCR_SIZE);
    setup_jit(mem, nullptr, 0, 0);
    long fails = 0, native = 0;
    for (int jit_run = 0; jit_run < 2; jit_run++)
    for (const E &e : es) {
        memset(code, 0xCC, CODE_SIZE);
        memcpy(code + (INSN_AT - CODE), e.code.data(), e.code.size());
        Cpu a;
        a = Cpu();
        a.reset();
        a.fault = Fault::None;
        a.mem = &mem, a.eip = INSN_AT, a.r[0] = e.eax, a.r[1] = e.ecx, a.r[2] = e.edx, a.r[4] = SCR + 0x8000, a.eflags = 0x202;
        a.fpu.empty = 0xFF;
        if (e.mm0) {  // MMX state: TOP 0, all valid
            a.fpu.st[0].sig = e.mm0, a.fpu.st[1].sig = e.mm1, a.fpu.empty = 0;
            for (auto &r : a.fpu.st) r.se = 0xFFFF;
        }
        Cpu b = a;
        if (jit_run) engine_jit(a);
        else engine_interp(a);
        step(b);
        jit::materialize(a), jit::materialize(b);
        a.tsc = b.tsc;
        a.undef_flags = b.undef_flags = 0;
        if (e.code[0] == 0xF6 || e.code[1] == 0xF7) a.eflags &= ~F_ARITH, b.eflags &= ~F_ARITH;  // div / idiv: flags undefined
        char why[200] = "";
        if (!cpu_state_eq(a, b, why, sizeof why) && ++fails <= 10)
            printf("EDGES FAIL %s %02x %02x %02x eax %08x ecx %08x edx %08x: %s\n", jit_run ? "jit" : "interp", e.code[0], e.code[1], e.code.size() > 2 ? e.code[2] : 0,
                   e.eax, e.ecx, e.edx, why);
    }
    for (auto &x : g_use) native += x.second.native + x.second.trapped;
    printf("EDGES %zu cases x interp / jit (%ld as IR units), %ld differ\n", es.size(), native, fails);
    printf("EDGES: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "edges")) return run_edges();
    if (argc < 2) { fprintf(stderr, "usage: jit_replay vectors.bin [t1|interp|jit[:N]|dump:OP/REG] [max-fail-logs]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> data;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(f);
    const char *mode = argc > 2 ? argv[2] : "interp";
    if (!strncmp(mode, "dump:", 5)) sscanf(mode + 5, "%x/%d", (unsigned *)&g_dump_op, &g_dump_reg);
    g_jit_mode = !strncmp(mode, "jit", 3);
    if (g_jit_mode && mode[3] == ':') g_per_form = (unsigned)atoi(mode + 4);
    const bool t1 = !strcmp(mode, "t1");
    if (t1) g_tag = "REPLAY", g_replay_setup = setup_t1, g_replay_engine = engine_t1;
    else if (g_jit_mode) g_tag = "REPLAYJIT", g_replay_setup = setup_jit, g_replay_engine = engine_jit, g_replay_backing = backing;
    else g_replay_engine = engine_interp;
    const ReplayResult r = replay_vectors(data.data(), data.size(), [](const char *s) { puts(s); }, argc > 3 ? atoi(argv[3]) : 40);
    if (t1) {
        report_t1();
        printf("%s: %s\n", g_tag, !r.bad_file && r.run && !r.fail ? "PASS" : "FAIL");
        return !r.bad_file && r.run && !r.fail ? 0 : 1;
    }
    uint64_t tn = 0, ti = 0, tt = 0, tr = 0, tu = 0;
    std::vector<std::pair<uint64_t, uint32_t>> fall;
    for (auto &x : g_use) {
        tn += x.second.native, ti += x.second.interp, tt += x.second.trapped, tr += x.second.refused, tu += x.second.unsupported;
        const uint64_t notnative = x.second.interp + x.second.refused + x.second.unsupported;
        if (notnative) fall.push_back({notnative, x.first});
    }
    if (g_jit_mode)  // guard exits of generated code are counted only under the funitcount measurement: not here
        printf("%s units: native or trapped %llu, interp %llu, refused %llu, unsupported %llu (%u per form; %llu stepped)\n", g_tag,
               (unsigned long long)tn, (unsigned long long)ti, (unsigned long long)tr, (unsigned long long)tu, g_per_form,
               (unsigned long long)g_sampled_out);
    else
        printf("%s units: native %llu, interp %llu, trapped %llu, refused %llu, unsupported %llu\n", g_tag, (unsigned long long)tn,
               (unsigned long long)ti, (unsigned long long)tt, (unsigned long long)tr, (unsigned long long)tu);
    for (auto &w : g_why) printf("%s refused %6llu  %s\n", g_tag, (unsigned long long)w.second, w.first.c_str());
    std::sort(fall.rbegin(), fall.rend());
    printf("%s not native by form (opcode/reg: interp refused unsupported):\n", g_tag);
    for (size_t i = 0; i < fall.size(); i++) {
        const FormUse &u = g_use[fall[i].second];
        printf("  %03x/%u %-12s %6llu %6llu %6llu\n", fall[i].second >> 3, fall[i].second & 7, u.name.c_str(), (unsigned long long)u.interp,
               (unsigned long long)u.refused, (unsigned long long)u.unsupported);
    }
    printf("%s run %u pass %u fail %u unimpl %u (forms failing %u)\n", g_tag, r.run, r.pass, r.fail, r.unimpl, r.forms_failing);
    const bool ok = !r.bad_file && !r.fail && !tu;
    printf("%s: %s\n", g_tag, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
