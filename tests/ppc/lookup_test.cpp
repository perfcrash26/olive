// The dispatcher's lookup counters (item 7: Stats::lk_why, lk_coll, lk_stale): why the dispatcher ran and how its
// lookup went. Guest loops of indirect jumps (jmp eax, the target loaded from memory) between two blocks whose eips share
// a direct-table slot (they evict each other: every jump a collision through the hash map) or do not (after the first
// round every jump stays in generated code). Also: one slice-start lookup per run(), a static exit counted once (then
// linked), and the guest result equal to the interpreter's.
//   tests/ppc/run.sh lookup      prints "LOOKUP: PASS" / "LOOKUP: FAIL"
#include <stdio.h>
#include <string.h>

#include <vector>

#include "jit/jit.h"
#include "cpu/x86_interp.h"

using namespace x86;

static const uint32_t RAM = 4u << 20, MAIN = 0x10000, DATA = 0x40000, STACK = 0x80000, STOP = 0x20000;
static uint8_t ram[RAM];
static Memory mem;
static jit::Jit J;
static int g_fails;

static void expect(bool ok, const char *what)
{
    if (!ok) printf("LOOKUP FAIL %s\n", what), g_fails++;
}
static void put32(uint32_t a, uint32_t v) { ram[a] = (uint8_t)v, ram[a + 1] = (uint8_t)(v >> 8), ram[a + 2] = (uint8_t)(v >> 16), ram[a + 3] = (uint8_t)(v >> 24); }
static uint32_t slot(uint32_t eip) { return (eip ^ (eip >> 12)) & jit::Jit::fast_mask; }

// MAIN: mov ecx, n; L: mov eax, [DATA]; jmp eax
// each target but the last: mov eax, [DATA + 4 * (k + 1)]; jmp eax
// the last: mov ebx, ebx; dec ecx; jnz L (rel32); ret (to STOP)
static void load(std::vector<uint32_t> t, uint32_t n)
{
    memset(ram + MAIN, 0xCC, 0x8000);
    uint8_t *p = ram + MAIN;
    p[0] = 0xB9, put32(MAIN + 1, n);
    p[5] = 0xA1, put32(MAIN + 6, DATA);  // L = MAIN + 5
    p[10] = 0xFF, p[11] = 0xE0;
    for (size_t k = 0; k + 1 < t.size(); k++) {
        const uint32_t a = t[k];
        ram[a] = 0xA1, put32(a + 1, DATA + 4 * (uint32_t)(k + 1)), ram[a + 5] = 0xFF, ram[a + 6] = 0xE0;
    }
    const uint32_t b = t.back();
    // mov ebx, ebx first: a slice that stops after one instruction leaves a block start at b + 2 (another slot pair;
    // b + 1 would share b's pair)
    ram[b] = 0x89, ram[b + 1] = 0xDB;
    ram[b + 2] = 0x49, ram[b + 3] = 0x0F, ram[b + 4] = 0x85, put32(b + 5, (MAIN + 5) - (b + 9)), ram[b + 9] = 0xC3;
    for (size_t k = 0; k < t.size(); k++) put32(DATA + 4 * (uint32_t)k, t[k]);
    put32(STACK, STOP);
    J.invalidate(MAIN, 0x8000);
}

struct Run {
    Cpu c;
    jit::Stats d;  // the counters' change
    int runs = 0;
};
static Run run_jit(uint32_t budget)
{
    Run r;
    r.c.reset();
    r.c.mem = &mem;
    r.c.eip = MAIN, r.c.r[ESP] = STACK;
    r.c.fault = Fault::None;
    const jit::Stats s0 = J.stats;
    while (r.c.eip != STOP && r.c.fault == Fault::None && r.runs < 100000) J.run(r.c, budget), r.runs++;
    jit::materialize(r.c);
    const jit::Stats &s = J.stats;
    for (int i = 0; i < 6; i++)
        for (int k = 0; k < 3; k++) r.d.lk_why[i][k] = s.lk_why[i][k] - s0.lk_why[i][k];
    r.d.lk_coll = s.lk_coll - s0.lk_coll, r.d.lk_stale = s.lk_stale - s0.lk_stale;
    r.d.lk_fast = s.lk_fast - s0.lk_fast, r.d.lk_map = s.lk_map - s0.lk_map, r.d.lk_none = s.lk_none - s0.lk_none;
    return r;
}
static uint64_t row(const jit::Stats &d, unsigned w) { return d.lk_why[w][0] + d.lk_why[w][1] + d.lk_why[w][2]; }

int main()
{
    mem.map(0, RAM, ram);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("LOOKUP: FAIL (jit init)\n"); return 2; }
    const uint32_t N = 1000;
    char m[160];

    // A and B share a direct slot: the 2-way pair holds both, the jumps stay in generated code
    const uint32_t A = 0x10100, B = 0x14104, C = 0x18108;
    expect(slot(A) == slot(B) && slot(A) == slot(C), "test setup: A, B and C share a slot");
    load({A, B}, N);
    Run r = run_jit(1u << 30);
    expect(r.c.eip == STOP && r.c.r[ECX] == 0, "pair: the loop ran to the end");
    snprintf(m, sizeof m, "pair: dynamic lookups %llu, collisions %llu (want <= 4, 0)", (unsigned long long)row(r.d, jit::LK_DYNAMIC),
             (unsigned long long)r.d.lk_coll);
    printf("LOOKUP %s\n", m);
    expect(row(r.d, jit::LK_DYNAMIC) <= 4 && r.d.lk_coll == 0, m);

    // the dispatcher finds both ways too: small slices start on A and B; no hash-map lookups once both are compiled
    r = run_jit(5);  // 5: not a multiple of the loop's 7 instructions (slices start on L, A and B)
    snprintf(m, sizeof m, "pair slices: %d runs, map lookups %llu (want 0)", r.runs, (unsigned long long)r.d.lk_map);
    printf("LOOKUP %s\n", m);
    expect(r.c.eip == STOP && r.runs > 100 && r.d.lk_map == 0, m);

    // three targets in one pair: they evict each other, every jump a collision through the hash map
    J.flush_all();
    load({A, B, C}, N);
    r = run_jit(1u << 30);
    expect(r.c.eip == STOP && r.c.r[ECX] == 0, "three: the loop ran to the end");
    snprintf(m, sizeof m, "three: dynamic map lookups %llu, collisions %llu (want >= %u each)", (unsigned long long)r.d.lk_why[jit::LK_DYNAMIC][1],
             (unsigned long long)r.d.lk_coll, 3 * N - 6);
    printf("LOOKUP %s\n", m);
    expect(r.d.lk_why[jit::LK_DYNAMIC][1] >= 3 * N - 6 && r.d.lk_coll >= 3 * N - 6, m);
    expect(row(r.d, jit::LK_SLICE) == (uint64_t)r.runs, "three: one slice-start lookup per run()");
    expect(r.d.lk_map == r.d.lk_coll + r.d.lk_stale, "three: every map hit classified");
    uint64_t sum = 0;
    for (int i = 0; i < 6; i++) sum += row(r.d, i);
    expect(sum == r.d.lk_fast + r.d.lk_map + r.d.lk_none, "three: the reasons add up to the lookups");

    // a block in the pair's second way is rewritten: the inline probe must not run the dropped block
    J.flush_all();
    load({A, B}, N);
    r = run_jit(1u << 30);
    ram[B] = 0xB8, put32(B + 1, 0x1234), ram[B + 5] = 0xC3;  // B: mov eax, 0x1234; ret
    J.invalidate(B, 16);
    r = run_jit(1u << 30);
    snprintf(m, sizeof m, "drop: eip %08x eax %08x ecx %u (want STOP, 1234, %u)", r.c.eip, r.c.r[EAX], r.c.r[ECX], N);
    printf("LOOKUP %s\n", m);
    expect(r.c.eip == STOP && r.c.r[EAX] == 0x1234 && r.c.r[ECX] == N, m);
    // the same with A (compiled first: B's insert moved it to the pair's second way)
    J.flush_all();
    load({A, B}, N);
    r = run_jit(1u << 30);
    ram[A] = 0xB8, put32(A + 1, 0x5678), ram[A + 5] = 0xC3;  // A: mov eax, 0x5678; ret
    J.invalidate(A, 16);
    r = run_jit(1u << 30);
    snprintf(m, sizeof m, "drop second way: eip %08x eax %08x ecx %u (want STOP, 5678, %u)", r.c.eip, r.c.r[EAX], r.c.r[ECX], N);
    printf("LOOKUP %s\n", m);
    expect(r.c.eip == STOP && r.c.r[EAX] == 0x5678 && r.c.r[ECX] == N, m);

    // separate slots: after the first round the jumps stay in generated code
    J.flush_all();
    const uint32_t B2 = 0x14200;
    expect(slot(A) != slot(B2), "test setup: A and B2 in different slots");
    load({A, B2}, N);
    r = run_jit(1u << 30);
    expect(r.c.eip == STOP && r.c.r[ECX] == 0, "apart: the loop ran to the end");
    snprintf(m, sizeof m, "apart: dynamic lookups %llu, collisions %llu (want <= 4, 0)", (unsigned long long)row(r.d, jit::LK_DYNAMIC),
             (unsigned long long)r.d.lk_coll);
    printf("LOOKUP %s\n", m);
    expect(row(r.d, jit::LK_DYNAMIC) <= 4 && r.d.lk_coll == 0, m);
    // the static exit B -> L (jnz) went to the dispatcher only until it was linked
    snprintf(m, sizeof m, "apart: static-exit lookups %llu (want 1..3)", (unsigned long long)row(r.d, jit::LK_STATIC));
    printf("LOOKUP %s\n", m);
    expect(row(r.d, jit::LK_STATIC) >= 1 && row(r.d, jit::LK_STATIC) <= 3, m);

    // small slices: one slice-start lookup per run() call, the rest unchanged
    J.flush_all();
    load({A, B2}, N);
    r = run_jit(50);
    snprintf(m, sizeof m, "slices: %d runs, slice lookups %llu", r.runs, (unsigned long long)row(r.d, jit::LK_SLICE));
    printf("LOOKUP %s\n", m);
    expect(r.c.eip == STOP && r.c.r[ECX] == 0 && r.runs > 20 && row(r.d, jit::LK_SLICE) == (uint64_t)r.runs, m);

    // the interpreter agrees on the result (the counters change nothing)
    load({A, B, C}, 37);
    Cpu c;
    c.reset();
    c.mem = &mem;
    c.eip = MAIN, c.r[ESP] = STACK;
    for (int k = 0; k < 100000 && c.eip != STOP && c.fault == Fault::None; k++) step(c);
    expect(c.eip == STOP && c.r[ECX] == 0, "interpreter: the loop ran to the end");

    printf("LOOKUP: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails != 0;
}
