// The cache-pressure mode's core (frontends/wiiu/bench/mix_core.h) on seven guest routines run in a mixed order
// (mix_schedule.h), tier 1 and tier 2: learned on the interpreter, a ud2 at each stop, every call through the JIT
// checked. The routines need what the console's runs need: R1 a loop on its stack arguments, which R3 overwrites (the
// stack window put back), R2 a call and a store to its own input (the written RAM put back), R4 an end at a fixed
// address (exit), R5 a call of R6, also listed (R6's stop on R5's path: stepped over), R7 a read of what R4 writes
// (every routine's RAM put back, not only the caller's). Checks:
//  - every call of the mix passes, in both tiers, cold and warm;
//  - planted bugs are caught: the stack window not put back (R1), the written RAM not put back (R2), a wrong
//    instruction count (R4), a missing stop (R1), no stepping over other stops (R5), only the caller's RAM put back (R7),
//    the shared RAM without the caller's own learned bytes after it (R8: a granule below its esp that R3 also writes).
//   tests/ppc/run.sh mixrun     prints "MIXRUN: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "../../frontends/wiiu/bench/mix_core.h"
#include "../../frontends/wiiu/bench/mix_schedule.h"
#include "fastmem_window.h"

using namespace x86;
namespace mix = olive::mix;

static const uint32_t RAM = 16u << 20, R1 = 0x101000, R2 = 0x102000, H = 0x102800, R3 = 0x103000, R4 = 0x104000, X4 = 0x104100,
                      R5 = 0x105000, R6 = 0x106000, R7 = 0x107000, R8 = 0x10A000;
static const uint32_t RET1 = 0x108000, RET2 = 0x108100, RET3 = 0x108200, RET5 = 0x108300, RET7 = 0x108400, RET8 = 0x108500, S1 = 0x180000, S2 = 0x180800,
                      S3 = S1 - 0x40, S5 = 0x181000, S6 = 0x181800, S7 = 0x182000;
static const uint32_t ARR = 0x200000, G1 = 0x200100, G2 = 0x200104, G3 = 0x200108, G4 = 0x200180, G5 = 0x200110, G7 = 0x200140;  // G4, G7 in granules of their own
static const int NR = 8;
static jit::Jit J;
static uint8_t *ram;
static Memory mb;

static void put(uint32_t at, std::initializer_list<uint8_t> b) { memcpy(ram + at, b.begin(), b.size()); }
static void w32(uint32_t at, uint32_t v) { for (int k = 0; k < 4; k++) ram[at + k] = (uint8_t)(v >> (8 * k)); }  // guest order (little-endian)
static uint8_t b(uint32_t v, int k) { return (uint8_t)(v >> (8 * k)); }
#define A32(v) b(v, 0), b(v, 1), b(v, 2), b(v, 3)

// the mix's calls through one engine; failures per routine
static std::vector<int> run_mix(mix::Mix &m, const std::vector<uint16_t> &sched, int tier, bool quiet)
{
    J.funit = tier == 2;
    J.fu_refused_.clear();
    J.flush_all();
    if (tier == 2)
        for (const mix::Routine &r : m.rs) J.fu_hot_.insert(r.start.eip);
    std::vector<int> bad(m.rs.size(), 0);
    for (int pass = 0; pass < 2; pass++)
        for (const uint16_t i : sched) {
            char why[160];
            if (!m.check(J, i, why, sizeof why) && !bad[i]++ && !quiet) printf("MIXRUN tier %d: R%u %s\n", tier, i + 1, why);
        }
    return bad;
}

int main()
{
    if (!(ram = fastmem_window(J, RAM, false))) { printf("MIXRUN: FAIL (window)\n"); return 2; }
    mb.map(0, RAM, ram), mb.map(0x80000000u, RAM, ram);
    if (!J.init(mb, ram, 0, RAM, 8u << 20)) { printf("MIXRUN: FAIL (init)\n"); return 2; }
    J.set_rram(g_fw_win);
    J.funit_ir = true;
    memset(ram, 0xCC, 0x110000);

    // R1(ptr, count), stdcall: G1 = the sum of count words
    put(R1, {0x8B, 0x4C, 0x24, 0x08, 0x8B, 0x54, 0x24, 0x04, 0x31, 0xC0,  // mov ecx, [esp+8]; mov edx, [esp+4]; xor eax, eax
             0x03, 0x02, 0x83, 0xC2, 0x04, 0x49, 0x75, 0xF8,              // add eax, [edx]; add edx, 4; dec ecx; jnz
             0xA3, A32(G1), 0xC2, 0x08, 0x00});
    // R2: a frame, eax = [G2], H (eax * 3), G2 = eax + [ebp-4]: 4 * G2, a store to its own input
    const uint32_t rel = H - (R2 + 14 + 5);
    put(R2, {0x55, 0x89, 0xE5, 0x83, 0xEC, 0x08, 0xA1, A32(G2), 0x89, 0x45, 0xFC, 0xE8, A32(rel), 0x03, 0x45, 0xFC, 0xA3, A32(G2),
             0x89, 0xEC, 0x5D, 0xC3});
    put(H, {0x8D, 0x04, 0x40, 0xC3});  // lea eax, [eax + eax * 2]; ret
    // R3: overwrites R1's count argument (its window covers R1's), G3 += 1
    put(R3, {0xC7, 0x44, 0x24, 0x48, 0x77, 0x77, 0x00, 0x00, 0xC7, 0x44, 0x24, 0x08, 0x22, 0x22, 0x00, 0x00, 0xFF, 0x05, A32(G3), 0xC3});
    // (and [esp+8] = S1 - 0x38: a granule R8 writes in part, below R8's esp)
    // R8: push eax; pop eax: writes S1 - 0x24, in that granule
    put(R8, {0x50, 0x58, 0xC3});
    // R4: G4 = G4 * 2 + 1, then on to X4 (an end at a fixed address)
    const uint32_t rel4 = X4 - (R4 + 15 + 5);
    put(R4, {0xA1, A32(G4), 0x8D, 0x44, 0x00, 0x01, 0xA3, A32(G4), 0x90, 0xE9, A32(rel4)});
    // R5: G5 = R6(G1) + 1, where R6 (listed too) returns eax * 5
    const uint32_t rel5 = R6 - (R5 + 5 + 5);
    put(R5, {0xA1, A32(G1), 0xE8, A32(rel5), 0x40, 0xA3, A32(G5), 0xC3});
    put(R6, {0x8D, 0x04, 0x80, 0x74, 0x00, 0xC3});  // lea eax, [eax + eax * 4]; jz +0 (two blocks); ret
    // R7: G7 = G4 + 1 (G4 is R4's output)
    put(R7, {0xA1, A32(G4), 0x40, 0xA3, A32(G7), 0xC3});
    for (uint32_t i = 0; i < 16; i++) w32(ARR + 4 * i, i * 7 + 1);
    w32(G1, 3), w32(G2, 5), w32(G4, 1);
    w32(S1, RET1), w32(S1 + 4, ARR), w32(S1 + 8, 12);
    w32(S2, RET2), w32(S3, RET3), w32(S5, RET5), w32(S6, R5 + 10), w32(S7, RET7), w32(S1 - 0x20, RET8);  // R6 captured at R5's call

    mix::Mix m;
    m.rs.resize(NR);
    const uint32_t entry[NR] = {R1, R2, R3, R4, R5, R6, R7, R8}, esp[NR] = {S1, S2, S3, S2 - 0x100, S5, S6, S7, S1 - 0x20},
                   exit[NR] = {0, 0, 0, X4, 0, 0, 0, 0};
    long fails = 0;
    for (int i = 0; i < NR; i++) {
        Cpu c;
        c.reset();
        c.eip = entry[i], c.r[ESP] = esp[i], c.mem = &mb, c.fault = Fault::None;  // (reset() leaves fault)
        if (i == 5) c.r[EAX] = 7;
        mix::capture(m.rs[i], c, ram, RAM, exit[i]);
        if (i == 0) w32(S1 + 8, 99);  // the later captures see another count there (R3's window: 99, R1's: 12)
    }
    for (int i = 0; i < NR; i++)
        if ((i == 7 && (w32(S1 - 0x30, 0x5A5A), true)) | true)  // R8 learns on other bytes there than R3's window holds
        if (!mix::learn(mb, m.rs[i]) || !mix::place_stop(mb, m.rs[i])) { printf("MIXRUN FAIL: R%d not learned\n", i + 1); fails++; }
    if (fails) { printf("MIXRUN: FAIL\n"); return 1; }
    m.finish();
    printf("MIXRUN learned:");
    for (int i = 0; i < NR; i++) printf(" R%d %u", i + 1, m.rs[i].n);
    printf(" instructions, %zu granules written, %zu stops\n", m.base.size(), m.stops.size());
    const std::vector<uint16_t> sched = mix_schedule({4, 2, 2, 2, 2, 1, 2, 2}, 170);

    for (int tier = 1; tier <= 2; tier++) {
        const uint64_t u0 = J.stats.unit_ir;
        const std::vector<int> bad = run_mix(m, sched, tier, false);
        printf("MIXRUN tier %d: %zu calls x 2, failed", tier, sched.size());
        for (int i = 0; i < NR; i++) printf(" R%d %d", i + 1, bad[i]), fails += bad[i] != 0;
        printf(", %llu units\n", (unsigned long long)(J.stats.unit_ir - u0));
        if (tier == 2 && J.stats.unit_ir == u0) fails++, printf("MIXRUN FAIL: tier 2 built no unit\n");
    }

    // planted bugs: each must make its routine fail (tier 1)
    auto planted = [&](const char *what, int i, auto &&undo) {
        const std::vector<int> bad = run_mix(m, sched, 1, true);
        undo();
        printf("MIXRUN planted %-38s R%d failed %d calls: %s\n", what, i + 1, bad[i], bad[i] ? "caught" : "MISSED");
        fails += !bad[i];
    };
    uint8_t *const stk1 = m.rs[0].stk_host;
    m.rs[0].stk_host = nullptr;
    planted("stack window not put back", 0, [&] { m.rs[0].stk_host = stk1; });
    const std::vector<mix::Gran> base = m.base, before2 = m.rs[1].before;
    m.base.clear(), m.rs[1].before.clear();
    planted("written RAM not put back", 1, [&] { m.base = base, m.rs[1].before = before2; });
    m.rs[3].n--;
    planted("instruction count off by one", 3, [&] { m.rs[3].n++; });
    m.rs[0].stop[0] = m.rs[0].stop0[0], m.rs[0].stop[1] = m.rs[0].stop0[1];
    planted("no stop", 0, [&] { m.rs[0].stop[0] = 0x0F, m.rs[0].stop[1] = 0x0B; });
    m.no_step = true;
    planted("no stepping over another routine's stop", 4, [&] { m.no_step = false; });
    m.own_only = true;
    planted("only the caller's RAM put back", 6, [&] { m.own_only = false; });
    m.base_only = true;
    planted("shared RAM without the caller's own", 7, [&] { m.base_only = false; });
    // and with everything back, the mix passes again
    const std::vector<int> again = run_mix(m, sched, 1, false);
    for (int i = 0; i < NR; i++) fails += again[i] != 0;

    printf("MIXRUN: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
