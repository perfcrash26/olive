// The native self-check (marker nativecheck, jit/natives.cpp native_checked) on a 64 MB guest RAM. The guest: CODE
// calls NAT (mov [A], ecx; mov dword [B], 0x22222222; mov [CODE + 6], cl; ret), then mov eax, imm32 (the byte NAT
// stores is that immediate's low byte); ret to a ud2. Natives standing for NAT, every call checked:
//  1. exact: no NATCHECK line; RAM as the guest code leaves it; run again with another cl: eax is the new byte (the
//     interpreter's store into a compiled page reaches the JIT's write hook: the stale block is dropped);
//  2. a wrong value at A / a stray store at C / B left out: one "ram word at" line at A / C / B, and RAM as the guest
//     code leaves it (the native's stores never reach the real RAM);
//  3. a refusal: no line, the guest code runs;
//  4. during each native call the machine's Memory is the same (its regions still on the real RAM: the GPU and APU
//     threads read it), and a check fills at most 8 pages (the pages the call touches; before 12-21 every call copied
//     and compared all 64 MB: minutes of stall on the console at a state load).
//   tests/ppc/run.sh natcheck          prints "NATCHECK: PASS" / "FAIL" (argument plant: the old full-RAM cost, must
//                                      FAIL)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <vector>

#include "cpu/x86_interp.h"
#include "jit/jit.h"
#include "jit/native_api.h"

using namespace x86;

static const uint32_t RAM = 64u << 20, CODE = 0x100000, STOP = 0x110000, STACK = 0x180000;
static const uint32_t NAT = 0x300000, A = 0x2000000, B = 0x2800040, C = 0x3000080;
static jit::Jit J;
static uint8_t *ram;
static Memory mm;
static int g_variant;  // 0 exact, 1 wrong value at A, 2 stray store at C, 3 B left out, 4 refuse
static unsigned g_calls;
static bool g_view_ok = true;

static uint32_t ld(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static void st(uint8_t *p, uint32_t v)
{
    for (int k = 0; k < 4; k++) p[k] = (uint8_t)(v >> (8 * k));
}

static uint32_t nat(Cpu &c, uint32_t budget)
{
    g_calls++;
    // the machine's Memory stays on the real RAM while a checked native runs (other threads translate through it)
    if (mm.regions[0].host != ram || mm.touch != nullptr) g_view_ok = false;
    if (g_variant == 4 || budget < 4) return 0;
    Memory &m = *c.mem;
    uint8_t *s = m.translate(c.r[ESP], 4), *a = m.translate(A, 4), *b = m.translate(B, 4), *k = m.translate(CODE + 6, 1);
    if (!s || !a || !b || !k) return 0;
    st(a, g_variant == 1 ? c.r[ECX] ^ 1 : c.r[ECX]);
    if (g_variant != 3) st(b, 0x22222222);
    *k = (uint8_t)c.r[ECX];
    if (g_variant == 2) {
        uint8_t *x = m.translate(C, 4);
        if (x) st(x, 0x33333333);
    }
    c.eip = ld(s), c.r[ESP] += 4;
    return 4;
}

int main(int argc, char **argv)
{
    jit::natcheck_plant_full = argc > 1 && !strcmp(argv[1], "plant");
    ram = (uint8_t *)calloc(1, RAM);
    mm.map(0, RAM, ram), mm.map(0x80000000u, RAM, ram);
    if (!J.init(mm, ram, 0, RAM, 8u << 20)) { printf("NATCHECK: FAIL (init)\n"); return 2; }
    J.native_check = true, J.native_check_calls = 1000;

    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
    // NAT: mov [A], ecx; mov dword [B], 0x22222222; mov [CODE + 6], cl; ret
    std::vector<uint8_t> n = {0x89, 0x0D};
    for (int k = 0; k < 4; k++) n.push_back((uint8_t)(A >> (8 * k)));
    n.insert(n.end(), {0xC7, 0x05});
    for (int k = 0; k < 4; k++) n.push_back((uint8_t)(B >> (8 * k)));
    for (int k = 0; k < 4; k++) n.push_back(0x22);
    n.insert(n.end(), {0x88, 0x0D});
    for (int k = 0; k < 4; k++) n.push_back((uint8_t)((CODE + 6) >> (8 * k)));
    n.push_back(0xC3);
    memcpy(ram + NAT, n.data(), n.size());
    // CODE: call NAT; mov eax, 0; ret
    const uint32_t rel = NAT - (CODE + 5);
    const uint8_t code[] = {0xE8, (uint8_t)rel, (uint8_t)(rel >> 8), (uint8_t)(rel >> 16), (uint8_t)(rel >> 24), 0xB8, 0, 0, 0, 0, 0xC3};
    memcpy(ram + CODE, code, sizeof code);
    jit::NativeDesc d{"natcheck", "test", NAT, {}, nat};
    memcpy(d.sig, n.data(), 16);
    J.install_natives(&d, 1);

    struct Case { const char *what; int variant; uint32_t ecx; uint32_t bad_at; };  // bad_at 0: no NATCHECK line
    const Case cases[] = {
        {"exact", 0, 1, 0},
        {"exact, another byte (stale block dropped)", 0, 7, 0},
        {"wrong value at A", 1, 9, A},
        {"stray store at C", 2, 0x41, C},
        {"B left out", 3, 0x52, B},
        {"refused", 4, 0x63, 0},
        {"exact again", 0, 0x74, 0},
    };
    long fails = 0;
    const uint64_t pages0 = jit::natcheck_pages;
    unsigned checked = 0;
    const clock_t t0 = clock();
    for (const Case &k : cases) {
        st(ram + B, 0), st(ram + C, 0);  // (data pages: no compiled code there)
        g_variant = k.variant;
        jit::g_natcheck_n = 0;
        Cpu c;
        c.reset();
        c.fault = Fault::None;
        c.mem = &mm, c.eip = CODE, c.r[ESP] = STACK, c.r[ECX] = k.ecx;
        st(ram + STACK, STOP);
        const unsigned n0 = g_calls;
        J.run(c, 1000);
        checked += k.variant != 4;
        std::string why;
        if (c.eip != STOP) why += " eip " + std::to_string(c.eip);
        if (c.r[EAX] != (k.ecx & 0xFF)) why += " eax " + std::to_string(c.r[EAX]);
        if (g_calls == n0) why += " native not called";
        if (ld(ram + A) != k.ecx || ld(ram + B) != 0x22222222 || ld(ram + C) != 0) why += " RAM not the guest code's";
        const uint32_t lines = jit::g_natcheck_n;
        if (!k.bad_at && lines) why += std::string(" unexpected: ") + jit::g_natcheck_msg[0];
        if (k.bad_at) {
            char want[64];
            snprintf(want, sizeof want, "ram word at native %08x", k.bad_at);
            bool seen = false;
            for (uint32_t i = 0; i < lines; i++) seen |= strstr(jit::g_natcheck_msg[i], want) != nullptr;
            if (!seen) why += std::string(" no line \"") + want + "\"" + (lines ? std::string(", got: ") + jit::g_natcheck_msg[0] : "");
        }
        if (!g_view_ok) why += " the machine's Memory changed during the native call";
        printf("  %s %s%s\n", why.empty() ? "ok  " : "FAIL", k.what, why.c_str());
        fails += !why.empty();
    }
    const double ms = (double)(clock() - t0) * 1000.0 / CLOCKS_PER_SEC;
    const uint64_t pages = jit::natcheck_pages - pages0;
    printf("NATCHECK %u checked calls: %llu pages filled (%.1f a call), %.0f ms\n", checked, (unsigned long long)pages,
           (double)pages / checked, ms);
    if (pages > 8ull * checked) {
        printf("  FAIL a check fills more than 8 pages (the pages it touches)\n");
        fails++;
    }
    printf("NATCHECK: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
