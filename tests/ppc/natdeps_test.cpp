// A native's call tree (NativeDesc::tree): its bytes are checked when the native's block is compiled, and the block
// depends on them, so a native need not hash its guest code on every call. The guest: CODE calls NAT (mov eax, 1;
// call SUB; ret; 16 signature bytes), SUB is the tree (ret, then padding). The native: eax = 2, ret.
//  1. two runs: the native both times (eax 2);
//  2. a guest store rewrites a tree byte, then calls NAT: the guest code runs (eax 1), the native is not called;
//  3. the byte stored back: the native or the guest code (a block compiled while the bytes differed may stay until a
//     flush: slower, still exact), eax as the one that ran;
//  4. a store to a signature byte past the native's ret (bytes its block does not decode): the guest code again.
// In tier 1 and with tier-2 units, on plain RAM, the fastmem window with code protection (bare stores) and window views.
//   tests/ppc/run.sh natdeps     prints "NATDEPS: PASS" / "FAIL" per mode
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "fastmem_window.h"
#include "jit/native_api.h"

using namespace x86;

static const uint32_t RAM = 16u << 20, CODE = 0x100000, STOP = 0x110000, STACK = 0x180000;
static const uint32_t NAT = 0x300000, SUB = 0x300400, SUB_LEN = 0x20;
static jit::Jit J;
static uint8_t *ram;
static Memory mm;
static unsigned g_calls;

static uint32_t fnv(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

static uint32_t nat(Cpu &c, uint32_t budget)
{
    if (budget < 3) return 0;
    const uint8_t *s = c.mem->translate(c.r[ESP], 4);
    if (!s) return 0;
    g_calls++;
    c.eip = (uint32_t)s[0] | s[1] << 8 | s[2] << 16 | (uint32_t)s[3] << 24;
    c.r[ESP] += 4, c.r[EAX] = 2;
    return 3;  // mov, call, ret: SUB's ret not counted (the native stands for the tree)
}

static void protect(void *, uint32_t off, bool ro) { mprotect(g_fw_win + off, 0x20000, ro ? PROT_READ : PROT_READ | PROT_WRITE); }

int main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "plain";
    const bool plain = !strcmp(mode, "plain"), views = !strcmp(mode, "views");
    if (plain) ram = (uint8_t *)calloc(1, RAM);
    else if (!(ram = fastmem_window(J, RAM, views))) { printf("NATDEPS: FAIL (window)\n"); return 2; }
    mm.map(0, RAM, ram), mm.map(0x80000000u, RAM, ram);
    if (!J.init(mm, ram, 0, RAM, 8u << 20)) { printf("NATDEPS: FAIL (init)\n"); return 2; }
    if (!plain) {
        J.set_rram(g_fw_win);
        if (views ? !J.set_views(FW_VLO, FW_VHI, FW_VRAM) : !J.set_code_protect(protect, nullptr)) { printf("NATDEPS: FAIL (mode)\n"); return 2; }
    }
    J.funit_ir = true;

    memset(ram, 0xCC, RAM);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
    // NAT: mov eax, 1; call SUB; ret; padding to 16 bytes
    uint8_t n[16] = {0xB8, 1, 0, 0, 0, 0xE8};
    const int32_t rel = (int32_t)(SUB - (NAT + 10));
    for (int k = 0; k < 4; k++) n[6 + k] = (uint8_t)((uint32_t)rel >> (8 * k));
    n[10] = 0xC3;
    for (int k = 11; k < 16; k++) n[k] = 0x90;
    memcpy(ram + NAT, n, 16);
    ram[SUB] = 0xC3;
    for (uint32_t k = 1; k < SUB_LEN; k++) ram[SUB + k] = (uint8_t)(0x40 + k);  // never run: only hashed
    static uint32_t tree[1][3] = {{SUB, SUB + SUB_LEN, 0}};
    tree[0][2] = fnv(ram + SUB, SUB_LEN);
    jit::NativeDesc d{"natdeps", "test", NAT, {}, nat, 0, 0, tree, 1};
    memcpy(d.sig, n, 16);
    J.install_natives(&d, 1);

    long fails = 0;
    auto prog = [&](int store_at, uint8_t v) {  // [mov byte [at], v;] call NAT; ret
        std::vector<uint8_t> p;
        if (store_at) p.insert(p.end(), {0xC6, 0x05, (uint8_t)store_at, (uint8_t)(store_at >> 8), (uint8_t)(store_at >> 16), (uint8_t)(store_at >> 24), v});
        const uint32_t at = CODE + (uint32_t)p.size();
        const uint32_t r = NAT - (at + 5);
        p.insert(p.end(), {0xE8, (uint8_t)r, (uint8_t)(r >> 8), (uint8_t)(r >> 16), (uint8_t)(r >> 24), 0xC3});
        memcpy(ram + CODE, p.data(), p.size());
        J.invalidate(CODE, (uint32_t)p.size());  // (the test's own host write: the console's loader / DMA path)
    };
    struct Step { const char *what; int store_at; uint8_t v; uint32_t eax; bool native, either; };
    const uint8_t keep = ram[SUB + 5], sig = ram[NAT + 12];
    const Step steps[] = {
        {"first run", 0, 0, 2, true, false},
        {"second run", 0, 0, 2, true, false},
        {"a tree byte rewritten", (int)(SUB + 5), (uint8_t)(keep ^ 0x5A), 1, false, false},
        {"once more after it", 0, 0, 1, false, false},
        {"the tree byte back", (int)(SUB + 5), keep, 2, true, true},
        {"a signature byte rewritten", (int)(NAT + 12), (uint8_t)(sig ^ 0x01), 1, false, false},
        {"once more after that", 0, 0, 1, false, false},
        {"the signature byte back", (int)(NAT + 12), sig, 2, true, true},
    };
    for (int tier = 1; tier <= 2; tier++) {
        J.flush_all();
        J.fu_refused_.clear();
        J.funit = tier == 2;
        if (tier == 2) J.fu_hot_.insert(CODE), J.fu_hot_.insert(NAT);
        for (const Step &s : steps) {
            prog(s.store_at, s.v);
            Cpu c;
            c.reset();
            c.fault = Fault::None;  // (reset() leaves it)
            c.mem = &mm, c.eip = CODE, c.r[ESP] = STACK;
            for (int k = 0; k < 4; k++) ram[STACK + k] = (uint8_t)(STOP >> (8 * k));
            const unsigned n0 = g_calls;
            J.run(c, 1000);
            const bool called = g_calls != n0;
            const bool want = s.either ? called : s.native;
            if (c.eip != STOP || c.r[EAX] != (want ? 2u : 1u) || called != want) {
                fails++;
                printf("NATDEPS FAIL %s tier %d, %s: eip %08x eax %u native %s (want eax %u, native %s)\n", mode, tier, s.what, c.eip,
                       c.r[EAX], called ? "called" : "not called", want ? 2u : 1u, want ? "called" : "not called");
            }
        }
    }
    printf("NATDEPS %s: %u native calls, %ld failures\n", mode, g_calls, fails);
    printf("NATDEPS: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
