// The seam programs (seam_test.cpp, purp_test.cpp): small guest programs whose caller runs as tier-1 blocks and calls
// a hot function F (a tier-2 unit through the real lift). Programs: an integer loop of calls (registers, flags), an
// x87 value across the call (TOP relative), an MMX value across it, x87 -> MMX + emms -> x87 (the pattern the census
// found in Halo), a caller that rewrites an immediate in F between two calls (the linked unit must go), and an F whose
// inner loop head has an installed native (finding Q: the unit must exit to it, as tier 1 runs it).
#pragma once
#include <stdint.h>
#include <string.h>

#include <vector>

#include "jit/jit.h"
#include "jit/native_api.h"
#include "cpu/x86_interp.h"

namespace seam {

using namespace x86;

static const uint32_t RAM = 4u << 20, CALLER = 0x10000, F = 0x11000, DATA = 0x40000, STACK = 0x80000, STOP = 0x20000;
static uint8_t ram[RAM];
static Memory mem;
static uint32_t rs = 7;
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return (rs >> 8) ^ (rs << 21); }
static void put_le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }

// "native in F": F = jz +0; mov ecx, 5; L: add eax, ebx; dec ecx; jnz L; ret. A native at L runs the loop with the
// interpreter (exact by construction) and counts its calls.
static const uint32_t NATIVE_L = F + 7;
static long g_native_calls;
static uint32_t native_loop(Cpu &c, uint32_t)
{
    g_native_calls++;
    uint32_t n = 0;
    while (c.eip >= NATIVE_L && c.eip < NATIVE_L + 5 && c.fault == Fault::None) step(c), n++;
    return n;
}
// its signature = its 16 bytes as load() leaves them
static jit::NativeDesc native_desc = {"seamloop", "seam", NATIVE_L, {0x01, 0xD8, 0x49, 0x75, 0xFB, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
                                                                 0xCC, 0xCC, 0xCC, 0xCC, 0xCC}, native_loop, 0};

struct Prog {
    const char *name;
    std::vector<uint8_t> caller, f;
    std::vector<uint32_t> calls;  // offsets of E8 in caller (rel32 to F filled in)
    bool x87, mmx;
};

static const std::vector<Prog> &progs()
{
    static const std::vector<Prog> p = {
        {"int loop", {0xB9, 5, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0x49, 0x75, 0xF8, 0xC3}, {0x01, 0xD8, 0x83, 0xD2, 0x00, 0xC3}, {5}, false, false},
        {"x87 across", {0xD9, 0x06, 0xE8, 0, 0, 0, 0, 0xDD, 0x1F, 0xC3}, {0xD9, 0x46, 0x04, 0xD8, 0xC8, 0xDE, 0xC1, 0xC3}, {2}, true, false},
        {"mmx across", {0x0F, 0x6F, 0x06, 0xE8, 0, 0, 0, 0, 0x0F, 0xFD, 0xC1, 0x0F, 0x7F, 0x07, 0x0F, 0x77, 0xC3},
         {0x0F, 0x6F, 0x4E, 0x08, 0x0F, 0xD5, 0xC9, 0xC3}, {3}, false, true},
        {"x87 mmx+emms x87", {0xD9, 0x06, 0xDD, 0x5F, 0x08, 0xE8, 0, 0, 0, 0, 0xD9, 0x46, 0x10, 0xD8, 0xC8, 0xDD, 0x1F, 0xC3},
         {0x0F, 0x6F, 0x4E, 0x08, 0x0F, 0xD5, 0xC9, 0x0F, 0x7F, 0x4F, 0x10, 0x0F, 0x77, 0xC3}, {5}, true, true},
        {"patch F", {0xE8, 0, 0, 0, 0, 0x89, 0xC2, 0x89, 0x1D, 0x03, 0x10, 0x01, 0x00, 0xE8, 0, 0, 0, 0, 0xC3},
         {0xB8, 0x78, 0x56, 0x34, 0x12, 0xC3}, {0, 13}, false, false},
        {"native in F", {0xE8, 0, 0, 0, 0, 0xC3}, {0xB9, 5, 0, 0, 0, 0x01, 0xD8, 0x49, 0x75, 0xFB, 0xC3}, {0}, false, false},
    };
    return p;
}

static void map_ram()
{
    mem.map(0, RAM, ram);
    mem.map(0x80000000u, RAM, ram);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
}

static void load(jit::Jit &J, const Prog &p)
{
    memset(ram + CALLER, 0xCC, 0x2000);
    memset(ram + F, 0xCC, 0x40);  // the native's signature covers 16 bytes past its head
    memcpy(ram + CALLER, p.caller.data(), p.caller.size());
    ram[F] = 0x74, ram[F + 1] = 0x00;  // jz +0: two basic blocks (one-block leaves stay tier 1 by policy)
    memcpy(ram + F + 2, p.f.data(), p.f.size());
    for (uint32_t o : p.calls) put_le(ram + CALLER + o + 1, F - (CALLER + o + 5));
    J.invalidate(CALLER, 0x2000);  // host writes bypass the Jit's watch
}

static void random_state(Cpu &c, const Prog &p)
{
    c = Cpu();
    c.reset();
    c.fault = Fault::None;
    c.mem = &mem;
    for (int q = 0; q < 8; q++) c.r[q] = rnd();
    c.r[4] = STACK, c.r[6] = DATA, c.r[7] = DATA + 0x100;
    c.eflags = 0x202 | (rnd() & F_ARITH);
    c.eip = CALLER;
    c.fpu.cw = (rnd() & 1) ? 0x037F : 0x027F;
    c.fpu.top = (uint8_t)(rnd() & 7);
    c.fpu.empty = 0xFF;
    for (int k = 0; k < 8; k++) c.fpu.st[k].sig = 0, c.fpu.st[k].se = 0;
    put_le(ram + STACK, STOP);
    for (uint32_t o = 0; o < 0x40; o += 4) {  // data: finite floats (x87 programs) or any bits
        float x = (float)((int32_t)rnd() % 100000) / 64.0f;
        uint32_t u;
        memcpy(&u, &x, 4);
        put_le(ram + DATA + o, p.x87 ? u : rnd());
    }
    memset(ram + DATA + 0x100, 0, 0x40);
}

}  // namespace seam
