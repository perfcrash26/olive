// Tier 1's flag scan (jit::live_flags_at) against brute force: random flag-heavy code (arithmetic, shifts by cl, adc /
// sbb / rcl, setcc / cmovcc / lahf / pushfd, clc / stc / cmc, forward jcc / jmp, call / ret) from a random state. Every
// arithmetic flag the scan calls dead is flipped at the start; the interpreter then runs both copies to the end
// (ret to a ud2) and the whole state must agree (a dead flag is written before any read on every path, the taken one
// included). The scan may be conservative; it must never call a read flag dead.
//   tests/ppc/run.sh flagslive [cases] [seed]     prints "FLAGSLIVE: PASS" / "FLAGSLIVE: FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "jit/tier.h"
#include "cpu/x86_cpu_eq.h"

using namespace x86;

static const uint32_t RAM = 1u << 20, CODE_AT = 0x10000, STACK = 0x80000, STOP = 0x20000;
static uint8_t ram[RAM];
static uint32_t rs = 1;
static void put_le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }  // guest is little-endian
static uint32_t rnd() { rs = rs * 1103515245u + 12345u; return (rs >> 8) ^ (rs << 21); }

// one instruction's bytes (registers eax / ecx / edx only: esp stays the stack)
static void emit_insn(std::vector<uint8_t> &c)
{
    static const std::vector<std::vector<uint8_t>> T = {
        {0x01, 0xC8}, {0x29, 0xC8}, {0x40}, {0x48}, {0x11, 0xC8}, {0x19, 0xC8}, {0xD1, 0xE0}, {0xD3, 0xE0}, {0xD3, 0xE8},
        {0xD1, 0xD0}, {0xD1, 0xD8}, {0x85, 0xC8}, {0x39, 0xC8}, {0x0F, 0x92, 0xC2}, {0x0F, 0x90, 0xC2}, {0x0F, 0x9A, 0xC2},
        {0x0F, 0x44, 0xC1}, {0x0F, 0x4C, 0xC1}, {0x9F}, {0x9E}, {0x9C, 0x5A}, {0xF8}, {0xF9}, {0xF5}, {0x0F, 0xA3, 0xC8},
        {0xF7, 0xE1}, {0xF7, 0xD8}, {0xF7, 0xD0}, {0x8D, 0x04, 0x08}, {0x89, 0xC2}, {0x31, 0xC8}, {0x83, 0xE1, 0x1F},
        {0x0F, 0xAF, 0xC1}, {0x27}, {0x37}, {0x0F, 0xBC, 0xC1}, {0xC1, 0xE0, 0x00}, {0x84, 0xC0}, {0x30, 0xE4},
    };
    const auto &e = T[rnd() % T.size()];
    c.insert(c.end(), e.begin(), e.end());
}

// a random function at CODE_AT: segments of instructions with forward jcc / jmp between them and an optional call to
// a small callee; ends in ret
static uint32_t make_code()
{
    std::vector<uint8_t> c;
    const int segs = 2 + rnd() % 5;
    std::vector<size_t> fix;  // rel8 bytes to point at the next segment's start or later
    std::vector<size_t> starts;
    for (int s = 0; s < segs; s++) {
        starts.push_back(c.size());
        const int n = 1 + rnd() % 6;
        for (int i = 0; i < n; i++) emit_insn(c);
        const unsigned k = rnd() % 4;
        if (s + 1 < segs && k <= 1) {  // jcc / jmp rel8 forward
            c.push_back(k == 0 ? (uint8_t)(0x70 + rnd() % 16) : 0xEB);
            fix.push_back(c.size());
            c.push_back(0);
        } else if (k == 2) {  // call +callee (the callee sits after the final ret)
            c.push_back(0xE8);
            fix.push_back(c.size() | 1u << 31);
            c.insert(c.end(), {0, 0, 0, 0});
        }
    }
    c.push_back(0xC3);
    const size_t callee = c.size();
    for (int i = 0; i < 1 + (int)(rnd() % 3); i++) emit_insn(c);
    c.push_back(0xC3);
    starts.push_back(c.size() - 1);  // the last ret as a jump target too
    for (size_t f : fix) {
        if (f & 1u << 31) {
            const size_t at = f & 0x7FFFFFFF;
            put_le(&c[at], (uint32_t)((int32_t)callee - (int32_t)(at + 4)));
            continue;
        }
        // a later segment start
        std::vector<size_t> later;
        for (size_t st : starts)
            if (st > f) later.push_back(st);
        const size_t t = later[rnd() % later.size()];
        c[f] = (uint8_t)(t - (f + 1));
    }
    memset(ram + CODE_AT, 0xCC, 0x1000);
    memcpy(ram + CODE_AT, c.data(), c.size());
    return (uint32_t)c.size();
}

static void run_to_end(Cpu &c)
{
    for (int i = 0; i < 400 && c.eip != STOP && c.fault == Fault::None; i++) step(c);
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 20000;
    rs = argc > 2 ? (uint32_t)atol(argv[2]) : 1;
    Memory mem;
    mem.map(0, RAM, ram);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;
    long fails = 0, flips = 0, dead_total = 0, ran = 0;
    static const uint32_t BITS[6] = {F_CF, F_PF, F_AF, F_ZF, F_SF, F_OF};
    for (long it = 0; it < cases; it++) {
        make_code();
        Cpu c0;
        c0 = Cpu();
        c0.reset();
        c0.fault = Fault::None;
        c0.mem = &mem;
        c0.eip = CODE_AT;
        for (int q = 0; q < 8; q++) c0.r[q] = rnd() & ((rnd() & 1) ? 0xFFFFFFFFu : 0x3F);
        c0.r[4] = STACK;
        c0.eflags = 0x202 | (rnd() & F_ARITH);
        put_le(ram + STACK, STOP);  // the return address
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        const uint32_t live = jit::live_flags_at(c0, ram, RAM, CODE_AT, ranges);
        Cpu a = c0;
        run_to_end(a);
        if (a.eip != STOP || a.fault != Fault::None) continue;  // a fault (aam-like forms) or no end: not a case
        ran++;
        static uint8_t stack_a[64];
        memcpy(stack_a, ram + STACK - 48, 64);
        for (uint32_t bit : BITS) {
            if (live & bit) continue;
            dead_total++;
            Cpu b = c0;
            b.eflags ^= bit;
            put_le(ram + STACK, STOP);
            run_to_end(b);
            flips++;
            char why[200] = "";
            const bool same = cpu_state_eq(a, b, why, sizeof why) && !memcmp(stack_a, ram + STACK - 48, 64);
            if (!same && ++fails <= 10) {
                printf("FLAGSLIVE FAIL case %ld: flag %03x called dead (live %03x): %s\n   code:", it, bit, live, why);
                for (int q = 0; q < 48; q++) printf(" %02x", ram[CODE_AT + q]);
                printf("\n");
            }
        }
    }
    printf("FLAGSLIVE %ld cases ran: %ld dead-flag flips (%.2f dead flags per case), %ld differ\n", ran, flips,
           ran ? (double)dead_total / ran : 0.0, fails);
    printf("FLAGSLIVE: %s\n", fails || ran < cases / 2 ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
