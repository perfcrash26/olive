// Native x86 oracle: runs single instructions on the real CPU and records before/after state.
// Build: gcc -m32 -static -no-pie -O1 gen.c -o gen   (needs a 32-bit capable x86 Linux kernel)
// Usage: gen <tests-per-form> <seed> > vectors.bin
//
// Each test: scratch memory (64 KB at 0x20000000) filled from a seed, registers set, instruction at 0x30000100.
// The instruction runs with TF set; the single-step SIGTRAP (on an alternate stack, so guest memory is untouched)
// captures registers, EIP and EFLAGS; SIGSEGV/SIGFPE/SIGILL record faults. Memory changes are diffed.
#define _GNU_SOURCE
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include "vectors.h"

uint32_t g_pre[8];
uint32_t g_flags;
uint32_t g_target = INSN_AT;
uint8_t g_fx_pre[512] __attribute__((aligned(16)));
static uint8_t g_fx_post[512];
static int g_fx_ok;

__asm__(".text\n"
        ".globl run_stub\n"
        "run_stub:\n"
        "  fxrstor g_fx_pre\n"
        "  movl g_pre+0, %eax\n"
        "  movl g_pre+4, %ecx\n"
        "  movl g_pre+8, %edx\n"
        "  movl g_pre+12, %ebx\n"
        "  movl g_pre+20, %ebp\n"
        "  movl g_pre+24, %esi\n"
        "  movl g_pre+28, %edi\n"
        "  pushl g_flags\n"
        "  popfl\n"                 // TF on: traps after the next instruction
        "  movl g_pre+16, %esp\n"   // trap 1 (EIP = jmp)
        "  jmp *g_target\n");       // trap 2 (EIP = INSN_AT), trap 3 = after the test instruction
void run_stub(void);

static sigjmp_buf g_jb;
static volatile int g_started, g_is_rep, g_in_test;
static uint32_t g_post[10];
static uint8_t g_fault, g_trapno;

static void on_signal(int sig, siginfo_t *si, void *ctx)
{
    ucontext_t *uc = (ucontext_t *)ctx;
    greg_t *g = uc->uc_mcontext.gregs;
    uint32_t eip = (uint32_t)g[REG_EIP];
    if (!g_in_test) {  // never jump back into a finished test
        char msg[96];
        int len = snprintf(msg, sizeof msg, "gen: unexpected signal %d at eip %08x outside a test\n", sig, eip);
        write(2, msg, (size_t)len);
        _exit(3);
    }
    if (sig == SIGTRAP && si->si_code == TRAP_TRACE && !g_started) {
        if (eip == INSN_AT) g_started = 1;
        return;
    }
    // REP string ops single-step one iteration at a time (EIP stays on the instruction): run to completion
    if (sig == SIGTRAP && si->si_code == TRAP_TRACE && g_is_rep && eip == INSN_AT) return;
    g_post[EAX_] = g[REG_EAX];
    g_post[ECX_] = g[REG_ECX];
    g_post[EDX_] = g[REG_EDX];
    g_post[EBX_] = g[REG_EBX];
    g_post[ESP_] = g[REG_ESP];
    g_post[EBP_] = g[REG_EBP];
    g_post[ESI_] = g[REG_ESI];
    g_post[EDI_] = g[REG_EDI];
    g_post[EIP_] = eip;
    g_post[EFL_] = g[REG_EFL];
    g_trapno = (uint8_t)g[REG_TRAPNO];
    // i386 signal frame: legacy FSAVE area (108 bytes), status, magic (0 = FXSR data follows), FXSAVE image at +112
    const uint8_t *fp = (const uint8_t *)uc->uc_mcontext.fpregs;
    g_fx_ok = fp && fp[110] == 0 && fp[111] == 0;
    if (g_fx_ok) memcpy(g_fx_post, fp + 112, 512);
    switch (sig) {
    case SIGTRAP: g_fault = si->si_code == TRAP_TRACE ? VF_NONE : VF_TRAP; break;
    case SIGSEGV: g_fault = VF_SEGV; break;
    case SIGBUS: g_fault = VF_SEGV; break;
    case SIGFPE: g_fault = VF_FPE; break;
    case SIGILL: g_fault = VF_ILL; break;
    default: g_fault = VF_TRAP; break;
    }
    siglongjmp(g_jb, 1);
}

// ---------------------------------------------------------------- random state
static uint32_t g_rng = 12345;
static uint32_t rnd(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
static uint32_t rndn(uint32_t n) { return rnd() % n; }
static uint32_t rnd_val(void)
{
    static const uint32_t special[] = {0, 1, 2, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF, 0x10000,
                                       0x7FFFFFFF, 0x80000000u, 0xFFFFFFFFu, 0xFFFFFFFEu, 0x80000001u, 9, 0x99};
    switch (rndn(4)) {
    case 0: return special[rndn(sizeof special / sizeof special[0])];
    case 1: return rndn(64);
    case 2: return special[rndn(sizeof special / sizeof special[0])] ^ (rndn(2) ? 0 : rnd() & 0xFF);
    default: return rnd();
    }
}

// ---------------------------------------------------------------- forms
enum { M_NONE, M_ANY, M_MEM, M_REG };
enum {
    S_NO66 = 1,      // never add an operand-size prefix (branches)
    S_STRING = 2,    // string op: rep variants, pointers in ESI/EDI, small ECX
    S_POPF = 4,      // make the popped flags image safe (TF/IF on, no IOPL/AC)
    S_BTMEM = 8,     // bit offset in the reg operand kept small
    S_ENTER = 16,    // ENTER level/size small, EBP in scratch
    S_EBP = 32,      // EBP points into scratch (leave)
    S_XLAT = 64,     // EBX points into scratch
    S_DIV = 128,     // bias towards non-faulting divisions
    S_CL = 256,      // CL is a shift count
    S_MOFFS = 512,   // moffs immediate = scratch address
    S_ALL66 = 1024,  // always add 66 (only the 16-bit form is wanted)
    S_FPU = 2048,    // random x87 state before, FXSAVE image recorded before/after
    S_SIMD = 4096,   // random x87 + XMM + MXCSR state (implies the FXSAVE records)
    S_A16 = 8192,    // memory operand mostly 16-byte aligned (MOVAPS etc.)
    S_EDI = 16384,   // EDI points into scratch (MASKMOVQ)
};
// memory operand types planted with edge-case values (x87)
enum { MT_NONE, MT_F32, MT_F64, MT_F80, MT_I16, MT_I32, MT_I64, MT_BCD, MT_CW, MT_F32X4, MT_F32X2 };

typedef struct {
    uint8_t op[2];
    uint8_t nop;
    uint8_t modrm;   // M_*
    int8_t reg;      // fixed /reg value or -1
    int8_t rm;       // fixed r/m value (register forms) or -1
    uint8_t mtype;   // MT_*
    char imm;        // 0, 'b', 'w', 'z', 'e' (enter), 'o' (moffs)
    uint16_t spec;
    uint8_t pfx;     // mandatory prefix (0xF3 scalar SSE) or 0
} Form;

static Form g_forms[1024];  // replay.cpp keeps per-form stats for 1024 forms
static int g_nforms;
static void add(uint8_t o0, int two, uint8_t modrm, int reg, char imm, uint16_t spec)
{
    Form *f = &g_forms[g_nforms++];
    memset(f, 0, sizeof *f);
    if (two) { f->op[0] = 0x0F; f->op[1] = o0; f->nop = 2; }
    else { f->op[0] = o0; f->nop = 1; }
    f->modrm = modrm;
    f->reg = (int8_t)reg;
    f->imm = imm;
    f->spec = spec;
    f->rm = -1;
}
// x87: escape D8+esc; memory form (mtype) or register form (fixed rm or -1 = any)
static void addf_mem(int esc, int reg, uint8_t mtype)
{
    add((uint8_t)(0xD8 + esc), 0, M_MEM, reg, 0, S_FPU | S_NO66);
    g_forms[g_nforms - 1].mtype = mtype;
}
static void addf_reg(int esc, int reg, int rm)
{
    add((uint8_t)(0xD8 + esc), 0, M_REG, reg, 0, S_FPU | S_NO66);
    g_forms[g_nforms - 1].rm = (int8_t)rm;
}
// SSE / MMX: mode M_ANY etc., mtype for planted memory operands
static void adds(uint8_t pfx, uint8_t op, uint8_t modrm, int reg, char imm, uint16_t spec, uint8_t mtype)
{
    add(op, 1, modrm, reg, imm, (uint16_t)(spec | S_SIMD | S_NO66));
    g_forms[g_nforms - 1].pfx = pfx;
    g_forms[g_nforms - 1].mtype = mtype;
}
static void build_simd_forms(void)
{
    // SSE float: packed (aligned m128) and F3 scalar (m32)
    static const uint8_t arith[] = {0x51, 0x52, 0x53, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F};
    for (unsigned i = 0; i < sizeof arith; i++) {
        adds(0, arith[i], M_ANY, -1, 0, S_A16, MT_F32X4);
        adds(0xF3, arith[i], M_ANY, -1, 0, 0, MT_F32);
    }
    adds(0, 0xC2, M_ANY, -1, 'b', S_A16, MT_F32X4);
    adds(0xF3, 0xC2, M_ANY, -1, 'b', 0, MT_F32);
    adds(0, 0x10, M_ANY, -1, 0, 0, MT_F32X4); adds(0xF3, 0x10, M_ANY, -1, 0, 0, MT_F32);
    adds(0, 0x11, M_ANY, -1, 0, 0, 0); adds(0xF3, 0x11, M_ANY, -1, 0, 0, 0);
    adds(0, 0x12, M_ANY, -1, 0, 0, MT_F32X2); adds(0, 0x13, M_MEM, -1, 0, 0, 0);
    adds(0, 0x14, M_ANY, -1, 0, S_A16, MT_F32X4); adds(0, 0x15, M_ANY, -1, 0, S_A16, MT_F32X4);
    adds(0, 0x16, M_ANY, -1, 0, 0, MT_F32X2); adds(0, 0x17, M_MEM, -1, 0, 0, 0);
    adds(0, 0x28, M_ANY, -1, 0, S_A16, MT_F32X4); adds(0, 0x29, M_ANY, -1, 0, S_A16, 0);
    adds(0, 0x2A, M_ANY, -1, 0, 0, 0); adds(0xF3, 0x2A, M_ANY, -1, 0, 0, MT_I32);
    adds(0, 0x2B, M_MEM, -1, 0, S_A16, 0);
    adds(0, 0x2C, M_ANY, -1, 0, 0, MT_F32X2); adds(0xF3, 0x2C, M_ANY, -1, 0, 0, MT_F32);
    adds(0, 0x2D, M_ANY, -1, 0, 0, MT_F32X2); adds(0xF3, 0x2D, M_ANY, -1, 0, 0, MT_F32);
    adds(0, 0x2E, M_ANY, -1, 0, 0, MT_F32); adds(0, 0x2F, M_ANY, -1, 0, 0, MT_F32);
    adds(0, 0x50, M_REG, -1, 0, 0, 0);
    for (int o = 0x54; o <= 0x57; o++) adds(0, (uint8_t)o, M_ANY, -1, 0, S_A16, MT_F32X4);
    adds(0, 0xC6, M_ANY, -1, 'b', S_A16, MT_F32X4);
    // MMX
    static const uint8_t mmx[] = {0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x6B, 0x6E, 0x6F,
                                  0x74, 0x75, 0x76, 0x7E, 0x7F, 0xD1, 0xD2, 0xD3, 0xD5, 0xD8, 0xD9, 0xDB, 0xDC, 0xDD,
                                  0xDF, 0xE1, 0xE2, 0xE5, 0xE8, 0xE9, 0xEB, 0xEC, 0xED, 0xEF, 0xF1, 0xF2, 0xF3, 0xF5,
                                  0xF8, 0xF9, 0xFA, 0xFC, 0xFD, 0xFE,
                                  // SSE1 integer additions
                                  0xDA, 0xDE, 0xE0, 0xE3, 0xE4, 0xEA, 0xEE, 0xF6};
    for (unsigned i = 0; i < sizeof mmx; i++) adds(0, mmx[i], M_ANY, -1, 0, 0, 0);
    adds(0, 0x77, M_NONE, -1, 0, 0, 0);
    for (int r = 2; r <= 6; r += 2) {
        adds(0, 0x71, M_REG, r, 'b', 0, 0);
        adds(0, 0x72, M_REG, r, 'b', 0, 0);
        if (r != 4) adds(0, 0x73, M_REG, r, 'b', 0, 0);
    }
    adds(0, 0x70, M_ANY, -1, 'b', 0, 0);
    adds(0, 0xC4, M_ANY, -1, 'b', 0, 0);
    adds(0, 0xC5, M_REG, -1, 'b', 0, 0);
    adds(0, 0xD7, M_REG, -1, 0, 0, 0);
    adds(0, 0xE7, M_MEM, -1, 0, 0, 0);
    adds(0, 0xF7, M_REG, -1, 0, S_EDI, 0);
}
static void build_x87_forms(void)
{
    static const uint8_t arith_mt[4] = {MT_F32, MT_I32, MT_F64, MT_I16};  // D8 DA DC DE
    for (int k = 0; k < 4; k++)
        for (int r = 0; r < 8; r++) addf_mem(k * 2, r, arith_mt[k]);
    for (int r = 0; r < 8; r++) { addf_reg(0, r, -1); if (r != 2 && r != 3) { addf_reg(4, r, -1); addf_reg(6, r, -1); } }
    addf_reg(6, 3, 1);  // fcompp
    // D9
    addf_mem(1, 0, MT_F32); addf_mem(1, 2, MT_F32); addf_mem(1, 3, MT_F32);
    addf_mem(1, 5, MT_CW); addf_mem(1, 7, MT_NONE);
    addf_reg(1, 0, -1); addf_reg(1, 1, -1); addf_reg(1, 2, 0);
    addf_reg(1, 4, 0); addf_reg(1, 4, 1); addf_reg(1, 4, 4); addf_reg(1, 4, 5);
    for (int i = 0; i < 7; i++) addf_reg(1, 5, i);
    for (int i = 0; i < 8; i++) { addf_reg(1, 6, i); addf_reg(1, 7, i); }
    // DA / DB
    for (int r = 0; r < 4; r++) { addf_reg(2, r, -1); addf_reg(3, r, -1); }
    addf_reg(2, 5, 1);  // fucompp
    addf_mem(3, 0, MT_I32); addf_mem(3, 2, MT_NONE); addf_mem(3, 3, MT_NONE);
    addf_mem(3, 5, MT_F80); addf_mem(3, 7, MT_NONE);
    addf_reg(3, 4, 2); addf_reg(3, 4, 3); addf_reg(3, 5, -1); addf_reg(3, 6, -1);
    // DD
    addf_mem(5, 0, MT_F64); addf_mem(5, 2, MT_NONE); addf_mem(5, 3, MT_NONE); addf_mem(5, 7, MT_NONE);
    for (int r = 0; r < 6; r++) if (r != 1) addf_reg(5, r, -1);
    // DF
    addf_mem(7, 0, MT_I16); addf_mem(7, 2, MT_NONE); addf_mem(7, 3, MT_NONE); addf_mem(7, 4, MT_BCD);
    addf_mem(7, 5, MT_I64); addf_mem(7, 6, MT_NONE); addf_mem(7, 7, MT_NONE);
    addf_reg(7, 4, 0); addf_reg(7, 5, -1); addf_reg(7, 6, -1);
}

static void build_forms(void)
{
    for (int g = 0; g < 8; g++) {
        uint8_t b = (uint8_t)(g * 8);
        add(b + 0, 0, M_ANY, -1, 0, 0);
        add(b + 1, 0, M_ANY, -1, 0, 0);
        add(b + 2, 0, M_ANY, -1, 0, 0);
        add(b + 3, 0, M_ANY, -1, 0, 0);
        add(b + 4, 0, M_NONE, -1, 'b', 0);
        add(b + 5, 0, M_NONE, -1, 'z', 0);
    }
    add(0x27, 0, M_NONE, -1, 0, 0); add(0x2F, 0, M_NONE, -1, 0, 0);
    add(0x37, 0, M_NONE, -1, 0, 0); add(0x3F, 0, M_NONE, -1, 0, 0);
    for (int i = 0x40; i < 0x60; i++) add((uint8_t)i, 0, M_NONE, -1, 0, 0);
    add(0x60, 0, M_NONE, -1, 0, 0); add(0x61, 0, M_NONE, -1, 0, 0);
    add(0x68, 0, M_NONE, -1, 'z', 0); add(0x6A, 0, M_NONE, -1, 'b', 0);
    add(0x69, 0, M_ANY, -1, 'z', 0); add(0x6B, 0, M_ANY, -1, 'b', 0);
    for (int i = 0x70; i < 0x80; i++) add((uint8_t)i, 0, M_NONE, -1, 'b', S_NO66);
    for (int r = 0; r < 8; r++) {
        add(0x80, 0, M_ANY, r, 'b', 0); add(0x81, 0, M_ANY, r, 'z', 0);
        add(0x82, 0, M_ANY, r, 'b', 0); add(0x83, 0, M_ANY, r, 'b', 0);
    }
    for (int i = 0x84; i <= 0x8B; i++) add((uint8_t)i, 0, M_ANY, -1, 0, 0);
    add(0x8D, 0, M_MEM, -1, 0, 0);
    add(0x8F, 0, M_ANY, 0, 0, 0);
    for (int i = 0x90; i <= 0x99; i++) add((uint8_t)i, 0, M_NONE, -1, 0, 0);
    add(0x9C, 0, M_NONE, -1, 0, 0); add(0x9D, 0, M_NONE, -1, 0, S_POPF);
    add(0x9E, 0, M_NONE, -1, 0, 0); add(0x9F, 0, M_NONE, -1, 0, 0);
    for (int i = 0xA0; i <= 0xA3; i++) add((uint8_t)i, 0, M_NONE, -1, 'o', S_MOFFS);
    for (int i = 0xA4; i <= 0xA7; i++) add((uint8_t)i, 0, M_NONE, -1, 0, S_STRING);
    for (int i = 0xAA; i <= 0xAF; i++) add((uint8_t)i, 0, M_NONE, -1, 0, S_STRING);
    add(0xA8, 0, M_NONE, -1, 'b', 0); add(0xA9, 0, M_NONE, -1, 'z', 0);
    for (int i = 0xB0; i <= 0xB7; i++) add((uint8_t)i, 0, M_NONE, -1, 'b', 0);
    for (int i = 0xB8; i <= 0xBF; i++) add((uint8_t)i, 0, M_NONE, -1, 'z', 0);
    for (int r = 0; r < 8; r++) {
        if (r == 6) continue;
        add(0xC0, 0, M_ANY, r, 'b', S_CL); add(0xC1, 0, M_ANY, r, 'b', S_CL);
        add(0xD0, 0, M_ANY, r, 0, 0); add(0xD1, 0, M_ANY, r, 0, 0);
        add(0xD2, 0, M_ANY, r, 0, S_CL); add(0xD3, 0, M_ANY, r, 0, S_CL);
    }
    add(0xC2, 0, M_NONE, -1, 'w', S_NO66); add(0xC3, 0, M_NONE, -1, 0, S_NO66);
    add(0xC6, 0, M_ANY, 0, 'b', 0); add(0xC7, 0, M_ANY, 0, 'z', 0);
    add(0xC8, 0, M_NONE, -1, 'e', S_ENTER); add(0xC9, 0, M_NONE, -1, 0, S_EBP);
    add(0xD4, 0, M_NONE, -1, 'b', 0); add(0xD5, 0, M_NONE, -1, 'b', 0);
    add(0xD6, 0, M_NONE, -1, 0, 0); add(0xD7, 0, M_NONE, -1, 0, S_XLAT);
    for (int i = 0xE0; i <= 0xE3; i++) add((uint8_t)i, 0, M_NONE, -1, 'b', S_NO66);
    add(0xE8, 0, M_NONE, -1, 'z', S_NO66); add(0xE9, 0, M_NONE, -1, 'z', S_NO66);
    add(0xEB, 0, M_NONE, -1, 'b', S_NO66);
    add(0xF5, 0, M_NONE, -1, 0, 0); add(0xF8, 0, M_NONE, -1, 0, 0); add(0xF9, 0, M_NONE, -1, 0, 0);
    add(0xFC, 0, M_NONE, -1, 0, 0); add(0xFD, 0, M_NONE, -1, 0, 0);
    for (int r = 0; r < 8; r++) {
        add(0xF6, 0, M_ANY, r, r < 2 ? 'b' : 0, r >= 6 ? S_DIV : 0);
        add(0xF7, 0, M_ANY, r, r < 2 ? 'z' : 0, r >= 6 ? S_DIV : 0);
    }
    add(0xFE, 0, M_ANY, 0, 0, 0); add(0xFE, 0, M_ANY, 1, 0, 0);
    add(0xFF, 0, M_ANY, 0, 0, 0); add(0xFF, 0, M_ANY, 1, 0, 0);
    add(0xFF, 0, M_ANY, 2, 0, S_NO66); add(0xFF, 0, M_ANY, 4, 0, S_NO66); add(0xFF, 0, M_ANY, 6, 0, 0);

    // 0F map
    add(0x1F, 1, M_ANY, 0, 0, 0);
    for (int i = 0x40; i < 0x50; i++) add((uint8_t)i, 1, M_ANY, -1, 0, 0);
    for (int i = 0x80; i < 0x90; i++) add((uint8_t)i, 1, M_NONE, -1, 'z', S_NO66);
    for (int i = 0x90; i < 0xA0; i++) add((uint8_t)i, 1, M_ANY, 0, 0, 0);
    add(0xA3, 1, M_ANY, -1, 0, S_BTMEM); add(0xAB, 1, M_ANY, -1, 0, S_BTMEM);
    add(0xB3, 1, M_ANY, -1, 0, S_BTMEM); add(0xBB, 1, M_ANY, -1, 0, S_BTMEM);
    for (int r = 4; r < 8; r++) add(0xBA, 1, M_ANY, r, 'b', 0);
    add(0xA4, 1, M_ANY, -1, 'b', 0); add(0xAC, 1, M_ANY, -1, 'b', 0);
    add(0xA5, 1, M_ANY, -1, 0, S_CL); add(0xAD, 1, M_ANY, -1, 0, S_CL);
    add(0xAF, 1, M_ANY, -1, 0, 0);
    add(0xB0, 1, M_ANY, -1, 0, 0); add(0xB1, 1, M_ANY, -1, 0, 0);
    add(0xB6, 1, M_ANY, -1, 0, 0); add(0xB7, 1, M_ANY, -1, 0, 0);
    add(0xBE, 1, M_ANY, -1, 0, 0); add(0xBF, 1, M_ANY, -1, 0, 0);
    add(0xBC, 1, M_ANY, -1, 0, 0); add(0xBD, 1, M_ANY, -1, 0, 0);
    add(0xC0, 1, M_ANY, -1, 0, 0); add(0xC1, 1, M_ANY, -1, 0, 0);
    add(0xC7, 1, M_MEM, 1, 0, 0);
    for (int i = 0xC8; i <= 0xCF; i++) add((uint8_t)i, 1, M_NONE, -1, 0, 0);
    build_x87_forms();
    build_simd_forms();
}

// ---------------------------------------------------------------- one test
static uint8_t *g_scr, *g_code;
static uint8_t g_scr_pre[SCR_SIZE];

static uint32_t scr_ptr(uint32_t lo, uint32_t span) { return SCR + lo + rndn(span); }

// ---- x87 values
static void rnd_f80(uint8_t *o)  // 10 bytes, little-endian
{
    uint64_t sig = ((uint64_t)rnd() << 32) | rnd();
    uint16_t se, sign = rndn(2) ? 0x8000 : 0;
    switch (rndn(16)) {
    case 0: sig = 0; se = 0; break;                                                   // zero
    case 1: sig &= ~(1ull << 63); se = 0; break;                                      // denormal
    case 2: sig = 1ull << 63; se = 0x7FFF; break;                                     // inf
    case 3: sig |= 3ull << 62; se = 0x7FFF; break;                                    // QNaN
    case 4: sig = (sig | 1ull << 63) & ~(1ull << 62); if (!(sig << 2)) sig |= 1; se = 0x7FFF; break;  // SNaN
    case 5: sig = 3ull << 62; se = 0x7FFF; sign = 0x8000; break;                      // indefinite
    case 6: { uint64_t v = rndn(3) ? rndn(200) : ((uint64_t)1 << rndn(64)); int sh = v ? __builtin_clzll(v) : 0;
              sig = v << sh; se = v ? (uint16_t)(0x3FFF + 63 - sh) : 0; break; }       // integer
    case 7: sig = (sig | 1ull << 63) & ~0x3FFFull; se = (uint16_t)(0x3FFF + rndn(64)); break;  // near-integer
    case 8: sig |= 1ull << 63; se = (uint16_t)(1 + rndn(0x7FFE)); break;              // any normal
    case 9: if (rndn(4) == 0) { sig &= ~(1ull << 63); se = (uint16_t)(1 + rndn(0x7FFE)); break; }  // unsupported (rare)
            /* fallthrough */
    default: sig |= 1ull << 63; se = (uint16_t)(0x3FFF - 16 + rndn(32)); break;       // around 1
    }
    se |= sign;
    memcpy(o, &sig, 8);
    memcpy(o + 8, &se, 2);
}
static int plant_value(uint8_t mtype, uint8_t *v)  // returns size
{
    switch (mtype) {
    case MT_F32: {
        uint32_t x = rnd();
        switch (rndn(6)) {
        case 0: x &= 0x807FFFFFu; break;                          // zero / denormal
        case 1: x |= 0x7F800000u; if (rndn(2)) x &= 0xFF800000u; break;  // inf / NaN
        case 2: x = (x & 0x807FFFFFu) | ((uint32_t)(127 - 8 + rndn(16)) << 23); break;
        default: break;
        }
        memcpy(v, &x, 4);
        return 4;
    }
    case MT_F64: {
        uint64_t x = ((uint64_t)rnd() << 32) | rnd();
        switch (rndn(6)) {
        case 0: x &= 0x800FFFFFFFFFFFFFull; break;
        case 1: x |= 0x7FF0000000000000ull; if (rndn(2)) x &= 0xFFF0000000000000ull; break;
        case 2: x = (x & 0x800FFFFFFFFFFFFFull) | ((uint64_t)(1023 - 8 + rndn(16)) << 52); break;
        default: break;
        }
        memcpy(v, &x, 8);
        return 8;
    }
    case MT_F80: rnd_f80(v); return 10;
    case MT_I16: { uint16_t x = (uint16_t)rnd_val(); memcpy(v, &x, 2); return 2; }
    case MT_I32: { uint32_t x = rnd_val(); memcpy(v, &x, 4); return 4; }
    case MT_I64: { uint64_t x = rndn(2) ? (uint64_t)(int64_t)(int32_t)rnd_val() : ((uint64_t)rnd() << 32) | rnd(); memcpy(v, &x, 8); return 8; }
    case MT_BCD:
        for (int i = 0; i < 9; i++) v[i] = (uint8_t)(rndn(10) | (rndn(10) << 4));
        v[9] = rndn(2) ? 0x80 : 0;
        return 10;
    case MT_F32X4: case MT_F32X2: {
        int k = mtype == MT_F32X4 ? 4 : 2;
        for (int i = 0; i < k; i++) plant_value(MT_F32, v + 4 * i);
        return 4 * k;
    }
    case MT_CW: { uint16_t x = (uint16_t)(0x7F | ((rndn(3) == 0 ? 0 : rndn(2) ? 2 : 3) << 8) | (rndn(4) << 10)); memcpy(v, &x, 2); return 2; }
    }
    return 0;
}
static void make_simd_state(void)
{
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++) {
            uint8_t v[4];
            if (rndn(4)) plant_value(MT_F32, v);
            else { uint32_t x = rnd_val(); memcpy(v, &x, 4); }
            memcpy(g_fx_pre + 160 + 16 * r + 4 * l, v, 4);
        }
    // MMX values in the x87 register area (random 64-bit integers, any exponent)
    for (int i = 0; i < 8; i++)
        if (rndn(2)) { uint32_t lo = rnd_val(), hi = rnd_val(); memcpy(g_fx_pre + 32 + 16 * i, &lo, 4); memcpy(g_fx_pre + 36 + 16 * i, &hi, 4); }
    // MXCSR: all exceptions masked, random rounding / flush-to-zero / sticky flags, no DAZ (not on a Pentium III)
    uint32_t mx = 0x1F80u | (rndn(4) << 13) | (rndn(3) == 0 ? 0x8000u : 0) | (rnd() & 0x3F);
    memcpy(g_fx_pre + 24, &mx, 4);
}
static void make_fpu_state(int random)
{
    memset(g_fx_pre, 0, sizeof g_fx_pre);
    uint16_t cw = 0x037F, sw = 0;
    uint8_t tag = 0;
    if (random) {
        unsigned pc = rndn(4) == 0 ? 0 : rndn(3) == 0 ? 2 : 3;
        cw = (uint16_t)(0x7F | (pc << 8) | (rndn(4) << 10));
        sw = (uint16_t)((rnd() & 0x473F) | (rndn(8) << 11));  // C0-C3, sticky flags (all masked), TOP
        for (int i = 0; i < 8; i++) if (rndn(5)) tag |= (uint8_t)(1u << i);
        for (int i = 0; i < 8; i++) rnd_f80(g_fx_pre + 32 + 16 * i);
    }
    memcpy(g_fx_pre + 0, &cw, 2);
    memcpy(g_fx_pre + 2, &sw, 2);
    g_fx_pre[4] = tag;
    uint32_t mxcsr = 0x1F80;
    memcpy(g_fx_pre + 24, &mxcsr, 4);
}

static int make_test(const Form *f, uint8_t *bytes, uint32_t *regs, uint32_t *flags, uint8_t *patch, int *npatch)
{
    int n = 0;
    *npatch = 0;
    for (int i = 0; i < 8; i++) regs[i] = rnd_val();
    regs[ESP_] = SCR + 0x9000 + (rndn(8) ? rndn(0x1000) & ~3u : rndn(0x1000));
    *flags = (rnd() & (F_CF | F_PF | F_AF | F_ZF | F_SF | F_OF | (f->spec & S_STRING ? F_DF : 0))) | 0x302;  // IF|TF|bit1

    int op16 = !(f->spec & S_NO66) && ((f->spec & S_ALL66) || rndn(4) == 0);
    unsigned osz = op16 ? 2 : 4;
    if (op16) bytes[n++] = 0x66;
    int rep = 0;
    if (f->spec & S_STRING) {
        rep = (int)rndn(3);  // 0 none, 1 F3, 2 F2
        if (rep) bytes[n++] = rep == 1 ? 0xF3 : 0xF2;
        regs[ESI_] = scr_ptr(0x2000, 0xA000);
        regs[EDI_] = scr_ptr(0x2000, 0xA000);
        if (rep) regs[ECX_] = rndn(34);
    }
    if (f->pfx) bytes[n++] = f->pfx;
    for (int i = 0; i < f->nop; i++) bytes[n++] = f->op[i];
    // value constraints first, so address registers chosen below win
    if (f->spec & S_CL) regs[ECX_] = (regs[ECX_] & ~0xFFu) | (rndn(3) ? rndn(40) : rnd() & 0xFF);
    if ((f->spec & S_DIV) && rndn(2)) regs[EDX_] = rndn(2) ? 0 : ((int32_t)regs[EAX_] < 0 ? 0xFFFFFFFFu : 0);

    int32_t ea = -1;  // scratch offset of the memory operand, if any
    if (f->modrm != M_NONE) {
        int mod = f->modrm == M_REG ? 3 : f->modrm == M_MEM ? (int)rndn(3) : (rndn(2) ? 3 : (int)rndn(3));
        int reg = f->reg >= 0 ? f->reg : (int)rndn(8);
        int rm = f->rm >= 0 ? f->rm : (int)rndn(8);
        bytes[n++] = (uint8_t)((mod << 6) | (reg << 3) | rm);
        if (mod != 3) {
            int base = rm, index = -1, ss = 0;
            int32_t disp = 0;
            if (rm == 4) {
                int idx, b;
                ss = (int)rndn(4);
                do { idx = (int)rndn(8); b = (int)rndn(8); } while (idx != 4 && idx == b);
                bytes[n++] = (uint8_t)((ss << 6) | (idx << 3) | b);
                base = (b == 5 && mod == 0) ? -1 : b;
                if (idx != 4) { index = idx; regs[idx] = rndn(0x400); }
            } else if (rm == 5 && mod == 0) {
                base = -1;
            }
            if (base >= 0 && base != ESP_) regs[base] = scr_ptr(0x3000, 0x6000);
            if (base < 0) {
                uint32_t d = scr_ptr(0x1000, 0x8000);
                memcpy(bytes + n, &d, 4);
                n += 4;
                disp = (int32_t)d;
            } else if (mod == 1) {
                disp = (int8_t)(bytes[n++] = (uint8_t)rnd());
            } else if (mod == 2) {
                int32_t d = (int32_t)rndn(0x4000) - 0x2000;
                memcpy(bytes + n, &d, 4);
                n += 4;
                disp = d;
            }
            uint32_t addr = (uint32_t)disp + (base >= 0 ? regs[base] : 0) + (index >= 0 ? regs[index] << ss : 0);
            if ((f->spec & S_A16) && rndn(8)) {
                uint32_t mis = addr & 15;
                if (base >= 0) regs[base] -= mis;
                else { int32_t d2 = disp - (int32_t)mis; memcpy(bytes + n - 4, &d2, 4); }
                addr -= mis;
            }
            ea = (int32_t)(addr - SCR);
            if (f->spec & S_BTMEM) {  // reg operand is a signed bit offset: keep it within +-256 bytes
                uint32_t off = (uint32_t)((int32_t)rndn(0x1000) - 0x800);
                if (reg != base && reg != index) regs[reg] = op16 ? (regs[reg] & 0xFFFF0000u) | (off & 0xFFFF) : off;
                else return -1;  // the address register can't double as a bit offset
            }
        }
    }
    if (f->mtype && ea >= 0 && ea + 16 <= (int32_t)SCR_SIZE && rndn(4)) {  // plant an edge-case operand
        uint8_t v[16];
        int sz = plant_value(f->mtype, v);
        for (int i = 0; i < sz; i++) {
            uint32_t off = (uint32_t)ea + (uint32_t)i;
            patch[(*npatch) * 3 + 0] = (uint8_t)(off & 0xFF);
            patch[(*npatch) * 3 + 1] = (uint8_t)(off >> 8);
            patch[(*npatch) * 3 + 2] = v[i];
            (*npatch)++;
        }
    }
    make_fpu_state((f->spec & (S_FPU | S_SIMD)) != 0);
    if (f->spec & S_SIMD) make_simd_state();
    if (f->spec & S_EDI) regs[EDI_] = scr_ptr(0x2000, 0x8000);
    if (f->spec & (S_ENTER | S_EBP)) regs[EBP_] = scr_ptr(0x6000, 0x1000) & ~3u;
    if (f->spec & S_XLAT) regs[EBX_] = scr_ptr(0x2000, 0x8000);

    switch (f->imm) {
    case 'b': bytes[n++] = (uint8_t)(rndn(3) ? rnd_val() : rnd()); break;
    case 'w': { uint16_t w = (uint16_t)(rndn(2) ? rndn(64) * 4 : rnd()); memcpy(bytes + n, &w, 2); n += 2; break; }
    case 'z': {
        uint32_t v = rnd_val();
        memcpy(bytes + n, &v, osz);
        n += (int)osz;
        break;
    }
    case 'e': {
        uint16_t w = (uint16_t)rndn(0x200);
        memcpy(bytes + n, &w, 2);
        n += 2;
        bytes[n++] = (uint8_t)rndn(5);
        break;
    }
    case 'o': { uint32_t a = scr_ptr(0x1000, 0xE000); memcpy(bytes + n, &a, 4); n += 4; break; }
    }

    if (f->spec & S_POPF) {  // the image POPF loads: keep TF (single step) and IF, clear IOPL/AC/VM/RF
        uint32_t off = regs[ESP_] - SCR;
        uint32_t v;
        memcpy(&v, g_scr + off, 4);
        v = (v | F_TF | F_IF) & ~(0x3000u | F_AC | 0x00030000u | 0x00180000u);
        for (unsigned i = 0; i < osz; i++) {
            patch[(*npatch) * 3 + 0] = (uint8_t)((off + i) & 0xFF);
            patch[(*npatch) * 3 + 1] = (uint8_t)((off + i) >> 8);
            patch[(*npatch) * 3 + 2] = (uint8_t)(v >> (8 * i));
            (*npatch)++;
        }
    }
    return n;
}

static void put(const void *p, size_t n) { fwrite(p, 1, n, stdout); }

int main(int argc, char **argv)
{
    int per_form = argc > 1 ? atoi(argv[1]) : 100;
    g_rng = argc > 2 ? (uint32_t)strtoul(argv[2], 0, 0) | 1 : 12345;

    g_scr = mmap((void *)SCR, SCR_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    g_code = mmap((void *)CODE, CODE_SIZE, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (g_scr != (void *)SCR || g_code != (void *)CODE) { fprintf(stderr, "mmap failed\n"); return 1; }

    static uint8_t altstack[1 << 16];
    stack_t ss = {.ss_sp = altstack, .ss_size = sizeof altstack, .ss_flags = 0};
    sigaltstack(&ss, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_signal;
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTRAP, &sa, 0);
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);
    sigaction(SIGFPE, &sa, 0);
    sigaction(SIGILL, &sa, 0);

    build_forms();
    put("XV02", 4);
    int total = 0;
    for (int fi = 0; fi < g_nforms; fi++) {
        for (int t = 0; t < per_form; t++) {
            uint32_t seed = rnd() | 1;
            vec_fill(g_scr, SCR_SIZE, seed);
            uint8_t bytes[16], patch[3 * 40];
            uint32_t regs[8], flags;
            int npatch;
            int n = make_test(&g_forms[fi], bytes, regs, &flags, patch, &npatch);
            if (n < 0) continue;
            for (int i = 0; i < npatch; i++) g_scr[patch[i * 3] | (patch[i * 3 + 1] << 8)] = patch[i * 3 + 2];
            memcpy(g_scr_pre, g_scr, SCR_SIZE);
            memset(g_code, 0xCC, CODE_SIZE);
            memcpy(g_code + (INSN_AT - CODE), bytes, (size_t)n);

            memcpy(g_pre, regs, sizeof regs);
            g_flags = flags;
            g_started = 0;
            g_is_rep = (g_forms[fi].spec & S_STRING) && (bytes[0] == 0xF3 || bytes[0] == 0xF2 || bytes[1] == 0xF3 || bytes[1] == 0xF2);
            g_fault = VF_NONE;
            g_in_test = 1;
            if (sigsetjmp(g_jb, 1) == 0) run_stub();
            g_in_test = 0;
            {  // back to a clean FPU / SSE state for the harness itself
                static const uint32_t mx = 0x1F80;
                __asm__ volatile("fninit\n\tldmxcsr %0" : : "m"(mx));
            }

            uint8_t len = (uint8_t)n;
            uint16_t form = (uint16_t)fi;
            put(&form, 2);
            put(&seed, 4);
            put(&len, 1);
            put(bytes, (size_t)n);
            uint32_t pre[10];
            memcpy(pre, regs, 32);
            pre[EIP_] = INSN_AT;
            pre[EFL_] = flags;
            put(pre, sizeof pre);
            uint8_t np = (uint8_t)npatch;
            put(&np, 1);
            put(patch, (size_t)npatch * 3);
            put(g_post, sizeof g_post);
            put((uint8_t *)&g_fault, 1);
            put((uint8_t *)&g_trapno, 1);
            uint8_t hasfx = (g_forms[fi].spec & (S_FPU | S_SIMD)) && g_fx_ok;
            put(&hasfx, 1);
            if (hasfx) { put(g_fx_pre, FX_REC); put(g_fx_post, FX_REC); }
            uint16_t ndiff = 0;
            for (uint32_t i = 0; i < SCR_SIZE; i++) ndiff += g_scr[i] != g_scr_pre[i];
            put(&ndiff, 2);
            for (uint32_t i = 0; i < SCR_SIZE; i++)
                if (g_scr[i] != g_scr_pre[i]) {
                    uint16_t off = (uint16_t)i;
                    put(&off, 2);
                    put(&g_scr[i], 1);
                }
            total++;
        }
    }
    fprintf(stderr, "gen: %d forms, %d tests\n", g_nforms, total);
    return 0;
}
