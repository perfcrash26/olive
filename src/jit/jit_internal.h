// The JIT's internals shared by its pieces: lazy flags, the block layout and context offsets, the
// helper context, flag liveness, the Compiler. Not part of the JIT's interface (jit/jit.h).
#pragma once
#include "jit/jit.h"
#include "common/log.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>

#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/ppc_asm.h"
#include "jit/x87_fast.h"
#include "jit/x87_flow.h"

#if defined(__WIIU__)
#include <coreinit/cache.h>
#include <coreinit/codegen.h>
#else
#include <sys/mman.h>
#endif

namespace x86 {
namespace jit {

extern uint32_t g_slow_rd[65536], g_slow_wr[65536];

// ================================================================ lazy flags
static inline bool parity8(uint32_t v) { v = (v ^ (v >> 4)) & 0xF; return !((0x6996u >> v) & 1); }  // PF (no libgcc call)


inline bool eval_cc(const Cpu &c, unsigned cc)
{
    auto fl = [&](uint32_t f) { return (c.eflags & f) != 0; };
    bool r;
    switch (cc >> 1) {
    case 0: r = fl(F_OF); break;
    case 1: r = fl(F_CF); break;
    case 2: r = fl(F_ZF); break;
    case 3: r = fl(F_CF) || fl(F_ZF); break;
    case 4: r = fl(F_SF); break;
    case 5: r = fl(F_PF); break;
    case 6: r = fl(F_SF) != fl(F_OF); break;
    default: r = fl(F_ZF) || (fl(F_SF) != fl(F_OF)); break;
    }
    return (cc & 1) ? !r : r;
}


// ================================================================ blocks
struct Jit::Block {
    uint32_t eip = 0, end = 0, ninsn = 0;
    uint32_t first_end = 0;  // end of the first code segment (followed jumps add segments to dep_ranges)
    uint32_t *code = nullptr;
    uint32_t words = 0;
    bool valid = true, tracked = false;
    uint32_t page_lo = 0, page_hi = 0;  // RAM pages the guest code came from
    uint32_t execs = 0;                 // profile mode
    bool poll = false;                  // I10: a busy-wait candidate (poll_block): its samples count as guest spin
    uint16_t mf[5] = {};                // memory accesses compiled by form: fastmem, hoisted, segment, checked, ea() (profile report)
    uint16_t nst = 0;                   // stores compiled (profile report: stores executed)
    // profile mode: one note per x87 run (len = its instructions) and per x87 instruction compiled outside a run
    // (len = 0, cand = the run that could have started there); end_* = the instruction that ended the run, why = X87W_*
    struct X87Note {
        uint16_t op, end_op;  // 0x1FF opcode forms
        uint8_t sub, end_sub; // x87: reg, plus 8 and rm << 4 when mod == 3
        uint8_t len, cand, why;
    };
    std::vector<X87Note> x87n;
    // pc_map (sampler): each guest instruction's first code word and its opcode (0x1FF form), and where the body
    // ends (after it: cold paths, deferred slow paths, exit stubs)
    std::vector<std::pair<uint16_t, uint16_t>> pc_ops;
    uint32_t body_end = 0;
    std::vector<Insn> insns;            // decoded instructions (interpreter fallbacks run these)
    std::vector<std::pair<uint32_t, uint32_t>> dep_ranges;  // successor bytes (RAM offsets) the flag liveness read
    std::vector<uint32_t> dep_pages;
    std::vector<uint16_t> ops;
    struct Exit {
        Block *owner = nullptr;
        uint32_t *slot = nullptr, *stub = nullptr;
        uint32_t target = 0;
        Block *linked = nullptr;
    } exits[4];  // the final branch's two, plus side exits (H1: at most 2 side jccs a block)
    unsigned nexits = 0;
    uint32_t probe[2] = {};  // H1: a probing block's final jcc: executions taken / not taken (generated code counts)
    uint32_t probe_eip = 0;  // that jcc's address (0: not probing)
    std::vector<Exit *> incoming;
};

enum : uint32_t { EXIT_DISPATCH = 0, EXIT_FAULT = 1, EXIT_BUDGET = 2 };
static const uint32_t BLOCK_EIP = offsetof(Jit::Block, eip), BLOCK_CODE = offsetof(Jit::Block, code);

// generated-code register assignment
enum : u32 {
    RG0 = 14,            // x86 EAX..EDI cached in r14..r21
    T0 = 22, T1 = 23, T2 = 24, T3 = 25, T4 = 26,  // temporaries that survive helper calls
    RCTX = 27, RPAGES = 28, RRAM = 29, RBUDGET = 30, RCPU = 31,
};

#define CPU_OFF(f) ((uint32_t)offsetof(Cpu, f))
static const uint32_t OFF_R = CPU_OFF(r), OFF_EIP = CPU_OFF(eip), OFF_EFLAGS = CPU_OFF(eflags),
                      OFF_LFK = CPU_OFF(lf_kind), OFF_LFA = CPU_OFF(lf_a), OFF_LFB = CPU_OFF(lf_b),
                      OFF_LFR = CPU_OFF(lf_r), OFF_FAULT = CPU_OFF(fault), OFF_SEGBASE = CPU_OFF(segbase),
                      OFF_XMM = CPU_OFF(xmm), OFF_MXCSR = CPU_OFF(mxcsr), OFF_FST = CPU_OFF(fpu.st),
                      OFF_FCW = CPU_OFF(fpu.cw), OFF_FSW = CPU_OFF(fpu.sw), OFF_FTOP = CPU_OFF(fpu.top),
                      OFF_FEMPTY = CPU_OFF(fpu.empty), OFF_FOP = CPU_OFF(fpu.fop), OFF_FCS = CPU_OFF(fpu.fcs),
                      OFF_FDS = CPU_OFF(fpu.fds), OFF_FIP = CPU_OFF(fpu.fip), OFF_FDP = CPU_OFF(fpu.fdp),
                      OFF_SEL = CPU_OFF(sel);
static_assert(sizeof(F80) == 16, "F80 layout: sig at 0, se at 8");
static const uint32_t CTX_BUDGET = offsetof(Jit::Ctx, budget), CTX_LAST = offsetof(Jit::Ctx, last_exit),
                      CTX_SCR = offsetof(Jit::Ctx, scratch), CTX_X87 = offsetof(Jit::Ctx, x87),
                      CTX_SPIN = offsetof(Jit::Ctx, spin_ctr), CTX_RRAM = offsetof(Jit::Ctx, rram),
                      CTX_RPAGES = offsetof(Jit::Ctx, rpages);
// x87 run constants, kept in f14-f18 while generated code runs (the trampoline loads them): result range limits
// (inside them the fused error terms are exact and nothing overflows or underflows), 0, the float range
extern const double g_x87k[5];
// IR4 step 0 (jitprof): would the x87 state stay live from one run's commit to the next run's start?
// [0] live flag (set by a run's commit, cleared by the first reader of Cpu.fpu), [1] run starts with it set,
// [2] run starts without it, [3 + kind] chain breaks by kind (X87CH_*), [14] prologue / [15] commit instructions
// executed (low words; the high words in g_x87ch_hi)
enum { X87CH_FALLBACK, X87CH_HELPER, X87CH_MMX, X87CH_FSAVE, X87CH_DISPATCH, X87CH_RUNEXIT, X87CH_INLINE, X87CH_N };
extern uint32_t g_x87ch[16];
void x87ch_break(int kind);
void x87f_emit_stubs(uint32_t *stub[3]);  // x87flow's shared routines (Jit::x87f_stub_), at g_emit
int x87ch_reader_kind(const Insn &in, bool interp);  // -1: does not read Cpu.fpu
// flag folding by cause (jitprof, FLAGMAT lines): [0] emitted call_materialize by consuming opcode, [1] emitted h_cond
// by consuming opcode, [2] C folds of a pending record by opcode (x87 helper / interpreter; 510 run() exit, 511
// dispatcher), [3] the record folded: 0..15 its kind >> 2, 16 EFLAGS current, 17 unknown (+32: the h_cond sites)
extern uint32_t g_flagprof[4][512];
// IR4 slice 1a: the x87 live copy in Jit::Ctx::x87: [13 + p] the double of physical register p, valid where bit p of
// the word at [21] is set (Cpu.fpu.st[p] is stale there). Written by run commits, read by run prologues, folded back
// into Cpu.fpu by x87_sync (every other reader of the register stack calls it first)
static const uint32_t X87_LIVE = 13, X87_LIVE_MASK = 21;
void h_x87sync(Cpu *c);

// ---- helpers called by generated code
struct HelperCtx {
    Jit *jit;
    Jit::Block *running;   // block whose store is in progress (self-modification check)
    bool hit_running;
    uint64_t tsc_base;     // c.tsc + budget at run() entry: tsc = tsc_base - exact budget left
    uint32_t budget0;
};
extern HelperCtx g_h;

// helpers and pieces used across files
uint32_t h_read(Cpu *c, uint32_t a, uint32_t n);
uint32_t h_write(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running);
// E1: an MMX 8-byte store (movq m64, mm / movntq) off the fast path: as h_interp's result (0 done, 1 fault with eip at
// the instruction, 2 done but the running block was dropped, eip = next); TOP = 0, all tags valid as any MMX op
uint32_t h_store64(Cpu *c, uint32_t a, uint32_t hi, uint32_t lo, Jit::Block *running, uint32_t next);
// W5: a bare store site faulted: patch it to its checked copy, then h_write
uint32_t h_write_patch(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running, uint32_t site, uint32_t checked, uint32_t eip);
uint32_t h_div64(Cpu *c, uint32_t v, uint32_t sign);  // EDX:EAX / v without the interpreter; 0: #DE (the interpreter's path)
uint32_t h_interp(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in);
uint32_t h_string(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in, uint32_t len_rep);
uint32_t h_cond(Cpu *c, uint32_t cc);
void h_materialize(Cpu *c);
uint32_t h_spin(Cpu *c, Jit::Ctx *x, uint32_t eip);
uint32_t h_bench_cap(Cpu *c, uint32_t eip);  // I5 harness capture (Jit::bench_targets); nonzero: leave run() at this block's entry
bool x87_writes_eflags(const Insn &in);
uint32_t h_x87(Cpu *c, const Insn *in, uint32_t addr, uint32_t eip);
uint64_t h_cvt_f2i(Cpu *c, uint32_t bits, uint32_t trunc);
uint32_t h_cvtsi2ss(Cpu *c, uint32_t iv, uint32_t xreg);
uint32_t h_fnstsw(Cpu *c);
uint32_t h_native(Cpu *c, uint32_t idx, uint32_t budget);  // 0: refused; ~0: done (entry block charged); else instructions

// ================================================================ architectural flag effects (liveness)
struct FlagUse {
    uint32_t reads, writes;
};
inline uint32_t cc_reads(unsigned cc)
{
    static const uint32_t t[8] = {F_OF, F_CF, F_ZF, F_CF | F_ZF, F_SF, F_PF, F_SF | F_OF, F_ZF | F_SF | F_OF};
    return t[(cc >> 1) & 7];
}
// the MMX integer forms Compiler::mmx_ext compiles (marker nommxjit: the interpreter): movd, padd / psub (plain and
// saturating), shifts, logic, punpcklbw / punpckhbw, packs, compares, pmullw / pmulhw / pmulhuw / pmaddwd
inline bool mmx_ext_op(unsigned o)
{
    switch (o) {
    case 0x160: case 0x163: case 0x164: case 0x165: case 0x166: case 0x167: case 0x168: case 0x16B: case 0x16E:
    case 0x171: case 0x172: case 0x173: case 0x174: case 0x175: case 0x176: case 0x17E:
    case 0x1D1: case 0x1D2: case 0x1D3: case 0x1D5: case 0x1D8: case 0x1D9: case 0x1DB: case 0x1DC: case 0x1DD: case 0x1DF:
    case 0x1E1: case 0x1E2: case 0x1E4: case 0x1E5: case 0x1E8: case 0x1E9: case 0x1EB: case 0x1EC: case 0x1ED: case 0x1EF:
    case 0x1F1: case 0x1F2: case 0x1F3: case 0x1F5: case 0x1F8: case 0x1F9: case 0x1FA: case 0x1FC: case 0x1FD: case 0x1FE:
        return true;
    default: return false;
    }
}
inline FlagUse flag_use(const Insn &in)
{
    const unsigned o = in.op;
    if (mmx_ext_op(o)) return {0, 0};  // MMX: no flags
    if (o < 0x40 && (o & 7) < 6 && o != 0x0F) {  // ALU forms
        unsigned a = o >> 3;
        return {a == 2 || a == 3 ? F_CF : 0u, F_ARITH};
    }
    if (o >= 0x40 && o <= 0x4F) return {0, F_ARITH & ~F_CF};
    if (o >= 0x70 && o <= 0x7F) return {cc_reads(o & 15), 0};
    if (o >= 0x180 && o <= 0x18F) return {cc_reads(o & 15), 0};
    if (o >= 0x190 && o <= 0x19F) return {cc_reads(o & 15), 0};
    if (o >= 0x140 && o <= 0x14F) return {cc_reads(o & 15), 0};
    switch (o) {
    case 0x80: case 0x81: case 0x83: return {in.reg == 2 || in.reg == 3 ? F_CF : 0u, F_ARITH};
    case 0x84: case 0x85: case 0xA8: case 0xA9: return {0, F_ARITH};
    case 0xF6: case 0xF7:
        if (in.reg == 0 || in.reg == 1) return {0, F_ARITH};  // test
        if (in.reg == 2) return {0, 0};                       // not
        if (in.reg == 3) return {0, F_ARITH};                 // neg
        // mul/imul/div; div and idiv read everything: a divide error (#DE) sees exact flags
        return {F_ARITH, F_ARITH};
    case 0xFE: case 0xFF:
        if (in.reg <= 1) return {0, F_ARITH & ~F_CF};
        return {0, 0};  // call / jmp / push
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
        bool imm = o == 0xC0 || o == 0xC1, one = o == 0xD0 || o == 0xD1;
        unsigned cnt = one ? 1 : imm ? (in.imm & 31) : 32;  // CL: unknown, may be 0 (flags kept)
        if (in.reg >= 4) {
            if (cnt == 0) return {0, 0};
            if (cnt == 32) return {F_ARITH, F_ARITH};  // keeps flags when CL & 31 == 0
            return {0, F_ARITH};
        }
        return {F_ARITH, F_CF | F_OF};  // rotates
    }
    case 0x1AF: case 0x69: case 0x6B: return {0, F_CF | F_OF};
    case 0x1BC: case 0x1BD: return {0, F_ZF};
    case 0x1A3: case 0x1AB: case 0x1B3: case 0x1BB: case 0x1BA: return {0, F_CF};
    case 0x82: return {in.reg == 2 || in.reg == 3 ? F_CF : 0u, F_ARITH};
    case 0x1A4: case 0x1AC: return {0, (in.imm & 31) ? F_ARITH : 0u};
    case 0x1A5: case 0x1AD: return {F_ARITH, F_ARITH};  // CL may be 0 (flags kept)
    case 0x154: case 0x155: case 0x156: case 0x157: return {0, 0};
    case 0x112: case 0x113: case 0x114: case 0x115: case 0x116: case 0x117: case 0x1C6: return {0, 0};
    case 0x12A: case 0x12C: case 0x12D: case 0x15D: case 0x15F: case 0x1C2: return {0, 0};
    case 0x12E: case 0x12F: return {0, F_ARITH};
    case 0xD8: case 0xD9: case 0xDA: case 0xDB: case 0xDC: case 0xDD: case 0xDE: case 0xDF:
        if (in.mod == 3 && (o == 0xDA || o == 0xDB) && in.reg < 4) return {F_ARITH, 0};  // fcmov
        if (x87_writes_eflags(in)) return {0, F_ARITH};                                // fcomi / fucomi
        return {0, 0};
    case 0x98: return {0, 0};
    case 0x9B: return {0, 0};  // fwait
    // no flag effects
    case 0x88: case 0x89: case 0x8A: case 0x8B: case 0x8D: case 0xC6: case 0xC7: case 0x1B6: case 0x1B7: case 0x1BE:
    case 0x1BF: case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57: case 0x58:
    case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: case 0x68: case 0x6A: case 0x8F:
    case 0x90: case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: case 0x87: case 0x99:
    case 0xC2: case 0xC3: case 0xC9: case 0xE8: case 0xE9: case 0xEB: case 0xA0: case 0xA1: case 0xA2: case 0xA3:
    case 0x110: case 0x111: case 0x128: case 0x129: case 0x12B: case 0xA4: case 0xA5: case 0xAA: case 0xAB:
    case 0x158: case 0x159: case 0x15C: case 0x15E:
    case 0x16F: case 0x17F: case 0x170: case 0x161: case 0x162: case 0x169: case 0x16A:  // MMX (mmx_op)
    case 0x1E7: case 0x177: case 0x118:  // movntq, emms, prefetch
        return {0, 0};
    default:
        if (o >= 0xB0 && o <= 0xBF) return {0, 0};
        return {F_ARITH, 0};  // unknown: assume it reads everything, writes nothing
    }
}

inline bool is_control_flow(const Insn &in)
{
    const unsigned o = in.op;
    if ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F) || (o >= 0xE0 && o <= 0xE3)) return true;
    switch (o) {
    case 0xE8: case 0xE9: case 0xEA: case 0xEB: case 0xC2: case 0xC3: case 0xCA: case 0xCB: case 0xCC: case 0xCD:
    case 0xCE: case 0xCF: case 0x9A: case 0xF4: case 0x10B: case 0x1A2: case 0x130: case 0x132:
        return true;  // + ud2, cpuid, wrmsr/rdmsr: end the block (rare, may stop the machine)
    case 0xFF: return in.reg >= 2 && in.reg <= 5;
    default: return false;
    }
}


// ================================================================ compiler
struct Compiler {
    Jit &j;
    Cpu &c;
    Jit::Block *b;
    struct Item {
        Insn in;
        uint32_t eip, next;
        uint32_t live_after;  // flags read later (block end: all)
        bool followed;        // a jmp rel the block continues through (no code: decoding went on at the target)
        bool side;            // H1: a jcc the block continues through in one direction; side_target: the other one (a side exit)
        uint32_t side_target;
    };
    std::vector<Item> items;
    uint32_t loaded = 0, dirty = 0;
    enum { F_UNKNOWN, F_EFLAGS, F_REC } fstate = F_UNKNOWN;
    uint32_t fkind = 0;
    uint32_t cur_k = 0;
    bool store_in_insn = false;
    uint32_t ram_bits = 26;

    // a pending flag record (pend / fkind / pend_a / pend_b / pend_r / pend_undo), as stubs and slow paths save it
    struct PendRec {
        bool on;
        uint32_t kind;
        u32 a, b, r;
        int32_t undo;
    };
    struct Stub {
        enum Kind { FAULT_PRE, FAULT_INTERP, DYN_EXIT_INTERP, INVAL_NEXT, BUDGET, SIDE } kind;  // SIDE: a side jcc's exit (eip: its target)
        uint32_t *br;
        uint32_t k, dirty, eip;
        PendRec pr = {};  // a flag record still in registers at the branch (plain stores keep it: store_flags)
    };
    std::vector<Stub> stubs;

    Compiler(Jit &jj, Cpu &cc, Jit::Block *bb) : j(jj), c(cc), b(bb) {}

    // The x86 registers live in r14-r21 the whole time generated code runs: the entry trampoline loads them, the
    // exit trampoline stores them. Cpu::r is only synced around interpreter calls (sync / reload).
    static u32 HR(unsigned i) { return RG0 + i; }
    u32 get(unsigned i) { return HR(i); }
    void sync() { for (unsigned i = 0; i < 8; i++) ppc_stw(HR(i), RCPU, OFF_R + 4 * i); }
    void reload()
    {
        for (unsigned i = 0; i < 8; i++) ppc_lwz(HR(i), RCPU, OFF_R + 4 * i);
        guard_reg = -1;
    }
    // Hoisted base check: cr2.lt says "guard_reg +- 32 KB is plain RAM" (checked once, kept while the register
    // is unchanged; cr2 survives helper calls). [ebp/esp + disp] accesses then skip their per-access check.
    int guard_reg = -1;
    bool ea_hoist = false;  // the last ea() into T0 was [guard-able base + small disp]
    unsigned ea_base = 0;
    void guard_kill(unsigned r) { if ((int)r == guard_reg) guard_reg = -1; }
    bool hoist_ok(u32 a)
    {
        if ((a != T0 && a != HR(ea_base)) || !ea_hoist || j.ram_guest_ != 0 || j.excl_pages_ || seg_window()) return false;
        if (guard_reg != (int)ea_base) {
            ppc_addi(R12, HR(ea_base), (u32)-32768);
            ppc_addis(R0, 0, (j.ram_size_ - 65536) >> 16);
            ppc_cmpl(2, R12, R0, 0);
            guard_reg = (int)ea_base;
        }
        return true;
    }
    void mov_reg(unsigned d, unsigned s)
    {
        u32 sr = get(s);
        mr(def(d), sr);
    }
    u32 def(unsigned i)  // the caller writes the full register
    {
        guard_kill(i);
        loaded |= 1u << i;
        dirty |= 1u << i;
        return HR(i);
    }
    // H1: the last two items are FNSTSW AX and TEST AH, imm8 (or SAHF): a jcc now reads the x87 compare's result
    bool cmp_idiom() const
    {
        const size_t n = items.size();
        if (n < 2 || items[n - 1].followed || items[n - 2].followed) return false;
        const Insn &f = items[n - 2].in, &t = items[n - 1].in;
        if (!(f.op == 0xDF && f.mod == 3 && f.reg == 4 && f.rm == 0)) return false;
        return (t.op == 0xF6 && t.mod == 3 && t.reg == 0 && t.rm == 4) || t.op == 0x9E;
    }
    bool probe_on = false;  // H1: the final jcc counts its directions (Jit::Block::probe)
    void side_exit(const Item &it);  // H1: a side jcc (comp_emit.cpp)
    void probe_path(unsigned d, uint32_t target);  // H1: count direction d (0 taken, 1 not), at the count leave for a recompile
    void flush_regs(uint32_t) {}  // registers stay in r14-r21 (see sync)
    void flush() { dirty = 0; }

    // 8-bit registers: AL CL DL BL AH CH DH BH
    void get8(unsigned n, u32 dst)
    {
        if (n < 4) rlwinm(dst, get(n), 0, 24, 31);
        else rlwinm(dst, get(n - 4), 24, 24, 31);
    }
    void set8(unsigned n, u32 src)
    {
        if (n < 4) { get(n); ppc_rlwimix(HR(n), src, 0, 24, 31, 0); dirty |= 1u << n; }
        else { get(n - 4); ppc_rlwimix(HR(n - 4), src, 8, 16, 23, 0); dirty |= 1u << (n - 4); }
    }

    // ---- stubs (emitted after the block body)
    PendRec pend_snap() const { return {pend, fkind, pend_a, pend_b, pend_r, pend_undo}; }
    void stub(Stub::Kind k, uint32_t *br, uint32_t eip) { stubs.push_back({k, br, cur_k, dirty, eip, pend_snap()}); }
    // store_flags: a plain store (mov m, r / mov m, imm / push) keeps the pending record: its registers leave T0 / T1
    // (the store's address and value) for a free temporary; false: no room, flush as before
    static bool plain_store(const Insn &in)
    {
        const unsigned o = in.op;
        if ((o == 0x88 || o == 0x89) && in.mod != 3) return true;
        if ((o == 0xC6 || o == 0xC7) && in.mod != 3 && in.reg == 0) return true;
        return in.opsize == 4 && ((o >= 0x50 && o <= 0x57) || o == 0x68 || o == 0x6A);
    }
    bool keep_rec_across_store()
    {
        if (!pend) return true;
        u32 *regs[3] = {&pend_a, &pend_b, &pend_r};
        for (u32 *p : regs) {
            if (*p != T0 && *p != T1) continue;
            if (pend_undo && p != &pend_r) continue;  // a / b are rebuilt from r
            u32 to = 0;
            for (u32 t = T2; t <= T4 && !to; t++)
                if (t != pend_a && t != pend_b && t != pend_r) to = t;
            if (!to) return false;
            const u32 from = *p;
            mr(to, from);
            for (u32 *q : regs) if (*q == from) *q = to;
        }
        return true;
    }
    bool pend_keep = false;  // this item keeps the pending record (emit_item neither flushes nor drops it)
    // inval_move: a store that is its instruction's only store and last effect leaves from its slow path when it
    // invalidated this block (no `bne cr7` after the instruction on the hot path)
    unsigned item_stores = 0;
    uint32_t *last_store_end = nullptr;
    size_t last_store_def = 0;
    void check_fault()
    {
        ppc_lbz(R0, RCPU, OFF_FAULT);
        ppc_cmpi(0, R0, 0, 0);
        stub(Stub::FAULT_PRE, bc_fwd(BO_FALSE, CR_EQ), items[cur_k].eip);
    }

    // ---- effective address (32-bit addressing) into T0
    // the address of a mov operand: [reg] (no displacement or segment) is the register itself; esp / ebp
    // bases keep the copy in T0 (the hoisted guard needs it there)
    // spin_detect candidates: only register loads, compares / tests and branches (no stores, calls or arithmetic on
    // registers), with a branch back to at most 128 bytes before the block (a poll loop such as Halo's tick wait)
    bool poll_block() const
    {
        bool back = false;
        for (const Item &it : items) {
            const Insn &in = it.in;
            const unsigned o = in.op;
            const bool jcc = (o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F);
            bool ok = jcc || o == 0xEB || o == 0xE9 || o == 0x8A || o == 0x8B || o == 0xA0 || o == 0xA1 ||
                      (o >= 0x38 && o <= 0x3D) || o == 0x84 || o == 0x85 || o == 0xA8 || o == 0xA9 ||
                      (o >= 0xB0 && o <= 0xBF) || o == 0x90 || o == 0x1B6 || o == 0x1B7 ||
                      ((o == 0x80 || o == 0x81 || o == 0x83) && in.reg == 7) || ((o == 0xF6 || o == 0xF7) && in.reg == 0);
            if (!ok) return false;
            if (jcc || o == 0xEB || o == 0xE9) {
                const uint32_t t = it.next + (in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm);
                if (t <= it.eip && t + 128 >= b->eip) back = true;
            }
        }
        return back;
    }
    u32 ea_addr(const Insn &in)
    {
        if (in.base >= 0 && in.base != 4 && in.base != 5 && in.index < 0 && in.disp == 0 && in.seg == SEG_NONE) {
            ea_hoist = false;  // [reg]: no hoisted guard (the general guard lost, see olive-dead-ends.md)
            ea_base = (unsigned)in.base;
            return get(in.base);
        }
        ea(in);
        return T0;
    }
    void ea(const Insn &in, u32 dst = T0)
    {
        mf_count(4);
        bool have = false;
        ea_hoist = false;
        if (in.base >= 0 && in.index >= 0) {
            u32 bs = get(in.base), ix = get(in.index);
            if (in.scale == 1) ppc_addx(dst, bs, ix, 0, 0);
            else {
                unsigned s = in.scale == 2 ? 1 : in.scale == 4 ? 2 : 3;
                rlwinm(dst, ix, s, 0, 31 - s);
                ppc_addx(dst, dst, bs, 0, 0);
            }
            have = true;
        } else if (in.base >= 0) {
            u32 bs = get(in.base);
            if (in.disp) addi32(dst, bs, in.disp);
            else mr(dst, bs);
            ea_hoist = dst == T0 && (in.base == 4 || in.base == 5) && in.seg == SEG_NONE &&
                       in.disp >= -32768 && in.disp <= 32752;
            ea_base = (unsigned)in.base;
            if (in.seg != SEG_NONE) { ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg); ppc_addx(dst, dst, R0, 0, 0); }
            return;
        } else if (in.index >= 0) {
            unsigned s = in.scale == 1 ? 0 : in.scale == 2 ? 1 : in.scale == 4 ? 2 : 3;
            rlwinm(dst, get(in.index), s, 0, 31 - s);
            have = true;
        }
        if (have) addi32(dst, dst, in.disp);
        else li32(dst, (uint32_t)in.disp);
        if (in.seg != SEG_NONE) {  // only FS/GS have a base on the Xbox; others are checked to be 0 at entry
            ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg);
            ppc_addx(dst, dst, R0, 0, 0);
        }
    }

    // ---- guest memory: load n bytes at address `a` into `d`
    // R12 = a - ram_guest; CR0.eq = 1 when [a, a+n) is fast RAM (bit 0 ignored: the 0x80000000 mirror)
    // With a redirected window (Jit::exclude_window with the image's RAM offset): R12 = the RAM offset of a, the
    // image's pages included (a + delta inside the window, branch-free), so the callers take R12 (ram_reg).
    void ram_offset(u32 a)
    {
        const u32 me = 31 - ram_bits;
        if (j.excl_redirect_) {
            const u32 t = a == R11 ? R12 : R11;
            ppc_addis(t, a, (u32)(-(int32_t)(j.excl_lo_ >> 16)) & 0xFFFF);
            rlwinm(t, t, 20, 12, 31);                      // page index from the window start
            ppc_addi(t, t, (u32)-(int32_t)j.excl_pages_);  // negative inside
            ppc_srawix(t, t, 31, 0);                       // -1 inside, 0 outside
            ppc_addis(R0, 0, (j.excl_delta_ >> 16) & 0xFFFF);
            ppc_andx(t, t, R0, 0);
            ppc_addx(R12, a, t, 0, 0);
            ppc_rlwinmx(R0, R12, 0, 1, me, 1);
            return;
        }
        u32 src = a;
        if (j.excl_pages_) {  // the XBE's own pages live elsewhere (Machine xbe_remap): cr6.lt = inside them
            ppc_addis(R0, a, (u32)(-(int32_t)(j.excl_lo_ >> 16)) & 0xFFFF);
            rlwinm(R0, R0, 20, 12, 31);
            ppc_cmpli(6, R0, j.excl_pages_, 0);
        }
        if (j.ram_guest_) { ppc_addis(R12, a, (u32)(-(int32_t)(j.ram_guest_ >> 16)) & 0xFFFF); src = R12; }
        ppc_rlwinmx(R0, src, 0, j.views_ ? 0 : 1, me, 1);  // views: the mirror is the physical view (cold_fast)
        if (j.excl_pages_) ppc_crandc(2, 2, 24);  // cr0.eq (fast RAM) and not cr6.lt
    }
    // the register holding the address to mask into a RAM offset after ram_offset(a)
    u32 ram_reg(u32 a) const { return (j.ram_guest_ || j.excl_redirect_) ? R12 : a; }
    // slow paths are emitted after the block body (the fast path falls through); each runs with the compile
    // state of its instruction (for fault stubs) and branches back
    struct Deferred {
        uint32_t *br, *back;
        uint32_t k, dirty;
        int kind;  // 0 load, 1 store
        unsigned n;
        bool sign;
        u32 a, v;
        uint32_t *br2 = nullptr;  // a second branch to the same slow path (stores: not RAM / code on the page)
        uint32_t *site = nullptr;  // fastmem: the access that faults into this slow path (Jit::fault_stub)
        bool inval_exit = false;   // inval_move: leave to the next instruction when the helper invalidated
        bool bare = false;         // W5: a fastmem store without the page check (code protection)
        PendRec pr = {};           // the pending flag record at the access (its stubs save it)
    };
    std::vector<Deferred> deferred;
    // x87 slow paths (helper, then the interpreter) of inline x87 forms, also after the block body: the fast path
    // falls through, the cold code branches back
    struct X87Cold {
        std::vector<uint32_t *> slow;
        uint32_t *back;
        uint32_t k, dirty;
        Item it;
    };
    std::vector<X87Cold> x87_cold;
    void x87_slow(const Item &it);
    void emit_x87_cold()
    {
        for (const X87Cold &xc : x87_cold) {
            for (uint32_t *p : xc.slow) bind(p);
            cur_k = xc.k;
            dirty = xc.dirty;
            x87_slow(xc.it);
            b_to(xc.back);
        }
        emit_x87_runs_cold();
    }
    // ---- x87 runs (x87_run): consecutive x87 instructions with the register stack as doubles in f1-f8.
    // Slots are relative to TOP at the start of the run. f0, f9, f10 temporaries; f11 / f12 the last rounded value
    // and its exact error (C1); f13 the sum of |errors| (PE); f14-f18 constants (g_x87k).
    struct X87Model {
        uint8_t state[8] = {};  // 0 untouched (in memory), 1 value in fpr[], 2 empty, 3 empty with its old value in fpr[]
        // (a pop leaves the register's contents: FSAVE / FXSAVE see them)
        uint8_t fpr[8] = {};
        unsigned vt = 0;        // virtual TOP
        uint32_t pool = 0;      // bit n: fN in use (f1-f8, or f19-f26 in a block run)
        uint8_t base = 1;       // the first value FPR: 1 (plain runs, volatile) or 19 (block runs, callee-saved)
        uint8_t need_full = 0, need_empty = 0, load = 0;
        bool c1_pair = false, has_mem = false, mem_ss = false, any = false;
        bool cc_set = false;    // a compare ran: C3 C2 C0 are in the context slot (CTX_X87 + 100)
        bool rc_dep = false;    // a form whose result depends on the rounding control / precision (arithmetic, m32 stores,
                                // fist, fild m64): the entry needs the standard control word; else masked exceptions do
        uint32_t fop = 0, fip = 0;
        // lean block runs (x87_lean, comp_x87.cpp): each value FPR's range, nonzero values only (a value may always be
        // zero): 2^lo <= |v| <= 2^hi, v a multiple of 2^q. Default: any normal double (a preloaded register)
        int16_t lo[8] = {-1022, -1022, -1022, -1022, -1022, -1022, -1022, -1022};
        int16_t hi[8] = {1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024};
        int16_t q[8] = {-1074, -1074, -1074, -1074, -1074, -1074, -1074, -1074};
        uint8_t c1v = 0;        // lean: the FPR holding the C1 value (0: fval()); kept allocated while it is
        unsigned slot(unsigned i) const { return (vt + i) & 7; }
        int alloc()
        {
            for (unsigned n = base; n < base + 8u; n++)
                if (!((pool >> n) & 1) && !(c1_pair && n == c1v)) { pool |= 1u << n; return (int)n; }
            return -1;
        }
        u32 c1val() const { return c1v ? c1v : fval(); }
        void release(unsigned n) { pool &= ~(1u << n); }
        bool block() const { return base != 1; }
        // the run's status registers: the inexact sum (PE), the last rounded value and its error (C1). Plain runs keep
        // them in f13 / f11 / f12; block runs in callee-saved f27 / f28 / f29 (helper calls in integer code keep them)
        u32 fsum() const { return block() ? 27 : 13; }
        u32 fval() const { return block() ? 28 : 11; }
        u32 ferr() const { return block() ? 29 : 12; }
    };
    struct X87Bail {  // a guard of instruction idx failed: commit the state before it, then the chain from idx
        X87Model m;
        size_t idx;
        std::vector<uint32_t *> br;
        std::vector<uint32_t *> sites;  // fastmem accesses of the instruction: a fault resumes in this bail
    };
    struct X87Small {  // |result| below the range limit: allowed only for an exact zero
        uint32_t *br, *back;
        int kind;      // 0 add (v == 0), 1 mul (v == 0 and a or b zero), 2 store m32 (source == 0), 3 int bits R9 == 0, 4 m64 bits,
                       // 5 div (v == 0 and a == 0), 6 sqrt of +-0 (v = a, error 0)
        u32 v, a, b;
        size_t bail;   // index into bails
    };
    struct X87RunCold {
        size_t k0, n;
        uint32_t dirty;
        uint32_t *back;  // after the run (hot path)
        std::vector<X87Bail> bails;
        std::vector<X87Small> smalls;
        std::vector<uint32_t *> to_chain0;  // prologue refused
        bool block = false;                 // a block run: bails and refusals leave the block after the instruction
        std::vector<uint32_t> dirty_at;     // block runs: the dirty registers before each item
    };
    std::vector<X87RunCold> x87_runs_cold;
    // why the last x87_run stopped where it did (profile report): the stopping item and the candidate length
    enum { X87W_BLOCKEND, X87W_FOLLOWED, X87W_NONX87, X87W_FORM, X87W_MODEL, X87W_N };
    uint8_t run_why = 0, run_end_sub = 0, run_cand = 0;
    uint16_t run_end_op = 0;
    size_t x87_run(size_t k0);
    int x87_run_step(const Item &it, X87Model &m, X87RunCold *rc, size_t idx);
    void x87_run_commit(const X87Model &m, bool bail);
    void x87_run_enter_inline(const X87Model &m, std::vector<uint32_t *> &refuse);
    void x87_run_commit_inline(const X87Model &m);
    bool x87_inline() const { return j.x87_inline_run && !j.count_forms; }  // the C helpers keep the run statistics
    void emit_x87_runs_cold();
    // ---- block runs (comp_x87_block.cpp): an x87 run that also holds integer instructions. Interface to the rest of
    // the compiler:
    //  - x87_block_run(k0): called by the main loop at an x87 item instead of x87_run; returns the items it compiled
    //    (0: none); x87_block_n is how many of them were x87 instructions (the rest went through emit_item);
    //  - emit_item(it): the main loop's code for one ordinary item (flags record, emit / fallback, store-to-code exit);
    //  - x87_snap_at[k] / x87_snaps: the x87 model live at item k inside a block run; emit_stubs commits it before any
    //    exit an item there takes (faults, interpreter exits, a store that dropped the block), so the guest FPU is
    //    current on every way out;
    //  - emit_x87_block_cold(rc): bails / refusals of a block run: commit, the one instruction through x87_slow, then
    //    leave the block at the next instruction (no copy of the block's code)
    size_t x87_block_run(size_t k0);
    bool x87_block_int_ok(const Item &it) const;
    void emit_item(const Item &it);
    void emit_x87_block_cold(X87RunCold &rc);
    void x87_block_exit_after(size_t k, uint32_t dirty_k);
    void x87_note_fdp(const X87Model &m);  // the memory operand's address (T0) for fdp: T4 or the context slot
    size_t x87_block_n = 0;
    // lean block runs: per run item, 1 = a load under a hoisted base check, 2 = also the first of its group (emits the
    // check of [base + x87_hlo, + x87_hspan) for the group); x87_lean_plan fills them
    std::vector<uint8_t> x87_hoist;
    std::vector<int32_t> x87_hlo;
    std::vector<uint32_t> x87_hspan;
    // IR4 step 0 counters (jitprof only): a run's start / commit, an emitted reader of Cpu.fpu
    void x87_sync_emit();  // IR4 slice 1a: the live copy folded back before a generated reader of Cpu.fpu.st
    void x87ch_start(uint32_t words);
    void x87ch_commit(uint32_t words);
    void x87ch_count(unsigned i);
    void x87ch_break_emit(int kind);
    bool x87ch_on() const { return j.profile || j.x87flow; }  // the chain counters (jitprof) or x87flow
    // x87flow (x87_flow.h): a new start / commit site (0: table full), its counters emitted (R0 / R11 / R12, cr0)
    uint32_t x87f_site(bool start);
    void x87f_start(uint32_t sid);
    void x87f_commit(uint32_t cid);
    // after a run's code: its commit site (facts, counters, the live flag) and the start site's facts (sid 0: a side exit)
    void x87f_run_done(uint32_t sid, const X87Model &m, size_t k0, size_t n, unsigned nx, unsigned maxfpr, bool block);
    // x87ceil: the items from `from` to the block's end hold no Cpu.fpu reader and the block ends in a static exit
    bool x87_tail_static(size_t from) const;
    bool ceil_commit_ = false;  // the next inline commit is a ceiling commit (x87ceil)
    void x87_lean_plan(size_t k0, size_t n);
    std::vector<int> x87_snap_at;
    std::vector<X87Model> x87_snaps;
    // segment-override accesses: the second window (Jit::set_seg_window), else the usual path. R12 = offset.
    bool seg_window() const { return j.seg_host_ && cur_seg_override; }
    bool cur_seg_override = false;
    void seg_offset(u32 a)
    {
        const u32 bits = (u32)__builtin_ctz(j.seg_size_);
        ppc_addis(R12, a, (u32)(-(int32_t)(j.seg_guest_ >> 16)) & 0xFFFF);
        ppc_rlwinmx(R0, R12, 0, 0, 31 - bits, 1);  // within the window: high bits 0
    }
    // fastmem (olive A): plain guest RAM addressing through the window (RRAM = window base): the address masked to the
    // window, no range check; anything not mapped (MMIO, open bus) faults into the access's slow path (Jit::fault_stub)
    bool fastmem_on() const { return j.fastmem() && !j.excl_pages_ && j.ram_guest_ == 0; }
    // the fastmem window offset of guest address a (H1 window views: bit 31 -> 0x08000000, the physical view)
    void fm_addr(u32 d, u32 a)
    {
        rlwinm(d, a, 0, 4, 31);
        if (j.views_) ppc_rlwimix(d, a, 28, 4, 4, 0);
    }
    // R0 = the store page table index of window offset R12 (views: by window page; else the RAM page of the low 26 bits)
    void fm_page() { rlwinm(R0, R12, 20, j.views_ ? 16 : 18, 31); }
    void mf_count(int f) { if (b->mf[f] < 0xFFFF) b->mf[f]++; }
    void load(unsigned n, u32 a, u32 d, bool sign = false)
    {
        if (hoist_ok(a)) {
            mf_count(1);  // a = base + disp, inside RAM by the guard: it is the RAM offset
            uint32_t *slow = bc_fwd(BO_FALSE, 4 * 2 + CR_LT);
            if (n == 4) ppc_lwbrx(d, RRAM, a);
            else if (n == 2) { ppc_lhbrx(d, RRAM, a); if (sign) ppc_extshx(d, d, 0); }
            else { ppc_lbzx(d, RRAM, a); if (sign) ppc_extsbx(d, d, 0); }
            deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
            return;
        }
        if (seg_window()) {
            mf_count(2);
            seg_offset(a);
            uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
            li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
            if (n == 4) ppc_lwbrx(d, R11, R12);
            else if (n == 2) { ppc_lhbrx(d, R11, R12); if (sign) ppc_extshx(d, d, 0); }
            else { ppc_lbzx(d, R11, R12); if (sign) ppc_extsbx(d, d, 0); }
            deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
            return;
        }
        if (fastmem_on()) {
            mf_count(0);
            fm_addr(R12, a);  // the window offset (the 0x80000000 mirror and the HLE pool fold in)
            uint32_t *site = here();
            if (n == 4) ppc_lwbrx(d, RRAM, R12);
            else if (n == 2) { ppc_lhbrx(d, RRAM, R12); if (sign) ppc_extshx(d, d, 0); }
            else { ppc_lbzx(d, RRAM, R12); if (sign) ppc_extsbx(d, d, 0); }
            deferred.push_back({nullptr, here(), cur_k, dirty, 0, n, sign, a, d});
            deferred.back().site = site;
            return;
        }
        const u32 me = 31 - ram_bits;
        mf_count(3);
        ram_offset(a);
        uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
        rlwinm(R12, ram_reg(a), 0, me + 1, 31);
        if (n == 4) ppc_lwbrx(d, RRAM, R12);
        else if (n == 2) { ppc_lhbrx(d, RRAM, R12); if (sign) ppc_extshx(d, d, 0); }
        else { ppc_lbzx(d, RRAM, R12); if (sign) ppc_extsbx(d, d, 0); }
        deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
    }
    // the slow path's inline cases before the C helper (Jit::cold_inline): RAM through the 0x80000000 mirror or
    // reached through a guard that failed (MvC2: ~35k stores a 5 s each at 0x83e5..0x83ec), and the HLE window at
    // 0x8F000000 (kernel pool, KPCR: MvC2 ~185k stores a 5 s). Stores still go to C on a page with JIT code
    void cold_fast(const Deferred &df)
    {
        std::vector<uint32_t *> to_c;
        if (j.ram_guest_ == 0 && !j.excl_pages_) {
            const u32 me = 31 - ram_bits;
            if (j.views_) {  // H1: the window offset in either view; cr0.eq: inside a RAM view (below RAM size, view bit aside)
                fm_addr(R12, df.a);
                ppc_rlwinmx(R0, R12, 0, 5, me, 1);  // bits 0-3 are 0; bit 4 picks the view
            } else {
                rlwinm(R12, df.a, 0, 1, 31);           // without the mirror bit
                ppc_rlwinmx(R0, R12, 0, 0, me, 1);     // cr0.eq: inside RAM
            }
            uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
            if (df.kind == 0) {
                if (df.n == 4) ppc_lwbrx(df.v, RRAM, R12);
                else if (df.n == 2) { ppc_lhbrx(df.v, RRAM, R12); if (df.sign) ppc_extshx(df.v, df.v, 0); }
                else { ppc_lbzx(df.v, RRAM, R12); if (df.sign) ppc_extsbx(df.v, df.v, 0); }
            } else {
                rlwinm(R0, R12, 20, j.views_ ? 16 : 12, 31);  // RAM page (views: window page)
                ppc_lbzx(R0, RPAGES, R0);
                ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page
                to_c.push_back(bc_fwd(BO_FALSE, 4 * 7 + CR_EQ));
                heap_shift();
                if (df.n == 4) ppc_stwbrx(df.v, RRAM, R12);
                else if (df.n == 2) ppc_sthbrx(df.v, RRAM, R12);
                else ppc_stbx(df.v, RRAM, R12);
            }
            b_to(df.back);
            bind(no);
        }
        if (j.seg_host_) {
            seg_offset(df.a);
            uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
            li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
            if (df.kind == 0) {
                if (df.n == 4) ppc_lwbrx(df.v, R11, R12);
                else if (df.n == 2) { ppc_lhbrx(df.v, R11, R12); if (df.sign) ppc_extshx(df.v, df.v, 0); }
                else { ppc_lbzx(df.v, R11, R12); if (df.sign) ppc_extsbx(df.v, df.v, 0); }
            } else {
                if (df.n == 4) ppc_stwbrx(df.v, R11, R12);
                else if (df.n == 2) ppc_sthbrx(df.v, R11, R12);
                else ppc_stbx(df.v, R11, R12);
                ppc_cmp(7, R0, R0, 0);  // cr7.eq = 1: no JIT code in this window
            }
            b_to(df.back);
            bind(no);
        }
        for (uint32_t *p : to_c) bind(p);
    }
    void emit_deferred()
    {
        for (const Deferred &df : deferred) {
            if (df.br) bind(df.br);
            if (df.br2) bind(df.br2);
            if (df.bare) { emit_bare_paths(df); continue; }
            if (df.site) j.fault_sites_[(uint32_t)(uintptr_t)df.site] = (uint32_t)(uintptr_t)here();  // where a fault resumes
            cur_k = df.k;
            dirty = df.dirty;
            pend = df.pr.on, fkind = df.pr.kind, pend_a = df.pr.a, pend_b = df.pr.b, pend_r = df.pr.r, pend_undo = df.pr.undo;
            if (j.cold_inline) cold_fast(df);  // mirror RAM and the HLE window without the C call
            if (df.kind == 0) {
                mr(R4, df.a);
                li(R5, (int32_t)df.n);
                mr(R3, RCPU);
                call((const void *)h_read);
                check_fault();  // before the destination is written: it may be a cached guest register
                if (df.n == 2 && df.sign) ppc_extshx(df.v, R3, 0);
                else if (df.n == 1 && df.sign) ppc_extsbx(df.v, R3, 0);
                else mr(df.v, R3);
            } else {
                mr(R4, df.a);
                mr(R5, df.v);
                li(R6, (int32_t)df.n);
                li32(R7, (uint32_t)(uintptr_t)b);
                mr(R3, RCPU);
                call((const void *)h_write);
                check_fault();
                if (df.inval_exit) {
                    ppc_cmpi(0, R3, 0, 0);
                    stub(Stub::INVAL_NEXT, bc_fwd(BO_FALSE, CR_EQ), items[df.k].next);
                } else {
                    ppc_cmpi(7, R3, 0, 0);
                }
            }
            b_to(df.back);
        }
        pend = false;
    }
    // W5: a bare store's cold code. checked: the copy a faulted site is patched to (the page check, then the store
    // through the heap mapping: its granule may be read-only in the window); slow: h_write; fault: where the site's
    // fault resumes (h_write_patch: patch the site to `checked`, then h_write)
    void store_call(const Deferred &df, bool patch_args, const uint32_t *checked)
    {
        mr(R4, df.a);
        mr(R5, df.v);
        li(R6, (int32_t)df.n);
        li32(R7, (uint32_t)(uintptr_t)b);
        if (patch_args) {
            li32(R8, (uint32_t)(uintptr_t)df.site);
            li32(R9, (uint32_t)(uintptr_t)checked);
            li32(R10, items[df.k].eip);
        }
        mr(R3, RCPU);
        call(patch_args ? (const void *)h_write_patch : (const void *)h_write);
        check_fault();
        if (df.inval_exit) {
            ppc_cmpi(0, R3, 0, 0);
            stub(Stub::INVAL_NEXT, bc_fwd(BO_FALSE, CR_EQ), items[df.k].next);
        } else {
            ppc_cmpi(7, R3, 0, 0);
        }
        b_to(df.back);
    }
    void emit_bare_paths(const Deferred &df)
    {
        cur_k = df.k;
        dirty = df.dirty;
        pend = df.pr.on, fkind = df.pr.kind, pend_a = df.pr.a, pend_b = df.pr.b, pend_r = df.pr.r, pend_undo = df.pr.undo;
        const uint32_t *checked = here();
        ppc_rlwinmx(R0, R12, 0, 0, 31 - ram_bits, 1);  // cr0.eq: the window offset is inside RAM
        uint32_t *s1 = bc_fwd(BO_FALSE, CR_EQ);
        rlwinm(R0, R12, 20, 12, 31);  // RAM page
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code / watch on the page
        uint32_t *s2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
        heap_shift();
        if (df.n == 4) ppc_stwbrx(df.v, RRAM, R12);
        else if (df.n == 2) ppc_sthbrx(df.v, RRAM, R12);
        else ppc_stbx(df.v, RRAM, R12);
        b_to(df.back);
        bind(s1), bind(s2);
        if (j.cold_inline) cold_fast(df);  // mirror RAM / the HLE window
        store_call(df, false, nullptr);
        j.fault_sites_[(uint32_t)(uintptr_t)df.site] = (uint32_t)(uintptr_t)here();
        store_call(df, true, checked);
    }
    // store n bytes of `v` at `a`; sets cr7.eq = 0 when the running block was overwritten
    void store(unsigned n, u32 a, u32 v)
    {
        const size_t d0 = deferred.size();
        store_access(n, a, v);
        if (b->nst < 0xFFFF) b->nst++;
        for (size_t i = d0; i < deferred.size(); i++) deferred[i].pr = pend_snap();
        item_stores++, last_store_end = here(), last_store_def = deferred.size() - 1;
    }
    void store_access(unsigned n, u32 a, u32 v)
    {
        const bool bare = fastmem_on() && j.code_protect() && !j.store_patched(items[cur_k].eip);
        if (bare) {  // W5: code protection: mask, cr7.eq = 1 (dropped again when the store ends the instruction), store
            mf_count(0);
            rlwinm(R12, a, 0, 4, 31);
            ppc_cmpl(7, R12, R12, 0);
            uint32_t *site = here();
            if (n == 4) ppc_stwbrx(v, RRAM, R12);
            else if (n == 2) ppc_sthbrx(v, RRAM, R12);
            else ppc_stbx(v, RRAM, R12);
            deferred.push_back({nullptr, here(), cur_k, dirty, 1, n, false, a, v});
            deferred.back().site = site;
            deferred.back().bare = true;
            store_in_insn = true;
            return;
        }
        if (fastmem_on() && j.code_protect()) {  // W5: a site that faulted once: checked, through the heap mapping
            mf_count(0);
            rlwinm(R12, a, 0, 4, 31);
            ppc_rlwinmx(R0, R12, 0, 0, 31 - ram_bits, 1);  // cr0.eq: inside RAM
            uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
            rlwinm(R0, R12, 20, 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(7, R0, 0, 0);
            uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
            heap_shift();
            if (n == 4) ppc_stwbrx(v, RRAM, R12);
            else if (n == 2) ppc_sthbrx(v, RRAM, R12);
            else ppc_stbx(v, RRAM, R12);
            deferred.push_back({slow, here(), cur_k, dirty, 1, n, false, a, v, slow2});
            store_in_insn = true;
            return;
        }
        if (hoist_ok(a)) {
            mf_count(1);
            uint32_t *slow = bc_fwd(BO_FALSE, 4 * 2 + CR_LT);
            rlwinm(R0, a, 20, 12, 31);  // RAM page
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(7, R0, 0, 0);
            uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
            if (n == 4) ppc_stwbrx(v, RRAM, a);
            else if (n == 2) ppc_sthbrx(v, RRAM, a);
            else ppc_stbx(v, RRAM, a);
            uint32_t *back = here();
            deferred.push_back({slow, back, cur_k, dirty, 1, n, false, a, v, slow2});
            store_in_insn = true;
            return;
        }
        if (seg_window()) {
            mf_count(2);
            seg_offset(a);
            uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
            li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
            if (n == 4) ppc_stwbrx(v, R11, R12);
            else if (n == 2) ppc_sthbrx(v, R11, R12);
            else ppc_stbx(v, R11, R12);
            ppc_cmp(7, R0, R0, 0);  // cr7.eq = 1: no JIT code in this window
            deferred.push_back({slow, here(), cur_k, dirty, 1, n, false, a, v});
            store_in_insn = true;
            return;
        }
        if (fastmem_on()) {
            mf_count(0);
            fm_addr(R12, a);
            fm_page();  // the page of the low 26 bits (other window parts: a RAM page's entry, at worst a slow store)
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page
            uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
            uint32_t *site = here();
            if (n == 4) ppc_stwbrx(v, RRAM, R12);
            else if (n == 2) ppc_sthbrx(v, RRAM, R12);
            else ppc_stbx(v, RRAM, R12);
            deferred.push_back({nullptr, here(), cur_k, dirty, 1, n, false, a, v, slow2});
            deferred.back().site = site;
            store_in_insn = true;
            return;
        }
        const u32 me = 31 - ram_bits;
        mf_count(3);
        ram_offset(a);
        uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
        rlwinm(R12, ram_reg(a), 0, me + 1, 31);
        rlwinm(R0, R12, 20, 12, 31);  // RAM page
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page (and nothing invalidated)
        uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
        if (n == 4) ppc_stwbrx(v, RRAM, R12);
        else if (n == 2) ppc_sthbrx(v, RRAM, R12);
        else ppc_stbx(v, RRAM, R12);
        uint32_t *back = here();
        deferred.push_back({slow, back, cur_k, dirty, 1, n, false, a, v, slow2});
        store_in_insn = true;
    }

    // ---- lazy flag record
    bool flags_live(uint32_t writes) const { return (items[cur_k].live_after & writes) != 0; }
    // The record of the last flag producer. It may stay in registers (pend) when its operands are temporaries:
    // the next instruction, if it is a jcc or a register setcc/cmov, reads them there; everything else stores it
    // first (flush_rec), and block ends store it only when a successor may read the flags (live_out).
    bool pend = false;
    u32 pend_a = 0, pend_b = 0, pend_r = 0;
    int pend_undo = 0;  // nonzero: an inc / dec record held as its result register only (a = r + pend_undo, b = 1)
    uint32_t live_out = F_ARITH;
    static bool is_temp(u32 r) { return r >= T0 && r <= T4; }
    void store_rec(uint32_t kind, u32 a, u32 bv, u32 r)
    {
        li(R0, (int32_t)kind);
        ppc_stw(R0, RCPU, OFF_LFK);
        if (pend && pend_undo) {  // rebuild a and b from the result (only R0: flushes happen between instructions)
            ppc_addi(R0, r, (u32)pend_undo);
            ppc_stw(R0, RCPU, OFF_LFA);
            li(R0, 1);
            ppc_stw(R0, RCPU, OFF_LFB);
            ppc_stw(r, RCPU, OFF_LFR);
            return;
        }
        ppc_stw(a, RCPU, OFF_LFA);
        ppc_stw(bv, RCPU, OFF_LFB);
        ppc_stw(r, RCPU, OFF_LFR);
    }
    void record(uint32_t kind, u32 a, u32 bv, u32 r, bool eager = false)
    {
        pend = false;
        pend_undo = 0;
        if (eager || store_in_insn || !is_temp(a) || !is_temp(bv) || !is_temp(r)) store_rec(kind, a, bv, r);
        else { pend = true; pend_a = a; pend_b = bv; pend_r = r; }
        fstate = F_REC;
        fkind = kind;
    }
    void store_pend(const PendRec &p)  // a stub's saved pending record into Cpu::lf_* (fstate as at the branch)
    {
        const bool p0 = pend;
        const int32_t u0 = pend_undo;
        pend = true, pend_undo = p.undo;
        store_rec(p.kind, p.a, p.b, p.r);
        pend = p0, pend_undo = u0;
    }
    void flush_rec()
    {
        if (!pend) return;
        store_rec(fkind, pend_a, pend_b, pend_r);
        pend = false;
    }
    // mul / imul: CF and OF are set from the product and SF / ZF / AF / PF are undefined, so the previous flags are
    // dead: drop the record (no materialize) and make EFLAGS authoritative; the caller then writes CF / OF into it.
    // jitprof: these call_materialize calls were 99.9 % of all in Halo's Bink video (~0.6 M a 5 s, ~14 % of core 1)
    void flags_for_cf_of()
    {
        if (fstate == F_EFLAGS) return;
        if (!j.mul_flags) { call_materialize(); return; }
        pend = false;
        li(R0, 0);
        ppc_stw(R0, RCPU, OFF_LFK);  // no record: EFLAGS holds the flags (the arithmetic ones stale = undefined)
        fstate = F_EFLAGS;
    }
    void drop_rec()  // nobody reads these flags
    {
        if (!pend) return;
        pend = false;
        fstate = F_UNKNOWN;  // memory holds an older record
    }
    // CF (0/1) into d when the record's kind is known only at run time (an earlier block's; fstate F_UNKNOWN): the
    // same formulas as get_cf, picked by Cpu.lf_kind: subtract a < b, add r < a, logic 0, inc / dec / no record the
    // EFLAGS bit; other kinds (shifts, adc / sbb records ...) through the materializer. Scratch r3 r4 r6 r7; d last.
    // Halo's Bink video: an h_materialize at such block starts was ~14 % of core 1 (marker nocfruntime: off)
    void cf_runtime(u32 d)
    {
        ppc_lwz(R6, RCPU, OFF_LFK);
        rlwinm(R7, R6, 30, 2, 31);  // the record's operation (kind >> 2)
        ppc_cmpi(1, R7, LF_SUB, 0);
        uint32_t *not_sub = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
        ppc_lwz(R3, RCPU, OFF_LFA);
        ppc_lwz(R4, RCPU, OFF_LFB);
        ppc_cmpl(0, R3, R4, 0);  // a < b
        uint32_t *have_cr = b_fwd();
        bind(not_sub);
        ppc_cmpi(1, R7, LF_ADD, 0);
        uint32_t *not_add = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
        ppc_lwz(R3, RCPU, OFF_LFA);
        ppc_lwz(R4, RCPU, OFF_LFR);
        ppc_cmpl(0, R4, R3, 0);  // r < a
        uint32_t *have_cr2 = b_fwd();
        bind(not_add);
        ppc_cmpi(1, R7, LF_LOGIC, 0);
        uint32_t *not_logic = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
        li(d, 0);
        uint32_t *done_logic = b_fwd();
        bind(not_logic);
        ppc_cmpi(1, R7, LF_INC, 0);
        uint32_t *is_eflags = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
        ppc_cmpi(1, R7, LF_DEC, 0);
        uint32_t *is_eflags2 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
        ppc_cmpi(1, R7, LF_NONE, 0);
        uint32_t *is_eflags3 = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
        if (j.profile) flagprof_emit(0, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 17);
        mr(R3, RCPU);
        call((const void *)h_materialize);
        bind(is_eflags), bind(is_eflags2), bind(is_eflags3);
        ppc_lwz(d, RCPU, OFF_EFLAGS);
        rlwinm(d, d, 0, 31, 31);
        uint32_t *done_eflags = b_fwd();
        bind(have_cr), bind(have_cr2);
        ppc_mfcr(d);
        rlwinm(d, d, 1, 31, 31);  // CR0.LT
        bind(done_logic), bind(done_eflags);
    }
    // EFLAGS.CF (0/1) into d
    void get_cf(u32 d)
    {
        flush_rec();
        if (fstate == F_REC) {
            const unsigned op = fkind >> 2;
            if (op == LF_SUB || op == LF_ADD) {
                ppc_lwz(R3, RCPU, OFF_LFA);
                if (op == LF_SUB) { ppc_lwz(R4, RCPU, OFF_LFB); ppc_cmpl(0, R3, R4, 0); }  // a < b
                else { ppc_lwz(R4, RCPU, OFF_LFR); ppc_cmpl(0, R4, R3, 0); }              // r < a
                ppc_mfcr(d);
                rlwinm(d, d, 1, 31, 31);  // CR0.LT
                return;
            }
            if (op == LF_LOGIC) { li(d, 0); return; }
            if (op != LF_INC && op != LF_DEC) call_materialize();
        } else if (fstate == F_UNKNOWN && j.cf_runtime) {
            cf_runtime(d);
            return;
        } else if (fstate != F_EFLAGS) {
            call_materialize();
        }
        ppc_lwz(d, RCPU, OFF_EFLAGS);
        rlwinm(d, d, 0, 31, 31);
    }
    void flagprof_emit(unsigned table, unsigned idx)  // jitprof: g_flagprof[table][idx]++ (r0 / r11: around a call)
    {
        li32(R11, (uint32_t)(uintptr_t)&g_flagprof[table][idx]);
        ppc_lwz(R0, R11, 0);
        ppc_addic(R0, R0, 1, 0);
        ppc_stw(R0, R11, 0);
    }
    unsigned flagprof_kind() const { return fstate == F_REC ? (fkind >> 2) & 15 : fstate == F_EFLAGS ? 16 : 17; }
    void call_materialize()
    {
        if (j.profile) flagprof_emit(0, items[cur_k].in.op & 0x1FF), flagprof_emit(3, flagprof_kind());
        flush_rec();
        mr(R3, RCPU);
        call((const void *)h_materialize);
        fstate = F_EFLAGS;
    }

    // ---- conditions: emit a test, return {bo, bi} that branches when condition cc holds (cr0), or a constant
    struct Cond {
        bool constant, value;
        u32 bo, bi;
    };
    Cond cond(unsigned cc)
    {
        const bool inv = cc & 1;
        auto mk = [&](u32 bit, bool when_set) {  // branch if (bit set) == when_set, adjusted for inversion
            bool set = when_set != inv;
            return Cond{false, false, set ? BO_TRUE : BO_FALSE, bit};
        };
        auto k = [&](bool v) { return Cond{true, v != inv, 0, 0}; };
        const unsigned base = cc >> 1;
        if (fstate == F_REC) {
            const unsigned op = fkind >> 2, size = 1u << (fkind & 3);
            auto ld = [&](u32 d, uint32_t off, bool sx) {
                if (pend && pend_undo && off == OFF_LFA) ppc_addi(d, pend_r, (u32)pend_undo);
                else if (pend && pend_undo && off == OFF_LFB) li(d, 1);
                else if (pend) mr(d, off == OFF_LFA ? pend_a : off == OFF_LFB ? pend_b : pend_r);
                else ppc_lwz(d, RCPU, off);
                if (sx && size == 1) ppc_extsbx(d, d, 0);
                if (sx && size == 2) ppc_extshx(d, d, 0);
            };
            if (base == 5 && j.cond_inline) {  // PF: even parity of the result's low byte (every kind; jp / jnp)
                ld(R5, OFF_LFR, false);
                rlwinm(R5, R5, 0, 24, 31);
                rlwinm(R6, R5, 28, 28, 31);  // the high nibble
                ppc_xorx(R5, R5, R6, 0);
                rlwinm(R5, R5, 0, 28, 31);   // the low byte's parity folded into a nibble
                li(R6, 0x6996);              // bit n: the parity of nibble n (odd)
                ppc_srwx(R6, R6, R5, 0);
                ppc_andi(R6, R6, 1);         // cr0.eq: even parity = PF set
                return mk(CR_EQ, true);
            }
            // 16-bit records too (cond_inline): their a / b / r are zero-extended 16-bit values (get16, 16-bit loads,
            // masked immediates and results), ld sign-extends them for the signed conditions
            if (size != 2 || j.cond_inline) {
                if (base == 2 || base == 4) {  // ZF / SF from the result
                    ld(R5, OFF_LFR, true);
                    ppc_cmpi(0, R5, 0, 0);
                    return base == 2 ? mk(CR_EQ, true) : mk(CR_LT, true);
                }
                if (op == LF_SUB) {
                    switch (base) {
                    case 1: ld(R3, OFF_LFA, false); ld(R4, OFF_LFB, false); ppc_cmpl(0, R3, R4, 0); return mk(CR_LT, true);
                    case 3: ld(R3, OFF_LFA, false); ld(R4, OFF_LFB, false); ppc_cmpl(0, R3, R4, 0); return mk(CR_GT, false);
                    case 6: ld(R3, OFF_LFA, true); ld(R4, OFF_LFB, true); ppc_cmp(0, R3, R4, 0); return mk(CR_LT, true);
                    case 7: ld(R3, OFF_LFA, true); ld(R4, OFF_LFB, true); ppc_cmp(0, R3, R4, 0); return mk(CR_GT, false);
                    default: break;
                    }
                } else if (op == LF_LOGIC) {
                    switch (base) {
                    case 0: return k(false);  // OF = 0
                    case 1: return k(false);  // CF = 0
                    case 3: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_EQ, true);
                    case 6: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_LT, true);
                    case 7: ld(R5, OFF_LFR, true); ppc_cmpi(0, R5, 0, 0); return mk(CR_GT, false);
                    default: break;
                    }
                } else if (op == LF_ADD && base == 1) {
                    ld(R3, OFF_LFA, false);
                    ld(R5, OFF_LFR, false);
                    ppc_cmpl(0, R5, R3, 0);
                    return mk(CR_LT, true);
                }
            }
        }
        // flags from an earlier block (fstate unknown): at run time, a 32-bit cmp / sub or test / logic record is
        // evaluated from its operands like the F_REC cases above, anything else through EFLAGS (h_cond). Every path
        // leaves cr0.eq = !condition, the helper's sense. (Halo: jl / jg / jb chains after a cmp)
        if (fstate == F_UNKNOWN && j.cond_from_record) {
            // plan: kind of compare (0 unsigned a:b, 1 signed a:b, 2 result:0 signed, 3 constant false), the cr0 bit
            // and whether the condition is that bit set (before the cc's inversion)
            struct Plan { int how; u32 bit; bool when_set; };
            auto sub_plan = [&](Plan &p) {
                switch (base) {
                case 1: p = {0, CR_LT, true}; return true;   // B
                case 2: p = {0, CR_EQ, true}; return true;   // Z
                case 3: p = {0, CR_GT, false}; return true;  // BE
                case 4: p = {2, CR_LT, true}; return true;   // S
                case 6: p = {1, CR_LT, true}; return true;   // L
                case 7: p = {1, CR_GT, false}; return true;  // LE
                default: return false;
                }
            };
            auto logic_plan = [&](Plan &p) {
                switch (base) {
                case 0: case 1: p = {3, 0, false}; return true;  // O, B: OF = CF = 0
                case 2: case 3: p = {2, CR_EQ, true}; return true;  // Z, BE (= ZF)
                case 4: case 6: p = {2, CR_LT, true}; return true;  // S, L (= SF)
                case 7: p = {2, CR_GT, false}; return true;         // LE (= ZF or SF)
                default: return false;
                }
            };
            auto emit_plan = [&](const Plan &p) {
                if (p.how == 3) {  // condition = inv
                    if (inv) ppc_crxor(2, 2, 2);  // true: eq = 0
                    else ppc_cmp(0, R6, R6, 0);   // false: eq = 1
                    return;
                }
                if (p.how == 2) {
                    ppc_lwz(R5, RCPU, OFF_LFR);
                    ppc_cmpi(0, R5, 0, 0);
                } else {
                    ppc_lwz(R3, RCPU, OFF_LFA);
                    ppc_lwz(R4, RCPU, OFF_LFB);
                    if (p.how == 0) ppc_cmpl(0, R3, R4, 0);
                    else ppc_cmp(0, R3, R4, 0);
                }
                const bool set = p.when_set != inv;  // condition = (bit == set)
                if (set) ppc_crnor(2, p.bit, p.bit);  // eq = !bit
                else ppc_cror(2, p.bit, p.bit);       // eq = bit
            };
            Plan ps, pl;
            const bool has_sub = sub_plan(ps), has_logic = logic_plan(pl);
            if (has_sub || has_logic) {
                std::vector<uint32_t *> done;
                ppc_lwz(R6, RCPU, OFF_LFK);
                if (has_sub) {
                    ppc_cmpi(1, R6, (LF_SUB << 2) | 2, 0);
                    uint32_t *other = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                    emit_plan(ps);
                    done.push_back(b_fwd());
                    bind(other);
                }
                if (has_logic) {
                    ppc_cmpi(1, R6, (LF_LOGIC << 2) | 2, 0);
                    uint32_t *other = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                    emit_plan(pl);
                    done.push_back(b_fwd());
                    bind(other);
                }
                if (j.profile) flagprof_emit(1, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 32 + flagprof_kind());
                mr(R3, RCPU);
                li(R4, (int32_t)cc);
                call((const void *)h_cond);
                ppc_cmpi(0, R3, 0, 0);
                for (uint32_t *p : done) bind(p);
                return Cond{false, false, BO_FALSE, CR_EQ};  // fstate stays unknown: the record may still be there
            }
        }
        // generic: through EFLAGS
        if (j.profile) flagprof_emit(1, items[cur_k].in.op & 0x1FF), flagprof_emit(3, 32 + flagprof_kind());
        flush_rec();
        mr(R3, RCPU);
        li(R4, (int32_t)cc);
        call((const void *)h_cond);
        ppc_cmpi(0, R3, 0, 0);
        fstate = F_EFLAGS;
        return Cond{false, false, BO_FALSE, CR_EQ};
    }

    // ---- exits
    void static_exit(uint32_t target)
    {
        Jit::Block::Exit &e = b->exits[b->nexits++];
        e.owner = b;
        e.target = target;
        e.slot = b_fwd();
        e.stub = here();
        patch(e.slot, e.stub);
        li32(R0, target);
        ppc_stw(R0, RCPU, OFF_EIP);
        li32(R4, (uint32_t)(uintptr_t)&e);
        ppc_stw(R4, RCTX, CTX_LAST);
        li(R3, EXIT_DISPATCH);
        b_to(j.exit_);
    }
    void dynamic_exit_reg(u32 eipreg)  // eip in a register: look the block up inline, else the dispatcher
    {
        if (j.x87flow) {  // x87flow: a live x87 state crosses a dynamic edge (bit 31 of the live flag)
            uint32_t *p = g_emit;
            ppc_bx(0, 0, 1);
            patch(p, j.x87f_stub_[2]);
        }
        ppc_stw(eipreg, RCPU, OFF_EIP);
        rlwinm(R3, eipreg, 20, 12, 31);
        ppc_xorx(R3, R3, eipreg, 0);
        if (j.fast_mask == 16383) rlwinm(R3, R3, 2, 16, 29);  // (eip ^ eip >> 12) & 16383, times 4
        else rlwinm(R3, R3, 2, 18, 29);                       // & 4095 (marker nolookup2)
        li32(R4, (uint32_t)(uintptr_t)j.fast_);
        ppc_lwzx(R4, R4, R3);
        ppc_cmpi(0, R4, 0, 0);
        uint32_t *miss1 = bc_fwd(BO_TRUE, CR_EQ);
        ppc_lwz(R5, R4, BLOCK_EIP);
        ppc_cmpl(0, R5, eipreg, 0);
        uint32_t *miss2 = bc_fwd(BO_FALSE, CR_EQ);
        ppc_lwz(R12, R4, BLOCK_CODE);
        mtctr(R12);
        bctr();
        bind(miss1);
        bind(miss2);
        li(R3, EXIT_DISPATCH);
        b_to(j.exit_);
    }

    // ---- instruction emitters; return false to fall back to the interpreter
    bool emit(const Item &it);
    bool alu(unsigned op, unsigned size, const Insn &in, int form, uint32_t imm);
    void fallback(const Item &it);
    void string_op(const Item &it);
    void interp_call(const Item &it);
    bool sse_move(const Item &it);
    bool sse_arith(const Item &it);
    bool x87(const Item &it);
    void x87_inline_m64(const Item &it, std::vector<uint32_t *> &slow);
    void x87_pointers(const Item &it);
    void x87_inline_reg(const Item &it, std::vector<uint32_t *> &slow);
    void x87_inline_m32(const Item &it, std::vector<uint32_t *> &slow);
    void x87_inline_arith(const Item &it, std::vector<uint32_t *> &slow);
    // the F80 at base+off as double bits in hi/lo, for |x| in [2^-450, 2^450] or +-0 (else slow); uses R0, R9-R11
    void f80_bits(u32 base, uint32_t off, u32 hi, u32 lo, std::vector<uint32_t *> &slow)
    {
        ppc_lwz(R10, base, off);
        ppc_lwz(R11, base, off + 4);
        ppc_lhz(R9, base, off + 8);
        rlwinm(hi, R9, 0, 17, 31);
        ppc_cmpi(0, hi, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        ppc_cmpi(0, R10, 0, 0);
        slow.push_back(bc_fwd(BO_FALSE, CR_LT));  // unnormal
        ppc_andi(R0, R11, 0x7FF);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // more than 53 bits
        ppc_addi(hi, hi, (u32)-(15360 + 573));
        ppc_cmpli(0, hi, 900, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_GT));  // outside the window
        ppc_addi(hi, hi, 573);  // double exponent
        rlwinm(lo, R11, 21, 11, 31);
        ppc_rlwimix(lo, R10, 21, 0, 10, 0);
        rlwinm(R0, R10, 21, 12, 31);
        ppc_rlwimix(R0, hi, 20, 1, 11, 0);
        ppc_rlwimix(R0, R9, 16, 0, 0, 0);
        mr(hi, R0);
        uint32_t *done = b_fwd();
        bind(zero);
        ppc_orx(R0, R10, R11, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        rlwinm(hi, R9, 16, 0, 0);
        li(lo, 0);
        bind(done);
    }
    // double bits (exponent field in `e`): within the window or zero, else slow
    void dbits_window(u32 hi, u32 lo, u32 e, std::vector<uint32_t *> &slow)
    {
        rlwinm(e, hi, 12, 21, 31);
        ppc_cmpi(0, e, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        ppc_addi(e, e, (u32)-573);
        ppc_cmpli(0, e, 900, 0);
        slow.push_back(bc_fwd(BO_TRUE, CR_GT));
        uint32_t *done = b_fwd();
        bind(zero);
        rlwinm(R0, hi, 0, 12, 31);
        ppc_orx(R0, R0, lo, 1);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));  // denormal
        bind(done);
    }
    // R12 = &st(phys slot (top + i) & 7) relative to RCPU + OFF_FST; R5 = empty mask; checks the slot's tag
    void x87_slot(u32 top, unsigned i, u32 dst, bool want_full, std::vector<uint32_t *> &slow)
    {
        ppc_addi(R6, top, i);
        rlwinm(R6, R6, 0, 29, 31);
        ppc_srwx(R0, R5, R6, 0);
        ppc_andi(R0, R0, 1);  // 1 = empty
        slow.push_back(bc_fwd(want_full ? BO_FALSE : BO_TRUE, CR_EQ));
        rlwinm(dst, R6, 4, 24, 27);
        ppc_addx(dst, dst, RCPU, 0, 0);
    }
    void clear_c1()
    {
        ppc_lhz(R3, RCPU, OFF_FSW);
        rlwinm(R3, R3, 0, 23, 21);
        ppc_sth(R3, RCPU, OFF_FSW);
    }
    bool sse_shuffle(const Item &it);
    bool sse_minmax_cmp(const Item &it);
    bool mmx_op(const Item &it);
    void api_skip_check();  // T3a (Jit::api_skip): a repeated D3D state call returns at its entry (compile.cpp)
    bool mmx_ext(const Item &it);
    // 16-bit registers
    void get16(unsigned n, u32 dst) { rlwinm(dst, get(n), 0, 16, 31); }
    void set16(unsigned n, u32 src) { get(n); guard_kill(n); ppc_rlwimix(HR(n), src, 0, 16, 31, 0); dirty |= 1u << n; }
    // R12 = RAM offset of [a, a+len): branch slot taken when it is not plain fast RAM (or, for stores, holds code)
    // W5: with code protection, a checked store's RAM offset in R12 is moved from the window onto the heap mapping
    // (RRAM + R12 then reaches the same bytes writably: the granule may be read-only in the window). One addis: the
    // heap buffer is 128 KB-aligned, the window 256 MB-aligned
    void heap_shift()
    {
        if (j.code_protect()) ppc_addis(R12, R12, (u32)((((uintptr_t)j.ram_ - (uintptr_t)j.rram_) >> 16) & 0xFFFF));
    }
    void fast_range(u32 a, unsigned len, bool for_store, std::vector<uint32_t *> &slow)
    {
        const u32 me = 31 - ram_bits;
        if (len > 1) {
            ppc_addi(R11, a, len - 1);
            ram_offset(R11);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            if (for_store) {
                rlwinm(R0, ram_reg(R11), 0, me + 1, 31);
                rlwinm(R0, R0, 20, 12, 31);
                ppc_lbzx(R0, RPAGES, R0);
                ppc_cmpi(0, R0, 0, 0);
                slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            }
        }
        ram_offset(a);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        rlwinm(R12, ram_reg(a), 0, me + 1, 31);
        if (for_store) {
            rlwinm(R0, R12, 20, 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            heap_shift();
        }
    }
    void emit_stubs();
    bool compile();
};

bool emit_branch(Compiler &cp, const Compiler::Item &it);

}  // namespace jit
}  // namespace x86
