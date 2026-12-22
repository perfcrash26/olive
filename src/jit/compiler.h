// The tier-1 compiler: one x86 basic block (or superblock) at a time, decoded into Items and emitted straight to
// PowerPC (no IR). This header is its state and its interface by job; the bodies are in
//   compile.cpp        Tier1::compile (the tier seam, jit/tier.h) and compile(): decode, flag liveness, prologue,
//                      body, stubs
//   comp_emit.cpp      emit(): the per-instruction dispatch, the integer families, the block-end branch (emit_branch)
//   comp_alu.cpp       ALU forms, string ops, interpreter fallbacks
//   comp_sse.cpp       SSE
//   comp_mmx.cpp       MMX
//   x87/*.cpp          x87 inline forms, runs (run_step.cpp: one instruction of a run) and block runs
//   emit_mem.h         effective addresses, loads, stores and their slow paths (inline)
//   emit_flags.h       the lazy flag record and conditions (inline)
//   emit_exits.h       static and dynamic exits (inline)
// Generated code follows the ABI in jit/abi.h.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <map>
#include <set>
#include <vector>

#include "cpu/x86_decode.h"
#include "jit/abi.h"
#include "jit/block.h"
#include "jit/jit.h"
#include "jit/ppc_asm.h"
#include "jit/x86_facts.h"
#include "jit/x87/model.h"

namespace x86 {
namespace jit {

// a function unit being compiled (funit/unit.cpp): one Compiler per basic block, all into one Block's code; a static
// exit to another basic block of the unit becomes a direct branch to it
struct UnitCtx {
    uint32_t bb_end = 0;                                // the basic block being compiled ends here
    std::map<uint32_t, uint32_t> end_of;                // basic block start -> end
    std::map<uint32_t, uint32_t *> label;               // compiled basic blocks: their code
    std::map<uint32_t, std::vector<uint32_t *>> fwd;    // branches to basic blocks not compiled yet
    std::set<uint32_t> ret_sites;                       // basic blocks after a call: entered by its return (aliases)
};

struct Compiler {
    Jit &j;
    Cpu &c;
    Jit::Block *b;
    UnitCtx *unit = nullptr;   // a function unit's basic block (b->eip is its start, b->ninsn its length while compiling)
    bool unit_first = true;    // the unit's entry block (the whole prologue; later blocks only charge the budget)
    uint32_t insn_base = 0;    // this compile's first instruction in b->insns
    uint32_t *w_start = nullptr;  // this compile's first code word
    void unit_branch(uint32_t target);
    void fu_left();
    uint32_t unit_flush_words = 0;  // funit 3a: flag-record stores at this basic block's end
    // one decoded guest instruction of the block
    struct Item {
        Insn in;
        uint32_t eip, next;
        uint32_t live_after;  // flags read later (block end: all)
        bool followed;        // a jmp rel the block continues through (no code: decoding went on at the target)
        bool side;            // H1: a jcc the block continues through in one direction; side_target: the other one (a side exit)
        uint32_t side_target;
    };
    std::vector<Item> items;
    uint32_t dirty = 0;
    enum { F_UNKNOWN, F_EFLAGS, F_REC } fstate = F_UNKNOWN;  // where the flags are: unknown (an earlier block's), EFLAGS, the record
    uint32_t fkind = 0;    // the record's kind (LF_* << 2 | size)
    uint32_t cur_k = 0;    // the item being compiled
    bool store_in_insn = false;
    uint32_t ram_bits = 26;

    // a pending flag record (pend / fkind / pend_a / pend_b / pend_r / pend_undo), as stubs and slow paths save it
    struct PendRec {
        bool on;
        uint32_t kind;
        u32 a, b, r;
        int32_t undo;
    };
    // the ways out of the block's body other than its final branch, emitted after it (emit_stubs)
    struct Stub {
        enum Kind { FAULT_PRE, FAULT_INTERP, DYN_EXIT_INTERP, INVAL_NEXT, BUDGET, SIDE, HOT } kind;  // HOT: funit entry count reached  // SIDE: a side jcc's exit (eip: its target)
        uint32_t *br;
        uint32_t k, dirty, eip;
        PendRec pr = {};  // a flag record still in registers at the branch (plain stores keep it)
    };
    std::vector<Stub> stubs;

    Compiler(Jit &jj, Cpu &cc, Jit::Block *bb) : j(jj), c(cc), b(bb) {}

    // ---- top level (compile.cpp)
    bool compile();
    // compile's steps (compile.cpp)
    bool decode_block();
    void block_live_out();
    void flag_liveness();
    void emit_prologue();
    bool emit_body();
    void settle_rec(const Item &it, bool last);
    void settle_rec_(const Item &it, bool last);
    bool x87_run_at(const Item &it);
    bool poll_block() const;          // a busy-wait candidate (spin_detect)
    void api_term(const ApiSkipTerm &t);  // INPUTS_SAME derived input into T0 (compile.cpp)
    void api_memo_capture();              // INPUTS_SAME memo: the check at the return site
    void api_copy_clear();                // INPUTS_SAME clear_at: drop a copy at another routine's entry
    void api_skip_check();            // T3a (Jit::api_skip): a repeated library state call returns at its entry
    void emit_item(const Item &it);   // one ordinary item: its code or the interpreter, the store-to-code exit
    void emit_stubs();

    // ---- guest registers
    // The x86 registers live in r14-r21 the whole time generated code runs: the entry trampoline loads them, the
    // exit trampoline stores them. Cpu::r is only synced around interpreter calls (sync / reload).
    static u32 HR(unsigned i) { return RG0 + i; }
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
    bool hoist_ok(u32 a);
    void mov_reg(unsigned d, unsigned s)
    {
        u32 sr = HR(s);
        mr(def(d), sr);
    }
    u32 def(unsigned i)  // the caller writes the full register
    {
        guard_kill(i);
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
    void flush() { dirty = 0; }

    // 8-bit registers: AL CL DL BL AH CH DH BH
    void get8(unsigned n, u32 dst)
    {
        if (n < 4) rlwinm(dst, HR(n), 0, 24, 31);
        else rlwinm(dst, HR(n - 4), 24, 24, 31);
    }
    void set8(unsigned n, u32 src)
    {
        if (n < 4) { ppc_rlwimix(HR(n), src, 0, 24, 31, 0); dirty |= 1u << n; }
        else { ppc_rlwimix(HR(n - 4), src, 8, 16, 23, 0); dirty |= 1u << (n - 4); }
    }
    // 16-bit registers
    void get16(unsigned n, u32 dst) { rlwinm(dst, HR(n), 0, 16, 31); }
    void set16(unsigned n, u32 src) { guard_kill(n); ppc_rlwimix(HR(n), src, 0, 16, 31, 0); dirty |= 1u << n; }

    // ---- stubs (emitted after the block body)
    PendRec pend_snap() const { return {pend, fkind, pend_a, pend_b, pend_r, pend_undo}; }
    void stub(Stub::Kind k, uint32_t *br, uint32_t eip) { stubs.push_back({k, br, cur_k, dirty, eip, pend_snap()}); }
    // a plain store (mov m, r / mov m, imm / push) keeps the pending record: its registers leave T0 / T1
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
    // a store that is its instruction's only store and last effect leaves from its slow path when it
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

    // ---- guest memory (emit_mem.h)
    // the address of a mov operand: [reg] (no displacement or segment) is the register itself; esp / ebp
    // bases keep the copy in T0 (the hoisted guard needs it there)
    u32 ea_addr(const Insn &in);
    void ea(const Insn &in, u32 dst = T0);  // the effective address (32-bit addressing) into dst
    void ram_offset(u32 a);
    // the register holding the address to mask into a RAM offset after ram_offset(a)
    u32 ram_reg(u32 a) const { return (j.ram_guest_ || j.excl_redirect_) ? R12 : a; }
    void load(unsigned n, u32 a, u32 d, bool sign = false);  // n bytes at address a into d
    void store(unsigned n, u32 a, u32 v);  // n bytes of v at a; cr7.eq = 0 when the running block was overwritten
    void store_access(unsigned n, u32 a, u32 v);
    // R12 = RAM offset of [a, a+len): branch slot taken when it is not plain fast RAM (or, for stores, holds code)
    void fast_range(u32 a, unsigned len, bool for_store, std::vector<uint32_t *> &slow);
    // W5: with code protection, a checked store's RAM offset in R12 is moved from the window onto the heap mapping
    // (RRAM + R12 then reaches the same bytes writably: the granule may be read-only in the window). One addis: the
    // heap buffer is 128 KB-aligned, the window 256 MB-aligned
    void heap_shift();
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
        bool inval_exit = false;   // leave to the next instruction when the helper invalidated (its only store)
        bool bare = false;         // W5: a fastmem store without the page check (code protection)
        bool direct = false;       // a bare store without the mask (Jit::fm_direct): R12 is not set
        PendRec pr = {};           // the pending flag record at the access (its stubs save it)
    };
    std::vector<Deferred> deferred;
    void cold_fast(const Deferred &df);
    void emit_deferred();
    void store_call(const Deferred &df, bool patch_args, const uint32_t *checked);
    void emit_bare_paths(const Deferred &df);

    // ---- x87 inline forms (x87/comp_inline.cpp)
    // x87 slow paths (helper, then the interpreter) of inline x87 forms, also after the block body: the fast path
    // falls through, the cold code branches back
    struct X87Cold {
        std::vector<uint32_t *> slow;
        uint32_t *back;
        uint32_t k, dirty;
        Item it;
    };
    std::vector<X87Cold> x87_cold;
    bool x87(const Item &it);
    bool x87_control(const Item &it);  // fnstcw / fldcw
    void x87_slow(const Item &it);
    void emit_x87_cold();
    void x87_pointers(const Item &it);
    void x87_inline_m64(const Item &it, std::vector<uint32_t *> &slow);
    void x87_inline_reg(const Item &it, std::vector<uint32_t *> &slow);
    void x87_inline_m32(const Item &it, std::vector<uint32_t *> &slow);
    void x87_inline_arith(const Item &it, std::vector<uint32_t *> &slow);
    // the F80 at base+off as double bits in hi/lo, for |x| in [2^-450, 2^450] or +-0 (else slow); uses R0, R9-R11
    void f80_bits(u32 base, uint32_t off, u32 hi, u32 lo, std::vector<uint32_t *> &slow);
    void dbits_window(u32 hi, u32 lo, u32 e, std::vector<uint32_t *> &slow);  // double bits within the window or zero
    // R12 = &st(phys slot (top + i) & 7) relative to RCPU + OFF_FST; R5 = empty mask; checks the slot's tag
    void x87_slot(u32 top, unsigned i, u32 dst, bool want_full, std::vector<uint32_t *> &slow);
    void clear_c1();

    // ---- x87 runs (x87/comp_run.cpp; the model in x87/model.h)
    std::vector<X87RunCold> x87_runs_cold;
    // why the last x87_block_run stopped where it did (profile report): the stopping item (X87W_*) and the candidate length
    uint8_t run_why = 0, run_end_sub = 0, run_cand = 0;
    uint16_t run_end_op = 0;
    int x87_run_step(const Item &it, X87Model &m, X87RunCold *rc, size_t idx);
    void x87_run_commit(const X87Model &m, bool bail);
    void x87_run_enter_inline(const X87Model &m, std::vector<uint32_t *> &refuse);
    void x87_run_commit_inline(const X87Model &m);
    bool x87_inline() const { return !j.count_forms; }  // the C helpers keep the run statistics
    void emit_x87_runs_cold();
    // ---- block runs (x87/comp_block.cpp): an x87 run that also holds integer instructions. Interface to the rest of
    // the compiler:
    //  - x87_block_run(k0): called by the main loop at an x87 item; returns the items it compiled
    //    (0: none); x87_block_n is how many of them were x87 instructions (the rest went through emit_item);
    //  - emit_item(it): the main loop's code for one ordinary item (flags record, emit / fallback, store-to-code exit);
    //  - x87_snap_at[k] / x87_snaps: the x87 model live at item k inside a block run; emit_stubs commits it before any
    //    exit an item there takes (faults, interpreter exits, a store that dropped the block), so the guest FPU is
    //    current on every way out;
    //  - emit_x87_block_cold(rc): bails / refusals of a block run: commit, the one instruction through x87_slow, then
    //    leave the block at the next instruction (no copy of the block's code)
    size_t x87_block_run(size_t k0);
    bool x87_block_int_ok(const Item &it) const;
    void emit_x87_block_cold(X87RunCold &rc);
    void x87_block_exit_after(size_t k);
    void x87_note_fdp(const X87Model &m);  // the memory operand's address (T0) for fdp: T4 or the context slot
    size_t x87_block_n = 0;
    // lean block runs: per run item, 1 = a load under a hoisted base check, 2 = also the first of its group (emits the
    // check of [base + x87_hlo, + x87_hspan) for the group); x87_lean_plan fills them
    std::vector<uint8_t> x87_hoist;
    std::vector<int32_t> x87_hlo;
    std::vector<uint32_t> x87_hspan;
    // IR4 step 0 counters (jitprof only): a run's start / commit, an emitted reader of Cpu.fpu
    void x87ch_start(uint32_t words);
    void x87ch_commit(uint32_t words);
    void x87ch_count(unsigned i);
    void x87ch_break_emit(int kind);
    bool x87ch_on() const { return j.profile; }  // the chain counters (jitprof)
    void x87_lean_plan(size_t k0, size_t n);
    std::vector<int> x87_snap_at;
    std::vector<X87Model> x87_snaps;

    // ---- segment window and fastmem (emit_mem.h)
    // segment-override accesses: the second window (Jit::set_seg_window), else the usual path. R12 = offset.
    bool seg_window() const { return j.seg_host_ && cur_seg_override; }
    bool cur_seg_override = false;
    void seg_offset(u32 a);
    // fastmem (olive A): plain guest RAM addressing through the window (RRAM = window base): the address masked to the
    // window, no range check; anything not mapped (MMIO, open bus) faults into the access's slow path (Jit::fault_stub)
    bool fastmem_on() const { return j.fastmem() && !j.excl_pages_ && j.ram_guest_ == 0; }
    void fm_addr(u32 d, u32 a);  // the fastmem window offset of guest address a
    // R0 = the store page table index of window offset R12 (views: by window page; else the RAM page of the low 26 bits)
    void fm_page(u32 ix = R12) { rlwinm(R0, ix, 20, j.views_ ? 16 : 18, 31); }
    // the register with the window index of guest address a: a itself (Jit::fm_direct), else R12 = its window offset
    u32 fm_index(u32 a)
    {
        if (j.direct(items[cur_k].eip)) return a;
        fm_addr(R12, a);
        return R12;
    }
    void direct_site(const uint32_t *site) { j.direct_sites_[(uint32_t)(uintptr_t)site] = {items[cur_k].eip, b, 0}; }
    // memory accesses compiled by path (Jit::Block::mf: fastmem, hoisted, segment, checked, ea())
    void mf_count(int f) { if (b->mf[f] < 0xFFFF) b->mf[f]++; }

    // ---- lazy flag record (emit_flags.h)
    bool flags_live(uint32_t writes) const { return (items[cur_k].live_after & writes) != 0; }
    // The record of the last flag producer. It may stay in registers (pend) when its operands are temporaries:
    // the next instruction, if it is a jcc or a register setcc/cmov, reads them there; everything else stores it
    // first (flush_rec), and block ends store it only when a successor may read the flags (live_out).
    bool pend = false;
    u32 pend_a = 0, pend_b = 0, pend_r = 0;
    int pend_undo = 0;  // nonzero: an inc / dec record held as its result register only (a = r + pend_undo, b = 1)
    uint32_t live_out = F_ARITH;
    static bool is_temp(u32 r) { return r >= T0 && r <= T4; }
    void store_rec(uint32_t kind, u32 a, u32 bv, u32 r);
    void record(uint32_t kind, u32 a, u32 bv, u32 r, bool eager = false);
    void store_pend(const PendRec &p);
    void flush_rec();
    void flags_for_cf_of();
    void drop_rec();
    void cf_runtime(u32 d);
    void get_cf(u32 d);
    void flagprof_emit(unsigned table, unsigned idx);
    unsigned flagprof_kind() const { return fstate == F_REC ? (fkind >> 2) & 15 : fstate == F_EFLAGS ? 16 : 17; }
    void call_materialize();
    // ---- conditions: emit a test, return {bo, bi} that branches when condition cc holds (cr0), or a constant
    struct Cond {
        bool constant, value;
        u32 bo, bi;
    };
    Cond cond(unsigned cc);

    // ---- exits (emit_exits.h)
    void static_exit(uint32_t target);
    void dynamic_exit_reg(u32 eipreg);

    // ---- instruction emitters; return false to fall back to the interpreter
    bool emit(const Item &it);  // the dispatch by opcode (comp_emit.cpp), and the integer families:
    bool emit_unary(const Item &it);
    bool emit_mov(const Item &it);
    bool emit_shift_double(const Item &it);
    bool emit_bitops(const Item &it);
    bool emit_incdec(const Item &it);
    bool emit_stack(const Item &it);
    bool emit_shift(const Item &it);
    bool emit_imul(const Item &it);
    bool emit_setcc(const Item &it);
    bool emit_cmov(const Item &it);
    bool alu(unsigned op, unsigned size, const Insn &in, int form, uint32_t imm);
    void fallback(const Item &it);
    void string_op(const Item &it);
    void interp_call(const Item &it);
    // SSE (comp_sse.cpp)
    bool sse(const Item &it);  // the dispatch
    struct SseHost;
    // MMX (comp_mmx.cpp)
    bool mmx(const Item &it);  // the dispatch
    bool mmx_op(const Item &it);
    bool mmx_ext(const Item &it);
    void mmx_shift_imm(const Insn &in);
    void mmx_binary(unsigned o);
    void mmx_lanes(unsigned o);
};

bool emit_branch(Compiler &cp, const Compiler::Item &it);

}  // namespace jit
}  // namespace x86
