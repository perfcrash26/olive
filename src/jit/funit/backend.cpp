// Tier-2 backend (design: scratch/olive-tier2-design.md, step 4): a promoted, flags-lowered unit (lower.h) to PowerPC
// code in one piece. The unit keeps tier 1's block contract at its edges (abi.h): guest registers in r14-r21, flags
// record and the rest in Cpu, exits through Block::exits / the fast_ probe / Jit::exit_.
//
// Values: I32 and F64 (a unit with V128 values or XMM locations is refused). Linear scan over the blocks in reverse
// postorder, one interval per value (from its definition to its last use or the end of the last block it is live out
// of), per class: I32 in r3-r9 and r22-r26 (r0, r10-r12 scratch), F64 in f1-f11 and f19-f29 (f0, f12, f13 scratch;
// f14-f18 are the x87 constants), spills in Jit::Ctx::spill / fspill. Constants are not allocated (materialized at
// their uses). An x87 slot's Get converts the F80 in Cpu to a double (a NaN when it is not one exactly: FOk fails),
// a Put converts back (the lift only puts normal doubles or zeros). A Get of a guest register lives in its home register (r14 + n) when no Put
// of that register and no Interp falls inside its interval. Calls (helpers, slow paths, the interpreter) save the
// live volatile registers around them.
//
// Guest instructions: each Mark's state map (promote) says what is not canonical at that instruction; a guard (Trap),
// a fault, the budget check at a block's start and a write to the unit's own code (cr7.eq = 0 after a slow store,
// checked at the next instruction) write the map back and leave.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "cpu/x86_lazyflags.h"
#include "jit/abi.h"
#include "jit/block.h"
#include "jit/helpers.h"
#include "jit/funit/ir.h"
#include "jit/funit/ir_interp.h"
#include "jit/x87/f80.h"
#include "jit/x87/fast.h"
#include "jit/ppc_asm.h"
#include "jit/sse_emit.h"
#include "jit/tier.h"
#include "jit/x86_facts.h"

namespace x86 {
namespace jit {

using funit::End;
using funit::Inst;
using funit::IrBlock;
using funit::IrFunc;
using funit::Op;
using funit::Ty;
using funit::Val;

// pure helpers the generated code calls (C ABI)
// (one Cpu for the lazy-flag fields only: materialize / eval_cc touch eflags and lf_*; constructing a whole Cpu per
// call was most of these helpers' cost. IR units run on the emulator thread only)
static Cpu &flag_cpu()
{
    static Cpu s;
    return s;
}
uint32_t h_ir_cond(uint32_t kind_cc, uint32_t a, uint32_t b, uint32_t r, uint32_t e)
{
    Cpu &s = flag_cpu();
    s.eflags = e & F_ARITH, s.lf_kind = kind_cc >> 4, s.lf_a = a, s.lf_b = b, s.lf_r = r;
    materialize(s);
    return eval_cc(s, kind_cc & 15) ? 1 : 0;
}
uint32_t h_ir_mat(uint32_t kind, uint32_t a, uint32_t b, uint32_t r, uint32_t e)
{
    Cpu &s = flag_cpu();
    s.eflags = e & F_ARITH, s.lf_kind = kind, s.lf_a = a, s.lf_b = b, s.lf_r = r;
    materialize(s);
    return s.eflags & F_ARITH;
}
uint32_t h_ir_div(uint32_t op, uint32_t hi, uint32_t lo, uint32_t d)
{
    const uint64_t n = (uint64_t)hi << 32 | lo;
    switch ((Op)op) {
    case Op::DivU: return d ? (uint32_t)(n / d) : 0;
    case Op::RemU: return d ? (uint32_t)(n % d) : 0;
    case Op::DivS: return d && !((int64_t)n == INT64_MIN && (int32_t)d == -1) ? (uint32_t)((int64_t)n / (int32_t)d) : 0;
    case Op::RemS: return d && !((int64_t)n == INT64_MIN && (int32_t)d == -1) ? (uint32_t)((int64_t)n % (int32_t)d) : 0;
    default: {  // DivSBad
        const int64_t dd = (int32_t)d;
        if (dd == 0 || ((int64_t)n == INT64_MIN && dd == -1)) return 1;
        const int64_t q = (int64_t)n / dd;
        return q > INT32_MAX || q < INT32_MIN;
    }
    }
}

uint32_t h_ir_fbad(uint32_t k, double a, double b, double r) { return funit::ir_fbad(k, a, b, r); }
double h_ir_ferrv(uint32_t k, double a, double b, double r) { double ref; return funit::ir_ferr_value(k, a, b, r, &ref); }
// op: the Op; a: F64; x, y: I32 operands
double h_ir_fop(uint32_t op, double a, uint32_t x, uint32_t y)
{
    switch ((Op)op) {
    case Op::FSqrt: {  // the C library's is ~4x slower
        double r;
        bool inexact, up;
        return g_x87_fast_sqrt && sqrt_exact(a, r, inexact, up) ? r : sqrt(a);
    }
    case Op::FRoundI: return funit::ir_fround(a, x);
    default: return (double)(int64_t)((uint64_t)x << 32 | y);  // FFromI64
    }
}
uint32_t h_ir_i64big(uint32_t hi, uint32_t lo)
{
    const int64_t x = (int64_t)((uint64_t)hi << 32 | lo);
    return x > (1ll << 53) || x < -(1ll << 53);
}
uint32_t h_ir_fint(uint32_t op, double a, double b, uint32_t aux)
{
    if ((op & 0xFF) == (uint32_t)Op::FRangeBad) aux = op >> 8, op &= 0xFF;
    switch ((Op)op) {
    case Op::FToI32: return (uint32_t)(int32_t)a;
    case Op::FToI64Hi: return (uint32_t)((uint64_t)(int64_t)a >> 32);
    case Op::FToI64Lo: return (uint32_t)(uint64_t)(int64_t)a;
    case Op::FRangeBad:
        return aux == 4 ? !(a >= -2147483648.0 && a <= 2147483647.0) : aux == 2 ? !(a > -32768.5 && a < 32767.5) : !(a > -9.2e18 && a < 9.2e18);
    default: {  // F32StBad: a, its single's bits in aux
        const unsigned e = (aux >> 23) & 0xFF;
        return e == 0xFF || (e == 0 && (aux & 0x7FFFFF)) || (e == 0 && (dbits(a) << 1) != 0);
    }
    }
}

namespace {

constexpr u32 S0 = 10, S1 = 11, S2 = 12;  // scratch (operand fetches)
constexpr int SPILL = 100;                // locations >= SPILL: Ctx::spill[loc - SPILL]
constexpr u32 CR7_EQ = 4 * 7 + CR_EQ, CR1_EQ = 4 * 1 + CR_EQ;
const u32 POOL[] = {3, 4, 5, 6, 7, 8, 9, 22, 23, 24, 25, 26};
// OLIVE_FUNIT_STRESS (host testing, with OLIVE_JIT_CHECK): 1 a pool of 3 registers per class, 2 every load and store
// through its slow path, 4 a quarter of the guards (by instruction address) always fail
const unsigned g_stress = getenv("OLIVE_FUNIT_STRESS") ? (unsigned)strtoul(getenv("OLIVE_FUNIT_STRESS"), nullptr, 0) : 0;
bool volatile_reg(int r) { return r >= 3 && r <= 12; }
constexpr int FREG = 32;      // locations FREG + n: FPR n (F64 values)
constexpr int FSPILL = 1000;  // locations >= FSPILL: Ctx::fspill[loc - FSPILL]
constexpr u32 FS0 = 0, FS1 = 12, FS2 = 13, FZERO = 16;  // scratch; f16 = 0.0 (g_x87k)
const u32 FPOOL[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29};
bool volatile_loc(int l) { return (l >= 3 && l <= 12) || (l >= FREG && l <= FREG + 13); }
const double k_i32_magic = 0x1p52 + 0x1p31;  // FFromI32: (2^52 + 2^31 + x) - this
// FBad's fast path (step 6a): 2^-126 < |r| <= 2^900, the session's pinned run constants f17 / f15 (g_x87k), no loads
constexpr u32 F_2M126 = 17, F_2P900 = 15;
// fist's fast paths (step 6): FRangeBad's bounds on |a| by size (4, 2, 8: the helper decides past them), 2^52 (FRoundI)
const double k_fint[4] = {2147483647.0, 32767.5, 9.2e18, 0x1p52};

// what the emitter needs of Jit's private state (Tier2 is its friend; the emitter is not)
struct JitView {
    bool fastmem, views, code_protect;
    uint32_t ram_size, heap_hi;  // heap_hi: (ram_ - rram_) >> 16 (stores through the heap mapping)
    const void *fast;            // Jit::fast_
    const uint32_t *exit;        // Jit::exit_
    std::unordered_map<uint32_t, uint32_t> *fault_sites;
    const uint32_t *deopt;                  // Jit::deopt_ (step 5a); null: stubs write back inline
    bool fu_count;                          // measurement (Jit::fu_count)
    bool pc_map;                            // sampler: guest opcode by code word (Block::pc_ops)
    uint32_t *fu_ir_insns;
    std::deque<Jit::FuSite> *fu_sites;
    Jit *jit;  // emit only (core 1): which loads go unmasked (Jit::direct)
};

struct Emitter {
    JitView &j;
    Cpu *c;  // set at emit (core 1); the phases before emit do not use it (step 5b: they may run on the worker)
    Jit::Block *b;  // likewise
    IrFunc &f;
    std::string why;  // refusal
    std::vector<uint32_t> rs;  // return sites (blocks entered from outside, as the entry)
    bool fresh_live = false;   // such a block has live-in values (they would be garbage there)
    bool x87 = false;          // the unit reads or writes x87 state: the slots' base T0 is kept in Ctx::save[31]
    bool mmx = false;          // the unit reads or writes MMX state (funit::L_MM, L_MMXS): not with x87 state

    // layout and liveness
    std::vector<int> order, pos_of_block;  // blocks in reverse postorder
    std::vector<int> bstart, bend;          // positions
    std::vector<int> def_pos, last_use;
    std::vector<int> loc;                  // value -> register (0..31), SPILL + slot, -1 none (constant)
    std::vector<uint8_t> is_const;
    std::vector<int> fused;                // value -> 1: emitted at its single user (a condition)
    // F1a.1: a value check (F32Bad, F64Bad, F32StBad, FRangeBad, FBad, I64Big) whose single user is the Trap right
    // after it: its fast "not bad" paths branch past that Trap (trap_ok, bound after the Trap's branch) instead of
    // writing 0 for the Trap to test. Off with fu_count (the Trap counts its executions) and stress mode 4 (every
    // Trap taken)
    std::vector<uint8_t> trap_next;
    std::vector<uint32_t *> trap_ok;
    std::vector<int> uses_n;

    // per instruction
    struct MarkInfo { uint32_t eip; uint32_t map; int k; int pos; };
    std::vector<MarkInfo> marks;            // in layout order
    std::vector<int> mark_of_val;           // Mark value -> index into marks
    std::vector<int> next_mark_pos;         // by marks index: the position its instruction ends

    std::vector<uint32_t *> label;          // block -> code (edges inside the unit)
    std::vector<uint32_t *> entry_label;    // block -> its entry from outside (the unit entry, return sites)
    std::vector<std::vector<uint32_t *>> fwd;

    struct Deferred { int kind; uint32_t *br; uint32_t *back; int pos; int mark; Val v, a, d; unsigned n; bool store_before; uint32_t *site; int blk; int extra; };
    std::vector<Deferred> later;

    // the instruction being emitted
    int cur_mark = -1, cur_blk = -1, cur_k = 0;
    bool store_in_insn = false;
    int nspill = 0, nfspill = 0;
    std::vector<uint32_t> fsites;  // fault_sites keys this unit added (removed again when it is refused)
    uint32_t *flushed = nullptr;   // where stubs were last emitted
    std::vector<const Insn *> insn_at;

    Emitter(JitView &jj, Cpu *cc, Jit::Block *bb, IrFunc &ff) : j(jj), c(cc), b(bb), f(ff) {}

    const Inst &I(Val v) const { return f.at(v); }

    bool check()
    {
        for (auto &blk : f.blocks) {
            for (Val p : blk.params)
                if (I(p).ty != Ty::I32 && I(p).ty != Ty::F64) return why = "param type", false;
            for (Val v : blk.body) {
                const Inst &i = I(v);
                if (i.ty != Ty::I32 && i.ty != Ty::None && i.ty != Ty::F64) return why = "value type op " + std::to_string((int)i.op), false;
                switch (i.op) {
                case Op::Get: case Op::Put:
                    if (i.aux >= funit::L_X87 && i.aux < funit::L_X87 + 8) x87 = true;
                    if ((i.aux >= funit::L_XMM && i.aux < funit::L_XMM + 8) || i.aux == funit::L_MXCSR) return why = "location " + std::to_string(i.aux), false;
                    if (i.aux == funit::L_X87TOP || (i.aux >= funit::L_X87TAG && i.aux <= funit::L_FDS) || i.aux == funit::L_FCW ||
                        i.aux == funit::L_FSWI) x87 = true;
                    if (i.aux == funit::L_FSW || (i.aux >= funit::L_XSS && i.aux <= funit::L_XSV)) return why = "location " + std::to_string(i.aux), false;
                    if (i.aux >= funit::L_MM && i.aux <= funit::L_MMSE) mmx = true;
                    break;
                case Op::X87Base: x87 = true; break;
                case Op::Flags: case Op::Cond: case Op::FlagsBits: case Op::FlagsRead:
                    return why = "op " + std::to_string((int)i.op), false;
                default:
                    if (i.op >= Op::VLoad && i.op <= Op::VFBad) return why = "sse op " + std::to_string((int)i.op), false;
                    break;
                }
            }
        }
        if (x87 && mmx) return why = "x87 and mmx", false;  // the same registers in two forms
        return true;
    }

    // ---- layout, liveness, allocation ----
    void layout()
    {
        const size_t nb = f.blocks.size();
        std::vector<uint8_t> seen(nb, 0);
        std::vector<int> post;
        std::vector<std::pair<int, size_t>> st = {{0, 0}};
        seen[0] = 1;
        std::vector<std::vector<int>> succ(nb);
        for (size_t i = 0; i < nb; i++) succ[i] = funit::successors_of(f, (int)i);
        while (!st.empty()) {
            auto &t = st.back();
            if (t.second < succ[(size_t)t.first].size()) {
                const int s = succ[(size_t)t.first][t.second++];
                if (!seen[(size_t)s]) seen[(size_t)s] = 1, st.push_back({s, 0});
            } else post.push_back(t.first), st.pop_back();
        }
        order.assign(post.rbegin(), post.rend());
        pos_of_block.assign(nb, -1);
        for (size_t i = 0; i < order.size(); i++) pos_of_block[(size_t)order[i]] = (int)i;
        const size_t nv = f.insts.size() + 1;
        bstart.assign(nb, 0), bend.assign(nb, 0);
        def_pos.assign(nv, -1), last_use.assign(nv, -1), is_const.assign(nv, 0), uses_n.assign(nv, 0);
        mark_of_val.assign(nv, -1);
        int p = 0;
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            bstart[(size_t)bi] = p;
            for (Val v : blk.params) def_pos[v] = p + 1;
            p += 2;
            for (Val v : blk.body) {
                def_pos[v] = p + 1;
                if (I(v).op == Op::Const) is_const[v] = 1;
                if (I(v).op == Op::Mark) {
                    mark_of_val[v] = (int)marks.size();
                    marks.push_back({I(v).aux, I(v).imm, 0, p});
                }
                p += 2;
            }
            bend[(size_t)bi] = p + 1;  // the terminator's uses at p
            p += 2;
        }
        // where each instruction ends: the next Mark of its block, or the block's end
        next_mark_pos.assign(marks.size(), 0);
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            int prev = -1, k = 0;
            for (Val v : blk.body) {
                if (I(v).op != Op::Mark) continue;
                const int m = mark_of_val[v];
                marks[(size_t)m].k = k++;
                if (prev >= 0) next_mark_pos[(size_t)prev] = marks[(size_t)m].pos;
                prev = m;
            }
            if (prev >= 0) next_mark_pos[(size_t)prev] = bend[(size_t)bi];
        }
    }

    // operands an instruction reads (FlagsMat: imm too)
    int operands(const Inst &i, Val *o) const
    {
        int n = 0;
        if (i.op == Op::Mark || i.op == Op::Const || i.op == Op::Param || i.op == Op::Get || i.op == Op::Interp || i.op == Op::Helper || i.op == Op::SegBase || i.op == Op::SegSel || i.op == Op::X87Base)
            return 0;
        if (i.a) o[n++] = i.a;
        if (i.b) o[n++] = i.b;
        if (i.c) o[n++] = i.c;
        if (i.d) o[n++] = i.d;
        if (i.op == Op::FlagsMat && i.imm) o[n++] = i.imm;
        return n;
    }

    void liveness()
    {
        const size_t nb = f.blocks.size(), nv = f.insts.size() + 1, W = (nv + 63) / 64;
        std::vector<std::vector<uint64_t>> in(nb, std::vector<uint64_t>(W, 0)), out(nb, std::vector<uint64_t>(W, 0));
        auto set = [](std::vector<uint64_t> &s, Val v) { s[v / 64] |= 1ull << (v % 64); };
        auto has = [](const std::vector<uint64_t> &s, Val v) { return (s[v / 64] >> (v % 64)) & 1; };
        // uses of a block: operands, map values (used across the instruction), terminator, its edges' arguments
        std::vector<std::vector<Val>> buses(nb);
        std::vector<std::vector<Val>> bdefs(nb);
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            for (Val v : blk.params) bdefs[(size_t)bi].push_back(v);
            for (Val v : blk.body) {
                const Inst &i = I(v);
                Val o[5];
                const int n = operands(i, o);
                for (int q = 0; q < n; q++) buses[(size_t)bi].push_back(o[q]);
                if (i.op == Op::Mark && i.imm)
                    for (auto &e : f.maps[i.imm - 1]) buses[(size_t)bi].push_back(e.second);
                bdefs[(size_t)bi].push_back(v);
            }
            const funit::Term &t = blk.term;
            if (t.v) buses[(size_t)bi].push_back(t.v);
            for (Val a : t.targs) buses[(size_t)bi].push_back(a);
            for (Val a : t.fargs) buses[(size_t)bi].push_back(a);
        }
        // live-in = uses not defined before in the block (SSA: a use's definition dominates it; a use of a value
        // defined in the block itself is local) | (live-out - defs)
        std::vector<std::vector<uint64_t>> defs(nb, std::vector<uint64_t>(W, 0)), gen(nb, std::vector<uint64_t>(W, 0));
        for (int bi : order) {
            for (Val v : bdefs[(size_t)bi]) set(defs[(size_t)bi], v);
            for (Val v : buses[(size_t)bi])
                if (!has(defs[(size_t)bi], v)) set(gen[(size_t)bi], v);
        }
        for (bool ch = true; ch;) {
            ch = false;
            for (size_t q = order.size(); q-- > 0;) {
                const size_t bi = (size_t)order[q];
                std::vector<uint64_t> o(W, 0);
                for (int s : funit::successors_of(f, (int)bi))
                    for (size_t w = 0; w < W; w++) o[w] |= in[(size_t)s][w];
                std::vector<uint64_t> ni(W);
                for (size_t w = 0; w < W; w++) ni[w] = gen[bi][w] | (o[w] & ~defs[bi][w]);
                if (ni != in[bi] || o != out[bi]) in[bi] = ni, out[bi] = o, ch = true;
            }
        }
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            if (bi != 0 && std::find(rs.begin(), rs.end(), blk.eip) == rs.end()) continue;
            for (size_t w = 0; w < W; w++) fresh_live |= in[(size_t)bi][w] != 0;
        }
        // interval ends
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            int p = bstart[(size_t)bi] + 2;
            for (Val v : blk.body) {
                const Inst &i = I(v);
                Val o[5];
                const int n = operands(i, o);
                for (int q = 0; q < n; q++) last_use[o[q]] = std::max(last_use[o[q]], p), uses_n[o[q]]++;
                if (i.op == Op::Mark && i.imm) {
                    const int end = next_mark_pos[(size_t)mark_of_val[v]];
                    for (auto &e : f.maps[i.imm - 1]) last_use[e.second] = std::max(last_use[e.second], end), uses_n[e.second] += 2;
                }
                p += 2;
            }
            const funit::Term &t = blk.term;
            const int tp = bend[(size_t)bi] - 1;
            if (t.v) last_use[t.v] = std::max(last_use[t.v], tp), uses_n[t.v]++;
            for (Val a : t.targs) last_use[a] = std::max(last_use[a], tp), uses_n[a] += 2;
            for (Val a : t.fargs) last_use[a] = std::max(last_use[a], tp), uses_n[a] += 2;
            for (size_t w = 0; w < W; w++)
                for (uint64_t m = out[(size_t)bi][w]; m; m &= m - 1) {
                    const Val v = (Val)(w * 64 + (size_t)__builtin_ctzll(m));
                    last_use[v] = std::max(last_use[v], bend[(size_t)bi]);
                }
            for (size_t w = 0; w < W; w++)  // live in: from the block's start
                for (uint64_t m = in[(size_t)bi][w]; m; m &= m - 1) {
                    const Val v = (Val)(w * 64 + (size_t)__builtin_ctzll(m));
                    last_use[v] = std::max(last_use[v], bstart[(size_t)bi]);
                }
        }
    }

    // conditions emitted at their single user (the next instruction: a Branch's value or a Trap)
    void fuse()
    {
        fused.assign(f.insts.size() + 1, 0);
        trap_next.assign(f.insts.size() + 1, 0);
        auto cond_op = [](Op o) { return o == Op::CondK || o == Op::CondE || o == Op::Eq || o == Op::Ne || o == Op::LtU || o == Op::LtS || o == Op::LeU; };
        auto check_op = [](Op o) { return o == Op::F32Bad || o == Op::F64Bad || o == Op::F32StBad || o == Op::FRangeBad || o == Op::FBad || o == Op::I64Big; };
        const bool ok_past = !j.fu_count && !(g_stress & 4);
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            for (size_t k = 0; k < blk.body.size(); k++) {
                const Val v = blk.body[k];
                if (ok_past && check_op(I(v).op) && uses_n[v] == 1) {
                    size_t q = k + 1;
                    while (q < blk.body.size() && I(blk.body[q]).op == Op::Const) q++;
                    if (q < blk.body.size() && I(blk.body[q]).op == Op::Trap && I(blk.body[q]).a == v) trap_next[v] = 1;
                    continue;
                }
                if (!cond_op(I(v).op) || uses_n[v] != 1) continue;
                if (I(v).op == Op::CondK && !condk_inline(I(v))) continue;
                // the next non-constant instruction uses it as a Trap; or it is the last and the Branch tests it
                size_t q = k + 1;
                while (q < blk.body.size() && I(blk.body[q]).op == Op::Const) q++;
                if (q < blk.body.size()) {
                    if (I(blk.body[q]).op == Op::Trap && I(blk.body[q]).a == v) fused[v] = 1;
                } else if (blk.term.end == End::Branch && blk.term.v == v) fused[v] = 1;
            }
        }
    }

    bool allocate()
    {
        const size_t nv = f.insts.size() + 1;
        loc.assign(nv, -1);
        // Interp / Helper positions (the guest registers reload: no value homed in r14-r21 across them)
        std::vector<int> calls;
        std::vector<std::vector<std::pair<int, Val>>> puts(8);  // per guest register: (position, value) of its Puts
        for (int bi : order)
            for (size_t k = 0; k < f.blocks[(size_t)bi].body.size(); k++) {
                const Val v = f.blocks[(size_t)bi].body[k];
                const Inst &i = I(v);
                if (i.op == Op::Interp || i.op == Op::Helper) calls.push_back(def_pos[v] - 1);
                if (i.op == Op::Put && i.aux < funit::L_FLAGS) puts[i.aux].push_back({def_pos[v] - 1, i.a});
            }
        std::vector<Iv> ivs;
        std::vector<int> home_busy_until(8, -1);
        std::vector<Val> by_start;
        std::vector<Val> fvals;
        for (size_t v = 1; v < nv; v++) {
            if (def_pos[v] < 0 || is_const[v] || fused[v]) continue;
            if (I((Val)v).ty == Ty::I32) by_start.push_back((Val)v);
            else if (I((Val)v).ty == Ty::F64) fvals.push_back((Val)v);
        }
        std::sort(fvals.begin(), fvals.end(), [&](Val a, Val b2) { return def_pos[a] < def_pos[b2]; });
        std::sort(by_start.begin(), by_start.end(), [&](Val a, Val b2) { return def_pos[a] < def_pos[b2]; });
        for (Val v : by_start) {
            const int s = def_pos[v], e = std::max(last_use[v], s);
            const Inst &i = I(v);
            if (i.op == Op::Get && i.aux < funit::L_FLAGS && s > home_busy_until[i.aux]) {
                bool ok = true;
                for (int p : calls) ok &= !(p > s && p <= e);
                for (auto &pp : puts[i.aux]) ok &= !(pp.first > s && pp.first < e && pp.second != v) && !(pp.first == e && pp.second != v && false);
                if (ok) {
                    loc[v] = RG0 + (int)i.aux;
                    home_busy_until[i.aux] = e;
                    continue;
                }
            }
            ivs.push_back({s, e, v});
        }
        if (!scan(ivs, std::vector<int>(POOL, POOL + (g_stress & 1 ? 3 : sizeof POOL / sizeof POOL[0])), SPILL, nspill, 500)) return why = "spills", false;
        std::vector<Iv> fivs;
        for (Val v : fvals) fivs.push_back({def_pos[v], std::max(last_use[v], def_pos[v]), v});
        std::vector<int> fp;
        for (u32 r : FPOOL)
            if (!(g_stress & 1) || fp.size() < 3) fp.push_back(FREG + (int)r);
        if (!scan(fivs, fp, FSPILL, nfspill, 120)) return why = "fp spills", false;
        return true;
    }
    struct Iv { int s, e; Val v; };
    // linear scan of one class
    bool scan(const std::vector<Iv> &ivs, std::vector<int> free_regs, int spill_base, int &nsp, int max_sp)
    {
        std::vector<std::pair<int, Val>> active;  // (end, value)
        for (const Iv &iv : ivs) {
            // expire (a value whose last use is at iv.s - 1 frees its register for a definition at iv.s)
            for (size_t q = 0; q < active.size();) {
                if (active[q].first < iv.s) { free_regs.push_back(loc[active[q].second]); active.erase(active.begin() + (long)q); }
                else q++;
            }
            if (!free_regs.empty()) {
                // prefer callee-saved for long intervals, volatile for short ones
                std::sort(free_regs.begin(), free_regs.end());
                const bool lng = iv.e - iv.s > 40;
                int r = lng ? free_regs.back() : free_regs.front();
                free_regs.erase(std::find(free_regs.begin(), free_regs.end(), r));
                loc[iv.v] = r;
                active.push_back({iv.e, iv.v});
                continue;
            }
            // spill the one ending last
            size_t far = 0;
            for (size_t q = 1; q < active.size(); q++)
                if (active[q].first > active[far].first) far = q;
            if (!active.empty() && active[far].first > iv.e) {
                loc[iv.v] = loc[active[far].second];
                loc[active[far].second] = spill_base + nsp++;
                active[far] = {iv.e, iv.v};
            } else loc[iv.v] = spill_base + nsp++;
            if (nsp > max_sp) return false;
        }
        return true;
    }

    // ---- operand access ----
    // a value in a register: its own, else loaded into scratch s
    u32 src(Val v, u32 s)
    {
        if (is_const[v]) { li32(s, I(v).imm); return s; }
        const int l = loc[v];
        if (l >= SPILL) { ppc_lwz(s, RCTX, spill_off(l)); return s; }
        return (u32)l;
    }
    uint32_t spill_off(int l) const { return (uint32_t)offsetof(Jit::Ctx, spill) + 4u * (uint32_t)(l - SPILL); }
    u32 dst(Val v) { const int l = loc[v]; return l >= 0 && l < SPILL ? (u32)l : S0; }
    void done(Val v, u32 r)
    {
        const int l = loc[v];
        if (l >= SPILL) ppc_stw(r, RCTX, spill_off(l));
        else if (l >= 0 && (u32)l != r) mr((u32)l, r);
    }
    bool kimm(Val v, int32_t lo, int32_t hi, int32_t &x) const
    {
        if (!is_const[v]) return false;
        x = (int32_t)I(v).imm;
        return x >= lo && x <= hi;
    }

    // F64 operands
    uint32_t fspill_off(int l) const { return (uint32_t)offsetof(Jit::Ctx, fspill) + 8u * (uint32_t)(l - FSPILL); }
    uint32_t ftmp_off() const { return (uint32_t)offsetof(Jit::Ctx, ftmp); }
    u32 fsrc(Val v, u32 s)
    {
        const int l = loc[v];
        if (l >= FSPILL) { ppc_lfd(s, RCTX, fspill_off(l)); return s; }
        return (u32)(l - FREG);
    }
    u32 fdst(Val v) { const int l = loc[v]; return l >= FREG && l < SPILL ? (u32)(l - FREG) : FS0; }
    void fdone(Val v, u32 r)
    {
        const int l = loc[v];
        if (l >= FSPILL) ppc_stfd(r, RCTX, fspill_off(l));
        else if (l >= FREG && (u32)(l - FREG) != r) ppc_fmrx(l - FREG, r, 0);
    }
    bool is_f(Val v) const { return I(v).ty == Ty::F64; }

    // ---- moves (parallel: block arguments, state map writebacks) ----
    struct Move { int to; Val from; };
    void move_to(int to, Val from)  // one move (sources stay valid)
    {
        if (is_const[from]) {
            if (to >= SPILL) { li32(R0, I(from).imm); ppc_stw(R0, RCTX, spill_off(to)); }
            else li32((u32)to, I(from).imm);
            return;
        }
        const int l = loc[from];
        if (l == to) return;
        if (to >= SPILL) {
            const u32 r = l >= SPILL ? (ppc_lwz(R0, RCTX, spill_off(l)), R0) : (u32)l;
            ppc_stw(r, RCTX, spill_off(to));
        } else if (l >= SPILL) ppc_lwz((u32)to, RCTX, spill_off(l));
        else mr((u32)to, (u32)l);
    }
    void parallel(std::vector<Move> all)
    {
        std::vector<Move> moves, fm;
        for (const Move &m : all) (is_f(m.from) ? fm : moves).push_back(m);
        fparallel(fm);

        // drop moves already in place
        moves.erase(std::remove_if(moves.begin(), moves.end(), [&](const Move &m) { return !is_const[m.from] && loc[m.from] == m.to; }), moves.end());
        std::vector<int> cur(moves.size());  // where each move's source is now
        for (size_t q = 0; q < moves.size(); q++) cur[q] = is_const[moves[q].from] ? -1 : loc[moves[q].from];
        std::vector<uint8_t> done_(moves.size(), 0);
        size_t left = moves.size();
        while (left) {
            bool progress = false;
            for (size_t q = 0; q < moves.size(); q++) {
                if (done_[q]) continue;
                bool blocked = false;
                for (size_t r = 0; r < moves.size(); r++)
                    if (!done_[r] && r != q && cur[r] == moves[q].to) blocked = true;
                if (blocked) continue;
                emit_move(moves[q].to, cur[q], moves[q].from);
                done_[q] = 1, left--, progress = true;
            }
            if (progress) continue;
            // a cycle: park one destination's current value in r0
            for (size_t q = 0; q < moves.size(); q++) {
                if (done_[q]) continue;
                const int t = moves[q].to;
                if (t >= SPILL) ppc_lwz(R0, RCTX, spill_off(t));
                else mr(R0, (u32)t);
                for (size_t r = 0; r < moves.size(); r++)
                    if (!done_[r] && cur[r] == t) cur[r] = 0;  // r0
                break;
            }
        }
    }
    // F64 moves: locations FREG + n or >= FSPILL; a cycle parks in f0
    void fmove(int to, int from_loc)
    {
        if (from_loc == to) return;
        if (to >= FSPILL) {
            u32 r = (u32)(from_loc - FREG);
            if (from_loc >= FSPILL) ppc_lfd(FS2, RCTX, fspill_off(from_loc)), r = FS2;
            else if (from_loc == 0) r = FS0;
            ppc_stfd(r, RCTX, fspill_off(to));
        } else if (from_loc >= FSPILL) ppc_lfd((u32)(to - FREG), RCTX, fspill_off(from_loc));
        else ppc_fmrx((u32)(to - FREG), from_loc == 0 ? FS0 : (u32)(from_loc - FREG), 0);
    }
    void fparallel(std::vector<Move> moves)
    {
        moves.erase(std::remove_if(moves.begin(), moves.end(), [&](const Move &m) { return loc[m.from] == m.to; }), moves.end());
        std::vector<int> cur(moves.size());
        for (size_t q = 0; q < moves.size(); q++) cur[q] = loc[moves[q].from];
        std::vector<uint8_t> dn(moves.size(), 0);
        size_t left = moves.size();
        while (left) {
            bool progress = false;
            for (size_t q = 0; q < moves.size(); q++) {
                if (dn[q]) continue;
                bool blocked = false;
                for (size_t r = 0; r < moves.size(); r++)
                    if (!dn[r] && r != q && cur[r] == moves[q].to) blocked = true;
                if (blocked) continue;
                fmove(moves[q].to, cur[q]);
                dn[q] = 1, left--, progress = true;
            }
            if (progress) continue;
            for (size_t q = 0; q < moves.size(); q++) {  // a cycle: park a destination's value in f0 (location 0)
                if (dn[q]) continue;
                const int t = moves[q].to;
                if (t >= FSPILL) ppc_lfd(FS0, RCTX, fspill_off(t));
                else ppc_fmrx(FS0, (u32)(t - FREG), 0);
                for (size_t r = 0; r < moves.size(); r++)
                    if (!dn[r] && cur[r] == t) cur[r] = 0;
                break;
            }
        }
    }
    void emit_move(int to, int from_loc, Val from)
    {
        if (from_loc < 0) { move_to(to, from); return; }
        if (from_loc == to) return;
        if (to >= SPILL) {
            u32 r = (u32)from_loc;
            if (from_loc >= SPILL) ppc_lwz(S2, RCTX, spill_off(from_loc)), r = S2;
            ppc_stw(r, RCTX, spill_off(to));
        } else if (from_loc >= SPILL) ppc_lwz((u32)to, RCTX, spill_off(from_loc));
        else mr((u32)to, (u32)from_loc);
    }

    // ---- state ----
    // a location's value into Cpu (memory locations) or its home register
    void put_mem(uint32_t l, u32 r)
    {
        using namespace funit;
        if (l == L_LFK) ppc_stw(r, RCPU, OFF_LFK);
        else if (l == L_LFA) ppc_stw(r, RCPU, OFF_LFA);
        else if (l == L_LFB) ppc_stw(r, RCPU, OFF_LFB);
        else if (l == L_LFR) ppc_stw(r, RCPU, OFF_LFR);
        else if (l == L_EFL) {
            ppc_andi(S1, r, F_ARITH);
            ppc_lwz(R0, RCPU, OFF_EFLAGS);
            li(S2, F_ARITH);
            ppc_andcx(R0, R0, S2, 0);
            ppc_orx(R0, R0, S1, 0);
            ppc_stw(R0, RCPU, OFF_EFLAGS);
        } else if (l == L_X87TOP || l == L_FCW || l == L_FSWI || (l >= L_X87TAG && l <= L_FDS)) {
            put_x87(l, r);
        } else if (l == L_DF) {
            ppc_lwz(R0, RCPU, OFF_EFLAGS);
            ppc_rlwimix(R0, r, 10, 21, 21, 0);
            ppc_stw(R0, RCPU, OFF_EFLAGS);
        } else if (l >= L_MM && l < L_MM + 16) {  // st[i].sig as big-endian words (+0 bits 63..32)
            ppc_stw(r, RCPU, mm_off(l));
        } else if (l == L_MMSE) {  // se = 0xFFFF for each bit set
            li(S2, -1);
            for (uint32_t k = 0; k < 8; k++) {
                ppc_andi(R0, r, 1u << k);
                uint32_t *no = bc_fwd(BO_TRUE, CR_EQ);
                ppc_sth(S2, RCPU, OFF_FST + (uint32_t)sizeof(F80) * k + 8);
                bind(no);
            }
        } else if (l == L_MMXS) {
            ppc_stb(r, RCPU, OFF_FTOP);
            rlwinm(R0, r, 24, 24, 31);
            ppc_stb(R0, RCPU, OFF_FEMPTY);
        }
    }
    static uint32_t mm_off(uint32_t l)
    {
        const uint32_t k = l - funit::L_MM;
        return OFF_FST + (uint32_t)sizeof(F80) * (k / 2) + ((k & 1) ? 0 : 4);
    }
    // write a state map back (in a stub: values are where the allocation put them)
    void writeback(uint32_t map)
    {
        if (!map) return;
        std::vector<Move> regs;
        Val xs[3] = {0, 0, 0};  // L_XSS, L_XSE, L_XSV (after L_FSWI)
        for (auto &e : f.maps[map - 1]) {
            if (e.first < funit::L_FLAGS) { regs.push_back({(int)(RG0 + e.first), e.second}); continue; }
            PurpScope ps(loc_purp(e.first, P_COMMIT_GPR));
            if (e.first >= funit::L_X87 && e.first < funit::L_X87 + 8) { put_slot(e.first - funit::L_X87, fsrc(e.second, FS1)); continue; }
            if (e.first >= funit::L_XSS && e.first <= funit::L_XSV) { xs[e.first - funit::L_XSS] = e.second; continue; }
            put_mem(e.first, src(e.second, S0));
        }
        PurpScope ps(P_COMMIT_GPR);
        if (xs[0]) {  // the lazy status word's PE and C1 onto the word written above
            PurpScope ps(P_COMMIT_FPU);
            ppc_lhz(S1, RCPU, OFF_FSW);
            sw_or(S1, fsrc(xs[0], FS0), fsrc(xs[2], FS1), fsrc(xs[1], FS2));
            ppc_sth(S1, RCPU, OFF_FSW);
        }
        parallel(regs);
    }
    uint32_t t0_off() const { return save_off(31); }
    // the x87 control locations (Cpu::fpu), as I32 values; TOP and the tags relative to T0
    void get_x87(uint32_t l, u32 d)
    {
        using namespace funit;
        switch (l) {
        case L_X87TOP: ppc_lbz(d, RCPU, OFF_FTOP); ppc_lwz(R0, RCTX, t0_off()); ppc_subfx(d, R0, d, 0, 0); ppc_andi(d, d, 7); break;
        case L_X87TAG:  // rot8(empty, T0)
            ppc_lbz(S2, RCPU, OFF_FEMPTY);
            ppc_rlwimix(S2, S2, 8, 16, 23, 0);
            ppc_lwz(R0, RCTX, t0_off());
            ppc_srwx(S2, S2, R0, 0);
            ppc_andi(d, S2, 0xFF);
            break;
        case L_FCW: ppc_lhz(d, RCPU, OFF_FCW); break;
        case L_FSWI: ppc_lhz(d, RCPU, OFF_FSW); break;
        case L_FOP: ppc_lhz(d, RCPU, OFF_FOP); break;
        case L_FIP: ppc_lwz(d, RCPU, OFF_FIP); break;
        case L_FDP: ppc_lwz(d, RCPU, OFF_FDP); break;
        case L_FCS: ppc_lhz(d, RCPU, OFF_FCS); break;
        case L_FDS: ppc_lhz(d, RCPU, OFF_FDS); break;
        default: break;
        }
    }
    void put_x87(uint32_t l, u32 r)
    {
        using namespace funit;
        switch (l) {
        case L_X87TOP: ppc_lwz(R0, RCTX, t0_off()); ppc_addx(R0, R0, r, 0, 0); ppc_andi(R0, R0, 7); ppc_stb(R0, RCPU, OFF_FTOP); break;
        case L_X87TAG:  // empty = rot8(v, 8 - T0)
            rlwinm(S2, r, 0, 24, 31);
            ppc_rlwimix(S2, S2, 8, 16, 23, 0);
            ppc_lwz(R0, RCTX, t0_off());
            ppc_slwx(S2, S2, R0, 0);
            rlwinm(S2, S2, 24, 24, 31);
            ppc_stb(S2, RCPU, OFF_FEMPTY);
            break;
        case L_FCW: ppc_sth(r, RCPU, OFF_FCW); break;
        case L_FSWI: ppc_sth(r, RCPU, OFF_FSW); break;
        case L_FOP: ppc_sth(r, RCPU, OFF_FOP); break;
        case L_FIP: ppc_stw(r, RCPU, OFF_FIP); break;
        case L_FDP: ppc_stw(r, RCPU, OFF_FDP); break;
        case L_FCS: ppc_sth(r, RCPU, OFF_FCS); break;
        case L_FDS: ppc_sth(r, RCPU, OFF_FDS); break;
        default: break;
        }
    }
    // S2 = RCPU + 16 * ((T0 + i) & 7): the slot's F80 at OFF_FST(S2)
    void slot_base(unsigned i)
    {
        ppc_lwz(R0, RCTX, t0_off());
        ppc_addic(R0, R0, i, 0);
        rlwinm(R0, R0, 4, 25, 27);
        ppc_addx(S2, R0, RCPU, 0, 0);
    }
    // ST slot i as a double in FPR d (a NaN when the F80 is not a double exactly: jit::to_d)
    void get_slot(unsigned i, u32 d)
    {
        const uint32_t t = ftmp_off();
        slot_base(i);
        ppc_lwz(S0, S2, OFF_FST);
        ppc_lwz(S1, S2, OFF_FST + 4);
        ppc_lhz(S2, S2, OFF_FST + 8);
        rlwinm(R0, S2, 0, 17, 31);        // e
        rlwinm(S2, S2, 16, 0, 0);         // the sign
        ppc_cmpi(0, R0, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        ppc_cmpi(0, S0, 0, 0);
        uint32_t *nan1 = bc_fwd(BO_FALSE, CR_LT);   // no integer bit
        ppc_addic(R0, R0, (u32)(-15361) & 0xFFFF, 0);   // de - 1
        ppc_cmpli(0, R0, 2045, 0);
        uint32_t *nan2 = bc_fwd(BO_TRUE, CR_GT);
        ppc_addic(R0, R0, 1, 0);
        ppc_rlwimix(S2, R0, 20, 1, 11, 0);
        ppc_andi(R0, S1, 0x7FF);
        uint32_t *nan3 = bc_fwd(BO_FALSE, CR_EQ);   // more than 53 bits
        ppc_rlwimix(S2, S0, 21, 12, 31, 0);
        ppc_stw(S2, RCTX, t);
        rlwinm(R0, S1, 21, 11, 31);
        ppc_rlwimix(R0, S0, 21, 0, 10, 0);
        ppc_stw(R0, RCTX, t + 4);
        uint32_t *done1 = b_fwd();
        bind(zero);
        ppc_orx(R0, S0, S1, 1);
        uint32_t *nan4 = bc_fwd(BO_FALSE, CR_EQ);
        ppc_stw(S2, RCTX, t);
        li(R0, 0);
        ppc_stw(R0, RCTX, t + 4);
        uint32_t *done2 = b_fwd();
        bind(nan1), bind(nan2), bind(nan3), bind(nan4);
        ppc_addis(R0, 0, 0x7FF8);
        ppc_stw(R0, RCTX, t);
        li(R0, 0);
        ppc_stw(R0, RCTX, t + 4);
        bind(done1), bind(done2);
        ppc_lfd(d, RCTX, t);
    }
    // a double (normal or zero) in FPR r into ST slot i as an F80 (jit::from_d)
    void put_slot(unsigned i, u32 r)
    {
        const uint32_t t = ftmp_off();
        ppc_stfd(r, RCTX, t);
        slot_base(i);
        ppc_lwz(S0, RCTX, t);
        ppc_lwz(S1, RCTX, t + 4);
        ppc_rlwinmx(R0, S0, 12, 21, 31, 1);  // de
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        ppc_addic(R0, R0, 15360, 0);
        ppc_rlwimix(R0, S0, 16, 16, 16, 0);  // the sign as 0x8000
        ppc_sth(R0, S2, OFF_FST + 8);
        rlwinm(R0, S1, 11, 0, 20);
        ppc_stw(R0, S2, OFF_FST + 4);
        rlwinm(R0, S0, 11, 1, 20);
        ppc_oris(R0, R0, 0x8000);
        ppc_rlwimix(R0, S1, 11, 21, 31, 0);
        ppc_stw(R0, S2, OFF_FST);
        uint32_t *done = b_fwd();
        bind(zero);
        li(R0, 0);
        ppc_stw(R0, S2, OFF_FST);
        ppc_stw(R0, S2, OFF_FST + 4);
        rlwinm(R0, S0, 16, 16, 16);
        ppc_sth(R0, S2, OFF_FST + 8);
        bind(done);
    }
    void sync() { for (u32 k = 0; k < 8; k++) ppc_stw(RG0 + k, RCPU, OFF_R + 4 * k); }
    void reload() { for (u32 k = 0; k < 8; k++) ppc_lwz(RG0 + k, RCPU, OFF_R + 4 * k); }

    // live volatile registers at position p (values whose interval holds p), except `keep`
    std::vector<u32> live_volatile(int p, Val keep)
    {
        std::vector<u32> r;
        for (size_t v = 1; v < loc.size(); v++) {
            const int l = loc[v];
            if (l < 0 || l >= SPILL || !volatile_loc(l) || (Val)v == keep) continue;
            if (def_pos[v] < p && last_use[v] > p) r.push_back((u32)l);
        }
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        return r;
    }
    uint32_t save_off(u32 r) const { return (uint32_t)offsetof(Jit::Ctx, save) + 4 * r; }
    uint32_t fsave_off(u32 n) const { return (uint32_t)offsetof(Jit::Ctx, fsave) + 8 * n; }
    void save(const std::vector<u32> &rs)
    {
        for (u32 r : rs)
            if (r >= (u32)FREG) ppc_stfd(r - FREG, RCTX, fsave_off(r - FREG));
            else ppc_stw(r, RCTX, save_off(r));
    }
    void restore(const std::vector<u32> &rs)
    {
        for (u32 r : rs)
            if (r >= (u32)FREG) ppc_lfd(r - FREG, RCTX, fsave_off(r - FREG));
            else ppc_lwz(r, RCTX, save_off(r));
    }
    // around a call: cr7 holds "the unit's code was not written" (eq) once a store ran in the instruction
    void cr_save() { if (store_in_insn) { ppc_mfcr(R0); ppc_stw(R0, RCTX, save_off(0)); } }
    void cr_restore()
    {
        if (store_in_insn) { ppc_lwz(R0, RCTX, save_off(0)); ppc_mtcrf(0x01, R0); }
        else ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);
    }

    // leave: budget back by `back`, eip, the exit code
    void leave(int32_t back, uint32_t eip, uint32_t code)
    {
        PurpScope ps(P_EXIT);
        if (back) addi32(RBUDGET, RBUDGET, back);
        li32(R0, eip);
        ppc_stw(R0, RCPU, OFF_EIP);
        li(R3, (int32_t)code);
        b_to(j.exit);
    }

    // ---- conditions ----
    bool condk_inline(const Inst &i) const
    {
        const uint32_t kind = i.aux >> 4, cc = i.aux & 15, op = kind >> 2;
        const unsigned c2 = cc & ~1u;
        if (c2 == 4 || c2 == 8) return op != 0;  // E / S: from r
        if (op == LF_SUB) return c2 == 2 || c2 == 6 || c2 == 12 || c2 == 14;
        if (op == LF_LOGIC) return c2 == 0 || c2 == 2 || c2 == 6 || c2 == 12 || c2 == 14;
        if (op == LF_ADD) return c2 == 2;
        if (op == LF_INC || op == LF_DEC) return c2 == 2;
        return false;
    }
    // r of size `sz` (bytes) into a register, sign- or zero-extended
    u32 sized(u32 r, unsigned sz, bool sign, u32 t)
    {
        if (sz == 4) return r;
        if (sz == 2) { if (sign) ppc_extshx(t, r, 0); else rlwinm(t, r, 0, 16, 31); }
        else { if (sign) ppc_extsbx(t, r, 0); else rlwinm(t, r, 0, 24, 31); }
        return t;
    }
    // step 6: FlagsMat aux 1 (CF alone) for the kinds known only at run time: none / inc / dec CF from e, logic 0,
    // add r < a, sub a < b (unsigned at the record's size); other kinds fall through to the helper call the caller
    // emits next. outs: the branches that skip it
    void flags_cf_inline(Val v, std::vector<uint32_t *> &outs)
    {
        const Inst &i = I(v);
        const u32 k = src(i.a, S0);
        if (k != S0) mr(S0, k);
        rlwinm(S1, S0, 30, 2, 31);  // op
        auto is = [&](uint32_t op) { ppc_cmpi(1, S1, op, 0); return bc_fwd(BO_TRUE, 4 * 1 + CR_EQ); };
        uint32_t *logic = is(LF_LOGIC), *add = is(LF_ADD), *sub = is(LF_SUB);
        uint32_t *e1 = is(LF_NONE), *e2 = is(LF_INC), *e3 = is(LF_DEC);
        uint32_t *helper = b_fwd();
        bind(logic);
        {
            const u32 d = dst(v);
            li(d, 0);
            done(v, d);
            outs.push_back(b_fwd());
        }
        bind(e1), bind(e2), bind(e3);
        {
            const u32 e = src((Val)i.imm, S1), d = dst(v);
            if (d != e) mr(d, e);
            done(v, d);
            outs.push_back(b_fwd());
        }
        auto cmp = [&](Val x, Val y) {  // CF = x < y unsigned at the size (kind & 3: 1 / 2 / 4 bytes)
            li(R0, 8);
            ppc_andi(S1, S0, 3);
            ppc_slwx(R0, R0, S1, 0);
            ppc_subfic(R0, R0, 32);  // shift = 32 - bits
            ppc_slwx(S1, src(x, S1), R0, 0);
            ppc_slwx(S2, src(y, S2), R0, 0);
            ppc_cmpl(1, S1, S2, 0);
            const u32 d = dst(v);
            li(d, 0);
            uint32_t *no = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
            li(d, F_CF);
            bind(no);
            done(v, d);
            outs.push_back(b_fwd());
        };
        bind(add);
        cmp(i.d, i.b);  // r < a
        bind(sub);
        cmp(i.b, i.c);  // a < b
        bind(helper);
    }
    // a condition value's test into cr0: returns {bo, bi} that branch when it holds
    std::pair<u32, u32> cond(Val v)
    {
        const Inst &i = I(v);
        switch (i.op) {
        case Op::Eq: case Op::Ne: case Op::LtU: case Op::LtS: case Op::LeU: {
            const u32 a = src(i.a, S0);
            int32_t x;
            const bool sg = i.op == Op::LtS;
            if (kimm(i.b, sg || i.op == Op::Eq || i.op == Op::Ne ? -32768 : 0, sg || i.op == Op::Eq || i.op == Op::Ne ? 32767 : 65535, x)) {
                if (sg || i.op == Op::Eq || i.op == Op::Ne) ppc_cmpi(0, a, (u32)x & 0xFFFF, 0);
                else ppc_cmpli(0, a, (u32)x, 0);
            } else {
                const u32 bb = src(i.b, S1);
                if (sg || i.op == Op::Eq || i.op == Op::Ne) ppc_cmp(0, a, bb, 0); else ppc_cmpl(0, a, bb, 0);
            }
            if (i.op == Op::Eq) return {BO_TRUE, CR_EQ};
            if (i.op == Op::Ne) return {BO_FALSE, CR_EQ};
            if (i.op == Op::LeU) return {BO_FALSE, CR_GT};
            return {BO_TRUE, CR_LT};
        }
        case Op::CondE: {
            const u32 e = src(i.a, S0);
            const uint32_t cc = i.aux & 15, neg = cc & 1;
            static const uint32_t bit[8] = {F_OF, F_CF, F_ZF, F_CF | F_ZF, F_SF, F_PF, 0, 0};
            if (cc / 2 == 6 || cc / 2 == 7) {  // L / LE: SF != OF (| ZF)
                ppc_srawix(R0, e, 4, 0);
                ppc_xorx(R0, R0, e, 0);
                ppc_andi(R0, R0, cc / 2 == 6 ? 0x80 : 0xC0);
            } else ppc_andi(R0, e, bit[cc / 2]);
            return {neg ? BO_TRUE : BO_FALSE, CR_EQ};
        }
        case Op::CondK: {
            if (!condk_inline(i)) break;
            const uint32_t kind = i.aux >> 4, cc = i.aux & 15, op = kind >> 2, c2 = cc & ~1u;
            const bool neg = cc & 1;
            const unsigned sz = 1u << (kind & 3);
            auto ret = [&](u32 bo, u32 bi) -> std::pair<u32, u32> {
                if (neg) bo = bo == BO_TRUE ? BO_FALSE : BO_TRUE;
                return {bo, bi};
            };
            if (c2 == 4 || c2 == 8) {  // E / S from r
                const u32 r = sized(src(i.c, S0), sz, true, S0);
                ppc_cmpi(0, r, 0, 0);
                return ret(c2 == 4 ? BO_TRUE : BO_TRUE, c2 == 4 ? CR_EQ : CR_LT);
            }
            if (op == LF_SUB) {
                const bool sg = c2 >= 12;
                const u32 a = sized(src(i.a, S0), sz, sg, S0), bb = sized(src(i.b, S1), sz, sg, S1);
                if (sg) ppc_cmp(0, a, bb, 0); else ppc_cmpl(0, a, bb, 0);
                if (c2 == 2 || c2 == 12) return ret(BO_TRUE, CR_LT);   // B / L: a < b
                return ret(BO_FALSE, CR_GT);                          // BE / LE: a <= b
            }
            if (op == LF_LOGIC) {
                if (c2 == 0 || c2 == 2) {  // OF / CF = 0: never (O, B); always (NO, AE)
                    ppc_cmp(0, R0, R0, 0);  // eq set, lt / gt clear
                    return ret(BO_TRUE, CR_LT);
                }
                const u32 r = sized(src(i.c, S0), sz, true, S0);
                ppc_cmpi(0, r, 0, 0);
                if (c2 == 6) return ret(BO_TRUE, CR_EQ);   // BE: ZF
                if (c2 == 12) return ret(BO_TRUE, CR_LT);  // L: SF
                return ret(BO_FALSE, CR_GT);               // LE: ZF | SF
            }
            if (op == LF_ADD) {  // B: r < a (sized)
                const u32 r = sized(src(i.c, S0), sz, false, S0), a = sized(src(i.a, S1), sz, false, S1);
                ppc_cmpl(0, r, a, 0);
                return ret(BO_TRUE, CR_LT);
            }
            // inc / dec: CF is e's bit
            ppc_andi(R0, src(i.d, S0), F_CF);
            return ret(BO_FALSE, CR_EQ);
        }
        default: break;
        }
        // a 0 / 1 value
        ppc_cmpi(0, src(v, S0), 0, 0);
        return {BO_FALSE, CR_EQ};
    }
    // a Trap's or a Branch's test: a fused condition is computed here from its operands; any other value was
    // computed at its definition (its operands may be dead by now: their registers reused) and is tested as 0 / 1
    std::pair<u32, u32> test(Val v)
    {
        if (fused[v]) return cond(v);
        ppc_cmpi(0, src(v, S0), 0, 0);
        return {BO_FALSE, CR_EQ};
    }
    // a condition as a 0 / 1 value
    void cond_value(Val v)
    {
        const Inst &i = I(v);
        const u32 d = dst(v);
        if (i.op == Op::CondK && !condk_inline(i)) {
            helper_call(v, (const void *)h_ir_cond, {Val(0), i.a, i.b, i.c, i.d}, i.aux);
            return;
        }
        if (i.op == Op::LtU || i.op == Op::LeU || i.op == Op::LtS) {
            u32 a = src(i.a, S0), bb = src(i.b, S1);
            if (i.op == Op::LtS) { ppc_xoris(S0, a, 0x8000), ppc_xoris(S1, bb, 0x8000), a = S0, bb = S1; }
            if (i.op == Op::LeU) {  // CA = b >= a
                ppc_subfcx(R0, a, bb, 0, 0);
                li(d, 0);
                ppc_addzex(d, d, 0, 0);
            } else {  // CA = a >= b; d = CA - 1 = -(a < b)
                ppc_subfcx(R0, bb, a, 0, 0);
                ppc_subfex(d, d, d, 0, 0);
                ppc_negx(d, d, 0, 0);
            }
            done(v, d);
            return;
        }
        if (i.op == Op::Eq || i.op == Op::Ne) {
            const u32 a = src(i.a, S0), bb = src(i.b, S1);
            ppc_xorx(R0, a, bb, 0);
            if (i.op == Op::Eq) { ppc_cntlzwx(R0, R0, 0); rlwinm(d, R0, 27, 31, 31); }
            else { ppc_addic(S2, R0, (u32)-1, 0); ppc_subfex(d, S2, R0, 0, 0); }
            done(v, d);
            return;
        }
        const std::pair<u32, u32> t = cond(v);
        li(d, 1);
        uint32_t *yes = bc_fwd(t.first, t.second);
        li(d, 0);
        bind(yes);
        done(v, d);
    }

    // a pure helper: arguments (Val 0 = the immediate `imm`) in r3..; the result into v
    void helper_call(Val v, const void *fn, std::vector<Val> args, uint32_t imm)
    {
        PurpScope ps(P_HELPER);
        const int p = def_pos[v] - 1;
        const std::vector<u32> keep = live_volatile(p, 0);
        // every volatile register an argument or a live value is in goes to its save slot first; the arguments
        // then come from there (r3.. are overwritten in order)
        std::vector<u32> sv = keep;
        for (Val a : args)
            if (a && !is_const[a] && loc[a] >= 0 && loc[a] < SPILL && volatile_reg(loc[a])) sv.push_back((u32)loc[a]);
        std::sort(sv.begin(), sv.end());
        sv.erase(std::unique(sv.begin(), sv.end()), sv.end());
        save(sv);
        cr_save();
        for (size_t q = 0; q < args.size(); q++) {
            const u32 r = R3 + (u32)q;
            const Val a = args[q];
            if (!a) { li32(r, imm); continue; }
            if (is_const[a]) { li32(r, I(a).imm); continue; }
            const int l = loc[a];
            if (l >= SPILL) ppc_lwz(r, RCTX, spill_off(l));
            else if (volatile_reg(l)) ppc_lwz(r, RCTX, save_off((u32)l));
            else mr(r, (u32)l);
        }
        call(fn);
        mr(S0, R3);
        restore(keep);
        cr_restore();
        done(v, S0);
    }

    // a pure helper with I32 arguments (Val 0 = the immediate) in r3.. and F64 arguments in f1..; the result (I32 in
    // r3 or F64 in f1) into v
    // step 6b (ir_interp.h x87_sw_make): w |= PE if s != 0, C1 if e != 0 and e, v of opposite signs (v nonzero when
    // e is: a zero reference with an error fails FBad). Uses cr0, cr1
    void sw_or(u32 w, u32 fs, u32 fv, u32 fe)
    {
        ppc_fcmpu(1, fs, FZERO);
        uint32_t *nope = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
        ppc_ori(w, w, 0x20);
        bind(nope);
        ppc_fcmpu(1, fe, FZERO);
        uint32_t *exact = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
        ppc_fcmpu(0, fv, FZERO);
        ppc_crxor(4 * 1 + CR_LT, 4 * 1 + CR_LT, 4 * 0 + CR_LT);
        uint32_t *same = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
        ppc_ori(w, w, 0x200);
        bind(same);
        bind(exact);
    }
    void fhelper_call(Val v, const void *fn, std::vector<Val> iargs, std::vector<Val> fargs, uint32_t imm)
    {
        const int p = def_pos[v] - 1;
        const std::vector<u32> keep = live_volatile(p, 0);
        std::vector<u32> sv = keep;
        for (Val a : iargs)
            if (a && !is_const[a] && loc[a] >= 0 && loc[a] < SPILL && volatile_reg(loc[a])) sv.push_back((u32)loc[a]);
        for (Val a : fargs)
            if (a && loc[a] >= FREG && loc[a] < SPILL && volatile_loc(loc[a])) sv.push_back((u32)loc[a]);
        std::sort(sv.begin(), sv.end());
        sv.erase(std::unique(sv.begin(), sv.end()), sv.end());
        save(sv);
        cr_save();
        for (size_t q = 0; q < iargs.size(); q++) {
            const u32 r = R3 + (u32)q;
            const Val a = iargs[q];
            if (!a) { li32(r, imm); continue; }
            if (is_const[a]) { li32(r, I(a).imm); continue; }
            const int l = loc[a];
            if (l >= SPILL) ppc_lwz(r, RCTX, spill_off(l));
            else if (volatile_reg(l)) ppc_lwz(r, RCTX, save_off((u32)l));
            else mr(r, (u32)l);
        }
        for (size_t q = 0; q < fargs.size(); q++) {
            const u32 r = 1 + (u32)q;
            const Val a = fargs[q];
            if (!a) { ppc_fmrx(r, FZERO, 0); continue; }
            const int l = loc[a];
            if (l >= FSPILL) ppc_lfd(r, RCTX, fspill_off(l));
            else if (volatile_loc(l)) ppc_lfd(r, RCTX, fsave_off((u32)(l - FREG)));
            else ppc_fmrx(r, (u32)(l - FREG), 0);
        }
        call(fn);
        if (is_f(v)) ppc_fmrx(FS0, 1, 0); else mr(S0, R3);
        restore(keep);
        cr_restore();
        if (is_f(v)) fdone(v, FS0); else done(v, S0);
    }
    static bool arith_kind(uint32_t k) { return k == funit::FK_ADD || k == funit::FK_SUB || k == funit::FK_MUL || k == funit::FK_DIV; }
    bool in_freg(Val v) const { return v && loc[v] >= FREG && loc[v] < SPILL; }
    // FBad's fast test: 2^-126 < |r| <= 2^900 (and for div 2^-126 < |a|) means 0 (ir_interp's fbad: normal r,
    // exponent sums far from underflow). Emits "0 and jump to done_" and returns true, the caller then emitting the
    // exact rules for the rest; false: no fast test (operands not in registers)
    bool fbad_fast(Val v, uint32_t *&done_)
    {
        const Inst &i = I(v);
        if (i.aux == funit::FK_SQRT && in_freg(i.a)) {  // 2^-126 < a <= 2^900, or zero
            const u32 a = (u32)(loc[i.a] - FREG);
            ppc_fcmpu(1, a, FZERO);
            uint32_t *zero = bc_fwd(BO_TRUE, 4 * 1 + CR_EQ);
            ppc_fcmpu(1, a, F_2M126);
            uint32_t *s1 = bc_fwd(BO_FALSE, 4 * 1 + CR_GT);
            ppc_fcmpu(1, a, F_2P900);
            uint32_t *s2 = bc_fwd(BO_TRUE, 4 * 1 + CR_GT);
            bind(zero);
            const u32 d = dst(v);
            li(d, 0);
            done(v, d);
            done_ = b_fwd();
            if (trap_next[v]) trap_ok.push_back(done_), done_ = nullptr;
            bind(s1), bind(s2);
            return true;
        }
        if (!arith_kind(i.aux) || !in_freg(i.a) || !in_freg(i.c) || (i.b && !in_freg(i.b))) return false;
        const u32 a = (u32)(loc[i.a] - FREG), r = (u32)(loc[i.c] - FREG);
        ppc_fabsx(FS0, r, 0);
        ppc_fcmpu(1, FS0, F_2M126);
        uint32_t *s1 = bc_fwd(BO_FALSE, 4 * 1 + CR_GT);  // |r| <= 2^-126 or NaN
        ppc_fcmpu(1, FS0, F_2P900);
        uint32_t *s2 = bc_fwd(BO_TRUE, 4 * 1 + CR_GT);   // |r| > 2^900 (infinite)
        uint32_t *s3 = nullptr;
        if (i.aux == funit::FK_DIV) {
            ppc_fabsx(FS0, a, 0);
            ppc_fcmpu(1, FS0, F_2M126);
            s3 = bc_fwd(BO_FALSE, 4 * 1 + CR_GT);
        }
        const u32 d = dst(v);
        const uint32_t *ok = g_emit;
        li(d, 0);
        done(v, d);
        done_ = b_fwd();
        if (trap_next[v]) trap_ok.push_back(done_), done_ = nullptr;  // F1a.1: not bad -> past the Trap
        // a zero result (12-13, om4: zero products sent fmul to the helper): fbad's exact rules. add / sub: a zero
        // sum of finite operands is exact; mul: a or b zero; div: a zero and |b| <= 2^900 (b infinite: bad)
        bind(s1);
        ppc_fcmpu(1, r, FZERO);
        uint32_t *nz = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
        if (i.aux == funit::FK_ADD || i.aux == funit::FK_SUB) b_to(ok);
        else {
            ppc_fcmpu(1, a, FZERO);
            uint32_t *an = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
            if (i.aux == funit::FK_DIV) {
                ppc_fabsx(FS0, (u32)(loc[i.b] - FREG), 0);
                ppc_fcmpu(1, FS0, F_2P900);
                uint32_t *binf = bc_fwd(BO_TRUE, 4 * 1 + CR_GT);
                b_to(ok);
                bind(binf);
            } else b_to(ok);
            bind(an);
            if (i.aux == funit::FK_MUL) {
                ppc_fcmpu(1, (u32)(loc[i.b] - FREG), FZERO);
                uint32_t *bn = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
                b_to(ok);
                bind(bn);
            }
        }
        bind(nz), bind(s2);
        if (s3) bind(s3);
        return true;
    }
    // x87 / double operations
    bool fp_inst(Val v)
    {
        const Inst &i = I(v);
        const uint32_t t = ftmp_off();
        switch (i.op) {
        case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: {
            const u32 a = fsrc(i.a, FS1), bb = fsrc(i.b, FS2), d = fdst(v);
            if (i.op == Op::FAdd) ppc_faddx(d, a, bb, 0);
            else if (i.op == Op::FSub) ppc_fsubx(d, a, bb, 0);
            else if (i.op == Op::FMul) ppc_fmulx(d, a, bb, 0);
            else ppc_fdivx(d, a, bb, 0);
            fdone(v, d);
            return true;
        }
        case Op::FNeg: case Op::FAbs: {
            const u32 a = fsrc(i.a, FS1), d = fdst(v);
            if (i.op == Op::FNeg) ppc_fnegx(d, a, 0); else ppc_fabsx(d, a, 0);
            fdone(v, d);
            return true;
        }
        case Op::FSqrt: fhelper_call(v, (const void *)h_ir_fop, {Val(0), Val(0), Val(0)}, {i.a}, (uint32_t)i.op); return true;
        case Op::FRoundI: {  // fast: RC nearest (the FPSCR's mode) and |a| < 2^52: (a + c) - c, c = +-2^52
            const u32 cw = src(i.b, S0);
            ppc_andi(R0, cw, 0xC00);
            ppc_cmpi(1, R0, 0, 0);
            uint32_t *slow1 = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
            const u32 a = fsrc(i.a, FS1);
            li32(S2, (uint32_t)(uintptr_t)k_fint);
            ppc_lfd(FS2, S2, 24);           // 2^52
            ppc_fabsx(FS0, a, 0);
            ppc_fcmpu(1, FS0, FS2);
            uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 1 + CR_LT);  // |a| >= 2^52 or NaN
            ppc_fnegx(FS0, FS2, 0);
            ppc_fselx(FS2, a, FS0, FS2, 0);  // c = a >= 0 ? 2^52 : -2^52 (fsel D = A >= 0 ? C : B; c with a's sign)
            const u32 d = fdst(v);            // (FS0 when spilled; may be a's register)
            ppc_faddx(FS0, a, FS2, 0);
            ppc_fsubx(FS0, FS0, FS2, 0);
            ppc_fcmpu(1, FS0, FZERO);  // a zero result has a's sign (frndint(-0.3) = -0; the sum gives +0): a * 0
            uint32_t *nz = bc_fwd(BO_FALSE, 4 * 1 + CR_EQ);
            ppc_fmulx(FS0, a, FZERO, 0);
            bind(nz);
            if (d != FS0) ppc_fmrx(d, FS0, 0);
            fdone(v, d);
            uint32_t *out = b_fwd();
            bind(slow1), bind(slow2);
            fhelper_call(v, (const void *)h_ir_fop, {Val(0), i.b, i.b}, {i.a}, (uint32_t)i.op);
            bind(out);
            return true;
        }
        case Op::FFromI64: fhelper_call(v, (const void *)h_ir_fop, {Val(0), i.a, i.b}, {Val(0)}, (uint32_t)i.op); return true;
        case Op::FErrV: {  // ir_ferr_value inline (operands in registers), else the helper
            const bool arith = arith_kind(i.aux);
            if (!in_freg(i.a) || !in_freg(i.c) || (arith && !in_freg(i.b))) {
                fhelper_call(v, (const void *)h_ir_ferrv, {Val(0)}, {i.a, i.b, i.c}, i.aux);
                return true;
            }
            const u32 a = (u32)(loc[i.a] - FREG), bb = arith ? (u32)(loc[i.b] - FREG) : 0, r = (u32)(loc[i.c] - FREG), d = fdst(v);
            switch (i.aux) {
            case funit::FK_ADD: case funit::FK_SUB: {
                u32 y = bb;
                if (i.aux == funit::FK_SUB) ppc_fnegx(FS2, bb, 0), y = FS2;
                ppc_fsubx(FS0, r, a, 0);    // t1 = r - a
                ppc_fsubx(FS1, r, FS0, 0);  // t2 = r - t1
                ppc_fsubx(FS1, a, FS1, 0);  // t3 = a - t2
                ppc_fsubx(FS0, y, FS0, 0);  // t4 = y - t1
                ppc_faddx(d, FS1, FS0, 0);
                break;
            }
            case funit::FK_MUL: ppc_fmsubx(d, a, r, bb, 0); break;   // a*b - r
            case funit::FK_DIV: ppc_fnmsubx(d, r, a, bb, 0); break;  // a - r*b
            case funit::FK_SQRT: ppc_fnmsubx(d, r, a, r, 0); break;  // a - r*r
            default: ppc_fsubx(d, a, r, 0); break;                   // tof32, toint: a - r
            }
            fdone(v, d);
            return true;
        }
        case Op::X87Mat: {  // aux 1: a b | PE, C1 from b, c, d (s, v, e)
            const u32 w = src(i.a, S0);
            mr(S1, w);
            sw_or(S1, fsrc(i.b, FS0), fsrc(i.c, FS1), fsrc(i.d, FS2));
            const u32 d = dst(v);
            mr(d, S1);
            done(v, d);
            return true;
        }
        case Op::FBad: {
            uint32_t *done_ = nullptr;
            if (fbad_fast(v, done_)) {  // the exact rules when the fast test does not settle it
                fhelper_call(v, (const void *)h_ir_fbad, {Val(0)}, {i.a, i.b, i.c}, i.aux);
                if (done_) bind(done_);
            } else fhelper_call(v, (const void *)h_ir_fbad, {Val(0)}, {i.a, i.b, i.c}, i.aux);
            return true;
        }
        case Op::FToI32: {  // (int32_t)a: fctiwz, as the helper's cast compiles on PowerPC
            const u32 a = fsrc(i.a, FS1), d = dst(v);
            ppc_fctiwzx(FS0, a, 0);
            ppc_stfd(FS0, RCTX, t);
            ppc_lwz(d, RCTX, t + 4);
            done(v, d);
            return true;
        }
        case Op::FToI64Hi: case Op::FToI64Lo:
            fhelper_call(v, (const void *)h_ir_fint, {Val(0)}, {i.a, Val(0)}, (uint32_t)i.op);
            return true;
        case Op::FRangeBad: {  // fast: |a| below the size's bound (NaN fails the compare); else h_ir_fint(op | aux << 8, ...)
            const u32 a = fsrc(i.a, FS1);
            li32(S2, (uint32_t)(uintptr_t)&k_fint[i.aux == 4 ? 0 : i.aux == 2 ? 1 : 2]);
            ppc_fabsx(FS1, a, 0);
            ppc_lfd(FS2, S2, 0);
            ppc_fcmpu(1, FS1, FS2);
            if (trap_next[v]) trap_ok.push_back(bc_fwd(BO_TRUE, 4 * 1 + CR_LT));  // F1a.1: in range -> past the Trap
            uint32_t *s1 = trap_next[v] ? nullptr : bc_fwd(BO_FALSE, 4 * 1 + CR_LT);
            uint32_t *out = nullptr;
            if (s1) {
                const u32 d = dst(v);
                li(d, 0);
                done(v, d);
                out = b_fwd();
            }
            if (s1) bind(s1);
            fhelper_call(v, (const void *)h_ir_fint, {Val(0)}, {i.a, Val(0)}, (uint32_t)i.op | i.aux << 8);
            if (out) bind(out);
            return true;
        }
        case Op::F32StBad: {  // fast: the float's exponent 1..254 (normal, finite) is never bad (ir_interp)
            const u32 bits = src(i.b, S1);
            rlwinm(S0, bits, 9, 24, 31);
            ppc_addic(S0, S0, (u32)(-1) & 0xFFFF, 0);
            ppc_cmpli(1, S0, 0xFD, 0);
            if (trap_next[v]) {  // F1a.1: a normal finite float -> past the Trap; else the helper decides
                trap_ok.push_back(bc_fwd(BO_FALSE, 4 * 1 + CR_GT));
                fhelper_call(v, (const void *)h_ir_fint, {Val(0), i.b}, {i.a, Val(0)}, (uint32_t)i.op);
                return true;
            }
            uint32_t *slow = bc_fwd(BO_TRUE, 4 * 1 + CR_GT);
            const u32 d = dst(v);
            li(d, 0);
            done(v, d);
            uint32_t *out = b_fwd();
            bind(slow);
            fhelper_call(v, (const void *)h_ir_fint, {Val(0), i.b}, {i.a, Val(0)}, (uint32_t)i.op);
            bind(out);
            return true;
        }
        case Op::FFromF32: {
            const u32 a = src(i.a, S0), d = fdst(v);
            ppc_stw(a, RCTX, t);
            ppc_lfs(d, RCTX, t);
            fdone(v, d);
            return true;
        }
        case Op::FFromF64: {
            const u32 a = src(i.a, S0), bb = src(i.b, S1), d = fdst(v);
            ppc_stw(a, RCTX, t);
            ppc_stw(bb, RCTX, t + 4);
            ppc_lfd(d, RCTX, t);
            fdone(v, d);
            return true;
        }
        case Op::FFromI32: {  // (2^52 + 2^31 + x) as a double's bits, minus the magic
            if (is_const[i.a] && I(i.a).imm == 0) { const u32 d = fdst(v); ppc_fmrx(d, FZERO, 0); fdone(v, d); return true; }
            const u32 a = src(i.a, S0), d = fdst(v);
            ppc_xoris(R0, a, 0x8000);
            ppc_stw(R0, RCTX, t + 4);
            ppc_addis(R0, 0, 0x4330);
            ppc_stw(R0, RCTX, t);
            ppc_lfd(FS1, RCTX, t);
            li32(S2, (uint32_t)(uintptr_t)&k_i32_magic);
            ppc_lfd(FS2, S2, 0);
            ppc_fsubx(d, FS1, FS2, 0);
            fdone(v, d);
            return true;
        }
        case Op::FToF32: {
            const u32 a = fsrc(i.a, FS1), d = dst(v);
            ppc_frspx(FS1, a, 0);
            ppc_stfs(FS1, RCTX, t);
            ppc_lwz(d, RCTX, t);
            done(v, d);
            return true;
        }
        case Op::FHi: case Op::FLo: {
            const u32 a = fsrc(i.a, FS1), d = dst(v);
            ppc_stfd(a, RCTX, t);
            ppc_lwz(d, RCTX, i.op == Op::FHi ? t : t + 4);
            done(v, d);
            return true;
        }
        case Op::FCmp: {  // aux 0: C3 (equal) / C0 (less); aux 1: ZF / CF
            const u32 a = fsrc(i.a, FS1), bb = fsrc(i.b, FS2);
            ppc_fcmpu(0, a, bb);
            li(S2, i.aux ? F_ZF : 0x4000);
            uint32_t *eq = bc_fwd(BO_TRUE, CR_EQ);
            li(S2, i.aux ? F_CF : 0x100);
            uint32_t *lt = bc_fwd(BO_TRUE, CR_LT);
            li(S2, 0);
            bind(eq), bind(lt);
            done(v, S2);
            return true;
        }
        case Op::FOk: {  // 1: a normal double or zero
            const u32 a = fsrc(i.a, FS1);
            ppc_stfd(a, RCTX, t);
            ppc_lwz(S0, RCTX, t);
            ppc_lwz(S1, RCTX, t + 4);
            rlwinm(R0, S0, 12, 21, 31);
            ppc_addic(R0, R0, 0xFFFF, 0);
            li(S2, 1);
            ppc_cmpli(0, R0, 0x7FD, 0);
            uint32_t *normal = bc_fwd(BO_FALSE, CR_GT);
            rlwinm(S0, S0, 0, 1, 31);
            ppc_orx(R0, S0, S1, 1);
            uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
            li(S2, 0);
            bind(normal), bind(zero);
            done(v, S2);
            return true;
        }
        case Op::F32Bad: {  // NaN, infinity or denormal single bits
            const u32 a = src(i.a, S0);
            rlwinm(R0, a, 9, 24, 31);
            ppc_addic(R0, R0, 0xFFFF, 0);
            if (trap_next[v]) {  // F1a.1: normal or zero -> past the Trap; else 1
                ppc_cmpli(0, R0, 0xFD, 0);
                trap_ok.push_back(bc_fwd(BO_FALSE, CR_GT));
                ppc_rlwinmx(R0, a, 0, 1, 31, 1);
                trap_ok.push_back(bc_fwd(BO_TRUE, CR_EQ));
                const u32 d = dst(v);
                li(d, 1);
                done(v, d);
                return true;
            }
            li(S2, 0);
            ppc_cmpli(0, R0, 0xFD, 0);
            uint32_t *normal = bc_fwd(BO_FALSE, CR_GT);
            ppc_rlwinmx(R0, a, 0, 1, 31, 1);
            uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
            li(S2, 1);
            bind(normal), bind(zero);
            done(v, S2);
            return true;
        }
        case Op::F64Bad: {
            const u32 a = src(i.a, S0), lo = src(i.b, S1);
            rlwinm(R0, a, 12, 21, 31);
            ppc_addic(R0, R0, 0xFFFF, 0);
            if (trap_next[v]) {  // F1a.1: normal or zero -> past the Trap; else 1
                ppc_cmpli(0, R0, 0x7FD, 0);
                trap_ok.push_back(bc_fwd(BO_FALSE, CR_GT));
                rlwinm(R0, a, 0, 1, 31);
                ppc_orx(R0, R0, lo, 1);
                trap_ok.push_back(bc_fwd(BO_TRUE, CR_EQ));
                const u32 d = dst(v);
                li(d, 1);
                done(v, d);
                return true;
            }
            li(S2, 0);
            ppc_cmpli(0, R0, 0x7FD, 0);
            uint32_t *normal = bc_fwd(BO_FALSE, CR_GT);
            rlwinm(R0, a, 0, 1, 31);
            ppc_orx(R0, R0, lo, 1);
            uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
            li(S2, 1);
            bind(normal), bind(zero);
            done(v, S2);
            return true;
        }
        case Op::I64Big: {  // |hi:lo| > 2^53: hi + 2^21 (unsigned) > 2^22, or exactly +-2^53 with lo != 0 / -2^53 - x
            // F1a.1 fast path: -2^21 <= hi < 2^21 -> |v| <= 2^53, never big (tier 1's fild m64 test); else the helper
            const u32 hi = src(i.a, S0);
            ppc_addis(R0, hi, 0x0020);
            ppc_rlwinmx(R0, R0, 10, 22, 31, 1);
            uint32_t *out = nullptr;
            if (trap_next[v]) trap_ok.push_back(bc_fwd(BO_TRUE, CR_EQ));
            else {
                uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
                const u32 d = dst(v);
                li(d, 0);
                done(v, d);
                out = b_fwd();
                bind(slow);
            }
            fhelper_call(v, (const void *)h_ir_i64big, {i.a, i.b}, {}, 0);
            if (out) bind(out);
            return true;
        }
        default: break;
        }
        why = "fp op " + std::to_string((int)i.op);
        return false;
    }

    // ---- memory ----
    u32 ram_bits() const { return (u32)__builtin_ctz(j.ram_size); }
    void load(Val v)
    {
        const Inst &i = I(v);
        const unsigned n = i.aux & 0xFF;
        const u32 a = src(i.a, S1), d = dst(v);
        const u32 me = 31 - ram_bits();
        uint32_t *br = nullptr, *site = nullptr;
        u32 ix = S2;
        if (j.fastmem && !(g_stress & 2)) {
            if (j.jit->direct_t2(marks[cur_mark].eip) && !j.jit->unit_masked(f.entry)) ix = a;
            else {
                rlwinm(S2, a, 0, 4, 31);
                if (j.views) ppc_rlwimix(S2, a, 28, 4, 4, 0);
            }
            site = here();
        } else {
            ppc_rlwinmx(R0, a, 0, j.views ? 0 : 1, me, 1);
            br = g_stress & 2 ? bc_fwd(BO_ALWAYS, 0) : bc_fwd(BO_FALSE, CR_EQ);
            rlwinm(S2, a, 0, me + 1, 31);
        }
        if (n == 4) ppc_lwbrx(d, RRAM, ix);
        else if (n == 2) ppc_lhbrx(d, RRAM, ix);
        else ppc_lbzx(d, RRAM, ix);
        if (ix != S2) Tier2::direct_site(*j.jit, site, marks[cur_mark].eip, f.entry);
        later.push_back({0, br, nullptr, def_pos[v] - 1, cur_mark, v, i.a, 0, n, store_in_insn, site, cur_blk, 0});
        done(v, d);
        later.back().back = here();
    }
    // d = the RRAM offset of a (RAM, perhaps through the mirror; window views: the mirror is the physical view)
    void ram_index(u32 d, u32 a)
    {
        if (!j.views) { rlwinm(d, a, 0, 32 - ram_bits(), 31); return; }
        rlwinm(d, a, 0, 4, 31);
        ppc_rlwimix(d, a, 28, 4, 4, 0);
    }
    void store(Val v)
    {
        const Inst &i = I(v);
        const unsigned n = i.aux & 0xFF;
        const u32 a = src(i.a, S1), x = src(i.b, S0);
        const u32 me = 31 - ram_bits();
        ppc_rlwinmx(R0, a, 0, j.views && !j.jit->mirror_inline ? 0 : 1, me, 1);  // RAM, the mirror bit aside
        uint32_t *br = g_stress & 2 ? bc_fwd(BO_ALWAYS, 0) : bc_fwd(BO_FALSE, CR_EQ);
        ram_index(S2, a);
        rlwinm(R0, S2, 20, j.views ? 16 : 12, 31);
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(1, R0, 0, 0);
        uint32_t *br2 = bc_fwd(BO_FALSE, CR1_EQ);
        if (j.code_protect) ppc_addis(S2, S2, j.heap_hi & 0xFFFF);
        if (n == 4) ppc_stwbrx(x, RRAM, S2);
        else if (n == 2) ppc_sthbrx(x, RRAM, S2);
        else ppc_stbx(x, RRAM, S2);
        later.push_back({1, br, here(), def_pos[v] - 1, cur_mark, i.b, i.a, 0, n, store_in_insn, nullptr, cur_blk, 0});
        later.push_back({1, br2, here(), def_pos[v] - 1, cur_mark, i.b, i.a, 0, n, store_in_insn, nullptr, cur_blk, 0});
        store_in_insn = true;
    }
    // step 5a: the slow path through the shared routine (it keeps the volatile registers): no liveness scan, ~15 words
    void emit_slow_shared(const Deferred &df)
    {
        count_site((uint8_t)df.kind, marks[(size_t)df.mark].eip);
        if (df.store_before) { ppc_mfcr(R0); ppc_stw(R0, RCTX, save_off(0)); }  // cr7 of the stores before
        const u32 a = src(df.a, S1);
        mr(S2, a);
        if (df.kind == 1) {
            const u32 v = src(df.v, S0);
            mr(R0, v);
            li32(S0, (uint32_t)(uintptr_t)b);
        }
        li(S1, (int32_t)df.n);
        {
            uint32_t *p = g_emit;
            ppc_bx(0, 0, 1);  // bl
            patch(p, slow_fn[df.kind]);
        }
        ppc_lbz(R0, RCPU, OFF_FAULT);
        ppc_cmpi(1, R0, 0, 0);
        uint32_t *flt = bc_fwd(BO_FALSE, CR1_EQ);
        if (df.kind == 1) ppc_cmpi(7, S0, 0, 0);  // cr7.eq = 0: the store hit the unit's code
        else ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);
        if (df.store_before) {  // and with cr7 as the stores before left it
            ppc_lwz(R0, RCTX, save_off(0));
            rlwinm(R0, R0, 4, 0, 31);
            ppc_mtcrf(0x02, R0);
            ppc_crand(CR7_EQ, CR7_EQ, 4 * 6 + CR_EQ);
        }
        if (df.kind == 0) done(df.v, S0);
        b_to(df.back);
        bind(flt);
        fault_exit(df.mark, df.blk);
    }
    void emit_slow(const Deferred &df)
    {
        if (j.deopt && df.kind <= 1 && !slow_fn[df.kind]) {  // the routine, once per unit, jumped over
            uint32_t *over = b_fwd();
            slow_fn[df.kind] = g_emit;
            emit_slow_routine(df.kind == 1, j.jit->mirror_inline ? j.jit->seg_window() : Jit::SegWindow{nullptr, 0, 0},
                              j.jit->mirror_ram_inline() ? j.ram_size : 0, j.views);
            bind(over);
        }
        if (df.br) bind(df.br);
        if (df.site) {
            (*j.fault_sites)[(uint32_t)(uintptr_t)df.site] = (uint32_t)(uintptr_t)here();
            fsites.push_back((uint32_t)(uintptr_t)df.site);
        }
        if (j.deopt) return emit_slow_shared(df);
        const std::vector<u32> keep = live_volatile(df.pos, df.kind == 0 ? df.v : 0);
        // operands into scratch first (r3.. are overwritten next): address in r12, value in r0
        const u32 a = src(df.a, S1);
        mr(S2, a);
        if (df.kind == 1) mr(R0, src(df.v, S0));
        save(keep);
        if (df.store_before) { ppc_mfcr(S0); ppc_stw(S0, RCTX, save_off(0)); }  // cr7 of the stores before
        mr(R4, S2);
        if (df.kind == 0) {
            li(R5, (int32_t)df.n);
            mr(R3, RCPU);
            count_site(0, marks[(size_t)df.mark].eip);
            call((const void *)h_read);
        } else {
            mr(R5, R0);
            li(R6, (int32_t)df.n);
            li32(R7, (uint32_t)(uintptr_t)b);
            mr(R3, RCPU);
            count_site(1, marks[(size_t)df.mark].eip);
            call((const void *)h_write);
        }
        ppc_lbz(R0, RCPU, OFF_FAULT);
        ppc_cmpi(1, R0, 0, 0);
        uint32_t *flt = bc_fwd(BO_FALSE, CR1_EQ);
        mr(S0, R3);
        if (df.kind == 1) ppc_cmpi(7, S0, 0, 0);  // cr7.eq = 0: the store hit the unit's code
        else ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);
        if (df.store_before) {  // and with cr7 as the stores before left it
            ppc_lwz(R0, RCTX, save_off(0));
            rlwinm(R0, R0, 4, 0, 31);   // the saved cr7 field into cr6's place
            ppc_mtcrf(0x02, R0);
            ppc_crand(CR7_EQ, CR7_EQ, 4 * 6 + CR_EQ);
        }
        restore(keep);
        if (df.kind == 0) done(df.v, S0);
        b_to(df.back);
        // a fault: the instruction did not happen (its state map); Cpu::fault is set
        bind(flt);
        restore(keep);
        fault_exit(df.mark, df.blk);
    }
    // step 5a: a site's descriptor (Block::deopt) for the shared deopt routine; null: a value without a place (the
    // site writes back inline) or the routine is off
    Jit::Block::DeoptSite *site(uint32_t map, uint32_t eip, int32_t back, uint32_t code)
    {
        if (!j.deopt) return nullptr;
        Jit::Block::DeoptSite s;
        s.eip = eip, s.back = back, s.code = code, s.owner = b;
        if (map)
            for (auto &e : f.maps[map - 1]) {
                const Val v = e.second;
                Jit::Block::DeoptEnt d{(uint16_t)e.first, 0, 0, 0};
                const int l = loc[v];
                if (is_f(v)) {
                    if (l >= FSPILL) d.kind = Jit::Block::DE_FSPILL, d.imm = (uint32_t)(l - FSPILL);
                    else if (l >= FREG && l < SPILL) d.kind = Jit::Block::DE_FPR, d.reg = (uint8_t)(l - FREG);
                    else return deopt_inline++, nullptr;
                } else if (is_const[v]) d.kind = Jit::Block::DE_CONST, d.imm = I(v).imm;
                else if (l >= SPILL) d.kind = Jit::Block::DE_SPILL, d.imm = (uint32_t)(l - SPILL);
                else if (l >= 0) d.kind = Jit::Block::DE_GPR, d.reg = (uint8_t)l;
                else return deopt_inline++, nullptr;
                s.map.push_back(d);
            }
        b->deopt.push_back(std::move(s));
        return &b->deopt.back();
    }
    unsigned deopt_inline = 0;  // sites left inline (a value without a place)
    void deopt_jump(const Jit::Block::DeoptSite *s)  // through CTR: the routine may be beyond b's 32 MB
    {
        li32(R12, (uint32_t)(uintptr_t)s);
        li32(R0, (uint32_t)(uintptr_t)j.deopt);
        mtctr(R0);
        bctr();
    }
    const uint32_t *slow_fn[2] = {};  // this unit's copies of the slow-memory routine (read, write)
    // the instruction at marks[m] faulted (its effects did not happen): write its map back and leave with EXIT_FAULT;
    // it is charged, as tier 1 and the interpreter count a faulting instruction
    void fault_exit(int m, int blk)
    {
        const MarkInfo &mk = marks[(size_t)m];
        const int32_t back = (int32_t)(f.blocks[(size_t)blk].ninsn - (uint32_t)mk.k - 1);
        if (const Jit::Block::DeoptSite *s = site(mk.map, mk.eip, back, EXIT_FAULT)) return deopt_jump(s);
        writeback(mk.map);
        leave(back, mk.eip, EXIT_FAULT);
    }

    // ---- the interpreter ----
    const Insn *insn(uint32_t eip)
    {
        const uint8_t *h = c->mem->translate(eip, 15);
        Insn in{};
        if (!h || decode(h, 15, in) != DecodeResult::OK) return nullptr;
        if (b->insns.size() >= b->insns.capacity()) return nullptr;
        b->insns.push_back(in);
        return &b->insns.back();
    }
    // step 6: rep movs / stos inline when short (tier 1's string_op S1 path, the same rules): DF clear, 1..256 bytes,
    // both ranges plain RAM, no code / watch on the destination's pages; an element loop, forward, each element read
    // then written (overlaps as on x86). Guest registers are canonical here (r14-r21: the helper's writeback); the
    // volatile registers are saved. Returns the branch to take when done (bind after the helper), else nullptr
    uint32_t *short_string(const Insn &in, bool movs)
    {
        const unsigned size = (in.op & 1) ? in.opsize : 1;
        if ((size != 1 && size != 4) || j.views || in.rep != 0xF3) return nullptr;
        const u32 me = 31 - ram_bits(), sh = size == 4 ? 2 : 0;
        const u32 ECXr = RG0 + 1, ESIr = RG0 + 6, EDIr = RG0 + 7, EAXr = RG0;
        std::vector<uint32_t *> slow;
        ppc_lwz(R0, RCPU, OFF_EFLAGS);
        ppc_andi(R0, R0, 0x400);  // DF
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        ppc_addi(R3, ECXr, (u32)-1);
        ppc_cmpli(0, R3, (256u >> sh) - 1, 0);  // 1..256 bytes (ECX 0 wraps: the helper)
        slow.push_back(bc_fwd(BO_TRUE, CR_GT));
        if (sh) rlwinm(R4, ECXr, sh, 0, 31 - sh);
        else mr(R4, ECXr);
        ppc_addi(R4, R4, (u32)-1);  // bytes - 1
        auto range = [&](u32 off, u32 end, u32 r) {  // off: the RAM offset (mirror bit folded), end: its last byte
            rlwinm(off, r, 0, 1, 31);
            ppc_addx(end, off, R4, 0, 0);
            ppc_rlwinmx(R0, end, 0, 0, me, 1);  // cr0.eq: the last byte inside RAM (so the first too)
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        };
        range(R5, R6, EDIr);
        // the destination's first and last page: no JIT code, no armed watch (not a loop over {R5, R6}: GCC 11 dropped the
        // list's stores as dead)
        auto page = [&](u32 p) {
            rlwinm(R0, p, 20, 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        };
        page(R5), page(R6);
        if (movs) range(R7, R8, ESIr);
        ppc_addx(R5, R5, RRAM, 0, 0);
        if (j.code_protect) ppc_addis(R5, R5, j.heap_hi & 0xFFFF);  // stores through the heap mapping
        if (movs) ppc_addx(R7, R7, RRAM, 0, 0);
        li(R10, 0);
        mtctr(ECXr);
        uint32_t *loop = here();
        if (movs) {
            if (size == 4) { ppc_lwzx(R0, R7, R10); ppc_stwx(R0, R5, R10); }  // bytes as they are (little-endian both ends)
            else { ppc_lbzx(R0, R7, R10); ppc_stbx(R0, R5, R10); }
        } else {
            if (size == 4) ppc_stwbrx(EAXr, R5, R10);
            else ppc_stbx(EAXr, R5, R10);
        }
        ppc_addi(R10, R10, size);
        patch(bc_fwd(16, 0), loop);  // bdnz
        ppc_addi(R4, R4, 1);  // bytes
        ppc_addx(EDIr, EDIr, R4, 0, 0);
        if (movs) ppc_addx(ESIr, ESIr, R4, 0, 0);
        li(ECXr, 0);
        uint32_t *done_ = b_fwd();
        for (uint32_t *p : slow) bind(p);
        return done_;
    }
    // SSE instructions (Op::Interp: every guest register, the flags and XMM are canonical, the live volatile registers
    // saved) through the emitter tier 1 uses; false: nothing emitted, the interpreter
    struct SseHost {
        Emitter &e;
        const Insn *insn;
        int pos;
        static constexpr u32 A = R8, D = R9;
        void ea(const Insn &in) { e.guest_ea(in, A); }
        void fast_range(u32 a, unsigned n, bool store, std::vector<uint32_t *> &slow) { e.guest_range(a, n, store, slow); }
        void load4(std::vector<uint32_t *> &slow) { fast_range(A, 4, false, slow), ppc_lwbrx(D, RRAM, R12); }
        void store4(std::vector<uint32_t *> &slow) { fast_range(A, 4, true, slow), ppc_stwbrx(D, RRAM, R12); }
        u32 def(unsigned n) { return RG0 + n; }
        void flags_set() {}
        void call(const void *fn) { jit::call(fn); }
        void interp(const Insn &)
        {
            e.interp_call(insn, e.cur_k, e.cur_blk);
            ppc_cmpi(0, R3, 0, 0);
            e.later.push_back({4, bc_fwd(BO_FALSE, CR_EQ), nullptr, pos, e.cur_mark, 0, 0, 0, 0, false, nullptr, e.cur_blk, e.cur_k});
        }
    };
    bool sse_inline(const Insn &in, int pos)
    {
        if (in.op < 0x100 || in.adsize != 4 || in.lock || g_stress & 2) return false;
        SseHost h{*this, &in, pos};
        return SseEmit<SseHost>(h).emit(in);
    }
    void guest_ea(const Insn &in, u32 d)
    {
        bool have = in.base >= 0;
        if (have) mr(d, RG0 + (u32)in.base);
        if (in.index >= 0) {
            const u32 sh = (u32)__builtin_ctz(in.scale), x = have ? R12 : d;
            rlwinm(x, RG0 + (u32)in.index, sh, 0, 31 - sh);
            if (have) ppc_addx(d, d, R12, 0, 0);
            have = true;
        }
        if (have) addi32(d, d, in.disp);
        else li32(d, (uint32_t)in.disp);
        if (in.seg != SEG_NONE) {
            ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg);
            ppc_addx(d, d, R0, 0, 0);
        }
    }
    // r12 = the RRAM offset of [a, a + n) in plain RAM (stores: no code or watch on its pages, the heap mapping)
    void guest_range(u32 a, unsigned n, bool store, std::vector<uint32_t *> &slow)
    {
        const u32 me = 31 - ram_bits();
        auto one = [&](u32 r) {
            ppc_rlwinmx(R0, r, 0, j.views && !j.jit->mirror_inline ? 0 : 1, me, 1);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            ram_index(R12, r);
            if (!store) return;
            rlwinm(R0, R12, 20, j.views ? 16 : 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        };
        if (n > 1) ppc_addi(R11, a, n - 1), one(R11);
        one(a);
        if (store && j.code_protect) ppc_addis(R12, R12, j.heap_hi & 0xFFFF);
    }
    // r3 = h_interp(c, exact budget before instruction k, b, insn); guest registers through Cpu
    // len_rep: rep movs / stos through the string helper (tier 1's h_string: len | element size << 8 | rep << 16)
    void interp_call(const Insn *in, int k, int blk, uint32_t len_rep = 0)
    {
        sync();
        mr(R3, RCPU);
        addi32(R4, RBUDGET, (int32_t)(f.blocks[(size_t)blk].ninsn - (uint32_t)k));
        li32(R5, (uint32_t)(uintptr_t)b);
        li32(R6, (uint32_t)(uintptr_t)in);
        if (len_rep) li32(R7, len_rep);
        call(len_rep ? (const void *)h_string : (const void *)h_interp);
        reload();
    }
    // after h_interp in a stub: leave (0: at Cpu::eip; 1: fault; 2: the unit was dropped)
    void interp_leave(int k, int blk)
    {
        PurpScope ps(P_INTERP);
        const int32_t back = (int32_t)(f.blocks[(size_t)blk].ninsn - (uint32_t)k - 1);
        if (back) addi32(RBUDGET, RBUDGET, back);
        ppc_xori(R0, R3, 1);
        ppc_cntlzwx(R0, R0, 0);
        rlwinm(R3, R0, 27, 31, 31);  // 1: EXIT_FAULT, else EXIT_DISPATCH (Cpu::eip is the next instruction)
        b_to(j.exit);
    }

    // ---- exits ----
    void static_exit(uint32_t target)
    {
        PurpScope ps(P_EXIT);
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
        b_to(j.exit);
    }
    void dynamic_exit(u32 r)
    {
        PurpScope ps(P_RET_LOOKUP);
        mr(S0, r);  // r3 / r4 / r5 are used below
        r = S0;
        ppc_stw(r, RCPU, OFF_EIP);
        rlwinm(R3, r, 20, 12, 31);
        ppc_xorx(R3, R3, r, 0);
        rlwinm(R3, R3, 2, 16, 29);
        li32(R4, (uint32_t)(uintptr_t)j.fast);
        ppc_lwzx(R4, R4, R3);
        ppc_cmpi(0, R4, 0, 0);
        uint32_t *m1 = bc_fwd(BO_TRUE, CR_EQ);
        ppc_lwz(R5, R4, BLOCK_EIP);
        ppc_cmpl(0, R5, r, 0);
        uint32_t *m2 = bc_fwd(BO_FALSE, CR_EQ);
        ppc_lwz(R12, R4, BLOCK_CODE);
        mtctr(R12);
        bctr();
        bind(m1), bind(m2);
        // item 7: the pair's other way (ix ^ 1)
        ppc_xori(R3, R3, 4);
        li32(R4, (uint32_t)(uintptr_t)j.fast);
        ppc_lwzx(R4, R4, R3);
        ppc_cmpi(0, R4, 0, 0);
        uint32_t *miss3 = bc_fwd(BO_TRUE, CR_EQ);
        ppc_lwz(R5, R4, BLOCK_EIP);
        ppc_cmpl(0, R5, r, 0);
        uint32_t *miss4 = bc_fwd(BO_FALSE, CR_EQ);
        ppc_lwz(R12, R4, BLOCK_CODE);
        mtctr(R12);
        bctr();
        bind(miss3);
        bind(miss4);
        li(R3, EXIT_DISPATCH);
        b_to(j.exit);
    }
    void branch_to(int blk)
    {
        if (label[(size_t)blk]) b_to(label[(size_t)blk]);
        else fwd[(size_t)blk].push_back(b_fwd());
    }
    void edge(int to, const std::vector<Val> &args)
    {
        std::vector<Move> moves;
        const IrBlock &tb = f.blocks[(size_t)to];
        for (size_t q = 0; q < args.size(); q++)
            if (loc[tb.params[q]] >= 0) moves.push_back({loc[tb.params[q]], args[q]});
        parallel(moves);
        branch_to(to);
    }

    // ---- one instruction ----
    // what an op's words are for (code dumps: ppc_asm.h Purp); Get / Put by the location's class
    static uint8_t loc_purp(uint32_t l, uint8_t gpr)  // gpr: P_RELOAD_GPR or P_COMMIT_GPR; then flags, then FPU
    {
        using namespace funit;
        if (l < L_FLAGS) return gpr;
        if (l == L_FLAGS || l == L_DF || (l >= L_LFK && l <= L_EFL)) return (uint8_t)(gpr + 1);
        return (uint8_t)(gpr + 2);
    }
    static uint8_t op_purp(const Inst &i)
    {
        switch (i.op) {
        case Op::Get: return loc_purp(i.aux, P_RELOAD_GPR);
        case Op::Put: return loc_purp(i.aux, P_COMMIT_GPR);
        case Op::Trap: case Op::DivSBad: case Op::FBad: case Op::FOk: case Op::F32Bad: case Op::F64Bad: case Op::F32StBad:
        case Op::I64Big: case Op::FRangeBad: return P_GUARD;
        case Op::FErrV: case Op::X87St: case Op::X87Mat: return P_X87_STATUS;
        case Op::Interp: case Op::Helper: return P_INTERP;
        default: return P_BODY;
        }
    }
    bool inst(Val v)
    {
        const Inst &i = I(v);
        if (fused[v]) return true;
        PurpScope ps_op(op_purp(i));
        const int p = def_pos[v] - 1;
        (void)p;
        switch (i.op) {
        case Op::Mark: {
            const int m = mark_of_val[v];
            if (store_in_insn) {  // the instruction before wrote: the unit's code? (cr7.eq = 0)
                uint32_t *br = bc_fwd(BO_FALSE, CR7_EQ);
                later.push_back({3, br, nullptr, def_pos[v] - 1, m, 0, 0, 0, 0, false, nullptr, cur_blk, 0});
            }
            cur_mark = m, cur_k = marks[(size_t)m].k, store_in_insn = false;
            if (j.pc_map) {  // sampler: the guest opcode from here
                Insn gi{};
                const uint8_t *h = c->mem->translate(marks[(size_t)m].eip, 15);
                if (h && decode(h, 15, gi) == DecodeResult::OK)
                    b->pc_ops.push_back({(uint16_t)std::min<size_t>(g_emit - b->code, 0xFFFF), (uint16_t)(gi.op & 0x1FF)});
                b->pc_eip.push_back({(uint16_t)std::min<size_t>(g_emit - b->code, 0xFFFF), marks[(size_t)m].eip});
            }
            return true;
        }
        case Op::Const: case Op::Param: return true;
        case Op::Get: {
            using namespace funit;
            if (loc[v] < 0) return true;
            if (i.aux >= L_X87 && i.aux < L_X87 + 8) {
                const u32 d = fdst(v);
                get_slot(i.aux - L_X87, d);
                fdone(v, d);
                return true;
            }
            const u32 d = dst(v);
            if (i.aux < L_FLAGS) mr(d, RG0 + i.aux);
            else if (i.aux == L_LFK) ppc_lwz(d, RCPU, OFF_LFK);
            else if (i.aux == L_LFA) ppc_lwz(d, RCPU, OFF_LFA);
            else if (i.aux == L_LFB) ppc_lwz(d, RCPU, OFF_LFB);
            else if (i.aux == L_LFR) ppc_lwz(d, RCPU, OFF_LFR);
            else if (i.aux == L_EFL) { ppc_lwz(d, RCPU, OFF_EFLAGS); ppc_andi(d, d, F_ARITH); }
            else if (i.aux == L_DF) { ppc_lwz(d, RCPU, OFF_EFLAGS); rlwinm(d, d, 22, 31, 31); }
            else if (i.aux >= L_MM && i.aux < L_MM + 16) ppc_lwz(d, RCPU, mm_off(i.aux));
            else if (i.aux == L_MMXS) { ppc_lbz(d, RCPU, OFF_FTOP); ppc_lbz(R0, RCPU, OFF_FEMPTY); ppc_rlwimix(d, R0, 8, 16, 23, 0); }
            else if (i.aux == L_MMSE) li(d, 0);
            else get_x87(i.aux, d);
            done(v, d);
            return true;
        }
        case Op::Put:
            if (i.aux >= funit::L_X87 && i.aux < funit::L_X87 + 8) put_slot(i.aux - funit::L_X87, fsrc(i.a, FS1));
            else if (i.aux < funit::L_FLAGS) move_to((int)(RG0 + i.aux), i.a);
            else put_mem(i.aux, src(i.a, S0));
            return true;
        case Op::SegBase: { const u32 d = dst(v); ppc_lwz(d, RCPU, OFF_SEGBASE + 4 * i.aux); done(v, d); return true; }
        case Op::SegSel: { const u32 d = dst(v); ppc_lhz(d, RCPU, OFF_SEL + 2 * i.aux); done(v, d); return true; }
        case Op::X87Base: { const u32 d = dst(v); ppc_lwz(d, RCTX, t0_off()); done(v, d); return true; }
        case Op::Add: case Op::Sub: case Op::And: case Op::Or: case Op::Xor: case Op::Mul: {
            const u32 a = src(i.a, S0), d = dst(v);
            int32_t x;
            if (i.op == Op::Add && kimm(i.b, -32768, 32767, x)) ppc_addi(d, a == R0 ? (mr(S2, a), S2) : a, (u32)x & 0xFFFF);
            else if (i.op == Op::Sub && kimm(i.b, -32767, 32768, x)) ppc_addi(d, a, (u32)(-x) & 0xFFFF);
            else if (i.op == Op::And && kimm(i.b, 0, 65535, x)) ppc_andi(d, a, (u32)x);
            else if (i.op == Op::Or && kimm(i.b, 0, 65535, x)) ppc_ori(d, a, (u32)x);
            else if (i.op == Op::Xor && kimm(i.b, 0, 65535, x)) ppc_xori(d, a, (u32)x);
            else if (i.op == Op::Mul && kimm(i.b, -32768, 32767, x)) ppc_mulli(d, a, (u32)x & 0xFFFF);
            else {
                const u32 bb = src(i.b, S1);
                switch (i.op) {
                case Op::Add: ppc_addx(d, a, bb, 0, 0); break;
                case Op::Sub: ppc_subfx(d, bb, a, 0, 0); break;
                case Op::And: ppc_andx(d, a, bb, 0); break;
                case Op::Or: ppc_orx(d, a, bb, 0); break;
                case Op::Xor: ppc_xorx(d, a, bb, 0); break;
                default: ppc_mullwx(d, a, bb, 0, 0); break;
                }
            }
            done(v, d);
            return true;
        }
        case Op::MulHU: case Op::MulHS: {
            const u32 a = src(i.a, S0), bb = src(i.b, S1), d = dst(v);
            if (i.op == Op::MulHU) ppc_mulhwux(d, a, bb, 0); else ppc_mulhwx(d, a, bb, 0);
            done(v, d);
            return true;
        }
        case Op::Shl: case Op::Shr: case Op::Sar: case Op::Rol: case Op::Ror: {
            const u32 a = src(i.a, S0), d = dst(v);
            if (is_const[i.b]) {
                const u32 n = I(i.b).imm & 31;
                if (i.op == Op::Shl) rlwinm(d, a, n, 0, 31 - n);
                else if (i.op == Op::Shr) rlwinm(d, a, (32 - n) & 31, n, 31);
                else if (i.op == Op::Sar) ppc_srawix(d, a, n, 0);
                else if (i.op == Op::Rol) rlwinm(d, a, n, 0, 31);
                else rlwinm(d, a, (32 - n) & 31, 0, 31);
            } else {
                const u32 bb = src(i.b, S1);
                if (i.op == Op::Rol) ppc_rlwnmx(d, a, bb, 0, 31, 0);
                else if (i.op == Op::Ror) { ppc_subfic(R0, bb, 32); ppc_rlwnmx(d, a, R0, 0, 31, 0); }
                else {
                    ppc_andi(R0, bb, 31);
                    if (i.op == Op::Shl) ppc_slwx(d, a, R0, 0);
                    else if (i.op == Op::Shr) ppc_srwx(d, a, R0, 0);
                    else ppc_srawx(d, a, R0, 0);
                }
            }
            done(v, d);
            return true;
        }
        case Op::Not: case Op::Neg: case Op::Zx8: case Op::Zx16: case Op::Sx8: case Op::Sx16: case Op::Clz: case Op::Ctz: case Op::Bswap: {
            const u32 a = src(i.a, S0), d = dst(v);
            switch (i.op) {
            case Op::Not: ppc_norx(d, a, a, 0); break;
            case Op::Neg: ppc_negx(d, a, 0, 0); break;
            case Op::Zx8: rlwinm(d, a, 0, 24, 31); break;
            case Op::Zx16: rlwinm(d, a, 0, 16, 31); break;
            case Op::Sx8: ppc_extsbx(d, a, 0); break;
            case Op::Sx16: ppc_extshx(d, a, 0); break;
            case Op::Clz: ppc_cntlzwx(d, a, 0); break;
            case Op::Ctz:
                ppc_addi(R0, a == R0 ? S2 : a, 0xFFFF);
                ppc_andcx(R0, R0, a, 0);
                ppc_cntlzwx(R0, R0, 0);
                ppc_subfic(d, R0, 32);
                break;
            default:  // Bswap
                rlwinm(R0, a, 8, 0, 31);
                ppc_rlwimix(R0, a, 24, 0, 7, 0);
                ppc_rlwimix(R0, a, 24, 16, 23, 0);
                mr(d, R0);
                break;
            }
            done(v, d);
            return true;
        }
        case Op::Eq: case Op::Ne: case Op::LtU: case Op::LtS: case Op::LeU: case Op::CondK: case Op::CondE:
            cond_value(v);
            return true;
        case Op::FlagsMat: {
            std::vector<uint32_t *> outs;
            if (i.aux == 1) flags_cf_inline(v, outs);
            helper_call(v, (const void *)h_ir_mat, {i.a, i.b, i.c, i.d, (Val)i.imm}, 0);
            for (uint32_t *p : outs) bind(p);
            return true;
        }
        case Op::DivU: case Op::RemU: case Op::DivS: case Op::RemS: case Op::DivSBad:
            helper_call(v, (const void *)h_ir_div, {Val(0), i.a, i.b, i.c}, (uint32_t)i.op);
            return true;
        case Op::Select: {
            if (is_f(v)) {
                const u32 cc = src(i.a, S0);
                ppc_cmpi(0, cc, 0, 0);
                ppc_fmrx(FS0, fsrc(i.c, FS1), 0);
                uint32_t *no = bc_fwd(BO_TRUE, CR_EQ);
                ppc_fmrx(FS0, fsrc(i.b, FS2), 0);
                bind(no);
                fdone(v, FS0);
                return true;
            }
            const u32 cc = src(i.a, S0), x = src(i.b, S1), y = src(i.c, S2), d = dst(v);
            ppc_negx(R0, cc, 0, 0);
            ppc_andcx(S2, y, R0, 0);
            ppc_andx(R0, x, R0, 0);
            ppc_orx(d, R0, S2, 0);
            done(v, d);
            return true;
        }
        case Op::Load: load(v); return true;
        case Op::Store: store(v); return true;
        case Op::Trap: {
            // measurement (D3 / D6): this guard's executions (kind 6) and below its fires (kind 2), by its GuardKind
            // (the lift's) and the op its condition became
            const uint16_t gop = (uint16_t)((i.imm >> 16 & 0xFF) << 8 | (uint32_t)I(i.a).op);
            count_site(6, i.aux, gop);
            const std::pair<u32, u32> t = test(i.a);
            uint32_t *br = g_stress & 4 && (i.aux * 0x9E3779B1u) >> 30 == 0 ? bc_fwd(BO_ALWAYS, 0) : bc_fwd(t.first, t.second);
            const Insn *in = insn(i.aux);
            if (!in) return why = "decode", false;
            later.push_back({2, br, nullptr, def_pos[v] - 1, cur_mark, 0, 0, 0, 0, store_in_insn, nullptr, cur_blk, gop});
            later.back().site = (uint32_t *)in;  // (the decoded instruction)
            for (uint32_t *p : trap_ok) bind(p);  // F1a.1: the check's "not bad" paths continue here
            trap_ok.clear();
            return true;
        }
        case Op::Interp: case Op::Helper: {
            const uint32_t eip = i.op == Op::Helper ? i.imm : i.aux;
            const Insn *in = insn(eip);
            if (!in) return why = "decode", false;
            const std::vector<u32> keep = live_volatile(def_pos[v] - 1, 0);
            save(keep);
            li32(R0, eip);  // the interpreter's instruction address (its next eip, relative operands)
            ppc_stw(R0, RCPU, OFF_EIP);
            const bool str = i.op == Op::Helper && (i.aux == funit::H_REP_MOVS || i.aux == funit::H_REP_STOS);
            if (i.op == Op::Interp && sse_inline(*in, def_pos[v] - 1)) {
                restore(keep);
                ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);
                return true;
            }
            uint32_t *fast = str ? short_string(*in, i.aux == funit::H_REP_MOVS) : nullptr;
            interp_call(in, cur_k, cur_blk, str ? in->len | ((in->op & 1) ? 4u : 1u) << 8 | 1u << 16 : 0);
            ppc_cmpi(0, R3, 0, 0);
            uint32_t *br = bc_fwd(BO_FALSE, CR_EQ);
            later.push_back({4, br, nullptr, def_pos[v] - 1, cur_mark, 0, 0, 0, 0, false, nullptr, cur_blk, cur_k});
            if (fast) bind(fast);
            restore(keep);
            ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);
            return true;
        }
        default:
            if (i.op >= Op::FAdd && i.op <= Op::X87Mat) return fp_inst(v);
            why = "unhandled op";
            return false;
        }
    }

    void term(int bi)
    {
        const IrBlock &blk = f.blocks[(size_t)bi];
        const funit::Term &t = blk.term;
        switch (t.end) {
        case End::Jump: edge(t.t, t.targs); break;
        case End::Branch: {
            const std::pair<u32, u32> c2 = test(t.v);
            // false way first: branch over it when the condition holds
            uint32_t *yes = bc_fwd(c2.first, c2.second);
            edge(t.f, t.fargs);
            bind(yes);
            edge(t.t, t.targs);
            break;
        }
        case End::Call: case End::Exit: static_exit(t.target); break;
        case End::IndirectCall: case End::Return: case End::IndirectJump: dynamic_exit(src(t.v, S0)); break;
        case End::InterpNext: ppc_lwz(S0, RCPU, OFF_EIP); dynamic_exit(S0); break;
        }
    }

    // measurement (Jit::fu_count): count this out-of-line site's runs; uses R0 and S2 only
    void count_site(uint8_t kind, uint32_t eip, uint16_t op = 0)
    {
        if (!j.fu_count) return;
        j.fu_sites->push_back({eip, kind, 0, op});
        li32(S2, (uint32_t)(uintptr_t)&j.fu_sites->back().n);
        ppc_lwz(R0, S2, 0);
        ppc_addic(R0, R0, 1, 0);
        ppc_stw(R0, S2, 0);
    }
    uint64_t stub_words[6] = {};  // words of the out-of-line code by kind (0 / 1 slow memory, 2 trap, 3, 4 interp, 5 budget)
    void stubs()
    {
        const uint32_t *s0 = g_emit;
        struct Cold { Emitter &e; const uint32_t *s0; ~Cold() { if (g_emit != s0) e.b->cold.push_back({(uint32_t)(s0 - e.b->code), (uint32_t)(g_emit - e.b->code)}); } } cold{*this, s0};
        for (const Deferred &df : later) {
            const uint32_t *w0 = g_emit;
            struct Count { uint64_t &n; const uint32_t *w0; ~Count() { n += (uint64_t)(g_emit - w0); } } cnt{stub_words[df.kind < 6 ? df.kind : 5], w0};
            switch (df.kind) {
            case 0: case 1:
                emit_slow(df);
                break;
            case 2: {  // a guard failed: the interpreter runs the instruction, then leave
                bind(df.br);
                count_site(2, marks[(size_t)df.mark].eip, (uint16_t)df.extra);
                const MarkInfo &mk = marks[(size_t)df.mark];
                const int32_t nk = (int32_t)(f.blocks[(size_t)df.blk].ninsn - (uint32_t)mk.k);
                if (Jit::Block::DeoptSite *ds = site(mk.map, mk.eip, nk - 1, EXIT_DISPATCH)) {
                    ds->in = (const Insn *)df.site, ds->exact_add = nk;
                    deopt_jump(ds);
                    break;
                }
                writeback(mk.map);
                li32(R0, mk.eip);
                ppc_stw(R0, RCPU, OFF_EIP);
                interp_call((const Insn *)df.site, mk.k, df.blk);
                interp_leave(mk.k, df.blk);
                break;
            }
            case 3: {  // the instruction before wrote the unit's code: leave at this one
                bind(df.br);
                const MarkInfo &mk = marks[(size_t)df.mark];
                const int32_t back = (int32_t)(f.blocks[(size_t)df.blk].ninsn - (uint32_t)mk.k);
                if (const Jit::Block::DeoptSite *ds = site(mk.map, mk.eip, back, EXIT_DISPATCH)) { deopt_jump(ds); break; }
                writeback(mk.map);
                leave(back, mk.eip, EXIT_DISPATCH);
                break;
            }
            case 4:  // Interp: a fault or the unit dropped
                bind(df.br);
                interp_leave(df.extra, df.blk);
                break;
            case 5: {  // the budget at a block's start
                bind(df.br);
                PurpScope ps(P_BUDGET);
                const IrBlock &blk = f.blocks[(size_t)df.blk];
                count_site(5, blk.eip);
                const uint32_t map = df.mark >= 0 ? marks[(size_t)df.mark].map : 0;
                if (const Jit::Block::DeoptSite *ds = site(map, blk.eip, (int32_t)blk.ninsn, EXIT_BUDGET)) { deopt_jump(ds); break; }
                addi32(RBUDGET, RBUDGET, (int32_t)blk.ninsn);
                if (df.mark >= 0) writeback(map);
                leave(0, blk.eip, EXIT_BUDGET);
                break;
            }
            }
        }
        later.clear();
    }

    bool emit(std::vector<uint32_t> &ret_sites)
    {
        label.assign(f.blocks.size(), nullptr);
        entry_label.assign(f.blocks.size(), nullptr);
        fwd.assign(f.blocks.size(), {});
        for (int bi : order) {
            const IrBlock &blk = f.blocks[(size_t)bi];
            cur_blk = bi, cur_mark = -1, cur_k = 0;
            const bool fresh = bi == 0 || std::find(ret_sites.begin(), ret_sites.end(), blk.eip) != ret_sites.end();
            entry_label[(size_t)bi] = here();
            PurpScope ps_entry(P_REENTRY);
            if (fresh && blk.ninsn) {
                // entered from outside: Cpu is canonical, so a budget exit writes nothing back (the block's state
                // map names values not loaded yet); when the budget suffices the check below charges it
                ppc_addic(RBUDGET, RBUDGET, (u32)-(int32_t)blk.ninsn, 1);
                later.push_back({5, bc_fwd(BO_TRUE, CR_LT), nullptr, bstart[(size_t)bi], -1, 0, 0, 0, 0, false, nullptr, bi, 0});
                addi32(RBUDGET, RBUDGET, (int32_t)blk.ninsn);
            }
            label[(size_t)bi] = here();  // edges inside the unit
            for (uint32_t *br : fwd[(size_t)bi]) patch(br, here());
            fwd[(size_t)bi].clear();
            if (fresh) ppc_creqv(CR7_EQ, CR7_EQ, CR7_EQ);  // entered from outside: cr7.eq = 1
            if (fresh && x87) {  // and the x87 slots' base: T0 = Cpu's TOP - what the lift assumed here
                ppc_lbz(R0, RCPU, OFF_FTOP);
                ppc_addic(R0, R0, (u32)(-(int32_t)blk.top_in) & 0xFFFF, 0);
                ppc_andi(R0, R0, 7);
                ppc_stw(R0, RCTX, t0_off());
            }
            if (store_in_insn) {  // the block before ended with a store and falls / branches here
                store_in_insn = false;
            }
            purp_set(P_BUDGET);
            if (blk.ninsn) {
                if (j.fu_count) {  // measurement: guest instructions run in IR units
                    li32(S2, (uint32_t)(uintptr_t)j.fu_ir_insns);
                    ppc_lwz(R0, S2, 0);
                    ppc_addic(R0, R0, blk.ninsn, 0);
                    ppc_stw(R0, S2, 0);
                }
                ppc_addic(RBUDGET, RBUDGET, (u32)-(int32_t)blk.ninsn, 1);
                uint32_t *br = bc_fwd(BO_TRUE, CR_LT);
                int first = -1;
                for (Val v : blk.body)
                    if (I(v).op == Op::Mark) { first = mark_of_val[v]; break; }
                later.push_back({5, br, nullptr, bstart[(size_t)bi], first, 0, 0, 0, 0, false, nullptr, bi, 0});
            }
            purp_set(P_BODY);
            flushed = here();
            for (Val v : blk.body) {
                if (!inst(v)) return false;
                // conditional branches reach +-32 KB: a long block gets its stubs in pieces, jumped over
                if (!later.empty() && (here() - flushed > 2048 || later.size() > 32)) {
                    uint32_t *over = b_fwd();
                    stubs();
                    bind(over);
                    flushed = here();
                }
            }
            if (store_in_insn && (blk.term.end == End::Jump || blk.term.end == End::Branch)) {
                // a store ended the block: check before leaving it (the successor's state map is not this one's);
                // leave at the next instruction through the dispatcher with everything written back
                uint32_t *ok = bc_fwd(BO_TRUE, CR7_EQ);
                const MarkInfo &mk = marks[(size_t)cur_mark];
                (void)mk;
                // the successors' first instructions: Jump goes to t; Branch: the dispatcher decides (rare)
                store_in_insn = false;
                if (blk.term.end == End::Jump && f.blocks[(size_t)blk.term.t].body.size()) {
                    edge_writeback_leave(blk.term.t, blk.term.targs);
                } else {
                    why = "store before branch";
                    return false;
                }
                bind(ok);
            }
            term(bi);
            stubs();
            if (g_range_error) return why = "range", false;
        }
        for (auto &fl : fwd)
            if (!fl.empty()) return why = "unbound", false;
        return true;
    }
    // jump into block `to` with `args`, then leave there at once (its first instruction's map)
    void edge_writeback_leave(int to, const std::vector<Val> &args)
    {
        const IrBlock &tb = f.blocks[(size_t)to];
        int first = -1;
        for (Val v : tb.body)
            if (I(v).op == Op::Mark) { first = mark_of_val[v]; break; }
        if (first < 0) { why = "no mark"; return; }
        // the map's values are tb's params or values that dominate it: params get their arguments first
        std::vector<Move> moves;
        for (size_t q = 0; q < args.size(); q++)
            if (loc[tb.params[q]] >= 0) moves.push_back({loc[tb.params[q]], args[q]});
        parallel(moves);
        writeback(marks[(size_t)first].map);
        leave(0, tb.eip, EXIT_DISPATCH);
    }
};

}  // namespace

// step 5b: a unit's backend state between the phases before emit (worker-safe: the IR only) and emit (core 1)
struct Tier2::Prep {
    JitView jv;
    Emitter e;
    Prep(const JitView &v, IrFunc &f) : jv(v), e(jv, nullptr, nullptr, f) {}
};
void Tier2::PrepDel::operator()(Prep *p) const { delete p; }

// core 1: what the backend reads of Jit, fixed when the unit is requested
Tier2::PrepPtr Tier2::prep_for(Jit &j, IrFunc &f)
{
    const JitView jv{j.fastmem(), j.views_, j.code_protect(), j.ram_size_, (uint32_t)(((uintptr_t)j.ram_ - (uintptr_t)j.rram_) >> 16),
                     j.fast_, j.exit_, &j.fault_sites_, j.fu_inline ? nullptr : j.deopt_, j.fu_count, j.pc_map, &j.fu_ir_insns, &j.fu_sites, &j};
    return PrepPtr(new Prep(jv, f));
}

#if defined(__powerpc__) || defined(__PPC__)
static inline uint64_t tb_now() { return __builtin_ppc_get_timebase(); }
#else
static inline uint64_t tb_now() { return 0; }
#endif

// the phases before emit: check, layout, liveness, fuse, allocate (no Jit state, no code area; bticks[0..3])
bool Tier2::prepare(Prep &p, std::vector<uint32_t> &ret_sites, std::string &why, uint64_t *bticks)
{
    Emitter &e = p.e;
    uint64_t t0 = tb_now();
    auto phase = [&](int k) { const uint64_t n = tb_now(); bticks[k] += n - t0; t0 = n; };
    if (!e.check()) return why = e.why, false;
    e.rs = ret_sites;
    e.layout();
    phase(0);
    e.liveness();
    phase(1);
    if (e.fresh_live) return why = "live into an entry", false;
    e.fuse();
    phase(2);
    const bool allocated = e.allocate();
    phase(3);
    if (!allocated) return why = e.why, false;
    return true;
}

// core 1: emit a prepared unit into the code area as b (bticks[4..5])
bool Tier2::emit(Jit &j, Cpu &c, Jit::Block *b, Prep &p, std::vector<uint32_t> &ret_sites, std::string &why, uint64_t *bticks)
{
    Emitter &e = p.e;
    IrFunc &f = e.f;
    e.c = &c, e.b = b;
    uint64_t t0 = tb_now();
    auto phase = [&](int k) { const uint64_t n = tb_now(); bticks[k] += n - t0; t0 = n; };
    size_t nstatic = 4, ninterp = 8;
    for (auto &blk : f.blocks) {
        if (blk.term.end == End::Exit || blk.term.end == End::Call) nstatic++;
        for (Val v : blk.body) {
            const Op o = f.at(v).op;
            ninterp += o == Op::Interp || o == Op::Helper || o == Op::Trap;
        }
    }
    b->exits.assign(nstatic, Jit::Block::Exit());
    b->nexits = 0;
    b->insns.clear();
    b->insns.reserve(ninterp);
    if (j.block_align > 4) j.code_.used = (j.code_.used + j.block_align - 1) & ~(j.block_align - 1);
    b->code = g_emit = (uint32_t *)(j.code_.base + j.code_.used);
    g_range_error = false;
    b->deopt.clear();
    b->cold.clear();
    b->pc_ops.clear();
    b->pc_eip.clear();
    b->ir = true;
    b->purp.clear();
    if (j.purp_on()) purp_begin(&b->purp, b->code);
    const bool emitted = e.emit(ret_sites);
    purp_end();
    phase(4);
    if (!emitted) {
        for (uint32_t k : e.fsites) j.fault_sites_.erase(k), j.direct_sites_.erase(k);
        why = e.why;
        b->exits.assign(4, Jit::Block::Exit());
        b->nexits = 0;
        return false;
    }
    // aliases: the return sites (not an API skip's memo site: tier 1 compiles its check there, Jit::api_site_at)
    for (uint32_t rs : ret_sites) {
        const int bi = f.block_index(rs);
        if (bi < 0 || !e.entry_label[(size_t)bi] || j.api_site_at(rs)) continue;
        Jit::Block *a = new Jit::Block();
        a->eip = rs;
        a->code = e.entry_label[(size_t)bi];
        a->ninsn = f.blocks[(size_t)bi].ninsn;
        a->end = rs + 1;
        a->alias_of = b;
        b->aliases.push_back(a);
    }
    b->ninsn = f.blocks[0].ninsn;
    b->words = (uint32_t)(g_emit - b->code);
    b->body_end = b->words;  // the stubs are Block::cold (sampler)
    j.code_.used += b->words * 4;
    j.stats.unit_ir_words += b->words;
    for (int k = 0; k < 6; k++) j.stats.unit_ir_stubw[k] += e.stub_words[k];
    phase(5);
    return true;
}

// the unit's IR (SSA form, flags lowered) as code on this core; false: refused (why), nothing kept
bool Tier2::backend(Jit &j, Cpu &c, Jit::Block *b, IrFunc &f, std::vector<uint32_t> &ret_sites, const char **why)
{
    static std::string w;
    PrepPtr p = prep_for(j, f);
    if (!prepare(*p, ret_sites, w, j.stats.unit_ir_bticks) || !emit(j, c, b, *p, ret_sites, w, j.stats.unit_ir_bticks)) {
        *why = w.c_str();
        return false;
    }
    return true;
}

// step 5a: the deopt routine's C part (jit.cpp emit_trampoline). The writes match the inline writeback (put_mem,
// put_slot, put_x87) bit for bit
uint32_t h_deopt(Cpu *c, Jit::Ctx *x, const void *sp)
{
    using namespace funit;
    const Jit::Block::DeoptSite &s = *(const Jit::Block::DeoptSite *)sp;
    for (unsigned i = 0; i < 8; i++) c->r[i] = x->dsave[RG0 + i];
    const unsigned T0 = x->save[31] & 7;
    double pend_e = 0;  // L_XSE until L_XSV (state maps: L_FSWI, L_XSS, L_XSE, L_XSV in order)
    for (const Jit::Block::DeoptEnt &e : s.map) {
        uint32_t v = 0;
        double d = 0;
        switch (e.kind) {
        case Jit::Block::DE_GPR: v = x->dsave[e.reg]; break;
        case Jit::Block::DE_SPILL: v = x->spill[e.imm]; break;
        case Jit::Block::DE_CONST: v = e.imm; break;
        case Jit::Block::DE_FPR: d = x->dfsave[e.reg]; break;
        default: d = x->fspill[e.imm]; break;
        }
        const unsigned l = e.loc;
        if (l < L_FLAGS) c->r[l] = v;
        else if (l >= L_X87 && l < L_X87 + 8) {  // put_slot: a normal double or zero as F80
            uint64_t bits;
            memcpy(&bits, &d, 8);
            const uint32_t hi = (uint32_t)(bits >> 32), lo = (uint32_t)bits, de = (hi >> 20) & 0x7FF, sign = (hi >> 16) & 0x8000;
            F80 &f = c->fpu.st[(T0 + l - L_X87) & 7];
            if (!de) f.sig = 0, f.se = (uint16_t)sign;
            else {
                f.se = (uint16_t)(((de + 15360) & 0x7FFF) | sign);
                f.sig = (uint64_t)(0x80000000u | ((hi << 11) & 0x7FFFF800u) | (lo >> 21)) << 32 | (uint32_t)(lo << 11);
            }
        } else if (l == L_X87TOP) c->fpu.top = (uint8_t)((T0 + v) & 7);
        else if (l == L_X87TAG) { const uint32_t t = (v & 0xFF) * 0x101; c->fpu.empty = (uint8_t)((t << T0) >> 8); }
        else if (l == L_FCW) c->fpu.cw = (uint16_t)v;
        else if (l == L_FSWI) c->fpu.sw = (uint16_t)v;
        else if (l == L_XSS) { if (d != 0) c->fpu.sw |= 0x20; }
        else if (l == L_XSE) pend_e = d;
        else if (l == L_XSV) { if (pend_e != 0 && std::signbit(pend_e) != std::signbit(d)) c->fpu.sw |= 0x200; }
        else if (l == L_FOP) c->fpu.fop = (uint16_t)v;
        else if (l == L_FIP) c->fpu.fip = v;
        else if (l == L_FDP) c->fpu.fdp = v;
        else if (l == L_FCS) c->fpu.fcs = (uint16_t)v;
        else if (l == L_FDS) c->fpu.fds = (uint16_t)v;
        else if (l == L_LFK) c->lf_kind = v;
        else if (l == L_LFA) c->lf_a = v;
        else if (l == L_LFB) c->lf_b = v;
        else if (l == L_LFR) c->lf_r = v;
        else if (l == L_EFL) c->eflags = (c->eflags & ~F_ARITH) | (v & F_ARITH);
        else if (l == L_DF) c->eflags = (c->eflags & ~0x400u) | ((v & 1) << 10);
        else if (l >= L_MM && l < L_MM + 16) {
            F80 &f = c->fpu.st[(l - L_MM) / 2];
            const unsigned sh = (l - L_MM) & 1 ? 32 : 0;
            f.sig = (f.sig & ~(0xFFFFFFFFull << sh)) | (uint64_t)v << sh;
        } else if (l == L_MMXS) c->fpu.top = (uint8_t)v, c->fpu.empty = (uint8_t)(v >> 8);
        else if (l == L_MMSE) {
            for (unsigned k = 0; k < 8; k++)
                if ((v >> k) & 1) c->fpu.st[k].se = 0xFFFF;
        }
    }
    if (s.in) {  // a failed guard: the instruction in the interpreter, then leave (interp_leave)
        c->eip = s.eip;
        const uint32_t r = h_interp(c, x->budget + (uint32_t)s.exact_add, s.owner, s.in);
        x->budget += (uint32_t)s.back;
        return r == 1 ? EXIT_FAULT : EXIT_DISPATCH;
    }
    x->budget += (uint32_t)s.back;
    c->eip = s.eip;
    return s.code;
}

}  // namespace jit
}  // namespace x86
