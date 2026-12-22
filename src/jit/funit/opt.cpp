// Step 6a (tier-2 plan, design "x87 per-run costs"): an optimization pass over the lowered SSA IR, before the backend.
// The lift emits every guest instruction's guards on their own; in SSA form many are the same test on the same value
// (the control word), or restate what an earlier guard proved (an x87 result's FBad guard makes it a normal double or
// zero, which a later FOk test asks again). Each rule here only reuses a value or a guard the IR already has:
//  1. local value numbering of pure ops (Get / SegSel / SegBase until a Put of their location, Interp or Helper);
//  2. FOk facts (normal double or zero): FFromI32; FFromF32 / FFromF64 after their F32Bad / F64Bad trap in the block;
//     FAdd .. FSqrt whose FBad trap follows them in their block (nothing else reads them before); FNeg / FAbs /
//     FRoundI of such; block parameters whose arguments all are (optimistic fixpoint);
//  3. constant folding with known-zero bits;
//  4. Trap(0) removed, and a Trap on a value an earlier Trap in the block already tested;
//  5. (F1a.2) value checks proved by the x87 value ranges become 0 (see ranges());
//  6. (F1b) across blocks: known-zero bits through block parameters, dominator-scoped numbering and trap dedup.
#include "jit/funit/lower.h"

#include <stdlib.h>

#include <algorithm>
#include <map>
#include <tuple>
#include <vector>

namespace x86 {
namespace funit {

bool g_opt_ranges = getenv("OLIVE_FUNIT_NORANGES") == nullptr;
uint32_t g_range_drops = 0;
bool g_opt_global = getenv("OLIVE_FUNIT_NOGLOBAL") == nullptr;
uint32_t g_global_drops = 0;

namespace {

bool numberable(Op op)
{
    switch (op) {
    case Op::Mark: case Op::Param: case Op::Put: case Op::Store: case Op::VStore: case Op::Trap: case Op::Interp:
    case Op::Helper: case Op::Load: case Op::VLoad:
        return false;
    default: return true;
    }
}
// reads guest state a Put / Interp / Helper may change
bool state_read(Op op) { return op == Op::Get || op == Op::SegSel || op == Op::SegBase; }

struct Opt {
    IrFunc &f;
    std::vector<Val> alias;
    explicit Opt(IrFunc &fn) : f(fn), alias(fn.insts.size() + 1, 0) {}
    Val res(Val v) const { while (v && alias[v]) v = alias[v]; return v; }
    Inst &I(Val v) { return f.at(v); }
    bool konst(Val v, uint32_t &k) { v = res(v); if (!v || I(v).op != Op::Const) return false; k = I(v).imm; return true; }
    void make_const(Val v, uint32_t k)
    {
        Inst &i = I(v);
        const Ty t = i.ty;
        i = Inst();
        i.op = Op::Const, i.ty = t == Ty::None ? Ty::I32 : t, i.imm = k;
    }
    void resolve_operands(Inst &i)
    {
        i.a = res(i.a), i.b = res(i.b), i.c = res(i.c), i.d = res(i.d);
        if (i.op == Op::FlagsMat) i.imm = res(i.imm);
    }

    // ---- 2. FOk facts
    std::vector<uint8_t> fok;
    void fok_facts()
    {
        fok.assign(f.insts.size() + 1, 0);
        // the blocks' parameters start optimistic (F64 ones), and drop while an argument is not known
        std::vector<std::pair<int, int>> ppos(f.insts.size() + 1, {-1, -1});
        for (size_t b = 0; b < f.blocks.size(); b++)
            for (size_t k = 0; k < f.blocks[b].params.size(); k++) {
                const Val p = f.blocks[b].params[k];
                ppos[p] = {(int)b, (int)k};
                if (I(p).ty == Ty::F64) fok[p] = 1;
            }
        for (size_t b = 0; b < f.blocks.size(); b++) {
            const auto &body = f.blocks[b].body;
            for (size_t n = 0; n < body.size(); n++) {
                const Val v = body[n];
                const Inst &i = I(v);
                switch (i.op) {
                case Op::FFromI32: fok[v] = 1; break;
                case Op::FFromF32: case Op::FFromF64:
                    for (size_t m = 0; m < n; m++) {  // its guard earlier in the block
                        const Inst &t = I(body[m]);
                        if (t.op != Op::Trap) continue;
                        const Inst &g = I(res(t.a));
                        if ((i.op == Op::FFromF32 && g.op == Op::F32Bad && res(g.a) == res(i.a)) ||
                            (i.op == Op::FFromF64 && g.op == Op::F64Bad && res(g.a) == res(i.a) && res(g.b) == res(i.b))) { fok[v] = 1; break; }
                    }
                    break;
                case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FSqrt:
                    // its FBad guard later in the block, and nothing but that FBad reads it before the trap
                    for (size_t m = n + 1; m < body.size(); m++) {
                        const Val u = body[m];
                        const Inst &t = I(u);
                        if (t.op == Op::Trap) {
                            const Inst &g = I(res(t.a));
                            if (g.op == Op::FBad && res(g.c) == v) { fok[v] = 1; break; }
                            continue;
                        }
                        if (t.op == Op::FBad && res(t.c) == v) continue;
                        if (res(t.a) == v || res(t.b) == v || res(t.c) == v || res(t.d) == v) break;
                    }
                    break;
                default: break;
                }
            }
        }
        // FNeg / FAbs / FRoundI of known values, and parameters: to a fixpoint (parameters only drop)
        for (bool changed = true; changed;) {
            changed = false;
            for (auto &blk : f.blocks)
                for (Val v : blk.body) {
                    const Inst &i = I(v);
                    if ((i.op == Op::FNeg || i.op == Op::FAbs || i.op == Op::FRoundI) && !fok[v] && fok[res(i.a)]) fok[v] = 1, changed = true;
                }
            for (size_t q = 0; q < f.blocks.size(); q++) {
                const Term &t = f.blocks[q].term;
                auto edge = [&](int to, const std::vector<Val> &args) {
                    if (to < 0) return;
                    const auto &ps = f.blocks[(size_t)to].params;
                    for (size_t k = 0; k < ps.size() && k < args.size(); k++)
                        if (fok[ps[k]] && !fok[res(args[k])]) fok[ps[k]] = 0, changed = true;
                };
                if (t.end == End::Jump || t.end == End::Branch) edge(t.t, t.targs);
                if (t.end == End::Branch) edge(t.f, t.fargs);
            }
            // a parameter of a block entered from outside the unit is not known
            for (size_t b = 0; b < f.blocks.size(); b++)
                for (Val p : f.blocks[b].params)
                    if (fok[p] && !has_edges(b)) fok[p] = 0, changed = true;
        }
        (void)ppos;
    }
    // blocks entered from outside the unit (the entry, return sites): their values come from canonical state
    std::vector<uint8_t> fresh_;
    bool has_edges(size_t b)
    {
        if (fresh_.empty()) {
            fresh_.assign(f.blocks.size(), 0);
            fresh_[0] = 1;
            for (auto &blk : f.blocks) {
                const Term &t = blk.term;
                if ((t.end == End::Call || t.end == End::IndirectCall) && t.f >= 0) fresh_[(size_t)t.f] = 1;
            }
        }
        return !fresh_[b];
    }

    // ---- 3. folding with known-zero bits (I32)
    std::vector<uint32_t> kz;  // bits known to be zero
    uint32_t known_zero(Val v) { v = res(v); return v ? kz[v] : 0; }
    bool fold(Val v)
    {
        Inst &i = I(v);
        resolve_operands(i);
        uint32_t ka = 0, kb = 0;
        const bool ca = konst(i.a, ka), cb = konst(i.b, kb);
        auto to_const = [&](uint32_t k) { make_const(v, k); kz[v] = ~k; return true; };
        auto to_alias = [&](Val w) { alias[v] = w; return true; };
        if (i.op == Op::FOk && fok[i.a]) return to_const(1);
        if (i.ty != Ty::I32) return false;
        switch (i.op) {
        case Op::Const: kz[v] = ~i.imm; return false;
        case Op::And:
            if (ca && cb) return to_const(ka & kb);
            if ((known_zero(i.a) | known_zero(i.b)) == 0xFFFFFFFFu) return to_const(0);
            if (cb && (~known_zero(i.a) & ~kb) == 0) return to_alias(i.a);  // every bit a may have is kept
            if (ca && (~known_zero(i.b) & ~ka) == 0) return to_alias(i.b);
            kz[v] = known_zero(i.a) | known_zero(i.b);
            return false;
        case Op::Or:
            if (ca && cb) return to_const(ka | kb);
            if (ca && ka == 0) return to_alias(i.b);
            if (cb && kb == 0) return to_alias(i.a);
            kz[v] = known_zero(i.a) & known_zero(i.b);
            return false;
        case Op::Xor:
            if (ca && cb) return to_const(ka ^ kb);
            if (cb && kb == 0) return to_alias(i.a);
            if (ca && ka == 0) return to_alias(i.b);
            kz[v] = known_zero(i.a) & known_zero(i.b);
            return false;
        case Op::Shr:
            if (cb) {
                if (ca) return to_const(kb >= 32 ? 0 : ka >> kb);
                kz[v] = kb >= 32 ? 0xFFFFFFFFu : (known_zero(i.a) >> kb) | ~(0xFFFFFFFFu >> kb);
                if (kz[v] == 0xFFFFFFFFu) return to_const(0);
            }
            return false;
        case Op::Shl:
            if (cb) {
                if (ca) return to_const(kb >= 32 ? 0 : ka << kb);
                kz[v] = kb >= 32 ? 0xFFFFFFFFu : (known_zero(i.a) << kb) | ((1u << kb) - 1);
                if (kz[v] == 0xFFFFFFFFu) return to_const(0);
            }
            return false;
        case Op::Eq: case Op::Ne: {
            kz[v] = 0xFFFFFFFEu;
            if (ca && cb) return to_const((ka == kb) == (i.op == Op::Eq) ? 1 : 0);
            // a bit one side must have that the other cannot: never equal
            const uint32_t ones_b = cb ? kb : 0, ones_a = ca ? ka : 0;
            if ((ones_b & known_zero(i.a)) || (ones_a & known_zero(i.b))) return to_const(i.op == Op::Ne ? 1 : 0);
            return false;
        }
        case Op::Zx8: kz[v] = known_zero(i.a) | 0xFFFFFF00u; return false;
        case Op::Zx16: kz[v] = known_zero(i.a) | 0xFFFF0000u; return false;
        case Op::LtU: case Op::LtS: case Op::LeU: case Op::FOk: case Op::FBad: case Op::F32Bad: case Op::F64Bad:
        case Op::F32StBad: case Op::FRangeBad: case Op::I64Big: case Op::DivSBad:
            kz[v] = 0xFFFFFFFEu;
            return false;
        default: return false;
        }
    }

    // ---- 5. value ranges (F1a.2, tier 1's Iv model: x87/run_step.cpp plan()): per F64 value that is finite and
    // normal-or-zero, 2^lo <= |v| <= 2^hi for nonzero v, v a multiple of 2^q. A value check whose operands' ranges
    // prove it cannot fire becomes 0 (rule 4 then drops its Trap): FBad add / sub / mul (ir_interp fbad), F32StBad
    // (the single result normal and finite), FRangeBad (in range for fist). Divisions and square roots keep theirs
    // (a zero divisor, a negative operand: ranges carry no sign and allow zero)
    struct Rg { int lo = 0, hi = 0, q = 0; uint8_t st = 0; };  // st 0 not yet known, 1 a range, 2 none
    std::vector<Rg> rg;
    static Rg mk(int lo, int hi, int q) { Rg r; r.lo = lo, r.hi = hi, r.q = q, r.st = 1; return r; }
    static Rg none() { Rg r; r.st = 2; return r; }
    static Rg any() { return mk(-1022, 1024, -1074); }
    static bool same(const Rg &a, const Rg &b) { return a.st == b.st && (a.st != 1 || (a.lo == b.lo && a.hi == b.hi && a.q == b.q)); }
    const Rg &R(Val v) { static const Rg n = none(); v = res(v); return v ? rg[v] : n; }
    static bool add_safe(const Rg &a, const Rg &b) { return std::min(a.q, b.q) >= -1022 && std::max(a.hi, b.hi) + 1 <= 1020; }
    static bool mul_safe(const Rg &a, const Rg &b) { return a.lo + b.lo >= -900 && a.hi + b.hi <= 1020; }
    Rg arith(unsigned k, Val v, const Rg &a, const Rg &b)
    {
        if (a.st == 0 || b.st == 0) return Rg();
        if (a.st == 1 && b.st == 1) {
            const bool mul = k == FK_MUL;
            Rg r = mul ? mk(a.lo + b.lo, a.hi + b.hi, a.q + b.q) : mk(std::min(a.q, b.q), std::max(a.hi, b.hi) + 1, std::min(a.q, b.q));
            if (mul ? mul_safe(a, b) : add_safe(a, b)) return r;
            if (!fok[v]) return none();
            r.lo = std::max(r.lo, -1022), r.hi = std::min(r.hi, 1024), r.q = std::max(r.q, -1074);  // past its FBad trap
            return r;
        }
        return fok[v] ? any() : none();
    }
    Rg value_range(Val v)
    {
        const Inst &i = I(v);
        if (i.ty != Ty::F64) return none();
        switch (i.op) {
        case Op::FFromF32: return fok[v] ? mk(-126, 128, -149) : none();
        case Op::FFromI32: return mk(0, 31, 0);
        case Op::FNeg: case Op::FAbs: return R(i.a);
        case Op::FRoundI: {
            const Rg a = R(i.a);
            if (a.st == 0) return Rg();
            return a.st == 1 ? mk(0, std::max(a.hi, 0) + 1, 0) : fok[v] ? any() : none();
        }
        case Op::FAdd: return arith(FK_ADD, v, R(i.a), R(i.b));
        case Op::FSub: return arith(FK_SUB, v, R(i.a), R(i.b));
        case Op::FMul: return arith(FK_MUL, v, R(i.a), R(i.b));
        default: return fok[v] ? any() : none();  // FFromF64 past its guard, FDiv / FSqrt past FBad, ...
        }
    }
    void ranges()
    {
        rg.assign(f.insts.size() + 1, Rg());
        std::vector<int> changes(f.insts.size() + 1, 0);
        for (int round = 0; round < 16; round++) {
            bool changed = false;
            auto set = [&](Val v, Rg r) {
                if (r.st == 1) r.lo = std::max(r.lo, -30000), r.hi = std::min(r.hi, 30000), r.q = std::max(r.q, -30000);
                if (same(rg[v], r)) return;
                if (r.st == 1 && rg[v].st == 1 && ++changes[v] > 3) r = any();  // widening (loops)
                if (same(rg[v], r)) return;
                rg[v] = r, changed = true;
            };
            // block parameters: the join over the edges into them; none for blocks entered from outside
            std::vector<Rg> pin(f.insts.size() + 1, Rg());
            for (size_t q = 0; q < f.blocks.size(); q++) {
                const Term &t = f.blocks[q].term;
                auto edge = [&](int to, const std::vector<Val> &args) {
                    if (to < 0) return;
                    const auto &ps = f.blocks[(size_t)to].params;
                    for (size_t k = 0; k < ps.size() && k < args.size(); k++) {
                        Rg &p = pin[ps[k]];
                        const Rg &a = R(args[k]);
                        if (p.st == 2 || a.st == 0) continue;
                        if (a.st == 2) p = none();
                        else if (p.st == 0) p = a;
                        else p = mk(std::min(p.lo, a.lo), std::max(p.hi, a.hi), std::min(p.q, a.q));
                    }
                };
                if (t.end == End::Jump || t.end == End::Branch) edge(t.t, t.targs);
                if (t.end == End::Branch) edge(t.f, t.fargs);
            }
            for (size_t b = 0; b < f.blocks.size(); b++) {
                for (Val p : f.blocks[b].params) set(p, I(p).ty != Ty::F64 || !has_edges(b) ? none() : pin[p]);
                for (Val v : f.blocks[b].body) set(v, value_range(v));
            }
            if (!changed) break;
        }
        for (Rg &r : rg)
            if (r.st == 0) r = none();
    }
    // the checks the ranges prove: 0 (their Traps go in rule 4)
    void range_drops()
    {
        for (auto &blk : f.blocks)
            for (Val t : blk.body) {
                if (I(t).op != Op::Trap) continue;
                const Val g = res(I(t).a);
                if (!g) continue;
                const Inst &i = I(g);
                bool drop = false;
                if (i.op == Op::FBad && (i.aux == FK_ADD || i.aux == FK_SUB || i.aux == FK_MUL)) {
                    const Rg &a = R(i.a), &b = R(i.b);
                    drop = a.st == 1 && b.st == 1 && (i.aux == FK_MUL ? mul_safe(a, b) : add_safe(a, b));
                } else if (i.op == Op::F32StBad) {
                    const Rg &a = R(i.a);
                    drop = a.st == 1 && a.lo >= -126 && a.hi <= 127;
                } else if (i.op == Op::FRangeBad) {
                    const Rg &a = R(i.a);
                    drop = a.st == 1 && a.hi <= (i.aux == 2 ? 14 : i.aux == 4 ? 30 : 62);
                }
                if (drop) make_const(g, 0), g_range_drops++;
            }
    }

    // ---- 1. local value numbering
    using Key = std::tuple<int, uint32_t, int, uint32_t, Val, Val, Val, Val>;
    bool number(IrBlock &blk)
    {
        bool any = false;
        std::map<Key, Val> seen;
        for (Val v : blk.body) {
            Inst &i = I(v);
            resolve_operands(i);
            if (i.op == Op::Put || i.op == Op::Interp || i.op == Op::Helper) {  // state reads before it are stale
                for (auto it = seen.begin(); it != seen.end();)
                    if (state_read((Op)std::get<0>(it->first)) &&
                        (i.op != Op::Put || std::get<0>(it->first) != (int)Op::Get || std::get<1>(it->first) == i.aux))
                        it = seen.erase(it);
                    else ++it;
                continue;
            }
            if (!numberable(i.op) || alias[v]) continue;
            const Key k{(int)i.op, i.aux, (int)i.ty, i.imm, i.a, i.b, i.c, i.d};
            auto it = seen.find(k);
            if (it == seen.end()) seen.emplace(k, v);
            else alias[v] = it->second, any = true;
        }
        return any;
    }

    // ---- 4. traps
    bool traps(IrBlock &blk)
    {
        bool any = false;
        std::vector<Val> tested;
        std::vector<Val> out;
        out.reserve(blk.body.size());
        for (Val v : blk.body) {
            Inst &i = I(v);
            if (i.op == Op::Trap) {
                i.a = res(i.a);
                uint32_t k;
                if (konst(i.a, k) && k == 0) { any = true; continue; }
                if (std::find(tested.begin(), tested.end(), i.a) != tested.end()) { any = true; continue; }
                tested.push_back(i.a);
            }
            out.push_back(v);
        }
        blk.body.swap(out);
        return any;
    }

    // ---- 6. (F1b) across blocks: known-zero bits of I32 block parameters (the AND over the edges into them; blocks
    // entered from outside know nothing), and a walk of the dominator tree that numbers pure ops (no state reads: a
    // Put on another path may lie between) and drops a Trap on a value a dominating Trap already tested (it passed: 0).
    // The dominators are those of the graph without the call -> return-site edges, rooted at every block entered from
    // outside (the entry, return sites): every path from a root to a block passes its dominators, so no value numbered
    // across blocks is live into a return site (the backend refuses that: its registers are garbage there)
    std::vector<std::vector<int>> kids;
    std::vector<int> roots;
    void dom_tree()
    {
        const size_t n = f.blocks.size();
        std::vector<std::vector<int>> preds(n);
        for (size_t b = 0; b < n; b++) {
            const Term &t = f.blocks[b].term;
            const bool call = t.end == End::Call || t.end == End::IndirectCall;
            for (int s : successors_of(f, (int)b))
                if (s >= 0 && (size_t)s < n && !(call && s == t.f)) preds[(size_t)s].push_back((int)b);
        }
        std::vector<uint8_t> root(n, 0);
        for (size_t b = 0; b < n; b++) root[b] = !has_edges(b) || preds[b].empty();
        std::vector<std::vector<uint8_t>> dom(n, std::vector<uint8_t>(n, 1));  // dom[b][d]: d dominates b
        for (size_t b = 0; b < n; b++)
            if (root[b]) dom[b].assign(n, 0), dom[b][b] = 1;
        for (bool ch = true; ch;) {
            ch = false;
            for (size_t b = 0; b < n; b++) {
                if (root[b]) continue;
                std::vector<uint8_t> d(n, 1);
                for (int p : preds[b])
                    for (size_t k = 0; k < n; k++) d[k] &= dom[(size_t)p][k];
                d[b] = 1;
                if (d != dom[b]) dom[b].swap(d), ch = true;
            }
        }
        kids.assign(n, {}), roots.clear();
        for (size_t b = 0; b < n; b++) {
            if (root[b]) { roots.push_back((int)b); continue; }
            int best = -1;  // the immediate dominator: the strict dominator with the most dominators of its own
            size_t bestn = 0;
            for (size_t d = 0; d < n; d++) {
                if (d == b || !dom[b][d]) continue;
                const size_t c = (size_t)std::count(dom[d].begin(), dom[d].end(), (uint8_t)1);
                if (best < 0 || c > bestn) best = (int)d, bestn = c;
            }
            if (best >= 0) kids[(size_t)best].push_back((int)b);
            else roots.push_back((int)b);  // unreachable from every root: walked on its own
        }
    }
    void param_kz()
    {
        std::vector<uint32_t> acc(f.insts.size() + 1, 0);
        std::vector<uint8_t> got(f.insts.size() + 1, 0);
        for (const IrBlock &blk : f.blocks) {
            const Term &t = blk.term;
            auto edge = [&](int to, const std::vector<Val> &args) {
                if (to < 0) return;
                const auto &ps = f.blocks[(size_t)to].params;
                for (size_t k = 0; k < ps.size() && k < args.size(); k++) {
                    const uint32_t z = known_zero(args[k]);
                    acc[ps[k]] = got[ps[k]] ? acc[ps[k]] & z : z, got[ps[k]] = 1;
                }
            };
            if (t.end == End::Jump || t.end == End::Branch) edge(t.t, t.targs);
            if (t.end == End::Branch) edge(t.f, t.fargs);
        }
        for (size_t b = 0; b < f.blocks.size(); b++)
            for (Val p : f.blocks[b].params) kz[p] = I(p).ty == Ty::I32 && got[p] && has_edges(b) ? acc[p] : 0;
    }
    bool global(int b, std::map<Key, Val> seen, std::vector<Val> tested)
    {
        bool any = false;
        IrBlock &blk = f.blocks[(size_t)b];
        std::vector<Val> out;
        out.reserve(blk.body.size());
        for (Val v : blk.body) {
            Inst &i = I(v);
            resolve_operands(i);
            if (i.op == Op::Trap) {
                uint32_t k;
                if ((konst(i.a, k) && k == 0) || std::find(tested.begin(), tested.end(), i.a) != tested.end()) { any = true, g_global_drops++; continue; }
                tested.push_back(i.a);
            } else if (numberable(i.op) && !state_read(i.op) && !alias[v]) {
                const Key key{(int)i.op, i.aux, (int)i.ty, i.imm, i.a, i.b, i.c, i.d};
                auto it = seen.find(key);
                if (it == seen.end()) seen.emplace(key, v);
                else alias[v] = it->second, any = true;
            }
            out.push_back(v);
        }
        blk.body.swap(out);
        for (int c : kids[(size_t)b]) any |= global(c, seen, tested);
        return any;
    }

    void run()
    {
        fok_facts();
        if (g_opt_ranges) ranges(), range_drops();
        kz.assign(f.insts.size() + 1, 0);
        if (g_opt_global) dom_tree();
        for (int round = 0; round < 4; round++) {
            bool any = false;
            if (g_opt_global) param_kz();
            for (auto &blk : f.blocks)
                for (Val v : blk.body)
                    if (!alias[v] && fold(v)) any = true;
            for (auto &blk : f.blocks) any |= number(blk);
            for (auto &blk : f.blocks) any |= traps(blk);
            if (g_opt_global)
                for (int r : roots) any |= global(r, {}, {});
            if (!any) break;
        }
        // every use through the aliases (cleanup's own rewrite covers bodies, terminators and maps again)
        for (auto &blk : f.blocks) {
            for (Val id : blk.body) resolve_operands(I(id));
            blk.term.v = res(blk.term.v);
            for (Val &a : blk.term.targs) a = res(a);
            for (Val &a : blk.term.fargs) a = res(a);
        }
        for (auto &m : f.maps)
            for (auto &e : m) e.second = res(e.second);
    }
};

}  // namespace

void optimize(IrFunc &f)
{
    Opt o(f);
    o.run();
    cleanup(f);
}

}  // namespace funit
}  // namespace x86
