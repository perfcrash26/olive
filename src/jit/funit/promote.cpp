// State promotion (promote.h): the lift's state form -> SSA form. Locations become values; Get / Put stay only
// where guest state must be canonical in Cpu:
//  - writebacks (Put) before what reads or writes Cpu itself: Interp, Helper, and every way out of the unit (Exit,
//    Call, Return, indirect jumps, InterpNext), and on edges into blocks that start from canonical state (the
//    entry block, return sites: their values are fresh Gets);
//  - fresh Gets after Interp / Helper and at the start of those blocks (unused ones are dropped).
// Dirty analysis, per location: dirty = the current value is not (known to be) in Cpu. At a merge a location that
// round-trips exactly through Get / Put is dirty if any predecessor is (writing back a clean value is harmless);
// x87 slots (a Get converts the register to a double; one that is not becomes a NaN) and MMX halves (a writeback
// sets se) are dirty only if every predecessor is: a dirty predecessor writes back at its end.
// Every Mark gets the state map of its instruction (imm = index + 1 into IrFunc::maps: the dirty locations and their
// values): a guard (Trap) or a fault inside the instruction writes those back, then the interpreter runs it.
#include "jit/funit/promote.h"

#include <stdio.h>

#include <algorithm>

namespace x86 {
namespace funit {

namespace {

// an x87 Get converts (NaN: not a double); an MMX half's writeback also sets the register's se (Simd::set_mm)
bool exact_roundtrip(unsigned loc) { return !(loc >= L_X87 && loc < L_X87 + 8); }

bool leaves_unit(End e) { return e != End::Jump && e != End::Branch; }

bool has_effect(Op op)
{
    switch (op) {
    case Op::Mark: case Op::Put: case Op::Store: case Op::VStore: case Op::Trap: case Op::Interp: case Op::Helper:
    case Op::Load: case Op::VLoad:  // a load may touch MMIO
        return true;
    default:
        return false;
    }
}

using Bits = uint64_t;  // one bit per location (L_N <= 64)
static_assert(L_N <= 64, "location bits");

struct Promoter {
    IrFunc &f;
    size_t nb;
    std::vector<std::vector<int>> preds;     // per block, one entry per incoming edge (a block twice for a Branch to it twice)
    std::vector<uint8_t> fresh;              // blocks that start from canonical state (entry, return sites)
    std::vector<int> rpo;
    Bits used = 0, and_locs = 0;
    std::vector<Bits> din, dpre;             // dirty at block start / before the end writebacks
    // SSA construction
    std::vector<std::vector<Val>> cur;       // [block][loc]: the current value (0: not yet known)
    std::vector<uint8_t> sealed, done;
    std::vector<std::vector<std::pair<unsigned, Val>>> incomplete;
    std::vector<Val> alias;                  // Val -> what replaces it (0: itself)
    std::vector<unsigned> param_loc;         // Param Val -> its location (for incomplete params)

    explicit Promoter(IrFunc &ff) : f(ff), nb(ff.blocks.size()) {}

    Val resolve(Val v)
    {
        while (v && v < alias.size() && alias[v]) v = alias[v];
        return v;
    }
    Val add(const Inst &i)
    {
        const Val v = f.add(i);
        alias.resize(f.insts.size() + 1, 0);
        return v;
    }
    Val make(Op op, uint32_t aux, Ty ty, Val a = 0, uint32_t imm = 0)
    {
        Inst i;
        i.op = op, i.aux = aux, i.ty = ty, i.a = a, i.imm = imm;
        return add(i);
    }

    // the edges into each block; return-site / entry blocks
    void cfg()
    {
        preds.assign(nb, {});
        fresh.assign(nb, 0);
        fresh[0] = 1;
        for (size_t b = 0; b < nb; b++) {
            const Term &t = f.blocks[b].term;
            if (t.end == End::Jump) preds[(size_t)t.t].push_back((int)b);
            else if (t.end == End::Branch) preds[(size_t)t.t].push_back((int)b), preds[(size_t)t.f].push_back((int)b);
            else if ((t.end == End::Call || t.end == End::IndirectCall) && t.f >= 0) fresh[(size_t)t.f] = 1;
        }
        // reverse postorder over all edges (call edges included: return sites come after their call blocks)
        std::vector<uint8_t> seen(nb, 0);
        std::vector<std::pair<int, size_t>> st = {{0, 0}};
        seen[0] = 1;
        std::vector<int> post;
        while (!st.empty()) {
            auto &top = st.back();
            const std::vector<int> s = successors_of(f, top.first);
            if (top.second < s.size()) {
                const int x = s[top.second++];
                if (x >= 0 && !seen[(size_t)x]) seen[(size_t)x] = 1, st.push_back({x, 0});
            } else {
                post.push_back(top.first);
                st.pop_back();
            }
        }
        rpo.assign(post.rbegin(), post.rend());
        for (size_t b = 0; b < nb; b++)
            if (!seen[b]) rpo.push_back((int)b), fresh[b] = 1;  // unreachable: canonical (never runs)
    }

    // the locations the unit touches; the dirty analysis
    Bits wb_end(size_t b, Bits d) const  // locations written back at the end of b (d: dirty before)
    {
        const Term &t = f.blocks[b].term;
        if (leaves_unit(t.end)) {
            if (t.end == End::Call) {
                const auto it = f.call_flags.find(t.target);
                if (it != f.call_flags.end() && it->second == 0) return d & ~((Bits)1 << L_FLAGS);
            }
            return d;
        }
        Bits w = 0;
        const int s1 = t.t, s2 = t.end == End::Branch ? t.f : -1;
        for (int s : {s1, s2}) {
            if (s < 0) continue;
            if (fresh[(size_t)s]) w |= d;
            else w |= d & ~din[(size_t)s];
        }
        return w;
    }
    void dirty_analysis()
    {
        for (const Inst &i : f.insts)
            if (i.op == Op::Get || i.op == Op::Put) used |= (Bits)1 << i.aux;
        for (unsigned l = 0; l < L_N; l++)
            if (!exact_roundtrip(l)) and_locs |= (Bits)1 << l;
        din.assign(nb, 0), dpre.assign(nb, 0);
        for (size_t b = 0; b < nb; b++) din[b] = fresh[b] ? 0 : (and_locs & used);
        for (bool changed = true; changed;) {
            changed = false;
            for (int b : rpo) {
                Bits d = din[(size_t)b];
                for (Val id : f.blocks[(size_t)b].body) {
                    const Inst &i = f.at(id);
                    if (i.op == Op::Put) d |= (Bits)1 << i.aux;
                    else if (i.op == Op::Interp || i.op == Op::Helper) d = 0;
                }
                dpre[(size_t)b] = d;
            }
            for (size_t s = 0; s < nb; s++) {
                if (fresh[s]) continue;
                Bits o = 0, a = ~(Bits)0;
                for (int p : preds[s]) o |= dpre[(size_t)p], a &= dpre[(size_t)p];
                if (preds[s].empty()) a = 0;
                const Bits n = ((o & ~and_locs) | (a & and_locs)) & used;
                if (n != din[s]) din[s] = n, changed = true;
            }
        }
    }

    // ---- SSA construction (Braun et al.)
    Val new_param(size_t b, unsigned loc)
    {
        const Val p = make(Op::Param, loc, location_type(loc));
        param_loc.resize(f.insts.size() + 1, 0);
        param_loc[p] = loc;
        f.blocks[b].params.push_back(p);
        return p;
    }
    // the argument lists of the edges from p into s
    void edge_args(size_t p, size_t s, std::vector<std::vector<Val> *> &out)
    {
        Term &t = f.blocks[p].term;
        if ((t.end == End::Jump || t.end == End::Branch) && t.t == (int)s) out.push_back(&t.targs);
        if (t.end == End::Branch && t.f == (int)s) out.push_back(&t.fargs);
    }
    void add_param_operands(size_t b, unsigned loc, Val param)
    {
        const size_t k = std::find(f.blocks[b].params.begin(), f.blocks[b].params.end(), param) - f.blocks[b].params.begin();
        std::vector<int> ps = preds[b];
        std::sort(ps.begin(), ps.end());
        ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
        for (int p : ps) {
            const Val v = read(loc, (size_t)p);
            std::vector<std::vector<Val> *> lists;
            edge_args((size_t)p, b, lists);
            for (auto *l : lists) {
                if (l->size() <= k) l->resize(k + 1, 0);
                (*l)[k] = v;
            }
        }
    }
    Val read(unsigned loc, size_t b)
    {
        if (cur[b][loc]) return resolve(cur[b][loc]);
        Val v;
        if (!sealed[b]) {
            v = new_param(b, loc);
            incomplete[b].push_back({loc, v});
        } else if (preds[b].size() == 1 || (preds[b].size() == 2 && preds[b][0] == preds[b][1])) {
            v = read(loc, (size_t)preds[b][0]);
        } else {
            v = new_param(b, loc);
            cur[b][loc] = v;
            add_param_operands(b, loc, v);
        }
        cur[b][loc] = v;
        return v;
    }
    void seal(size_t b)
    {
        for (auto &pl : incomplete[b]) add_param_operands(b, pl.first, pl.second);
        incomplete[b].clear();
        sealed[b] = 1;
    }
    void remap(Inst &i)
    {
        i.a = resolve(i.a), i.b = resolve(i.b), i.c = resolve(i.c), i.d = resolve(i.d);
        if (i.op == Op::FlagsMat) i.imm = resolve(i.imm);  // its fifth operand (ir.cpp operands)
    }
    Val put(unsigned loc, Val v) { return make(Op::Put, loc, Ty::None, v); }
    Val get(unsigned loc) { return make(Op::Get, loc, location_type(loc)); }

    void block(size_t b)
    {
        IrBlock &blk = f.blocks[b];
        std::vector<Val> body;
        Bits d = din[b];
        auto fresh_gets = [&]() {
            for (unsigned l = 0; l < L_N; l++)
                if ((used >> l) & 1) {
                    const Val g = get(l);
                    body.push_back(g);
                    cur[b][l] = g;
                }
        };
        auto writeback = [&](Bits w) {
            for (unsigned l = 0; l < L_N; l++)
                if ((w >> l) & 1) body.push_back(put(l, read(l, b)));
        };
        if (fresh[b]) fresh_gets();
        const std::vector<Val> old = blk.body;
        for (Val id : old) {
            Inst &i = f.at(id);
            remap(i);
            switch (i.op) {
            case Op::Get: alias[id] = read(i.aux, b); break;
            case Op::Put: cur[b][i.aux] = i.a, d |= (Bits)1 << i.aux; break;
            case Op::Mark: {
                std::vector<std::pair<uint16_t, Val>> m;
                for (unsigned l = 0; l < L_N; l++)
                    if ((d >> l) & 1) m.push_back({(uint16_t)l, read(l, b)});
                // (read() may add parameters: f.insts grows, i is stale)
                if (m.empty()) f.at(id).imm = 0;
                else f.maps.push_back(std::move(m)), f.at(id).imm = (uint32_t)f.maps.size();
                body.push_back(id);
                break;
            }
            case Op::Interp: case Op::Helper:
                writeback(d);
                d = 0;
                body.push_back(id);
                fresh_gets();
                break;
            default: body.push_back(id); break;
            }
        }
        Term &t = f.blocks[b].term;  // (f.blocks does not grow here)
        t.v = resolve(t.v);
        const Bits w = wb_end(b, d);
        writeback(w);
        f.blocks[b].body = std::move(body);
        (void)blk;
    }

    // params whose arguments are all one value (or the param itself): replaced by that value
    bool remove_trivial()
    {
        bool any = false;
        for (size_t b = 0; b < nb; b++) {
            IrBlock &blk = f.blocks[b];
            for (size_t k = 0; k < blk.params.size();) {
                const Val p = blk.params[k];
                Val same = 0;
                bool trivial = true;
                std::vector<int> ps = preds[b];
                std::sort(ps.begin(), ps.end());
                ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
                for (int q : ps) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args((size_t)q, b, lists);
                    for (auto *l : lists) {
                        const Val a = resolve((*l)[k]);
                        if (a == p || a == same) continue;
                        if (same) { trivial = false; break; }
                        same = a;
                    }
                    if (!trivial) break;
                }
                if (!trivial || !same) { k++; continue; }
                alias[p] = same;
                blk.params.erase(blk.params.begin() + (long)k);
                for (int q : ps) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args((size_t)q, b, lists);
                    for (auto *l : lists) l->erase(l->begin() + (long)k);
                }
                any = true;
            }
        }
        return any;
    }

    void finish()
    {
        for (auto &blk : f.blocks) {
            for (Val id : blk.body) remap(f.at(id));
            blk.term.v = resolve(blk.term.v);
            for (Val &a : blk.term.targs) a = resolve(a);
            for (Val &a : blk.term.fargs) a = resolve(a);
        }
        for (auto &m : f.maps)
            for (auto &e : m) e.second = resolve(e.second);
    }

    // dead code: pure instructions and parameters nobody uses
    void dce()
    {
        std::vector<uint8_t> live(f.insts.size() + 1, 0);
        std::vector<Val> work;
        auto mark = [&](Val v) { if (v && !live[v]) live[v] = 1, work.push_back(v); };
        // param -> (block, index)
        std::vector<std::pair<int, int>> pos(f.insts.size() + 1, {-1, -1});
        for (size_t b = 0; b < nb; b++)
            for (size_t k = 0; k < f.blocks[b].params.size(); k++) pos[f.blocks[b].params[k]] = {(int)b, (int)k};
        for (auto &blk : f.blocks) {
            for (Val id : blk.body)
                if (has_effect(f.at(id).op)) mark(id);
            mark(blk.term.v);
        }
        for (auto &m : f.maps)
            for (auto &e : m) mark(e.second);
        while (!work.empty()) {
            const Val v = work.back();
            work.pop_back();
            const Inst &i = f.at(v);
            mark(i.a), mark(i.b), mark(i.c), mark(i.d);
            if (i.op == Op::FlagsMat) mark(i.imm);
            if (i.op == Op::Param && pos[v].first >= 0) {
                const size_t b = (size_t)pos[v].first, k = (size_t)pos[v].second;
                for (int q : preds[b]) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args((size_t)q, b, lists);
                    for (auto *l : lists) mark((*l)[k]);
                }
            }
        }
        for (size_t b = 0; b < nb; b++) {
            IrBlock &blk = f.blocks[b];
            blk.body.erase(std::remove_if(blk.body.begin(), blk.body.end(), [&](Val v) { return !live[v]; }), blk.body.end());
            for (size_t k = blk.params.size(); k-- > 0;) {
                if (live[blk.params[k]]) continue;
                std::vector<int> ps = preds[b];
                std::sort(ps.begin(), ps.end());
                ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
                for (int q : ps) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args((size_t)q, b, lists);
                    for (auto *l : lists) l->erase(l->begin() + (long)k);
                }
                blk.params.erase(blk.params.begin() + (long)k);
            }
        }
    }

    bool run(std::string *err)
    {
        if (f.ssa) return true;
        alias.assign(f.insts.size() + 1, 0);
        cfg();
        dirty_analysis();
        cur.assign(nb, std::vector<Val>(L_N, 0));
        sealed.assign(nb, 0), done.assign(nb, 0), incomplete.assign(nb, {});
        for (size_t b = 0; b < nb; b++)
            if (preds[b].empty()) sealed[b] = 1;
        for (int b : rpo) {
            block((size_t)b);
            done[(size_t)b] = 1;
            for (size_t s = 0; s < nb; s++) {
                if (sealed[s]) continue;
                bool all = true;
                for (int p : preds[s]) all &= done[(size_t)p] != 0;
                if (all) seal(s);
            }
        }
        while (remove_trivial()) {}
        finish();
        f.ssa = true;
        dce();
        const std::string e = verify(f);
        if (!e.empty()) {
            if (err) *err = e;
            return false;
        }
        return true;
    }
};

}  // namespace

bool promote(IrFunc &f, std::string *err)
{
    Promoter p(f);
    return p.run(err);
}

}  // namespace funit
}  // namespace x86
