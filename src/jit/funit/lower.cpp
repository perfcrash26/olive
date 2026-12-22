// Flags lowering (lower.h): every FLAGS value of an SSA-form unit becomes five I32 components, the parts of the lazy
// record Cpu holds (lf_kind, lf_a, lf_b, lf_r and the arithmetic EFLAGS bits under it). A record's kind is a constant
// where the IR knows it (Flags), so conditions on it become CondK (one compare in the backend); the base bits matter
// only under inc / dec (CF) and FlagsBits. After it no FLAGS value is left: the backend allocates I32 values only.
#include "jit/funit/lower.h"

#include <algorithm>
#include <map>

#include "cpu/x86_cpu.h"
#include "cpu/x86_lazyflags.h"
#include "jit/funit/promote.h"

namespace x86 {
namespace funit {

namespace {

// edges' argument lists into block b from block q (a Branch with both targets b has two)
void edge_args(IrFunc &f, size_t q, size_t b, std::vector<std::vector<Val> *> &lists)
{
    Term &t = f.blocks[q].term;
    if ((t.end == End::Jump || t.end == End::Branch) && t.t == (int)b) lists.push_back(&t.targs);
    if (t.end == End::Branch && t.f == (int)b) lists.push_back(&t.fargs);
}

bool pure(Op op)
{
    switch (op) {
    case Op::Mark: case Op::Put: case Op::Store: case Op::VStore: case Op::Trap: case Op::Interp: case Op::Helper:
    case Op::Load: case Op::VLoad:
        return false;
    default: return true;
    }
}

}  // namespace

// parameters whose arguments are all one value or one constant are replaced by it; then dead code goes
void cleanup(IrFunc &f)
{
    const size_t nb = f.blocks.size();
    std::vector<std::vector<int>> preds(nb);
    for (size_t b = 0; b < nb; b++) {
        std::vector<int> s = successors_of(f, (int)b);
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        for (int x : s) preds[(size_t)x].push_back((int)b);
    }
    std::vector<Val> alias(f.insts.size() + 1, 0);
    auto resolve = [&](Val v) { while (v && alias[v]) v = alias[v]; return v; };
    for (bool any = true; any;) {
        any = false;
        for (size_t b = 0; b < nb; b++) {
            IrBlock &blk = f.blocks[b];
            for (size_t k = 0; k < blk.params.size();) {
                const Val p = blk.params[k];
                Val same = 0;
                bool one = true, kon = true;
                uint32_t kv = 0;
                bool kseen = false;
                for (int q : preds[b]) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args(f, (size_t)q, b, lists);
                    for (auto *l : lists) {
                        const Val a = resolve((*l)[k]);
                        if (a == p) continue;
                        if (same && a != same) one = false;
                        if (!same) same = a;
                        const Inst &ai = f.at(a);
                        if (ai.op != Op::Const) kon = false;
                        else if (kseen && ai.imm != kv) kon = false;
                        else kv = ai.imm, kseen = true;
                    }
                }
                if (!same || (!one && !kon)) { k++; continue; }
                if (one) alias[p] = same;
                else {  // one constant: the parameter becomes it
                    Inst &pi = f.at(p);
                    pi.op = Op::Const, pi.imm = kv, pi.aux = 0;
                    blk.body.insert(blk.body.begin(), p);
                }
                blk.params.erase(blk.params.begin() + (long)k);
                for (int q : preds[b]) {
                    std::vector<std::vector<Val> *> lists;
                    edge_args(f, (size_t)q, b, lists);
                    for (auto *l : lists) l->erase(l->begin() + (long)k);
                }
                any = true;
            }
            for (size_t k = 0; k < blk.params.size(); k++) f.at(blk.params[k]).aux = (uint32_t)k;
        }
    }
    for (auto &blk : f.blocks) {
        for (Val id : blk.body) {
            Inst &i = f.at(id);
            i.a = resolve(i.a), i.b = resolve(i.b), i.c = resolve(i.c), i.d = resolve(i.d);
            if (i.op == Op::FlagsMat) i.imm = resolve(i.imm);
        }
        blk.term.v = resolve(blk.term.v);
        for (Val &a : blk.term.targs) a = resolve(a);
        for (Val &a : blk.term.fargs) a = resolve(a);
    }
    for (auto &m : f.maps)
        for (auto &e : m) e.second = resolve(e.second);

    // dead code
    std::vector<uint8_t> live(f.insts.size() + 1, 0);
    std::vector<Val> work;
    auto mark = [&](Val v) { if (v && !live[v]) live[v] = 1, work.push_back(v); };
    std::vector<std::pair<int, int>> pos(f.insts.size() + 1, {-1, -1});
    for (size_t b = 0; b < nb; b++)
        for (size_t k = 0; k < f.blocks[b].params.size(); k++) pos[f.blocks[b].params[k]] = {(int)b, (int)k};
    for (auto &blk : f.blocks) {
        for (Val id : blk.body)
            if (!pure(f.at(id).op)) mark(id);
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
                edge_args(f, (size_t)q, b, lists);
                for (auto *l : lists) mark((*l)[k]);
            }
        }
    }
    for (size_t b = 0; b < nb; b++) {
        IrBlock &blk = f.blocks[b];
        blk.body.erase(std::remove_if(blk.body.begin(), blk.body.end(), [&](Val v) { return !live[v]; }), blk.body.end());
        for (size_t k = blk.params.size(); k-- > 0;) {
            if (live[blk.params[k]]) continue;
            for (int q : preds[b]) {
                std::vector<std::vector<Val> *> lists;
                edge_args(f, (size_t)q, b, lists);
                for (auto *l : lists) l->erase(l->begin() + (long)k);
            }
            blk.params.erase(blk.params.begin() + (long)k);
        }
        for (size_t k = 0; k < blk.params.size(); k++) f.at(blk.params[k]).aux = (uint32_t)k;
    }
}

namespace {

struct Comp {
    Val k = 0, a = 0, b = 0, r = 0, e = 0;
};

struct Lower {
    IrFunc &f;
    std::vector<Comp> comp;
    std::vector<Val> out;           // the block being rebuilt
    std::map<uint32_t, Val> konsts; // its constants
    bool unset = false;             // a FLAGS operand had no components (its definition was not lowered first)

    explicit Lower(IrFunc &fn) : f(fn), comp(fn.insts.size() + 1) {}

    Val emit(Op op, uint32_t aux, Val a = 0, Val b = 0, Val c = 0, Val d = 0, uint32_t imm = 0)
    {
        Inst i;
        i.op = op, i.ty = Ty::I32, i.aux = aux, i.imm = imm, i.a = a, i.b = b, i.c = c, i.d = d;
        if (op == Op::Put) i.ty = Ty::None;
        const Val v = f.add(i);
        comp.resize(f.insts.size() + 1);
        out.push_back(v);
        return v;
    }
    Val konst(uint32_t x)
    {
        auto it = konsts.find(x);
        if (it != konsts.end()) return it->second;
        return konsts[x] = emit(Op::Const, 0, 0, 0, 0, 0, x);
    }
    bool kconst(const Comp c, uint32_t &kind)
    {
        if (!c.k) { unset = true; kind = 0; return true; }
        const Inst &i = f.at(c.k);
        if (i.op != Op::Const) return false;
        kind = i.imm;
        return true;
    }
    // the arithmetic EFLAGS bits of a FLAGS value
    Val mat(const Comp c)
    {
        uint32_t kind;
        if (kconst(c, kind) && kind == 0) return c.e;
        return emit(Op::FlagsMat, 0, c.k, c.a, c.b, c.r, c.e);
    }
    // its CF as 0 / 1 (= the F_CF bit)
    Val cf(const Comp c)
    {
        uint32_t kind;
        if (kconst(c, kind)) {
            const uint32_t op = kind >> 2;
            if (kind == 0) return emit(Op::And, 0, c.e, konst(F_CF));
            if (op == jit::LF_INC || op == jit::LF_DEC) return c.e;
            return emit(Op::CondK, 2 | kind << 4, c.a, c.b, c.r, c.e);
        }
        // the kind known at run time only: a FlagsMat for CF alone (aux 1: the backend inlines the common kinds)
        return emit(Op::And, 0, emit(Op::FlagsMat, 1, c.k, c.a, c.b, c.r, c.e), konst(F_CF));
    }
    Val sel(Val c, Val x, Val y) { return x == y ? x : emit(Op::Select, 0, c, x, y); }

    void inst(Val id)
    {
        Inst i = f.at(id);  // a copy: emit grows insts
        const bool fl = i.ty == Ty::FLAGS;
        switch (i.op) {
        case Op::Flags: {
            Comp c;
            c.k = konst(i.aux), c.a = i.a, c.b = i.b, c.r = i.c;
            const uint32_t op = i.aux >> 2;
            c.e = op == jit::LF_INC || op == jit::LF_DEC ? cf(comp[i.d]) : konst(0);
            comp[id] = c;
            return;
        }
        case Op::Get:
            if (i.aux != L_FLAGS) break;
            {
                const Comp g{emit(Op::Get, L_LFK), emit(Op::Get, L_LFA), emit(Op::Get, L_LFB), emit(Op::Get, L_LFR), emit(Op::Get, L_EFL)};
                comp[id] = g;  // (emit resizes comp: never assign into it while emitting)
            }
            return;
        case Op::Put:
            if (i.aux != L_FLAGS) break;
            put(comp[i.a]);
            return;
        case Op::FlagsBits: {
            // every arithmetic bit given (imul, mul): the earlier flags are not read (no FlagsMat helper call)
            const Val mine = emit(Op::And, 0, i.a, konst(i.aux & F_ARITH));
            const Val e = (F_ARITH & ~i.aux) == 0 ? mine : emit(Op::Or, 0, emit(Op::And, 0, mat(comp[i.d]), konst(F_ARITH & ~i.aux)), mine);
            const Val z = konst(0);
            comp[id] = Comp{z, z, z, z, e};
            return;
        }
        case Op::FlagsRead: {
            const Val m = mat(comp[i.a]), k = konst(F_ARITH);
            Inst n;
            n.op = Op::And, n.ty = Ty::I32, n.a = m, n.b = k;
            f.at(id) = n;  // id is redefined in place: its uses stay valid
            out.push_back(id);
            return;
        }
        case Op::Cond: {
            const Comp c = comp[i.a];
            uint32_t kind;
            Inst n;
            n.ty = Ty::I32;
            if (kconst(c, kind) && kind) n.op = Op::CondK, n.aux = i.aux | kind << 4, n.a = c.a, n.b = c.b, n.c = c.r, n.d = c.e;
            else n.op = Op::CondE, n.aux = i.aux, n.a = mat(c);
            f.at(id) = n;
            out.push_back(id);
            return;
        }
        case Op::Select:
            if (!fl) break;
            {
                const Comp x = comp[i.b], y = comp[i.c];
                const Comp n{sel(i.a, x.k, y.k), sel(i.a, x.a, y.a), sel(i.a, x.b, y.b), sel(i.a, x.r, y.r), sel(i.a, x.e, y.e)};
                comp[id] = n;
            }
            return;
        case Op::Param:
            if (fl) return;  // replaced by its five (see params)
            break;
        default: break;
        }
        out.push_back(id);
    }
    void put(const Comp c)
    {
        unset |= !c.k;
        emit(Op::Put, L_LFK, c.k), emit(Op::Put, L_LFA, c.a), emit(Op::Put, L_LFB, c.b), emit(Op::Put, L_LFR, c.r);
        emit(Op::Put, L_EFL, c.e);
    }
    std::vector<Val> expand(const std::vector<Val> &args)
    {
        std::vector<Val> r;
        for (Val v : args) {
            if (f.at(v).ty != Ty::FLAGS) { r.push_back(v); continue; }
            const Comp &c = comp[v];
            unset |= !c.k;
            r.push_back(c.k), r.push_back(c.a), r.push_back(c.b), r.push_back(c.r), r.push_back(c.e);
        }
        return r;
    }

    bool run(std::string *err)
    {
        // parameters first (values may flow around loops): each FLAGS parameter becomes five I32 ones
        for (IrBlock &b : f.blocks) {
            std::vector<Val> ps;
            for (Val p : b.params) {
                if (f.at(p).ty != Ty::FLAGS) { ps.push_back(p); continue; }
                Comp c;
                Val *dst[5] = {&c.k, &c.a, &c.b, &c.r, &c.e};
                for (Val *d : dst) {
                    Inst n;
                    n.op = Op::Param, n.ty = Ty::I32;
                    *d = f.add(n);
                    ps.push_back(*d);
                }
                comp.resize(f.insts.size() + 1);
                comp[p] = c;
            }
            for (size_t k = 0; k < ps.size(); k++) f.at(ps[k]).aux = (uint32_t)k;
            b.params = ps;
        }
        // blocks in dominator order (a value's components exist before its uses)
        const std::vector<int> idom = immediate_dominators(f);
        std::vector<std::vector<int>> kids(f.blocks.size());
        for (size_t b = 1; b < f.blocks.size(); b++)
            if (idom[b] >= 0) kids[(size_t)idom[b]].push_back((int)b);
        std::vector<int> order, st = {0};
        while (!st.empty()) {
            const int b = st.back();
            st.pop_back();
            order.push_back(b);
            for (int k : kids[(size_t)b]) st.push_back(k);
        }
        for (size_t b = 0; b < f.blocks.size(); b++)
            if (idom[b] < 0) order.push_back((int)b);
        for (int bi : order) {
            IrBlock &b = f.blocks[(size_t)bi];
            out.clear(), konsts.clear();
            const std::vector<Val> body = b.body;
            for (Val id : body) inst(id);
            f.blocks[(size_t)bi].body = out;
        }
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            Term &t = f.blocks[bi].term;
            t.targs = expand(t.targs), t.fargs = expand(t.fargs);
        }
        for (auto &m : f.maps) {
            std::vector<std::pair<uint16_t, Val>> n;
            for (auto &e : m) {
                if (e.first != L_FLAGS) { n.push_back(e); continue; }
                const Comp &c = comp[e.second];
                unset |= !c.k;
                n.push_back({L_LFK, c.k}), n.push_back({L_LFA, c.a}), n.push_back({L_LFB, c.b}), n.push_back({L_LFR, c.r});
                n.push_back({L_EFL, c.e});
            }
            m = n;
        }
        // the FLAGS instructions left (Flags, FLAGS Select, Get / Put of L_FLAGS were not kept) are unreferenced now
        for (Inst &i : f.insts)
            if (i.ty == Ty::FLAGS) i.op = Op::Const, i.ty = Ty::I32, i.imm = 0, i.a = i.b = i.c = i.d = 0;
        if (unset) { if (err) *err = "a flags operand without components"; return false; }
        cleanup(f);
        const std::string e = verify(f);
        if (!e.empty()) { if (err) *err = e; return false; }
        return true;
    }
};

// ---- step 6b: the lazy x87 status word (ir_interp.h X87Lazy). Each X87S value becomes {b I32, s, v, e F64}: Get
// L_FSW {Get L_FSWI, 0, 0, 0}; X87St 0 {b & ~C1, s, 0, 0}, 1 {b & ~C1, s + |e|, ref, e}, 2 {(b & ~(C1 C3 C2 C0)) | cc,
// s, 0, 0}, 3 {w, 0, 0, 0}; X87Mat and Put L_FSW build the word once (X87Mat aux 1); parameters split in four;
// state maps hold L_FSWI, L_XSS, L_XSE, L_XSV in that order
struct XComp {
    Val b = 0, s = 0, v = 0, e = 0;
};

struct LowerX87 {
    IrFunc &f;
    std::vector<XComp> comp;
    std::vector<Val> out;
    std::map<uint32_t, Val> konsts;
    Val fzero = 0;  // 0.0 in the block being rebuilt
    bool unset = false;

    explicit LowerX87(IrFunc &fn) : f(fn), comp(fn.insts.size() + 1) {}

    Val emit(Op op, Ty ty, uint32_t aux, Val a = 0, Val b = 0, Val c = 0, Val d = 0, uint32_t imm = 0)
    {
        Inst i;
        i.op = op, i.ty = ty, i.aux = aux, i.imm = imm, i.a = a, i.b = b, i.c = c, i.d = d;
        const Val v = f.add(i);
        comp.resize(f.insts.size() + 1);
        out.push_back(v);
        return v;
    }
    Val konst(uint32_t x)
    {
        auto it = konsts.find(x);
        if (it != konsts.end()) return it->second;
        return konsts[x] = emit(Op::Const, Ty::I32, 0, 0, 0, 0, 0, x);
    }
    Val zero()
    {
        if (!fzero) fzero = emit(Op::FFromI32, Ty::F64, 0, konst(0));
        return fzero;
    }
    XComp get(Val x)
    {
        const XComp c = comp[x];
        unset |= !c.b;
        return c;
    }
    Val mat(const XComp &c) { return emit(Op::X87Mat, Ty::I32, 1, c.b, c.s, c.v, c.e); }

    void inst(Val id)
    {
        const Inst i = f.at(id);  // a copy: emit grows insts
        switch (i.op) {
        case Op::Get:
            if (i.aux != L_FSW) break;
            {
                const Val w = emit(Op::Get, Ty::I32, L_FSWI);
                const Val z = zero();
                comp[id] = XComp{w, z, z, z};
            }
            return;
        case Op::Put:
            if (i.aux != L_FSW) break;
            {
                const XComp c = get(i.a);
                emit(Op::Put, Ty::None, L_FSWI, mat(c));
            }
            return;
        case Op::X87St: {
            XComp n;
            const Val z = zero();
            if (i.aux == 3) n = XComp{i.a, z, z, z};
            else {
                const XComp p = get(i.a);
                if (i.aux == 0) n = XComp{emit(Op::And, Ty::I32, 0, p.b, konst(~0x200u)), p.s, z, z};
                else if (i.aux == 1)
                    n = XComp{emit(Op::And, Ty::I32, 0, p.b, konst(~0x200u)), emit(Op::FAdd, Ty::F64, 0, p.s, emit(Op::FAbs, Ty::F64, 0, i.b)), i.c, i.b};
                else n = XComp{emit(Op::Or, Ty::I32, 0, emit(Op::And, Ty::I32, 0, p.b, konst(~0x4700u)), i.b), p.s, z, z};
            }
            comp[id] = n;
            return;
        }
        case Op::X87Mat:
            if (i.aux != 0) break;
            {
                const XComp c = get(i.a);
                Inst n;
                n.op = Op::X87Mat, n.ty = Ty::I32, n.aux = 1, n.a = c.b, n.b = c.s, n.c = c.v, n.d = c.e;
                f.at(id) = n;  // redefined in place: its uses stay valid
                out.push_back(id);
            }
            return;
        case Op::Select:
            if (i.ty != Ty::X87S) break;
            unset = true;  // the lift makes none
            return;
        case Op::Param:
            if (i.ty == Ty::X87S) return;  // replaced by its four
            break;
        default: break;
        }
        out.push_back(id);
    }
    std::vector<Val> expand(const std::vector<Val> &args)
    {
        std::vector<Val> r;
        for (Val v : args) {
            if (f.at(v).ty != Ty::X87S) { r.push_back(v); continue; }
            const XComp c = get(v);
            r.push_back(c.b), r.push_back(c.s), r.push_back(c.v), r.push_back(c.e);
        }
        return r;
    }

    bool run(std::string *err)
    {
        for (IrBlock &b : f.blocks) {
            std::vector<Val> ps;
            for (Val p : b.params) {
                if (f.at(p).ty != Ty::X87S) { ps.push_back(p); continue; }
                XComp c;
                Val *dst[4] = {&c.b, &c.s, &c.v, &c.e};
                for (int k = 0; k < 4; k++) {
                    Inst n;
                    n.op = Op::Param, n.ty = k == 0 ? Ty::I32 : Ty::F64;
                    *dst[k] = f.add(n);
                    ps.push_back(*dst[k]);
                }
                comp.resize(f.insts.size() + 1);
                comp[p] = c;
            }
            for (size_t k = 0; k < ps.size(); k++) f.at(ps[k]).aux = (uint32_t)k;
            b.params = ps;
        }
        const std::vector<int> idom = immediate_dominators(f);
        std::vector<std::vector<int>> kids(f.blocks.size());
        for (size_t b = 1; b < f.blocks.size(); b++)
            if (idom[b] >= 0) kids[(size_t)idom[b]].push_back((int)b);
        std::vector<int> order, st = {0};
        while (!st.empty()) {
            const int b = st.back();
            st.pop_back();
            order.push_back(b);
            for (int k : kids[(size_t)b]) st.push_back(k);
        }
        for (size_t b = 0; b < f.blocks.size(); b++)
            if (idom[b] < 0) order.push_back((int)b);
        for (int bi : order) {
            out.clear(), konsts.clear(), fzero = 0;
            const std::vector<Val> body = f.blocks[(size_t)bi].body;
            for (Val id : body) inst(id);
            f.blocks[(size_t)bi].body = out;
        }
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            Term &t = f.blocks[bi].term;
            t.targs = expand(t.targs), t.fargs = expand(t.fargs);
        }
        for (auto &m : f.maps) {
            std::vector<std::pair<uint16_t, Val>> n;
            for (auto &e : m) {
                if (e.first != L_FSW) { n.push_back(e); continue; }
                const XComp c = get(e.second);
                n.push_back({L_FSWI, c.b}), n.push_back({L_XSS, c.s}), n.push_back({L_XSE, c.e}), n.push_back({L_XSV, c.v});
            }
            m = n;
        }
        for (Inst &i : f.insts)
            if (i.ty == Ty::X87S) i.op = Op::Const, i.ty = Ty::I32, i.imm = 0, i.a = i.b = i.c = i.d = 0;
        if (unset) { if (err) *err = "an x87 status operand without parts"; return false; }
        cleanup(f);
        const std::string e = verify(f);
        if (!e.empty()) { if (err) *err = e; return false; }
        return true;
    }
};

}  // namespace

bool lower_flags(IrFunc &f, std::string *err)
{
    Lower l(f);
    return l.run(err);
}

bool lower_x87(IrFunc &f, std::string *err)
{
    LowerX87 l(f);
    return l.run(err);
}

}  // namespace funit
}  // namespace x86
