// The tier-2 IR (ir.h): result types, the verifier and the text form.
#include "jit/funit/ir.h"

#include <stdio.h>

#include <algorithm>

namespace x86 {
namespace funit {

namespace {

const char *op_name(Op op)
{
    static const char *n[] = {"mark", "param", "const", "get", "put", "segbase", "segsel", "add", "sub", "and", "or", "xor", "shl", "shr",
                              "sar", "rol", "ror", "mul", "mulhu", "mulhs", "not", "neg", "zx8", "zx16", "sx8", "sx16", "eq", "ne", "ltu", "lts", "leu", "clz",
                              "ctz", "bswap", "divu", "remu", "divs", "rems", "divsbad", "select", "flags", "cond", "flagsbits",
                              "flagsread", "condk", "conde", "flagsmat", "load", "store", "fadd", "fsub", "fmul", "fdiv", "fsqrt", "fneg", "fabs",
                              "fbad", "ffromf32", "ffromf64", "ffromi32", "ffromi64", "ftof32", "fhi", "flo", "froundi",
                              "ftoi32", "ftoi64hi", "ftoi64lo", "fcmp", "fok", "x87base", "f32bad", "f64bad", "f32stbad",
                              "i64big", "frangebad", "ferrv", "x87st", "x87mat", "vload", "vstore", "vlane", "vmake", "vand", "vor", "vxor", "vandn",
                              "vfarith", "vferr", "vfbad", "trap", "interp", "helper"};
    static_assert(sizeof n / sizeof n[0] == (size_t)Op::Helper + 1, "op names");
    return n[(int)op];
}

const char *ty_name(Ty t)
{
    static const char *n[] = {"", "i32", "f64", "v128", "flags", "x87s"};
    return n[(int)t];
}

Ty loc_type(uint32_t loc)
{
    if (loc < L_FLAGS) return Ty::I32;
    if (loc == L_FLAGS) return Ty::FLAGS;
    if (loc >= L_X87 && loc < L_X87 + 8) return Ty::F64;
    if (loc >= L_XMM && loc < L_XMM + 8) return Ty::V128;
    if (loc == L_FSW) return Ty::X87S;
    if (loc >= L_XSS && loc <= L_XSV) return Ty::F64;
    return Ty::I32;
}

std::string loc_name(uint32_t loc)
{
    static const char *g[] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    char b[16];
    if (loc < L_FLAGS) return g[loc];
    if (loc == L_FLAGS) return "flags";
    if (loc >= L_X87 && loc < L_X87 + 8) return snprintf(b, sizeof b, "st%u", loc - L_X87), b;
    if (loc == L_X87TOP) return "top";
    if (loc >= L_XMM && loc < L_XMM + 8) return snprintf(b, sizeof b, "xmm%u", loc - L_XMM), b;
    if (loc == L_FCW) return "fcw";
    if (loc == L_MXCSR) return "mxcsr";
    if (loc == L_DF) return "df";
    if (loc >= L_MM && loc < L_MM + 16) return snprintf(b, sizeof b, "mm%u%s", (loc - L_MM) / 2, (loc - L_MM) & 1 ? "h" : "l"), b;
    if (loc == L_MMXS) return "mmxs";
    if (loc == L_MMSE) return "mmse";
    if (loc == L_FSWI) return "fswi";
    if (loc == L_XSS) return "xss";
    if (loc == L_XSE) return "xse";
    if (loc == L_XSV) return "xsv";
    static const char *x[] = {"tag", "fsw", "fop", "fip", "fdp", "fcs", "fds", "lfk", "lfa", "lfb", "lfr", "efl"};
    if (loc >= L_X87TAG && loc <= L_EFL) return x[loc - L_X87TAG];
    return snprintf(b, sizeof b, "loc%u", loc), b;
}

// the operands an op reads, and the type each must have (Ty::None: any)
struct Use {
    Val v;
    Ty want;
};
int uses(const IrFunc &f, const Inst &i, Use *u)
{
    switch (i.op) {
    case Op::Mark: case Op::Param: case Op::Const: case Op::Get: case Op::SegBase: case Op::SegSel: case Op::Interp: case Op::Helper: return 0;
    case Op::Put: u[0] = {i.a, i.aux < L_N ? loc_type(i.aux) : Ty::None}; return 1;
    case Op::Not: case Op::Neg: case Op::Zx8: case Op::Zx16: case Op::Sx8: case Op::Sx16: case Op::Clz: case Op::Ctz: case Op::Bswap:
    case Op::Trap:
        u[0] = {i.a, Ty::I32}; return 1;
    case Op::DivU: case Op::RemU: case Op::DivS: case Op::RemS: case Op::DivSBad:
        u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}, u[2] = {i.c, Ty::I32}; return 3;
    case Op::Select: u[0] = {i.a, Ty::I32}, u[1] = {i.b, f.at(i.c).ty}, u[2] = {i.c, f.at(i.b).ty}; return 3;
    case Op::FlagsBits: u[0] = {i.a, Ty::I32}, u[1] = {i.d, Ty::FLAGS}; return 2;
    case Op::FlagsRead: u[0] = {i.a, Ty::FLAGS}; return 1;
    case Op::Flags: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}, u[2] = {i.c, Ty::I32}, u[3] = {i.d, Ty::FLAGS}; return 4;
    case Op::Cond: u[0] = {i.a, Ty::FLAGS}; return 1;
    case Op::CondK: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}, u[2] = {i.c, Ty::I32}, u[3] = {i.d, Ty::I32}; return 4;
    case Op::CondE: u[0] = {i.a, Ty::I32}; return 1;
    case Op::FlagsMat: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}, u[2] = {i.c, Ty::I32}, u[3] = {i.d, Ty::I32}, u[4] = {i.imm, Ty::I32}; return 5;
    case Op::Load: u[0] = {i.a, Ty::I32}; return 1;
    case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FCmp:
        u[0] = {i.a, Ty::F64}, u[1] = {i.b, Ty::F64}; return 2;
    case Op::FSqrt: case Op::FNeg: case Op::FAbs: case Op::FToF32: case Op::FHi: case Op::FLo: case Op::FToI32:
    case Op::FToI64Hi: case Op::FToI64Lo: case Op::FRangeBad:
        u[0] = {i.a, Ty::F64}; return 1;
    case Op::FBad: {
        int n = 0;
        u[n++] = {i.a, Ty::F64};
        if (i.b) u[n++] = {i.b, Ty::F64};
        u[n++] = {i.c, Ty::F64};
        return n;
    }
    case Op::FFromF32: case Op::FFromI32: case Op::F32Bad: u[0] = {i.a, Ty::I32}; return 1;
    case Op::FFromF64: case Op::FFromI64: case Op::F64Bad: case Op::I64Big: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}; return 2;
    case Op::FRoundI: case Op::F32StBad: u[0] = {i.a, Ty::F64}, u[1] = {i.b, Ty::I32}; return 2;
    case Op::FOk: u[0] = {i.a, Ty::F64}; return 1;
    case Op::FErrV: {
        int n = 0;
        u[n++] = {i.a, Ty::F64};
        if (i.b) u[n++] = {i.b, Ty::F64};
        u[n++] = {i.c, Ty::F64};
        return n;
    }
    case Op::X87St:
        u[0] = {i.a, i.aux == 3 ? Ty::I32 : Ty::X87S};
        if (i.aux == 1) { u[1] = {i.b, Ty::F64}, u[2] = {i.c, Ty::F64}; return 3; }
        if (i.aux == 2) { u[1] = {i.b, Ty::I32}; return 2; }
        return 1;
    case Op::X87Mat:
        if (i.aux == 0) { u[0] = {i.a, Ty::X87S}; return 1; }
        u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::F64}, u[2] = {i.c, Ty::F64}, u[3] = {i.d, Ty::F64};
        return 4;
    case Op::X87Base: return 0;
    case Op::VLoad: u[0] = {i.a, Ty::I32}; return 1;
    case Op::VStore: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::V128}; return 2;
    case Op::VLane: u[0] = {i.a, Ty::V128}; return 1;
    case Op::VMake: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}, u[2] = {i.c, Ty::I32}, u[3] = {i.d, Ty::I32}; return 4;
    case Op::VAnd: case Op::VOr: case Op::VXor: case Op::VAndN: case Op::VFArith:
        u[0] = {i.a, Ty::V128}, u[1] = {i.b, Ty::V128}; return 2;
    case Op::VFErr: case Op::VFBad: u[0] = {i.a, Ty::V128}, u[1] = {i.b, Ty::V128}, u[2] = {i.c, Ty::V128}; return 3;
    case Op::Store: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}; return 2;
    default: u[0] = {i.a, Ty::I32}, u[1] = {i.b, Ty::I32}; return 2;  // binary I32
    }
    (void)f;
}

std::vector<int> successors(const IrBlock &b)
{
    std::vector<int> s;
    switch (b.term.end) {
    case End::Jump: s.push_back(b.term.t); break;
    case End::Branch: s.push_back(b.term.t), s.push_back(b.term.f); break;
    case End::Call: case End::IndirectCall: s.push_back(b.term.f); break;
    default: break;
    }
    return s;
}

}  // namespace

Ty location_type(uint32_t loc) { return loc_type(loc); }

std::vector<int> successors_of(const IrFunc &f, int b) { return successors(f.blocks[(size_t)b]); }

std::vector<int> immediate_dominators(const IrFunc &f)
{
    const size_t nb = f.blocks.size();
    // reverse postorder from block 0 (iterative DFS)
    std::vector<int> order, rpo_ix(nb, -1);
    std::vector<uint8_t> seen(nb, 0);
    std::vector<std::pair<int, size_t>> st = {{0, 0}};
    seen[0] = 1;
    std::vector<std::vector<int>> succ(nb);
    for (size_t i = 0; i < nb; i++) succ[i] = successors(f.blocks[i]);
    while (!st.empty()) {
        auto &top = st.back();
        if (top.second < succ[(size_t)top.first].size()) {
            const int s = succ[(size_t)top.first][top.second++];
            if (s >= 0 && (size_t)s < nb && !seen[(size_t)s]) seen[(size_t)s] = 1, st.push_back({s, 0});
        } else {
            order.push_back(top.first);
            st.pop_back();
        }
    }
    std::reverse(order.begin(), order.end());
    for (size_t i = 0; i < order.size(); i++) rpo_ix[(size_t)order[i]] = (int)i;
    std::vector<std::vector<int>> preds(nb);
    for (size_t i = 0; i < nb; i++)
        for (int s : succ[i])
            if (s >= 0 && (size_t)s < nb) preds[(size_t)s].push_back((int)i);
    std::vector<int> idom(nb, -1);
    idom[0] = 0;
    auto intersect = [&](int a, int b) {
        while (a != b) {
            while (rpo_ix[(size_t)a] > rpo_ix[(size_t)b]) a = idom[(size_t)a];
            while (rpo_ix[(size_t)b] > rpo_ix[(size_t)a]) b = idom[(size_t)b];
        }
        return a;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1; i < order.size(); i++) {
            const int b = order[i];
            int nd = -1;
            for (int p : preds[(size_t)b])
                if (idom[(size_t)p] >= 0) nd = nd < 0 ? p : intersect(p, nd);
            if (nd != idom[(size_t)b]) idom[(size_t)b] = nd, changed = true;
        }
    }
    return idom;
}

Ty result_type(Op op, uint32_t aux)
{
    switch (op) {
    case Op::Mark: case Op::Put: case Op::Store: case Op::Interp: case Op::Helper: case Op::Trap: case Op::VStore: return Ty::None;
    case Op::VLoad: case Op::VMake: case Op::VAnd: case Op::VOr: case Op::VXor: case Op::VAndN: case Op::VFArith: return Ty::V128;
    case Op::Get: return loc_type(aux);
    case Op::Flags: case Op::FlagsBits: return Ty::FLAGS;
    case Op::FAdd: case Op::FSub: case Op::FMul: case Op::FDiv: case Op::FSqrt: case Op::FNeg: case Op::FAbs:
    case Op::FFromF32: case Op::FFromF64: case Op::FFromI32: case Op::FFromI64: case Op::FRoundI: case Op::FErrV:
        return Ty::F64;
    case Op::X87St: return Ty::X87S;
    case Op::Param: return Ty::None;  // set by whoever makes it (the block's parameter type)
    default: return Ty::I32;
    }
}

std::string verify(const IrFunc &f)
{
    char e[200];
    const size_t nb = f.blocks.size();
    if (!nb) return "no blocks";
    // where each value is defined: block, position (-1: parameter)
    std::vector<int> def_blk(f.insts.size() + 1, -2), def_pos(f.insts.size() + 1, 0);
    for (size_t bi = 0; bi < nb; bi++) {
        const IrBlock &b = f.blocks[bi];
        if (!f.ssa && !b.params.empty()) return snprintf(e, sizeof e, "block %zu: parameters in state form", bi), e;
        for (size_t k = 0; k < b.params.size(); k++) {
            const Val v = b.params[k];
            if (!v || v > f.insts.size() || f.at(v).op != Op::Param) return snprintf(e, sizeof e, "block %zu: bad parameter", bi), e;
            if (def_blk[v] != -2) return snprintf(e, sizeof e, "v%u defined twice", v), e;
            def_blk[v] = (int)bi, def_pos[v] = -1;
        }
        for (size_t k = 0; k < b.body.size(); k++) {
            const Val v = b.body[k];
            if (!v || v > f.insts.size()) return snprintf(e, sizeof e, "block %zu: bad value %u", bi, v), e;
            if (f.at(v).op == Op::Param) return snprintf(e, sizeof e, "v%u: param in a body", v), e;
            if (def_blk[v] != -2) return snprintf(e, sizeof e, "v%u placed twice", v), e;
            def_blk[v] = (int)bi, def_pos[v] = (int)k;
        }
    }
    // x87 and MMX are one register file in two forms (finding P): a function holds one of them, never both (the
    // census: no hot function mixes them; the mix is at call boundaries, where state is canonical)
    {
        bool x87 = false, mmx = false;
        for (const IrBlock &b : f.blocks)
            for (Val v : b.body) {
                const Inst &i = f.at(v);
                if (i.op == Op::X87Base) x87 = true;
                if (i.op != Op::Get && i.op != Op::Put) continue;
                if ((i.aux >= L_X87 && i.aux < L_X87 + 8) || i.aux == L_X87TOP || (i.aux >= L_X87TAG && i.aux <= L_FDS) ||
                    i.aux == L_FCW || i.aux == L_FSWI)
                    x87 = true;
                if (i.aux >= L_MM && i.aux <= L_MMSE) mmx = true;
            }
        if (x87 && mmx) return "x87 and mmx in one function";
    }
    // dominators: immediate dominators (Cooper, Harvey, Kennedy) over the reverse postorder from block 0
    std::vector<std::vector<int>> preds(nb);
    for (size_t bi = 0; bi < nb; bi++)
        for (int s : successors(f.blocks[bi])) {
            if (s < 0 || (size_t)s >= nb) return snprintf(e, sizeof e, "block %zu: bad successor %d", bi, s), e;
            preds[(size_t)s].push_back((int)bi);
        }
    const std::vector<int> idom = immediate_dominators(f);
    auto dominates = [&](int d, int x) {  // d dominates x (unreachable blocks: everything dominates them)
        if (idom[(size_t)x] < 0) return true;
        while (x != d && x != 0) x = idom[(size_t)x];
        return x == d;
    };
    auto check_use = [&](Val v, Ty want, size_t bi, int pos, const char *what) -> std::string {
        if (!v || v > f.insts.size()) return snprintf(e, sizeof e, "block %zu: %s uses no value", bi, what), e;
        const int db = def_blk[v];
        if (db == -2) return snprintf(e, sizeof e, "block %zu: %s uses v%u, not placed", bi, what, v), e;
        if (!f.ssa && db != (int)bi) return snprintf(e, sizeof e, "block %zu: %s uses v%u of block %d (state form)", bi, what, v, db), e;
        if (db == (int)bi ? def_pos[v] >= pos : !dominates(db, (int)bi))
            return snprintf(e, sizeof e, "block %zu: %s uses v%u before its definition", bi, what, v), e;
        if (want != Ty::None && f.at(v).ty != want)
            return snprintf(e, sizeof e, "block %zu: %s uses v%u as %s, it is %s", bi, what, v, ty_name(want), ty_name(f.at(v).ty)), e;
        return "";
    };
    for (size_t bi = 0; bi < nb; bi++) {
        const IrBlock &b = f.blocks[bi];
        for (size_t k = 0; k < b.body.size(); k++) {
            const Inst &i = f.at(b.body[k]);
            const Ty want = i.op == Op::Select ? f.at(i.b).ty : result_type(i.op, i.aux);  // select: its operands' type
            if (i.op != Op::Param && i.ty != want)
                return snprintf(e, sizeof e, "v%u (%s): type %s", b.body[k], op_name(i.op), ty_name(i.ty)), e;
            Use u[5];
            const int n = uses(f, i, u);
            for (int q = 0; q < n; q++) {
                std::string r = check_use(u[q].v, u[q].want, bi, (int)k, op_name(i.op));
                if (!r.empty()) return r;
            }
        }
        const Term &t = b.term;
        const int end = (int)b.body.size();
        if (t.end == End::Branch || t.end == End::Return || t.end == End::IndirectCall || t.end == End::IndirectJump) {
            std::string r = check_use(t.v, Ty::I32, bi, end, "terminator");
            if (!r.empty()) return r;
        }
        auto check_args = [&](int to, const std::vector<Val> &args) -> std::string {
            if (to < 0) return "";
            const IrBlock &tb = f.blocks[(size_t)to];
            if (args.size() != tb.params.size()) return snprintf(e, sizeof e, "block %zu: %zu arguments for %zu parameters", bi, args.size(), tb.params.size()), e;
            for (size_t q = 0; q < args.size(); q++) {
                std::string r = check_use(args[q], f.at(tb.params[q]).ty, bi, end, "argument");
                if (!r.empty()) return r;
            }
            return "";
        };
        std::string r = check_args(t.end == End::Jump || t.end == End::Branch ? t.t : -1, t.targs);
        if (r.empty()) r = check_args(t.end == End::Branch ? t.f : -1, t.fargs);
        if (!r.empty()) return r;
        if ((t.end == End::Call || t.end == End::IndirectCall) && !f.blocks[(size_t)t.f].params.empty())
            return snprintf(e, sizeof e, "block %zu: a return site with parameters", bi), e;
    }
    return "";
}

std::string to_text(const IrFunc &f)
{
    std::string s;
    char line[200];
    auto val = [&](Val v) { return v ? "v" + std::to_string(v) : std::string("-"); };
    auto args = [&](const std::vector<Val> &a) {
        std::string r;
        for (Val v : a) r += (r.empty() ? "" : ", ") + val(v);
        return a.empty() ? r : "(" + r + ")";
    };
    snprintf(line, sizeof line, "unit %08x (%s form)\n", f.entry, f.ssa ? "SSA" : "state");
    s += line;
    for (size_t bi = 0; bi < f.blocks.size(); bi++) {
        const IrBlock &b = f.blocks[bi];
        std::string ps;
        for (Val p : b.params) ps += (ps.empty() ? "" : ", ") + val(p) + ":" + ty_name(f.at(p).ty);
        snprintf(line, sizeof line, "b%zu %08x%s%s%s (%u insns)\n", bi, b.eip, ps.empty() ? "" : "(", ps.c_str(), ps.empty() ? "" : ")", b.ninsn);
        s += line;
        for (Val id : b.body) {
            const Inst &i = f.at(id);
            std::string ops;
            if (i.op == Op::Get || i.op == Op::Put) ops = loc_name(i.aux);
            else if (i.op == Op::Mark || i.op == Op::Interp) { snprintf(line, sizeof line, "%08x", i.aux); ops = line; }
            else if (i.op == Op::Const) { snprintf(line, sizeof line, "0x%x", i.imm); ops = line; }
            else if (i.aux) { snprintf(line, sizeof line, "#%x", i.aux); ops = line; }
            for (Val o : {i.a, i.b, i.c, i.d})
                if (o) ops += (ops.empty() ? "" : " ") + val(o);
            if (i.ty != Ty::None) snprintf(line, sizeof line, "  v%u:%s = %s %s\n", id, ty_name(i.ty), op_name(i.op), ops.c_str());
            else snprintf(line, sizeof line, "  %s %s\n", op_name(i.op), ops.c_str());
            s += line;
        }
        const Term &t = b.term;
        static const char *en[] = {"jump", "branch", "call", "icall", "ret", "ijump", "interpnext", "exit"};
        std::string ts = en[(int)t.end];
        if (t.v) ts += " " + val(t.v);
        if (t.end == End::Jump || t.end == End::Branch) ts += " b" + std::to_string(t.t) + args(t.targs);
        if (t.end == End::Branch) ts += " b" + std::to_string(t.f) + args(t.fargs);
        if (t.end == End::Call || t.end == End::Exit) { snprintf(line, sizeof line, " %08x", t.target); ts += line; }
        if (t.end == End::Call || t.end == End::IndirectCall) ts += " -> b" + std::to_string(t.f);
        s += "  " + ts + "\n";
    }
    return s;
}

}  // namespace funit
}  // namespace x86
