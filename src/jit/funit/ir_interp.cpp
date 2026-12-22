// IR interpreter (ir_interp.h): runs a unit's IR, state form or SSA form, on a Cpu and its memory. The reference the
// lift and the passes are tested with (olive_run OLIVE_FUNIT_CHECK). Host tests only; slow.
#include "jit/funit/ir_interp.h"

#include <stdio.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/x86_facts.h"
#include "jit/x87/f80.h"

#include <math.h>

namespace x86 {
namespace funit {

namespace {

uint32_t load_le(const uint8_t *p, unsigned size)
{
    uint32_t v = 0;
    for (unsigned i = 0; i < size; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}

void store_le(uint8_t *p, unsigned size, uint32_t v)
{
    for (unsigned i = 0; i < size; i++) p[i] = (uint8_t)(v >> (8 * i));
}

// a FLAGS value: a lazy record (kind 0: none) over the arithmetic flags before it (base: Cpu::eflags as it was)
struct FV {
    uint32_t kind = 0, a = 0, b = 0, r = 0, base = 0;
};

// the flags of v, materialized (Cpu::eflags as the interpreter would hold them)
uint32_t fv_eflags(const FV &v)
{
    static Cpu s;
    s.eflags = v.base;
    s.lf_kind = v.kind, s.lf_a = v.a, s.lf_b = v.b, s.lf_r = v.r;
    jit::materialize(s);
    return s.eflags;
}

bool fv_cond(const FV &v, unsigned cc)
{
    static Cpu s;
    s.eflags = fv_eflags(v);
    s.lf_kind = 0;
    return jit::eval_cc(s, cc);
}

constexpr uint32_t SW_PE = 0x20, SW_C0 = 0x100, SW_C1 = 0x200, SW_C3 = 0x4000;
bool dneg(double d) { return jit::dbits(d) >> 63; }
bool dzero(double d) { return (jit::dbits(d) << 1) == 0; }
int dexp(double d) { return (int)((jit::dbits(d) >> 52) & 0x7FF) - 1023; }
bool dnormal(double d) { const unsigned e = (unsigned)(jit::dbits(d) >> 52) & 0x7FF; return e != 0 && e != 0x7FF; }

// SW_PE | SW_C1 of r as the rounding of a op b (x87/fast.cpp op2 / to_single / fist)
uint32_t ferr(unsigned k, double a, double b, double r)
{
    double err = 0;
    bool up = false;
    switch (k) {
    case FK_ADD: case FK_SUB: {
        const double bb = k == FK_SUB ? -b : b;
        const double t1 = r - a, t2 = r - t1, t3 = a - t2, t4 = bb - t1;
        err = t3 + t4;
        up = err != 0 && dneg(err) != dneg(r);
        break;
    }
    case FK_MUL: err = fma(a, b, -r); up = err != 0 && dneg(err) != dneg(r); break;
    case FK_DIV: err = fma(-r, b, a); up = err != 0 && dneg(err) != dneg(a); break;
    case FK_SQRT: err = fma(-r, r, a); up = err < 0; break;
    case FK_TOF32: err = a - r; up = err != 0 && dneg(err) != dneg(r); break;
    case FK_TOINT: {
        err = a - r;
        up = err != 0 && r != trunc(a);
        break;
    }
    default: break;
    }
    return (err != 0 ? SW_PE : 0) | (up ? SW_C1 : 0);
}

// 1 if the double result r of a op b is not what the x87 computes at 53 bits (x87/fast.cpp arith + op2 guards)
uint32_t fbad(unsigned k, double a, double b, double r)
{
    if (k == FK_SQRT) return !(dzero(a) || (a >= 0x1p-1000 && a <= 0x1p1000));
    if (k == FK_DIV && dzero(b)) return 1;
    if (k == FK_MUL && !dzero(a) && !dzero(b) && dexp(a) + dexp(b) < -900) return 1;
    if (k == FK_DIV && !dzero(a) && dexp(a) < -900) return 1;
    if (!dnormal(r)) {
        if (!dzero(r) || ferr(k, a, b, r)) return 1;
        if (k == FK_MUL && !dzero(a) && !dzero(b)) return 1;
        if (k == FK_DIV && !dzero(a)) return 1;
    }
    return 0;
}

struct V4 { uint32_t l[4]; };
float fl32(uint32_t v) { float x; memcpy(&x, &v, 4); return x; }
uint32_t bits32(float x) { uint32_t v; memcpy(&v, &x, 4); return v; }
bool s_ok(uint32_t v) { const uint32_t e = (v >> 23) & 0xFF; return (e != 0 && e != 0xFF) || (v & 0x7FFFFFFF) == 0; }  // normal or 0
bool s_zero(uint32_t v) { return (v & 0x7FFFFFFF) == 0; }
bool s_normal(uint32_t v) { const uint32_t e = (v >> 23) & 0xFF; return e != 0 && e != 0xFF; }
uint32_t vlane(unsigned k, uint32_t a, uint32_t b)
{
    const float x = fl32(a), y = fl32(b);
    switch (k) {
    case VK_ADD: return bits32(x + y);
    case VK_SUB: return bits32(x - y);
    case VK_MUL: return bits32(x * y);
    case VK_DIV: return bits32(x / y);
    case VK_MIN: return x < y ? a : b;
    default: return y < x ? a : b;
    }
}
bool vlane_inexact(unsigned k, uint32_t a, uint32_t b, uint32_t r)
{
    const double x = fl32(a), y = fl32(b), z = fl32(r);
    switch (k) {
    case VK_ADD: case VK_SUB: {
        const double yy = k == VK_SUB ? -y : y, s = x + yy, bb = s - x, e = (x - (s - bb)) + (yy - bb);
        return e != 0 || z != s;
    }
    case VK_MUL: return z != x * y;  // exact in double
    case VK_DIV: return z * y != x;
    default: return false;
    }
}
bool vlane_bad(unsigned k, uint32_t a, uint32_t b, uint32_t r)
{
    if (!s_ok(a) || !s_ok(b)) return true;
    if (k == VK_DIV && s_zero(b)) return true;
    if (k >= VK_MIN || s_normal(r)) return false;
    if (!s_zero(r)) return true;
    if (k == VK_MUL) return !s_zero(a) && !s_zero(b);
    if (k == VK_DIV) return !s_zero(a);
    return (a & 0x7FFFFFFF) != (b & 0x7FFFFFFF);  // add / sub: exact cancellation only
}

}  // namespace

uint64_t ir_interp_hist[8192], ir_traps_hist[8192], ir_op_counts[256];

IrRun run_ir(const IrFunc &f, Cpu &c, uint64_t max_insns)
{
    IrRun res;
    const size_t nv = f.insts.size() + 1;
    std::vector<uint32_t> v(nv, 0);
    std::vector<FV> fl(nv);
    std::vector<double> d(nv, 0.0);
    std::vector<V4> q(nv);
    std::vector<X87Lazy> xs(nv, X87Lazy{0, 0.0, 0.0, 0.0});  // X87S values (step 6b)
    double pend_e = 0;  // a state map's L_XSE until its L_XSV
    // the x87 slots' base: TOP at the unit entry (entered elsewhere: Cpu's TOP minus what the lift assumed there)
    const int bi0 = f.block_index(c.eip);
    const unsigned T0 = (c.fpu.top - (bi0 >= 0 ? f.blocks[(size_t)bi0].top_in : 0)) & 7;
    auto rot8 = [](unsigned x, unsigned n) { n &= 7; return ((x >> n) | (x << (8 - n))) & 0xFF; };
    // a location's new value: Cpu state (a Put, a state map's writeback); false: a location not modelled
    auto put_loc = [&](unsigned loc, Val src) -> bool {
        if (loc < L_FLAGS) c.r[loc - L_GPR] = v[src];
        else if (loc == L_FLAGS) {
            const FV &x = fl[src];
            c.eflags = (c.eflags & ~F_ARITH) | (x.base & F_ARITH);
            c.lf_kind = x.kind, c.lf_a = x.a, c.lf_b = x.b, c.lf_r = x.r;
        } else if (loc == L_DF) c.eflags = v[src] ? c.eflags | F_DF : c.eflags & ~F_DF;
        else if (loc >= L_X87 && loc < L_X87 + 8) {
            if (!jit::from_d(d[src], c.fpu.st[(T0 + loc - L_X87) & 7])) return false;
        } else if (loc == L_X87TOP) c.fpu.top = (uint8_t)((T0 + v[src]) & 7);
        else if (loc == L_X87TAG) c.fpu.empty = (uint8_t)rot8(v[src], 8 - T0);
        else if (loc == L_FCW) c.fpu.cw = (uint16_t)v[src];
        else if (loc == L_FSW) c.fpu.sw = (uint16_t)x87_sw_make(xs[src]);
        else if (loc == L_FSWI) c.fpu.sw = (uint16_t)v[src];
        else if (loc == L_XSS) { if (d[src] != 0) c.fpu.sw |= 0x20; }
        else if (loc == L_XSE) pend_e = d[src];
        else if (loc == L_XSV) { if (pend_e != 0 && dneg(pend_e) != dneg(d[src])) c.fpu.sw |= 0x200; }
        else if (loc == L_FOP) c.fpu.fop = (uint16_t)v[src];
        else if (loc == L_FIP) c.fpu.fip = v[src];
        else if (loc == L_FDP) c.fpu.fdp = v[src];
        else if (loc == L_FCS) c.fpu.fcs = (uint16_t)v[src];
        else if (loc == L_FDS) c.fpu.fds = (uint16_t)v[src];
        else if (loc >= L_XMM && loc < L_XMM + 8) memcpy(c.xmm[loc - L_XMM], q[src].l, 16);
        else if (loc == L_MXCSR) c.mxcsr = v[src];
        else if (loc == L_LFK) c.lf_kind = v[src];
        else if (loc == L_LFA) c.lf_a = v[src];
        else if (loc == L_LFB) c.lf_b = v[src];
        else if (loc == L_LFR) c.lf_r = v[src];
        else if (loc == L_EFL) c.eflags = (c.eflags & ~F_ARITH) | (v[src] & F_ARITH);
        else if (loc >= L_MM && loc < L_MM + 16) {
            F80 &x = c.fpu.st[(loc - L_MM) / 2];
            const unsigned sh = (loc - L_MM) & 1 ? 32 : 0;
            x.sig = (x.sig & ~(0xFFFFFFFFull << sh)) | (uint64_t)v[src] << sh;
        } else if (loc == L_MMXS) c.fpu.top = (uint8_t)(v[src] & 7), c.fpu.empty = (uint8_t)(v[src] >> 8);
        else if (loc == L_MMSE) {
            for (unsigned k = 0; k < 8; k++)
                if ((v[src] >> k) & 1) c.fpu.st[k].se = 0xFFFF;
        }
        else return false;
        return true;
    };
    uint32_t map = 0;  // the state map of the instruction running (SSA form)
    auto get_fv = [&](Val x) -> FV { return fl[x]; };
    int bi = f.block_index(c.eip);
    std::vector<uint32_t> argv;
    std::vector<FV> argf;
    std::vector<double> argd;
    std::vector<V4> argq;
    std::vector<X87Lazy> argx;
    while (bi >= 0) {
        const IrBlock &b = f.blocks[(size_t)bi];
        for (Val id : b.body) {
            const Inst &i = f.at(id);
            ir_op_counts[(uint8_t)i.op]++;
            const uint32_t a = i.a ? v[i.a] : 0, bb = i.b ? v[i.b] : 0, cc = i.c ? v[i.c] : 0;
            uint32_t r = 0;
            switch (i.op) {
            case Op::Mark:
                if (res.insns >= max_insns) {  // stop here: the state at the instruction's start
                    if (i.imm)
                        for (auto &e : f.maps[i.imm - 1]) put_loc(e.first, e.second);
                    c.eip = i.aux;
                    res.why = IrRun::LIMIT;
                    return res;
                }
                map = i.imm;
                res.insns++;
                c.eip = i.aux;
                c.tsc++;  // the TSC counts guest instructions (as the interpreter's step() and tier 1's budget do)
                break;
            case Op::Param: break;
            case Op::Const: r = i.imm; break;
            case Op::Get:
                if (i.aux < L_FLAGS) r = c.r[i.aux - L_GPR];
                else if (i.aux == L_FLAGS) fl[id] = FV{c.lf_kind, c.lf_a, c.lf_b, c.lf_r, c.eflags};
                else if (i.aux == L_DF) r = (c.eflags & F_DF) ? 1 : 0;
                else if (i.aux >= L_X87 && i.aux < L_X87 + 8) {
                    if (!jit::to_d(c.fpu.st[(T0 + i.aux - L_X87) & 7], d[id])) d[id] = NAN;  // not a double: FOk fails
                } else if (i.aux == L_X87TOP) r = (c.fpu.top - T0) & 7;
                else if (i.aux == L_X87TAG) r = rot8(c.fpu.empty, T0);
                else if (i.aux == L_FCW) r = c.fpu.cw;
                else if (i.aux == L_FSW) xs[id] = x87_lazy_fresh(c.fpu.sw);
                else if (i.aux == L_FSWI) r = c.fpu.sw;
                else if (i.aux == L_FOP) r = c.fpu.fop;
                else if (i.aux == L_FIP) r = c.fpu.fip;
                else if (i.aux == L_FDP) r = c.fpu.fdp;
                else if (i.aux == L_FCS) r = c.fpu.fcs;
                else if (i.aux == L_FDS) r = c.fpu.fds;
                else if (i.aux >= L_XMM && i.aux < L_XMM + 8) memcpy(q[id].l, c.xmm[i.aux - L_XMM], 16);
                else if (i.aux == L_MXCSR) r = c.mxcsr;
                else if (i.aux == L_LFK) r = c.lf_kind;
                else if (i.aux == L_LFA) r = c.lf_a;
                else if (i.aux == L_LFB) r = c.lf_b;
                else if (i.aux == L_LFR) r = c.lf_r;
                else if (i.aux == L_EFL) r = c.eflags & F_ARITH;
                else if (i.aux >= L_MM && i.aux < L_MM + 16) r = (uint32_t)(c.fpu.st[(i.aux - L_MM) / 2].sig >> ((i.aux - L_MM) & 1 ? 32 : 0));
                else if (i.aux == L_MMXS) r = c.fpu.top | (uint32_t)c.fpu.empty << 8;
                else if (i.aux == L_MMSE) r = 0;
                else { res.why = IrRun::UNSUPPORTED; return res; }
                break;
            case Op::Put:
                if (!put_loc(i.aux, i.a)) { res.why = IrRun::UNSUPPORTED; return res; }
                break;
            case Op::SegBase: r = c.segbase[i.aux]; break;
            case Op::SegSel: r = c.sel[i.aux]; break;
            case Op::Add: r = a + bb; break;
            case Op::Sub: r = a - bb; break;
            case Op::And: r = a & bb; break;
            case Op::Or: r = a | bb; break;
            case Op::Xor: r = a ^ bb; break;
            case Op::Shl: r = a << (bb & 31); break;
            case Op::Shr: r = a >> (bb & 31); break;
            case Op::Sar: r = (uint32_t)((int32_t)a >> (bb & 31)); break;
            case Op::Rol: r = (bb & 31) ? (a << (bb & 31)) | (a >> (32 - (bb & 31))) : a; break;
            case Op::Ror: r = (bb & 31) ? (a >> (bb & 31)) | (a << (32 - (bb & 31))) : a; break;
            case Op::Mul: r = a * bb; break;
            case Op::MulHU: r = (uint32_t)(((uint64_t)a * bb) >> 32); break;
            case Op::MulHS: r = (uint32_t)(((int64_t)(int32_t)a * (int32_t)bb) >> 32); break;
            case Op::Not: r = ~a; break;
            case Op::Neg: r = 0u - a; break;
            case Op::Zx8: r = a & 0xFF; break;
            case Op::Zx16: r = a & 0xFFFF; break;
            case Op::Sx8: r = (uint32_t)(int32_t)(int8_t)a; break;
            case Op::Sx16: r = (uint32_t)(int32_t)(int16_t)a; break;
            case Op::Eq: r = a == bb; break;
            case Op::Ne: r = a != bb; break;
            case Op::LtU: r = a < bb; break;
            case Op::LtS: r = (int32_t)a < (int32_t)bb; break;
            case Op::LeU: r = a <= bb; break;
            case Op::Clz: r = a ? (uint32_t)__builtin_clz(a) : 32; break;
            case Op::Ctz: r = a ? (uint32_t)__builtin_ctz(a) : 32; break;
            case Op::Bswap: r = __builtin_bswap32(a); break;
            case Op::DivU: case Op::RemU: case Op::DivS: case Op::RemS: case Op::DivSBad: {
                const uint64_t n = (uint64_t)a << 32 | bb;
                if (i.op == Op::DivSBad) {
                    const int64_t d = (int32_t)cc;
                    if (d == 0 || ((int64_t)n == INT64_MIN && d == -1)) { r = 1; break; }
                    const int64_t q = (int64_t)n / d;
                    r = q > INT32_MAX || q < INT32_MIN;
                    break;
                }
                if (!cc) { res.why = IrRun::FAULT; return res; }  // the lift's Trap guards this
                if (i.op == Op::DivU) r = (uint32_t)(n / cc);
                else if (i.op == Op::RemU) r = (uint32_t)(n % cc);
                else if (i.op == Op::DivS) r = (uint32_t)((int64_t)n / (int32_t)cc);
                else r = (uint32_t)((int64_t)n % (int32_t)cc);
                break;
            }
            case Op::FlagsBits: {
                const FV prev = get_fv(i.d);
                fl[id] = FV{0, 0, 0, 0, (fv_eflags(prev) & ~i.aux) | (a & i.aux)};
                break;
            }
            case Op::FlagsRead: r = fv_eflags(get_fv(i.a)) & F_ARITH; break;
            case Op::Trap:
                if (!a) break;
                ir_traps_hist[i.imm & 8191]++;
                if (map)  // the instruction's state map: what is not in Cpu yet
                    for (auto &e : f.maps[map - 1])
                        if (!put_loc(e.first, e.second)) { res.why = IrRun::UNSUPPORTED; return res; }
                jit::materialize(c);
                c.eip = i.aux;
                c.tsc--;
                step(c);
                res.why = c.fault != Fault::None ? IrRun::FAULT : IrRun::EXIT;
                return res;
            case Op::Select:
                if (f.at(i.b).ty == Ty::FLAGS) fl[id] = a ? get_fv(i.b) : get_fv(i.c);
                else if (f.at(i.b).ty == Ty::X87S) xs[id] = a ? xs[i.b] : xs[i.c];
                else if (f.at(i.b).ty == Ty::F64) d[id] = a ? d[i.b] : d[i.c];
                else r = a ? bb : cc;
                break;
            case Op::FAdd: d[id] = d[i.a] + d[i.b]; break;
            case Op::FSub: d[id] = d[i.a] - d[i.b]; break;
            case Op::FMul: d[id] = d[i.a] * d[i.b]; break;
            case Op::FDiv: d[id] = d[i.a] / d[i.b]; break;
            case Op::FSqrt: d[id] = sqrt(d[i.a]); break;
            case Op::FNeg: d[id] = -d[i.a]; break;
            case Op::FAbs: d[id] = fabs(d[i.a]); break;
            case Op::FBad: r = fbad(i.aux, d[i.a], i.b ? d[i.b] : 0.0, d[i.c]); break;
            case Op::FFromF32: { float x; memcpy(&x, &a, 4); d[id] = x; break; }
            case Op::FFromF64: d[id] = jit::bitsd((uint64_t)a << 32 | bb); break;
            case Op::FFromI32: d[id] = (double)(int32_t)a; break;
            case Op::FFromI64: d[id] = (double)(int64_t)((uint64_t)a << 32 | bb); break;
            case Op::FToF32: { const float x = (float)d[i.a]; memcpy(&r, &x, 4); break; }
            case Op::FHi: r = (uint32_t)(jit::dbits(d[i.a]) >> 32); break;
            case Op::FLo: r = (uint32_t)jit::dbits(d[i.a]); break;
            case Op::FRoundI: d[id] = ir_fround(d[i.a], bb); break;
            case Op::FToI32: r = (uint32_t)(int32_t)d[i.a]; break;
            case Op::FToI64Hi: r = (uint32_t)((uint64_t)(int64_t)d[i.a] >> 32); break;
            case Op::FToI64Lo: r = (uint32_t)(uint64_t)(int64_t)d[i.a]; break;
            case Op::FCmp: {
                const double x = d[i.a], y = d[i.b];
                if (i.aux == 0) r = x == y ? SW_C3 : x < y ? SW_C0 : 0;
                else r = x == y ? F_ZF : x < y ? F_CF : 0;
                break;
            }
            case Op::FOk: r = dzero(d[i.a]) || dnormal(d[i.a]); break;
            case Op::FErrV: { double ref; d[id] = ir_ferr_value(i.aux, d[i.a], i.b ? d[i.b] : 0.0, d[i.c], &ref); break; }
            case Op::X87St:
                if (i.aux == 0) xs[id] = x87_lazy_plain(xs[i.a]);
                else if (i.aux == 1) xs[id] = x87_lazy_round(xs[i.a], d[i.b], d[i.c]);
                else if (i.aux == 2) xs[id] = x87_lazy_cc(xs[i.a], bb);
                else xs[id] = x87_lazy_fresh(a);
                break;
            case Op::X87Mat:
                r = i.aux == 0 ? x87_sw_make(xs[i.a]) : x87_sw_make(X87Lazy{a, d[i.b], d[i.c], d[i.d]});
                break;
            case Op::X87Base: r = T0; break;
            case Op::F32Bad: r = !jit::m32_ok(a); break;
            case Op::F64Bad: r = !jit::m64_ok((uint64_t)a << 32 | bb); break;
            case Op::F32StBad: {
                const unsigned e = (bb >> 23) & 0xFF;
                r = e == 0xFF || (e == 0 && (bb & 0x7FFFFF)) || (e == 0 && !dzero(d[i.a]));
                break;
            }
            case Op::VLoad: {
                const uint8_t *p = c.mem->translate(a, 16);
                if (!p) { res.why = IrRun::MMIO; return res; }
                for (int l = 0; l < 4; l++) q[id].l[l] = load_le(p + 4 * l, 4);
                break;
            }
            case Op::VStore: {
                uint8_t *p = c.mem->translate(a, 16);
                if (!p) { res.why = IrRun::MMIO; return res; }
                for (int l = 0; l < 4; l++) store_le(p + 4 * l, 4, q[i.b].l[l]);
                break;
            }
            case Op::VLane: r = q[i.a].l[i.aux & 3]; break;
            case Op::VMake: q[id] = V4{{a, bb, cc, i.d ? v[i.d] : 0}}; break;
            case Op::VAnd: case Op::VOr: case Op::VXor: case Op::VAndN:
                for (int l = 0; l < 4; l++) {
                    const uint32_t x = q[i.a].l[l], y = q[i.b].l[l];
                    q[id].l[l] = i.op == Op::VAnd ? x & y : i.op == Op::VOr ? x | y : i.op == Op::VXor ? x ^ y : ~x & y;
                }
                break;
            case Op::VFArith: case Op::VFErr: case Op::VFBad: {
                const unsigned kk = i.aux & 15, n = (i.aux & VK_SS) ? 1 : 4;
                const V4 &x = q[i.a], &y = q[i.b];
                if (i.op == Op::VFArith) {
                    q[id] = x;
                    for (unsigned l = 0; l < n; l++) q[id].l[l] = vlane(kk, x.l[l], y.l[l]);
                } else {
                    const V4 &z = q[i.c];
                    bool any = false;
                    for (unsigned l = 0; l < n; l++)
                        any |= i.op == Op::VFErr ? vlane_inexact(kk, x.l[l], y.l[l], z.l[l]) : vlane_bad(kk, x.l[l], y.l[l], z.l[l]);
                    r = i.op == Op::VFErr ? (any ? 0x20u : 0u) : (any ? 1u : 0u);
                }
                break;
            }
            case Op::FRangeBad: {
                const double x = d[i.a];
                r = i.aux == 4 ? !(x >= -2147483648.0 && x <= 2147483647.0)
                    : i.aux == 2 ? !(x > -32768.5 && x < 32767.5) : !(x > -9.2e18 && x < 9.2e18);
                break;
            }
            case Op::I64Big: {
                const int64_t x = (int64_t)((uint64_t)a << 32 | bb);
                r = x > (1ll << 53) || x < -(1ll << 53);
                break;
            }
            case Op::Flags: {
                // the record over the flags before it, materialized (inc / dec keep CF; undefined bits as before)
                const FV prev = get_fv(i.d);
                fl[id] = FV{i.aux, a, bb, cc, fv_eflags(prev)};
                break;
            }
            case Op::Cond: r = fv_cond(get_fv(i.a), i.aux) ? 1 : 0; break;
            case Op::CondK: r = fv_cond(FV{i.aux >> 4, a, bb, cc, v[i.d]}, i.aux & 15) ? 1 : 0; break;
            case Op::CondE: r = fv_cond(FV{0, 0, 0, 0, a}, i.aux & 15) ? 1 : 0; break;
            case Op::FlagsMat: r = fv_eflags(FV{a, bb, cc, v[i.d], v[i.imm]}) & F_ARITH; break;
            case Op::Load: {
                const unsigned n = i.aux & 0xFF;
                const uint8_t *p = c.mem->translate(a, n);
                if (!p) { res.why = IrRun::MMIO; return res; }
                r = load_le(p, n);
                break;
            }
            case Op::Store: {
                const unsigned n = i.aux & 0xFF;
                uint8_t *p = c.mem->translate(a, n);
                if (!p) { res.why = IrRun::MMIO; return res; }
                store_le(p, n, bb);
                break;
            }
            case Op::Interp: case Op::Helper:  // a helper: the interpreter stands in for the host routine
                if (i.op == Op::Interp) ir_interp_hist[i.imm & 8191]++;
                jit::materialize(c);
                c.eip = i.op == Op::Helper ? i.imm : i.aux;
                c.tsc--;  // step() counts the instruction again; its Mark already did
                step(c);
                if (c.fault != Fault::None) { res.why = IrRun::FAULT; return res; }
                break;
            }
            v[id] = r;
        }
        // the terminator: the next block (with its parameters), or leave
        const Term &t = b.term;
        int to = -1;
        const std::vector<Val> *args = nullptr;
        uint32_t next = 0;
        switch (t.end) {
        case End::Jump: to = t.t, args = &t.targs; break;
        case End::Branch:
            if (v[t.v]) to = t.t, args = &t.targs;
            else to = t.f, args = &t.fargs;
            break;
        // SSA form: a block is entered only along its edges, so a dynamic transfer leaves the unit (state is
        // canonical there)
        case End::IndirectJump: next = v[t.v], to = f.ssa ? -1 : f.block_index(next); break;
        case End::InterpNext: next = c.eip, to = f.ssa ? -1 : f.block_index(next); break;
        case End::Call: next = t.target; break;
        case End::IndirectCall: case End::Return: next = v[t.v]; break;
        case End::Exit: next = t.target; break;
        }
        if (to >= 0) {
            const IrBlock &tb = f.blocks[(size_t)to];
            if (args && !args->empty()) {  // parallel assignment of the parameters
                const size_t na = args->size();
                argv.resize(na), argf.resize(na), argd.resize(na), argq.resize(na), argx.resize(na);
                for (size_t k = 0; k < na; k++) {
                    const Val x = (*args)[k];
                    argv[k] = v[x], argf[k] = fl[x], argd[k] = d[x], argq[k] = q[x], argx[k] = xs[x];
                }
                for (size_t k = 0; k < na; k++) {
                    const Val p = tb.params[k];
                    v[p] = argv[k], fl[p] = argf[k], d[p] = argd[k], q[p] = argq[k], xs[p] = argx[k];
                }
            }
            if (tb.term.end == End::Exit && tb.body.empty()) { c.eip = tb.term.target; break; }  // an Exit block
            c.eip = tb.eip;
        } else {
            c.eip = next;
            break;
        }
        bi = to;
    }
    res.why = IrRun::EXIT;
    return res;
}

uint32_t ir_ferr(unsigned k, double a, double b, double r) { return ferr(k, a, b, r); }
uint32_t ir_fbad(unsigned k, double a, double b, double r) { return fbad(k, a, b, r); }

X87Lazy x87_lazy_round(X87Lazy x, double e, double ref) { return {x.b & ~0x200u, x.s + fabs(e), ref, e}; }
uint32_t x87_sw_make(const X87Lazy &x)
{
    return x.b | (x.s != 0 ? 0x20u : 0u) | (x.e != 0 && dneg(x.e) != dneg(x.v) ? 0x200u : 0u);
}
double ir_fround(double a, uint32_t cw)
{
    switch ((cw >> 10) & 3) {
    case 0: return nearbyint(a);
    case 1: return floor(a);
    case 2: return ceil(a);
    default: return trunc(a);
    }
}
double ir_ferr_value(unsigned k, double a, double b, double r, double *ref)
{
    switch (k) {
    case FK_ADD: case FK_SUB: {
        const double bb = k == FK_SUB ? -b : b;
        const double t1 = r - a, t2 = r - t1, t3 = a - t2, t4 = bb - t1;
        *ref = r;
        return t3 + t4;
    }
    case FK_MUL: *ref = r; return fma(a, b, -r);
    case FK_DIV: *ref = a; return -fma(r, b, -a);  // the backend's fnmsub: -0 when exact
    case FK_SQRT: *ref = r; return -fma(r, r, -a);  // r >= 0 (FBad): C1 = a negative error; -0 when exact, as above
    case FK_TOF32: *ref = r; return a - r;
    case FK_TOINT: *ref = a; return a - r;
    default: *ref = 1.0; return 0;
    }
}

}  // namespace funit
}  // namespace x86
