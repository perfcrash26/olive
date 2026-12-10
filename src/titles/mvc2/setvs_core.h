// The machine model of MvC2's SetVertexShader routine (setvs.cpp, included there only): the guest registers and lazy
// flags it carries, guest memory with the RAM windows validated once per call, the counted instruction helpers
// (loads, stores, push / pop, the budget) and the x87 forms the call tree uses. The routines themselves (SetVs, one
// member per guest function) derive from it in setvs.cpp. Everything inline: mvsetvs_body is flattened.
#pragma once
#include "hle/native_util.h"
#include "titles/mvc2/mvc2.h"

#include <cmath>

namespace x86 {
namespace titles {
namespace mvc2 {
using namespace x86::jit;
using namespace x86::hle;

void setvs_note_stop(uint32_t ip);  // diagnostics: where the routine left early (SETVS line)
bool setvs_wok_slow(uint32_t RS, uint32_t x, uint32_t l);  // a store outside the windows: the full check

// the timebase (B1 timing; 0 off the console)
inline uint32_t setvs_tb()
{
#if defined(__powerpc__) || defined(__PPC__)
    uint32_t t;
    __asm__ volatile("mftb %0" : "=r"(t));
    return t;
#else
    return 0;
#endif
}

struct SetVsCore {
    Cpu &c;
    uint8_t *R;
    uint32_t RS, n = 0, cap;
    uint32_t eax, ecx, edx, ebx, esp, ebp, esi, edi;
    uint32_t lk, la, lb, lr;  // the lazy record of the last flag writer (Cpu::lf_*)
    bool cfin = false;        // CF for an INC / DEC record (they keep the previous CF; folded into EFLAGS at sync)
    double *sv;               // x87 values of the slots this routine loaded or computed (svok bit per physical slot)
    uint8_t svok = 0;
    uint32_t wlo[4] = {}, wlen[4] = {};  // fix 1: RAM windows validated once per call (push buffer, stack, device, globals)
    SetVsCore(Cpu &cc, uint8_t *ram, uint32_t budget, double *svbuf) : c(cc), R(ram), RS(cc.mem->code_size), cap(budget), sv(svbuf)
    {
        eax = c.r[EAX], ecx = c.r[ECX], edx = c.r[EDX], ebx = c.r[EBX], esp = c.r[ESP], ebp = c.r[EBP], esi = c.r[ESI], edi = c.r[EDI];
        lk = c.lf_kind, la = c.lf_a, lb = c.lf_b, lr = c.lf_r;
    }
    void sync()
    {
        c.r[EAX] = eax, c.r[ECX] = ecx, c.r[EDX] = edx, c.r[EBX] = ebx, c.r[ESP] = esp, c.r[EBP] = ebp, c.r[ESI] = esi, c.r[EDI] = edi;
        c.lf_kind = lk, c.lf_a = la, c.lf_b = lb, c.lf_r = lr;
        const uint32_t k = lk >> 2;
        if (lk && (k == LF_INC || k == LF_DEC)) c.eflags = (c.eflags & ~F_CF) | (cfin ? F_CF : 0);
    }
    // leaving: only the eip is recorded here (a stop site stays two instructions); native_mvsetvs syncs once
    uint32_t exit_eip = 0;
    bool stopped = false;
    bool stop(uint32_t ip)
    {
        exit_eip = ip, stopped = true;
        return false;
    }
    // ---- memory (MvC2: RAM at guest 0, the 0x80000000 mirror)
    static uint32_t o(uint32_t a) { return a & 0x7FFFFFFFu; }
    bool rok(uint32_t a, uint32_t l) const { const uint32_t x = o(a); return x < RS && l <= RS - x; }
    void window(int i, uint32_t a, uint32_t len)  // [a, a + len): plain RAM, no page with JIT code or a watch
    {
        const uint32_t x = o(a);
        if (setvs_wok_slow(RS, x, len)) wlo[i] = x, wlen[i] = len;
    }
    bool in_win(int i, uint32_t x, uint32_t l) const { const uint32_t d = x - wlo[i]; return d < wlen[i] && l <= wlen[i] - d; }
    bool wok(uint32_t a, uint32_t l) const
    {
        const uint32_t x = o(a);
        return in_win(0, x, l) || in_win(1, x, l) || in_win(2, x, l) || in_win(3, x, l) || setvs_wok_slow(RS, x, l);
    }
    uint32_t L(uint32_t a) const { return ld32(R + o(a)); }
    void S(uint32_t a, uint32_t v) { st32(R + o(a), v); }
    // ---- flags
    bool cf_now() const
    {
        const uint32_t k = lk >> 2;
        switch (k) {
        case LF_ADD: return lr < la;
        case LF_SUB: return la < lb;
        case LF_LOGIC: return false;
        case LF_SHL: return lb && lb <= 32 && ((la >> (32 - lb)) & 1);
        case LF_SHR: return lb && ((la >> (lb - 1)) & 1);
        case LF_INC: case LF_DEC: return cfin;
        default: {
            Cpu t = c;
            t.lf_kind = lk, t.lf_a = la, t.lf_b = lb, t.lf_r = lr;
            materialize(t);
            return (t.eflags & F_CF) != 0;
        }
        }
    }
    void fl(uint32_t k, uint32_t a, uint32_t b, uint32_t r) { lk = k, la = a, lb = b, lr = r; }
    void f_logic32(uint32_t r) { fl(LF_LOGIC << 2 | 2, 0, 0, r); }
    void f_logic8(uint32_t r) { fl(LF_LOGIC << 2 | 0, 0, 0, r & 0xFF); }
    void f_sub(uint32_t a, uint32_t b) { fl(LF_SUB << 2 | 2, a, b, a - b); }
    void f_add(uint32_t a, uint32_t b) { fl(LF_ADD << 2 | 2, a, b, a + b); }
    void f_dec(uint32_t a) { cfin = cf_now(); fl(LF_DEC << 2 | 2, a, 0, a - 1); }
    void f_inc(uint32_t a) { cfin = cf_now(); fl(LF_INC << 2 | 2, a, 0, a + 1); }
    void f_shl(uint32_t a, uint32_t k) { if (k &= 31) fl(LF_SHL << 2 | 2, a, k, a << k); }
    void f_shr(uint32_t a, uint32_t k) { if (k &= 31) fl(LF_SHR << 2 | 2, a, k, a >> k); }
    // ---- instructions (each counts one when it completes; a failed check stops before it)
    void x() { n++; }
    bool ld(uint32_t ip, uint32_t &d, uint32_t a) { if (!rok(a, 4)) return stop(ip); d = L(a); n++; return true; }
    bool ld8(uint32_t ip, uint32_t &d, uint32_t a)  // mov r8 (low byte), byte [a]
    {
        if (!rok(a, 1)) return stop(ip);
        d = (d & 0xFFFFFF00u) | R[o(a)];
        n++;
        return true;
    }
    bool st(uint32_t ip, uint32_t a, uint32_t v) { if (!wok(a, 4)) return stop(ip); S(a, v); n++; return true; }
    bool orm(uint32_t ip, uint32_t a, uint32_t imm)  // or dword [a], imm
    {
        if (!wok(a, 4)) return stop(ip);
        const uint32_t v = L(a) | imm;
        S(a, v);
        f_logic32(v);
        n++;
        return true;
    }
    bool cmprm(uint32_t ip, uint32_t r, uint32_t a, uint32_t &m)  // cmp r, [a]
    {
        if (!rok(a, 4)) return stop(ip);
        m = L(a);
        f_sub(r, m);
        n++;
        return true;
    }
    bool cmpmi(uint32_t ip, uint32_t a, uint32_t v, uint32_t &m)  // cmp [a], v
    {
        if (!rok(a, 4)) return stop(ip);
        m = L(a);
        f_sub(m, v);
        n++;
        return true;
    }
    bool testm8(uint32_t ip, uint32_t a, uint32_t imm, bool &nz)  // test byte [a], imm
    {
        if (!rok(a, 1)) return stop(ip);
        const uint32_t v = R[o(a)] & imm;
        f_logic8(v);
        nz = v != 0;
        n++;
        return true;
    }
    bool push(uint32_t ip, uint32_t v)
    {
        const uint32_t a = esp - 4;
        if (!wok(a, 4)) return stop(ip);
        S(a, v), esp = a;
        n++;
        return true;
    }
    bool pop(uint32_t ip, uint32_t &d)
    {
        if (!rok(esp, 4)) return stop(ip);
        d = L(esp), esp += 4;
        n++;
        return true;
    }
    bool call(uint32_t ip, uint32_t ret) { return push(ip, ret); }
    bool ret(uint32_t ip, uint32_t expect, uint32_t k)  // returns into this routine only to the modelled caller
    {
        if (!rok(esp, 4) || L(esp) != expect) return stop(ip);
        esp += 4 + k;
        n++;
        return true;
    }
    bool rep_movs(uint32_t ip, unsigned sz)  // rep movsd / movsb, DF clear: element by element forward, as x86
    {
        if (c.eflags & F_DF) return stop(ip);
        if (ecx) {
            if (ecx > 0x4000) return stop(ip);
            const uint32_t len = ecx * sz;
            if (!rok(esi, len) || !wok(edi, len)) return stop(ip);
            uint8_t *d = R + o(edi);
            const uint8_t *s = R + o(esi);
            if (d + len <= s || s + len <= d) memcpy(d, s, len);
            else
                for (uint32_t i = 0; i < len; i += sz) memmove(d + i, s + i, sz);
            esi += len, edi += len, ecx = 0;
        }
        n++;
        return true;
    }
    // the budget: checked at every routine entry and loop head for the longest straight stretch after it (< 300)
    bool budget_ok(uint32_t ip) { return n + 300 <= cap ? true : stop(ip); }
    // ---- x87 (PC 53, RC nearest, exceptions masked; plain values only: normal or zero)
    static bool plain32(uint32_t b) { const uint32_t e = (b >> 23) & 0xFF; return (e != 0 && e != 0xFF) || !(b & 0x7FFFFFFF); }
    void x87_ptrs(uint32_t ip, uint16_t fop, bool mem, uint32_t ea)
    {
        Fpu &f = c.fpu;
        f.fop = fop, f.fip = ip, f.fcs = c.sel[CS];
        if (mem) f.fdp = ea, f.fds = c.sel[DS];
    }
    void c1(bool up) { c.fpu.sw = (uint16_t)((c.fpu.sw & ~0x200) | (up ? 0x200 : 0)); }
    bool fld32(uint32_t ip, uint16_t fop, uint32_t a)
    {
        Fpu &f = c.fpu;
        const unsigned p = (f.top - 1) & 7;
        if ((f.cw & 0x0F3F) != 0x023F || !((f.empty >> p) & 1) || !rok(a, 4)) return stop(ip);
        const uint32_t b = L(a);
        F80 v;
        if (!plain32(b) || !f80_of((double)f32(b), v)) return stop(ip);
        f.top = (uint8_t)p, f.st[p] = v, f.empty &= (uint8_t)~(1u << p);
        sv[p] = (double)f32(b), svok |= (uint8_t)(1u << p);
        c1(false);
        x87_ptrs(ip, fop, true, a);
        n++;
        return true;
    }
    bool fstp32(uint32_t ip, uint16_t fop, uint32_t a)
    {
        Fpu &f = c.fpu;
        const unsigned p = f.top;
        if (((f.empty >> p) & 1) || !((svok >> p) & 1) || !wok(a, 4)) return stop(ip);
        const double d = sv[p];
        const float fv = (float)d;
        if (!(fv == 0.0f ? d == 0.0 : std::fpclassify(fv) == FP_NORMAL)) return stop(ip);  // no overflow / underflow
        const bool inexact = (double)fv != d, up = inexact && std::fabs((double)fv) > std::fabs(d);
        S(a, f32b(fv));
        if (inexact) f.sw |= 0x20;
        c1(up);
        f.empty |= (uint8_t)(1u << p), f.top = (uint8_t)((p + 1) & 7);
        x87_ptrs(ip, fop, true, a);
        n++;
        return true;
    }
    bool fsub01(uint32_t ip)  // fsub st(0), st(1)
    {
        Fpu &f = c.fpu;
        const unsigned p0 = f.top, p1 = (f.top + 1) & 7;
        if (((f.empty >> p0) & 1) || ((f.empty >> p1) & 1) || !((svok >> p0) & 1) || !((svok >> p1) & 1)) return stop(ip);
        const double a = sv[p0], nb = -sv[p1];
        const double s = a + nb, bv = s - a, av = s - bv, err = (a - av) + (nb - bv);  // TwoSum: s + err = a - b exactly
        F80 v;
        if (!f80_of(s, v)) return stop(ip);  // denormal / infinite results are not modelled
        const bool inexact = err != 0.0, up = inexact && (s > 0 ? err < 0 : err > 0);
        f.st[p0] = v, sv[p0] = s;
        if (inexact) f.sw |= 0x20;
        c1(up);
        x87_ptrs(ip, 0x0E1, false, 0);
        n++;
        return true;
    }
    bool fstp_st0(uint32_t ip)  // fstp st(0): pop
    {
        Fpu &f = c.fpu;
        const unsigned p = f.top;
        if ((f.empty >> p) & 1) return stop(ip);
        c1(false);
        f.empty |= (uint8_t)(1u << p), f.top = (uint8_t)((p + 1) & 7);
        x87_ptrs(ip, 0x5D8, false, 0);
        n++;
        return true;
    }
};

}  // namespace mvc2
}  // namespace titles
}  // namespace x86
