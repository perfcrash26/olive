// C helpers called from generated code (slow paths, interpreter steps, strings, x87, conversions)
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>

#include "common/log.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/abi.h"
#include "jit/block.h"
#include "jit/helpers.h"
#include "jit/jit.h"
#include "jit/jit_prof.h"
#include "jit/x86_facts.h"
#include "jit/x87/fast.h"
#include "common/ledger.h"
#include "common/fastcopy.h"

namespace x86 {
namespace jit {


// slow-path accesses by 64 KB region of the guest address (diagnostics: which memory leaves the inline fast path)
uint32_t g_slow_rd[65536], g_slow_wr[65536];
uint32_t h_read(Cpu *c, uint32_t a, uint32_t n)
{
    olive::led::Scope led_(olive::led::L_H_MEM);
    g_slow_rd[a >> 16]++;
    if (const uint8_t *h = c->mem->translate(a, n)) {
        if (g_h.jit->count_forms) g_h.jit->slow_cls[0]++;
        return n == 1 ? h[0] : n == 2 ? ld16(h) : ld32(h);
    }
    if (const Memory::Mmio *m = c->mem->find_mmio(a)) {
        if (g_h.jit->count_forms) g_h.jit->slow_cls[1]++;
        return m->read(m->ctx, a, n);
    }
    c->fault = Fault::PF;
    c->fault_addr = a;
    return 0;
}
// returns 1 if the write dropped the block that is running (it must exit after this instruction)
uint32_t h_write(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running)
{
    olive::led::Scope led_(olive::led::L_H_MEM);
    g_slow_wr[a >> 16]++;
    if (uint8_t *h = c->mem->translate(a, n)) {
        if (g_h.jit->count_forms) {
            const Memory &mm = *c->mem;
            const uint32_t off = (uint32_t)(h - mm.code_base);
            const int k = mm.code_base && off < mm.code_size ? g_h.jit->page_kind(off) : 0;
            g_h.jit->slow_cls[2 + k]++;
        }
        if (n == 1) h[0] = (uint8_t)v;
        else if (n == 2) st16(h, (uint16_t)v);
        else st32(h, v);
        if (c->mem->code_pages) {
            g_h.running = running;
            g_h.hit_running = false;
            c->mem->note_write(h, n);
            g_h.running = nullptr;
            return g_h.hit_running;
        }
        return 0;
    }
    if (const Memory::Mmio *m = c->mem->find_mmio(a)) {
        if (g_h.jit->count_forms) g_h.jit->slow_cls[5]++;
        m->write(m->ctx, a, n, v);
        return 0;
    }
    c->fault = Fault::PF;
    c->fault_addr = a;
    return 0;
}
// div / idiv r/m32 when EDX:EAX does not fit the inline 32-bit form (compilers' 64-bit division: __aulldiv / __alldiv;
// Bink audio ~300 k a 5 s): the quotient and remainder, flags untouched (undefined after div, as the inline
// path); 0 for a zero divisor or a quotient that does not fit (#DE: the interpreter raises it)
uint32_t h_div64(Cpu *c, uint32_t v, uint32_t sign)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    if (!v) return 0;
    const uint64_t n = (uint64_t)c->r[EDX] << 32 | c->r[EAX];
    if (!sign) {
        const uint64_t q = n / v;
        if (q >> 32) return 0;
        c->r[EAX] = (uint32_t)q, c->r[EDX] = (uint32_t)(n - q * v);
        return 1;
    }
    const int64_t sn = (int64_t)n, sv = (int32_t)v;
    if (sv == -1 && sn == INT64_MIN) return 0;
    const int64_t q = sn / sv;
    if (q < INT32_MIN || q > INT32_MAX) return 0;
    c->r[EAX] = (uint32_t)(int32_t)q, c->r[EDX] = (uint32_t)(int32_t)(sn - q * sv);
    return 1;
}

uint32_t h_write_patch(Cpu *c, uint32_t a, uint32_t v, uint32_t n, Jit::Block *running, uint32_t site, uint32_t checked, uint32_t eip)
{
    olive::led::Scope led_(olive::led::L_H_MEM);
    g_h.jit->patch_store_site((uint32_t *)(uintptr_t)site, (const uint32_t *)(uintptr_t)checked, eip);
    return h_write(c, a, v, n, running);
}
uint32_t h_store64(Cpu *c, uint32_t a, uint32_t hi, uint32_t lo, Jit::Block *running, uint32_t next)
{
    // the interpreter's order: the low dword at a, then the high one at a + 4 (a fault on the second leaves the first
    // written, as the interpreter's two 4-byte writes do)
    uint32_t hit = h_write(c, a, lo, 4, running);
    if (c->fault != Fault::None) return 1;
    hit |= h_write(c, a + 4, hi, 4, running);
    if (c->fault != Fault::None) return 1;
    c->fpu.top = 0, c->fpu.empty = 0;
    if (hit) { c->eip = next; return 2; }
    return 0;
}
// one instruction through the interpreter: 0 done, 1 fault, 2 done but the running block was dropped
uint32_t h_interp(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in)
{
    olive::led::Scope led_(olive::led::L_H_INTERP);
    if (g_h.jit->profile) { const int k = x87ch_reader_kind(*in, false); if (k >= 0) x87ch_break(k); }
    if (g_h.jit->profile && c->lf_kind) g_flagprof[2][in->op & 0x1FF]++;
    g_h.jit->stats.fallback_ops[in->op & 0x1FF]++;
    if (g_h.jit->count_forms) {
        g_h.jit->stats.fallback_forms[(in->op & 0x1FF) * 16 + (in->reg & 7) * 2 + (in->mod != 3)]++;
        if (in->op >= 0xD8 && in->op <= 0xDF && in->mod == 3) g_h.jit->stats.fallback_x87r[(in->op - 0xD8) * 64 + (in->reg & 7) * 8 + (in->rm & 7)]++;
    }
    static const int trace_op = getenv("OLIVE_JIT_TRACE_OP") ? (int)strtol(getenv("OLIVE_JIT_TRACE_OP"), nullptr, 16) : -1;
    static int traced;
    if ((int)in->op == trace_op && traced < 5) {  // debugging: which form of this opcode falls back
        traced++;
        olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[jit] fallback %03x at %08x: mod %u reg %u rm %u cw %04x\n", in->op, c->eip, in->mod, in->reg,
                in->rm, c->fpu.cw);
    }
    materialize(*c);
    c->tsc = g_h.tsc_base - exact_budget;
    g_h.running = running;
    g_h.hit_running = false;
    exec(*c, *in);  // decoded at compile time
    g_h.running = nullptr;
    if (c->fault != Fault::None) return 1;
    return g_h.hit_running ? 2 : 0;
}
// rep movs / stos with a flat RAM fast path (forward, no code in the destination); anything else: interpreter
uint32_t h_string(Cpu *c, uint32_t exact_budget, Jit::Block *running, const Insn *in, uint32_t len_rep)
{
    olive::led::Scope led_(olive::led::L_H_STR);
    g_h.jit->stats.string_calls++;
    const unsigned len = len_rep & 0xFF, size = (len_rep >> 8) & 0xFF, op = in->op;
    const bool rep = (len_rep >> 16) & 1;
    Jit *jit = g_h.jit;
    const uint32_t n = rep ? c->r[ECX] : 1;
    const bool movs = op == 0xA4 || op == 0xA5;
    if (!(c->eflags & F_DF) && n && jit->fast_string(*c, movs, size, n)) {
        c->tsc = g_h.tsc_base - exact_budget + 1;
        if (rep) c->r[ECX] = 0;
        c->eip += len;
        return 0;
    }
    if (rep && n == 0) {  // rep with ECX = 0: nothing to do
        c->tsc = g_h.tsc_base - exact_budget + 1;
        c->eip += len;
        return 0;
    }
    if (rep && (c->eflags & F_DF)) {
        // rep movs / stos with DF set (backward memmove, ~90k a 5 s): the whole range at once, EDI / ESI moved to
        // its low end first; the copy runs high to low as on x86 when the ranges overlap
        const uint32_t span = (n - 1) * size, edi0 = c->r[EDI], esi0 = c->r[ESI];
        c->r[EDI] = edi0 - span;
        if (movs) c->r[ESI] = esi0 - span;
        if (jit->fast_string(*c, movs, size, n, true)) {
            c->r[EDI] = edi0 - n * size;
            if (movs) c->r[ESI] = esi0 - n * size;
            c->r[ECX] = 0;
            c->tsc = g_h.tsc_base - exact_budget + 1;
            c->eip += len;
            return 0;
        }
        c->r[EDI] = edi0;
        if (movs) c->r[ESI] = esi0;
    }
    if (!rep && (c->eflags & F_DF) && jit->fast_string(*c, movs, size, 1)) {
        // one element with DF set (the C runtime's backward memmove tail: std; rep movsd; movsb): the same copy,
        // the pointers then step down instead of up (fast_string moved them up by size)
        c->r[EDI] -= 2 * size;
        if (movs) c->r[ESI] -= 2 * size;
        c->tsc = g_h.tsc_base - exact_budget + 1;
        c->eip += len;
        return 0;
    }
    return h_interp(c, exact_budget, running, in);
}

uint32_t h_cond(Cpu *c, uint32_t cc)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    materialize(*c);
    return eval_cc(*c, cc);
}
uint32_t h_bench_cap(Cpu *c, uint32_t eip)
{
    c->eip = eip;
    return g_h.jit->bench_cap && g_h.jit->bench_cap(*c, eip);
}
void h_materialize(Cpu *c) { olive::led::Scope led_(olive::led::L_H_MISC); materialize(*c); }
uint32_t g_flagprof[4][512];
// spin_detect: a load / compare loop block samples the registers every 16 passes; 4 identical samples in a row (64+
// passes with no register change) is a busy wait on memory: end the slice (the caller zeroes the budget) with spin_hint
uint32_t h_spin(Cpu *c, Jit::Ctx *x, uint32_t eip)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    Jit &j = *x->jit;
    x->spin_ctr = 15;
    const uint32_t s[9] = {eip, c->r[0], c->r[1], c->r[2], c->r[3], c->r[4], c->r[5], c->r[6], c->r[7]};
    if (memcmp(s, j.spin_snap, sizeof s)) {
        memcpy(j.spin_snap, s, sizeof s);
        j.spin_same = 0;
        return 0;
    }
    if (++j.spin_same < 4) return 0;
    j.spin_same = 0;
    j.spin_hint = true;
    return 1;
}

bool x87_writes_eflags(const Insn &in)
{
    return in.mod == 3 && (in.op == 0xDB || in.op == 0xDF) && (in.reg == 5 || in.reg == 6);
}
// 1 if the x87 fast path ran the instruction, 0 if the interpreter must
uint32_t h_x87(Cpu *c, const Insn *in, uint32_t addr, uint32_t eip)
{
    olive::led::Scope led_(olive::led::L_H_X87);
    if (g_h.jit->profile) x87ch_break(X87CH_HELPER);
    if (g_h.jit->count_forms) g_h.jit->stats.x87_calls[(in->op & 7) << 8 | (in->mod == 3 ? 0xC0 | in->reg << 3 | in->rm : in->reg << 3)]++;
    if (x87_writes_eflags(*in) || (in->mod == 3 && (in->op == 0xDA || in->op == 0xDB) && in->reg < 4)) {  // fcomi / fcmov
        if (g_h.jit->profile && c->lf_kind) g_flagprof[2][in->op & 0x1FF]++;
        materialize(*c);
    }
    if (x87_fast(*c, *in, addr, eip)) return 1;
    // which forms still go to the interpreter: (op & 7) << 8 | modrm-ish (register forms 0xC0 | reg << 3 | rm)
    g_h.jit->stats.x87_fb[(in->op & 7) << 8 | (in->mod == 3 ? 0xC0 | in->reg << 3 | in->rm : in->reg << 3)]++;
    return 0;
}
// SSE conversions with exact integer rounding (round to nearest even / toward zero), MXCSR.PE on inexact
// results; other rounding modes, NaN, infinity, denormals and out-of-range values: not handled (0)
uint64_t h_cvt_f2i(Cpu *c, uint32_t bits, uint32_t trunc)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    const unsigned rc = (c->mxcsr >> 13) & 3;
    if (!trunc && rc != 0) return 0;
    const int e = (int)((bits >> 23) & 0xFF) - 127;
    const bool neg = bits >> 31;
    if (((bits >> 23) & 0xFF) == 0xFF) return 0;
    if (((bits >> 23) & 0xFF) == 0 && (bits & 0x7FFFFF)) return 0;  // denormal: DE
    if (e > 30) return 0;                                             // |v| >= 2^31: the interpreter decides
    uint32_t res = 0;
    bool inexact = false;
    if ((bits & 0x7FFFFFFF) == 0) res = 0;
    else {
        const uint64_t m = (bits & 0x7FFFFF) | 0x800000;  // value = m * 2^(e-23)
        if (e >= 23) res = (uint32_t)(m << (e - 23));
        else if (e < -1) { res = 0; inexact = true; }  // |v| < 0.5: 0 either way
        else {
            const unsigned sh = (unsigned)(23 - e);  // 1..
            const uint64_t q = m >> sh, rem = m & ((1ull << sh) - 1), half = 1ull << (sh - 1);  // sh <= 24
            res = (uint32_t)q;
            inexact = rem != 0;
            if (!trunc && (rem > half || (rem == half && (q & 1)))) res++;
        }
    }
    int32_t v = neg ? -(int32_t)res : (int32_t)res;
    if (inexact) c->mxcsr |= 0x20;
    return (1ull << 32) | (uint32_t)v;
}
uint32_t h_cvtsi2ss(Cpu *c, uint32_t iv, uint32_t xreg)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    if ((c->mxcsr >> 13) & 3) return 0;  // round to nearest only
    const int32_t v = (int32_t)iv;
    uint32_t out;
    bool inexact = false;
    if (v == 0) out = 0;
    else {
        const bool neg = v < 0;
        uint64_t m = neg ? (uint64_t)(-(int64_t)v) : (uint64_t)v;
        int e = 63 - __builtin_clzll(m);  // value = m, top bit e
        uint32_t mant;
        if (e <= 23) mant = (uint32_t)(m << (23 - e));
        else {
            const unsigned sh = (unsigned)(e - 23);
            uint64_t q = m >> sh, rem = m & ((1ull << sh) - 1), half = 1ull << (sh - 1);
            inexact = rem != 0;
            if (rem > half || (rem == half && (q & 1))) q++;
            if (q >> 24) { q >>= 1; e++; }
            mant = (uint32_t)q;
        }
        out = (neg ? 0x80000000u : 0) | (uint32_t)(e + 127) << 23 | (mant & 0x7FFFFF);
    }
    c->xmm[xreg][0] = out;
    if (inexact) c->mxcsr |= 0x20;
    return 1;
}
// sqrt / rsqrt / rcp (op 0x51-0x53) of 1 or 4 lanes at src; desc: op | lanes << 8 | register << 12. As the
// interpreter's (x86_sse.cpp) for normal operands with normal results (sqrt: positive, zeros too); 0: not those
// (nothing written). A single from the correctly rounded double root is the correctly rounded single root.
uint32_t h_sse_un(Cpu *c, const uint32_t *src, uint32_t desc)
{
    olive::led::Scope led_(olive::led::L_H_MISC);
    const unsigned op = desc & 0xFF, n = (desc >> 8) & 15, reg = desc >> 12;
    if (op == 0x51 && ((c->mxcsr >> 13) & 3)) return 0;  // round to nearest only
    uint32_t out[4];
    bool pe = false;
    for (unsigned i = 0; i < n; i++) {
        const uint32_t a = src[i], e = (a >> 23) & 0xFF;
        if (op == 0x51 && !(a << 1)) { out[i] = a; continue; }
        if (e - 1 > 253 || (op != 0x53 && a >> 31)) return 0;
        float x;
        memcpy(&x, &a, 4);
        double r = x;
        if (op != 0x53) {
            bool inexact, up;
            if (!g_x87_fast_sqrt || !sqrt_exact(x, r, inexact, up)) r = sqrt((double)x);
        }
        const float f = (float)(op == 0x51 ? r : 1.0 / r);
        if (op == 0x51) pe |= (double)f * (double)f != (double)x;
        memcpy(&out[i], &f, 4);
        if (((out[i] >> 23) & 0xFF) - 1 > 253) return 0;
    }
    memcpy(c->xmm[reg], out, 4 * n);
    if (op != 0x51) c->approx_xmm |= ((1u << n) - 1) << (4 * reg);
    if (pe) c->mxcsr |= 0x20;
    return 1;
}
uint32_t h_fnstsw(Cpu *c)
{
    olive::led::Scope led_(olive::led::L_H_X87);
    const Fpu &f = c->fpu;
    return (uint32_t)((f.sw & ~0x3800u) | ((f.top & 7u) << 11));
}

bool Jit::fast_string(Cpu &c, bool movs, unsigned size, uint32_t n, bool down)
{
    const uint64_t bytes = (uint64_t)n * size;
    if (profile) {  // the string-op histogram (STRHIST line)
        const int k = movs ? 0 : 1;
        const int bk = !bytes ? 0 : bytes < 16 ? 1 : bytes < 64 ? 2 : bytes < 256 ? 3 : bytes < 1024 ? 4 : bytes < 4096 ? 5 : bytes < 16384 ? 6 : 7;
        stats.str_calls[k][bk]++, stats.str_bytes[k][bk] += bytes;
        if (!(c.r[EDI] & 31) && (!movs || !(c.r[ESI] & 31))) stats.str_aligned32[k]++;
        stats.str_elem[k][size == 1 ? 0 : size == 2 ? 1 : 2]++;
    }
    if (bytes > ram_size_) { if (count_forms) str_refused[0]++; return false; }
    auto ram = [&](uint32_t a) -> uint8_t * {  // host pointer if [a, a+bytes) is inside the RAM window
        if (excl_pages_ && !(a & 0x80000000u)) {  // the excluded window (a remapped XBE image) is not at its offset
            const uint64_t lo = excl_lo_, hi = lo + (uint64_t)excl_pages_ * 4096;
            if (a < hi && a + bytes > lo) {
                if (excl_redirect_ && a >= lo && a + bytes <= hi) return ram_ + (uint32_t)(a + excl_delta_);  // all inside
                return nullptr;  // across its edge: the interpreter, through Memory::translate
            }
        }
        if (views_ && !(a & 0x80000000u)) {  // H1 window views: the remapped image's virtual range is on other pages
            const uint64_t lo = (uint64_t)view_lo_ << 12, hi = (uint64_t)view_hi_ << 12;
            if (a < hi && a + bytes > lo) {
                if (a >= lo && a + bytes <= hi) return ram_ + (view_ram_ << 12) + (uint32_t)(a - lo);  // all inside
                return nullptr;  // across its edge: the interpreter
            }
        }
        uint32_t off = (a & 0x7FFFFFFFu) - ram_guest_;
        if (off >= ram_size_ || bytes > ram_size_ - off) return nullptr;
        return ram_ + off;
    };
    uint8_t *d = ram(c.r[EDI]);
    if (!d) { if (count_forms) str_refused[1]++; return false; }
    const uint32_t doff = (uint32_t)(d - ram_);
    // JIT code in the destination: the interpreter (stores may hit the running block). Watched pages only (the GPU's
    // texture watch): copy here and report the range once (sprite textures get written this way)
    bool watched = false;
    for (uint32_t p = doff >> 12; p <= (uint32_t)((doff + bytes - 1) >> 12); p++)
        if (trap_[p]) {
            if (page_count_[p]) { if (count_forms) str_refused[2]++; return false; }
            watched = true;
        }
    if (movs) {
        uint8_t *src = ram(c.r[ESI]);
        if (!src) { if (count_forms) str_refused[3]++; return false; }
        if (down && d < src && d + bytes > src) {
            for (uint64_t i = bytes; i >= size; i -= size) memmove(d + i - size, src + i - size, size);  // backward overlap repeats
        } else if (!down && d > src && d < src + bytes) {
            for (uint64_t i = 0; i < bytes; i += size) memmove(d + i, src + i, size);  // forward overlap: element by element, as x86 (each element read whole, then written)
        } else {
            olive::fast_move(d, src, (size_t)bytes);  // dcbz line copies when the ranges do not overlap (F2)
        }
        c.r[ESI] += (uint32_t)bytes;
    } else {
        const uint32_t v = c.r[EAX];
        if (size == 1) memset(d, (int)(v & 0xFF), (size_t)bytes);
        else
            for (uint64_t i = 0; i < bytes; i += size)
                for (unsigned k = 0; k < size; k++) d[i + k] = (uint8_t)(v >> (8 * k));
    }
    c.r[EDI] += (uint32_t)bytes;
    if (watched) invalidate(doff, (uint32_t)bytes);  // the watch: generation on, as a slow-path write does
    return true;
}


}  // namespace jit
}  // namespace x86
