// x86 interpreter, integer part (Exec in x86_exec.h): one-byte and 0F opcodes, string ops, groups 3 / 4 / 5, and the
// entry points exec / step. x87: x86_x87.cpp; MMX / SSE: x86_sse.cpp
#include "cpu/x86_exec.h"

namespace x86 {
namespace detail {

void Exec::grp3(unsigned size)
{
    const uint32_t m = size_mask(size);
    uint32_t v = rm_rd(size);
    if (faulted()) return;
    switch (in.reg) {
    case 0: case 1:
        alu(4, v, in.imm, size);
        return;
    case 2:
        rm_wr(size, ~v);
        return;
    case 3: {
        uint32_t res = alu(5, 0, v, size);
        rm_wr(size, res);
        return;
    }
    case 4: case 5: {  // mul / imul
        bool sgn = in.reg == 5;
        uint64_t prod;
        uint32_t a = get(size, EAX);
        if (sgn) prod = (uint64_t)((int64_t)(int32_t)sext(a, size) * (int64_t)(int32_t)sext(v, size));
        else prod = (uint64_t)a * v;
        uint32_t lo = (uint32_t)prod & m;
        uint32_t hi = (uint32_t)(prod >> (size * 8)) & m;
        // mul: upper half non-zero; imul: the product does not fit the sign-extended lower half
        bool ovf = sgn ? (int64_t)(int32_t)sext(lo, size) != (int64_t)prod : hi != 0;
        if (size == 1) set(2, EAX, (uint32_t)prod & 0xFFFF);
        else { set(size, EAX, lo); set(size, EDX, hi); }
        setf(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF, ovf ? F_CF | F_OF : 0);  // SF ZF AF PF undefined: cleared (the JIT does the same)
        undef(F_SF | F_ZF | F_AF | F_PF);
        return;
    }
    default: {  // div / idiv
        if (v == 0) { fault(Fault::DE); return; }
        bool sgn = in.reg == 7;
        uint64_t dividend = size == 1 ? get(2, EAX) : ((uint64_t)get(size, EDX) << (size * 8)) | get(size, EAX);
        uint64_t q, r;
        if (!sgn) {
            q = dividend / v;
            r = dividend % v;
            if (q > m) { fault(Fault::DE); return; }
        } else {
            int64_t dd = size == 1 ? (int16_t)dividend : size == 2 ? (int32_t)dividend : (int64_t)dividend;
            int64_t dv = (int32_t)sext(v, size);
            if (dd == INT64_MIN && dv == -1) { fault(Fault::DE); return; }
            int64_t qq = dd / dv, rr = dd % dv;
            int64_t lim = (int64_t)1 << (size * 8 - 1);
            if (qq >= lim || qq < -lim) { fault(Fault::DE); return; }
            q = (uint64_t)qq;
            r = (uint64_t)rr;
        }
        if (size == 1) set(2, EAX, ((uint32_t)(r & 0xFF) << 8) | (uint32_t)(q & 0xFF));
        else { set(size, EAX, (uint32_t)q); set(size, EDX, (uint32_t)r); }
        undef(F_ARITH);
        return;
    }
    }
}

void Exec::string_op()
{
    const unsigned o = in.op;
    const unsigned size = (o & 1) ? in.opsize : 1;
    const bool a16 = in.adsize == 2;
    const uint32_t amask = a16 ? 0xFFFF : 0xFFFFFFFF;
    const int32_t delta = flag(F_DF) ? -(int32_t)size : (int32_t)size;
    const unsigned srcseg = in.seg != SEG_NONE ? in.seg : DS;
    auto reg_get = [&](unsigned n) { return c.r[n] & amask; };
    auto reg_add = [&](unsigned n) {
        c.r[n] = a16 ? (c.r[n] & 0xFFFF0000u) | ((c.r[n] + delta) & 0xFFFF) : c.r[n] + delta;
    };
    const bool is_cmp = o == 0xA6 || o == 0xA7 || o == 0xAE || o == 0xAF;
    for (;;) {
        if (in.rep && reg_get(ECX) == 0) break;
        switch (o) {
        case 0xA4: case 0xA5: {  // movs
            uint32_t v = rd(c.segbase[srcseg] + reg_get(ESI), size);
            wr(c.segbase[ES] + reg_get(EDI), size, v);
            if (faulted()) return;
            reg_add(ESI);
            reg_add(EDI);
            break;
        }
        case 0xA6: case 0xA7: {  // cmps
            uint32_t a = rd(c.segbase[srcseg] + reg_get(ESI), size);
            uint32_t b = rd(c.segbase[ES] + reg_get(EDI), size);
            if (faulted()) return;
            alu(7, a, b, size);
            reg_add(ESI);
            reg_add(EDI);
            break;
        }
        case 0xAA: case 0xAB:  // stos
            wr(c.segbase[ES] + reg_get(EDI), size, get(size, EAX));
            if (faulted()) return;
            reg_add(EDI);
            break;
        case 0xAC: case 0xAD: {  // lods
            uint32_t v = rd(c.segbase[srcseg] + reg_get(ESI), size);
            if (faulted()) return;
            set(size, EAX, v);
            reg_add(ESI);
            break;
        }
        default: {  // scas
            uint32_t b = rd(c.segbase[ES] + reg_get(EDI), size);
            if (faulted()) return;
            alu(7, get(size, EAX), b, size);
            reg_add(EDI);
            break;
        }
        }
        if (!in.rep) return;
        c.r[ECX] = a16 ? (c.r[ECX] & 0xFFFF0000u) | ((c.r[ECX] - 1) & 0xFFFF) : c.r[ECX] - 1;
        take_snap();  // a fault in a later iteration keeps this progress
        if (is_cmp && ((in.rep == 0xF3 && !flag(F_ZF)) || (in.rep == 0xF2 && flag(F_ZF)))) break;
    }
}

void Exec::group_0f()
{
    const unsigned o = in.op & 0xFF;
    const unsigned sz = in.opsize;
    if (o >= 0x40 && o <= 0x4F) {  // cmovcc
        uint32_t v = rm_rd(sz);
        if (!faulted() && cond(o & 15)) set(sz, in.reg, v);
        return;
    }
    if (o >= 0x80 && o <= 0x8F) {
        if (cond(o & 15)) jump(next + (uint32_t)sext(in.imm, in.imm_size));
        return;
    }
    if (o >= 0x90 && o <= 0x9F) {
        rm_wr(1, cond(o & 15) ? 1 : 0);
        return;
    }
    if ((o >= 0x10 && o <= 0x17) || (o >= 0x28 && o <= 0x2F) || (o >= 0x50 && o <= 0x7F) || (o >= 0xC2 && o <= 0xC6) ||
        (o >= 0xD1 && o <= 0xFE)) {
        simd();
        return;
    }
    if (o >= 0xC8) {  // bswap
        uint32_t v = c.r[o & 7];
        if (sz == 2) { c.undef_regs |= 1u << (o & 7); set(2, o & 7, 0); }
        else c.r[o & 7] = bswap32(v);
        return;
    }
    switch (o) {
    case 0x0B: fault(Fault::UD); return;  // ud2
    case 0x06: case 0x08: case 0x09: return;  // clts / invd / wbinvd: no caches or FPU task state to manage
    case 0x18: case 0x19: case 0x1A: case 0x1B: case 0x1C: case 0x1D: case 0x1E: case 0x1F:
        if (o == 0x18 && in.mod == 3) { fault(Fault::UD); return; }  // prefetch needs memory
        return;  // prefetch / hint nop
    case 0x30: case 0x32: {  // wrmsr / rdmsr
        uint64_t v = (uint64_t)c.r[EDX] << 32 | c.r[EAX];
        bool ok;
        if (o == 0x32) {
            ok = c.rdmsr ? c.rdmsr(&c, c.r[ECX], &v) : (c.r[ECX] == 0x10 ? (v = c.tsc, true) : false);
            if (ok) { c.r[EAX] = (uint32_t)v; c.r[EDX] = (uint32_t)(v >> 32); }
        } else {
            ok = c.wrmsr ? c.wrmsr(&c, c.r[ECX], v) : false;
        }
        if (!ok) fault(Fault::GP);
        return;
    }
    case 0x31:  // rdtsc
        c.r[EAX] = (uint32_t)c.tsc;
        c.r[EDX] = (uint32_t)(c.tsc >> 32);
        return;
    case 0xA2: {  // cpuid: Xbox Pentium III (Coppermine core, family 6 model 8)
        uint32_t leaf = c.r[EAX];
        if (leaf == 0) { c.r[EAX] = 2; c.r[EBX] = 0x756E6547; c.r[EDX] = 0x49656E69; c.r[ECX] = 0x6C65746E; }
        else if (leaf == 1) { c.r[EAX] = 0x0000068A; c.r[EBX] = 0; c.r[ECX] = 0; c.r[EDX] = 0x0383F9FF; }
        else if (leaf == 2) { c.r[EAX] = 0x03020101; c.r[EBX] = 0; c.r[ECX] = 0; c.r[EDX] = 0x0C040882; }
        else { c.r[EAX] = c.r[EBX] = c.r[ECX] = c.r[EDX] = 0; }
        return;
    }
    case 0xA3: case 0xAB: case 0xB3: case 0xBB: case 0xBA: {  // bt / bts / btr / btc
        const unsigned bits = sz * 8;
        unsigned kind = o == 0xBA ? in.reg - 4 : (o >> 3) & 3;  // 0 bt 1 bts 2 btr 3 btc
        if (o == 0xBA && in.reg < 4) { fault(Fault::UD); return; }
        uint32_t bit;
        uint32_t v;
        uint32_t addr = 0;
        if (in.mod == 3) {
            bit = (o == 0xBA ? in.imm : get(sz, in.reg)) & (bits - 1);
            v = get(sz, in.rm);
        } else {
            addr = ea();
            if (o == 0xBA) {
                bit = in.imm & (bits - 1);
            } else {
                int32_t off = (int32_t)sext(get(sz, in.reg), sz);
                addr += (uint32_t)((off >> (sz == 4 ? 5 : 4)) * (int32_t)sz);
                bit = (uint32_t)off & (bits - 1);
            }
            v = rd(addr, sz);
            if (faulted()) return;
        }
        bool cf = (v >> bit) & 1;
        setf(F_CF, cf ? F_CF : 0);
        undef(F_OF | F_SF | F_AF | F_PF);
        if (kind == 0) return;
        uint32_t nv = kind == 1 ? v | (1u << bit) : kind == 2 ? v & ~(1u << bit) : v ^ (1u << bit);
        if (in.mod == 3) set(sz, in.rm, nv);
        else wr(addr, sz, nv);
        return;
    }
    case 0xA4: case 0xA5: case 0xAC: case 0xAD: {  // shld / shrd
        unsigned cnt = (o & 1) ? (c.r[ECX] & 0xFF) : in.imm;
        uint32_t d = rm_rd(sz);
        if (faulted()) return;
        bool changed;
        uint32_t res = shld(o >= 0xAC, d, get(sz, in.reg), cnt, sz, changed);
        if (undef_dest) { if (in.mod == 3) c.undef_regs |= 1u << in.rm; else c.undef_mem = true; }
        if (changed) rm_wr(sz, res);
        return;
    }
    case 0xAF: {  // imul r, r/m
        uint32_t v = rm_rd(sz);
        if (faulted()) return;
        int64_t p = (int64_t)(int32_t)sext(get(sz, in.reg), sz) * (int64_t)(int32_t)sext(v, sz);
        uint32_t lo = (uint32_t)p & size_mask(sz);
        set(sz, in.reg, lo);
        bool ovf = (int64_t)(int32_t)sext(lo, sz) != p;
        setf(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF, ovf ? F_CF | F_OF : 0);  // SF ZF AF PF undefined: cleared (the JIT does the same)
        undef(F_SF | F_ZF | F_AF | F_PF);
        return;
    }
    case 0xB0: case 0xB1: {  // cmpxchg
        unsigned s = o == 0xB0 ? 1 : sz;
        uint32_t addr = in.mod == 3 ? 0 : ea();
        uint32_t d = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
        if (faulted()) return;
        uint32_t acc = get(s, EAX);
        alu(7, acc, d, s);
        if (flag(F_ZF)) {
            if (in.mod == 3) set(s, in.rm, get(s, in.reg));
            else wr(addr, s, get(s, in.reg));
        } else {
            if (in.mod != 3) wr(addr, s, d);
            if (!faulted()) set(s, EAX, d);
        }
        return;
    }
    case 0xB6: case 0xB7: case 0xBE: case 0xBF: {  // movzx / movsx
        unsigned s = (o & 1) ? 2 : 1;
        uint32_t v = rm_rd(s);
        if (faulted()) return;
        set(sz, in.reg, o >= 0xBE ? sext(v, s) : v);
        return;
    }
    case 0xBC: case 0xBD: {  // bsf / bsr
        uint32_t v = rm_rd(sz);
        if (faulted()) return;
        undef(F_CF | F_OF | F_SF | F_AF | F_PF);
        if (v == 0) { setf(F_ZF, F_ZF); c.undef_regs |= 1u << in.reg; return; }
        setf(F_ZF, 0);
        set(sz, in.reg, o == 0xBC ? (uint32_t)__builtin_ctz(v) : 31u - (uint32_t)__builtin_clz(v));
        return;
    }
    case 0xC0: case 0xC1: {  // xadd
        unsigned s = o == 0xC0 ? 1 : sz;
        uint32_t addr = in.mod == 3 ? 0 : ea();
        uint32_t d = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
        if (faulted()) return;
        uint32_t src = get(s, in.reg);
        uint32_t sum = alu(0, d, src, s);
        if (in.mod == 3) { set(s, in.reg, d); set(s, in.rm, sum); }
        else { wr(addr, s, sum); if (!faulted()) set(s, in.reg, d); }
        return;
    }
    case 0xC7: {  // cmpxchg8b
        if (in.reg != 1 || in.mod == 3) { fault(Fault::UD); return; }
        uint32_t addr = ea();
        uint32_t lo = rd(addr, 4), hi = rd(addr + 4, 4);
        if (faulted()) return;
        if (lo == c.r[EAX] && hi == c.r[EDX]) {
            wr(addr, 4, c.r[EBX]);
            wr(addr + 4, 4, c.r[ECX]);
            if (!faulted()) setf(F_ZF, F_ZF);
        } else {
            wr(addr, 4, lo);
            wr(addr + 4, 4, hi);
            if (!faulted()) { c.r[EAX] = lo; c.r[EDX] = hi; setf(F_ZF, 0); }
        }
        return;
    }
    case 0xAE: {  // fxsave / fxrstor / ldmxcsr / stmxcsr / sfence
        if (in.mod == 3) { if (in.reg == 7) return; fault(Fault::UD); return; }
        uint32_t a = ea();
        switch (in.reg) {
        case 0: case 1: {
            if (a & 15) { fault(Fault::GP); return; }
            uint8_t img[512];
            if (in.reg == 0) {
                fxsave_image(c, img);
                for (unsigned i = 0; i < 512; i += 4) wr(a + i, 4, ld32(img + i));
                return;
            }
            for (unsigned i = 0; i < 512; i += 4) st32(img + i, rd(a + i, 4));
            if (faulted()) return;
            if (ld32(img + 24) & ~0xFFBFu) { fault(Fault::GP); return; }
            fxrstor_image(c, img);
            return;
        }
        case 2: { uint32_t v = rd(a, 4); if (faulted()) return; if (v & ~0xFFBFu) { fault(Fault::GP); return; } c.mxcsr = v; return; }
        case 3: wr(a, 4, c.mxcsr); return;
        }
        fault(Fault::UD);
        return;
    }
    case 0xA0: case 0xA8: push(sz, c.sel[o == 0xA0 ? FS : GS]); return;
    case 0xA1: case 0xA9: { uint32_t v = pop(sz); if (!faulted()) c.sel[o == 0xA1 ? FS : GS] = (uint16_t)v; return; }
    }
    fault(Fault::UNIMPL);  // system ops, x87/MMX/SSE: later in M1
}

// ---- Exec::run's longer opcode groups, inlined into it (the interpreter's hot dispatch keeps one frame)

// 00-3F, columns 0-5: add / or / adc / sbb / and / sub / xor / cmp as r/m,reg  reg,r/m  al/eax,imm
__attribute__((always_inline)) inline void Exec::alu_block(unsigned o, unsigned sz)
{
        unsigned op = o >> 3;
        switch (o & 7) {
        case 0: case 1: {  // r/m, reg
            unsigned s = (o & 1) ? sz : 1;
            uint32_t addr = in.mod == 3 ? 0 : ea();
            uint32_t a = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
            if (faulted()) return;
            uint32_t res = alu(op, a, get(s, in.reg), s);
            if (op != 7) { if (in.mod == 3) set(s, in.rm, res); else wr(addr, s, res); }
            return;
        }
        case 2: case 3: {  // reg, r/m
            unsigned s = (o & 1) ? sz : 1;
            uint32_t b = rm_rd(s);
            if (faulted()) return;
            uint32_t res = alu(op, get(s, in.reg), b, s);
            if (op != 7) set(s, in.reg, res);
            return;
        }
        default: {  // al/eax, imm
            unsigned s = (o & 1) ? sz : 1;
            uint32_t res = alu(op, get(s, EAX), in.imm, s);
            if (op != 7) set(s, EAX, res);
            return;
        }
        }
}

// 27 / 2F: daa / das (BCD adjust)
__attribute__((always_inline)) inline void Exec::daa_das(unsigned o)
{
    uint32_t al = c.r[EAX] & 0xFF, old_al = al;
    bool old_cf = flag(F_CF), cf = false, af = flag(F_AF);
    if ((al & 0xF) > 9 || af) {
        cf = old_cf || (o == 0x27 ? al + 6 > 0xFF : al < 6);
        al = (o == 0x27 ? al + 6 : al - 6) & 0xFF;
        af = true;
    } else {
        af = false;
    }
    if (old_al > 0x99 || old_cf) { al = (o == 0x27 ? al + 0x60 : al - 0x60) & 0xFF; cf = true; }
    set(1, EAX, al);
    setf(F_ARITH, (cf ? F_CF : 0) | (af ? F_AF : 0) | szp(al, 1));
    undef(F_OF);
    return;
}

// 37 / 3F: aaa / aas (BCD adjust)
__attribute__((always_inline)) inline void Exec::aaa_aas(unsigned o)
{
    bool adj = (c.r[EAX] & 0xF) > 9 || flag(F_AF);
    if (adj) {
        uint32_t ax = c.r[EAX] & 0xFFFF;
        ax = o == 0x37 ? ax + 0x106 : ax - 0x106;  // AX-6 borrows into AH, then AH-1
        set(2, EAX, ax);
    }
    set(1, EAX, c.r[EAX] & 0xF);
    setf(F_CF | F_AF, adj ? F_CF | F_AF : 0);
    undef(F_OF | F_SF | F_ZF | F_PF);
    return;
}

// D4: aam (BCD adjust)
__attribute__((always_inline)) inline void Exec::aam()
{
    if ((in.imm & 0xFF) == 0) { fault(Fault::DE); return; }
    uint32_t al = c.r[EAX] & 0xFF;
    set(2, EAX, ((al / in.imm) << 8) | (al % in.imm));
    setf(F_ARITH, szp(c.r[EAX] & 0xFF, 1));
    undef(F_OF | F_AF | F_CF);
    return;
}

// D5: aad (BCD adjust)
__attribute__((always_inline)) inline void Exec::aad()
{
    uint32_t al = (c.r[EAX] + ((c.r[EAX] >> 8) & 0xFF) * in.imm) & 0xFF;
    set(2, EAX, al);
    setf(F_ARITH, szp(al, 1));
    undef(F_OF | F_AF | F_CF);
    return;
}

// 69 / 6B: imul reg, r/m, imm (signed, 32-bit result; CF = OF = the product did not fit)
__attribute__((always_inline)) inline void Exec::imul_imm(unsigned o, unsigned sz)
{
        uint32_t v = rm_rd(sz);
        if (faulted()) return;
        uint32_t imm = o == 0x6B ? sext(in.imm, 1) : in.imm;
        int64_t p = (int64_t)(int32_t)sext(v, sz) * (int64_t)(int32_t)sext(imm, sz);
        uint32_t lo = (uint32_t)p & size_mask(sz);
        set(sz, in.reg, lo);
        bool ovf = (int64_t)(int32_t)sext(lo, sz) != p;
        setf(F_CF | F_OF | F_SF | F_ZF | F_AF | F_PF, ovf ? F_CF | F_OF : 0);  // SF ZF AF PF undefined: cleared (the JIT does the same)
        undef(F_SF | F_ZF | F_AF | F_PF);
        return;
}

// 80-83: group 1, r/m op imm
__attribute__((always_inline)) inline void Exec::grp1_imm(unsigned o, unsigned sz)
{
        unsigned s = o == 0x81 || o == 0x83 ? sz : 1;
        uint32_t imm = o == 0x83 ? sext(in.imm, 1) : in.imm;
        uint32_t addr = in.mod == 3 ? 0 : ea();
        uint32_t a = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
        if (faulted()) return;
        uint32_t res = alu(in.reg, a, imm, s);
        if (in.reg != 7) { if (in.mod == 3) set(s, in.rm, res); else wr(addr, s, res); }
        return;
}

// 86 / 87: xchg r/m, reg
__attribute__((always_inline)) inline void Exec::xchg_rm(unsigned o, unsigned sz)
{
        unsigned s = o == 0x87 ? sz : 1;
        uint32_t a = rm_rd(s);
        if (faulted()) return;
        uint32_t b = get(s, in.reg);
        rm_wr(s, b);
        if (!faulted()) set(s, in.reg, a);
        return;
}

// C0 / C1 / D0-D3: group 2 shifts and rotates by imm, 1 or CL
__attribute__((always_inline)) inline void Exec::grp2(unsigned o, unsigned sz)
{
        unsigned s = (o & 1) ? sz : 1;
        unsigned cnt = o <= 0xC1 ? in.imm : o <= 0xD1 ? 1 : (c.r[ECX] & 0xFF);
        uint32_t addr = in.mod == 3 ? 0 : ea();
        uint32_t v = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
        if (faulted()) return;
        if ((cnt & 0x1F) == 0) return;
        uint32_t res = shift(in.reg, v, cnt, s);
        if (in.mod == 3) set(s, in.rm, res);
        else wr(addr, s, res);
        return;
}

// C8: enter (nesting level: the outer frame pointers copied)
__attribute__((always_inline)) inline void Exec::enter(unsigned sz)
{
        unsigned level = in.imm2 & 31;
        push(sz, get(sz, EBP));
        uint32_t frame = c.r[ESP];
        if (level) {
            uint32_t bp = c.r[EBP];
            for (unsigned l = 1; l < level; l++) {
                bp -= sz;
                push(sz, rd(c.segbase[SS] + bp, sz));
            }
            push(sz, frame);
        }
        if (faulted()) return;
        set(sz, EBP, frame);
        c.r[ESP] -= in.imm;
        return;
}

// C9: leave
__attribute__((always_inline)) inline void Exec::leave(unsigned sz)
{
        uint32_t sp = c.r[EBP];
        uint32_t v = rd(c.segbase[SS] + sp, sz);
        if (faulted()) return;
        c.r[ESP] = sp + sz;
        set(sz, EBP, v);
        return;
}

// E4 / E5 / EC / ED: in, through the machine's port handler
__attribute__((always_inline)) inline void Exec::port_in(unsigned o, unsigned sz)
{
    unsigned s = (o & 1) ? sz : 1;
    uint16_t port = o < 0xEC ? (uint16_t)in.imm : (uint16_t)c.r[EDX];
    if (!c.io_in) { fault(Fault::UNIMPL); return; }
    set(s, EAX, c.io_in(&c, port, (int)s));
    return;
}

// E6 / E7 / EE / EF: out, through the machine's port handler
__attribute__((always_inline)) inline void Exec::port_out(unsigned o, unsigned sz)
{
    unsigned s = (o & 1) ? sz : 1;
    uint16_t port = o < 0xEE ? (uint16_t)in.imm : (uint16_t)c.r[EDX];
    if (!c.io_out) { fault(Fault::UNIMPL); return; }
    c.io_out(&c, port, (int)s, get(s, EAX));
    return;
}

// FE / FF: group 4 / 5: inc / dec r/m, call / jmp / push r/m (far forms unimplemented)
__attribute__((always_inline)) inline void Exec::grp45(unsigned o, unsigned sz)
{
        unsigned s = o == 0xFE ? 1 : sz;
        if (o == 0xFE && in.reg > 1) { fault(Fault::UD); return; }
        switch (in.reg) {
        case 0: case 1: {
            uint32_t addr = in.mod == 3 ? 0 : ea();
            uint32_t v = in.mod == 3 ? get(s, in.rm) : rd(addr, s);
            if (faulted()) return;
            uint32_t res = incdec(in.reg == 1, v, s);
            if (in.mod == 3) set(s, in.rm, res); else wr(addr, s, res);
            return;
        }
        case 2: { uint32_t t = rm_rd(sz); if (faulted()) return; push(sz, next); if (!faulted()) jump(t); return; }
        case 4: { uint32_t t = rm_rd(sz); if (!faulted()) jump(t); return; }
        case 6: { uint32_t v = rm_rd(sz); if (!faulted()) push(sz, v); return; }
        default: fault(in.reg == 7 ? Fault::UD : Fault::UNIMPL); return;  // far call/jmp
        }
}

void Exec::run()
{
    const unsigned o = in.op;
    const unsigned sz = in.opsize;
    if (o >= 0x100) { group_0f(); return; }
    if (o >= 0xD8 && o <= 0xDF) { x87(); return; }

    // group-1 style ALU block 00-3F
    if (o < 0x40 && (o & 7) < 6) { alu_block(o, sz); return; }
    if (o >= 0x40 && o <= 0x4F) { set(sz, o & 7, incdec(o >= 0x48, get(sz, o & 7), sz)); return; }
    if (o >= 0x50 && o <= 0x57) { push(sz, get(sz, o & 7)); return; }  // push esp pushes the old value
    if (o >= 0x58 && o <= 0x5F) { uint32_t v = pop(sz); if (!faulted()) set(sz, o & 7, v); return; }
    if (o >= 0x70 && o <= 0x7F) { if (cond(o & 15)) jump(next + sext(in.imm, 1)); return; }
    if (o >= 0x91 && o <= 0x97) { uint32_t a = get(sz, EAX); set(sz, EAX, get(sz, o & 7)); set(sz, o & 7, a); return; }
    if (o >= 0xB0 && o <= 0xB7) { set(1, o & 7, in.imm); return; }
    if (o >= 0xB8 && o <= 0xBF) { set(sz, o & 7, in.imm); return; }
    if ((o >= 0xA4 && o <= 0xA7) || (o >= 0xAA && o <= 0xAF)) { string_op(); return; }

    switch (o) {
    case 0x06: case 0x0E: case 0x16: case 0x1E: push(sz, c.sel[o >> 3]); return;
    case 0x07: case 0x17: case 0x1F: { uint32_t v = pop(sz); if (!faulted()) c.sel[o >> 3] = (uint16_t)v; return; }
    case 0x27: case 0x2F: daa_das(o); return;
    case 0x37: case 0x3F: aaa_aas(o); return;
    case 0x60: {  // pusha
        uint32_t t = c.r[ESP];
        for (unsigned n = 0; n < 8; n++) push(sz, n == ESP ? t : get(sz, n));
        return;
    }
    case 0x61: {  // popa
        for (int n = 7; n >= 0; n--) {
            uint32_t v = pop(sz);
            if (n != ESP) set(sz, (unsigned)n, v);
        }
        return;
    }
    case 0x68: push(sz, in.imm); return;
    case 0x6A: push(sz, sext(in.imm, 1)); return;
    case 0x69: case 0x6B: imul_imm(o, sz); return;
    case 0x80: case 0x81: case 0x82: case 0x83: grp1_imm(o, sz); return;
    case 0x84: case 0x85: {
        unsigned s = o == 0x85 ? sz : 1;
        uint32_t a = rm_rd(s);
        if (!faulted()) alu(4, a, get(s, in.reg), s);
        return;
    }
    case 0x86: case 0x87: xchg_rm(o, sz); return;
    case 0x88: rm_wr(1, get(1, in.reg)); return;
    case 0x89: rm_wr(sz, get(sz, in.reg)); return;
    case 0x8A: { uint32_t v = rm_rd(1); if (!faulted()) set(1, in.reg, v); return; }
    case 0x8B: { uint32_t v = rm_rd(sz); if (!faulted()) set(sz, in.reg, v); return; }
    case 0x8C:
        if (in.reg > 5) { fault(Fault::UD); return; }
        if (in.mod == 3) set(sz, in.rm, c.sel[in.reg]);
        else wr(ea(), 2, c.sel[in.reg]);
        return;
    case 0x8D:
        if (in.mod == 3) { fault(Fault::UD); return; }
        set(sz, in.reg, offset());
        return;
    case 0x8E: {
        if (in.reg > 5 || in.reg == CS) { fault(Fault::UD); return; }
        uint32_t v = rm_rd(2);
        if (!faulted()) c.sel[in.reg] = (uint16_t)v;  // descriptor loads (segment bases) come with the kernel HLE
        return;
    }
    case 0x8F: {  // pop r/m: address computed after ESP is incremented
        if (in.reg != 0) { fault(Fault::UD); return; }
        uint32_t v = pop(sz);
        if (faulted()) return;
        rm_wr(sz, v);
        return;
    }
    case 0x90: return;  // nop / pause
    case 0x98:
        if (sz == 2) set(2, EAX, sext(c.r[EAX] & 0xFF, 1));
        else c.r[EAX] = sext(c.r[EAX] & 0xFFFF, 2);
        return;
    case 0x99:
        if (sz == 2) set(2, EDX, (c.r[EAX] & 0x8000) ? 0xFFFF : 0);
        else c.r[EDX] = (c.r[EAX] & 0x80000000u) ? 0xFFFFFFFFu : 0;
        return;
    case 0x9B: return;  // fwait
    case 0x9C: push(sz, c.eflags & 0x00FCFFFFu); return;
    case 0x9D: {
        uint32_t v = pop(sz);
        if (faulted()) return;
        uint32_t mask = sz == 2 ? (F_POPF_MASK & 0xFFFF) : F_POPF_MASK;
        c.eflags = (c.eflags & ~mask) | (v & mask) | 2;
        return;
    }
    case 0x9E: setf(F_CF | F_PF | F_AF | F_ZF | F_SF, (c.r[EAX] >> 8) & 0xFF); return;
    case 0x9F: set(1, 4, (c.eflags & 0xD5) | 2); return;  // AH
    case 0xA0: case 0xA1: case 0xA2: case 0xA3: {
        unsigned s = (o & 1) ? sz : 1;
        uint32_t addr = c.segbase[in.seg != SEG_NONE ? in.seg : DS] + in.imm;
        if (o < 0xA2) { uint32_t v = rd(addr, s); if (!faulted()) set(s, EAX, v); }
        else wr(addr, s, get(s, EAX));
        return;
    }
    case 0xA8: alu(4, c.r[EAX], in.imm, 1); return;
    case 0xA9: alu(4, c.r[EAX], in.imm, sz); return;
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: grp2(o, sz); return;
    case 0xC2: case 0xC3: {
        uint32_t t = pop(sz);
        if (faulted()) return;
        if (o == 0xC2) c.r[ESP] += in.imm;
        jump(t);
        return;
    }
    case 0xC4: case 0xC5: {  // les / lds
        if (in.mod == 3) { fault(Fault::UD); return; }
        uint32_t a = ea();
        uint32_t off = rd(a, sz), sel = rd(a + sz, 2);
        if (faulted()) return;
        set(sz, in.reg, off);
        c.sel[o == 0xC4 ? ES : DS] = (uint16_t)sel;
        return;
    }
    case 0xC6: if (in.reg) { fault(Fault::UD); return; } rm_wr(1, in.imm); return;
    case 0xC7: if (in.reg) { fault(Fault::UD); return; } rm_wr(sz, in.imm); return;
    case 0xC8: enter(sz); return;
    case 0xC9: leave(sz); return;
    case 0xCC: fault(Fault::BP); return;
    case 0xCD: c.int_no = (uint8_t)in.imm; fault(Fault::INT); return;
    case 0xCE: if (flag(F_OF)) { c.int_no = 4; fault(Fault::INT); } return;
    case 0xD4: aam(); return;
    case 0xD5: aad(); return;
    case 0xD6: set(1, EAX, flag(F_CF) ? 0xFF : 0); return;  // salc
    case 0xD7: {  // xlat
        uint32_t off = (in.adsize == 2 ? c.r[EBX] & 0xFFFF : c.r[EBX]) + (c.r[EAX] & 0xFF);
        if (in.adsize == 2) off &= 0xFFFF;
        uint32_t v = rd(c.segbase[in.seg != SEG_NONE ? in.seg : DS] + off, 1);
        if (!faulted()) set(1, EAX, v);
        return;
    }
    case 0xE0: case 0xE1: case 0xE2: {  // loopne / loope / loop
        uint32_t cnt = in.adsize == 2 ? ((c.r[ECX] - 1) & 0xFFFF) : c.r[ECX] - 1;
        if (in.adsize == 2) set(2, ECX, cnt); else c.r[ECX] = cnt;
        bool take = cnt != 0 && (o == 0xE2 || (o == 0xE1 ? flag(F_ZF) : !flag(F_ZF)));
        if (take) jump(next + sext(in.imm, 1));
        return;
    }
    case 0xE3: if ((in.adsize == 2 ? c.r[ECX] & 0xFFFF : c.r[ECX]) == 0) jump(next + sext(in.imm, 1)); return;
    case 0xE4: case 0xE5: case 0xEC: case 0xED: port_in(o, sz); return;
    case 0xE6: case 0xE7: case 0xEE: case 0xEF: port_out(o, sz); return;
    case 0xE8: push(sz, next); if (!faulted()) jump(next + in.imm); return;
    case 0xE9: jump(next + in.imm); return;
    case 0xEB: jump(next + sext(in.imm, 1)); return;
    case 0xF4: fault(Fault::HLT); return;
    case 0xF5: c.eflags ^= F_CF; return;
    case 0xF6: grp3(1); return;
    case 0xF7: grp3(sz); return;
    case 0xF8: c.eflags &= ~F_CF; return;
    case 0xF9: c.eflags |= F_CF; return;
    case 0xFA: c.eflags &= ~F_IF; return;  // Xbox code runs in ring 0
    case 0xFB: c.eflags |= F_IF; return;
    case 0xFC: c.eflags &= ~F_DF; return;
    case 0xFD: c.eflags |= F_DF; return;
    case 0xFE: case 0xFF: grp45(o, sz); return;
    }
    fault(Fault::UNIMPL);  // x87 (D8-DF), far transfers, iret, bound, arpl, ins/outs: later
}


}  // namespace detail

using detail::Exec;


void exec(Cpu &c, const Insn &in)
{
    c.fault = Fault::None;
    c.undef_flags = 0;
    c.undef_regs = 0;
    c.undef_mem = false;
    c.undef_fsw = 0;
    c.approx_st = 0;
    c.undef_st = 0;
    c.approx_xmm = 0;
    Exec e(c, in);
    e.run();
    if (c.fault != Fault::None) {
        e.restore_snap();
        return;
    }
    c.eip = e.next;
    c.tsc++;
}

void step(Cpu &c)
{
    uint8_t buf[15];
    size_t n = 0;
    if (const uint8_t *h = c.mem->translate(c.eip, 15)) {  // usual case: all 15 bytes in one region
        memcpy(buf, h, 15);
        n = 15;
    } else {
        while (n < 15) {
            const uint8_t *h1 = c.mem->translate(c.eip + (uint32_t)n, 1);
            if (!h1) break;
            buf[n++] = *h1;
        }
    }
    Insn in;
    DecodeResult r = decode(buf, n, in);
    if (r != DecodeResult::OK) {
        c.undef_flags = 0;
        c.undef_regs = 0;
        c.undef_mem = false;
        c.fault = r == DecodeResult::NEED_MORE ? Fault::PF : Fault::UD;
        c.fault_addr = c.eip + (uint32_t)n;
        return;
    }
    exec(c, in);
}

}  // namespace x86
