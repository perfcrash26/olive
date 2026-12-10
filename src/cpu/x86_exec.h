// Internal: the interpreter execution context shared by the integer, x87 and SSE parts. Not a public API.
#pragma once
#include "cpu/x86_interp.h"

namespace x86 {
namespace detail {


struct Snap {
    uint32_t r[8], eflags;
    uint16_t sel[6];
};

static inline uint32_t size_mask(unsigned size) { return size == 4 ? 0xFFFFFFFFu : (1u << (size * 8)) - 1; }
static inline uint32_t sign_bit(unsigned size) { return 1u << (size * 8 - 1); }
static inline uint32_t sext(uint32_t v, unsigned size)
{
    return size == 1 ? (uint32_t)(int32_t)(int8_t)v : size == 2 ? (uint32_t)(int32_t)(int16_t)v : v;
}
static inline bool parity8(uint32_t v) { v = (v ^ (v >> 4)) & 0xF; return !((0x6996u >> v) & 1); }  // PF (no libgcc call)

struct Exec {
    Cpu &c;
    const Insn &in;
    uint32_t next;
    Snap snap;

    Exec(Cpu &cpu, const Insn &insn) : c(cpu), in(insn), next(cpu.eip + insn.len) { take_snap(); }

    void take_snap()
    {
        memcpy(snap.r, c.r, sizeof snap.r);
        snap.eflags = c.eflags;
        memcpy(snap.sel, c.sel, sizeof snap.sel);
    }
    void restore_snap()
    {
        memcpy(c.r, snap.r, sizeof snap.r);
        c.eflags = snap.eflags;
        memcpy(c.sel, snap.sel, sizeof snap.sel);
    }

    bool faulted() const { return c.fault != Fault::None; }
    void fault(Fault f) { if (!faulted()) c.fault = f; }

    // ---- registers
    uint32_t get(unsigned size, unsigned n) const
    {
        if (size == 4) return c.r[n];
        if (size == 2) return c.r[n] & 0xFFFF;
        return n < 4 ? c.r[n] & 0xFF : (c.r[n - 4] >> 8) & 0xFF;
    }
    void set(unsigned size, unsigned n, uint32_t v)
    {
        if (size == 4) c.r[n] = v;
        else if (size == 2) c.r[n] = (c.r[n] & 0xFFFF0000u) | (v & 0xFFFF);
        else if (n < 4) c.r[n] = (c.r[n] & 0xFFFFFF00u) | (v & 0xFF);
        else c.r[n - 4] = (c.r[n - 4] & 0xFFFF00FFu) | ((v & 0xFF) << 8);
    }

    // ---- memory
    uint32_t rd(uint32_t a, unsigned n)
    {
        if (faulted()) return 0;
        const uint8_t *h = c.mem->translate(a, n);
        if (!h) {
            if (const Memory::Mmio *m = c.mem->find_mmio(a)) return m->read(m->ctx, a, n);
            c.fault = Fault::PF;
            c.fault_addr = a;
            return 0;
        }
        return n == 1 ? h[0] : n == 2 ? ld16(h) : ld32(h);
    }
    void wr(uint32_t a, unsigned n, uint32_t v)
    {
        if (faulted()) return;
        uint8_t *h = c.mem->translate(a, n);
        if (!h) {
            if (const Memory::Mmio *m = c.mem->find_mmio(a)) { m->write(m->ctx, a, n, v); return; }
            c.fault = Fault::PF;
            c.fault_addr = a;
            return;
        }
        if (c.mem->code_pages) c.mem->note_write(h, n);  // before the store: the harness's write log keeps the old bytes
        if (n == 1) h[0] = (uint8_t)v;
        else if (n == 2) st16(h, (uint16_t)v);
        else st32(h, v);
    }

    // ---- effective address
    uint32_t offset() const
    {
        uint32_t o = (uint32_t)in.disp;
        if (in.base >= 0) o += in.adsize == 2 ? (c.r[in.base] & 0xFFFF) : c.r[in.base];
        if (in.index >= 0) o += (in.adsize == 2 ? (c.r[in.index] & 0xFFFF) : c.r[in.index]) * in.scale;
        return in.adsize == 2 ? (o & 0xFFFF) : o;
    }
    unsigned data_seg() const { return in.seg != SEG_NONE ? in.seg : in.ss_default ? SS : DS; }
    uint32_t ea() const { return c.segbase[data_seg()] + offset(); }

    uint32_t rm_rd(unsigned size) { return in.mod == 3 ? get(size, in.rm) : rd(ea(), size); }
    void rm_wr(unsigned size, uint32_t v)
    {
        if (in.mod == 3) set(size, in.rm, v);
        else wr(ea(), size, v);
    }

    // ---- stack (32-bit stack segment on Xbox)
    void push(unsigned size, uint32_t v)
    {
        uint32_t sp = c.r[ESP] - size;
        wr(c.segbase[SS] + sp, size, v);
        if (!faulted()) c.r[ESP] = sp;
    }
    uint32_t pop(unsigned size)
    {
        uint32_t v = rd(c.segbase[SS] + c.r[ESP], size);
        if (!faulted()) c.r[ESP] += size;
        return v;
    }

    // ---- flags
    bool flag(uint32_t f) const { return (c.eflags & f) != 0; }
    void setf(uint32_t mask, uint32_t val) { c.eflags = (c.eflags & ~mask) | (val & mask); }
    void undef(uint32_t mask) { c.undef_flags |= mask; }
    uint32_t szp(uint32_t res, unsigned size) const
    {
        res &= size_mask(size);
        return (res == 0 ? F_ZF : 0) | ((res & sign_bit(size)) ? F_SF : 0) | (parity8(res) ? F_PF : 0);
    }

    bool cond(unsigned cc) const
    {
        bool r;
        switch (cc >> 1) {
        case 0: r = flag(F_OF); break;
        case 1: r = flag(F_CF); break;
        case 2: r = flag(F_ZF); break;
        case 3: r = flag(F_CF) || flag(F_ZF); break;
        case 4: r = flag(F_SF); break;
        case 5: r = flag(F_PF); break;
        case 6: r = flag(F_SF) != flag(F_OF); break;
        default: r = flag(F_ZF) || (flag(F_SF) != flag(F_OF)); break;
        }
        return (cc & 1) ? !r : r;
    }

    // ALU group 1: 0 add 1 or 2 adc 3 sbb 4 and 5 sub 6 xor 7 cmp. Returns the result (cmp: unchanged a).
    uint32_t alu(unsigned op, uint32_t a, uint32_t b, unsigned size)
    {
        const uint32_t m = size_mask(size), sb = sign_bit(size);
        a &= m;
        b &= m;
        uint32_t res, f;
        switch (op) {
        case 0: case 2: {
            uint32_t cin = op == 2 && flag(F_CF);
            uint64_t r = (uint64_t)a + b + cin;
            res = (uint32_t)r & m;
            f = ((r >> (size * 8)) & 1 ? F_CF : 0) | (((a ^ res) & (b ^ res) & sb) ? F_OF : 0) |
                ((a ^ b ^ res) & 0x10 ? F_AF : 0);
            break;
        }
        case 3: case 5: case 7: {
            uint32_t cin = op == 3 && flag(F_CF);
            res = (a - b - cin) & m;
            f = ((uint64_t)a < (uint64_t)b + cin ? F_CF : 0) | (((a ^ b) & (a ^ res) & sb) ? F_OF : 0) |
                ((a ^ b ^ res) & 0x10 ? F_AF : 0);
            break;
        }
        default:
            res = (op == 1 ? a | b : op == 4 ? a & b : a ^ b);
            f = 0;
            undef(F_AF);
            break;
        }
        setf(F_ARITH, f | szp(res, size));
        return op == 7 ? a : res;
    }

    uint32_t incdec(bool dec, uint32_t a, unsigned size)
    {
        const uint32_t m = size_mask(size), sb = sign_bit(size);
        a &= m;
        uint32_t res = (dec ? a - 1 : a + 1) & m;
        // OF: inc overflows into the sign bit (res == 0x80..), dec underflows out of it (a == 0x80..)
        uint32_t f = ((a ^ res) & 0x10 ? F_AF : 0) | ((dec ? a : res) == sb ? F_OF : 0);
        setf(F_ARITH & ~F_CF, f | szp(res, size));
        return res;
    }

    // group 2 shifts/rotates: 0 rol 1 ror 2 rcl 3 rcr 4 shl 5 shr 6 sal(=shl) 7 sar
    uint32_t shift(unsigned op, uint32_t v, unsigned count, unsigned size)
    {
        const unsigned bits = size * 8;
        const uint32_t m = size_mask(size);
        v &= m;
        unsigned cnt = count & 0x1F;
        if (cnt == 0) return v;
        uint32_t res = v;
        bool cf = flag(F_CF), of = flag(F_OF);
        switch (op) {
        case 0: {
            unsigned n = cnt % bits;
            res = n ? ((v << n) | (v >> (bits - n))) & m : v;
            cf = res & 1;
            of = ((res >> (bits - 1)) & 1) ^ cf;
            break;
        }
        case 1: {
            unsigned n = cnt % bits;
            res = n ? ((v >> n) | (v << (bits - n))) & m : v;
            cf = (res >> (bits - 1)) & 1;
            of = ((res >> (bits - 1)) ^ (res >> (bits - 2))) & 1;
            break;
        }
        case 2: case 3: {
            unsigned n = cnt % (bits + 1);
            if (op == 3) of = ((v >> (bits - 1)) & 1) ^ cf;
            if (n) {
                const uint64_t mm = (1ull << (bits + 1)) - 1;
                uint64_t t = ((uint64_t)cf << bits) | v;
                t = op == 2 ? ((t << n) | (t >> (bits + 1 - n))) & mm : ((t >> n) | (t << (bits + 1 - n))) & mm;
                res = (uint32_t)t & m;
                cf = (t >> bits) & 1;
            }
            if (op == 2) of = ((res >> (bits - 1)) & 1) ^ cf;
            setf(F_CF | F_OF, (cf ? F_CF : 0) | (of ? F_OF : 0));
            if (cnt != 1) undef(F_OF);
            return res;
        }
        case 4: case 6:
            res = (v << cnt) & m;
            cf = cnt <= bits ? (v >> (bits - cnt)) & 1 : 0;
            of = ((res >> (bits - 1)) & 1) ^ cf;
            break;
        case 5:
            res = v >> cnt;
            cf = (v >> (cnt - 1)) & 1;
            of = (v >> (bits - 1)) & 1;
            break;
        case 7: {
            int32_t sv = (int32_t)sext(v, size);
            res = (uint32_t)(sv >> cnt) & m;
            cf = (sv >> (cnt - 1)) & 1;
            of = false;
            break;
        }
        }
        if (op < 2) {
            setf(F_CF | F_OF, (cf ? F_CF : 0) | (of ? F_OF : 0));
        } else {
            setf(F_ARITH, (cf ? F_CF : 0) | (of ? F_OF : 0) | szp(res, size));
            undef(F_AF);
            if (cnt >= bits) undef(F_CF);
        }
        if (cnt != 1) undef(F_OF);
        return res;
    }

    uint32_t shld(bool right, uint32_t dst, uint32_t src, unsigned count, unsigned size, bool &changed)
    {
        const unsigned bits = size * 8;
        const uint32_t m = size_mask(size);
        unsigned cnt = count & 0x1F;
        changed = cnt != 0;
        if (!cnt) return dst;
        dst &= m;
        src &= m;
        uint32_t res;
        bool cf;
        if (cnt > bits) {  // 16-bit with count 17..31: undefined
            c.undef_flags |= F_ARITH;
            res = dst;
            cf = false;
            undef_dest = true;
        } else if (!right) {
            uint64_t t = (((uint64_t)dst << bits) | src) << cnt;
            res = (uint32_t)(t >> bits) & m;
            cf = (dst >> (bits - cnt)) & 1;
        } else {
            uint64_t t = (((uint64_t)src << bits) | dst) >> cnt;
            res = (uint32_t)t & m;
            cf = (dst >> (cnt - 1)) & 1;
        }
        bool of = ((res ^ dst) >> (bits - 1)) & 1;
        setf(F_ARITH, (cf ? F_CF : 0) | (of ? F_OF : 0) | szp(res, size));
        undef(F_AF);
        if (cnt != 1) undef(F_OF);
        return res;
    }
    bool undef_dest = false;

    void jump(uint32_t target) { next = in.opsize == 2 ? (target & 0xFFFF) : target; }

    void run();
    // run's longer opcode groups (x86_interp.cpp, always inlined into run)
    void alu_block(unsigned o, unsigned sz);
    void daa_das(unsigned o);
    void aaa_aas(unsigned o);
    void aam();
    void aad();
    void imul_imm(unsigned o, unsigned sz);
    void grp1_imm(unsigned o, unsigned sz);
    void xchg_rm(unsigned o, unsigned sz);
    void grp2(unsigned o, unsigned sz);
    void enter(unsigned sz);
    void leave(unsigned sz);
    void port_in(unsigned o, unsigned sz);
    void port_out(unsigned o, unsigned sz);
    void grp45(unsigned o, unsigned sz);
    void string_op();
    void grp3(unsigned size);
    void group_0f();
    void x87();      // D8-DF (x86_x87.cpp)
    void simd();     // MMX / SSE1 (x86_sse.cpp)
};

}  // namespace detail
}  // namespace x86
