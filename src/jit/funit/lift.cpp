// x86 -> tier-2 IR, state form (lift.h, ir.h). The guest's flat DS / SS are assumed (as tier 1 does): a segment base
// is added only for an explicit override. Blocks: the function's basic blocks, also cut after calls (the return site
// is a block its Call continues at); a branch out of the unit goes to a small Exit block.
#include "jit/funit/lift.h"

#include "cpu/x86_cpu.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_lazyflags.h"
#include "jit/x86_facts.h"

#include <map>
#include <utility>

namespace x86 {
namespace funit {

namespace {

using jit::LF_ADD;
using jit::LF_DEC;
using jit::LF_INC;
using jit::LF_LOGIC;
using jit::LF_SAR;
using jit::LF_SHL;
using jit::LF_SHR;
using jit::LF_SUB;
using jit::LF_ADC;
using jit::LF_SBB;
using jit::LF_SHLD;
using jit::LF_SHRD;

unsigned log2size(unsigned size) { return size == 1 ? 0 : size == 2 ? 1 : 2; }

uint32_t sext_imm(const Insn &in)  // the immediate sign-extended from its encoded size
{
    if (in.imm_size == 1) return (uint32_t)(int32_t)(int8_t)in.imm;
    if (in.imm_size == 2) return (uint32_t)(int32_t)(int16_t)in.imm;
    return in.imm;
}

uint32_t size_mask(unsigned size) { return size == 4 ? 0xFFFFFFFFu : (1u << (size * 8)) - 1; }

struct Lifter {
    IrFunc &f;
    const Function &fn;
    IrBlock *blk = nullptr;
    uint32_t eip = 0, next = 0;  // the instruction being lifted

    Lifter(IrFunc &ff, const Function &fnn) : f(ff), fn(fnn) {}

    // ---- emitting
    Val emit(Op op, uint32_t aux = 0, Val a = 0, Val b = 0, Val c = 0, uint32_t imm = 0, Val d = 0)
    {
        Inst i;
        i.op = op, i.ty = result_type(op, aux), i.aux = aux, i.a = a, i.b = b, i.c = c, i.d = d, i.imm = imm;
        const Val v = f.add(i);
        blk->body.push_back(v);
        return v;
    }
    Val k(uint32_t x) { return emit(Op::Const, 0, 0, 0, 0, x); }
    Val bin(Op op, Val a, Val b) { return emit(op, 0, a, b); }
    Val un(Op op, Val a) { return emit(op, 0, a); }
    void flags(uint32_t lf, unsigned size, Val a, Val b, Val r)
    {
        const Val prev = emit(Op::Get, L_FLAGS);
        emit(Op::Put, L_FLAGS, emit(Op::Flags, lf << 2 | log2size(size), a, b, r, 0, prev));
    }
    Val cond(unsigned cc) { return emit(Op::Cond, cc, emit(Op::Get, L_FLAGS)); }
    uint32_t cls = M_ANY;  // the memory class of the instruction being lifted
    Val ld(unsigned size, Val a, uint32_t c) { return emit(Op::Load, size | c << 8, a); }
    void st(unsigned size, Val a, Val v, uint32_t c) { emit(Op::Store, size | c << 8, a, v); }

    // ---- guest registers by size: 1 = AL CL DL BL AH CH DH BH, 2 = AX.., 4 = EAX..
    Val reg(unsigned n) { return emit(Op::Get, L_GPR + n); }
    void set(unsigned n, Val v) { emit(Op::Put, L_GPR + n, v); }
    Val get_r(unsigned n, unsigned size)
    {
        if (size == 4) return reg(n);
        if (size == 2) return un(Op::Zx16, reg(n));
        if (n < 4) return un(Op::Zx8, reg(n));
        return un(Op::Zx8, bin(Op::Shr, reg(n - 4), k(8)));
    }
    void set_r(unsigned n, unsigned size, Val v)
    {
        if (size == 4) set(n, v);
        else if (size == 2) set(n, bin(Op::Or, bin(Op::And, reg(n), k(0xFFFF0000u)), un(Op::Zx16, v)));
        else if (n < 4) set(n, bin(Op::Or, bin(Op::And, reg(n), k(0xFFFFFF00u)), un(Op::Zx8, v)));
        else set(n - 4, bin(Op::Or, bin(Op::And, reg(n - 4), k(0xFFFF00FFu)), bin(Op::Shl, un(Op::Zx8, v), k(8))));
    }

    // ---- memory operands (32-bit addressing)
    Val seg_add(const Insn &in, Val a) { return in.seg != SEG_NONE ? bin(Op::Add, a, emit(Op::SegBase, in.seg)) : a; }
    Val offset(const Insn &in)  // the effective address without a segment base (lea)
    {
        Val a = 0;
        if (in.base >= 0) a = reg((unsigned)in.base);
        if (in.index >= 0) {
            Val ix = reg((unsigned)in.index);
            if (in.scale > 1) ix = bin(Op::Shl, ix, k(in.scale == 2 ? 1 : in.scale == 4 ? 2 : 3));
            a = a ? bin(Op::Add, a, ix) : ix;
        }
        if (in.disp || !a) {
            const Val d = k((uint32_t)in.disp);
            a = a ? bin(Op::Add, a, d) : d;
        }
        return a;
    }
    Val addr(const Insn &in) { return seg_add(in, offset(in)); }
    // the r/m operand; ea: its address when it is memory (for the write-back of a read-modify-write)
    Val get_rm(const Insn &in, unsigned size, Val &ea)
    {
        if (in.mod == 3) return ea = 0, get_r(in.rm, size);
        ea = addr(in);
        return ld(size, ea, cls);
    }
    void set_rm(const Insn &in, unsigned size, Val v, Val ea)
    {
        if (in.mod == 3) set_r(in.rm, size, v);
        else st(size, ea, v, cls);
    }

    // ---- stack
    void push(unsigned size, Val v)
    {
        const Val sp = bin(Op::Sub, reg(ESP), k(size));
        st(size, sp, v, M_STACK);
        set(ESP, sp);
    }
    Val pop(unsigned size)
    {
        const Val sp = reg(ESP);
        const Val v = ld(size, sp, M_STACK);
        set(ESP, bin(Op::Add, sp, k(size)));
        return v;
    }

    // ---- ALU group (0 add, 1 or, 2 adc, 3 sbb, 4 and, 5 sub, 6 xor, 7 cmp): the result (0 for cmp); false = not lifted
    bool alu(unsigned idx, Val a, Val b, unsigned size, Val &r)
    {
        switch (idx) {
        case 0: r = bin(Op::Add, a, b); flags(LF_ADD, size, a, b, r); return true;
        case 5: r = bin(Op::Sub, a, b); flags(LF_SUB, size, a, b, r); return true;
        case 7: { const Val d = bin(Op::Sub, a, b); flags(LF_SUB, size, a, b, d); r = 0; return true; }
        case 1: r = bin(Op::Or, a, b); flags(LF_LOGIC, size, a, b, r); return true;
        case 4: r = bin(Op::And, a, b); flags(LF_LOGIC, size, a, b, r); return true;
        case 6: r = bin(Op::Xor, a, b); flags(LF_LOGIC, size, a, b, r); return true;
        case 2: r = adc(false, a, b, size); return true;
        case 3: r = adc(true, a, b, size); return true;
        default: return false;
        }
    }

    const Insn *cur = nullptr;  // the instruction being lifted
    void interp()
    {
        emit(Op::Interp, eip, 0, 0, 0, (cur->op & 0x3FF) << 3 | (cur->reg & 7));
        f.interp_insns++;
        tguard = true;  // TOP may have changed (x87, MMX, fxrstor ...): the next x87 stack access checks it
        if (cur->op >= 0xD8 && cur->op <= 0xDF) td += x87_stack_effect(*cur);
    }

    // ---- x87: ST(i) is slot (td + i) & 7 relative to the unit entry's TOP; td is the lift's guess of TOP here, checked
    // by a guard at the block's first x87 stack access (and after anything that may move TOP)
    int td = 0;
    bool tguard = true;
    std::map<uint32_t, int> top_in;  // guessed TOP at block starts
    static int x87_stack_effect(const Insn &in);
    bool mmx(const Insn &in);
    // the first x87 instruction from a (before end) touches the register stack without pushing first
    static bool first_x87_reads_st0(uint32_t a, uint32_t end, const CodeBytes &code)
    {
        while (a < end) {
            Insn in;
            const uint8_t *p = nullptr;
            size_t n = 0;
            static const uint32_t sizes[] = {15, 8, 4, 2, 1};
            for (uint32_t s : sizes)
                if ((p = code(a, s))) { n = s; break; }
            if (!p || decode(p, n, in) != DecodeResult::OK) return false;
            if (in.op >= 0xD8 && in.op <= 0xDF) {
                const unsigned op = in.op & 7, reg = in.reg;
                if (in.mod != 3 && op == 1 && (reg == 5 || reg == 7)) { a += in.len; continue; }  // fldcw / fnstcw
                if (in.mod != 3 && op == 5 && reg == 7) { a += in.len; continue; }                 // fnstsw m16
                if (in.mod == 3 && op == 7 && reg == 4) { a += in.len; continue; }                 // fnstsw ax
                return x87_stack_effect(in) >= 0;  // not a push (fld*, fild*, fld1 ...)
            }
            if (jit::is_control_flow(in)) return false;
            a += in.len;
        }
        return false;
    }
    bool x87(const Insn &in);
    unsigned slot(int i) const { return (unsigned)(td + i) & 7; }
    void x87_top_guard()
    {
        if (!tguard) return;
        trap_if(bin(Op::Ne, emit(Op::Get, L_X87TOP), k((uint32_t)td & 7)), G_TOP);
        tguard = false;
    }
    void need_full(int i)  // ST(i) full and exactly a double
    {
        const Val empty = bin(Op::And, bin(Op::Shr, emit(Op::Get, L_X87TAG), k(slot(i))), k(1));
        trap_if(bin(Op::Or, empty, bin(Op::Xor, emit(Op::FOk, 0, sti(i)), k(1))), G_FULL);
    }
    void need_push()
    {
        const Val t = emit(Op::Get, L_X87TAG);
        trap_if(bin(Op::Eq, bin(Op::And, bin(Op::Shr, t, k(slot(-1))), k(1)), k(0)), G_TAG);
    }
    void need_cw(uint32_t mask, uint32_t want) { trap_if(bin(Op::Ne, bin(Op::And, emit(Op::Get, L_FCW), k(mask)), k(want)), G_CW); }
    void need_cw_int()  // masked, RC nearest or toward zero (fist)
    {
        const Val x = bin(Op::And, emit(Op::Get, L_FCW), k(0xC3F));
        trap_if(bin(Op::And, bin(Op::Ne, x, k(0x3F)), bin(Op::Ne, x, k(0xC3F))), G_CW);
    }
    void trap_if(Val bad, GuardKind g) { emit(Op::Trap, eip, bad, 0, 0, (cur->op & 0x3FF) << 3 | (cur->reg & 7) | (uint32_t)g << 16); }  // imm: the opcode | kind (statistics)
    Val sti(int i) { return emit(Op::Get, L_X87 + slot(i)); }
    void set_st(int i, Val v)
    {
        emit(Op::Put, L_X87 + slot(i), v);
        emit(Op::Put, L_X87TAG, bin(Op::And, emit(Op::Get, L_X87TAG), k(~(1u << slot(i)) & 0xFF)));
    }
    void push_st(Val v)
    {
        td--;
        set_st(0, v);
        emit(Op::Put, L_X87TOP, k((uint32_t)td & 7));
    }
    void pop_st()
    {
        emit(Op::Put, L_X87TAG, bin(Op::Or, emit(Op::Get, L_X87TAG), k(1u << slot(0))));
        td++;
        emit(Op::Put, L_X87TOP, k((uint32_t)td & 7));
    }
    // the status word (step 6b: a lazy X87S record, ir_interp.h X87Lazy): an op that does not round clears C1; a
    // rounding op leaves its error e and reference ref (PE sticky, C1 = e != 0 and sign(e) != sign(ref)); a compare
    // sets C3 C2 C0 (cc) and clears C1
    void sw_plain() { emit(Op::Put, L_FSW, emit(Op::X87St, 0, emit(Op::Get, L_FSW))); }
    void sw_round(Val e, Val ref) { emit(Op::Put, L_FSW, emit(Op::X87St, 1, emit(Op::Get, L_FSW), e, ref)); }
    void sw_cc(Val cc) { emit(Op::Put, L_FSW, emit(Op::X87St, 2, emit(Op::Get, L_FSW), cc)); }
    Val sw_word() { return emit(Op::X87Mat, 0, emit(Op::Get, L_FSW)); }  // the word itself (I32)
    void x87_ptrs(const Insn &in, Val addr)
    {
        emit(Op::Put, L_FOP, k((in.op & 7) << 8 | in.mod << 6 | in.reg << 3 | in.rm));
        emit(Op::Put, L_FIP, k(eip));
        emit(Op::Put, L_FCS, emit(Op::SegSel, CS));
        if (in.mod != 3) emit(Op::Put, L_FDP, addr), emit(Op::Put, L_FDS, emit(Op::SegSel, in.ss_default ? SS : DS));
    }
    // r = a op b (k: 0 add 1 mul 4 a - b 5 b - a 6 a / b 7 b / a) with its guard; the status word updated (sw_round:
    // the error's reference is r, the dividend for a division: ir_ferr's C1 rule)
    Val farith(unsigned kk, Val a, Val b)
    {
        if (kk == 5 || kk == 7) std::swap(a, b), kk--;
        static const Op ops[8] = {Op::FAdd, Op::FMul, Op::FAdd, Op::FAdd, Op::FSub, Op::FSub, Op::FDiv, Op::FDiv};
        const Val r = bin(ops[kk], a, b);
        trap_if(emit(Op::FBad, kk, a, b, r), G_RESULT);
        sw_round(emit(Op::FErrV, kk, a, b, r), kk == FK_DIV ? a : r);
        return r;
    }
    Val fsw_with_top()  // FNSTSW: the status word with TOP
    {
        const Val top = bin(Op::And, bin(Op::Add, emit(Op::X87Base), k((uint32_t)td)), k(7));
        return bin(Op::Or, bin(Op::And, sw_word(), k(0xC7FF)), bin(Op::Shl, top, k(11)));
    }
    Val sel(Val c, Val a, Val b)  // c ? a : b (I32 or FLAGS)
    {
        const Val v = emit(Op::Select, 0, c, a, b);
        f.insts[v - 1].ty = f.at(a).ty;
        return v;
    }
    Val flags_rec(uint32_t lf, unsigned size, Val a, Val b, Val r, Val prev)
    {
        return emit(Op::Flags, lf << 2 | log2size(size), a, b, r, 0, prev);
    }
    // the flags in mask set to bits (EFLAGS layout), the others as before
    void flags_bits(uint32_t mask, Val bits)
    {
        const Val prev = emit(Op::Get, L_FLAGS);
        emit(Op::Put, L_FLAGS, emit(Op::FlagsBits, mask, bits, 0, 0, 0, prev));
    }
    // adc / sbb: the record kind depends on the carry in
    Val adc(bool sub, Val a, Val b, unsigned size)
    {
        const Val prev = emit(Op::Get, L_FLAGS), cin = emit(Op::Cond, 2, prev);  // cc 2: below (CF)
        const Val r = bin(sub ? Op::Sub : Op::Add, bin(sub ? Op::Sub : Op::Add, a, b), cin);
        const Val with = flags_rec(sub ? LF_SBB : LF_ADC, size, a, b, r, prev);
        const Val without = flags_rec(sub ? LF_SUB : LF_ADD, size, a, b, r, prev);
        emit(Op::Put, L_FLAGS, sel(cin, with, without));
        return r;
    }
    // mul / imul: CF = OF = ovf, SF ZF AF PF cleared (as the interpreter)
    void mul_flags(Val ovf) { flags_bits(F_ARITH, bin(Op::Mul, ovf, k(F_CF | F_OF))); }
    Val shift_val(unsigned reg, Val a, Val c, unsigned size)  // shl / shr / sar (a: zero-extended)
    {
        if (reg == 5) return bin(Op::Shr, a, c);
        if (reg == 7) return bin(Op::Sar, sx(a, size), c);
        return bin(Op::Shl, a, c);
    }
    // rol / ror: CF and OF from the result (EFLAGS layout)
    Val rot_flags(unsigned reg, Val r, unsigned bits)
    {
        const Val top = bin(Op::And, bin(Op::Shr, r, k(bits - 1)), k(1));
        if (reg == 0) {  // rol: CF = bit 0, OF = top ^ CF
            const Val cf = bin(Op::And, r, k(1));
            return bin(Op::Or, cf, bin(Op::Shl, bin(Op::Xor, top, cf), k(11)));
        }
        const Val next = bin(Op::And, bin(Op::Shr, r, k(bits - 2)), k(1));  // ror: CF = top, OF = top ^ next
        return bin(Op::Or, top, bin(Op::Shl, bin(Op::Xor, top, next), k(11)));
    }
    Val mask(Val v, unsigned size) { return size == 4 ? v : un(size == 2 ? Op::Zx16 : Op::Zx8, v); }
    Val sx(Val v, unsigned size) { return size == 4 ? v : un(size == 2 ? Op::Sx16 : Op::Sx8, v); }

    // one instruction; true when it ended the block (blk->end set)
    bool insn(const Insn &in);
    bool interp_insn(const Insn &in);
    bool lift_block(const Block &b, const CodeBytes &code);
    void resolve();
    void branch_to(uint32_t target, End kind_inside)
    {
        blk->term.end = kind_inside, to_t = target;  // resolved (block or Exit block) once all blocks exist
    }
    uint32_t to_t = 0, to_f = 0;  // the block's successor addresses (resolve())
    std::vector<std::pair<uint32_t, uint32_t>> to;  // per block: (to_t, to_f)
    bool in_function(uint32_t a) const
    {
        for (const Block &b : fn.blocks)
            if (b.start == a) return true;
        return false;
    }
};

bool Lifter::insn(const Insn &in)
{
    const unsigned o = in.op, sz = in.opsize;
    cur = &in;
    Val ea = 0, r = 0;
    cls = in.seg != SEG_NONE ? M_SEG : (in.base == ESP || in.base == EBP) ? M_STACK : M_ANY;
    if (in.adsize != 4) return interp_insn(in);  // (67: a control transfer too)

    // ALU r/m, reg / reg, r/m / acc, imm: 00..3D
    if (o < 0x40 && (o & 7) < 6) {
        const unsigned idx = o >> 3, form = o & 7, size = (form & 1) ? sz : 1;
        if (form < 2) {  // r/m, reg
            const Val a = get_rm(in, size, ea), b = get_r(in.reg, size);
            alu(idx, a, b, size, r);
            if (r) set_rm(in, size, r, ea);
        } else if (form < 4) {  // reg, r/m
            const Val b = get_rm(in, size, ea), a = get_r(in.reg, size);
            alu(idx, a, b, size, r);
            if (r) set_r(in.reg, size, r);
        } else {  // AL / eAX, imm
            const Val a = get_r(EAX, size), b = k(sext_imm(in) & size_mask(size));
            alu(idx, a, b, size, r);
            if (r) set_r(EAX, size, r);
        }
        return false;
    }
    switch (o) {
    case 0x80: case 0x81: case 0x82: case 0x83: {
        const unsigned size = (o == 0x81 || o == 0x83) ? sz : 1;
        const Val a = get_rm(in, size, ea), b = k(sext_imm(in) & size_mask(size));
        alu(in.reg, a, b, size, r);
        if (r) set_rm(in, size, r, ea);
        return false;
    }
    case 0x84: case 0x85: {  // test r/m, reg
        const unsigned size = o == 0x85 ? sz : 1;
        const Val a = get_rm(in, size, ea), b = get_r(in.reg, size);
        flags(LF_LOGIC, size, a, b, bin(Op::And, a, b));
        return false;
    }
    case 0xA8: case 0xA9: {
        const unsigned size = o == 0xA9 ? sz : 1;
        const Val a = get_r(EAX, size), b = k(in.imm & size_mask(size));
        flags(LF_LOGIC, size, a, b, bin(Op::And, a, b));
        return false;
    }
    case 0xF6: case 0xF7: {
        const unsigned size = o == 0xF7 ? sz : 1;
        if (in.reg <= 1) {  // test r/m, imm
            const Val a = get_rm(in, size, ea), b = k(in.imm & size_mask(size));
            flags(LF_LOGIC, size, a, b, bin(Op::And, a, b));
        } else if (in.reg == 2) {  // not
            const Val a = get_rm(in, size, ea);
            set_rm(in, size, un(Op::Not, a), ea);
        } else if (in.reg == 3) {  // neg: flags as 0 - a
            const Val a = get_rm(in, size, ea), z = k(0);
            r = un(Op::Neg, a);
            flags(LF_SUB, size, z, a, r);
            set_rm(in, size, r, ea);
        } else if (in.reg <= 5) {  // mul / imul
            const bool sg = in.reg == 5;
            const Val v = get_rm(in, size, ea), a = get_r(EAX, size);
            if (size == 4) {
                const Val lo = bin(Op::Mul, a, v), hi = bin(sg ? Op::MulHS : Op::MulHU, a, v);
                const Val ovf = bin(Op::Ne, hi, sg ? bin(Op::Sar, lo, k(31)) : k(0));
                set(EAX, lo), set(EDX, hi);
                mul_flags(ovf);
            } else {
                const Val p = sg ? bin(Op::Mul, sx(a, size), sx(v, size)) : bin(Op::Mul, a, v);
                const Val ovf = sg ? bin(Op::Ne, sx(p, size), p) : bin(Op::Ne, bin(Op::Shr, p, k(size * 8)), k(0));
                if (size == 1) set_r(EAX, 2, p);
                else set_r(EAX, 2, p), set_r(EDX, 2, bin(Op::Shr, p, k(16)));
                mul_flags(ovf);
            }
        } else if (size == 4) {  // div / idiv: a #DE (or overflow) runs in the interpreter, which faults
            const bool sg = in.reg == 7;
            const Val v = get_rm(in, 4, ea), hi = reg(EDX), lo = reg(EAX);
            trap_if(sg ? emit(Op::DivSBad, 0, hi, lo, v) : bin(Op::LeU, v, hi), G_DIV);
            const Val q = emit(sg ? Op::DivS : Op::DivU, 0, hi, lo, v), rm = emit(sg ? Op::RemS : Op::RemU, 0, hi, lo, v);
            set(EAX, q), set(EDX, rm);  // flags undefined: left as they were
        } else {  // 8 bits: AX / r8 -> AL, AH; 16 bits: DX:AX / r16 -> AX, DX (as 32-bit dividends)
            const bool sg = in.reg == 7;
            const Val v = get_rm(in, size, ea);
            const Val top = size == 1 ? bin(Op::Shr, get_r(EAX, 2), k(8)) : get_r(EDX, 2);  // the dividend's high half
            const Val n = size == 1 ? get_r(EAX, 2) : bin(Op::Or, bin(Op::Shl, get_r(EDX, 2), k(16)), get_r(EAX, 2));
            Val q, rm;
            if (!sg) {
                trap_if(bin(Op::LeU, v, top), G_DIV);  // #DE: v == 0 or the quotient does not fit
                q = emit(Op::DivU, 0, k(0), n, v), rm = emit(Op::RemU, 0, k(0), n, v);
            } else {
                const Val ns = size == 1 ? sx(n, 2) : n, vs = sx(v, size);
                const Val hi = bin(Op::Sar, ns, k(31));
                trap_if(emit(Op::DivSBad, 0, hi, ns, vs), G_DIV);  // v == 0 or the 32-bit divide overflows (0x80000000 / -1)
                q = emit(Op::DivS, 0, hi, ns, vs), rm = emit(Op::RemS, 0, hi, ns, vs);
                trap_if(bin(Op::Ne, sx(q, size), q), G_DIV);  // the quotient does not fit: #DE
            }
            if (size == 1) set_r(EAX, 1, q), set_r(4, 1, rm);  // AL, AH
            else set_r(EAX, 2, q), set_r(EDX, 2, rm);
        }
        return false;
    }
    case 0x40: case 0x41: case 0x42: case 0x43: case 0x44: case 0x45: case 0x46: case 0x47:
    case 0x48: case 0x49: case 0x4A: case 0x4B: case 0x4C: case 0x4D: case 0x4E: case 0x4F: {
        const unsigned n = o & 7;
        const bool dec = o >= 0x48;
        const Val a = get_r(n, sz), one = k(1);
        r = bin(dec ? Op::Sub : Op::Add, a, one);
        flags(dec ? LF_DEC : LF_INC, sz, a, one, r);
        set_r(n, sz, r);
        return false;
    }
    case 0xFE: case 0xFF: {
        const unsigned size = o == 0xFF ? sz : 1;
        if (in.reg <= 1) {  // inc / dec
            const Val a = get_rm(in, size, ea), one = k(1);
            r = bin(in.reg ? Op::Sub : Op::Add, a, one);
            flags(in.reg ? LF_DEC : LF_INC, size, a, one, r);
            set_rm(in, size, r, ea);
            return false;
        }
        if (o == 0xFF && in.reg == 2 && sz == 4) {  // call r/m
            const Val t = get_rm(in, 4, ea);
            push(4, k(next));
            blk->term.end = End::IndirectCall, blk->term.v = t, to_f = next;
            return true;
        }
        if (o == 0xFF && in.reg == 4 && sz == 4) {  // jmp r/m
            blk->term.v = get_rm(in, 4, ea);
            blk->term.end = End::IndirectJump;
            return true;
        }
        if (o == 0xFF && in.reg == 6) {  // push r/m
            const Val v = get_rm(in, sz, ea);
            push(sz, v);
            return false;
        }
        break;
    }
    case 0x88: case 0x89: {
        const unsigned size = o == 0x89 ? sz : 1;
        if (in.mod == 3) set_r(in.rm, size, get_r(in.reg, size));
        else st(size, addr(in), get_r(in.reg, size), cls);
        return false;
    }
    case 0x8A: case 0x8B: {
        const unsigned size = o == 0x8B ? sz : 1;
        set_r(in.reg, size, get_rm(in, size, ea));
        return false;
    }
    case 0x8D:
        if (in.mod == 3) break;
        set_r(in.reg, sz, offset(in));
        return false;
    case 0xC6: case 0xC7: {
        const unsigned size = o == 0xC7 ? sz : 1;
        if (in.reg != 0) break;
        const Val v = k(in.imm & size_mask(size));
        if (in.mod == 3) set_r(in.rm, size, v);
        else st(size, addr(in), v, cls);
        return false;
    }
    case 0xA0: case 0xA1: case 0xA2: case 0xA3: {
        const unsigned size = (o & 1) ? sz : 1;
        Val a = k(in.imm);
        if (in.seg != SEG_NONE) a = bin(Op::Add, a, emit(Op::SegBase, in.seg));
        if (o < 0xA2) set_r(EAX, size, ld(size, a, cls));
        else st(size, a, get_r(EAX, size), cls);
        return false;
    }
    case 0x99:
        if (sz != 4) break;
        set(EDX, bin(Op::Sar, reg(EAX), k(31)));
        return false;
    case 0x98:
        if (sz != 4) break;
        set(EAX, un(Op::Sx16, reg(EAX)));
        return false;
    case 0x1B6: case 0x1B7: case 0x1BE: case 0x1BF: {
        const unsigned ssize = (o & 1) ? 2 : 1;
        Val v = get_rm(in, ssize, ea);
        if (o >= 0x1BE) v = un(ssize == 1 ? Op::Sx8 : Op::Sx16, v);
        set_r(in.reg, sz, v);
        return false;
    }
    case 0xC0: case 0xC1: case 0xD0: case 0xD1: case 0xD2: case 0xD3: {
        const unsigned size = (o & 1) ? sz : 1, bits = size * 8;
        if (in.reg == 2 || in.reg == 3) break;  // rcl / rcr
        if (o >= 0xD2) {  // by CL: a count of 0 changes nothing (flags included)
            if (in.reg <= 1 && size != 4) break;  // 8 / 16-bit rotates by CL: the count is taken mod the width
            const Val a = get_rm(in, size, ea), c = bin(Op::And, get_r(ECX, 1), k(31)), z = bin(Op::Eq, c, k(0));
            const Val prev = emit(Op::Get, L_FLAGS);
            Val nf;
            if (in.reg <= 1) {
                r = bin(in.reg == 0 ? Op::Rol : Op::Ror, a, c);
                nf = emit(Op::FlagsBits, F_CF | F_OF, rot_flags(in.reg, r, 32), 0, 0, 0, prev);
            } else {
                r = shift_val(in.reg, a, c, size);
                nf = flags_rec(in.reg == 5 ? LF_SHR : in.reg == 7 ? LF_SAR : LF_SHL, size, a, c, r, prev);
            }
            emit(Op::Put, L_FLAGS, sel(z, prev, nf));
            set_rm(in, size, sel(z, a, r), ea);  // a memory operand is written either way (as tier 1)
            return false;
        }
        const unsigned cnt = (o <= 0xC1 ? in.imm : 1) & 31;
        if (cnt == 0) { if (in.mod != 3) get_rm(in, size, ea); return false; }  // no change, no flags
        const Val a = get_rm(in, size, ea);
        if (in.reg <= 1) {  // rol / ror by a constant
            const unsigned n = cnt % bits;
            const unsigned l = in.reg == 0 ? n : (bits - n) % bits;  // ror n = rol (bits - n)
            r = n == 0 ? a : mask(bin(Op::Or, bin(Op::Shl, a, k(l)), bin(Op::Shr, a, k(bits - l))), size);
            flags_bits(F_CF | F_OF, rot_flags(in.reg, r, bits));
            set_rm(in, size, r, ea);
            return false;
        }
        const Val c = k(cnt);
        r = shift_val(in.reg, a, c, size);
        flags(in.reg == 5 ? LF_SHR : in.reg == 7 ? LF_SAR : LF_SHL, size, a, c, r);
        set_rm(in, size, r, ea);
        return false;
    }
    case 0xB0: case 0xB1: case 0xB2: case 0xB3: case 0xB4: case 0xB5: case 0xB6: case 0xB7:
        set_r(o & 7, 1, k(in.imm & 0xFF));
        return false;
    case 0xB8: case 0xB9: case 0xBA: case 0xBB: case 0xBC: case 0xBD: case 0xBE: case 0xBF:
        set_r(o & 7, sz, k(in.imm & size_mask(sz)));
        return false;
    case 0x86: case 0x87: {
        const unsigned size = o == 0x87 ? sz : 1;
        const Val a = get_rm(in, size, ea), b = get_r(in.reg, size);
        set_rm(in, size, b, ea);
        set_r(in.reg, size, a);
        return false;
    }
    case 0x90:
        if (in.rep) break;  // pause
        return false;
    case 0x9B:  // fwait: a no-op, as in tier 1 and the interpreter (no unmasked x87 exceptions are raised; item 5)
        return false;
    case 0x91: case 0x92: case 0x93: case 0x94: case 0x95: case 0x96: case 0x97: {
        const unsigned n = o & 7;
        const Val a = get_r(EAX, sz), b = get_r(n, sz);
        set_r(EAX, sz, b);
        set_r(n, sz, a);
        return false;
    }
    case 0x50: case 0x51: case 0x52: case 0x53: case 0x54: case 0x55: case 0x56: case 0x57:
        push(sz, get_r(o & 7, sz));
        return false;
    case 0x58: case 0x59: case 0x5A: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x5F: {
        const Val v = pop(sz);
        set_r(o & 7, sz, v);
        return false;
    }
    case 0x68: case 0x6A:
        push(sz, k(sext_imm(in) & size_mask(sz)));
        return false;
    case 0xC9:  // leave
        if (sz != 4) break;
        set(ESP, reg(EBP));
        set(EBP, pop(4));
        return false;
    case 0xE8:
        if (sz != 4) break;
        push(4, k(next));
        blk->term.end = End::Call, blk->term.target = next + in.imm, to_f = next;
        return true;
    case 0xC3: case 0xC2: {
        if (sz != 4) break;
        const Val sp = reg(ESP);
        blk->term.v = ld(4, sp, M_STACK);
        set(ESP, bin(Op::Add, sp, k(4 + (o == 0xC2 ? (in.imm & 0xFFFF) : 0))));
        blk->term.end = End::Return;
        return true;
    }
    case 0x1B0: case 0x1B1: {  // cmpxchg: flags as cmp acc, dest; equal: dest = src, else acc = dest
        const unsigned size = o == 0x1B1 ? sz : 1;
        const Val d = get_rm(in, size, ea), acc = get_r(EAX, size), sv = get_r(in.reg, size);
        r = bin(Op::Sub, acc, d);
        flags(LF_SUB, size, acc, d, r);
        const Val eq = bin(Op::Eq, acc, d);
        set_rm(in, size, sel(eq, sv, d), ea);  // the destination is written either way (as the CPU does)
        set_r(EAX, size, sel(eq, get_r(EAX, size), d));  // re-read: the destination may be the accumulator itself
        return false;
    }
    case 0x1C7: {  // cmpxchg8b m64: EDX:EAX against m64; equal: m64 = ECX:EBX, ZF = 1; else EDX:EAX = m64, ZF = 0
        if (in.reg != 1 || in.mod == 3) break;
        const Val a = addr(in), a4 = bin(Op::Add, a, k(4));
        const Val lo = ld(4, a, cls), hi = ld(4, a4, cls);  // both loads before any store: a fault leaves nothing done
        const Val eax = reg(EAX), edx = reg(EDX);
        const Val eq = bin(Op::And, bin(Op::Eq, lo, eax), bin(Op::Eq, hi, edx));
        st(4, a, sel(eq, reg(EBX), lo), cls);
        st(4, a4, sel(eq, reg(ECX), hi), cls);
        set(EAX, sel(eq, eax, lo)), set(EDX, sel(eq, edx, hi));
        flags_bits(F_ZF, sel(eq, k(F_ZF), k(0)));
        return false;
    }
    case 0x11F:  // nop r/m (hint): no access
        return false;
    case 0x1C8: case 0x1C9: case 0x1CA: case 0x1CB: case 0x1CC: case 0x1CD: case 0x1CE: case 0x1CF:
        if (sz != 4) break;  // 16-bit: undefined (the interpreter)
        set(o & 7, un(Op::Bswap, reg(o & 7)));
        return false;
    case 0x1C0: case 0x1C1: {  // xadd: dest = dest + src, src = old dest (the destination wins when both are one register)
        const unsigned size = o == 0x1C1 ? sz : 1;
        const Val d = get_rm(in, size, ea), sv = get_r(in.reg, size);
        r = bin(Op::Add, d, sv);
        flags(LF_ADD, size, d, sv, r);
        if (in.mod == 3) set_r(in.reg, size, d), set_rm(in, size, r, ea);
        else set_rm(in, size, r, ea), set_r(in.reg, size, d);
        return false;
    }
    case 0x1A4: case 0x1A5: case 0x1AC: case 0x1AD: {  // shld / shrd r/m32, r32, imm8 / CL
        if (sz != 4) break;  // 16-bit: counts above 16 undefined (the interpreter)
        const bool right = o >= 0x1AC;
        const Val d = get_rm(in, 4, ea), sv = get_r(in.reg, 4);
        auto dbl = [&](Val c, Val c32) {  // c in 1..31
            return right ? bin(Op::Or, bin(Op::Shr, d, c), bin(Op::Shl, sv, c32))
                         : bin(Op::Or, bin(Op::Shl, d, c), bin(Op::Shr, sv, c32));
        };
        const uint32_t kind = right ? LF_SHRD : LF_SHLD;
        if (!(o & 1)) {
            const unsigned cnt = in.imm & 31;
            if (cnt == 0) return false;  // no change, no flags (the destination was read)
            r = dbl(k(cnt), k(32 - cnt));
            flags(kind, 4, d, k(cnt), r);
            set_rm(in, 4, r, ea);
            return false;
        }
        const Val c = bin(Op::And, get_r(ECX, 1), k(31)), z = bin(Op::Eq, c, k(0));
        const Val prev = emit(Op::Get, L_FLAGS);
        r = dbl(c, bin(Op::Sub, k(32), c));
        const Val nf = flags_rec(kind, 4, d, c, r, prev);
        emit(Op::Put, L_FLAGS, sel(z, prev, nf));
        set_rm(in, 4, sel(z, d, r), ea);
        return false;
    }
    case 0xF8: flags_bits(F_CF, k(0)); return false;      // clc
    case 0xF9: flags_bits(F_CF, k(F_CF)); return false;   // stc
    case 0xF5: flags_bits(F_CF, cond(3)); return false;   // cmc: CF = !CF (cc 3, AE: CF clear)
    case 0xFC: emit(Op::Put, L_DF, k(0)); return false;   // cld
    case 0xFD: emit(Op::Put, L_DF, k(1)); return false;   // std
    case 0xE9: case 0xEB:
        if (sz != 4) break;  // 66: the target wraps to 16 bits (the interpreter)
        branch_to(next + sext_imm(in), End::Jump);
        return true;
    default:
        break;
    }
    // loopne / loope / loop / jecxz (ECX: 32-bit addressing; 67 uses CX, 66 wraps the target: the interpreter)
    if (sz == 4 && in.adsize == 4 && o >= 0xE0 && o <= 0xE3) {
        Val c;
        if (o == 0xE3) c = emit(Op::Eq, 0, reg(1), k(0));
        else {
            const Val n = bin(Op::Sub, reg(1), k(1));
            set(1, n);
            c = emit(Op::Ne, 0, n, k(0));
            if (o != 0xE2) c = bin(Op::And, c, cond(o == 0xE1 ? 4 : 5));  // loope: ZF (cc 4), loopne: !ZF (cc 5)
        }
        blk->term.v = c;
        to_t = next + sext_imm(in), to_f = next;
        blk->term.end = End::Branch;
        return true;
    }
    if (sz == 4 && ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F))) {
        blk->term.v = cond(o & 15);
        to_t = next + sext_imm(in), to_f = next;
        blk->term.end = End::Branch;
        return true;
    }
    if (o >= 0x190 && o <= 0x19F) {  // setcc
        Val c = cond(o & 15);
        if (in.mod == 3) set_r(in.rm, 1, c);
        else st(1, addr(in), c, cls);
        return false;
    }
    if (o >= 0x140 && o <= 0x14F) {  // cmovcc (the source is read either way)
        const Val s = get_rm(in, sz, ea), d = get_r(in.reg, sz), c = cond(o & 15);
        set_r(in.reg, sz, emit(Op::Select, 0, c, s, d));
        return false;
    }
    if (o == 0x1AF || o == 0x69 || o == 0x6B) {  // imul r, r/m (, imm)
        if (sz != 4 && sz != 2) { interp(); return false; }
        const Val s = get_rm(in, sz, ea), d = o == 0x1AF ? get_r(in.reg, sz) : k(sext_imm(in) & size_mask(sz));
        Val lo, ovf;
        if (sz == 4) {
            lo = bin(Op::Mul, d, s);
            ovf = bin(Op::Ne, bin(Op::MulHS, d, s), bin(Op::Sar, lo, k(31)));
        } else {
            lo = bin(Op::Mul, sx(d, 2), sx(s, 2));
            ovf = bin(Op::Ne, sx(lo, 2), lo);
        }
        set_r(in.reg, sz, lo);
        mul_flags(ovf);
        return false;
    }
    if ((o == 0x1A3 || o == 0x1AB || o == 0x1B3 || o == 0x1BB || o == 0x1BA) && sz == 4 &&
        (in.mod == 3 || o == 0x1BA) && !(o == 0x1BA && in.reg < 4)) {  // bt / bts / btr / btc (register, or bit by imm)
        const unsigned kind = o == 0x1BA ? in.reg - 4 : (o >> 3) & 3;  // 0 bt 1 bts 2 btr 3 btc
        const Val v = get_rm(in, 4, ea);
        const Val bit = o == 0x1BA ? k(in.imm & 31) : bin(Op::And, get_r(in.reg, 4), k(31));
        flags_bits(F_CF, bin(Op::And, bin(Op::Shr, v, bit), k(1)));
        if (kind) {
            const Val m = bin(Op::Shl, k(1), bit);
            set_rm(in, 4, kind == 1 ? bin(Op::Or, v, m) : kind == 2 ? bin(Op::And, v, un(Op::Not, m)) : bin(Op::Xor, v, m), ea);
        }
        return false;
    }
    if ((o == 0x1BC || o == 0x1BD) && sz == 4 && !in.rep) {  // bsf / bsr: ZF; a zero source leaves the destination
        const Val v = get_rm(in, 4, ea), z = bin(Op::Eq, v, k(0));
        const Val idx = o == 0x1BC ? un(Op::Ctz, v) : bin(Op::Sub, k(31), un(Op::Clz, v));
        set_r(in.reg, 4, sel(z, get_r(in.reg, 4), idx));
        flags_bits(F_ZF, bin(Op::Mul, z, k(F_ZF)));
        return false;
    }
    if (o >= 0xD8 && o <= 0xDF && x87(in)) return false;
    if ((o == 0xA4 || o == 0xA5 || o == 0xAA || o == 0xAB || o == 0xAC || o == 0xAD) && sz == 4) {  // movs / stos / lods
        const unsigned size = (o & 1) ? 4 : 1;
        if (in.rep) {  // rep movs / stos: a host routine (canonical state around it)
            if (o >= 0xAC) { interp(); return false; }
            emit(Op::Helper, o <= 0xA5 ? H_REP_MOVS : H_REP_STOS, 0, 0, 0, eip);
            tguard = true;
            return false;
        }
        const Val dlt = sel(emit(Op::Get, L_DF), k(0u - size), k(size));
        if (o <= 0xA5) {
            const Val si = reg(ESI), di = reg(EDI);
            st(size, di, ld(size, seg_add(in, si), M_ANY), M_ANY);
            set(ESI, bin(Op::Add, si, dlt)), set(EDI, bin(Op::Add, di, dlt));
        } else if (o <= 0xAB) {
            const Val di = reg(EDI);
            st(size, di, get_r(EAX, size), M_ANY);
            set(EDI, bin(Op::Add, di, dlt));
        } else {
            const Val si = reg(ESI);
            set_r(EAX, size, ld(size, seg_add(in, si), M_ANY));
            set(ESI, bin(Op::Add, si, dlt));
        }
        return false;
    }
    if (o == 0x118 && in.mod != 3 && in.reg < 4) return false;  // prefetch: no architectural effect
    if (o == 0x1AE && in.mod == 3 && in.reg == 7 && !in.rep && !in.opsize_prefix && !in.lock) return false;  // sfence: nothing
    if (o >= 0x100 && !in.opsize_prefix && !in.rep && mmx(in)) return false;
    // SSE: Op::Interp, which the backend emits inline (sse_emit.h, as tier 1)
    return interp_insn(in);
}

// MMX (no 66 / F2 / F3 prefix): MMi as two I32 locations (L_MM), as the interpreter's Simd::run_mmx does it. Every
// MMX instruction sets TOP = 0 and every tag valid (L_MMXS = 0), emms TOP = 0 and every tag empty (0xFF00); a
// written register's se becomes 0xFFFF through L_MMSE. A fault inside: the interpreter runs the instruction from
// its start (the state map), as for any load / store. false: not lifted (the interpreter)
bool Lifter::mmx(const Insn &in)
{
    const unsigned o = in.op & 0xFF;
    if (in.lock) return false;
    auto lo = [&](unsigned i) { return emit(Op::Get, L_MM + 2 * (i & 7)); };
    auto hi = [&](unsigned i) { return emit(Op::Get, L_MM + 2 * (i & 7) + 1); };
    auto set = [&](unsigned i, Val l, Val h) {
        emit(Op::Put, L_MM + 2 * (i & 7), l);
        emit(Op::Put, L_MM + 2 * (i & 7) + 1, h);
        emit(Op::Put, L_MMSE, bin(Op::Or, emit(Op::Get, L_MMSE), k(1u << (i & 7))));
    };
    auto enter = [&]() { emit(Op::Put, L_MMXS, k(0)); };
    auto src = [&](Val &l, Val &h) {  // mm / m64 (two 4-byte reads, low first, as Simd::rd64)
        if (in.mod == 3) { l = lo(in.rm), h = hi(in.rm); return; }
        const Val a = addr(in);
        l = ld(4, a, cls), h = ld(4, bin(Op::Add, a, k(4)), cls);
    };
    auto word = [&](Val l, Val h, unsigned j) {  // word j (0..3) of h:l, zero-extended
        const Val x = j < 2 ? l : h;
        return j & 1 ? bin(Op::Shr, x, k(16)) : un(Op::Zx16, x);
    };
    auto pack = [&](Val w0, Val w1) { return bin(Op::Or, w0, bin(Op::Shl, w1, k(16))); };  // w0, w1 zero-extended
    switch (o) {
    case 0x77:  // emms
        emit(Op::Put, L_MMXS, k(0xFF00));
        return true;
    case 0x6E: {  // movd mm, r/m32
        const Val v = in.mod == 3 ? get_r(in.rm, 4) : ld(4, addr(in), cls);
        enter();
        set(in.reg, v, k(0));
        return true;
    }
    case 0x7E:  // movd r/m32, mm
        enter();
        if (in.mod == 3) set_r(in.rm, 4, lo(in.reg));
        else st(4, addr(in), lo(in.reg), cls);
        return true;
    case 0x6F: {  // movq mm, mm/m64
        Val l, h;
        src(l, h);
        enter();
        set(in.reg, l, h);
        return true;
    }
    case 0x7F: case 0xE7:  // movq mm/m64, mm; movntq m64, mm
        if (in.mod == 3) {
            if (o == 0xE7) return false;  // #UD
            enter();
            set(in.rm, lo(in.reg), hi(in.reg));
            return true;
        } else {
            const Val a = addr(in), l = lo(in.reg), h = hi(in.reg);
            st(4, a, l, cls);
            st(4, bin(Op::Add, a, k(4)), h, cls);
            enter();
            return true;
        }
    case 0x70: {  // pshufw: result word i = source word (imm >> 2i) & 3
        Val l, h;
        src(l, h);
        Val w[4];
        for (unsigned i = 0; i < 4; i++) w[i] = word(l, h, (in.imm >> (2 * i)) & 3);
        enter();
        set(in.reg, pack(w[0], w[1]), pack(w[2], w[3]));
        return true;
    }
    // lane-wise ops on 8 / 16 / 32-bit lanes of each 32-bit half (SWAR through I32 ops)
    case 0xFC: case 0xFD: case 0xF8: case 0xF9:   // paddb / paddw / psubb / psubw
    case 0x74: case 0x75: case 0x76:              // pcmpeqb / w / d
    case 0x64: case 0x65: case 0x66:              // pcmpgtb / w / d (signed)
    case 0xD5: case 0xE5: case 0xE4: {            // pmullw / pmulhw / pmulhuw
        Val bl, bh;
        src(bl, bh);
        const unsigned w = (o == 0xFC || o == 0xF8 || o == 0x74 || o == 0x64) ? 8 : (o == 0x76 || o == 0x66) ? 32 : 16;
        const uint32_t m = w == 32 ? 0xFFFFFFFFu : (1u << w) - 1;
        auto lane = [&](Val x, unsigned j, bool sg) -> Val {
            Val v = j ? bin(Op::Shr, x, k(j * w)) : x;
            if (w == 32) return v;
            if (sg) return un(w == 8 ? Op::Sx8 : Op::Sx16, v);
            return bin(Op::And, v, k(m));
        };
        auto f = [&](Val x, Val y) -> Val {  // one lane; the result's low w bits count
            switch (o) {
            case 0xFC: case 0xFD: return bin(Op::Add, x, y);
            case 0xF8: case 0xF9: return bin(Op::Sub, x, y);
            case 0x74: case 0x75: case 0x76: return sel(bin(Op::Eq, x, y), k(m), k(0));
            case 0x64: case 0x65: case 0x66: return sel(bin(Op::LtS, y, x), k(m), k(0));
            case 0xD5: return bin(Op::Mul, x, y);
            default: return bin(Op::Shr, bin(Op::Mul, x, y), k(16));  // pmulhw (signed lanes) / pmulhuw
            }
        };
        const bool sg = (o >= 0x64 && o <= 0x66) || o == 0xE5;
        auto half = [&](Val x, Val y) {
            Val acc = 0;
            for (unsigned j = 0; j < 32 / w; j++) {
                Val r = f(lane(x, j, sg), lane(y, j, sg));
                if (w != 32) r = bin(Op::And, r, k(m));
                if (j) r = bin(Op::Shl, r, k(j * w));
                acc = acc ? bin(Op::Or, acc, r) : r;
            }
            return acc;
        };
        const Val nl = half(lo(in.reg), bl), nh = half(hi(in.reg), bh);
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    // saturating add / sub, averages, min / max: 8 or 16-bit lanes, clamped
    case 0xEC: case 0xED: case 0xDC: case 0xDD: case 0xE8: case 0xE9: case 0xD8: case 0xD9:
    case 0xE0: case 0xE3: case 0xDA: case 0xDE: case 0xEA: case 0xEE: {
        Val bl, bh;
        src(bl, bh);
        const unsigned w = (o == 0xED || o == 0xDD || o == 0xE9 || o == 0xD9 || o == 0xE3 || o == 0xEA || o == 0xEE) ? 16 : 8;
        const uint32_t m = (1u << w) - 1, smax = m >> 1, smin = 0u - (smax + 1);
        const bool sg = o == 0xEC || o == 0xED || o == 0xE8 || o == 0xE9 || o == 0xEA || o == 0xEE;
        auto lane = [&](Val x, unsigned j) -> Val {
            const Val v = j ? bin(Op::Shr, x, k(j * w)) : x;
            return sg ? un(w == 8 ? Op::Sx8 : Op::Sx16, v) : bin(Op::And, v, k(m));
        };
        auto f = [&](Val x, Val y) -> Val {
            switch (o) {
            case 0xEC: case 0xED: case 0xE8: case 0xE9: {  // signed saturation
                const Val r = bin(o >= 0xEC ? Op::Add : Op::Sub, x, y);
                return sel(bin(Op::LtS, r, k(smin)), k(smin), sel(bin(Op::LtS, k(smax), r), k(smax), r));
            }
            case 0xDC: case 0xDD: {  // unsigned add saturation
                const Val r = bin(Op::Add, x, y);
                return sel(bin(Op::LtU, k(m), r), k(m), r);
            }
            case 0xD8: case 0xD9: return sel(bin(Op::LtU, x, y), k(0), bin(Op::Sub, x, y));
            case 0xE0: case 0xE3: return bin(Op::Shr, bin(Op::Add, bin(Op::Add, x, y), k(1)), k(1));
            case 0xDA: return sel(bin(Op::LtU, y, x), y, x);   // pminub
            case 0xDE: return sel(bin(Op::LtU, x, y), y, x);   // pmaxub
            case 0xEA: return sel(bin(Op::LtS, y, x), y, x);   // pminsw
            default: return sel(bin(Op::LtS, x, y), y, x);     // pmaxsw
            }
        };
        auto half = [&](Val x, Val y) {
            Val acc = 0;
            for (unsigned j = 0; j < 32 / w; j++) {
                Val r = bin(Op::And, f(lane(x, j), lane(y, j)), k(m));
                if (j) r = bin(Op::Shl, r, k(j * w));
                acc = acc ? bin(Op::Or, acc, r) : r;
            }
            return acc;
        };
        const Val nl = half(lo(in.reg), bl), nh = half(hi(in.reg), bh);
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    case 0x63: case 0x67: case 0x6B: {  // packsswb / packuswb / packssdw: destination lanes low, source lanes high
        Val bl, bh;
        src(bl, bh);
        const bool dw = o == 0x6B, us = o == 0x67;
        const unsigned w = dw ? 16 : 8;  // output lane width
        const uint32_t m = (1u << w) - 1;
        const int32_t lo_ = us ? 0 : -(int32_t)(1u << (w - 1)), hi_ = us ? (int32_t)m : (int32_t)(m >> 1);
        auto in_lane = [&](Val x, unsigned j) -> Val {  // signed input lane j of a 32-bit half
            if (dw) return x;
            return j ? bin(Op::Sar, x, k(16)) : un(Op::Sx16, x);
        };
        auto clamp = [&](Val v) {
            return bin(Op::And, sel(bin(Op::LtS, v, k((uint32_t)lo_)), k((uint32_t)lo_),
                                    sel(bin(Op::LtS, k((uint32_t)hi_), v), k((uint32_t)hi_), v)), k(m));
        };
        auto packh = [&](Val l, Val h) {  // a 64-bit operand's lanes -> one 32-bit half
            const unsigned n = dw ? 1 : 2;  // input lanes per 32-bit half
            Val acc = 0;
            unsigned pos = 0;
            for (Val x : {l, h})
                for (unsigned j = 0; j < n; j++, pos++) {
                    Val r = clamp(in_lane(x, j));
                    if (pos) r = bin(Op::Shl, r, k(pos * w));
                    acc = acc ? bin(Op::Or, acc, r) : r;
                }
            return acc;
        };
        const Val nl = packh(lo(in.reg), hi(in.reg)), nh = packh(bl, bh);
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    case 0xF5: {  // pmaddwd: per dword a0 * b0 + a1 * b1 (signed words)
        Val bl, bh;
        src(bl, bh);
        auto half = [&](Val x, Val y) {
            const Val p0 = bin(Op::Mul, un(Op::Sx16, x), un(Op::Sx16, y));
            const Val p1 = bin(Op::Mul, bin(Op::Sar, x, k(16)), bin(Op::Sar, y, k(16)));
            return bin(Op::Add, p0, p1);
        };
        const Val nl = half(lo(in.reg), bl), nh = half(hi(in.reg), bh);
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    case 0xF6: {  // psadbw: the sum of |a - b| over 8 bytes in the low word, the rest 0
        Val bl, bh;
        src(bl, bh);
        Val acc = 0;
        for (int hf = 0; hf < 2; hf++) {
            const Val x = hf ? hi(in.reg) : lo(in.reg), y = hf ? bh : bl;
            for (unsigned j = 0; j < 4; j++) {
                const Val xa = bin(Op::And, j ? bin(Op::Shr, x, k(8 * j)) : x, k(0xFF));
                const Val ya = bin(Op::And, j ? bin(Op::Shr, y, k(8 * j)) : y, k(0xFF));
                const Val d = sel(bin(Op::LtU, xa, ya), bin(Op::Sub, ya, xa), bin(Op::Sub, xa, ya));
                acc = acc ? bin(Op::Add, acc, d) : d;
            }
        }
        enter();
        set(in.reg, acc, k(0));
        return true;
    }
    case 0xD7: {  // pmovmskb r32, mm: the bytes' sign bits
        if (in.mod != 3) return false;
        const Val l = lo(in.rm), h = hi(in.rm);
        Val acc = 0;
        for (unsigned j = 0; j < 8; j++) {
            const Val x = j < 4 ? l : h;
            const unsigned bit = (j & 3) * 8 + 7;
            Val b = bin(Op::And, bin(Op::Shr, x, k(bit)), k(1));
            if (j) b = bin(Op::Shl, b, k(j));
            acc = acc ? bin(Op::Or, acc, b) : b;
        }
        enter();
        set_r(in.reg, 4, acc);
        return true;
    }
    case 0xC5: {  // pextrw r32, mm, imm8
        if (in.mod != 3) return false;
        const unsigned j = in.imm & 3;
        const Val x = j < 2 ? lo(in.rm) : hi(in.rm);
        const Val v = j & 1 ? bin(Op::Shr, x, k(16)) : un(Op::Zx16, x);
        enter();
        set_r(in.reg, 4, v);
        return true;
    }
    case 0xC4: {  // pinsrw mm, r32 / m16, imm8
        const Val v = in.mod == 3 ? un(Op::Zx16, get_r(in.rm, 4)) : ld(2, addr(in), cls);
        const unsigned j = in.imm & 3;
        const Val l = lo(in.reg), h = hi(in.reg);
        const Val x = j < 2 ? l : h;
        const Val nx = j & 1 ? bin(Op::Or, un(Op::Zx16, x), bin(Op::Shl, v, k(16)))
                             : bin(Op::Or, bin(Op::And, x, k(0xFFFF0000u)), v);
        enter();
        set(in.reg, j < 2 ? nx : l, j < 2 ? h : nx);
        return true;
    }
    case 0x60: case 0x68: {  // punpcklbw / punpckhbw: bytes of the destination and the source interleaved
        Val bl, bh;
        src(bl, bh);
        const bool high = o == 0x68;
        const Val a = high ? hi(in.reg) : lo(in.reg), b = high ? bh : bl;
        auto byte = [&](Val x, unsigned j) { return bin(Op::And, j ? bin(Op::Shr, x, k(8 * j)) : x, k(0xFF)); };
        auto inter = [&](unsigned j) {  // a[j] b[j] a[j+1] b[j+1]
            return bin(Op::Or, bin(Op::Or, byte(a, j), bin(Op::Shl, byte(b, j), k(8))),
                       bin(Op::Or, bin(Op::Shl, byte(a, j + 1), k(16)), bin(Op::Shl, byte(b, j + 1), k(24))));
        };
        const Val nl = inter(0), nh = inter(2);
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    case 0xD1: case 0xD2: case 0xD3: case 0xE1: case 0xE2: case 0xF1: case 0xF2: case 0xF3: {
        // psrlw / d / q, psraw / d, psllw / d / q by mm / m64: the count is 64 bits; past the width: 0 (logical) or
        // all sign bits (arithmetic)
        Val cl, ch;
        src(cl, ch);
        const unsigned w = (o & 3) == 1 ? 16 : (o & 3) == 2 ? 32 : 64;
        const bool ar = o == 0xE1 || o == 0xE2, left = o >= 0xF1;
        const Val big = bin(Op::Or, bin(Op::Ne, ch, k(0)), bin(Op::LtU, k(w - 1), cl));  // count >= w
        const Val l = lo(in.reg), h = hi(in.reg);
        Val nl, nh;
        if (w == 64) {  // count 0..63 (else 0): c < 32 and c >= 32 cases, c == 0 kept
            const Val c = bin(Op::And, cl, k(31)), ge32 = bin(Op::LtU, k(31), cl), z = bin(Op::Eq, c, k(0));
            const Val c32 = bin(Op::Sub, k(32), c);
            Val sl, sh;  // c in 1..31
            if (left) sh = bin(Op::Or, bin(Op::Shl, h, c), bin(Op::Shr, l, c32)), sl = bin(Op::Shl, l, c);
            else sl = bin(Op::Or, bin(Op::Shr, l, c), bin(Op::Shl, h, c32)), sh = bin(Op::Shr, h, c);
            sl = sel(z, l, sl), sh = sel(z, h, sh);
            // c >= 32: one half moves by c - 32 (c's low 5 bits)
            const Val gl = left ? k(0) : bin(Op::Shr, h, c), gh = left ? bin(Op::Shl, l, c) : k(0);
            nl = sel(big, k(0), sel(ge32, gl, sl)), nh = sel(big, k(0), sel(ge32, gh, sh));
        } else {
            const Val c = ar ? sel(big, k(w - 1), cl) : bin(Op::And, cl, k(31));
            auto sh = [&](Val x) -> Val {
                if (w == 32) {
                    const Val r = bin(ar ? Op::Sar : left ? Op::Shl : Op::Shr, x, c);
                    return ar ? r : sel(big, k(0), r);
                }
                // two 16-bit lanes
                Val l0 = un(ar ? Op::Sx16 : Op::Zx16, x), l1 = ar ? bin(Op::Sar, x, k(16)) : bin(Op::Shr, x, k(16));
                l0 = bin(Op::And, bin(ar ? Op::Sar : left ? Op::Shl : Op::Shr, l0, c), k(0xFFFF));
                l1 = bin(Op::And, bin(ar ? Op::Sar : left ? Op::Shl : Op::Shr, l1, c), k(0xFFFF));
                const Val r = bin(Op::Or, l0, bin(Op::Shl, l1, k(16)));
                return ar ? r : sel(big, k(0), r);
            };
            nl = sh(l), nh = sh(h);
        }
        enter();
        set(in.reg, nl, nh);
        return true;
    }
    case 0x61: case 0x62: case 0x69: case 0x6A: {  // punpcklwd / punpckldq / punpckhwd / punpckhdq
        Val bl, bh;
        src(bl, bh);
        const bool high = o >= 0x68;
        const Val a = high ? hi(in.reg) : lo(in.reg), b = high ? bh : bl;
        enter();
        if (o == 0x62 || o == 0x6A) set(in.reg, a, b);
        else set(in.reg, pack(un(Op::Zx16, a), un(Op::Zx16, b)), pack(bin(Op::Shr, a, k(16)), bin(Op::Shr, b, k(16))));
        return true;
    }
    case 0xDB: case 0xDF: case 0xEB: case 0xEF: case 0xFE: case 0xFA: {  // pand / pandn / por / pxor / paddd / psubd
        Val bl, bh;
        src(bl, bh);
        const Val al = lo(in.reg), ah = hi(in.reg);
        auto f = [&](Val x, Val y) {
            switch (o) {
            case 0xDB: return bin(Op::And, x, y);
            case 0xDF: return bin(Op::And, un(Op::Not, x), y);
            case 0xEB: return bin(Op::Or, x, y);
            case 0xEF: return bin(Op::Xor, x, y);
            case 0xFE: return bin(Op::Add, x, y);
            default: return bin(Op::Sub, x, y);
            }
        };
        enter();
        set(in.reg, f(al, bl), f(ah, bh));
        return true;
    }
    case 0x71: {  // psrlw / psraw / psllw by an immediate: two 16-bit lanes per half (register operand only)
        if (in.mod != 3 || (in.reg != 2 && in.reg != 4 && in.reg != 6)) return false;
        const unsigned cnt = in.imm & 0xFF, r = in.reg;
        auto sh = [&](Val x) -> Val {
            if (r == 4) {  // per lane: the high lane in place, the low lane moved up and back
                const unsigned c = cnt > 15 ? 15 : cnt;
                const Val hi16 = bin(Op::And, bin(Op::Sar, x, k(c)), k(0xFFFF0000u));
                const Val lo16 = bin(Op::Shr, bin(Op::Sar, bin(Op::Shl, x, k(16)), k(c)), k(16));
                return bin(Op::Or, hi16, lo16);
            }
            if (cnt > 15) return k(0);
            const uint32_t m = r == 2 ? (0xFFFFu >> cnt) * 0x10001u : ((0xFFFFu << cnt) & 0xFFFFu) * 0x10001u;
            return bin(Op::And, bin(r == 2 ? Op::Shr : Op::Shl, x, k(cnt)), k(m));
        };
        const Val nl = sh(lo(in.rm)), nh = sh(hi(in.rm));
        enter();
        set(in.rm, nl, nh);
        return true;
    }
    case 0x72: case 0x73: {  // psrld / psrad / pslld, psrlq / psllq by an immediate (register operand only)
        if (in.mod != 3) return false;
        const unsigned cnt = in.imm & 0xFF, r = in.reg;
        const Val l = lo(in.rm), h = hi(in.rm);
        Val nl, nh;
        if (o == 0x72) {
            if (r != 2 && r != 4 && r != 6) return false;
            auto sh = [&](Val x) {
                if (r == 4) return bin(Op::Sar, x, k(cnt > 31 ? 31 : cnt));
                if (cnt > 31) return k(0);
                return bin(r == 2 ? Op::Shr : Op::Shl, x, k(cnt));
            };
            nl = sh(l), nh = sh(h);
        } else {
            if (r != 2 && r != 6) return false;
            if (cnt == 0) nl = l, nh = h;
            else if (cnt > 63) nl = nh = k(0);
            else if (r == 2) {  // right
                if (cnt >= 32) nl = cnt == 32 ? h : bin(Op::Shr, h, k(cnt - 32)), nh = k(0);
                else nl = bin(Op::Or, bin(Op::Shr, l, k(cnt)), bin(Op::Shl, h, k(32 - cnt))), nh = bin(Op::Shr, h, k(cnt));
            } else {
                if (cnt >= 32) nh = cnt == 32 ? l : bin(Op::Shl, l, k(cnt - 32)), nl = k(0);
                else nh = bin(Op::Or, bin(Op::Shl, h, k(cnt)), bin(Op::Shr, l, k(32 - cnt))), nl = bin(Op::Shl, l, k(cnt));
            }
        }
        enter();
        set(in.rm, nl, nh);
        return true;
    }
    default:
        return false;
    }
}

// not lifted: the interpreter. A control transfer left to it decides the next eip itself (true: the block ends)
bool Lifter::interp_insn(const Insn &in)
{
    const unsigned o = in.op;
    interp();
    const bool control = (o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F) || (o >= 0xE0 && o <= 0xE3) || o == 0xC2 || o == 0xC3 || o == 0xCA || o == 0xCB ||
                         o == 0xCF || o == 0xCC || o == 0xCD || o == 0xCE || o == 0xF4 || o == 0x10B || o == 0xE8 ||
                         o == 0xE9 || o == 0xEA || o == 0xEB || o == 0x9A ||
                         (o == 0xFF && (in.reg >= 2 && in.reg <= 5));
    if (control) { blk->term.end = End::InterpNext; return true; }
    return false;
}

// the guessed change of TOP (pushes negative) of an x87 instruction left to the interpreter
int Lifter::x87_stack_effect(const Insn &in)
{
    const unsigned op = in.op & 7, reg = in.reg, rm = in.rm;
    if (in.mod != 3) {
        switch (op) {
        case 0: case 2: case 4: case 6: return reg == 3 ? 1 : 0;
        case 1: return reg == 0 ? -1 : reg == 3 ? 1 : 0;
        case 3: return reg == 0 || reg == 5 ? -1 : reg == 1 || reg == 3 || reg == 7 ? 1 : 0;
        case 5: return reg == 0 ? -1 : reg == 1 || reg == 3 ? 1 : 0;
        default: return reg == 0 || reg == 4 || reg == 5 ? -1 : reg == 2 ? 0 : 1;
        }
    }
    switch (op) {
    case 0: return reg == 3 ? 1 : 0;
    case 1:
        if (reg == 0 || reg == 5) return -1;
        if (reg == 6) return rm == 2 || rm == 4 || rm == 6 ? -1 : rm == 3 || rm == 1 ? 1 : rm == 7 ? 1 : 0;
        if (reg == 7) return rm == 3 ? -1 : rm == 1 ? 1 : 0;  // fsincos pushes, fyl2xp1 pops
        return 0;
    case 2: return reg == 5 && rm == 1 ? 2 : 0;
    case 5: return reg == 3 || reg == 5 ? 1 : 0;
    case 6: return reg == 3 && rm == 1 ? 2 : 1;
    case 7: return reg == 5 || reg == 6 || reg == 0 ? 1 : 0;
    default: return 0;
    }
}

// one x87 instruction: x87/fast.cpp's forms and guards; false: not lifted (the interpreter)
bool Lifter::x87(const Insn &in)
{
    static const uint8_t swap_k[8] = {0, 1, 2, 3, 5, 4, 7, 6};
    const unsigned op = in.op & 7, reg = in.reg, i = in.rm;
    if (in.lock) return false;
    const uint32_t MASKS = 0x3F, ARITH_M = 0xF3F, ARITH_W = 0x23F, ROUND_M = 0xC3F;
    if (in.mod != 3) {
        if (in.seg != SEG_NONE) return false;
        const auto m32 = [&](Val a) { const Val v = ld(4, a, cls); trap_if(emit(Op::F32Bad, 0, v), G_LOAD); return emit(Op::FFromF32, 0, v); };
        const auto m64 = [&](Val a) {
            const Val lo = ld(4, a, cls), hi = ld(4, bin(Op::Add, a, k(4)), cls);
            trap_if(emit(Op::F64Bad, 0, hi, lo), G_LOAD);
            return emit(Op::FFromF64, 0, hi, lo);
        };
        switch (op) {
        case 0: case 4: case 2: case 6: {  // st0 op m32 / m64 / m32int / m16int, fcom(p) / ficom(p)
            const bool cmp = reg == 2 || reg == 3;
            x87_top_guard();
            if (cmp) need_cw(MASKS, MASKS); else need_cw(ARITH_M, ARITH_W);
            need_full(0);
            const Val a = offset(in), s0 = sti(0);
            const Val b = op == 0 ? m32(a) : op == 4 ? m64(a)
                        : emit(Op::FFromI32, 0, op == 2 ? ld(4, a, cls) : un(Op::Sx16, ld(2, a, cls)));  // exact
            if (cmp) {
                sw_cc(emit(Op::FCmp, 0, s0, b));
                if (reg == 3) pop_st();
            } else {
                const Val r = farith(reg, s0, b);
                set_st(0, r);
            }
            x87_ptrs(in, a);
            return true;
        }
        case 1:
            if (reg == 0) {  // fld m32
                x87_top_guard();
                need_cw(MASKS, MASKS);
                need_push();
                const Val a = offset(in), v = m32(a);
                push_st(v);
                sw_plain();
                x87_ptrs(in, a);
                return true;
            }
            if (reg == 2 || reg == 3) {  // fst(p) m32
                x87_top_guard();
                need_cw(ROUND_M, MASKS);
                need_full(0);
                const Val a = offset(in), v = sti(0), bits = emit(Op::FToF32, 0, v);
                trap_if(emit(Op::F32StBad, 0, v, bits), G_STORE);
                const Val r = emit(Op::FFromF32, 0, bits);
                st(4, a, bits, cls);
                sw_round(emit(Op::FErrV, FK_TOF32, v, 0, r), r);
                if (reg == 3) pop_st();
                x87_ptrs(in, a);
                return true;
            }
            if (reg == 5) {  // fldcw (a control instruction: no pointers)
                const Val v = ld(2, offset(in), cls);
                const Val cw = bin(Op::Or, bin(Op::And, v, k(0x1F3F)), k(0x40));
                emit(Op::Put, L_FCW, cw);
                const Val sw = sw_word();  // the pending exceptions include the run's PE
                const Val es = bin(Op::Ne, bin(Op::And, sw, bin(Op::And, un(Op::Not, cw), k(0x3F))), k(0));
                emit(Op::Put, L_FSW, emit(Op::X87St, 3, sel(es, bin(Op::Or, sw, k(0x8080)), bin(Op::And, sw, k(0x7F7F)))));
                return true;
            }
            if (reg == 7) {  // fnstcw
                st(2, offset(in), emit(Op::Get, L_FCW), cls);
                return true;
            }
            return false;
        case 5:
            if (reg == 0) {  // fld m64
                x87_top_guard();
                need_cw(MASKS, MASKS);
                need_push();
                const Val a = offset(in), v = m64(a);
                push_st(v);
                sw_plain();
                x87_ptrs(in, a);
                return true;
            }
            if (reg == 2 || reg == 3) {  // fst(p) m64: exact
                x87_top_guard();
                need_cw(MASKS, MASKS);
                need_full(0);
                const Val a = offset(in), v = sti(0);
                st(4, a, emit(Op::FLo, 0, v), cls);
                st(4, bin(Op::Add, a, k(4)), emit(Op::FHi, 0, v), cls);
                sw_plain();
                if (reg == 3) pop_st();
                x87_ptrs(in, a);
                return true;
            }
            if (reg == 7) {  // fnstsw m16 (control)
                x87_top_guard();
                st(2, offset(in), fsw_with_top(), cls);
                return true;
            }
            return false;
        case 3: case 7: {
            const bool fild = (op == 3 && reg == 0) || (op == 7 && (reg == 0 || reg == 5));
            const bool fist = (op == 3 && (reg == 2 || reg == 3)) || (op == 7 && (reg == 2 || reg == 3 || reg == 7));
            if (fild) {
                x87_top_guard();
                need_cw(MASKS, MASKS);
                need_push();
                const Val a = offset(in);
                Val v;
                if (op == 3) v = emit(Op::FFromI32, 0, ld(4, a, cls));
                else if (reg == 0) v = emit(Op::FFromI32, 0, un(Op::Sx16, ld(2, a, cls)));
                else {
                    const Val lo = ld(4, a, cls), hi = ld(4, bin(Op::Add, a, k(4)), cls);
                    trap_if(emit(Op::I64Big, 0, hi, lo), G_INT64);
                    v = emit(Op::FFromI64, 0, hi, lo);
                }
                push_st(v);
                sw_plain();
                x87_ptrs(in, a);
                return true;
            }
            if (fist) {
                const unsigned size = op == 3 ? 4 : reg == 7 ? 8 : 2;
                x87_top_guard();
                need_cw_int();
                need_full(0);
                const Val a = offset(in), v = sti(0);
                trap_if(emit(Op::FRangeBad, size, v), G_INT64);
                const Val t = emit(Op::FRoundI, 0, v, emit(Op::Get, L_FCW));
                if (size == 8) {
                    st(4, a, emit(Op::FToI64Lo, 0, t), cls);
                    st(4, bin(Op::Add, a, k(4)), emit(Op::FToI64Hi, 0, t), cls);
                } else st(size, a, emit(Op::FToI32, 0, t), cls);
                sw_round(emit(Op::FErrV, FK_TOINT, v, 0, t), v);
                if (reg != 2) pop_st();
                x87_ptrs(in, a);
                return true;
            }
            return false;
        }
        default:
            return false;
        }
    }
    switch (op) {
    case 0: case 4: case 6: {  // D8 st0 op= st(i); DC st(i) op= st0; DE ...p
        if (op == 6 && reg == 3) {  // fcompp
            if (i != 1) return false;
            x87_top_guard();
            need_cw(MASKS, MASKS);
            need_full(0), need_full(1);
            sw_cc(emit(Op::FCmp, 0, sti(0), sti(1)));
            pop_st(), pop_st();
            x87_ptrs(in, 0);
            return true;
        }
        const bool cmp = reg == 2 || reg == 3;
        x87_top_guard();
        if (cmp) need_cw(MASKS, MASKS); else need_cw(ARITH_M, ARITH_W);
        need_full(0), need_full((int)i);
        if (cmp) {
            sw_cc(emit(Op::FCmp, 0, sti(0), sti((int)i)));
            if (reg == 3 || op == 6) pop_st();
        } else {
            const unsigned kk = op == 0 ? reg : swap_k[reg];
            const int dst = op == 0 ? 0 : (int)i, src = op == 0 ? (int)i : 0;
            const Val r = farith(kk, sti(dst), sti(src));
            set_st(dst, r);
            if (op == 6) pop_st();
        }
        x87_ptrs(in, 0);
        return true;
    }
    case 1:
        if (reg == 0) {  // fld st(i)
            x87_top_guard();
            need_full((int)i), need_push();
            push_st(sti((int)i));
        } else if (reg == 1) {  // fxch
            x87_top_guard();
            need_full(0), need_full((int)i);
            const Val a = sti(0), b = sti((int)i);
            set_st(0, b), set_st((int)i, a);
        } else if (reg == 4 && i <= 1) {  // fchs / fabs
            x87_top_guard();
            need_full(0);
            set_st(0, un(i == 0 ? Op::FNeg : Op::FAbs, sti(0)));
        } else if (reg == 7 && i == 2) {  // fsqrt
            x87_top_guard();
            need_cw(ARITH_M, ARITH_W);
            need_full(0);
            const Val a = sti(0), r = un(Op::FSqrt, a);
            trap_if(emit(Op::FBad, FK_SQRT, a, 0, r), G_RESULT);
            sw_round(emit(Op::FErrV, FK_SQRT, a, 0, r), r);  // C1: a negative error (r >= 0)
            set_st(0, r);
            x87_ptrs(in, 0);
            return true;
        } else if (reg == 7 && i == 4) {  // frndint: any RC
            x87_top_guard();
            need_cw(MASKS, MASKS);
            need_full(0);
            const Val v = sti(0), t = emit(Op::FRoundI, 0, v, emit(Op::Get, L_FCW));
            sw_round(emit(Op::FErrV, FK_TOINT, v, 0, t), v);
            set_st(0, t);
            x87_ptrs(in, 0);
            return true;
        } else if (reg == 5 && (i == 0 || i == 6)) {  // fld1 / fldz
            x87_top_guard();
            need_push();
            push_st(emit(Op::FFromI32, 0, k(i == 0 ? 1 : 0)));
        } else return false;
        sw_plain();
        x87_ptrs(in, 0);
        return true;
    case 5:  // fst(p) st(i)
        if (reg != 2 && reg != 3) return false;
        x87_top_guard();
        need_full(0);
        set_st((int)i, sti(0));
        sw_plain();
        if (reg == 3) pop_st();
        x87_ptrs(in, 0);
        return true;
    case 2: case 3:
        if (reg < 4) {  // fcmov (C1 unchanged)
            static const uint8_t ccs[4] = {2, 4, 6, 10};  // b, e, be, p
            x87_top_guard();
            need_full(0), need_full((int)i);
            const Val c = cond(ccs[reg] | (op == 3 ? 1 : 0));
            set_st(0, sel(c, sti((int)i), sti(0)));
            x87_ptrs(in, 0);
            return true;
        }
        if (op == 2) return false;
        [[fallthrough]];
    case 7:
        if (reg == 5 || reg == 6) {  // fucomi / fcomi (p)
            x87_top_guard();
            need_cw(MASKS, MASKS);
            need_full(0), need_full((int)i);
            flags_bits(F_ZF | F_PF | F_CF | F_OF | F_SF | F_AF, emit(Op::FCmp, 1, sti(0), sti((int)i)));
            if (op == 7) pop_st();
            x87_ptrs(in, 0);
            return true;
        }
        if (op == 7 && reg == 4 && i == 0) {  // fnstsw ax (control)
            x87_top_guard();
            set_r(EAX, 2, fsw_with_top());
            return true;
        }
        return false;
    default:
        return false;
    }
}

// one basic block; a call (or an interpreted control transfer) inside it ends an IR block, the rest is a new one
bool Lifter::lift_block(const Block &b, const CodeBytes &code)
{
    uint32_t a = b.start;
    while (a < b.end) {
        f.block_at[a] = (int)f.blocks.size();
        f.blocks.emplace_back();
        blk = &f.blocks.back();
        blk->eip = a;
        // x87 TOP guess: carried on inside a basic block (a call's return site: the callee pushed a result when the
        // first x87 stack access after the call is not a push); else what a predecessor left
        if (a == b.start) {
            auto g = top_in.find(a);
            td = g != top_in.end() ? g->second : 0;
        } else if (f.blocks.size() >= 2 && (f.blocks[f.blocks.size() - 2].term.end == End::Call ||
                                             f.blocks[f.blocks.size() - 2].term.end == End::IndirectCall) &&
                   first_x87_reads_st0(a, b.end, code))
            td--;
        tguard = true;
        blk->top_in = (int8_t)td;
        to_t = to_f = 0;
        bool ended = false;
        while (a < b.end && !ended) {
            Insn in;
            const uint8_t *p = nullptr;
            size_t n = 0;
            static const uint32_t sizes[] = {15, 8, 4, 2, 1};
            for (uint32_t s : sizes)
                if ((p = code(a, s))) { n = s; break; }
            if (!p || decode(p, n, in) != DecodeResult::OK) return false;
            eip = a, next = a + in.len;
            emit(Op::Mark, a);
            blk->ninsn++, f.guest_insns++;
            ended = insn(in);
            a = next;
        }
        if (!ended) blk->term.end = End::Jump, to_t = b.end;  // falls into the next block
        to.push_back({to_t, to_f});
        if (to_t) top_in.insert({to_t, td});
        if (to_f && blk->term.end == End::Branch) top_in.insert({to_f, td});
    }
    return true;
}

// successor addresses -> block indices; a branch out of the unit goes to an Exit block
void Lifter::resolve()
{
    std::map<uint32_t, int> exits;
    auto exit_block = [&](uint32_t eip) {
        auto e = exits.find(eip);
        if (e != exits.end()) return e->second;
        const int ix = (int)f.blocks.size();
        f.blocks.emplace_back();
        f.blocks.back().eip = eip;
        f.blocks.back().term.end = End::Exit, f.blocks.back().term.target = eip;
        exits[eip] = ix;
        return ix;
    };
    const size_t n = to.size();
    for (size_t i = 0; i < n; i++) {
        Term &t = f.blocks[i].term;
        const uint32_t te = to[i].first, fe = to[i].second;
        switch (t.end) {
        case End::Jump: {
            const int x = f.block_index(te);
            if (x >= 0) t.t = x, t.target = te;
            else t.end = End::Exit, t.target = te;
            break;
        }
        case End::Branch: {
            int x = f.block_index(te);
            t.t = x >= 0 ? x : exit_block(te), t.target = te;
            x = f.block_index(fe);
            t.f = x >= 0 ? x : exit_block(fe);
            break;
        }
        case End::Call: case End::IndirectCall: {
            const int x = f.block_index(fe);
            t.f = x >= 0 ? x : exit_block(fe);
            break;
        }
        default: break;
        }
    }
}

}  // namespace

bool lift(const Function &fn, const CodeBytes &code, IrFunc &out)
{
    out = IrFunc();
    out.entry = fn.entry;
    Lifter L(out, fn);
    // the entry's basic block first (blocks[0] is the entry), then the rest in address order
    for (const Block &b : fn.blocks)
        if (b.start == fn.entry && !L.lift_block(b, code)) return false;
    if (out.blocks.empty()) return false;
    for (const Block &b : fn.blocks)
        if (b.start != fn.entry && !L.lift_block(b, code)) return false;
    L.resolve();
    return true;
}

}  // namespace funit
}  // namespace x86
