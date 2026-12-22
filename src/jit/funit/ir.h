// The tier-2 IR, version 2 (design: scratch/olive-tier2-design.md, "Tier 2 architecture"). One IrFunc per unit (a
// guest function, funit/discover.h). SSA with block parameters (no phi): a value is defined once, a block's
// parameters receive the arguments of the terminators that branch to it.
//
// Two forms in one structure:
//  - state form (what the lift produces): guest state is read and written by Get / Put of a location (Loc); values
//    do not cross blocks; blocks have no parameters;
//  - SSA form (after state promotion): Get / Put stay only where state must be canonical (around Interp, helpers,
//    exits); everything else flows as values, across blocks through parameters.
// The verifier (verify) checks either form; the interpreter (ir_interp.h) runs either form.
//
// Types: I32, F64 (an x87 value: the lift's guards keep it exact as a double, as tier 1's runs do), V128 (SSE
// register), FLAGS (the guest's arithmetic flags as a value: a lazy record plus the flags before it).
// Flags as values: every flag-producing op takes the previous flags as an operand (inc / dec keep CF, a shift by 0
// keeps everything); Cond reads a condition from a flags value. Passes drop what nobody reads.
//
// Exactness: a Mark starts each guest instruction (eip) and, in SSA form, carries its state map (maps). What the
// lift does not handle is Interp (the interpreter runs that one instruction on canonical state).
#pragma once
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

namespace x86 {
namespace funit {

using Val = uint32_t;  // 1-based index into IrFunc::insts; 0 = none

// X87S: the x87 status word as a lazy record (step 6b: lower_x87 splits it into L_FSWI's word and three F64 parts)
enum class Ty : uint8_t { None, I32, F64, V128, FLAGS, X87S };

// guest state locations
enum Loc : uint16_t {
    L_GPR = 0,            // + 0..7: EAX..EDI (I32)
    L_FLAGS = 8,          // the arithmetic flags (FLAGS): Cpu::eflags arithmetic bits + the lazy record
    L_X87 = 9,            // + 0..7: ST slot relative to the unit entry's TOP (F64)
    L_X87TOP = 17,        // TOP relative to the unit entry (I32, a compile-time constant after promotion)
    L_XMM = 18,           // + 0..7 (V128)
    L_FCW = 26,           // x87 control word (I32)
    L_MXCSR = 27,         // (I32)
    L_DF = 28,            // direction flag, 0 / 1 (I32)
    L_X87TAG = 29,        // bit j: ST slot j (relative to the unit entry's TOP) empty (I32)
    L_FSW = 30,           // x87 status word without TOP (X87S: lazy, step 6b; L_FSWI and L_XS* after lower_x87)
    L_FOP = 31,           // x87 last opcode (I32)
    L_FIP = 32,           // x87 last instruction pointer (I32)
    L_FDP = 33,           // x87 last data pointer (I32)
    L_FCS = 34,           // x87 last instruction / data selectors (I32)
    L_FDS = 35,
    // after flags lowering (lower.h): the lazy record's parts and the arithmetic EFLAGS bits under it (I32)
    L_LFK = 36,           // Cpu::lf_kind
    L_LFA = 37, L_LFB = 38, L_LFR = 39,
    L_EFL = 40,           // Cpu::eflags & F_ARITH
    // MMX (the x87 register file by physical register, as the interpreter's Simd::mm): + 2i MMi bits 31..0, + 2i + 1
    // bits 63..32 (I32), st[i].sig only. A unit uses these or the x87 locations, not both (the backend refuses the mix)
    L_MM = 41,
    L_MMXS = 57,          // Cpu::fpu.top | Cpu::fpu.empty << 8 (every MMX instruction: 0, emms: 0xFF00) (I32)
    // bit i: MMi was written (Simd::set_mm sets st[i].se = 0xFFFF). Reads as 0; writing it back sets se = 0xFFFF for
    // the bits set. Kept apart from L_MM so that every MMX location writes back exactly what it read (no se change
    // for an unwritten register): loops keep MMX values in registers (step 3) (I32)
    L_MMSE = 58,
    // after lower_x87 (step 6b): the status word's parts (ir_interp.h X87Lazy). L_FSWI: the word b (Cpu::fpu.sw, I32);
    // L_XSS: the sum of |errors| (PE when nonzero), L_XSE / L_XSV: the last error and its reference (C1) (F64). State
    // maps list them in this order: a writeback sets sw = b, then ORs PE, then C1 from e (kept) and v
    L_FSWI = 59,
    L_XSS = 60, L_XSE = 61, L_XSV = 62,
    L_N = 63
};

// x87 (F64 values, exact as doubles under the lift's guards: x87/fast.cpp's rules)
// Kinds (aux) of FErrV / FBad: the operation r = a op b after reversed forms are swapped
enum FKind : uint8_t { FK_ADD = 0, FK_MUL = 1, FK_SUB = 4, FK_DIV = 6, FK_SQRT = 8, FK_TOF32 = 9, FK_TOINT = 10 };

enum class Op : uint8_t {
    // structure
    Mark,      // aux: eip of the guest instruction that starts here (Ty::None)
    Param,     // a block parameter (SSA form); aux: its index
    Const,     // imm (I32)
    Get,       // aux: Loc; the location's current value
    Put,       // aux: Loc; a: the new value (Ty::None)
    SegBase,   // aux: segment register index (Cpu::segbase), I32
    SegSel,    // aux: segment register index: its selector (Cpu::sel), I32
    // I32 arithmetic (8 / 16-bit forms mask or extend explicitly)
    Add, Sub, And, Or, Xor, Shl, Shr, Sar, Rol, Ror, Mul, MulHU, MulHS, Not, Neg,
    Zx8, Zx16, Sx8, Sx16,
    Eq, Ne, LtU, LtS, LeU,  // comparisons: 1 or 0
    Clz, Ctz,  // count leading / trailing zeros (32 for 0)
    Bswap,
    DivU, RemU, DivS, RemS,  // a:b (high:low, 64 bits) by c; the quotient / remainder (callers Trap the faulting cases)
    DivSBad,   // 1 if a:b / c faults as idiv (c == 0 or the quotient leaves 32 bits)
    Select,    // a ? b : c (I32 or FLAGS)
    // flags
    Flags,     // aux: lazy kind (LF_* << 2 | log2 size); a, b, c: the record's a, b, r; d: the flags before (FLAGS)
    Cond,      // aux: condition code 0..15; a: FLAGS; 1 if it holds, else 0 (I32)
    FlagsBits, // aux: mask of EFLAGS bits; a: their new values (EFLAGS layout); d: the flags before (FLAGS)
    FlagsRead, // a: FLAGS; the arithmetic EFLAGS bits (I32)
    // lowered flags (lower.h: no FLAGS values left; a record is kind, a, b, r and the EFLAGS bits e under it)
    CondK,     // aux: cc | kind << 4 (a constant kind, not 0); a, b, c: the record's a, b, r; d: e. 1 if cc holds
    CondE,     // aux: cc; a: arithmetic EFLAGS bits. 1 if cc holds
    FlagsMat,  // a: kind, b, c, d: the record's a, b, r; imm: the Val of e. The arithmetic EFLAGS bits (materialize);
               // aux 1: only the result's CF is used
    // memory
    Load,      // aux: size 1 / 2 / 4 | class << 8; a: address. Zero-extended (I32)
    Store,     // aux: size | class << 8; a: address, b: value (Ty::None)
    // x87 (F64)
    FAdd, FSub, FMul, FDiv, FSqrt, FNeg, FAbs,
    FBad,      // aux: FKind (FK_ADD..FK_SQRT); a, b, c = r: 1 if the double result is not the x87's (guard) (I32)
    FFromF32,  // a: single bits -> F64
    FFromF64,  // a: high word, b: low word -> F64
    FFromI32,  // a (signed) -> F64
    FFromI64,  // a: high word, b: low word (signed) -> F64 (the lift guards |v| <= 2^53)
    FToF32,    // a: F64 -> single bits (round to nearest)
    FHi, FLo,  // a: F64 -> its bits' high / low word
    FRoundI,   // a: F64, b: the control word: a rounded to an integer by its RC (F64)
    FToI32,    // a: an integral F64 in range -> I32
    FToI64Hi, FToI64Lo,  // a: an integral F64 in range -> the int64's high / low word
    FCmp,      // a, b: F64. aux 0: C3 C2 C0 as in the status word; aux 1: ZF CF as in EFLAGS (fcomi) (I32)
    FOk,       // a: F64: 1 if a normal double or zero (I32). An x87 slot's Get gives a NaN when the register does not
               // hold a double exactly, so "full and exact" = tag clear and FOk of the Get
    X87Base,   // the unit entry's TOP (I32, 0..7)
    // checks (I32 0 / 1, guards)
    F32Bad,    // a: single bits: NaN, infinity or denormal
    F64Bad,    // a: high, b: low: NaN, infinity or denormal
    F32StBad,  // a: F64, b: its single bits: the store overflows or underflows
    I64Big,    // a: high, b: low: |v| > 2^53
    FRangeBad, // aux: 2 / 4 / 8; a: F64 outside what fist of that size takes
    // the lazy status word (step 6b, ir_interp.h X87Lazy)
    FErrV,     // aux: FKind; a, b, c = r as FErr: the rounding error itself (F64, ir_ferr_value)
    X87St,     // -> X87S. aux 0: a: X87S, an op that does not round (C1 cleared); 1: a, b: the error, c: its reference
               // (F64); 2: a, b: C3 C2 C0 (I32, a compare); 3: a: a whole word (I32)
    X87Mat,    // -> I32 the word. aux 0: a: X87S; aux 1 (after lower_x87): a: b (I32), b: s, c: v, d: e (F64)
    // SSE (V128: four 32-bit lanes, lane 0 = the low dword)
    VLoad,     // aux: class << 8; a: address -> V128 (16 bytes)
    VStore,    // aux: class << 8; a: address, b: V128
    VLane,     // aux: lane; a: V128 -> I32
    VMake,     // a, b, c, d: lanes 0..3 (I32) -> V128
    VAnd, VOr, VXor, VAndN,  // a, b: V128 (andn: ~a & b)
    VFArith,   // aux: VK_* | VK_SS (lane 0 only, lanes 1-3 of a kept); a, b: V128 -> V128 (single precision, nearest)
    VFErr,     // aux as VFArith; a, b, c = r: MXCSR PE if a lane rounded (I32)
    VFBad,     // aux as VFArith; a, b, c = r: 1 if a lane is not what the guest computes (guard: x86 comp_sse rules)
    // control inside a block
    Trap,      // aux: eip; a: I32. If a != 0 the instruction at eip (nothing of it done yet) runs in the interpreter
               // on canonical state and the unit is left after it (faults: #DE, ...); imm: the opcode (statistics,
               // bits 0-12) | its GuardKind << 16 (measurement)
    // anything else: every location canonical before and after
    Interp,    // aux: eip; the interpreter runs that one instruction
    Helper,    // aux: helper id (H_*); imm: eip; a host routine runs the instruction at eip (string operations ...)
};

// VFArith kinds
enum VKind : uint8_t { VK_ADD = 0, VK_SUB = 1, VK_MUL = 2, VK_DIV = 3, VK_MIN = 4, VK_MAX = 5, VK_SS = 16 };

// helpers (Op::Helper aux): host routines for whole instructions on canonical state
enum HelperId : uint8_t { H_REP_MOVS = 0, H_REP_STOS = 1, H_STRING = 2 };

// memory access classes (Load / Store aux >> 8): what the backend may assume about the address
enum MemClass : uint8_t { M_ANY = 0, M_STACK = 1, M_SEG = 2 };

struct Inst {
    Op op = Op::Const;
    Ty ty = Ty::None;
    uint32_t aux = 0;
    uint32_t imm = 0;
    Val a = 0, b = 0, c = 0, d = 0;
};

// a block's terminator
enum class End : uint8_t {
    Jump,          // to block `t` with `targs`
    Branch,        // `v` != 0: block `t` with `targs`, else block `f` with `fargs`
    Call,          // to guest `target` (return address pushed); its return continues at block `f` (canonical state)
    IndirectCall,  // to the value `v` (pushed as Call); continues at block `f`
    Return,        // to the value `v` (popped)
    IndirectJump,  // to the value `v` (a switch: one of the unit's blocks, else leaves)
    InterpNext,    // the block's last Interp decided the next eip
    Exit,          // leave the unit at guest `target`
};

struct Term {
    End end = End::Exit;
    Val v = 0;
    int t = -1, f = -1;              // block indices
    std::vector<Val> targs, fargs;   // SSA form: arguments for t's / f's parameters
    uint32_t target = 0;             // guest address (Call, Exit; Jump / Branch: t's eip, for printing)
};

struct IrBlock {
    uint32_t eip = 0;
    std::vector<Val> params;  // SSA form: Param values
    std::vector<Val> body;    // instructions, in order
    Term term;
    uint32_t ninsn = 0;       // guest instructions
    int8_t top_in = 0;        // x87 TOP at its start relative to the unit entry's, as the lift assumes it (a block
                              // entered from outside: the slots' base is Cpu's TOP minus this)
};

struct IrFunc {
    uint32_t entry = 0;
    std::vector<Inst> insts;              // Val v is insts[v - 1]
    std::vector<IrBlock> blocks;          // blocks[0] is the entry
    std::map<uint32_t, int> block_at;     // guest eip -> block index (blocks entered at a guest address)
    bool ssa = false;                     // SSA form (values cross blocks)
    // SSA form: state maps (Mark imm = index + 1): the locations whose current values are not in Cpu at that
    // instruction, and those values (a guard or fault in the instruction writes them back first)
    std::vector<std::vector<std::pair<uint16_t, Val>>> maps;
    uint32_t guest_insns = 0, interp_insns = 0;
    // step 5c: direct call targets whose code reads no flag before writing them all (tier 1's scan): a Call there
    // leaves the flags as they are (no writeback), as tier 1 does
    std::map<uint32_t, uint32_t> call_flags;

    const Inst &at(Val v) const { return insts[v - 1]; }
    Inst &at(Val v) { return insts[v - 1]; }
    Val add(const Inst &i)
    {
        insts.push_back(i);
        return (Val)insts.size();
    }
    int block_index(uint32_t eip) const
    {
        auto it = block_at.find(eip);
        return it == block_at.end() ? -1 : it->second;
    }
};

// the type an op produces (Inst::ty is set by the builder; verify checks it)
Ty result_type(Op op, uint32_t aux);
// "" if f is well formed (types, operands defined before use, block-local values in state form, dominance of
// definitions in SSA form, terminators and their arguments), else the first problem
std::string verify(const IrFunc &f);
std::string to_text(const IrFunc &f);  // tests and debugging
// blocks[i]'s immediate dominator (block 0: itself; unreachable blocks: -1)
std::vector<int> immediate_dominators(const IrFunc &f);
std::vector<int> successors_of(const IrFunc &f, int b);
Ty location_type(uint32_t loc);  // the type of a location's value

// what a Trap checks (Trap imm >> 16; measurement only: nothing decides on it)
enum GuardKind : uint8_t {
    G_OTHER = 0, G_TOP, G_TAG, G_FULL /* tag + value class */, G_CW, G_RESULT /* FBad */, G_LOAD /* F32Bad / F64Bad */,
    G_STORE /* F32StBad */, G_INT64 /* I64Big / FRangeBad */, G_DIV, G_ALIGN, G_MXCSR, G_VF, G_N
};

}  // namespace funit
}  // namespace x86
