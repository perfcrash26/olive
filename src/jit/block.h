// A compiled block: the guest code it came from (pages, decoded instructions, the successor bytes its flag
// liveness read), its generated code, its exits (patched branches to linked blocks) and the profile notes the
// reports and the sampler read. Owned by Jit (jit.cpp: compile / link / drop / invalidate).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <deque>
#include <utility>
#include <vector>

#include "cpu/x86_decode.h"
#include "jit/jit.h"
#include "jit/ppc_asm.h"

namespace x86 {
namespace jit {

struct Jit::Block {
    // funit IR units (step 5a): a site where generated code leaves through the shared deopt routine (jit.cpp
    // emit_trampoline, funit/backend.cpp h_deopt): its state map as (location, where the value is), then
    // optionally one instruction in the interpreter, then the exit
    struct DeoptEnt { uint16_t loc; uint8_t kind; uint8_t reg; uint32_t imm; };  // kind: DE_*
    enum : uint8_t { DE_GPR = 0, DE_SPILL = 1, DE_CONST = 2, DE_FPR = 3, DE_FSPILL = 4 };
    struct DeoptSite {
        uint32_t eip = 0, code = 0;   // Cpu::eip and the exit code (no instruction)
        int32_t back = 0;             // budget added back before the exit
        const Insn *in = nullptr;     // a failed guard: the interpreter runs this instruction first
        int32_t exact_add = 0;        //   with exact budget = budget + exact_add (h_interp), then back, then
                                      //   EXIT_FAULT / EXIT_DISPATCH by its result
        Block *owner = nullptr;       // the unit (h_interp's running block)
        std::vector<DeoptEnt> map;
    };
    std::deque<DeoptSite> deopt;      // stable addresses: generated code holds them
    uint32_t eip = 0, end = 0, ninsn = 0;
    uint32_t first_end = 0;  // end of the first code segment (followed jumps add segments to dep_ranges)
    uint32_t *code = nullptr;
    uint32_t words = 0;
    bool valid = true, tracked = false;
    uint32_t page_lo = 0, page_hi = 0;  // RAM pages the guest code came from
    uint32_t execs = 0;                 // profile mode
    bool poll = false;                  // I10: a busy-wait candidate (poll_block): its samples count as guest spin
    uint16_t mf[5] = {};                // memory accesses compiled by form: fastmem, hoisted, segment, checked, ea() (profile report)
    uint16_t nst = 0;                   // stores compiled (profile report: stores executed)
    // profile mode: one note per x87 run (len = its instructions) and per x87 instruction compiled outside a run
    // (len = 0, cand = the run that could have started there); end_* = the instruction that ended the run, why = X87W_*
    struct X87Note {
        uint16_t op, end_op;  // 0x1FF opcode forms
        uint8_t sub, end_sub; // x87: reg, plus 8 and rm << 4 when mod == 3
        uint8_t len, cand, why;
    };
    std::vector<X87Note> x87n;
    // pc_map (sampler): each guest instruction's first code word and its opcode (0x1FF form), and where the body
    // ends (after it: cold paths, deferred slow paths, exit stubs)
    std::vector<std::pair<uint16_t, uint16_t>> pc_ops;
    std::vector<std::pair<uint16_t, uint32_t>> pc_eip;  // with pc_map: code word -> the guest instruction from there (code dumps)
    uint32_t body_end = 0;
    bool ir = false;                    // an IR unit (funit/backend.cpp); its stubs between the bodies, in words:
    std::vector<std::pair<uint32_t, uint32_t>> cold;  //   [start, end) per stub run (sampler: body vs stubs)
    std::vector<PurpRec> purp;          // debugging (Jit::purp_on): what the words from each offset are for (Purp)
    std::vector<Insn> insns;            // decoded instructions (interpreter fallbacks run these)
    std::vector<std::pair<uint32_t, uint32_t>> dep_ranges;  // successor bytes (RAM offsets) the flag liveness read
    std::vector<uint32_t> dep_pages;
    std::vector<uint16_t> ops;
    struct Exit {
        Block *owner = nullptr;
        uint32_t *slot = nullptr, *stub = nullptr;
        uint32_t target = 0;
        Block *linked = nullptr;
    };
    // the final branch's two, plus side exits (H1: at most 2 side jccs a block); a function unit (funit/unit.cpp) sizes
    // it before compiling (generated code holds Exit addresses: it never grows after)
    std::vector<Exit> exits = std::vector<Exit>(4);
    unsigned nexits = 0;
    uint32_t probe[2] = {};  // H1: a probing block's final jcc: executions taken / not taken (generated code counts)
    uint32_t probe_eip = 0;  // that jcc's address (0: not probing)
    std::vector<Exit *> incoming;
    uint32_t hot = 0;                 // funit: entries left before this tier-1 block at a function entry asks for its unit
    Block *alias_of = nullptr;        // funit: a basic block of this unit entered from outside (code inside the unit's)
    std::vector<Block *> aliases;     // funit: this unit's aliases (dropped with it)
    std::vector<uint32_t> fu_excluded;  // funit: its function's basic blocks that had not run (tier 1 there rebuilds the unit)
    // funit 3a (jitprof): per basic block its body words, executions (generated code counts) and the flag-record
    // stores at its end; reserved before compiling (code holds the addresses)
    struct UnitBB { uint32_t eip, words, execs, flush_words, n; };
    std::vector<UnitBB> ubbs;
};

// field offsets generated code reads (the inline lookup of dynamic exits)
static const uint32_t BLOCK_EIP = offsetof(Jit::Block, eip), BLOCK_CODE = offsetof(Jit::Block, code);

// debugging (Jit::purp_on): record the purposes of the words emitted into v from base on (purp_set), until purp_end
void purp_begin(std::vector<PurpRec> *v, const uint32_t *base);
void purp_end();

}  // namespace jit
}  // namespace x86
