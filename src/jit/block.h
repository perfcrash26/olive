// A compiled block: the guest code it came from (pages, decoded instructions, the successor bytes its flag
// liveness read), its generated code, its exits (patched branches to linked blocks) and the profile notes the
// reports and the sampler read. Owned by Jit (jit.cpp: compile / link / drop / invalidate).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <utility>
#include <vector>

#include "cpu/x86_decode.h"
#include "jit/jit.h"

namespace x86 {
namespace jit {

struct Jit::Block {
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
    uint32_t body_end = 0;
    std::vector<Insn> insns;            // decoded instructions (interpreter fallbacks run these)
    std::vector<std::pair<uint32_t, uint32_t>> dep_ranges;  // successor bytes (RAM offsets) the flag liveness read
    std::vector<uint32_t> dep_pages;
    std::vector<uint16_t> ops;
    struct Exit {
        Block *owner = nullptr;
        uint32_t *slot = nullptr, *stub = nullptr;
        uint32_t target = 0;
        Block *linked = nullptr;
    } exits[4];  // the final branch's two, plus side exits (H1: at most 2 side jccs a block)
    unsigned nexits = 0;
    uint32_t probe[2] = {};  // H1: a probing block's final jcc: executions taken / not taken (generated code counts)
    uint32_t probe_eip = 0;  // that jcc's address (0: not probing)
    std::vector<Exit *> incoming;
};

// field offsets generated code reads (the inline lookup of dynamic exits)
static const uint32_t BLOCK_EIP = offsetof(Jit::Block, eip), BLOCK_CODE = offsetof(Jit::Block, code);

}  // namespace jit
}  // namespace x86
