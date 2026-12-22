// The tier seam: where compiled code comes from. Jit (jit.cpp) owns the code area, the block map (lookup), page
// tracking (invalidate), links between blocks (link / drop) and the dispatcher (Jit::run); a tier turns the guest
// code at one eip into a Block in the code area. Tier 1 (Compiler, one block at a time: compile.cpp and the comp_*
// files) is the only tier; Jit::compile calls it and then registers the block.
// A second tier would plug in next to Tier1::compile and keep to:
//  - abi.h: the block-boundary contract (guest registers in r14-r21, flags as live_out says, x87 state, exits
//    through Jit::exit_ with an EXIT_* code);
//  - block.h: what a Block fills in (code, words, ninsn, end, first_end, dep_ranges, exits);
//  - the code area: code from j.code_.base + j.code_.used; the tier advances code_.used by what it keeps.
// There are no hotness counters and no EXIT_HOT yet: they would change the generated code.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "jit/jit.h"
#include "jit/funit/ir.h"
#include "jit/funit/discover.h"

namespace x86 {
namespace jit {

// tier 1's flag scan (compile.cpp): the flags the code at addr may read before writing them all; the bytes it decoded
// (offsets into ram) are added to ranges
uint32_t live_flags_at(Cpu &c, uint8_t *ram, uint32_t ram_size, uint32_t addr, std::vector<std::pair<uint32_t, uint32_t>> &ranges);

struct Tier1 {
    // compile the block at b->eip into the code area; false: nothing kept (the interpreter runs the instruction)
    static bool compile(Jit &j, Cpu &c, Jit::Block *b);
};

// tests (tests/ppc/funit_op_test.cpp): when set, a unit's IR comes from here (state form, as the lift makes it)
// instead of the lift; false: refused as a lift failure. nullptr in the emulator
extern bool (*g_funit_test_ir)(uint32_t entry, funit::IrFunc &f);

// function units (funit/unit.cpp): the guest function entered at b->eip as one Block; false: nothing kept (tier 1)
struct Tier2 {
    static bool compile(Jit &j, Cpu &c, Jit::Block *b);
    // OLIVE_FUNIT=2 (funit/backend.cpp): a promoted, flags-lowered unit as code; ret_sites: blocks entered from
    // outside besides the entry (aliases). false: refused (*why), nothing kept
    // an unmasked load of a unit (Jit::fm_direct): when it keeps meeting the mirror, the unit entered at `unit` goes
    static void direct_site(Jit &j, const uint32_t *site, uint32_t eip, uint32_t unit) { j.direct_sites_[(uint32_t)(uintptr_t)site] = {eip, nullptr, unit}; }
    static bool backend(Jit &j, Cpu &c, Jit::Block *b, funit::IrFunc &f, std::vector<uint32_t> &ret_sites, const char **why);

    // step 5b: the backend in two parts. prepare: the phases before emit (the IR only: may run on the worker);
    // emit: into the code area (core 1, the codegen core)
    struct Prep;
    struct PrepDel { void operator()(Prep *p) const; };
    typedef std::unique_ptr<Prep, PrepDel> PrepPtr;
    static PrepPtr prep_for(Jit &j, funit::IrFunc &f);  // core 1: fixes what the backend reads of Jit
    static bool prepare(Prep &p, std::vector<uint32_t> &ret_sites, std::string &why, uint64_t *bticks);
    static bool emit(Jit &j, Cpu &c, Jit::Block *b, Prep &p, std::vector<uint32_t> &ret_sites, std::string &why, uint64_t *bticks);

    // step 5b: a unit built off core 1 (funit/unit.cpp, funit/worker.cpp). request (core 1, at the hot trigger):
    // scan, checks, a copy of the guest bytes; build (worker): lift .. allocate on the copy; install (core 1, in
    // Jit::compile): the bytes unchanged, then emit and register as Tier2::compile does
    struct Job {
        uint32_t entry = 0;
        funit::Function fn;
        struct Range { uint32_t a; std::vector<uint8_t> bytes; };
        std::vector<Range> snap;  // guest bytes the lift may read, by address
        std::map<uint32_t, uint32_t> call_flags;  // step 5c: direct call target -> flags its code may read (tier 1's scan)
        std::vector<Range> flag_bytes;            // the bytes those scans decoded (Range::a: offset into ram)
        funit::IrFunc ir;
        bool opt = true;          // step 6a: funit::optimize after the flags lowering (Jit::fu_opt)
        bool noguard = false;     // measurement only (Jit::fu_noguard): guards removed (exact only where none fires)
        std::vector<uint32_t> guard_keep;  //   except at these eips (Jit::fu_guard_keep)
        std::vector<uint32_t> rs;
        PrepPtr prep;
        bool ok = false;
        int why_slot = -1;        // Stats::unit_ir_why index when refused
        std::string why;
        uint64_t ticks[6] = {}, bticks[6] = {};
    };
    static Job *request(Jit &j, Cpu &c, uint32_t entry);  // nullptr: no unit here (tier 1 stays)
    static void build(Job &jb);
    static void scan_call_flags(Jit &j, Cpu &c, Job &jb);  // step 5c, core 1: Job::call_flags / flag_bytes
    static bool install(Jit &j, Cpu &c, Jit::Block *b, Job &jb);
};

}  // namespace jit
}  // namespace x86
