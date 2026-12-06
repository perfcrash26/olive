// marker x87flow (H-A data: x87 values across blocks): every x87 run start and run commit the JIT compiles gets a site
// with its compile-time facts; generated code counts them. While x87flow is on, g_x87ch[0] (the "state still live"
// flag) holds 0x10000 | the last commit's site, bit 31 once the dispatcher or an inline lookup was crossed (a dynamic
// edge); readers of Cpu.fpu clear it (x87ch_break). A run start with the flag set counts the edge: the commit's
// site gets live_static / live_dyn and last_start, the start's site the same from its side. Sites are never reused (a
// flush compiles new ones); site 0 is "untracked" (the table is full). Counters are plain words the stats thread reads.
#pragma once
#include <stdint.h>

namespace x86 {
namespace jit {

struct X87FlowCount {
    uint32_t execs;        // run starts / commits executed
    uint32_t live_static;  // edges commit -> start with the flag set, no dynamic edge crossed
    uint32_t live_dyn;     // the same through the dispatcher / an inline lookup
    uint32_t last;         // start: the flag value (commit site) last seen; commit: the start site that last consumed it
};
struct X87FlowFact {
    uint32_t eip;     // the block
    uint16_t item;    // the run's first item (start) / the item after the run (commit)
    uint16_t pair;    // start: its own commit site; commit: its own start site (0: none)
    uint8_t nx;       // start: x87 instructions in the run
    uint8_t load;     // start: registers loaded at the entry (live into the run)
    uint8_t maxfpr;   // start: most value FPRs in use at once
    uint8_t why;      // start: what ended the run (X87W_*: 4 = the stack model, out of FPRs among others)
    uint8_t depth;    // commit: registers written back (values an allocator would keep in FPRs)
    uint8_t popped;   // commit: registers left empty
    uint8_t tail;     // commit: 1 the rest of the block holds no Cpu.fpu reader and it ends in a static exit (x87ceil)
    uint8_t block;    // 1 a block run (callee-saved FPRs), 0 a plain run
};
static const uint32_t X87FLOW_N = 32768;
extern X87FlowCount g_x87f_start[X87FLOW_N], g_x87f_commit[X87FLOW_N];
extern X87FlowFact g_x87f_sfact[X87FLOW_N], g_x87f_cfact[X87FLOW_N];
extern uint32_t g_x87f_nstart, g_x87f_ncommit;  // sites handed out (1-based: site 0 unused)
// the chain counters (jit_internal.h): [3 + kind] breaks by kind: fallback, helper, MMX, FSAVE family, dispatcher
// interpreter, run() exit, inline x87
extern uint32_t g_x87ch[16];

}  // namespace jit
}  // namespace x86
