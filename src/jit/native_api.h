// The JIT's interface for native routines and API skips: guest code that the JIT recognizes (an entry address plus
// its first 16 bytes) and replaces by host code. The JIT owns the mechanism and knows no title: the routines and
// their tables live in src/hle (library natives: XDK / Bink code shared by the titles built with that library;
// title natives: src/titles/<title>/), and the machine installs the running title's tables
// (Jit::install_natives / install_api_skips, from src/titles/title.h).
//
// A native runs with the same results as the guest code, bit for bit (registers, lazy flags, x87 / MMX, XMM, MXCSR,
// guest RAM), or refuses (returns 0) before changing anything: the compiled guest code then runs. NATIVE_NOT_EXACT
// marks the exceptions (API-level replacements such as native Bink): never self-checked, off by default.
#pragma once
#include <stdint.h>

#include "cpu/x86_cpu.h"

namespace x86 {
namespace jit {

// a native's return: 0 = refused (the guest code runs); N_AS_BLOCK = done, charged as the entry block's instructions
// (the old accounting, kept so its hashes stay); else the guest instructions it stood for (charged exactly)
constexpr uint32_t N_AS_BLOCK = ~0u;
using NativeFn = uint32_t (*)(Cpu &c, uint32_t budget);

enum : uint32_t {
    NATIVE_NOT_EXACT = 1,    // API-level, not bit-exact: never compared with the interpreter (nativecheck)
    NATIVE_DEFAULT_OFF = 2,  // off unless its group or name is switched on (Jit::native_switch)
    NATIVE_JUMP_TARGET = 4,  // at a loop head that jmps reach: a superblock never follows a jmp into it (each pass enters);
                             // installed but off, the same (block shapes, and so where a slice's last block ends, stay)
};

// one native routine. group: a dotted switch family (e.g. "title", "title.sub", "bink"); switching a group
// off also switches off the groups under it, switching one on (NATIVE_DEFAULT_OFF entries) needs the exact group or
// the name. tree: guest code ranges {lo, hi, FNV-1a of the bytes} the routine stands for beyond its 16-byte
// signature (a call tree): checked when a block is compiled, and the block depends on them (a rewrite drops it)
struct NativeDesc {
    const char *name;
    const char *group;
    uint32_t eip;
    uint8_t sig[16];
    NativeFn fn;
    uint32_t flags = 0;
    uint32_t check_calls = 12;  // nativecheck: how many first calls are compared with the interpreter
    const uint32_t (*tree)[3] = nullptr;
    uint32_t tree_n = 0;
};

// T3a API skip: at a D3D state call's entry (signature checked), a call that would store the value the state already
// holds returns at once (ret pop), charged a fixed count of guest instructions (only when it fits the slice). Not
// hash-exact (virtual time moves by the charge's error; the push buffer gets fewer commands): judged by frame
// comparison. bit: the run key apiskip bit that enables it (its stats slot is the bit's position).
//   STATE_TABLE   index = [esp + 4] (index_from 0) or ecx * 32 + edx (1); index < bound, else the call runs;
//                 value = [esp + value_arg]; equal to [table + 4 * index]: skipped, charge (charge_hi when
//                 index >= split, split 0: always charge)
//   DEVICE_FIELD  value = [esp + value_arg]; equal to [[table] + field]: skipped, charge
//   ALWAYS        ceiling, TIMING ONLY (the call's work is missing): always returns, charge
//   INPUTS_SAME   the argument ([esp + value_arg], or ecx with index_from 1: a thiscall's this) == arg and the
//                 guest bytes in ranges equal the copy taken when the call last ran: skipped, charge. A miss copies
//                 the inputs, then the call runs; a call with another argument forgets the copy (it changes state
//                 the skip does not see). For calls whose inputs almost always repeat (D3DW input watch) and whose
//                 work is pushing those inputs again. extra (optional): derived input words (terms) and a memo:
//                 with ret_site set, a miss also saves the argument at [esp + ret_arg] and marks the copy pending;
//                 at ret_site (the call's return address; ret_sig checked) the copy becomes valid only when every
//                 input still equals it (the call's own stores stayed a fixed point of its inputs) and eax equals
//                 the saved argument. A hit then also sets eax = [esp + ret_arg]. For flush handlers that return
//                 the dirty word they were given and whose only other store is to an input word. clear_at: entry
//                 addresses of routines that overwrite the same GPU state; entering one drops the copy
// one derived input word: value = [addr] (or [[addr] + off] with TERM_DEREF), & mask, then with TERM_ZERO 1 when the
// value is zero, else 0 (a pointer the call only tests for null). TERM_GATE: a zero value means the call does
// nothing (its early exit): it runs, the copy stays (so a skip is always the full path, charged as such)
struct ApiSkipTerm {
    enum : uint8_t { TERM_DEREF = 1, TERM_ZERO = 2, TERM_GATE = 4 };
    uint32_t addr;
    int16_t off;
    uint8_t flags;
    uint32_t mask;
};
struct ApiSkipExtra {
    const ApiSkipTerm *terms;
    uint8_t terms_n;
    uint32_t ret_site;  // 0: no memo
    uint8_t ret_sig[16];
    uint8_t ret_arg;
    // entries of other routines that push the same GPU state (e.g. another program load into the same slots): entering
    // one drops the copy, so the next call runs (dropping is always safe: no signature needed)
    const uint32_t *clear_at = nullptr;
    uint8_t clear_n = 0;
};
struct ApiSkipDesc {
    enum Kind : uint8_t { STATE_TABLE, DEVICE_FIELD, ALWAYS, INPUTS_SAME };
    const char *name;
    uint32_t eip;
    uint8_t sig[16];
    unsigned bit;
    Kind kind;
    uint8_t pop;  // argument bytes the call's ret pops
    uint8_t index_from = 0, value_arg = 4;
    uint32_t bound = 0, table = 0, field = 0, split = 0;
    uint16_t charge = 0, charge_hi = 0;
    const uint32_t (*ranges)[2] = nullptr;  // INPUTS_SAME: guest {address, bytes} (word multiples; each check word costs a load pair)
    uint8_t ranges_n = 0;
    uint32_t arg = 0;  // INPUTS_SAME: the argument value the skip accepts (0, or the device for a flush handler)
    const ApiSkipExtra *extra = nullptr;  // INPUTS_SAME: derived inputs and the memo
};
constexpr unsigned API_SKIP_SLOTS = 16;  // apiskip bits 1 .. 1 << 15

// what native bodies may use from the JIT
int native_page_kind(uint32_t ram_off);                 // 0 plain RAM, 1 JIT code (refuse the store), 2 a write watch only
void native_invalidate(uint32_t ram_off, uint32_t len);  // after a store to a watched page (as the compiled store path)
void native_spin_hint();  // the thread is busy-waiting: the scheduler may skip guest time to the next event (spin skip)

}  // namespace jit
}  // namespace x86
