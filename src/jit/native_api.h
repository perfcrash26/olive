// The JIT's interface for native routines and API skips: guest code that the JIT recognizes (an entry address plus
// its first 16 bytes) and replaces by host code. The JIT owns the mechanism and knows no title: the routines and
// their tables live in src/hle (library natives: XDK / Bink code shared by the titles built with that library;
// title natives: src/hle/titles/<title>.cpp), and the machine installs the running title's tables
// (Jit::install_natives / install_api_skips, from src/hle/titles.h). docs/JIT.md "Natives and API skips".
//
// A native runs with the same results as the guest code, bit for bit (registers, lazy flags, x87 / MMX, XMM, MXCSR,
// guest RAM), or refuses (returns 0) before changing anything: the compiled guest code then runs. NATIVE_NOT_EXACT
// marks the exceptions (API-level replacements such as native Bink): never self-checked, off by default.
#pragma once
#include <stdint.h>

#include "common/bink_api.h"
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
};

// one native routine. group: a dotted switch family ("halo", "halo.setrs", "mv.batch2", "bink"); switching a group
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
//   INPUTS_SAME   [esp + value_arg] == 0 and the guest bytes in ranges equal the copy taken when the call last ran:
//                 skipped, charge. A miss copies the inputs, then the call runs; a call with a nonzero argument
//                 forgets the copy (it changes state the skip does not see). For calls whose inputs almost always
//                 repeat (D3DW input watch) and whose work is pushing those inputs again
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
    const uint32_t (*ranges)[2] = nullptr;  // INPUTS_SAME: guest {address, bytes} (word multiples, 256 bytes at most)
    uint8_t ranges_n = 0;
};
constexpr unsigned API_SKIP_SLOTS = 16;  // apiskip bits 1 .. 1 << 15

// what native bodies may use from the JIT (set by the frontend through Jit::native_env)
struct NativeEnv {
    bool dcbz = true;                       // whole destination lines with dcbz in the copy natives (marker nonativedcbz)
    bool prefetch = false;                  // natives that can prefetch their lines at entry do (marker setvspf)
    const olive::bink::Hooks *bink = nullptr;  // the native Bink decoder (marker binknative)
};
const NativeEnv &native_env();
int native_page_kind(uint32_t ram_off);                 // 0 plain RAM, 1 JIT code (refuse the store), 2 a write watch only
void native_invalidate(uint32_t ram_off, uint32_t len);  // after a store to a watched page (as the compiled store path)

}  // namespace jit
}  // namespace x86
