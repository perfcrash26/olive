// Engines for like-for-like routine checks and timings: the same guest routine from the same state through tier 1,
// tier 2 (an IR unit at the routine's entry) and either with the natives on. Shared by tests/ppc/jit_block_check.cpp
// (bit for bit against the interpreter, offline) and frontends/wiiu/bench/blocks.cpp (timed on the console), so both
// harnesses select an engine the same way.
#pragma once
#include <stdint.h>

#include "jit/jit.h"

namespace x86 {
namespace jit {

enum class Engine { T1, T2, T1N, T2N };
constexpr Engine ENGINES[] = {Engine::T1, Engine::T2, Engine::T1N, Engine::T2N};
inline const char *engine_name(Engine e)
{
    switch (e) {
    case Engine::T1: return "t1";
    case Engine::T2: return "t2";
    case Engine::T1N: return "t1n";
    default: return "t2n";
    }
}
inline bool engine_tier2(Engine e) { return e == Engine::T2 || e == Engine::T2N; }
inline bool engine_natives(Engine e) { return e == Engine::T1N || e == Engine::T2N; }

// the Jit's settings an engine changes, to put back after
struct EngineSave {
    bool funit, funit_ir, native_on, native_all;
    int fu_async;
    unsigned api_skip;
};
// select e for the routine at entry and drop all code: the natives are every installed one (native_all), or none
// (native_on off: the compiled guest code, callees included); the API skips are off (they are not exact: a skipped call
// differs from the interpreter's); tier 2 builds the IR unit on this core when the entry is
// first run. Tier 2 may still leave the routine to tier 1 (engine_unit_result)
inline EngineSave engine_set(Jit &j, Engine e, uint32_t entry)
{
    const EngineSave s{j.funit, j.funit_ir, j.native_on, j.native_all, j.fu_async, j.api_skip};
    j.funit = j.funit_ir = engine_tier2(e);
    j.fu_async = 0;
    j.api_skip = 0;
    j.native_on = j.native_all = engine_natives(e);
    j.fu_refused_.clear();
    j.fu_hot_.clear();
    if (engine_tier2(e)) j.fu_hot_.insert(entry);
    j.flush_all();
    return s;
}
inline void engine_restore(Jit &j, const EngineSave &s)
{
    j.fu_refused_.clear();
    j.fu_hot_.clear();
    j.funit = s.funit, j.funit_ir = s.funit_ir, j.native_on = s.native_on, j.native_all = s.native_all, j.fu_async = s.fu_async, j.api_skip = s.api_skip;
    j.flush_all();
}

// what tier 2 did with a routine, from the statistics before and after its run
enum class UnitResult { NONE, UNIT, LEAF, REFUSED };  // never asked; a unit; one basic block (tier 1 by policy); refused
struct UnitStats {
    uint64_t ir, refused;
    uint32_t leaf;
    explicit UnitStats(const Jit &j) : ir(j.stats.unit_ir), refused(j.stats.unit_refused), leaf(j.stats.unit_why[1]) {}
};
inline UnitResult engine_unit_result(const Jit &j, const UnitStats &before)
{
    const UnitStats now(j);
    return now.ir != before.ir ? UnitResult::UNIT : now.leaf != before.leaf ? UnitResult::LEAF
         : now.refused != before.refused ? UnitResult::REFUSED : UnitResult::NONE;
}

}  // namespace jit
}  // namespace x86
