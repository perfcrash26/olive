// Function discovery for the function-unit compiler (design: scratch/olive-tier2-design.md, step 1). Guest x86
// only, no PowerPC. From entry points (the XBE entry and the call targets seen at run time) every function's blocks
// are found by following its control flow:
//  - a direct call starts another function (its target becomes an entry) and the path continues after the call;
//  - ret, an unresolved indirect jmp, int3 / hlt / ud2 end a path;
//  - jmp rel to another function's entry is a tail call (ends the path);
//  - jmp [table + reg*4] with the table in the image is a switch: its targets are blocks of the function.
// Read-only: nothing here changes how guest code runs.
#pragma once
#include <stdint.h>

#include <functional>
#include <map>
#include <set>
#include <vector>

namespace x86 {
namespace funit {

struct Block {
    uint32_t start = 0, end = 0;  // guest bytes [start, end)
    uint32_t ninsn = 0;
    std::vector<uint32_t> succ;  // successor blocks inside the function (their starts)
};

struct Function {
    uint32_t entry = 0;
    std::vector<Block> blocks;    // sorted by start
    std::vector<uint32_t> calls;  // direct call targets (sorted, unique)
    uint32_t ninsn = 0, bytes = 0;
    uint32_t indirect_calls = 0, indirect_jumps = 0, switch_tables = 0, tail_calls = 0, back_edges = 0, rets = 0;
    bool truncated = false;  // undecodable bytes, a jump into the middle of an instruction, or the size limit
    uint32_t trunc_at = 0;    // where (debugging)
};

// readable guest code: a pointer to n bytes at addr, or nullptr outside the code sections
using CodeBytes = std::function<const uint8_t *(uint32_t addr, uint32_t n)>;

class FunctionMap {
public:
    // every function reachable from the seeds (direct call targets found on the way are added)
    void build(const CodeBytes &code, const std::vector<uint32_t> &seeds);

    const std::map<uint32_t, Function> &functions() const { return fns_; }

    // one function alone (no map: a jmp anywhere stays inside it, calls are not followed)
    void scan_function(const CodeBytes &code, uint32_t entry, Function &f) { scan(code, entry, f, nullptr); }

    // the entry of the function whose block holds addr (the lowest entry if blocks are shared), or 0
    uint32_t owner(uint32_t addr) const;

private:
    void scan(const CodeBytes &code, uint32_t entry, Function &f, std::set<uint32_t> *new_calls);

    std::set<uint32_t> entries_;
    std::map<uint32_t, Function> fns_;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> blocks_;  // block start -> (end, owner entry)
};

}  // namespace funit
}  // namespace x86
