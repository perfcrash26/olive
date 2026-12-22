// Word purposes for the code dumps (ppc_asm.h Purp, Block::purp; D1 in scratch/olive-tier2-design.md): the seam
// programs (seam_progs.h: tier-1 callers, a tier-2 unit F) run twice on one Jit from the same states, recording off
// then on (flush_all between). Checks:
//  - recording emits nothing: the same blocks, each with the same words; only lis / ori may differ (host addresses:
//    blocks and exits are new objects after the flush);
//  - the records: off: none; on: start at word 0, offsets strictly rising and inside the block, purposes < P_N;
//  - coverage: these programs must produce the boundary purposes (budget, re-entry, exits, ret lookup, commits,
//    reloads) in tier 2 and budget / exits / ret lookup in tier 1.
//   tests/ppc/run.sh purp [cases]     prints "PURP: PASS" / "PURP: FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <vector>

#include "seam_progs.h"
#include "jit/block.h"

using namespace x86;
using namespace seam;

static jit::Jit J;

struct Snap {
    bool ir;
    std::vector<uint32_t> code;
    std::vector<jit::PurpRec> purp;
    uintptr_t at = 0;  // the block's code address (relative branches compare by where they land)
};

static std::map<uint32_t, Snap> run_all(long cases)
{
    rs = 7;  // the same states both times
    std::map<uint32_t, Snap> out;
    for (const Prog &p : progs()) {
        J.flush_all();
        for (long it = 0; it < cases; it++) {
            load(J, p);
            Cpu a;
            random_state(a, p);
            J.fu_refused_.clear();
            J.fu_hot_.insert(F);
            for (int k = 0; k < 20 && a.eip != STOP && a.fault == Fault::None; k++) J.run(a, 1000);
        }
        J.for_each_block([&](const jit::Jit::Block &b) {
            if (b.alias_of || !b.code) return;
            const uint32_t key = b.eip ^ (uint32_t)(&p - &progs()[0]) << 28;  // per program (same eips)
            out[key] = {b.ir, std::vector<uint32_t>(b.code, b.code + b.words), b.purp, (uintptr_t)b.code};
        });
    }
    return out;
}

// b / bc (relative) whose words differ: the same branch when the other fields match and it lands at the same address
// (a target in the block itself has the same word wherever the block sits). The two runs' blocks may sit at other
// addresses: Jit state kept across flush_all shifts the layout, recording or not (after F1b, three program-3 blocks
// moved 0x40 with recording off both times; their branches to a stub differed)
static bool same_branch(const Snap &a, const Snap &b, size_t w)
{
    const uint32_t x = a.code[w], y = b.code[w], op = x >> 26;
    if (op != y >> 26 || (op != 18 && op != 16) || (x & 2)) return false;  // relative b / bc only
    const uint32_t dm = op == 18 ? 0x03FFFFFCu : 0x0000FFFCu, sign = op == 18 ? 0x02000000u : 0x8000u;
    if ((x & ~dm) != (y & ~dm)) return false;
    auto land = [&](const Snap &s, uint32_t word) {
        int64_t d = word & dm;
        if (d & sign) d -= (int64_t)sign * 2;
        return (int64_t)s.at + (int64_t)w * 4 + d;
    };
    return land(a, x) == land(b, y);
}

static bool lis_or_ori(uint32_t w)
{
    const uint32_t op = w >> 26;
    return (op == 15 && ((w >> 16) & 31) == 0) || op == 24;  // addis rD, 0, imm (lis) / ori
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 40;
    map_ram();
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("PURP: FAIL (jit init)\n"); return 2; }
    J.funit = J.funit_ir = true;
    J.install_natives(&native_desc, 1);
    long fails = 0;
    J.purp_rec = false;
    const std::map<uint32_t, Snap> off = run_all(cases);
    J.purp_rec = true;
    const std::map<uint32_t, Snap> on = run_all(cases);
    unsigned seen[2][jit::P_N] = {};
    long nblocks = 0, nunits = 0;
    for (const auto &kv : off) {
        const auto o = on.find(kv.first);
        if (o == on.end()) { if (++fails <= 5) printf("PURP FAIL %08x: block only without recording\n", kv.first); continue; }
        const Snap &a = kv.second, &b = o->second;
        nblocks++, nunits += b.ir;
        if (!a.purp.empty()) { if (++fails <= 5) printf("PURP FAIL %08x: records with recording off\n", kv.first); }
        if (a.code.size() != b.code.size() || a.ir != b.ir) {
            if (++fails <= 5) printf("PURP FAIL %08x: %zu words off, %zu on\n", kv.first, a.code.size(), b.code.size());
            continue;
        }
        for (size_t w = 0; w < a.code.size(); w++)
            if (a.code[w] != b.code[w] && !(lis_or_ori(a.code[w]) && lis_or_ori(b.code[w]) && a.code[w] >> 16 == b.code[w] >> 16) && !same_branch(a, b, w)) {
                if (++fails <= 5) printf("PURP FAIL %08x word %zu: %08x off, %08x on\n", kv.first, w, a.code[w], b.code[w]);
                break;
            }
        if (b.purp.empty() || b.purp[0].w != 0) { if (++fails <= 5) printf("PURP FAIL %08x: no record at word 0\n", kv.first); continue; }
        for (size_t q = 0; q < b.purp.size(); q++) {
            const jit::PurpRec &r = b.purp[q];
            const bool bad = r.p >= jit::P_N || r.w >= b.code.size() || (q && r.w <= b.purp[q - 1].w);
            if (bad && ++fails <= 5) printf("PURP FAIL %08x record %zu: word %u purpose %u (of %zu words)\n", kv.first, q, r.w, r.p, b.code.size());
            if (!bad) seen[b.ir][r.p]++;
        }
    }
    if (on.size() != off.size()) printf("PURP FAIL %zu blocks off, %zu on\n", off.size(), on.size()), fails++;
    static const char *const names[jit::P_N] = {"body", "budget", "reentry", "commit_gpr", "commit_flags", "commit_fpu", "reload_gpr",
                                                "reload_flags", "reload_fpu", "exit", "ret_lookup", "helper", "interp", "guard", "x87_status"};
    for (int t = 0; t < 2; t++) {
        printf("PURP %s:", t ? "tier 2" : "tier 1");
        for (int p = 0; p < jit::P_N; p++) printf(" %s %u", names[p], seen[t][p]);
        printf("\n");
    }
    const int need2[] = {jit::P_BODY, jit::P_BUDGET, jit::P_REENTRY, jit::P_COMMIT_GPR, jit::P_COMMIT_FPU, jit::P_RELOAD_FPU, jit::P_EXIT,
                         jit::P_RET_LOOKUP};
    const int need1[] = {jit::P_BODY, jit::P_BUDGET, jit::P_EXIT, jit::P_RET_LOOKUP};
    for (int p : need2)
        if (!seen[1][p]) printf("PURP FAIL tier 2 never tagged %s\n", names[p]), fails++;
    for (int p : need1)
        if (!seen[0][p]) printf("PURP FAIL tier 1 never tagged %s\n", names[p]), fails++;
    if (!nunits) printf("PURP FAIL no tier-2 unit compiled\n"), fails++;
    printf("PURP %ld blocks (%ld units) compared, %ld failures\n", nblocks, nunits, fails);
    printf("PURP: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
