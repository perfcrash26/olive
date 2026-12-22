// Function units, step 2b (design: scratch/olive-tier2-design.md): the guest function entered at a call target as
// one Block. Each of its basic blocks is compiled by tier 1's Compiler, unchanged, into one stream of code; a static
// exit to another basic block of the function is a direct branch (UnitCtx, emit_exits.h), so control stays in the
// unit without the dispatcher or block links. Every basic block charges its own instructions on entry (tier 1's
// budget check), so counts stay exact; its cold code and stubs follow it (branches stay short). The state at every
// basic block boundary is tier 1's (abi.h). Calls, returns and indirect jumps leave as in tier 1.
#include <stdint.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <set>
#include <vector>

#include "common/log.h"
#include "jit/block.h"
#include "jit/compiler.h"
#include "jit/funit/discover.h"
#include "jit/funit/lift.h"
#include "jit/funit/lower.h"
#include "jit/funit/promote.h"
#include "jit/ppc_asm.h"
#include "jit/tier.h"
#include "jit/x86_facts.h"

namespace x86 {
namespace jit {

// the time of a compile stage into Stats::unit_ir_ticks[k] (PowerPC hosts)
static inline uint64_t tb_now()
{
#if defined(__powerpc__) || defined(__PPC__)
    return __builtin_ppc_get_timebase();
#else
    return 0;
#endif
}
struct StageTimer {
    uint64_t *t;
    uint64_t t0 = tb_now();
    void next(int k) { const uint64_t n = tb_now(); t[k] += n - t0; t0 = n; }
};

// OLIVE_FUNIT=2, core 1: entry hooks tier 1 compiles (bench capture, API skip, native routines) stay the old way;
// the bisect switches. false: no IR unit at this entry
bool (*g_funit_test_ir)(uint32_t entry, funit::IrFunc &f) = nullptr;

static bool ir_allowed(Jit &j, uint32_t entry)
{
    bool hook = std::find(j.bench_targets.begin(), j.bench_targets.end(), entry) != j.bench_targets.end() || j.native_index(entry) >= 0;
    for (const ApiSkipDesc &x : j.api_skip_table()) hook |= x.eip == entry && (j.api_skip & x.bit);
    hook |= j.api_site_at(entry);
    if (hook) return j.stats.unit_ir_why[0]++, false;
    if (j.fu_ir_max >= 0 && (long)j.stats.unit_ir >= j.fu_ir_max) return false;  // bisecting
    if (entry < j.fu_lo || entry >= j.fu_hi) return false;  // bisecting by address
    if (!j.fu_only.empty() && std::find(j.fu_only.begin(), j.fu_only.end(), entry) == j.fu_only.end()) return false;
    return true;
}

// finding Q: a block of the function starting at an installed native (not the entry) is left out, so the unit's
// branches to it become exits and the dispatcher runs the native, as tier 1 does (natives at loop heads inside
// functions, e.g. the XGRAPHICS swizzle loops). The same for API skip clear and return sites (Jit::api_site_at)
static void cut_at_natives(const Jit &j, funit::Function &fn)
{
    auto &b = fn.blocks;
    b.erase(std::remove_if(b.begin(), b.end(), [&](const funit::Block &x) { return x.start != fn.entry && (j.native_index(x.start) >= 0 || j.api_site_at(x.start)); }),
            b.end());
}

// lift, verify, promote, lower the flags, the backend's phases before emit: the IR and the guest bytes from cb only
// (step 5b: may run on the worker). ticks[1..4], jb.bticks[0..3]; jb.ok, else jb.why_slot / jb.why
static void ir_front(Tier2::Job &jb, const funit::CodeBytes &cb, uint64_t *ticks)
{
    StageTimer tm{ticks};
    const bool lifted = g_funit_test_ir ? g_funit_test_ir(jb.fn.entry, jb.ir) : funit::lift(jb.fn, cb, jb.ir);
    jb.ir.call_flags = jb.call_flags;
    tm.next(1);
    const std::string bad = lifted ? funit::verify(jb.ir) : "";
    tm.next(2);
    if (!lifted || !bad.empty()) { jb.why_slot = 1, jb.why = lifted ? "lift verify: " + bad : "lift"; return; }
    std::string e;
    const bool promoted = funit::promote(jb.ir, &e);
    tm.next(3);
    if (!promoted) { jb.why_slot = 2, jb.why = "promote"; return; }
    const bool lowered = funit::lower_flags(jb.ir, &e);
    tm.next(4);
    if (!lowered || !funit::lower_x87(jb.ir, &e)) { jb.why_slot = 3, jb.why = "lower"; return; }
    if (jb.opt) funit::optimize(jb.ir);
    if (jb.noguard) {  // measurement (D1 / D3): the time guards cost, skid included; exact only while no guard fires
        for (auto &blk : jb.ir.blocks)
            blk.body.erase(std::remove_if(blk.body.begin(), blk.body.end(), [&](funit::Val v) {
                const funit::Inst &t = jb.ir.at(v);
                return t.op == funit::Op::Trap && std::find(jb.guard_keep.begin(), jb.guard_keep.end(), t.aux) == jb.guard_keep.end();
            }), blk.body.end());
        funit::cleanup(jb.ir);
    }
    jb.rs.clear();
    for (auto &blk : jb.ir.blocks)
        if ((blk.term.end == funit::End::Call || blk.term.end == funit::End::IndirectCall) && blk.term.f >= 0) jb.rs.push_back(jb.ir.blocks[(size_t)blk.term.f].eip);
    if (!Tier2::prepare(*jb.prep, jb.rs, jb.why, jb.bticks)) {
        jb.why_slot = jb.why == "alloc" || jb.why == "spills" ? 5 : 4;
        return;
    }
    jb.ok = true;
}

// step 5c, core 1 (before the front half): tier 1's flag scan at every direct call target; the decoded bytes are
// kept (checked at install, then the unit's dep ranges); a scan that leaves guest RAM reads every flag
void Tier2::scan_call_flags(Jit &j, Cpu &c, Job &jb)
{
    for (uint32_t t : jb.fn.calls) {
        std::vector<std::pair<uint32_t, uint32_t>> rg;
        const uint32_t live = live_flags_at(c, j.ram_, j.ram_size_, t, rg);
        jb.call_flags[t] = live;
        for (const auto &r : rg)
            if (r.second <= j.ram_size_) jb.flag_bytes.push_back({r.first, std::vector<uint8_t>(j.ram_ + r.first, j.ram_ + r.second)});
    }
}

static void ir_refused(Jit &j, uint32_t entry, int slot, const std::string &why)
{
    j.stats.unit_ir_why[slot]++;
    if (getenv("OLIVE_FUNIT_WHY")) fprintf(stderr, "[funit] ir unit %08x refused: %s\n", entry, why.c_str());
    if (j.fu_log) olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[funit] ir refused %08x: %s\n", entry, why.c_str());
}

// core 1: a front-built unit as code in b, registered as the Jit sees it. false: refused
static bool ir_finish(Jit &j, Cpu &c, Jit::Block *b, Tier2::Job &jb, const uint8_t *ram, uint32_t ram_size)
{
    const funit::Function &fn = jb.fn;
    const uint32_t entry = fn.entry;
    funit::IrFunc &ir = jb.ir;
    StageTimer tm{j.stats.unit_ir_ticks};
    const bool emitted = Tier2::emit(j, c, b, *jb.prep, jb.rs, jb.why, j.stats.unit_ir_bticks);
    tm.next(5);
    if (!emitted) {
        const std::string &w = jb.why;
        ir_refused(j, entry, w == "decode" ? 7 : w == "range" || w == "unbound" || w == "store before branch" || w == "no mark" ? 6 : 4, w);
        return false;
    }
    // the Block as the Jit sees it: the entry block's bytes are its pages, the others' drop it like successor bytes
    b->eip = entry;
    uint32_t hi = entry;
    for (const funit::Block &fb : fn.blocks) {
        if (fb.end > hi) hi = fb.end;
        if (fb.start == entry) { b->first_end = fb.end; continue; }
        const uint8_t *h = c.mem->translate(fb.start, 1);
        if (h && h >= ram && h < ram + ram_size) {
            const uint32_t off = (uint32_t)(h - ram);
            b->dep_ranges.push_back({off, off + (fb.end - fb.start)});
        }
    }
    b->end = hi;
    for (const Tier2::Job::Range &r : jb.flag_bytes) b->dep_ranges.push_back({r.a, r.a + (uint32_t)r.bytes.size()});
    if (j.fu_log)  // debugging: every IR unit with its index (bisecting with fu_ir_max)
        olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[funit] ir unit #%llu: %08x, %u instructions\n", (unsigned long long)j.stats.unit_ir + 1, entry, fn.ninsn);
    if (std::find(j.fu_dump.begin(), j.fu_dump.end(), entry) != j.fu_dump.end()) {  // debugging: the unit's IR and its code words (log lines)
        const std::string t = funit::to_text(ir);
        for (size_t p = 0; p < t.size();) {
            const size_t e = t.find('\n', p) == std::string::npos ? t.size() : t.find('\n', p);
            olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[irdump] %s\n", t.substr(p, e - p).c_str());
            p = e + 1;
        }
        j.dump_block("ir", b);
        for (uint32_t a = entry; a < hi; a += 32) {  // the function's guest bytes (offline disassembly)
            const uint8_t *h = c.mem->translate(a, 32);
            if (!h) break;
            char line[120];
            int n = 0;
            for (int q = 0; q < 32; q++) n += snprintf(line + n, sizeof line - (size_t)n, "%02x", h[q]);
            olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[gbytes] %08x %s\n", a, line);
        }
    }
    if (getenv("OLIVE_FUNIT_WHY")) fprintf(stderr, "[funit] ir unit %08x compiled #%llu (%u instructions)\n", entry, (unsigned long long)j.stats.unit_ir, fn.ninsn);
    j.stats.units++, j.stats.unit_ir++, j.stats.unit_ir_insns += fn.ninsn;
    return true;
}


// OLIVE_FUNIT=2 on this core (the worker off): all of it now. false: refused (the dispatcher starts again with a
// fresh Block, tier 1)
static bool ir_unit(Jit &j, Cpu &c, Jit::Block *b, const funit::Function &fn, const uint8_t *ram, uint32_t ram_size)
{
    if (!ir_allowed(j, fn.entry)) return false;
    funit::CodeBytes cb = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        const uint8_t *h = c.mem->translate(a, n);
        return h && h >= ram && h + n <= ram + ram_size ? h : nullptr;
    };
    Tier2::Job jb;
    jb.entry = fn.entry;
    jb.fn = fn;
    cut_at_natives(j, jb.fn);
    jb.opt = j.fu_opt;
    jb.noguard = j.fu_noguard, jb.guard_keep = j.fu_guard_keep;
    jb.prep = Tier2::prep_for(j, jb.ir);
    Tier2::scan_call_flags(j, c, jb);
    ir_front(jb, cb, j.stats.unit_ir_ticks);
    for (int k = 0; k < 4; k++) j.stats.unit_ir_bticks[k] += jb.bticks[k];
    if (!jb.ok) return ir_refused(j, fn.entry, jb.why_slot, jb.why), false;
    return ir_finish(j, c, b, jb, ram, ram_size);
}

bool Tier2::compile(Jit &j, Cpu &c, Jit::Block *b)
{
    if (j.ram_guest_ != 0 || j.excl_pages_) return false;
    const uint32_t entry = b->eip;
    funit::FunctionMap fm;
    funit::Function fn;
    StageTimer tm{j.stats.unit_ir_ticks};
    fm.scan_function([&](uint32_t a, uint32_t n) -> const uint8_t * {
        const uint8_t *h = c.mem->translate(a, n);
        return h && h >= j.ram_ && h + n <= j.ram_ + j.ram_size_ ? h : nullptr;
    }, entry, fn);
    tm.next(0);
    if (fn.truncated) {
        if (getenv("OLIVE_FUNIT_WHY")) {
            fprintf(stderr, "[funit] %08x truncated at %08x (top bit: undecodable):", entry, fn.trunc_at);
            if (const uint8_t *h = c.mem->translate(entry, 48))
                for (int i = 0; i < 48; i++) fprintf(stderr, " %02x", h[i]);
            fprintf(stderr, "\n");
        }
        return j.stats.unit_why[0]++, false;
    }
    // a leaf block: tier 1 (policy; a test's own IR through g_funit_test_ir is taken as it is)
    if (!g_funit_test_ir && fn.blocks.size() < 2 && fn.calls.empty() && !fn.indirect_calls) return j.stats.unit_why[1]++, false;
    if (fn.ninsn > 4000) return j.stats.unit_why[2]++, false;
    if (j.code_.used + fn.ninsn * 1024u + 64 * 1024 > j.code_.size) return j.stats.unit_why[3]++, false;  // room for the worst case
    // OLIVE_FUNIT=2: the IR or tier 1. A refused IR unit may leave the Block half-built (a refusal after emitting):
    // the dispatcher starts again with a fresh Block (tier 1)
    if (j.funit_ir) return ir_unit(j, c, b, fn, j.ram_, j.ram_size_);

    // only code tier 1 has run: a basic block it compiled from, or one the block before falls into; the others stay
    // outside (exits to them link to tier 1 as usual)
    UnitCtx u;
    bool prev_in = false;
    uint32_t prev_end = 0;
    for (const funit::Block &fb : fn.blocks) {
        const bool in = fb.start == entry || j.fu_ran_.count(fb.start) || (prev_in && prev_end == fb.start);
        if (in) u.end_of[fb.start] = fb.end;
        else j.stats.unit_skipped_bbs++, b->fu_excluded.push_back(fb.start);
        // falls into the next one: the last instruction is no control transfer
        bool falls = false;
        if (in) {
            Insn in_last{};
            for (uint32_t a = fb.start; a < fb.end;) {
                const uint8_t *h = c.mem->translate(a, 15);
                if (!h || decode(h, 15, in_last) != DecodeResult::OK) break;
                a += in_last.len;
                if (a >= fb.end) falls = !is_control_flow(in_last);
            }
        }
        prev_in = in && falls, prev_end = fb.end;
    }
    if (!u.end_of.count(entry) || (u.end_of.size() < 2 && fn.calls.empty() && !fn.indirect_calls)) return j.stats.unit_why[4]++, false;
    const size_t max_bbs = fn.blocks.size() + fn.ninsn / 8 + 8;  // with the splits of long basic blocks
    b->exits.assign(4 * max_bbs, Jit::Block::Exit());
    b->insns.reserve(fn.ninsn + 64);  // generated code holds addresses of these
    if (j.profile) b->ubbs.reserve(max_bbs);
    g_range_error = false;

    std::set<uint32_t> done;
    std::map<uint32_t, uint32_t> n_of;  // basic block -> its instructions (an alias's entry charge)
    uint32_t total = 0, nbb = 0, hi = entry, entry_n = 0;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;  // guest bytes of every basic block
    auto one = [&](uint32_t start) -> bool {
        if (b->nexits + 4 > b->exits.size()) return false;
        b->eip = start;
        u.bb_end = u.end_of[start];
        Compiler cp(j, c, b);
        cp.unit = &u;
        cp.unit_first = start == entry;
        cp.ram_bits = (uint32_t)__builtin_ctz(j.ram_size_);
        if (!cp.compile() || g_range_error) return false;
        if (j.profile && !b->ubbs.empty() && b->ubbs.back().eip == start) {
            b->ubbs.back().words = b->body_end - (uint32_t)(cp.w_start - b->code);
            b->ubbs.back().flush_words = cp.unit_flush_words;
            b->ubbs.back().n = b->ninsn;
        }
        done.insert(start);
        if (start == entry) entry_n = b->ninsn;
        n_of[start] = b->ninsn;
        total += b->ninsn, nbb++;
        ranges.push_back({start, b->end});
        if (b->end > hi) hi = b->end;
        return true;
    };
    bool ok = one(entry);
    while (ok) {  // the rest in address order (splits of long basic blocks join the map as they appear)
        uint32_t next = 0;
        bool found = false;
        for (auto &kv : u.end_of)
            if (!done.count(kv.first)) { next = kv.first, found = true; break; }
        if (!found) break;
        ok = one(next);
    }
    if (!ok || !u.fwd.empty()) {
        j.stats.unit_why[5]++;
        b->exits.assign(4, Jit::Block::Exit());
        b->nexits = 0;
        return false;
    }

    // the Block as the Jit sees it: the entry, every instruction, code from the entry; the entry block's bytes are
    // its pages, the other basic blocks' bytes drop it like successor bytes
    // the dispatcher reads ninsn as what the code charges on entry (the slice-end check): the entry basic block's
    b->eip = entry;
    b->ninsn = entry_n;
    b->end = hi;
    b->first_end = u.end_of[entry] < ranges[0].second ? u.end_of[entry] : ranges[0].second;
    for (size_t i = 1; i < ranges.size(); i++) {
        const uint8_t *h = c.mem->translate(ranges[i].first, 1);
        if (h && h >= j.ram_ && h < j.ram_ + j.ram_size_) {
            const uint32_t off = (uint32_t)(h - j.ram_);
            b->dep_ranges.push_back({off, off + (ranges[i].second - ranges[i].first)});
        }
    }
    b->words = (uint32_t)(g_emit - b->code);
    purp_end();
    j.code_.used += b->words * 4;
    // aliases: the return sites of the unit's calls (the only basic blocks entered from outside besides the entry;
    // every other one is reached only from inside the unit)
    for (auto &kv : u.label) {
        if (kv.first == entry || !u.ret_sites.count(kv.first)) continue;
        Jit::Block *a = new Jit::Block();
        a->eip = kv.first;
        a->code = kv.second;
        a->ninsn = n_of[kv.first];
        a->end = u.end_of[kv.first];
        a->alias_of = b;
        b->aliases.push_back(a);
    }
    j.stats.units++, j.stats.unit_blocks += nbb, j.stats.unit_insns += total;
    return true;
}

// step 5b, core 1 at the hot trigger: Tier2::compile's scan and checks, then a copy of the guest bytes the lift
// may read (every basic block and 15 bytes past its end: decoding). nullptr: no unit here
Tier2::Job *Tier2::request(Jit &j, Cpu &c, uint32_t entry)
{
    if (j.ram_guest_ != 0 || j.excl_pages_ || !j.funit_ir) return nullptr;
    auto live = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        const uint8_t *h = c.mem->translate(a, n);
        return h && h >= j.ram_ && h + n <= j.ram_ + j.ram_size_ ? h : nullptr;
    };
    funit::FunctionMap fm;
    Job *jb = new Job();
    jb->entry = entry;
    jb->opt = j.fu_opt;
    jb->noguard = j.fu_noguard, jb->guard_keep = j.fu_guard_keep;
    StageTimer tm{j.stats.unit_ir_ticks};
    fm.scan_function(live, entry, jb->fn);
    tm.next(0);
    const funit::Function &fn = jb->fn;
    // as Tier2::compile counts them: truncated, a leaf block, too long
    const int no = fn.truncated ? 0 : (fn.blocks.size() < 2 && fn.calls.empty() && !fn.indirect_calls) ? 1 : fn.ninsn > 4000 ? 2 : -1;
    if (no >= 0) j.stats.unit_why[no]++;
    if (no >= 0 || !ir_allowed(j, entry)) { delete jb; return nullptr; }
    cut_at_natives(j, jb->fn);
    std::vector<std::pair<uint32_t, uint32_t>> rg;
    for (const funit::Block &fb : fn.blocks) rg.push_back({fb.start, fb.end + 15});
    std::sort(rg.begin(), rg.end());
    for (size_t k = 0; k < rg.size(); k++) {
        if (!jb->snap.empty()) {
            Job::Range &r = jb->snap.back();
            const uint32_t e = r.a + (uint32_t)r.bytes.size();
            if (rg[k].first <= e) {  // overlaps or touches: extend
                if (rg[k].second > e) {
                    const uint8_t *h = live(e, rg[k].second - e);
                    if (!h) { delete jb; return nullptr; }
                    r.bytes.insert(r.bytes.end(), h, h + (rg[k].second - e));
                }
                continue;
            }
        }
        const uint8_t *h = live(rg[k].first, rg[k].second - rg[k].first);
        if (!h) { delete jb; return nullptr; }
        jb->snap.push_back({rg[k].first, std::vector<uint8_t>(h, h + (rg[k].second - rg[k].first))});
    }
    jb->prep = prep_for(j, jb->ir);
    scan_call_flags(j, c, *jb);
    return jb;
}

// step 5b, the worker (or core 1 with OLIVE_FUNIT_ASYNC=2): the front half on the copy
void Tier2::build(Job &jb)
{
    funit::CodeBytes cb = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        for (const Job::Range &r : jb.snap)
            if (a >= r.a && (uint64_t)a + n <= (uint64_t)r.a + r.bytes.size()) return r.bytes.data() + (a - r.a);
        return nullptr;
    };
    ir_front(jb, cb, jb.ticks);
}

// step 5b, core 1 in Jit::compile: the guest bytes as they were copied, room in the code area, then emit. false:
// nothing kept (tier 1); a refusal is counted, changed bytes are not (the entry may become hot again)
bool Tier2::install(Jit &j, Cpu &c, Jit::Block *b, Job &jb)
{
    for (int k = 0; k < 6; k++) j.stats.unit_ir_wticks[k] += jb.ticks[k];
    for (int k = 0; k < 4; k++) j.stats.unit_ir_wbticks[k] += jb.bticks[k];
    if (!jb.ok) return ir_refused(j, jb.entry, jb.why_slot, jb.why), false;
    for (const Job::Range &r : jb.snap) {
        const uint8_t *h = c.mem->translate(r.a, (uint32_t)r.bytes.size());
        if (!h || memcmp(h, r.bytes.data(), r.bytes.size())) return j.stats.unit_stale++, false;
    }
    for (const Job::Range &r : jb.flag_bytes)
        if (memcmp(j.ram_ + r.a, r.bytes.data(), r.bytes.size())) return j.stats.unit_stale++, false;
    if (j.code_.used + jb.fn.ninsn * 1024u + 64 * 1024 > j.code_.size) return j.stats.unit_why[3]++, false;
    b->eip = jb.entry;
    return ir_finish(j, c, b, jb, j.ram_, j.ram_size_);
}

}  // namespace jit
}  // namespace x86
