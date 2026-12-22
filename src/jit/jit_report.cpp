// Jit: reports (hot blocks, x87 runs, flag materializations, code footprint) and the sampler's introspection of
// the code area (which block and which guest instruction a host address belongs to).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <unordered_map>
#include <vector>

#include "jit/block.h"
#include "jit/jit.h"
#include "jit/jit_prof.h"
#include "jit/x87/fast.h"

namespace x86 {
namespace jit {

int Jit::code_part(uintptr_t a, uint32_t &eip) const
{
    eip = 0;
    if (!in_code(a)) return 0;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            eip = b->alias_of ? b->alias_of->eip : b->eip;
            if (!b->ir) return 1;
            const uint32_t w = (uint32_t)((a - (uintptr_t)b->code) / 4);
            for (const auto &r : b->cold)
                if (w >= r.first && w < r.second) return 3;
            return 2;
        }
    return 0;
}

bool Jit::code_word(uintptr_t a, uint32_t &eip, uint32_t &w, bool &ir, bool &selected) const
{
    eip = 0, w = 0, ir = false, selected = false;
    if (!in_code(a)) return false;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            const Block *o = b->alias_of ? b->alias_of : b;
            eip = o->eip, ir = o->ir, w = (uint32_t)((a - (uintptr_t)o->code) / 4);
            if (ir) selected = std::find(fu_dump.begin(), fu_dump.end(), eip) != fu_dump.end();
            else
                for (const auto &r : t1dump) selected |= eip >= r.first && eip < r.second;
            return true;
        }
    return false;
}

uint32_t Jit::unit_end(uint32_t entry) const
{
    for (const Block *b : all_)
        if (b->valid && b->ir && b->eip == entry) return b->end;
    return 0;
}

bool Jit::block_info(uint32_t eip, uint32_t &ninsn, uint32_t &end)
{
    Block *b = lookup(eip);
    if (!b) return false;
    ninsn = b->ninsn, end = b->end;
    return true;
}

// sampler (pc_map): where in a live block `a` is: 1 the body of the guest instruction with opcode `op`, 2 its cold / slow
// paths and exits, 3 the block entry (before the first instruction); 0 not a live block
int Jit::code_op(uintptr_t a, uint32_t &eip, uint16_t &op) const
{
    eip = 0, op = 0;
    if (!in_code(a)) return 0;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            eip = b->eip;
            const uint32_t w = (uint32_t)((a - (uintptr_t)b->code) / 4);
            if (w >= b->body_end) return 2;
            for (const auto &r : b->cold)
                if (w >= r.first && w < r.second) return 2;
            if (b->pc_ops.empty() || w < b->pc_ops[0].first) return 3;
            size_t lo = 0, hi = b->pc_ops.size();
            while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (b->pc_ops[mid].first <= w) lo = mid; else hi = mid; }
            op = b->pc_ops[lo].second;
            return 1;
        }
    return 0;
}

bool Jit::block_info(uint32_t eip, uint32_t &execs, uint32_t &ninsn, uint32_t &words) const
{
    for (const Block *b : all_)
        if (b->valid && b->eip == eip) {
            execs = b->execs, ninsn = b->ninsn, words = b->words;
            return true;
        }
    return false;
}

const uint32_t *Jit::block_code(uint32_t eip) const
{
    for (const Block *b : all_)
        if (b->valid && b->eip == eip) return b->code;
    return nullptr;
}

bool Jit::code_poll(uintptr_t a) const
{
    if (!in_code(a)) return false;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) return b->poll;
    return false;
}

int Jit::code_kind(uintptr_t a, uint32_t &eip) const
{
    eip = 0;
    if (!in_code(a)) return 0;
    for (const Block *b : all_)
        if (b->code && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            if (!b->valid) return 2;
            eip = b->eip;
            return 1;
        }
    if (enter_ && a >= (uintptr_t)enter_ && a < (uintptr_t)code_.base + tramp_end_) return 3;
    return 4;
}

// x87 runs executed (compiled notes x block executions): how long they are, what ends them, what stays outside
// (C1 instrumentation). X87RUNS / X87END / X87OUT lines.
static void x87_form(char *s, size_t n, uint16_t op, uint8_t sub)
{
    if ((op == 0xD9 || op == 0xDB || op == 0xDF) && (sub & 8)) snprintf(s, n, "%02X%02X", op, 0xC0 | (sub & 7) << 3 | (sub >> 4 & 7));
    else if (op >= 0xD8 && op <= 0xDF) snprintf(s, n, "%02X/%u%c", op, sub & 7, (sub & 8) ? 'r' : 'm');
    else if (op >= 0x100) snprintf(s, n, "0F%02X", op & 0xFF);
    else snprintf(s, n, "%02X", op);
}
void Jit::report_x87(const std::vector<Block *> &v, void (*log)(const char *))
{
    static const char *why_name[] = {"block end", "jump target", "non-x87", "x87 form", "stack model"};
    const unsigned NW = sizeof why_name / sizeof *why_name;
    uint64_t in_runs = 0, outside = 0, runs = 0, hist[6] = {}, end_w[8] = {}, out_w[8] = {}, cand[4] = {};
    std::map<uint32_t, uint64_t> end_ops, out_ops;  // (why << 24 | op << 8 | sub) -> executions
    for (Block *b : v)
        for (const Block::X87Note &x : b->x87n) {
            const uint64_t e = b->execs;
            if (!e) continue;
            const unsigned w = x.why < NW ? x.why : 0;
            if (x.len) {
                runs += e, in_runs += e * x.len, end_w[w] += e;
                hist[x.len <= 3 ? 0 : x.len <= 4 ? 1 : x.len <= 8 ? 2 : x.len <= 16 ? 3 : x.len <= 32 ? 4 : 5] += e * x.len;
                end_ops[(uint32_t)w << 24 | (uint32_t)x.end_op << 8 | x.end_sub] += e;
            } else {
                outside += e, out_w[w] += e, cand[std::min<unsigned>(x.cand, 3)] += e;
                out_ops[(uint32_t)x.op << 8 | x.sub] += e;
            }
        }
    {  // flag folding by cause: the top consuming opcodes per site, and the records folded
        char l2[320];
        static const char *tname[3] = {"FLAGMAT call_materialize", "FLAGMAT h_cond", "FLAGMAT C folds"};
        for (int t = 0; t < 3; t++) {
            uint64_t sum = 0;
            for (int i = 0; i < 512; i++) sum += g_flagprof[t][i];
            int k = snprintf(l2, sizeof l2, "%s %llu:", tname[t], (unsigned long long)sum);
            std::vector<std::pair<uint32_t, int>> fv;
            for (int i = 0; i < 512; i++) if (g_flagprof[t][i]) fv.push_back({g_flagprof[t][i], i});
            std::sort(fv.rbegin(), fv.rend());
            for (size_t i = 0; i < fv.size() && i < 12 && k < (int)sizeof l2 - 24; i++)
                k += snprintf(l2 + k, sizeof l2 - (size_t)k, " %03x:%u", fv[i].second, fv[i].first);
            log(l2);
        }
        int k = snprintf(l2, sizeof l2, "FLAGMAT records folded (kind: call_materialize / h_cond):");
        for (int i = 0; i < 18 && k < (int)sizeof l2 - 32; i++)
            if (g_flagprof[3][i] || g_flagprof[3][32 + i]) k += snprintf(l2 + k, sizeof l2 - (size_t)k, " %d:%u/%u", i, g_flagprof[3][i], g_flagprof[3][32 + i]);
        log(l2);
    }
    const uint64_t tot = in_runs + outside;
    if (!tot) { log("X87RUNS none executed"); return; }
    {  // IR4 step 0
        const uint64_t st = (uint64_t)g_x87ch[1] + g_x87ch[2];
        char l2[480];
        snprintf(l2, sizeof l2,
                 "X87CHAIN %llu run starts: previous run's state still live %llu/1000 | chain broken by: fallback %u, helper %u, MMX %u, "
                 "FSAVE family %u, dispatcher interpreter %u, run() exit %u, inline x87 %u | prologue %u k, commit %u k instructions executed",
                 (unsigned long long)st, st ? (unsigned long long)(1000ull * g_x87ch[1] / st) : 0ull, g_x87ch[3], g_x87ch[4], g_x87ch[5],
                 g_x87ch[6], g_x87ch[7], g_x87ch[8], g_x87ch[9], g_x87ch[14] / 1000, g_x87ch[15] / 1000);
        log(l2);
    }
    auto pm = [](uint64_t a, uint64_t b) { return (unsigned long long)(b ? a * 1000 / b : 0); };
    char line[1000];
    snprintf(line, sizeof line, "X87RUNS %llu k x87 insns: in runs %llu/1000 (%llu k runs, %llu.%llu insns per run), outside %llu/1000; "
             "run insns by run length 3:%llu 4:%llu 5-8:%llu 9-16:%llu 17-32:%llu 33+:%llu /1000",
             (unsigned long long)(tot / 1000), pm(in_runs, tot), (unsigned long long)(runs / 1000),
             (unsigned long long)(runs ? in_runs / runs : 0), (unsigned long long)(runs ? in_runs * 10 / runs % 10 : 0), pm(outside, tot),
             pm(hist[0], in_runs), pm(hist[1], in_runs), pm(hist[2], in_runs), pm(hist[3], in_runs), pm(hist[4], in_runs), pm(hist[5], in_runs));
    log(line);
    auto top = [&](const std::map<uint32_t, uint64_t> &m, uint64_t total, bool with_why, int k0, char *out, size_t cap) {
        std::vector<std::pair<uint64_t, uint32_t>> t;
        for (auto &kv : m) t.push_back({kv.second, kv.first});
        std::sort(t.rbegin(), t.rend());
        int k = k0;
        for (size_t i = 0; i < t.size() && i < 12 && k < (int)cap - 40; i++) {
            char f[16];
            x87_form(f, sizeof f, (uint16_t)(t[i].second >> 8 & 0xFFFF), (uint8_t)(t[i].second & 0xFF));
            if (with_why) k += snprintf(out + k, cap - k, " %s(%s):%llu", f, why_name[(t[i].second >> 24) % NW], pm(t[i].first, total));
            else k += snprintf(out + k, cap - k, " %s:%llu", f, pm(t[i].first, total));
        }
    };
    int k = snprintf(line, sizeof line, "X87END runs ended by (/1000 runs):");
    for (unsigned w = 0; w < NW; w++) k += snprintf(line + k, sizeof line - k, " %s %llu,", why_name[w], pm(end_w[w], runs));
    k += snprintf(line + k, sizeof line - k, " top:");
    top(end_ops, runs, true, k, line, sizeof line);
    log(line);
    k = snprintf(line, sizeof line, "X87OUT outside runs (/1000 of them): candidate run 0:%llu 1:%llu 2:%llu 3+:%llu, stopped by",
                 pm(cand[0], outside), pm(cand[1], outside), pm(cand[2], outside), pm(cand[3], outside));
    for (unsigned w = 0; w < NW; w++) k += snprintf(line + k, sizeof line - k, " %s %llu,", why_name[w], pm(out_w[w], outside));
    k += snprintf(line + k, sizeof line - k, " forms:");
    top(out_ops, outside, false, k, line, sizeof line);
    log(line);
}

void Jit::footprint_mark()
{
    foot_.clear();
    foot_.reserve(all_.size());
    for (Block *b : all_) foot_.push_back({b, b->execs});
}
void Jit::footprint_since(uint32_t &blocks, uint64_t &bytes, uint64_t &bytes10, uint64_t &bytes100, uint64_t &cache_bytes, uint64_t &exec_sum) const
{
    std::unordered_map<Block *, uint32_t> before;
    before.reserve(foot_.size());
    for (const auto &f : foot_) before[f.first] = f.second;
    blocks = 0, bytes = bytes10 = bytes100 = cache_bytes = exec_sum = 0;
    for (Block *b : all_) {
        cache_bytes += (uint64_t)b->words * 4;
        auto it = before.find(b);
        const uint32_t d = b->execs - (it == before.end() ? 0 : it->second);
        exec_sum += d;
        if (!d) continue;
        blocks++, bytes += (uint64_t)b->words * 4;
        if (d >= 10) bytes10 += (uint64_t)b->words * 4;
        if (d >= 100) bytes100 += (uint64_t)b->words * 4;
    }
}

void Jit::report_blocks(uint32_t lo, uint32_t hi, void (*log)(const char *))
{
    std::vector<Block *> v;
    for (Block *b : all_)
        if (b->execs && b->eip >= lo && b->eip < hi) v.push_back(b);
    std::sort(v.begin(), v.end(), [](Block *a, Block *b) { return a->eip < b->eip; });
    for (size_t i = 0; i < v.size(); i += 6) {
        char line[320];
        int k = snprintf(line, sizeof line, "BLKS");
        for (size_t j = i; j < v.size() && j < i + 6; j++)
            k += snprintf(line + k, sizeof line - (size_t)k, " %08x:%u:%u", v[j]->eip, v[j]->execs, v[j]->ninsn);
        log(line);
    }
}

void Jit::report_hot(void (*log)(const char *), int n)
{
    std::vector<Block *> v(all_.begin(), all_.end());
    {  // memory accesses executed by form (compiled counts x block executions): what fastmem converts and what not
        uint64_t t[5] = {}, insns = 0, nst = 0;
        for (Block *b : v) {
            for (int f = 0; f < 5; f++) t[f] += (uint64_t)b->execs * b->mf[f];
            insns += (uint64_t)b->execs * b->ninsn;
            nst += (uint64_t)b->execs * b->nst;
        }
        const uint64_t ls = t[0] + t[1] + t[2] + t[3];
        char line[300];
        snprintf(line, sizeof line, "MEMFORMS per 1000 guest insns: effective addresses %llu, through load/store %llu (fast %llu, hoisted %llu, segment %llu, checked %llu); stores %llu M; %llu M insns",
                 (unsigned long long)(insns ? t[4] * 1000 / insns : 0), (unsigned long long)(insns ? ls * 1000 / insns : 0),
                 (unsigned long long)(insns ? t[0] * 1000 / insns : 0), (unsigned long long)(insns ? t[1] * 1000 / insns : 0),
                 (unsigned long long)(insns ? t[2] * 1000 / insns : 0), (unsigned long long)(insns ? t[3] * 1000 / insns : 0),
                 (unsigned long long)(nst / 1000000), (unsigned long long)(insns / 1000000));
        log(line);
    }
    {  // X1 / C1 go check: executed call rel32 by the shape of the callee's block (a followed call would inline it)
        // leaf: the callee block ends in ret; fit: leaf, no native at its entry, caller + callee within max_block_insns
        uint64_t calls = 0, rets = 0, ind = 0, cls[5] = {}, fit = 0, fit_len = 0;  // cls: leaf, branchy, calls, other, unknown
        std::unordered_map<uint32_t, std::vector<uint64_t>> callers;  // X2 / C2: per call target, executions per call site
        for (Block *b : v) {
            if (!b->execs || b->insns.empty()) continue;
            const Insn &l = b->insns.back();
            if (l.op == 0xC3 || l.op == 0xC2) rets += b->execs;
            if (l.op == 0xFF && (l.reg == 2 || l.reg == 4)) ind += b->execs;
            if (l.op != 0xE8 || l.opsize != 4) continue;
            calls += b->execs;
            const uint32_t target = b->end + l.imm;
            callers[target].push_back(b->execs);
            auto it = blocks_.find(target);
            if (it == blocks_.end() || it->second->insns.empty()) { cls[4] += b->execs; continue; }
            const Block *t = it->second;
            const unsigned to = t->insns.back().op;
            const int k = (to == 0xC3 || to == 0xC2) ? 0 : ((to >= 0x70 && to <= 0x7F) || (to >= 0x180 && to <= 0x18F)) ? 1
                        : (to == 0xE8 || (to == 0xFF && t->insns.back().reg == 2)) ? 2 : 3;
            cls[k] += b->execs;
            if (k == 0 && native_index(target) < 0 && b->ninsn + t->ninsn + 2 <= max_block_insns)
                fit += b->execs, fit_len += (uint64_t)b->execs * t->ninsn;
        }
        auto pm = [&](uint64_t x) { return (unsigned long long)(calls ? x * 1000 / calls : 0); };
        // the calls whose return goes to one of the target's 1 / 2 busiest call sites: a per-ret-site 1- / 2-entry
        // inline cache's hit rate, if each target returns through one ret
        uint64_t top1 = 0, top2 = 0;
        for (auto &cv : callers) {
            std::sort(cv.second.rbegin(), cv.second.rend());
            top1 += cv.second[0];
            top2 += cv.second[0] + (cv.second.size() > 1 ? cv.second[1] : 0);
        }
        char line[400];
        snprintf(line, sizeof line, "CALLSHAPE calls %llu k, rets %llu k, ff call/jmp %llu k | callee block (/1000 calls): leaf %llu branchy %llu calls %llu other %llu unknown %llu | fit leaf %llu (avg %llu insns)",
                 (unsigned long long)(calls / 1000), (unsigned long long)(rets / 1000), (unsigned long long)(ind / 1000), pm(cls[0]), pm(cls[1]),
                 pm(cls[2]), pm(cls[3]), pm(cls[4]), pm(fit), (unsigned long long)(fit ? fit_len / fit : 0));
        log(line);
        snprintf(line, sizeof line, "CALLSITES %zu call targets | calls from the target's busiest site %llu, busiest 2 sites %llu (/1000 calls)",
                 callers.size(), pm(top1), pm(top2));
        log(line);
    }
    report_x87(v, log);
    std::sort(v.begin(), v.end(), [](Block *a, Block *b) { return (uint64_t)a->execs * a->ninsn > (uint64_t)b->execs * b->ninsn; });
    for (int i = 0; i < n && i < (int)v.size(); i++) {
        Block *b = v[i];
        char line[1000];
        int k = snprintf(line, sizeof line, "[hot] %08x x%u n%u w%u:", b->eip, b->execs, b->ninsn, b->words);
        for (uint16_t o : b->ops) if (k < 560) k += snprintf(line + k, sizeof line - k, " %03x", o);
        log(line);
    }
}

}  // namespace jit
}  // namespace x86

namespace x86 {
namespace jit {

// funit 3a: per executed unit basic block its code, the budget check, the flag-record stores at its end; the x87
// commit -> start pairs inside one unit (what carrying state across basic blocks would save)
void Jit::fu_account(const Block *b, uint64_t *t) const
{
    if (b->ubbs.empty() && !b->alias_of) {
        t[4] += (uint64_t)b->execs * b->ninsn;
        if (fu_seeds_.count(b->eip)) t[5] += (uint64_t)b->execs * b->ninsn;
    }
    for (const Block::UnitBB &u : b->ubbs) {
        t[0] += u.execs;
        t[1] += (uint64_t)u.execs * u.n;
        t[2] += (uint64_t)u.execs * (u.words > 5 ? u.words - 5 : 0);  // without the profile counter
        t[3] += (uint64_t)u.execs * u.flush_words;
    }
}

void Jit::funit_report(void (*log)(const char *)) const
{
    {
        // the top tier-1 blocks by instructions (live ones): why their code is not in a unit
        std::vector<std::pair<uint64_t, const Block *>> top;
        for (const Block *b : all_)
            if (b->ubbs.empty() && !b->alias_of && b->execs) top.push_back({(uint64_t)b->execs * b->ninsn, b});
        std::sort(top.begin(), top.end(), [](const std::pair<uint64_t, const Block *> &a, const std::pair<uint64_t, const Block *> &c) { return a.first > c.first; });
        char t[1200];
        int k = snprintf(t, sizeof t, "FUNIT3A top tier-1 blocks (eip:Minsns valid seed refused hot excluded):");
        for (size_t i = 0; i < top.size() && i < 24 && k < (int)sizeof t - 60; i++) {
            const Block *b = top[i].second;
            k += snprintf(t + k, sizeof t - (size_t)k, " %08x:%.1f%s%s%s%s%s", b->eip, (double)top[i].first / 1e6, b->valid ? "" : " dead",
                          fu_seeds_.count(b->eip) ? " S" : "", fu_refused_.count(b->eip) ? " R" : "", fu_hot_.count(b->eip) ? " H" : "",
                          fu_excluded_.count(b->eip) ? " X" : "");
        }
        log(t);
    }
    uint64_t t[6];
    for (int i = 0; i < 6; i++) t[i] = fu_tot_[i];
    for (const Block *b : all_) fu_account(b, t);
    const uint64_t execs = t[0], insns = t[1], words = t[2], flush = t[3], t1_insns = t[4], t1_seed = t[5];
    char l[600];
    snprintf(l, sizeof l, "FUNIT3A unit basic blocks executed %llu, guest insns %llu (%.2f per block), code words %llu (%.1f per insn) | "
             "budget checks %llu words (%.1f %%), flag-record stores at block ends %llu words (%.1f %%) | x87 run starts with this unit's "
             "state live %u, prologue + commit words %u (%.1f %%)",
             (unsigned long long)execs, (unsigned long long)insns, execs ? (double)insns / (double)execs : 0.0, (unsigned long long)words,
             insns ? (double)words / (double)insns : 0.0, (unsigned long long)(2 * execs), words ? 200.0 * (double)execs / (double)words : 0.0,
             (unsigned long long)flush, words ? 100.0 * (double)flush / (double)words : 0.0, g_fu_x87[2], g_fu_x87[3],
             words ? 100.0 * (double)g_fu_x87[3] / (double)words : 0.0);
    log(l);
    snprintf(l, sizeof l, "FUNIT3A guest insns in tier-1 blocks %llu (at function entries %llu): units run %.1f %% of compiled code's instructions",
             (unsigned long long)t1_insns, (unsigned long long)t1_seed, insns + t1_insns ? 100.0 * (double)insns / (double)(insns + t1_insns) : 0.0);
    log(l);
    snprintf(l, sizeof l, "FUNIT3A rebuilds (a basic block ran after its unit was built) %llu; refused: truncated %u, one basic block %u, too long %u, no room %u, one block ran %u, compile failed %u",
             (unsigned long long)stats.unit_rebuilds, stats.unit_why[0], stats.unit_why[1], stats.unit_why[2], stats.unit_why[3], stats.unit_why[4], stats.unit_why[5]);
    log(l);
}


void Jit::report_unit_counts(void (*log)(const char *))
{
    if (!fu_count) return;
    uint64_t tot[6] = {};
    std::vector<std::pair<uint32_t, const FuSite *>> top;
    std::map<uint16_t, std::pair<uint64_t, uint64_t>> guards;  // GuardKind << 8 | condition op -> executions, fires
    for (auto &x : fu_sites) {
        if (x.kind == 6) { guards[x.op].first += x.n; continue; }
        if (x.kind == 2) guards[x.op].second += x.n;
        if (x.n) { tot[x.kind < 6 ? x.kind : 5] += x.n; top.push_back({x.n, &x}); }
    }
    std::sort(top.begin(), top.end(), [](const std::pair<uint32_t, const FuSite *> &a, const std::pair<uint32_t, const FuSite *> &b) { return a.first > b.first; });
    char b[400];
    int k = snprintf(b, sizeof b, "JITIRC ir insns +%u | taken: slow read %llu slow write %llu guard %llu budget %llu | top", fu_ir_insns - fu_ir_reported,
                     (unsigned long long)tot[0], (unsigned long long)tot[1], (unsigned long long)tot[2], (unsigned long long)tot[5]);
    for (size_t i = 0; i < top.size() && i < 12 && k < (int)sizeof b - 24; i++)
        k += snprintf(b + k, sizeof b - (size_t)k, " %u:%08x:%u", top[i].second->kind, top[i].second->eip, top[i].first);
    log(b);
    k = snprintf(b, sizeof b, "JITGUARD kind.op:executed:fired");
    for (auto &g : guards)
        if ((g.second.first || g.second.second) && k < (int)sizeof b - 32)
            k += snprintf(b + k, sizeof b - (size_t)k, " %x:%llu:%llu", g.first, (unsigned long long)g.second.first, (unsigned long long)g.second.second);
    log(b);
    fu_ir_reported = fu_ir_insns;
    for (auto &x : fu_sites) x.n = 0;
}

}  // namespace jit
}  // namespace x86
