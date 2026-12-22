// The offline unit harness's counting and report (frontends/host/olive_unit.cpp; tested by tests/ppc/unit_test.cpp):
// an exact guest profile (olive_run OLIVE_FUNCPROF: executions per instruction, calls per target) charged to a
// compiled unit's guards and code words. Pure functions over plain data: no Jit, no Machine.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "jit/funit/ir.h"
#include "jit/ppc_asm.h"

namespace olive {
namespace unit_report {

struct Profile {
    std::map<uint32_t, uint64_t> insn, calls;  // guest instruction -> executions; call target -> calls
    bool read(const char *path)
    {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        char kind;
        unsigned addr;
        unsigned long long n;
        while (fscanf(f, " %c %x %llu", &kind, &addr, &n) == 3) (kind == 'C' ? calls : insn)[addr] += n;
        fclose(f);
        return true;
    }
    uint64_t at(uint32_t eip) const { auto it = insn.find(eip); return it == insn.end() ? 0 : it->second; }
};

// PowerPC word classes for the cost model (tools/costmodel.py fits a cost per class; espbench: L1 load 2 cycles, fadd 3,
// fmul 4, mffs 5, mtfsf 6, indirect call 7, a mispredict a few)
enum WordClass : uint8_t { W_INT, W_LOAD, W_STORE, W_BRANCH, W_INDIRECT, W_FP, W_SPR, W_N };
inline const char *class_name(unsigned c)
{
    static const char *const n[] = {"int", "load", "store", "branch", "indirect", "fp", "spr"};
    return c < W_N ? n[c] : "?";
}
inline WordClass classify(uint32_t w)
{
    const unsigned op = w >> 26, xo10 = w >> 1 & 0x3FF;
    if ((op >= 32 && op <= 35) || (op >= 40 && op <= 43) || (op >= 48 && op <= 51) || op == 46 || op == 56 || op == 57) return W_LOAD;
    if ((op >= 36 && op <= 39) || (op >= 44 && op <= 45) || (op >= 52 && op <= 55) || op == 47 || op == 60 || op == 61) return W_STORE;
    if (op == 16 || op == 18) return W_BRANCH;
    if (op == 19) return xo10 == 528 || xo10 == 16 ? W_INDIRECT : W_INT;  // bcctr / bclr; cr logic, isync: int
    if (op == 31) {
        switch (xo10) {
        case 20: case 23: case 55: case 87: case 119: case 279: case 311: case 343: case 375: case 534: case 535: case 567:
        case 599: case 631: case 790: case 6: case 38:  // lwarx, l?zx(u), lhax, lwbrx, lfsx(u), lfdx(u), lhbrx, psq_lx (op 4)
            return W_LOAD;
        case 150: case 151: case 183: case 215: case 247: case 407: case 439: case 662: case 663: case 695: case 727: case 759:
        case 918: case 983: case 1014: case 54: case 86: case 246: case 278:  // st?x(u), stwcx., stwbrx, stf?x(u), sthbrx, dcbz, dcbf, dcbst, dcbtst, dcbt
            return W_STORE;
        case 339: case 467: case 19: case 144: case 371: case 598: case 854:  // mfspr, mtspr, mfcr, mtcrf, mftb, sync, eieio
            return W_SPR;
        default: return W_INT;
        }
    }
    if (op == 4) return (w >> 1 & 0x3F) == 6 || (w >> 1 & 0x3F) == 38 ? W_LOAD : (w >> 1 & 0x3F) == 7 || (w >> 1 & 0x3F) == 39 ? W_STORE : W_FP;
    if (op == 59) return W_FP;
    if (op == 63) return xo10 == 583 || xo10 == 711 || xo10 == 38 || xo10 == 70 || xo10 == 134 ? W_SPR : W_FP;  // mffs, mtfsf, mtfsb1/0, mtfsfi
    return W_INT;
}

struct Site { uint32_t eip; uint8_t kind; };  // a guard (Trap): the guarded instruction, its GuardKind

struct Unit {
    uint32_t entry = 0, ninsn = 0;
    bool compiled = false;
    std::string why;  // refused: the counter that moved
    uint64_t guards[x86::funit::G_N] = {}, guard_exec[x86::funit::G_N] = {};
    uint64_t words[x86::jit::P_N] = {}, word_exec[x86::jit::P_N] = {};  // in line (out-of-line code: cold)
    uint64_t word_cls[x86::jit::P_N][W_N] = {};  // executed in-line words by purpose and class (with code)
    uint64_t cold_words = 0, total_words = 0, entries = 0;
};

// each guard executes once per execution of the instruction it guards (it sits before that instruction's work)
inline void count_guards(const std::vector<Site> &sites, const Profile &p, Unit &u)
{
    for (const Site &s : sites) {
        const unsigned k = s.kind < x86::funit::G_N ? s.kind : 0;
        u.guards[k]++, u.guard_exec[k] += p.at(s.eip);
    }
}

// Tier 1 (several blocks per function, superblocks overlap): an instruction's words count in the first block that
// covers it, and only inside the function
struct Claim {
    std::vector<std::pair<uint32_t, uint32_t>> inside;  // the function's guest byte ranges [start, end)
    std::set<uint32_t> taken;                            // instructions an earlier block counted
    bool in(uint32_t eip) const
    {
        for (auto &r : inside) if (eip >= r.first && eip < r.second) return true;
        return false;
    }
};

// purpose records [w_i, w_i+1) over the block's words; pc_eip: (first word, guest instruction) ascending; a word
// belongs to the last instruction starting at or before it (words before the first: the entry instruction's).
// Cold ranges (out-of-line stubs) count as static words only. claim (tier 1): words of instructions outside the
// function or counted by an earlier block are left out
inline void count_words(uint32_t nwords, const std::vector<x86::jit::PurpRec> &purp,
                        const std::vector<std::pair<uint16_t, uint32_t>> &pc_eip,
                        const std::vector<std::pair<uint32_t, uint32_t>> &cold, const Profile &p, Unit &u, Claim *claim = nullptr,
                        const uint32_t *code = nullptr)
{
    auto is_cold = [&](uint32_t w) {
        for (auto &c : cold) if (w >= c.first && w < c.second) return true;
        return false;
    };
    std::set<uint32_t> mine;  // instructions this block claims
    size_t pi = 0, ei = 0;
    for (uint32_t w = 0; w < nwords; w++) {
        while (pi + 1 < purp.size() && purp[pi + 1].w <= w) pi++;
        while (ei + 1 < pc_eip.size() && pc_eip[ei + 1].first <= w) ei++;
        if (claim && !pc_eip.empty()) {
            const uint32_t x = pc_eip[ei].second;
            if (!claim->in(x) || (claim->taken.count(x) && !mine.count(x))) continue;
            mine.insert(x);
        }
        u.total_words++;
        if (is_cold(w)) { u.cold_words++; continue; }
        const uint8_t pp = purp.empty() ? 0 : purp[pi].p < x86::jit::P_N ? purp[pi].p : 0;
        u.words[pp]++;
        const uint64_t n = pc_eip.empty() ? 0 : p.at(pc_eip[ei].second);
        u.word_exec[pp] += n;
        if (code) u.word_cls[pp][classify(code[w])] += n;
    }
    if (claim) claim->taken.insert(mine.begin(), mine.end());
}

inline const char *guard_name(unsigned k)
{
    static const char *const n[] = {"other", "TOP", "TAG", "FULL", "CW", "RESULT", "LOAD", "STORE", "INT64", "DIV", "ALIGN", "MXCSR", "VF"};
    return k < sizeof n / sizeof n[0] ? n[k] : "?";
}
inline const char *purp_name(unsigned p)
{
    static const char *const n[] = {"body", "budget", "reentry", "commit gpr", "commit flags", "commit fpu", "reload gpr", "reload flags",
                                    "reload fpu", "exit", "ret lookup", "helper", "interp", "guard", "x87 status"};
    return p < sizeof n / sizeof n[0] ? n[p] : "?";
}
// Jit::Stats::unit_why / unit_ir_why slots (jit.h)
inline const char *unit_why_name(int k)
{
    static const char *const n[] = {"truncated", "one basic block", "too long", "no code room", "one block ran", "compile failed"};
    return k >= 0 && k < 6 ? n[k] : "?";
}
inline const char *unit_ir_why_name(int k)
{
    static const char *const n[] = {"entry hook (native / bench / API skip)", "lift", "promote", "lower", "backend (types / ops)",
                                    "alloc", "emit", "decode"};
    return k >= 0 && k < 8 ? n[k] : "?";
}

struct Totals {
    Unit sum;
    unsigned compiled = 0, refused = 0;
    void add(const Unit &u)
    {
        (u.compiled ? compiled : refused)++;
        for (int k = 0; k < x86::funit::G_N; k++) sum.guards[k] += u.guards[k], sum.guard_exec[k] += u.guard_exec[k];
        for (int k = 0; k < x86::jit::P_N; k++) {
            sum.words[k] += u.words[k], sum.word_exec[k] += u.word_exec[k];
            for (int c = 0; c < W_N; c++) sum.word_cls[k][c] += u.word_cls[k][c];
        }
        sum.cold_words += u.cold_words, sum.total_words += u.total_words, sum.ninsn += u.ninsn;
    }
};

inline void print_header(double vblanks)
{
    printf("UNIT columns: entry, compiled / refused (why), guest insns, words (in line / cold), guards static, guard "
           "executions%s by kind\n", vblanks > 0 ? " per vblank" : "");
}

inline void print_unit(const Unit &u, double vblanks)
{
    const double d = vblanks > 0 ? vblanks : 1;
    if (!u.compiled) { printf("UNIT %08x refused: %s\n", u.entry, u.why.c_str()); return; }
    uint64_t g = 0, ge = 0;
    for (int k = 0; k < x86::funit::G_N; k++) g += u.guards[k], ge += u.guard_exec[k];
    uint64_t we = 0;
    for (int k = 0; k < x86::jit::P_N; k++) we += u.word_exec[k];
    printf("UNIT %08x compiled: %u insns, words %llu / %llu cold, executed words %.0f, guards %llu, executed %.0f:", u.entry, u.ninsn,
           (unsigned long long)(u.total_words - u.cold_words), (unsigned long long)u.cold_words, (double)we / d, (unsigned long long)g,
           (double)ge / d);
    for (int k = 0; k < x86::funit::G_N; k++)
        if (u.guards[k]) printf(" %s %llu/%.0f", guard_name((unsigned)k), (unsigned long long)u.guards[k], (double)u.guard_exec[k] / d);
    printf("\n");
}

inline void print_totals(const Totals &t, double vblanks)
{
    const double d = vblanks > 0 ? vblanks : 1;
    const char *per = vblanks > 0 ? " / vblank" : "";
    printf("UNITS %u compiled, %u refused; guest insns %u\n", t.compiled, t.refused, t.sum.ninsn);
    uint64_t ge = 0;
    for (int k = 0; k < x86::funit::G_N; k++) ge += t.sum.guard_exec[k];
    printf("GUARDS by kind: static, executions%s, share of executions\n", per);
    for (int k = 0; k < x86::funit::G_N; k++)
        if (t.sum.guards[k])
            printf("  %-7s %6llu %12.0f %5.1f %%\n", guard_name((unsigned)k), (unsigned long long)t.sum.guards[k],
                   (double)t.sum.guard_exec[k] / d, ge ? 100.0 * (double)t.sum.guard_exec[k] / (double)ge : 0.0);
    uint64_t we = 0;
    for (int k = 0; k < x86::jit::P_N; k++) we += t.sum.word_exec[k];
    printf("WORDS by purpose (in line): static, executed%s, share of executed (cold, out of line: %llu static)\n", per,
           (unsigned long long)t.sum.cold_words);
    for (int k = 0; k < x86::jit::P_N; k++)
        if (t.sum.words[k])
            printf("  %-12s %7llu %14.0f %5.1f %%\n", purp_name((unsigned)k), (unsigned long long)t.sum.words[k],
                   (double)t.sum.word_exec[k] / d, we ? 100.0 * (double)t.sum.word_exec[k] / (double)we : 0.0);
    // executed words by purpose and PowerPC class (tools/costmodel.py)
    for (int k = 0; k < x86::jit::P_N; k++) {
        if (!t.sum.words[k]) continue;
        printf("WORDSCLS %s:", purp_name((unsigned)k));
        for (int c = 0; c < W_N; c++) printf(" %s=%.0f", class_name((unsigned)c), (double)t.sum.word_cls[k][c] / d);
        printf("\n");
    }
}

}  // namespace unit_report
}  // namespace olive
