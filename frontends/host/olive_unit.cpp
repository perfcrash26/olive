// Offline tier-2 unit harness (scratch/olive-tier2-design.md, plan H1): compile-time facts about real game code
// without a run. Loads an XBE (the title's profile: natives, API skips, as the console does), then for each entry
// runs the Jit's own path (Jit::compile with the entry hot, OLIVE_FUNIT=2, synchronous: discover, cut at natives,
// lift .. optimize, prepare, emit) and reports, weighted by an exact profile's executions per guest instruction:
//  - compiled or refused (the refusal counter that moved, and OLIVE_FUNIT_WHY's detail on stderr);
//  - guards (Trap) by GuardKind: static count, executions (the guarded instruction's count);
//  - emitted words by purpose (Purp): static, and executed (each word charged to the guest instruction it was
//    emitted for; out-of-line code apart, it runs only when a guard fires or a slow path is taken).
//   olive_unit file.xbe funcprof.txt [--entries a,b,..] [--top N] [--vblanks V] [--quiet] [--tier1]
// --noguard [--guard-keep a,b]: units without guards (Jit::fu_noguard, the console's funitnoguard / funitguardkeep)
// --tier1: the same functions as tier 1 compiles them (a block at each basic-block start the profile ran; an
// instruction's words count in the first block covering it), for the cost model's tier-1 side (tools/costmodel.py)
// PowerPC only (the backend emits PowerPC): tests/ppc/run.sh unit (qemu-ppc).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "jit/block.h"
#include "jit/funit/discover.h"
#include "jit/funit/ir.h"
#include "jit/jit.h"
#include "machine/machine.h"
#include "unit_report.h"

namespace {

bool read_file(const char *path, std::vector<uint8_t> &d)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    fseek(f, 0, SEEK_END);
    d.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    const bool ok = fread(d.data(), 1, d.size(), f) == d.size();
    fclose(f);
    return ok;
}

std::vector<uint32_t> hex_list(const char *s)
{
    std::vector<uint32_t> v;
    for (const char *p = s; *p;) {
        v.push_back((uint32_t)strtoul(p, (char **)&p, 16));
        while (*p == ',') p++;
    }
    return v;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: olive_unit file.xbe funcprof.txt [--entries a,b,..] [--top N] [--vblanks V] [--quiet] [--tier1] [--noguard] [--guard-keep a,b]\n");
        return 2;
    }
    std::vector<uint32_t> entries;
    int top = 0;
    double vblanks = 0;
    bool quiet = false, tier1 = false, noguard = false;
    std::vector<uint32_t> keep;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--entries") && i + 1 < argc) entries = hex_list(argv[++i]);
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vblanks") && i + 1 < argc) vblanks = atof(argv[++i]);
        else if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--tier1")) tier1 = true;
        else if (!strcmp(argv[i], "--noguard")) noguard = true;
        else if (!strcmp(argv[i], "--guard-keep") && i + 1 < argc) keep = hex_list(argv[++i]);
    }
    std::vector<uint8_t> d;
    if (!read_file(argv[1], d)) return 2;
    olive::Machine *m = new olive::Machine;
    std::string err;
    if (!m->load_xbe(d.data(), d.size(), err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }
    if (!m->enable_jit()) { fprintf(stderr, "no JIT (PowerPC only)\n"); return 2; }

    olive::unit_report::Profile prof;
    if (!prof.read(argv[2])) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }

    if (top > 0) {  // the hottest functions by executed guest instructions (discovery from the profile's call targets)
        x86::funit::FunctionMap fm;
        std::vector<uint32_t> seeds = {m->xbe.entry};
        for (auto &kv : prof.calls) seeds.push_back(kv.first);
        fm.build([&](uint32_t a, uint32_t n) -> const uint8_t * { return m->mem.translate(a, n); }, seeds);
        std::map<uint32_t, uint64_t> w;
        for (auto &kv : prof.insn)
            if (const uint32_t o = fm.owner(kv.first)) w[o] += kv.second;
        std::vector<std::pair<uint64_t, uint32_t>> v;
        for (auto &kv : w) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (int i = 0; i < top && i < (int)v.size(); i++)
            if (std::find(entries.begin(), entries.end(), v[i].second) == entries.end()) entries.push_back(v[i].second);
    }

    x86::jit::Jit &j = *m->jit;
    x86::Cpu cpu;  // the compile reads guest bytes through it (no thread runs)
    cpu.reset();
    cpu.mem = &m->mem;
    j.funit = j.funit_ir = !tier1;
    j.fu_noguard = noguard;
    j.fu_guard_keep = keep;
    j.fu_async = false;
    j.purp_rec = j.pc_map = j.fu_count = true;
    if (!quiet) setenv("OLIVE_FUNIT_WHY", "1", 1);  // the refusal detail (stderr)

    olive::unit_report::Totals tot;
    olive::unit_report::print_header(vblanks);
    for (uint32_t e : entries) {
        olive::unit_report::Unit u;
        u.entry = e;
        x86::funit::Function fn;
        {
            x86::funit::FunctionMap one;
            one.scan_function([&](uint32_t a, uint32_t n) -> const uint8_t * { return m->mem.translate(a, n); }, e, fn);
            u.ninsn = fn.ninsn;  // the function as discovered (before the cut at natives)
        }
        if (tier1) {
            olive::unit_report::Claim claim;
            for (auto &fb : fn.blocks) claim.inside.push_back({fb.start, fb.end});
            for (auto &fb : fn.blocks) {
                if (!prof.at(fb.start)) continue;  // never ran: tier 1 never compiles it
                cpu.eip = fb.start;
                j.bench_compile(cpu);
                const x86::jit::Jit::Block *blk = nullptr;
                j.for_each_block([&](const x86::jit::Jit::Block &b) { if (b.eip == fb.start && !b.ir && !b.alias_of) blk = &b; });
                if (!blk) continue;
                u.compiled = true;
                std::vector<std::pair<uint32_t, uint32_t>> cold = blk->cold;  // tier 1: its stubs follow the body
                if (blk->body_end && blk->body_end < blk->words) cold.push_back({blk->body_end, blk->words});
                olive::unit_report::count_words(blk->words, blk->purp, blk->pc_eip, cold, prof, u, &claim, blk->code);
            }
            if (!u.compiled) u.why = "no tier-1 block";
            olive::unit_report::print_unit(u, vblanks);
            tot.add(u);
            continue;
        }
        uint32_t why0[6], irwhy0[8];
        memcpy(why0, j.stats.unit_why, sizeof why0), memcpy(irwhy0, j.stats.unit_ir_why, sizeof irwhy0);
        const size_t s0 = j.fu_sites.size();
        j.fu_refused_.erase(e);
        j.fu_hot_.insert(e);
        cpu.eip = e;
        j.bench_compile(cpu);
        const x86::jit::Jit::Block *blk = nullptr;
        j.for_each_block([&](const x86::jit::Jit::Block &b) { if (b.eip == e && b.ir && !b.alias_of) blk = &b; });
        for (int k = 0; k < 6; k++) if (j.stats.unit_why[k] != why0[k]) u.why = olive::unit_report::unit_why_name(k);
        for (int k = 0; k < 8; k++) if (j.stats.unit_ir_why[k] != irwhy0[k]) u.why = olive::unit_report::unit_ir_why_name(k);
        if (blk) {
            u.compiled = true;
            std::vector<olive::unit_report::Site> sites;
            for (size_t i = s0; i < j.fu_sites.size(); i++)
                if (j.fu_sites[i].kind == 6) sites.push_back({j.fu_sites[i].eip, (uint8_t)(j.fu_sites[i].op >> 8)});
            olive::unit_report::count_guards(sites, prof, u);
            olive::unit_report::count_words(blk->words, blk->purp, blk->pc_eip, blk->cold, prof, u, nullptr, blk->code);
        } else if (u.why.empty()) u.why = "no unit (tier 1 kept it)";
        olive::unit_report::print_unit(u, vblanks);
        tot.add(u);
    }
    olive::unit_report::print_totals(tot, vblanks);
    return 0;
}
