// The offline unit harness (frontends/host/olive_unit.cpp, unit_report.h): its counting in isolation, and its premise
// end to end. Premise: a guard executes once per execution of the guest instruction it guards, so an exact profile
// (executions per instruction) gives exact guard executions. Checked on the seam programs (seam_progs.h): the
// backend's own guard counters (Jit::fu_count, kind 6) against the interpreter's executions of each guarded
// instruction from the same start state, in every case where no guard fired (a fired guard leaves the unit).
//   tests/ppc/run.sh unit [cases]     prints "UNIT: PASS" / "UNIT: FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <map>
#include <vector>

#include "../../frontends/host/unit_report.h"
#include "seam_progs.h"

using namespace x86;
using namespace seam;
namespace ur = olive::unit_report;

static jit::Jit J;
static long fails = 0;

#define CHECK(c, ...) do { if (!(c)) { fails++; printf("UNIT FAIL " __VA_ARGS__); printf("\n"); } } while (0)

// 1. counting on hand-made data
static void counting()
{
    ur::Profile p;
    p.insn[0x100] = 10, p.insn[0x105] = 3;
    {
        ur::Unit u;
        ur::count_guards({{0x100, funit::G_CW}, {0x105, funit::G_LOAD}, {0x105, funit::G_LOAD}, {0x999, 99}}, p, u);
        CHECK(u.guards[funit::G_CW] == 1 && u.guard_exec[funit::G_CW] == 10, "guards: CW %llu / %llu", (unsigned long long)u.guards[funit::G_CW],
              (unsigned long long)u.guard_exec[funit::G_CW]);
        CHECK(u.guards[funit::G_LOAD] == 2 && u.guard_exec[funit::G_LOAD] == 6, "guards: LOAD %llu / %llu",
              (unsigned long long)u.guards[funit::G_LOAD], (unsigned long long)u.guard_exec[funit::G_LOAD]);
        CHECK(u.guards[funit::G_OTHER] == 1 && u.guard_exec[funit::G_OTHER] == 0, "guards: an unknown kind counts as other, never executed");
    }
    {
        // 20 words: body 0-4 and 8-14, a guard 5-7, an exit 15-19 out of line; instructions at words 0 (0x100) and 8 (0x105)
        ur::Unit u;
        ur::count_words(20, {{0, jit::P_BODY}, {5, jit::P_GUARD}, {8, jit::P_BODY}, {15, jit::P_EXIT}}, {{0, 0x100}, {8, 0x105}}, {{15, 20}}, p, u);
        CHECK(u.total_words == 20 && u.cold_words == 5, "words: total %llu cold %llu", (unsigned long long)u.total_words, (unsigned long long)u.cold_words);
        CHECK(u.words[jit::P_BODY] == 12 && u.word_exec[jit::P_BODY] == 5 * 10 + 7 * 3, "words: body %llu / %llu",
              (unsigned long long)u.words[jit::P_BODY], (unsigned long long)u.word_exec[jit::P_BODY]);
        CHECK(u.words[jit::P_GUARD] == 3 && u.word_exec[jit::P_GUARD] == 30, "words: guard %llu / %llu",
              (unsigned long long)u.words[jit::P_GUARD], (unsigned long long)u.word_exec[jit::P_GUARD]);
        CHECK(u.words[jit::P_EXIT] == 0 && u.word_exec[jit::P_EXIT] == 0, "words: the out-of-line exit is cold only");
        uint64_t s = u.cold_words;
        for (int k = 0; k < jit::P_N; k++) s += u.words[k];
        CHECK(s == 20, "words: every word counted once (%llu)", (unsigned long long)s);
    }
    {
        // words before the first instruction's start belong to it; no records: all body
        ur::Unit u;
        ur::count_words(6, {}, {{2, 0x100}}, {}, p, u);
        CHECK(u.words[jit::P_BODY] == 6 && u.word_exec[jit::P_BODY] == 60, "words: no records %llu / %llu",
              (unsigned long long)u.words[jit::P_BODY], (unsigned long long)u.word_exec[jit::P_BODY]);
    }
    {
        // tier 1 (claim): block A covers 0x100, 0x105 (outside the function: left out); block B covers 0x105 again
        // and 0x10a: 0x105's words count in A only. Function bytes [0x100, 0x105) and [0x10a, 0x110)
        ur::Unit u;
        ur::Claim c;
        c.inside = {{0x100, 0x105}, {0x10a, 0x110}};
        ur::Profile q = p;
        q.insn[0x10a] = 2;
        ur::count_words(8, {}, {{0, 0x100}, {4, 0x105}}, {}, q, u, &c);  // A: 4 words of 0x100, 4 of 0x105 (outside)
        CHECK(u.words[jit::P_BODY] == 4 && u.word_exec[jit::P_BODY] == 40, "claim: outside left out %llu / %llu",
              (unsigned long long)u.words[jit::P_BODY], (unsigned long long)u.word_exec[jit::P_BODY]);
        ur::count_words(6, {}, {{0, 0x100}, {3, 0x10a}}, {}, q, u, &c);  // B: 0x100 again (taken), 3 words of 0x10a
        CHECK(u.words[jit::P_BODY] == 7 && u.word_exec[jit::P_BODY] == 46 && u.total_words == 7, "claim: taken left out %llu / %llu",
              (unsigned long long)u.words[jit::P_BODY], (unsigned long long)u.word_exec[jit::P_BODY]);
    }
    {
        // PowerPC word classes (the cost model's columns), and count_words charging executions by class
        const struct { uint32_t w; ur::WordClass c; const char *n; } cls[] = {
            {0x80640008, ur::W_LOAD, "lwz"}, {0x7C64282E, ur::W_LOAD, "lwzx"}, {0x7C64242C, ur::W_LOAD, "lwbrx"}, {0xC0230004, ur::W_LOAD, "lfs"},
            {0x90640008, ur::W_STORE, "stw"}, {0x7C64292E, ur::W_STORE, "stwx"}, {0xD0230004, ur::W_STORE, "stfs"}, {0x7C0327EC, ur::W_STORE, "dcbz"},
            {0x48000010, ur::W_BRANCH, "b"}, {0x4182000C, ur::W_BRANCH, "beq"}, {0x4E800420, ur::W_INDIRECT, "bctr"},
            {0x4E800020, ur::W_INDIRECT, "blr"}, {0xFC21102A, ur::W_FP, "fadd"}, {0xEC2100B2, ur::W_FP, "fmuls"},
            {0xFC00048E, ur::W_SPR, "mffs"}, {0xFDFE058E, ur::W_SPR, "mtfsf"}, {0x7C6802A6, ur::W_SPR, "mflr"}, {0x7C632214, ur::W_INT, "add"},
            {0x5463103A, ur::W_INT, "rlwinm"}, {0x4C421182, ur::W_INT, "crxor"}};
        for (auto &c : cls) CHECK(ur::classify(c.w) == c.c, "class: %s %08x -> %s", c.n, c.w, ur::class_name(ur::classify(c.w)));
        const uint32_t code[4] = {0x80640008, 0x7C632214, 0x90640008, 0x4E800020};
        ur::Unit u;
        ur::count_words(4, {}, {{0, 0x100}}, {{3, 4}}, p, u, nullptr, code);
        CHECK(u.word_cls[jit::P_BODY][ur::W_LOAD] == 10 && u.word_cls[jit::P_BODY][ur::W_INT] == 10 && u.word_cls[jit::P_BODY][ur::W_STORE] == 10 &&
              u.word_cls[jit::P_BODY][ur::W_INDIRECT] == 0, "class counts: executions per class, cold words left out");
    }
    {
        FILE *f = fopen("/tmp/unit_prof.txt", "w");
        fprintf(f, "I 00000100 7\nC 00000200 2\nI 00000100 1\nI 00000104 5\n");
        fclose(f);
        ur::Profile q;
        CHECK(q.read("/tmp/unit_prof.txt") && q.at(0x100) == 8 && q.at(0x104) == 5 && q.calls[0x200] == 2 && q.at(0x200) == 0,
              "profile: read / sum / calls apart");
    }
}

// 2. the premise on the backend: guard counters == executions of the guarded instruction (no guard fired)
static void premise(long cases)
{
    long compared = 0, skipped_fired = 0, sites_seen = 0;
    for (const Prog &p : progs()) {
        if (!strcmp(p.name, "native in F")) continue;  // F's loop runs in the native: not unit code
        for (long it = 0; it < cases; it++) {
            J.flush_all();
            J.fu_sites.clear();
            load(J, p);
            Cpu st;
            random_state(st, p);
            static uint8_t data0[0x200];
            memcpy(data0, ram + DATA, 0x200);
            Cpu a = st;
            J.fu_refused_.clear();
            J.fu_hot_.insert(F);
            for (int k = 0; k < 20 && a.eip != STOP && a.fault == Fault::None; k++) J.run(a, 1000);
            bool fired = false;
            std::vector<ur::Site> sites;
            std::map<uint32_t, std::vector<uint32_t>> ran;  // guarded eip -> each site's executions
            for (const jit::Jit::FuSite &s : J.fu_sites) {
                if (s.kind == 2 && s.n) fired = true;
                if (s.kind == 6) sites.push_back({s.eip, (uint8_t)(s.op >> 8)}), ran[s.eip].push_back(s.n);
            }
            if (fired) { skipped_fired++; continue; }
            // the interpreter from the same start: executions per instruction (the exact profile)
            memcpy(ram + DATA, data0, 0x200);
            put_le(ram + STACK, STOP);
            ur::Profile prof;
            Cpu b = st;
            for (int k = 0; k < 2000 && b.eip != STOP && b.fault == Fault::None; k++) prof.insn[b.eip]++, step(b);
            for (auto &kv : ran)
                for (uint32_t n : kv.second) {
                    sites_seen++;
                    CHECK(n == prof.at(kv.first), "%s case %ld: guard at %08x ran %u times, its instruction %llu", p.name, it, kv.first, n,
                          (unsigned long long)prof.at(kv.first));
                }
            ur::Unit u;
            ur::count_guards(sites, prof, u);
            uint64_t want = 0, got = 0;
            for (auto &kv : ran) for (uint32_t n : kv.second) want += n;
            for (int k = 0; k < funit::G_N; k++) got += u.guard_exec[k];
            CHECK(got == want, "%s case %ld: harness guard executions %llu, backend counters %llu", p.name, it, (unsigned long long)got,
                  (unsigned long long)want);
            compared++;
        }
    }
    printf("UNIT premise: %ld cases compared (%ld skipped: a guard fired), %ld guard sites\n", compared, skipped_fired, sites_seen);
    CHECK(compared > 0 && sites_seen > 0, "premise: nothing compared");
}

int main(int argc, char **argv)
{
    const long cases = argc > 1 ? atol(argv[1]) : 40;
    counting();
    map_ram();
    if (!J.init(mem, ram, 0, RAM, 8u << 20)) { printf("UNIT: FAIL (jit init)\n"); return 2; }
    J.funit = J.funit_ir = true;
    J.fu_count = true;
    J.install_natives(&native_desc, 1);
    premise(cases);
    printf("UNIT %ld failures\n", fails);
    printf("UNIT: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
