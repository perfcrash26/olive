// Host gate runner: olive_gate <content-dir> <work-dir> [-v] [gate-name...]
// Runs tests/gates/gates.txt style gates (test/gate.h); prints one GATE line each and exits 0 when all pass.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <vector>

#include "test/gate.h"

static bool verbose = false;
static void log_line(const char *s)
{
    if (verbose) { printf("    %s\n", s); fflush(stdout); }
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: olive_gate content-dir work-dir [-v] [-e interp|jit|tier2] [gate...]\n"); return 2; }
    std::string content = argv[1], work = argv[2];
    std::vector<std::string> only;
    std::string engine = "interp";
    if (const char *s = getenv("OLIVE_GATE_SHOTS")) olive::GateRun::shot_dir = s;
    // instructions per step (the Wii U suite uses 2M): results must not depend on it
    uint64_t budget = getenv("OLIVE_GATE_BUDGET") ? strtoull(getenv("OLIVE_GATE_BUDGET"), nullptr, 0) : 50000000;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "-v")) verbose = true;
        else if (!strcmp(argv[i], "-e") && i + 1 < argc) engine = argv[++i];
        else only.push_back(argv[i]);
    }
    std::vector<uint8_t> txt;
    if (!olive::read_file(content + "/gates.txt", txt)) { fprintf(stderr, "no %s/gates.txt\n", content.c_str()); return 2; }
    std::vector<olive::Gate> gates;
    std::string err;
    if (!olive::parse_gates(std::string(txt.begin(), txt.end()), gates, err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    unsigned run = 0, passed = 0;
    for (auto &g : gates) {
        if (!only.empty()) {
            bool want = false;
            for (auto &o : only) want |= o == g.name;
            if (!want) continue;
        }
        clock_t t0 = clock();
        olive::GateRun r(g, content, work, log_line, engine);
        while (!r.step(budget)) {}
        double ms = (double)(clock() - t0) * 1000.0 / CLOCKS_PER_SEC;
        printf("GATE %-6s %-20s %s  %s  [%.0f ms]\n", engine.c_str(), g.name.c_str(), r.pass ? "PASS" : "FAIL", r.detail.c_str(), ms);
        fflush(stdout);
        if (!r.pass)
            for (size_t i = r.lines().size() > 15 ? r.lines().size() - 15 : 0; i < r.lines().size(); i++)
                printf("    | %s\n", r.lines()[i].c_str());
        run++;
        passed += r.pass;
    }
    printf("SUITE %u/%u passed\n", passed, run);
    return passed == run && run ? 0 : 1;
}
