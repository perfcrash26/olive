// Oracle vectors through the JIT (one instruction per block), on PPC Linux under qemu or on any PPC host:
// jit_replay vectors.bin [max-fail-logs]
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <vector>

#include "jit/jit.h"
#include "jit/x87/fast.h"
#include "../replay/replay.h"

static x86::jit::Jit g_jit;

static void setup(x86::Memory &mem, uint8_t *scr, uint32_t base, uint32_t size)
{
    if (!g_jit.init(mem, scr, base, size, 4u << 20)) { fprintf(stderr, "jit init failed\n"); exit(2); }
    g_jit.max_block_insns = 1;
    g_jit.allow_outside_ram = true;
}
static void engine(x86::Cpu &c)
{
    g_jit.flush_all();  // the replay rewrites the code bytes for every vector
    g_jit.run(c, 1);
}
static void log_line(const char *s) { puts(s); }

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: jit_replay vectors.bin [max-fail-logs]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> data;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(f);
    g_replay_setup = setup;
    g_replay_engine = engine;
    ReplayResult r = replay_vectors(data.data(), data.size(), log_line, argc > 2 ? atoi(argv[2]) : 40);
    const auto &s = g_jit.stats;
    printf("jit: %llu blocks, %llu instructions translated, %llu through the interpreter, %llu dispatcher steps\n",
           (unsigned long long)s.blocks, (unsigned long long)s.insns, (unsigned long long)s.fallback_insns,
           (unsigned long long)s.interp_steps);
    printf("jit x87 runs: %llu compiled (%llu instructions), commits %llu, bails %llu, prologue refusals %llu\n",
           (unsigned long long)s.x87_runs, (unsigned long long)s.x87_run_insns, (unsigned long long)x86::jit::g_x87_run_stats[0],
           (unsigned long long)x86::jit::g_x87_run_stats[1], (unsigned long long)x86::jit::g_x87_run_stats[2]);
    // opcodes still run by the interpreter (vectors are one instruction each: counts per form)
    std::vector<std::pair<uint64_t, int>> v;
    for (int o = 0; o < 0x200; o++)
        if (s.fallback_ops[o]) v.push_back({s.fallback_ops[o], o});
    std::sort(v.rbegin(), v.rend());
    printf("jit fallbacks by opcode:");
    for (size_t i = 0; i < v.size(); i++) printf(" %03x:%llu", v[i].second, (unsigned long long)v[i].first);
    printf("\n");
    return r.bad_file ? 2 : (r.fail ? 1 : 0);
}
