// Host replay runner: replay <vectors.bin> [max-fail-logs]
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#include "replay.h"

static void log_line(const char *s) { puts(s); }

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: replay vectors.bin [max-fail-logs]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> data;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) data.insert(data.end(), buf, buf + n);
    fclose(f);
    ReplayResult r = replay_vectors(data.data(), data.size(), log_line, argc > 2 ? atoi(argv[2]) : 40);
    return r.bad_file ? 2 : (r.fail ? 1 : 0);
}
