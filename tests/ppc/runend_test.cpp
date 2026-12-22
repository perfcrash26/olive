// How a battery run ends (frontends/wiiu/bench/run_end.h): hash= checkpoints, walls= (wall time), state=boot.
// A vblank loop as the console's (bench::frame: the wall check, then the checkpoints) with a made-up clock.
//   tests/ppc/run.sh runend      prints "RUNEND: PASS" / "FAIL"
#include "../../frontends/wiiu/bench/run_end.h"
#include <cstdio>

using namespace olive::runend;

static int g_fails;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("RUNEND FAIL %s\n", what), g_fails++;
}

struct Run {
    std::vector<uint64_t> taken;  // vblanks the checkpoints were taken at
    uint64_t report = 0, end = 0;
};

// vblanks from base on, ms_per_vb wall ms each; ends at the report vblank, as the battery
static Run run(Checkpoints &c, uint64_t ms_per_vb, uint64_t limit = 1000000)
{
    Run r;
    r.report = c.last();
    size_t n = 0;
    for (uint64_t vb = c.base + 1; vb < c.base + limit; vb++) {
        if (c.wall_end(vb, (vb - c.base) * ms_per_vb, n)) r.report = vb;
        while (n < c.at.size() && vb >= c.at[n]) r.taken.push_back(vb), n++;
        if (vb >= r.report) { r.end = vb; break; }
    }
    return r;
}

int main()
{
    // hash= parsing
    expect(parse_hash("1700") == std::vector<uint64_t>{1700}, "hash=1700");
    expect(parse_hash("1800,600,1200") == (std::vector<uint64_t>{600, 1200, 1800}), "hash sorted");
    expect(parse_hash("0,5,,7") == (std::vector<uint64_t>{5, 7}), "zeros dropped");
    expect(parse_hash("1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18").size() == 16, "at most 16");
    // state=boot
    const std::string boot = "boot", file = "save-2970.xst";
    expect(boot_run(&boot) && !boot_run(&file) && !boot_run(nullptr), "state=boot");

    {  // no walls: every checkpoint, the last ends the run
        Checkpoints c;
        c.set(2970, parse_hash("600,1200,1800"));
        const Run r = run(c, 100);
        expect(r.taken == (std::vector<uint64_t>{3570, 4170, 4770}) && r.end == 4770 && !c.wall_hit, "no walls");
    }
    {  // walls=60 at 86 ms a vblank (Halo after Cortana): the run ends at the first vblank past 60 s; later checkpoints go
        Checkpoints c;
        c.set(7787, parse_hash("200,60000"));
        c.wall_ms = 60000;
        const Run r = run(c, 86);
        const uint64_t vb = 7787 + (60000 + 85) / 86;  // the first vblank with (vb - base) * 86 >= 60000
        expect(c.wall_hit && r.end == vb && r.report == vb, "walls: ends at the first vblank past it");
        expect(r.taken == (std::vector<uint64_t>{7987, vb}), "walls: the reached checkpoint kept, the last at the end");
        expect(c.rel == (std::vector<uint64_t>{200, vb - 7787}) && c.at.size() == 2, "walls: the RESULT names (relative)");
    }
    {  // walls after the last checkpoint: nothing changes (the run ended)
        Checkpoints c;
        c.set(0, parse_hash("100"));
        c.wall_ms = 300000;
        const Run r = run(c, 1000);
        expect(!c.wall_hit && r.end == 100 && r.taken == std::vector<uint64_t>{100}, "walls after the end");
        expect(!c.wall_end(400, 400000, 1) && c.at == std::vector<uint64_t>{100}, "walls once every checkpoint was taken");
    }
    {  // walls before the first checkpoint: one checkpoint, at the wall
        Checkpoints c;
        c.set(5727, parse_hash("60000"));
        c.wall_ms = 30000;
        const Run r = run(c, 1000);
        expect(c.wall_hit && r.end == 5757 && r.taken == std::vector<uint64_t>{5757} && c.rel == std::vector<uint64_t>{30},
               "walls before any checkpoint");
    }
    printf("RUNEND: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails != 0;
}
