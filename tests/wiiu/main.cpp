// Wii U replay runner: replays content/vectors.bin through the interpreter on the big-endian host, logs over UDP.
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <sysapp/launch.h>
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>
#include <whb/proc.h>

#include <malloc.h>
#include <stdio.h>

#include "../replay/replay.h"

static void log_line(const char *s) { WHBLogPrintf("[olive] %s", s); }

int main(int, char **)
{
    WHBProcInit();
    WHBLogUdpInit();
    WHBLogCafeInit();
    log_line("x86 replay start");

    ReplayResult r{};
    FILE *f = fopen("/vol/content/vectors.bin", "rb");
    if (!f) {
        log_line("cannot open /vol/content/vectors.bin");
    } else {
        fseek(f, 0, SEEK_END);
        long n = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint8_t *data = (uint8_t *)malloc((size_t)n);
        size_t got = data ? fread(data, 1, (size_t)n, f) : 0;
        fclose(f);
        if (got != (size_t)n) {
            log_line("short read of vectors.bin");
        } else {
            uint64_t t0 = OSGetSystemTime();
            r = replay_vectors(data, got, log_line, 20);
            char buf[96];
            snprintf(buf, sizeof buf, "replay took %u ms", (unsigned)OSTicksToMilliseconds(OSGetSystemTime() - t0));
            log_line(buf);
        }
        free(data);
    }

    char done[96];
    snprintf(done, sizeof done, "X86 REPLAY DONE result=%s run=%u fail=%u", (r.run && !r.fail && !r.bad_file) ? "PASS" : "FAIL",
             r.run, r.fail);
    log_line(done);
    WHBLogPrint("CEMU_RUN_DONE");
    for (int s = 5; s <= 30; s += 5) {  // console: stay up so the UDP lines get out
        OSSleepTicks(OSMillisecondsToTicks(5000));
        log_line(done);
    }
    SYSLaunchMenu();
    while (WHBProcIsRunning()) OSSleepTicks(OSMillisecondsToTicks(50));
    WHBLogUdpDeinit();
    WHBProcShutdown();
    return 0;
}
