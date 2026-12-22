// Native Bink handovers against a straight play of the same .bik (tests/bink/run.sh handover <file.bik>): every frame the
// native path takes (expand true) must be copied natively (copy true) with the straight play's pixels. A copy refused
// after a native expand shows the guest's planes, which nothing decoded (the black frames at a mid-video join, 12-21);
// a join must not restart the decoder (a decoder run ahead of the guest lost its frames: decode again from the keyframe).
//   A  a video joined at frame 100 (a save state): the guest decodes while the decoder catches up from frame 1; the
//      decoder then gets time to run ahead before the guest's next frames
//   B  a loop: frames 1-10, time for the decoder to fill its ring, then frame 1 again (a restart)
// Each case 5 times (thread timing). Prints HANDOVER lines; the last "HANDOVER: PASS" or "HANDOVER: FAIL".
#include "host/bink/bink_native.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

static std::string g_path;
static uint32_t W = 640, H = 480;  // from the .bik header
static olive::bink::Tables g_t;
static std::vector<uint8_t> g_px;
static uint32_t g_hb = 0x1000;

static uint32_t fnv(const std::vector<uint8_t> &p)
{
    uint32_t x = 2166136261u;
    for (uint8_t b : p) x = (x ^ b) * 16777619u;
    return x;
}
static void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
static void drain()
{
    for (std::string l; olive::bink::next_line(l);) printf("  %s\n", l.c_str());
}
// one native frame: expand then copy; 1 = native with the reference pixels, 0 = the guest decodes (expand false),
// -1 = a native expand whose copy was refused or wrong
static int frame(uint32_t f, const std::vector<uint32_t> &ref, const char *what)
{
    const olive::bink::Hooks &hk = olive::bink::hooks();
    if (!hk.expand(g_hb, f, W, H)) {
        hk.copy(g_hb, f, g_px.data(), W * 4, W, H, g_t, nullptr);  // the guest's copy (refused: not synced)
        return 0;
    }
    std::fill(g_px.begin(), g_px.end(), 0);
    if (!hk.copy(g_hb, f, g_px.data(), W * 4, W, H, g_t, nullptr)) {
        printf("HANDOVER %s: frame %u expanded natively, copy refused (the guest would show undecoded planes)\n", what, f);
        return -1;
    }
    if (f < ref.size() && ref[f] && fnv(g_px) != ref[f]) {
        printf("HANDOVER %s: frame %u pixels %08x, straight play %08x\n", what, f, fnv(g_px), ref[f]);
        return -1;
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: handover_test file.bik\n"), 2;
    g_path = argv[1];
    uint8_t hd[28] = {};
    if (FILE *fh = fopen(argv[1], "rb")) fread(hd, 1, sizeof hd, fh), fclose(fh);
    auto le = [&](int o) { return (uint32_t)hd[o] | hd[o + 1] << 8 | hd[o + 2] << 16 | (uint32_t)hd[o + 3] << 24; };
    if (hd[0] != 'B' || hd[1] != 'I' || hd[2] != 'K' || le(8) < 113) return printf("HANDOVER: FAIL (not a Bink 1 file of 113+ frames)\n"), 1;
    W = le(20), H = le(24);
    g_px.resize((size_t)W * H * 4);
    olive::bink::Config cfg;
    cfg.open_bik = [] { return g_path; };
    olive::bink::configure(cfg);
    for (int i = 0; i < 256; i++)
        for (int l = 0; l < 2; l++) {
            g_t.ub[i][l] = (int16_t)((i - 128) * 66101 / 32768);
            g_t.ug[i][l] = (int16_t)((128 - i) * 12837 / 32768);
            g_t.vg[i][l] = (int16_t)((128 - i) * 26639 / 32768);
            g_t.vr[i][l] = (int16_t)((i - 128) * 52299 / 32768);
        }
    for (int l = 0; l < 4; l++) g_t.ysub[l] = 0x10, g_t.ymul[l] = 0x4a85, g_t.bias[l] = 0x7f00;
    const olive::bink::Hooks &hk = olive::bink::hooks();
    const uint32_t J = 100, N = J + 12;

    // the reference: frames 1..N played straight
    std::vector<uint32_t> ref(N + 1, 0);
    for (uint32_t f = 1; f <= N; f++) {
        if (!hk.expand(g_hb, f, W, H) || !hk.copy(g_hb, f, g_px.data(), W * 4, W, H, g_t, nullptr)) {
            printf("HANDOVER reference: frame %u refused\nHANDOVER: FAIL\n", f);
            drain();
            return 1;
        }
        ref[f] = fnv(g_px);
    }
    hk.close(g_hb);
    drain();
    printf("HANDOVER reference: frames 1-%u (frame %u %08x)\n", N, J, ref[J]);

    int bad = 0;
    for (int run = 0; run < 5; run++) {
        // A: joined at frame J; the guest decodes until the decoder catches up
        g_hb++;
        olive::bink::Stats s0;
        olive::bink::stats(s0);
        uint32_t f = J, guest = 0, native = 0;
        for (; f <= N; f++) {
            int r = frame(f, ref, "A");
            if (r < 0) { bad++; break; }
            if (r == 0) {
                if (native) { printf("HANDOVER A: frame %u back to the guest after native frames\n", f), bad++; break; }
                guest++;
                sleep_ms(f == J ? 1500 : 5);  // the guest's frame time: the decoder runs meanwhile
            } else {
                native++;
            }
        }
        hk.close(g_hb);
        olive::bink::Stats s;
        olive::bink::stats(s);
        printf("HANDOVER A run %d: guest %u native %u (decoded so far %llu, restarts %llu)\n", run, guest, native,
               (unsigned long long)s.decoded, (unsigned long long)s.restarts);
        if (f > N && !native) bad++;  // never caught up
        if (s.restarts != s0.restarts) {  // the decoder ran past the guest's frame and lost it from its ring: decode
            printf("HANDOVER A: the join restarted the decoder (from frame 1 again: a stall)\n");  // again from the keyframe
            bad++;
        }
        drain();

        // B: a loop: 1-10, the ring fills, then 1 again
        g_hb++;
        bool ok = true;
        for (uint32_t g = 1; ok && g <= 10; g++) ok = frame(g, ref, "B") == 1;
        sleep_ms(200);
        for (uint32_t g = 1; ok && g <= 5; g++) ok = frame(g, ref, "B loop") == 1;
        hk.close(g_hb);
        if (!ok) bad++;
        printf("HANDOVER B run %d: %s\n", run, ok ? "ok" : "bad");
        drain();
    }
    printf("HANDOVER: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
