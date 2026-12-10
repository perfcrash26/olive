// Host test of src/host/bink/bink_native.cpp (tests/bink/run.sh): plays a .bik through the hooks the natives call (expand,
// then copy, frame by frame, as Halo's BinkDoFrame / BinkCopyToBuffer do) and writes PPM frames. The YUV tables are
// built the way Halo's Bink builds them (0x1bbb50: entry i = trunc((i - 128) * k / 32768), words duplicated).
//   bink_host <file.bik> <frames> <outdir> [frame,frame,...]
#include "host/bink/bink_native.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

static std::string g_path;

int main(int argc, char **argv)
{
    if (argc < 4) return fprintf(stderr, "usage: bink_host file.bik frames outdir [frames]\n"), 2;
    g_path = argv[1];
    const uint32_t n = (uint32_t)atoi(argv[2]);
    std::set<uint32_t> dump;
    if (argc > 4)
        for (char *p = strtok(argv[4], ","); p; p = strtok(nullptr, ",")) dump.insert((uint32_t)atoi(p));
    olive::bink::Config cfg;
    cfg.open_bik = [] { return g_path; };
    cfg.clock_us = [] {
        return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    olive::bink::configure(cfg);
    printf("BINKHOST conversion self-test: %s\n", olive::bink::convert_self_test(12345) ? "ok" : "FAIL");
    const olive::bink::Hooks &hk = olive::bink::hooks();
    olive::bink::Tables t;
    for (int i = 0; i < 256; i++)
        for (int l = 0; l < 2; l++) {
            t.ub[i][l] = (int16_t)((i - 128) * 66101 / 32768);
            t.ug[i][l] = (int16_t)((128 - i) * 12837 / 32768);
            t.vg[i][l] = (int16_t)((128 - i) * 26639 / 32768);
            t.vr[i][l] = (int16_t)((i - 128) * 52299 / 32768);
        }
    for (int l = 0; l < 4; l++) t.ysub[l] = 0x10, t.ymul[l] = 0x4a85, t.bias[l] = 0x7f00;
    const uint32_t w = 640, h = 480, hb = 0x1000;
    std::vector<uint8_t> px((size_t)w * h * 4);
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t ok = 0, f0 = getenv("BINK_START") ? (uint32_t)atoi(getenv("BINK_START")) : 1, guest = 0;
    // BINK_START: a video joined in the middle (a save state): the guest decodes (5 ms a frame here) until the native
    // path has caught up
    while (f0 > 1 && !hk.expand(hb, f0, w, h)) guest++, f0++, std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (guest) printf("BINKHOST the guest decoded %u frames while the decoder caught up\n", guest);
    for (uint32_t f = f0; f <= n; f++) {
        if ((f > f0 || !guest) && !hk.expand(hb, f, w, h)) { fprintf(stderr, "expand refused at frame %u\n", f); break; }
        if (!hk.copy(hb, f, px.data(), w * 4, w, h, t, nullptr)) { fprintf(stderr, "copy refused at frame %u\n", f); break; }
        ok++;
        if (dump.count(f)) {
            char fn[256];
            snprintf(fn, sizeof fn, "%s/frame%05u.ppm", argv[3], f);
            FILE *o = fopen(fn, "wb");
            fprintf(o, "P6 %u %u 255\n", w, h);
            for (size_t i = 0; i < (size_t)w * h; i++) fputc(px[4 * i + 2], o), fputc(px[4 * i + 1], o), fputc(px[4 * i], o);
            fclose(o);
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    hk.close(hb);
    olive::bink::Stats s;
    olive::bink::stats(s);
    for (std::string l; olive::bink::next_line(l);) printf("%s\n", l.c_str());
    printf("BINKHOST frames %u in %.0f ms | decoded %llu shown %llu waits %llu (%llu ms) decode %llu ms convert %llu ms copy %llu ms errors %llu\n",
           ok, ms, (unsigned long long)s.decoded, (unsigned long long)s.shown, (unsigned long long)s.waits,
           (unsigned long long)(s.wait_us / 1000), (unsigned long long)(s.decode_us / 1000), (unsigned long long)(s.convert_us / 1000),
           (unsigned long long)(s.copy_us / 1000), (unsigned long long)s.errors);
    return ok == n + 1 - f0 ? 0 : 1;
}
