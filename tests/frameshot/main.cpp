// olive::FrameShot (src/hw/nv2a/frame_shot.h, D1d): the flip's colour surface kept for tools/frame-compare.py.
//   tests/frameshot/run.sh     prints "frameshot: PASS" / "FAIL"; then frame-compare reads the files written here
// Checks: the span is surface_hash's (clamped at the end of RAM), the shot's FNV-1a is the flip hash, the file
// header and body, a short shot padded to pitch x h.
#include <stdio.h>
#include <string.h>

#include <string>

#include "../../src/hw/nv2a/frame_shot.h"

using namespace olive;
static int g_fail;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("frameshot FAIL %s\n", what), g_fail++;
}

static std::string slurp(const char *path)
{
    std::string s;
    if (FILE *f = fopen(path, "rb")) {
        char b[4096];
        size_t n;
        while ((n = fread(b, 1, sizeof b, f)) > 0) s.append(b, n);
        fclose(f);
    }
    return s;
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "/tmp";
    const uint32_t RAM = 1u << 16;
    static uint8_t ram[1u << 16];
    for (uint32_t i = 0; i < RAM; i++) ram[i] = (uint8_t)(i * 7 + (i >> 8));

    // a 16x8 X8R8G8B8 surface, pitch 80 (16 bytes of padding a row) at 0x1000
    expect(shot_span(0x1000, 80, 8, RAM) == 640, "span = pitch x h");
    expect(shot_span(RAM - 100, 80, 8, RAM) == 100, "span clamped at the end of RAM");
    expect(shot_span(RAM, 80, 8, RAM) == 0, "span 0 past RAM");

    FrameShot s;
    expect(!s.taken(), "a fresh shot is empty");
    take_frame_shot(s, ram, RAM, 0x1000, 0x4, 80, 16, 8);
    expect(s.taken() && s.bytes.size() == 640, "640 bytes taken");
    expect(!memcmp(s.bytes.data(), ram + 0x1000, 640), "the surface's bytes");
    expect(surface_fnv(s.bytes.data(), (uint32_t)s.bytes.size()) == surface_fnv(ram + 0x1000, 640),
           "the shot's FNV is the flip hash (the same bytes)");
    uint32_t known = 2166136261u;  // FNV-1a by hand over three bytes
    const uint8_t abc[3] = {'a', 'b', 'c'};
    for (uint8_t c : abc) known = (known ^ c) * 16777619u;
    expect(surface_fnv(abc, 3) == known && known == 0x1a47e90bu, "FNV-1a of \"abc\"");

    const std::string a = std::string(dir) + "/a.frm";
    expect(write_frame_shot(a.c_str(), s), "write a.frm");
    const std::string fa = slurp(a.c_str());
    const std::string hd = "OLIVEFRM fmt=4 w=16 h=8 pitch=80\n";
    expect(fa.compare(0, hd.size(), hd) == 0, "header line");
    expect(fa.size() == hd.size() + 640 && !memcmp(fa.data() + hd.size(), ram + 0x1000, 640), "body = the bytes");

    // the same frame written again (b.frm): frame-compare must say SAME; c.frm: one pixel's red +40 (DIFFER at the
    // default fraction: 1 of 128 pixels); run.sh checks both verdicts
    expect(write_frame_shot((std::string(dir) + "/b.frm").c_str(), s), "write b.frm");
    FrameShot c = s;
    c.bytes[5 * 80 + 3 * 4 + 2] += 40;  // row 5, pixel 3, red (B, G, R, X in memory)
    expect(write_frame_shot((std::string(dir) + "/c.frm").c_str(), c), "write c.frm");

    // a surface running past RAM: 100 bytes taken, the file padded to pitch x h
    FrameShot t;
    take_frame_shot(t, ram, RAM, RAM - 100, 0x4, 80, 16, 8);
    expect(t.bytes.size() == 100, "short shot");
    const std::string ts = std::string(dir) + "/t.frm";
    expect(write_frame_shot(ts.c_str(), t), "write t.frm");
    const std::string ft = slurp(ts.c_str());
    expect(ft.size() == hd.size() + 640 && ft[hd.size() + 100] == 0 && ft[hd.size() + 639] == 0, "padded to pitch x h");

    expect(!write_frame_shot("/nonexistent-dir/x.frm", s), "an unwritable path fails");
    printf("frameshot: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
