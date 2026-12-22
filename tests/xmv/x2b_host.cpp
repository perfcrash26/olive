// X2b, the native XMV module (src/host/xmv/xmv_native.cpp) on the frames a game's player decoded (OLIVE_XMVDUMP .xpk
// files: geometry and packet), with the guest's double buffer emulated (frame k: back = set k % 2, shown = the other):
//   - in order from the first frame: every frame taken, written only into the back set (guard bytes around every
//     plane, the shown set unchanged), a skipped frame (no picture) = the shown set; key frames as FFmpeg sees them;
//   - determinism: the same frames again on fresh buffers give the same pictures;
//   - loop: the whole video again right after its end (the player's loop): the same pictures;
//   - join: from a frame after the start (a state load mid-video): held (the shown set) until the next key frame,
//     then the same pictures as in order;
//   - break: a shown set that is not the module's last picture: counted, held until the next key frame;
//   - a second context (another stream): its own decoder.
//   tests/xmv/x2b-run.sh runs it under qemu-ppc;  x2b_host <dir with NNNNN.xpk>   prints "X2BHOST: PASS" / "FAIL"
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>
#include <vector>

#include "host/xmv/xmv_native.h"

static int g_bad;
static void check(bool ok, const std::string &what)
{
    if (!ok) g_bad++;
    printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
struct Pkt {
    uint32_t ctx, w, h, mbw, mbh, ext;
    std::vector<uint8_t> data;
};
static uint32_t le(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static const uint32_t GUARD = 64, S_MID = 40000;
struct Sets {  // two plane sets with guard bytes around every plane
    std::vector<uint8_t> buf[2][3];
    uint32_t len[3] = {};
    void init(const Pkt &p)
    {
        const uint32_t mb = p.mbw * p.mbh;
        for (int q = 0; q < 3; q++) {
            len[q] = (q ? 64 : 256) * mb;
            for (int s = 0; s < 2; s++) buf[s][q].assign(len[q] + 2 * GUARD, 0xA5), memset(buf[s][q].data() + GUARD, 0x80, len[q]);
        }
    }
    uint8_t *pl(int s, int q) { return buf[s][q].data() + GUARD; }
    bool guards() const
    {
        for (int s = 0; s < 2; s++)
            for (int q = 0; q < 3; q++)
                for (uint32_t i = 0; i < GUARD; i++)
                    if (buf[s][q][i] != 0xA5 || buf[s][q][GUARD + len[q] + i] != 0xA5) return false;
        return true;
    }
    uint32_t sum(int s) const
    {
        uint32_t h = 2166136261u;
        for (int q = 0; q < 3; q++)
            for (uint32_t i = 0; i < len[q]; i++) h = (h ^ buf[s][q][GUARD + i]) * 16777619u;
        return h;
    }
};
static x86::hle::XmvFrame frame_of(const Pkt &p, Sets &S, int k)
{
    x86::hle::XmvFrame f;
    f.ctx = p.ctx, f.data = p.data.data(), f.size = (uint32_t)p.data.size();
    f.w = (int)p.w, f.h = (int)p.h, f.mbw = (int)p.mbw, f.mbh = (int)p.mbh, f.ypitch = 16 * f.mbw, f.uvpitch = 8 * f.mbw, f.ext = p.ext;
    for (int q = 0; q < 3; q++) f.plane[q] = S.pl(k & 1, q), f.ref[q] = S.pl((k + 1) & 1, q), f.plane_len[q] = S.len[q];
    return f;
}
// plays frames [from, to) into S (frame index k picks the sets); per-frame sums of the back set after each frame
static std::vector<uint32_t> play(const std::vector<Pkt> &v, Sets &S, size_t from, size_t to, bool &ok, size_t base = 0)
{
    std::vector<uint32_t> out;
    for (size_t i = from; i < to; i++) {
        const int k = (int)(i - from + base);
        x86::hle::XmvFrame f = frame_of(v[i], S, k);
        const uint32_t ref_before = S.sum((k + 1) & 1);
        ok &= olive::xmvnat::frame(f) == 1;
        ok &= S.sum((k + 1) & 1) == ref_before && S.guards();
        out.push_back(S.sum(k & 1));
    }
    return out;
}

int main(int argc, char **argv)
{
    if (argc < 2) return fprintf(stderr, "usage: x2b_host <dir>\n"), 2;
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::vector<std::string> names;
    if (DIR *d = opendir(argv[1])) {
        while (dirent *e = readdir(d))
            if (strstr(e->d_name, ".xpk")) names.push_back(e->d_name);
        closedir(d);
    }
    std::sort(names.begin(), names.end());
    std::vector<Pkt> v;
    for (auto &n : names) {
        FILE *f = fopen((std::string(argv[1]) + "/" + n).c_str(), "rb");
        if (!f) continue;
        uint8_t h[32];
        if (fread(h, 1, 32, f) == 32 && le(h) == 0x4b505858u) {
            Pkt p{le(h + 4), le(h + 8), le(h + 12), le(h + 16), le(h + 20), le(h + 24), std::vector<uint8_t>(le(h + 28))};
            if (fread(p.data.data(), 1, p.data.size(), f) == p.data.size()) v.push_back(std::move(p));
        }
        fclose(f);
    }
    printf("X2BHOST %s: %zu frames\n", argv[1], v.size());
    if (v.size() < 4 || !olive::xmvnat::available()) {
        check(false, "frames and a build with FFmpeg wmv2");
        printf("X2BHOST: FAIL\n");
        return 1;
    }
    // the first video only (one context, one geometry)
    size_t n = 0;
    while (n < v.size() && v[n].ctx == v[0].ctx && v[n].w == v[0].w && v[n].h == v[0].h && v[n].ext == v[0].ext) n++;
    std::vector<size_t> keys;
    for (size_t i = 0; i < n; i++)
        if (olive::xmvnat::key_frame(v[i].data.data(), (uint32_t)v[i].data.size())) keys.push_back(i);
    printf("  %zu frames of one stream, key frames at", n);
    for (size_t k : keys) printf(" %zu", k);
    printf("\n");
    check(!keys.empty() && keys[0] == 0, "the stream starts with a key frame");

    olive::xmvnat::Stats s0, s1;
    Sets A;
    A.init(v[0]);
    bool ok = true;
    olive::xmvnat::reset();
    olive::xmvnat::stats(s0);
    const std::vector<uint32_t> ref = play(v, A, 0, n, ok);
    olive::xmvnat::stats(s1);
    check(ok, "in order: every frame taken, only the back set written (guards, the shown set unchanged)");
    char w[200];
    snprintf(w, sizeof w, "in order: %llu decoded + %llu skipped = %zu, none held, no errors (opens %llu)", (unsigned long long)(s1.frames - s0.frames),
             (unsigned long long)(s1.skips - s0.skips), n, (unsigned long long)(s1.opens - s0.opens));
    check(s1.frames - s0.frames + s1.skips - s0.skips == n && s1.held == s0.held && s1.errors == s0.errors && s1.opens - s0.opens == 1, w);
    {  // skipped frames: the shown set
        bool sk = true;
        size_t count = 0;
        Sets B;
        B.init(v[0]);
        olive::xmvnat::reset();
        for (size_t i = 0; i < n; i++) {
            olive::xmvnat::Stats a, b;
            olive::xmvnat::stats(a);
            x86::hle::XmvFrame f = frame_of(v[i], B, (int)i);
            olive::xmvnat::frame(f);
            olive::xmvnat::stats(b);
            if (b.skips != a.skips) count++, sk &= B.sum(i & 1) == B.sum((i + 1) & 1);
        }
        snprintf(w, sizeof w, "skipped frames (%zu): the back set = the shown set", count);
        check(sk, w);
    }
    {  // determinism and loop
        Sets B;
        B.init(v[0]);
        bool ok2 = true;
        olive::xmvnat::reset();
        const std::vector<uint32_t> again = play(v, B, 0, n, ok2);
        const std::vector<uint32_t> loop = play(v, B, 0, n, ok2, n);
        check(ok2 && again == ref, "determinism: the same frames on fresh buffers, the same pictures");
        check(loop == ref, "loop: the video again after its end, the same pictures");
    }
    {  // join after the start
        const size_t j = n / 3;
        size_t next = n;
        for (size_t k : keys)
            if (k >= j) { next = k; break; }
        Sets B;
        B.init(v[0]);
        bool ok3 = true;
        olive::xmvnat::reset();
        olive::xmvnat::stats(s0);
        const std::vector<uint32_t> got = play(v, B, j, n, ok3, j);
        olive::xmvnat::stats(s1);
        bool same = true;
        for (size_t i = next; i < n; i++) same &= got[i - j] == ref[i];
        snprintf(w, sizeof w, "join at frame %zu: held %llu frames (to the key frame at %zu), then the same pictures as in order", j,
                 (unsigned long long)(s1.held - s0.held), next);
        size_t want_held = 0;  // frames before the key frame; skipped frames among them are held too
        for (size_t i = j; i < next; i++) want_held++;
        check(ok3 && same && s1.held - s0.held == want_held, w);
    }
    {  // break: the shown set changed behind the module's back
        const size_t b = keys.size() > 1 ? keys[1] - 2 : n / 2;
        Sets B;
        B.init(v[0]);
        bool ok4 = true;
        olive::xmvnat::reset();
        play(v, B, 0, b, ok4);
        for (int i = 0; i < 4096; i++) B.pl((int)(b + 1) & 1, 0)[S_MID + i] ^= 0x5A;  // frame b's shown set (a state load: another picture)
        olive::xmvnat::stats(s0);
        play(v, B, b, b + 1, ok4, b);
        olive::xmvnat::stats(s1);
        snprintf(w, sizeof w, "break at frame %zu: counted, the frame held", b);
        check(ok4 && s1.breaks - s0.breaks == 1 && (keys.size() > 1 && b + 1 < keys[1] ? s1.held - s0.held == 1 : true), w);
    }
    {  // a second context: its own decoder (a new open, the first stream unaffected)
        Sets B, C;
        B.init(v[0]), C.init(v[0]);
        bool ok5 = true;
        olive::xmvnat::reset();
        olive::xmvnat::stats(s0);
        std::vector<Pkt> v2(v.begin(), v.begin() + (long)n);
        for (auto &p : v2) p.ctx ^= 0x1000;
        std::vector<uint32_t> a, b;
        for (size_t i = 0; i < n; i++) {
            const std::vector<uint32_t> x = play(v, B, i, i + 1, ok5, i), y = play(v2, C, i, i + 1, ok5, i);
            a.push_back(x[0]), b.push_back(y[0]);
        }
        olive::xmvnat::stats(s1);
        check(ok5 && a == ref && b == ref && s1.opens - s0.opens == 2, "two contexts interleaved: two decoders, both the same pictures as in order");
    }
    printf("X2BHOST: %s (%d failed)\n", g_bad ? "FAIL" : "PASS", g_bad);
    return g_bad ? 1 : 0;
}
