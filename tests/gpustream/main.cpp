// olive::StreamHash (src/hw/nv2a/stream_hash.h, D1a): the per-frame hash of the GPU backend's calls.
//   tests/gpustream/run.sh     prints "gpustream: PASS" / "FAIL"
#include <stdio.h>
#include <string.h>

#include "../../src/hw/nv2a/stream_hash.h"

using olive::StreamHash;
static int g_fail;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("gpustream FAIL %s\n", what), g_fail++;
}

// a frame of calls: two draws (vertex bytes v), a clear, a state block
static uint64_t frame(StreamHash &s, const char *v, uint32_t clear, StreamHash::Kind k2 = StreamHash::DRAW)
{
    s.call(StreamHash::DRAW, v, strlen(v));
    s.call(k2, v, strlen(v));
    s.call(StreamHash::CLEAR_COLOR, &clear, 4);
    const uint32_t st[3] = {1, 2, 3};
    s.call(StreamHash::STATE, st, sizeof st);
    return s.end_frame();
}

int main()
{
    StreamHash a, b;
    const uint64_t a1 = frame(a, "abcd", 7), a2 = frame(a, "abcd", 7);
    expect(a1 == a2, "the same frame twice: the same hash (each frame starts fresh)");
    expect(a.frames.size() == 2 && a.frames[0] == a1, "frames kept in order");
    expect(frame(b, "abce", 7) != a1, "one vertex byte differs");
    StreamHash c;
    expect(frame(c, "abcd", 8) != a1, "a clear value differs");
    StreamHash d;
    expect(frame(d, "abcd", 7, StreamHash::DRAW_ARRAYS) != a1, "the same bytes as another kind of call");
    {  // order of calls
        StreamHash e, f;
        const uint32_t x = 1, y = 2;
        e.call(StreamHash::STATE, &x, 4), e.call(StreamHash::STATE, &y, 4);
        f.call(StreamHash::STATE, &y, 4), f.call(StreamHash::STATE, &x, 4);
        expect(e.end_frame() != f.end_frame(), "call order");
    }
    {  // a call split differently (length is part of the call)
        StreamHash e, f;
        e.call(StreamHash::STATE, "abcd", 4);
        f.call(StreamHash::STATE, "ab", 2), f.call(StreamHash::STATE, "cd", 2);
        expect(e.end_frame() != f.end_frame(), "call boundaries");
    }
    {  // same call count, and without lengths the same bytes: "ab" + (kind word)"cd" vs "ab"(kind word) + "cd"
        StreamHash e, f;
        const uint8_t k[4] = {StreamHash::STATE, 0, 0, 0};  // the kind word as the hash sees it (little-endian host)
        const uint8_t k_be[4] = {0, 0, 0, StreamHash::STATE};  // ... or big-endian (the PowerPC build)
        const uint32_t one = 1;
        const uint8_t *kw = *(const uint8_t *)&one ? k : k_be;
        uint8_t e2[6] = {kw[0], kw[1], kw[2], kw[3], 'c', 'd'}, f1[6] = {'a', 'b', kw[0], kw[1], kw[2], kw[3]};
        e.call(StreamHash::STATE, "ab", 2), e.call(StreamHash::STATE, e2, 6);
        f.call(StreamHash::STATE, f1, 6), f.call(StreamHash::STATE, "cd", 2);
        expect(e.end_frame() != f.end_frame(), "call lengths (same count, same bytes without them)");
    }
    {  // an empty frame and a frame with an empty call differ
        StreamHash e, f;
        f.call(StreamHash::STATE, "", 0);
        expect(e.end_frame() != f.end_frame(), "an empty call counts");
    }
    printf("gpustream: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail != 0;
}
