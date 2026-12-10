// Library natives, Bink 1 (RAD, statically linked; the build src/titles/halo lists): the API-level native Bink path (group bink, off by
// default; src/host/bink/bink_native.cpp decodes)
#include "hle/native_util.h"
#include "hle/bink_natives.h"

namespace x86 {
namespace hle {
using namespace x86::jit;

// ---- native Bink (marker binknative, off by default; src/host/bink/bink_native.cpp, scratch/olive-bink-api.md): a
// statically linked Bink 1 (RAD 1999, BIKi files). API level, not exact: the guest's Bink keeps its file I/O, audio,
// timing and HBINK fields; its video decode and its 32-bit full-frame copy are replaced by FFmpeg's decoder on a host
// thread (the guest's YUV planes are no longer written). Each native checks its call site (the return address) and
// charges a fixed count of guest instructions.
namespace {
const olive::bink::Hooks *g_bink_hooks;  // bink_set_hooks
}
void bink_set_hooks(const olive::bink::Hooks *hooks) { g_bink_hooks = hooks; }
const olive::bink::Hooks *bink_hooks() { return g_bink_hooks; }
constexpr uint32_t BINK_CHARGE = 2000;
inline uint32_t bink_charge(uint32_t budget) { return budget < BINK_CHARGE ? (budget ? budget : 1) : BINK_CHARGE; }
// ExpandBink (0x1bf9c0, stdcall, 14 arguments) from BinkDoFrame (ebx = the HBINK, return 0x1b7e29). Arguments: 1-2 the
// YUV buffers (new, old), 3-4 alpha, 5 the 16x16 change mask, 6-7 plane sizes, 8 width, 9 height, 10 the frame's video
// data, 11 key frame, 12-14 state and flags
uint32_t native_bink_expand(Cpu &c, uint32_t budget)
{
    const olive::bink::Hooks *bk = g_bink_hooks;
    if (!bk) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    const uint8_t *S = m.translate(sp, 0x3c), *H = m.translate(c.r[EBX], 0x10);
    if (!S || !H || ld32(S) != 0x1b7e29) return 0;
    const uint32_t w = ld32(S + 32), h = ld32(S + 36), n = (w >> 4) * (h >> 4);
    uint8_t *M = n ? m.translate(ld32(S + 20), n) : nullptr;
    const int k = M ? store_kind(m, M, n) : 1;
    if (k == 1 || !bk->expand(c.r[EBX], ld32(H + 0xc), w, h)) return 0;
    memset(M, 1, n);  // every block changed: a copy without BINKCOPYALL converts the whole frame
    stored(m, M, n, k);
    c.r[EAX] = 0;
    c.r[ESP] = sp + 4 + 0x38;
    c.eip = 0x1b7e29;
    return bink_charge(budget);
}
// The BINK32 full-frame converter (0x1c8e20, stdcall, 12 arguments) from BinkCopyToBuffer (esi = the HBINK, return
// 0x1b7675): 1 destination, 2 x, 3 y, 4 pitch, 5 the YUV buffer, 6-7 0, 8-9 plane sizes, 10 width, 11 height, 12 flags.
// The tables come from guest RAM (built by 0x1bbb50, flag 0x3b0908), the row loops' bytes are checked (their arithmetic
// is what bink_native.cpp reproduces)
uint32_t native_bink_copy32(Cpu &c, uint32_t budget)
{
    const olive::bink::Hooks *bk = g_bink_hooks;
    if (!bk) return 0;
    Memory &m = *c.mem;
    const uint32_t sp = c.r[ESP];
    const uint8_t *S = m.translate(sp, 0x34), *F = m.translate(0x3b0908, 4), *H = m.translate(c.r[ESI], 0x2b0);
    if (!S || !F || !H || ld32(S) != 0x1b7675 || !ld32(F)) return 0;
    const uint32_t dst = ld32(S + 4), pitch = ld32(S + 16), w = ld32(S + 40), h = ld32(S + 44);
    if (ld32(S + 8) || ld32(S + 12) || (ld32(S + 48) & 0x70000000) || !w || !h || ((w | h) & 1) || w > 4096 || h > 4096 ||
        (dst & 3) || (int32_t)pitch < (int32_t)(w * 4))
        return 0;
    if (!loop_bytes_ok(m, 0x1c8ec0, 0x22a, 0x4440bb55u)) return 0;
    const uint8_t *TU = m.translate(0x26f5c0, 0x1000), *TG = m.translate(0x26fdc0, 0x400), *TV = m.translate(0x26f9c0, 0x400),
                  *TR = m.translate(0x2701c0, 0x400), *K = m.translate(0x1f2578, 24);
    const uint32_t len = pitch * (h - 1) + w * 4;
    uint8_t *D = m.translate(dst, len);
    if (!TU || !TG || !TV || !TR || !K || !D) return 0;
    const int kind = store_kind(m, D, len);
    if (kind == 1) return 0;
    static olive::bink::Tables t;  // (the emulator thread only)
    auto lanes = [](int16_t (*o)[2], const uint8_t *p) {
        for (int i = 0; i < 256; i++) {
            const uint32_t v = ld32(p + 4 * i);
            o[i][0] = (int16_t)(v & 0xFFFF), o[i][1] = (int16_t)(v >> 16);
        }
    };
    lanes(t.ub, TU), lanes(t.ug, TG), lanes(t.vg, TV), lanes(t.vr, TR);
    for (int l = 0; l < 4; l++) t.ysub[l] = ld16(K + 2 * l), t.ymul[l] = ld16(K + 8 + 2 * l), t.bias[l] = ld16(K + 16 + 2 * l);
    const uint8_t *Y = m.translate(ld32(S + 20), w * h + 2 * (w / 2) * (h / 2));  // check mode only
    if (!bk->copy(c.r[ESI], ld32(H + 0x2ac), D, pitch, w, h, t, Y)) return 0;
    stored(m, D, len, kind);
    c.r[EAX] = 0;
    c.r[ESP] = sp + 4 + 0x30;
    c.eip = 0x1b7675;
    return bink_charge(budget);
}
// BinkOpen (0x1b83c0, stdcall name, flags): the file name for the decoder (flags 0x4000000 / 0x2000000: a header in
// memory or the caller's own IO, not a name); the guest's code then runs (refused)
uint32_t native_bink_open(Cpu &c, uint32_t)
{
    const olive::bink::Hooks *bk = g_bink_hooks;
    Memory &m = *c.mem;
    const uint8_t *S = m.translate(c.r[ESP], 12);
    if (!bk || !S) return 0;
    char name[264];
    const uint32_t a = ld32(S + 4);
    size_t n = 0;
    if (!(ld32(S + 8) & 0x6000000))
        for (const uint8_t *p; n + 1 < sizeof name && (p = m.translate(a + (uint32_t)n, 1)) && *p; n++) name[n] = (char)*p;
    name[n] = 0;
    bk->open(n ? name : nullptr);
    return 0;
}
// BinkClose (0x1b9180, stdcall HBINK): the decoder stops; the guest's code then runs (refused)
uint32_t native_bink_close(Cpu &c, uint32_t)
{
    const olive::bink::Hooks *bk = g_bink_hooks;
    const uint8_t *S = c.mem->translate(c.r[ESP], 8);
    if (bk && S) bk->close(ld32(S + 4));
    return 0;
}

}  // namespace hle
}  // namespace x86
