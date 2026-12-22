// The native Bink path's interface between the JIT natives (src/hle/bink_natives.cpp: they recognize the guest's statically
// linked Bink routines) and the decoder (src/host/bink/bink_native.cpp: FFmpeg's `bink` decoder on a host thread). The
// frontend connects the two (marker binknative). Layers: common, so neither side includes the other.
#pragma once
#include <cstdint>

namespace olive::bink {

// The lookup tables and constants of the guest's 32-bit YUV-to-RGB converter (Bink 1's BINK32, scratch/olive-bink-api.md),
// read from guest RAM on every copy: the native conversion uses the guest's own numbers, lane by lane, so the pixels
// equal the guest converter's for the same YUV planes.
struct Tables {
    int16_t ub[256][2];  // U -> blue (word lanes for the even and the odd pixel of a chroma pair)
    int16_t ug[256][2];  // U -> green
    int16_t vg[256][2];  // V -> green
    int16_t vr[256][2];  // V -> red
    uint16_t ysub[4], ymul[4], bias[4];  // per pixel lane (x & 3): Y - ysub (unsigned saturating), pmulhw by ymul,
                                         // clamp by + bias (signed saturating) - bias (unsigned saturating)
};

struct Hooks {
    // ExpandBink for `frame` (1-based) of the HBINK at guest address `hbink`: true = the native path owns the frame (the
    // guest's decode is skipped); false = the guest decodes it (no video open, catching up, check mode)
    bool (*expand)(uint32_t hbink, uint32_t frame, uint32_t w, uint32_t h);
    // the full-frame 32-bit copy of `frame` into dst (host pointer to guest RAM, guest byte order B, G, R, 0):
    // true = written; false = the guest converts its own planes. guest_yuv: the guest's plane buffer (check mode)
    bool (*copy)(uint32_t hbink, uint32_t frame, uint8_t *dst, uint32_t pitch, uint32_t w, uint32_t h, const Tables &t,
                 const uint8_t *guest_yuv);
    void (*close)(uint32_t hbink);  // BinkClose (the guest still closes its side)
    void (*open)(const char *name);  // BinkOpen's file name (null: not a file name): the next video's file
    // the guest's own full-frame copy returned (check mode: its pixels against the native conversion of the frame the
    // copy hook saw; otherwise nothing)
    void (*copied)();
};

}  // namespace olive::bink
