// X2a, WMV2 check (diagnostics; host builds with FFmpeg, OLIVE_FFMPEG): each video frame the guest's XMV player
// decodes is decoded again from the same packet by FFmpeg's `wmv2` decoder (LGPL 2.1+) and its Y / U / V planes are
// compared row by row with the guest's. Answers whether FFmpeg is exact on XMV before any native WMV2 path. Without
// FFmpeg available() is false and frame() does nothing. Hook: src/hle/xmv_natives.h (xmv_set_decoded_hook).
#pragma once
#include <cstdint>
#include <string>

namespace olive::xmvchk {

bool available();
struct Frame {
    const uint8_t *data = nullptr;  // the packet as the guest holds it (32-bit little-endian words)
    uint32_t size = 0;
    uint32_t ext = 0;  // the player's WMV2 flags: bits 0-5 mspel, loop filter, abt, j-type, top-left mv, per-mb rl; 6-8 slices
    int w = 0, h = 0;
    const uint8_t *plane[2][3] = {};  // two candidate plane sets (Y, U, V): the decoder's back and shown sets
    int ypitch = 0, uvpitch = 0;
};
void frame(const Frame &f);

struct Stats {
    uint64_t frames = 0, bad = 0, errors = 0;  // compared, differing, FFmpeg refused the packet
    uint64_t set_hits[2] = {0, 0};             // the candidate set that matched best
    uint64_t rows_bad[3] = {0, 0, 0};          // Y / U / V rows that differed
    unsigned max_diff = 0;                     // the largest sample difference seen
};
void stats(Stats &s);
bool next_line(std::string &line);  // XMVCHECK lines (first differing frames, opens, errors)
// tests/xmv: the compare on host buffers (no FFmpeg): rows differing per plane, max difference
void compare(const uint8_t *ref, int ref_pitch, const uint8_t *got, int got_pitch, int w, int h, uint64_t &rows, unsigned &maxd);
uint32_t wmv2_extradata(uint32_t ext);  // the player's flags -> the standard 4-byte WMV2 extradata (big-endian word)

}  // namespace olive::xmvchk
