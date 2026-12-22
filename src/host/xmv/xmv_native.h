// X2b, native XMV video (marker xmvnative, off by default): FFmpeg's wmv2 decodes each frame the guest's XMV player
// hands its frame decode (the native in src/hle/xmv_natives.cpp), into the decoder context's back plane set. The
// player keeps its file I/O, demux, audio, timing and double buffer; only the decoded pixels differ from the guest's.
// Synchronous, on the emulator thread. Every frame is taken (the guest's decode never runs while the marker is on, so
// its private state in the context is never used stale): a frame FFmpeg cannot decode yet (a join or state load
// mid-video: no reference until the next key frame; a reference that is not this module's last frame; a decoder error)
// gets the shown set copied, as the guest's decode does for a skipped frame: the picture holds until the next key
// frame. Without FFmpeg's wmv2 (available() false) every frame is refused: the guest decodes.
#pragma once
#include "hle/xmv_natives.h"

#include <cstdint>
#include <string>

namespace olive::xmvnat {

bool available();
// the native's hook: 1 decoded (charged XMV_DECODE_CHARGE, at most the budget), 0 refused
int decode(x86::Cpu &c, const x86::hle::XmvFrame &f, uint32_t budget, uint32_t &charge);
// the decoder alone (tests): 1 the frame is in f.plane (written only there), 0 refused (no decoder)
int frame(const x86::hle::XmvFrame &f);
bool key_frame(const uint8_t *data, uint32_t size);  // WMV2 I frame: the first bit of the big-endian packet is 0
uint32_t plane_sum(const x86::hle::XmvFrame &f, bool ref);  // sampled hash of the back (false) or shown (true) set
void reset();  // every stream forgotten
void set_clock(uint64_t (*us)());  // statistics: decode time (null: none)

struct Stats {
    uint64_t frames = 0;   // frames decoded here
    uint64_t held = 0;     // no reference yet (join, after a break or error): the shown set copied
    uint64_t breaks = 0;   // a reference that is not this module's last frame (state load, guest-decoded frame)
    uint64_t skips = 0;    // frames without a picture (FFmpeg EAGAIN: the shown set copied, as the guest does)
    uint64_t refused = 0;  // left to the guest (no decoder)
    uint64_t errors = 0, opens = 0;
    uint64_t us = 0;  // decode time
};
void stats(Stats &s);
bool next_line(std::string &l);  // queued XMVNATIVE lines (opens, errors)

}  // namespace olive::xmvnat
