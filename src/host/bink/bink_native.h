// Native Bink video (marker binknative, off by default): the guest's Bink keeps its file I/O, audio, timing and frame
// counters; its video decode (ExpandBink) and 32-bit copy run here instead. A host thread opens the same .bik, decodes
// it with FFmpeg's `bink` decoder (LGPL 2.1+, built by tools/ffmpeg) a few frames ahead of the guest and converts them
// with the guest's own YUV tables. The copy waits for the exact frame the guest decoded, so a boot run's frames are
// deterministic. Without FFmpeg (host builds) available() is false and every hook refuses: the guest code runs.
// Interface for the natives: common/bink_api.h.
#pragma once
#include "common/bink_api.h"
#include <cstdint>
#include <string>
#include <vector>

namespace olive::bink {

bool available();  // built with FFmpeg

struct Config {
    int core = 2;           // the decoder thread's core (Wii U; run key binkcore)
    bool check = false;     // marker binkcheck: the guest decodes and converts; the decoder's YUV and RGB are compared
    std::string (*open_bik)() = nullptr;  // host path of the .bik the guest has open ("" if none or several)
    std::string (*resolve)(const std::string &guest) = nullptr;  // BinkOpen's name -> host path ("" if none)
    uint64_t (*clock_us)() = nullptr;     // wall clock for the statistics (null: none)
    std::string dump_dir;                 // binkdump: copied frames written as PPM files here (frame numbers in dump)
    std::vector<uint32_t> dump;
    uint32_t show = 0;  // diagnostics: the first N copies after each open, a BINKSHOW line each (frame, native or guest, pixel FNV)
};
void configure(const Config &c);
const Hooks &hooks();  // for Jit::bink (natives.cpp)
void shutdown();       // stops the decoder thread (a host runner's exit)

struct Stats {
    uint64_t expands = 0;     // guest ExpandBink calls taken by the native path
    uint64_t guest = 0;       // ExpandBink calls left to the guest (catching up, check mode, refused)
    uint64_t decoded = 0;     // frames FFmpeg decoded
    uint64_t shown = 0;       // copies written
    uint32_t shown_seq = 2166136261u;  // FNV-1a of the frame numbers copied, in order (binkwait: the same frames shown)
    uint64_t dropped = 0;     // frames expanded but never copied (the guest's Bink skipped the copy: behind time)
    uint64_t waits = 0, wait_us = 0;           // copies that waited for the decoder, and how long
    uint64_t decode_us = 0, convert_us = 0;    // decoder thread time
    uint64_t copy_us = 0;                      // copies on the emulator thread
    uint64_t restarts = 0, opens = 0, errors = 0;
    uint64_t check_frames = 0, check_bad = 0;  // binkcheck: frames compared, frames that differed
};
void stats(Stats &s);
// queued log lines (BINK opens, errors, BINKCHECK results): the frontend prints and clears them
bool next_line(std::string &line);
bool convert_self_test(uint32_t seed);  // tests/bink: the fast conversion path against the general one

}  // namespace olive::bink
