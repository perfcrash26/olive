// MCPX AC97 audio controller (ACI), MMIO at 0xFEC00000: the PCM-out and S/PDIF bus masters walking their 32-entry
// buffer descriptor lists at 48 kHz, 16-bit stereo. Time comes from the machine's virtual clock, so the sample
// stream and the interrupt points are deterministic. PCM-out samples go to `out` (a host audio sink drains it) and
// into a running hash (gate check pcm@N).
#pragma once
#include <stdint.h>

#include <vector>

namespace olive {

class Ac97 {
public:
    static constexpr uint32_t BASE = 0xFEC00000u, SIZE = 0x1000u;
    uint8_t *ram = nullptr;
    uint32_t ram_size = 0;

    uint32_t read(uint32_t off, unsigned size);
    void write(uint32_t off, unsigned size, uint32_t val);
    // advance to virtual time now (100 ns units); true if the interrupt line (bus level 6) is asserted
    bool tick(uint64_t now_100ns);
    bool running() const { return ch_[0].active || ch_[1].active || (regs_[0x11B] & 1) || (regs_[0x17B] & 1); }

    std::vector<int16_t> out;    // PCM-out samples (L, R interleaved) not yet taken by the host
    bool keep_output = false;    // host sink attached: collect samples in `out`
    uint64_t words = 0;          // 16-bit samples played on PCM out
    uint32_t hash = 2166136261u; // FNV-1a over the first hash_limit samples (bytes, little-endian)
    uint64_t hash_limit = 0;
    bool hash_done = false;
    bool sta_irq = true;         // GLOB_STA shows the channel interrupt bits (0x40 PCM out, 0x10 S/PDIF; marker noac97sta: off)
    template <class A> void state(A &a);  // save states (savestate.cpp)

private:
    uint8_t regs_[0x200] = {};
    struct Channel {
        uint32_t base;       // register block: 0x110 PCM out, 0x170 S/PDIF
        bool active = false; // a buffer is being played
        bool fresh = true;   // after reset: the first start plays CIV itself
        uint32_t addr = 0;   // current sample address
    } ch_[2] = {{0x110}, {0x170}};
    uint64_t last_ = 0;
    uint64_t frac_ = 0;  // sample-clock remainder (48000 Hz in 100 ns units)
    bool started_ = false;
    uint8_t r8(uint32_t a) const { return regs_[a]; }
    uint16_t r16(uint32_t a) const { return (uint16_t)(regs_[a] | regs_[a + 1] << 8); }
    uint32_t r32(uint32_t a) const { return regs_[a] | regs_[a + 1] << 8 | regs_[a + 2] << 16 | (uint32_t)regs_[a + 3] << 24; }
    void w16(uint32_t a, uint16_t v) { regs_[a] = (uint8_t)v; regs_[a + 1] = (uint8_t)(v >> 8); }
    void reset_channel(Channel &c);
    bool load(Channel &c);          // load descriptor CIV; false if empty
    void play(Channel &c, unsigned frames, bool pcm);
    bool irq() const;
    bool chan_irq(const Channel &c) const;
    uint32_t ram32(uint32_t pa) const;
};

}  // namespace olive
