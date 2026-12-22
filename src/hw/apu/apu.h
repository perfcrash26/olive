// MCPX APU (MMIO 0xFE800000, 512 KB): the register file, the voice processor's front end (PIO methods that start,
// stop and configure voices in the voice structs in guest memory) and the voice mixer. Every 32-sample frame
// (48 kHz) the voices on the 2D, 3D and multipass lists are fetched (PCM, Xbox ADPCM; buffers through the SGE table,
// streams through the SSL lists), resampled by pitch, shaped by the amplitude envelope and added into the 32
// mixbins with their volumes. The GP / EP DSPs (effects, final mix) are not emulated: mixbins 0 / 1 (front left /
// right) are the output (16-bit stereo in `out`). Register and voice layouts as documented by xemu
// (hw/xbox/mcpx/apu).
//
// Files: apu.cpp (registers, interrupts, front-end methods, voice lists, the frame clock), voice.cpp (sample fetch,
// ADPCM decode, envelopes, the per-frame voice walk), mixer.cpp (the voice mix into the mixbins and the output).
//
// The mix is split in two (the render side can run on another core): voice_advance changes the guest-visible voice
// state for one frame and records what the samples need in a VoiceJob; voice_render does the sample work from that.
// With `split` the frame's jobs go to `handoff` (a host thread runs render_frame on them, in frame order); without
// it frame() mixes inline (voice_mix: the same output).
#pragma once
#include <stdint.h>

#include <functional>
#include <map>
#include <vector>

#include "common/stepdiv.h"
#include "hw/device.h"

namespace olive {

class Apu {
public:
    static constexpr uint32_t BASE = 0xFE800000u, SIZE = 0x80000u;
    static constexpr unsigned IRQ = IRQ_APU;
    // guest memory: RAM at physical 0, and the HLE pool's physical window (voice structs and buffers may sit in either)
    uint8_t *ram = nullptr;
    uint32_t ram_size = 0;
    uint8_t *hle = nullptr;
    uint32_t hle_phys = 0, hle_size = 0;
    void (*log)(void *ctx, const char *line) = nullptr;  // [apu] lines
    void *log_ctx = nullptr;

    uint32_t read(uint32_t off, unsigned size);
    void write(uint32_t off, unsigned size, uint32_t v);
    // the frames due by uptime_100ns after boot (and the GP mailbox acknowledged); true while the interrupt line is
    // asserted (level-triggered: until the ISR clears ISTS)
    bool tick(uint64_t uptime_100ns);
    bool irq() const { return irq_; }
    void frame();  // one 32-sample frame of every active voice (tests call it directly)

    // ---- output
    std::vector<int16_t> out;  // mixed output (L, R interleaved, 48 kHz) not yet taken by the host
    bool keep_output = false;  // host sink attached: collect samples in out
    uint64_t words = 0, nonzero = 0, hash_limit = 0;  // samples mixed; FNV-1a over the first hash_limit
    uint32_t hash = 2166136261u;

    // ---- per-voice state the hardware keeps outside the voice struct
    struct Voice {
        double frac = 0;  // resampling position between sample frames
        uint8_t ssl_index = 0, ssl_seg = 0;  // streams: the SSL (A / B) being played and its segment
        uint8_t ssl_count[2] = {0, 0};
        uint32_t ssl_base[2] = {0, 0};
        bool adpcm_valid = false;  // the decoded ADPCM block (not saved: decoded again)
        int32_t step_pitch = INT32_MIN;  // the pitch step_val was computed for (not saved: computed again)
        double step_val = 1.0;
        uint32_t adpcm_block = 0, adpcm_stream_page = 0;
        int16_t adpcm[2][65] = {};
        struct Fetch {  // the sample layout for this frame (voice_fetch_setup; not saved)
            bool ok = false, stream = false;
            uint32_t container = 0, ssize = 0, spb = 1, ch = 1, base = 0, phys = 0, len = 0, sge = 0;
            uint32_t page = ~0u;  // the 4 KB page cached in host
            const uint8_t *host = nullptr;
            // capture: the sample bytes a job reads, copied when the walk ran (core 1): up to 4 runs of bytes by
            // fetch offset, stored in the job's cap[] (cap_base set by voice_render). The hardware reads sample
            // memory at frame time; the core-0 render runs up to 32 frames later, after the game rewrote it
            uint8_t ncap = 0;
            uint32_t cap_lo[4] = {};
            uint16_t cap_len[4] = {}, cap_off[4] = {};
            const uint8_t *cap_base = nullptr;
        } f;
    };
    size_t voices_seen() const { return voices_.size(); }
    uint64_t frames_run() const { return frames_; }  // 32-sample frames run (host report)

    // ---- the split mix: one voice's frame as the render side needs it
    struct VoiceJob {
        uint32_t v = 0;
        uint8_t kind = 0;  // 0 nothing mixed (ended at once), 1 samples, 2 multipass (reads a mixbin)
        uint8_t nsamp = 0;  // output samples written before the walk ended (the rest stay 0)
        uint8_t mp_bin = 0;
        bool mp_clear = false, stereo = false;
        uint32_t epoch = 0;  // epoch_ when the job started (a change: the render side's ADPCM cache is stale)
        uint8_t fetch_idx[32] = {};  // which fetch setup each sample uses
        uint8_t reset_at[32] = {};   // 1: the ADPCM cache was invalidated before this sample (a new segment)
        uint8_t b_ok[32] = {};
        uint32_t a_idx[32] = {}, b_idx[32] = {};
        double frac[32] = {};
        Voice::Fetch fetch[8];  // the fetch setups the frame crossed (segment changes; capped: later ones reuse the last)
        uint8_t nfetch = 0;
        unsigned bins[8] = {};
        float gain[8] = {};
        uint32_t mp_bins = 0;  // mp_bins_ during this frame (routes into bins a multipass voice reads)
        // a frame with no end, loop point, segment change or invalid fetch inside it: the per-sample arrays above
        // are not written; voice_render regenerates them from the start position and the step (the same double
        // arithmetic as voice_advance's walk), fetch 0 throughout, every b valid
        bool gen = false;
        bool gen_loop = false;  // (loopfast) a looping buffer's frame that crosses its end: wrap to lbo past ebo
        uint32_t cbo0 = 0, ebo = 0, lbo = 0;
        double frac0 = 0, step = 0;
        static constexpr unsigned CAP_MAX = 1536;  // captured sample bytes (a mix voice: 132 a frame)
        uint16_t cap_used = 0;
        uint8_t cap[CAP_MAX];
    };
    bool split = false;
    // the render side (the host thread, in frame order): takes the frame's jobs (true = taken; it swaps the vector, so
    // the emulator keeps reusing capacity) and runs render_frame on them
    std::function<bool(std::vector<VoiceJob> &)> handoff;
    void render_frame(const std::vector<VoiceJob> &jobs, std::vector<int16_t> *dst);
    bool capture = true;  // (marker noapucapture: false) jobs carry their sample bytes (voice_advance copies them)
    bool loopfast = true;  // frames that wrap at a loop point take the generated path too (tests/apu: false, the slow walk)

    // ---- statistics
    uint64_t mixed_frames = 0, mixed_voices = 0;  // frames and voices advanced on the emulator thread (PROF line)
    uint64_t cap_jobs = 0, cap_bytes = 0, cap_full = 0;  // core 1: jobs captured, bytes, runs that did not fit
    uint64_t cap_miss = 0;  // render side: bytes read live from guest memory although the job was captured
    // voice frames by fast-path outcome: 0 taken, 1 unused, 2 no valid fetch, 3 pitch step >= 4096, 4 a loop point
    // inside the frame, 5 the end inside the frame (one-shot), 6 a stream segment end inside the frame
    uint64_t gen_why[7] = {};

    // guest physical -> host (RAM or the pool window; null: neither). Out of line: every guest access of the APU
    // goes through it
    __attribute__((noinline)) uint8_t *phys_ptr(uint32_t pa, uint32_t len);
    // guest physical memory, little-endian (reads 0, writes nothing outside RAM and the pool)
    uint32_t rd32(uint32_t pa)
    {
        const uint8_t *p = phys_ptr(pa, 4);
        return p ? p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24 : 0;
    }
    void wr32(uint32_t pa, uint32_t v)
    {
        if (uint8_t *p = phys_ptr(pa, 4))
            for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
    }
    // save states (machine/savestate.cpp): the format keeps the registers and the voices apart (versions 3 and 5)
    template <class A> void state_regs(A &a);
    template <class A> void state_voices(A &a);

private:
    std::vector<uint32_t> regs_ = std::vector<uint32_t>(0x20000, 0);
    bool seen_ = false, gp_ack_logged_ = false;
    bool irq_ = false;
    StepDiv due_{3, 20000};  // frames due: 100 ns x 48000 / 32 / 10^7
    uint64_t frames_ = 0;    // 32-sample frames run (XGSCNT)
    uint32_t ssl_page_ = 0, sge_handle_ = 0;
    std::map<uint32_t, Voice> voices_;
    std::vector<VoiceJob> jobs_;
    std::map<uint32_t, uint32_t> epoch_;  // per voice: bumped at voice on and when a segment change drops the ADPCM cache
    // A1: voices_ / epoch_ entries by pointer, every 16-bit handle (map nodes never move; nothing erases them; a save
    // state load replaces voices_ and clears both). The map lookups were ~1.5 % of core 1 on a voice-heavy game, which used handles
    // above 256 (a 256-entry cache missed them: console a1m)
    static constexpr uint32_t VCACHE = 0x10000;
    std::vector<Voice *> vptr_ = std::vector<Voice *>(VCACHE);
    std::vector<uint32_t *> eptr_ = std::vector<uint32_t *>(VCACHE);
    Voice &voice(uint32_t v)
    {
        if (v >= VCACHE) return voices_[v];
        Voice *&p = vptr_[v];
        return p ? *p : *(p = &voices_[v]);
    }
    uint32_t &epoch(uint32_t v)
    {
        if (v >= VCACHE) return epoch_[v];
        uint32_t *&p = eptr_[v];
        return p ? *p : *(p = &epoch_[v]);
    }
    void vcache_clear() { std::fill(vptr_.begin(), vptr_.end(), nullptr), std::fill(eptr_.begin(), eptr_.end(), nullptr); }
    struct RenderVoice { uint32_t epoch = ~0u; Voice rs; };
    std::map<uint32_t, RenderVoice> render_;
    uint32_t mp_bins_ = 0, mp_seen_ = 0;  // mixbins multipass voices read (last frame, this frame)
    struct MixTrace { float peak = 0, env = 0, gain[32] = {}; uint32_t frames = 0; };  // OLIVE_TRACE_APUMIX
    std::map<uint32_t, MixTrace> mix_trace_;
    uint32_t mix_frames_ = 0;
    float mix_peak_ = 0;

    void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
    // apu.cpp: interrupts, notifiers, voice lists, front-end methods
    void update_irq();
    void notify(uint32_t v, unsigned n);
    void voice_off(uint32_t v);
    uint32_t voice_addr(uint32_t v) const;
    uint32_t voice_link(uint32_t v);
    void set_voice_link(uint32_t v, uint32_t next);
    void voice_unlink(uint32_t v);
    void voice_on(uint32_t arg);
    void voice_release(uint32_t v);
    void method(uint32_t m, uint32_t arg);
    // voice.cpp: fetch, decode, envelope, the walk
    void voice_fetch_setup(uint32_t va, Voice &st);
    void voice_capture(VoiceJob &j, uint8_t k, uint32_t n0, uint32_t n1);  // sample indices n0..n1 of fetch k
    bool voice_sample(Voice &st, uint32_t n, float out[2]);
    float voice_envelope(uint32_t v, uint32_t va);
    void voice_advance(uint32_t v, VoiceJob &j);
    // voice_advance's parts (voice.cpp; inlined into it)
    __attribute__((always_inline)) inline void voice_capture_job(VoiceJob &j, uint32_t cbo, bool wrapped);
    __attribute__((always_inline)) inline void voice_gains(uint32_t v, uint32_t fmt, uint32_t vbin, uint32_t vola, uint32_t volb,
                                                           uint32_t volc, float ea, VoiceJob &j);
    // mixer.cpp: samples into the mixbins, the output
    void voice_mix(uint32_t v, float mix[32][32], float out[32][2]);
    void voice_render(const VoiceJob &j, float mix[32][32], float out[32][2]);
    void output(const float out[32][2], std::vector<int16_t> *dst);  // the folded mix -> 16-bit samples, hash, counters
};

}  // namespace olive
