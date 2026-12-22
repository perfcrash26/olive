// APU voice processor test (hw/apu/apu.cpp): voices set up through the PIO methods as DirectSound does, frames run,
// the mix measured. Run: tests/apu/run.sh
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "machine/machine.h"

namespace {
using olive::Machine;
constexpr uint32_t APU = 0, VP = 0x20000;  // offsets in the APU window
constexpr uint32_t VOICES = 0x100000, SGE = 0x200000, NOTIFY = 0x210000, DATA = 0x300000;
int fails = 0;

void check(bool ok, const char *what, double got, double want)
{
    printf("apu: %-44s %s (got %.3f, want %.3f)\n", what, ok ? "ok" : "FAIL", got, want);
    if (!ok) fails++;
}

void method(Machine &m, uint32_t mth, uint32_t arg) { m.apu.write(VP + mth, 4, arg); }

void wr16(Machine &m, uint32_t pa, int16_t v) { uint8_t *p = m.phys_ptr(pa, 2); p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

void setup(Machine &m)
{
    m.apu.write(APU + 0x202C, 4, VOICES);  // VPVADDR
    m.apu.write(APU + 0x2030, 4, SGE);     // VPSGEADDR
    m.apu.write(APU + 0x115C, 4, NOTIFY);  // FENADDR
    for (uint32_t top : {0x2054u, 0x2060u, 0x206Cu}) m.apu.write(APU + top, 4, 0xFFFF);
    for (uint32_t pg = 0; pg < 64; pg++) {  // SGE: buffer page n -> DATA + n * 4096
        method(m, 0x804, pg);
        method(m, 0x808, DATA + pg * 4096);
    }
    m.apu.write(APU + 0x2000, 4, 0x18);  // SECTL: counting
    m.apu.keep_output = true;
}

// a 2D voice on bins 0 / 1 at full volume; fmt flags OR'd into a mono-or-stereo layout
void start_voice(Machine &m, uint32_t v, uint32_t fmt, uint32_t ebo, int16_t pitch, uint32_t env_on = 0, uint32_t lfo = 0)
{
    method(m, 0x2F8, v);                           // SET_CURRENT_VOICE
    method(m, 0x300, 0 | 1 << 5 | 31 << 10 | 31 << 16 | 31 << 21 | 31 << 26);  // bins: V0 -> 0, V1 -> 1, rest 31
    method(m, 0x304, fmt | 31 | 31 << 5);          // V6 / V7 -> bin 31
    method(m, 0x360, 0x000F000F);                  // vol0 = vol1 = 0 (full); vol6 / vol7 low nibbles F
    method(m, 0x364, 0xFFFFFFFF);
    method(m, 0x368, 0xFFFFFFFF);
    method(m, 0x36C, lfo);                         // release rate
    method(m, 0x37C, (uint32_t)(uint16_t)pitch << 16);
    method(m, 0x3A0, 0);                           // BA
    method(m, 0x3A4, 0);                           // LBO
    method(m, 0x3DC, ebo);                         // EBO
    method(m, 0x120, 1u << 16 | 0xFFFF);           // antecedent: top of the 2D list
    method(m, 0x124, v | env_on << 28);            // VOICE_ON
}

std::vector<int16_t> run(Machine &m, unsigned frames)
{
    m.apu.out.clear();
    for (unsigned i = 0; i < frames; i++) m.apu.frame();
    return m.apu.out;
}

// zero crossings of the left channel -> frequency; RMS
void measure(const std::vector<int16_t> &o, double &freq, double &rms)
{
    unsigned crossings = 0;
    double sum = 0;
    size_t n = o.size() / 2;
    for (size_t i = 1; i < n; i++) {
        if ((o[2 * (i - 1)] < 0) != (o[2 * i] < 0)) crossings++;
        sum += (double)o[2 * i] * o[2 * i];
    }
    freq = crossings / 2.0 / (n / 48000.0);
    rms = sqrt(sum / n);
}

bool voice_active(Machine &m, uint32_t v) { return (m.apu.rd32(VOICES + v * 0x80 + 0x54) >> 21) & 1; }

// IMA ADPCM encoder for the test data (Xbox block layout, mono: 4-byte header, 32 bytes of nibbles, 65 samples)
void adpcm_encode(Machine &m, uint32_t at, const std::vector<int16_t> &pcm)
{
    static const int16_t step_tab[89] = {
        7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107,
        118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
        1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894,
        6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};
    static const int idx_tab[8] = {-1, -1, -1, -1, 2, 4, 6, 8};
    int idx = 0;
    for (size_t b = 0; b * 64 < pcm.size(); b++) {
        uint32_t blk = at + (uint32_t)b * 36;
        int pred = pcm[b * 64];
        wr16(m, blk, (int16_t)pred);
        m.phys_ptr(blk + 2, 2)[0] = (uint8_t)idx;
        m.phys_ptr(blk + 2, 2)[1] = 0;
        for (unsigned k = 0; k < 64; k++) {
            int target = b * 64 + 1 + k < pcm.size() ? pcm[b * 64 + 1 + k] : 0;
            int step = step_tab[idx], diff = target - pred, nib = 0;
            if (diff < 0) nib = 8, diff = -diff;
            int delta = step >> 3;
            if (diff >= step) nib |= 4, diff -= step, delta += step;
            if (diff >= step >> 1) nib |= 2, diff -= step >> 1, delta += step >> 1;
            if (diff >= step >> 2) nib |= 1, delta += step >> 2;
            pred += (nib & 8) ? -delta : delta;
            pred = pred < -32768 ? -32768 : pred > 32767 ? 32767 : pred;
            idx += idx_tab[nib & 7];
            idx = idx < 0 ? 0 : idx > 88 ? 88 : idx;
            uint8_t *p = m.phys_ptr(blk + 4 + k / 2, 1);
            if (k & 1) *p = (uint8_t)(*p | nib << 4);
            else *p = (uint8_t)nib;
        }
    }
}
}  // namespace

int main()
{
    // 1. mono S16 loop, 1 kHz at 48 kHz (48 samples), pitch 0: 1 kHz out, RMS of a 16384-peak sine
    {
        static Machine m;
        setup(m);
        for (int i = 0; i < 48; i++) wr16(m, DATA + 2 * i, (int16_t)lrint(16384 * sin(2 * M_PI * i / 48)));
        start_voice(m, 100, 1u << 30 | 1u << 28 | 1u << 25, 47, 0);
        double f, r;
        measure(run(m, 1500), f, r);
        check(fabs(f - 1000) < 5, "S16 loop, pitch 0: frequency", f, 1000);
        check(fabs(r - 16384 / sqrt(2.0)) < 200, "S16 loop, pitch 0: level", r, 16384 / sqrt(2.0));
        check(voice_active(m, 100), "looping voice still active", voice_active(m, 100), 1);
    }
    // 2. 1 kHz at 44.1 kHz (441 samples = 10 periods), pitch -501: still 1 kHz
    {
        static Machine m;
        setup(m);
        for (int i = 0; i < 441; i++) wr16(m, DATA + 2 * i, (int16_t)lrint(16384 * sin(2 * M_PI * i * 1000.0 / 44100)));
        start_voice(m, 101, 1u << 30 | 1u << 28 | 1u << 25, 440, -501);
        double f, r;
        measure(run(m, 1500), f, r);
        check(fabs(f - 1000) < 10, "44.1 kHz source (pitch -501): frequency", f, 1000);
        // a stereo pair: the same in both channels
        std::vector<int16_t> o = run(m, 10);
        bool same = true;
        for (size_t i = 0; i + 1 < o.size(); i += 2) same &= o[i] == o[i + 1];
        check(same, "mono voice: left = right", same, 1);
    }
    // 3. attenuation: vol0 = vol1 = 1280 (20 dB down) -> a tenth of the level
    {
        static Machine m;
        setup(m);
        for (int i = 0; i < 48; i++) wr16(m, DATA + 2 * i, (int16_t)lrint(16384 * sin(2 * M_PI * i / 48)));
        start_voice(m, 102, 1u << 30 | 1u << 28 | 1u << 25, 47, 0);
        method(m, 0x2F8, 102);
        method(m, 0x360, (1280u << 4) | (1280u << 20) | 0x000F000F);
        double f, r;
        measure(run(m, 750), f, r);
        check(fabs(r - 1638.4 / sqrt(2.0)) < 30, "volume 1280 (-20 dB): level", r, 1638.4 / sqrt(2.0));
    }
    // 4. ADPCM mono loop: decoded sine close to the source
    {
        static Machine m;
        setup(m);
        std::vector<int16_t> pcm(64 * 30);
        for (size_t i = 0; i < pcm.size(); i++) pcm[i] = (int16_t)lrint(12000 * sin(2 * M_PI * i / 48));
        adpcm_encode(m, DATA, pcm);
        start_voice(m, 103, 2u << 30 | 1u << 25, (uint32_t)pcm.size() - 1, 0);
        double f, r;
        measure(run(m, 1500), f, r);
        check(fabs(f - 1000) < 10, "ADPCM loop: frequency", f, 1000);
        check(fabs(r - 12000 / sqrt(2.0)) < 600, "ADPCM loop: level", r, 12000 / sqrt(2.0));
    }
    // 5. one-shot buffer: the voice ends at EBO, clears ACTIVE, completes notifier 0, raises the interrupt status
    {
        static Machine m;
        setup(m);
        for (int i = 0; i < 4800; i++) wr16(m, DATA + 2 * i, 1000);
        start_voice(m, 104, 1u << 30 | 1u << 28, 4799, 0);  // 0.1 s
        run(m, 100);  // 3200 samples
        check(voice_active(m, 104), "one-shot: active before the end", voice_active(m, 104), 1);
        run(m, 100);
        check(!voice_active(m, 104), "one-shot: off after the end", voice_active(m, 104), 0);
        uint8_t status = m.phys_ptr(NOTIFY + 16 * (2 + 104 * 4) + 15, 1)[0];
        check(status == 1, "one-shot: notifier 0 done", status, 1);
        check((m.apu.read(APU + 0x1000, 4) & 0x60) == 0x60, "one-shot: ISTS voice interrupt bits", m.apu.read(APU + 0x1000, 4) & 0x60, 0x60);
    }
    // 6. release: a looping voice released with rate 10 fades over 160 frames, then stops
    {
        static Machine m;
        setup(m);
        for (int i = 0; i < 48; i++) wr16(m, DATA + 2 * i, (int16_t)lrint(16384 * sin(2 * M_PI * i / 48)));
        start_voice(m, 105, 1u << 30 | 1u << 28 | 1u << 25, 47, 0, 5 /* sustain */, 10);
        method(m, 0x2F8, 105);
        method(m, 0x30C, 255u << 24);  // ENVA: sustain level 255
        run(m, 50);
        method(m, 0x12C, 105);  // VOICE_RELEASE
        double f, r0, r1;
        measure(run(m, 20), f, r0);
        measure(run(m, 100), f, r1);
        check(r1 < r0 * 0.5, "release: fading", r1, r0 * 0.5);
        run(m, 60);
        check(!voice_active(m, 105), "release: off after rate * 16 frames", voice_active(m, 105), 0);
    }
    // 7. K1 exactness: looping voices whose frames cross the loop point, rendered through the split path with the loop
    // fast walk on and off: every output sample and the guest-visible position must match (S16 and ADPCM, odd pitches,
    // a loop point inside the buffer, a short loop shorter than a frame)
    for (int kind = 0; kind < 4; kind++) {
        static const int16_t pitches[4] = {-501, 1234, 3000, -4096};
        std::vector<int16_t> out[2];
        uint64_t crossed = 0;
        uint32_t pos[2] = {};
        for (int fast = 0; fast < 2; fast++) {
            static Machine mm[4][2];
            Machine &m = mm[kind][fast];
            setup(m);
            m.apu.split = true, m.apu.loopfast = fast != 0;
            uint32_t ebo = 0, fmt = 0;
            if (kind == 1) {
                std::vector<int16_t> pcm(64 * 4);
                for (size_t i = 0; i < pcm.size(); i++) pcm[i] = (int16_t)lrint(12000 * sin(2 * M_PI * i / 37));
                adpcm_encode(m, DATA, pcm);
                ebo = (uint32_t)pcm.size() - 1, fmt = 2u << 30 | 1u << 25;
            } else {
                for (int i = 0; i < 700; i++) wr16(m, DATA + 2 * i, (int16_t)lrint(16000 * sin(2 * M_PI * i / 29.3) + 50 * (i % 7)));
                ebo = kind == 3 ? 20 : 699, fmt = 1u << 30 | 1u << 28 | 1u << 25;  // kind 3: a loop shorter than a frame
            }
            start_voice(m, 106, fmt, ebo, pitches[kind]);
            if (kind >= 2) { method(m, 0x2F8, 106); method(m, 0x3A4, kind == 3 ? 5 : 333); }  // LBO inside the buffer
            out[fast] = run(m, 400);
            pos[fast] = m.apu.rd32(VOICES + 106 * 0x80 + 0x58);  // PAR_OFFSET
            if (fast) crossed = m.apu.gen_why[4];
        }
        char what[64];
        snprintf(what, sizeof what, "K1 loop fast walk exact (case %d)", kind);
        check(out[0] == out[1] && pos[0] == pos[1] && !out[0].empty() && crossed > 0, what, (double)crossed, 1);
    }
    // 8. A1 golden: a mixed workload (PCM 8 / 16 / 24-bit, ADPCM, stereo, loops with a loop point, one-shots, streams
    // over two SSLs, 3D voices with HRTF submixes, a multipass voice, envelopes, release, pause, pitch changes, sample
    // data rewritten while playing), rendered inline and through a delayed hand-off (the core-0 path: jobs rendered 8
    // frames later from their captured bytes). The hash covers every output sample and, after every frame, the voice
    // structs, the notifiers and the interrupt status: the guest-visible state. Golden values from the code before A1;
    // any A1 change to the walk, the capture or the voice lookup must keep both
    {
        auto workload = [](bool delayed) -> uint32_t {
            static Machine mm[2];
            Machine &m = mm[delayed];
            setup(m);
            m.apu.split = true;
            std::vector<std::vector<olive::Apu::VoiceJob>> queue;
            std::vector<int16_t> late;
            if (delayed)
                m.apu.handoff = [&](std::vector<olive::Apu::VoiceJob> &j) {
                    queue.emplace_back();
                    queue.back().swap(j);
                    if (queue.size() > 8) {
                        m.apu.render_frame(queue.front(), &late);
                        queue.erase(queue.begin());
                    }
                    return true;
                };
            constexpr uint32_t SSL = 0x220000;
            m.apu.write(APU + 0x2034, 4, SSL);  // VPSSLADDR
            for (uint32_t pg = 0; pg < 64; pg++) {  // buffer pages out of order (page p -> DATA + (7p mod 64) pages): a
                method(m, 0x804, pg);                // capture run that crosses a page must look the next one up
                method(m, 0x808, DATA + ((pg * 7) % 64) * 4096);
            }
            uint32_t seed = 12345;
            auto rnd = [&]() { return seed = seed * 1103515245u + 12345u, seed >> 8; };
            // sample data: 64 pages of mixed content
            for (uint32_t i = 0; i < 64 * 4096 / 2; i++)
                wr16(m, DATA + 2 * i, (int16_t)lrint(9000 * sin(i / 7.3) + 4000 * sin(i / 1.9) + (int)(rnd() % 600) - 300));
            std::vector<int16_t> pcm(64 * 40);
            for (size_t i = 0; i < pcm.size(); i++) pcm[i] = (int16_t)lrint(11000 * sin(2 * M_PI * i / 41.0));
            adpcm_encode(m, DATA + 0x20000, pcm);  // page 32 on: ADPCM, 40 blocks
            const uint32_t S16 = 1u << 30 | 1u << 28, U8 = 0u, S24 = 3u << 30 | 2u << 28, ADP = 2u << 30, LOOP = 1u << 25,
                           STEREO = 1u << 27;
            struct V { uint32_t v, fmt, ebo; int16_t pitch; uint32_t env, lfo, ba, lbo, list; };
            const V vs[] = {
                {200, S16 | LOOP, 999, 0, 0, 0, 0, 0, 1},          {201, S16 | LOOP, 4000, -501, 0, 0, 0, 1777, 1},
                {202, S16 | LOOP | STEREO, 3000, 777, 0, 0, 0, 100, 1}, {203, U8 | LOOP, 9000, -2048, 0, 0, 0, 0, 1},
                {204, S24 | LOOP, 5000, 300, 0, 0, 0, 2500, 1},    {205, ADP | LOOP, 64 * 40 - 1, -1300, 0, 0, 0x20000, 0, 1},
                {206, S16, 2500, 0, 0, 0, 0, 0, 1},                {207, S16, 1500, 2500, 0, 0, 0, 0, 1},
                {208, ADP, 64 * 20 - 1, 900, 0, 0, 0x20000, 0, 1}, {209, S16 | LOOP, 20, 1234, 0, 0, 0, 5, 1},
                {210, S16 | LOOP, 6000, -300, 1, 0, 0, 0, 1},      {211, S16 | LOOP, 6000, 100, 2, 12, 0, 0, 1},
                {212, S16 | LOOP, 6000, -4096, 3, 0, 0, 0, 1},     {213, S16 | LOOP, 6000, 4095, 5, 7, 0, 0, 1},
                {10, S16 | LOOP, 7000, 0, 0, 0, 0, 0, 2},          {11, ADP | LOOP, 64 * 40 - 1, 200, 0, 0, 0x20000, 64, 2},
                {12, S16 | LOOP | STEREO, 2000, -800, 0, 5, 0, 0, 2},
                {300, S16 | LOOP, 3500, 450, 2, 9, 0, 40, 1},     {1000, ADP | LOOP, 64 * 40 - 1, -600, 0, 0, 0x20000, 0, 1},
            };
            for (const V &x : vs) {
                method(m, 0x2F8, x.v);
                method(m, 0x308, 40 | 30 << 12);  // ENV0: attack 40, delay 30
                method(m, 0x30C, 200u << 24 | 20 << 12 | 50);  // ENVA: sustain 200, hold 20, decay 50
                start_voice(m, x.v, x.fmt, x.ebo, x.pitch, 0, x.lfo);
                method(m, 0x2F8, x.v);
                method(m, 0x3A0, x.ba);
                method(m, 0x3A4, x.lbo);
                method(m, 0x360, (uint32_t)(rnd() % 900) << 4 | (uint32_t)(rnd() % 900) << 20 | 0x000F000F);
                if (x.list == 2) method(m, 0x120, 2u << 16 | 0xFFFF);  // 3D list
                else method(m, 0x120, 1u << 16 | 0xFFFF);
                method(m, 0x124, x.v | x.env << 28);  // again with its envelope (and list)
            }
            m.apu.write(VP + 0x2C0, 4, 0x03020100);  // HRTF submixes
            m.apu.write(VP + 0x280, 4, 1);           // HRTF headroom
            for (uint32_t b = 0; b < 32; b++) m.apu.write(VP + 0x200 + 4 * b, 4, b & 3);  // submix headrooms
            // streams: SSL entries (phys, len | container << 16 | spb - 1 << 18 | stereo << 23)
            auto ssl = [&](uint32_t e, uint32_t phys, uint32_t len, uint32_t ctl) {
                uint8_t *p = m.phys_ptr(SSL + e * 8, 8);
                for (int i = 0; i < 4; i++) p[i] = (uint8_t)(phys >> (8 * i)), p[4 + i] = (uint8_t)((len | ctl) >> (8 * i));
            };
            ssl(0, DATA + 0x1000, 700, 1u << 16), ssl(1, DATA + 0x3C00, 900, 1u << 16), ssl(2, DATA + 0x6000, 500, 1u << 16 | 1u << 23);
            ssl(3, DATA + 0x20000, 64 * 10, 2u << 16), ssl(4, DATA + 0x20000 + 36 * 10, 64 * 12, 2u << 16);
            for (uint32_t v : {220u, 221u}) {
                method(m, 0x2F8, v);
                method(m, 0x320, (v == 220 ? 0u : 3u) << 8 | 2);  // SSL A: two segments
                method(m, 0x35C, (v == 220 ? 2u : 3u) << 8 | 1);  // SSL B: one
                start_voice(m, v, (v == 220 ? S16 : ADP) | 1u << 24 | (v == 221 ? 1u << 23 : 0), 0, v == 220 ? 400 : -700);
            }
            // multipass: reads bin 5 (fed by voice 200's V1 routed there below)
            method(m, 0x2F8, 230);
            method(m, 0x300, 0 | 1 << 5 | 31 << 10 | 31 << 16 | 31 << 21 | 31 << 26);
            method(m, 0x304, 1u << 21 | 5u << 16 | 31 | 31 << 5);
            method(m, 0x360, 0x000F000F), method(m, 0x364, 0xFFFFFFFF), method(m, 0x368, 0xFFFFFFFF);
            method(m, 0x120, 3u << 16 | 0xFFFF), method(m, 0x124, 230);
            method(m, 0x2F8, 200), method(m, 0x300, 0 | 5 << 5 | 31 << 10 | 31 << 16 | 31 << 21 | 31 << 26);
            uint32_t h = 2166136261u;
            auto mixin = [&](const uint8_t *p, size_t n) { for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u; };
            m.apu.out.clear();
            for (unsigned f = 0; f < 3000; f++) {
                if (f < 300 && f % 3 == 0) {  // an ADPCM voice started again on other data at the same block: its decode
                    method(m, 0x2F8, 214);     // cache must go stale (the epoch)
                    if (f == 0) start_voice(m, 214, ADP | LOOP, 64 * 40 - 1, -4096);
                    method(m, 0x2F8, 214);
                    method(m, 0x3A0, 0x20000 + (f / 3 % 2) * 36 * 7);
                    method(m, 0x120, 1u << 16 | 0xFFFF), method(m, 0x124, 214);
                }
                if (f == 400) method(m, 0x12C, 211);                     // release
                if (f == 500) method(m, 0x140, 210 | 1u << 18);           // pause
                if (f == 700) method(m, 0x140, 210);                      // resume
                if (f % 97 == 13) { method(m, 0x2F8, 201); method(m, 0x37C, (uint32_t)(uint16_t)(int16_t)((int)(rnd() % 6000) - 3000) << 16); }
                if (f % 50 == 25)  // the game rewrites sample data while it plays (capture must see the frame-time bytes)
                    for (uint32_t i = 0; i < 256; i++) wr16(m, DATA + ((rnd() % 0x6000) & ~1u), (int16_t)rnd());
                if (f == 1200) { method(m, 0x2F8, 220); method(m, 0x320, 0u << 8 | 2); }  // refill SSL A
                if (f == 1500) { method(m, 0x2F8, 221); method(m, 0x320, 3u << 8 | 2); }
                if (f == 1800) for (const V &x : vs) if (x.list == 1 && x.v % 3 == 0) { method(m, 0x2F8, x.v); method(m, 0x124, x.v | 1u << 28); }
                m.apu.frame();
                mixin(m.phys_ptr(VOICES + 200 * 0x80, 0x80 * 31), 0x80 * 31);
                mixin(m.phys_ptr(VOICES + 10 * 0x80, 0x80 * 3), 0x80 * 3);
                mixin(m.phys_ptr(VOICES + 300 * 0x80, 0x80), 0x80), mixin(m.phys_ptr(VOICES + 1000 * 0x80, 0x80), 0x80);
                mixin(m.phys_ptr(NOTIFY, 16 * 4 * 240), 16 * 4 * 240);
                const uint32_t ists = m.apu.read(APU + 0x1000, 4);
                mixin((const uint8_t *)&ists, 4);
            }
            if (delayed) {
                for (auto &q : queue) m.apu.render_frame(q, &late);
                m.apu.out = late;
            }
            mixin((const uint8_t *)m.apu.out.data(), m.apu.out.size() * 2);
            printf("apu: golden %s: %zu samples, hash %08x, why %llu %llu %llu %llu %llu %llu %llu, cap jobs %llu miss %llu\n",
                   delayed ? "delayed" : "inline", m.apu.out.size(), h, (unsigned long long)m.apu.gen_why[0],
                   (unsigned long long)m.apu.gen_why[1], (unsigned long long)m.apu.gen_why[2], (unsigned long long)m.apu.gen_why[3],
                   (unsigned long long)m.apu.gen_why[4], (unsigned long long)m.apu.gen_why[5], (unsigned long long)m.apu.gen_why[6],
                   (unsigned long long)m.apu.cap_jobs, (unsigned long long)m.apu.cap_miss);
            return h;
        };
        const uint32_t hi = workload(false), hd = workload(true);
        const char *want = getenv("APU_GOLDEN");  // "inline delayed" (hex) to check; unset: the built-in values
        uint32_t gi = 0, gd = 0;
        if (want) sscanf(want, "%x %x", &gi, &gd);
        else gi = 0x6a204bcd, gd = 0x6a204bcd;  // the code before A1 (12-21, funit 5453112)
        check(hi == gi, "A1 golden: inline mix + guest state", hi, gi);
        check(hd == gd, "A1 golden: delayed hand-off (captured bytes)", hd, gd);
    }
    printf("apu: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
