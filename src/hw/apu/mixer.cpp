// APU mixer: a voice's samples resampled, enveloped and added into the mixbins with their volumes (voice_mix inline;
// voice_render from a VoiceJob on the render side), and the mixbins folded to the 16-bit stereo output (apu.h)
#include "hw/apu/apu_internal.h"

namespace olive {

float attenuate(uint32_t vol)
{
    // a table of the same powf values (8 gains a voice a frame: ~240k powf calls a second on core 1 before)
    static float table[4096];
    static bool ready;
    if (!ready) {
        for (uint32_t i = 0; i < 4096; i++) table[i] = i == 0xFFF ? 0.0f : powf(10.0f, -(float)i / 1280.0f);
        ready = true;
    }
    return table[vol & 0xFFF];
}

void Apu::voice_mix(uint32_t v, float mix[NBINS][FRAME], float out[FRAME][2])
{
    const uint32_t va = voice_addr(v), fmt = rd32(va + V_FMT);
    Voice &st = voices_[v];
    const float ea = voice_envelope(v, va);
    if (!(rd32(va + V_PAR_STATE) & STATE_ACTIVE)) return;  // the envelope ended it
    float s[FRAME][2] = {};
    bool ended = false;
    if ((fmt >> 21) & 1) {  // multipass: the input is a mixbin the earlier lists filled
        unsigned bin = (fmt >> 16) & 31;
        mp_seen_ |= 1u << bin;
        for (unsigned i = 0; i < FRAME; i++) s[i][0] = s[i][1] = mix[bin][i];
        if ((fmt >> 26) & 1) memset(mix[bin], 0, sizeof mix[bin]);
    } else {
        const bool stream = (fmt >> 24) & 1, loop = !stream && ((fmt >> 25) & 1);
        const int16_t pitch = (int16_t)(rd32(va + V_PITCH_LINK) >> 16);
        const double step = exp2(pitch / 4096.0);
        uint32_t cbo = rd32(va + V_PAR_OFFSET) & 0xFFFFFF;
        auto end_of = [&]() -> uint32_t {  // last sample index of the current buffer / SSL segment
            if (!stream) return rd32(va + V_PAR_NEXT) & 0xFFFFFF;
            uint32_t e = regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
            uint32_t len = rd32(e + 4) & 0xFFFF;
            return len ? len - 1 : 0;
        };
        voice_fetch_setup(va, st);
        if (stream && !st.ssl_count[st.ssl_index]) {
            // the current SSL is empty: the stream has ended. A persistent one stays on and keeps reporting that SSL
            // done (as xemu), so DirectSound refills it: a title may refill only on that notifier (silent without it)
            st.ssl_seg = 0;
            if ((fmt >> 23) & 1) {
                // every 32 frames (21 ms), not every frame: the APU interrupt is level-triggered and a title may keep idle
                // streams empty, so DirectSound's ISR ran ~1500 times a second (1.4 s of every 5 on the console)
                if ((frames_ & 31) == 0) notify(v, st.ssl_index);
                wr32(va + V_PAR_OFFSET, rd32(va + V_PAR_OFFSET) & 0xFF000000u);
                return;
            }
            ended = true;
        }
        uint32_t ebo = end_of();
        const uint32_t lbo = rd32(va + V_PSH_SAMPLE) & 0xFFFFFF;
        for (unsigned i = 0; i < FRAME && !ended; i++) {
            float a[2], b[2];
            if (!voice_sample(st, cbo, a)) {
                if (stream && (rd32(va + V_FMT) >> 23) & 1) break;  // persistent stream: silence until fed
                ended = true;
                break;
            }
            uint32_t nx = cbo < ebo ? cbo + 1 : (loop ? lbo : cbo);
            if (!voice_sample(st, nx, b)) b[0] = a[0], b[1] = a[1];
            const float f = (float)st.frac;
            s[i][0] = a[0] + (b[0] - a[0]) * f;
            s[i][1] = a[1] + (b[1] - a[1]) * f;
            st.frac += step;
            while (st.frac >= 1.0 && !ended) {
                st.frac -= 1.0;
                if (cbo < ebo) { cbo++; continue; }
                if (loop) { cbo = lbo; continue; }
                if (!stream) { ended = true; break; }
                // stream: next segment of this SSL, then the other SSL (its notifier fires)
                cbo = 0;
                st.adpcm_valid = false;
                if (++st.ssl_seg >= st.ssl_count[st.ssl_index]) {
                    notify(v, st.ssl_index);
                    st.ssl_count[st.ssl_index] = 0;
                    st.ssl_index ^= 1;
                    st.ssl_seg = 0;
                }
                voice_fetch_setup(va, st);
                ebo = end_of();
            }
        }
        wr32(va + V_PAR_OFFSET, (rd32(va + V_PAR_OFFSET) & 0xFF000000u) | (cbo & 0xFFFFFF));
    }
    // volumes into the mixbins
    const uint32_t vbin = rd32(va + V_VBIN), vola = rd32(va + V_VOLA), volb = rd32(va + V_VOLB),
                   volc = rd32(va + V_VOLC);
    unsigned bins[8] = {vbin & 31, (vbin >> 5) & 31, (vbin >> 10) & 31, (vbin >> 16) & 31, (vbin >> 21) & 31,
                        (vbin >> 26) & 31, fmt & 31, (fmt >> 5) & 31};
    const uint32_t vols[8] = {(vola >> 4) & 0xFFF, vola >> 20, (volb >> 4) & 0xFFF, volb >> 20, (volc >> 4) & 0xFFF, volc >> 20,
                              (volc & 0xF) << 8 | (volb & 0xF) << 4 | (vola & 0xF),
                              ((volc >> 16) & 0xF) << 8 | ((volb >> 16) & 0xF) << 4 | ((vola >> 16) & 0xF)};
    const bool hrtf = v < 64;  // 3D voices: bins 0..3 from the HRTF submixes
    const uint32_t hsub = regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2];
    if (hrtf)
        for (int b = 0; b < 4; b++) bins[b] = (hsub >> (8 * b)) & 31;
    const bool stereo = (fmt >> 27) & 1;
    float gain[8] = {};
    for (int b = 0; b < 8; b++) {
        uint32_t hr = hrtf && b < 4 ? regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2] & 7
                                    : regs_[(VP_BASE + PIO_SUBMIX_HEADROOM + 4 * bins[b]) >> 2] & 7;
        float g = ea * attenuate(vols[b]) / (float)(1u << hr);
        if (mix_trace) {  // OLIVE_TRACE_APUMIX: per voice, the loudest sample and gain per bin this second
            MixTrace &t = mix_trace_[v];
            for (unsigned i = 0; i < FRAME; i++) t.peak = std::max(t.peak, std::max(fabsf(s[i][0]), fabsf(s[i][1])));
            t.env = std::max(t.env, ea);
            t.gain[bins[b]] = std::max(t.gain[bins[b]], g);
            t.frames++;
        }
        gain[b] = g;
        if (g == 0.0f) continue;
        const int c = stereo ? (b & 1) : 0;
        for (unsigned i = 0; i < FRAME; i++) mix[bins[b]][i] += g * s[i][c];
    }
    // the output without the GP DSP: the voice's speaker bins (DirectSound 0-5: FL FR C LFE BL BR) folded to stereo
    // (centre and surrounds at -3 dB into the front pair, LFE dropped), its louder side held at its loudest route; a
    // voice in none of them (3D crosstalk bins 6-9, reverb and effect sends: the DSP's work) plays at its loudest
    // route's gain. Routes into a bin a multipass voice reads come out through that voice instead.
    static const float fold[6][2] = {{1, 0}, {0, 1}, {0.70710678f, 0.70710678f}, {0, 0}, {0.70710678f, 0}, {0, 0.70710678f}};
    float gmax = 0, fg[2] = {}, fs[FRAME][2] = {};
    bool folded = false;
    for (int b = 0; b < 8; b++) {
        if (gain[b] == 0.0f || (mp_bins_ & (1u << bins[b]))) continue;
        gmax = std::max(gmax, gain[b]);
        if (bins[b] > 5) continue;
        folded = true;
        const int c = stereo ? (b & 1) : 0;
        for (int k = 0; k < 2; k++) {
            const float w = fold[bins[b]][k] * gain[b];
            fg[k] += w;
            for (unsigned i = 0; i < FRAME; i++) fs[i][k] += w * s[i][c];
        }
    }
    if (folded) {
        const float m = std::max(fg[0], fg[1]), kk = m > gmax ? gmax / m : 1.0f;
        for (unsigned i = 0; i < FRAME; i++) out[i][0] += kk * fs[i][0], out[i][1] += kk * fs[i][1];
    } else if (gmax > 0) {
        for (unsigned i = 0; i < FRAME; i++) out[i][0] += gmax * s[i][0], out[i][1] += gmax * s[i][stereo ? 1 : 0];
    }
    if (ended) {
        uint32_t ebo = rd32(va + V_PAR_NEXT) & 0xFFFFFF;
        if (!((fmt >> 24) & 1)) wr32(va + V_PAR_OFFSET, (rd32(va + V_PAR_OFFSET) & 0xFF000000u) | ebo);
        voice_off(v);
    }
}

// voice_mix's sample half from a job: decode, interpolation, mixbins, the stereo fold (the same arithmetic)
void Apu::voice_render(const VoiceJob &j, float mix[NBINS][FRAME], float out[FRAME][2])
{
    float s[FRAME][2] = {};
    if (j.kind == 2) {
        for (unsigned i = 0; i < FRAME; i++) s[i][0] = s[i][1] = mix[j.mp_bin][i];
        if (j.mp_clear) memset(mix[j.mp_bin], 0, sizeof mix[j.mp_bin]);
    } else if (j.kind == 1) {
        RenderVoice &rv = render_[j.v];
        if (rv.epoch != j.epoch) rv.rs.adpcm_valid = false, rv.epoch = j.epoch;
        int cur = -1;
        uint32_t gcbo = j.cbo0;  // E1: the regenerated walk (j.gen)
        double gfrac = j.frac0;
        for (unsigned i = 0; i < j.nsamp; i++) {
            uint32_t ai, bi;
            double fr;
            bool bok;
            if (j.gen) {
                if (cur != 0) cur = 0, rv.rs.f = j.fetch[0], rv.rs.f.cap_base = rv.rs.f.ncap ? j.cap : nullptr;
                ai = gcbo, fr = gfrac, bok = true;
                if (j.gen_loop) {  // K1: the walk wraps to the loop point past the end
                    bi = gcbo < j.ebo ? gcbo + 1 : j.lbo;
                    gfrac += j.step;
                    while (gfrac >= 1.0) gfrac -= 1.0, gcbo = gcbo < j.ebo ? gcbo + 1 : j.lbo;
                } else {
                    bi = gcbo + 1;
                    gfrac += j.step;
                    while (gfrac >= 1.0) gfrac -= 1.0, gcbo++;
                }
            } else {
                if (j.reset_at[i]) rv.rs.adpcm_valid = false;
                if ((int)j.fetch_idx[i] != cur) cur = j.fetch_idx[i], rv.rs.f = j.fetch[cur], rv.rs.f.cap_base = rv.rs.f.ncap ? j.cap : nullptr;
                ai = j.a_idx[i], bi = j.b_idx[i], fr = j.frac[i], bok = j.b_ok[i];
            }
            float a[2], b[2];
            voice_sample(rv.rs, ai, a);
            if (!bok || !voice_sample(rv.rs, bi, b)) b[0] = a[0], b[1] = a[1];
            const float f = (float)fr;
            s[i][0] = a[0] + (b[0] - a[0]) * f;
            s[i][1] = a[1] + (b[1] - a[1]) * f;
        }
    } else {
        return;
    }
    const bool stereo = j.stereo;
    for (int b = 0; b < 8; b++) {
        const float g = j.gain[b];
        if (g == 0.0f) continue;
        const int c = stereo ? (b & 1) : 0;
        for (unsigned i = 0; i < FRAME; i++) mix[j.bins[b]][i] += g * s[i][c];
    }
    static const float fold[6][2] = {{1, 0}, {0, 1}, {0.70710678f, 0.70710678f}, {0, 0}, {0.70710678f, 0}, {0, 0.70710678f}};
    float gmax = 0, fg[2] = {}, fs[FRAME][2] = {};
    bool folded = false;
    for (int b = 0; b < 8; b++) {
        if (j.gain[b] == 0.0f || (j.mp_bins & (1u << j.bins[b]))) continue;
        gmax = std::max(gmax, j.gain[b]);
        if (j.bins[b] > 5) continue;
        folded = true;
        const int c = stereo ? (b & 1) : 0;
        for (int k = 0; k < 2; k++) {
            const float w = fold[j.bins[b]][k] * j.gain[b];
            fg[k] += w;
            for (unsigned i = 0; i < FRAME; i++) fs[i][k] += w * s[i][c];
        }
    }
    if (folded) {
        const float m = std::max(fg[0], fg[1]), kk = m > gmax ? gmax / m : 1.0f;
        for (unsigned i = 0; i < FRAME; i++) out[i][0] += kk * fs[i][0], out[i][1] += kk * fs[i][1];
    } else if (gmax > 0) {
        for (unsigned i = 0; i < FRAME; i++) out[i][0] += gmax * s[i][0], out[i][1] += gmax * s[i][stereo ? 1 : 0];
    }
}

// one frame of jobs on the render thread: the same work frame does after the walk
void Apu::render_frame(const std::vector<VoiceJob> &jobs, std::vector<int16_t> *dst)
{
    float mix[NBINS][FRAME], out[FRAME][2];
    memset(mix, 0, sizeof mix);
    memset(out, 0, sizeof out);
    for (const VoiceJob &j : jobs) voice_render(j, mix, out);
    output(out, dst);
}

// the folded stereo mix -> 16-bit stereo (output, hash, counters)
void Apu::output(const float out[FRAME][2], std::vector<int16_t> *dst)
{
    for (unsigned i = 0; i < FRAME; i++)
        for (int c = 0; c < 2; c++) {
            float x = out[i][c] * 32768.0f;
            int16_t s = (int16_t)(x > 32767.0f ? 32767 : x < -32768.0f ? -32768 : (int)lrintf(x));
            if (dst) dst->push_back(s);
            if (words < hash_limit) {
                hash = (hash ^ (uint8_t)s) * 16777619u;
                hash = (hash ^ (uint8_t)((uint16_t)s >> 8)) * 16777619u;
            }
            words++;
            if (s) nonzero++;
        }
}

}  // namespace olive
