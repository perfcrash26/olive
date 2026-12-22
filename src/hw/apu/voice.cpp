// APU voices: the sample layout of a voice (buffers through the SGE table, streams through the SSL lists), sample
// fetch with Xbox ADPCM decode, the amplitude envelope, and the per-frame walk (voice_advance) that moves the
// guest-visible voice state and records what the render side needs (apu.h)
#include "hw/apu/apu_internal.h"

namespace olive {

namespace {
// Xbox ADPCM (IMA ADPCM steps)
const int16_t ADPCM_STEP[89] = {
    7,     8,     9,     10,    11,    12,    13,    14,    16,    17,    19,    21,    23,    25,    28,
    31,    34,    37,    41,    45,    50,    55,    60,    66,    73,    80,    88,    97,    107,   118,
    130,   143,   157,   173,   190,   209,   230,   253,   279,   307,   337,   371,   408,   449,   494,
    544,   598,   658,   724,   796,   876,   963,   1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
    2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,  5894,  6484,  7132,  7845,  8630,
    9493,  10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};
const int8_t ADPCM_INDEX[8] = {-1, -1, -1, -1, 2, 4, 6, 8};
}  // namespace

// the voice's sample layout, decoded once per frame (and again when a stream moves on to its next segment)
void Apu::voice_fetch_setup(uint32_t va, Voice &st)
{
    Voice::Fetch &f = st.f;
    const uint32_t fmt = rd32(va + V_FMT);
    f.stream = (fmt >> 24) & 1;
    f.container = fmt >> 30, f.ssize = (fmt >> 28) & 3, f.spb = ((fmt >> 16) & 31) + 1;
    bool stereo = (fmt >> 27) & 1;
    f.ok = true, f.base = 0, f.phys = 0, f.len = 0;
    if (f.stream) {  // the current SSL segment: a physical address, its length and layout
        if (!st.ssl_count[st.ssl_index]) { f.ok = false; return; }
        uint32_t e = regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8, ctl = rd32(e + 4);
        f.len = ctl & 0xFFFF;
        if (!f.len) { f.ok = false; return; }
        f.phys = rd32(e);
        f.container = (ctl >> 16) & 3, f.spb = ((ctl >> 18) & 31) + 1, stereo = (ctl >> 23) & 1;
        if (f.container == 2) f.ssize = 2;
    } else {
        f.base = rd32(va + V_PSL_START) & 0xFFFFFF;  // byte offset through the SGE table
    }
    f.ch = stereo ? 2 : 1;
    f.sge = regs_[PAPU_VPSGEADDR >> 2];
    f.page = ~0u, f.host = nullptr;
    f.ncap = 0, f.cap_base = nullptr;
}

// A1: copy the bytes voice_sample reads for sample indices n0..n1 of the job's fetch k (the same addressing as its
// byte_at) into the job; runs that overlap or touch the previous one are merged
void Apu::voice_capture(VoiceJob &j, uint8_t k, uint32_t n0, uint32_t n1)
{
    Voice::Fetch &f = j.fetch[k];
    if (!f.ok || n1 < n0) return;
    if (f.stream && n1 >= f.len) n1 = f.len ? f.len - 1 : 0;
    uint32_t lo, hi;  // byte offsets [lo, hi)
    const uint32_t ch = f.ch < 2 ? f.ch : 2;
    if (f.container == 2) {
        const uint32_t bs = 36 * (f.spb > ch ? f.spb : ch);
        lo = f.base + (n0 / 64) * 36 * f.spb, hi = f.base + (n1 / 64) * 36 * f.spb + bs;
    } else {
        const uint32_t cb = f.container == 0 ? 1 : f.container == 1 ? 2 : 4;
        lo = f.base + n0 * cb * f.spb, hi = f.base + n1 * cb * f.spb + ch * cb;
    }
    if (f.ncap) {  // merge with the last run when they overlap or touch
        const unsigned r = f.ncap - 1;
        const uint32_t rlo = f.cap_lo[r], rhi = rlo + f.cap_len[r];
        if (lo >= rlo && lo <= rhi && hi > rhi && j.cap_used + (hi - rhi) <= VoiceJob::CAP_MAX &&
            f.cap_off[r] + f.cap_len[r] == j.cap_used) {
            lo = rhi;  // extend the last run in place (it ends the arena)
        } else if (lo >= rlo && hi <= rhi) {
            return;
        }
    }
    const uint32_t n = hi - lo;
    const bool extend = f.ncap && lo == f.cap_lo[f.ncap - 1] + f.cap_len[f.ncap - 1] &&
                        f.cap_off[f.ncap - 1] + f.cap_len[f.ncap - 1] == j.cap_used;
    if ((!extend && f.ncap >= 4) || j.cap_used + n > VoiceJob::CAP_MAX || n > 0xFFFF) { cap_full++; return; }
    uint8_t *d = j.cap + j.cap_used;
    for (uint32_t o = lo; o < hi;) {  // A1: a page span at a time (was a byte at a time: ~0.9 % of core 1 on a voice-heavy game)
        const uint32_t ad = f.stream ? f.phys + o : o, key = ad >> 12, in = ad & 0xFFF;
        const uint32_t k = std::min(hi - o, 4096 - in);
        const uint8_t *host = phys_ptr(f.stream ? key << 12 : (rd32(f.sge + key * 8) & 0xFFFFF000u), 4096);
        if (host) memcpy(d, host + in, k);
        else memset(d, 0, k);
        d += k, o += k;
    }
    if (extend) f.cap_len[f.ncap - 1] = (uint16_t)(f.cap_len[f.ncap - 1] + n);
    else f.cap_lo[f.ncap] = lo, f.cap_len[f.ncap] = (uint16_t)n, f.cap_off[f.ncap] = j.cap_used, f.ncap++;
    j.cap_used = (uint16_t)(j.cap_used + n);
    cap_bytes += n;
}

// one sample frame (both channels) at index n; false past the end of the data
bool Apu::voice_sample(Voice &st, uint32_t n, float out[2])
{
    out[0] = out[1] = 0;
    Voice::Fetch &f = st.f;
    if (!f.ok || (f.stream && n >= f.len)) return false;
    const uint32_t container = f.container, ssize = f.ssize, spb = f.spb, ch = f.ch, base = f.base, phys_page = f.phys;
    auto byte_at = [&](uint32_t off) -> uint32_t {  // one 4 KB page cached (SGE pages, or the stream's memory)
        if (f.cap_base) {  // A1: the bytes as they were when the walk ran
            for (unsigned r = 0; r < f.ncap; r++)
                if (off - f.cap_lo[r] < f.cap_len[r]) return f.cap_base[f.cap_off[r] + (off - f.cap_lo[r])];
            cap_miss++;
        }
        uint32_t a = f.stream ? f.phys + off : off, key = a >> 12;
        if (key != f.page) {
            f.page = key;
            f.host = phys_ptr(f.stream ? key << 12 : (rd32(f.sge + key * 8) & 0xFFFFF000u), 4096);
        }
        return f.host ? f.host[a & 0xFFF] : 0;
    };
    if (container == 2) {  // Xbox IMA ADPCM: 36 bytes per channel per 64(+1)-sample block
        uint32_t block = n / 64, pos = n % 64;
        if (!st.adpcm_valid || st.adpcm_block != block || st.adpcm_stream_page != phys_page) {
            uint32_t at = base + block * 36 * spb;
            for (unsigned c = 0; c < ch && c < 2; c++) {
                int pred = (int16_t)(byte_at(at + c * 4) | byte_at(at + c * 4 + 1) << 8);
                int idx = (int)byte_at(at + c * 4 + 2);
                if (idx > 88) idx = 88;
                st.adpcm[c][0] = (int16_t)pred;
                for (unsigned k = 0; k < 8; k++) {  // 8 chunks of 4 bytes per channel, interleaved
                    uint32_t chunk = at + 4 * ch + (k * ch + c) * 4;
                    for (unsigned b = 0; b < 8; b++) {
                        uint32_t nib = (byte_at(chunk + b / 2) >> ((b & 1) * 4)) & 0xF;
                        int step = ADPCM_STEP[idx], delta = step >> 3;
                        if (nib & 1) delta += step >> 2;
                        if (nib & 2) delta += step >> 1;
                        if (nib & 4) delta += step;
                        pred += (nib & 8) ? -delta : delta;
                        pred = pred < -32768 ? -32768 : pred > 32767 ? 32767 : pred;
                        idx += ADPCM_INDEX[nib & 7];
                        idx = idx < 0 ? 0 : idx > 88 ? 88 : idx;
                        st.adpcm[c][1 + k * 8 + b] = (int16_t)pred;
                    }
                }
            }
            st.adpcm_block = block;
            st.adpcm_stream_page = phys_page;
            st.adpcm_valid = true;
        }
        out[0] = st.adpcm[0][pos] / 32768.0f;
        out[1] = ch == 2 ? st.adpcm[1][pos] / 32768.0f : out[0];
        return true;
    }
    const uint32_t cbytes = container == 0 ? 1 : container == 1 ? 2 : 4;
    const uint32_t at = base + n * cbytes * spb;
    for (unsigned c = 0; c < ch && c < 2; c++) {
        uint32_t o = at + c * cbytes, raw = 0;
        for (uint32_t k = 0; k < cbytes; k++) raw |= byte_at(o + k) << (8 * k);
        float s;
        switch (ssize) {
        case 0: s = ((int)(raw & 0xFF) - 128) / 128.0f; break;
        case 1: s = (int16_t)raw / 32768.0f; break;
        case 2: s = (int32_t)(raw << 8) / 2147483648.0f; break;
        default: s = (int32_t)raw / 2147483648.0f; break;
        }
        out[c] = s;
    }
    if (ch == 1) out[1] = out[0];
    return true;
}

// the amplitude envelope's value for this frame, then one step
float Apu::voice_envelope(uint32_t v, uint32_t va)
{
    const uint8_t *vbp = phys_ptr(va, PAVS_SIZE);  // G4: as voice_advance
    auto rd = [&](uint32_t off) -> uint32_t {
        if (vbp) return vbp[off] | vbp[off + 1] << 8 | vbp[off + 2] << 16 | (uint32_t)vbp[off + 3] << 24;
        return rd32(va + off);
    };
    uint32_t state = rd(V_PAR_STATE), ecnt = rd(V_ECNT), poff = rd(V_PAR_OFFSET);
    uint32_t env = state >> 28, count = ecnt & 0xFFFF, level = poff >> 24;
    const uint32_t env0 = rd(V_ENV0), enva = rd(V_ENVA);
    const float sustain = (enva >> 24) / 255.0f;
    float value = 1.0f;
    switch (env) {
    case ENV_OFF: value = 1.0f; break;
    case ENV_DELAY:
        value = 0.0f;
        if (count) count--;
        if (!count) env = ENV_ATTACK;
        break;
    case ENV_ATTACK: {
        uint32_t len = (env0 & 0xFFF) * 16;
        value = len ? (float)count / len : 1.0f;
        if (++count >= len) env = ENV_HOLD, count = ((enva >> 12) & 0xFFF) * 16;
        break;
    }
    case ENV_HOLD:
        value = 1.0f;
        if (count) count--;
        if (!count) env = ENV_DECAY, count = (enva & 0xFFF) * 16;
        break;
    case ENV_DECAY: {
        uint32_t len = (enva & 0xFFF) * 16;
        value = len ? sustain + (1.0f - sustain) * (float)count / len : sustain;
        if (count) count--;
        if (!count) env = ENV_SUSTAIN;
        break;
    }
    case ENV_SUSTAIN: value = sustain; break;
    case ENV_RELEASE: {
        uint32_t len = (rd(V_LFO_ENV) & 0xFFF) * 16;
        float pos = len ? 1.0f - (float)count / len : 1.0f;
        value = (level / 255.0f) * expf(-6.91f * pos);
        if (count) count--;
        if (!count) env = ENV_FORCE_RELEASE;
        break;
    }
    default: value = 0.0f; break;
    }
    if (env != ENV_RELEASE && env < ENV_FORCE_RELEASE) level = (uint32_t)(value * 255.0f + 0.5f);
    auto wr = [&](uint32_t off, uint32_t x) {  // A1: through the mapped block (wr32 looks the page up each time)
        if (vbp) {
            uint8_t *q = const_cast<uint8_t *>(vbp) + off;
            q[0] = (uint8_t)x, q[1] = (uint8_t)(x >> 8), q[2] = (uint8_t)(x >> 16), q[3] = (uint8_t)(x >> 24);
        } else {
            wr32(va + off, x);
        }
    };
    wr(V_PAR_STATE, (state & 0x0FFFFFFFu) | env << 28);
    wr(V_ECNT, (ecnt & 0xFFFF0000u) | (count & 0xFFFF));
    wr(V_PAR_OFFSET, (poff & 0x00FFFFFFu) | level << 24);
    if (env == ENV_FORCE_RELEASE) { voice_off(v); return 0.0f; }
    return value;
}

// voice_mix's guest-visible half: the envelope, the position walk, notifications, V_PAR_OFFSET, voice off, in the same
// order with the same values; what the samples need goes into j (voice_render does the rest). "voice_sample fails"
// depends only on the fetch setup (f.ok, a stream's segment length), so the walk needs no sample data.
// A1: the sample bytes this frame's job reads, copied now (the render may run frames later): the generated
// paths by range (cbo: where the walk ended; wrapped: it passed the loop point), the walk by runs of indices
void Apu::voice_capture_job(VoiceJob &j, uint32_t cbo, bool wrapped)
{
    j.cap_used = 0;
    for (unsigned k = 0; k < j.nfetch; k++) j.fetch[k].ncap = 0;
    if (j.gen && !j.gen_loop) {
        voice_capture(j, 0, j.cbo0, cbo + 1);
    } else if (j.gen) {  // K1: up to the end, then from the loop point (several passes: the whole loop)
        const double reach = j.step * FRAME + 3.0;
        if ((double)(j.ebo - j.lbo + 1) <= reach || j.lbo > j.ebo) {
            voice_capture(j, 0, j.lbo < j.cbo0 ? j.lbo : j.cbo0, j.ebo > cbo + 1 ? j.ebo : cbo + 1);
        } else if (wrapped) {
            voice_capture(j, 0, j.cbo0, j.ebo);
            voice_capture(j, 0, j.lbo, cbo + 1 > j.lbo ? cbo + 1 : j.lbo);
        } else {  // up to the end; b of a sample at the end reads the loop point
            voice_capture(j, 0, j.cbo0, cbo + 1 < j.ebo ? cbo + 1 : j.ebo);
            voice_capture(j, 0, j.lbo, j.lbo);
        }
    } else {  // the per-sample indices: runs of consecutive a / b per fetch
        for (unsigned k = 0; k < j.nfetch; k++) {
            uint32_t r0 = 1, r1 = 0;
            auto add = [&](uint32_t n) {
                if (r0 <= r1 && n + 1 >= r0 && n <= r1 + 1) { if (n < r0) r0 = n; if (n > r1) r1 = n; return; }
                if (r0 <= r1) voice_capture(j, (uint8_t)k, r0, r1);
                r0 = r1 = n;
            };
            for (unsigned i = 0; i < j.nsamp; i++) {
                if (j.fetch_idx[i] != k) continue;
                add(j.a_idx[i]);
                if (j.b_ok[i]) add(j.b_idx[i]);
            }
            if (r0 <= r1) voice_capture(j, (uint8_t)k, r0, r1);
        }
    }
    cap_jobs++;
}

// the voice's 8 mixbins and their gains (envelope ea x volume / headroom) from the registers as they are now
// (voices 0-63: the first four bins are the HRTF submixes)
void Apu::voice_gains(uint32_t v, uint32_t fmt, uint32_t vbin, uint32_t vola, uint32_t volb, uint32_t volc, float ea,
                      VoiceJob &j)
{
    unsigned bins[8] = {vbin & 31, (vbin >> 5) & 31, (vbin >> 10) & 31, (vbin >> 16) & 31, (vbin >> 21) & 31,
                        (vbin >> 26) & 31, fmt & 31, (fmt >> 5) & 31};
    const uint32_t vols[8] = {(vola >> 4) & 0xFFF, vola >> 20, (volb >> 4) & 0xFFF, volb >> 20, (volc >> 4) & 0xFFF, volc >> 20,
                              (volc & 0xF) << 8 | (volb & 0xF) << 4 | (vola & 0xF),
                              ((volc >> 16) & 0xF) << 8 | ((volb >> 16) & 0xF) << 4 | ((vola >> 16) & 0xF)};
    const bool hrtf = v < 64;
    const uint32_t hsub = regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2];
    if (hrtf)
        for (int b = 0; b < 4; b++) bins[b] = (hsub >> (8 * b)) & 31;
    j.stereo = (fmt >> 27) & 1;
    for (int b = 0; b < 8; b++) {
        uint32_t hr = hrtf && b < 4 ? regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2] & 7
                                    : regs_[(VP_BASE + PIO_SUBMIX_HEADROOM + 4 * bins[b]) >> 2] & 7;
        j.bins[b] = bins[b];
        // A1: x * 2^-hr is x / 2^hr exactly (both round the same real value); a multiply, not a divide
        static const float inv[8] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f, 0.03125f, 0.015625f, 0.0078125f};
        j.gain[b] = ea * attenuate(vols[b]) * inv[hr];
    }
}

void Apu::voice_advance(uint32_t v, VoiceJob &j)
{
    j.v = v;
    j.kind = 0;
    j.nsamp = 0;
    j.nfetch = 0;
    j.mp_bins = mp_bins_;
    const uint32_t va = voice_addr(v);
    // G4: the voice block mapped once (reads through it see every write, as rd32 does)
    const uint8_t *vbp = phys_ptr(va, PAVS_SIZE);
    auto rd = [&](uint32_t off) -> uint32_t {
        if (vbp) return vbp[off] | vbp[off + 1] << 8 | vbp[off + 2] << 16 | (uint32_t)vbp[off + 3] << 24;
        return rd32(va + off);
    };
    const uint32_t fmt = rd(V_FMT);
    Voice &st = voice(v);
    const float ea = voice_envelope(v, va);
    if (!(rd(V_PAR_STATE) & STATE_ACTIVE)) return;  // the envelope ended it
    bool ended = false;
    auto valid = [](const Voice::Fetch &f, uint32_t n) { return f.ok && !(f.stream && n >= f.len); };
    if ((fmt >> 21) & 1) {  // multipass
        const unsigned bin = (fmt >> 16) & 31;
        mp_seen_ |= 1u << bin;
        j.kind = 2, j.mp_bin = (uint8_t)bin, j.mp_clear = (fmt >> 26) & 1;
    } else {
        const bool stream = (fmt >> 24) & 1, loop = !stream && ((fmt >> 25) & 1);
        const int16_t pitch = (int16_t)(rd(V_PITCH_LINK) >> 16);
        double step;
        if (st.step_pitch == pitch) step = st.step_val;  // G4: the same value as last frame's exp2
        else step = exp2(pitch / 4096.0), st.step_pitch = pitch, st.step_val = step;
        uint32_t cbo = rd(V_PAR_OFFSET) & 0xFFFFFF;
        auto end_of = [&]() -> uint32_t {
            if (!stream) return rd(V_PAR_NEXT) & 0xFFFFFF;
            uint32_t e = regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
            uint32_t len = rd32(e + 4) & 0xFFFF;
            return len ? len - 1 : 0;
        };
        voice_fetch_setup(va, st);
        if (stream && !st.ssl_count[st.ssl_index]) {
            st.ssl_seg = 0;
            if ((fmt >> 23) & 1) {
                if ((frames_ & 31) == 0) notify(v, st.ssl_index);
                wr32(va + V_PAR_OFFSET, rd(V_PAR_OFFSET) & 0xFF000000u);
                return;
            }
            ended = true;
        }
        j.kind = 1;
        j.epoch = epoch(v);
        j.fetch[0] = st.f, j.nfetch = 1;
        uint8_t reset_next = 0;
        uint32_t ebo = end_of();
        const uint32_t lbo = rd(V_PSH_SAMPLE) & 0xFFFFFF;
        // G4: the resampling position in a register through the loop (in memory it stalled every sample on its own
        // store: a load-hit-store)
        double frac = st.frac;
        bool wrapped = false;  // A1: the K1 walk passed the loop point
        j.gen = j.gen_loop = false;
        {  // K data: which voice frames take the E1 fast path, and why the others do not (counted in order)
            const double rch = (double)cbo + step * FRAME + 3.0;
            const int why = !st.f.ok ? 2 : !(step < 4096.0) ? 3 : !(rch < (double)ebo) ? (loop ? 4 : 5)
                          : (st.f.stream && !(rch < (double)st.f.len)) ? 6 : 0;
            gen_why[why]++;
        }
        if (st.f.ok) {
            // E1: every sample of this frame stays below the end and inside a stream segment (frac < 1 at the start, so
            // the walk moves less than FRAME * step + 1 positions): only the walk runs here, voice_render rebuilds the
            // indices from the same start (exact: the same double additions in the same order)
            const double reach = (double)cbo + step * FRAME + 3.0;
            if (step < 4096.0 && reach < (double)ebo && (!st.f.stream || reach < (double)st.f.len)) {
                j.gen = true, j.cbo0 = cbo, j.frac0 = frac, j.step = step, j.nsamp = (uint8_t)FRAME;
                for (unsigned i = 0; i < FRAME; i++) {
                    frac += step;
                    while (frac >= 1.0) frac -= 1.0, cbo++;
                }
            } else if (loopfast && loop && step < 4096.0) {
                // K1: a looping one-shot buffer (never a stream: loop excludes it) reaches its end inside the frame.
                // Its fetch never changes and every index is valid (valid() is f.ok for non-streams), so the slow
                // walk below reduces to: a = cbo, b = cbo < ebo ? cbo + 1 : lbo, step, wrap to lbo past the end.
                // voice_render regenerates exactly that from the start (the same double additions, the same order)
                j.gen = j.gen_loop = true, j.cbo0 = cbo, j.frac0 = frac, j.step = step, j.ebo = ebo, j.lbo = lbo;
                j.nsamp = (uint8_t)FRAME;
                for (unsigned i = 0; i < FRAME; i++) {
                    frac += step;
                    while (frac >= 1.0) {
                        frac -= 1.0;
                        if (cbo < ebo) cbo++;
                        else cbo = lbo, wrapped = true;
                    }
                }
            }
        }
        for (unsigned i = 0; i < FRAME && !ended && !j.gen; i++) {
            if (!valid(st.f, cbo)) {
                if (stream && (rd(V_FMT) >> 23) & 1) break;
                ended = true;
                break;
            }
            const uint32_t nx = cbo < ebo ? cbo + 1 : (loop ? lbo : cbo);
            j.fetch_idx[i] = (uint8_t)(j.nfetch - 1);
            j.reset_at[i] = reset_next, reset_next = 0;
            j.a_idx[i] = cbo, j.b_idx[i] = nx, j.b_ok[i] = valid(st.f, nx);
            j.frac[i] = frac;
            j.nsamp = (uint8_t)(i + 1);
            frac += step;
            while (frac >= 1.0 && !ended) {
                frac -= 1.0;
                if (cbo < ebo) { cbo++; continue; }
                if (loop) { cbo = lbo; continue; }
                if (!stream) { ended = true; break; }
                cbo = 0;
                st.adpcm_valid = false;
                epoch(v)++, reset_next = 1;
                if (++st.ssl_seg >= st.ssl_count[st.ssl_index]) {
                    notify(v, st.ssl_index);
                    st.ssl_count[st.ssl_index] = 0;
                    st.ssl_index ^= 1;
                    st.ssl_seg = 0;
                }
                voice_fetch_setup(va, st);
                if (j.nfetch < 8) j.fetch[j.nfetch++] = st.f;
                else j.fetch[7] = st.f;  // (more than 8 segments in 32 samples: the last setup wins)
                ebo = end_of();
            }
        }
        st.frac = frac;
        if (capture && j.nsamp) voice_capture_job(j, cbo, wrapped);
        wr32(va + V_PAR_OFFSET, (rd(V_PAR_OFFSET) & 0xFF000000u) | (cbo & 0xFFFFFF));
    }
    voice_gains(v, fmt, rd(V_VBIN), rd(V_VOLA), rd(V_VOLB), rd(V_VOLC), ea, j);
    if (ended) {
        uint32_t ebo = rd(V_PAR_NEXT) & 0xFFFFFF;
        if (!((fmt >> 24) & 1)) wr32(va + V_PAR_OFFSET, (rd(V_PAR_OFFSET) & 0xFF000000u) | ebo);
        voice_off(v);
    }
}

}  // namespace olive
