// MCPX APU: registers, interrupts, front-end methods, voice lists, the frame clock (apu.h)
#include <stdarg.h>

#include "hw/apu/apu_internal.h"

namespace olive {

// ---------------------------------------------------------------- guest memory helpers
uint8_t *Apu::phys_ptr(uint32_t pa, uint32_t len)
{
    if (pa < ram_size && pa + len <= ram_size) return ram + pa;
    if (pa - hle_phys < hle_size && pa - hle_phys + len <= hle_size) return hle + (pa - hle_phys);
    return nullptr;
}

// ---------------------------------------------------------------- interrupts, notifications
void Apu::update_irq()
{
    uint32_t &ists = regs_[PAPU_ISTS >> 2], ien = regs_[PAPU_IEN >> 2];
    if ((regs_[PAPU_FECTL >> 2] & FECTL_FEMETHMODE) == FECTL_FEMETHMODE_TRAPPED) ists |= ISTS_FETINTSTS;  // a trapped method
    if ((ien & ISTS_GINTSTS) && (ists & ~ISTS_GINTSTS & ien)) ists |= ISTS_GINTSTS;
    else ists &= ~ISTS_GINTSTS;
    irq_ = (ists & ISTS_GINTSTS) != 0;
}

// notifier n of voice v done (status DONE_SUCCESS), and the front-end interrupt
void Apu::notify(uint32_t v, unsigned n)
{
    uint32_t at = regs_[PAPU_FENADDR >> 2] + 16 * (2 + v * 4 + n) + 14;
    if (uint8_t *q = phys_ptr(at, 2)) {
        q[0] = 1;  // envelope state
        q[1] = 1;  // NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS
    }
    regs_[PAPU_ISTS >> 2] |= ISTS_FEVINTSTS | ISTS_FENINTSTS;
    update_irq();
}

// voice v stopped: clear its active bit and complete its buffer notifier (the SSL one for streams)
void Apu::voice_off(uint32_t v)
{
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace) logf("[apu] voice %u off", v);
    uint32_t va = voice_addr(v);
    wr32(va + V_PAR_STATE, rd32(va + V_PAR_STATE) & ~STATE_ACTIVE);
    bool stream = (rd32(va + V_FMT) >> 24) & 1;
    auto it = voices_.find(v);
    notify(v, stream && it != voices_.end() ? it->second.ssl_index : 0);
}

// ---------------------------------------------------------------- voice lists
uint32_t Apu::voice_link(uint32_t v) { return rd32(voice_addr(v) + V_PITCH_LINK) & 0xFFFF; }

void Apu::set_voice_link(uint32_t v, uint32_t next)
{
    uint32_t a = voice_addr(v) + V_PITCH_LINK;
    wr32(a, (rd32(a) & 0xFFFF0000u) | (next & 0xFFFF));
}

// take v out of whichever list holds it (a voice started again must not be in two places)
void Apu::voice_unlink(uint32_t v)
{
    for (uint32_t top : PAPU_TVL) {
        uint32_t &head = regs_[top >> 2];
        uint32_t prev = 0xFFFF, cur = head & 0xFFFF;
        for (int guard = 0; cur != 0xFFFF && guard < 256; guard++) {
            uint32_t next = voice_link(cur);
            if (cur == v) {
                if (prev == 0xFFFF) head = (head & 0xFFFF0000u) | next;
                else set_voice_link(prev, next);
                return;
            }
            prev = cur;
            cur = next;
        }
    }
}

void Apu::voice_on(uint32_t arg)
{
    const uint32_t v = arg & 0xFFFF, va = voice_addr(v);
    const uint32_t av = regs_[PAPU_FEAV >> 2], list = (av >> 16) & 3;
    voice_unlink(v);
    if (list) {  // push on the front of a list
        uint32_t &head = regs_[PAPU_TVL[list - 1] >> 2];
        set_voice_link(v, head & 0xFFFF);
        head = (head & 0xFFFF0000u) | v;
    } else {  // after the antecedent voice
        uint32_t ante = av & 0xFFFF;
        set_voice_link(v, voice_link(ante));
        set_voice_link(ante, v);
    }
    wr32(va + V_PAR_OFFSET, rd32(va + V_PAR_OFFSET) & 0xFF000000u);  // CBO = 0
    Voice &st = voices_[v];
    // the SSLs given before VOICE_ON belong to this start (DirectSound sets SSL A, then starts the stream): only the
    // play position resets
    const Voice keep = st;
    st = Voice();
    for (int k = 0; k < 2; k++) st.ssl_base[k] = keep.ssl_base[k], st.ssl_count[k] = keep.ssl_count[k];
    epoch_[v]++;  // the render side's decode cache for this voice is stale
    // envelope: the state the method gives, its counter preset
    uint32_t ea = (arg >> 28) & 0xF, count = 0;
    if (ea == ENV_DELAY) count = ((rd32(va + V_ENV0) >> 12) & 0xFFF) * 16;
    else if (ea == ENV_HOLD) count = ((rd32(va + V_ENVA) >> 12) & 0xFFF) * 16;
    wr32(va + V_ECNT, (rd32(va + V_ECNT) & 0xFFFF0000u) | (count & 0xFFFF));
    uint32_t s = rd32(va + V_PAR_STATE) & ~(0xFFu << 24);
    wr32(va + V_PAR_STATE, s | ea << 28 | ((arg >> 24) & 0xF) << 24 | STATE_ACTIVE);
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace) {
        uint32_t fmt = rd32(va + V_FMT);
        logf("[apu] voice %u on (list %u): fmt %08x (%s%s%s container %u size %u spb %u) pitch %d BA %06x LBO %06x EBO %06x "
             "vbin %08x vol %08x %08x %08x env %u",
             v, list, fmt, (fmt >> 24) & 1 ? "stream " : "", (fmt >> 25) & 1 ? "loop " : "", (fmt >> 27) & 1 ? "stereo" : "mono",
             fmt >> 30, (fmt >> 28) & 3, ((fmt >> 16) & 31) + 1, (int16_t)(rd32(va + V_PITCH_LINK) >> 16),
             rd32(va + V_PSL_START) & 0xFFFFFF, rd32(va + V_PSH_SAMPLE) & 0xFFFFFF, rd32(va + V_PAR_NEXT) & 0xFFFFFF,
             rd32(va + V_VBIN), rd32(va + V_VOLA), rd32(va + V_VOLB), rd32(va + V_VOLC), ea);
    }
}

void Apu::voice_release(uint32_t v)
{
    uint32_t va = voice_addr(v), rate = rd32(va + V_LFO_ENV) & 0xFFF;
    if (!rate) { voice_off(v); return; }
    wr32(va + V_ECNT, (rd32(va + V_ECNT) & 0xFFFF0000u) | ((rate * 16) & 0xFFFF));
    wr32(va + V_PAR_STATE, (rd32(va + V_PAR_STATE) & 0x0FFFFFFFu) | (uint32_t)ENV_RELEASE << 28);
}

// ---------------------------------------------------------------- front end
void Apu::method(uint32_t m, uint32_t arg)
{
    const uint32_t cv = regs_[PAPU_FECV >> 2] & 0xFFFF, cva = voice_addr(cv);
    auto set_masked = [&](uint32_t off, uint32_t mask, uint32_t val) {
        wr32(cva + off, (rd32(cva + off) & ~mask) | (val & mask));
    };
    switch (m) {
    case PIO_SET_ANTECEDENT: regs_[PAPU_FEAV >> 2] = arg; break;
    case PIO_VOICE_ON: voice_on(arg); break;
    case PIO_VOICE_OFF: voice_off(arg & 0xFFFF); break;
    case PIO_VOICE_RELEASE: voice_release(arg & 0xFFFF); break;
    case PIO_VOICE_PAUSE: {
        uint32_t va = voice_addr(arg & 0xFFFF);
        wr32(va + V_PAR_STATE, (rd32(va + V_PAR_STATE) & ~STATE_PAUSED) | (arg & STATE_PAUSED));
        break;
    }
    case PIO_SET_CURRENT_VOICE: regs_[PAPU_FECV >> 2] = arg; break;
    case 0x300: case 0x304: case 0x308: case 0x30C: case 0x310: case 0x314: case 0x318:  // VBIN, FMT, envelopes, MISC
        wr32(cva + (m - 0x300), arg);
        break;
    case 0x31C: set_masked(0x1C, 0xFFFF, arg); break;  // HRTF target
    case 0x360: case 0x364: case 0x368: wr32(cva + V_VOLA + (m - 0x360), arg); break;
    case 0x36C: wr32(cva + V_LFO_ENV, arg); break;
    case 0x374: case 0x378: wr32(cva + 0x74 + (m - 0x374), arg); break;  // filter coefficients
    case 0x37C: set_masked(V_PITCH_LINK, 0xFFFF0000u, arg); break;          // pitch
    case 0x3A0: wr32(cva + V_PSL_START, arg); break;                     // buffer base
    case 0x3A4: wr32(cva + V_PSH_SAMPLE, arg); break;                    // loop begin
    case 0x3D8: set_masked(V_PAR_OFFSET, 0xFFFFFF, arg); break;              // current offset
    case 0x3DC: set_masked(V_PAR_NEXT, 0xFFFFFF, arg); break;                // end offset
    case PIO_SSL_A: case PIO_SSL_B: {
        Voice &st = voices_[cv];
        int k = m == PIO_SSL_B;
        st.ssl_base[k] = arg >> 8;
        st.ssl_count[k] = (uint8_t)arg;
        break;
    }
    case PIO_SET_CURRENT_SSL: ssl_page_ = arg; break;
    case PIO_INBUF_SGE: sge_handle_ = arg; break;
    case PIO_INBUF_SGE_OFFSET: wr32(regs_[PAPU_VPSGEADDR >> 2] + sge_handle_ * 8, arg & 0xFFFFF000u); break;
    default:
        if (m >= 0x600 && m < 0x800)  // SSL segment offset / length into the SSL table
            wr32(regs_[PAPU_VPSSLADDR >> 2] + ssl_page_ * 8 + (m - 0x600), arg);
        break;
    }
}

uint32_t Apu::read(uint32_t off, unsigned n)
{
    if (off == VP_BASE + PIO_FREE) return 0x80;  // the PIO queue is always empty
    if (off == PAPU_XGSCNT) return (uint32_t)(frames_ * FRAME);  // samples
    if (!seen_) { seen_ = true; logf("[apu] voice processor: voices mixed to front left / right (no GP / EP DSP)"); }
    uint32_t w = regs_[(off >> 2) & 0x1FFFF];
    return n == 4 ? w : (w >> (8 * (off & 3))) & (n == 2 ? 0xFFFFu : 0xFFu);
}

void Apu::write(uint32_t off, unsigned n, uint32_t v)
{
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace && off >= VP_BASE && off < VP_BASE + 0x10000) logf("[apu] PIO %03x = %08x", off - VP_BASE, v);
    if (trace && off < VP_BASE && off != PAPU_FEMEMDATA) logf("[apu] reg %05x = %08x", off, v);
    if (off == PAPU_ISTS && n == 4) {  // write 1 to clear
        regs_[PAPU_ISTS >> 2] &= ~v;
        update_irq();
        return;
    }
    uint32_t &w = regs_[(off >> 2) & 0x1FFFF];  // PIO methods land here too: their last argument (headrooms)
    if (n == 4) w = v;
    else {
        uint32_t sh = 8 * (off & 3), mask = (n == 2 ? 0xFFFFu : 0xFFu) << sh;
        w = (w & ~mask) | ((v << sh) & mask);
    }
    if (off >= VP_BASE && off < VP_BASE + 0x10000 && n == 4) method(off - VP_BASE, v);
    if (off == PAPU_IEN || off == PAPU_FECTL) update_irq();  // FECTL: the guest resumes a trapped front end
    if (off == PAPU_FEMEMDATA && n == 4) wr32(regs_[PAPU_FEMEMADDR >> 2], v);  // "magic write" (notify)
}

void Apu::frame()
{
    static float mix[NBINS][FRAME], out[FRAME][2];
    // the mix buffers are used here only without the split, as the split's fallback, or by the trace (render on core 0:
    // nothing to clear, ~4 KB 1500 times a second); job storage is reused without zeroing (voice_advance writes every
    // field voice_render reads)
    const bool clear_now = !split || mix_trace;
    if (clear_now) memset(mix, 0, sizeof mix), memset(out, 0, sizeof out);
    mp_seen_ = 0;
    mixed_frames++;
    size_t njobs = 0;
    for (uint32_t top : PAPU_TVL) {
        uint32_t &head = regs_[top >> 2];
        uint32_t prev = 0xFFFF, cur = head & 0xFFFF;
        for (int guard = 0; cur != 0xFFFF && guard < 256; guard++) {
            const uint32_t next = voice_link(cur), state = rd32(voice_addr(cur) + V_PAR_STATE);
            if (!(state & STATE_ACTIVE)) {
                if (regs_[PAPU_FETFORCE1 >> 2] & FETFORCE1_SE2FE_IDLE_VOICE) {
                    // the setup engine reports the idle voice to the front end, which traps; DirectSound's interrupt
                    // handler takes it out of the list (and finishes its release bookkeeping: titles wait on that)
                    uint32_t &fectl = regs_[PAPU_FECTL >> 2];
                    if ((fectl & FECTL_FEMETHMODE) != FECTL_FEMETHMODE_TRAPPED) {
                        regs_[PAPU_FEDECMETH >> 2] = SE2FE_IDLE_VOICE;
                        regs_[PAPU_FEDECPARAM >> 2] = cur;
                        fectl = (fectl & ~(FECTL_FEMETHMODE | FECTL_FETRAPREASON)) | FECTL_FEMETHMODE_TRAPPED | FECTL_FETRAPREASON_REQUESTED;
                        update_irq();
                    }
                    prev = cur;
                    cur = next;
                    continue;
                }
                // no trap enabled: idle voices leave the list here (what DirectSound's trap handler would do)
                if (prev == 0xFFFF) head = (head & 0xFFFF0000u) | next;
                else set_voice_link(prev, next);
                cur = next;
                continue;
            }
            if (!(state & STATE_PAUSED)) {
                if (split) {  // the guest-visible half now, the samples after the walk (voice_render, same order)
                    if (njobs == jobs_.size()) jobs_.emplace_back();
                    voice_advance(cur, jobs_[njobs++]);
                    mixed_voices++;
                } else {
                    voice_mix(cur, mix, out);
                }
            }
            prev = cur;
            cur = next;
        }
    }
    bool handed = false;
    if (split) {
        jobs_.resize(njobs);  // shrinking keeps the storage (no zeroing)
        if (handoff && handoff(jobs_)) handed = true;  // rendered on the host thread (core 0)
        else {
            if (!clear_now) memset(mix, 0, sizeof mix), memset(out, 0, sizeof out);
            for (const VoiceJob &j : jobs_) voice_render(j, mix, out);
        }
    }
    if (mix_trace) {
        for (unsigned i = 0; i < FRAME; i++) mix_peak_ = std::max(mix_peak_, std::max(fabsf(mix[0][i]), fabsf(mix[1][i])));
        if (++mix_frames_ >= 1500) {  // about a second
            for (auto &kv : mix_trace_) {
                std::string gb;
                for (unsigned b = 0; b < NBINS; b++)
                    if (kv.second.gain[b] > 0) { char x[24]; snprintf(x, sizeof x, " %u:%.3g", b, kv.second.gain[b]); gb += x; }
                logf("[apu] mix voice %u: peak %.3g env %.3g, %u frames, gains%s", kv.first, kv.second.peak, kv.second.env,
                     kv.second.frames / 8, gb.c_str());
                const Voice &st = voices_[kv.first];
                const uint32_t vfmt = rd32(voice_addr(kv.first) + V_FMT);
                if ((vfmt >> 24) & 1) {
                    const uint32_t e = regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
                    logf("[apu]   stream fmt %08x ssl %u seg %u count %u/%u base %x/%x entry %08x %08x ok %d len %u", vfmt,
                         st.ssl_index, st.ssl_seg, st.ssl_count[0], st.ssl_count[1], st.ssl_base[0], st.ssl_base[1], rd32(e),
                         rd32(e + 4), st.f.ok, st.f.len);
                }
            }
            logf("[apu] mix: bins 0 / 1 peak %.3g, HRTF submixes %08x headroom %x", mix_peak_,
                 regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2], regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2]);
            mix_trace_.clear(), mix_frames_ = 0, mix_peak_ = 0;
        }
    }
    mp_bins_ = mp_seen_;
    if (!handed) output(out, keep_output ? &this->out : nullptr);
    frames_++;
}

// frames due by virtual time now; the voice processor runs while the setup engine counts (SECTL XCNTMODE)
bool Apu::tick(uint64_t uptime_100ns)
{
    // the GP DSP is not emulated: DirectSound's command mailbox in GP scratch page 0 (+0x800: args, +0x810: 2 = go) is
    // acknowledged at once (the DSP program clears it, also at boot). Titles wait on it at boot; effects
    // stay silent.
    if (const uint32_t sge = regs_[PAPU_GPSADDR >> 2]) {
        static bool dumped;
        static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;  // once: getenv per tick was ~1 % of core 1
        if (!dumped && trace) {
            dumped = true;
            for (int e = 0; e < 8; e++) logf("[apu] GP scratch SGE %d: %08x %08x", e, rd32(sge + 8 * e), rd32(sge + 8 * e + 4));
        }
        const uint32_t page0 = rd32(sge) & ~0xFFFu;
        if (page0 && rd32(page0 + 0x810) != 0) {  // any command (and the boot state the DSP program clears)
            wr32(page0 + 0x810, 0);
            if (!gp_ack_logged_) gp_ack_logged_ = true, logf("[apu] GP mailbox at %08x acknowledged (no GP DSP)", page0 + 0x800);
        }
    }
    static_assert(FRAME == 32, "due_ is 48000 / FRAME / 10^7 reduced: 3 / 20000");
    const uint64_t due = due_.at(uptime_100ns);
    if (!(regs_[PAPU_SECTL >> 2] & 0x18) || due <= frames_ || due - frames_ > 1500) {
        if (due > frames_) frames_ = due;  // stopped, or too far behind (a state from before, a long stall)
        return irq_;
    }
    while (frames_ < due) frame();
    return irq_;
}

void Apu::logf(const char *fmt, ...)
{
    if (!log) return;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log(log_ctx, buf);
}

}  // namespace olive
