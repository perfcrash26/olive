// MCPX APU (0xFE800000, 512 KB): the register file, the voice processor's front end (PIO methods that start, stop
// and configure voices in the voice structs in guest memory) and a voice mixer. Every 32-sample frame (48 kHz) the
// voices on the 2D, 3D and multipass lists are fetched (PCM, Xbox ADPCM; buffers through the SGE table, streams
// through the SSL lists), resampled by pitch, shaped by the amplitude envelope and added into the 32 mixbins with
// their volumes. The GP / EP DSPs (effects, final mix) are not emulated: mixbins 0 / 1 (front left / right) are the
// output (16-bit stereo in apu_out). Register and voice layouts as documented by xemu (hw/xbox/mcpx/apu).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>

#include "core/machine.h"

namespace olive {

namespace {
constexpr uint32_t PAPU_ISTS = 0x1000, PAPU_IEN = 0x1004, PAPU_FECV = 0x1110, PAPU_FEAV = 0x1118, PAPU_FENADDR = 0x115C,
                   PAPU_FEMEMADDR = 0x1324, PAPU_FEMEMDATA = 0x1334, PAPU_SECTL = 0x2000, PAPU_XGSCNT = 0x200C,
                   PAPU_VPVADDR = 0x202C, PAPU_VPSGEADDR = 0x2030, PAPU_VPSSLADDR = 0x2034, PAPU_GPSADDR = 0x2040;
constexpr uint32_t PAPU_TVL[3] = {0x2054, 0x2060, 0x206C};  // top of the 2D, 3D and multipass voice lists
constexpr uint32_t ISTS_GINTSTS = 1, ISTS_FETINTSTS = 1 << 4, ISTS_FENINTSTS = 1 << 5, ISTS_FEVINTSTS = 1 << 6;
// front-end traps (software methods): FECTL mode / reason, the decoded method and parameter, the enables
constexpr uint32_t PAPU_FECTL = 0x1100, PAPU_FEDECMETH = 0x1300, PAPU_FEDECPARAM = 0x1304, PAPU_FETFORCE1 = 0x1504;
constexpr uint32_t FECTL_FEMETHMODE = 0xE0, FECTL_FEMETHMODE_TRAPPED = 0xE0, FECTL_FETRAPREASON = 0xF00,
                   FECTL_FETRAPREASON_REQUESTED = 0xF00, FETFORCE1_SE2FE_IDLE_VOICE = 1u << 15, SE2FE_IDLE_VOICE = 0x8000;
constexpr uint32_t VP_BASE = 0x20000;
// PIO methods (VP_BASE + method)
constexpr uint32_t PIO_FREE = 0x10, PIO_SET_ANTECEDENT = 0x120, PIO_VOICE_ON = 0x124, PIO_VOICE_OFF = 0x128,
                   PIO_VOICE_RELEASE = 0x12C, PIO_VOICE_PAUSE = 0x140, PIO_SET_CURRENT_SSL = 0x190,
                   PIO_SUBMIX_HEADROOM = 0x200, PIO_HRTF_HEADROOM = 0x280, PIO_HRTF_SUBMIXES = 0x2C0,
                   PIO_SET_CURRENT_VOICE = 0x2F8, PIO_SSL_A = 0x320, PIO_SSL_B = 0x35C, PIO_INBUF_SGE = 0x804,
                   PIO_INBUF_SGE_OFFSET = 0x808;
// voice struct (0x80 bytes at VPVADDR + handle * 0x80)
constexpr uint32_t PAVS_SIZE = 0x80, V_VBIN = 0x00, V_FMT = 0x04, V_ENV0 = 0x08, V_ENVA = 0x0C, V_PSL_START = 0x20,
                   V_PSH_SAMPLE = 0x24, V_ECNT = 0x34, V_PAR_STATE = 0x54, V_PAR_OFFSET = 0x58, V_PAR_NEXT = 0x5C,
                   V_VOLA = 0x60, V_VOLB = 0x64, V_VOLC = 0x68, V_LFO_ENV = 0x6C, V_PITCH_LINK = 0x7C;
constexpr uint32_t STATE_PAUSED = 1u << 18, STATE_ACTIVE = 1u << 21;
enum Env { ENV_OFF, ENV_DELAY, ENV_ATTACK, ENV_HOLD, ENV_DECAY, ENV_SUSTAIN, ENV_RELEASE, ENV_FORCE_RELEASE };
constexpr unsigned FRAME = 32, NBINS = 32;
const bool mix_trace = getenv("OLIVE_TRACE_APUMIX") != nullptr;  // per-voice levels and gains once a second

float attenuate(uint32_t vol)  // 12-bit attenuation in 1/64 dB; 0xFFF is silence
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

const int16_t ADPCM_STEP[89] = {
    7,     8,     9,     10,    11,    12,    13,    14,    16,    17,    19,    21,    23,    25,    28,
    31,    34,    37,    41,    45,    50,    55,    60,    66,    73,    80,    88,    97,    107,   118,
    130,   143,   157,   173,   190,   209,   230,   253,   279,   307,   337,   371,   408,   449,   494,
    544,   598,   658,   724,   796,   876,   963,   1060,  1166,  1282,  1411,  1552,  1707,  1878,  2066,
    2272,  2499,  2749,  3024,  3327,  3660,  4026,  4428,  4871,  5358,  5894,  6484,  7132,  7845,  8630,
    9493,  10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767};
const int8_t ADPCM_INDEX[8] = {-1, -1, -1, -1, 2, 4, 6, 8};
}  // namespace

// ---------------------------------------------------------------- guest memory helpers
uint32_t Machine::apu_rd32(uint32_t pa)
{
    const uint8_t *p = phys_ptr(pa, 4);
    return p ? p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24 : 0;
}

void Machine::apu_wr32(uint32_t pa, uint32_t v)
{
    if (uint8_t *p = phys_ptr(pa, 4))
        for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint32_t Machine::voice_addr(uint32_t v) const { return apu_regs_[PAPU_VPVADDR >> 2] + v * PAVS_SIZE; }

// ---------------------------------------------------------------- interrupts, notifications
void Machine::apu_update_irq()
{
    uint32_t &ists = apu_regs_[PAPU_ISTS >> 2], ien = apu_regs_[PAPU_IEN >> 2];
    if ((apu_regs_[PAPU_FECTL >> 2] & FECTL_FEMETHMODE) == FECTL_FEMETHMODE_TRAPPED) ists |= ISTS_FETINTSTS;  // a trapped method
    if ((ien & ISTS_GINTSTS) && (ists & ~ISTS_GINTSTS & ien)) ists |= ISTS_GINTSTS;
    else ists &= ~ISTS_GINTSTS;
    apu_irq_ = (ists & ISTS_GINTSTS) != 0;
}

// notifier n of voice v done (status DONE_SUCCESS), and the front-end interrupt
void Machine::apu_notify(uint32_t v, unsigned n)
{
    uint32_t at = apu_regs_[PAPU_FENADDR >> 2] + 16 * (2 + v * 4 + n) + 14;
    if (uint8_t *q = phys_ptr(at, 2)) {
        q[0] = 1;  // envelope state
        q[1] = 1;  // NV1BA0_NOTIFICATION_STATUS_DONE_SUCCESS
    }
    apu_regs_[PAPU_ISTS >> 2] |= ISTS_FEVINTSTS | ISTS_FENINTSTS;
    apu_update_irq();
}

// voice v stopped: clear its active bit and complete its buffer notifier (the SSL one for streams)
void Machine::apu_voice_off(uint32_t v)
{
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace) logf("[apu] voice %u off", v);
    uint32_t va = voice_addr(v);
    apu_wr32(va + V_PAR_STATE, apu_rd32(va + V_PAR_STATE) & ~STATE_ACTIVE);
    bool stream = (apu_rd32(va + V_FMT) >> 24) & 1;
    auto it = apu_voices_.find(v);
    apu_notify(v, stream && it != apu_voices_.end() ? it->second.ssl_index : 0);
}

// ---------------------------------------------------------------- voice lists
uint32_t Machine::voice_link(uint32_t v) { return apu_rd32(voice_addr(v) + V_PITCH_LINK) & 0xFFFF; }

void Machine::set_voice_link(uint32_t v, uint32_t next)
{
    uint32_t a = voice_addr(v) + V_PITCH_LINK;
    apu_wr32(a, (apu_rd32(a) & 0xFFFF0000u) | (next & 0xFFFF));
}

// take v out of whichever list holds it (a voice started again must not be in two places)
void Machine::voice_unlink(uint32_t v)
{
    for (uint32_t top : PAPU_TVL) {
        uint32_t &head = apu_regs_[top >> 2];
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

void Machine::voice_on(uint32_t arg)
{
    const uint32_t v = arg & 0xFFFF, va = voice_addr(v);
    const uint32_t av = apu_regs_[PAPU_FEAV >> 2], list = (av >> 16) & 3;
    voice_unlink(v);
    if (list) {  // push on the front of a list
        uint32_t &head = apu_regs_[PAPU_TVL[list - 1] >> 2];
        set_voice_link(v, head & 0xFFFF);
        head = (head & 0xFFFF0000u) | v;
    } else {  // after the antecedent voice
        uint32_t ante = av & 0xFFFF;
        set_voice_link(v, voice_link(ante));
        set_voice_link(ante, v);
    }
    apu_wr32(va + V_PAR_OFFSET, apu_rd32(va + V_PAR_OFFSET) & 0xFF000000u);  // CBO = 0
    ApuVoice &st = apu_voices_[v];
    // the SSLs given before VOICE_ON belong to this start (DirectSound sets SSL A, then starts the stream): only the
    // play position resets
    const ApuVoice keep = st;
    st = ApuVoice();
    for (int k = 0; k < 2; k++) st.ssl_base[k] = keep.ssl_base[k], st.ssl_count[k] = keep.ssl_count[k];
    apu_epoch_[v]++;  // the render side's decode cache for this voice is stale
    // envelope: the state the method gives, its counter preset
    uint32_t ea = (arg >> 28) & 0xF, count = 0;
    if (ea == ENV_DELAY) count = ((apu_rd32(va + V_ENV0) >> 12) & 0xFFF) * 16;
    else if (ea == ENV_HOLD) count = ((apu_rd32(va + V_ENVA) >> 12) & 0xFFF) * 16;
    apu_wr32(va + V_ECNT, (apu_rd32(va + V_ECNT) & 0xFFFF0000u) | (count & 0xFFFF));
    uint32_t s = apu_rd32(va + V_PAR_STATE) & ~(0xFFu << 24);
    apu_wr32(va + V_PAR_STATE, s | ea << 28 | ((arg >> 24) & 0xF) << 24 | STATE_ACTIVE);
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace) {
        uint32_t fmt = apu_rd32(va + V_FMT);
        logf("[apu] voice %u on (list %u): fmt %08x (%s%s%s container %u size %u spb %u) pitch %d BA %06x LBO %06x EBO %06x "
             "vbin %08x vol %08x %08x %08x env %u",
             v, list, fmt, (fmt >> 24) & 1 ? "stream " : "", (fmt >> 25) & 1 ? "loop " : "", (fmt >> 27) & 1 ? "stereo" : "mono",
             fmt >> 30, (fmt >> 28) & 3, ((fmt >> 16) & 31) + 1, (int16_t)(apu_rd32(va + V_PITCH_LINK) >> 16),
             apu_rd32(va + V_PSL_START) & 0xFFFFFF, apu_rd32(va + V_PSH_SAMPLE) & 0xFFFFFF, apu_rd32(va + V_PAR_NEXT) & 0xFFFFFF,
             apu_rd32(va + V_VBIN), apu_rd32(va + V_VOLA), apu_rd32(va + V_VOLB), apu_rd32(va + V_VOLC), ea);
    }
}

void Machine::voice_release(uint32_t v)
{
    uint32_t va = voice_addr(v), rate = apu_rd32(va + V_LFO_ENV) & 0xFFF;
    if (!rate) { apu_voice_off(v); return; }
    apu_wr32(va + V_ECNT, (apu_rd32(va + V_ECNT) & 0xFFFF0000u) | ((rate * 16) & 0xFFFF));
    apu_wr32(va + V_PAR_STATE, (apu_rd32(va + V_PAR_STATE) & 0x0FFFFFFFu) | (uint32_t)ENV_RELEASE << 28);
}

// ---------------------------------------------------------------- front end
void Machine::apu_method(uint32_t m, uint32_t arg)
{
    const uint32_t cv = apu_regs_[PAPU_FECV >> 2] & 0xFFFF, cva = voice_addr(cv);
    auto set_masked = [&](uint32_t off, uint32_t mask, uint32_t val) {
        apu_wr32(cva + off, (apu_rd32(cva + off) & ~mask) | (val & mask));
    };
    switch (m) {
    case PIO_SET_ANTECEDENT: apu_regs_[PAPU_FEAV >> 2] = arg; break;
    case PIO_VOICE_ON: voice_on(arg); break;
    case PIO_VOICE_OFF: apu_voice_off(arg & 0xFFFF); break;
    case PIO_VOICE_RELEASE: voice_release(arg & 0xFFFF); break;
    case PIO_VOICE_PAUSE: {
        uint32_t va = voice_addr(arg & 0xFFFF);
        apu_wr32(va + V_PAR_STATE, (apu_rd32(va + V_PAR_STATE) & ~STATE_PAUSED) | (arg & STATE_PAUSED));
        break;
    }
    case PIO_SET_CURRENT_VOICE: apu_regs_[PAPU_FECV >> 2] = arg; break;
    case 0x300: case 0x304: case 0x308: case 0x30C: case 0x310: case 0x314: case 0x318:  // VBIN, FMT, envelopes, MISC
        apu_wr32(cva + (m - 0x300), arg);
        break;
    case 0x31C: set_masked(0x1C, 0xFFFF, arg); break;  // HRTF target
    case 0x360: case 0x364: case 0x368: apu_wr32(cva + V_VOLA + (m - 0x360), arg); break;
    case 0x36C: apu_wr32(cva + V_LFO_ENV, arg); break;
    case 0x374: case 0x378: apu_wr32(cva + 0x74 + (m - 0x374), arg); break;  // filter coefficients
    case 0x37C: set_masked(V_PITCH_LINK, 0xFFFF0000u, arg); break;          // pitch
    case 0x3A0: apu_wr32(cva + V_PSL_START, arg); break;                     // buffer base
    case 0x3A4: apu_wr32(cva + V_PSH_SAMPLE, arg); break;                    // loop begin
    case 0x3D8: set_masked(V_PAR_OFFSET, 0xFFFFFF, arg); break;              // current offset
    case 0x3DC: set_masked(V_PAR_NEXT, 0xFFFFFF, arg); break;                // end offset
    case PIO_SSL_A: case PIO_SSL_B: {
        ApuVoice &st = apu_voices_[cv];
        int k = m == PIO_SSL_B;
        st.ssl_base[k] = arg >> 8;
        st.ssl_count[k] = (uint8_t)arg;
        break;
    }
    case PIO_SET_CURRENT_SSL: apu_ssl_page_ = arg; break;
    case PIO_INBUF_SGE: apu_sge_handle_ = arg; break;
    case PIO_INBUF_SGE_OFFSET: apu_wr32(apu_regs_[PAPU_VPSGEADDR >> 2] + apu_sge_handle_ * 8, arg & 0xFFFFF000u); break;
    default:
        if (m >= 0x600 && m < 0x800)  // SSL segment offset / length into the SSL table
            apu_wr32(apu_regs_[PAPU_VPSSLADDR >> 2] + apu_ssl_page_ * 8 + (m - 0x600), arg);
        break;
    }
}

uint32_t Machine::apu_read(uint32_t off, unsigned n)
{
    if (off == VP_BASE + PIO_FREE) return 0x80;  // the PIO queue is always empty
    if (off == PAPU_XGSCNT) return (uint32_t)(apu_frames_ * FRAME);  // samples
    if (!apu_seen_) { apu_seen_ = true; logf("[apu] voice processor: voices mixed to front left / right (no GP / EP DSP)"); }
    uint32_t w = apu_regs_[(off >> 2) & 0x1FFFF];
    return n == 4 ? w : (w >> (8 * (off & 3))) & (n == 2 ? 0xFFFFu : 0xFFu);
}

void Machine::apu_write(uint32_t off, unsigned n, uint32_t v)
{
    static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;
    if (trace && off >= VP_BASE && off < VP_BASE + 0x10000) logf("[apu] PIO %03x = %08x", off - VP_BASE, v);
    if (trace && off < VP_BASE && off != PAPU_FEMEMDATA) logf("[apu] reg %05x = %08x", off, v);
    if (off == PAPU_ISTS && n == 4) {  // write 1 to clear
        apu_regs_[PAPU_ISTS >> 2] &= ~v;
        apu_update_irq();
        return;
    }
    uint32_t &w = apu_regs_[(off >> 2) & 0x1FFFF];  // PIO methods land here too: their last argument (headrooms)
    if (n == 4) w = v;
    else {
        uint32_t sh = 8 * (off & 3), mask = (n == 2 ? 0xFFFFu : 0xFFu) << sh;
        w = (w & ~mask) | ((v << sh) & mask);
    }
    if (off >= VP_BASE && off < VP_BASE + 0x10000 && n == 4) apu_method(off - VP_BASE, v);
    if (off == PAPU_IEN || off == PAPU_FECTL) apu_update_irq();  // FECTL: the guest resumes a trapped front end
    if (off == PAPU_FEMEMDATA && n == 4) apu_wr32(apu_regs_[PAPU_FEMEMADDR >> 2], v);  // "magic write" (notify)
}

// ---------------------------------------------------------------- mixer
// the voice's sample layout, decoded once per frame (and again when a stream moves on to its next segment)
void Machine::voice_fetch_setup(uint32_t va, ApuVoice &st)
{
    ApuVoice::Fetch &f = st.f;
    const uint32_t fmt = apu_rd32(va + V_FMT);
    f.stream = (fmt >> 24) & 1;
    f.container = fmt >> 30, f.ssize = (fmt >> 28) & 3, f.spb = ((fmt >> 16) & 31) + 1;
    bool stereo = (fmt >> 27) & 1;
    f.ok = true, f.base = 0, f.phys = 0, f.len = 0;
    if (f.stream) {  // the current SSL segment: a physical address, its length and layout
        if (!st.ssl_count[st.ssl_index]) { f.ok = false; return; }
        uint32_t e = apu_regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8, ctl = apu_rd32(e + 4);
        f.len = ctl & 0xFFFF;
        if (!f.len) { f.ok = false; return; }
        f.phys = apu_rd32(e);
        f.container = (ctl >> 16) & 3, f.spb = ((ctl >> 18) & 31) + 1, stereo = (ctl >> 23) & 1;
        if (f.container == 2) f.ssize = 2;
    } else {
        f.base = apu_rd32(va + V_PSL_START) & 0xFFFFFF;  // byte offset through the SGE table
    }
    f.ch = stereo ? 2 : 1;
    f.sge = apu_regs_[PAPU_VPSGEADDR >> 2];
    f.page = ~0u, f.host = nullptr;
    f.ncap = 0, f.cap_base = nullptr;
}

// A1: copy the bytes voice_sample reads for sample indices n0..n1 of the job's fetch k (the same addressing as its
// byte_at) into the job; runs that overlap or touch the previous one are merged
void Machine::voice_capture(VoiceJob &j, uint8_t k, uint32_t n0, uint32_t n1)
{
    ApuVoice::Fetch &f = j.fetch[k];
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
    if ((!extend && f.ncap >= 4) || j.cap_used + n > VoiceJob::CAP_MAX || n > 0xFFFF) { apu_cap_full++; return; }
    uint8_t *d = j.cap + j.cap_used;
    uint32_t page = ~0u;
    const uint8_t *host = nullptr;
    for (uint32_t o = lo; o < hi; o++) {
        const uint32_t ad = f.stream ? f.phys + o : o, key = ad >> 12;
        if (key != page) page = key, host = phys_ptr(f.stream ? key << 12 : (apu_rd32(f.sge + key * 8) & 0xFFFFF000u), 4096);
        *d++ = host ? host[ad & 0xFFF] : 0;
    }
    if (extend) f.cap_len[f.ncap - 1] = (uint16_t)(f.cap_len[f.ncap - 1] + n);
    else f.cap_lo[f.ncap] = lo, f.cap_len[f.ncap] = (uint16_t)n, f.cap_off[f.ncap] = j.cap_used, f.ncap++;
    j.cap_used = (uint16_t)(j.cap_used + n);
    apu_cap_bytes += n;
}

// one sample frame (both channels) at index n; false past the end of the data
bool Machine::voice_sample(ApuVoice &st, uint32_t n, float out[2])
{
    out[0] = out[1] = 0;
    ApuVoice::Fetch &f = st.f;
    if (!f.ok || (f.stream && n >= f.len)) return false;
    const uint32_t container = f.container, ssize = f.ssize, spb = f.spb, ch = f.ch, base = f.base, phys_page = f.phys;
    auto byte_at = [&](uint32_t off) -> uint32_t {  // one 4 KB page cached (SGE pages, or the stream's memory)
        if (f.cap_base) {  // A1: the bytes as they were when the walk ran
            for (unsigned r = 0; r < f.ncap; r++)
                if (off - f.cap_lo[r] < f.cap_len[r]) return f.cap_base[f.cap_off[r] + (off - f.cap_lo[r])];
            apu_cap_miss++;
        }
        uint32_t a = f.stream ? f.phys + off : off, key = a >> 12;
        if (key != f.page) {
            f.page = key;
            f.host = phys_ptr(f.stream ? key << 12 : (apu_rd32(f.sge + key * 8) & 0xFFFFF000u), 4096);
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
float Machine::voice_envelope(uint32_t v, uint32_t va)
{
    const uint8_t *vbp = voice_fast ? phys_ptr(va, PAVS_SIZE) : nullptr;  // G4: as voice_advance
    auto rd = [&](uint32_t off) -> uint32_t {
        if (vbp) return vbp[off] | vbp[off + 1] << 8 | vbp[off + 2] << 16 | (uint32_t)vbp[off + 3] << 24;
        return apu_rd32(va + off);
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
    apu_wr32(va + V_PAR_STATE, (state & 0x0FFFFFFFu) | env << 28);
    apu_wr32(va + V_ECNT, (ecnt & 0xFFFF0000u) | (count & 0xFFFF));
    apu_wr32(va + V_PAR_OFFSET, (poff & 0x00FFFFFFu) | level << 24);
    if (env == ENV_FORCE_RELEASE) { apu_voice_off(v); return 0.0f; }
    return value;
}

void Machine::voice_mix(uint32_t v, float mix[NBINS][FRAME], float out[FRAME][2])
{
    const uint32_t va = voice_addr(v), fmt = apu_rd32(va + V_FMT);
    ApuVoice &st = apu_voices_[v];
    const float ea = voice_envelope(v, va);
    if (!(apu_rd32(va + V_PAR_STATE) & STATE_ACTIVE)) return;  // the envelope ended it
    float s[FRAME][2] = {};
    bool ended = false;
    if ((fmt >> 21) & 1) {  // multipass: the input is a mixbin the earlier lists filled
        unsigned bin = (fmt >> 16) & 31;
        apu_mp_seen_ |= 1u << bin;
        for (unsigned i = 0; i < FRAME; i++) s[i][0] = s[i][1] = mix[bin][i];
        if ((fmt >> 26) & 1) memset(mix[bin], 0, sizeof mix[bin]);
    } else {
        const bool stream = (fmt >> 24) & 1, loop = !stream && ((fmt >> 25) & 1);
        const int16_t pitch = (int16_t)(apu_rd32(va + V_PITCH_LINK) >> 16);
        const double step = exp2(pitch / 4096.0);
        uint32_t cbo = apu_rd32(va + V_PAR_OFFSET) & 0xFFFFFF;
        auto end_of = [&]() -> uint32_t {  // last sample index of the current buffer / SSL segment
            if (!stream) return apu_rd32(va + V_PAR_NEXT) & 0xFFFFFF;
            uint32_t e = apu_regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
            uint32_t len = apu_rd32(e + 4) & 0xFFFF;
            return len ? len - 1 : 0;
        };
        voice_fetch_setup(va, st);
        if (stream && !st.ssl_count[st.ssl_index]) {
            // the current SSL is empty: the stream has ended. A persistent one stays on and keeps reporting that SSL
            // done (as xemu), so DirectSound refills it: Halo refills only on that notifier (silent without it)
            st.ssl_seg = 0;
            if ((fmt >> 23) & 1) {
                // every 32 frames (21 ms), not every frame: the APU interrupt is level-triggered and Halo keeps idle
                // streams empty, so DirectSound's ISR ran ~1500 times a second (1.4 s of every 5 on the console)
                if ((apu_frames_ & 31) == 0) apu_notify(v, st.ssl_index);
                apu_wr32(va + V_PAR_OFFSET, apu_rd32(va + V_PAR_OFFSET) & 0xFF000000u);
                return;
            }
            ended = true;
        }
        uint32_t ebo = end_of();
        const uint32_t lbo = apu_rd32(va + V_PSH_SAMPLE) & 0xFFFFFF;
        for (unsigned i = 0; i < FRAME && !ended; i++) {
            float a[2], b[2];
            if (!voice_sample(st, cbo, a)) {
                if (stream && (apu_rd32(va + V_FMT) >> 23) & 1) break;  // persistent stream: silence until fed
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
                    apu_notify(v, st.ssl_index);
                    st.ssl_count[st.ssl_index] = 0;
                    st.ssl_index ^= 1;
                    st.ssl_seg = 0;
                }
                voice_fetch_setup(va, st);
                ebo = end_of();
            }
        }
        apu_wr32(va + V_PAR_OFFSET, (apu_rd32(va + V_PAR_OFFSET) & 0xFF000000u) | (cbo & 0xFFFFFF));
    }
    // volumes into the mixbins
    const uint32_t vbin = apu_rd32(va + V_VBIN), vola = apu_rd32(va + V_VOLA), volb = apu_rd32(va + V_VOLB),
                   volc = apu_rd32(va + V_VOLC);
    unsigned bins[8] = {vbin & 31, (vbin >> 5) & 31, (vbin >> 10) & 31, (vbin >> 16) & 31, (vbin >> 21) & 31,
                        (vbin >> 26) & 31, fmt & 31, (fmt >> 5) & 31};
    const uint32_t vols[8] = {(vola >> 4) & 0xFFF, vola >> 20, (volb >> 4) & 0xFFF, volb >> 20, (volc >> 4) & 0xFFF, volc >> 20,
                              (volc & 0xF) << 8 | (volb & 0xF) << 4 | (vola & 0xF),
                              ((volc >> 16) & 0xF) << 8 | ((volb >> 16) & 0xF) << 4 | ((vola >> 16) & 0xF)};
    const bool hrtf = v < 64;  // 3D voices: bins 0..3 from the HRTF submixes
    const uint32_t hsub = apu_regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2];
    if (hrtf)
        for (int b = 0; b < 4; b++) bins[b] = (hsub >> (8 * b)) & 31;
    const bool stereo = (fmt >> 27) & 1;
    float gain[8] = {};
    for (int b = 0; b < 8; b++) {
        uint32_t hr = hrtf && b < 4 ? apu_regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2] & 7
                                    : apu_regs_[(VP_BASE + PIO_SUBMIX_HEADROOM + 4 * bins[b]) >> 2] & 7;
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
        if (gain[b] == 0.0f || (apu_mp_bins_ & (1u << bins[b]))) continue;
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
        uint32_t ebo = apu_rd32(va + V_PAR_NEXT) & 0xFFFFFF;
        if (!((fmt >> 24) & 1)) apu_wr32(va + V_PAR_OFFSET, (apu_rd32(va + V_PAR_OFFSET) & 0xFF000000u) | ebo);
        apu_voice_off(v);
    }
}

// voice_mix's guest-visible half: the envelope, the position walk, notifications, V_PAR_OFFSET, voice off, in the same
// order with the same values; what the samples need goes into j (voice_render does the rest). "voice_sample fails"
// depends only on the fetch setup (f.ok, a stream's segment length), so the walk needs no sample data.
void Machine::voice_advance(uint32_t v, VoiceJob &j)
{
    j.v = v;
    j.kind = 0;
    j.nsamp = 0;
    j.nfetch = 0;
    j.mp_bins = apu_mp_bins_;
    const uint32_t va = voice_addr(v);
    // G4: the voice block mapped once (reads through it see every write, as apu_rd32 does)
    const uint8_t *vbp = voice_fast ? phys_ptr(va, PAVS_SIZE) : nullptr;
    auto rd = [&](uint32_t off) -> uint32_t {
        if (vbp) return vbp[off] | vbp[off + 1] << 8 | vbp[off + 2] << 16 | (uint32_t)vbp[off + 3] << 24;
        return apu_rd32(va + off);
    };
    const uint32_t fmt = rd(V_FMT);
    ApuVoice &st = apu_voices_[v];
    const float ea = voice_envelope(v, va);
    if (!(rd(V_PAR_STATE) & STATE_ACTIVE)) return;  // the envelope ended it
    bool ended = false;
    auto valid = [](const ApuVoice::Fetch &f, uint32_t n) { return f.ok && !(f.stream && n >= f.len); };
    if ((fmt >> 21) & 1) {  // multipass
        const unsigned bin = (fmt >> 16) & 31;
        apu_mp_seen_ |= 1u << bin;
        j.kind = 2, j.mp_bin = (uint8_t)bin, j.mp_clear = (fmt >> 26) & 1;
    } else {
        const bool stream = (fmt >> 24) & 1, loop = !stream && ((fmt >> 25) & 1);
        const int16_t pitch = (int16_t)(rd(V_PITCH_LINK) >> 16);
        double step;
        if (voice_fast && st.step_pitch == pitch) step = st.step_val;  // G4: the same value as last frame's exp2
        else step = exp2(pitch / 4096.0), st.step_pitch = pitch, st.step_val = step;
        uint32_t cbo = rd(V_PAR_OFFSET) & 0xFFFFFF;
        auto end_of = [&]() -> uint32_t {
            if (!stream) return rd(V_PAR_NEXT) & 0xFFFFFF;
            uint32_t e = apu_regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
            uint32_t len = apu_rd32(e + 4) & 0xFFFF;
            return len ? len - 1 : 0;
        };
        voice_fetch_setup(va, st);
        if (stream && !st.ssl_count[st.ssl_index]) {
            st.ssl_seg = 0;
            if ((fmt >> 23) & 1) {
                if ((apu_frames_ & 31) == 0) apu_notify(v, st.ssl_index);
                apu_wr32(va + V_PAR_OFFSET, rd(V_PAR_OFFSET) & 0xFF000000u);
                return;
            }
            ended = true;
        }
        j.kind = 1;
        j.epoch = apu_epoch_[v];
        j.fetch[0] = st.f, j.nfetch = 1;
        uint8_t reset_next = 0;
        uint32_t ebo = end_of();
        const uint32_t lbo = rd(V_PSH_SAMPLE) & 0xFFFFFF;
        // G4: the resampling position in a register through the loop (in memory it stalled every sample on its own
        // store: a load-hit-store); novoicefast keeps writing it through
        double frac = st.frac;
        bool wrapped = false;  // A1: the K1 walk passed the loop point
        j.gen = j.gen_loop = false;
        {  // K data: which voice frames take the E1 fast path, and why the others do not (counted in order)
            const double rch = (double)cbo + step * FRAME + 3.0;
            const int why = !(voice_fast && voice_fast2) ? 1 : !st.f.ok ? 2 : !(step < 4096.0) ? 3 : !(rch < (double)ebo) ? (loop ? 4 : 5)
                          : (st.f.stream && !(rch < (double)st.f.len)) ? 6 : 0;
            apu_gen_why[why]++;
        }
        if (voice_fast && voice_fast2 && st.f.ok) {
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
            } else if (voice_loopfast && loop && step < 4096.0) {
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
            if (!voice_fast) st.frac = frac;
            while (frac >= 1.0 && !ended) {
                frac -= 1.0;
                if (!voice_fast) st.frac = frac;
                if (cbo < ebo) { cbo++; continue; }
                if (loop) { cbo = lbo; continue; }
                if (!stream) { ended = true; break; }
                cbo = 0;
                st.adpcm_valid = false;
                apu_epoch_[v]++, reset_next = 1;
                if (++st.ssl_seg >= st.ssl_count[st.ssl_index]) {
                    apu_notify(v, st.ssl_index);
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
        if (apu_capture && j.nsamp) {  // A1: the bytes the samples read, now (the render may run frames later)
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
            apu_cap_jobs++;
        }
        apu_wr32(va + V_PAR_OFFSET, (rd(V_PAR_OFFSET) & 0xFF000000u) | (cbo & 0xFFFFFF));
    }
    // volumes into the mixbins: the registers as they are now
    const uint32_t vbin = rd(V_VBIN), vola = rd(V_VOLA), volb = rd(V_VOLB),
                   volc = rd(V_VOLC);
    unsigned bins[8] = {vbin & 31, (vbin >> 5) & 31, (vbin >> 10) & 31, (vbin >> 16) & 31, (vbin >> 21) & 31,
                        (vbin >> 26) & 31, fmt & 31, (fmt >> 5) & 31};
    const uint32_t vols[8] = {(vola >> 4) & 0xFFF, vola >> 20, (volb >> 4) & 0xFFF, volb >> 20, (volc >> 4) & 0xFFF, volc >> 20,
                              (volc & 0xF) << 8 | (volb & 0xF) << 4 | (vola & 0xF),
                              ((volc >> 16) & 0xF) << 8 | ((volb >> 16) & 0xF) << 4 | ((vola >> 16) & 0xF)};
    const bool hrtf = v < 64;
    const uint32_t hsub = apu_regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2];
    if (hrtf)
        for (int b = 0; b < 4; b++) bins[b] = (hsub >> (8 * b)) & 31;
    j.stereo = (fmt >> 27) & 1;
    for (int b = 0; b < 8; b++) {
        uint32_t hr = hrtf && b < 4 ? apu_regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2] & 7
                                    : apu_regs_[(VP_BASE + PIO_SUBMIX_HEADROOM + 4 * bins[b]) >> 2] & 7;
        j.bins[b] = bins[b];
        j.gain[b] = ea * attenuate(vols[b]) / (float)(1u << hr);
    }
    if (ended) {
        uint32_t ebo = rd(V_PAR_NEXT) & 0xFFFFFF;
        if (!((fmt >> 24) & 1)) apu_wr32(va + V_PAR_OFFSET, (rd(V_PAR_OFFSET) & 0xFF000000u) | ebo);
        apu_voice_off(v);
    }
}

// voice_mix's sample half from a job: decode, interpolation, mixbins, the stereo fold (the same arithmetic)
void Machine::voice_render(const VoiceJob &j, float mix[NBINS][FRAME], float out[FRAME][2])
{
    float s[FRAME][2] = {};
    if (j.kind == 2) {
        for (unsigned i = 0; i < FRAME; i++) s[i][0] = s[i][1] = mix[j.mp_bin][i];
        if (j.mp_clear) memset(mix[j.mp_bin], 0, sizeof mix[j.mp_bin]);
    } else if (j.kind == 1) {
        RenderVoice &rv = apu_render_[j.v];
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

void Machine::apu_frame()
{
    static float mix[NBINS][FRAME], out[FRAME][2];
    // the mix buffers are used here only without the split, as the split's fallback, or by the trace (render on core 0:
    // nothing to clear, ~4 KB 1500 times a second); job storage is reused without zeroing (voice_advance writes every
    // field voice_render reads)
    const bool clear_now = !apu_split || mix_trace;
    if (clear_now) memset(mix, 0, sizeof mix), memset(out, 0, sizeof out);
    apu_mp_seen_ = 0;
    apu_frames++;
    size_t njobs = 0;
    for (uint32_t top : PAPU_TVL) {
        uint32_t &head = apu_regs_[top >> 2];
        uint32_t prev = 0xFFFF, cur = head & 0xFFFF;
        for (int guard = 0; cur != 0xFFFF && guard < 256; guard++) {
            const uint32_t next = voice_link(cur), state = apu_rd32(voice_addr(cur) + V_PAR_STATE);
            if (!(state & STATE_ACTIVE)) {
                if (apu_regs_[PAPU_FETFORCE1 >> 2] & FETFORCE1_SE2FE_IDLE_VOICE) {
                    // the setup engine reports the idle voice to the front end, which traps; DirectSound's interrupt
                    // handler takes it out of the list (and finishes its release bookkeeping: Halo waits on that)
                    uint32_t &fectl = apu_regs_[PAPU_FECTL >> 2];
                    if ((fectl & FECTL_FEMETHMODE) != FECTL_FEMETHMODE_TRAPPED) {
                        apu_regs_[PAPU_FEDECMETH >> 2] = SE2FE_IDLE_VOICE;
                        apu_regs_[PAPU_FEDECPARAM >> 2] = cur;
                        fectl = (fectl & ~(FECTL_FEMETHMODE | FECTL_FETRAPREASON)) | FECTL_FEMETHMODE_TRAPPED | FECTL_FETRAPREASON_REQUESTED;
                        apu_update_irq();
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
                if (apu_split) {  // the guest-visible half now, the samples after the walk (voice_render, same order)
                    if (njobs == apu_jobs_.size()) apu_jobs_.emplace_back();
                    voice_advance(cur, apu_jobs_[njobs++]);
                    apu_voices++;
                } else {
                    voice_mix(cur, mix, out);
                }
            }
            prev = cur;
            cur = next;
        }
    }
    bool handed = false;
    if (apu_split) {
        apu_jobs_.resize(njobs);  // shrinking keeps the storage (no zeroing)
        if (apu_handoff && apu_handoff(apu_jobs_)) handed = true;  // rendered on the host thread (core 0)
        else {
            if (!clear_now) memset(mix, 0, sizeof mix), memset(out, 0, sizeof out);
            for (const VoiceJob &j : apu_jobs_) voice_render(j, mix, out);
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
                const ApuVoice &st = apu_voices_[kv.first];
                const uint32_t vfmt = apu_rd32(voice_addr(kv.first) + V_FMT);
                if ((vfmt >> 24) & 1) {
                    const uint32_t e = apu_regs_[PAPU_VPSSLADDR >> 2] + (st.ssl_base[st.ssl_index] + st.ssl_seg) * 8;
                    logf("[apu]   stream fmt %08x ssl %u seg %u count %u/%u base %x/%x entry %08x %08x ok %d len %u", vfmt,
                         st.ssl_index, st.ssl_seg, st.ssl_count[0], st.ssl_count[1], st.ssl_base[0], st.ssl_base[1], apu_rd32(e),
                         apu_rd32(e + 4), st.f.ok, st.f.len);
                }
            }
            logf("[apu] mix: bins 0 / 1 peak %.3g, HRTF submixes %08x headroom %x", mix_peak_,
                 apu_regs_[(VP_BASE + PIO_HRTF_SUBMIXES) >> 2], apu_regs_[(VP_BASE + PIO_HRTF_HEADROOM) >> 2]);
            mix_trace_.clear(), mix_frames_ = 0, mix_peak_ = 0;
        }
    }
    apu_mp_bins_ = apu_mp_seen_;
    if (!handed) apu_output(out, apu_keep_output ? &apu_out : nullptr);
    apu_frames_++;
}

// one frame of jobs on the render thread: the same work apu_frame does after the walk
void Machine::apu_render_frame(const std::vector<VoiceJob> &jobs, std::vector<int16_t> *dst)
{
    float mix[NBINS][FRAME], out[FRAME][2];
    memset(mix, 0, sizeof mix);
    memset(out, 0, sizeof out);
    for (const VoiceJob &j : jobs) voice_render(j, mix, out);
    apu_output(out, dst);
}

// the folded stereo mix -> 16-bit stereo (output, hash, counters)
void Machine::apu_output(const float out[FRAME][2], std::vector<int16_t> *dst)
{
    for (unsigned i = 0; i < FRAME; i++)
        for (int c = 0; c < 2; c++) {
            float x = out[i][c] * 32768.0f;
            int16_t s = (int16_t)(x > 32767.0f ? 32767 : x < -32768.0f ? -32768 : (int)lrintf(x));
            if (dst) dst->push_back(s);
            if (apu_words < apu_hash_limit) {
                apu_hash = (apu_hash ^ (uint8_t)s) * 16777619u;
                apu_hash = (apu_hash ^ (uint8_t)((uint16_t)s >> 8)) * 16777619u;
            }
            apu_words++;
            if (s) apu_nonzero++;
        }
}

// frames due by virtual time now; the voice processor runs while the setup engine counts (SECTL XCNTMODE)
void Machine::apu_tick(uint64_t now)
{
    // the GP DSP is not emulated: DirectSound's command mailbox in GP scratch page 0 (+0x800: args, +0x810: 2 = go) is
    // acknowledged at once (the DSP program clears it, also at boot). Halo waits on it at boot; effects
    // stay silent.
    if (const uint32_t sge = apu_regs_[PAPU_GPSADDR >> 2]) {
        static bool dumped;
        static const bool trace = getenv("OLIVE_TRACE_APU") != nullptr;  // once: getenv per tick was ~1 % of core 1
        if (!dumped && trace) {
            dumped = true;
            for (int e = 0; e < 8; e++) logf("[apu] GP scratch SGE %d: %08x %08x", e, apu_rd32(sge + 8 * e), apu_rd32(sge + 8 * e + 4));
        }
        const uint32_t page0 = apu_rd32(sge) & ~0xFFFu;
        if (page0 && apu_rd32(page0 + 0x810) != 0) {  // any command (and the boot state the DSP program clears)
            apu_wr32(page0 + 0x810, 0);
            if (!gp_ack_logged_) gp_ack_logged_ = true, logf("[apu] GP mailbox at %08x acknowledged (no GP DSP)", page0 + 0x800);
        }
    }
    static_assert(FRAME == 32, "apu_due_ is 48000 / FRAME / 10^7 reduced: 3 / 20000");
    const uint64_t due = apu_due_.at(now - boot_time);
    if (!(apu_regs_[PAPU_SECTL >> 2] & 0x18) || due <= apu_frames_ || due - apu_frames_ > 1500) {
        if (due > apu_frames_) apu_frames_ = due;  // stopped, or too far behind (a state from before, a long stall)
        return;
    }
    while (apu_frames_ < due) apu_frame();
}

}  // namespace olive
