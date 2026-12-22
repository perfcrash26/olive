// X2b, native XMV video (xmv_native.h). FFmpeg's wmv2 when built with it (OLIVE_FFMPEG); else the stub refuses.
#include "host/xmv/xmv_native.h"
#include "host/xmv/xmv_check.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <vector>

#ifdef OLIVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
}
#endif

namespace olive::xmvnat {

namespace {
Stats g_st;
std::deque<std::string> g_lines;
uint64_t (*g_clock)() = nullptr;
[[maybe_unused]] void line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void line(const char *fmt, ...)
{
    if (g_lines.size() > 200) return;
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    g_lines.push_back(b);
}
}  // namespace

bool key_frame(const uint8_t *d, uint32_t size) { return size >= 4 && !(d[3] & 0x80); }
uint32_t plane_sum(const x86::hle::XmvFrame &f, bool ref)
{
    uint32_t h = 2166136261u;
    for (int p = 0; p < 3; p++) {
        const uint8_t *b = ref ? f.ref[p] : f.plane[p];
        if (!b) return 0;
        for (uint32_t i = 0; i + 4 <= f.plane_len[p]; i += 252) h = (h ^ (uint32_t)(b[i] | b[i + 1] << 8 | b[i + 2] << 16 | (uint32_t)b[i + 3] << 24)) * 16777619u;
    }
    return h;
}
void set_clock(uint64_t (*us)()) { g_clock = us; }
void stats(Stats &s) { s = g_st; }
bool next_line(std::string &l)
{
    if (g_lines.empty()) return false;
    l = g_lines.front();
    g_lines.pop_front();
    return true;
}
int decode(x86::Cpu &, const x86::hle::XmvFrame &f, uint32_t budget, uint32_t &charge)
{
    if (!frame(f)) return 0;
    charge = budget < x86::hle::XMV_DECODE_CHARGE ? budget : x86::hle::XMV_DECODE_CHARGE;
    return 1;
}

#ifdef OLIVE_FFMPEG
namespace {
struct Stream {  // one decoder context's (the guest's context address)
    uint32_t ctx = 0, ext = ~0u;
    int w = 0, h = 0;
    AVCodecContext *cc = nullptr;
    bool synced = false;  // the last frame written here is the reference the guest shows
    uint32_t last = 0;    // plane_sum of that frame
};
std::vector<Stream> g_streams;
AVFrame *g_fr;
AVPacket *g_pk;
bool open(Stream &s, const x86::hle::XmvFrame &f)
{
    if (s.cc) avcodec_free_context(&s.cc);
    s.synced = false, s.ext = f.ext, s.w = f.w, s.h = f.h;
    const AVCodec *c = avcodec_find_decoder(AV_CODEC_ID_WMV2);
    if (!c || !(s.cc = avcodec_alloc_context3(c))) return false;
    s.cc->width = f.w, s.cc->height = f.h;
    s.cc->extradata = (uint8_t *)av_mallocz(4 + AV_INPUT_BUFFER_PADDING_SIZE);
    s.cc->extradata_size = 4;
    const uint32_t x = olive::xmvchk::wmv2_extradata(f.ext);
    s.cc->extradata[0] = (uint8_t)(x >> 24), s.cc->extradata[1] = (uint8_t)(x >> 16), s.cc->extradata[2] = (uint8_t)(x >> 8), s.cc->extradata[3] = (uint8_t)x;
    s.cc->flags |= AV_CODEC_FLAG_LOW_DELAY;
    if (avcodec_open2(s.cc, c, nullptr) < 0) return avcodec_free_context(&s.cc), false;
    if (!g_fr) g_fr = av_frame_alloc(), g_pk = av_packet_alloc();
    g_st.opens++;
    line("XMVNATIVE open context %08x %dx%d flags %03x (extradata %08x)", f.ctx, f.w, f.h, f.ext, x);
    return g_fr && g_pk;
}
void copy_ref(const x86::hle::XmvFrame &f)
{
    for (int p = 0; p < 3; p++) memmove(f.plane[p], f.ref[p], f.plane_len[p]);
}
}  // namespace
bool available() { return avcodec_find_decoder(AV_CODEC_ID_WMV2) != nullptr; }
void reset()
{
    for (Stream &s : g_streams)
        if (s.cc) avcodec_free_context(&s.cc);
    g_streams.clear();
}
int frame(const x86::hle::XmvFrame &f)
{
    if (!f.data || !f.size || f.size > (8u << 20) || f.w <= 0 || f.h <= 0 || f.w > 4096 || f.h > 4096 || f.w > f.ypitch || f.w / 2 > f.uvpitch)
        return 0;
    Stream *s = nullptr;
    for (Stream &x : g_streams)
        if (x.ctx == f.ctx) s = &x;
    if (!s) {
        if (g_streams.size() >= 8) reset();
        g_streams.push_back(Stream{});
        s = &g_streams.back();
        s->ctx = f.ctx;
    }
    if ((!s->cc || f.ext != s->ext || f.w != s->w || f.h != s->h) && !open(*s, f)) {
        g_st.errors++, g_st.refused++;
        return 0;
    }
    const bool key = key_frame(f.data, f.size);
    if (s->synced && plane_sum(f, true) != s->last) s->synced = false, g_st.breaks++;
    if (!key && !s->synced) {  // no reference: the picture holds (the shown set), the guest's decode stays unused
        copy_ref(f);
        g_st.held++;
        s->last = plane_sum(f, false);
        return 1;
    }
    const uint64_t t0 = g_clock ? g_clock() : 0;
    if (av_new_packet(g_pk, (int)f.size) < 0) return copy_ref(f), g_st.errors++, g_st.held++, 1;
    for (uint32_t i = 0; i + 4 <= f.size; i += 4)  // the guest's little-endian words, big-endian for wmv2 (as xmv.c)
        g_pk->data[i] = f.data[i + 3], g_pk->data[i + 1] = f.data[i + 2], g_pk->data[i + 2] = f.data[i + 1], g_pk->data[i + 3] = f.data[i];
    int r = avcodec_send_packet(s->cc, g_pk);
    av_packet_unref(g_pk);
    if (r >= 0) r = avcodec_receive_frame(s->cc, g_fr);
    if (r == AVERROR(EAGAIN)) {  // no picture (a skipped frame): the shown set, as the guest's decode copies it
        copy_ref(f);
        g_st.skips++;
    } else if (r < 0 || g_fr->width != f.w || g_fr->height != f.h || g_fr->format != AV_PIX_FMT_YUV420P) {
        // FFmpeg's state is unknown: the picture holds until the next key frame
        if (g_st.errors++ < 10) line("XMVNATIVE context %08x: FFmpeg error %d (%dx%d format %d)", f.ctx, r, g_fr->width, g_fr->height, g_fr->format);
        copy_ref(f);
        s->synced = false;
        s->last = plane_sum(f, false);
        g_st.held++;
        return 1;
    } else {
        for (int p = 0; p < 3; p++) {
            const int pw = p ? f.w / 2 : f.w, ph = p ? f.h / 2 : f.h, pitch = p ? f.uvpitch : f.ypitch;
            for (int y = 0; y < ph; y++) memcpy(f.plane[p] + (size_t)y * pitch, g_fr->data[p] + (size_t)y * g_fr->linesize[p], (size_t)pw);
        }
        g_st.frames++;
    }
    s->synced = true;
    s->last = plane_sum(f, false);
    if (g_clock) g_st.us += g_clock() - t0;
    return 1;
}
#else
bool available() { return false; }
void reset() {}
int frame(const x86::hle::XmvFrame &) { return 0; }
#endif

}  // namespace olive::xmvnat
