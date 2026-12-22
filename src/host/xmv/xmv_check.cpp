// X2a, WMV2 check (xmv_check.h). Diagnostics only: host builds with FFmpeg (tests/xmv/qemu.sh); the Wii U app builds
// the stub.
#include "host/xmv/xmv_check.h"

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

#ifdef OLIVE_FFMPEG
extern "C" {
#include <libavcodec/avcodec.h>
}
#endif

namespace olive::xmvchk {

namespace {
Stats g_st;
std::deque<std::string> g_lines;
[[maybe_unused]] [[maybe_unused]] void line(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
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

void compare(const uint8_t *ref, int ref_pitch, const uint8_t *got, int got_pitch, int w, int h, uint64_t &rows, unsigned &maxd)
{
    rows = 0, maxd = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t *a = ref + (std::ptrdiff_t)y * ref_pitch, *b = got + (std::ptrdiff_t)y * got_pitch;
        if (!memcmp(a, b, (size_t)w)) continue;
        rows++;
        for (int x = 0; x < w; x++) {
            const unsigned d = a[x] > b[x] ? a[x] - b[x] : b[x] - a[x];
            if (d > maxd) maxd = d;
        }
    }
}
uint32_t wmv2_extradata(uint32_t e)  // as FFmpeg's xmv demuxer (xmv_read_extradata)
{
    return (e & 1) << 15 | ((e >> 1) & 1) << 14 | ((e >> 2) & 1) << 13 | ((e >> 3) & 1) << 12 | ((e >> 4) & 1) << 11 | ((e >> 5) & 1) << 10 |
           ((e >> 6) & 7) << 7;
}
void stats(Stats &s) { s = g_st; }
bool next_line(std::string &l)
{
    if (g_lines.empty()) return false;
    l = g_lines.front();
    g_lines.pop_front();
    return true;
}

#ifdef OLIVE_FFMPEG
namespace {
AVCodecContext *g_cc;
AVFrame *g_fr;
AVPacket *g_pk;
uint32_t g_ext = ~0u;
int g_w, g_h;
bool open_decoder(const Frame &f)
{
    if (g_cc) avcodec_free_context(&g_cc);
    const AVCodec *c = avcodec_find_decoder(AV_CODEC_ID_WMV2);
    if (!c || !(g_cc = avcodec_alloc_context3(c))) return false;
    g_cc->width = f.w, g_cc->height = f.h;
    g_cc->extradata = (uint8_t *)av_mallocz(4 + AV_INPUT_BUFFER_PADDING_SIZE);
    g_cc->extradata_size = 4;
    const uint32_t x = wmv2_extradata(f.ext);
    g_cc->extradata[0] = (uint8_t)(x >> 24), g_cc->extradata[1] = (uint8_t)(x >> 16), g_cc->extradata[2] = (uint8_t)(x >> 8), g_cc->extradata[3] = (uint8_t)x;
    g_cc->flags |= AV_CODEC_FLAG_LOW_DELAY;
    if (avcodec_open2(g_cc, c, nullptr) < 0) return avcodec_free_context(&g_cc), false;
    if (!g_fr) g_fr = av_frame_alloc(), g_pk = av_packet_alloc();
    g_ext = f.ext, g_w = f.w, g_h = f.h;
    line("XMVCHECK open %dx%d flags %03x (extradata %08x)", f.w, f.h, f.ext, x);
    return true;
}
}  // namespace
bool available() { return true; }
void frame(const Frame &f)
{
    if (!f.data || !f.size || f.size > (8u << 20) || f.w <= 0 || f.h <= 0 || f.w > 4096 || f.h > 4096) return;
    if ((!g_cc || f.ext != g_ext || f.w != g_w || f.h != g_h) && !open_decoder(f)) {
        g_st.errors++;
        return;
    }
    if (av_new_packet(g_pk, (int)f.size) < 0) return;
    for (uint32_t i = 0; i + 4 <= f.size; i += 4) {  // the guest's little-endian words, big-endian for wmv2 (as xmv.c)
        g_pk->data[i] = f.data[i + 3], g_pk->data[i + 1] = f.data[i + 2], g_pk->data[i + 2] = f.data[i + 1], g_pk->data[i + 3] = f.data[i];
    }
    const uint64_t n = ++g_st.frames;
    int r = avcodec_send_packet(g_cc, g_pk);
    av_packet_unref(g_pk);
    if (r >= 0) r = avcodec_receive_frame(g_cc, g_fr);
    if (r < 0) {
        g_st.errors++;
        if (g_st.errors <= 10) line("XMVCHECK frame %llu: FFmpeg error %d", (unsigned long long)n, r);
        return;
    }
    uint64_t rows[2][3];
    unsigned maxd[2][3];
    for (int s = 0; s < 2; s++)
        for (int p = 0; p < 3; p++) {
            const int pw = p ? f.w / 2 : f.w, ph = p ? f.h / 2 : f.h;
            rows[s][p] = ~0ull, maxd[s][p] = 255;
            if (f.plane[s][p]) compare(g_fr->data[p], g_fr->linesize[p], f.plane[s][p], p ? f.uvpitch : f.ypitch, pw, ph, rows[s][p], maxd[s][p]);
        }
    const int best = rows[1][0] + rows[1][1] + rows[1][2] < rows[0][0] + rows[0][1] + rows[0][2] ? 1 : 0;
    g_st.set_hits[best]++;
    const uint64_t bad_rows = rows[best][0] + rows[best][1] + rows[best][2];
    unsigned md = 0;
    for (int p = 0; p < 3; p++) g_st.rows_bad[p] += rows[best][p], md = maxd[best][p] > md ? maxd[best][p] : md;
    if (md > g_st.max_diff) g_st.max_diff = md;
    if (bad_rows) {
        g_st.bad++;
        if (g_st.bad <= 20)
            line("XMVCHECK frame %llu (%s, set %d): rows differ Y %llu U %llu V %llu, max %u", (unsigned long long)n,
                 g_fr->pict_type == AV_PICTURE_TYPE_I ? "I" : "P", best, (unsigned long long)rows[best][0], (unsigned long long)rows[best][1],
                 (unsigned long long)rows[best][2], md);
    }
}
#else
bool available() { return false; }
void frame(const Frame &) {}
#endif

}  // namespace olive::xmvchk
