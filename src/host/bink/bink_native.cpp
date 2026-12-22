// Native Bink video: FFmpeg's `bink` decoder on a host thread, the guest's YUV tables for the pixels (bink_native.h)
#include "host/bink/bink_native.h"
#include "common/log.h"
#include "common/fastcopy.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <vector>

#ifdef OLIVE_FFMPEG
#include <condition_variable>
#include <fcntl.h>
#include <memory>
#include <unistd.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
}
#ifdef __WIIU__
#include <coreinit/thread.h>
#include <malloc.h>
#else
#include <thread>
#endif
#endif

namespace olive::bink {
namespace {
Config g_cfg;
Stats g_st;
std::mutex g_log_mx;
std::deque<std::string> g_lines;
[[maybe_unused]] __attribute__((format(printf, 1, 2))) void line(const char *fmt, ...)
{
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(g_log_mx);
    if (g_lines.size() < 256) g_lines.emplace_back(b);
}
[[maybe_unused]] inline uint64_t now_us() { return g_cfg.clock_us ? g_cfg.clock_us() : 0; }

inline void st_le32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }
inline uint32_t ld_le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

// The guest converter's arithmetic per pixel (Bink 1's BINK32 copy, scratch/olive-bink-api.md): 16-bit lanes, x & 3 the lane,
// x & 1 the table word. Y' = pmulhw((Y -us ysub) << 2, ymul); C = table + Y' (wrapping); out = (C +ss bias) -us bias;
// pixel = B | G << 8 | R << 16 as 32-bit ORs of the words (the guest's pslld / por). The fast path (every lane and
// table word the same, as the known build's, and every sum inside the lookup range) looks the clamped words up, already shifted
// and in guest byte order; it gives the same pixels as the general path.
struct Conv {
    static constexpr int LR = 1024;  // lookup range [-LR, LR) of a table value + Y'
    int16_t yt[4][256];
    uint16_t bias[4];
    const Tables *t;
    bool fast = false;
    uint32_t lb[2 * LR], lg[2 * LR], lr[2 * LR];
    explicit Conv(const Tables &tab, bool allow_fast = true) : t(&tab)
    {
        for (int l = 0; l < 4; l++) {
            bias[l] = tab.bias[l];
            for (int y = 0; y < 256; y++) {
                uint16_t a = (uint16_t)(y >= tab.ysub[l] ? y - tab.ysub[l] : 0);
                a = (uint16_t)(a << 2);
                yt[l][y] = (int16_t)(((int32_t)(int16_t)a * (int32_t)(int16_t)tab.ymul[l]) >> 16);
            }
        }
        fast = allow_fast;
        for (int l = 1; l < 4; l++) fast = fast && tab.ysub[l] == tab.ysub[0] && tab.ymul[l] == tab.ymul[0] && tab.bias[l] == tab.bias[0];
        int ymin = 0, ymax = 0, cmin = 0, cmax = 0;
        for (int i = 0; i < 256; i++) {
            ymin = std::min<int>(ymin, yt[0][i]), ymax = std::max<int>(ymax, yt[0][i]);
            const int c[4] = {tab.ub[i][0], tab.vr[i][0], tab.ug[i][0], tab.vg[i][0]};
            fast = fast && tab.ub[i][0] == tab.ub[i][1] && tab.ug[i][0] == tab.ug[i][1] && tab.vg[i][0] == tab.vg[i][1] && tab.vr[i][0] == tab.vr[i][1];
            for (int k = 0; k < 2; k++) cmin = std::min(cmin, c[k]), cmax = std::max(cmax, c[k]);
        }
        int gmin = 0, gmax = 0;  // ug + vg: the extremes of each table
        {
            int a0 = 0, a1 = 0, b0 = 0, b1 = 0;
            for (int i = 0; i < 256; i++)
                a0 = std::min<int>(a0, tab.ug[i][0]), a1 = std::max<int>(a1, tab.ug[i][0]), b0 = std::min<int>(b0, tab.vg[i][0]),
                b1 = std::max<int>(b1, tab.vg[i][0]);
            gmin = a0 + b0, gmax = a1 + b1;
        }
        cmin = std::min(cmin, gmin), cmax = std::max(cmax, gmax);
        fast = fast && cmin + ymin >= -LR && cmax + ymax < LR;
        if (fast)
            for (int s = -LR; s < LR; s++) {
                const uint32_t v = clampw(0, (int16_t)s);
                lb[s + LR] = guest_order(v), lg[s + LR] = guest_order(v << 8), lr[s + LR] = guest_order(v << 16);
            }
    }
    static inline uint32_t guest_order(uint32_t v)  // the value whose host store writes v's little-endian bytes
    {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        return __builtin_bswap32(v);
#else
        return v;
#endif
    }
    inline uint32_t clampw(int l, int16_t s) const
    {
        int32_t q = (int32_t)s + (int32_t)(int16_t)bias[l];
        q = q < -32768 ? -32768 : q > 32767 ? 32767 : q;
        const uint16_t u = (uint16_t)q;
        return u >= bias[l] ? (uint32_t)(uint16_t)(u - bias[l]) : 0u;
    }
    // rows [r0, r1) of a 4:2:0 frame into dst (guest byte order, row pitch); r0 even
    void rows(const uint8_t *Y, int ys, const uint8_t *U, int us, const uint8_t *V, int vs, uint8_t *dst, uint32_t pitch,
              uint32_t w, uint32_t r0, uint32_t r1) const
    {
        if (fast && !(w & 1) && !(r0 & 1) && !(r1 & 1) && !((uintptr_t)dst & 3) && !(pitch & 3)) {
            const int16_t *yt0 = yt[0];
            const uint32_t *LB = lb + LR, *LG = lg + LR, *LRd = lr + LR;
            for (uint32_t r = r0; r < r1; r += 2) {
                const uint8_t *y0 = Y + (size_t)r * ys, *y1 = y0 + ys, *ur = U + (size_t)(r >> 1) * us, *vr = V + (size_t)(r >> 1) * vs;
                uint32_t *d0 = (uint32_t *)(dst + (size_t)r * pitch), *d1 = (uint32_t *)(dst + (size_t)(r + 1) * pitch);
                for (uint32_t x = 0; x < w; x += 2) {
                    const int u = ur[x >> 1], v = vr[x >> 1];
                    const int cb = t->ub[u][0], cg = t->ug[u][0] + t->vg[v][0], cr = t->vr[v][0];
                    const int a = yt0[y0[x]], b = yt0[y0[x + 1]], c = yt0[y1[x]], e = yt0[y1[x + 1]];
                    d0[x] = LB[cb + a] | LG[cg + a] | LRd[cr + a];
                    d0[x + 1] = LB[cb + b] | LG[cg + b] | LRd[cr + b];
                    d1[x] = LB[cb + c] | LG[cg + c] | LRd[cr + c];
                    d1[x + 1] = LB[cb + e] | LG[cg + e] | LRd[cr + e];
                }
            }
            return;
        }
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t *yr = Y + (size_t)r * ys, *ur = U + (size_t)(r >> 1) * us, *vr = V + (size_t)(r >> 1) * vs;
            uint8_t *d = dst + (size_t)r * pitch;
            for (uint32_t x = 0; x < w; x++) {
                const int l = x & 3, h = x & 1;
                const int u = ur[x >> 1], v = vr[x >> 1];
                const int16_t yy = yt[l][yr[x]];
                const uint32_t b = clampw(l, (int16_t)(t->ub[u][h] + yy));
                const uint32_t g = clampw(l, (int16_t)((int16_t)(t->ug[u][h] + t->vg[v][h]) + yy));
                const uint32_t rr = clampw(l, (int16_t)(t->vr[v][h] + yy));
                st_le32(d + 4 * x, b | g << 8 | rr << 16);
            }
        }
    }
};

#ifdef OLIVE_FFMPEG
constexpr int RING = 4;        // decoded frames kept: the guest's frame and up to 3 ahead
constexpr uint32_t LAG = 2;    // catching up: the native path takes over once the decoder is this close

struct Slot {
    int frame = -1;
    AVFrame *f = nullptr;
    std::vector<uint8_t> rgb;  // w * h * 4, guest byte order; valid when rgb_ok
    bool rgb_ok = false;
};

struct Video {
    uint32_t hbink = 0;
    std::string path;
    int fd = -1;
    uint32_t frames = 0, w = 0, h = 0, vflags = 0, tag = 0, ntracks = 0, file_size = 0;
    std::vector<uint32_t> index;  // per frame: offset | keyframe bit
    AVCodecContext *ctx = nullptr;
    AVPacket *pkt = nullptr;
    // shared (g_mx)
    uint32_t next = 1;      // the next frame the thread decodes
    uint32_t want = 0;      // the last frame the guest expanded
    uint32_t restart = 0;   // != 0: decode again from this keyframe
    bool synced = false;    // the native path owns the guest's frames (once on, until the video closes)
    bool shown = true;      // the last expanded frame was copied (dropped count)
    bool stop = false, failed = false;
    Slot slot[RING];
#ifdef __WIIU__
    OSThread th;
    void *stack = nullptr;
#else
    std::thread th;
#endif
    bool running = false;
    ~Video()
    {
        for (auto &s : slot) av_frame_free(&s.f);
        av_packet_free(&pkt);
        avcodec_free_context(&ctx);
        if (fd >= 0) ::close(fd);
    }
};

std::mutex g_mx;
std::condition_variable g_cv_dec, g_cv_cpu;  // untimed waits only (wut's timed condition waits corrupt memory in Cemu)
std::unique_ptr<Video> g_v;
Tables g_tab;
bool g_tab_ok = false;  // (g_mx) the tables were captured: the thread converts ahead
std::string g_pending;  // (g_mx) the host path of the last BinkOpen not yet bound to an HBINK
bool g_opened = false;  // (g_mx) a BinkOpen since the last bind ("" path: not a file olive can open)
// check mode: the native conversion of the frame the guest is converting (h_copy), compared with the guest's pixels
// when its converter returns (h_copied; the next copy may be a partial one, through another converter)
std::vector<uint8_t> g_chk_rgb;
uint32_t g_chk_frame = 0, g_chk_pitch = 0, g_chk_w = 0, g_chk_h = 0, g_chk_bad_planes = 0;
const uint8_t *g_chk_dst = nullptr;
uint32_t g_chk_yb = 0, g_chk_uv = 0, g_chk_vu = 0;
// Config::show: the copy in progress (h_copy), hashed when it is done (native) or when the guest's converter returns
struct ShowCopy { const uint8_t *dst = nullptr; uint32_t frame = 0, pitch = 0, w = 0, h = 0; bool pending = false; };
ShowCopy g_show;
uint32_t g_shown_lines = 0;
uint32_t pixel_fnv(const uint8_t *d, uint32_t pitch, uint32_t w, uint32_t h)
{
    uint32_t x = 2166136261u;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t i = 0; i < w * 4; i++) x = (x ^ d[(size_t)y * pitch + i]) * 16777619u;
    return x;
}

bool read_at(int fd, uint64_t pos, void *b, size_t n)
{
    if (::lseek(fd, (off_t)pos, SEEK_SET) != (off_t)pos) return false;
    uint8_t *p = (uint8_t *)b;
    while (n) {
        const ssize_t k = ::read(fd, p, n);
        if (k <= 0) return false;
        p += k, n -= (size_t)k;
    }
    return true;
}

// the header and frame index (FFmpeg's bink demuxer layout: 44-byte header, per audio track 3 words, the index)
bool open_file(Video &v)
{
    v.fd = ::open(v.path.c_str(), O_RDONLY);
    if (v.fd < 0) return false;
    uint8_t hd[44];
    if (!read_at(v.fd, 0, hd, sizeof hd)) return false;
    v.tag = ld_le32(hd);
    if ((v.tag & 0xFFFFFF) != 0x4B4942 || (v.tag >> 24) < 'f' || (v.tag >> 24) > 'i') return false;  // BIKf..BIKi
    v.file_size = ld_le32(hd + 4) + 8;
    v.frames = ld_le32(hd + 8);
    v.w = ld_le32(hd + 20), v.h = ld_le32(hd + 24);
    v.vflags = ld_le32(hd + 36);
    v.ntracks = ld_le32(hd + 40);
    if (!v.frames || v.frames > 1000000 || v.ntracks > 256 || !v.w || !v.h || v.w > 4096 || v.h > 4096) return false;
    std::vector<uint8_t> ix((size_t)v.frames * 4);
    if (!read_at(v.fd, 44 + 12ull * v.ntracks, ix.data(), ix.size())) return false;
    v.index.resize(v.frames);
    for (uint32_t i = 0; i < v.frames; i++) v.index[i] = ld_le32(&ix[4 * i]);
    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_BINKVIDEO);
    if (!codec || !(v.ctx = avcodec_alloc_context3(codec)) || !(v.pkt = av_packet_alloc())) return false;
    v.ctx->codec_tag = v.tag;
    v.ctx->width = (int)v.w, v.ctx->height = (int)v.h;
    v.ctx->extradata = (uint8_t *)av_mallocz(4 + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!v.ctx->extradata) return false;
    st_le32(v.ctx->extradata, v.vflags);
    v.ctx->extradata_size = 4;
    if (avcodec_open2(v.ctx, codec, nullptr) < 0) return false;
    for (auto &s : v.slot)
        if (!(s.f = av_frame_alloc())) return false;
    return true;
}
uint32_t keyframe_at_or_before(const Video &v, uint32_t f)
{
    while (f > 1 && !(v.index[f - 1] & 1)) f--;
    return f ? f : 1;
}

void convert_frame(const AVFrame *f, const Tables &t, uint8_t *dst, uint32_t pitch, uint32_t w, uint32_t h)
{
    const Conv c(t);
    c.rows(f->data[0], f->linesize[0], f->data[1], f->linesize[1], f->data[2], f->linesize[2], dst, pitch, w, 0, h);
}

// the decoder thread: frames in order, never more than RING - 1 ahead of the guest's frame, also while catching up
// (a decoder far ahead of a slow guest overwrote the ring: the guest's next frame meant a restart from the keyframe)
void decode_loop(Video &v)
{
    std::vector<uint8_t> buf;
    AVFrame *out = av_frame_alloc();
    std::vector<uint8_t> rgb;
    bool flush = false;
    for (;;) {
        uint32_t fn;
        bool store, conv;
        Tables tab;
        {
            std::unique_lock<std::mutex> lk(g_mx);
            g_cv_dec.wait(lk, [&] {
                return v.stop || v.restart || (v.next <= v.frames && v.next < (v.want ? v.want : 1) + RING);
            });
            if (v.stop) break;
            if (v.restart) {
                v.next = v.restart, v.restart = 0, flush = true;
                for (auto &s : v.slot) s.frame = -1, s.rgb_ok = false;
            }
            fn = v.next;
            store = fn + RING > v.want;  // frames the guest already passed are decoded, not kept
            conv = store && g_tab_ok && !g_cfg.check;
            if (conv) tab = g_tab;
        }
        if (flush) avcodec_flush_buffers(v.ctx), flush = false;
        const uint64_t t0 = now_us();
        const uint32_t pos = v.index[fn - 1] & ~1u, end = fn < v.frames ? v.index[fn] & ~1u : v.file_size;
        bool ok = end > pos && end - pos < (64u << 20);
        if (ok) {
            buf.resize(end - pos + AV_INPUT_BUFFER_PADDING_SIZE);
            ok = read_at(v.fd, pos, buf.data(), end - pos);
            memset(buf.data() + (end - pos), 0, AV_INPUT_BUFFER_PADDING_SIZE);
        }
        uint32_t off = 0;
        for (uint32_t t = 0; ok && t < v.ntracks; t++) {  // the audio packets come first (the guest plays them)
            ok = off + 4 <= end - pos;
            if (ok) off += 4 + ld_le32(&buf[off]);
            ok = ok && off <= end - pos;
        }
        if (ok) {
            av_packet_unref(v.pkt);
            v.pkt->data = buf.data() + off;
            v.pkt->size = (int)(end - pos - off);
            ok = avcodec_send_packet(v.ctx, v.pkt) >= 0 && avcodec_receive_frame(v.ctx, out) >= 0;
            v.pkt->data = nullptr, v.pkt->size = 0;
            ok = ok && out->format == AV_PIX_FMT_YUV420P && out->width == (int)v.w && out->height == (int)v.h;
        }
        const uint64_t t1 = now_us();
        bool rgb_ok = false;
        if (ok && conv) {
            rgb.resize((size_t)v.w * v.h * 4);
            convert_frame(out, tab, rgb.data(), v.w * 4, v.w, v.h);
            rgb_ok = true;
        }
        const uint64_t t2 = now_us();
        {
            std::unique_lock<std::mutex> lk(g_mx);
            g_st.decode_us += t1 - t0, g_st.convert_us += t2 - t1;
            if (!ok) {  // failed until a restart (a new video): the copies refuse, the guest's planes are shown
                v.failed = true;
                g_st.errors++;
                line("BINK decode error at frame %u of %s", fn, v.path.c_str());
                av_frame_unref(out);
                g_cv_cpu.notify_all();
                g_cv_dec.wait(lk, [&] { return v.stop; });
                break;
            }
            g_st.decoded++;
            if (!v.restart && fn == v.next) {
                if (store) {
                    Slot &s = v.slot[fn % RING];
                    av_frame_unref(s.f);
                    av_frame_move_ref(s.f, out);
                    s.frame = (int)fn;
                    s.rgb.swap(rgb);
                    s.rgb_ok = rgb_ok;
                }
                v.next = fn + 1;
            }
            av_frame_unref(out);
            g_cv_cpu.notify_all();
        }
    }
    av_frame_free(&out);
}

#ifdef __WIIU__
int thread_entry(int, const char **argv)
{
    decode_loop(*(Video *)argv);
    return 0;
}
#endif
void start_thread(Video &v)
{
    v.running = true;
#ifdef __WIIU__
    const uint32_t ss = 512 << 10;
    v.stack = memalign(16, ss);
    const OSThreadAttributes aff = g_cfg.core == 0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0
                                   : g_cfg.core == 1 ? OS_THREAD_ATTRIB_AFFINITY_CPU1 : OS_THREAD_ATTRIB_AFFINITY_CPU2;
    // priority 17: below the GPU parser / APU threads (16) that share the core
    if (!v.stack || !OSCreateThread(&v.th, thread_entry, 0, (char *)&v, (uint8_t *)v.stack + ss, ss, 17, aff)) {
        free(v.stack), v.stack = nullptr, v.running = false;
        return;
    }
    OSSetThreadName(&v.th, "bink decode");
    OSResumeThread(&v.th);
#else
    v.th = std::thread([&v] { decode_loop(v); });
#endif
}
// (g_mx held by lk) stops and frees the current video
void stop_video(std::unique_lock<std::mutex> &lk)
{
    std::unique_ptr<Video> v = std::move(g_v);
    if (!v) return;
    if (v->running) {
        v->stop = true;
        g_cv_dec.notify_all();
        g_cv_cpu.notify_all();
        lk.unlock();
#ifdef __WIIU__
        OSJoinThread(&v->th, nullptr);
        free(v->stack);
#else
        v->th.join();
#endif
        lk.lock();
    }
    g_chk_frame = 0;
}

bool h_expand(uint32_t hb, uint32_t frame, uint32_t w, uint32_t h)
{
    std::unique_lock<std::mutex> lk(g_mx);
    Video *v = g_v.get();
    // a BinkOpen since the last bind (g_pending) starts a new video, even in the same HBINK; else a new HBINK (a save
    // state taken mid-video) takes the .bik the guest has open. Frame 1 again without a BinkOpen: a loop (restart below)
    std::string path;
    bool rebind = !v || v->hbink != hb || g_opened;
    if (rebind) {
        path.swap(g_pending);
        if (!g_opened && g_cfg.open_bik) path = g_cfg.open_bik();
        g_opened = false;
        stop_video(lk);
        if (path.empty()) {  // none or several .bik files open: the guest decodes
            g_st.guest++;
            return false;
        }
        auto nv = std::make_unique<Video>();
        nv->hbink = hb, nv->path = path;
        g_st.opens++;
        if (!open_file(*nv) || nv->w != w || nv->h != h || frame > nv->frames) {
            line("BINK open %s: not usable (%ux%u, guest %ux%u, frame %u): the guest decodes", path.c_str(), nv->w, nv->h, w, h, frame);
            nv->failed = true;
            g_v = std::move(nv);
            g_st.guest++;
            return false;
        }
        nv->next = keyframe_at_or_before(*nv, frame);
        nv->want = frame, nv->shown = false;
        nv->synced = nv->next + LAG >= frame;
        line("BINK open %s: %ux%u, %u frames, %s %c, guest at frame %u, decoder from %u%s", path.c_str(), nv->w, nv->h, nv->frames,
             "BIK", (char)(nv->tag >> 24), frame, nv->next, nv->synced ? "" : " (catching up: the guest decodes until then)");
        v = nv.get();
        g_v = std::move(nv);
        start_thread(*v);
        if (!v->running) v->failed = true, line("BINK decoder thread failed");
    } else {
        if (v->failed) {
            g_st.guest++;
            return false;
        }
        if (!v->shown && v->want && v->want != frame) g_st.dropped++;
        const uint32_t k = keyframe_at_or_before(*v, frame);
        if ((frame < v->next && v->slot[frame % RING].frame != (int)frame) || k > v->next) {  // back (a loop) or a jump
            v->restart = k;
            g_st.restarts++;
        }
        v->want = frame, v->shown = false;
        if (!v->synced && v->next + LAG >= frame) v->synced = true, line("BINK caught up at frame %u: native from here", frame);
    }
    g_cv_dec.notify_all();
    const bool native = v->synced && !g_cfg.check && !v->failed;
    (native ? g_st.expands : g_st.guest)++;
    return native;
}

// check mode: the guest's planes against the decoder's (now), its pixels against the native conversion (h_copied, when
// the guest's converter has run)
void check(Video &v, const Slot &s, uint32_t frame, uint8_t *dst, uint32_t pitch, uint32_t w, uint32_t h, const Tables &t,
           const uint8_t *gy)
{
    uint32_t yb = 0, uv = 0, vu = 0;
    if (gy) {
        const AVFrame *f = s.f;
        for (uint32_t y = 0; y < h; y++) yb += memcmp(gy + (size_t)y * w, f->data[0] + (size_t)y * f->linesize[0], w) != 0;
        const uint8_t *c1 = gy + (size_t)w * h, *c2 = c1 + (size_t)(w / 2) * (h / 2);
        for (uint32_t y = 0; y < h / 2; y++) {
            const uint8_t *a = c1 + (size_t)y * (w / 2), *b = c2 + (size_t)y * (w / 2);
            const uint8_t *u = f->data[1] + (size_t)y * f->linesize[1], *vv = f->data[2] + (size_t)y * f->linesize[2];
            uv += memcmp(a, u, w / 2) != 0 || memcmp(b, vv, w / 2) != 0;
            vu += memcmp(a, vv, w / 2) != 0 || memcmp(b, u, w / 2) != 0;
        }
    }
    g_chk_bad_planes = gy && (yb || (uv && vu));
    g_chk_yb = yb, g_chk_uv = uv, g_chk_vu = vu;
    g_chk_rgb.resize((size_t)w * h * 4);
    convert_frame(s.f, t, g_chk_rgb.data(), w * 4, w, h);
    g_chk_frame = frame, g_chk_dst = dst, g_chk_pitch = pitch, g_chk_w = w, g_chk_h = h;
    (void)v;
}
// the guest's converter returned: its pixels against the native conversion of the same frame
void h_copied()
{
    std::unique_lock<std::mutex> lk(g_mx);
    if (g_cfg.show && g_show.pending) {  // the guest converted this copy
        g_show.pending = false;
        if (g_shown_lines++ < g_cfg.show)
            line("BINKSHOW frame %u guest %08x", g_show.frame, pixel_fnv(g_show.dst, g_show.pitch, g_show.w, g_show.h));
    }
    if (!g_cfg.check || !g_chk_frame) return;
    const uint32_t w = g_chk_w, h = g_chk_h, pitch = g_chk_pitch;
    uint32_t rgb_bad = 0, rgb_first = ~0u;
    for (uint32_t y = 0; y < h; y++)
        for (uint32_t x = 0; x < w; x++)
            if (memcmp(g_chk_dst + (size_t)y * pitch + 4 * x, &g_chk_rgb[((size_t)y * w + x) * 4], 4)) {
                if (!rgb_bad++) rgb_first = y << 16 | x;
            }
    const bool bad = g_chk_bad_planes || rgb_bad;
    g_st.check_frames++, g_st.check_bad += bad;
    if (g_st.check_frames <= 20 || bad || g_st.check_frames % 30 == 0)
        line("BINKCHECK frame %u: Y rows differ %u, chroma rows differ %u (U, V order) / %u (V, U) | pixels differ %u (first x %u y %u)",
             g_chk_frame, g_chk_yb, g_chk_uv, g_chk_vu, rgb_bad, rgb_first & 0xFFFF, rgb_first >> 16);
    g_chk_frame = 0;
}

// binkdump: a copied frame as a PPM file (debug; slow, on the emulator thread)
void dump_ppm(uint32_t frame, const uint8_t *px, uint32_t pitch, uint32_t w, uint32_t h)
{
    char fn[300];
    snprintf(fn, sizeof fn, "%s/binkdump-%05u.ppm", g_cfg.dump_dir.c_str(), frame);
    FILE *o = fopen(fn, "wb");
    if (!o) return line("BINK dump %s: cannot write", fn);
    std::vector<uint8_t> row((size_t)w * 3);
    fprintf(o, "P6 %u %u 255\n", w, h);
    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *p = px + (size_t)y * pitch;
        for (uint32_t x = 0; x < w; x++) row[3 * x] = p[4 * x + 2], row[3 * x + 1] = p[4 * x + 1], row[3 * x + 2] = p[4 * x];
        fwrite(row.data(), 1, row.size(), o);
    }
    fclose(o);
    line("BINK dump frame %u: %s", frame, fn);
}

bool h_copy(uint32_t hb, uint32_t frame, uint8_t *dst, uint32_t pitch, uint32_t w, uint32_t h, const Tables &t, const uint8_t *gy)
{
    std::unique_lock<std::mutex> lk(g_mx);
    Video *v = g_v.get();
    if (g_cfg.show) g_show = {dst, frame, pitch, w, h, true};  // the guest's converter, unless this copy is taken
    if (!v || v->hbink != hb || v->failed || !v->synced || w != v->w || h != v->h || frame != v->want) return false;
    if (!g_tab_ok || memcmp(&g_tab, &t, sizeof t)) {
        if (g_tab_ok) line("BINK the guest's YUV tables changed");
        g_tab = t, g_tab_ok = true;
        for (auto &s : v->slot) s.rgb_ok = false;
    }
    Slot &s = v->slot[frame % RING];
    // a restart still pending: next is the old decode position, the frame is not decoded yet (a copy refused here showed
    // the guest's planes, which nothing decoded: black frames at a mid-video join or a loop, 12-21)
    auto ready = [&] { return s.frame == (int)frame || v->failed || v->stop || (v->next > frame && !v->restart); };
    if (!ready()) {
        const uint64_t t0 = now_us();
        g_st.waits++;
        g_cv_cpu.wait(lk, ready);
        g_st.wait_us += now_us() - t0;
    }
    if (s.frame != (int)frame) return false;
    v->shown = true;
    if (g_cfg.check) {
        check(*v, s, frame, dst, pitch, w, h, t, gy);
        return false;
    }
    const uint64_t t0 = now_us();
    if (s.rgb_ok) {
        // dcbz line copies (olive::fast_copy): plain memcpy was ~6 % of core 1 in the console intro (1.2 MB a frame);
        // a frame whose rows are contiguous goes in one call
        if (pitch == w * 4) olive::fast_copy(dst, s.rgb.data(), (size_t)h * pitch);
        else for (uint32_t y = 0; y < h; y++) olive::fast_copy(dst + (size_t)y * pitch, &s.rgb[(size_t)y * w * 4], (size_t)w * 4);
    } else {
        convert_frame(s.f, t, dst, pitch, w, h);
    }
    g_st.copy_us += now_us() - t0;
    g_st.shown++;
    if (g_cfg.show && g_show.pending) {
        g_show.pending = false;
        if (g_shown_lines++ < g_cfg.show) line("BINKSHOW frame %u native %08x", frame, pixel_fnv(dst, pitch, w, h));
    }
    for (int b = 0; b < 4; b++) g_st.shown_seq = (g_st.shown_seq ^ (uint8_t)(frame >> (8 * b))) * 16777619u;
    if (!g_cfg.dump.empty() && std::find(g_cfg.dump.begin(), g_cfg.dump.end(), frame) != g_cfg.dump.end()) dump_ppm(frame, dst, pitch, w, h);
    return true;
}

void h_close(uint32_t hb)
{
    std::unique_lock<std::mutex> lk(g_mx);
    if (g_v && g_v->hbink == hb) stop_video(lk);
}
void h_open(const char *name)
{
    std::string p = name && g_cfg.resolve ? g_cfg.resolve(name) : std::string();
    std::lock_guard<std::mutex> lk(g_mx);
    g_pending = p, g_opened = true;
    if (p.empty()) line("BINK open %s: no host file, the guest decodes", name ? name : "(not a file name)");
}

void av_log_cb(void *, int level, const char *fmt, va_list ap)
{
    if (level > AV_LOG_ERROR) return;
    char b[200];
    vsnprintf(b, sizeof b, fmt, ap);
    size_t n = strlen(b);
    while (n && b[n - 1] == '\n') b[--n] = 0;
    line("BINK ffmpeg: %s", b);
}
void shutdown_video()
{
    std::unique_lock<std::mutex> lk(g_mx);
    stop_video(lk);
}
#else   // no FFmpeg: the guest decodes
bool h_expand(uint32_t, uint32_t, uint32_t, uint32_t)
{
    std::lock_guard<std::mutex> lk(g_log_mx);
    g_st.guest++;
    return false;
}
bool h_copy(uint32_t, uint32_t, uint8_t *, uint32_t, uint32_t, uint32_t, const Tables &, const uint8_t *) { return false; }
void h_close(uint32_t) {}
void h_open(const char *) {}
void h_copied() {}
void shutdown_video() {}
#endif
const Hooks g_hooks = {h_expand, h_copy, h_close, h_open, h_copied};
}  // namespace

#ifdef OLIVE_FFMPEG
bool available() { return true; }
void configure(const Config &c)
{
    g_cfg = c;
    av_log_set_callback(av_log_cb);
}
void stats(Stats &s)
{
    std::lock_guard<std::mutex> lk(g_mx);
    s = g_st;
}
#else
bool available() { return false; }
void configure(const Config &c) { g_cfg = c; }
void stats(Stats &s)
{
    std::lock_guard<std::mutex> lk(g_log_mx);
    s = g_st;
}
#endif
const Hooks &hooks() { return g_hooks; }
void shutdown() { shutdown_video(); }
bool next_line(std::string &l)
{
    std::lock_guard<std::mutex> lk(g_log_mx);
    if (g_lines.empty()) return false;
    l = std::move(g_lines.front());
    g_lines.pop_front();
    return true;
}

}  // namespace olive::bink

namespace olive::bink {
// tests/bink: the fast conversion against the general one on random planes and tables like the guest's (plus random
// lane / word differences, which must take the general path), all in one
bool convert_self_test(uint32_t seed)
{
    uint32_t s = seed ? seed : 1;
    auto rnd = [&s] { s ^= s << 13, s ^= s >> 17, s ^= s << 5; return s; };
    const uint32_t w = 64, h = 32;
    std::vector<uint8_t> Y(w * h), U(w * h / 4), V(w * h / 4), a(w * h * 4), b(w * h * 4);
    for (int round = 0; round < 64; round++) {
        Tables t;
        for (int i = 0; i < 256; i++)
            for (int l = 0; l < 2; l++) {
                t.ub[i][l] = (int16_t)((i - 128) * 66101 / 32768), t.ug[i][l] = (int16_t)((128 - i) * 12837 / 32768);
                t.vg[i][l] = (int16_t)((128 - i) * 26639 / 32768), t.vr[i][l] = (int16_t)((i - 128) * 52299 / 32768);
            }
        for (int l = 0; l < 4; l++) t.ysub[l] = 0x10, t.ymul[l] = 0x4a85, t.bias[l] = 0x7f00;
        if (round & 1) t.ub[rnd() & 255][1] += (int16_t)(rnd() % 5) - 2;  // words differ: the general path
        if (round & 2) t.ymul[rnd() & 3] = (uint16_t)(0x4000 + rnd() % 0x2000);
        if (round & 4) t.vr[rnd() & 255][0] = (int16_t)(rnd() % 4000) - 2000;  // out of the lookup range
        for (auto *p : {&Y, &U, &V})
            for (auto &x : *p) x = (uint8_t)rnd();
        Conv f(t, true), g(t, false);
        f.rows(Y.data(), w, U.data(), w / 2, V.data(), w / 2, a.data(), w * 4, w, 0, h);
        g.rows(Y.data(), w, U.data(), w / 2, V.data(), w / 2, b.data(), w * 4, w, 0, h);
        if (a != b) return false;
    }
    return true;
}
}  // namespace olive::bink
