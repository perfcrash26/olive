// Host runner: xbox_run <file.xbe> [max-million-instructions] [--shot <vblanks> <out.ppm>] [--fs <root>]
//   [--every <vblanks> <dir>] (a PPM every N vblanks, keeps running) [--press <vblank>:<BUTTON>] (held 10 vblanks,
//   or <vblank>:<BUTTON>:<len>; START BACK UP DOWN LEFT RIGHT A B X Y BLACK WHITE LT RT, sticks LX- LX+ LY- LY+ RX- RX+
//   RY- RY+; repeatable)
//   [--save-at <vblank> <file>] (save state there, keep running) [--load <file>] (start from a saved state;
//   the instruction limit then counts from there) [--wav <file>] (the APU mix as a 48 kHz stereo WAV)
// --fs: file-system root (cdrom0/ = D:, hdd0/pN/ = partitions; default /tmp/xbox-fs)
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <deque>
#include <map>
#include <thread>
#include <string.h>

#include <string>
#include <vector>

#include "core/machine.h"
#include "jit/jit.h"

static void log_line(const char *s) { puts(s); fflush(stdout); }

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: xbox_run file.xbe [max-million-instructions] [--shot vblanks out.ppm]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> d;
    uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    uint64_t limit = 2000;
    uint64_t shot_at = 0;
    std::string shot_path;
    std::string fs_root = "/tmp/xbox-fs";
    std::vector<std::pair<uint64_t, std::string>> saves;  // --save-at (repeatable)
    std::string load_path, wav_path;
    uint64_t every = 0;
    std::string every_dir;
    struct Press { uint64_t at, len; std::string name; };
    std::vector<Press> presses;
    bool gpu_thread = getenv("OLIVE_GPU_THREAD") != nullptr;  // stage 2a: the GPU on its own thread
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--shot") && i + 2 < argc) { shot_at = strtoull(argv[i + 1], 0, 0); shot_path = argv[i + 2]; i += 2; }
        else if (!strcmp(argv[i], "--fs") && i + 1 < argc) fs_root = argv[++i];
        else if (!strcmp(argv[i], "--gpu-thread")) gpu_thread = true;
        else if (!strcmp(argv[i], "--save-at") && i + 2 < argc) { saves.push_back({strtoull(argv[i + 1], 0, 0), argv[i + 2]}); i += 2; }
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) load_path = argv[++i];
        else if (!strcmp(argv[i], "--wav") && i + 1 < argc) wav_path = argv[++i];
        else if (!strcmp(argv[i], "--every") && i + 2 < argc) { every = strtoull(argv[i + 1], 0, 0); every_dir = argv[i + 2]; i += 2; }
        else if (!strcmp(argv[i], "--press") && i + 1 < argc) {
            const char *a = argv[++i], *c = strchr(a, ':');
            if (c) {
                std::string n = c + 1;
                uint64_t len = 10;
                size_t d = n.find(':');
                if (d != std::string::npos) { len = strtoull(n.c_str() + d + 1, 0, 0); n.resize(d); }
                presses.push_back({strtoull(a, 0, 0), len, n});
            }
        }
        else limit = strtoull(argv[i], 0, 0);
    }
    static olive::Machine m;
    m.log = log_line;
    // OLIVE_NULLHW: a hardware backend that takes every draw and draws nothing: the GPU thread's command work as on
    // the console, minus GX2 (profiling the pusher, methods and vertex stage; the frame comes out unrendered)
    // OLIVE_TEXSTAT (with OLIVE_NULLHW): the GX2 renderer's texture cache replayed (same key, 48 MB / keep 32 MB LRU);
    // its misses decoded through tex_decode and counted by guest format, printed at the end
    struct TexStat {
        std::map<std::array<uint64_t, 5>, std::pair<uint64_t, uint32_t>> cache;  // key -> last draw, bytes
        std::map<std::array<uint64_t, 4>, uint64_t> last_hash;
        uint64_t bytes = 0, draw_no = 0, evictions = 0;
        struct Fmt { uint64_t miss = 0, texels = 0, ns = 0, changed = 0, evicted = 0, fresh = 0; unsigned path = 0; };
        std::map<unsigned, Fmt> fmt;
        std::map<std::array<uint64_t, 4>, uint64_t> seen;  // stage identity -> misses
        std::vector<uint8_t> img;
    };
    static TexStat ts;
    static bool texstat = getenv("OLIVE_TEXSTAT") != nullptr, nullhw = getenv("OLIVE_NULLHW") != nullptr;
    // OLIVE_MODESTAT: draws counted by texture-stage modes, dot mappings, stage inputs and target format (the software
    // renderer still draws them), printed at the end
    static bool modestat = getenv("OLIVE_MODESTAT") != nullptr;
    static std::map<uint64_t, std::pair<uint64_t, uint64_t>> modes;  // key -> draws, triangles
    struct NullHw : olive::Nv2aHw {
        bool draw(olive::Nv2a &g, const std::vector<olive::Nv2aVtx> &v) override
        {
            if (modestat) {
                olive::Nv2a::ShadeSetup S;
                g.shade_setup(S);
                uint64_t k = 0;
                for (unsigned i = 0; i < 4; i++) k |= (uint64_t)S.tex_mode[i] << (5 * i);
                k |= (uint64_t)(g.kelvin(0x1E74) & 0xFFF) << 20 | (uint64_t)((g.kelvin(0x1E78) >> 16) & 0xFF) << 32;
                k |= (uint64_t)(g.kelvin(0x208) & 0xFFFF) << 40;
                auto &e = modes[k];
                e.first++, e.second += v.size() / 3;
                if (!texstat) return false;
            }
            if (!texstat) return true;
            olive::Nv2a::ShadeSetup S;
            g.shade_setup(S);
            ts.draw_no++;
            for (unsigned i = 0; i < 4; i++) {
                if (S.tex_mode[i] != 1) continue;
                olive::Nv2a::TexView t = g.tex_view(i);
                if (t.border || t.d > 1 || (t.color >= 0x2A && t.color <= 0x31)) continue;
                uint32_t src = t.dxt ? ((t.w + 3) / 4) * ((t.h + 3) / 4) * (t.color == 0x0C ? 8 : 16)
                                     : (t.linear_layout ? t.pitch * t.h : t.w * t.h * t.bpp);
                uint64_t h = 1469598103934665603ull;
                for (uint32_t k = 0; k < src; k++) h = (h ^ g.ram[(t.base + k) & (g.ram_size - 1)]) * 1099511628211ull;
                std::array<uint64_t, 5> key = {t.base, t.t[1], (uint64_t)t.w << 32 | t.h, h, t.t[7]};
                std::array<uint64_t, 4> id = {t.base, t.t[1], (uint64_t)t.w << 32 | t.h, t.t[7]};
                auto it = ts.cache.find(key);
                if (it != ts.cache.end()) { it->second.first = ts.draw_no; continue; }
                TexStat::Fmt &f = ts.fmt[t.color];
                auto lh = ts.last_hash.find(id);
                if (lh == ts.last_hash.end()) f.fresh++;
                else if (lh->second != h) f.changed++;
                else f.evicted++;
                ts.last_hash[id] = h;
                uint32_t sz = ((t.w + 63) & ~63u) * t.h * 4;
                if (ts.bytes + sz > (48u << 20)) {
                    std::vector<std::pair<uint64_t, std::array<uint64_t, 5>>> lru;
                    for (auto &kv : ts.cache) lru.push_back({kv.second.first, kv.first});
                    std::sort(lru.begin(), lru.end());
                    for (auto &e : lru) {
                        if (ts.bytes <= (32u << 20) || e.first >= ts.draw_no) break;
                        ts.bytes -= ts.cache[e.second].second;
                        ts.cache.erase(e.second);
                        ts.evictions++;
                    }
                }
                ts.cache[key] = {ts.draw_no, sz};
                ts.bytes += sz;
                ts.img.resize((size_t)t.w * t.h * 4);
                auto t0 = std::chrono::steady_clock::now();
                bool fast = g.tex_decode(t, ts.img.data(), t.w * 4);
                if (!fast)
                    for (unsigned y = 0; y < t.h; y++)
                        for (unsigned x = 0; x < t.w; x++) {
                            float c[4];
                            g.tex_texel(t, (int)x, (int)y, c);
                            for (int q = 0; q < 4; q++) ts.img[(y * t.w + x) * 4 + q] = (uint8_t)(c[q] * 255.0f + 0.5f);
                        }
                f.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                f.miss++, f.texels += t.w * t.h;
                f.path |= (fast ? 1 : 2) | (t.linear_layout ? 8 : 4) | (t.dxt ? 16 : 0);
                ts.seen[id]++;
            }
            return nullhw;  // texstat alone: the software renderer draws it (render targets change as on the console)
        }
        void sync() override {}
        bool pending() const override { return false; }
        void clear_zeta(olive::Nv2a &, uint32_t, bool, bool) override {}
        bool clear_color(olive::Nv2a &, int, int, int, int, uint32_t, uint32_t) override { return true; }
    };
    static NullHw null_hw;
    if (nullhw) m.gpu.hw = &null_hw;
    else if (texstat || modestat) m.gpu.hw = &null_hw;
    m.gpu.method_hist = getenv("OLIVE_METHODHIST") != nullptr;  // per-method call counts, printed at the end
    m.trace_io = getenv("OLIVE_TRACE_IO") != nullptr;  // log every file open
    m.async_reads = getenv("OLIVE_ASYNCREAD") != nullptr;  // marker asyncread's guest timing, reads done at once
    if (getenv("OLIVE_IOSTAT") && !m.gpu.prof_clock)  // the kernel-call counters need a profiling clock
        m.gpu.prof_clock = [] { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    m.vfs.root = fs_root;
    uint64_t next_shot = every;
    static FILE *wav = nullptr;
    static uint64_t wav_bytes = 0;
    auto wav_header = [](FILE *f, uint64_t bytes) {  // RIFF / WAVE, PCM 16-bit stereo 48 kHz
        auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
        auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
        fseek(f, 0, SEEK_SET);
        fwrite("RIFF", 1, 4, f); w32((uint32_t)(36 + bytes)); fwrite("WAVEfmt ", 1, 8, f);
        w32(16); w16(1); w16(2); w32(48000); w32(48000 * 4); w16(4); w16(16);
        fwrite("data", 1, 4, f); w32((uint32_t)bytes);
    };
    if (!wav_path.empty()) {
        wav = fopen(wav_path.c_str(), "wb");
        if (wav) { wav_header(wav, 0); m.apu_keep_output = true; }
    }
    auto wav_drain = [](olive::Machine &mm) {
        if (!wav || mm.apu_out.empty()) return;
        fwrite(mm.apu_out.data(), 2, mm.apu_out.size(), wav);  // little-endian host
        wav_bytes += mm.apu_out.size() * 2;
        mm.apu_out.clear();
    };
    if (shot_at || every || !presses.empty() || wav)
        m.on_vblank = [&](olive::Machine &mm) {
            wav_drain(mm);
            // OLIVE_IOSTAT=N: every N vblanks, the guest instructions executed (idle time skipped excluded) and the
            // file calls in the window (transition load analysis)
            static const uint64_t iostat = getenv("OLIVE_IOSTAT") ? strtoull(getenv("OLIVE_IOSTAT"), 0, 0) : 0;
            if (iostat && mm.vblanks % iostat == 0) {
                static uint64_t pex, pins, pr, pb;
                static uint32_t pc[olive::MAX_ORDINAL];
                uint64_t ex = 0;
                for (auto &t : mm.threads) ex += t->executed;
                char cb[200];
                int k = 0;
                static const uint32_t ords[] = {190, 202, 210, 211, 219, 236, 207, 187};  // create open attr qinfo read setinfo dir close
                for (uint32_t o : ords) k += snprintf(cb + k, sizeof cb - k, " %u:%u", o, mm.kcall_ord_calls[o] - pc[o]);
                printf("[iostat] vblank %llu executed %llu M time %llu M | reads %llu %llu KB |%s\n", (unsigned long long)mm.vblanks,
                       (unsigned long long)((ex - pex) / 1000000), (unsigned long long)((mm.instructions - pins) / 1000000),
                       (unsigned long long)(mm.file_reads - pr), (unsigned long long)((mm.file_read_bytes - pb) >> 10), cb);
                pex = ex, pins = mm.instructions, pr = mm.file_reads, pb = mm.file_read_bytes;
                memcpy(pc, mm.kcall_ord_calls, sizeof pc);
            }
            olive::GuestPad pad;
            for (auto &p : presses)
                if (mm.vblanks >= p.at && mm.vblanks < p.at + p.len) {
                    static const char *dig[8] = {"UP", "DOWN", "LEFT", "RIGHT", "START", "BACK", "LTHUMB", "RTHUMB"};
                    static const char *ana[8] = {"A", "B", "X", "Y", "BLACK", "WHITE", "LT", "RT"};
                    for (int k = 0; k < 8; k++) {
                        if (p.name == dig[k]) pad.digital |= (uint8_t)(1u << k);
                        if (p.name == ana[k]) pad.analog[k] = 255;
                    }
                    static const char *stk[8] = {"LX-", "LX+", "LY-", "LY+", "RX-", "RX+", "RY-", "RY+"};
                    for (int k = 0; k < 8; k++)
                        if (p.name == stk[k]) pad.thumb[k / 2] = (k & 1) ? 32767 : -32768;
                }
            mm.usb.pad = pad;
            if ((every && mm.vblanks >= next_shot) || (shot_at && mm.vblanks >= shot_at)) mm.gpu.quiesce();  // the frame as drawn so far
            if (every && mm.vblanks >= next_shot) {
                next_shot = (mm.vblanks / every + 1) * every;
                std::string path = every_dir + "/f" + std::to_string(mm.vblanks) + ".ppm";
                mm.logf("[host] frame %llu -> %s (hash %08x)", (unsigned long long)mm.vblanks, path.c_str(),
                        mm.screenshot_ppm(path.c_str()) ? mm.display_hash() : 0u);
            }
            if (!shot_at) return;
            if (mm.vblanks < shot_at || mm.stopped) return;
            mm.logf("[host] screenshot at vblank %llu -> %s: %s, display hash %08x", (unsigned long long)mm.vblanks,
                    shot_path.c_str(), mm.screenshot_ppm(shot_path.c_str()) ? "ok" : "no framebuffer", mm.display_hash());
            mm.stopped = true;
        };
    // OLIVE_TRACE_FN=addr=name,addr=name: log calls (4 stack arguments) and returns (EAX); for a name containing
    // "GetState" also the 22 bytes its second argument points to (XINPUT_STATE). Interpreter only.
    struct Fn { std::string name; };
    static std::map<uint32_t, std::string> fns;
    struct Pending { uint32_t ret, esp, arg1; std::string name; };
    static std::map<uint32_t, std::vector<Pending>> pending;  // per thread id
    static std::map<std::string, uint64_t> calls;
    // OLIVE_TRACE_RANGE=lo-hi (hex): the last 400 instructions executed in [lo, hi) with registers, printed at exit
    struct TraceRow { uint32_t tid, eip, r[8], efl; };
    static std::vector<TraceRow> trace_ring;
    static size_t trace_at = 0;
    static uint32_t trace_lo = 0, trace_hi = 0;
    if (const char *tr = getenv("OLIVE_TRACE_RANGE")) {
        trace_lo = (uint32_t)strtoul(tr, nullptr, 16);
        if (const char *dash = strchr(tr, '-')) trace_hi = (uint32_t)strtoul(dash + 1, nullptr, 16);
        trace_ring.resize(400);
        m.on_step = [](olive::Thread &t) {
            const uint32_t eip = t.cpu.eip;
            if (eip < trace_lo || eip >= trace_hi) return;
            TraceRow &r = trace_ring[trace_at++ % trace_ring.size()];
            r.tid = t.id, r.eip = eip, r.efl = t.cpu.eflags;
            for (int i = 0; i < 8; i++) r.r[i] = t.cpu.r[i];
        };
        atexit([] {
            const size_t n = std::min(trace_at, trace_ring.size());
            for (size_t i = trace_at - n; i < trace_at; i++) {
                const TraceRow &r = trace_ring[i % trace_ring.size()];
                printf("[trace] t%u %08x eax=%08x ecx=%08x edx=%08x ebx=%08x esp=%08x ebp=%08x esi=%08x edi=%08x efl=%08x\n", r.tid,
                       r.eip, r.r[0], r.r[1], r.r[2], r.r[3], r.r[4], r.r[5], r.r[6], r.r[7], r.efl);
            }
        });
    }
    // OLIVE_WATCH=addr (hex): report each change of the guest dword at addr (thread, eip after the change)
    static uint32_t watch_at = 0, watch_val = 0;
    if (const char *w = getenv("OLIVE_WATCH")) {
        watch_at = (uint32_t)strtoul(w, nullptr, 16);
        watch_val = m.rd32(watch_at);
        printf("[watch] %08x = %08x at start\n", watch_at, watch_val);
        m.on_step = [](olive::Thread &t) {
            const uint32_t v = m.rd32(watch_at);
            if (v == watch_val) return;
            printf("[watch] %08x: %08x -> %08x, thread %u eip %08x, instruction %llu\n", watch_at, watch_val, v, t.id, t.cpu.eip,
                   (unsigned long long)m.instructions);
            watch_val = v;
        };
    }
    if (const char *tf = getenv("OLIVE_TRACE_FN")) {
        std::string s = tf;
        for (size_t a = 0; a < s.size();) {
            size_t b = s.find(',', a);
            if (b == std::string::npos) b = s.size();
            std::string item = s.substr(a, b - a);
            size_t eq = item.find('=');
            if (eq != std::string::npos) fns[(uint32_t)strtoul(item.c_str(), 0, 16)] = item.substr(eq + 1);
            a = b + 1;
        }
        m.on_step = [](olive::Thread &t) {
            olive::Machine &mm = m;
            uint32_t eip = t.cpu.eip, esp = t.cpu.r[x86::ESP];
            auto &pv = pending[t.id];
            if (!pv.empty() && eip == pv.back().ret && esp > pv.back().esp) {
                Pending p = pv.back();
                pv.pop_back();
                uint64_t n = calls[p.name];
                static std::map<std::string, uint32_t> last_packet;
                bool state = p.name.find("GetStat") != std::string::npos && p.arg1;
                bool changed = state && mm.rd32(p.arg1) != last_packet[p.name];
                if (state) last_packet[p.name] = mm.rd32(p.arg1);
                if (n <= 20 || n % 500 == 0 || changed) {
                    char extra[120] = "";
                    if (p.name.find("GetStat") != std::string::npos && p.arg1) {
                        int k = snprintf(extra, sizeof extra, " state");
                        for (int i = 0; i < 22 && k < 110; i++) k += snprintf(extra + k, sizeof extra - k, " %02x", mm.rd8(p.arg1 + i));
                    }
                    mm.logf("[fn] %s -> %08x (call %llu, vblank %llu)%s", p.name.c_str(), t.cpu.r[x86::EAX],
                            (unsigned long long)n, (unsigned long long)mm.vblanks, extra);
                }
            }
            auto it = fns.find(eip);
            if (it == fns.end()) return;
            uint64_t n = ++calls[it->second];
            if (n <= 20 || n % 500 == 0)
                mm.logf("[fn] %s(%08x, %08x, %08x, %08x) thread %u", it->second.c_str(), mm.rd32(esp + 4), mm.rd32(esp + 8),
                        mm.rd32(esp + 12), mm.rd32(esp + 16), t.id);
            pv.push_back({mm.rd32(esp), esp, mm.rd32(esp + 8), it->second});
        };
    }
    // OLIVE_VTXPROF: time the vertex stage (host ns)
    if (getenv("OLIVE_VTXPROF"))
        m.gpu.prof_clock = [] { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (getenv("OLIVE_PCM_HASH")) m.ac97.hash_limit = strtoull(getenv("OLIVE_PCM_HASH"), 0, 0);
    // OLIVE_APU_LAG=N: the APU split as on the Wii U's core-0 render thread, deterministically: each frame's voice jobs
    // are rendered N frames (32 samples each) after the walk; the Wii U ring lets the render lag up to 32 frames, and
    // voice_render reads guest sample memory when it runs. 0 = rendered at once (the same samples as unsplit)
    if (getenv("OLIVE_APU_NOCAP")) m.apu_capture = false;
    if (const char *lag = getenv("OLIVE_APU_LAG")) {
        static size_t lag_n = strtoull(lag, 0, 0);
        static std::deque<std::vector<olive::Machine::VoiceJob>> lagq;
        m.apu_split = true;
        m.apu_handoff = [](std::vector<olive::Machine::VoiceJob> &jobs) {
            lagq.emplace_back();
            std::swap(lagq.back(), jobs);
            while (lagq.size() > lag_n) {
                m.apu_render_frame(lagq.front(), m.apu_keep_output ? &m.apu_out : nullptr);
                lagq.pop_front();
            }
            return true;
        };
        printf("[host] APU render lag %zu frames\n", lag_n);
    }
    // OLIVE_JIT: the x86 -> PowerPC JIT (PowerPC hosts, e.g. qemu-ppc)
    if (getenv("OLIVE_JIT")) printf("[host] JIT: %s\n", m.enable_jit() ? "on" : "unavailable");
    std::string err;
    if (!m.load_xbe(d.data(), d.size(), err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }
    if (!load_path.empty() && !m.load_state(load_path.c_str(), err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
    const uint64_t base = m.instructions, end = base + limit * 1000000ull;
    std::thread gpu;
    if (gpu_thread) {
        m.gpu.threaded = true;
        gpu = std::thread([] { m.gpu.gpu_thread_loop(); });
        printf("[host] GPU thread on\n");
    }
    if (getenv("OLIVE_PROFILE")) {
        // sample every thread's eip each million instructions; print the hottest addresses and each thread's state
        std::map<uint32_t, uint64_t> hits;
        // OLIVE_PROFILE_STEP: instructions between samples (default 1000000); OLIVE_PROFILE_TOP: addresses listed (20)
        const uint64_t step = getenv("OLIVE_PROFILE_STEP") ? strtoull(getenv("OLIVE_PROFILE_STEP"), 0, 0) : 1000000;
        const size_t top = getenv("OLIVE_PROFILE_TOP") ? strtoull(getenv("OLIVE_PROFILE_TOP"), 0, 0) : 20;
        for (uint64_t at = base + step; at <= end && !m.stopped; at += step) {
            m.run_until(at);
            if (m.vblanks < (uint64_t)atoll(getenv("OLIVE_PROFILE"))) continue;  // OLIVE_PROFILE=N: from vblank N on
            for (auto &t : m.threads)
                if (!t->terminated) hits[t->cpu.eip] += t->wait == olive::Thread::Wait::None ? 1 : 0;
        }
        std::vector<std::pair<uint64_t, uint32_t>> v;
        for (auto &h : hits) if (h.second) v.push_back({h.second, h.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < top; i++) printf("[profile] %08x %llu\n", v[i].second, (unsigned long long)v[i].first);
        {
            uint32_t fb;
            unsigned w, h, pitch, bpp;
            bool d = m.display(fb, w, h, pitch, bpp);
            printf("[profile] display %s %08x %ux%u pitch %u bpp %u; av fb %08x format %#x pitch %u; PCRTC_START %08x\n", d ? "on" : "off",
                   fb, w, h, pitch, bpp, m.av.fb, m.av.format, m.av.pitch, m.gpu.read(0x600800, 4));
        }
        printf("[profile] gpu PMC_INTR %08x PMC_INTR_EN %08x PCRTC_INTR %08x PCRTC_INTR_EN %08x PGRAPH_INTR %08x/%08x PFIFO_INTR %08x/%08x\n",
               m.gpu.read(0x100, 4), m.gpu.read(0x140, 4), m.gpu.read(0x600100, 4), m.gpu.read(0x600140, 4),
               m.gpu.read(0x400100, 4), m.gpu.read(0x400140, 4), m.gpu.read(0x2100, 4), m.gpu.read(0x2140, 4));
        for (auto &t : m.threads) {
            printf("[profile] thread %u eip %08x wait %d objs %zu terminated %d return %08x executed %.1f%%\n", t->id, t->cpu.eip,
                   (int)t->wait, t->wait_objs.size(), t->terminated, m.rd32(t->cpu.r[x86::ESP]),
                   100.0 * t->executed / (double)(m.instructions - base + 1));
            for (uint32_t o : t->wait_objs)
                printf("[profile]   waits on %08x type %u signal %d\n", o, m.rd8(o), (int)m.rd32(o + 4));
        }
    }
    std::sort(saves.begin(), saves.end());
    for (auto &sv : saves) {  // run to the vblank, then save at a clean point (between scheduler slices)
        while (!m.stopped && m.vblanks < sv.first && m.instructions < end) m.run_until(std::min(m.instructions + 1000000, end));
        if (m.vblanks >= sv.first && !m.save_state(sv.second.c_str(), err)) fprintf(stderr, "%s\n", err.c_str());
    }
    if (getenv("OLIVE_JIT_STATS") && m.jit) {  // the JIT's compile activity every 2G guest instructions (churn)
        x86::jit::Stats p = m.jit->stats;
        for (uint64_t at = m.instructions + 2000000000ull; at < end && !m.stopped; at += 2000000000ull) {
            m.run_until(at);
            const x86::jit::Stats &s = m.jit->stats;
            printf("[jit] vblank %llu: blocks +%llu (recompiles +%llu) insns +%llu code +%llu KB flushes +%llu (last at %llu KB, "
                   "%llu blocks) largest %llu B at %08llx\n",
                   (unsigned long long)m.vblanks, (unsigned long long)(s.blocks - p.blocks),
                   (unsigned long long)(s.recompiles - p.recompiles), (unsigned long long)(s.block_insns - p.block_insns),
                   (unsigned long long)((s.code_bytes - p.code_bytes) >> 10), (unsigned long long)(s.flushes - p.flushes),
                   (unsigned long long)(s.flush_used >> 10), (unsigned long long)s.flush_blocks,
                   (unsigned long long)s.max_block_bytes, (unsigned long long)s.max_block_eip);
            fflush(stdout);
            p = s;
        }
    }
    int rc = m.run(end);
    if (getenv("OLIVE_MXCSR"))
        for (auto &t : m.threads) printf("[host] thread %u mxcsr %08x fcw %04x\n", t->id, t->cpu.mxcsr, t->cpu.fpu.cw);
    if (gpu_thread) {
        m.gpu.quiesce();
        m.gpu.gpu_thread_stop();
        gpu.join();
        printf("[host] GPU thread: %llu runs, %llu yields, %llu vblanks, %llu CPU lock waits\n", (unsigned long long)m.gpu.gpu_runs,
               (unsigned long long)m.gpu.gpu_yields, (unsigned long long)m.gpu.gpu_vblanks, (unsigned long long)m.gpu.cpu_lock_waits);
    }
    if (wav) { wav_drain(m); wav_header(wav, wav_bytes); fclose(wav); printf("[host] wav: %llu bytes -> %s\n", (unsigned long long)wav_bytes, wav_path.c_str()); }
    if (getenv("OLIVE_VTXPROF"))
        printf("[host] vertex stage split: fetch %.0f ns, transform %.0f ns per vertex\n",
               m.gpu.vertices ? (double)m.gpu.fetch_ticks / m.gpu.vertices : 0.0, m.gpu.vertices ? (double)m.gpu.program_ticks / m.gpu.vertices : 0.0);
    if (getenv("OLIVE_VTXPROF"))
        printf("[host] vertex stage: %llu vertices (%llu program, %llu insns each) in %.1f ms = %.0f ns each\n",
               (unsigned long long)m.gpu.vertices, (unsigned long long)m.gpu.vp_vertices,
               (unsigned long long)(m.gpu.vp_vertices ? m.gpu.vp_insns / m.gpu.vp_vertices : 0), m.gpu.vertex_ticks / 1e6,
               m.gpu.vertices ? (double)m.gpu.vertex_ticks / m.gpu.vertices : 0.0);
    printf("[host] apu: %llu frames, %llu samples mixed, %llu non-zero, %zu voices seen\n", (unsigned long long)m.apu_frames_,
           (unsigned long long)m.apu_words, (unsigned long long)m.apu_nonzero, m.apu_voices_.size());
    printf("[host] apu capture: %llu jobs, %llu bytes, %llu runs not fitting, %llu bytes read live\n", (unsigned long long)m.apu_cap_jobs,
           (unsigned long long)m.apu_cap_bytes, (unsigned long long)m.apu_cap_full, (unsigned long long)m.apu_cap_miss);
    if (m.gpu.method_hist) {  // OLIVE_METHODHIST: the most called methods
        std::vector<std::pair<uint64_t, uint32_t>> top;
        for (uint32_t i = 0; i < 0x800; i++)
            if (m.gpu.method_hist_calls[i]) top.push_back({m.gpu.method_hist_calls[i], i << 2});
        std::sort(top.rbegin(), top.rend());
        for (size_t i = 0; i < top.size() && i < 30; i++)
            printf("[host] method %04x %llu calls\n", top[i].second, (unsigned long long)top[i].first);
    }
    if (modestat) {
        std::vector<std::pair<uint64_t, uint64_t>> top;
        for (auto &kv : modes) top.push_back({kv.second.second, kv.first});
        std::sort(top.rbegin(), top.rend());
        for (auto &t : top)
            printf("[host] modes %02x %02x %02x %02x dotmap %03x inputs %02x surface %04x: %llu draws, %llu triangles\n",
                   (unsigned)(t.second & 31), (unsigned)((t.second >> 5) & 31), (unsigned)((t.second >> 10) & 31),
                   (unsigned)((t.second >> 15) & 31), (unsigned)((t.second >> 20) & 0xFFF), (unsigned)((t.second >> 32) & 0xFF),
                   (unsigned)((t.second >> 40) & 0xFFFF), (unsigned long long)modes[t.second].first, (unsigned long long)t.first);
    }
    if (texstat) {
        printf("[host] texstat: %llu draws, %llu evictions, %zu cached, %llu KB\n", (unsigned long long)ts.draw_no,
               (unsigned long long)ts.evictions, ts.cache.size(), (unsigned long long)(ts.bytes >> 10));
        for (auto &kv : ts.fmt)
            printf("[host] texfmt %02x: %llu misses (fresh %llu, changed %llu, evicted %llu), %llu ktexels, %.1f ms, path %x\n",
                   kv.first, (unsigned long long)kv.second.miss, (unsigned long long)kv.second.fresh,
                   (unsigned long long)kv.second.changed, (unsigned long long)kv.second.evicted,
                   (unsigned long long)(kv.second.texels / 1000), kv.second.ns / 1e6, kv.second.path);
        std::vector<std::pair<uint64_t, std::array<uint64_t, 4>>> top;
        for (auto &kv : ts.seen) top.push_back({kv.second, kv.first});
        std::sort(top.rbegin(), top.rend());
        for (size_t i = 0; i < top.size() && i < 12; i++)
            printf("[host] texmiss %llu x base %08llx fmt %08llx %llux%llu\n", (unsigned long long)top[i].first,
                   (unsigned long long)top[i].second[0], (unsigned long long)top[i].second[1],
                   (unsigned long long)(top[i].second[2] >> 32), (unsigned long long)(top[i].second[2] & 0xFFFFFFFF));
    }
    printf("[host] gpu: %llu methods, %llu triangles, %llu pixels; pcm: %llu samples, hash %08x\n",
           (unsigned long long)m.gpu.methods, (unsigned long long)m.gpu.triangles, (unsigned long long)m.gpu.pixels,
           (unsigned long long)m.ac97.words, m.ac97.hash);
    return rc;
}
