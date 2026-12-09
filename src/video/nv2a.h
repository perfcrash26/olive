// NV2A (Xbox GPU) register model, MMIO at 0xFD000000.
// Display side: PMC interrupts, PCRTC (framebuffer start, vertical blank), PFB, the DAC palette.
// Command side: PRAMIN instance memory, the PFIFO DMA pusher (runs synchronously when the CPU moves the put pointer,
// so results are deterministic), RAMHT object lookup and PGRAPH method dispatch (pgraph.cpp).
// Unknown registers keep the last written value.
#pragma once
#include <math.h>
#include <stdint.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace olive {

constexpr uint32_t NV2A_BASE = 0xFD000000u, NV2A_SIZE = 0x01000000u;

class Nv2a;

// a transformed vertex as the rasterizer sees it
enum { NV_A_D0, NV_A_D1, NV_A_B0, NV_A_B1, NV_A_FOG, NV_A_T0, NV_NATTR = NV_A_T0 + 4 };  // interpolated outputs
struct Nv2aVtx {
    int32_t x, y;  // screen position in 1/16 pixel
    float z, w;    // depth in surface units (0 .. 0xFFFF / 0xFFFFFF), clip w
    float a[NV_NATTR][4];
};

// Optional hardware renderer (Wii U GX2, nv2a_gx2.cpp). Without one, the software renderer draws everything.
class Nv2aHw {
public:
    virtual ~Nv2aHw() = default;
    // draw culled triangles (3 vertices each) with the current PGRAPH state; false: unsupported, use software
    virtual bool draw(Nv2a &gpu, const std::vector<Nv2aVtx> &tris) = 0;
    // draw a primitive (BEGIN_END mode prim) from n vertices' untransformed program inputs (64 floats each), running
    // the current vertex program on the GPU; false: not taken (the CPU transforms them as usual)
    virtual bool draw_program(Nv2a &gpu, const float *in, size_t n, unsigned prim)
    {
        (void)gpu, (void)in, (void)n, (void)prim;
        return false;
    }
    // draw a primitive from n indices into the vertex arrays (ARRAY_ELEMENT / DRAW_ARRAYS), reading the arrays
    // themselves on the GPU; false: not taken (the indices are fetched and drawn as usual)
    // (imin / imax: the smallest and largest index, found by the parser)
    virtual bool draw_arrays(Nv2a &gpu, const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax)
    {
        (void)gpu, (void)idx, (void)n, (void)prim, (void)imin, (void)imax;
        return false;
    }
    // the GPU finished: its writes to guest RAM are visible to the CPU
    virtual void sync() = 0;
    virtual bool pending() const = 0;
    // the zeta surface was cleared: depth and/or stencil to the Z24S8 value zstencil
    virtual void clear_zeta(Nv2a &gpu, uint32_t zstencil, bool depth, bool stencil) = 0;
    // clear the colour surface's rectangle x0..x1, y0..y1 (inclusive, already clipped) to the 32-bit value c
    // (guest byte order), writing only the bytes in mask m; false: not a surface the backend renders (CPU clears)
    // the pusher stopped: submit what is queued (draws no longer flush one by one)
    virtual void kick() {}
    // occlusion queries: the samples counted on the GPU since the last take (it waits for them itself: no write-back
    // of the targets), and dropping the ones begun before a CLEAR_REPORT_VALUE
    virtual uint32_t occlusion_take() { return 0; }
    virtual uint64_t gpu_wait_ticks() const { return 0; }  // time spent waiting for the GPU hardware (GX2DrawDone: queries, syncs)
    virtual void occlusion_clear() {}
    virtual bool clear_color(Nv2a &gpu, int x0, int y0, int x1, int y1, uint32_t c, uint32_t m)
    {
        (void)gpu, (void)x0, (void)y0, (void)x1, (void)y1, (void)c, (void)m;
        return false;
    }
    // guest RAM [lo, hi) overlaps a surface the backend renders (its results reach RAM at sync); true if unsure
    virtual bool target_overlap(uint32_t lo, uint32_t hi) const { (void)lo, (void)hi; return true; }
    // a swizzled R5G6B5 target that is exactly guest RAM [lo, hi) cleared to one 16-bit value on its tiled copy
    virtual bool clear_whole16(uint32_t lo, uint32_t hi, uint32_t c16) { (void)lo, (void)hi, (void)c16; return false; }
};

class Nv2a {
public:
    Nv2aHw *hw = nullptr;
    friend class Gx2Renderer;
    Nv2a();
    uint32_t read(uint32_t off, unsigned size);
    void write(uint32_t off, unsigned size, uint32_t val);

    // guest RAM (physical, little-endian bytes) for DMA; time source in nanoseconds (PTIMER)
    uint8_t *ram = nullptr;
    uint32_t ram_size = 0;
    std::function<uint64_t()> now_ns;
    // profiling (optional host clock, any unit): time in vertex transforms and in primitive flushes (with the
    // hardware draw), vertices transformed
    uint64_t (*prof_clock)() = nullptr;
    // hardware backend: bring rendered pixels back to guest RAM each time the pusher stops (the guest may read
    // them right away), or only at vertical blanks (and the explicit points: blits, clears, reports, states).
    // The console app sets false (per vblank); the Wii U suite keeps true (its GX2 gates compare frames read back
    // after each kick). A deferred zeta clear reaches guest RAM only when something reads guest zeta (software
    // rasterizer, blits, save states): the hardware backend keeps its own depth buffer
    bool sync_each_kick = true;
    uint64_t gpu_vs_vertices = 0;
    uint64_t direct_draws = 0, direct_vertices = 0, direct_fallbacks = 0;
    void flush_vertex_batch() { undirect(); if (!vbatch_.empty()) run_vertex_batch(); }  // before save states
    uint64_t hw_clears = 0, sw_clears = 0, sw_fallbacks = 0;
    uint32_t sw_clear_fmt = 0, sw_clear_param = 0;  // the last CPU colour clear: surface format word, CLEAR parameter
    // frames the guest finished: FLIP_INCREMENT_WRITE (D3D's present), and display start changes (titles that flip by
    // moving the scanout address): the game's own frame rate, unlike vblanks (a game may skip frames)
    std::atomic<uint32_t> guest_flips{0}, scanout_changes{0};  // 32-bit: no 64-bit atomics on the 750 (deltas wrap safely)
    uint64_t zeta_fill_ticks = 0, hw_clear_ticks = 0;  // prof_clock: guest-RAM zeta fills, backend colour clears
    uint64_t vp_vertices = 0, vp_insns = 0, ff_vertices = 0, ff_lit = 0;  // vertex stage mix (profiling)
    // guest RAM write watch (the JIT's, when there is one): the hardware backend's texture cache skips re-hashing a
    // texture whose pages were not written since it was last read. Host-side writers report their writes.
    struct RamWatch {
        void *ctx = nullptr;
        void (*arm)(void *, uint32_t off, uint32_t len) = nullptr;
        uint64_t (*stamp)(void *, uint32_t off, uint32_t len) = nullptr;
        void (*bump)(void *, uint32_t off, uint32_t len) = nullptr;
        void (*rearm)(void *, uint32_t off, uint32_t len) = nullptr;  // bump and arm again in one step
    };
    RamWatch *ram_watch = nullptr;
    void ram_written(uint32_t addr, uint32_t len)
    {
        if (ram_watch && len) ram_watch->bump(ram_watch->ctx, addr & (ram_size - 1), len);
    }
    uint32_t kelvin(uint32_t method) const { return kelvin_[(method & 0x1FFF) >> 2]; }  // last NV097 method value
    // the bytes the current colour (zeta) surface spans from base, rows 0..y1 (swizzled: the whole surface)
    uint32_t surface_span(uint32_t pitch, unsigned bpp, int y1) const;  // sw_fallbacks: batches the backend refused
    uint64_t fetch_ticks = 0, program_ticks = 0;  // inside the vertex stage (prof_clock): attribute fetch, transform
    uint64_t finish_ticks = 0;  // batched programs: the per-vertex finish (divide, viewport, fog, into the primitive)
    uint64_t vertex_ticks = 0, flush_ticks = 0, vertices = 0, pusher_ticks = 0;  // pusher: all command processing
    // checklist N1.1: GPU-thread time spent while the emulator thread drains (quiesce): in draws, in the whole pusher
    std::atomic<bool> draining_{false};
    uint64_t flush_ticks_dr = 0, pusher_ticks_dr = 0, drain_wall_ticks = 0;
    // drains with the GPU split: the two phases (parser idle, then the submitter through the completions), and the
    // submitter meanwhile: its time per ring record type and its waits on the GPU hardware (DRAINSUB line)
    uint64_t drain_parser_ticks = 0, drain_sub_ticks = 0, sub_dr_ticks[16] = {}, sub_dr_n[16] = {}, sub_dr_gpuwait_ticks = 0;
    void prof_draw(uint64_t d) { flush_ticks += d; if (draining_.load(std::memory_order_relaxed)) flush_ticks_dr += d; }
    uint64_t mmio_reads = 0, mmio_writes = 0;  // register accesses (counted with prof_clock set)
    std::unordered_map<uint32_t, uint64_t> read_offsets;  // reads per register offset (profiling)
    // methods by group (with prof_clock): time in the handler (BEGIN_END includes the flush and the hardware draw,
    // ARRAYS/VTXDATA the vertex stage) and calls. The rest of pusher_ticks is the command-stream loop itself.
    enum MethodGroup { MG_BEGIN_END, MG_ARRAYS, MG_VTXDATA, MG_XFORM, MG_TEXTURE, MG_OBJECT, MG_OTHER, MG_N };
    static const char *method_group_name(int g);
    static int method_group(uint32_t method);
    static bool plain_method(uint32_t m);            // kelvin_method only stores and marks it (D5b)
    enum KelvinKind { KK_SPECIAL, KK_STORE, KK_ROW, KK_ARRAY, KK_INLINE, KK_OTHER };  // P1 kelvin runs (kelvin_kind)
    static int kelvin_kind(uint32_t m);
    static int fixed_row(uint32_t method);  // render_method's transform-constant row of a matrix / vector method, or -1
    uint64_t method_ticks[MG_N] = {}, method_calls[MG_N] = {};
    uint64_t method_hist_ticks[0x800] = {}, method_hist_calls[0x800] = {};  // per method ((method & 0x1FFC) >> 2)
    bool method_hist = false;  // fill them (32 KB of counters touched per method: profiling runs only)

    // a vertical blank happened (number: the machine's vblank count); returns true if it raises the GPU interrupt line
    bool vblank(uint64_t number = 0);
    bool irq_pending();
    // true once after a new interrupt source became pending (or the line was re-enabled with one pending)
    bool take_irq_edge();

    uint32_t fb_start() const { return fb_start_.load(std::memory_order_relaxed); }
    // PVIDEO (the video overlay, NV_PVIDEO at 0x8000): buffer 0 as the guest last programmed it (D3D UpdateOverlay).
    // Scanout composites it over the frame buffer (YUV 4:2:2), inside the output rectangle, where the frame buffer
    // holds the colour key when keying is on. active is false when the guest stopped it or never started it.
    struct Overlay {
        bool active = false, uyvy = false, keyed = false;
        uint32_t addr = 0, pitch = 0, in_w = 0, in_h = 0, out_x = 0, out_y = 0, out_w = 0, out_h = 0, key = 0;
        uint32_t s0 = 0, t0 = 0, ds_dx = 0, dt_dy = 0;  // in-point (S 12.4, T 12.3 texels) and steps (20-bit fraction)
    };
    Overlay overlay() const;

    // ---- stage 2a: threaded GPU. With `threaded`, the pusher, PGRAPH and the hardware backend run on the thread
    // in gpu_thread_loop (on the Wii U the core that owns GX2). The CPU side (read, write, vblank, interrupts) takes
    // the lock, a PUT write only queues the pusher, and the pusher steps aside between words while the CPU waits for
    // the lock. Vertical blanks are queued too: the GPU thread brings rendered pixels back to guest RAM, applies a
    // waiting zeta clear and calls on_gpu_vblank. Guest-visible GPU timing is no longer deterministic (as on a real
    // Xbox); without `threaded` everything runs inline on the CPU thread as before.
    bool threaded = false;
    void gpu_thread_loop();  // until gpu_thread_stop; returns with the lock released
    void gpu_thread_stop();
    // CPU side: wait until the GPU thread has nothing queued. why (statistics): Q_IDLE every guest thread waits,
    // Q_SPIN a busy-waiting thread (spin skip), Q_STATUS a GPU status register read, Q_OTHER save states and tests
    enum { Q_IDLE, Q_SPIN, Q_STATUS, Q_OTHER, Q_N };
    void quiesce(unsigned why = Q_OTHER);
    uint64_t q_ticks[Q_N] = {}, q_n[Q_N] = {}, q_bytes[Q_N] = {};  // per cause: time, count, bytes queued at the start
    uint64_t kicks = 0, kick_bytes = 0, kick_max = 0;                // PUT writes (guest kicks) and the bytes they hand over
    uint32_t put_lo = ~0u, put_hi = 0;  // I7: the PUT values seen in a report interval (the push buffer ring the CPU writes)
    uint32_t kick_put = 0;
    uint64_t put_wakes = 0, gpu_sleeps = 0;                          // PUT writes that had to wake the GPU thread; its idle waits
    // pipelined frames (Machine::gpu_pipeline, checklist A): guest time may skip ahead while the GPU thread still draws
    // the last frame; at a new frame end the CPU waits for the previous one (one frame in flight), and guest
    // time runs at most pipe_vblanks vblanks past an unfinished frame. pipeline_skip_ok: true = skip now (after any wait),
    // false = drain
    bool pipeline_skip_ok(unsigned why, uint64_t vblank);
    // D5b parser batch (markers nomethodsamp, noctxcache, noplainrun, noxformrun, nodirtyfast: the old paths)
    bool method_samp = true;  // per-method timing on 1 call in 16 (scaled), not every call
    bool ctx_cache = true;    // the context-switch registers copied only when the subchannel changes
    bool plain_run = true;    // runs of plain state methods stored in the pusher, without the method calls
    bool xform_run = true;    // program / constant runs: unchanged words leave dirty marks and generations alone
    bool dirty_fast = true;   // the split's dirty-state scan without libgcc popcount / ctz calls
    bool kelvin_run = true;   // P1 (marker nokelvinrun): the other Kelvin methods of a header through the kind table
    bool mark_changed = true; // P3 (marker nomarkchanged): Kelvin words marked for the split only when they differ from the last sent
    uint8_t kk_[0x800];       // P1b: kelvin_kind per method, and fixed_row (-1 none), filled once by the constructor
    int8_t krow_[0x800];
    uint64_t kelvin_words = 0;  // P1 counter (PUSHFAST line)
    uint64_t plain_words = 0, xform_words = 0, xform_same = 0;  // D5b counters (PUSHFAST line)
    bool inline_fast = true;  // O6 (marker noinlinefast): inline-array layout cached per format, float attributes copied
    uint64_t inline_words = 0, inline_verts = 0;  // O6 counters (PUSHFAST line)
    // F4 round-trip latency (LAT line; prof_clock only; 32-bit time-base stamps, differences only)
    uint64_t lat_pwake_ticks = 0, lat_pwake_n = 0;  // PUT write / kick -> the parser runs (it was asleep)
    uint64_t lat_back_ticks = 0, lat_back_n = 0;    // the parser goes idle -> the draining emulator thread resumes
    uint64_t lat_swake_ticks = 0, lat_swake_n = 0;  // a record queued -> the submitter runs (it was asleep)
    uint64_t lat_wwake_ticks = 0, lat_wwake_n = 0;  // a record done -> a split_wait_done waiter resumes
    uint64_t lat_pdr_ticks = 0, lat_pdr_n = 0;      // the parser's own submitter waits while the emulator drains
    std::atomic<uint32_t> pwake_t_{0}, idle_t_{0};
    // G1: the parser's time by stage while the emulator drains (DRAINSTAGE line), and what the drain found
    uint64_t dstage_ticks[16] = {};
    uint64_t dq_n = 0, dq_busy0 = 0, dq_work0 = 0, dq_vbl0 = 0, dq_lock_ticks = 0;
    uint32_t pstage_t_ = 0;
    std::atomic<uint32_t> drain_t0_{0};
    void pstage(int s)  // parser_stage_ through here: charges the old stage's time inside a drain
    {
        if (prof_clock) {
            const uint32_t now = (uint32_t)prof_clock();
            if (draining_.load(std::memory_order_relaxed)) {
                uint32_t from = pstage_t_;
                const uint32_t d0 = drain_t0_.load(std::memory_order_relaxed);
                if ((int32_t)(d0 - from) > 0) from = d0;
                if ((int32_t)(now - from) > 0) dstage_ticks[parser_stage_ & 15] += now - from;
            }
            pstage_t_ = now;
        }
        parser_stage_ = s;
    }
    bool no_flip_stall = false;  // O2a experiment (marker noflipstall): FLIP_STALL never stalls the pusher (not exact)
    // O2b (default; marker noflipoverlap): FLIP_STALL does not stall while a flip is pending; instead the buffer on screen is held:
    // the renderer does not write it back to guest RAM (present and the display hash keep the old frame) until the
    // guest's vblank handler flips (READ_3D) or the scanout moves. Double buffering only (flip modulo 2)
    bool flip_overlap = true;  // default since the P kit (Halo -17.2 %, hashes and menu identical); marker noflipoverlap
    uint64_t flip_holds = 0, flip_releases = 0;
    // N5 / O3: GPU interrupt edge -> delivery to the guest (take_irq_edge), and how long the pusher stays stopped on a
    // pending interrupt (2) or PGRAPH FIFO off (3) before it moves again
    uint64_t irq_lat_ticks = 0, irq_lat_n = 0, stopped_ticks[4] = {}, stopped_n[4] = {};
    std::atomic<uint32_t> edge_t_{0};
    uint32_t stop_kind_ = 0, stop_t_ = 0;
    bool trap_nowait = false;  // D1 experiment (marker trapnowait): MvC2 signal-only traps (5, command 1) skip the submitter wait
    bool gceil_nodraw = false;  // G ceiling (marker gceilnodraw): the submitter skips every draw record (timing only)
    unsigned pipe_vblanks = 2;  // how many vblanks guest time may run past an unfinished frame
    uint64_t pipe_skips = 0, pipe_waits = 0, pipe_wait_ticks = 0;
    uint64_t pipe_calls = 0, pipe_same_hit = 0, pipe_same_ahead = 0, pipe_drains = 0;  // every return path (diagnosis)
    std::atomic<uint32_t> mark_put_{0};
    std::atomic<bool> mark_hit_{true};
    bool mark_valid_ = false;
    uint64_t mark_vb_ = 0;
    // the GPU thread has queued work (no lock): an idle guest waits for it rather than skip virtual time ahead
    // (false while no GPU thread runs, e.g. parked for the HOME menu: nothing would finish it)
    bool gpu_busy() const
    {
        return threaded && ((__atomic_load_n(&running_, __ATOMIC_ACQUIRE) && __atomic_load_n(&busy_, __ATOMIC_ACQUIRE)) || split_completions_pending());  // draws alone do not keep an idle guest waiting (audit P1)
    }
    std::function<void()> on_gpu_vblank;  // GPU thread, lock not held: present the frame
    uint64_t gpu_vblank_no = 0;           // the vblank number on_gpu_vblank is for
    uint64_t gpu_yields = 0, gpu_vblanks = 0, gpu_runs = 0, cpu_lock_waits = 0, status_waits = 0;  // statistics
    // with prof_clock: the GPU thread's time out of its idle wait (busy), the CPU side's time waiting for the lock
    // and for the GPU to drain (quiesce: an idle guest, status registers, save states)
    uint64_t gpu_busy_ticks = 0, cpu_lock_ticks = 0, cpu_quiesce_ticks = 0;
    // the GPU thread out of the pusher (prof_clock): the vblank write-back (sync + zeta), the present (on_gpu_vblank),
    // spinning while a CPU access holds the lock
    uint64_t gpu_vsync_ticks = 0, gpu_present_ticks = 0, gpu_cpuwait_ticks = 0;
    // lock waits by what the CPU side wanted (register offset; 1 = vblank, 2 = irq check, 3 = stop): count, ticks
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> lock_waits_at;
    uint8_t palette[256][3] = {};

    // ---- B1 (content marker gpusplit, nv2a_split.cpp): the backend runs on a second thread, the submitter, which
    // owns GX2. The parser (the GPU thread: pusher, methods, this object's state) queues draws, clears, reports,
    // semaphore releases, kicks, syncs and vblanks into a ring, in stream order; before each record it sends the
    // state words written since the last one (kelvin_, vp_, vc_, inline_attr_), and the submitter applies them to a
    // shadow Nv2a and runs the backend on it. Guest-visible completions (reports, semaphores) are written by the
    // submitter, so the guest sees them only after everything before them was drawn.
    struct Split;
    void split_enable(Nv2a &shadow, uint32_t ring_words = 2u << 20);  // before the threads start
    bool split_on() const { return split_ != nullptr; }
    // the submitter thread: runs records until `stop` is set and the parser has stopped with nothing queued
    void split_submit_loop(volatile bool &stop);
    bool split_busy() const;    // records queued or running
    void split_wait_idle();     // parser / CPU side (the parser stepped aside): every queued record has run
    void split_wait_done(uint32_t want, bool from_parser = false);  // until `want` records have run
    void split_sync();          // the backend's results in guest RAM (a sync record, then wait)
    bool split_completions_pending() const;  // a queued report / semaphore / sync has not run yet
    void split_wait_completions();           // until the last queued one ran (idle guests: audit P1)
    void split_wait_unlocked(uint32_t want);  // split_wait_done, dropping mx_ when the parser holds it
    void split_wait_idle_unlocked();
    bool parser_in_pusher_ = false;          // the parser runs run_pusher holding mx_ (threaded)
    void backend_sync() { hw_sync_if_pending(); }  // save states, gates: GPU-rendered pixels in guest RAM
    void split_resync();        // every state word to the shadow again (after a save state load)
    void split_wake();          // wake every split waiter (stop, park, parser end)
    int split_debug(char *b, size_t n) const;  // one line: submitter / ring / parser state (PARK)
    volatile uint32_t split_exec_type = 0xFF;  // the record type the submitter runs (0xFF: none)
    volatile int parser_stage_ = 0;  // PARK line: 1 CPU-access wait, 2 frame bound, 3 relock, 4 pusher, 5 idle, 6 pusher sync wait,
                                     // 7 vblank handling, 8 loop, 9 woken (G1)
    enum PSync { PS_BLIT, PS_SWCLEAR, PS_SWTRIS, PS_TRAP, PS_OTHER, PS_N };  // why the parser waited for the submitter
    uint64_t psync_n[PS_N] = {}, psync_ticks[PS_N] = {};
    uint64_t trap_dr_n = 0, trap_dr_ticks = 0;  // trap waits that end while the CPU drains (PSYNC line)
    // marker trapprof (B3): per signal trap the submitter's backlog (records queued) and the parser's wait (histogram
    // < 0.25 / 0.5 / 1 / 2 / 4 / 8 / 16 / >= 16 ms), and the submitter's work by record type while a trap waits
    bool trapprof = false;
    uint64_t prof_ticks_per_ms = 1000000;  // prof_clock's rate (host ns; the Wii U sets its time base)
    std::atomic<bool> trap_waiting_{false};
    uint64_t tp_n = 0, tp_waited = 0, tp_backlog = 0, tp_backlog_max = 0, tp_hist[8] = {}, tp_hist_ticks[8] = {};
    uint64_t sub_tw_ticks[16] = {}, sub_tw_n[16] = {}, sub_tw_gpuwait_ticks = 0;
    uint32_t split_backlog() const;  // records queued but not yet run (0 without the split)
    uint64_t split_records = 0, split_state_words = 0, split_waits = 0, split_wait_ticks = 0, split_full_waits = 0;
    uint64_t split_late_refusals = 0, split_too_big = 0, split_sub_busy_ticks = 0;
    uint64_t split_dropped = 0;  // GX2 records dropped while parking
    // P0 (parser plan): dirty state words marked when a record scans them, draw-program records / vertices / the
    // vertex inputs the program reads (summed per vertex: the floats a packed record would carry / 4)
    uint64_t split_dirty_marked = 0, split_prog_recs = 0, split_prog_verts = 0, split_prog_inputs = 0;
    mutable uint16_t prog_inputs_ = 0;  // program_gpu_ok: the inputs the current program reads
    uint64_t split_late_by[16] = {};  // late refusals by record type (2 arrays, 3 program, 4 tris, 6 colour clear)
    const Nv2a *ramin_src = nullptr;  // a shadow reads the parser's PRAMIN

    static constexpr uint32_t PMC_BOOT_0 = 0x000000, PMC_INTR_0 = 0x000100, PMC_INTR_EN_0 = 0x000140,
                              PFB_CSTATUS = 0x10020C, PCRTC_INTR = 0x600100, PCRTC_INTR_EN = 0x600140,
                              PCRTC_START = 0x600800, PCIO_CRTC_STATUS = 0x6013DA, DAC_WRITE_ADDR = 0x6813C8,
                              DAC_DATA = 0x6813C9;

    // statistics (gates / tracing)
    uint64_t methods = 0, pushed_words = 0;
    // O1 (DRAINPUSH line): what the pusher does while the emulator drains, and why its runs stop
    // T3 offline check: jumps and subroutine calls in the command stream, the words run inside called buffers, and
    // the physical range commands were read from (DMA base + GET)
    uint64_t pb_jumps = 0, pb_calls = 0, pb_call_words = 0;
    // option 2 sizing (marker pstate): plain / store-kind state writes, those that restate the value, by method
    bool pstate_count = false;
    uint64_t pstate_writes = 0, pstate_same = 0;
    uint32_t pstate_same_by[0x800] = {};
    uint32_t pb_sub_start = 0, pb_lo = 0xFFFFFFFFu, pb_hi = 0;
    uint64_t pushed_words_dr = 0, method_ticks_dr[8] = {}, push_runs = 0, push_runs_dr = 0;
    uint64_t push_stop[6] = {}, push_stop_dr[6] = {};  // caught up, flip wait, PGRAPH FIFO off, PGRAPH error, CPU yield, entry off
    template <class A> void state(A &a);  // save states (savestate.cpp)

private:
    std::unordered_map<uint32_t, uint32_t> regs_;
    uint32_t reg(uint32_t off) const { auto it = regs_.find(off); return it == regs_.end() ? 0 : it->second; }
    // PVIDEO's registers again, read without the lock by overlay() (the present runs on the GX2 thread, unlocked)
    uint32_t pvideo_[0x1000 / 4] = {};
    uint32_t pv(uint32_t off) const { return __atomic_load_n(&pvideo_[(off & 0xFFF) >> 2], __ATOMIC_RELAXED); }
    void pvideo_resync() { for (uint32_t o = 0; o < 0x1000; o += 4) __atomic_store_n(&pvideo_[o >> 2], reg(0x8000 + o), __ATOMIC_RELAXED); }
    unsigned dac_index_ = 0, dac_comp_ = 0;
    bool in_vblank_ = false, edge_ = false;
    // edge_ is read without the lock (take_irq_edge's fast path, every scheduler tick)
    void set_edge(bool v)
    {
        if (v && prof_clock) { uint32_t z = 0; edge_t_.compare_exchange_strong(z, (uint32_t)prof_clock() | 1); }  // N5
        __atomic_store_n(&edge_, v, __ATOMIC_RELAXED);
    }
    std::atomic<uint32_t> fb_start_{0};  // PCRTC_START, readable from any thread
    // threaded mode
    std::mutex mx_;
    std::condition_variable cv_work_, cv_idle_;
    std::atomic<int> cpu_wants_{0};  // CPU threads waiting for mx_: the GPU thread steps aside
    bool work_ = false, stop_ = false, idle_ = true, yielded_ = false;
    bool vblank_req_ = false;
    bool busy_ = false;  // work_ or vblank_req_ or a run in progress (atomic access)
    bool running_ = false;  // inside gpu_thread_loop (atomic access)
    bool sleeping_ = false;  // the GPU thread is about to wait or waits for work (seq_cst: PUT writes skip the lock)
    uint32_t put_now() { return __atomic_load_n(&pf(0x1240), __ATOMIC_SEQ_CST); }  // PF_CACHE1_DMA_PUT
    bool pusher_ready();  // run_pusher would process a word
    uint64_t vblank_no_ = 0;
    uint64_t now_snap_ = 0;  // guest time at the last CPU access (the GPU thread's report timestamps)
    struct CpuLock {
        Nv2a &g;
        explicit CpuLock(Nv2a &n, uint32_t what = 0);
        ~CpuLock();
    };
    uint32_t read_locked(uint32_t off, unsigned size);
    void write_locked(uint32_t off, unsigned size, uint32_t val);
    bool irq_pending_locked() const;
    void kick_pusher();  // the pusher may have work: run it (inline) or wake the GPU thread
    uint64_t report_time() { return threaded ? now_snap_ : now_ns ? now_ns() : 0; }

    // ---- B1 split, parser side: dirty state words (flat index: kelvin_ 0..2047, vp_ 2048.., vc_ 2592..,
    // inline_attr_ 3360..3423) and the record helpers
    Split *split_ = nullptr;
    static constexpr uint32_t SW_VP = 2048, SW_VC = 2048 + 136 * 4, SW_IA = SW_VC + 192 * 4, SW_N = SW_IA + 64;
    uint32_t sdirty_[(SW_N + 31) / 32] = {};
    bool sdirty_any_ = false;
    std::vector<uint32_t> ssent_;  // the last value sent per state word (only changes go to the shadow)
    void sdirty(uint32_t i) { if (split_) sdirty_[i >> 5] |= 1u << (i & 31), sdirty_any_ = true; }
    // P3: a Kelvin word is marked only when it differs from the value last sent (a clear bit then always means
    // value == ssent_, which the record scan relied on anyway). Callers store first. ARRAY_ELEMENT16 / 32 keep the
    // unconditional mark: the element run writes them without one (marker nomarkchanged: always mark)
    void sdirty_k(uint32_t method)
    {
        const uint32_t i = (method & 0x1FFC) >> 2;
        if (split_ && (kelvin_[i] != ssent_[i] || !mark_changed || (i & ~2u) == (0x1800u >> 2)))
            sdirty_[i >> 5] |= 1u << (i & 31), sdirty_any_ = true;
    }
    void sdirty_ia(unsigned a) { for (unsigned c = 0; c < 4; c++) sdirty(SW_IA + a * 4 + c); }
    uint32_t *state_word(uint32_t i);
    uint32_t *split_rec(uint32_t type, uint32_t words);  // reserve a record (state words sent first); then commit
    void split_commit();
    bool split_draw_arrays(const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax);
    bool split_draw_program(const float *in, size_t n, unsigned prim);
    bool split_draw_tris(const std::vector<Nv2aVtx> &tris);
    void split_simple(uint32_t type, std::initializer_list<uint32_t> args);
    void split_occ_clear();
    void split_report(uint32_t at, uint64_t ts);
    void split_semaphore(uint32_t pa, uint32_t v);
    void split_clear_zeta(uint32_t zs, bool depth, bool stencil);
    void split_clear_cpu(uint32_t param, int x0, int y0, int x1, int y1);  // a CPU colour clear, in order on the submitter
    bool split_clear_color(int x0, int y0, int x1, int y1, uint32_t c, uint32_t m);
    void split_kick();
    uint32_t split_vblank(uint64_t number);  // returns the previous vblank's record count to wait for
    void split_exec(const uint32_t *r);  // submitter: one record on this (shadow) object
    void split_exec_stopping(const uint32_t *r);  // submitter while parking: no GX2
    std::vector<Nv2aVtx> split_tris_;    // submitter scratch
    // the backend's results to guest RAM (parser / CPU side); why: PSYNC counters (the parser waiting for the submitter)
    void hw_sync_if_pending(int why = PS_OTHER)
    {
        if (split_) {
            const uint64_t t0 = prof_clock ? prof_clock() : 0;
            split_sync();
            psync_n[why]++;
            if (prof_clock) psync_ticks[why] += prof_clock() - t0;
        } else if (hw && hw->pending()) hw->sync();
    }

    // ---- PRAMIN (1 MB instance memory), PFIFO and PGRAPH register files
    std::vector<uint8_t> ramin_;
    uint32_t pfifo_[0x2000 / 4] = {}, pgraph_[0x2000 / 4] = {};
    uint32_t pfifo_intr_ = 0, pfifo_intr_en_ = 0, pgraph_intr_ = 0, pgraph_intr_en_ = 0;
    uint32_t &pf(uint32_t r) { return pfifo_[(r & 0x1FFF) >> 2]; }
    uint32_t &pg(uint32_t r) { return pgraph_[(r & 0x1FFF) >> 2]; }
    uint32_t ramin32(uint32_t a) const;
    void ramin_w32(uint32_t a, uint32_t v);
    bool pusher_busy_ = false;
    void run_pusher();
    bool pusher_stalled() const;
    // flip ring in NV_PGRAPH_SURFACE (0x710): read index bits 24-26, write 20-22, modulo 28-30
    bool waiting_for_flip_ = false;
    uint32_t flip_get(unsigned shift) const { return (pgraph_[0x710 >> 2] >> shift) & 7; }
    void flip_set(unsigned shift, uint32_t v) { pgraph_[0x710 >> 2] = (pgraph_[0x710 >> 2] & ~(7u << shift)) | (v & 7) << shift; }
    // puller: one method word; false if the word was not consumed
    bool pull(unsigned subch, uint32_t method, uint32_t param);
    bool xform_run_begin(unsigned subch);            // the pusher's fast path for program / constant words
    bool plain_run_begin(unsigned subch);            // the same for plain state methods (D5b)
    void xform_word_fast(uint32_t method, uint32_t param);
    void ctx_switch(unsigned subch);                 // PG_CTX_SWITCH1..5 from the subchannel's cache
    static int method_group_slow(uint32_t m);
    int ctx_sub_ = -1;                               // the subchannel they hold (-1: unknown)
    uint32_t samp_n_ = 0;
    bool elem_run_begin(unsigned subch);             // the same for index words into a direct batch
    void xform_word(uint32_t method, uint32_t param);
    void raise_pgraph(uint32_t bits);

    // ---- PGRAPH (pgraph.cpp)
    struct Sub { uint32_t instance = 0, grclass = 0; };
    Sub sub_[8];
    uint32_t kelvin_[0x2000 / 4] = {};  // last value of each NV097 method
    uint32_t c62_[0x200] = {}, c9f_[0x200] = {}, beta_ = 0;  // 2D: surfaces, image blit, beta
    uint32_t zpass_count_ = 0;  // pixels that passed depth / stencil since CLEAR_REPORT_VALUE
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> clip19_;  // clip rectangle objects: point, size
    void image_blit();
    void pgraph_method(unsigned subch, uint32_t method, uint32_t param);
    void kelvin_method(unsigned subch, uint32_t method, uint32_t param);
    void kelvin_word(unsigned subch, uint32_t method, uint32_t param, unsigned kind);  // P1: one word of a kelvin run (not STORE)
    bool kelvin_run_begin(unsigned subch);
    void clear_surface(uint32_t param);
public:
    // zeta clears in guest RAM are only for the software renderer (a hardware backend keeps its own depth buffer):
    // with a backend they wait here until something reads guest Z (software raster, blits, save states) or the
    // next vertical blank; a newer clear of the same surface and rectangle replaces the waiting one
    void apply_zeta_clear();
    void drop_zeta_clear() { zclear_.clear(); }
    uint64_t zeta_fills = 0, zeta_deferred = 0;
private:
    struct ZetaClear {
        bool on = false;
        uint32_t at = 0, pitch = 0, fmt = 0, z = 0, param = 0;
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    };
    // waiting zeta clears, oldest first (the hardware backend keeps its own depth; guest RAM gets them only when something
    // reads guest zeta). A clear replaces the waiting ones it covers; at most 4 wait (two buffers alternating, MvC2)
    std::vector<ZetaClear> zclear_;
    void zeta_fill(const ZetaClear &c);
    void fill32(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint32_t v);
    // linear rows: the bits of mask m set to v (masked zeta clears, e.g. depth only with the stencil kept)
    void fill32m(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint32_t v, uint32_t m);
    void fill16(uint32_t at, uint32_t pitch, int x0, int x1, int y0, int y1, uint16_t v);
    uint32_t surf_offset(int x, int y, uint32_t pitch, unsigned bpp) const;
    // DMA object (instance in PRAMIN) -> guest physical address and limit
    bool dma_object(uint32_t instance, uint32_t &addr, uint32_t &limit) const;
    uint32_t ram32(uint32_t pa) const;
    void ram_w32(uint32_t pa, uint32_t v);

    // ---- 3D (nv2a_render.cpp): vertex fetch, vertex programs, software rasterizer, combiners
public:
    uint64_t triangles = 0, pixels = 0;
    enum { A_D0 = NV_A_D0, A_D1 = NV_A_D1, A_B0 = NV_A_B0, A_B1 = NV_A_B1, A_FOG = NV_A_FOG, A_T0 = NV_A_T0, NATTR = NV_NATTR };
    using Vtx = Nv2aVtx;

private:
    uint32_t vp_[136][4] = {};  // transform program
    uint32_t vc_[192][4] = {};  // transform constants (float bits)
    uint32_t vc_gen_ = 1;  // bumped by every write to vc_ (the GX2 backend reuses its constant block while it stays)
    uint32_t vc_rows_[6] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u};  // vc_ rows written since the GX2 backend's last block (it clears them)
    uint32_t vp_gen_ = 1;  // bumped by every write to vp_ (the GX2 backend reuses its program hash while it stays)
    void vc_wrote(unsigned row) { vc_gen_++, vc_rows_[row >> 5] |= 1u << (row & 31); }
    void vc_wrote_all() { vc_gen_++; for (uint32_t &w : vc_rows_) w = ~0u; }
    unsigned vp_load_ = 0, vp_word_ = 0, vc_load_ = 0, vc_word_ = 0;
    float inline_attr_[16][4] = {};
    std::vector<Vtx> prim_;
    uint32_t prim_mode_ = 0;
    bool render_method(uint32_t method, uint32_t param);  // false: not a 3D method
    void emit_vertex(uint32_t index);
    void transform_vertex(float in[16][4]);
    bool immediate_attr(uint32_t method, uint32_t param);
    std::vector<uint32_t> inline_buf_;
    void inline_array_word(uint32_t w);
    void inline_array_slow(uint32_t w);              // the old path: layout found again on every word
    void inline_layout();                            // inl_* from the current array formats
    struct InlAttr { uint8_t slot, type, size, at; };  // at: byte offset in the vertex
    InlAttr inl_attr_[16];
    uint32_t inl_fmt_[16];                           // the formats the layout was built from
    unsigned inl_n_ = 0, inl_need_ = 0;              // attributes, bytes per vertex
    bool inl_valid_ = false;
    void fetch_attrs(uint32_t index, float in[16][4]);
    // the enabled array attributes, resolved once (DMA object, offset, stride, format) until array state or
    // PRAMIN changes (fetch_dirty_)
    struct FetchAttr { uint8_t slot, type, size; uint32_t stride, start; };
    FetchAttr fetch_plan_[16];
    unsigned fetch_n_ = 0;
    bool fetch_dirty_ = true;
public:
private:
    void run_program(float in[16][4], Vtx &out);
    // vertex programs over a whole BEGIN/END batch, one instruction at a time across the vertices (the same
    // arithmetic as run_program, decoded once per instruction instead of per vertex)
    std::vector<float> vbatch_;  // queued program inputs, 64 floats per vertex
    std::vector<float> vb_R_, vb_O_;
    std::vector<int> vb_A0_;
    bool vbatch_ok_ = false;  // the current program can run batched (it writes no constants)
    // direct batches: the indices of a BEGIN/END, its vertices not fetched (Nv2aHw::draw_arrays at the END)
    std::vector<uint32_t> didx_;
    bool direct_ = false;
    void undirect();  // fetch and transform the collected indices as usual, and stop collecting
    void run_vertex_batch();
    void finish_program_vertex(const float opos[4], const float (*O)[4], Vtx &out);
    void vertex_fog(Vtx &v);
    bool program_writes_constants() const;
    bool program_gpu_ok() const;  // B1 split: the backend takes this program (as its vp_hash checks)
    bool backend_clear_ok() const;
    // the colour part of CLEAR_SURFACE on the CPU (guest RAM); sync_hw: write the backend's results back first when
    // they overlap the surface (the submitter's in-order path)
    void color_fill(uint32_t param, int x0, int y0, int x1, int y1, Nv2aHw *sync_hw);  // B1 split: Gx2Renderer::clear_color would take this clear (its state checks)
    void run_fixed(float in[16][4], Vtx &out);
    void flush_prims();
    void flush_prims_sw();
    bool hw_capture_ = false;
    std::vector<Vtx> hw_tris_;
    void raster_triangle(const Vtx &a, const Vtx &b, const Vtx &c, bool cull = true);
    void draw_point(const Vtx &v);
    void draw_line(const Vtx &a, const Vtx &b);
    void sample_texture(unsigned stage, const float tc[4], float out[4], int face = -1, bool normalized = false);

public:  // pixel-stage state types (the hardware backend reads them too)
    struct TexView {  // a texture stage's image: where and how its texels are stored
        const uint32_t *t;  // the stage's methods (offset, format, address, control0/1, filter, rect, palette, border)
        uint32_t base;
        unsigned w, h, pitch, bpp, color;
        bool linear_layout, dxt;
        uint32_t address, filter;
        unsigned lw, lh;  // reported size (w, h are the stored image's, larger with a border)
        bool border;
        unsigned d, ld;   // stored / reported slices (volume textures), else 1
    };
    TexView tex_view(unsigned stage);
    // the guest address of an I8 texture's A8R8G8B8 palette (format 0x0B; 256 words), as tex_texel / tex_decode read it
    uint32_t palette_at(const TexView &tv) const;
    void tex_texel(const TexView &tv, int u, int v, float c[4], int p = 0);
    // the whole (2D) image as RGBA8 bytes, exactly what tex_texel gives scaled to 0..255 and rounded, through integer
    // paths (the hardware backend's texture uploads); false for formats it leaves to tex_texel (DXT, depth, YUV, volumes)
    bool tex_decode(const TexView &tv, uint8_t *dst, unsigned dst_pitch);
    bool fast_decode = true;  // tex_decode: one loop per format (false: the generic loop; tests/texdecode compares both)
    bool dxt_fast = true;     // tex_decode: DXT1 / 3 / 5 a block at a time (false: per texel through tex_texel; marker nodxtfast)
    TexView level_view(TexView tv, int level);  // mip level `level` of a (non-linear) texture
    void sample_view(const TexView &tv, const float tc[4], float out[4], bool normalized, bool nearest);
    float lod_[4] = {NAN, NAN, NAN, NAN};
    float zrep_ = NAN;  // DOT_ZW replacement depth (depth buffer units) for the current pixel  // per-stage level of detail for the current pixel (NaN: none, level 0)
    // pixel-stage state decoded once per triangle (also what the hardware backend builds its shaders from)
    struct ShadeSetup {
        unsigned tex_mode[4];
        float fog[4];
        unsigned stages;
        bool mux_msb, final_on, alpha_test, r0a_t0;
        float c0[8][4], c1[8][4], fc0[4], fc1[4];
        uint32_t icw[8][2], ocw[8][2], f0, f1, alpha_func;
        int alpha_ref;
        uint32_t dot_other;  // dot-product stages: RGB mappings (bits 0..11) | other-stage inputs (bits 12..27)
        float eye[3];        // DOT_RFLCT_SPEC_CONST: the eye vector
    };
    void shade_setup(ShadeSetup &s);

private:
    bool shade(const ShadeSetup &s, const float attr[NATTR][4], float out[4]);
};

// O2b: the guest address of the frame buffer held on screen while a flip is pending (0: none); read by the renderer
extern std::atomic<uint32_t> g_flip_hold;
}  // namespace olive
