#include <string.h>
#include "common/ledger.h"
#include "common/log.h"
#include "video/nv2a.h"

#include <array>
#include "video/wait_probe.h"

#include <algorithm>
#include <thread>

#include <stdio.h>
#include <stdlib.h>

// OLIVE_TRACE_NV2A=<n>: print the first n register accesses (stderr), repeated identical reads folded
static int trace_left()
{
    static int n = getenv("OLIVE_TRACE_NV2A") ? atoi(getenv("OLIVE_TRACE_NV2A")) : 0;
    return n > 0 ? n-- : 0;
}
static void trace(char rw, uint32_t off, unsigned size, uint32_t v)
{
    static uint32_t last_off = ~0u, repeats = 0;
    static char last_rw;
    if (rw == last_rw && off == last_off && rw == 'R') { repeats++; return; }
    if (repeats && trace_left()) olive::log(olive::LogCh::GPU, olive::LogLv::TRACE, "[nv2a]   (repeated %u times)\n", repeats);
    repeats = 0;
    last_rw = rw;
    last_off = off;
    if (trace_left()) olive::log(olive::LogCh::GPU, olive::LogLv::TRACE, "[nv2a] %c %06x/%u %08x\n", rw, off, size, v);
}

namespace olive {
std::atomic<uint32_t> g_flip_hold{0};


// block bases inside the MMIO window
enum : uint32_t {
    PFIFO = 0x002000, PTIMER = 0x009000, PFB = 0x100000, PGRAPH = 0x400000, PRAMDAC = 0x680000, PRAMIN = 0x700000,
    USER = 0x800000,
};
// PFIFO registers (block offsets)
enum : uint32_t {
    PF_INTR_0 = 0x100, PF_INTR_EN_0 = 0x140, PF_RAMHT = 0x210, PF_RUNOUT_STATUS = 0x400, PF_MODE = 0x504,
    PF_CACHE1_PUSH0 = 0x1200, PF_CACHE1_PUSH1 = 0x1204, PF_CACHE1_STATUS = 0x1214, PF_CACHE1_DMA_PUSH = 0x1220,
    PF_CACHE1_DMA_STATE = 0x1228, PF_CACHE1_DMA_INSTANCE = 0x122C, PF_CACHE1_DMA_CTL = 0x1230,
    PF_CACHE1_DMA_PUT = 0x1240, PF_CACHE1_DMA_GET = 0x1244, PF_CACHE1_REF = 0x1248, PF_CACHE1_DMA_SUBROUTINE = 0x124C,
    PF_CACHE1_PULL0 = 0x1250, PF_CACHE1_DMA_DCOUNT = 0x12A0, PF_CACHE1_DMA_GET_JMP_SHADOW = 0x12A4,
    PF_CACHE1_DMA_RSVD_SHADOW = 0x12A8, PF_CACHE1_DMA_DATA_SHADOW = 0x12AC,
};
// PGRAPH registers (block offsets)
enum : uint32_t {
    PG_INTR = 0x100, PG_NSOURCE = 0x108, PG_INTR_EN = 0x140, PG_STATUS = 0x700, PG_TRAPPED_ADDR = 0x704,
    PG_TRAPPED_DATA_LOW = 0x708, PG_FIFO = 0x720, PG_INTR_ERROR = 1u << 20,
};

Nv2a::Nv2a() : ramin_(0x100000)
{
    regs_[PFB + 0x200] = 0x03070103;      // CFG0: 4 memory partitions
    regs_[PRAMDAC + 0x500] = 0x00011C01;  // NVPLL_COEFF (core clock)
    regs_[PRAMDAC + 0x504] = 0x00007702;  // MPLL_COEFF
    regs_[PRAMDAC + 0x508] = 0x0003C20D;  // VPLL_COEFF
    for (auto &a : inline_attr_) a[3] = 1.0f;
    for (uint32_t k = 0; k < 0x2000; k += 4) kk_[k >> 2] = (uint8_t)kelvin_kind(k), krow_[k >> 2] = (int8_t)fixed_row(k);
}

uint32_t Nv2a::ramin32(uint32_t a) const
{
    a &= 0xFFFFC;
    const std::vector<uint8_t> &ramin_ = ramin_src ? ramin_src->ramin_ : this->ramin_;  // a shadow: the parser's
    return ramin_[a] | ramin_[a + 1] << 8 | ramin_[a + 2] << 16 | (uint32_t)ramin_[a + 3] << 24;
}
void Nv2a::ramin_w32(uint32_t a, uint32_t v)
{
    a &= 0xFFFFC;
    for (int i = 0; i < 4; i++) ramin_[a + i] = (uint8_t)(v >> (8 * i));
    fetch_dirty_ = true;  // DMA objects may have changed
}
uint32_t Nv2a::ram32(uint32_t pa) const
{
    pa &= (ram_size - 1) & ~3u;
    uint32_t v;
    memcpy(&v, ram + pa, 4);  // one load (lwbrx on the Wii U): the pusher reads every command word through here
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}
void Nv2a::ram_w32(uint32_t pa, uint32_t v)
{
    pa &= (ram_size - 1) & ~3u;
    for (int i = 0; i < 4; i++) ram[pa + i] = (uint8_t)(v >> (8 * i));
}

bool Nv2a::dma_object(uint32_t instance, uint32_t &addr, uint32_t &limit) const
{
    uint32_t flags = ramin32(instance), lim = ramin32(instance + 4), frame = ramin32(instance + 8);
    addr = ((frame & 0xFFFFF000u) | (flags >> 20)) & 0x07FFFFFFu;
    limit = lim;
    return (flags & 0xFFF) != 0;
}

Nv2a::CpuLock::CpuLock(Nv2a &n, uint32_t what) : g(n)
{
    g.cpu_wants_.fetch_add(1);
    if (!g.mx_.try_lock()) {
        g.cpu_lock_waits++;  // racy count (statistics only)
        const uint64_t t0 = g.prof_clock ? g.prof_clock() : 0;
        olive::led::ScopeOwner led_w(olive::led::L_GPUWAIT);
        g.mx_.lock();
        if (g.prof_clock) {
            const uint64_t dt = g.prof_clock() - t0;
            g.cpu_lock_ticks += dt;
            if (what != 3) {  // 3: the stop comes from another thread (ProcUI); the map is the emulator thread's
                auto &w = g.lock_waits_at[what];
                w.first++, w.second += dt;
            }
        }
    }
    g.cpu_wants_.fetch_sub(1);
    if (g.now_ns) g.now_snap_ = g.now_ns();
}
Nv2a::CpuLock::~CpuLock() { g.mx_.unlock(); }

uint32_t Nv2a::read(uint32_t off, unsigned size)
{
    if (!threaded) return read_locked(off, size);
    switch (off & ~3u) {  // no GPU state behind these: no lock
    case PFB + 0x410: case PTIMER + 0x400: case PTIMER + 0x410: case PMC_BOOT_0: return read_locked(off, size);
    case PCIO_CRTC_STATUS & ~3u: {  // the vblank status (polled): no lock
        uint32_t v = __atomic_load_n(&in_vblank_, __ATOMIC_RELAXED) ? 0x08080808u : 0, sh = (off & 3) * 8;
        return size == 4 ? v : (v >> sh) & (size == 2 ? 0xFFFF : 0xFF);
    }
    }
    if (off >= USER && size == 4 && !(off & 3)) {  // the channel's PUT / GET / REF (GET is polled): no lock
        unsigned ch = (off - USER) >> 16;
        bool dma = (__atomic_load_n(&pf(PF_MODE), __ATOMIC_RELAXED) >> ch) & 1,
             cur = (__atomic_load_n(&pf(PF_CACHE1_PUSH1), __ATOMIC_RELAXED) & 0x1F) == ch;
        switch (off & 0xFFFF) {  // (counted for W phase 0: what the guest polls)
        case 0x40: wait_probe().reads_put.fetch_add(1, std::memory_order_relaxed); return dma && cur ? put_now() : 0;
        case 0x44: wait_probe().reads_get.fetch_add(1, std::memory_order_relaxed); return dma && cur ? __atomic_load_n(&pf(PF_CACHE1_DMA_GET), __ATOMIC_RELAXED) : 0;
        case 0x48: wait_probe().reads_ref.fetch_add(1, std::memory_order_relaxed); return dma && cur ? __atomic_load_n(&pf(PF_CACHE1_REF), __ATOMIC_RELAXED) : 0;
        }
    }
    switch (off & ~3u) {  // registers that report the GPU idle: true only once the GPU thread has drained
    case PGRAPH + PG_STATUS: case PFIFO + PF_CACHE1_STATUS: case PFIFO + PF_RUNOUT_STATUS: case PFIFO + PF_CACHE1_DMA_PUSH:
    case PFIFO + PF_CACHE1_PULL0: quiesce(Q_STATUS); status_waits++; break;
    }
    CpuLock l(*this, off);
    return read_locked(off, size);
}

uint32_t Nv2a::read_locked(uint32_t off, unsigned size)
{
    if (prof_clock) mmio_reads++, read_offsets[off]++;
    uint32_t v, a = off & ~3u;
    if (a >= PRAMIN && a < USER) {
        v = ramin32(a - PRAMIN);
    } else if (a >= USER) {
        unsigned ch = (a - USER) >> 16;
        bool dma = (pf(PF_MODE) >> ch) & 1, cur = (pf(PF_CACHE1_PUSH1) & 0x1F) == ch;
        switch (a & 0xFFFF) {
        case 0x40: v = dma && cur ? pf(PF_CACHE1_DMA_PUT) : 0; break;
        case 0x44: v = dma && cur ? pf(PF_CACHE1_DMA_GET) : 0; break;
        case 0x48: v = dma && cur ? pf(PF_CACHE1_REF) : 0; break;
        default: v = 0; break;
        }
    } else if (a >= PFIFO && a < PFIFO + 0x2000) {
        switch (a - PFIFO) {
        case PF_INTR_0: v = pfifo_intr_; break;
        case PF_INTR_EN_0: v = pfifo_intr_en_; break;
        case PF_RUNOUT_STATUS: v = 0x10; break;          // low mark: empty
        case PF_CACHE1_STATUS: v = 0x10; break;          // cache empty
        case PF_CACHE1_DMA_CTL: v = pf(a) | 0x80000000u; break;  // translation valid
        case PF_CACHE1_DMA_PUSH: v = pf(a) & ~0x10u; break;     // never busy
        case PF_CACHE1_PULL0: v = pf(a) & 1; break;              // no hash lookups in flight
        default: v = pf(a); break;
        }
    } else if (a >= PGRAPH && a < PGRAPH + 0x2000) {
        switch (a - PGRAPH) {
        case PG_INTR: v = pgraph_intr_; break;
        case PG_INTR_EN: v = pgraph_intr_en_; break;
        case PG_STATUS: v = 0; break;  // idle: the pusher runs to completion
        default: v = pg(a); break;
        }
    } else {
        switch (a) {
        case PMC_BOOT_0: v = 0x02A000A2; break;  // NV2A A2
        case PMC_INTR_0:
            v = ((reg(PCRTC_INTR) & 1) ? 0x01000000u : 0) | ((pgraph_intr_ & pgraph_intr_en_) ? 0x1000u : 0) |
                ((pfifo_intr_ & pfifo_intr_en_) ? 0x100u : 0);
            break;
        case PFB_CSTATUS: v = 64u << 20; break;  // 64 MB
        case PFB + 0x410: v = 0; break;          // WBC / WC_CACHE: flush done
        case PTIMER + 0x400: v = now_ns ? (uint32_t)now_ns() & ~0x1Fu : 0; break;
        case PTIMER + 0x410: v = now_ns ? (uint32_t)(now_ns() >> 32) & 0x1FFFFFFF : 0; break;
        case PCIO_CRTC_STATUS & ~3u: v = in_vblank_ ? 0x08080808u : 0; break;  // bit 3: vertical retrace
        default: v = reg(a); break;
        }
    }
    unsigned sh = (off & 3) * 8;
    uint32_t r = size == 4 ? v : (v >> sh) & (size == 2 ? 0xFFFF : 0xFF);
    trace('R', off, size, r);
    return r;
}

void Nv2a::write(uint32_t off, unsigned size, uint32_t val)
{
    if (!threaded) return write_locked(off, size, val);
    if ((off & ~3u) == PFB + 0x410) return;  // write-combine flush (written before each kick): nothing to do, reads give 0
    if (off >= USER && (off & 0xFFFF) == 0x40 && size == 4) {
        // PUT: no lock while the GPU thread runs (it reads PUT before each word and once more before it sleeps);
        // the lock only to wake it. busy_ first, so an idle guest never sees new work as "not busy"
        unsigned ch = (off - USER) >> 16;
        if (!((__atomic_load_n(&pf(PF_MODE), __ATOMIC_RELAXED) >> ch) & 1) ||
            (__atomic_load_n(&pf(PF_CACHE1_PUSH1), __ATOMIC_RELAXED) & 0x1F) != ch)
            return;
        __atomic_store_n(&busy_, true, __ATOMIC_SEQ_CST);
        __atomic_store_n(&pf(PF_CACHE1_DMA_PUT), val, __ATOMIC_SEQ_CST);
        {  // statistics: a guest kick and the bytes it hands over (only plain forward steps under 1 MB: the push buffer
            // jumps between segments, and such a kick's size is unknown here)
            const uint32_t d = val >= kick_put && val - kick_put < (1u << 20) ? val - kick_put : 0;
            kicks++, kick_bytes += d;
            if (val < put_lo) put_lo = val;
            if (val > put_hi) put_hi = val;
            if (d > kick_max) kick_max = d;
            kick_put = val;
        }
        if (__atomic_load_n(&sleeping_, __ATOMIC_SEQ_CST)) {
            CpuLock l(*this, 0x80800040u);  // PUT wake
            put_wakes++;
            if (prof_clock) { uint32_t z = 0; pwake_t_.compare_exchange_strong(z, (uint32_t)prof_clock() | 1); }
            work_ = true;
            cv_work_.notify_one();
        }
        return;
    }
    CpuLock l(*this, off | 0x80000000u);  // writes: top bit
    write_locked(off, size, val);
}

bool Nv2a::pusher_ready()
{
    if (pusher_busy_ || !ram) return false;
    if (waiting_for_flip_ && flip_get(24) != flip_get(20)) waiting_for_flip_ = false;  // the flip happened
    if (!(pf(PF_CACHE1_PUSH0) & 1) || !(pf(PF_CACHE1_DMA_PUSH) & 1) || (pf(PF_CACHE1_DMA_PUSH) & 0x1000)) return false;
    if (!((pf(PF_MODE) >> (pf(PF_CACHE1_PUSH1) & 0x1F)) & 1)) return false;
    return !pusher_stalled() && pf(PF_CACHE1_DMA_GET) != put_now();
}

void Nv2a::kick_pusher()
{
    if (!threaded) { run_pusher(); return; }
    work_ = true;
    __atomic_store_n(&busy_, true, __ATOMIC_RELEASE);
    if (prof_clock && __atomic_load_n(&sleeping_, __ATOMIC_SEQ_CST)) { uint32_t z = 0; pwake_t_.compare_exchange_strong(z, (uint32_t)prof_clock() | 1); }
    cv_work_.notify_one();
}

void Nv2a::write_locked(uint32_t off, unsigned size, uint32_t val)
{
    if (prof_clock) mmio_writes++;
    if (off != DAC_DATA) trace('W', off, size, val);
    if (size == 1 && off == DAC_WRITE_ADDR) { dac_index_ = val & 0xFF; dac_comp_ = 0; return; }
    if (size == 1 && off == DAC_DATA) {
        palette[dac_index_][dac_comp_] = (uint8_t)val;
        if (++dac_comp_ == 3) { dac_comp_ = 0; dac_index_ = (dac_index_ + 1) & 0xFF; }
        return;
    }
    uint32_t a = off & ~3u;
    if (size != 4) {  // byte / halfword write into the aligned register
        unsigned sh = (off & 3) * 8;
        uint32_t m = (size == 2 ? 0xFFFFu : 0xFFu) << sh;
        val = (read_locked(a, 4) & ~m) | ((val << sh) & m);
    }
    if (a >= PRAMIN && a < USER) { ramin_w32(a - PRAMIN, val); return; }
    if (a >= USER) {
        unsigned ch = (a - USER) >> 16;
        if (!((pf(PF_MODE) >> ch) & 1) || (pf(PF_CACHE1_PUSH1) & 0x1F) != ch) return;
        switch (a & 0xFFFF) {
        case 0x40: pf(PF_CACHE1_DMA_PUT) = val; kick_pusher(); break;
        case 0x44: pf(PF_CACHE1_DMA_GET) = val; break;
        case 0x48: pf(PF_CACHE1_REF) = val; break;
        }
        return;
    }
    if (a >= PFIFO && a < PFIFO + 0x2000) {
        switch (a - PFIFO) {
        case PF_INTR_0: pfifo_intr_ &= ~val; break;
        case PF_INTR_EN_0: pfifo_intr_en_ = val; if (pfifo_intr_ & val) set_edge(true); break;
        default: pf(a) = val; break;
        }
        kick_pusher();
        return;
    }
    if (a >= PGRAPH && a < PGRAPH + 0x2000) {
        switch (a - PGRAPH) {
        case PG_INTR: pgraph_intr_ &= ~val; break;
        case PG_INTR_EN: pgraph_intr_en_ = val; if (pgraph_intr_ & val) set_edge(true); break;
        case 0x71C:  // NV_PGRAPH_INCREMENT: READ_3D (bit 1) advances the flip read index (the vblank handler flipped)
            if (getenv("OLIVE_TRACE_FLIP")) olive::log(olive::LogCh::GPU, olive::LogLv::TRACE, "[flip] INCREMENT %08x (surface %08x)\n", val, pgraph_[0x710 >> 2]);
            if (val & 2) {
                flip_set(24, (flip_get(24) + 1) % std::max(1u, flip_get(28)));
                if (g_flip_hold.exchange(0, std::memory_order_acq_rel)) flip_releases++;  // O2b: the old frame may go
            }
            break;
        default: pg(a) = val; break;
        }
        ctx_sub_ = -1;  // the CPU may have written the context registers
        kick_pusher();
        return;
    }
    if (a == PCRTC_INTR) { regs_[a] = reg(a) & ~val; return; }  // write 1 to clear
    if (a == PMC_INTR_EN_0 && (val & 1) && !(reg(a) & 1)) set_edge(true);
    if (a == PCRTC_START) {
        if (fb_start_.load(std::memory_order_relaxed) != val) {
            scanout_changes.fetch_add(1, std::memory_order_relaxed);
            g_flip_hold.store(0, std::memory_order_release);  // O2b: the screen moved off the held buffer
        }
        fb_start_.store(val, std::memory_order_relaxed);
    }
    if ((a >> 12) == 8) __atomic_store_n(&pvideo_[(a & 0xFFF) >> 2], val, __ATOMIC_RELAXED);  // PVIDEO: see overlay()
    regs_[a] = val;
}

bool Nv2a::vblank(uint64_t number)
{
    if (threaded) {  // the GPU thread syncs, applies a waiting zeta clear and presents (gpu_thread_loop)
        CpuLock l(*this, 1);
        __atomic_store_n(&in_vblank_, true, __ATOMIC_RELAXED);
        regs_[PCRTC_INTR] = reg(PCRTC_INTR) | 1;
        set_edge(false);
        vblank_req_ = true;
        __atomic_store_n(&busy_, true, __ATOMIC_RELEASE);
        vblank_no_ = number;
        cv_work_.notify_one();
        return irq_pending_locked();
    }
    if (!sync_each_kick && hw && hw->pending()) hw->sync();  // a frame's drawing reaches guest RAM
    in_vblank_ = true;
    regs_[PCRTC_INTR] = reg(PCRTC_INTR) | 1;
    set_edge(false);  // the vblank delivery covers whatever else is pending
    return irq_pending_locked();
}

bool Nv2a::irq_pending()
{
    if (!threaded) return irq_pending_locked();
    CpuLock l(*this, 2);
    return irq_pending_locked();
}

bool Nv2a::irq_pending_locked() const
{
    if (!(reg(PMC_INTR_EN_0) & 1)) return false;
    return ((reg(PCRTC_INTR_EN) & 1) && (reg(PCRTC_INTR) & 1)) || (pgraph_intr_ & pgraph_intr_en_) ||
           (pfifo_intr_ & pfifo_intr_en_);
}

bool Nv2a::take_irq_edge()
{
    if (!__atomic_load_n(&edge_, __ATOMIC_RELAXED)) return false;  // nothing new (no lock)
    if (!threaded) { bool e = irq_pending_locked(); set_edge(false); return e; }
    CpuLock l(*this, 2);
    bool e = edge_ && irq_pending_locked();
    set_edge(false);
    if (prof_clock) {  // N5: from the edge to this delivery
        const uint32_t t = edge_t_.exchange(0), now = (uint32_t)prof_clock();
        if (e && t && now - t < 0x80000000u) irq_lat_ticks += now - t, irq_lat_n++;
    }
    return e;
}

// ---------------------------------------------------------------- threaded mode: the GPU thread
void Nv2a::gpu_thread_loop()
{
    std::unique_lock<std::mutex> lk(mx_);
    stop_ = false;
    __atomic_store_n(&running_, true, __ATOMIC_RELEASE);
    uint64_t woke = prof_clock ? prof_clock() : 0;
    while (!stop_) {
        if (cpu_wants_.load(std::memory_order_acquire)) {  // a CPU access is waiting: let it in
            const uint64_t c0 = prof_clock ? prof_clock() : 0;
            lk.unlock();
            pstage(1);
            while (cpu_wants_.load(std::memory_order_acquire)) std::this_thread::yield();
            lk.lock();
            pstage(8);
            if (prof_clock) gpu_cpuwait_ticks += prof_clock() - c0;
            continue;
        }
        if (vblank_req_) {
            pstage(7);
            vblank_req_ = false;
            gpu_vblanks++;
            gpu_vblank_no = vblank_no_;
            const uint64_t v0 = prof_clock ? prof_clock() : 0;
            if (split_) {  // the submitter writes the frame back and presents, after the draws before it
                const uint32_t prev = split_vblank(vblank_no_);
                if (prev) {  // one frame in flight: wait for the previous vblank, CPU accesses meanwhile
                    lk.unlock();
                    pstage(2);
                    split_wait_done(prev, true);
                    pstage(3);
                    lk.lock();
                }
                if (prof_clock) gpu_vsync_ticks += prof_clock() - v0;
                continue;
            }
            // GPU-thread-only state from here (the backend, the waiting zeta clear): the CPU side need not wait
            // through the write-back (GX2DrawDone) and the present
            lk.unlock();
            if (hw && hw->pending()) hw->sync();  // the frame's drawing reaches guest RAM
            const uint64_t v1 = prof_clock ? prof_clock() : 0;
            if (on_gpu_vblank) on_gpu_vblank();
            if (prof_clock) gpu_vsync_ticks += v1 - v0, gpu_present_ticks += prof_clock() - v1;
            lk.lock();
            continue;
        }
        if (work_) {
            work_ = false;
            gpu_runs++;
            pstage(4);
            parser_in_pusher_ = true;
            run_pusher();
            parser_in_pusher_ = false;
            pstage(8);
            if (yielded_) yielded_ = false, work_ = true, gpu_yields++;
            continue;
        }
        // about to sleep: a PUT written without the lock is seen here or the writer sees sleeping_ (both seq_cst)
        __atomic_store_n(&busy_, false, __ATOMIC_SEQ_CST);
        __atomic_store_n(&sleeping_, true, __ATOMIC_SEQ_CST);
        if (pusher_ready()) {
            __atomic_store_n(&sleeping_, false, __ATOMIC_SEQ_CST);
            __atomic_store_n(&busy_, true, __ATOMIC_SEQ_CST);
            work_ = true;
            continue;
        }
        mark_hit_.store(true, std::memory_order_release);  // idle: every marked frame end is behind it
        idle_ = true;
        if (prof_clock) idle_t_.store((uint32_t)prof_clock() | 1, std::memory_order_relaxed);
        cv_idle_.notify_all();
        gpu_sleeps++;
        if (prof_clock) gpu_busy_ticks += prof_clock() - woke;
        pstage(5);
        cv_work_.wait(lk);
        pstage(9);
        if (prof_clock) {
            woke = prof_clock();
            const uint32_t t = pwake_t_.exchange(0);
            if (t && (uint32_t)woke - t < 0x80000000u) lat_pwake_ticks += (uint32_t)woke - t, lat_pwake_n++;
        }
        __atomic_store_n(&sleeping_, false, __ATOMIC_SEQ_CST);
        idle_ = false;
    }
    parser_stage_ = 0;
    idle_ = true;
    __atomic_store_n(&running_, false, __ATOMIC_RELEASE);
    cv_idle_.notify_all();
}

void Nv2a::gpu_thread_stop()
{
    CpuLock l(*this, 3);  // the pusher steps aside within a word
    stop_ = true;
    cv_work_.notify_one();
}

bool Nv2a::pipeline_skip_ok(unsigned why, uint64_t vblank)
{
    (void)why;
    if (!threaded) return false;
    pipe_calls++;
    const uint32_t p = put_now();
    if (mark_valid_ && p == mark_put_.load(std::memory_order_relaxed)) {  // nothing new since the last frame end
        if (mark_hit_.load(std::memory_order_acquire)) { pipe_same_hit++; return true; }
        if (vblank < mark_vb_ + pipe_vblanks) { pipe_same_ahead++, pipe_skips++; return true; }
        pipe_drains++;
        return false;  // the run-ahead is used up: drain
    }
    if (mark_valid_ && !mark_hit_.load(std::memory_order_acquire)) {  // a new frame: the previous one must be done
        const uint64_t t0 = prof_clock ? prof_clock() : 0;
        pipe_waits++;
        while (!mark_hit_.load(std::memory_order_acquire) && gpu_busy()) std::this_thread::yield();
        if (prof_clock) pipe_wait_ticks += prof_clock() - t0;
    }
    mark_hit_.store(false, std::memory_order_relaxed);
    mark_put_.store(p, std::memory_order_release);
    mark_valid_ = true;
    mark_vb_ = vblank;
    pipe_skips++;
    return true;
}

void Nv2a::quiesce(unsigned why)
{
    if (!threaded) return;
    olive::led::ScopeOwner led_w(olive::led::L_GPUWAIT);
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    {
        const uint32_t p = put_now(), g = __atomic_load_n(&pf(PF_CACHE1_DMA_GET), __ATOMIC_RELAXED);
        q_n[why]++, q_bytes[why] += p >= g ? p - g : 0;
    }
    const bool probed = split_ && (why == Q_IDLE || why == Q_SPIN);  // W phase 0: what the drain waited for
    if (probed) wait_probe().drain_begin(why == Q_IDLE ? WaitProbe::W_IDLE : WaitProbe::W_SPIN);
    // G1: flagged before the lock, so parser time while this thread waits for mx_ counts as drain time
    if (prof_clock) drain_t0_.store((uint32_t)t0, std::memory_order_relaxed);
    draining_.store(true, std::memory_order_relaxed);
    std::unique_lock<std::mutex> lk(mx_);
    if (prof_clock) {
        dq_lock_ticks += prof_clock() - t0;
        dq_n++, dq_busy0 += !idle_, dq_work0 += work_, dq_vbl0 += vblank_req_;
    }
    cv_idle_.wait(lk, [this] { return stop_ || (idle_ && !work_ && !vblank_req_); });
    const uint64_t t1 = prof_clock ? prof_clock() : 0;
    if (prof_clock) {  // F4: the parser went idle during this wait -> the time until this thread ran again
        const uint32_t it = idle_t_.load(std::memory_order_relaxed);
        if (it && it - (uint32_t)t0 <= (uint32_t)(t1 - t0)) lat_back_ticks += (uint32_t)t1 - it, lat_back_n++;
    }
    if (split_) {  // and what it queued: an idle / spinning guest needs the completions, the rest everything (audit P1)
        lk.unlock();
        if (why == Q_IDLE || why == Q_SPIN) split_wait_completions();
        else split_wait_idle();
    }
    if (prof_clock) drain_parser_ticks += t1 - t0, drain_sub_ticks += prof_clock() - t1;
    if (probed) wait_probe().drain_end();
    draining_.store(false, std::memory_order_relaxed);
    if (prof_clock) {
        const uint64_t d = prof_clock() - t0;
        cpu_quiesce_ticks += d, q_ticks[why] += d;
        drain_wall_ticks += d;
    }
}

void Nv2a::raise_pgraph(uint32_t bits)
{
    pgraph_intr_ |= bits;
    if (pgraph_intr_en_ & bits) set_edge(true);
}

// ---------------------------------------------------------------- PFIFO: DMA pusher and puller
bool Nv2a::pusher_stalled() const
{
    // PGRAPH FIFO access off (the interrupt handler has it), or a software-method interrupt not yet acknowledged
    // FLIP_STALL: until the vblank handler has flipped (read index != write index), as in xemu
    if (waiting_for_flip_ && flip_get(24) == flip_get(20)) return true;
    return !(pgraph_[PG_FIFO >> 2] & 1) || (pgraph_intr_ & PG_INTR_ERROR);
}

void Nv2a::run_pusher()
{
    if (pusher_busy_ || !ram) return;
    if (waiting_for_flip_ && flip_get(24) != flip_get(20)) waiting_for_flip_ = false;  // the flip happened
    const bool dr0 = draining_.load(std::memory_order_relaxed);
    if (!(pf(PF_CACHE1_PUSH0) & 1) || !(pf(PF_CACHE1_DMA_PUSH) & 1) || (pf(PF_CACHE1_DMA_PUSH) & 0x1000)) {
        push_stop[5]++, push_stop_dr[5] += dr0;  // O1: the DMA pusher is off or suspended
        return;
    }
    unsigned ch = pf(PF_CACHE1_PUSH1) & 0x1F;
    if (!((pf(PF_MODE) >> ch) & 1)) { push_stop[5]++, push_stop_dr[5] += dr0; return; }
    uint32_t base, limit;
    dma_object((pf(PF_CACHE1_DMA_INSTANCE) & 0xFFFF) << 4, base, limit);
    pusher_busy_ = true;
    const uint64_t t0 = prof_clock ? prof_clock() : 0;
    const uint64_t w0 = pushed_words;  // O1
    uint64_t mt0[MG_N];
    if (prof_clock) memcpy(mt0, method_ticks, sizeof mt0);
    uint32_t &state = pf(PF_CACHE1_DMA_STATE), &get = pf(PF_CACHE1_DMA_GET), &sub = pf(PF_CACHE1_DMA_SUBROUTINE);
    bool yield = false;
    // PUT read with a full barrier only when GET has caught up with the last value seen, not once a word (a
    // sequentially consistent load is a sync on PowerPC; the guest only moves PUT on, and the sleep handshake in
    // pusher_ready reads it again)
    uint32_t put = put_now();
    while (!pusher_stalled() && (get != put || (put = put_now()) != get)) {
        if (!mark_hit_.load(std::memory_order_relaxed) && get == mark_put_.load(std::memory_order_relaxed))
            mark_hit_.store(true, std::memory_order_release);  // pipelined frames: the marked frame end is reached
        if (threaded && cpu_wants_.load(std::memory_order_relaxed)) { yield = true; break; }  // between words
        if (get > limit) { state |= 3u << 29; break; }  // protection error
        uint32_t word = ram32(base + get), next = get + 4;
        pushed_words++;
        unsigned count = (state >> 18) & 0x7FF;
        if (count && (state & 0x1FFC) >= 0xB00 && (state & 0x1FFC) < 0xC00 && xform_run_begin((state >> 13) & 7)) {
            // a run of vertex-program / constant words (MvC2 sends its program again with nearly every draw: ~45,000
            // of its ~63,000 methods a frame): stored here, the same effects as pull -> pgraph_method ->
            // kelvin_method -> render_method word by word, without the calls (content marker noxformfast: A/B)
            const uint64_t f0 = prof_clock ? prof_clock() : 0;
            uint32_t method = state & 0x1FFC;
            const bool inc = !(state & 1);
            unsigned n = 0;
            if (xform_run) {  // D5b: bookkeeping once a run; unchanged words leave no dirty marks
                const uint32_t mp = mark_put_.load(std::memory_order_relaxed);
                uint32_t g = get, w = word, nx = next;
                bool hit = false;
                for (;;) {
                    xform_word_fast(method, w);
                    if (method_hist) method_hist_calls[method >> 2]++;
                    n++;
                    if (inc) method = (method + 4) & 0x1FFC;
                    count--;
                    g = nx;
                    if (g == mp) hit = true;
                    if (!count || method < 0xB00 || method >= 0xC00) break;
                    if (g == put && (put = put_now()) == g) break;
                    if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || g > limit) break;
                    w = ram32(base + g), nx = g + 4;
                    pushed_words++;
                }
                methods += n, xform_words += n;
                pf(PF_CACHE1_DMA_DATA_SHADOW) = w;
                pf(PF_CACHE1_DMA_DCOUNT) += n;
                __atomic_store_n(&get, g, __ATOMIC_RELAXED);
                if (hit) mark_hit_.store(true, std::memory_order_release);
                state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
                if (prof_clock) method_ticks[MG_XFORM] += prof_clock() - f0, method_calls[MG_XFORM] += n;
                continue;
            }
            for (;;) {
                pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
                xform_word(method, word);
                methods++;
                if (method_hist) method_hist_calls[method >> 2]++;
                n++;
                if (inc) method = (method + 4) & 0x1FFC;
                count--;
                pf(PF_CACHE1_DMA_DCOUNT)++;
                __atomic_store_n(&get, next, __ATOMIC_RELAXED);
                if (get == mark_put_.load(std::memory_order_relaxed)) mark_hit_.store(true, std::memory_order_release);
                if (!count || method < 0xB00 || method >= 0xC00) break;
                if (get == put && (put = put_now()) == get) break;
                if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || get > limit) break;  // the outer loop handles them
                word = ram32(base + get), next = get + 4;
                pushed_words++;
            }
            state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
            if (prof_clock) method_ticks[MG_XFORM] += prof_clock() - f0, method_calls[MG_XFORM] += n;
            continue;
        }
        if (count && (state & 1) && ((state & 0x1FFC) == 0x1800 || (state & 0x1FFC) == 0x1808) && direct_ &&
            prim_mode_ && vbatch_.empty() && elem_run_begin((state >> 13) & 7)) {
            // a run of index words (non-increasing ARRAY_ELEMENT16 / 32) into a direct batch (Halo: ~240 a draw, 2.7 M
            // a 5 s): the indices straight into didx_, the same as pull -> pgraph_method -> kelvin_method ->
            // render_method -> emit_vertex word by word, without the calls (content marker noelemfast: A/B)
            const uint64_t f0 = prof_clock ? prof_clock() : 0;
            const uint32_t em = state & 0x1FFC;
            unsigned n = 0;
            for (;;) {
                pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
                if (em == 0x1800) didx_.push_back(word & 0xFFFF), didx_.push_back(word >> 16);
                else didx_.push_back(word);
                kelvin_[em >> 2] = word;
                methods++;
                if (method_hist) method_hist_calls[em >> 2]++;
                n++;
                count--;
                pf(PF_CACHE1_DMA_DCOUNT)++;
                __atomic_store_n(&get, next, __ATOMIC_RELAXED);
                if (get == mark_put_.load(std::memory_order_relaxed)) mark_hit_.store(true, std::memory_order_release);
                if (!count) break;
                if (get == put && (put = put_now()) == get) break;
                if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || get > limit) break;  // the outer loop handles them
                word = ram32(base + get), next = get + 4;
                pushed_words++;
            }
            state = (state & ~(0x7FFu << 18)) | (count << 18);
            if (prof_clock) method_ticks[MG_ARRAYS] += prof_clock() - f0, method_calls[MG_ARRAYS] += n;
            continue;
        }
        if (count && plain_run && plain_method(state & 0x1FFC) && plain_run_begin((state >> 13) & 7)) {
            // D5b: plain state methods (kelvin_method stores and marks them, nothing else): stored here, the same
            // effects as pull -> pgraph_method -> kelvin_method -> render_method, bookkeeping once a run
            const uint64_t f0 = prof_clock ? prof_clock() : 0;
            uint32_t method = state & 0x1FFC;
            const bool inc = !(state & 1);
            const int grp = prof_clock ? method_group(method) : 0;  // the group only for the profile (P1a)
            const uint32_t mp = mark_put_.load(std::memory_order_relaxed);
            uint32_t g = get, w = word, nx = next;
            unsigned n = 0;
            bool hit = false;
            for (;;) {
                if (pstate_count) {  // option 2 sizing: plain state writes that restate the register's value
                    pstate_writes++;
                    if (kelvin_[method >> 2] == w) pstate_same++, pstate_same_by[method >> 2]++;
                }
                kelvin_[method >> 2] = w;
                sdirty_k(method);
                if (method_hist) method_hist_calls[method >> 2]++;
                n++;
                if (inc) method = (method + 4) & 0x1FFC;
                count--;
                g = nx;
                if (g == mp) hit = true;
                if (!count || !plain_method(method)) break;
                if (g == put && (put = put_now()) == g) break;
                if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || g > limit) break;
                w = ram32(base + g), nx = g + 4;
                pushed_words++;
            }
            methods += n, plain_words += n;
            pf(PF_CACHE1_DMA_DATA_SHADOW) = w;
            pf(PF_CACHE1_DMA_DCOUNT) += n;
            __atomic_store_n(&get, g, __ATOMIC_RELAXED);
            if (hit) mark_hit_.store(true, std::memory_order_release);
            state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
            if (prof_clock) method_ticks[grp] += prof_clock() - f0, method_calls[grp] += n;
            continue;
        }
        if (count && kelvin_run && kk_[(state & 0x1FFC) >> 2] != KK_SPECIAL && kelvin_run_begin((state >> 13) & 7)) {
            // P1: the other Kelvin methods of a header, word by word through a kind table instead of pull ->
            // pgraph_method -> kelvin_method -> render_method: what those calls check per word and cannot change
            // inside a header (class, context switch, tracing, object methods) is checked once here; each kind does
            // exactly what kelvin_method / render_method do for it, the rest calls kelvin_method itself (marker
            // nokelvinrun: A/B). Registers and GET advance per word as on the generic path.
            const uint64_t f0 = prof_clock ? prof_clock() : 0;
            const unsigned subch = (state >> 13) & 7;
            uint32_t method = state & 0x1FFC;
            const bool inc = !(state & 1);
            const int grp = prof_clock ? method_group(method) : 0;
            unsigned n = 0;
            for (;;) {
                pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
                methods++;
                if (method_hist) method_hist_calls[method >> 2]++;
                if (prof_clock) method_calls[method_group(method)]++;
                const unsigned kind = kk_[method >> 2];
                if (kind == KK_STORE) {  // P1b: the common kind inline
                    if (pstate_count) {
                        pstate_writes++;
                        if (kelvin_[method >> 2] == word) pstate_same++, pstate_same_by[method >> 2]++;
                    }
                    if (!vbatch_.empty()) run_vertex_batch();
                    kelvin_[method >> 2] = word;
                    sdirty_k(method);
                } else {
                    kelvin_word(subch, method, word, kind);
                }
                n++;
                if (inc) method = (method + 4) & 0x1FFC;
                count--;
                pf(PF_CACHE1_DMA_DCOUNT)++;
                __atomic_store_n(&get, next, __ATOMIC_RELAXED);
                if (get == mark_put_.load(std::memory_order_relaxed)) mark_hit_.store(true, std::memory_order_release);
                if (!count || kk_[method >> 2] == KK_SPECIAL || pusher_stalled()) break;
                if (get == put && (put = put_now()) == get) break;
                if ((threaded && cpu_wants_.load(std::memory_order_relaxed)) || get > limit) break;  // the outer loop handles them
                word = ram32(base + get), next = get + 4;
                pushed_words++;
            }
            kelvin_words += n;
            state = (state & ~0x1FFCu & ~(0x7FFu << 18)) | method | (count << 18);
            if (prof_clock) method_ticks[grp] += prof_clock() - f0;
            continue;
        }
        if (count) {
            pf(PF_CACHE1_DMA_DATA_SHADOW) = word;
            uint32_t method = (state & 0x1FFC);
            unsigned subch = (state >> 13) & 7;
            if (!pull(subch, method, word)) break;
            if (!(state & 1)) state = (state & ~0x1FFCu) | ((method + 4) & 0x1FFC);  // incrementing
            state = (state & ~(0x7FFu << 18)) | ((count - 1) << 18);
            pf(PF_CACHE1_DMA_DCOUNT)++;
        } else {
            pf(PF_CACHE1_DMA_RSVD_SHADOW) = word;
            {  // T3 offline check: the address range the commands come from (guest reads inside it = push-buffer read-back)
                const uint32_t a = base + get;
                if (a < pb_lo) pb_lo = a;
                if (a > pb_hi) pb_hi = a;
            }
            if ((word & 0xE0000003) == 0x20000000) {  // old jump
                pf(PF_CACHE1_DMA_GET_JMP_SHADOW) = next;
                next = word & 0x1FFFFFFF;
                pb_jumps++;
            } else if ((word & 3) == 1) {  // jump
                pf(PF_CACHE1_DMA_GET_JMP_SHADOW) = next;
                next = word & 0xFFFFFFFC;
                pb_jumps++;
            } else if ((word & 3) == 2) {  // call
                if (sub & 1) { state |= 1u << 29; break; }
                sub = next | 1;
                next = word & 0xFFFFFFFC;
                pb_calls++, pb_sub_start = next;  // T3: a recorded push buffer (D3D RunPushBuffer) or a static one
            } else if (word == 0x00020000) {  // return
                if (!(sub & 1)) { state |= 2u << 29; break; }
                pb_call_words += (get - pb_sub_start) / 4;
                next = sub & 0xFFFFFFFC;
                sub = 0;
            } else if ((word & 0xE0030003) == 0 || (word & 0xE0030003) == 0x40000000) {  // methods (+ non-increasing)
                state = (word & 0x1FFC) | (((word >> 13) & 7) << 13) | (((word >> 18) & 0x7FF) << 18) |
                        ((word >> 30) & 1);
                pf(PF_CACHE1_DMA_DCOUNT) = 0;
            } else {
                state |= 4u << 29;  // reserved command
                olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[nv2a] pusher: reserved command %08x at %08x\n", word, get);
                break;
            }
        }
        __atomic_store_n(&get, next, __ATOMIC_RELAXED);  // read without the lock (GET polls)
    }
    if (yield) yielded_ = true;  // the GPU thread runs it again after the CPU access
    else if (split_) { if (sync_each_kick) split_sync(); else split_kick(); }
    else if (sync_each_kick && hw && hw->pending()) hw->sync();  // the guest may look at what was drawn once the pusher stops
    else if (hw && hw->pending()) hw->kick();
    if (state >> 29) {  // error: suspend the pusher and raise the PFIFO DMA pusher interrupt
        pf(PF_CACHE1_DMA_PUSH) |= 0x1000;
        pfifo_intr_ |= 0x1000;
        if (pfifo_intr_en_ & 0x1000) set_edge(true);
    }
    {  // O1: why this run stopped, and its work when a drain is on at the end
        const bool dr = draining_.load(std::memory_order_relaxed);
        int why = 0;  // caught up with PUT
        if (yield) why = 4;
        else if (waiting_for_flip_ && flip_get(24) == flip_get(20)) why = 1;
        else if (!(pgraph_[PG_FIFO >> 2] & 1)) why = 2;
        else if (pgraph_intr_ & PG_INTR_ERROR) why = 3;
        push_stop[why]++, push_stop_dr[why] += dr;
        if (prof_clock) {  // N5: a stop on a pending interrupt / FIFO off lasts until a run ends for another reason
            const uint32_t now = (uint32_t)prof_clock();
            const uint32_t k = why == 3 ? 2 : why == 2 ? 3 : 0;
            if (k) { if (!stop_kind_) stop_kind_ = k, stop_t_ = now; }
            else if (stop_kind_) stopped_ticks[stop_kind_] += now - stop_t_, stopped_n[stop_kind_]++, stop_kind_ = 0;
        }
        push_runs++, push_runs_dr += dr;
        if (dr) {
            pushed_words_dr += pushed_words - w0;
            if (prof_clock)
                for (int g = 0; g < MG_N; g++) method_ticks_dr[g] += method_ticks[g] - mt0[g];
        }
    }
    if (prof_clock) {
        const uint64_t d = prof_clock() - t0;
        pusher_ticks += d;
        if (draining_.load(std::memory_order_relaxed)) pusher_ticks_dr += d;  // (whether a drain is on at the end)
    }
    pusher_busy_ = false;
}

// D5b: as xform_word, but a word equal to what the program / constant slot holds marks nothing (MvC2 sends the same
// program again with nearly every draw: the split's state scan then compared ~600 unchanged words a draw)
void Nv2a::xform_word_fast(uint32_t method, uint32_t param)
{
    kelvin_[(method & 0x1FFC) >> 2] = param;
    sdirty_k(method);
    const unsigned c = (method >> 2) & 3;
    if (method < 0xB80) {
        const unsigned row = vp_load_ % 136;
        if (vp_[row][c] != param) vp_[row][c] = param, vp_gen_++, sdirty(SW_VP + row * 4 + c);
        else xform_same++;
        if (c == 3) vp_load_++;
    } else {
        const unsigned row = vc_load_ % 192;
        if (vc_[row][c] != param) vc_[row][c] = param, sdirty(SW_VC + row * 4 + c), vc_wrote(row);
        else xform_same++;
        if (c == 3) vc_load_++;
    }
}

void Nv2a::xform_word(uint32_t method, uint32_t param)
{
    kelvin_[(method & 0x1FFC) >> 2] = param;  // as kelvin_method, then render_method
    sdirty_k(method);
    if (method < 0xB80) {
        vp_[vp_load_ % 136][(method >> 2) & 3] = param;
        vp_gen_++;
        sdirty(SW_VP + (vp_load_ % 136) * 4 + ((method >> 2) & 3));
        if (((method >> 2) & 3) == 3) vp_load_++;
    } else {
        sdirty(SW_VC + (vc_load_ % 192) * 4 + ((method >> 2) & 3));
        vc_[vc_load_ % 192][(method >> 2) & 3] = param;
        vc_wrote(vc_load_ % 192);
        if (((method >> 2) & 3) == 3) vc_load_++;
    }
}

bool Nv2a::pull(unsigned subch, uint32_t method, uint32_t param)
{
    if (method == 0 || (method >= 0x180 && method < 0x200)) {
        // object handle -> instance through the hash table in PRAMIN
        uint32_t ht = pf(PF_RAMHT);
        uint32_t size = 0x1000u << ((ht >> 16) & 3), bits = __builtin_ctz(size) - 1;
        uint32_t h = 0, x = param;
        while (x) { h ^= x & ((1u << bits) - 1); x >>= bits; }
        h ^= (pf(PF_CACHE1_PUSH1) & 0x1F) << (bits - 4);
        uint32_t ent = ((ht & 0x1F0) << 8) + h * 8;
        uint32_t handle = ramin32(ent), ctx = ramin32(ent + 4);
        if (!(ctx & 0x80000000u) || handle != param) {
            olive::log(olive::LogCh::GPU, olive::LogLv::WARN, "[nv2a] RAMHT: no object %08x (subchannel %u method %04x)\n", param, subch, method);
            pfifo_intr_ |= 0x10;  // CACHE_ERROR
            if (pfifo_intr_en_ & 0x10) set_edge(true);
            return true;
        }
        param = (ctx & 0xFFFF) << 4;
    }
    methods++;
    if (method_hist) method_hist_calls[(method & 0x1FFC) >> 2]++;
    if (prof_clock && method_samp) {  // D5b: 1 call in 16 timed (x16); calls all counted
        const int grp = method_group(method);
        method_calls[grp]++;
        const bool exact = method == 0x100;  // traps wait for the submitter: always timed, never scaled
        if (exact || !(++samp_n_ & 15)) {
            const uint64_t t0 = prof_clock();
            pgraph_method(subch, method, param);
            const uint64_t dt = (prof_clock() - t0) * (exact ? 1 : 16);
            method_ticks[grp] += dt;
            if (method_hist) method_hist_ticks[(method & 0x1FFC) >> 2] += dt;
        } else pgraph_method(subch, method, param);
    } else if (prof_clock) {
        const int grp = method_group(method);
        const uint64_t t0 = prof_clock();
        pgraph_method(subch, method, param);
        const uint64_t dt = prof_clock() - t0;
        method_ticks[grp] += dt;
        method_calls[grp]++;
        if (method_hist) method_hist_ticks[(method & 0x1FFC) >> 2] += dt;
    } else pgraph_method(subch, method, param);
    return true;
}

// P1: what a Kelvin method does after pull / pgraph_method, by kind (table built once). SPECIAL methods end a
// kelvin run (object handles, which pull resolves through RAMHT; NOP / FLIP_STALL, which can stall the pusher):
//   STORE   plain_method (kelvin_method only stores and marks it)
//   ROW     a fixed-function matrix / vector word (render_method's transform-constant rows)
//   ARRAY   vertex array offset / format words (fetch_dirty_, then render_method's direct-batch check)
//   INLINE  INLINE_ARRAY data (render_method's direct-batch check, then inline_array_word)
//   OTHER   kelvin_method itself
int Nv2a::kelvin_kind(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0; k < 0x2000; k += 4) {
            uint8_t v = KK_OTHER;
            if (k == 0 || (k >= 0x180 && k < 0x200) || k == 0x100 || k == 0x130) v = KK_SPECIAL;
            else if (plain_method(k)) v = KK_STORE;
            else if (k >= 0x440 && k < 0xB00 && fixed_row(k) >= 0) v = KK_ROW;
            else if (k >= 0x1720 && k < 0x17A0) v = KK_ARRAY;
            else if (k == 0x1818) v = KK_INLINE;
            t[k >> 2] = v;
        }
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

// one word of a kelvin run: the same effects, in the same order, as kelvin_method (+ render_method) for its kind
void Nv2a::kelvin_word(unsigned subch, uint32_t method, uint32_t param, unsigned kind)
{
    switch (kind) {
    case KK_ROW: {
        if (!vbatch_.empty()) run_vertex_batch();
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        const unsigned row = (unsigned)krow_[method >> 2], slot = (method >> 2) & 3;
        vc_[row][slot] = param;
        vc_wrote(row);
        sdirty(SW_VC + row * 4 + slot);
        return;
    }
    case KK_ARRAY:  // in 0x1400..0x1A00: no vertex-batch run (vertex data)
        fetch_dirty_ = true;
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        if (direct_) undirect();
        return;
    case KK_INLINE:
        kelvin_[method >> 2] = param;
        sdirty_k(method);
        if (direct_) undirect();
        inline_array_word(param);
        return;
    default: kelvin_method(subch, method, param); return;
    }
}

// D5b: methods kelvin_method only stores and marks (no case in kelvin_method / render_method, no side effect)
bool Nv2a::plain_method(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0x200; k < 0x2000; k += 4) {
            bool p = true;
            if (k == 0x354) p = false;                                  // depth function: filtered
            if (k >= 0x440 && k < 0xC00) p = false;                     // matrices / vectors, program, constants
            if (k >= 0x1400 && k < 0x1B00) p = false;                   // vertex data, arrays, begin / end, reports
            if (k == 0x1D70 || (k >= 0x1D8C && k <= 0x1D94)) p = false; // semaphore release, clears
            if (k == 0x1E9C || k == 0x1EA4) p = false;                  // program / constant load pointers
            t[k >> 2] = p;
        }
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

int Nv2a::method_group(uint32_t m)
{
    static const auto tab = [] {
        std::array<uint8_t, 0x800> t{};
        for (uint32_t k = 0; k < 0x2000; k += 4) t[k >> 2] = (uint8_t)method_group_slow(k);
        return t;
    }();
    return tab[(m & 0x1FFC) >> 2];
}

int Nv2a::method_group_slow(uint32_t m)
{
    if (m == 0 || (m >= 0x180 && m < 0x200)) return MG_OBJECT;
    if (m == 0x17FC) return MG_BEGIN_END;
    if (m >= 0x1800 && m < 0x1820) return MG_ARRAYS;   // array elements, draw arrays, inline arrays
    if (m >= 0x1400 && m < 0x17FC) return MG_VTXDATA;  // immediate vertex data, array offsets / formats
    if ((m >= 0x0B00 && m < 0x0C00) || (m >= 0x1E94 && m < 0x1EAC)) return MG_XFORM;  // programs, constants
    if (m >= 0x1B00 && m < 0x1C00) return MG_TEXTURE;
    return MG_OTHER;
}

const char *Nv2a::method_group_name(int g)
{
    static const char *const n[MG_N] = {"begin_end", "arrays", "vtxdata", "xform", "texture", "object", "other"};
    return g >= 0 && g < MG_N ? n[g] : "?";
}

}  // namespace olive

namespace olive {
Nv2a::Overlay Nv2a::overlay() const
{
    // register layout as in envytools / xemu (NV_PVIDEO_*): buffer 0 only (D3D uses one). From the shadow copy:
    // any thread may ask, without the lock (a frame may see half of an update)
    Overlay o;
    const uint32_t P = 0x8000;
    if (!(pv(P + 0x700) & 1) || (pv(P + 0x704) & 1)) return o;  // BUFFER_0_USE, STOP
    const uint32_t size_in = pv(P + 0x928), point_in = pv(P + 0x930), point_out = pv(P + 0x948),
                   size_out = pv(P + 0x950), fmt = pv(P + 0x958);
    o.addr = (pv(P + 0x900) + pv(P + 0x920)) & (ram_size - 1);
    o.pitch = fmt & 0x1FFF;
    o.uyvy = !((fmt >> 16) & 1);  // COLOR 1: LE_CR8YB8CB8YA8 (bytes Y0 U Y1 V, YUY2); 0: LE_YB8CR8YA8CB8 (UYVY)
    o.keyed = (fmt >> 20) & 1;
    o.key = pv(P + 0xB00);
    o.in_w = size_in & 0x7FF, o.in_h = (size_in >> 16) & 0x7FF;
    o.s0 = point_in & 0x7FFF, o.t0 = point_in >> 17;
    o.ds_dx = pv(P + 0x938), o.dt_dy = pv(P + 0x940);
    o.out_x = point_out & 0xFFF, o.out_y = (point_out >> 16) & 0xFFF;
    o.out_w = size_out & 0xFFF, o.out_h = (size_out >> 16) & 0xFFF;
    o.active = o.pitch && o.in_w && o.in_h && o.out_w && o.out_h;
    return o;
}
}  // namespace olive
