// NV2A: the MMIO window (PMC, PFIFO, PTIMER, PFB, PGRAPH, PCRTC, PRAMDAC, PRAMIN, the user area), instance and guest
// memory access, the interrupt lines, vblank and the video overlay registers (nv2a.h). The pusher and puller:
// pfifo.cpp; the GPU thread: gpu_thread.cpp; methods: pgraph.cpp.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <thread>

#include "common/ledger.h"
#include "common/log.h"
#include "hw/nv2a/nv2a_regs.h"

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

Nv2a::Nv2a() : ramin_(0x100000)
{
    regs_[PFB + 0x200] = 0x03070103;      // CFG0: 4 memory partitions
    regs_[PRAMDAC + 0x500] = 0x00011C01;  // NVPLL_COEFF (core clock)
    regs_[PRAMDAC + 0x504] = 0x00007702;  // MPLL_COEFF
    regs_[PRAMDAC + 0x508] = 0x0003C20D;  // VPLL_COEFF
    for (auto &a : inline_attr_) a[3] = 1.0f;
    for (uint32_t k = 0; k < 0x2000; k += 4) kk_[k >> 2] = (uint8_t)kelvin_kind(k), krow_[k >> 2] = (int8_t)fixed_row(k);
}

void Nv2a::ramin_w32(uint32_t a, uint32_t v)
{
    a &= 0xFFFFC;
    for (int i = 0; i < 4; i++) ramin_[a + i] = (uint8_t)(v >> (8 * i));
    fetch_dirty_ = true;  // DMA objects may have changed
}
void Nv2a::ram_w32(uint32_t pa, uint32_t v)
{
    pa &= (ram_size - 1) & ~3u;
    for (int i = 0; i < 4; i++) ram[pa + i] = (uint8_t)(v >> (8 * i));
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
        switch (off & 0xFFFF) {
        case 0x40: return dma && cur ? put_now() : 0;
        case 0x44: return dma && cur ? __atomic_load_n(&pf(PF_CACHE1_DMA_GET), __ATOMIC_RELAXED) : 0;
        case 0x48: return dma && cur ? __atomic_load_n(&pf(PF_CACHE1_REF), __ATOMIC_RELAXED) : 0;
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
    if (a == PVIDEO_STOP && (val & 1)) {  // the overlay stops: its buffers are released (as in xemu). The XDK's
        regs_[PVIDEO_BUFFER] = 0;         // EnableOverlay(FALSE) writes STOP, then spins until BUFFER reads 0
        __atomic_store_n(&pvideo_[(PVIDEO_BUFFER & 0xFFF) >> 2], 0u, __ATOMIC_RELAXED);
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

void Nv2a::raise_pgraph(uint32_t bits)
{
    pgraph_intr_ |= bits;
    if (pgraph_intr_en_ & bits) set_edge(true);
}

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
