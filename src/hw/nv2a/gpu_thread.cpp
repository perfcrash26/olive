// NV2A threaded mode: the GPU thread runs the pusher while the guest CPU runs; the emulator thread hands it work
// and waits (quiesce) where the guest may look at what the GPU wrote (nv2a.h)
#include <algorithm>
#include <thread>

#include "common/ledger.h"
#include "common/log.h"
#include "hw/nv2a/nv2a_regs.h"

namespace olive {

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
    draining_.store(false, std::memory_order_relaxed);
    if (prof_clock) {
        const uint64_t d = prof_clock() - t0;
        cpu_quiesce_ticks += d, q_ticks[why] += d;
        drain_wall_ticks += d;
    }
}

}  // namespace olive
