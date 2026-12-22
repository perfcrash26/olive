// funit step 5b: the unit build worker (worker.h)
#include "jit/funit/worker.h"

#include <stdlib.h>
#ifdef __WIIU__
#include <malloc.h>
#endif

namespace x86 {
namespace jit {

UnitWorker::UnitWorker(int mode, unsigned core) : mode_(mode)
{
    if (mode_ != 1) { ok_ = true; return; }
#ifdef __WIIU__
    const uint32_t ss = 256 << 10;
    stack_ = memalign(16, ss);
    const OSThreadAttributes aff = core == 0 ? OS_THREAD_ATTRIB_AFFINITY_CPU0
                                   : core == 1 ? OS_THREAD_ATTRIB_AFFINITY_CPU1 : OS_THREAD_ATTRIB_AFFINITY_CPU2;
    // priority 20: below the GPU parser / APU threads (16) and bink (17) that may share the core
    if (!stack_ || !OSCreateThread(&th_, entry, 0, (char *)this, (uint8_t *)stack_ + ss, ss, 20, aff)) {
        free(stack_), stack_ = nullptr;
        return;
    }
    OSSetThreadName(&th_, "olive unit build");
    OSResumeThread(&th_);
#else
    (void)core;
    th_ = std::thread([this] { loop(); });
#endif
    ok_ = true;
}

#ifdef __WIIU__
int UnitWorker::entry(int, const char **argv)
{
    ((UnitWorker *)argv)->loop();
    return 0;
}
#endif

UnitWorker::~UnitWorker()
{
    if (mode_ == 1 && ok_) {
        {
            std::lock_guard<std::mutex> lk(mx_);
            stop_ = true;
        }
        cv_.notify_all();
#ifdef __WIIU__
        OSJoinThread(&th_, nullptr);
        free(stack_);
#else
        th_.join();
#endif
    }
    for (Tier2::Job *jb : in_) delete jb;
    for (Tier2::Job *jb : out_) delete jb;
}

void UnitWorker::loop()
{
    for (;;) {
        Tier2::Job *jb;
        {
            std::unique_lock<std::mutex> lk(mx_);
            cv_.wait(lk, [this] { return stop_ || !in_.empty(); });
            if (stop_) return;
            jb = in_.front();
            in_.pop_front();
        }
        Tier2::build(*jb);
        std::lock_guard<std::mutex> lk(mx_);
        out_.push_back(jb);
        done_n_.fetch_add(1, std::memory_order_release);
    }
}

void UnitWorker::push(Tier2::Job *jb, uint64_t now)
{
    pending_.insert(jb->entry);
    asked[jb->entry] = now;
    if (mode_ != 1) {
        in_.push_back(jb);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mx_);
        in_.push_back(jb);
    }
    cv_.notify_one();
}

void UnitWorker::take(std::vector<std::unique_ptr<Tier2::Job>> &done)
{
    if (!any_done()) return;
    std::deque<Tier2::Job *> got;
    if (mode_ != 1) {  // mode 2: build them here, in request order
        for (Tier2::Job *jb : in_) Tier2::build(*jb), got.push_back(jb);
        in_.clear();
    } else {
        const uint32_t n = done_n_.load(std::memory_order_acquire);
        std::unique_lock<std::mutex> lk(mx_, std::try_to_lock);
        if (!lk.owns_lock()) return;
        got.swap(out_);
        seen_ = n;  // jobs finished after the load are in out_ now or later; the next check sees done_n_ moved
    }
    for (Tier2::Job *jb : got) pending_.erase(jb->entry), done.emplace_back(jb);
}

}  // namespace jit
}  // namespace x86
