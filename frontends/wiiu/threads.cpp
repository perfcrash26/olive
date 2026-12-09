// Helper threads: the per-core load spinners and the watchdog
#include "app.h"

// per-core load: lowest-priority spinners on each core add up the time they get (a gap over 20 us means something
// else ran). Content marker "coreutil"; logged as UTIL every 5 s with the GPU's busy time.
int spinner_thread(int core, const char **)
{
    OSTime last = OSGetSystemTime();
    const OSTime gap = OSMicrosecondsToTicks(20);
    while (!g_spin_stop) {
        OSTime t = OSGetSystemTime();
        if (t - last < gap) g_idle_ticks[core] += t - last;
        last = t;
    }
    return 0;
}

int watchdog_thread(int, const char **)
{
    uint64_t last_runs = 0, last_change = OSGetSystemTime();
    while (!g_quit) {
        for (int i = 0; i < 50 && !g_quit; i++) OSSleepTicks(OSMillisecondsToTicks(100));
        if (g_quit || !g_m) break;
        olive::Machine &m = *g_m;
        uint64_t runs = g_emu_runs;
        if (runs != last_runs) last_runs = runs, last_change = OSGetSystemTime();
        // racy reads on purpose (the emulator may hold the lock forever): good enough to see where it is
        const olive::Thread *t = m.cur;
        WHBLogPrintf("[olive] WDOG emu stage %d runs %llu (no progress %llu ms) main stage %d | instr %llu vblanks %llu"
                     " thread %u eip %08x irql %u",
                     g_emu_stage, (unsigned long long)runs, (unsigned long long)ms_since(last_change), g_main_stage,
                     (unsigned long long)m.instructions, (unsigned long long)m.vblanks, t ? t->id : 0u,
                     t ? t->cpu.eip : 0u, (unsigned)m.irql());
    }
    return 0;
}

// marker asyncread: the host side of Machine::io_submit. One thread on core 2 reads the jobs in order with its own
// descriptors (the emulator thread's stay its own); the reads wait in the file system process, so it needs little
// CPU. The emulator waits for a job only when its due time (the guest's drive model) comes before the read ends.
#include <coreinit/condition.h>
#include <fcntl.h>
#include <unistd.h>
#include <deque>
#include <memory>
#include <vector>
namespace {
OSThread g_io_thread;
OSMutex g_io_lock;
OSCondition g_io_cond;
std::deque<std::shared_ptr<olive::Machine::HostRead>> g_io_jobs;
bool g_io_started, g_io_stop;
int io_worker_thread(int, const char **)
{
    struct Fd { std::string path; int fd; uint64_t used; };
    std::vector<Fd> fds;
    uint64_t clock = 0;
    for (;;) {
        OSLockMutex(&g_io_lock);
        while (g_io_jobs.empty() && !g_io_stop) OSWaitCond(&g_io_cond, &g_io_lock);
        if (g_io_jobs.empty()) { OSUnlockMutex(&g_io_lock); break; }
        std::shared_ptr<olive::Machine::HostRead> j = g_io_jobs.front();
        g_io_jobs.pop_front();
        OSUnlockMutex(&g_io_lock);
        int fd = -1;
        for (auto &e : fds)
            if (e.path == j->path) fd = e.fd, e.used = ++clock;
        if (fd < 0) {
            if (fds.size() >= 4) {  // few descriptors: the file system process allows only a small number in all
                size_t lru = 0;
                for (size_t i = 1; i < fds.size(); i++)
                    if (fds[i].used < fds[lru].used) lru = i;
                ::close(fds[lru].fd);
                fds.erase(fds.begin() + (ptrdiff_t)lru);
            }
            fd = ::open(j->path.c_str(), O_RDONLY);
            if (fd >= 0) fds.push_back({j->path, fd, ++clock});
        }
        j->data.resize(j->len);
        const ssize_t got = fd >= 0 && ::lseek(fd, (off_t)j->pos, SEEK_SET) >= 0 ? ::read(fd, j->data.data(), j->len) : -1;
        j->got = (int32_t)got;
        j->done.store(true, std::memory_order_release);
    }
    for (auto &e : fds) ::close(e.fd);
    return 0;
}
}  // namespace

void io_worker_start(olive::Machine &m)
{
    static uint8_t stack[64 * 1024] __attribute__((aligned(16)));
    OSInitMutex(&g_io_lock);
    OSInitCond(&g_io_cond);
    g_io_stop = false;
    if (!OSCreateThread(&g_io_thread, io_worker_thread, 0, nullptr, stack + sizeof stack, sizeof stack, 17,
                        OS_THREAD_ATTRIB_AFFINITY_CPU2)) {
        WHBLogPrint("[olive] asyncread: no worker thread (reads stay synchronous)");
        return;
    }
    OSSetThreadName(&g_io_thread, "olive io");
    OSResumeThread(&g_io_thread);
    g_io_started = true;
    m.io_submit = [](std::shared_ptr<olive::Machine::HostRead> j) {
        OSLockMutex(&g_io_lock);
        g_io_jobs.push_back(std::move(j));
        OSSignalCond(&g_io_cond);
        OSUnlockMutex(&g_io_lock);
    };
    m.io_wait = [] { OSSleepTicks(OSMicrosecondsToTicks(100)); };
    m.async_reads = true;
    WHBLogPrint("[olive] asyncread on: disc reads complete later (drive model 1 ms + 16 MB/s), host reads on core 2");
}

void io_worker_stop()
{
    if (!g_io_started) return;
    OSLockMutex(&g_io_lock);
    g_io_stop = true;
    OSSignalCond(&g_io_cond);
    OSUnlockMutex(&g_io_lock);
    int r;
    OSJoinThread(&g_io_thread, &r);
    g_io_started = false;
}
