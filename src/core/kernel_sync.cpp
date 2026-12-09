// Kernel HLE: handles, critical sections, events, semaphores, mutants, waits, timers
#include "core/kernel_internal.h"

namespace olive {
namespace kern {

void close_file(Machine &m, uint32_t id);
constexpr uint32_t FILE_OBJECT_MAGIC = 0x454C4946;  // see the file I/O section
K(NtClose)
{
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (k.m.trace_io) k.m.logf("[io] close handle %#x (object %08x)", k.arg(0), obj);
    if (!k.m.handle_close(k.arg(0))) return STATUS_INVALID_HANDLE;
    if (obj >= HLE_BASE && k.m.rd32(obj) == FILE_OBJECT_MAGIC) close_file(k.m, k.m.rd32(obj + 8));
    return STATUS_SUCCESS;
}
K(ObReferenceObjectByHandle)
{
    // (Handle, ObjectType, ReturnedObject*)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    k.m.wr32(k.arg(2), obj);
    return STATUS_SUCCESS;
}
K(ObfReferenceObject) { return 0; }
K(ObfDereferenceObject) { return 0; }
K(NtDuplicateObject)
{
    // (SourceHandle, TargetHandle*, Options)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    k.m.wr32(k.arg(1), k.m.handle_new(obj));
    if (k.m.trace_io) k.m.logf("[io] duplicate handle %#x options %#x", k.arg(0), k.arg(2));
    if (k.arg(2) & 1) k.m.handle_close(k.arg(0));
    return STATUS_SUCCESS;
}

// memory

K(RtlInitializeCriticalSection)
{
    uint32_t cs = k.arg(0);
    k.m.zero(cs, 28);
    init_header(k.m, cs, EventSynchronizationObject, 4, 0);
    k.m.wr32(cs + off::CS_LockCount, 0xFFFFFFFFu);
    return 0;
}
static void cs_acquire(Machine &m, uint32_t cs, uint32_t ethread)
{
    m.wr32(cs + off::CS_LockCount, m.rd32(cs + off::CS_LockCount) + 1);
    m.wr32(cs + off::CS_RecursionCount, m.rd32(cs + off::CS_RecursionCount) + 1);
    m.wr32(cs + off::CS_OwningThread, ethread);
}
// a thread blocked in RtlEnterCriticalSection: waits on the section alone, without a timeout
static bool cs_waiter(const Thread &t, uint32_t cs)
{
    return !t.terminated && !t.wait_done && t.wait == Thread::Wait::Any && t.wait_objs.size() == 1 && t.wait_objs[0] == cs &&
           t.wake_at == UINT64_MAX;
}
K(RtlEnterCriticalSection)
{
    // contended: the thread blocks on the section (its header is an event, never signaled) until the owner leaves it
    // and hands it over (RtlLeaveCriticalSection), as the kernel's wait on the section's event. Spinning instead kept a
    // ready thread on the CPU, so guest time never skipped ahead while the owner waited (MvC2's DirectMusic threads:
    // a crawl of about 1/200 speed once its sound effects run)
    uint32_t cs = k.arg(0), owner = k.m.rd32(cs + off::CS_OwningThread);
    k.t.cs_owner = 0;
    if (owner && owner != k.t.ethread) { k.block(Thread::Wait::Any, {cs}, UINT64_MAX); return 0; }
    cs_acquire(k.m, cs, k.t.ethread);
    return 0;
}
K(RtlTryEnterCriticalSection)
{
    uint32_t cs = k.arg(0), owner = k.m.rd32(cs + off::CS_OwningThread);
    if (owner && owner != k.t.ethread) return 0;
    k.m.wr32(cs + off::CS_LockCount, k.m.rd32(cs + off::CS_LockCount) + 1);
    k.m.wr32(cs + off::CS_RecursionCount, k.m.rd32(cs + off::CS_RecursionCount) + 1);
    k.m.wr32(cs + off::CS_OwningThread, k.t.ethread);
    return 1;
}
K(RtlLeaveCriticalSection)
{
    uint32_t cs = k.arg(0), rec = k.m.rd32(cs + off::CS_RecursionCount);
    if (rec) rec--;
    k.m.wr32(cs + off::CS_RecursionCount, rec);
    k.m.wr32(cs + off::CS_LockCount, k.m.rd32(cs + off::CS_LockCount) - 1);
    if (rec) return 0;
    k.m.wr32(cs + off::CS_OwningThread, 0);
    // hand the section to a blocked thread: the highest priority, then the lowest thread id; its call completes
    Thread *next = nullptr;
    for (auto &t : k.m.threads)
        if (cs_waiter(*t, cs) && (!next || t->priority > next->priority)) next = t.get();
    if (next) {
        cs_acquire(k.m, cs, next->ethread);
        next->wait_done = true;
        next->wait_status = 0;
    }
    return 0;
}

// events, semaphores, mutants
K(KeInitializeEvent) { init_header(k.m, k.arg(0), (uint8_t)k.arg(1), 4, k.arg(2)); return 0; }
K(KeSetEvent) { uint32_t o = signal(k.m, k.arg(0)); set_signal(k.m, k.arg(0), 1); return o; }
K(KeResetEvent) { uint32_t o = signal(k.m, k.arg(0)); set_signal(k.m, k.arg(0), 0); return o; }
// pulse: release the threads waiting on the event now (all of them for a notification event, one for a
// synchronization event, which auto-resets on acquire), then leave it non-signaled
static void pulse(Machine &m, uint32_t ev)
{
    set_signal(m, ev, 1);
    for (auto &t : m.threads) {
        if (t->terminated || t->wait_done || (t->wait != Thread::Wait::Any && t->wait != Thread::Wait::All)) continue;
        bool waits = false;
        for (uint32_t o : t->wait_objs) waits |= o == ev;
        uint32_t st;
        if (waits && m.wait_satisfied(*t, st)) { t->wait_done = true; t->wait_status = st; }
    }
    set_signal(m, ev, 0);
}
K(KePulseEvent) { uint32_t o = signal(k.m, k.arg(0)); pulse(k.m, k.arg(0)); return o; }
K(KeInitializeSemaphore)
{
    // (Semaphore*, Count, Limit)
    init_header(k.m, k.arg(0), SemaphoreObject, 5, k.arg(1));
    k.m.wr32(k.arg(0) + off::KSEMAPHORE_Limit, k.arg(2));
    return 0;
}
K(KeReleaseSemaphore)
{
    // (Semaphore*, Increment, Adjustment, Wait)
    uint32_t o = signal(k.m, k.arg(0));
    set_signal(k.m, k.arg(0), o + k.arg(2));
    return o;
}
K(KeInitializeMutant)
{
    // (Mutant*, InitialOwner)
    init_header(k.m, k.arg(0), MutantObject, 8, k.arg(1) ? 0 : 1);
    k.m.wr32(k.arg(0) + off::KMUTANT_OwnerThread, k.arg(1) ? k.t.ethread : 0);
    return 0;
}
K(KeReleaseMutant)
{
    uint32_t mu = k.arg(0), o = signal(k.m, mu);
    set_signal(k.m, mu, o + 1);
    if ((int32_t)o + 1 > 0) k.m.wr32(mu + off::KMUTANT_OwnerThread, 0);
    return o;
}
uint32_t new_object(Call &k, uint32_t handle_out, uint32_t size, uint8_t type, uint32_t dwords, uint32_t state)
{
    uint32_t obj = k.m.pool_alloc(size);
    if (!obj) return STATUS_NO_MEMORY;
    init_header(k.m, obj, type, dwords, state);
    k.m.wr32(handle_out, k.m.handle_new(obj));
    return STATUS_SUCCESS;
}
K(NtCreateEvent)
{
    // (EventHandle*, ObjectAttributes, EventType, InitialState)
    return new_object(k, k.arg(0), 16, (uint8_t)k.arg(2), 4, k.arg(3));
}
K(NtSetEvent)
{
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    if (k.arg(1)) k.m.wr32(k.arg(1), signal(k.m, obj));
    set_signal(k.m, obj, 1);
    return STATUS_SUCCESS;
}
K(NtClearEvent)
{
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    set_signal(k.m, obj, 0);
    return STATUS_SUCCESS;
}
K(NtPulseEvent)
{
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    if (k.arg(1)) k.m.wr32(k.arg(1), signal(k.m, obj));
    pulse(k.m, obj);
    return STATUS_SUCCESS;
}
K(NtCreateSemaphore)
{
    // (SemaphoreHandle*, ObjectAttributes, InitialCount, MaximumCount)
    uint32_t st = new_object(k, k.arg(0), 20, SemaphoreObject, 5, k.arg(2));
    if (st == STATUS_SUCCESS) k.m.wr32(k.m.handle_object(k.m.rd32(k.arg(0))) + off::KSEMAPHORE_Limit, k.arg(3));
    return st;
}
K(NtReleaseSemaphore)
{
    // (SemaphoreHandle, ReleaseCount, PreviousCount*)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    uint32_t o = signal(k.m, obj);
    if (k.arg(2)) k.m.wr32(k.arg(2), o);
    set_signal(k.m, obj, o + k.arg(1));
    return STATUS_SUCCESS;
}
K(NtCreateMutant)
{
    // (MutantHandle*, ObjectAttributes, InitialOwner)
    uint32_t st = new_object(k, k.arg(0), 32, MutantObject, 8, k.arg(2) ? 0 : 1);
    if (st == STATUS_SUCCESS && k.arg(2)) k.m.wr32(k.m.handle_object(k.m.rd32(k.arg(0))) + off::KMUTANT_OwnerThread, k.t.ethread);
    return st;
}
K(NtReleaseMutant)
{
    uint32_t mu = k.m.handle_object(k.arg(0));
    if (!mu) return STATUS_INVALID_HANDLE;
    if (k.m.rd32(mu + off::KMUTANT_OwnerThread) != k.t.ethread) return STATUS_MUTANT_NOT_OWNED;
    uint32_t o = signal(k.m, mu);
    if (k.arg(1)) k.m.wr32(k.arg(1), o);
    set_signal(k.m, mu, o + 1);
    if ((int32_t)o + 1 > 0) k.m.wr32(mu + off::KMUTANT_OwnerThread, 0);
    return STATUS_SUCCESS;
}

// waits
K(KeWaitForSingleObject)
{
    // (Object*, WaitReason, WaitMode, Alertable, Timeout*)
    if (run_user_apcs(k, k.arg(2), k.arg(3))) return STATUS_USER_APC;
    const uint64_t dl = deadline(k.m, k.arg(4));
    uint32_t st;
    if (wait_now(k, Thread::Wait::Any, {k.arg(0)}, dl, st)) return st;
    k.block(Thread::Wait::Any, {k.arg(0)}, dl);
    return 0;
}
K(KeWaitForMultipleObjects)
{
    // (Count, Object[]*, WaitType (0 all, 1 any), WaitReason, WaitMode, Alertable, Timeout*, WaitBlockArray)
    if (run_user_apcs(k, k.arg(4), k.arg(5))) return STATUS_USER_APC;
    std::vector<uint32_t> objs;
    for (uint32_t i = 0; i < k.arg(0); i++) objs.push_back(k.m.rd32(k.arg(1) + 4 * i));
    const Thread::Wait w = k.arg(2) == 0 ? Thread::Wait::All : Thread::Wait::Any;
    const uint64_t dl = deadline(k.m, k.arg(6));
    uint32_t st;
    if (wait_now(k, w, objs, dl, st)) return st;
    k.block(w, objs, dl);
    return 0;
}
K(NtWaitForSingleObject)
{
    // (Handle, Alertable, Timeout*)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    const uint64_t dl = deadline(k.m, k.arg(2));
    uint32_t st;
    if (wait_now(k, Thread::Wait::Any, {obj}, dl, st)) return st;
    k.block(Thread::Wait::Any, {obj}, dl);
    return 0;
}
K(NtWaitForSingleObjectEx)
{
    // (Handle, WaitMode, Alertable, Timeout*)
    if (run_user_apcs(k, k.arg(1), k.arg(2))) return STATUS_USER_APC;
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj) return STATUS_INVALID_HANDLE;
    const uint64_t dl = deadline(k.m, k.arg(3));
    uint32_t st;
    if (wait_now(k, Thread::Wait::Any, {obj}, dl, st)) return st;
    k.block(Thread::Wait::Any, {obj}, dl);
    return 0;
}
K(NtWaitForMultipleObjectsEx)
{
    // (Count, Handles[]*, WaitType, WaitMode, Alertable, Timeout*)
    if (run_user_apcs(k, k.arg(3), k.arg(4))) return STATUS_USER_APC;
    std::vector<uint32_t> objs;
    for (uint32_t i = 0; i < k.arg(0); i++) {
        uint32_t o = k.m.handle_object(k.m.rd32(k.arg(1) + 4 * i));
        if (!o) return STATUS_INVALID_HANDLE;
        objs.push_back(o);
    }
    const Thread::Wait w = k.arg(2) == 0 ? Thread::Wait::All : Thread::Wait::Any;
    const uint64_t dl = deadline(k.m, k.arg(5));
    uint32_t st;
    if (wait_now(k, w, objs, dl, st)) return st;
    k.block(w, objs, dl);
    return 0;
}

// time and IRQL

// ---------------------------------------------------------------- timers
// KTIMER: Header 0 (Type 8 notification / 9 synchronization, Inserted at byte 3), DueTime 16, TimerListEntry 24,
// Dpc 32, Period 36 (ms). Armed timers live in Machine::timers; kernel_tick fires them (Machine::fire_timers).
K(KeInitializeTimerEx)
{
    // (Timer*, TimerType: 0 notification, 1 synchronization)
    uint32_t t = k.arg(0);
    k.m.timers.erase(t);
    init_header(k.m, t, k.arg(1) ? TimerSynchronizationObject : TimerNotificationObject, 10, 0);
    k.m.zero(t + 16, 24);
    return 0;
}
uint32_t set_timer(Call &k, uint32_t t, int64_t due, uint32_t period, uint32_t dpc)
{
    bool was = k.m.timers.count(t) != 0;
    uint64_t now = k.m.time_100ns();
    Machine::Timer tm;
    tm.due = due < 0 ? now + (uint64_t)(-due) : (uint64_t)due;
    tm.period_ms = period;
    tm.dpc = dpc;
    k.m.timers[t] = tm;
    set_signal(k.m, t, 0);
    k.m.wr8(t + 3, 1);
    k.m.wr64(t + 16, tm.due);
    k.m.wr32(t + 32, dpc);
    k.m.wr32(t + 36, period);
    return was;
}
// (Timer*, DueTime LARGE_INTEGER by value, Dpc*) / (Timer*, DueTime, Period, Dpc*)
K(KeSetTimer) { return set_timer(k, k.arg(0), (int64_t)((uint64_t)k.arg(2) << 32 | k.arg(1)), 0, k.arg(3)); }
K(KeSetTimerEx) { return set_timer(k, k.arg(0), (int64_t)((uint64_t)k.arg(2) << 32 | k.arg(1)), k.arg(3), k.arg(4)); }
K(KeCancelTimer)
{
    uint32_t t = k.arg(0);
    bool was = k.m.timers.erase(t) != 0;
    k.m.wr8(t + 3, 0);
    return was;
}


}  // namespace kern
}  // namespace olive
