// High-level emulation of xboxkrnl.exe exports. Each import in the XBE points at a thunk; the run loop calls
// kern::call() with the ordinal and the handler reads arguments from the guest stack (or ECX/EDX for fastcall).
// This file: the handler table, kernel data exports, timers and dispatch; handlers in kernel_*.cpp.
#include "kernel/kernel_internal.h"
#include "common/prof.h"
#include "jit/jit.h"

namespace olive {
namespace kern {

struct HandlerEntry {
    uint32_t ordinal;
    Handler fn;
};
#define H(name) {ORD_##name, k_##name}
const HandlerEntry k_handlers[] = {
    H(DbgPrint), H(HalReturnToFirmware), H(KeBugCheck), H(KeBugCheckEx), H(DbgBreakPoint), H(AvGetSavedDataAddress),
    H(AvSetSavedDataAddress), H(AvSetDisplayMode), H(AvSendTVEncoderOption), H(HalGetInterruptVector),
    H(KeInitializeInterrupt), H(KeConnectInterrupt), H(KeDisconnectInterrupt), H(KeInitializeDpc), H(KeInsertQueueDpc),
    H(KeRemoveQueueDpc), H(KeGetCurrentThread), H(PsCreateSystemThreadEx), H(PsCreateSystemThread),
    H(PsTerminateSystemThread), H(NtYieldExecution), H(KeDelayExecutionThread), H(KeSetBasePriorityThread), H(NtUserIoApcDispatcher),
    H(KeSetPriorityThread), H(KeQueryBasePriorityThread), H(KeAlertThread),
    H(NtResumeThread), H(NtSuspendThread), H(NtClose), H(ObReferenceObjectByHandle), H(ObfReferenceObject),
    H(ObfDereferenceObject), H(NtDuplicateObject), H(NtAllocateVirtualMemory), H(NtFreeVirtualMemory),
    H(NtQueryVirtualMemory), H(NtProtectVirtualMemory), H(MmAllocateContiguousMemory), H(MmAllocateContiguousMemoryEx), H(MmFreeContiguousMemory),
    H(MmAllocateSystemMemory), H(MmFreeSystemMemory), H(MmGetPhysicalAddress), H(MmQueryAllocationSize),
    H(MmPersistContiguousMemory), H(MmClaimGpuInstanceMemory), H(MmCreateKernelStack), H(MmDeleteKernelStack), H(FscGetCacheSize), H(FscSetCacheSize), H(FscInvalidateIdleBlocks), H(MmSetAddressProtect), H(MmQueryAddressProtect), H(MmMapIoSpace), H(MmUnmapIoSpace),
    H(ExAllocatePool), H(ExAllocatePoolWithTag), H(ExFreePool), H(RtlInitializeCriticalSection),
    H(RtlEnterCriticalSection), H(RtlTryEnterCriticalSection), H(RtlLeaveCriticalSection), H(KeInitializeEvent),
    H(KeSetEvent), H(KeResetEvent), H(KePulseEvent), H(KeInitializeSemaphore), H(KeReleaseSemaphore),
    H(KeInitializeMutant), H(KeReleaseMutant), H(NtCreateEvent), H(NtSetEvent), H(NtClearEvent), H(NtPulseEvent),
    H(NtCreateSemaphore), H(NtReleaseSemaphore), H(NtCreateMutant), H(NtReleaseMutant), H(KeWaitForSingleObject),
    H(KeWaitForMultipleObjects), H(NtWaitForSingleObject), H(NtWaitForSingleObjectEx), H(NtWaitForMultipleObjectsEx),
    H(KeQueryPerformanceCounter), H(KeQueryPerformanceFrequency), H(KeQuerySystemTime), H(KeQueryInterruptTime),
    H(KeRaiseIrqlToDpcLevel), H(KeRaiseIrqlToSynchLevel), H(KfRaiseIrql), H(KfLowerIrql),
    H(KeGetCurrentIrql), H(InterlockedIncrement), H(InterlockedDecrement), H(InterlockedExchange),
    H(InterlockedExchangeAdd), H(InterlockedCompareExchange), H(RtlZeroMemory), H(RtlFillMemory), H(RtlFillMemoryUlong),
    H(RtlMoveMemory), H(RtlCompareMemory), H(RtlCompareMemoryUlong), H(RtlInitAnsiString), H(RtlInitUnicodeString),
    H(RtlNtStatusToDosError), H(RtlRaiseException), H(XeLoadSection), H(XeUnloadSection), H(XcSHAInit), H(XcSHAUpdate),
    H(XcSHAFinal), H(ExQueryNonVolatileSetting), H(HalReadWritePCISpace), H(NtOpenSymbolicLinkObject),
    H(NtQuerySymbolicLinkObject), H(IoCreateSymbolicLink), H(IoDeleteSymbolicLink),
    H(NtCreateFile), H(NtOpenFile), H(IoCreateFile), H(NtReadFile), H(NtWriteFile), H(NtFlushBuffersFile),
    H(NtQueryInformationFile), H(NtSetInformationFile), H(NtQueryDirectoryFile), H(NtQueryFullAttributesFile),
    H(NtDeleteFile), H(NtQueryVolumeInformationFile), H(NtDeviceIoControlFile), H(NtFsControlFile),
    H(NtOpenDirectoryObject), H(NtQueryDirectoryObject),
    H(HalReadSMBusValue), H(HalWriteSMBusValue), H(HalRegisterShutdownNotification), H(MmLockUnlockBufferPages),
    H(MmLockUnlockPhysicalPage), H(PhyInitialize), H(PhyGetLinkState), H(MmQueryStatistics), H(XcRC4Key),
    H(XcRC4Crypt), H(XcHMAC), H(XcDESKeyParity), H(XcKeyTable), H(XcBlockCryptCBC), H(XcModExp),
    H(KeInitializeTimerEx), H(KeSetTimer), H(KeSetTimerEx), H(KeCancelTimer), H(KeSetDisableBoostThread),
    H(KeStallExecutionProcessor), H(KeSaveFloatingPointState), H(KeRestoreFloatingPointState), H(KeSynchronizeExecution),
    H(ExQueryPoolBlockSize), H(HalIsResetOrShutdownPending), H(HalInitiateShutdown), H(RtlEqualString),
    H(RtlAnsiStringToUnicodeString), H(RtlUnicodeStringToAnsiString), H(RtlTimeToTimeFields), H(RtlTimeFieldsToTime),
    H(RtlUnwind), H(IoCreateDevice), H(IoStartPacket), H(IoStartNextPacket), H(IofCompleteRequest),
    H(IoMarkIrpMustComplete), H(IoInvalidDeviceRequest),
};

Handler g_handler[MAX_ORDINAL + 1];
uint32_t g_data_addr[MAX_ORDINAL + 1];


// ---------------------------------------------------------------- kernel data exports
void setup_data(Machine &m)
{
    for (const auto &h : k_handlers) g_handler[h.ordinal] = h.fn;
    uint32_t a = KDATA_BASE;
    for (uint32_t o = 1; o <= MAX_ORDINAL; o++) {
        const Export *e = export_info(o);
        if (!e || e->kind != DATA) continue;
        g_data_addr[o] = a;
        a += 0x100;
    }
    auto d = [&](uint32_t ord) { return g_data_addr[ord]; };
    // XboxKrnlVersion: 1.0.5838.1 (a late retail kernel)
    m.wr16(d(ORD_XboxKrnlVersion) + 0, 1);
    m.wr16(d(ORD_XboxKrnlVersion) + 2, 0);
    m.wr16(d(ORD_XboxKrnlVersion) + 4, 5838);
    m.wr16(d(ORD_XboxKrnlVersion) + 6, 1);
    // XboxHardwareInfo: Flags, GpuRevision, McpRevision
    m.wr32(d(ORD_XboxHardwareInfo) + 0, 0x00000020);
    m.wr8(d(ORD_XboxHardwareInfo) + 4, 0xD3);
    m.wr8(d(ORD_XboxHardwareInfo) + 5, 0xD3);
    m.wr32(d(ORD_KeTimeIncrement), 10000);  // 1 ms in 100 ns units
    m.wr32(d(ORD_HalDiskCachePartitionCount), 3);
    m.wr8(d(ORD_KdDebuggerNotPresent), 1);
    // XeImageFileName: ANSI_STRING -> "\Device\CdRom0\default.xbe"
    static const char img[] = "\\Device\\CdRom0\\default.xbe";
    uint32_t s = d(ORD_XeImageFileName) + 16;
    for (size_t i = 0; i < sizeof img; i++) m.wr8(s + (uint32_t)i, (uint8_t)img[i]);
    m.wr16(d(ORD_XeImageFileName) + 0, (uint16_t)(sizeof img - 1));
    m.wr16(d(ORD_XeImageFileName) + 2, (uint16_t)sizeof img);
    m.wr32(d(ORD_XeImageFileName) + 4, s);

    // KPCR (FS points here): NT_TIB, SelfPcr, Prcb, Irql, PrcbData.CurrentThread
    m.zero(KPCR_ADDR, off::KPCR_size);
    m.wr32(KPCR_ADDR + off::KPCR_ExceptionList, 0xFFFFFFFFu);
    m.wr32(KPCR_ADDR + off::KPCR_Self, KPCR_ADDR);
    m.wr32(KPCR_ADDR + off::KPCR_SelfPcr, KPCR_ADDR);
    m.wr32(KPCR_ADDR + off::KPCR_Prcb, KPCR_ADDR + off::KPCR_CurrentThread);
}

uint32_t import_address(Machine &m, uint32_t ordinal)
{
    const Export *e = export_info(ordinal);
    if (!e) { m.logf("[xbe] import of unknown kernel ordinal %u", ordinal); return THUNK_BASE; }
    if (e->kind == DATA) return g_data_addr[ordinal];
    return THUNK_BASE + 4 * ordinal;
}

uint64_t next_timer(const Machine &m)
{
    uint64_t t = UINT64_MAX;
    for (auto &kv : m.timers) t = std::min(t, kv.second.due);
    for (auto &p : m.pending_reads) t = std::min(t, p.due);  // asynchronous reads complete then (idle skips stop)
    return t;
}

void fire_timers(Machine &m)
{
    if (m.timers.empty()) return;
    uint64_t now = m.time_100ns();
    bool dpcs = false;
    for (auto it = m.timers.begin(); it != m.timers.end();) {
        uint32_t t = it->first;
        Machine::Timer &tm = it->second;
        if (tm.due > now) { ++it; continue; }
        set_signal(m, t, 1);
        if (uint32_t d = tm.dpc) {
            if (!m.rd8(d + 2)) {  // KeInsertQueueDpc(Dpc, low, high of the time)
                m.wr8(d + 2, 1);
                m.wr32(d + 20, (uint32_t)now);
                m.wr32(d + 24, (uint32_t)(now >> 32));
                m.dpc_queue.push_back(d);
                dpcs = true;
            }
        }
        if (tm.period_ms) {
            tm.due += (uint64_t)tm.period_ms * 10000;
            if (tm.due <= now) tm.due = now + (uint64_t)tm.period_ms * 10000;  // skipped time: no burst of catch-up
            ++it;
        } else {
            m.wr8(t + 3, 0);
            it = m.timers.erase(it);
        }
    }
    if (dpcs) m.run_dpcs();
}

void tick(Machine &m)
{
    m.hardware_tick();
    if (!m.pending_reads.empty()) io_complete(m, m.time_100ns());  // asynchronous disc reads now due
    fire_timers(m);
    uint64_t t = m.time_100ns(), up = t - m.boot_time;
    m.wr32(g_data_addr[ORD_KeTickCount], (uint32_t)m.tick_ms_.at(up));
    uint32_t st = g_data_addr[ORD_KeSystemTime], it = g_data_addr[ORD_KeInterruptTime];
    m.wr32(st + 4, (uint32_t)(t >> 32)); m.wr32(st, (uint32_t)t); m.wr32(st + 8, (uint32_t)(t >> 32));
    m.wr32(it + 4, (uint32_t)(up >> 32)); m.wr32(it, (uint32_t)up); m.wr32(it + 8, (uint32_t)(up >> 32));
}

// ---------------------------------------------------------------- dispatch
void finish_call(Machine &m, Thread &t, uint32_t eax, uint32_t pop)
{
    x86::Cpu &c = t.cpu;
    uint32_t ret = m.rd32(c.r[x86::ESP]);
    c.r[x86::ESP] += pop;
    c.r[x86::EAX] = eax;
    c.eip = ret;
}

void call(Machine &m, Thread &t, uint32_t ordinal)
{
    const Export *e = export_info(ordinal);
    Handler h = ordinal <= MAX_ORDINAL ? g_handler[ordinal] : nullptr;
    if (!e || !h) {
        m.logf("[kernel] unimplemented export %u %s (called from %08x)", ordinal, e ? e->name : "?",
             m.rd32(t.cpu.r[x86::ESP]));
        m.stopped = true;
        m.exit_code = 6;
        return;
    }
    static const bool trace = getenv("OLIVE_TRACE_KCALL") != nullptr;
    if (trace) {
        const x86::Cpu &c = t.cpu;
        m.logf("[kcall] %llu %s ret=%08x eax=%08x ecx=%08x edx=%08x ebx=%08x esp=%08x ebp=%08x esi=%08x edi=%08x efl=%08x",
             (unsigned long long)m.instructions, e->name, m.rd32(c.r[4]), c.r[0], c.r[1], c.r[2], c.r[3], c.r[4], c.r[5], c.r[6], c.r[7],
             c.eflags);
        static const bool stack = getenv("OLIVE_TRACE_KCALL_STACK") != nullptr;
        if (stack) {  // the EBP frame chain (return addresses), for frame-pointer code
            char b[160];
            int n = 0;
            uint32_t fp = c.r[5];
            for (int d = 0; d < 8 && fp && fp < 0x04000000 && n < 140; d++, fp = m.rd32(fp))
                n += snprintf(b + n, sizeof b - n, " %08x", m.rd32(fp + 4));
            m.logf("[kcall]   frames%s args %08x %08x %08x %08x %08x %08x", n ? b : " -", m.rd32(c.r[4] + 4), m.rd32(c.r[4] + 8),
                 m.rd32(c.r[4] + 12), m.rd32(c.r[4] + 16), m.rd32(c.r[4] + 20), m.rd32(c.r[4] + 24));
        }
    }
    Call k{m, t, *e};
    uint32_t eax = h(k);
    if (k.retried) {  // eip stays on the thunk: the call runs again when the thread is next scheduled
        t.yield = true;
        return;
    }
    if (k.blocked) {
        t.pending_pop = pop_bytes(*e);
        return;
    }
    if (t.terminated || m.stopped) return;
    if (k.set_edx) t.cpu.r[x86::EDX] = k.edx;
    finish_call(m, t, eax, pop_bytes(*e));
}

// ---------------------------------------------------------------- fast calls (from the JIT's dispatcher)
void enable_fast_calls(Machine &m)
{
    // the handlers that only change state (no guest code, no host I/O)
    static const char *const fast[] = {"KeQueryPerformanceCounter", "KeQueryPerformanceFrequency", "KeQuerySystemTime",
                                       "KeQueryInterruptTime", "KfRaiseIrql", "KfLowerIrql", "KeRaiseIrqlToDpcLevel",
                                       "KeGetCurrentIrql", "NtReleaseMutant", "NtWaitForSingleObject", "NtWaitForSingleObjectEx",
                                       "NtWaitForMultipleObjectsEx", "KeWaitForSingleObject", "KeWaitForMultipleObjects",
                                       "RtlEnterCriticalSection", "RtlLeaveCriticalSection", "RtlTryEnterCriticalSection"};
    m.kcall_fast_ok_.assign(MAX_ORDINAL + 1, 0);
    for (uint32_t o = 0; o <= MAX_ORDINAL; o++)
        if (const Export *e = export_info(o))
            for (const char *n : fast)
                if (!strcmp(e->name, n)) m.kcall_fast_ok_[o] = 1;
    m.jit->set_kcall([](void *ctx, x86::Cpu &c, uint32_t o, uint64_t ran) { return call_fast(*(Machine *)ctx, c, o, ran); },
                     &m, THUNK_BASE, MAX_ORDINAL + 1);
}

int call_fast(Machine &m, x86::Cpu &c, uint32_t ordinal, uint64_t ran)
{
    if (!m.cur || &m.cur->cpu != &c || ordinal > MAX_ORDINAL || !m.kcall_fast_ok_[ordinal]) return 0;
    Thread &t = *m.cur;
    if (!t.user_apcs.empty()) return 0;  // an alertable wait would run the APC routines (guest code)
    const uint64_t at = m.instructions;
    m.instructions += ran;  // the time the handler sees, as after run() returned on run_until's path
    uint64_t (*const clk)() = prof::on(m.prof_clock);
    const uint64_t t_k = clk ? clk() : 0;
    call(m, t, ordinal);
    if (clk) {
        const uint64_t d = clk() - t_k;
        m.kcall_ticks += d;
        m.kcall_ord_ticks[ordinal] += d, m.kcall_ord_calls[ordinal]++;
    }
    m.instructions = at;
    if (t.yield || t.wait != Thread::Wait::None || t.terminated || t.suspend || m.stopped || m.cur != &t) return 2;
    return 1;
}

bool wait_satisfied(Machine &m, Thread &t, uint32_t &status)
{
    uint64_t now = m.time_100ns();
    if (t.wait_done) { t.wait_done = false; status = t.wait_status; return true; }
    switch (t.wait) {
    case Thread::Wait::Delay:
        status = STATUS_SUCCESS;
        return now >= t.wake_at;
    case Thread::Wait::Any:
        for (size_t i = 0; i < t.wait_objs.size(); i++)
            if (obj_signaled(m, t, t.wait_objs[i])) {
                obj_acquire(m, t, t.wait_objs[i]);
                status = (uint32_t)i;  // STATUS_WAIT_0 + i
                return true;
            }
        break;
    case Thread::Wait::All: {
        bool all = true;
        for (uint32_t o : t.wait_objs) all &= obj_signaled(m, t, o);
        if (all) {
            for (uint32_t o : t.wait_objs) obj_acquire(m, t, o);
            status = STATUS_SUCCESS;
            return true;
        }
        break;
    }
    case Thread::Wait::None: status = 0; return true;
    }
    if (now >= t.wake_at) { status = STATUS_TIMEOUT; return true; }
    return false;
}

}  // namespace kern
}  // namespace olive
