// High-level emulation of xboxkrnl.exe exports. Each import in the XBE points at a thunk; the run loop calls
// kernel_call() with the ordinal and the handler reads arguments from the guest stack (or ECX/EDX for fastcall).
// This file: the handler table, kernel data exports, timers and dispatch; handlers in kernel_*.cpp.
#include "core/kernel_internal.h"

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


}  // namespace kern
using namespace kern;


// ---------------------------------------------------------------- kernel data exports
void Machine::setup_kernel_data()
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
    wr16(d(ORD_XboxKrnlVersion) + 0, 1);
    wr16(d(ORD_XboxKrnlVersion) + 2, 0);
    wr16(d(ORD_XboxKrnlVersion) + 4, 5838);
    wr16(d(ORD_XboxKrnlVersion) + 6, 1);
    // XboxHardwareInfo: Flags, GpuRevision, McpRevision
    wr32(d(ORD_XboxHardwareInfo) + 0, 0x00000020);
    wr8(d(ORD_XboxHardwareInfo) + 4, 0xD3);
    wr8(d(ORD_XboxHardwareInfo) + 5, 0xD3);
    wr32(d(ORD_KeTimeIncrement), 10000);  // 1 ms in 100 ns units
    wr32(d(ORD_HalDiskCachePartitionCount), 3);
    wr8(d(ORD_KdDebuggerNotPresent), 1);
    // XeImageFileName: ANSI_STRING -> "\Device\CdRom0\default.xbe"
    static const char img[] = "\\Device\\CdRom0\\default.xbe";
    uint32_t s = d(ORD_XeImageFileName) + 16;
    for (size_t i = 0; i < sizeof img; i++) wr8(s + (uint32_t)i, (uint8_t)img[i]);
    wr16(d(ORD_XeImageFileName) + 0, (uint16_t)(sizeof img - 1));
    wr16(d(ORD_XeImageFileName) + 2, (uint16_t)sizeof img);
    wr32(d(ORD_XeImageFileName) + 4, s);

    // KPCR (FS points here): NT_TIB, SelfPcr, Prcb, Irql, PrcbData.CurrentThread
    zero(KPCR_ADDR, off::KPCR_size);
    wr32(KPCR_ADDR + off::KPCR_ExceptionList, 0xFFFFFFFFu);
    wr32(KPCR_ADDR + off::KPCR_Self, KPCR_ADDR);
    wr32(KPCR_ADDR + off::KPCR_SelfPcr, KPCR_ADDR);
    wr32(KPCR_ADDR + off::KPCR_Prcb, KPCR_ADDR + off::KPCR_CurrentThread);
}

uint32_t kernel_import_address(Machine &m, uint32_t ordinal)
{
    const Export *e = export_info(ordinal);
    if (!e) { m.logf("[xbe] import of unknown kernel ordinal %u", ordinal); return THUNK_BASE; }
    if (e->kind == DATA) return g_data_addr[ordinal];
    return THUNK_BASE + 4 * ordinal;
}

uint64_t Machine::next_timer() const
{
    uint64_t t = UINT64_MAX;
    for (auto &kv : timers) t = std::min(t, kv.second.due);
    for (auto &p : pending_reads) t = std::min(t, p.due);  // asynchronous reads complete then (idle skips stop)
    return t;
}

void Machine::fire_timers()
{
    if (timers.empty()) return;
    uint64_t now = time_100ns();
    bool dpcs = false;
    for (auto it = timers.begin(); it != timers.end();) {
        uint32_t t = it->first;
        Timer &tm = it->second;
        if (tm.due > now) { ++it; continue; }
        set_signal(*this, t, 1);
        if (uint32_t d = tm.dpc) {
            if (!rd8(d + 2)) {  // KeInsertQueueDpc(Dpc, low, high of the time)
                wr8(d + 2, 1);
                wr32(d + 20, (uint32_t)now);
                wr32(d + 24, (uint32_t)(now >> 32));
                dpc_queue.push_back(d);
                dpcs = true;
            }
        }
        if (tm.period_ms) {
            tm.due += (uint64_t)tm.period_ms * 10000;
            if (tm.due <= now) tm.due = now + (uint64_t)tm.period_ms * 10000;  // skipped time: no burst of catch-up
            ++it;
        } else {
            wr8(t + 3, 0);
            it = timers.erase(it);
        }
    }
    if (dpcs) run_dpcs();
}

void kernel_tick(Machine &m)
{
    m.hardware_tick();
    if (!m.pending_reads.empty()) m.io_complete(m.time_100ns());  // asynchronous disc reads now due
    m.fire_timers();
    uint64_t t = m.time_100ns(), up = t - m.boot_time;
    m.wr32(g_data_addr[ORD_KeTickCount], (uint32_t)m.tick_ms_.at(up));
    uint32_t st = g_data_addr[ORD_KeSystemTime], it = g_data_addr[ORD_KeInterruptTime];
    m.wr32(st + 4, (uint32_t)(t >> 32)); m.wr32(st, (uint32_t)t); m.wr32(st + 8, (uint32_t)(t >> 32));
    m.wr32(it + 4, (uint32_t)(up >> 32)); m.wr32(it, (uint32_t)up); m.wr32(it + 8, (uint32_t)(up >> 32));
}

// ---------------------------------------------------------------- dispatch
void Machine::finish_call(Thread &t, uint32_t eax, uint32_t pop)
{
    x86::Cpu &c = t.cpu;
    uint32_t ret = rd32(c.r[x86::ESP]);
    c.r[x86::ESP] += pop;
    c.r[x86::EAX] = eax;
    c.eip = ret;
}

void Machine::kernel_call(Thread &t, uint32_t ordinal)
{
    const Export *e = export_info(ordinal);
    Handler h = ordinal <= MAX_ORDINAL ? g_handler[ordinal] : nullptr;
    if (!e || !h) {
        logf("[kernel] unimplemented export %u %s (called from %08x)", ordinal, e ? e->name : "?",
             rd32(t.cpu.r[x86::ESP]));
        stopped = true;
        exit_code = 6;
        return;
    }
    static const bool trace = getenv("OLIVE_TRACE_KCALL") != nullptr;
    if (trace) {
        const x86::Cpu &c = t.cpu;
        logf("[kcall] %llu %s ret=%08x eax=%08x ecx=%08x edx=%08x ebx=%08x esp=%08x ebp=%08x esi=%08x edi=%08x efl=%08x",
             (unsigned long long)instructions, e->name, rd32(c.r[4]), c.r[0], c.r[1], c.r[2], c.r[3], c.r[4], c.r[5], c.r[6], c.r[7],
             c.eflags);
        static const bool stack = getenv("OLIVE_TRACE_KCALL_STACK") != nullptr;
        if (stack) {  // the EBP frame chain (return addresses), for frame-pointer code
            char b[160];
            int n = 0;
            uint32_t fp = c.r[5];
            for (int d = 0; d < 8 && fp && fp < 0x04000000 && n < 140; d++, fp = rd32(fp))
                n += snprintf(b + n, sizeof b - n, " %08x", rd32(fp + 4));
            logf("[kcall]   frames%s args %08x %08x %08x %08x %08x %08x", n ? b : " -", rd32(c.r[4] + 4), rd32(c.r[4] + 8),
                 rd32(c.r[4] + 12), rd32(c.r[4] + 16), rd32(c.r[4] + 20), rd32(c.r[4] + 24));
        }
    }
    if (count_kcalls) {  // T1: kernel calls per guest thread
        if (t.kcalls.empty()) t.kcalls.assign(MAX_ORDINAL + 1, 0);
        t.kcalls[ordinal]++;
    }
    Call k{*this, t, *e};
    uint32_t eax = h(k);
    if (k.retried) {  // eip stays on the thunk: the call runs again when the thread is next scheduled
        t.yield = true;
        return;
    }
    if (k.blocked) {
        t.pending_pop = pop_bytes(*e);
        return;
    }
    if (t.terminated || stopped) return;
    if (k.set_edx) t.cpu.r[x86::EDX] = k.edx;
    finish_call(t, eax, pop_bytes(*e));
}

bool Machine::wait_satisfied(Thread &t, uint32_t &status)
{
    uint64_t now = time_100ns();
    if (t.wait_done) { t.wait_done = false; status = t.wait_status; return true; }
    switch (t.wait) {
    case Thread::Wait::Delay:
        status = STATUS_SUCCESS;
        return now >= t.wake_at;
    case Thread::Wait::Any:
        for (size_t i = 0; i < t.wait_objs.size(); i++)
            if (obj_signaled(*this, t, t.wait_objs[i])) {
                obj_acquire(*this, t, t.wait_objs[i]);
                status = (uint32_t)i;  // STATUS_WAIT_0 + i
                return true;
            }
        break;
    case Thread::Wait::All: {
        bool all = true;
        for (uint32_t o : t.wait_objs) all &= obj_signaled(*this, t, o);
        if (all) {
            for (uint32_t o : t.wait_objs) obj_acquire(*this, t, o);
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

}  // namespace olive
