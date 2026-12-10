// The kernel HLE's internals shared by its files: the export table, the call context, dispatcher
// object helpers, the handler and helper prototypes. Not an interface outside src/kernel/kernel*.cpp.
#pragma once
#include <stdio.h>
#include "common/log.h"
#include <stdlib.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <functional>

#include "kernel/kernel.h"
#include "machine/machine.h"

namespace olive {
namespace kern {


enum Kind { STD, CDECL, FAST, DATA };
struct Export {
    const char *name;
    Kind kind;
    uint16_t argbytes;
};
enum : uint32_t {
#define X(o, n, k, b) ORD_##n = o,
#include "kernel/kernel_exports.inc"
#undef X
};
inline const Export *export_info(uint32_t ord)
{
    static Export tab[MAX_ORDINAL + 1];
    static bool init = false;
    if (!init) {
#define X(o, n, k, b) tab[o] = Export{#n, k, b};
#include "kernel/kernel_exports.inc"
#undef X
        init = true;
    }
    return ord <= MAX_ORDINAL && tab[ord].name ? &tab[ord] : nullptr;
}

constexpr uint32_t STATUS_SUCCESS = 0, STATUS_TIMEOUT = 0x102, STATUS_ALERTED = 0x101, STATUS_USER_APC = 0xC0, STATUS_INVALID_HANDLE = 0xC0000008,
                   STATUS_NO_MEMORY = 0xC0000017, STATUS_INVALID_PARAMETER = 0xC000000D, STATUS_UNSUCCESSFUL = 0xC0000001,
                   STATUS_NOT_IMPLEMENTED = 0xC0000002, STATUS_MUTANT_NOT_OWNED = 0xC0000046;

struct Call {
    Machine &m;
    Thread &t;
    const Export &ex;
    bool blocked = false, retried = false;
    uint32_t edx = 0;
    bool set_edx = false;

    uint32_t arg(unsigned i) const
    {
        const x86::Cpu &c = t.cpu;
        if (ex.kind == FAST) {
            if (i == 0) return c.r[x86::ECX];
            if (i == 1) return c.r[x86::EDX];
            i -= 2;
        }
        return m.rd32(c.r[x86::ESP] + 4 + 4 * i);
    }
    // the thread waits; the call completes later with the wait status (kern::wait_satisfied)
    void block(Thread::Wait w, std::vector<uint32_t> objs, uint64_t wake_at)
    {
        t.wait = w;
        t.wait_objs = std::move(objs);
        t.wake_at = wake_at;
        blocked = true;
    }
    // run the call again the next time the thread is scheduled (spin on a contended lock)
    void retry() { retried = true; }
    void ret64(uint64_t v) { edx = (uint32_t)(v >> 32); set_edx = true; }
};

inline uint32_t pop_bytes(const Export &ex)
{
    switch (ex.kind) {
    case STD: return 4 + ex.argbytes;
    case FAST: return 4 + (ex.argbytes > 8 ? ex.argbytes - 8 : 0);
    default: return 4;
    }
}

// absolute or relative (negative) LARGE_INTEGER timeout in 100 ns units -> virtual deadline (UINT64_MAX = none)
inline uint64_t deadline(Machine &m, uint32_t timeout_ptr)
{
    if (!timeout_ptr) return UINT64_MAX;
    int64_t v = (int64_t)m.rd64(timeout_ptr);
    if (v < 0) return m.time_100ns() + (uint64_t)(-v);
    return (uint64_t)v;
}

// a user-mode (WaitMode 1) alertable wait with user APCs queued runs them first and returns STATUS_USER_APC
// without waiting (XAPI SleepEx / WaitForSingleObjectEx then return WAIT_IO_COMPLETION). A game's disc-to-cache
// copy writes with a completion routine and sleeps alertably until it ran.
inline bool run_user_apcs(Call &k, uint32_t wait_mode, uint32_t alertable)
{
    if (k.retried || wait_mode != 1 || !alertable || k.t.user_apcs.empty()) return false;
    Thread *const prev = k.m.apc_owner;
    k.m.apc_owner = &k.t;  // I/O an APC starts completes to this thread (PGR's disc-to-cache copy chains read -> write)
    // APCs the APCs queue (synchronous I/O completes at once) run in the same wait, as many rounds as there are
    for (int round = 0; round < 4096 && !k.t.user_apcs.empty(); round++) {
        std::vector<std::array<uint32_t, 3>> q;
        q.swap(k.t.user_apcs);
        for (auto &a : q) k.m.call_guest(a[0], {a[1], a[2], 0});  // (ApcContext, IoStatusBlock, Reserved)
    }
    k.m.apc_owner = prev;
    return true;
}
// I/O completion: the ApcRoutine of NtReadFile / NtWriteFile is queued to the caller
inline void queue_io_apc(Call &k, uint32_t routine, uint32_t context, uint32_t iosb_ptr)
{
    if (!routine) return;
    // a call from a running APC (it runs on the interrupt context, id 0) queues to the thread that runs the APCs
    Thread &to = (k.t.id == 0 && k.m.apc_owner) ? *k.m.apc_owner : k.t;
    to.user_apcs.push_back({routine, context, iosb_ptr});
}


// status codes and object constants shared by the files
constexpr uint32_t STATUS_OBJECT_NAME_NOT_FOUND = 0xC0000034, STATUS_OBJECT_NAME_COLLISION = 0xC0000035;
constexpr uint32_t SYMLINK_MAGIC = 0x4C4D5953;  // 'SYML' object header for symbolic-link handles
// Structure offsets measured with nxdk (tests/xbe/offsets): IO_STATUS_BLOCK {Status, Information},
// OBJECT_ATTRIBUTES {RootDirectory, ObjectName*, Attributes}, FILE_DIRECTORY_INFORMATION name at 64 (8-bit chars).
constexpr uint32_t STATUS_PENDING = 0x103;
constexpr uint32_t STATUS_END_OF_FILE = 0xC0000011, STATUS_NO_MORE_FILES = 0x80000006, STATUS_NO_SUCH_FILE = 0xC000000F,
                   STATUS_OBJECT_PATH_NOT_FOUND = 0xC000003A, STATUS_FILE_IS_A_DIRECTORY = 0xC00000BA,
                   STATUS_NOT_A_DIRECTORY = 0xC0000103, STATUS_ACCESS_DENIED = 0xC0000022,
                   STATUS_MEDIA_WRITE_PROTECTED = 0xC00000A2, STATUS_INFO_LENGTH_MISMATCH = 0xC0000004,
                   STATUS_INVALID_INFO_CLASS = 0xC0000003, STATUS_BUFFER_OVERFLOW = 0x80000005,
                   STATUS_BUFFER_TOO_SMALL = 0xC0000023, STATUS_NO_MORE_ENTRIES = 0x8000001A,
                   STATUS_DIRECTORY_NOT_EMPTY = 0xC0000101, STATUS_INVALID_DEVICE_REQUEST = 0xC0000010,
                   STATUS_OBJECT_NAME_INVALID = 0xC0000033, STATUS_CANNOT_DELETE = 0xC0000121;
constexpr uint32_t FILE_MAGIC = 0x454C4946, ODIR_MAGIC = 0x5249444F;  // 'FILE', 'ODIR' object headers
constexpr uint32_t OB_DOS_DEVICES = 0xFFFFFFFDu;                       // ObDosDevicesDirectory()
enum : uint32_t { FILE_SUPERSEDE, FILE_OPEN, FILE_CREATE, FILE_OPEN_IF, FILE_OVERWRITE, FILE_OVERWRITE_IF };
enum : uint32_t { FILE_SUPERSEDED, FILE_OPENED, FILE_CREATED, FILE_OVERWRITTEN };
constexpr uint32_t FILE_DIRECTORY_FILE = 1, FILE_NON_DIRECTORY_FILE = 0x40, FILE_DELETE_ON_CLOSE = 0x1000;
constexpr uint32_t ATTR_READONLY = 1, ATTR_DIRECTORY = 0x10, ATTR_NORMAL = 0x80;

// ---------------------------------------------------------------- dispatcher objects
inline uint32_t signal(Machine &m, uint32_t obj) { return m.rd32(obj + off::DH_SignalState); }
inline void set_signal(Machine &m, uint32_t obj, uint32_t v) { m.wr32(obj + off::DH_SignalState, v); }
inline void init_header(Machine &m, uint32_t obj, uint8_t type, uint32_t size_dwords, uint32_t state)
{
    m.wr8(obj + off::DH_Type, type);
    m.wr8(obj + 1, 0);
    m.wr8(obj + 2, (uint8_t)size_dwords);
    m.wr8(obj + 3, 0);
    set_signal(m, obj, state);
    m.wr32(obj + off::DH_WaitListHead, obj + off::DH_WaitListHead);
    m.wr32(obj + off::DH_WaitListHead + 4, obj + off::DH_WaitListHead);
}
inline bool obj_signaled(Machine &m, Thread &t, uint32_t obj)
{
    uint8_t type = m.rd8(obj + off::DH_Type);
    if (type == MutantObject) {
        uint32_t owner = m.rd32(obj + off::KMUTANT_OwnerThread);
        return (int32_t)signal(m, obj) > 0 || owner == t.ethread;
    }
    return (int32_t)signal(m, obj) > 0;
}
// a satisfied wait consumes synchronization objects
inline void obj_acquire(Machine &m, Thread &t, uint32_t obj)
{
    uint8_t type = m.rd8(obj + off::DH_Type);
    switch (type) {
    case EventSynchronizationObject: case TimerSynchronizationObject: set_signal(m, obj, 0); break;
    case SemaphoreObject: set_signal(m, obj, signal(m, obj) - 1); break;
    case MutantObject:
        set_signal(m, obj, signal(m, obj) - 1);
        m.wr32(obj + off::KMUTANT_OwnerThread, t.ethread);
        break;
    default: break;
    }
}


// wait fast path: a wait already satisfied at the call acquires its object(s) and
// returns, one that times out at the call (timeout 0) returns STATUS_TIMEOUT, both without ending the slice. The same
// rules as kern::wait_satisfied. false: block as before
inline bool wait_now(Call &k, Thread::Wait w, const std::vector<uint32_t> &objs, uint64_t wake_at, uint32_t &status)
{
    if (w == Thread::Wait::Any) {
        for (size_t i = 0; i < objs.size(); i++)
            if (obj_signaled(k.m, k.t, objs[i])) {
                obj_acquire(k.m, k.t, objs[i]);
                status = (uint32_t)i;  // STATUS_WAIT_0 + i
                return true;
            }
    } else {
        bool all = true;
        for (uint32_t o : objs) all &= obj_signaled(k.m, k.t, o);
        if (all) {
            for (uint32_t o : objs) obj_acquire(k.m, k.t, o);
            status = STATUS_SUCCESS;
            return true;
        }
    }
    // an unsatisfied poll (timeout 0) still ends the slice (k.block with a passed deadline times out at once): kept in
    // the slice, a polling loop spun through the kernel where spin skip cannot see it (console kit BinkFF k4: 320-775 k
    // NtWaitForMultipleObjectsEx a 5 s, up to 0.9 s of core 1)
    return false;
}

using Handler = uint32_t (*)(Call &);
#define K(name) uint32_t k_##name(Call &k)

// helpers used across files
std::string ansi(Machine &m, uint32_t str);  // kernel_rtl.cpp
std::string lower(std::string s);  // kernel_rtl.cpp
void iosb(Machine &m, uint32_t p, uint32_t status, uint32_t info);  // kernel_file.cpp
void close_file(Machine &m, uint32_t id);  // kernel_file.cpp

// shared by kernel_file.cpp, kernel_file_io.cpp, kernel_file_info.cpp
inline uint64_t nt_time(int64_t unix_s) { return (uint64_t)(unix_s + 11644473600ll) * 10000000ull; }  // Unix s -> NT 100 ns
HostStat disc_stat(const Vfs &v, const std::string &host, bool ro);  // stat, a disc's 0-byte extensionless file = folder
OpenFile *file_of(Machine &m, uint32_t handle);  // the open file behind a handle (its reads in flight completed)
std::string follow_links(Machine &m, std::string p);  // through the symbolic links
std::string oa_path(Machine &m, uint32_t oa);  // OBJECT_ATTRIBUTES -> NT path
std::string parent_of(const std::string &host);
bool host_extend(int fd, uint64_t size, uint64_t len);  // grow with zeros
bool host_set_length(Vfs &vfs, OpenFile &f, uint64_t len);
void guest_write(Machine &m, uint32_t dst, const uint8_t *src, uint32_t n);  // kernel_file_io.cpp
int raw_partition(const OpenFile *f);  // kernel_file_io.cpp: N for a raw "PartitionN" handle, else -1

// handlers (registered in kernel.cpp)
uint32_t k_name(Call &k);
uint32_t k_DbgPrint(Call &k);
uint32_t k_HalReturnToFirmware(Call &k);
uint32_t k_KeBugCheck(Call &k);
uint32_t k_KeBugCheckEx(Call &k);
uint32_t k_DbgBreakPoint(Call &k);
uint32_t k_AvGetSavedDataAddress(Call &k);
uint32_t k_AvSetSavedDataAddress(Call &k);
uint32_t k_AvSetDisplayMode(Call &k);
uint32_t k_AvSendTVEncoderOption(Call &k);
uint32_t k_HalGetInterruptVector(Call &k);
uint32_t k_KeInitializeInterrupt(Call &k);
uint32_t k_KeConnectInterrupt(Call &k);
uint32_t k_KeDisconnectInterrupt(Call &k);
uint32_t k_KeInitializeDpc(Call &k);
uint32_t k_KeInsertQueueDpc(Call &k);
uint32_t k_KeRemoveQueueDpc(Call &k);
uint32_t k_KeGetCurrentThread(Call &k);
uint32_t k_PsCreateSystemThreadEx(Call &k);
uint32_t k_PsCreateSystemThread(Call &k);
uint32_t k_PsTerminateSystemThread(Call &k);
uint32_t k_NtYieldExecution(Call &k);
uint32_t k_KeDelayExecutionThread(Call &k);
uint32_t k_KeSetBasePriorityThread(Call &k);
uint32_t k_NtUserIoApcDispatcher(Call &k);
uint32_t k_KeSetPriorityThread(Call &k);
uint32_t k_KeQueryBasePriorityThread(Call &k);
uint32_t k_KeAlertThread(Call &k);
uint32_t k_NtResumeThread(Call &k);
uint32_t k_NtSuspendThread(Call &k);
uint32_t k_NtClose(Call &k);
uint32_t k_ObReferenceObjectByHandle(Call &k);
uint32_t k_ObfReferenceObject(Call &k);
uint32_t k_ObfDereferenceObject(Call &k);
uint32_t k_NtDuplicateObject(Call &k);
uint32_t k_NtAllocateVirtualMemory(Call &k);
uint32_t k_NtFreeVirtualMemory(Call &k);
uint32_t k_NtQueryVirtualMemory(Call &k);
uint32_t k_NtProtectVirtualMemory(Call &k);
uint32_t k_MmAllocateContiguousMemory(Call &k);
uint32_t k_MmAllocateContiguousMemoryEx(Call &k);
uint32_t k_MmFreeContiguousMemory(Call &k);
uint32_t k_MmAllocateSystemMemory(Call &k);
uint32_t k_MmFreeSystemMemory(Call &k);
uint32_t k_MmGetPhysicalAddress(Call &k);
uint32_t k_MmQueryAllocationSize(Call &k);
uint32_t k_MmPersistContiguousMemory(Call &k);
uint32_t k_MmClaimGpuInstanceMemory(Call &k);
uint32_t k_MmCreateKernelStack(Call &k);
uint32_t k_MmDeleteKernelStack(Call &k);
uint32_t k_FscGetCacheSize(Call &k);
uint32_t k_FscSetCacheSize(Call &k);
uint32_t k_FscInvalidateIdleBlocks(Call &k);
uint32_t k_MmSetAddressProtect(Call &k);
uint32_t k_MmQueryAddressProtect(Call &k);
uint32_t k_MmMapIoSpace(Call &k);
uint32_t k_MmUnmapIoSpace(Call &k);
uint32_t k_ExAllocatePool(Call &k);
uint32_t k_ExAllocatePoolWithTag(Call &k);
uint32_t k_ExFreePool(Call &k);
uint32_t k_RtlInitializeCriticalSection(Call &k);
uint32_t k_RtlEnterCriticalSection(Call &k);
uint32_t k_RtlTryEnterCriticalSection(Call &k);
uint32_t k_RtlLeaveCriticalSection(Call &k);
uint32_t k_KeInitializeEvent(Call &k);
uint32_t k_KeSetEvent(Call &k);
uint32_t k_KeResetEvent(Call &k);
uint32_t k_KePulseEvent(Call &k);
uint32_t k_KeInitializeSemaphore(Call &k);
uint32_t k_KeReleaseSemaphore(Call &k);
uint32_t k_KeInitializeMutant(Call &k);
uint32_t k_KeReleaseMutant(Call &k);
uint32_t k_NtCreateEvent(Call &k);
uint32_t k_NtSetEvent(Call &k);
uint32_t k_NtClearEvent(Call &k);
uint32_t k_NtPulseEvent(Call &k);
uint32_t k_NtCreateSemaphore(Call &k);
uint32_t k_NtReleaseSemaphore(Call &k);
uint32_t k_NtCreateMutant(Call &k);
uint32_t k_NtReleaseMutant(Call &k);
uint32_t k_KeWaitForSingleObject(Call &k);
uint32_t k_KeWaitForMultipleObjects(Call &k);
uint32_t k_NtWaitForSingleObject(Call &k);
uint32_t k_NtWaitForSingleObjectEx(Call &k);
uint32_t k_NtWaitForMultipleObjectsEx(Call &k);
uint32_t k_KeQueryPerformanceCounter(Call &k);
uint32_t k_KeQueryPerformanceFrequency(Call &k);
uint32_t k_KeQuerySystemTime(Call &k);
uint32_t k_KeQueryInterruptTime(Call &k);
uint32_t k_KeRaiseIrqlToDpcLevel(Call &k);
uint32_t k_KeRaiseIrqlToSynchLevel(Call &k);
uint32_t k_KfRaiseIrql(Call &k);
uint32_t k_KfLowerIrql(Call &k);
uint32_t k_KeGetCurrentIrql(Call &k);
uint32_t k_InterlockedIncrement(Call &k);
uint32_t k_InterlockedDecrement(Call &k);
uint32_t k_InterlockedExchange(Call &k);
uint32_t k_InterlockedExchangeAdd(Call &k);
uint32_t k_InterlockedCompareExchange(Call &k);
uint32_t k_RtlZeroMemory(Call &k);
uint32_t k_RtlFillMemory(Call &k);
uint32_t k_RtlFillMemoryUlong(Call &k);
uint32_t k_RtlMoveMemory(Call &k);
uint32_t k_RtlCompareMemory(Call &k);
uint32_t k_RtlCompareMemoryUlong(Call &k);
uint32_t k_RtlInitAnsiString(Call &k);
uint32_t k_RtlInitUnicodeString(Call &k);
uint32_t k_RtlNtStatusToDosError(Call &k);
uint32_t k_RtlRaiseException(Call &k);
uint32_t k_XeLoadSection(Call &k);
uint32_t k_XeUnloadSection(Call &k);
uint32_t k_XcSHAInit(Call &k);
uint32_t k_XcSHAUpdate(Call &k);
uint32_t k_XcSHAFinal(Call &k);
uint32_t k_ExQueryNonVolatileSetting(Call &k);
uint32_t k_HalReadWritePCISpace(Call &k);
uint32_t k_NtOpenSymbolicLinkObject(Call &k);
uint32_t k_NtQuerySymbolicLinkObject(Call &k);
uint32_t k_IoCreateSymbolicLink(Call &k);
uint32_t k_IoDeleteSymbolicLink(Call &k);
uint32_t k_NtCreateFile(Call &k);
uint32_t k_NtOpenFile(Call &k);
uint32_t k_IoCreateFile(Call &k);
uint32_t k_NtReadFile(Call &k);
uint32_t k_NtWriteFile(Call &k);
uint32_t k_NtFlushBuffersFile(Call &k);
uint32_t k_NtQueryInformationFile(Call &k);
uint32_t k_NtSetInformationFile(Call &k);
uint32_t k_NtQueryDirectoryFile(Call &k);
uint32_t k_NtQueryFullAttributesFile(Call &k);
uint32_t k_NtDeleteFile(Call &k);
uint32_t k_NtQueryVolumeInformationFile(Call &k);
uint32_t k_NtDeviceIoControlFile(Call &k);
uint32_t k_NtFsControlFile(Call &k);
uint32_t k_NtOpenDirectoryObject(Call &k);
uint32_t k_NtQueryDirectoryObject(Call &k);
uint32_t k_HalReadSMBusValue(Call &k);
uint32_t k_HalWriteSMBusValue(Call &k);
uint32_t k_HalRegisterShutdownNotification(Call &k);
uint32_t k_MmLockUnlockBufferPages(Call &k);
uint32_t k_MmLockUnlockPhysicalPage(Call &k);
uint32_t k_PhyInitialize(Call &k);
uint32_t k_PhyGetLinkState(Call &k);
uint32_t k_MmQueryStatistics(Call &k);
uint32_t k_XcRC4Key(Call &k);
uint32_t k_XcRC4Crypt(Call &k);
uint32_t k_XcHMAC(Call &k);
uint32_t k_XcDESKeyParity(Call &k);
uint32_t k_XcKeyTable(Call &k);
uint32_t k_XcBlockCryptCBC(Call &k);
uint32_t k_XcModExp(Call &k);
uint32_t k_KeInitializeTimerEx(Call &k);
uint32_t k_KeSetTimer(Call &k);
uint32_t k_KeSetTimerEx(Call &k);
uint32_t k_KeCancelTimer(Call &k);
uint32_t k_KeSetDisableBoostThread(Call &k);
uint32_t k_KeStallExecutionProcessor(Call &k);
uint32_t k_KeSaveFloatingPointState(Call &k);
uint32_t k_KeRestoreFloatingPointState(Call &k);
uint32_t k_KeSynchronizeExecution(Call &k);
uint32_t k_ExQueryPoolBlockSize(Call &k);
uint32_t k_HalIsResetOrShutdownPending(Call &k);
uint32_t k_HalInitiateShutdown(Call &k);
uint32_t k_RtlEqualString(Call &k);
uint32_t k_RtlAnsiStringToUnicodeString(Call &k);
uint32_t k_RtlUnicodeStringToAnsiString(Call &k);
uint32_t k_RtlTimeToTimeFields(Call &k);
uint32_t k_RtlTimeFieldsToTime(Call &k);
uint32_t k_RtlUnwind(Call &k);
uint32_t k_IoCreateDevice(Call &k);
uint32_t k_IoStartPacket(Call &k);
uint32_t k_IoStartNextPacket(Call &k);
uint32_t k_IofCompleteRequest(Call &k);
uint32_t k_IoMarkIrpMustComplete(Call &k);
uint32_t k_IoInvalidDeviceRequest(Call &k);

}  // namespace kern
}  // namespace olive
