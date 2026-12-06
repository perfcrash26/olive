// Threads gate: worker threads with a critical section, an event, a semaphore and waits. On the cooperative,
// virtual-time scheduler the interleaving is deterministic, so both engines must print the same numbers.
#include <stdint.h>
#include <stdio.h>
#include <windows.h>
#include <xboxkrnl/xboxkrnl.h>

static CRITICAL_SECTION cs;
static HANDLE sem, done_ev;
static volatile LONG shared, order_hash = 0x811C9DC5, finished;
static volatile uint32_t spin_sum[4];

static DWORD WINAPI worker(LPVOID arg)
{
    const uint32_t id = (uint32_t)(uintptr_t)arg;
    for (int i = 0; i < 400; i++) {
        WaitForSingleObject(sem, INFINITE);
        EnterCriticalSection(&cs);
        shared += (LONG)(id * 1000 + i);
        order_hash = (LONG)(((uint32_t)order_hash ^ id) * 16777619u);  // records the interleaving
        LeaveCriticalSection(&cs);
        ReleaseSemaphore(sem, 1, NULL);
        // some busy work between lock rounds (time slices end inside it)
        uint32_t s = 0;
        for (uint32_t k = 0; k < 3000 + id * 500; k++) s = s * 31 + k;
        spin_sum[id] += s;
        if ((i & 63) == 0) Sleep(1);
    }
    if (InterlockedIncrement(&finished) == 4) SetEvent(done_ev);
    return id;
}

int main(void)
{
    InitializeCriticalSection(&cs);
    sem = CreateSemaphore(NULL, 2, 2, NULL);
    HANDLE mtx = CreateMutexA(NULL, FALSE, NULL);
    (void)mtx;
    done_ev = CreateEventA(NULL, TRUE, FALSE, NULL);
    HANDLE th[4];
    for (int i = 0; i < 4; i++) th[i] = CreateThread(NULL, 0, worker, (LPVOID)(uintptr_t)i, 0, NULL);
    WaitForSingleObject(done_ev, INFINITE);
    DWORD codes = 0;
    for (int i = 0; i < 4; i++) {
        WaitForSingleObject(th[i], INFINITE);
        DWORD c = 0;
        GetExitCodeThread(th[i], &c);
        codes = codes * 10 + c;
        CloseHandle(th[i]);
    }
    DbgPrint("threads: shared %ld order %08lx codes %lu\n", (long)shared, (unsigned long)order_hash, (unsigned long)codes);
    DbgPrint("threads: spin %08x %08x %08x %08x\n", (unsigned)spin_sum[0], (unsigned)spin_sum[1], (unsigned)spin_sum[2],
             (unsigned)spin_sum[3]);
    DbgPrint("threads: DONE\n");
    HalReturnToFirmware(HalQuickRebootRoutine);
    return 0;
}
