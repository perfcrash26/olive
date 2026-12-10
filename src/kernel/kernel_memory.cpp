// Kernel HLE: virtual memory, contiguous / system memory, pools
#include "kernel/kernel_internal.h"

namespace olive {
namespace kern {

K(NtAllocateVirtualMemory)
{
    // (BaseAddress*, ZeroBits, RegionSize*, AllocationType, Protect)
    uint32_t base = k.m.rd32(k.arg(0)), size = k.m.rd32(k.arg(2));
    size = (size + PAGE - 1) & ~(PAGE - 1);
    if (!size) return STATUS_INVALID_PARAMETER;
    if (base) {
        uint32_t b = base & ~(PAGE - 1);
        if (k.m.phys_size(b)) {  // committing inside an existing reservation
            k.m.wr32(k.arg(0), b);
            k.m.wr32(k.arg(2), size);
            return STATUS_SUCCESS;
        }
        b = base & ~0xFFFFu;
        if (!k.m.phys_reserve(b, size)) return STATUS_NO_MEMORY;
        k.m.zero(b, size);
        k.m.wr32(k.arg(0), b);
    } else {
        uint32_t a = k.m.phys_alloc(size, 0x10000, 0, RAM_SIZE, true);  // a virtual address (identity)
        if (!a) {
            k.m.logf("[kernel] NtAllocateVirtualMemory %#x bytes: no 64 KB-aligned run of free pages (%u pages free)", size,
                     k.m.free_pages());
            k.m.logf("[kernel]   RAM map (256 KB each): %s", k.m.page_map().c_str());
            return STATUS_NO_MEMORY;
        }
        k.m.wr32(k.arg(0), a);
    }
    k.m.wr32(k.arg(2), size);
    return STATUS_SUCCESS;
}
K(NtFreeVirtualMemory)
{
    // (BaseAddress*, RegionSize*, FreeType)
    if (k.arg(2) & 0x8000) k.m.phys_free(k.m.rd32(k.arg(0)));  // MEM_RELEASE; MEM_DECOMMIT keeps the pages
    return STATUS_SUCCESS;
}
K(NtQueryVirtualMemory)
{
    // (BaseAddress, MemoryInformation*) -> MEMORY_BASIC_INFORMATION
    uint32_t a = k.arg(0), mbi = k.arg(1), sz = k.m.phys_size(a);
    k.m.wr32(mbi + 0, a & ~(PAGE - 1));
    k.m.wr32(mbi + 4, a & ~(PAGE - 1));
    k.m.wr32(mbi + 8, 4);           // PAGE_READWRITE
    k.m.wr32(mbi + 12, sz ? sz : PAGE);
    k.m.wr32(mbi + 16, sz ? 0x1000 : 0x10000);  // MEM_COMMIT / MEM_FREE
    k.m.wr32(mbi + 20, 4);
    k.m.wr32(mbi + 24, 0x20000);    // MEM_PRIVATE
    return STATUS_SUCCESS;
}
K(NtProtectVirtualMemory)
{
    // (BaseAddress*, RegionSize*, NewProtect, OldProtect*): no page protection model; the region is rounded to pages and
    // the old protection reads PAGE_READWRITE (what NtQueryVirtualMemory reports)
    uint32_t base = k.m.rd32(k.arg(0)), size = k.m.rd32(k.arg(1));
    uint32_t b = base & ~(PAGE - 1), e = (base + size + PAGE - 1) & ~(PAGE - 1);
    k.m.wr32(k.arg(0), b);
    k.m.wr32(k.arg(1), e - b);
    if (k.arg(3)) k.m.wr32(k.arg(3), 4);  // PAGE_READWRITE
    return STATUS_SUCCESS;
}
K(MmAllocateContiguousMemory) { uint32_t a = k.m.phys_alloc(k.arg(0), PAGE); return a ? a | CONTIG_BASE : 0; }
K(MmAllocateContiguousMemoryEx)
{
    // (NumberOfBytes, LowestAcceptableAddress, HighestAcceptableAddress, Alignment, ProtectionType)
    uint32_t a = k.m.phys_alloc(k.arg(0), k.arg(3), k.arg(1), k.arg(2) + 1 ? k.arg(2) + 1 : RAM_SIZE);
    return a ? a | CONTIG_BASE : 0;
}
K(MmFreeContiguousMemory) { k.m.phys_free(k.arg(0) & ~CONTIG_BASE); return 0; }
K(MmAllocateSystemMemory) { uint32_t a = k.m.phys_alloc(k.arg(0), PAGE); return a ? a | CONTIG_BASE : 0; }
K(MmFreeSystemMemory) { k.m.phys_free(k.arg(0) & ~CONTIG_BASE); return 0; }
K(MmGetPhysicalAddress) { return k.m.phys_of(k.arg(0)); }
K(MmQueryAllocationSize) { return k.m.phys_size(k.arg(0) & ~CONTIG_BASE); }
K(MmPersistContiguousMemory) { return 0; }
K(MmClaimGpuInstanceMemory)
{
    // NV2A instance memory: the 64 KB below the top 64 KB of RAM (retail layout); PRAMIN itself is a separate
    // 1 MB array in the GPU model, the guest only checks the pointer and uses the padding as the PRAMIN offset
    k.m.phys_reserve(RAM_SIZE - 0x20000, 0x20000);
    if (k.arg(1)) k.m.wr32(k.arg(1), 0x10000);
    return CONTIG_BASE | (RAM_SIZE - 0x10000);
}
// a stack for a thread the title creates itself (DOA3): NumberOfBytes (page-rounded) of zeroed memory above a guard
// page; the result is the stack base (its top). MmDeleteKernelStack(StackBase, StackLimit) frees the whole block.
K(MmCreateKernelStack)
{
    const uint32_t size = (k.arg(0) + PAGE - 1) & ~(PAGE - 1);
    const uint32_t a = k.m.phys_alloc(size + PAGE, PAGE);
    if (!a) return 0;
    for (uint32_t i = 0; i < size + PAGE; i += 4) k.m.wr32((a | CONTIG_BASE) + i, 0);
    return (a | CONTIG_BASE) + PAGE + size;
}
K(MmDeleteKernelStack) { k.m.phys_free((k.arg(1) & ~CONTIG_BASE) - PAGE); return 0; }
// the file-system cache (KOTOR sizes it): host files have their own cache, so the size is only remembered
static uint32_t g_fsc_pages = 16;  // the retail default, 64 KB
K(FscGetCacheSize) { return g_fsc_pages; }
K(FscSetCacheSize) { g_fsc_pages = k.arg(0); return 0; }
K(FscInvalidateIdleBlocks) { return 0; }
K(MmSetAddressProtect) { return 0; }
K(MmQueryAddressProtect) { return 4; }
K(MmMapIoSpace) { return k.arg(0); }  // MMIO is mapped at its physical address
K(MmUnmapIoSpace) { return 0; }
K(ExAllocatePool) { return k.m.pool_alloc(k.arg(0)); }
K(ExAllocatePoolWithTag) { return k.m.pool_alloc(k.arg(0)); }
K(ExFreePool) { k.m.pool_free(k.arg(0)); return 0; }

// critical sections (RTL_CRITICAL_SECTION: LockCount 16, RecursionCount 20, OwningThread 24)

}  // namespace kern
}  // namespace olive
