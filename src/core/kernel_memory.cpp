// Kernel HLE: virtual memory, contiguous / system memory, pools
#include "core/kernel_internal.h"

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
        if (!a) return STATUS_NO_MEMORY;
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
