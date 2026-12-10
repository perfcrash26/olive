// Kernel HLE: SMBus (hw/smbus), PHY, shutdown notifications, the I/O manager (device objects, IRPs)
#include "kernel/kernel_internal.h"

namespace olive {
namespace kern {

K(HalReadSMBusValue)
{
    // (Address, Command, ReadWord, DataValue*)
    uint32_t dev = k.arg(0) & 0xFE, reg = k.arg(1) & 0xFF;
    bool ok;
    uint32_t v = k.m.smbus.read(dev, reg, ok);
    if (k.arg(2)) v |= k.m.smbus.read(dev, reg + 1, ok) << 8;
    if (!ok) return STATUS_UNSUCCESSFUL;
    k.m.wr32(k.arg(3), v);
    return STATUS_SUCCESS;
}
K(HalWriteSMBusValue)
{
    // (Address, Command, WriteWord, DataValue)
    if (!k.m.smbus.write(k.arg(0) & 0xFE, k.arg(1) & 0xFF, k.arg(3), k.arg(2) != 0)) return STATUS_UNSUCCESSFUL;
    if (k.m.smbus.take_power_off()) { k.m.stopped = true; k.m.exit_code = 0; }  // SMC reset / power cycle / off
    return STATUS_SUCCESS;
}
K(HalRegisterShutdownNotification) { return 0; }  // (ShutdownRegistration*, Register): the emulator never shuts down titles
K(MmLockUnlockBufferPages) { return 0; }         // guest memory is never paged
K(MmLockUnlockPhysicalPage) { return 0; }
// Ethernet PHY (XNet, system link): no cable. PhyGetLinkState(Update) returns the XNET_ETHERNET_LINK_* bits, 0 = none
K(PhyInitialize) { return STATUS_SUCCESS; }  // (ForceReset, Param)
K(PhyGetLinkState) { return 0; }
K(MmQueryStatistics)
{
    // (MM_STATISTICS*): Length (36), then pages: total, available; bytes: virtual committed, reserved; pages: cache,
    // pool, stack, image committed
    const uint32_t s = k.arg(0);
    if (!s || k.m.rd32(s) != 36) return STATUS_INVALID_PARAMETER;
    const uint32_t total = RAM_SIZE / PAGE, avail = k.m.free_pages();
    k.m.wr32(s + 4, total);
    k.m.wr32(s + 8, avail);
    k.m.wr32(s + 12, (total - avail) * PAGE);
    k.m.wr32(s + 16, (total - avail) * PAGE);
    for (uint32_t o = 20; o < 36; o += 4) k.m.wr32(s + o, 0);
    return STATUS_SUCCESS;
}


// ---------------------------------------------------------------- I/O manager (device objects, IRPs)
// DEVICE_OBJECT: Type 0 (3), Size 2, ReferenceCount 4, DriverObject 8, MountedOrSelfDevice 12, CurrentIrp 16,
// Flags 20, DeviceExtension 24, DeviceType 28, StartIoFlags 29, StackSize 30, DeletePending 31, SectorSize 32,
// AlignmentRequirement 36, DeviceQueue 40, DeviceLock 52, StartIoKey 68; 72 bytes, the extension follows.
// DRIVER_OBJECT: DriverStartIo 0, DriverDeleteDevice 4, DriverDismountVolume 8, MajorFunction 12.
// IRP: Type 0, Size 2, Flags 4, ThreadListEntry 8, IoStatus 16 {Status, Information}, StackCount 24,
// CurrentLocation 25, PendingReturned 26, Cancel 27, UserIosb 28, UserEvent 32.
K(IoCreateDevice)
{
    // (DriverObject*, DeviceExtensionSize, DeviceName*, DeviceType, Exclusive, DeviceObject**)
    uint32_t ext = k.arg(1), o = k.m.pool_alloc(72 + ext);
    if (!o) return STATUS_NO_MEMORY;
    k.m.wr16(o + 0, 3);
    k.m.wr16(o + 2, 72);
    k.m.wr32(o + 4, 1);
    k.m.wr32(o + 8, k.arg(0));
    k.m.wr32(o + 12, o);
    k.m.wr32(o + 24, ext ? o + 72 : 0);
    k.m.wr8(o + 28, (uint8_t)k.arg(3));
    k.m.wr8(o + 30, 1);
    k.m.wr32(o + 36, 0);
    init_header(k.m, o + 52, EventSynchronizationObject, 4, 1);
    if (k.arg(5)) k.m.wr32(k.arg(5), o);
    std::string name;
    if (uint32_t s = k.arg(2)) name = k.m.rdstr(k.m.rd32(s + 4)).substr(0, k.m.rd16(s));
    k.m.logf("[kernel] IoCreateDevice %s type %u extension %u -> %08x", name.c_str(), k.arg(3), ext, o);
    return STATUS_SUCCESS;
}
void start_io(Machine &m, uint32_t dev, uint32_t irp)
{
    m.wr32(dev + 16, irp);
    uint32_t start = m.rd32(m.rd32(dev + 8) + 0);
    if (start) m.call_guest(start, {dev, irp});
}
K(IoStartPacket)
{
    // (DeviceObject*, Irp*, Key*): StartIo now if the device is idle, else queue it
    uint32_t dev = k.arg(0), irp = k.arg(1);
    if (k.m.rd32(dev + 16)) { k.m.io_queues[dev].push_back(irp); return 0; }
    start_io(k.m, dev, irp);
    return 0;
}
K(IoStartNextPacket)
{
    // (DeviceObject*)
    uint32_t dev = k.arg(0);
    auto &q = k.m.io_queues[dev];
    if (q.empty()) { k.m.wr32(dev + 16, 0); return 0; }
    uint32_t irp = q.front();
    q.pop_front();
    start_io(k.m, dev, irp);
    return 0;
}
K(IofCompleteRequest)
{
    // (Irp* in ECX, PriorityBoost in DL): copy the status out and signal the waiter
    uint32_t irp = k.arg(0);
    if (uint32_t iosb = k.m.rd32(irp + 28)) {
        k.m.wr32(iosb, k.m.rd32(irp + 16));
        k.m.wr32(iosb + 4, k.m.rd32(irp + 20));
    }
    if (uint32_t ev = k.m.rd32(irp + 32)) set_signal(k.m, ev, 1);
    return 0;
}
K(IoMarkIrpMustComplete) { return 0; }
K(IoInvalidDeviceRequest)
{
    // (DeviceObject*, Irp*)
    uint32_t irp = k.arg(1);
    k.m.wr32(irp + 16, STATUS_INVALID_DEVICE_REQUEST);
    k.m.wr32(irp + 20, 0);
    if (uint32_t iosb = k.m.rd32(irp + 28)) { k.m.wr32(iosb, STATUS_INVALID_DEVICE_REQUEST); k.m.wr32(iosb + 4, 0); }
    if (uint32_t ev = k.m.rd32(irp + 32)) set_signal(k.m, ev, 1);
    return STATUS_INVALID_DEVICE_REQUEST;
}

}  // namespace kern
}  // namespace olive
