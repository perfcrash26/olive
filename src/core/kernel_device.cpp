// Kernel HLE: SMBus, PHY, shutdown notifications, the I/O manager (device objects, IRPs)
#include "core/kernel_internal.h"

namespace olive {
namespace kern {

uint32_t smbus_read(Machine &m, uint32_t dev, uint32_t reg, bool &ok)
{
    ok = true;
    auto &s = m.smbus;
    switch (dev) {
    case 0x20:
        switch (reg) {
        case 0x01: { static const char v[] = "P01"; return (uint8_t)v[s.smc_ver_index++ % 3]; }  // version string
        case 0x03: return 0x60;  // tray closed, media detected
        case 0x04: return 0x06;  // AV pack: composite (standard AV cable)
        case 0x09: return 40;    // CPU temperature, deg C
        case 0x0A: return 32;    // board temperature
        case 0x11: return 0;     // no interrupt pending
        default: return s.regs[dev][reg & 0xFF];
        }
    case 0x98:
        return reg == 0x00 ? 32 : reg == 0x01 ? 40 : s.regs[dev][reg & 0xFF];
    case 0x8A:
        return s.regs[dev][reg & 0xFF];
    default:
        ok = false;
        return 0;
    }
}
K(HalReadSMBusValue)
{
    // (Address, Command, ReadWord, DataValue*)
    uint32_t dev = k.arg(0) & 0xFE, reg = k.arg(1) & 0xFF;
    bool ok;
    uint32_t v = smbus_read(k.m, dev, reg, ok);
    if (k.arg(2)) v |= smbus_read(k.m, dev, reg + 1, ok) << 8;
    if (!ok) return STATUS_UNSUCCESSFUL;
    k.m.wr32(k.arg(3), v);
    return STATUS_SUCCESS;
}
K(HalWriteSMBusValue)
{
    // (Address, Command, WriteWord, DataValue)
    uint32_t dev = k.arg(0) & 0xFE, reg = k.arg(1) & 0xFF, v = k.arg(3);
    if (dev != 0x20 && dev != 0x98 && dev != 0x8A) return STATUS_UNSUCCESSFUL;
    auto &s = k.m.smbus;
    s.regs[dev][reg] = (uint8_t)v;
    if (k.arg(2)) s.regs[dev][(reg + 1) & 0xFF] = (uint8_t)(v >> 8);
    if (dev == 0x20) {
        switch (reg) {
        case 0x01: s.smc_ver_index = v & 0xFF; break;
        case 0x02:
            k.m.logf("[smc] power register %#x: %s", v, (v & 1) ? "reset" : (v & 0x40) ? "cycle" : (v & 0x80) ? "off" : "?");
            if (v & 0xC1) { k.m.stopped = true; k.m.exit_code = 0; }
            break;
        case 0x07: k.m.logf("[smc] LED mode %s", v ? "manual" : "automatic"); break;
        case 0x08: {
            // bits 0-3 green, 4-7 red; bit 3 / 7 is the first step of the 4-step cycle (nxdk hal/led.c)
            char seq[5] = {};
            for (int i = 0; i < 4; i++) {
                bool g = v & (8u >> i), r = v & (0x80u >> i);
                seq[i] = g && r ? 'O' : g ? 'G' : r ? 'R' : '-';
            }
            k.m.logf("[smc] LED sequence %s", seq);
            break;
        }
        default: break;
        }
    }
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
