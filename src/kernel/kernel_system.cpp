// Kernel HLE: debug output, AV, interrupts, DPCs, threads
#include "kernel/kernel_internal.h"

namespace olive {
namespace kern {

// ---------------------------------------------------------------- DbgPrint formatting (guest varargs)
std::string format_guest(Machine &m, uint32_t fmt, uint32_t args)
{
    std::string out, f = m.rdstr(fmt);
    uint32_t ap = args;
    auto next = [&]() { uint32_t v = m.rd32(ap); ap += 4; return v; };
    for (size_t i = 0; i < f.size(); i++) {
        if (f[i] != '%') { out += f[i]; continue; }
        std::string spec = "%";
        size_t j = i + 1;
        while (j < f.size() && strchr("-+ #0", f[j])) spec += f[j++];
        while (j < f.size() && (isdigit((unsigned char)f[j]) || f[j] == '*')) {
            if (f[j] == '*') { spec += std::to_string((int32_t)next()); j++; }
            else spec += f[j++];
        }
        if (j < f.size() && f[j] == '.') {
            spec += f[j++];
            while (j < f.size() && (isdigit((unsigned char)f[j]) || f[j] == '*')) {
                if (f[j] == '*') { spec += std::to_string((int32_t)next()); j++; }
                else spec += f[j++];
            }
        }
        bool ll = false, wide = false;
        while (j < f.size() && strchr("lhwIL", f[j])) {
            if (f[j] == 'l' && j + 1 < f.size() && f[j + 1] == 'l') { ll = true; j++; }
            if (f[j] == 'w') wide = true;
            if (f[j] == 'I' && f.compare(j, 3, "I64") == 0) { ll = true; j += 2; }
            j++;
        }
        if (j >= f.size()) break;
        char conv = f[j];
        char buf[512];
        switch (conv) {
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'o': case 'c': {
            if (ll) {
                uint64_t v = next();
                v |= (uint64_t)next() << 32;
                snprintf(buf, sizeof buf, (spec + "ll" + conv).c_str(), (unsigned long long)v);
            } else {
                snprintf(buf, sizeof buf, (spec + conv).c_str(), next());
            }
            out += buf;
            break;
        }
        case 'p': snprintf(buf, sizeof buf, "%08X", next()); out += buf; break;
        case 's': case 'S': {
            uint32_t p = next();
            std::string s;
            if (!p) s = "(null)";
            else if (conv == 'S' || wide)
                for (uint32_t k = 0; k < 2048; k++) { uint16_t ch = m.rd16(p + 2 * k); if (!ch) break; s += ch < 128 ? (char)ch : '?'; }
            else s = m.rdstr(p);
            snprintf(buf, sizeof buf, (spec + "s").c_str(), s.c_str());
            out += buf;
            break;
        }
        case 'f': case 'g': case 'e': {  // 8-byte double in the argument list
            uint64_t v = next();
            v |= (uint64_t)next() << 32;
            double d;
            memcpy(&d, &v, 8);
            snprintf(buf, sizeof buf, (spec + conv).c_str(), d);
            out += buf;
            break;
        }
        case '%': out += '%'; break;
        default: out += spec + conv; break;
        }
        i = j;
    }
    return out;
}



K(DbgPrint)
{
    std::string s = format_guest(k.m, k.arg(0), k.t.cpu.r[x86::ESP] + 8);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    k.m.logf("[guest] %s", s.c_str());
    return STATUS_SUCCESS;
}
K(HalReturnToFirmware)
{
    k.m.logf("[kernel] HalReturnToFirmware(%u)", k.arg(0));
    k.m.stopped = true;
    k.m.exit_code = 0;
    return 0;
}
K(KeBugCheck) { k.m.logf("[kernel] KeBugCheck(%08x)", k.arg(0)); k.m.stopped = true; k.m.exit_code = 4; return 0; }
K(KeBugCheckEx)
{
    k.m.logf("[kernel] KeBugCheckEx(%08x, %08x, %08x, %08x, %08x)", k.arg(0), k.arg(1), k.arg(2), k.arg(3), k.arg(4));
    k.m.stopped = true;
    k.m.exit_code = 4;
    return 0;
}
K(DbgBreakPoint) { k.m.logf("[kernel] DbgBreakPoint"); return 0; }
K(AvGetSavedDataAddress) { return k.m.av.saved; }
K(AvSetSavedDataAddress) { k.m.av.saved = k.arg(0); return 0; }
K(AvSetDisplayMode)
{
    // (DataBase, Step, Mode, Format, Pitch, FrameBuffer): one step does it all here
    Machine::Av &av = k.m.av;
    av.mode = k.arg(2);
    av.format = k.arg(3);
    av.pitch = k.arg(4);
    av.fb = k.arg(5);
    k.m.gpu.write(Nv2a::PCRTC_START, 4, av.fb);
    k.m.logf("[av] display mode %08x format %#x pitch %u framebuffer %08x", av.mode, av.format, av.pitch, av.fb);
    return 0;
}
K(AvSendTVEncoderOption)
{
    // (RegisterBase, Option, Param, Result*)
    if (k.arg(1) == 6 && k.arg(3)) k.m.wr32(k.arg(3), 0x00400101);  // GET_SETTINGS: standard AV pack, NTSC-M, 60 Hz
    else if (k.arg(3)) k.m.wr32(k.arg(3), 0);
    return 0;
}

// interrupts (KINTERRUPT: ServiceRoutine 0, ServiceContext 4, BusInterruptLevel 8, Irql 12, Connected 16) and DPCs
// (KDPC: Type 0, Inserted 2, DpcListEntry 4, DeferredRoutine 12, DeferredContext 16, SystemArgument1/2 20/24)
K(HalGetInterruptVector)
{
    // (BusInterruptLevel, Irql*)
    if (k.arg(1)) k.m.wr8(k.arg(1), (uint8_t)(26 - k.arg(0)));
    return 0x30 + k.arg(0);
}
K(KeInitializeInterrupt)
{
    // (Interrupt*, ServiceRoutine, ServiceContext, Vector, Irql, InterruptMode, ShareVector)
    uint32_t o = k.arg(0);
    k.m.zero(o, 24);
    k.m.wr32(o + 0, k.arg(1));
    k.m.wr32(o + 4, k.arg(2));
    k.m.wr32(o + 8, k.arg(3) - 0x30);
    k.m.wr32(o + 12, k.arg(4));
    k.m.wr8(o + 17, (uint8_t)k.arg(6));
    k.m.wr8(o + 18, (uint8_t)k.arg(5));
    return 0;
}
K(KeConnectInterrupt)
{
    uint32_t o = k.arg(0), level = k.m.rd32(o + 8);
    if (k.m.rd8(o + 16)) return 0;
    k.m.interrupts[level] = o;
    k.m.wr8(o + 16, 1);
    k.m.logf("[kernel] interrupt level %u connected (ISR %08x)", level, k.m.rd32(o));
    return 1;
}
K(KeDisconnectInterrupt)
{
    uint32_t o = k.arg(0);
    if (!k.m.rd8(o + 16)) return 0;
    k.m.interrupts.erase(k.m.rd32(o + 8));
    k.m.wr8(o + 16, 0);
    return 1;
}
K(KeInitializeDpc)
{
    // (Dpc*, DeferredRoutine, DeferredContext)
    uint32_t d = k.arg(0);
    k.m.zero(d, 28);
    k.m.wr16(d, 19);  // DpcObject
    k.m.wr32(d + 12, k.arg(1));
    k.m.wr32(d + 16, k.arg(2));
    return 0;
}
K(KeInsertQueueDpc)
{
    // (Dpc*, SystemArgument1, SystemArgument2)
    uint32_t d = k.arg(0);
    if (k.m.rd8(d + 2)) return 0;
    k.m.wr8(d + 2, 1);
    k.m.wr32(d + 20, k.arg(1));
    k.m.wr32(d + 24, k.arg(2));
    k.m.dpc_queue.push_back(d);
    return 1;
}
K(KeRemoveQueueDpc)
{
    uint32_t d = k.arg(0);
    if (!k.m.rd8(d + 2)) return 0;
    k.m.wr8(d + 2, 0);
    auto &q = k.m.dpc_queue;
    for (size_t i = 0; i < q.size(); i++)
        if (q[i] == d) { q.erase(q.begin() + (long)i); break; }
    return 1;
}

// threads
K(KeGetCurrentThread) { return k.t.ethread; }
K(PsCreateSystemThreadEx)
{
    // (ThreadHandle*, ThreadExtensionSize, KernelStackSize, TlsDataSize, ThreadId*, StartRoutine, StartContext,
    //  CreateSuspended, DebuggerThread, SystemRoutine)
    uint32_t stack = k.arg(2) ? k.arg(2) : 64 * 1024, tls = k.arg(3);
    uint32_t start = k.arg(5), ctx = k.arg(6), sysr = k.arg(9);
    Thread *t = sysr ? k.m.create_thread(stack, tls, sysr, start, ctx, true, k.arg(7) != 0)
                     : k.m.create_thread(stack, tls, start, ctx, 0, true, k.arg(7) != 0);
    if (!t) return STATUS_NO_MEMORY;
    if (k.arg(0)) k.m.wr32(k.arg(0), t->handle);
    if (k.arg(4)) k.m.wr32(k.arg(4), t->id);
    return STATUS_SUCCESS;
}
K(PsCreateSystemThread)
{
    // (ThreadHandle*, ThreadId*, StartRoutine, StartContext, DebuggerThread)
    Thread *t = k.m.create_thread(64 * 1024, 0, k.arg(2), k.arg(3), 0, true, false);
    if (!t) return STATUS_NO_MEMORY;
    if (k.arg(0)) k.m.wr32(k.arg(0), t->handle);
    if (k.arg(1)) k.m.wr32(k.arg(1), t->id);
    return STATUS_SUCCESS;
}
K(PsTerminateSystemThread) { k.m.terminate_thread(&k.t, k.arg(0)); return 0; }
K(NtYieldExecution) { k.block(Thread::Wait::Delay, {}, 0); return STATUS_SUCCESS; }
K(KeDelayExecutionThread)
{
    // (WaitMode, Alertable, Interval*)
    if (run_user_apcs(k, k.arg(0), k.arg(1))) return STATUS_USER_APC;
    static const bool trace = getenv("OLIVE_TRACE_DELAY") != nullptr;
    if (trace && k.arg(2)) {
        olive::log(olive::LogCh::KERNEL, olive::LogLv::TRACE, "[kernel] delay %lld (100 ns, <0 relative), now %llu; stack code addresses:",
                (long long)(int64_t)k.m.rd64(k.arg(2)), (unsigned long long)k.m.time_100ns());
        const uint32_t sp = k.t.cpu.r[x86::ESP];
        for (uint32_t i = 0, n = 0; i < 256 && n < 12; i++) {
            uint32_t w = k.m.rd32(sp + 4 * i);
            if (w >= 0x10000 && w < 0x400000) olive::log(olive::LogCh::KERNEL, olive::LogLv::TRACE, " %08x", w), n++;
        }
        olive::log(olive::LogCh::KERNEL, olive::LogLv::TRACE, "\n");
    }
    k.block(Thread::Wait::Delay, {}, deadline(k.m, k.arg(2)));
    return STATUS_SUCCESS;
}
// priorities: base 8 plus the increment; +-16 saturate to 15 / 1 (TIME_CRITICAL / IDLE)
K(KeSetBasePriorityThread)
{
    // (Thread*, Increment): returns the old increment
    Thread *t = k.m.thread_of(k.arg(0));
    if (!t) return 0;
    int32_t old = t->base_increment, inc = (int32_t)k.arg(1);
    t->base_increment = inc;
    t->priority = inc >= 16 ? 15 : inc <= -16 ? 1 : std::max(1, std::min(15, 8 + inc));
    return (uint32_t)old;
}
K(KeSetPriorityThread)
{
    // (Thread*, Priority): returns the old priority
    Thread *t = k.m.thread_of(k.arg(0));
    if (!t) return 8;
    int32_t old = t->priority;
    t->priority = std::max(1, std::min(31, (int32_t)k.arg(1)));
    return (uint32_t)old;
}
K(KeQueryBasePriorityThread)
{
    Thread *t = k.m.thread_of(k.arg(0));
    return t ? (uint32_t)t->base_increment : 0;
}
K(KeAlertThread) { return 0; }
K(NtResumeThread)
{
    uint32_t obj = k.m.handle_object(k.arg(0));
    for (auto &t : k.m.threads)
        if (t->ethread == obj) {  // (Handle, PreviousSuspendCount*): counts down; runnable again at 0
            if (k.arg(1)) k.m.wr32(k.arg(1), t->suspend);
            if (t->suspend) t->suspend--;
            return STATUS_SUCCESS;
        }
    return STATUS_INVALID_HANDLE;
}
K(NtSuspendThread)
{
    // (Handle, PreviousSuspendCount*): counts up to 127; a thread suspending itself stops here (the slice ends)
    uint32_t obj = k.m.handle_object(k.arg(0));
    for (auto &t : k.m.threads)
        if (t->ethread == obj) {
            if (t->suspend >= 127) return 0xC000004Au;  // STATUS_SUSPEND_COUNT_EXCEEDED
            if (k.arg(1)) k.m.wr32(k.arg(1), t->suspend);
            t->suspend++;
            return STATUS_SUCCESS;
        }
    return STATUS_INVALID_HANDLE;
}

// objects / handles

}  // namespace kern
}  // namespace olive
