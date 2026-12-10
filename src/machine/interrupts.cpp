// Interrupts: the device tick (each device advanced to guest time, its interrupt delivered), interrupt service
// routines and DPCs run as guest code on the interrupt context, IRQL masking (pending interrupts), vertical blanks.
#include "machine/machine.h"

#include "common/prof.h"
#include "kernel/kernel.h"

#include <stdlib.h>

namespace olive {

bool Machine::call_guest(uint32_t fn, const std::vector<uint32_t> &args)
{
    // statistics (checklist N4.1): guest callbacks (ISRs, DPCs, timer routines) run from the tick on the emulator thread
    bool r;
    {
        prof::Scope s(prof_clock, callg_ticks);
        r = call_guest_run(fn, args);
    }
    if (prof::on(prof_clock)) callg_n++;
    return r;
}

bool Machine::call_guest_run(uint32_t fn, const std::vector<uint32_t> &args)
{
    if (!irq_ctx_) {
        irq_ctx_ = std::make_unique<Thread>();
        uint32_t lo = phys_alloc(64 * 1024, PAGE, 0, RAM_SIZE, true);
        irq_ctx_->stack_lo = lo;
        irq_ctx_->stack_hi = lo + 64 * 1024;
        irq_ctx_->id = 0;
    }
    Thread &t = *irq_ctx_;
    Thread *prev = cur;
    x86::Cpu &c = t.cpu;
    // nested (a kernel call made from an ISR / DPC runs a guest routine, e.g. KeSynchronizeExecution, IoStartPacket):
    // the running routine keeps its registers and stack; the call goes below its stack pointer
    const bool nested = prev == &t;
    x86::Cpu outer;
    uint32_t sp;
    if (nested) {
        outer = c;
        sp = (c.r[x86::ESP] - 64) & ~3u;
    } else {
        t.ethread = prev ? prev->ethread : 0;  // KeGetCurrentThread() in an ISR: the interrupted thread
        c.reset();
        attach_cpu(c);
        c.sel[x86::CS] = 0x08;
        c.sel[x86::DS] = c.sel[x86::ES] = c.sel[x86::SS] = 0x10;
        c.sel[x86::FS] = 0x20;
        c.segbase[x86::FS] = KPCR_ADDR;
        c.eflags = 0x002;
        sp = t.stack_hi;
    }
    for (size_t i = args.size(); i-- > 0;) { sp -= 4; wr32(sp, args[i]); }
    sp -= 4;
    wr32(sp, THUNK_IRQ_DONE);
    c.r[x86::ESP] = sp;
    c.eip = fn;
    cur = &t;
    bool ok = false;
    for (uint32_t n = 0; n < 50000000 && !stopped; n++) {
        if (on_step) on_step(t);  // host debugging (olive_run OLIVE_TRACE_FN)
        x86::step(c);
        instructions++;
        if (c.fault == x86::Fault::None) continue;
        if (c.fault == x86::Fault::UD && c.eip == THUNK_IRQ_DONE) { ok = true; guest_ret = c.r[x86::EAX]; break; }
        if (debug_service(t)) continue;
        if (c.fault == x86::Fault::UD && c.eip >= THUNK_BASE && c.eip < THUNK_BASE + 4 * MAX_ORDINAL) {
            kern::call(*this, t, (c.eip - THUNK_BASE) / 4);
            if (t.wait != Thread::Wait::None || t.yield) { logf("[kernel] an ISR/DPC tried to block"); break; }
            continue;
        }
        logf("[cpu] interrupt context: fault %d at %08x addr %08x (routine %08x, esp %08x: %08x %08x %08x %08x %08x %08x)",
             (int)c.fault, c.eip, c.fault_addr, fn, c.r[x86::ESP], rd32(c.r[x86::ESP]), rd32(c.r[x86::ESP] + 4),
             rd32(c.r[x86::ESP] + 8), rd32(c.r[x86::ESP] + 12), rd32(c.r[x86::ESP] + 16), rd32(c.r[x86::ESP] + 20));
        stopped = true;
        exit_code = 3;
        break;
    }
    cur = prev;
    if (nested && !stopped) c = outer;  // back to the routine that made the call
    return ok;
}

void Machine::hardware_tick()
{
    const uint64_t period = 166833;  // 59.94 Hz in 100 ns units
    uint64_t now = time_100ns();
    if (pending_irqs_) { deliver_pending_irqs(); run_dpcs(); }
    // audio: the AC97 bus masters play up to now
    if (ac97.tick(now)) { deliver_irq(Ac97::IRQ); run_dpcs(); }
    // USB frames (1 ms)
    if (usb.tick(now)) { deliver_irq(Ohci::IRQ); run_dpcs(); }
    bool apu_irq;
    {  // voice processor frames up to now
        prof::Scope s(prof_clock, apu_ticks);
        apu_irq = apu.tick(now - boot_time);
    }
    if (apu_irq) { deliver_irq(Apu::IRQ); run_dpcs(); }  // level-triggered: until the ISR clears ISTS
    if (stop_on_pcm && ac97.hash_done) { stopped = true; return; }
    if (!next_vblank) next_vblank = now + period;
    if (now < next_vblank) {
        // an interrupt raised by the GPU itself (PGRAPH software method, FIFO error) since the last check
        if (gpu.take_irq_edge()) { deliver_gpu_irq(); run_dpcs(); }
        return;
    }
    uint64_t missed = (now - next_vblank) / period;  // idle time skipping can jump over several
    vblanks += 1 + missed;
    static const bool trace = getenv("OLIVE_TRACE_VBLANK") != nullptr;
    if (trace) logf("[trace] vblank %llu at %llu instr (missed %llu)", (unsigned long long)vblanks, (unsigned long long)instructions, (unsigned long long)missed);
    next_vblank += (1 + missed) * period;
    bool irq = gpu.vblank(vblanks);
    if (on_vblank) on_vblank(*this);
    if (irq) deliver_gpu_irq();
    run_dpcs();
}

void Machine::deliver_irq(uint32_t level)
{
    // the ISR acknowledges the device and queues DPCs, which run after it (run_dpcs). It runs at its interrupt's
    // IRQL; while the current IRQL is that high or higher (KeRaiseIrql, KeSynchronizeExecution) it stays pending.
    auto it = interrupts.find(level);
    if (it == interrupts.end()) return;
    uint32_t obj = it->second, at = rd32(obj + 12) & 0xFF, was = irql();
    if (was >= at) { pending_irqs_ |= 1u << (level & 31); return; }
    pending_irqs_ &= ~(1u << (level & 31));
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)at);
    call_guest(rd32(obj + 0), {obj, rd32(obj + 4)});
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)was);
}

// interrupts held back by a raised IRQL, delivered once it is low enough
void Machine::deliver_pending_irqs()
{
    for (uint32_t level = 0; pending_irqs_ && level < 32; level++)
        if (pending_irqs_ & (1u << level)) deliver_irq(level);
}

void Machine::run_dpcs()
{
    // DPCs run at DISPATCH_LEVEL, so not while the current IRQL is that high (they stay queued)
    const uint32_t was = irql();
    if (was >= 2) return;
    wr8(KPCR_ADDR + off::KPCR_Irql, 2);
    for (size_t i = 0; i < dpc_queue.size() && !stopped; i++) {
        uint32_t d = dpc_queue[i];
        wr8(d + 2, 0);  // no longer inserted
        call_guest(rd32(d + 12), {d, rd32(d + 16), rd32(d + 20), rd32(d + 24)});
    }
    dpc_queue.clear();
    wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)was);
}

}  // namespace olive
