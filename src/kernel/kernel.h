// The high-level-emulated kernel's entry points: what the machine (scheduler, XBE loader, interrupts), the JIT's fast
// kernel calls, save states and the frontends call. The handlers and their helpers are internal (kernel_internal.h).
#pragma once
#include <stdint.h>

#include <string>

namespace x86 { struct Cpu; }

namespace olive {
class Machine;
struct Thread;

namespace kern {

void setup_data(Machine &m);                            // kernel data exports and the KPCR (machine start)
uint32_t import_address(Machine &m, uint32_t ordinal);  // where an XBE import of `ordinal` points: thunk or data
// once per scheduler loop: devices (Machine::hardware_tick), due disc reads, kernel timers, the tick count and
// system time exports
void tick(Machine &m);

// ---- calls: a guest thread hit the thunk of export `ordinal`
void call(Machine &m, Thread &t, uint32_t ordinal);
void finish_call(Machine &m, Thread &t, uint32_t eax, uint32_t pop_bytes);  // return eax to the caller, pop the args
// a blocked call's wait: true when it completes (status = the wait's result)
bool wait_satisfied(Machine &m, Thread &t, uint32_t &status);
// fast kernel calls (Jit::set_kcall): whitelisted handlers that never run guest code, run from the JIT's dispatcher
// without leaving it (the same order and time as run_until's path). 0: not taken, 1: done, 2: done, end the slice
void enable_fast_calls(Machine &m);
int call_fast(Machine &m, x86::Cpu &c, uint32_t ordinal, uint64_t ran);

// ---- timers (KTIMER)
uint64_t next_timer(const Machine &m);  // the earliest due time, 100 ns (UINT64_MAX if none)
void fire_timers(Machine &m);           // signal expired timers, queue their DPCs, re-arm periodic ones

// ---- files
// asynchronous disc reads (marker asyncread): complete those due by upto (in issue order), and every one of file_id
void io_complete(Machine &m, uint64_t upto, uint32_t file_id = 0);
// a guest path as the guest passes it to CreateFile ("d:\x.bik", or an NT path) -> host path ("" if no device)
std::string host_path_of(Machine &m, const std::string &guest);

}  // namespace kern
}  // namespace olive
