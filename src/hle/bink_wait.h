// Library natives, Bink 1: BinkWait's `return 1` (not time for the next frame yet) as a wait (group binkwait, off by
// default, marker binkwait; bink_wait.cpp). Players poll BinkWait in a loop until the frame is due; each poll reads
// the timer and services the sound track, ~700 guest instructions, and guest time is instructions, so the wait costs
// as much host time as decoding the frame did (console 12-20: binknative freed the decode time and the poll took it).
// The native runs the tail exactly (registers, stack, the flags of its `add esp, 8`) and charges the rest of the
// slice: a poll that waits ends the slice as if the thread had polled to its end, and with spin skip on the scheduler
// skips to the next event (vblank, timer, a waiting thread's wake-up) when no other thread is ready.
// tests/ppc/binkwait_test.cpp.
#pragma once
#include "hle/bink_detect.h"
#include "jit/native_api.h"

namespace x86 {
namespace hle {
// the native of build b (when BinkBuild::wait was found): at wait + BINK_WAIT_TAIL, group "binkwait", off by default,
// not exact (its charge is a wait); signature = the tail's 16 bytes, call tree = the function before the tail
size_t bink_wait_descs(const BinkBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[1]);
uint32_t native_bink_wait(Cpu &c, uint32_t budget);
constexpr uint32_t BINK_WAIT_TAIL_INSNS = 6;  // pop edi; pop ebx; mov eax, 1; pop esi; add esp, 8; ret 4
}  // namespace hle
}  // namespace x86
