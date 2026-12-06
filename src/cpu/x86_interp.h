// Reference x86-32 interpreter. Correctness first: it is the oracle and fallback for the JIT tiers.
#pragma once
#include "cpu/x86_cpu.h"
#include "cpu/x86_decode.h"

namespace x86 {

// Execute one instruction at cpu.eip. On a fault, cpu.fault is set and registers/EIP are as before the
// instruction (REP string ops keep the progress of completed iterations, like hardware).
void step(Cpu &cpu);

// Same, with the instruction already decoded (used by tests and later by the JIT's fallback path).
void exec(Cpu &cpu, const Insn &in);

// FXSAVE / FXRSTOR images (512 bytes, little-endian) of the x87 + SSE state.
void fxsave_image(const Cpu &cpu, uint8_t *out);
void fxrstor_image(Cpu &cpu, const uint8_t *in);

}  // namespace x86
