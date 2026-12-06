ppc_emit.h: the generated PowerPC instruction encoders of the nullDCe emitter (emitter/PPCEmit in the nulldc_wiiu
port, commit 9d6ca6c; MIT, see LICENSE). Unmodified. cpu/jit/ppc_asm.h supplies ppc_emit() and the u32 type and
checks the encoders the JIT uses against GNU as (tests/ppc/encodings).
