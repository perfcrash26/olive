# olive: hardware notes

Facts learned the hard way. These are measured on real hardware (an i386 host for the CPU, the Wii U console,
nxdk_pgraph_tests goldens) unless the note says otherwise.

## x86 (Pentium III) as the guest sees it
- **x87 faults and flags:**
  - a stack fault aborts the operation: no denormal flag, no conversion;
  - a memory SNaN stays signaling until the operation;
  - C1 = rounded away from zero, cleared on invalid-operation paths;
  - stores never raise DE, and IE / ZE suppress DE;
  - FCMOV / FCOMI leave C1.
- **FPREM:** keeps C0 / C3 only for NaN, unsupported, infinite dividend or zero divisor.
- **Trigonometry:** FSIN / FCOS reduce with the hardware's 66-bit pi; beyond 2^20 the result is
  the hardware's, not the exact one.
- **EMMS** sets TOP = 0.
- **SSE:** conversions to integer never raise DE.
- **Exactness:** the x87 fast path is exact only with precision control 53 and the guards in `src/jit/x87/fast.cpp`. C1 and
  PE come from the exact rounding error, because qemu and Cemu lack FPSCR.FR.

## Xbox kernel / nxdk
- **Thread start:** the entry point creates the main thread and returns. TLS goes through `KTHREAD.TlsData` (+0x28)
  with a self-pointer.
- **EEPROM:** `rand_s` hashes the 256-byte EEPROM (`XC_MAX_ALL`) and asserts the size is 256.
- **Registers:** MSR 0x2A = 0x01000000 (x5.5). PCI 0/0x60/0x6C FSB PLL = 0x801.
- **User APCs:** a user-mode alertable wait with user APCs queued runs them and returns STATUS_USER_APC. Halo's
  cache builder depends on it.
- **APU:**
  - persistent streams need the empty-SSL notifier (Halo goes silent without it) every 32 frames; every frame
    gives a level-IRQ storm;
  - an idle voice traps to the front end (SE2FE_IDLE_VOICE).

## NV2A
- **Fetch alignment:** a vertex fetch offset of 2 scrambles meshes on GX2, so 2-byte-aligned attributes use a
  component shift.
- **Render targets as textures:** MvC2 textures from its own 640x480 render target every frame, so render targets
  are bound directly.
- **Reports:** GET_REPORT waits only on queries. Halo issues about 260 GPU-counted draws per second.

## Wii U / Aroma
- **GX2 on release:** after a foreground release, no GX2 call (GX2DrawDone, destructors). The GX2-owner thread
  parks inside the release callback.
- **Code area:** code-area (codegen) code must be switched RW / RX. Cemu's strict codegen image hangs on a
  wrong-core JIT switch.
- **Memory mapping:** OSMapMemory works in 128 KB blocks, so Halo's image at 0x10000 cannot be remapped (fastmem v2
  blocked).
- **Cemu differences:**
  - no OSMapMemory aliasing and no DSI delivery (fastmem is console-only);
  - code-area code runs at a different relative speed than RPX code;
  - no ProcUI EXITING (exit cannot be tested);
  - FSA SetFileLength traps (no ftruncate / O_TRUNC on existing files).
- **CafeGLSL:** pairs vertex shader outputs to pixel shader inputs by position.
