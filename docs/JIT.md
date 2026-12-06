# olive JIT: driver manual

Tier 1 of olive's CPU: x86 basic blocks compiled to 32-bit big-endian PowerPC (the Wii U's Espresso; the tests run
the same code on PowerPC Linux under qemu). Anything the JIT does not translate runs through the interpreter one
instruction at a time (`x86::step`), so every program the interpreter runs also runs under the JIT with the same
results and the same instruction counts. The gates compare both engines bit for bit.

## Files (`src/jit/`)

| file | role |
|---|---|
| `jit.h` | the interface: `Jit` (init, run, invalidate, write watches, fastmem window, reports), `Stats`, `CodeArea` |
| `jit_internal.h` | shared internals: lazy flag evaluation, the block layout, register map, `Cpu` / context offsets, helper context, flag liveness, the `Compiler` |
| `jit.cpp` | `Jit` methods: init, block lookup / compile / link / drop / invalidate, write watches, flushes, `run`, reports |
| `compile.cpp` | compiling a block: decoding, cross-block flag liveness (`FlagScan`), exit stubs |
| `comp_emit.cpp` | `Compiler::emit` (the per-instruction emitter) and block-end control flow |
| `comp_alu.cpp` | integer ALU, string ops, interpreter fallbacks and interpreter calls |
| `comp_sse.cpp` | SSE / MMX moves, arithmetic, shuffles, min / max / compare |
| `comp_x87.cpp` | inline x87 forms (outside runs) |
| `comp_x87_run.cpp` | x87 runs (FPR-resident sequences with cold exits) |
| `comp_x87_block.cpp` | block runs: x87 runs that span integer instructions |
| `x87_fast.cpp` | the C x87 fast path (`h_x87`'s helper) and the run statistics |
| `helpers.cpp` | C helpers called from generated code: slow loads / stores, interpreter steps, strings, x87, conversions, spin detection |
| `native_api.h` | the native-routine and API-skip interface (`NativeDesc`, `ApiSkipDesc`, what bodies may use); no title knowledge |
| `natives.cpp` | the installed natives: switches by name / group, dispatch from generated code (`h_native`), the self-check (`nativecheck`) |
| `code_area.cpp` | executable memory: the Wii U codegen area (RW or RX, switched) or host `mmap` |
| `ppc_asm.h` | the PowerPC instruction encoder |

## Register map (while generated code runs)

| host | use |
|---|---|
| r14-r21 | x86 EAX..EDI (loaded by the entry trampoline, stored by the exit trampoline; `Cpu::r` is synced only around interpreter calls) |
| r22-r26 | T0-T4: temporaries that survive helper calls |
| r27 | RCTX: the JIT context (`Jit::Ctx`: budget, last exit, invalidated, spin counter, RAM / window base, scratch, x87 run slots) |
| r28 | RPAGES: the per-page store-trap table (`Jit::trap_`: a page holds compiled code or an armed watch) |
| r29 | RRAM: guest RAM base (the fastmem window base when fastmem is on) |
| r30 | RBUDGET: instructions left in the slice |
| r31 | RCPU: the `x86::Cpu` |
| r12 | the RAM offset of the current access (`ram_offset`) |
| cr2.lt | hoisted base check: "guard register +- 32 KB is plain RAM" |
| f1-f8 | x87 runs: the register stack as doubles, relative to TOP at the run's start |
| f0, f9, f10 | x87 run temporaries |
| f11 / f12 | the last rounded value and its exact error (C1) |
| f13 | the sum of absolute errors (PE) |
| f14-f18 | constants (`g_x87k`: result range limits, 0, the float range) |

## Conventions

- **Flags are lazy.** `Cpu::lf_*` records the last flag-producing operation and its operands. EFLAGS is materialized
  only when something reads it. Within a block the record may stay in registers (`pend`), so a following `jcc`,
  `setcc` or `cmov` reads it there. Block ends store the record only when a successor may read the flags
  (`live_out`, from `FlagScan` across up to 4 levels of successors).
- **Memory: fast path inline, slow path after the block.** Guest RAM loads and stores are inline `lwbrx` / `stwbrx`
  after a range check (or, with fastmem, the address masked into the window and no check). Everything else (MMIO,
  the HLE area, code pages, page faults) branches to a slow path emitted after the block body. The slow path runs
  with the instruction's compile state and branches back. With fastmem, an unmapped window access faults, and
  `fastmem_dsi` (the Wii U app) resumes it in its slow path (`Jit::fault_sites_`).
- **Self-modifying code.** Stores to pages holding compiled code go through the store helper, which invalidates
  the blocks there (`Jit::invalidate`). Armed write watches (the texture cache) use the same path.
- **Budget.** Each block subtracts its length from RBUDGET. At zero the block exits to the dispatcher. Fallbacks
  and helpers that need an exact count get it (`exact_budget`), so instruction counts match the interpreter.
- **Exits.** `EXIT_DISPATCH` (look up the next block), `EXIT_FAULT` (`c.fault` set; the faulting instruction counts
  as executed), `EXIT_BUDGET`. Linked blocks branch to each other directly. `Jit::drop` unlinks them.
- **Superblocks.** A block follows `jmp rel` (up to 4 times) and, for the x87 compare idiom (`fnstsw ax; test ah,
  imm8` or `sahf`, then a jcc), the jcc in its probed direction (`Item::side`): the other direction is a side exit
  that stores the flag record, commits a block run and leaves through a linkable exit. A block ending in such a jcc
  first counts both directions (`Block::probe`); after 32 executions `Jit::run` records the direction (`jcc_pred_`)
  and drops the block so it is recompiled through it (marker `nocmpfollow` off).
- **Native routines** are guarded: a routine runs as host code only when its entry address and first bytes match,
  and it reports 0 (nothing changed, the guest code runs) when a guard fails. The JIT holds no routine and no guest
  address: the routines are in `src/hle` (library and title natives) and the running title's profile installs them
  (`TITLES.md`). Generic code generation belongs here; one game's routine belongs in its title file.

## Testing a JIT change

`tools/check-all.sh` runs everything a change must pass: PPC replay (every recorded form, JIT against the
interpreter), the JIT fuzzer, the gate suites on PC and PPC, the Cemu MvC2 check (display and audio hash) and the
Cemu suite. A change to generated code also needs `tests/ppc/run.sh fuzz` with a larger count, and a console run
for speed (`BENCHES.md`).
