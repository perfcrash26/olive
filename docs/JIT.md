# olive JIT: driver manual

Tier 1 of olive's CPU: x86 basic blocks compiled to 32-bit big-endian PowerPC (the Wii U's Espresso; the tests run
the same code on PowerPC Linux under qemu). Anything the JIT does not translate runs through the interpreter one
instruction at a time (`x86::step`), so every program the interpreter runs also runs under the JIT with the same
results and the same instruction counts. The gates compare both engines bit for bit.

## Files (`src/jit/`)

The dispatcher and block bookkeeping:

| file | role |
|---|---|
| `jit.h` | the interface: `Jit` (init, run, invalidate, write watches, fastmem window, reports), `Stats`, `CodeArea` |
| `jit.cpp` | `Jit` methods: init, block lookup / compile / link / drop / invalidate, flushes, the dispatcher (`run`) |
| `jit_watch.cpp` | write watches, code protection, fastmem views, trap counts |
| `jit_report.cpp` | reports (hot blocks, x87 runs, footprint) and the sampler's block introspection |
| `code_area.cpp` | executable memory: the Wii U codegen area (RW or RX, switched) or host `mmap` |
| `tier.h` | the tier seam: `Tier1::compile` builds a block, `Jit` maps, tracks and links it |
| `abi.h` | the generated-code contract: exit codes, the register map, `Cpu` / context offsets, the block boundary |
| `block.h` | `Jit::Block`: what a compiled block holds and records |

The tier-1 compiler (`Compiler`, one block at a time, no IR):

| file | role |
|---|---|
| `compiler.h` | `Compiler`: its state and its methods, grouped by job, with the file of each group |
| `compile.cpp` | `Tier1::compile` and `Compiler::compile`'s steps: decoding, flag liveness (also across blocks: `FlagScan`), prologue, body, exit stubs |
| `comp_emit.cpp` | `Compiler::emit` (the per-instruction dispatch), moves, unary ops, the stack forms, block-end control flow |
| `comp_int.cpp` | shld / shrd, bit ops, inc / dec, shifts and rotates, imul, setcc / cmov |
| `comp_alu.cpp` | integer ALU, string ops, interpreter fallbacks and interpreter calls |
| `comp_sse.cpp` | SSE: moves, conversions, compares, arithmetic, logic, shuffles, min / max |
| `comp_mmx.cpp` | MMX: moves, lane shuffles, the integer forms, emms |
| `emit_mem.h` | effective addresses, loads, stores and their slow paths (inline: every emitter file uses them) |
| `emit_flags.h` | the lazy flag record and conditions (inline) |
| `emit_exits.h` | static and dynamic exits (inline) |
| `x86_facts.h` | facts about x86 instructions without PowerPC in them: conditions, flag use, control flow |
| `ppc_asm.h` | the PowerPC instruction encoder |

The x87 module (`src/jit/x87/`):

| file | role |
|---|---|
| `x87/comp_inline.cpp` | inline x87 forms outside runs, fnstcw / fldcw |
| `x87/run_plan.cpp`, `x87/run_forms.h` | the run forms (`x87_form`) and the lean plan (shared range checks) |
| `x87/run_step.cpp` | one instruction of a run (`X87Step`) |
| `x87/comp_block.cpp` | runs: where a run ends (the dry run), its emission, its cold code |
| `x87/comp_run.cpp` | entering and leaving runs (inline enter / commit), chain profiling |
| `x87/model.h` | the run model (`X87Model`: stack slots, FPRs, value ranges) and the cold-code records |
| `x87/fast.cpp`, `x87/fast.h` | the C x87 fast path (`h_x87`'s helper), the C run enter / commit, the run statistics |
| `x87/f80.h` | the F80 <-> double rules of the fast path |

Called from generated code:

| file | role |
|---|---|
| `helpers.h`, `helpers.cpp` | the C helpers (`h_*`): slow loads / stores, interpreter steps, strings, x87, conversions, spin detection |
| `native_api.h` | the native-routine and API-skip interface (`NativeDesc`, `ApiSkipDesc`, what bodies may use); no title knowledge |
| `natives.cpp` | the installed natives: switches by name / group, dispatch from generated code (`h_native`), the self-check (`nativecheck`) |
| `jit_prof.h` | profile-mode counters (x87 chains, flag materializations) |

## The tier seam (`tier.h`)

`Jit` owns everything around compiled code: the code area, the block map (`lookup`), page tracking
(`invalidate`), links between blocks (`link` / `drop`) and the dispatcher (`run`). A tier only turns the guest code
at one eip into a `Block` in the code area: `Jit::compile` calls `Tier1::compile`, then registers the block (its
pages, its successor bytes, the maps). Tier 1 is the only tier. A second tier would plug in next to it and keep to
the block boundary below, fill in the `Block` fields `block.h` lists, and take its code from the code area the same
way. Hotness counters and an `EXIT_HOT` exit do not exist yet: they change the generated code, so they come with
the tier that needs them.

## The block boundary (`abi.h`)

Every compiled block keeps this contract at its entry and at each exit:

- the x86 GPRs are in r14-r21 (`Cpu::r` is stale while generated code runs: the entry trampoline loads them, the
  exit trampoline stores them); RBUDGET holds the instructions left in the slice, the block's own count already
  subtracted by its entry check;
- the flags are in `Cpu::eflags` / `lf_*` whenever a successor may read them (`live_out`);
- the x87 stack is in `Cpu::fpu` (runs keep it in FPRs inside a block only and commit it at every way out); XMM and
  MMX are in `Cpu`; r22-r26 and the FPRs are not live across a boundary;
- exits branch to the exit trampoline (`Jit::exit_`) with r3 = `EXIT_*`, `Cpu::eip` set, and `Ctx::last_exit` =
  the exit to link (static exits) or 0.

### Register map (while generated code runs)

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
| f19-f26 | x87 runs: the register stack as doubles, relative to TOP at the run's start (callee-saved: helper calls keep them) |
| f0, f1-f5, f9, f10 | x87 run temporaries |
| f28 / f29 | the last rounded value and its exact error (C1) |
| f27 | the sum of absolute errors (PE) |
| f14-f18 | constants (`g_x87k`: result range limits, 0, the float range) |

## The x87 module

The interpreter (`cpu/x86_x87.cpp` over `cpu/x86_x87_model.h`, SoftFloat extF80) is the reference. The JIT computes the common forms with the
host's double FPU under guards that make the result bit-exact: every operand and result a normal double or zero,
the control word with all exceptions masked (arithmetic also needs round to nearest and 53-bit precision), plain
RAM operands. C1 and PE come from the exact rounding error of each operation. Two levels:

- **Inline forms** (`x87/comp_inline.cpp`): single instructions outside runs; the slow path calls `h_x87` (the C
  fast path, `x87/fast.cpp`), then the interpreter.
- **Runs** (`x87/comp_block.cpp`, `x87/run_plan.cpp`, `x87/run_step.cpp`, `x87/comp_run.cpp`): from an x87 item, the instructions up
  to the last x87 one that can join, integer instructions between them included, with the x87 stack in FPRs. A dry
  run builds the model (`X87Model`) to find how far the run goes and what it needs on entry (`x87_run_enter_inline`
  checks that, else the instructions run one by one). The emitting pass (`X87Step`, one instruction at a time) adds
  the guards; each branches to its bail in the cold code, which commits the model's state from before that
  instruction, runs the instruction through the slow path and leaves the block after it.

The F80 <-> double rules exist twice, as C (`x87/f80.h`, used by the fast path and the C enter / commit) and as
emitted code (`x87_run_enter_inline` / `x87_run_commit_inline`); a change to one needs the same change to the other.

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
  and drops the block so it is recompiled through it.
- **Native routines** are guarded: a routine runs as host code only when its entry address and first bytes match,
  and it reports 0 (nothing changed, the guest code runs) when a guard fails. The JIT holds no routine and no guest
  address: the routines are in `src/hle` (library natives) and `src/titles/<title>/` (title natives), and the running
  title's profile installs them (`TITLES.md`). Generic code generation belongs here; one game's routine belongs in
  its title folder.
- **Where a new form goes.** An integer instruction: its family emitter in `comp_emit.cpp` / `comp_int.cpp` (or `alu` in
  `comp_alu.cpp`), with its case in `Compiler::emit`'s dispatch; SSE: `comp_sse.cpp`; MMX: `comp_mmx.cpp`; x87:
  `x87/`. Its flag use goes into `flag_use` (`x86_facts.h`), so liveness stays right.

## Testing a JIT change

`tools/check-all.sh` runs everything a change must pass: PPC replay (every recorded form, JIT against the
interpreter), the JIT fuzzer, the gate suites on PC and PPC, the Cemu MvC2 check (display and audio hash) and the
Cemu suite. A change to generated code also needs `tests/ppc/run.sh fuzz` with a larger count, and a console run
for speed (`BENCHES.md`).
