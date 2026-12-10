# olive settings

Generated from `src/common/settings.inc` and `src/titles/*/settings.inc` by `tools/check-settings.sh --doc`; edit the tables, not this file.

Release builds (`RELEASE=1 tools/build-wiiu.sh`, CMake `OLIVE_RELEASE`; README "Release builds") compile out the logging, the bench code and the profiling: their markers and run keys (area `bench`, the statistics and diagnostics lines, `cardlog`, `ledger`, `sampler`, `jitprof`, `forms`, ...) then do nothing.

## Content markers (Wii U app): a file of this name in the kit's content folder, or a word on a battery `run=` line

| name | area | what it does |
|---|---|---|
| `gx2` | video | GX2 renderer (else the software renderer) |
| `loadstate` | app | start from the save state sd:/wiiu/olive/state.xst (or the title folder's) |
| `play` | app | keep running after the test report (quit with HOME); spin skip on, audio asynchronous |
| `spinskip` | core | busy waits skip guest time to the next event (on with play) |
| `interp` | cpu | the interpreter instead of the JIT |
| `nogputhread` | app | the one-core layout: GPU and present on the emulator thread (no GPU thread) |
| `xberemap` | core | test: put the XBE image on other pages for any title (titles with the profile quirk Q_XBE_REMAP do it by default) |
| `binknative` | video | native Bink video: FFmpeg's bink decoder on a host thread replaces the ExpandBink and 32-bit copy of a Bink 1 build that a title profile lists (off by default: video frames and hashes change; needs a build with FFmpeg) |
| `binkcheck` | video | diagnostics for binknative: the guest still decodes and converts; the decoder's YUV planes and pixels are compared with the guest's (BINKCHECK lines) |
| `nofastcopy` | common | plain memcpy / memmove instead of the dcbz line copies (F2 A/B) |
| `nosyncnoflush` | video | A/B: flush every render target from the CPU cache before its write-back, also when the RAM watch saw no CPU write (default: skip those) |
| `nopresentonce` | video | A/B: the GamePad present flushes the frame from the CPU cache again (default: it reuses the TV present's flush) |
| `trapprof` | bench | B3 data: per signal trap the submitter backlog and the parser wait (histogram), the submitter work by record type meanwhile (TRAPPROF line; instrumentation) |
| `nostretch` | audio | audio out: no time stretcher (a game below full speed plays with gaps of silence; default: slower, same pitch) |
| `audiowide` | audio | audio out: playback ratio range 0.90 .. 1.03 instead of 0.97 .. 1.01 (slow games: lower pitch instead of gaps) |
| `nopacerebase` | audio | pacing: catch up after any stall by running above real time (default: more than 1 s behind is forgiven) |
| `asyncread` | core | file I/O: disc reads that need the SD card run on a core-2 worker and complete for the guest later (drive model 1 ms + 16 MB/s; the guest keeps running). Changes guest timing (not a default) |
| `audiodump` | audio | debug: write the AC97 and APU output (48 kHz stereo s16) to audio-ac97.raw / audio-apu.raw in the save folder |
| `trapnowait` | video | experiment: the title's signal-only traps (its profile's signal_traps) do not wait for the submitter (D1 ceiling; not a default) |
| `nofastmem` | jit | fastmem off: the checked memory path |
| `nogpusplit` | video | GPU split off: one GPU thread parses and submits |
| `noapucapture` | audio | A/B: the core-0 APU render reads sample memory when it runs, not the bytes copied when the voice walk ran (default: copied) |
| `noapucore0` | audio | APU render on the emulator thread instead of a core-0 thread |
| `nonative` | jit | native routines off (recognized guest routines run as guest code) |
| `nocodeprotect` | jit | W5: JIT code granules stay writable and fastmem stores keep the page check (A/B) |
| `nativecheck` | jit | diagnostics: each native's first 12 calls compared with the interpreter (NATCHECK lines; slow, Cemu) |
| `ledger` | bench | I1 core 1 time ledger: every timebase tick of the emulator thread charged to a category (LEDGER lines, ms a report interval) |
| `frames` | bench | I9 per guest frame times on the emulator thread (FRAMES lines: histogram, slowest frame; with ledger its split) |
| `blockbench` | bench | I5 isolation harness: capture the blocks in content bench.txt, replay each alone warm / cold per variant (BENCHB lines), then end the run |
| `cardlog` | bench | write the whole UDP log to the card (battery-<id>-<run>-log.txt) |
| `sampler` | bench | 1 kHz PC samplers on the emulator and GPU threads; per-opcode breakdown |
| `coreutil` | bench | per-core load spinners and GPU busy time (UTIL line) |
| `forms` | jit | per-call statistics: x87 / fallback forms, fast_string refusals, slow-path causes |
| `jitprof` | jit | block execution counts; the hottest blocks and MEMFORMS after the test frame |
| `methodhist` | video | per-method counters (METHODS line) |
| `presentdebug` | video | present path diagnostics |
| `gx2red` | video | debug: clear GX2 targets to red |
| `apusync` | audio | APU render in step with the emulator (exact audio hash; default outside batteries / play) |
| `apuasync` | audio | APU render asynchronous even outside batteries / play |
| `pipeline` | video | pipelined frames: one frame in flight with game-side frame dropping |
| `halosetrs` | jit | Halo SetRenderState (0x1820f0) and vertex copy (0x53ed0) natives on (default off since kit ST2b: -2.9 % / -1.0 % without them) |
| `mvnative` | jit | MvC2 natives batch 2 on (off by default: +3 % slower on the console, _ftol diverges) |
| `setvs` | jit | MvC2 D3D SetVertexShader (0x288130) and its call tree as one host routine (B1; default off: first cut +4 %) |

## Run keys (Wii U app): `key=value` words on a battery `run=` line

| name | area | what it does |
|---|---|---|
| `presses` | bench | scripted pad input file in the content folder (presses.txt format) |
| `hash` | bench | checkpoint vblanks (comma list) whose display hashes the RESULT line reports |
| `reportat` | bench | vblank of the test report (default 361) |
| `binkcore` | video | binkcore=0/1/2: the native Bink decoder thread's core (default 2) |
| `binkdump` | video | binkdump=<frame>,...: debug, native Bink frames written as sd:/wiiu/olive/binkdump-<frame>.ppm |
| `copymode` | common | copymode=1: dcbz + lfd / stfd lines (default), 2: dcbz + lwz / stw lines |
| `benchat` | bench | benchat=<vblanks>: when the harness starts after the run begins (default 120) |
| `benchcap` | bench | blockbench: capture steps of 2 M guest instructions at most (default 300) |
| `blockalign` | jit | compiled block starts aligned to this many bytes (4 / 16 / 32 / 64 / 128; default 64: the L2 line) |
| `blockmax` | jit | guest instructions per compiled block at most (8..256; default 64) |
| `apiskip` | jit | T3a, NOT hash-exact (frame comparison): repeated D3D state calls return at entry; the bits are the title profile's API skips (src/titles/<title>/README.md lists them; T3b / T3c bits are ceiling checks, TIMING ONLY: draws go missing); default: the profile's api_skip_default; apiskip=0 = the strict exact build |
| `benchvar` | bench | benchvar=<names>: harness variants (base, nox87runs; default base) |
| `nativeoff` | jit | nativeoff=<names>: natives off by name, comma list (the NATIVE line's names; N0 per-native A/B) |
| `sampleat` | bench | vblank at which the samplers start |
| `game` | bench | game=<folder>: this run's game from sd:/wiiu/olive/<folder>/cdrom0 (one kit, several games) |
| `state` | bench | state=<file>: load that save state from the game folder (with marker loadstate; e.g. a hotkey capture save-<vblank>.xst) |
| `gsample` | bench | gsample=parser: the GPU-side sampler on the parser thread (push-buffer parsing) instead of the GX2 thread |
| `parkat` | bench | vblank at which a foreground release / acquire is simulated (park test) |
| `pipevb` | video | pipeline: how many vblanks guest time may run past an unfinished frame |

## Environment variables (host tools, PC / PPC tests)

| name | area | what it does |
|---|---|---|
| `OLIVE_JIT` | host | olive_run: use the JIT (PowerPC hosts, e.g. qemu-ppc) |
| `OLIVE_GPU_THREAD` | host | olive_run: the threaded GPU layout |
| `OLIVE_APU_NOCAP` | host | olive_run: voice jobs read sample memory at render time (marker noapucapture on the Wii U) |
| `OLIVE_APU_LAG` | host | olive_run: N = render each APU frame's voice jobs N frames after the walk (the core-0 render thread's lag, deterministic; 0 = same samples as inline) |
| `OLIVE_NULLHW` | host | olive_run: a null hardware renderer (GPU front end without drawing) |
| `OLIVE_IOSTAT` | host | olive_run: every N vblanks the guest instructions executed and the file calls (IOSTAT lines) |
| `OLIVE_ASYNCREAD` | host | olive_run: asynchronous disc reads (marker asyncread) without a worker: same guest-visible timing |
| `OLIVE_XBE_REMAP` | core | force (1) or forbid (0) the XBE remap |
| `OLIVE_MXCSR` | cpu | initial MXCSR (tests) |
| `OLIVE_WATCH` | host | olive_run: watch a guest address range |
| `OLIVE_PCM_HASH` | audio | AC97 PCM hash limit (samples) |
| `OLIVE_GATE_BUDGET` | tests | gate runner: instruction budget scale |
| `OLIVE_GATE_SHOTS` | tests | gate runner: directory for checkpoint screenshots |
| `OLIVE_FUZZ_DUMP` | tests | JIT fuzz: dump the failing block |
| `OLIVE_FUZZ_ONLY` | tests | JIT fuzz: only this form |
| `OLIVE_FUZZ_X87` | tests | JIT fuzz: x87 blocks |
| `OLIVE_FUZZ_IDIOM` | tests | JIT fuzz (with X87): the x87 compare idiom (compare, FNSTSW AX, TEST AH / SAHF, jcc over an arm or setcc) |
| `OLIVE_FUZZ_MIX` | tests | JIT fuzz (with X87): integer forms block runs hold mixed in |
| `OLIVE_FUZZ_X87LIVE` | tests | JIT fuzz (with X87): readers of the x87 stack outside runs (FNSAVE / FXSAVE / MMX / fallbacks) between runs |
| `OLIVE_FUZZ_COND16` | tests | JIT fuzz (integer): 16 / 8-bit compares, subs, logic, inc / dec and setcc / cmov (inline conditions) |
| `OLIVE_FUZZ_MMX` | tests | JIT fuzz (integer): MMX forms with lane edge values and shift counts (Compiler::mmx_ext) |
| `OLIVE_FUZZ_FLAGS` | tests | JIT fuzz (integer): flag producer -> plain store -> consumer chains (G6) |
| `OLIVE_FUZZ_STRING` | tests | JIT fuzz (integer): short rep / single movs / stos picks, overlaps and DF set (S1 inline path) |
| `OLIVE_DUMP_FASTMEM` | tests | tests/ppc jit_dump: compile with a fastmem window and code protection (the console's code shape; review 12 bet A) |
| `OLIVE_FUZZ_LEAN` | tests | JIT fuzz (with X87): m32 / integer loads, arithmetic and stores through a few bases (lean x87 paths) |
| `OLIVE_FUZZ_FASTMEM` | tests | JIT fuzz: the JIT through a fastmem window (memfd under qemu-ppc, SIGSEGV as the DSI handler) |
| `OLIVE_FUZZ_VIEWS` | tests | JIT fuzz: the fastmem window with the H1 window views (a remapped range, the mirror as the physical view) |
| `OLIVE_FUZZ_EDGE` | tests | JIT fuzz (with X87): floats and x87 registers at the range edges (denormal, tiny, huge, inexact) |
| `OLIVE_FUZZ_COVER` | tests | JIT fuzz (with X87): compares, fnstsw ax, sahf, fild / fist(p) biased in |
| `OLIVE_JIT_CODE_KB` | jit | code area size in KB (forces flushes when small) |
| `OLIVE_JIT_DUMP` | jit | dump generated code |
| `OLIVE_JIT_MAXBLOCK` | jit | maximum guest instructions per block |
| `OLIVE_JIT_NOX87RUNS` | jit | x87 runs off (tests the C fast path alone) |
| `OLIVE_JIT_PROFILE` | jit | block execution counts (host tools) |
| `OLIVE_JIT_STATS` | jit | print JIT statistics at exit (host tools) |
| `OLIVE_JIT_TRACE_OP` | jit | trace one opcode's compilation |
| `OLIVE_JIT_X87INL` | jit | inline x87 forms mask outside runs (1 fld m32, 2 m64, 4 reg moves, 8 arith; default 15; tests) |
| `OLIVE_JIT_X87RUN_MIN` | jit | minimum x87 run length (1: every x87 instruction a run; tests) |
| `OLIVE_JIT_CMPFOLLOW` | jit | H1: 1 probe each compare-idiom jcc (default), 2 always follow its taken side, 3 always its fall-through (tests) |
| `OLIVE_JIT_FOLLOWALL` | jit | 1 (tests, with OLIVE_JIT_CMPFOLLOW 2 / 3): follow every jcc, not only the compare idiom's |
| `OLIVE_JIT_CMPPROBE` | jit | H1: probed executions of a compare-idiom jcc before its direction is decided (default 32; tests: 1) |
| `OLIVE_PROFILE` | host | olive_run: profile counters |
| `OLIVE_PROFILE_STEP` | host | olive_run: guest instructions between OLIVE_PROFILE samples (default 1000000) |
| `OLIVE_PROFILE_TOP` | host | olive_run: addresses OLIVE_PROFILE lists (default 20) |
| `OLIVE_METHODHIST` | video | per-method counters (host tools) |
| `OLIVE_MODESTAT` | video | render mode statistics |
| `OLIVE_TEXSTAT` | video | texture statistics |
| `OLIVE_VTXPROF` | video | vertex stage profile |
| `OLIVE_TRACE_ALLOC` | core | trace memory allocations |
| `OLIVE_TRACE_APU` | audio | trace APU methods |
| `OLIVE_TRACE_APUMIX` | audio | trace the APU mix per voice |
| `OLIVE_TRACE_DELAY` | core | trace KeDelayExecutionThread |
| `OLIVE_TRACE_FLIP` | video | trace flip methods |
| `OLIVE_TRACE_FN` | host | olive_run: trace calls into a guest function |
| `OLIVE_TRACE_IO` | core | trace file I/O |
| `OLIVE_TRACE_KCALL` | core | trace kernel calls |
| `OLIVE_TRACE_KCALL_STACK` | core | with OLIVE_TRACE_KCALL: the EBP frame chain of each kernel call |
| `OLIVE_TRACE_OVERLAY` | video | log the video overlay (PVIDEO) registers at each host screenshot |
| `OLIVE_TRACE_NV2A` | video | trace NV2A register accesses |
| `OLIVE_TRACE_PGRAPH` | video | trace PGRAPH methods |
| `OLIVE_TRACE_RANGE` | core | trace accesses to a guest range |
| `OLIVE_TRACE_USB` | core | trace USB / pad traffic |
| `OLIVE_TRACE_VBLANK` | video | trace vertical blanks |
