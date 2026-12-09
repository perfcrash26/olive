# olive settings

Generated from `src/common/settings.inc` by `tools/check-settings.sh --doc`; edit the table, not this file.

## Content markers (Wii U app): a file of this name in the kit's content folder, or a word on a battery `run=` line

| name | area | what it does |
|---|---|---|
| `gx2` | video | GX2 renderer (else the software renderer) |
| `loadstate` | app | start from the save state sd:/wiiu/olive/state.xst (or the title folder's) |
| `play` | app | keep running after the test report (quit with HOME); spin skip on, audio asynchronous |
| `spinskip` | core | busy waits skip guest time to the next event (on with play) |
| `interp` | cpu | the interpreter instead of the JIT |
| `nogputhread` | app | the one-core layout: GPU and present on the emulator thread (no GPU thread) |
| `nocfruntime` | jit | CF of a flag record whose kind is known only at run time (adc / sbb / inc / dec at block starts) through the materializer instead of inline (A/B) |
| `nomulflags` | jit | mul / imul materialize the previous flags before setting CF / OF (A/B; they are dead: SF / ZF / AF / PF are undefined after a multiply) |
| `nodiv64` | jit | div / idiv with a 64-bit dividend through the interpreter instead of the h_div64 helper (A/B) |
| `nommiopatch` | jit | fastmem sites that keep faulting (device registers) stay on the DSI fault path instead of being patched to their slow stub (A/B) |
| `nokcallfast` | kernel | every kernel call leaves the JIT (the fault path) instead of the state-only ones running in its dispatcher (A/B) |
| `nocsdonate` | kernel | a thread retrying a contended critical section does not run the section's owner first (A/B) |
| `nofmviews` | core | a remapped XBE image (Halo) uses the exclude window's checked path instead of fastmem window views (H1 A/B) |
| `xberemap` | core | test: put the XBE image on other pages for any title (Halo does it by default) |
| `nomethodsamp` | video | every pusher method call timed for the PUSH line (D5b A/B: else 1 in 16, scaled) |
| `noctxcache` | video | PGRAPH context-switch registers copied on every method (D5b A/B) |
| `noplainrun` | video | plain state methods through pull / pgraph_method / kelvin_method one by one (D5b A/B) |
| `fbtime` | jit | E0: time each x87 form in the interpreter fallback and the C x87 helper (FBX87 lines; instrumentation) |
| `nobyteunary` | jit | E1 A/B: not / neg r/m8 through the interpreter (default: compiled) |
| `nofastsqrt` | jit | E2 A/B: the C x87 path computes fsqrt with softfloat (default: frsqrte + Newton + exact residual, the same bits) |
| `frametl` | bench | T2: per-vblank timeline of the three cores (FTL lines: core 1 instructions / run / drain, parser pusher / trap, submitter draw) |
| `gthreads` | bench | T1: per guest thread instructions, core-1 run time and kernel calls by ordinal (GTHREAD lines) |
| `d3dwatch` | bench | T3b: at the entries in the content file d3dwatch.txt, count calls whose arguments repeat the previous call (D3DW lines) |
| `pstate` | bench | option 2 sizing: count GPU state writes that restate the register value, by method (PSTATE lines) |
| `d3dtrace` | bench | T3b step 1: log every call into the entries in d3dtrace.txt for 2 vblanks (D3DT lines) |
| `nommxstore` | jit | E1 A/B: MMX 8-byte stores that miss the fast path (watched pages) go through the interpreter (default: the store helper) |
| `noalignblocks` | jit | compiled blocks packed at 4-byte alignment (default: each block starts on a 64-byte boundary; kits HF1 + K1: MvC2 -3.9 %, Halo -2.1 %) |
| `nodxtfast` | video | DXT1 / 3 / 5 textures decoded per texel through tex_texel (the old float path; default: a block at a time, same bytes) |
| `noxformrun` | video | program / constant runs word by word with dirty marks for unchanged words (D5b A/B) |
| `nomarkchanged` | video | every Kelvin register store marked for the split's state scan, also when it equals the value last sent (P3 A/B) |
| `nokelvinrun` | video | Kelvin methods outside the plain / xform / element runs through pull / pgraph_method / kelvin_method word by word (P1 A/B) |
| `noapuloopfast` | audio | looping voices whose frame crosses the loop point take voice_advance's slow per-sample walk (K1 A/B: else the fast walk wraps) |
| `noapufast2` | audio | voice_advance writes the per-sample indices of every frame on core 1 (E1 A/B: else plain frames leave them to voice_render) |
| `novoicefast` | audio | voice_advance / voice_envelope read the voice block through apu_rd32 per field, exp2 every frame (G4 A/B) |
| `noac97sta` | audio | AC97 GLOB_STA without the channel interrupt bits (DSOUND's ISR never acknowledges: an interrupt every scheduler loop; A/B) |
| `nowaitfast` | core | every wait ends the slice, also one satisfied at the call (the old scheduling; A/B) |
| `binknative` | video | native Bink video: FFmpeg's bink decoder on a host thread replaces Halo's ExpandBink and 32-bit copy (off by default: video frames and hashes change; needs a build with FFmpeg) |
| `binkcheck` | video | diagnostics for binknative: the guest still decodes and converts; the decoder's YUV planes and pixels are compared with the guest's (BINKCHECK lines) |
| `nofastcopy` | common | plain memcpy / memmove instead of the dcbz line copies (F2 A/B) |
| `noflipoverlap` | video | FLIP_STALL stalls the pusher until the guest flips (O2b off: the old serial frame) |
| `noflipstall` | video | experiment: FLIP_STALL never stalls the pusher (O2a: Halo overlap ceiling; not exact) |
| `noinlinefast` | video | inline vertex arrays with the layout found again on every word (O6 A/B) |
| `nodirtyfast` | video | the split's dirty-state scan with libgcc popcount and every word visited (D5b A/B) |
| `gceilnodraw` | video | experiment: the submitter skips every GX2 draw (G ceiling: timing only, frames wrong; not a default) |
| `gceilnowait` | video | experiment: GX2 syncs do not wait for the GPU (1 in 8 does; G ceiling: timing only, frames wrong; not a default) |
| `gceilnotex` | video | experiment: GX2 draws reuse each stage's first texture, no texture lookups or decodes (G ceiling: timing only, frames wrong; not a default) |
| `texprof` | bench | M1 data: per-texture counters on the submitter (TEXUNW / TEX1E / TEXI8 / TEXI8F lines; instrumentation, one kit run) |
| `vtxprof` | bench | M2 data: direct-array ranges, constant blocks and program records on the submitter (VBREUSE / VBKIND / VBDYN / VSCONST / VPROG lines; instrumentation) |
| `texceil8` | video | M1 ceiling, TIMING ONLY (frames wrong): an I8 texture that misses the cache reuses its first decoded copy (no I8 re-decode; not a default) |
| `vbceil` | video | M2 ceiling, TIMING ONLY (frames wrong): every direct vertex range is cached and a cached copy always reused (not a default) |
| `nosyncnoflush` | video | A/B: flush every render target from the CPU cache before its write-back, also when the RAM watch saw no CPU write (default: skip those) |
| `nopresentonce` | video | A/B: the GamePad present flushes the frame from the CPU cache again (default: it reuses the TV present's flush) |
| `trapprof` | bench | B3 data: per signal trap the submitter backlog and the parser wait (histogram), the submitter work by record type meanwhile (TRAPPROF line; instrumentation) |
| `x87flow` | bench | H-A data: x87 run start / commit sites and the edges between them (X87EDGE / X87TRACE / X87SPILL lines; instrumentation) |
| `x87ceil` | jit | H-A ceiling, TIMING ONLY, not exact (frames wrong): run commits before a static block exit keep only doubles, TOP and tags; the next run's entry takes them unchecked (not a default) |
| `nostretch` | audio | audio out: no time stretcher (a game below full speed plays with gaps of silence; default: slower, same pitch) |
| `audiowide` | audio | audio out: playback ratio range 0.90 .. 1.03 instead of 0.97 .. 1.01 (slow games: lower pitch instead of gaps) |
| `nopacerebase` | audio | pacing: catch up after any stall by running above real time (default: more than 1 s behind is forgiven) |
| `nodisccache` | core | file I/O: every disc path lookup goes to the SD card (default: the read-only disc's stat results and folder listings are cached) |
| `asyncread` | core | file I/O: disc reads that need the SD card run on a core-2 worker and complete for the guest later (drive model 1 ms + 16 MB/s; the guest keeps running). Changes guest timing (not a default) |
| `audiodump` | audio | debug: write the AC97 and APU output (48 kHz stereo s16) to audio-ac97.raw / audio-apu.raw in the save folder |
| `nogx2cache` | video | GX2 draws: every state setter and the context state each draw, two map lookups per texture, palettes hashed every draw, inputs packed bit by bit (G3 / G5 off) |
| `nortclean` | video | GX2: a linear render target written back and unchanged since is hashed / decoded as a texture again instead of bound directly (A/B) |
| `trapnowait` | video | experiment: MvC2 signal-only traps (5, command 1) do not wait for the submitter (D1 ceiling; not a default) |
| `nofastmem` | jit | fastmem off: the checked memory path |
| `nogpusplit` | video | GPU split off: one GPU thread parses and submits |
| `noapucapture` | audio | A/B: the core-0 APU render reads sample memory when it runs, not the bytes copied when the voice walk ran (default: copied) |
| `noapucore0` | audio | APU render on the emulator thread instead of a core-0 thread |
| `nonative` | jit | native routines off (recognized guest routines run as guest code) |
| `noxgnative` | jit | the XGRAPHICS swizzle loop natives off (G7 A/B) |
| `nocodeprotect` | jit | W5: JIT code granules stay writable and fastmem stores keep the page check (A/B) |
| `trapgranule` | jit | W5 measurement: generated stores check whole 128 KB granules (SLOWMEM false traps) |
| `nativecheck` | jit | diagnostics: each native's first 12 calls compared with the interpreter (NATCHECK lines; slow, Cemu) |
| `nomvviewport` | jit | the MvC2 viewport native off (bisect) |
| `nomvattr` | jit | the MvC2 vertex-attribute loop natives off (bisect) |
| `nomvxform` | jit | the MvC2 matrix x vec4 transform native off (bisect) |
| `nomvftol` | jit | the MvC2 _ftol native off (bisect) |
| `nomvrot3` | jit | the MvC2 3x3 rotation multiply native off (bisect) |
| `mvnative` | jit | MvC2 natives batch 2 on (off by default: +3 % slower on the console, _ftol diverges) |
| `nohalonative` | jit | Halo natives batch (search loop, SetRenderState) run as guest code (A/B) |
| `halosetrs` | jit | Halo SetRenderState (0x1820f0) and vertex copy (0x53ed0) natives on (default off since kit ST2b: -2.9 % / -1.0 % without them) |
| `noxgcopy` | jit | Halo's D3D 64-byte movq / movntq copy loop runs as guest code (N6 A/B) |
| `nocrtnative` | jit | the MSVC C runtime natives (Halo floor 0x19e7b) run as guest code (A/B) |
| `nommxjit` | jit | MMX integer forms (movd, padd / psub, shifts, logic, unpack bytes, multiplies) through the interpreter (Bink A/B) |
| `nonativedcbz` | jit | the swizzle natives store without dcbz on whole destination lines (M1 A/B) |
| `nox87inlinerun` | jit | x87 run entry / commit through the C helpers (C1.1 A/B) |
| `nolookup2` | jit | the JIT's direct block-lookup table indexed over 4096 entries (E1 A/B: else 16384) |
| `x87fdpdrop` | jit | MEASUREMENT ONLY, not exact: block x87 runs skip the per-access FPU data-pointer store (E1: prices the exact rebuild-at-bail) |
| `x87noerr` | jit | MEASUREMENT ONLY, not exact: lean x87 runs skip the rounding-error terms of add / sub / mul (PE and C1 wrong; prices cheaper exact-x87 schemes) |
| `x87live` | jit | x87 runs keep a live copy of the values they wrote between runs (IR4 slice 1a; off by default, A/B) |
| `nocondinline` | jit | 16-bit flag records and PF (jp / jnp) through h_cond, as before (A/B) |
| `nostoreflag` | jit | plain stores flush a pending flag record (as before G6; A/B) |
| `noinvalmove` | jit | a store's code-overwrite test as a branch after the instruction (as before G6; A/B) |
| `nox87leanfm` | jit | lean block runs without fastmem accesses (the shared range checks instead; console A/B) |
| `nox87lean` | jit | block runs with every per-op guard, PE / C1 sum and address check (the lean x87 A/B) |
| `nox87cover` | jit | block runs without compares, FNSTSW AX, FILD / FIST(P) (the x87 coverage batch A/B) |
| `nox87div` | jit | B4 A/B: x87 runs without fdiv / fdivr / fsqrt (they end the run and go through the C helper) |
| `nox87block` | jit | x87 runs stop at integer instructions (J stage 1 A/B: the plain runs) |
| `nocmpfollow` | jit | H1 A/B: blocks end at the x87 compare idiom's jcc (no probed superblock through it) and block x87 runs stop at followed jumps |
| `nocoldinline` | jit | slow paths go straight to the C helper (no inline mirror / HLE window) |
| `nopushrm` | jit | push r/m32 through the interpreter |
| `nostringdf` | jit | single movs / stos with DF set through the interpreter |
| `setvs` | jit | MvC2 D3D SetVertexShader (0x288130) and its call tree as one host routine (B1; default off: first cut +4 %) |
| `setvspf` | jit | with setvs: the routine prefetches its push-buffer, device and global lines at entry (SV4 memory-latency test) |
| `cacheprobe` | bench | C1 cache study: probe how much of core 1's caches survives 20 k / 200 k / 2 M guest instructions (CPROBE lines; with jitprof the code those ran) |
| `ledger` | bench | I1 core 1 time ledger: every timebase tick of the emulator thread charged to a category (LEDGER lines, ms a report interval) |
| `frames` | bench | I9 per guest frame times on the emulator thread (FRAMES lines: histogram, slowest frame; with ledger its split) |
| `blockbench` | bench | I5 isolation harness: capture the blocks in content bench.txt, replay each alone warm / cold per variant (BENCHB lines), then end the run |
| `noshortstr` | jit | rep movs / stos of 1..256 bytes through the string helper (S1 A/B: else an inline element loop) |
| `cardlog` | bench | write the whole UDP log to the card (battery-<id>-<run>-log.txt) |
| `sampler` | bench | 1 kHz PC samplers on the emulator and GPU threads; per-opcode breakdown |
| `coreutil` | bench | per-core load spinners and GPU busy time (UTIL line) |
| `forms` | jit | per-call statistics: x87 / fallback forms, fast_string refusals, slow-path causes |
| `jitprof` | jit | block execution counts; the hottest blocks and MEMFORMS after the test frame |
| `methodhist` | video | per-method counters (METHODS line) |
| `presentdebug` | video | present path diagnostics |
| `gx2red` | video | debug: clear GX2 targets to red |
| `notexinplace` | video | GX2 texture cache: a rewritten texture adds a new decoded copy (LRU eviction at the budget) instead of replacing its identity's oldest of 4 versions in place with a pooled buffer (A/B) |
| `notexmemo` | video | GX2: texture stages always look their texture up (no per-stage memo; T5 A/B) |
| `noshadercache` | video | GX2: no compiled-shader cache file (olive-shaders.bin in the game folder): every pair compiles (W13 A/B) |
| `nosmallcblk` | video | GX2: translated vertex programs always get the full 195-vec4 constant block (T4 A/B) |
| `nortswz` | video | GX2: swizzled render targets read as textures through a sync, not bound directly (B2d A/B) |
| `nodrawreuse` | video | GX2 draws: full constant-block compares and the program hash every draw (B2a A/B) |
| `apusync` | audio | APU render in step with the emulator (exact audio hash; default outside batteries / play) |
| `apuasync` | audio | APU render asynchronous even outside batteries / play |
| `pipeline` | video | pipelined frames: one frame in flight with game-side frame dropping |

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
| `apiskip` | jit | T3a, NOT hash-exact (frame comparison): repeated D3D state calls return at entry; bits 1 Halo SetRenderState, 2 Halo texture stage, 4 MvC2 SetVertexShader, 256 MvC2 0x287ee0 when its inputs repeat (the title profile gives the default: MvC2 260, Halo 0; apiskip=0 = the strict exact build); T3b ceiling check, TIMING ONLY (draws go missing): 8 MvC2 Draw A, 16 Draw B, 32 0x287ee0, 64 SetVertexShader always; T3c ceiling, TIMING ONLY: 128 Halo DrawIndexedVertices 0x1842d0 always |
| `x87runmin` | jit | E3 A/B: the shortest x87 run compiled as a run (1..8; default 3, block runs min(it, 2)); 1 = single x87 instructions inline instead of the C helper |
| `benchvar` | bench | benchvar=<names>: harness variants (base, nox87block, nox87runs, nox87lean; default base) |
| `nativeoff` | jit | nativeoff=<names>: natives off by name, comma list (the NATIVE line's names; N0 per-native A/B) |
| `x87inl` | jit | inline x87 forms mask outside runs (1 fld m32, 2 m64, 4 reg moves, 8 arith; default 15) |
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
| `OLIVE_AC97STA` | host | 0: AC97 GLOB_STA without the channel interrupt bits (host A/B of marker noac97sta; tools/gate.sh passes it) |
| `OLIVE_WAITFAST` | host | 0: every wait ends the slice (host A/B of marker nowaitfast; tools/gate.sh passes it) |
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
| `OLIVE_JIT_NOCONDREC` | jit | jcc / setcc on earlier blocks' flags through h_cond |
| `OLIVE_JIT_NOOVERRUN` | jit | slices end exactly (the interpreter steps to the end) |
| `OLIVE_JIT_NOREDIRECT` | jit | no branch-free XBE window redirect |
| `OLIVE_JIT_NOX87RUNS` | jit | x87 runs off (tests the C fast path alone) |
| `OLIVE_JIT_PROFILE` | jit | block execution counts (host tools) |
| `OLIVE_JIT_STATS` | jit | print JIT statistics at exit (host tools) |
| `OLIVE_JIT_TRACE_OP` | jit | trace one opcode's compilation |
| `OLIVE_JIT_X87INL` | jit | inline x87 forms mask (as the run key x87inl) |
| `OLIVE_JIT_X87RUN_MIN` | jit | minimum x87 run length (1: every x87 instruction a run; tests) |
| `OLIVE_JIT_X87RUNC` | jit | x87 run entry / commit through the C helpers (as the marker nox87inlinerun) |
| `OLIVE_JIT_X87LIVE` | jit | 1: the x87 live copy between runs (as the marker x87live; tests) |
| `OLIVE_JIT_X87CHECK` | jit | 1: runs also write F80 values; each sync compares them with the live copy (debug) |
| `OLIVE_JIT_CONDINLINE` | jit | 0: 16-bit records / PF through h_cond (as the marker nocondinline) |
| `OLIVE_JIT_STOREFLAG` | jit | 0: plain stores flush a pending flag record (as the marker nostoreflag) |
| `OLIVE_JIT_INVALMOVE` | jit | 0: the code-overwrite test after the instruction (as the marker noinvalmove) |
| `OLIVE_JIT_X87LEANFM` | jit | 0: lean block runs without fastmem accesses (as the marker nox87leanfm) |
| `OLIVE_JIT_X87LEAN` | jit | 0: block runs without the lean x87 code (as the marker nox87lean) |
| `OLIVE_JIT_X87COVER` | jit | 0: block runs without compares / FNSTSW / FILD / FIST (as the marker nox87cover) |
| `OLIVE_JIT_X87DIV` | jit | 0: x87 runs without fdiv / fdivr / fsqrt (as the marker nox87div) |
| `OLIVE_JIT_X87BLOCK` | jit | 0: x87 runs stop at integer instructions (as the marker nox87block) |
| `OLIVE_JIT_CMPFOLLOW` | jit | H1: 0 off (as the marker nocmpfollow), 1 probe each compare-idiom jcc (default), 2 always follow its taken side, 3 always its fall-through (tests) |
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
