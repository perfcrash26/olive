# olive: benches

Speed is measured on the console only. Cemu runs code-area code at a different relative speed. Each measurement
is a battery kit: one app runs its runs in sequence and sends RESULT lines over UDP, and also writes them to
`sd:/wiiu/olive/<id>.res` (before 2026-12-07: `battery-<id>-results.txt`). A change counts only with an A/B in the same kit, at least twice each.
Frame dropping and other "low-quality tricks" (the `pipeline` marker) never count as speed.

## Workloads

| bench | what | measure |
|---|---|---|
| MvC2 | match from a save state, 900 vblanks, scripted presses | wall seconds, game fps; display hashes v361 / v900 must not change |
| MvC2 live fight (from 2026-12-08: in every MvC2 speed kit) | the same save, 4500 vblanks (75 s) driven by bench/mvc2/mash.txt (movement, jumps, attacks, specials, hypers, assists); template bench/mvc2/battery-template.cfg | game fps, LEDGER / TRAPPROF; v361 / v900 must not change (later hashes diverge run to run) |
| Halo | scripted route from a save state (menu, campaign load, opening cutscene) | wall seconds, route fps, heavy-cutscene fps; hash v4600 (v5600 varies run to run) |

## Results (console)

Live-fight baseline (kit mashmv1, 2026-12-08, apucap 94ed73e): mash 49.6 / 51.2 / 49.7 fps vs idle 58.6 fps from the
same save. Core 1 is saturated in both; the guest does more work per frame in a live fight (JIT code 13.1 vs 11.2
ms per frame, GPU wait +0.5 ms per frame).
Kit mvc2ab2 (2026-12-08, 706b461): the audio fixes (A1 sample copy, D1 output, D2 stretcher) cost 1.9 % in live
fights (48.9 / 48.6 vs 49.8 / 49.6 fps with noapucapture nostretch); the sampler put 17 % of core 1 in D3D's
push-buffer wait (0x2896c0): the GPU side (submitter, core 0) limits live fights.
**Kit mvc2tex1 (2026-12-08, f718554): texture cache in place: mash 57.6 / 57.6 fps (78.0 / 78.1 s) vs notexinplace
49.5 / 51.9 fps (90.4 / 86.3 s) = -11 % wall**, late windows 59.5-59.8 fps; idle 58.6; mash hashes identical
run to run to v4500 with the fix.
Kit mvc2ld1 (2026-12-09, 110812e): VERSUS -> fight load (10 s of guest time): no disc cache 12.67 / 12.70 s, disc
metadata cache (default) 11.93 / 11.93 s, + asyncread 11.39 / 11.40 s; boot 4300 vblanks 75.1 / 73.7 / 72.1 s.
**Exp5 kits (2026-12-09, d36b488): MvC2 mash 57.8 / 57.9 fps (77.8 / 77.6 s, late windows 59.7..60.0), idle 58.6;
Halo ship battery 41.78 / 41.78 s (Exp4 42.40 / 42.33), menu 60.42 s (Exp4 60.41); all Halo hashes = Exp4.**

| date | change | MvC2 | Halo |
|---|---|---|---|
| 2026-11-24 | review 2 baseline | 27.8 fps (46 %) | route 9.1 fps (30 %), heavy 7.4 fps (25 %) |
| 2026-11-24 | B1 GPU split (default) | 29.5 vs 33.0 s = -10.5 %, 30.4 fps | 328-332 vs 345-346 s = -4..5 % |
| 2026-11-24 | APU render on core 0 (default) | -2.3 % | ~0 |
| 2026-11-25 | A fastmem v1 (default) | -2.1 % | not used (XBE remap exclude window) |
| 2026-11-25 | cleanup P0 reference (all three defaults) | 28.58 / 28.54 s, 31.4-31.5 fps (52 %), v361 58e65575, v900 f182ff22 | 331.4 s, route 9.4 fps (31 %), heavy 7.6 fps (26 %), v4600 34ab9dc5 |
| 2026-11-26 | batch b1y: all on (C1.1, M1, B2a, D1 natives, swizzled GPU clears) | 28.27 / 28.25 s, 31.8 fps (53 %), -1.0 % vs P0 | 323.8 / 323.1 s, route 9.7 fps, heavy 7.9 fps (26 %), -2.6 % |
| 2026-11-26 | b1y A/B: C1.1 x87 run entry / exit inline (nox87inlinerun) | 0.5 % | 0.6 % |
| 2026-11-26 | b1y A/B: D1 natives incl. matmul4 (nonative) | 6.2 % (30.14 s off) | — |
| 2026-11-26 | b1y A/B: B2a draw reuse (nodrawreuse) | -0.3 % | 0 (the gain is the fetch key + parser index range, no switch) |
| 2026-11-26 | batch b3: all on (in-order CPU clears, render-to-texture binding, texture decode dcbz) | 27.16 / 27.27 s, 33.0 fps (55 %), -3.6..3.9 % vs b1y | 318.3 / 318.6 s, route 9.8 fps, heavy 8.1 fps, -1.6 % |
| 2026-11-26 | b3 A/B: render-to-texture binding (nortswz) | — | 1.0 % (321.9 / 321.7 s off) |
| 2026-11-26 | b3: MvC2 texture decode with dcbz (TEXFMT) | palette 258 -> 105 ms / 5 s, X8R8G8B8 116 -> 56 ms | — |
| 2026-11-26 | **Exp1** (tag exp1, 998a9fa): + R5G6B5 clears on the GPU copy | 27.28 / 27.20 s, 33.0 fps (55 %) | 313.0 / 313.3 s (-1.7 % vs b3), route 10.0 fps (33 %), heavy 8.5 fps (28 %); drains 1.4-1.6 -> 0.93-0.99 s / 5 s |
| 2026-11-29 | kit T: W13 persistent shader cache (aa88eae), warm vs cold (noshadercache) | 21.89 vs 22.12 s = -1.1 % | ship battery 59.59 vs 62.70 s = -5.0 % |
| 2026-11-29 | kit V: W14 matmul4 in registers (4f868a6) vs kit U | 21.52 vs 21.94 s = -2.0 %, 41.7 fps | — |
| 2026-11-30 | kit W: W5 code protection first cut (3ed106e) vs nocodeprotect | +0.5 % (21.62 vs 21.51 s): x87 / SSE stores faulted ~115 k / 5 s | +49 % (88.7 vs 59.6 s): no fastmem stores, every store faulted |
| 2026-11-30 | **kit X: W5 code protection (1fc09fb)** vs nocodeprotect x3 | **21.05 vs 21.54 s = -2.3 %, 42.7 fps (~71 %)**, 485 sites patched, 0 emulated | off by design (XBE window): 59.71 s |
| 2026-11-30 | kit Y: natives batch (169a0ba) vs nomvnative / nohalonative x2 | +3 % slower: 22.33 (diverged: v361 489c1d60) / 21.73 vs 21.07 / 21.08 s | **58.99 / 58.99 vs 59.44 / 59.55 s = -0.9 %**, hashes identical; menu 29.5 fps |
| 2026-11-30 | kit Z: each MvC2 native alone (a77a122) vs off 21.10 / 21.10 s | viewport +0.4 %, attribute loops +1.2 %, transform +0.3 %, _ftol +1.4 % (draws 278012 vs 277997), rotation -0.1 %, all +3.1 %: **MvC2 natives off by default** | — |
| 2026-12-01 | **kit H1: Halo fastmem window views (a94aab7)** vs nofmviews x2 | — | **51.13 / 51.24 vs 59.07 / 59.02 s = -13.3 %**, heavy part 14.3 vs 11.9 fps (~48 %); hashes identical; MEMFORMS checked 430 -> 0 (fast 333, hoisted 97) |
| 2026-12-01 | **kits MvC2 D / Halo D: ac97sta + waitfast default (ab66749)** vs noac97sta nowaitfast x2 | **20.48 / 20.43 vs 21.03 / 21.03 s = -2.7 %**; only ac97sta 20.51, only waitfast 21.05 | **49.81 / 49.68 vs 51.11 / 51.19 s = -2.7 %**; only ac97sta 49.84, only waitfast 51.08; menu identical |
| 2026-12-02 | kit MvC2 M: the video fixes on MvC2 (1476507): fast kernel calls, MMIO site patching, h_div64, mul flags | 20.44 / 20.43 s; off each: nokf 20.40, nomp 20.53, nodiv 20.42, nomf 20.46 (neutral, MMIO patching -0.4 %) | — |
| 2026-12-01/02 | video kits BinkFF k5-k11 (Halo intro, 15 s guest; native Bink on branch bink-ffmpeg): fast kernel calls 8d54322 -12 %, **MMIO site patching 6f04c97 -19 %**, h_div64 0c805d5 -2.5 %, mul flags 1476507 -2 %, **run-time CF def7164 -15 %** | MvC2: all neutral (kits M, C) | intro 56.0 -> 35.2 s (27 -> 42 % of real time), attract 17.3 -> 11.1 s (45 %) |
| 2026-12-02 | kits MvC2 P / Halo P (profile, review 10) then K1: parser P1a 2e697d7 (no profiling lookup / trace call per word) + **P1 kelvin runs 40de0c8** (kind table instead of the 4-call chain) | **19.85 s** (on / on2 19.84 / 19.86; nokelvinrun 20.38 / 20.39: -2.6 %; vs kit P 20.47: -3.0 %) | 49.54 s (nokelvinrun 49.44: neutral); menu 60.89 s |
| 2026-12-02 | kit K2: parser P1b (kind table inline) + **P3 mark only changed state** | **19.28 s** (on / on2 19.30 / 19.27; nomarkchanged 19.47: P3 -1.0 %; nokelvinrun 20.27: P1 + P1b -4.9 %); parser path total vs kit P 20.47: **-5.8 %** (~78.5 %) | 49.53 s (nomarkchanged 49.58: neutral); menu 60.90 s |
| 2026-12-02 | kit N0: existing integer D3D natives vs their guest code (run key nativeoff) | on 19.32 / 19.33 s; SVSC4 off 19.29 / 19.28, transpose off 19.29 / 19.25, both off 19.33: **no gain** (short D3D natives: NO-GO, olive-dead-ends N0) | — |
| 2026-12-02 | kit E1: audio tick fast path (noapufast2) + 16 K block lookup (nolookup2) + palette key; x87fdpdrop measured | **19.16 s** (on / on2 19.18 / 19.13; noapufast2 19.27: -0.6 %; nolookup2 19.32: -0.8 %; x87fdpdrop 19.09: -0.4 %, below the 0.5 % bar, exact rebuild not built) | **49.05 s** (noapufast2 49.30: -0.5 %; nolookup2 49.60: -1.1 %; x87fdpdrop 48.77: -0.6 %, one run); menu 60.90 s |
| 2026-12-02 | kit S1: short rep movs / stos inline (8baa72a, marker noshortstr) | 18.93 s **with coreutil on in every run** (stale marker file in the content dir; on 18.90 / 18.94 / 18.94; noshortstr 19.29 / 19.32 / 19.29: **-1.9 %**, the A/B holds; absolute times not comparable, see Exp3) | 49.15 s (noshortstr 49.05 / 49.10: neutral); menu 60.89 s |
| 2026-12-02 | **Exp3** (tag exp3, kits built from e242708): parser path P1 / P1b / P3, E1 audio tick + 16 K lookup, palette key, S1 short strings | **18.72 s** (on / on2 18.71 / 18.72; ~81 %; coreutil run 18.96: the meter costs ~1.3 %). UTIL core0 ~65 / core1 ~89 / core2 ~42 %, GPU ~29 % | **49.09 s** (49.03 / 49.15; coreutil 49.57). UTIL core0 ~37 / core1 ~99 / core2 ~25 %, GPU ~14 %; menu 60.89 s |
| 2026-12-02 | kit SV1: B1 first cut, SetVertexShader 0x288130 + call tree as one host routine (672b8f7, marker nosetvs) | on 19.54 / 19.49 / 19.46 s vs nosetvs 18.77 / 18.75 / 18.74: **+4.0 % (slower)**; ~2 % of calls hand back early | 49.09 / 49.19 s (routine never matches: other XDK); menu 60.89 s |
| 2026-12-02 | kit SVS1: core 1 sampler, routine on / off | wall 23.39 vs 22.69 s; excluding the 0103d2f0 sampler glitch: generated code -1.75 s, our C +2.63 s (the routine costs ~1.5x the JIT code it replaces; its memory-access helpers st / push / ld / pop + memcpy ~70 % of its listed samples, x87 ops ~15 %) | — |
| 2026-12-02 | kits SV2 / SV3 / SV4: B1 lean pass (ea93482), timebase split (16bbab6), per-callee timing + prefetch test (2f37f20) | SV2 on 19.59 vs off 18.79 s (+4.2 %, the lean pass changed nothing); SV3: the routine ~11.6 us a call, ~35 cycles a guest instruction (body 95 %, setup / x87 sync / entry small); SV4: prefetching its lines at entry cuts the body 12 % but the 34 serial dcbt cost more (on 19.54, prefetch 19.67, off 18.80): **memory-latency bound** | — |
| 2026-12-06 | kit t287k: API skip INPUTS_SAME for MvC2 0x287ee0 (inputs repeat on 99.9 % of calls), then default (apiskip 4 -> 260) | base 16.14 / 16.06 s vs skip 15.11 / 15.15 s = **-6.1 %** (~59.5 fps, the 60 fps cap is 15.05 s); skip-always ceiling 15.09 s; every hash identical | — |
| 2026-12-06 | kit t287d: 0x287ee0 input skip as the default (apiskip 260) | 15.20 / 15.08 s vs strict (apiskip 4) 16.01 s (-5.5..5.8 %), hashes identical | — |
| 2026-12-06 | kits rcf1 / rcf2: x87 runs of rounding-independent forms enter with any RC / PC (8440351); x87live A/B | — | glitch state (save-7787) 71.5 -> 60.9 / 60.6 s (-15 %), ship 42.01 s; x87live +1.9 % (stays off) |
| 2026-12-06 | kit flr1: MSVC floor native (3029299) | — | glitch state 55.44 / 54.98 vs off 60.93 / 60.81 s (-9.4 %), ship 41.66 s |
| 2026-12-06 | kits haloagh1 / halomrg1 / mvc2fgt3: H1 x87 compare-idiom superblocks (c9a9d3d); H2 normalize native dropped | fights: neutral (15.41-15.50 s on and off) | glitch state 53.37 / 53.34 vs off 55.61 s (-4.0 %); ship 40.99 s; H2 was +0.9 % slower |
| 2026-12-06 | kit mvc2agmk: agent-m push-word skips (bits 1024 / 2048; parked) | fights -0.5 / -0.9 %, every hash identical | — |
| 2026-12-06 | kit mvc2ins1: ceilings texceil8 / vbceil (timing only) | texceil8 -1.2 / -1.5 %, vbceil 0 / -0.2 % (vertex copies off the critical path) | — |
| 2026-12-06 | kit mvc2prf1 frametl: per-vblank timeline in fights | median core-1 run 12.0 ms; 6.7 % of vblanks > 20 ms (26.6 ms: core-1 run and submitter draw both up): heavy frames hold the average | — |
| 2026-12-08 | kit mvc2rtb1: clean linear render target bound directly (rtclean) | fights on 15.23 / 15.24 / 15.21 / 15.20 vs off 15.40 / 15.41 / 15.35 / 15.38 s (-1.0..1.1 %, ~59.0 fps), hashes identical | — |
| 2026-12-08 | kit halosqr1: fdiv / fsqrt as x87 run forms (x87div) | — | glitch state on 50.63 / 50.58 vs off 53.44 / 53.37 s (-5.3 %); ship 40.17 s (-2.0 %); hashes identical |
| 2026-12-08 | kit mvc2smp1: sampler in fights | D3D 256 vs game 317 permille of samples; hottest block 0x2896c0 (4.7 %) = D3D's wait for push-buffer space (guest spin behind the parser) | — |
| 2026-12-08 | kit mvc2trp1: trapprof (B3) | marker costs nothing (15.23 / 15.21 vs 15.21 / 15.21 s); per 5 s 384-456 traps all with submitter backlog (avg 30-34 records), waits ~0.85-1.1 s mostly 2-4 ms; submitter meanwhile: present / vblank records 200-340 ms, program records 150-185 ms, GPU waits 72-114 ms | — |
| 2026-12-08 | kit mvc2prs1: PRS1 (GamePad present reuses the TV flush) + SNF1 (no flush before an unwritten target's write-back) | f4 both 15.131 / 15.125 vs none 15.213 / 15.204 s (-0.5 %, 59.4 fps), each alone 15.197 / 15.191; f3 15.207 / 15.220 vs 15.214 / 15.226 (~0); hashes identical | — |

Why fastmem was small: per 1000 guest instructions MvC2 makes 305 checked and 127 hoisted accesses. Fastmem saves
about 2 PPC instructions per checked access, about 0.6 per guest instruction (~28 cycles each), so about 2 %. Lesson:
estimate from measured counts before building.

Why C1.1 was small: the run entry / exit helpers were ~4 % of core 1 in the sampler, but the inline code that
replaces them does nearly the same work; only the call overhead goes. Lesson: a sampled helper's share is not its
removable share.

Why W5 needed a second kit: protection only pays when no store faults in the steady state. The first cut patched
only the bare fastmem stores; the checked x87 / SSE / MMX forms still wrote through the window and faulted (DSI ~1 us
each). Lesson: count faults per form in the first console run (SLOWMEM: patched / emulated / failed) and move every
checked store onto the heap mapping (one addis) before measuring speed.

Why the x87 natives lost on the console (kits Y / Z): they passed in Cemu (identical hashes, nativecheck clean) but
each saved only 20-85 guest instructions a call, and a call costs the h_native entry, an x87 sync of the JIT's
register-held stack and a translate() per pointer. Inside MvC2's x87 runs that overhead is larger than the
compiled code it replaces. Halo's natives replace longer loops and win, but only -0.9 % (estimate 3-5 %). The _ftol
native also changes the draw count on the console only (state or rounding that Cemu does not model). Lesson: a
native must replace hundreds of instructions a call, and a native inside x87-heavy code must count the x87 sync.

Why H1 was large: Halo's remapped XBE image had turned fastmem off, and every access took the exclude window's
redirected check (~11 PPC instructions vs 2-3). At ~430 accesses per 1000 guest instructions that was ~3.7 PPC
instructions per guest instruction. Lesson: check MEMFORMS per game; a path the other game never takes can hide
the biggest cost (MvC2's fastmem win was 2 %, Halo's 13 %).

Why ac97sta won in gameplay too: AC97 GLOB_STA never showed the channel interrupt bits, so DSOUND's ISR returned
without acknowledging and the interrupt was delivered on every scheduler loop in every game. waitfast (a satisfied
wait keeps the slice) is neutral in gameplay but 3.4x in Halo's Bink intro (BinkFF k5: 56.0 vs 187.6 s).

MvC2's profile after the video fixes (kit M, steady state): generated code 53-55 % (.text 25.8, D3D 18.4, x87 ~12),
our C 26-28 % (spread: voice_advance 2.1, copies ~4, natives ~3.6), OS 16-21 %: core 1 waits for the GPU side,
drain 635-710 ms and split waits 679-773 ms a 5 s (~14 %; render-to-texture write-back each frame, item B3).
Flags: 120 k call_materialize a 5 s from 0x83 adc / sbb at block starts (unknown record kind, ~1-2 %).

E0 probe (kit W, console cycles): the 750CL manual's execution-serialized instructions (cror / crnor / mfcr / mtcrf)
cost ~1 cycle each, addic. = addic = addi + cmpwi; an indirect jump costs ~2.5 cycles over a direct b, a
load-hit-store ~3.4 cycles, an int -> float -> int bounce ~2.5 cycles a hop.

## Core 1 breakdown (sampler by guest opcode, 2026-11-25)

| share of core 1 | MvC2 | Halo |
|---|---|---|
| generated code | 48 % | 43 % |
| emulator C functions (x87 / SSE helpers, HLE, scheduler) | 33 % | 22 % |
| OS (mostly waiting for the GPU) | 18 % | 35 % |
| x87 in all (generated code + helpers) | ~25 % | ~25 % |

## Next (estimates from the measured buckets)

| item | MvC2 | Halo |
|---|---|---|
| C1 x87 in FPRs | -10..15 % | -5..8 % |
| B2 GPU cost (draw caching, batched occlusion waits) | small | -15..25 % |
| B3 vblank write-back (render targets stay on the GPU) | -5..9 % | ~0 |

## Tools

- **Markers:** console A/B uses content markers and battery `run=` keys (`docs/SETTINGS.md`). The bench frontend
  prints the 5-second statistics lines (FPS, UTIL with `coreutil`, SAMPLE with `sampler`).
- **Cemu:** used for correctness only: `tools/check-all.sh` (display + audio hash) and the park test
  (`parkat=`).
