# olive: known issues

## Unverified audit findings (2026-11-21): check after the cleanup
- **JIT stores:** inline stores check only the first byte's page for code / watched pages. A store straddling into
  a code or texture page leaves a stale block or texture (JIT store paths). Fix: trap the page below, or a second
  compare.
- **Kernel handles:** duplicated file handles close each other, because the reference count is never incremented
  (handle duplication in `kernel_sync.cpp` / `kernel_file.cpp`).
- **Save states:** they miss user APCs and the XBE remap, so a state taken with queued I/O completions hangs after
  loading (`savestate.cpp`; needs state version 8). Relevant to R2 (device interfaces).
- **Vblank:** `in_vblank_` is never cleared, so guest retrace loops can spin (`nv2a.cpp`).
- **Texture cache:** it ignores the palette, so a PAL8 texture keeps stale colours after a palette change (GX2
  texture key / hash).
- **GX2 targets:**
  - two render targets over the same bytes lose one pass;
  - `clear_color`'s whole-surface test does not account for the pitch;
  - the shared depth buffer and clears ignore the rectangle.
- **APU** (`src/hw/apu`):
  - a zero-length SSL segment stalls a stream;
  - envelope states 8-15 never release;
  - the ADPCM cache key misses PSL_START changes.

## GPU split (B1) audit items left open
- **C4:** the parser advances the flip ring.
- **C5:** vertex-buffer reuse against reads at submit time.
- **H4:** CPU-side ring producers.
- **P3:** occlusion waits happen one by one (B2).
- **P4:** core-0 priorities (submitter and APU render).
- **T3:** no race tooling (needs a host fake-backend TSan build).

## Audio (Exp5, 2026-12-09)
- **Screen transitions:** while MvC2 loads (title, menus, VERSUS) the game falls up to ~1.5 s behind real time and its
  software mixers stop; the output pauses cleanly (fade out / in) instead of playing. Most of the load is the
  game's per-pixel surface converter (0x1fd6f0..0x1fdbxx): a native is the planned fix. `asyncread` (off) saves
  another 0.5 s per load and 1.6 s per boot (kit mvc2ld1, deterministic) but changes guest timing.
- **Save states made before 731b543** (e.g. save-3826 / save-4566) hold MvC2's failed DirectMusic init: no sound
  effects after loading them. Boot fresh for effects.
- **Sound effects slowed MvC2 fights (fixed in Exp6):** the system audio's interrupt thread shared the emulator's core;
  AX now runs on core 2 (fights with effects 97%).
- **Halo below full speed:** the stretcher plays its audio at 50..70 % tempo (same pitch); fast dialogue is hard
  to follow until Halo runs faster.
- **Peaks at 32767** in Halo's intro windows: clipping in the game's mix or in the summed sources, not checked.

## Games first tried in Exp6 (player, 2026-12-22)
None of these were tested before Exp6; each needs a diag run or a frame capture before a fix.
- **PGR:** after its boot video the next screens load slowly, with a lot of flashing; the sound stutters in step with
  the picture (likely the emulator falling behind real time; not measured).
- **KOTOR:** fixed after Exp6: the movie picture was black (RDTSC counted per guest thread, so the movie player's
  clock barely moved; PVIDEO STOP did not release the buffers). The trailer plays at ~24 fps with `xmvnative`
  (Exp6.1: the release build has FFmpeg's wmv2; turn it on in `kotor/markers.txt`); without it the guest's own WMV2
  decode stutters (2-20 fps).
- **HL2:** during the XMV loader video the screen stays black and the sound plays slowly (Exp6.1, with
  `xmvnative`).
- **Dead or Alive 3:** presses reach the game (console INPUT counters), but it runs at ~7 fps (~1 fps in a heavy
  scene: CPU-side vertex work); whether START works on the PRESS START screen is not yet checked. Its attract
  sequence plays silent (no audio samples above zero in the Exp6.1 battery).
- **Halo:** besides the half-screen fills (Rendering), the slow scene after the Cortana scene stays at ~9 fps.

## Rendering
- **Video overlay (PVIDEO):** composited by the host screenshots (`Machine::overlay_pixel`) and the GX2 present
  (`Gx2Renderer::present_overlay`: the YUV 4:2:2 surface as a texture straight from guest RAM, nearest sampling,
  BT.601, colour key as an alpha test). Only buffer 0, nearest scaling (no filter), and only 4:2:2 formats; keying is
  implemented but untested (KOTOR's XMV trailer does not key). The software-renderer Wii U present does not draw it.
- **Guest virtual memory is physical memory (VA = PA):** a large NtAllocateVirtualMemory needs a contiguous run of free
  pages. JSRF runs out after its loading screen (8 / 4 / 2 / 1.9 MB requests fail with 13.9 MB free in pieces; allocating
  virtual memory bottom-up still fails, 1 MB with 17.6 MB free), cannot load Media/Disp/SprNorm1.dat and shows its disc
  error. Needs a page-granular virtual-to-physical mapping for NtAllocateVirtualMemory.
- **Palette memo (gx2_draw.cpp slow path):** the per-stage memo is refreshed without `memo.pal`, so a later draw
  can reuse a copy decoded with another palette. One-line fix (`memo.pal = palkey`), may change hashes.
- **Black polygons (Exp6, open):** for 1-2 frames black polygons cover the left of the screen early in PGR's boot
  video (seen as the car turns), the same with and without the native Bink decoder: not the decoder.
  Not captured yet (FrameShot on the PC first). Likely related (user, 12-22): in Halo the right half of the screen
  turns pink / purple in the Cortana scene and white at the scene where the Master Chief wakes, each with text
  below it: a half-screen fill tied to the text overlay, or a full-screen pass with a wrong viewport / scissor.
- **Native Bink is not always hash-exact:** with `binknative` PGR's boot video hashes differently at vblank 600 (Halo's
  attract video gives the same hashes), so it stays off by default and off in gate runs.
- **HL2's XMV loader:** about 4% of real time. Core 1 is full but translated game code is only 11-20% of it; removing
  43% of the guest instructions (a JCALG1 unpacker native, not in Exp6 yet) saved only 2.8%. Cause open.
- Halo's opening cutscene in Cemu shows a diagonal light wedge over the stars. Not checked on the console.

## Tests and tools
- **Cemu display hash at vblank 361:** the same binary gives `0adcc758` or `873172ca` in Cemu (which of two frames
  is on screen at that vblank: timing); `tools/check-all.sh` accepts both. A third value (`46b6fea3` was seen once)
  means: rerun the Cemu MvC2 row alone. The console's v361 does not vary. (The old audio-hash flake is fixed: the
  hash covers a fixed 576000 words.)
- **Console v4500 in MvC2 mash runs:** one P4 mash run (2026-12-10) gave v4500 `314269b8` instead of `0288f0e7`
  with v361..v2700 and the audio identical; the same build gave `0288f0e7` four times. A late-frame timing variant
  on the console; v361..v2700 stay the strict checks.
- **Duplicate gates:** `fpbench_c` and `mb_x87_c` duplicate other gates since the inline x87 option was retired.
- **Sampler:** its per-opcode attribution scans every block per sample (~30 s at the end of a Halo profile run).
  It needs a sorted block index.
- **Halo hash:** Halo's checkpoint hash at vblank 5600 varies run to run (timing), so only v4600 is a gate.
