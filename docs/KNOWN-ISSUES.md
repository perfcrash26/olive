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
- **Halo below full speed:** the stretcher plays its audio at 50..70 % tempo (same pitch); fast dialogue is hard
  to follow until Halo runs faster.
- **Peaks at 32767** in Halo's intro windows: clipping in the game's mix or in the summed sources, not checked.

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
- Halo's opening cutscene in Cemu shows a diagonal light wedge over the stars. Not checked on the console.

## Tests and tools
- **Cemu audio-hash flake:** one Cemu MvC2 check gave `apu f7bcff0a` (578176 words) instead of `4a1ca65b`
  (578112 words). The display hash and a rerun matched. The hashed audio stretch ends at a wall-clock-dependent
  point, because the report reads the mix buffer while the APU is still producing.
  - Fix: hash a fixed number of samples.
  - Until then, `tools/check-all.sh` reruns once on that value.
- **Duplicate gates:** `fpbench_c` and `mb_x87_c` duplicate other gates since the inline x87 option was retired.
- **Sampler:** its per-opcode attribution scans every block per sample (~30 s at the end of a Halo profile run).
  It needs a sorted block index.
- **Halo hash:** Halo's checkpoint hash at vblank 5600 varies run to run (timing), so only v4600 is a gate.
