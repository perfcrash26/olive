# Halo (Halo: Combat Evolved), title 4d530004

Everything olive knows about this game alone. Generic code reaches it only through `src/titles/title.h`.

| file | what |
|---|---|
| `profile.cpp` | the profile: API skips, the markers, quirk `Q_XBE_REMAP` |
| `natives.cpp` | its own natives: hsearch, hmat, hfrustum (group `halo`), hsetrs, hvcopy (group `halo.setrs`, off by default); and the natives table (the library natives of its XDK, Bink 1 and MSVC C runtime builds with this build's entries, then its own) |
| `halo.h` | module internals (included only here) |
| `settings.inc` | its markers (read by `tools/check-settings.py` with `src/common/settings.inc`) |

## Settings

- Natives on by default: xgcopy64 (group `xgcopy`), hsearch, hmat, hfrustum (group `halo`), crt_floor (group
  `crt`). Off: run key `nativeoff=<name or group>`.
- Marker `halosetrs`: SetRenderState (0x1820f0) and the vertex copy (0x53ed0) on (off since kit ST2b: -2.9 % /
  -1.0 % without them).
- Marker `binknative`: the Bink 1 natives (group `bink`, API level, not exact; FFmpeg decodes). Not in this profile:
  Bink 1 is found by its code in any XBE (src/hle/bink_detect.cpp), this one included.
- API skips (run key `apiskip=<bits>`; default 1 | 2 = 3, console ship +2.8 % / +3.0 %): 1 `setrs` SetRenderState, 2 `texstage` the texture-stage
  setter; ceiling, TIMING ONLY: 128 `halodraw` DrawIndexedVertices (0x1842d0).
- Quirk `Q_XBE_REMAP`: it claims fixed physical memory under its image (XPhysicalAlloc at 0x61000 and 0x3a6000), so
  the image goes on other pages.
- Play builds: `spinskip` and `binknative` come from the game folder's `markers.txt` today; profile defaults for
  them are a later, not hash-neutral step.

## Facts the generic code was measured or fixed on

- Audio: DirectSound refills a stream only on the SSL-done notifier (silent without it); idle streams are kept
  empty, so the APU interrupt fires every 32 frames, not every frame (the ISR ran ~1500 times a second); it waits on
  the voice release bookkeeping and on the GP DSP mailbox at boot; the stretcher's 64 ms input ran dry in its bursts
  at 12-20 fps.
- Kernel and files: 770 MB of cache files at first boot (the 1 MB gap writes), the cache partition table in
  hdd0/part0.bin (without it every boot erased the cache), its cache builder writes with a completion routine and
  sleeps alertably; the menu's frame limiter polls a tick counter (spin skip, the JIT's poll blocks).
- GPU: clears 2 a frame (CPU-side clears, whole-surface clears), GET_REPORT hundreds of times a second, a 128x128
  swizzled render-to-texture (clears of swizzled targets: kit halob2), skinned characters that came apart on a fetch
  offset misread in Cemu, ~240 index words a draw (2.7 M a 5 s), the face-on Pillar of Autumn shot needs more than
  48 MB of decoded textures, scene changes compile hundreds of shaders (~7 % of its battery: the shader cache), DXT
  load hitches (kit ST2b: 113 textures, 1.9 s).
- JIT: the Bink intro's APU methods faulted ~600 k times a 5 s (MMIO site patching); `call_materialize` was 99.9 %
  of all calls in Bink video, ~14 % of core 1; Bink audio's 64-bit division ~300 k a 5 s; the push-buffer copy into
  a watched page ~340 k a 5 s; `neg bl` at 0x8043b ~57 k, `fnstcw` (C runtime float-to-int) ~26 k, `frndint` ~15 k a
  5 s; `jl / jg / jb` chains after a `cmp`; crt_floor: the screen-tile query after the Cortana scene calls it ~17 k
  times a frame (kit rcf2); the sampler report takes ~30 s after RESULT.
- Console kits behind generic defaults: GPU split -4..5 %, block align HF1 -1.5 % / K1 -0.6 %, inline x87 forms -2 %.
