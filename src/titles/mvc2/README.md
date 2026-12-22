# MvC2 (Marvel vs. Capcom 2), title 43430007

Everything olive knows about this game alone. Generic code reaches it only through `src/titles/title.h`.

| file | what |
|---|---|
| `profile.cpp` | the profile: API skips and default bits, the markers, the SETVS report hook, the signal-only traps |
| `natives.cpp` | batch 2 natives (group `mv.batch2`, off by default): viewport constants, vertex-attribute loops, 4x4 transform, `_ftol`, 3x3 rotation; and the natives table (the XDK 5028 library natives with this build's entries, then the game's own) |
| `setvs.cpp`, `setvs_core.h` | D3D SetVertexShader with its call tree as one host routine (group `mv.setvs`, off by default) and its SETVS lines; the machine model it runs on (registers, lazy flags, memory windows, x87) in `setvs_core.h` |
| `mvc2.h` | module internals (included only here) |
| `settings.inc` | its markers (read by `tools/check-settings.py` with `src/common/settings.inc`) |

## Settings

- Natives on by default: matmul4, mvmatmulb, svsc4 (group `d3d`; transpose4 off), xg_dq, xg_wd (group `xg`). Off: run key
  `nativeoff=<name or group>`.
- Marker `mvnative`: batch 2 on (off by default: console kits Y / Z +3 % slower, `_ftol` diverges).
- Marker `setvs`: the SetVertexShader routine on (B1; off by default: kits SV1 / SV2 +4.0 / +4.2 %).
- API skips (run key `apiskip=<bits>`; default 4 | 256 | 1024 | 2048 = 3332):
  - 4 `svs`: SetVertexShader with the handle the device holds (default: kit AS1 -6.8 %, display hashes identical);
  - 256 `287ee0-same`: 0x287ee0 when its inputs repeat (default: kit t287k -6.1 %, every hash identical);
  - 1024 `288040-same`: the viewport / fixed-program commit 0x288040 when its inputs repeat; 2048 `comb-same`: the
    combiner compiler 0x290790, with the memo at the flush's return 0x28cd05 (both default: kit d1a 12-17, tier 1 52.5 / 52.2 ->
    55.2 / 55.1 fps_win, tier 2 42.4 -> 44.7, +5.4 % each, every console hash identical; agent M's 12-06 kit on the old JIT: -0.5 / -0.9 %);
  - ceilings, TIMING ONLY (draws go missing): 8 Draw A (0x2870f0), 16 Draw B (0x287250), 32 0x287ee0 always,
    64 SetVertexShader always, 512 0x288040 always.
- Marker `trapnowait` (D1 experiment, not a default): its signal-only traps are parameter 5 and command 1
  (`signal_traps` in profile.cpp).
- The Cemu gate (`tools/check-all.sh`) runs this game: kit `games/mvc2-rtton`, display hash@361 0adcc758 or
  873172ca, audio b20d0719.

## Facts the generic code was measured or fixed on

- GPU: draws its scene into a 640x480 target at 0x01ea2000 (format 0x1E) and textures from it every frame (the
  direct render-to-texture bind); sends its vertex program again with nearly every draw (~45,000 of its ~63,000
  methods a frame; D5b); rewrites sprite slots and hit-flash palettes all the time (the texture pool); its sprite
  textures are written with `rep movs` into watched pages; two zeta buffers alternate; the 3 KB constant block copy
  was ~17 % of core 0; palette textures cost ~37 cycles a texel before the cache-line claim, texture decode ~100
  before the per-format loops.
- Disc and sound: `Media\Sounds` is an empty folder (extractors that write it as a 0-byte file broke DirectMusic's
  SetSearchDirectory, so the game ran without its sound-effects engine), probed ~150 times a load; its DirectMusic
  threads spin on critical sections (about 1/200 speed until the kernel wait); the mix voice is 132 bytes a frame
  (APU capture).
- JIT: ~120 k `rep movs / stos` a second (98 % under 256 bytes); backward memmove ~90 k a 5 s; ~35 k stores a 5 s
  through the 0x80000000 mirror at 0x83e5..0x83ec and ~185 k to the KPCR; DF `fild / fist` fallbacks ~20 k a
  second; the old 4096-entry lookup table missed 45 %; an inline x87 commit per bail point filled the 32 MB code
  cache (batch b1, 0.5 fps).
- Console kits behind generic defaults: fastmem -2.1 %, APU on core 0 -2.3 %, GPU split -10.5 %, block align
  HF1 -2.7 % / K1 -1.2 %, inline x87 forms -2 %; audio pacing (kit mvc2aud1); the GPU park at a foreground release
  (kit mvc2b4).
