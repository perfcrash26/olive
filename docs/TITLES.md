# olive: titles and the three optimization tiers

olive runs any XBE with the generic emulator. On top of that, a title can have a **profile** (`src/titles/<title>/`):
the guest routines olive replaces with host code for that game, the D3D calls it may skip, and facts about how
the game uses the hardware. This file explains the split and how to add a title.

## The three tiers

| tier | where | knows | example |
|---|---|---|---|
| 1. generic JIT | `src/jit/` | x86 and PowerPC, no guest addresses | x87 runs, MMX / SSE forms, short string copies, fastmem, block linking |
| 2. library natives | `src/hle/xdk_*.cpp`, `src/hle/bink_natives.cpp` | one library build (XDK D3D / D3DX / XGRAPHICS, Bink 1) | D3DX 4x4 multiply, the XGRAPHICS swizzle loops, ExpandBink |
| 3. title natives | `src/titles/<title>/` | one game's own code | MvC2's viewport / attribute loops, Halo's search loop and frustum |

- **Generic first.** Something many titles do (a compiler idiom, an instruction pattern, a library) belongs in the
  JIT or in a library native, not in one title. A title native is for one game's hot routine.
- **Library natives today use the addresses of the build they were written for** (MvC2's XDK 5028, Halo's XDK):
  the profile lists them with that title's entry address. Their bodies also read the library's data at that build's
  addresses. Sharing one across titles needs a signature scan and the data addresses taken from the matched code
  (see "Next" below).

## How a title is found and installed

1. `Machine::load_xbe` reads the certificate's title id and calls `olive::titles::find_title` (`src/titles/registry.cpp`).
2. The profile's quirk `Q_XBE_REMAP` decides whether the image goes on other pages (Halo: yes).
3. `Machine::install_title` (at load or at `enable_jit`, whichever is later) gives the JIT the profile's natives
   (`Jit::install_natives`) and API skips (`Jit::install_api_skips`, with the profile's default apiskip bits), and
   the GPU its signal-only traps (`signal_traps`, marker `trapnowait`).
4. The frontend applies switches by name or group (`Jit::native_switch`): every title's own markers (`TitleSwitch`
   tables, `olive::titles::apply_switches`; read before the game is chosen, each reaches only its own title's
   natives), then run key `nativeoff=<name or group>`, e.g. `nativeoff=halo` switches off the group `halo`.
5. At the 5 s report the frontend calls the profile's `report` hook (the title's own statistics lines).

A title without a profile gets no natives and no API skips. Its results are the generic emulator's.

## Natives (`src/jit/native_api.h`)

A `NativeDesc` names the routine, its switch group, its entry address and 16 signature bytes, the host function,
and flags:

- **Exact by default.** The host function must leave the same registers, lazy flags, x87 / MMX, XMM, MXCSR and
  guest RAM as the guest code, bit for bit, or return 0 before changing anything. Return `N_AS_BLOCK` (charged as
  the entry block) or the number of guest instructions it stood for.
- `NATIVE_NOT_EXACT`: an API-level replacement (native Bink). It is never self-checked and must be off by default.
- `NATIVE_DEFAULT_OFF`: off unless a frontend switches its exact group or name on (lost A/Bs stay available).
- `tree`: guest ranges with an FNV-1a hash, for a native that stands for a whole call tree (MvC2 SetVertexShader).
  They are checked when the block is compiled, and the block depends on them.
- Groups are dotted (`halo`, `halo.setrs`): switching `halo` off also switches off `halo.setrs`.

What a body may use from the JIT: `native_page_kind`, `native_invalidate`. The Bink natives get their decoder from
`x86::hle::bink_set_hooks` (marker binknative). Shared helpers (float views, MMX lanes, store checks, loop byte hashes, F80 conversions) are in
`src/hle/native_util.h`.

## API skips (T3a, not hash-exact)

An `ApiSkipDesc` describes a D3D state call that may return at its entry when the new value equals the state it
already holds, charged a fixed instruction count:

- `STATE_TABLE`: index from `[esp+4]` or `ecx*32+edx`, a bound, the library's copy at `table + 4*index`, and one
  charge or two (split at an index).
- `DEVICE_FIELD`: the value against `[[table] + field]`.
- `ALWAYS`: a ceiling, timing only.

The JIT emits the check from the table (`Compiler::api_skip_check`). Run key `apiskip=<bits>` overrides the
profile's default bits. Stats slots are the bit positions (`APISKIP` line, by entry name).

## Where title code lives

```
src/hle/                 tier 2: library natives (XDK D3D / D3DX / XGRAPHICS, Bink 1, MSVC C runtime) + native_util.h
src/titles/
  title.h                the only public header: TitleProfile, TitleSwitch, Quirk, SignalTraps, find_title,
                         list_titles, apply_switches
  registry.cpp           the list of profiles (one line per title)
  <title>/
    README.md            the title's settings and the facts generic code was measured or fixed on
    profile.cpp          the TitleProfile: API skips and default bits, markers, quirks, hooks
    natives.cpp          the title's own natives and the natives table (library natives with this build's
                         entries, then its own; it stays in this file: moved out, GCC compiled the natives
                         differently); a large native gets its own file (mvc2/setvs.cpp)
    <title>.h            module internals, included only inside the folder
    settings.inc         the title's markers (tools/check-settings.py reads them with src/common/settings.inc)
```

Generic code asks the profile (`title->has(Q_XBE_REMAP)`, `signal_traps`, `report`) and never names a game:
`tools/check-titles.sh` (part of `tools/check-all.sh`) fails on a title name or title id outside `src/titles/`,
`tests/`, `docs/`, `bench/`, and on an include of a title folder's header; the few lines that keep a name on purpose
(the Cemu gate's kit, kit names) are in `tools/check-titles-allow.txt`.

## Adding a title

1. Measure first (`BENCHES.md`): a console kit with the sampler and ledger. Find the hot guest routines and the
   ceiling of replacing them (`apiskip` ALWAYS entries).
2. Prefer a generic or library change. If the routine is the game's own, write the native in
   `src/titles/<title>/natives.cpp`, exact, with its guards. Add a signature taken from the XBE.
3. Add the natives table at the end of `natives.cpp` and the profile (`profile.cpp`: a `TitleProfile` filled in a
   lambda: name, title ids, natives table, API skips, default bits, markers, quirks, hooks), register it in
   `src/titles/registry.cpp`, add the files to `src/sources.list`, the markers to the folder's `settings.inc` and
   the facts to its `README.md`.
4. Check it in Cemu with marker `nativecheck` (each native's first calls compared with the interpreter), then the
   gates (`tools/check-all.sh`). Then run an A/B battery on the console. A native that loses its A/B stays only as
   `NATIVE_DEFAULT_OFF` with the result in its comment, or is retired into `scratch/olive-dead-ends.md`.

## Titles today

| title | id | natives (default on) | default off | API skips |
|---|---|---|---|---|
| MvC2 | 43430007 | matmul4, svsc4, transpose4 (d3d), xg_dq, xg_wd (xg) | mv.batch2 (7), mv.setvs | svs (bit 4), 287ee0-same (bit 256), both default; ceilings drawA, drawB, 287ee0, svs-ceiling |
| Halo | 4d530004 | xgcopy64 (xgcopy), hsearch, hmat, hfrustum (halo), crt_floor (crt) | halo.setrs (2), bink (4, not exact) | setrs (1), texstage (2), ceiling halodraw (128) |

## Next (the interfaces are ready for these)

- Signature scan for library natives: find an XDK routine at any address and take its data addresses from the
  matched code, so one native serves every title built with that library.
- Profile defaults for switches (Halo: spinskip, binknative) instead of per-game `markers.txt` (not hash-neutral:
  gates would run without them).
- Per-title JIT hints through the profile (hot-loop shapes, known-safe fastmem ranges).
