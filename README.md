# olive

olive is an emulator of the original Xbox console for the Wii U (homebrew, Aroma, wut). It runs Xbox
executables (XBE) with:

- **CPU:** an x86 (Pentium III) to PowerPC block JIT, with an interpreter as the reference (x87 through softfloat,
  SSE with exactness guards). Replay and fuzz tests check the JIT against the interpreter.
- **Kernel:** high-level emulation of the Xbox kernel exports, a thread scheduler, timers, DPCs and interrupts.
- **GPU:** the NV2A push-buffer front end (PFIFO, PGRAPH methods), translated to GX2 (vertex programs, register
  combiners, textures, render targets), with a software renderer as the reference.
- **Audio:** the APU voice processor and AC97 output through AX.

Status: Marvel vs. Capcom 2 and Halo run on the console at about 52 % and 26-31 % of full speed (docs/BENCHES.md).
Fastmem and the GPU split across cores have landed; work toward 75-100 % continues with x87 in FPRs (JIT v2), GPU
cost (draw caching, render targets kept on the GPU) and high-level graphics calls.

## Layout

| Path | What |
|---|---|
| `src/cpu/` | x86 decoder, interpreter, x87 / SSE (library olive_cpu) |
| `src/jit/` | the x86 -> PowerPC JIT (olive_jit) |
| `src/machine/` | the emulated machine: memory map, threads, scheduler, interrupts, save states (olive_machine) |
| `src/kernel/` | the high-level-emulated kernel (olive_machine) |
| `src/hw/` | emulated devices, one folder and public header each (`hw/device.h`): `nv2a/` (GPU, olive_gpu), `apu/`, `ac97/`, `usb/`, `smbus/`, `mcpx/` (olive_machine) |
| `src/host/` | host services the devices use: `gx2/` and `sw/` renderers, `bink/` decoder (olive_gpu), `fs/` files |
| `src/test/` | the gate runner (olive_machine) |
| `src/olive.cmake` | the libraries; dependencies only one way: cpu <- jit <- machine -> gpu |
| `src/sources.list` | the one source list (CMake and the host builds) |
| `frontends/wiiu/` | the Wii U app: `app/` (threads, graphics, audio, pads, game loading, switches), `bench/` (batteries, reports, statistics, samplers) |
| `frontends/wiiu_suite/` | the Wii U test suite (gates on the console and in Cemu) |
| `frontends/wiiu_common/` | Wii U pad and audio code, the tile icon |
| `frontends/host/` | PC tools: olive_run (run an XBE), olive_gate (the gate suite) |
| `tests/` | PC and Wii U tests: gates, replay, fuzz, JIT tools, test XBEs; `tests/console/`: console spikes |
| `tools/` | build and test scripts (Docker); `tools/check-all.sh` runs every gate |
| `third_party/` | softfloat, ppcemit (FFmpeg for native Bink is built into the Wii U image by `tools/ffmpeg`, LGPL 2.1+) |
| `docs/` | DESIGN (layers, threads, contracts, structure debts), JIT, TITLES, BENCHES, KNOWN-ISSUES, HARDWARE, SETTINGS |

## Building

Everything builds in Docker with the wut toolchain image (plus FFmpeg's bink decoder: `tools/ffmpeg/image.sh` builds that image once):

```
tools/build-wiiu.sh olive <content-dir> [tile name] [out-name]    # the app; content-dir holds default.xbe and markers
RELEASE=1 tools/build-wiiu.sh olive <content-dir> [tile] [out]      # the release build (below)
tools/build-wiiu.sh olivesuite <suite-dir>                          # the test suite (tools/build-suite.sh makes it)
```

The output `.wuhb` goes to `out/olive/` in the workspace. Kit builds use tile names of the form `olive <kit>`.

PC tools (Docker image `olive-x86test`; the sources come from `src/sources.list` through `tools/srcs.sh`):

```
tools/run-xbe.sh path/to/default.xbe [max-million-instructions]   # builds olive_run and runs an XBE
tools/gate.sh [-v] [gate...]                                       # builds olive_gate and runs the gate suite
tools/check-all.sh [quick]                                         # every gate (PC, PowerPC, Cemu): PASS before a code commit
tools/pgraph-tests.sh "<suite>"...                                 # the software renderer against hardware goldens
```

### Release builds

A published "olive Exp#" app is built with `RELEASE=1` (CMake option `OLIVE_RELEASE`, off by default). Builds
before it, with logging, are named "Exp# diag". `VERSION=Exp#` sets the version shown on the game
menu (CMake `OLIVE_VERSION`, default "dev"; no spaces): with `RELEASE=1` it shows `Exp5`, without it (logging on) it
shows `Exp5_diag` (added automatically; `VERSION=Exp5_diag` is the same). `RELEASE=1` with a `_diag` version is an
error. The Wii U Menu tile is the separate title argument (e.g. "olive Exp5" / "olive Exp5 diag"). `OLIVE_RELEASE` defines `OLIVE_RELEASE=1` and `OLIVE_PROFILE=0`
for every olive library and the app, which removes:

- every log line: `WHBLog*` in the app become no-ops (`frontends/wiiu/app/log.h`), the UDP and Cafe log handlers
  are never installed, and the libraries' `olive::log` / `Machine::logf` are empty (`src/common/log.h`); the format
  strings are not in the binary;
- the bench code (`frontends/wiiu/bench/` is not built; `bench/bench.h` hooks are empty): no batteries, test
  reports (OLIVE DONE / RESULT), 5 s statistics (PERF ...), samplers or card log;
- the profiling timers (`common/prof.h`) and the core-1 ledger (`common/ledger.h`), and title report lines.

The measurement markers in `docs/SETTINGS.md` (`ledger`, `sampler`, `cardlog`, `jitprof`, ...) then do nothing.
Everything else, including the default code paths, is the same as in the normal build. A release app has no test
report, so it never leaves by itself: use it with the `play` marker (or the game menu).

## On the SD card

- Apps: `sd:/wiiu/apps/<app>/<app>.wuhb`
- Data: `sd:/wiiu/olive/`: `fs/` (or a per-title folder named in the kit's `fsroot.txt`) with `cdrom0/` and `hdd0/`,
  `state.xst` for kits started from a save state, and the battery state / result files (`battery-<id>*.txt`).

Game data is not part of this repository; use your own dumps.

## Logs

The app logs to UDP (WHBLogUdp) with the tag `[olive]`; battery runs also write their results to the SD card.
Release builds log nothing.

## Where to find things

| to change or read | look in |
|---|---|
| the threads and cores of the app | `frontends/wiiu/app/app.h` (the map), `main.cpp`, `app/emu_loop.cpp`; `docs/DESIGN.md` |
| a content marker, run key or environment switch | `src/common/settings.inc` (title switches: `src/titles/<title>/settings.inc`); `docs/SETTINGS.md` is generated |
| how x86 becomes PowerPC | `src/jit/` (`jit.cpp` the dispatcher, `compile.cpp` / `comp_*.cpp` tier 1, `x87/`); `docs/JIT.md` |
| the reference CPU | `src/cpu/` (decoder, interpreter, x87 / SSE) |
| code for one game | `src/titles/<title>/` (natives, API skips, profile, switches); `docs/TITLES.md` |
| XDK / Bink library natives (one library build, any title) | `src/hle/` |
| a kernel export | `src/kernel/` (`kernel.cpp` handler table, `kernel_*.cpp` by area) |
| an emulated device | `src/hw/<device>/`, its one header; the board (memory map, scheduler, IRQs) in `src/machine/` |
| drawing on the Wii U | `src/hw/nv2a/` (the NV2A front end), `src/host/gx2/` (the GX2 renderer) |
| the reference renderer | `src/host/sw/` (`tools/pgraph-tests.sh`) |
| statistics lines, batteries, samplers | `frontends/wiiu/bench/`; `docs/BENCHES.md` |
| tests and gates | `tests/`, `tools/check-all.sh` |
| bugs and open audit items | `docs/KNOWN-ISSUES.md` |
| what was left unsplit on purpose | `docs/DESIGN.md`, "Known structure debts" |
| measured hardware facts | `docs/HARDWARE.md` |
