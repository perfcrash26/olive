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
| `docs/` | DESIGN (layers, threads, contracts), JIT, BENCHES, KNOWN-ISSUES, HARDWARE, SETTINGS |

## Building

Everything builds in Docker with the wut toolchain image (plus FFmpeg's bink decoder: `tools/ffmpeg/image.sh` builds that image once):

```
tools/build-wiiu.sh olive <content-dir> [tile name] [out-name]    # the app; content-dir holds default.xbe and markers
tools/build-wiiu.sh olivesuite <suite-dir>                          # the test suite (tools/build-suite.sh makes it)
```

The output `.wuhb` goes to `out/olive/` in the workspace. Kit builds use tile names of the form `olive <kit>`.

## On the SD card

- Apps: `sd:/wiiu/apps/<app>/<app>.wuhb`
- Data: `sd:/wiiu/olive/`: `fs/` (or a per-title folder named in the kit's `fsroot.txt`) with `cdrom0/` and `hdd0/`,
  `state.xst` for kits started from a save state, and the battery state / result files (`battery-<id>*.txt`).

Game data is not part of this repository; use your own dumps.

## Logs

The app logs to UDP (WHBLogUdp) with the tag `[olive]`; battery runs also write their results to the SD card.
