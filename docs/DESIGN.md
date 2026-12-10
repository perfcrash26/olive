# olive: design

olive emulates one original Xbox (Pentium III, NV2A GPU, MCPX APU / AC97, 64 MB RAM) on the Wii U's three
Espresso cores. The guest runs as x86 code translated to PowerPC. The kernel is high-level emulation. The GPU is
emulated at the NV2A push-buffer level and drawn with GX2.

## Layers and libraries

```
olive_cpu   <-  olive_jit  <-  olive_machine  ->  olive_gpu
(x86 decode,    (x86->PPC      (src/machine, src/kernel,       (src/hw/nv2a: the NV2A device;
 interpreter,    block JIT;     src/hw/{apu,ac97,usb,smbus,     src/host/{sw,gx2}: renderers;
 x87, SSE, log)  src/hle:       mcpx}, src/host/fs, src/test)   src/host/bink)
                 library
                 natives;
                 src/titles:
                 title modules)
```

- Three optimization tiers (`TITLES.md`): the generic JIT (`src/jit`, no guest addresses), library natives
  (`src/hle/xdk_*`, `bink_natives`: one XDK / Bink build), title modules (`src/titles/<title>/`: natives, API skips,
  markers, quirks; generic code sees only `src/titles/title.h`). The machine installs the running title's profile
  into the JIT (`Machine::install_title`).

- Dependencies go one way. `src/olive.cmake` builds the libraries for the Wii U apps, and `src/sources.list` is the
  one source list (the host builds read it through `tools/srcs.sh`).
- Includes are relative to `src/` (`"machine/machine.h"`). A subsystem's internals live in its `*_internal.h`
  (`gx2_internal.h`, `sw_internal.h`, `kernel_internal.h`; the JIT's are split by job, `docs/JIT.md`). Other subsystems include only the
  public header.
- Frontends: `frontends/wiiu` (the app), `frontends/wiiu_suite` (the gates on the console and in Cemu),
  `frontends/host` (`olive_run`, `olive_gate`: the PC tools). Only frontends include wut / ProcUI.
- The Wii U app: `main.cpp` (ProcUI, start / stop the threads, the main loop), `app/` (the app itself: run markers and
  keys in `config.cpp`, the emulator thread in `emu_loop.cpp`, game loading, presenting, the APU thread, fastmem, game
  selection, title switches) and `bench/` (batteries, scripted input, samplers, the 5 s statistics, the block bench).
  The app calls the bench only through the hooks in `bench/bench.h` (`bench::battery_setup`, `bench::frame`,
  `bench::main_tick`, ...); bench files share `bench/internal.h`.

## Threads and cores (Wii U app, defaults)

| core | thread | work |
|---|---|---|
| 1 (codegen) | emulator | guest CPU (JIT), kernel HLE, scheduler, timers, APU voice advance |
| 2 | GPU parser | NV2A pusher and method dispatch, NV2A state; appends state writes and draws to the ring |
| 0 | GX2 submitter | owns GX2: draws from the ring, texture decode / upload, guest-visible completions, present, park |
| 0 | APU render | mixes the APU voices (marker `noapucore0`: on the emulator thread) |
| 0 | main | ProcUI, pads, AX output |
| 2 | watchdog | battery safety |
| 2 | bink decode | marker `binknative` only: FFmpeg's bink decoder and the YUV-to-RGB conversion, a few frames ahead (run key `binkcore`) |

The map is documented in one place: `frontends/wiiu/app/app.h`. Marker `nogpusplit` puts parsing and submitting on one
GPU thread (core 2). Marker `nogputhread` gives the one-core layout (tests).

## The GPU split contract (B1)

- **Ring:** the parser (core 2) executes methods and appends to a bounded ring: state writes
  (array, index, value for kelvin / vertex program / constants / inline attributes) and draw entries. The
  submitter (core 0) applies the writes to a shadow NV2A state, then draws. So at each draw, the shadow equals the
  parser's state at that draw. The parser blocks when the ring is full.
- **Guest-visible completion runs on the submitter, in order:** semaphore releases, PFIFO reference counter,
  reports (occlusion counts), notify interrupts and flips are ring entries. The guest never sees a fence before the
  draws it covers, as on hardware.
- **Guest memory:** textures and vertex arrays are read at submit time. The guest reuses them only after a fence,
  which now comes from the submitter. Inline data (immediate vertices, inline arrays, indices) goes into the ring by
  value.
- **Synchronous waits** (the parser waits for the submitter to drain): CPU reads of drawn surfaces (vblank
  write-back, the CPU clear path, save state, gate checkpoints) and status reads asking "idle" (both threads idle).
- **Refusals:** the parser runs the state-only refusal checks before queueing. A refusal on core 0 is a counted
  error ("late refusals"), never a round trip.
- **Park:** on a foreground release, the GX2 owner parks inside the release callback. No GX2 call is made after
  the release.

## The fastmem contract (A)

- At start-up the app maps a 256 MB virtual window. Guest RAM (64 MB) goes at offset 0, and the HLE pool goes at
  0x0F000000. The app then checks the alias (write through the heap, read through the window). If anything fails
  (Cemu, no virtual space, an exclude window such as Halo's XBE remap), fastmem stays off and the checked path runs.
- With fastmem on, RRAM (r29) is the window base. A load is `rlwinm r12 = a & 0x0FFFFFFF; lwbrx`. A store is the
  mask, then the code-page check, then `stwbrx` (bare with code protection, below). Each site records its slow stub.
- An access outside mapped memory (MMIO) faults. The DSI handler (`fastmem_dsi`, exception context: no locks, no
  C calls) finds the site in `Jit::fault_sites_` and resumes at the slow stub, which runs the access in C and
  branches back.
- **Code protection (W5, default on, marker `nocodeprotect`).** Every 128 KB granule of the window that holds a
  trapped page (JIT code or a write watch) is mapped read-only (`Jit::set_code_protect`, the OS maps 128 KB pieces
  only). Fastmem stores are then bare: `rlwinm r12; stwbrx`. A bare site that faults is patched once into a `b` to
  a checked copy (page check, then the store through the heap mapping) and its guest eip is remembered across
  flushes; the fault itself resumes in the site's slow path (`h_write_patch`). Checked stores (x87, SSE, MMX, cold
  paths) move r12 onto the heap mapping with one `addis` (`heap_shift`), so they never fault. Window accesses
  without a slow path that still hit a read-only or remapping granule are emulated in the DSI handler (the six
  byte-reversed / byte X-forms). Protection stays off when the JIT emits no fastmem stores (an exclude window).
- **Window views (H1, a remapped XBE image such as Halo's).** The image's guest pages are not
  at their RAM offset, and the same low physical addresses are used through the 0x80000000 mirror. Instead of the
  exclude window (every access checked and redirected inline, ~11 PPC instructions), the window holds two views:
  the virtual view at +0, whose 128 KB granules from 0 to the image end are mapped onto the image's RAM pages
  (`Machine::xbe_window`, `fast_remap`), and the physical view at +0x08000000 (RAM identity). Generated code adds
  one `rlwimi` (bit 31 to 0x08000000) to the fastmem mask. Stores check a window-indexed page table (`wview_`,
  kept in step with `wide_` by `wput`); `ram_offset` sends the mirror to the cold path, which uses the physical
  view; `fast_string` applies the remap in C. Code protection stays off with views (a code granule has several
  aliases). Needs the image end and its RAM offset 128 KB-aligned, else the exclude window is used.
- Cemu has no aliasing or DSI delivery, so fastmem is tested only on the console, and on the host by the PPC
  fuzzer's `OLIVE_FUZZ_FASTMEM` / `OLIVE_FUZZ_VIEWS` modes (a memfd window under qemu-ppc, a SIGSEGV handler in
  place of the DSI handler). Marker `nofastmem` is the A/B.

## CPU

See `docs/JIT.md`. The interpreter is the reference. The JIT must give the same results and instruction counts,
which replay (60475 recorded forms), the fuzzer and the gates check bit for bit.

## Machine and devices

`src/machine` is the board: `machine.h` (memory map, threads, the devices it holds by value), `machine.cpp` (memory,
XBE loading, the scheduler `run_until`), `bus.cpp` (MMIO windows, DMA addresses, port I/O, MSRs),
`interrupts.cpp` (the device tick, ISRs and DPCs as guest code, IRQL), `display.cpp` (scanout, hash, screenshots)
and `savestate.cpp` (one `state()` per device, in a fixed order).

Each device in `src/hw` is a plain class with one public header, following `hw/device.h`: `BASE` / `SIZE` (its MMIO
window), `IRQ` (its bus level), `read(off, size)` / `write(off, size, v)`, `tick(now)` returning its interrupt line,
and `state(a)`. No virtual dispatch: MMIO and the tick are per guest access and per scheduler loop. Devices never
include `machine.h`; time and logging come in as arguments and callbacks.

| device | header | files |
|---|---|---|
| NV2A GPU | `hw/nv2a/nv2a.h` (renderer interface `nv2a_backend.h`) | `nv2a.cpp` MMIO, interrupts, vblank; `pfifo.cpp` pusher / puller; `gpu_thread.cpp`; `pgraph.cpp` methods; `split.cpp` the B1 ring; `primitives.cpp`, `vertex.cpp` the vertex stage |
| APU | `hw/apu/apu.h` | `apu.cpp` registers, front end, voice lists, frame clock; `voice.cpp` fetch, ADPCM, envelope, the walk; `mixer.cpp` mixbins and output |
| AC97 | `hw/ac97/ac97.h` | `ac97.cpp` |
| USB (OHCI + pad) | `hw/usb/ohci.h`, `xid_pad.h` | `ohci.cpp` |
| SMBus (SMC, sensors, encoder), EEPROM | `hw/smbus/smbus.h`, `eeprom.h` | `smbus.cpp`, `eeprom.cpp` |
| ACPI PM (timer, GPIO) | `hw/mcpx/pm.h` | `pm.cpp` |

## Kernel HLE

`src/kernel/kernel*.cpp`, entry points in `kernel/kernel.h` (`olive::kern`, free functions taking the Machine):
- **Imports:** each XBE import points at a thunk. `kern::call` looks up the ordinal in the export table
  (`kernel_exports.inc`, generated from nxdk's def file) and the handler table (`kernel.cpp`).
- **Handlers:** they read arguments from the guest stack (ECX / EDX for fastcall). They may block the thread (a
  wait that completes later) or retry (a contended lock).
- **Threads:** guest threads are scheduled in slices on the emulator thread, with IRQL and priorities. Timers,
  DPCs and interrupt service routines run as guest code.
- **Files:** `host/fs/vfs.h` maps the devices onto host folders. The handlers: `kernel_file.cpp` (paths, create / open / close),
  `kernel_file_io.cpp` (read / write, raw partitions, asynchronous reads), `kernel_file_info.cpp` (information,
  directories, volumes, device controls). The read-only disc's stat results and folder listings
  are cached: on the SD card each lookup is a trip through the file system process
  (~1 ms), and MvC2 probes `Media\Sounds` ~150 times a load. Reads run on the emulator thread and complete at once,
  except with marker `asyncread` (not a default; it changes guest timing): a disc read that needs the host goes to a
  core-2 worker and completes at a virtual due time from a drive model (1 ms + 16 MB/s). An asynchronous handle
  gets `STATUS_PENDING`, a synchronous one blocks only the calling guest thread, so the other threads (the game's
  software mixers) keep running during a load, as on the Xbox, where DVD reads are DMA.

## Video

- **Device** (`src/hw/nv2a`): the PFIFO pusher (`pfifo.cpp`), method dispatch and state (`pgraph.cpp`), the
  parser / submitter split (`split.cpp`), the vertex stage (`primitives.cpp`, `vertex.cpp`). Renderers implement
  `Nv2aBackend` (`nv2a_backend.h`) and read the state through Nv2a's renderer view (`kelvin_state`, `program`,
  `constants`, `inline_attrs`).
- **Renderers:** GX2 (`src/host/gx2`: `gx2_renderer.cpp` object, sync, clears; `gx2_draw.cpp`; `gx2_shaders.cpp`,
  `gx2_shader_cache.cpp` the combiners as shaders; `gx2_present.cpp` present and overlay) on the Wii U, and the
  software renderer (`src/host/sw`: `raster.cpp`, `texture.cpp`, `combiners.cpp`) as the reference.
- **Software renderer:** it is compiled with `fp-contract=off` in every file, so it draws the same pixels on every
  host. `tools/pgraph-tests.sh` checks it against Xbox hardware goldens (nxdk_pgraph_tests).

## Native Bink video (marker `binknative`, off by default)

Halo links Bink 1 statically (BINK / BINK32 sections). Emulated, its video decode and YUV-to-RGB conversion are most
of the guest work in a video. With `binknative` the guest's Bink keeps its file I/O, audio (decode and DirectSound),
BinkWait timing, frame skipping and HBINK fields; four natives (`src/hle/bink_natives.cpp`) take the rest:

- ExpandBink (0x1bf9c0, from BinkDoFrame) returns at once and tells the decoder the frame number;
- the BINK32 full-frame copy (0x1c8e20, from BinkCopyToBuffer) writes the decoder's frame, converted with the
  guest's own YUV tables (read from guest RAM, so the pixels equal the guest converter's for the same planes);
- BinkClose stops the decoder; BinkOpen (a hook) gives it the file name.

`src/host/bink/bink_native.cpp` opens that file (or, for a save state taken mid-video, the `.bik` the guest has open in
the VFS), decodes it with FFmpeg's `bink` decoder on
a core-2 thread (ring of 4 frames) and converts ahead. The copy waits for the exact frame the guest decoded, so boot
runs are deterministic. A video joined mid-way (a save state) is decoded by the guest until the thread has caught up
from the key frame (Halo's files have one, frame 1). Marker `binkcheck` keeps the guest decoding and compares planes
and pixels (BINKCHECK lines). Guest API notes: the workspace's scratch/olive-bink-api.md.

FFmpeg 6.1.2 (LGPL 2.1 or later; only libavcodec with the `bink` decoder and libavutil, no GPL parts) is built into
the Wii U build image by `tools/ffmpeg/image.sh`, which `tools/build-wiiu.sh` uses; host builds compile a stub.
`tests/bink/run.sh` decodes a real file through the same hooks on the PC.
