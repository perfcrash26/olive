# olive Xbox emulator for Wii U

![olive](frontends/wiiu_common/icon.png)

"olive" is an original Xbox emulator for the Wii U (Aroma homebrew). Only Marvel vs. Capcom 2 and Halo run; see
[BENCHES](docs/BENCHES.md) for speed and [KNOWN-ISSUES](docs/KNOWN-ISSUES.md) for what doesn't work yet.

Game data is not part of this repository; use your own dumps.

## Building

You need Docker. From the repo root:

```
docker build -t olive-wiiu docker
docker run --rm -v "$PWD:/src" olive-wiiu tools/build-app.sh
```

The app is `out/olive.wuhb`. A published build has no logging:

```
docker run --rm -v "$PWD:/src" -e RELEASE=1 -e VERSION=Exp5 olive-wiiu tools/build-app.sh olive "" "olive Exp5"
```

## Testing

Two more images, built once from the repo root:

```
docker build -t olive-x86test tests        # x86 oracle and host tests
docker build -t olive-ppctest tests/ppc    # PowerPC cross compiler + qemu-ppc: JIT tests
```

`tools/check-all.sh` runs every gate (it must print PASS before a commit). One JIT test alone:
`tests/ppc/run.sh <mode>` (modes listed at the top of the script).

## Installing

Requires a Wii U running Aroma and your own Xbox games, extracted from the disc. No Xbox BIOS is needed.

1. Copy `olive.wuhb` to `sd:/wiiu/apps/olive/`.
2. Copy each game's disc files to `sd:/wiiu/olive/<game>/cdrom0/` (`default.xbe` at the top). The app
   creates the game's `hdd0/` (its hard-disk saves) next to it.
3. Launch **olive** from the Wii U Menu and pick a game. HOME quits.

Controls: Wii U buttons map to the Xbox buttons of the same name; L / R are White / Black, ZL / ZR the triggers.

## Credits

- **Berkeley SoftFloat** (John R. Hauser): x87 arithmetic in the interpreter (`third_party/softfloat`, BSD).
- **nullDC for the Wii U**: the PowerPC instruction emitters (`third_party/ppcemit`, MIT).
- **FFmpeg**: the Bink video decoder (LGPL 2.1 or later, built into the build image).
- **CafeGLSL** (Exzap): compiles the renderer's shaders on the console.
- **Roboto** font (`third_party/roboto`, OFL).
- **wut** and devkitPro: the Wii U toolchain; **Aroma** and the Wii U homebrew community.

Licences: [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES.md).

## AI / Claude Disclosure

olive was developed by perfcrash26 working with **Claude (Anthropic's AI coding assistant, via Claude Code)**,
model **Claude Opus 5.5** for every Exp so far (Exp1 to Exp6.1; each commit's Co-Authored-By trailer names it).
Claude wrote and edited the code, ran the build-and-test cycles, and analyzed the profiling data; every change was
directed and reviewed, and tested in an emulator and on real hardware.
