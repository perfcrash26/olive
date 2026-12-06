# olive: rules for working in this repo

- **Docs:** `docs/DESIGN.md` (layers, threads, the GPU split and fastmem contracts), `docs/JIT.md`, `docs/TITLES.md` (generic vs library vs title optimizations; adding a title),
  `docs/BENCHES.md`, `docs/KNOWN-ISSUES.md`, `docs/HARDWARE.md`, `docs/SETTINGS.md` (generated).
- **Docker:** everything builds and runs in Docker:
  - `tools/build-wiiu.sh` for the Wii U apps;
  - images `olive-x86test` / `olive-ppctest` for host tests;
  - `tools/srcs.sh` + `src/sources.list` is the one source list. Add new files there, not to scripts.
- **Gates:** `tools/check-all.sh` must print PASS before a commit that touches code:
  - texdecode, APU, PPC encodings;
  - PC and PPC gates, PPC replay and fuzz;
  - Cemu MvC2 display + audio hash, Cemu suite.
  - Renderer changes also run `tools/pgraph-tests.sh "<suite>"...` (compare before / after).
- **Behaviour-neutral refactors:** hashes must stay identical.
- **Software renderer:** keeps `#pragma GCC optimize("fp-contract=off")` in every file.
- **Settings:** a new switch goes into `src/common/settings.inc` (`tools/check-settings.sh` fails otherwise).
  Logging goes through `common/log.h`, timers through `common/prof.h`.
- **Commits:** subjects start with `area.sub: ` (cpu, jit, core, kernel, video, audio, app, bench, bld, tools, tests,
  docs, common). Keep them small, one concern each.
- **Speed:** speed is measured on the console only, A/B in one battery kit (`docs/BENCHES.md`). Cemu is for
  correctness.
- **Naming:** "Xbox" appears only where code or docs refer back to the source hardware.
