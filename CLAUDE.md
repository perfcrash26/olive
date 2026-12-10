# olive: rules for working in this repo

- **Docs:** README ("Where to find things"), `docs/BENCHES.md` (speed per Exp), `docs/KNOWN-ISSUES.md`.
- **Docker:** everything builds and runs in Docker:
  - Wii U apps: image `olive-wiiu` (`docker/Dockerfile`), `tools/build-app.sh` inside it (README); `tools/build-wiiu.sh`
    wraps it for the workspace (any content folder, output in the workspace's `out/olive`);
  - `tools/host.sh`: images, games folder and Cemu host claims; a workspace sets its own in `tools/local.env` (not
    in git);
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
  Logging goes through `common/log.h` (libraries) or `WHBLog*` via `app/log.h` (the Wii U app), timers through
  `common/prof.h`, statistics and harnesses into `frontends/wiiu/bench/`: the release build (`RELEASE=1`, CMake
  `OLIVE_RELEASE`, README "Building") compiles all of these out, so no other route (printf, own files).
- **Commits:** subjects start with `area.sub: ` (cpu, jit, core, kernel, video, audio, app, bench, bld, tools, tests,
  docs, common). Keep them small, one concern each.
- **Speed:** speed is measured on the console only, A/B in one battery kit (`docs/BENCHES.md`). Cemu is for
  correctness.
- **Naming:** "Xbox" appears only where code or docs refer back to the source hardware.
