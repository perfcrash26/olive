#!/usr/bin/env bash
# Build a Wii U app with wut in Docker: tools/build-wiiu.sh olive|olivesuite|x86replay|<console test> <content-dir> [title] [out-name]
# Apps: olive = frontends/wiiu, olivesuite = frontends/wiiu_suite, x86replay = tests/wiiu, others = tests/console/<name>
# Output: out/olive/<out-name or app>.wuhb; title = Wii U Menu tile name (olive only)
# OPT=-O3 (environment): the olive libraries' optimization level (default -O2), for A/B kits
# VERSION=Exp5 (environment): the version on the game menu (CMake OLIVE_VERSION, default "dev")
# RELEASE=1 (environment): the release build (CMake OLIVE_RELEASE: no logging, bench code or profiling; README)
set -euo pipefail
cd "$(dirname "$0")/.."
APP="$1"; CONTENT="$(cd "$2" && pwd)"; TITLE="${3:-}"; NAME="${4:-$1}"
OUT="$(cd ../.. && pwd)/out/olive"
# the wut image plus FFmpeg's bink decoder (tools/ffmpeg/image.sh builds it once; IMG= overrides, e.g. the plain wut image)
IMG="${IMG:-$(tools/ffmpeg/image.sh)}"
case "$APP" in olive) DIR=frontends/wiiu ;; olivesuite) DIR=frontends/wiiu_suite ;; x86replay) DIR=tests/wiiu ;; *) DIR=tests/console/$APP ;; esac
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$CONTENT:/content:ro" -v "$OUT:/out" -v "$(cd ../.. && pwd)/scratch/cafeglsl/wiiu-ppc:/cafeglsl:ro" "$IMG" bash -c "
  cmake -G Ninja -S /src/$DIR -B /tmp/b -DCMAKE_TOOLCHAIN_FILE=\$DEVKITPRO/cmake/WiiU.cmake -DCMAKE_BUILD_TYPE=Release -DCONTENT_DIR=/content ${OPT:+-DOLIVE_OPT=$OPT} ${RELEASE:+-DOLIVE_RELEASE=ON} ${VERSION:+-DOLIVE_VERSION=$VERSION} ${TITLE:+-DAPP_NAME=\"$TITLE\"} >/dev/null &&
  ninja -C /tmp/b 2>&1 | grep -E 'error|warning: ' | grep -v third_party | head -30; cp /tmp/b/$APP.wuhb /out/$NAME.wuhb && (cp /tmp/b/$APP.elf /out/$NAME.elf 2>/dev/null || true) && ls -la /out/$NAME.wuhb"
