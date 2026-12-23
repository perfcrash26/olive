#!/usr/bin/env bash
# Build a Wii U app inside the build image (docker/Dockerfile), from the repo root mounted at /src:
#   tools/build-app.sh [app] [content-dir] [tile title] [out-name]        -> out/<out-name>.wuhb (and .elf)
# app: olive (default) = frontends/wiiu, olivesuite = frontends/wiiu_suite, x86replay = tests/wiiu,
#      others = tests/console/<name>
# content-dir: bundled as /vol/content (a game's default.xbe and markers); default frontends/wiiu/content, the play
#      build (game menu; games on the SD card). Title: the Wii U Menu tile (olive only; default "olive").
# Environment: RELEASE=1 (no logging), VERSION=Exp5 (game menu version), COMMIT= (splash; tools/build-wiiu.sh sets it),
#      OPT=-O3 (olive libraries' optimization, default -O2), OUT=<dir> (default out/).
set -euo pipefail
cd "$(dirname "$0")/.."
APP="${1:-olive}"; CONTENT="${2:-frontends/wiiu/content}"; TITLE="${3:-}"; NAME="${4:-$APP}"
CONTENT="$(cd "$CONTENT" && pwd)"; OUT="${OUT:-$PWD/out}"; mkdir -p "$OUT"
case "$APP" in olive) DIR=frontends/wiiu ;; olivesuite) DIR=frontends/wiiu_suite ;; x86replay) DIR=tests/wiiu ;; *) DIR=tests/console/$APP ;; esac
B=/tmp/build-$NAME
cmake -G Ninja -S "$DIR" -B "$B" -DCMAKE_TOOLCHAIN_FILE="$DEVKITPRO/cmake/WiiU.cmake" -DCMAKE_BUILD_TYPE=Release \
      -DCONTENT_DIR="$CONTENT" ${OPT:+-DOLIVE_OPT=$OPT} ${RELEASE:+-DOLIVE_RELEASE=ON} ${VERSION:+-DOLIVE_VERSION=$VERSION} ${COMMIT:+-DOLIVE_COMMIT=$COMMIT} \
      ${TITLE:+"-DAPP_NAME=$TITLE"} ${CAFEGLSL_ROOT:+-DCAFEGLSL_ROOT=$CAFEGLSL_ROOT} >/dev/null
ninja -C "$B" 2>&1 | grep -E 'error|warning: ' | grep -v third_party | head -30 || true
cp "$B/$APP.wuhb" "$OUT/$NAME.wuhb"
cp "$B/$APP.elf" "$OUT/$NAME.elf" 2>/dev/null || true
ls -la "$OUT/$NAME.wuhb"
