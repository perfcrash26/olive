#!/usr/bin/env bash
# The Wii U Menu tile name and the splash commit (frontends/wiiu/CMakeLists.txt): configures the app in the build image for each case and
# checks the "Wii U tile:" line. Prints "tile: PASS" last.
set -uo pipefail
cd "$(dirname "$0")/../.."
D=(docker --context "${CTX:-desktop-linux}")
"${D[@]}" build -q -t olive-wiiu docker >/dev/null
out=$("${D[@]}" run --rm -v "$PWD:/src:ro" -w /src olive-wiiu bash -c '
t() { B=$(mktemp -d); cmake -G Ninja -S frontends/wiiu -B $B -DCMAKE_TOOLCHAIN_FILE=$DEVKITPRO/cmake/WiiU.cmake \
      -DCMAKE_BUILD_TYPE=Release -DCONTENT_DIR=/src/frontends/wiiu/content "$@" 2>&1 | sed -n "s/.*Wii U tile: //p"; }
echo "1:$(t)"
echo "2:$(t -DOLIVE_RELEASE=ON -DOLIVE_VERSION=Exp6.1)"
echo "3:$(t -DOLIVE_VERSION=Exp6.1)"
echo "4:$(t -DOLIVE_VERSION=Exp6.1_diag)"
echo "5:$(t -DOLIVE_RELEASE=ON -DOLIVE_VERSION=Exp6.1 -DAPP_NAME=olvx61)"
B=$(mktemp -d); echo "6:$(cmake -G Ninja -S frontends/wiiu -B $B -DCMAKE_TOOLCHAIN_FILE=$DEVKITPRO/cmake/WiiU.cmake \
      -DCMAKE_BUILD_TYPE=Release -DCONTENT_DIR=/src/frontends/wiiu/content -DOLIVE_COMMIT=1abc916 2>&1 | sed -n "s/.*olive commit: //p")"
')
echo "$out"
want=$'1:olive\n2:olive Exp6.1\n3:olive Exp6.1 diag\n4:olive Exp6.1 diag\n5:olvx61\n6:1abc916'
if [ "$out" = "$want" ]; then echo "tile: PASS"; else echo "tile: FAIL"; fi
