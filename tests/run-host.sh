#!/usr/bin/env bash
# Build the native oracle + host replay and run them. Needs an x86 Docker host (native i386 execution).
# usage: tests/run-host.sh [tests-per-form] [seed] [max-fail-logs]   (env CTX = docker context, default desktop-linux)
set -euo pipefail
cd "$(dirname "$0")/.."
CTX="${CTX:-desktop-linux}"
D="docker --context $CTX"
$D image inspect olive-x86test >/dev/null 2>&1 || $D build -q -t olive-x86test tests >/dev/null
mkdir -p ../../out/olive
$D run --rm --platform linux/amd64 -v "$PWD:/src:ro" -v "$PWD/../../out/olive:/out" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh
  cd /tmp
  gcc -m32 -static -no-pie -O1 -Wall -o /tmp/gen /src/tests/oracle/gen.c
  g++ -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -o /tmp/replay \
      \$(/src/tools/srcs.sh -p /src/ -s .cpp cpu) /src/tests/replay/replay.cpp /src/tests/replay/main_host.cpp \
      /tmp/libsoftfloat.a
  /tmp/gen ${1:-100} ${2:-12345} > /out/vectors.bin
  ls -la /out/vectors.bin
  /tmp/replay /out/vectors.bin ${3:-40}
"
