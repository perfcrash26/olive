#!/usr/bin/env bash
# Offline tier-2 unit harness (frontends/host/olive_unit.cpp): compile-time facts about a game's units without a run.
#   tools/unit.sh file.xbe funcprof.txt [--entries a,b,..] [--top N] [--vblanks V] [--quiet] [--tier1] [--noguard [--guard-keep a,b]]
# (olive_unit.cpp's header); WORDSCLS lines feed tools/costmodel.py
# funcprof.txt: olive_run with OLIVE_FUNCPROF=<file>. Builds in olive-ppctest, runs under qemu-ppc (the backend emits
# PowerPC). Refusal details (OLIVE_FUNIT_WHY) go to stderr.
set -euo pipefail
trap 'echo "!! tools/unit.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/.."
abs() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
X=$(abs "$1"); P=$(abs "$2"); shift 2
echo "--> build olive_unit (olive-ppctest)" >&2
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$X:/in/game.xbe:ro" -v "$P:/in/funcprof.txt:ro" olive-ppctest bash -c "
  set -e
  export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750 >/dev/null
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_unit; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  \$CXX -o /tmp/olive_unit \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  echo '--> run' >&2
  qemu-ppc -cpu 750 /tmp/olive_unit /in/game.xbe /in/funcprof.txt $*
"
