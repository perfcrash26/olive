#!/usr/bin/env bash
# Function map report (function-unit compiler step 1): build the host olive_funcs and run it in Docker.
#   tools/funcs.sh file.xbe funcprof.txt [--samples console.log] [--top N]
# funcprof.txt: olive_run with OLIVE_FUNCPROF=<file> (exact per-instruction executions and call targets).
set -euo pipefail
cd "$(dirname "$0")/.."
abs() { echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; }
X=$(abs "$1"); P=$(abs "$2"); shift 2
ARGS=(); MOUNTS=()
while [ $# -gt 0 ]; do
  if [ "$1" = --samples ]; then S=$(abs "$2"); MOUNTS+=(-v "$S:/in/samples.log:ro"); ARGS+=(--samples /in/samples.log); shift 2
  else ARGS+=("$1"); shift; fi
done
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$X:/in/game.xbe:ro" -v "$P:/in/funcprof.txt:ro" "${MOUNTS[@]}" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh >/dev/null
  g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -o /tmp/olive_funcs \
      \$(/src/tools/srcs.sh -p /src/ -s .cpp cpu jit machine gpu) /src/frontends/host/olive_funcs.cpp /tmp/libsoftfloat.a
  /tmp/olive_funcs /in/game.xbe /in/funcprof.txt ${ARGS[*]:-}
"
