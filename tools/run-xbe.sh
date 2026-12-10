#!/usr/bin/env bash
# Build the host olive_run and run an XBE: tools/run-xbe.sh path/to/file.xbe [max-million-instructions]
set -euo pipefail
cd "$(dirname "$0")/.."
X="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
docker --context "${CTX:-desktop-linux}" run --rm -e OLIVE_TRACE_VBLANK -e OLIVE_TRACE_NV2A -e OLIVE_TRACE_PGRAPH -e OLIVE_PCM_HASH -v "$PWD:/src:ro" -v "$(dirname "$X"):/xbe" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh
  g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -o /tmp/olive_run \
      \$(/src/tools/srcs.sh -p /src/ -s .cpp cpu jit machine gpu) /src/frontends/host/olive_run.cpp /tmp/libsoftfloat.a
  cd /xbe && /tmp/olive_run /xbe/$(basename "$X") ${*:2}
"
