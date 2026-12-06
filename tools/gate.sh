#!/usr/bin/env bash
# Run the gates on the PC (Docker, image olive-x86test): tools/gate.sh [-v] [gate...]
# Content: out/olive/suite (assembled by tools/build-suite.sh). Exit status 0 = all gates passed.
set -euo pipefail
cd "$(dirname "$0")/.."
SUITE="$(cd ../../out/olive/suite && pwd)"
mkdir -p "$SUITE/../gate-shots"
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$SUITE:/suite:ro" -v "$SUITE/../gate-shots:/shots" -e OLIVE_GATE_SHOTS=/shots -e OLIVE_GATE_BUDGET -e OLIVE_AC97STA -e OLIVE_WAITFAST -e OLIVE_TRACE_VBLANK -e OLIVE_GPU_THREAD olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit core video gate) frontends/host/olive_gate; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && g++ -std=c++17 -pthread -O2 -g -Wall -Wextra -Wno-unused-parameter -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  g++ -pthread -o /tmp/xbox_gate \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  mkdir -p /tmp/work && /tmp/xbox_gate /suite /tmp/work $*
"
