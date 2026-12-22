#!/usr/bin/env bash
# Build and run the PVIDEO (video overlay) register model test on the PC (Docker, image olive-x86test): Nv2a with
# the gpu sources. Prints "pvideo: PASS" / "FAIL".
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh >/dev/null
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) tests/pvideo/main; do echo \$s; done |
    xargs -P4 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && g++ -std=c++17 -pthread -O2 -g -w -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  g++ -pthread -o /tmp/pvideo_test \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  /tmp/pvideo_test"
