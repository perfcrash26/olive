#!/usr/bin/env bash
# Build and run the APU voice processor test on the PC (Docker, image olive-x86test)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  set -e
  export SF=/src/third_party/softfloat/source
  /src/tools/build-softfloat.sh
  g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-parameter -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -o /tmp/apu_test \
      \$(/src/tools/srcs.sh -p /src/ -s .cpp cpu jit machine gpu) /src/tests/apu/main.cpp /tmp/libsoftfloat.a
  /tmp/apu_test"
