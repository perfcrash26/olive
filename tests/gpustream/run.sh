#!/usr/bin/env bash
# Build and run the GPU stream hash test on the PC (Docker, image olive-x86test)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  set -e
  g++ -std=c++17 -O2 -g -Wall -Wextra -o /tmp/gpustream_test /src/tests/gpustream/main.cpp
  /tmp/gpustream_test"
