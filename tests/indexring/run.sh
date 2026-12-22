#!/usr/bin/env bash
# Build and run the index ring test (D2 step 1a) on the PC (Docker, image olive-x86test)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  set -e
  g++ -std=c++17 -O2 -g -Wall -Wextra -pthread -fsanitize=thread -I/src/src -o /tmp/indexring_test /src/tests/indexring/main.cpp
  /tmp/indexring_test"
