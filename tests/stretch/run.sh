#!/usr/bin/env bash
# Build and run the audio stretcher test on the PC (Docker, image olive-x86test)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  set -e
  g++ -std=c++17 -O2 -g -Wall -Wextra -o /tmp/stretch_test /src/frontends/wiiu_common/audio_stretch.cpp /src/tests/stretch/main.cpp
  /tmp/stretch_test"
