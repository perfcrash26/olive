#!/usr/bin/env bash
# Build and run the texture decode test on the PC (Docker, image olive-x86test)
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  g++ -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -I/src/src -o /tmp/texdecode /src/tests/texdecode/main.cpp \
      /src/src/common/log.cpp \$(/src/tools/srcs.sh -p /src/ -s .cpp video) && /tmp/texdecode"
