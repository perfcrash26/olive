#!/usr/bin/env bash
# The Bink 1 detector (src/hle/bink_detect.cpp) on real XBEs: tests/bink/detect_test.cpp, built for PowerPC and run
# under qemu-ppc (olive-ppctest), as the console runs it.
#   tests/bink/detect.sh <games dir: <game>/cdrom0/...xbe>     prints "BINKDETECT: PASS" / "FAIL"
set -euo pipefail
cd "$(dirname "$0")/../.."
G="$(cd "$1" && pwd)"
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$G:/games:ro" olive-ppctest bash -c "
  powerpc-linux-gnu-g++ -static -std=c++17 -O2 -Wall -Wextra -mcpu=750 -I/src/src -o /tmp/detect_test /src/tests/bink/detect_test.cpp \
      /src/src/hle/bink_detect.cpp && qemu-ppc -cpu 750 /tmp/detect_test /games"
