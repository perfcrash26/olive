#!/usr/bin/env bash
# Build and run the splash text test on the PC (Docker, image olive-x86test). Prints "splash: PASS" / "FAIL" last.
set -euo pipefail
cd "$(dirname "$0")/../.."
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" olive-x86test bash -c "
  g++ -std=c++17 -O2 -Wall -I/src/frontends/wiiu -o /tmp/splash_test /src/tests/splash/main.cpp && /tmp/splash_test"
