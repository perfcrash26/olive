#!/usr/bin/env bash
# Host test of the native Bink module (src/host/bink/bink_native.cpp) on a real .bik: decodes frames through the same hooks
# the natives call, with tables built like Halo's Bink builds them (0x1bbb50), and writes PPM frames.
#   tests/bink/run.sh <file.bik> <frames> [ppm frame list, comma separated]
set -euo pipefail
cd "$(dirname "$0")/../.."
WS="$(cd ../.. && pwd)"
IMG=olive-bink-host:1
if ! docker --context "${CTX:-desktop-linux}" image inspect "$IMG" >/dev/null 2>&1; then
  T="$(mktemp -d)"; cp tests/bink/Dockerfile "$T/"; cp "$WS/scratch/ffsrc/ffmpeg-6.1.2.tar.xz" "$T/"
  docker --context "${CTX:-desktop-linux}" build -q -t "$IMG" "$T" >&2; rm -rf "${T:?}"
fi
BIK="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
OUT="$WS/out/olive/bink-host"; mkdir -p "$OUT"
docker --context "${CTX:-desktop-linux}" run --rm -e BINK_START -v "$PWD:/src:ro" -v "$BIK:/in.bik:ro" -v "$OUT:/out" "$IMG" bash -c "
  g++ -std=c++17 -O2 -Wall -DOLIVE_FFMPEG=1 -I/src/src -I/opt/ffmpeg/include /src/tests/bink/bink_host.cpp /src/src/host/bink/bink_native.cpp \
      -L/opt/ffmpeg/lib -lavcodec -lavutil -lm -lpthread -o /tmp/bink_host && /tmp/bink_host /in.bik $2 /out ${3:-}"
