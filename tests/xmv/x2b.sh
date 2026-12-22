#!/usr/bin/env bash
# X2b harness from the host: tests/xmv/x2b-run.sh in the olive-ppctest image with FFmpeg for PPC (bink, wmv2: the one
# tests/xmv/qemu.sh builds and caches in out/olive/xmv-qemu/ffppc). Logs: out/olive/xmv-qemu/x2b-<run>.log.
#   tests/xmv/x2b.sh <game dir: cdrom0 [hdd0]> <M instructions> <join vblank> [xbe, default default.xbe] [markers]
set -euo pipefail
trap 'echo "!! tests/xmv/x2b.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/../.."
GAME="$(cd "$1" && pwd)"; LIM=$2; J=$3; XBE=${4:-default.xbe}; MK=${5:-xmvconv}
WS="$(cd ../.. && pwd)"; OUT="$WS/out/olive/xmv-qemu"; mkdir -p "$OUT"
[ -f "$OUT/ffppc/lib/libavcodec.a" ] || { echo "no FFmpeg for PPC in $OUT/ffppc: run tests/xmv/qemu.sh once"; exit 2; }
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$OUT/ffppc:/ff:ro" -v "$OUT:/out" -v "$GAME:/game:ro" olive-ppctest \
  bash /src/tests/xmv/x2b-run.sh "$LIM" "$XBE" "$J" "$MK"
