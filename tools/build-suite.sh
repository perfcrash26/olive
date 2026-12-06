#!/usr/bin/env bash
# Build the gate XBEs (tests/xbe/* and nxdk samples, Docker image xbox-nxdk) and assemble the suite content folder
# out/olive/suite: gates.txt, the XBEs, the oracle vectors, fs/. Used by tools/gate.sh and wiiu/olivesuite.
# usage: tools/build-suite.sh [--no-xbe]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="$(cd ../.. && pwd)/out/olive"
mkdir -p "$OUT/xbe" "$OUT/suite"
OWN="dbgtest fileio cpubench fpbench smc threads microbench"
SAMPLES="hello winapi_filefind winapi_drivelist hello++ led gamma gamma-fade sdl sdl_ttf sdl_image triangle mesh xaudio sdl_gamecontroller"
if [ "${1:-}" != "--no-xbe" ]; then
  docker --context "${CTX:-desktop-linux}" run --rm --platform linux/amd64 -v "$PWD/tests/xbe:/own:ro" \
    -v "$PWD/ref/nxdk/samples:/samples:ro" -v "$OUT/xbe:/out" xbox-nxdk sh -c "
    set -e
    for t in $OWN; do cp -r /own/\$t /tmp/\$t; done
    for t in $SAMPLES; do cp -r /samples/\$t /tmp/\$t; done
    for t in $OWN $SAMPLES; do
      (cd /tmp/\$t && make -j8 NXDK_DIR=\$NXDK_DIR >/tmp/\$t.log 2>&1) || { tail -20 /tmp/\$t.log; exit 1; }
      cp /tmp/\$t/bin/default.xbe /out/\$t.xbe
    done"
fi
rm -rf "$OUT/suite"; mkdir -p "$OUT/suite"
cp tests/gates/gates.txt tests/gates/gates-wiiu.txt "$OUT/suite/"; cp -R tests/gates/ref "$OUT/suite/ref"
docker run --rm -v "$PWD/tests/gates/fs:/fs:ro" -v "$OUT/suite:/out" -v "$PWD/tools/pack-fs.py:/p.py:ro" python:3-alpine python3 -I /p.py /fs /out/fs
for t in $OWN $SAMPLES; do cp "$OUT/xbe/$t.xbe" "$OUT/suite/"; done
cp "$OUT/replay-content/vectors.bin" "$OUT/suite/vectors.bin"  # the 60k-test console set
ls -la "$OUT/suite" | tail -n +2
