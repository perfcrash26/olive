#!/usr/bin/env bash
# Workspace wrapper around tools/build-app.sh: builds the image (docker/Dockerfile, cached after the first time) and
# runs the build in it with any content folder, writing to the workspace's out/olive (kits and scripts expect that).
#   tools/build-wiiu.sh olive|olivesuite|x86replay|<console test> <content-dir> [title] [out-name]
# Environment: RELEASE=1, VERSION=Exp5, OPT=-O3 (tools/build-app.sh); CTX= docker context (default desktop-linux);
#   IMG= another image; CAFEGLSL_DIR=<dir> mounts a local CafeGLSL build over the image's.
set -euo pipefail
cd "$(dirname "$0")/.."
APP="$1"; CONTENT="$(cd "$2" && pwd)"; TITLE="${3:-}"; NAME="${4:-$1}"
OUT="$(cd ../.. && pwd)/out/olive"
D=(docker --context "${CTX:-desktop-linux}")
IMG="${IMG:-olive-wiiu}"
[[ "$IMG" == olive-wiiu ]] && "${D[@]}" build -q -t olive-wiiu docker >/dev/null
CG=(); [[ -n "${CAFEGLSL_DIR:-}" ]] && CG=(-v "$(cd "$CAFEGLSL_DIR" && pwd):/cafeglsl:ro" -e CAFEGLSL_ROOT=/cafeglsl)
"${D[@]}" run --rm -v "$PWD:/src:ro" -v "$CONTENT:/content:ro" -v "$OUT:/out" -e OUT=/out \
  -e RELEASE="${RELEASE:-}" -e VERSION="${VERSION:-}" -e OPT="${OPT:-}" -e COMMIT="${COMMIT:-$(git rev-parse --short=7 HEAD 2>/dev/null)$(git diff --quiet HEAD 2>/dev/null || echo -dirty)}" "${CG[@]}" "$IMG" \
  tools/build-app.sh "$APP" /content "$TITLE" "$NAME"
