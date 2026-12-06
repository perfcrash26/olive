#!/usr/bin/env bash
# Build (once) the Docker image tools/build-wiiu.sh uses: wut-tools:latest + FFmpeg's bink decoder.
#   tools/ffmpeg/image.sh [--force]     prints the image name
# The image tag carries a hash of this folder, so a change to the recipe builds a new image.
set -euo pipefail
cd "$(dirname "$0")"
WS="$(cd ../../../.. && pwd)"
H=$(cat Dockerfile build-ffmpeg-bink.sh | sha256sum 2>/dev/null || shasum -a 256 Dockerfile build-ffmpeg-bink.sh | shasum -a 256)
IMG="olive-wut-ffmpeg:${H:0:12}"
CTX_DOCKER="${CTX:-desktop-linux}"
if [[ "${1:-}" == --force ]] || ! docker --context "$CTX_DOCKER" image inspect "$IMG" >/dev/null 2>&1; then
  T="$(mktemp -d)"
  cp Dockerfile build-ffmpeg-bink.sh "$T/"
  [[ -f "$WS/scratch/ffsrc/ffmpeg-6.1.2.tar.xz" ]] && cp "$WS/scratch/ffsrc/ffmpeg-6.1.2.tar.xz" "$T/"
  docker --context "$CTX_DOCKER" build -q -t "$IMG" "$T" >&2
  rm -rf "${T:?}"
fi
echo "$IMG"
