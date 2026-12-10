#!/usr/bin/env bash
# Runs a Wii U app (.wuhb / .rpx) in the console-faithful Cemu image (codegen core 1, strict wrong-core hang) on a
# Docker host. usage: CTX=<context> projects/olive/tools/run-cemu.sh path/to/app.wuhb [timeout]
# Claim the host first (tools/host.sh). Results land in out/runs/.
set -euo pipefail
. "$(dirname "$0")/host.sh"
cd "$(dirname "$0")/../../.."
APP="$1"; TIMEOUT="${2:-180}"
CTX="${CTX:?set CTX to the Docker context of a Cemu host}"; D="docker --context $CTX"
NAME="${NAME:-olive-cemu}"
IMAGE="$CEMU_IMAGE"
$D inspect "$NAME" >/dev/null 2>&1 || \
  $D run -d --name "$NAME" --platform linux/amd64 --shm-size 1g --init -e CEMU_CODEGEN_STRICT=1 "$IMAGE" sleep infinity >/dev/null
$D cp "$APP" "$NAME:/apps/$(basename "$APP")"
RUN_ID="$(date +%Y%m%d-%H%M%S)-olive-cemu"
$D exec -e CEMU_CODEGEN_STRICT=1 "$NAME" cemu-run "/apps/$(basename "$APP")" --timeout "$TIMEOUT" --until "${UNTIL:-CEMU_RUN_DONE}" --run-id "$RUN_ID" >/dev/null 2>&1 || true
mkdir -p out/runs; $D cp "$NAME:/runs/$RUN_ID" "out/runs/$RUN_ID" >/dev/null
echo "out/runs/$RUN_ID"
