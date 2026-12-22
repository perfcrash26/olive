#!/usr/bin/env bash
# Build the Wii U suite and run it in Cemu (console-faithful codegen image): tools/cemu-suite.sh [engines]
# engines: e.g. "jit" for a quick JIT-only pass (default: both). Prints the GATE / SUITE lines.
set -euo pipefail
. "$(dirname "$0")/host.sh"
cd "$(dirname "$0")/.."
ROOT="$(cd ../.. && pwd)"
SUITE="$ROOT/out/olive/suite"
CONTENT="$SUITE"
if [ -n "${1:-}" ]; then
  CONTENT="$ROOT/out/olive/suite-$1${OLIVE_CHK:+-$OLIVE_CHK}"; rm -rf "$CONTENT"; cp -R "$SUITE" "$CONTENT"; echo "$1" > "$CONTENT/engines.txt"
fi
SAPP="olivesuite${OLIVE_CHK:+-$OLIVE_CHK}"
tools/build-wiiu.sh olivesuite "$CONTENT" "" "$SAPP" >/dev/null
cd "$ROOT"
W="olivesuite cemu ${1:-all}"
C=""  # a host with the Cemu image (tools/host.sh); wait while all are busy
for i in $(seq 1 60); do C=$(cemu_claim "$W") && break; sleep 30; done
[ -n "$C" ] || { echo "CLAIM FAILED"; exit 1; }
CTX=${C% *}
for attempt in 1 2 3; do  # again only when Cemu died at startup (no app line: no test ran)
  R=$(CTX=$CTX NAME=olive-suite-cemu-$$ projects/olive/tools/run-cemu.sh out/olive/$SAPP.wuhb 1800) || true
  [ "$(sed -n 's/^app_lines=//p' "$R/summary.txt" 2>/dev/null)" = 0 ] || break
  echo "attempt $attempt: Cemu died at startup ($R), again"
done
docker --context "$CTX" rm -f olive-suite-cemu-$$ >/dev/null 2>&1 || true
cemu_release "${C#* }" >/dev/null || true  # a failed release (host asleep / marker gone) must not hide the result
echo "$R (host context $CTX)"
grep -a '\[olive\]' "$R/app-output.txt" | sed 's/.*\[olive\] //' | grep "GATE\|SUITE\|ENGINE\|  |\|hot\]\|top fall"
