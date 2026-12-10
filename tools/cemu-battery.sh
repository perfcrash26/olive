#!/usr/bin/env bash
# A battery (battery.cfg in the kit's content folder) through Cemu, every run in one container:
#   tools/cemu-battery.sh <kit.wuhb> <content-dir> <prep-command> [timeout per launch, s]
# prep-command: run once with CTX and NAME set, copies the game files / state into the container's SD card
#   (e.g. 'tools/cemu-prep.sh <fsroot> .../games/<game> .../<state dir>').
# Per launch: up to 3 attempts while Cemu dies at startup (app_lines=0); SHOT <name> lines become screenshots
# (shot-<name>.png). Output: out/runs/battery-<stamp>/ (run<n>.txt, shots, results.txt with every RESULT line).
# Claims a host (tools/host.sh) and releases it on exit. Check the results with tools/gate-check.py.
set -uo pipefail
. "$(dirname "$0")/host.sh"
cd "$(dirname "$0")/../../.."
APP="$1"; CONTENT="$2"; PREP="$3"; TMO="${4:-1800}"
N=$(grep -c '^run=' "$CONTENT/battery.cfg")
ID=$(sed -n 's/^battery=//p' "$CONTENT/battery.cfg" | head -1)
[ "$N" -gt 0 ] && [ -n "$ID" ] || { echo "no battery= / run= lines in $CONTENT/battery.cfg"; exit 2; }
C=""
for i in $(seq 1 60); do
  C=$(cemu_claim "olive cemu battery $ID") && break
  sleep 30
done
[ -n "$C" ] || { echo "CLAIM FAILED"; exit 1; }
CTX=${C% *}; CLAIM=${C#* }
export CTX NAME="olive-bat-$$"
D="docker --context $CTX"
trap 'cemu_release "$CLAIM" >/dev/null; $D rm -f "$NAME" >/dev/null 2>&1' EXIT
SD=/home/cemu/.local/share/Cemu/sdcard/wiiu/olive
$D rm -f "$NAME" >/dev/null 2>&1
$D run -d --name "$NAME" --platform linux/amd64 --shm-size 1g --init -e CEMU_CODEGEN_STRICT=1 \
  "$CEMU_IMAGE" sleep infinity >/dev/null || exit 1
$D exec -u 0 "$NAME" mkdir -p "$SD"
eval "$PREP" || { echo "prep failed"; exit 1; }
$D exec -u 0 "$NAME" sh -c "rm -f $SD/$ID.nxt $SD/$ID.pnd; touch $SD/battery-norelaunch; chown -R cemu $SD"
OUT="out/runs/battery-$(date +%Y%m%d-%H%M%S)-$ID"; mkdir -p "$OUT"
echo "battery $ID: $N runs on $CTX -> $OUT"
for n in $(seq 1 "$N"); do
  for attempt in 1 2 3; do
    # screenshots: SHOT lines in Cemu's log while the launch runs
    ( seen=""
      while sleep 1; do
        for s in $($D exec "$NAME" sh -c 'grep -ao "\[olive\] SHOT [A-Za-z0-9_.-]*" /home/cemu/.local/share/Cemu/log.txt 2>/dev/null' | awk '{print $3}'); do
          case " $seen " in *" $s "*) continue;; esac
          seen="$seen $s"
          $D exec "$NAME" sh -c "DISPLAY=:99 import -window root /tmp/shot.png" >/dev/null 2>&1 && $D cp "$NAME:/tmp/shot.png" "$OUT/shot-$n-$s.png" >/dev/null 2>&1
        done
      done ) & SHOTS=$!
    R=$(projects/olive/tools/run-cemu.sh "$APP" "$TMO")
    kill $SHOTS 2>/dev/null; wait $SHOTS 2>/dev/null
    lines=$(sed -n 's/^app_lines=//p' "$R/summary.txt" 2>/dev/null)
    [ "${lines:-0}" -gt 0 ] && break
    echo "  run $n attempt $attempt: Cemu died at startup ($R), again"
  done
  grep -a '\[olive\]' "$R/app-output.txt" | sed 's/.*\[olive\] /[olive] /' > "$OUT/run$n.txt"
  cp "$R/screenshot.png" "$OUT/end-$n.png" 2>/dev/null
  res=$(grep -a '\[olive\] RESULT' "$OUT/run$n.txt")
  if [ -n "$res" ]; then echo "$res" | sed 's/^\[olive\] //' | tee -a "$OUT/results.txt" | sed "s/^/  run $n: /" | cut -c1-200
  else echo "  !! run $n: no RESULT ($(sed -n 's/^result=//p' "$R/summary.txt"); timeout or crash)" | tee -a "$OUT/results.txt"; fi
done
echo "$OUT"
