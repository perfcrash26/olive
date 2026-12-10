#!/usr/bin/env bash
# The whole gate set for a cleanup step (scratch/olive-cleanup-plan.md: behaviour-neutral, bit for bit):
#   tools/check-all.sh [quick]
# settings and title-name checks, texdecode, APU, PPC encodings, PC gates, PPC replay / fuzz / gates (JIT), the Cemu MvC2 check (display + audio hash,
# no JIT code-cache flushes), the Cemu suite (JIT).
# quick: skips the Cemu suite. Prints one summary line per gate and PASS / FAIL at the end.
set -uo pipefail
. "$(dirname "$0")/host.sh"
cd "$(dirname "$0")/.."
WS="$(cd ../.. && pwd)"
G=${OLIVE_GAMES:?set OLIVE_GAMES to the folder of game dumps}
fail=0
row() { printf '%-14s %s\n' "$1" "$2"; }
check() { if echo "$2" | grep -qE "$3"; then row "$1" "ok   $(echo "$2" | tail -1 | cut -c1-110)"; else row "$1" "FAIL $(echo "$2" | tail -1 | cut -c1-110)"; fail=1; fi; }

out=$(tools/check-settings.sh 2>&1 | tail -1)
check "settings" "$out" "SETTINGS .*: ok"
out=$(tools/check-titles.sh 2>&1 | tail -1)  # no title names outside src/titles
check "titles" "$out" "TITLES .*: ok"
out=$(tests/texdecode/run.sh 2>&1 | grep -E "^texdecode:")
check "texdecode" "$out" ", 0 differ: PASS"
out=$(tests/apu/run.sh 2>&1 | tail -1)
check "apu" "$out" "^apu: PASS"
out=$(tests/stretch/run.sh 2>&1 | tail -1)
check "stretch" "$out" "^stretch: PASS"
out=$(tests/ppc/run.sh encodings 2>&1 | tail -1)
check "ppc encodings" "$out" "encodings, 0 mismatches"
out=$(tools/gate.sh 2>&1 | grep -E "SUITE")
check "pc gates" "$out" "SUITE 35/35 passed"
out=$(tests/ppc/run.sh 2>&1 | grep -E "REPLAY")
check "ppc replay" "$out" "REPLAY run ([0-9]+) pass \1 fail 0"
out=$(tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")
check "ppc fuzz" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_VIEWS=1 tests/ppc/run.sh fuzz 2000 2>&1 | grep -E "^FUZZ [0-9]+ blocks|fault outside")  # fastmem window views (H1)
check "ppc fuzz views" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_MMX=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")
check "ppc fuzz mmx" "$out" ", 0 differ"
out=$(tests/ppc/run.sh gates -e jit 2>&1 | grep -E "SUITE")
check "ppc gates" "$out" "SUITE 35/35 passed"
CHK="${OLIVE_CHK:-olivechk}"  # app name: parallel trees (agent worktrees) set their own, they share out/olive
rm -f "$WS/out/olive/$CHK.wuhb"  # a failed build must not leave the previous app to be checked
tools/build-wiiu.sh olive "$G/mvc2-rtton" "olive check" "$CHK" >/dev/null 2>&1 || true
full=$("$WS/scratch/olive-cemu-check.sh" out/olive/$CHK.wuhb 900 2>&1)
out=$(echo "$full" | grep -E "OLIVE DONE|CLAIM")
# the audio hash covers a fixed 576000 words (the old whole-run hash flaked by one 64-word chunk); ac97sta and
# waitfast defaults since 2026-12-01 (before: 4a1ca65b over the whole run)
# display hash@361: two values from run to run with the same binary (timing in Cemu: which of two frames is on screen
# at vblank 361; seen 2026-12-04..06 on unchanged builds: 0adcc758 / 873172ca, the console's v361 never varies), so
# either passes; any third value fails
check "cemu mvc2" "$out" "hash@361 (0adcc758|873172ca) apu b20d0719"
# JIT code-cache flushes in that run (Cemu has 16 MB, the console 32): code growth that thrashes the cache passed
# every other gate once (batch b1x: an inline x87 commit per bail point, 0.5 fps on the console)
run=$(echo "$full" | sed -n 's/^run: //p' | tail -1)
nl=$(grep -ac "\[olive\] JIT blocks" "$WS/$run/cemu-log.txt" 2>/dev/null)
fl=$(grep -ah "\[olive\] JIT blocks" "$WS/$run/cemu-log.txt" 2>/dev/null | grep -o "flushes=+[0-9]*" | awk -F+ '{s += $2} END {print s + 0}')
check "jit flushes" "JIT code-cache flushes ${fl:-?} in ${nl:-0} lines" "flushes 0 in [1-9][0-9]* lines"
if [ "${1:-}" != quick ]; then
  out=$(tools/cemu-suite.sh jit 2>&1 | grep -E "^SUITE")
  check "cemu suite" "$out" "SUITE ([0-9]+)/\1 passed"
fi
[ $fail = 0 ] && echo "PASS" || echo "FAIL"
exit $fail
