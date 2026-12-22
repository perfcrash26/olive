#!/usr/bin/env bash
# The slow rows tools/check-all.sh samples (run before an Exp# build, or when the JIT backend changed a lot):
#   replayjit: every oracle vector through the tier-2 backend (check-all runs 10 per form; this: all, ~9 min)
#   game interp: the gate's qemu game run with the interpreter as the reference instead of tier 1 (~3.5 min), every
#     native on (natives that charge their routine's exact count keep emulated time as the interpreter's)
# Prints one line per row and PASS / FAIL at the end.
set -uo pipefail
cd "$(dirname "$0")/.."
G=${OLIVE_GAMES:?set OLIVE_GAMES to the folder of game dumps}
fail=0
row() { printf '%-14s %s\n' "$1" "$2"; }
check() {  # name, output, pattern
    if echo "$2" | grep -qE "$3"; then row "$1" "ok   $2"; else row "$1" "FAIL $2"; fail=1; fi
}
echo "--> replayjit, all vectors"
out=$(tests/ppc/run.sh replay t2:0 2>&1 | grep -E "^REPLAYJIT run|^REPLAYJIT: " | tr "\n" " ")
check "replayjit all" "$out" "REPLAYJIT run ([0-9]+) pass \1 fail 0 .*REPLAYJIT: PASS"
echo "--> game run, interpreter against tier 2"
out=$(tools/gamerun.sh "$G/mvc2/cdrom0" 3000 --state "$G/mvc2-sfx1st" --presses "$G/mvc2-qemu/presses.txt" --base interp 2>&1 |
      grep -E "^GAMERUN (frames|audio|b \[jit\] funit ir:)|^GAMERUN: " | tr "\n" " ")
check "game interp" "$out" "units .*frames identical .*audio identical .*GAMERUN: SAME"
[ $fail = 0 ] && echo PASS || echo FAIL
exit $fail
