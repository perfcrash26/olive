#!/usr/bin/env bash
# The whole gate set for a cleanup step (scratch/olive-cleanup-plan.md: behaviour-neutral, bit for bit):
#   tools/check-all.sh [quick]
# settings and title-name checks, texdecode, APU, PPC encodings, PC gates, PPC replay / fuzz (tier 1, IR, IR stress) / gates (JIT), the Cemu MvC2 check (display + audio hash,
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
out=$(tests/oncore/run.sh 2>&1 | tail -1)
check "oncore" "$out" "^oncore: PASS"
out=$(tests/flushat/run.sh 2>&1 | tail -1)  # run key jitflush: when the one flush happens
check "flushat" "$out" "^flushat: PASS"
out=$(tests/framebound/run.sh 2>&1 | tail -1)  # marker gpuframes2: which vblank the parser waits for
check "framebound" "$out" "^framebound: PASS"
out=$(tests/gpustream/run.sh 2>&1 | tail -1)  # D1a: the GPU backend stream hash
check "gpustream" "$out" "^gpustream: PASS"
out=$(tests/tools/run.sh samples 2>&1 | grep -E "^SAMPLES: ")  # the sampler analysis (tools/samples.py) on hand-made logs
check "tools samples" "$out" "SAMPLES: PASS"
out=$(tests/tools/run.sh costmodel 2>&1 | grep -E "^COSTMODEL: ")  # the cost model's fit (tools/costmodel.py) on hand-made data
check "tools costmodel" "$out" "COSTMODEL: PASS"
out=$(tests/tools/run.sh framecompare 2>&1 | grep -E "^FRAMECOMPARE: ")  # D1d: tools/frame-compare.py on hand-made frames
check "tools framecompare" "$out" "FRAMECOMPARE: PASS"
out=$(tests/frameshot/run.sh 2>&1 | tail -1)  # D1d: the flip's colour surface kept (FrameShot) and read back by frame-compare
check "frameshot" "$out" "^FRAMESHOT: PASS"
out=$(tests/pvideo/run.sh 2>&1 | tail -1)  # the video overlay registers (STOP releases the buffers; EnableOverlay(FALSE) ends)
check "pvideo" "$out" "pvideo: PASS"
out=$(tests/tile/run.sh 2>&1 | tail -1)  # the Wii U Menu tile: olive Exp# / olive Exp# diag / olive / a kit's own name
check "tile" "$out" "tile: PASS"
out=$(tests/splash/run.sh 2>&1 | tail -1)  # the splash text: version line (release / diag / dev), every line fits
check "splash" "$out" "splash: PASS"
out=$(tests/indexring/run.sh 2>&1 | tail -1)  # D2: the host index ring (order, wrap, full, sequence, threads; TSan)
check "indexring" "$out" "^INDEXRING: PASS"
out=$(tests/ppc/run.sh encodings 2>&1 | tail -1)
check "ppc encodings" "$out" "encodings, 0 mismatches"
out=$(tools/gate.sh 2>&1 | grep -E "SUITE")
check "pc gates" "$out" "SUITE 35/35 passed"
out=$(tests/ppc/run.sh replay t1 2>&1 | grep -E "REPLAY run")
check "ppc replay" "$out" "REPLAY run ([0-9]+) pass \1 fail 0"
out=$(tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")
check "ppc fuzz" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_VIEWS=1 tests/ppc/run.sh fuzz 2000 2>&1 | grep -E "^FUZZ [0-9]+ blocks|fault outside")  # fastmem window views (H1)
check "ppc fuzz views" "$out" ", 0 differ"
# the console's store code (code protection: bare stores), masked, then both tiers unmasked (marker nomask)
out=$(OLIVE_FUZZ_FASTMEM=1 OLIVE_FUZZ_PROTECT=1 tests/ppc/run.sh fuzz 2000 2>&1 | grep -E "^FUZZ [0-9]+ blocks|fault outside")
check "ppc fuzz bare" "$out" ", 0 differ"
out=$( (OLIVE_JIT_NOMASK=1 OLIVE_FUZZ_FASTMEM=1 OLIVE_FUZZ_PROTECT=1 tests/ppc/run.sh fuzz 2000;
        OLIVE_FUZZ_IR=1 OLIVE_JIT_NOMASK=1 OLIVE_FUZZ_FASTMEM=1 OLIVE_FUZZ_PROTECT=1 tests/ppc/run.sh fuzz 2000) 2>&1 |
       grep -cE "^FUZZ nomask: [1-9][0-9]* mirror|^FUZZ [0-9]+ blocks .*, 0 differ")
check "ppc fuzz nomask" "$out" "^4$"
out=$(tests/ppc/run.sh memfast 2>&1 | grep -E "^MEMFAST: " | sort | uniq -c | tr -s ' ')  # every access form inline on RAM, mirror, kernel window, views
check "ppc memfast" "$out" "^ 2 MEMFAST: PASS$"
out=$(OLIVE_JIT_NOMASK=1 tests/ppc/run.sh memfast 2>&1 | grep -E "^MEMFAST: " | sort | uniq -c | tr -s ' ')  # the same, unmasked (the console default)
check "ppc memfast nomask" "$out" "^ 2 MEMFAST: PASS$"
out=$(OLIVE_JIT_NOMASK=1 OLIVE_JIT_MIRRORKEEP=1 tests/ppc/run.sh memfast 2>&1 | grep -E "^MEMFAST: " | sort | uniq -c | tr -s ' ')  # unmasked, mirror sites patched only (marker mirrorkeep)
check "ppc memfast keep" "$out" "^ 2 MEMFAST: PASS$"
out=$(OLIVE_JIT_NOMASK=1 OLIVE_JIT_T2MASK=1 tests/ppc/run.sh memfast 2>&1 | grep -E "^MEMFAST: " | sort | uniq -c | tr -s ' ')  # the console default with views: tier 1 unmasked, tier 2 masked
check "ppc memfast t2mask" "$out" "^ 2 MEMFAST: PASS$"
out=$(tests/ppc/run.sh apiskip 2>&1 | grep -E "^APISKIP: ")  # API skips: inputs-same, clear sites, the return-site memo, both tiers
check "ppc apiskip" "$out" "^APISKIP: PASS$"
out=$(tests/ppc/run.sh sqrt 2>&1 | grep -E "^sqrt: ")  # E2: the fast exact fsqrt against softfloat
check "ppc sqrt" "$out" " 0 differ, 0 refused: PASS$"
out=$(tests/ppc/run.sh fastcopy 2>&1 | grep -E "^FASTCOPY ")  # fast_copy / fast_move against memcpy / memmove
check "ppc fastcopy" "$out" "^FASTCOPY [1-9][0-9]* checks, 0 fail$"
out=$(tests/ppc/run.sh callwatch 2>&1 | grep -E "^CALLWATCH: ")  # the call watch (API-skip candidates, src/test/call_watch.h)
check "ppc callwatch" "$out" "^CALLWATCH: PASS$"
out=$(tests/ppc/run.sh natdeps 2>&1 | grep -E "^NATDEPS: " | sort | uniq -c | tr -s ' ')  # natives' call trees: plain RAM, code protection, views
check "ppc natdeps" "$out" "^ 3 NATDEPS: PASS$"
out=$(tests/ppc/run.sh natcheck 2>&1 | grep -E "^NATCHECK: ")  # the native self-check: a page-filled view, the machine's Memory untouched
check "ppc natcheck" "$out" "^NATCHECK: PASS$"
out=$(tests/ppc/run.sh runend 2>&1 | grep -E "^RUNEND: ")  # how a battery run ends (bench/run_end.h)
check "ppc runend" "$out" "^RUNEND: PASS$"
out=$(tests/ppc/run.sh lookup 2>&1 | grep -E "^LOOKUP: ")  # the dispatcher's lookup counters: why it ran, direct-slot collisions
check "ppc lookup" "$out" "^LOOKUP: PASS$"
out=$(tests/ppc/run.sh offcpu 2>&1 | grep -E "^OFFCPU: ")  # off-CPU sample decoding (frontends/wiiu/bench/off_cpu.h)
check "ppc offcpu" "$out" "^OFFCPU: PASS$"
out=$(tests/ppc/run.sh mixsched 2>&1 | grep -E "^MIXSCHED: ")  # the cache-pressure mode's call order
check "ppc mixsched" "$out" "^MIXSCHED: PASS$"
out=$(tests/ppc/run.sh mixrun 2>&1 | grep -E "^MIXRUN: ")  # the cache-pressure mode's core: routines in a mix, both tiers
check "ppc mixrun" "$out" "^MIXRUN: PASS$"
out=$(OLIVE_FUZZ_MMX=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")
check "ppc fuzz mmx" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_IR=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")  # function units through the IR backend
check "ppc fuzz ir" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_IR=1 OLIVE_FUNIT_STRESS=7 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")  # and its stress modes
check "ppc fuzz ir st" "$out" ", 0 differ"
out=$(OLIVE_FUZZ_IR=1 OLIVE_FUZZ_MMX=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks")  # MMX through the IR
check "ppc fuzz ir mmx" "$out" ", 0 differ"
out=$(tests/ppc/run.sh irpass 3000 2>&1 | grep -E "^IRPASS: ")  # tier-2 IR passes in isolation (IR interpreter)
check "ppc irpass" "$out" "IRPASS: PASS"
out=$(tests/ppc/run.sh replay ir 2>&1 | grep -E "^REPLAYIR: ")  # oracle vectors through tier 2's front end + run_ir
check "ppc replayir" "$out" "REPLAYIR: PASS"
out=$(tests/ppc/run.sh edges 2>&1 | grep -E "^EDGES: ")  # hand-picked lift edge cases, IR and Jit vs the interpreter
check "ppc edges" "$out" "EDGES: PASS"
out=$(tests/ppc/run.sh replay t2 2>&1 | grep -E "^REPLAYJIT: ")  # the same vectors through the backend, 10 per form
check "ppc replayjit" "$out" "REPLAYJIT: PASS"
out=$(tests/ppc/run.sh flagslive 2>&1 | grep -E "^FLAGSLIVE: ")  # tier 1's flag scan against brute force
check "ppc flagslive" "$out" "FLAGSLIVE: PASS"
out=$(tests/ppc/run.sh seam 2>&1 | grep -E "^SEAM: ")  # tier 1 <-> unit boundaries against the interpreter
check "ppc seam" "$out" "SEAM: PASS"
out=$(tests/ppc/run.sh purp 2>&1 | tail -2 | tr "\n" " ")
check "ppc purp" "$out" "PURP: PASS"
out=$(tests/ppc/run.sh unit 2>&1 | grep -E "^UNIT: ")  # the offline unit harness: counting, guard counters == profile
check "ppc unit" "$out" "UNIT: PASS"
# single guest routines: tier 1, tier 2 and the natives against the interpreter, same states, charges included
out=$(tests/ppc/run.sh blockcheck "$G/mvc2/cdrom0/default.xbe" @/src/src/titles/mvc2/routines.txt 200 2>&1 | grep -E "^BLOCKCHECK [0-9]+ routines")
check "ppc routines" "$out" "BLOCKCHECK [1-9][0-9]* routines, 0 failed: PASS"
out=$(tests/ppc/run.sh blockcheck "$G/halo/cdrom0/default.xbe" @/src/src/titles/halo/routines.txt 200 2>&1 | grep -E "^BLOCKCHECK [0-9]+ routines")
check "ppc routines 2" "$out" "BLOCKCHECK [1-9][0-9]* routines, 0 failed: PASS"
# whole game on the PPC JIT under qemu: tier 1 against tier 2 from a fight state with presses (tools/gamerun.sh)
out=$(tools/gamerun.sh "$G/mvc2/cdrom0" 3000 --state "$G/mvc2-sfx1st" --presses "$G/mvc2-qemu/presses.txt" --stream --flipshot 20 2>&1 | grep -E "^GAMERUN (frames|gpu|flipshot|audio|b \[jit\] funit ir:)|^GAMERUN: " | tr "\n" " ")
check "ppc game t2" "$out" "units .*frames identical .*gpu stream identical .*flipshot identical .*audio identical .*GAMERUN: SAME"
# the GPU split's record path (inline on the PC) gives the direct path's backend stream (D1a)
out=$(tools/gamerun.sh "$G/mvc2/cdrom0" 800 --state "$G/mvc2-sfx1st" --presses "$G/mvc2-qemu/presses.txt" --split 2>&1 | grep -E "^GAMERUN (frames|gpu|audio)|^GAMERUN: " | tr "\n" " ")
check "ppc game split" "$out" "frames identical .*gpu stream identical .*audio identical .*GAMERUN: SAME"
# D2 step 1: the windowed title's ship state, draws with their indices by reference (marker ibr) against the guest's
# copies: every backend call the same, in order
out=$(tools/gamerun.sh "$G/halo/cdrom0" 6000 --state "$G/halo-st2970" --bmarkers ibr 2>&1 | grep -E "^GAMERUN (frames|gpu|audio)|^GAMERUN: " | tr "\n" " ")
check "ppc game ibr" "$out" "frames identical .*gpu calls identical .*audio identical .*GAMERUN: SAME"
out=$(tests/ppc/run.sh optest 2>&1 | grep -E "^OPTEST: ")  # tier-2 backend ops one at a time on edge values
check "ppc optest" "$out" "OPTEST: PASS"
# Load / Store on the other memory paths: the forced slow path, the fastmem window, the window with views
out=$( (OLIVE_FUNIT_STRESS=2 tests/ppc/run.sh optest mem; OLIVE_OPTEST_WINDOW=fastmem tests/ppc/run.sh optest mem;
        OLIVE_OPTEST_WINDOW=views tests/ppc/run.sh optest mem) 2>&1 | grep -E "^OPTEST: " | sort | uniq -c | tr -s ' ')
check "ppc optest mem" "$out" " 3 OPTEST: PASS"
out=$(tests/ppc/run.sh x87sw 200000 2>&1 | grep -E "^X87SW: ")  # step 6b: lazy x87 status word vs the per-op rule
check "ppc x87sw" "$out" "X87SW: PASS"
out=$(tests/bink/detect.sh "$G" 2>&1 | grep -E "^BINKDETECT: ")  # Bink 1 found by its code in any XBE (13 XBEs, plants)
check "bink detect" "$out" "^BINKDETECT: PASS"
BIK=$(ls "$G"/*/cdrom0/bink/*.bik 2>/dev/null | head -1)  # mid-video joins and loops of native Bink vs a straight play
out=$(tests/bink/run.sh handover "$BIK" 2>&1 | grep -E "^HANDOVER: ")
check "bink handover" "$out" "^HANDOVER: PASS"
out=$(tests/ppc/run.sh binkgen "$G" 2>&1 | grep -E "^BINKGEN: ")  # the Bink natives on the detected build
check "ppc binkgen" "$out" "^BINKGEN: PASS"
out=$(tests/ppc/run.sh binkrows "$G" 2>&1 | grep -E "^BINKROWS: ")  # the Bink row-loop natives vs the interpreter (exact)
check "ppc binkrows" "$out" "^BINKROWS: PASS"
out=$(tests/ppc/run.sh binkidct "$G" 2>&1 | grep -E "^BINKIDCT: ")  # the Bink IDCT native vs the interpreter (exact)
check "ppc binkidct" "$out" "^BINKIDCT: PASS"
out=$(tests/ppc/run.sh binkwait "$G" 2>&1 | grep -E "^BINKWAIT: ")  # BinkWait's wait native vs the interpreter (state; charge = the slice)
check "ppc binkwait" "$out" "^BINKWAIT: PASS"
out=$(tests/ppc/run.sh xmvconv "$G" 2>&1 | grep -E "^XMVCONV: ")  # the XMV colour converters, native vs interpreter
check "ppc xmvconv" "$out" "^XMVCONV: PASS"
out=$(tests/ppc/run.sh ibr "$G" 2>&1 | grep -E "^IBR: ")  # D2 step 0: the windowed title's draw-call ceiling native vs interpreter
check "ppc ibr" "$out" "^IBR: PASS"
out=$(tests/ppc/run.sh fbforms 2>&1 | grep -E "^FBFORMS: ")  # item 5: the fallback forms in both tiers, inline baseline locked
check "ppc fbforms" "$out" "^FBFORMS: PASS"
out=$(tests/ppc/run.sh jcalg "$G" 2>&1 | grep -E "^JCALG: ")  # the JCALG1 loop native vs interpreter, through the JIT
check "ppc jcalg" "$out" "^JCALG: PASS"
out=$(tests/ppc/run.sh xmvchk "$G" 2>&1 | grep -E "^XMVCHK: ")  # the X2a frame decode detector and compare
check "ppc xmvchk" "$out" "^XMVCHK: PASS"
out=$(tests/ppc/run.sh xmvnat "$G" 2>&1 | grep -E "^XMVNAT: ")  # the X2b frame decode site, native and JIT path
check "ppc xmvnat" "$out" "^XMVNAT: PASS"
out=$(tests/ppc/run.sh gates -e jit 2>&1 | grep -E "SUITE")
check "ppc gates" "$out" "SUITE 35/35 passed"
# the gate programs on tier 2: entries hot after 2 runs, so nearly every function goes through the IR (~1,700 units);
# the unit count guards against tier 2 silently compiling nothing
out=$(OLIVE_FUNIT_HOT=2 tests/ppc/run.sh gates -e tier2 2>&1 | grep -E "SUITE|units")
units=$(echo "$out" | grep -o "units [0-9]*" | awk '{s += $2} END {print s + 0}')
check "ppc gates t2" "$(echo "$out" | grep SUITE) units $units" "SUITE 35/35 passed units [0-9]{4,}"
out=$(OLIVE_FUZZ_IR=1 OLIVE_FUNIT_ASYNC=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks|^FUZZ ir async" | tr "\n" " ")  # units built on the worker (step 5b)
check "ppc fuzz ir async" "$out" ", 0 differ .*installed [1-9]"
out=$(OLIVE_FUZZ_IR=1 OLIVE_FUNIT_ASYNC=1 OLIVE_FUZZ_STALE=1 tests/ppc/run.sh fuzz 3000 2>&1 | grep -E "^FUZZ [0-9]+ blocks|^FUZZ ir async" | tr "\n" " ")
check "ppc fuzz stale" "$out" ", 0 differ .*installed [1-9][0-9]*, stale [1-9]"  # the worker's stale path: bytes changed before install
CHK="${OLIVE_CHK:-olivechk}"  # app name: parallel trees (agent worktrees) set their own, they share out/olive
rm -f "$WS/out/olive/$CHK.wuhb"  # a failed build must not leave the previous app to be checked
tools/build-wiiu.sh olive "$G/mvc2-rtton" "olive check" "$CHK" >/dev/null 2>&1 || true
full=$("$WS/scratch/olive-cemu-check.sh" out/olive/$CHK.wuhb 900 2>&1)
out=$(echo "$full" | grep -E "OLIVE DONE|CLAIM")
# Cemu's stall on a new shader compile (a false hang): the run stops early with no audio hash. One rerun, noted
if echo "$out" | grep -q "OLIVE DONE" && ! echo "$out" | grep -qE "vblanks=9861 .*apu [0-9a-f]{8}"; then
    row "cemu rerun" "note: $(echo "$out" | grep -oE 'vblanks=[0-9]+' | head -1), no audio hash (shader stall?): rerun once"
    full=$("$WS/scratch/olive-cemu-check.sh" out/olive/$CHK.wuhb 900 2>&1)
    out=$(echo "$full" | grep -E "OLIVE DONE|CLAIM")
fi
# the audio hash covers a fixed 576000 words (the old whole-run hash flaked by one 64-word chunk); ac97sta and
# waitfast defaults since 2026-12-01 (before: 4a1ca65b over the whole run)
# display hash@361: Cemu timing decides which frame is on screen at vblank 361 (the console's v361 never varies):
# 0adcc758 / 873172ca since 2026-12-04, 90c0224d and eefbf77a once each on 2026-12-14 with builds whose reruns gave
# the usual two. So the audio hash (and a full run) is the check; an unknown display value is a warning (rerun the
# row if it repeats). Follow-up: hash a frame chosen by emulated time instead.
check "cemu mvc2" "$out" "OLIVE DONE engine=jit exit=0 vblanks=9861 .* apu b20d0719"
if ! echo "$out" | grep -qE "hash@361 (0adcc758|873172ca) "; then
    row "cemu display" "WARN display $(echo "$out" | grep -oE 'hash@361 [0-9a-f]+') not one of the usual two (timing?)"
fi
# Q5 (12-16): the same kit with the GPU thread off (marker nogputhread) is deterministic in Cemu: display, audio and the
# guest's 120th finished frame are exact (3 of 3 runs; with the GPU thread on the guest's frames follow its timing)
# 12-17: the title's skips 1024 | 2048 by default: fewer guest instructions move the interrupts, flip@120 5b9266fb -> c88539f5
# (3 of 3; display and audio unchanged)
NGT="$G/mvc2-rtton-ngt"
[ -f "$NGT/nogputhread" ] || { rm -rf "$NGT" && cp -R "$G/mvc2-rtton" "$NGT" && touch "$NGT/nogputhread"; }
rm -f "$WS/out/olive/${CHK}ngt.wuhb"
tools/build-wiiu.sh olive "$NGT" "olive check ngt" "${CHK}ngt" >/dev/null 2>&1 || true
out=$("$WS/scratch/olive-cemu-check.sh" out/olive/${CHK}ngt.wuhb 900 2>&1 | grep -E "OLIVE DONE")
check "cemu exact" "$out" "vblanks=9861 .*hash@361 06ea7309 apu b20d0719 .*flip hash@120 c88539f5"
# D1b (12-20): the windowed title's ship state the same way (GPU thread off, no spin skip: its -ngt kit folder), 3 of 3 runs
# identical; plant gx2red (GX2 targets cleared to red) changes the flip hash
HNGT="$G/halo-ngt"
if [ ! -f "$HNGT/nogputhread" ]; then
    mkdir -p "$HNGT" && cp "$G/halo-dk1c/default.xbe" "$HNGT/" && touch "$HNGT/gx2" "$HNGT/loadstate" "$HNGT/nogputhread" && printf 'halo' > "$HNGT/fsroot.txt"
fi
rm -f "$WS/out/olive/${CHK}h.wuhb"
tools/build-wiiu.sh olive "$HNGT" "olive check h" "${CHK}h" >/dev/null 2>&1 || true
out=$("$WS/scratch/olive-cemu-check.sh" out/olive/${CHK}h.wuhb 1200 "$G/halo" "$G/halo-st2970" halo 2>&1 | grep -E "OLIVE DONE")
check "cemu exact h" "$out" "vblanks=3331 .*hash@361 7fb525a7 apu 798e5ad1 .*flip hash@120 d9f6e7c3"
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
