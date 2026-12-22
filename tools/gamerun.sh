#!/usr/bin/env bash
# Whole-game A/B on the PowerPC JIT under qemu-ppc (olive_run, olive-ppctest): tier 1 against tier 2 (IR units) on
# the same guest work, exact slices (OLIVE_JIT_EXACT); every Nth vblank's frame and the audio must be bit-identical.
# Tier 2's run also prints its counters (OLIVE_FUNIT_COUNT: guard executions / fires by kind, slow paths, interp).
#   tools/gamerun.sh <game dir with default.xbe> <M instructions> [options]
# options: --state <dir with state.xst and hdd0>   start from a save state (its hdd0 copied per run)
#          --presses <file>                         one "vblank:BUTTONS:frames" per line (olive_run --press)
#          --every <N>                              frames hashed every N vblanks (default 30)
#          --hot <N>                                tier 2: entries before a function becomes a unit (default 64)
#          --out <dir>                              runs kept here (default: a temp dir, removed)
#          --only a|b                               one run (a = tier 1, b = tier 2)
#          --base interp                            run a on the interpreter instead of tier 1 (slow: the real-game
#                                                   check of the JIT itself; tools/check-full.sh)
#          --stream                                 the GPU backend's calls hashed per guest frame (OLIVE_GPUSTREAM, D1a):
#                                                   the GPUSTREAM lines of a and b must match too
#          --split                                  b is tier 1 too, with the GPU split inline (OLIVE_GPUSPLIT: records ->
#                                                   shadow -> backend); implies --stream: the record path must give the
#                                                   direct path's stream (D1a)
#          --bmarkers <list>                        b is tier 1 too, with these title markers (OLIVE_MARKERS, e.g. ibr: D2's
#                                                   draw-call natives); implies --stream: every backend call (state + data,
#                                                   OLIVE_GPUSTREAM_DUMP) of the shorter run must equal the longer run's, in
#                                                   order (one run may get up to 1 % further by the end), instead of the
#                                                   per-frame stream lines (frames by the parser's flips move with timing)
#          --flipshot <N>                           both runs keep the colour surface of the guest's Nth finished frame
#                                                   (OLIVE_FLIPSHOT, D1d); tools/frame-compare.py must say SAME
#          --ramhash                                both runs hash all guest RAM at each frame (OLIVE_RAMHASH): the RAMHASH
#                                                   lines must match too (exact natives: every byte the same, video
#                                                   textures included, which neither the frames nor the GPU calls show
#                                                   with the renderer off)
#          --render                                 the software renderer on (default off, OLIVE_NULLHW: under qemu it
#                                                   costs minutes per frame; frames then hash framebuffer memory as the
#                                                   guest leaves it, and the audio carries the rest)
# Prints GAMERUN lines; the last: "GAMERUN: SAME" or "GAMERUN: DIFFER".
set -euo pipefail
trap 'echo "!! tools/gamerun.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/.."
SRC=$PWD
abs() { echo "$(cd "$1" && pwd)"; }
GAME=$(abs "$1"); LIM=$2; shift 2
STATE= PRESSES= EVERY=30 HOT=64 OUT= ONLY= NULLHW=1 BASE=jit STREAM= SPLIT= FLIPSHOT= BMARK= RAMHASH=
while [ $# -gt 0 ]; do
    case $1 in
    --state) STATE=$(abs "$2"); shift 2 ;;
    --presses) PRESSES="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
    --every) EVERY=$2; shift 2 ;;
    --hot) HOT=$2; shift 2 ;;
    --out) mkdir -p "$2"; OUT=$(abs "$2"); shift 2 ;;
    --only) ONLY=$2; shift 2 ;;
    --render) NULLHW=; shift ;;
    --stream) STREAM=1; shift ;;
    --split) SPLIT=1; STREAM=1; shift ;;
    --bmarkers) BMARK=$2; STREAM=1; shift 2 ;;
    --flipshot) FLIPSHOT=$2; shift 2 ;;
    --ramhash) RAMHASH=1; shift ;;
    --base) BASE=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done
KEEP=1; [ -n "$OUT" ] || { OUT=$(mktemp -d "${TMPDIR:-/tmp}/gamerun.XXXXXX"); KEEP=; }
mkdir -p "$OUT/bin"
step() { echo "GAMERUN --> $(date +%T) $*"; }
step "build olive_run for PPC"
docker --context "${CTX:-desktop-linux}" run --rm -v "$SRC:/src:ro" -v "$OUT/bin:/bin-out" olive-ppctest bash -c "
  set -e; export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750 >/dev/null
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_run; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o 2>/dev/null'
  \$CXX -o /bin-out/olive_run_ppc \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a"
PRESS_ARGS=
if [ -n "$PRESSES" ]; then while IFS= read -r l; do [ -n "$l" ] && PRESS_ARGS="$PRESS_ARGS --press $l"; done < <(grep -v '^#' "$PRESSES"); fi
run() {  # $1 = a | b, $2 = OLIVE_FUNIT, $3 = jit | interp
    local W=$OUT/$1; rm -rf "$W"; mkdir -p "$W/shots" "$W/g"
    [ -n "$STATE" ] && cp -R "$STATE/hdd0" "$W/g/hdd0"
    step "run $1 ($3, OLIVE_FUNIT=$2): $LIM M instructions"
    docker --context "${CTX:-desktop-linux}" run --rm -e OLIVE_NONATIVE -e OLIVE_NATIVEOFF -e OLIVE_NATIVECHECK -e OLIVE_MARKERS -e OLIVE_FUNIT_NORANGES -e OLIVE_FUNIT_NOGLOBAL -e OLIVE_FUNIT_WHY ${NULLHW:+-e OLIVE_NULLHW=1} ${RAMHASH:+-e OLIVE_RAMHASH=1} ${STREAM:+-e OLIVE_GPUSTREAM=1} $([ -n "$BMARK" ] && echo "-e OLIVE_GPUSTREAM_DUMP=100000000" || echo "-e OLIVE_GPUSTREAM_DUMP") -e OLIVE_GPUSTREAM_DUMPAT ${FLIPSHOT:+-e OLIVE_FLIPSHOT=$FLIPSHOT:/w/flip.frm} $([ "$1" = b ] && [ -n "$SPLIT" ] && echo "-e OLIVE_GPUSPLIT=1") $([ "$1" = b ] && [ -n "$BMARK" ] && echo "-e OLIVE_MARKERS=$BMARK") $([ "$3" = jit ] && echo "-e OLIVE_JIT=1 -e OLIVE_JIT_EXACT=1") -e OLIVE_FUNIT=$2 -e OLIVE_FUNIT_HOT=$HOT \
        -e OLIVE_FUNIT_COUNT=$([ "$2" = 2 ] && echo 1) -v "$OUT/bin:/b:ro" -v "$GAME:/game:ro" -v "$W:/w" ${STATE:+-v "$STATE:/st:ro"} olive-ppctest \
        bash -c "ln -s /game /w/g/cdrom0 2>/dev/null || true; cd /w && time qemu-ppc -cpu 750 /b/olive_run_ppc /game/default.xbe $LIM --fs /w/g \
            ${STATE:+--load /st/state.xst} --every $EVERY /w/shots --wav /w/audio.wav $PRESS_ARGS" > "$W/out.txt" 2>&1 || true
    grep -E 'stopped after|^real|^\[jit\] funit ir|JITGUARD|JITIRC|NATCHECK|^GPUSTREAM [0-9]+ frames|^FLIPSHOT' "$W/out.txt" | sed "s/^/GAMERUN $1 /"
}
[ "$ONLY" = b ] || run a 0 "$BASE"
[ "$ONLY" = a ] || run b $([ -n "$SPLIT$BMARK" ] && echo 0 || echo 2) jit
if [ -z "$ONLY" ]; then
    (cd "$OUT/a/shots" && md5sum * 2>/dev/null || md5 -r *) | sort -k2 > "$OUT/a/md5.txt"
    (cd "$OUT/b/shots" && md5sum * 2>/dev/null || md5 -r *) | sort -k2 > "$OUT/b/md5.txt"
    na=$(wc -l < "$OUT/a/md5.txt"); nb=$(wc -l < "$OUT/b/md5.txt")
    same=1
    if [ "$na" = 0 ] || ! diff -q "$OUT/a/md5.txt" "$OUT/b/md5.txt" >/dev/null; then same=; echo "GAMERUN frames differ ($na / $nb)"; { diff "$OUT/a/md5.txt" "$OUT/b/md5.txt" || true; } | head -4; else echo "GAMERUN frames identical ($na)"; fi
    if [ -n "$BMARK" ]; then  # the backend calls in order: the shorter run's are the longer run's first ones
        grep '^GSDUMP' "$OUT/a/out.txt" > "$OUT/a/calls.txt"; grep '^GSDUMP' "$OUT/b/out.txt" > "$OUT/b/calls.txt"
        ca=$(wc -l < "$OUT/a/calls.txt" | tr -d " "); cb=$(wc -l < "$OUT/b/calls.txt" | tr -d " "); n=$((ca < cb ? ca : cb)); x=$((ca > cb ? ca : cb))
        if [ "$n" -gt 0 ] && cmp -s <(head -n "$n" "$OUT/a/calls.txt") <(head -n "$n" "$OUT/b/calls.txt") && [ $(((x - n) * 100)) -le "$x" ]; then
            echo "GAMERUN gpu calls identical ($n in order; a $ca, b $cb)"
        else same=; echo "GAMERUN gpu calls differ (a $ca, b $cb)"; { diff <(head -n "$n" "$OUT/a/calls.txt") <(head -n "$n" "$OUT/b/calls.txt") || true; } | head -4; fi
    elif [ -n "$STREAM" ]; then
        grep '^GPUSTREAM' "$OUT/a/out.txt" > "$OUT/a/stream.txt"; grep '^GPUSTREAM' "$OUT/b/out.txt" > "$OUT/b/stream.txt"
        ns=$(grep -c 'GPUSTREAM frame ' "$OUT/a/stream.txt")
        if [ "$ns" = 0 ] || ! diff -q "$OUT/a/stream.txt" "$OUT/b/stream.txt" >/dev/null; then same=; echo "GAMERUN gpu stream differs ($ns frames)"; { diff "$OUT/a/stream.txt" "$OUT/b/stream.txt" || true; } | head -4; else echo "GAMERUN gpu stream identical ($ns frames)"; fi
    fi
    if [ -n "$FLIPSHOT" ]; then  # the frame by the guest's flip count, compared by tools/frame-compare.py (python3: olive-wiiu)
        fc=$(docker --context "${CTX:-desktop-linux}" run --rm -v "$SRC:/src:ro" -v "$OUT:/o:ro" olive-wiiu python3 /src/tools/frame-compare.py /o/a/flip.frm /o/b/flip.frm 2>&1 || true)
        if echo "$fc" | grep -q '^FRAMECMP: SAME ' && grep -q '^FLIPSHOT .* equal, written' "$OUT/a/out.txt" && grep -q '^FLIPSHOT .* equal, written' "$OUT/b/out.txt"; then
            echo "GAMERUN flipshot identical (flip $FLIPSHOT)"
        else same=; echo "GAMERUN flipshot differs (flip $FLIPSHOT): $fc"; fi
    fi
    if [ -n "$RAMHASH" ]; then
        grep '^RAMHASH' "$OUT/a/out.txt" > "$OUT/a/ram.txt" || true; grep '^RAMHASH' "$OUT/b/out.txt" > "$OUT/b/ram.txt" || true
        nr=$(wc -l < "$OUT/a/ram.txt" | tr -d " ")
        if [ "$nr" = 0 ] || ! diff -q "$OUT/a/ram.txt" "$OUT/b/ram.txt" >/dev/null; then same=; echo "GAMERUN ram differs ($nr hashes)"; { diff "$OUT/a/ram.txt" "$OUT/b/ram.txt" || true; } | head -4; else echo "GAMERUN ram identical ($nr hashes)"; fi
    fi
    if cmp -s "$OUT/a/audio.wav" "$OUT/b/audio.wav"; then echo "GAMERUN audio identical ($(wc -c < "$OUT/a/audio.wav" | tr -d " ") bytes)"; else same=; echo "GAMERUN audio differs"; fi
    [ -n "$KEEP" ] || rm -rf "$OUT"
    echo "GAMERUN: $([ -n "$same" ] && echo SAME || echo DIFFER)"
fi
