#!/usr/bin/env bash
# X2b harness, inside the olive-ppctest image (tests/xmv/x2b.sh mounts /src, /game, /out, /ff = FFmpeg for PPC with
# bink and wmv2): olive_run (PowerPC JIT under qemu-ppc) on a game whose XMV player runs, in parallel:
#   off     the guest decodes          OLIVE_JIT_OVERRUN=0 OLIVE_XMVSTATE=1 (and OLIVE_XMVDUMP: the frames for x2b_host)
#   shadow  the native, harness hook   the same + OLIVE_XMVNATIVE=shadow: the guest's planes and count through the native
#   save    a state at vblank J; then joinoff / joinsh: off and shadow from that state (a join mid-video)
#   prodoff / prodon   default slicing, OLIVE_XMVSTATE=planes; prodon: OLIVE_XMVNATIVE=1 (FFmpeg wmv2, the speed)
# off == shadow and joinoff == joinsh (every XMVSTATE line: each frame decode's return and the end) is the exactness
# outside the exempt parts (src/hle/xmv_natives.h); x2b_host checks the FFmpeg module on the dumped frames.
#   x2b-run.sh <M instructions> <xbe> <join vblank> [markers]      prints "X2B: PASS" / "FAIL"
set -uo pipefail
LIM=$1; XBE=$2; J=$3; MK=${4:-xmvconv}
export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
export SF=/src/third_party/softfloat/source
echo "X2B --> $(date +%T) build"
AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750 >/dev/null || exit 1
cd /tmp && for s in $(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_run; do echo $s; done |
  xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/$(dirname {}) && $CXX $(case {} in src/host/bink/bink_native|src/host/xmv/xmv_check|src/host/xmv/xmv_native) echo -DOLIVE_FFMPEG=1 -I/ff/include;; esac) -I/src/src -I/src/src/cpu/softfloat_platform -I$SF/include -I$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o' || exit 1
$CXX -o /tmp/olive_run_ppc $(find /tmp/o -name '*.o') /tmp/libsoftfloat.a -L/ff/lib -lavcodec -lavutil -lm || exit 1
$CXX -DOLIVE_FFMPEG=1 -I/ff/include -I/src/src -o /tmp/x2b_host /src/tests/xmv/x2b_host.cpp /src/src/host/xmv/xmv_native.cpp /src/src/host/xmv/xmv_check.cpp -L/ff/lib -lavcodec -lavutil -lm || exit 1
run() {  # name args... (env set by the caller)
  local n=$1; shift
  rm -rf /tmp/fs-$n && mkdir -p /tmp/fs-$n && ln -s /game/cdrom0 /tmp/fs-$n/cdrom0 && { [ ! -d /game/hdd0 ] || cp -R /game/hdd0 /tmp/fs-$n/hdd0; }
  local t0=$(date +%s)
  qemu-ppc -cpu 750 /tmp/olive_run_ppc /game/cdrom0/$XBE $LIM --fs /tmp/fs-$n "$@" > /out/x2b-$n.log 2>&1
  echo "exit $? wall $(( $(date +%s) - t0 )) s" >> /out/x2b-$n.log
}
export -f run; export XBE LIM
B="OLIVE_JIT=1 OLIVE_NULLHW=1 OLIVE_MARKERS=$MK"
mkdir -p /out/pk && rm -f /out/pk/*
echo "X2B --> $(date +%T) runs: off shadow save prodoff prodon (join after save)"
env $B OLIVE_JIT_OVERRUN=0 OLIVE_XMVSTATE=1 OLIVE_XMVDUMP=/out/pk bash -c 'run off' &
env $B OLIVE_JIT_OVERRUN=0 OLIVE_XMVSTATE=1 OLIVE_XMVNATIVE=shadow bash -c 'run shadow' &
env $B OLIVE_XMVSTATE=planes bash -c 'run prodoff' &
env $B OLIVE_XMVSTATE=planes OLIVE_XMVNATIVE=1 bash -c 'run prodon' &
( env $B OLIVE_JIT_OVERRUN=0 bash -c "run save --save-at $J /tmp/join.xst"
  env $B OLIVE_JIT_OVERRUN=0 OLIVE_XMVSTATE=1 bash -c 'run joinoff --load /tmp/join.xst' &
  env $B OLIVE_JIT_OVERRUN=0 OLIVE_XMVSTATE=1 OLIVE_XMVNATIVE=shadow bash -c 'run joinsh --load /tmp/join.xst' &
  wait ) &
wait
echo "X2B --> $(date +%T) compare"
st() { grep -a 'XMVSTATE' /out/x2b-$1.log; }
bad=0
cmp_runs() {  # a b what
  local na=$(st $1 | grep -c 'XMVSTATE [0-9]') nb=$(st $2 | grep -c 'XMVSTATE [0-9]')
  if [ "$na" -gt 0 ] && diff <(st $1) <(st $2) >/dev/null; then echo "  ok   $3: $na frame returns and the end, every XMVSTATE line the same"
  else echo "  FAIL $3: frames $na / $nb, first difference:"; diff <(st $1) <(st $2) | head -4 | sed 's/^/       /'; bad=$((bad + 1)); fi
}
cmp_runs off shadow "off vs shadow"
cmp_runs joinoff joinsh "join at vblank $J: off vs shadow"
for n in off shadow joinoff joinsh prodoff prodon; do echo "  $n: $(grep -a 'stopped after' /out/x2b-$n.log | sed 's/.*stopped after //') | $(tail -1 /out/x2b-$n.log)"; done
grep -a 'XMVNATIVE\|XMVSHADOW' /out/x2b-shadow.log /out/x2b-joinsh.log /out/x2b-prodon.log | sed 's/^/  /'
for n in shadow joinsh; do
  o=$(grep -a 'XMVNATIVE' /out/x2b-$n.log | sed -n 's/.*outside \([0-9]*\) regs \([0-9]*\) faults \([0-9]*\) private-written \([0-9]*\).*/\1\2\3\4/p')
  [ "$o" = 0000 ] && echo "  ok   $n: no guest decode write outside the exempt ranges, registers kept, no fault, private ranges written by the decode only" ||
    { echo "  FAIL $n: outside / registers / faults / private-written: $o"; bad=$((bad + 1)); }
done
# the stream the player consumed: the same packets (data address and size) in the same order, off vs native
if diff <(st prodoff | grep 'XMVSTATE [0-9]' | awk '{print $8, $10}') <(st prodon | grep 'XMVSTATE [0-9]' | awk '{print $8, $10}') >/dev/null; then
  echo "  ok   prodoff vs prodon: the same packets in the same order ($(st prodon | grep -c 'XMVSTATE [0-9]') frames)"
else echo "  note prodoff vs prodon: the packet sequences differ (timing: the player may drop or repeat frames)"; fi
qemu-ppc -cpu 750 /tmp/x2b_host /out/pk | tee /out/x2b-host.log | sed 's/^/  /'
grep -q '^X2BHOST: PASS' /out/x2b-host.log || bad=$((bad + 1))
echo "X2B: $([ $bad = 0 ] && echo PASS || echo FAIL) ($bad failed)"
