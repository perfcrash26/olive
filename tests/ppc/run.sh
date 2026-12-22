#!/usr/bin/env bash
# JIT tests on PPC Linux (Docker image olive-ppctest: powerpc-linux-gnu cross compiler + qemu-ppc, CPU 750):
#   tests/ppc/run.sh encodings          emitted words vs GNU as
#   tests/ppc/run.sh replay [t1|t2[:N]|ir] [max-fail-logs]   oracle vectors (out/olive/replay-content/vectors.bin) through tier 1, tier 2 (N per form, default 10; 0: all), or tier 2's front end + run_ir (jit_replay.cpp)
#   tests/ppc/run.sh gates [-e jit|tier2] [gate...]   the gate suite (out/olive/suite) on PPC: interpreter, JIT, or JIT with IR units (OLIVE_FUNIT_HOT)
#   tests/ppc/run.sh fuzz [iterations] [seed]   random blocks: interpreter vs JIT, bit for bit
#   tests/ppc/run.sh sqrt               E2: the fast exact fsqrt against softfloat
#   tests/ppc/run.sh irpass [cases] [seed]  tier-2 IR passes in isolation (IR interpreter, no backend: funit_pass_test.cpp)
#   tests/ppc/run.sh optest [group]  tier-2 backend ops one at a time on edge values (funit_op_test.cpp)
#   tests/ppc/run.sh edges                hand-picked lift edge cases (division boundaries), IR and Jit vs the interpreter
#   tests/ppc/run.sh x87sw [cases] [seed]   step 6b: the lazy x87 status word against the per-op rule (x87sw_test.cpp)
#   tests/ppc/run.sh flagslive [cases] [seed]   tier 1's flag scan (live_flags_at) against brute force (flags_live_test.cpp)
#   tests/ppc/run.sh runend             how a battery run ends: hash=, walls=, state=boot (runend_test.cpp)
#   tests/ppc/run.sh offcpu             off-CPU samples: back-chain walk, thread states, tally (offcpu_test.cpp)
#   tests/ppc/run.sh mixsched           the cache-pressure mode's call order (mixsched_test.cpp)
#   tests/ppc/run.sh memfast            which accesses run inline: every form on RAM, the mirror, the kernel window, window views (memfast_test.cpp)
#   tests/ppc/run.sh fbforms [cases [name]]  item 5: the fallback forms in both tiers against the interpreter (fbforms_test.cpp)
#   tests/ppc/run.sh seam [cases]       tier 1 <-> tier-2 unit boundaries: calls, x87 / MMX across, code patches (seam_test.cpp)
#   tests/ppc/run.sh lookup             the dispatcher's lookup counters: why it ran, direct-slot collisions (lookup_test.cpp)
#   tests/ppc/run.sh natcheck [plant] the native self-check: page-sized view, real Memory untouched (natcheck_test.cpp)
#   tests/ppc/run.sh natdeps           a native's call tree: checked at compile, a rewrite drops the native (natdeps_test.cpp)
#   tests/ppc/run.sh callwatch         the call watch (src/test/call_watch.h): calls into a library range that change no state (callwatch_test.cpp)
#   tests/ppc/run.sh apiskip           API skips (inputs-same, clear sites, the return-site memo), tier 1 and tier 2 vs the interpreter (apiskip_test.cpp)
#   tests/ppc/run.sh mixrun            the cache-pressure core (bench/mix_core.h): routines in a mix, both tiers, planted bugs caught (mixrun_test.cpp)
#   tests/ppc/run.sh purp [cases]       word purposes for the code dumps: recording changes no code, records well formed (purp_test.cpp)
#   tests/ppc/run.sh unit [cases]       the offline unit harness (tools/unit.sh): its counting, and guard counters == profile (unit_test.cpp)
#   tests/ppc/run.sh fastcopy           fast_copy / fast_move against memcpy / memmove (dcbz line copies)
#   tests/ppc/run.sh binkgen <games dir>  the Bink natives on every Bink 1 build found in the games' XBEs (binkgen_test.cpp)
#   tests/ppc/run.sh binkrows <games dir> the Bink row-loop natives against the interpreter on every Bink 1 build (binkrows_test.cpp)
#   tests/ppc/run.sh binkwait <games dir> BinkWait's wait native against the interpreter on every Bink 1 build (binkwait_test.cpp)
#   tests/ppc/run.sh binkidct <games dir> the Bink IDCT native against the interpreter on every Bink 1 build (binkidct_test.cpp)
#   tests/ppc/run.sh ibr <games dir>      D2 step 0: Halo's ibrceil native against the interpreter on its DrawIndexedVertices (ibr_test.cpp)
#   tests/ppc/run.sh xmvconv <games dir>  the XMV colour-converter natives against the interpreter on every XMV build (xmvconv_test.cpp)
#   tests/ppc/run.sh jcalg <games dir>  the JCALG1 depacker native against the interpreter: streams, refusals, real blocks (jcalg_test.cpp)
#   tests/ppc/run.sh xmvchk <games dir>  X2a: the WMV2 check's detector, native, hook and plane compare (xmvchk_test.cpp)
#   tests/ppc/run.sh xmvnat <games dir>  X2b: the native frame decode's site, descriptor, native and JIT path (xmvnat_test.cpp)
#   tests/ppc/run.sh blockcheck <xbe> <eip> <args> [cases] [option...] | <xbe> @<list> [cases]   guest routines: tier 1, tier 2 and natives vs the interpreter on the same states (jit_block_check.cpp; lists: src/titles/*/routines.txt)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="$(cd ../.. && pwd)/out/olive"
WHAT="${1:-replay}"
XBE=()  # blockcheck: an XBE given by its host path is mounted at /xbe
if [ "$WHAT" = blockcheck ] && [ -f "${2:-}" ]; then
  XBE=(-v "$(cd "$(dirname "$2")" && pwd):/xbe:ro"); set -- "$1" "/xbe/$(basename "$2")" "${@:3}"
fi
if [ "$WHAT" = binkgen ] || [ "$WHAT" = binkrows ] || [ "$WHAT" = binkidct ] || [ "$WHAT" = binkwait ] || [ "$WHAT" = xmvconv ] || [ "$WHAT" = jcalg ] || [ "$WHAT" = xmvchk ] || [ "$WHAT" = xmvnat ] || [ "$WHAT" = ibr ]; then XBE=(-v "$(cd "${2:?games dir}" && pwd):/games:ro"); set -- "$1" /games; fi
docker --context "${CTX:-desktop-linux}" run --rm ${XBE[@]+"${XBE[@]}"} -e OLIVE_FUZZ_IR -e OLIVE_IRPASS_NOMMX -e OLIVE_IRPASS_MIXED -e OLIVE_IRPASS_ONLY -e OLIVE_IRPASS_DUMP -e OLIVE_FUNIT_STRESS -e OLIVE_FUNIT_NORANGES -e OLIVE_FUNIT_NOGLOBAL -e OLIVE_OPTEST_WINDOW -e OLIVE_FUNIT_ASYNC -e OLIVE_FUNIT_INLINE -e OLIVE_FUNIT_IR_MAX -e OLIVE_FUNIT_DUMP -e OLIVE_FUNIT_WHY -e OLIVE_FUNIT -e OLIVE_FUNIT_HOT -e OLIVE_JIT_MAXBLOCK -e OLIVE_TRACE_KCALL -e OLIVE_JIT_PROFILE -e OLIVE_JIT_DUMP -e OLIVE_JIT_CODE_KB -e OLIVE_JIT_TRACE_OP -e OLIVE_JIT_X87RUN_MIN -e OLIVE_JIT_NOX87RUNS -e OLIVE_FUZZ_COND16 -e OLIVE_FUZZ_MMX -e OLIVE_FUZZ_X87LIVE -e OLIVE_FUZZ_EDGE -e OLIVE_FUZZ_LEAN -e OLIVE_FUZZ_FLAGS -e OLIVE_FUZZ_MIX -e OLIVE_FUZZ_COVER -e OLIVE_FUZZ_X87 -e OLIVE_JIT_X87INL -e OLIVE_FUZZ_ONLY -e OLIVE_FUZZ_VIEWS -e OLIVE_FUZZ_FASTMEM -e OLIVE_FUZZ_PROTECT -e OLIVE_JIT_NOMASK -e OLIVE_JIT_MIRRORKEEP -e OLIVE_JIT_T2MASK -e OLIVE_JIT_SLOWMIRROR -e OLIVE_FUZZ_STRING -e OLIVE_FUZZ_STALE -e OLIVE_DUMP_FASTMEM -e OLIVE_FUZZ_DUMP -e OLIVE_FUZZ_IDIOM -e OLIVE_JIT_CMPFOLLOW -e OLIVE_JIT_FOLLOWALL -e OLIVE_JIT_CMPPROBE -v "$PWD:/src:ro" -v "$OUT:/out" olive-ppctest bash -c "
  set -e
  export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
  if [ $WHAT = encodings ]; then
    \$CXX -I/src/src -o /tmp/enc /src/tests/ppc/encodings.cpp
    qemu-ppc -cpu 750 /tmp/enc > /tmp/enc.txt
    cut -d' ' -f2- /tmp/enc.txt | sed 's/^/ /' > /tmp/enc.s
    powerpc-linux-gnu-as -mregnames -o /tmp/enc.o /tmp/enc.s
    powerpc-linux-gnu-objdump -d /tmp/enc.o | grep -E '^ +[0-9a-f]+:' | awk '{print \$2\$3\$4\$5}' > /tmp/as.txt
    cut -d' ' -f1 /tmp/enc.txt > /tmp/ours.txt
    paste -d' ' /tmp/ours.txt /tmp/as.txt /tmp/enc.s | awk '{ if (\$1 != \$2) { bad++; print \"MISMATCH\", \$0 } } END { print NR, \"encodings,\", bad+0, \"mismatches\"; exit bad > 0 }'
    exit
  fi
  if [ $WHAT = runend ]; then
    \$CXX -o /tmp/re /src/tests/ppc/runend_test.cpp
    qemu-ppc -cpu 750 /tmp/re
    exit
  fi
  if [ $WHAT = offcpu ]; then
    \$CXX -o /tmp/oc /src/tests/ppc/offcpu_test.cpp
    qemu-ppc -cpu 750 /tmp/oc
    exit
  fi
  if [ $WHAT = mixsched ]; then
    \$CXX -o /tmp/ms /src/tests/ppc/mixsched_test.cpp
    qemu-ppc -cpu 750 /tmp/ms
    exit
  fi
  if [ $WHAT = fastcopy ]; then
    \$CXX -I/src/src -o /tmp/fc /src/tests/ppc/fastcopy_test.cpp /src/src/common/fastcopy.cpp
    qemu-ppc -cpu 750 /tmp/fc
    exit
  fi
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750
  CORE=\"\$(/src/tools/srcs.sh cpu jit) tests/replay/replay\"
  if [ $WHAT = gates ]; then SRCS=\"\$(/src/tools/srcs.sh cpu jit machine gpu gate) frontends/host/olive_gate\"; BIN=olive_gate
  elif [ $WHAT = fuzz ]; then SRCS=\"\$CORE tests/ppc/jit_fuzz\"; BIN=jit_fuzz
  elif [ $WHAT = jitdump ]; then SRCS=\"\$CORE tests/ppc/jit_dump\"; BIN=jit_dump
  elif [ $WHAT = irpass ]; then SRCS=\"\$CORE tests/ppc/funit_pass_test\"; BIN=funit_pass_test
  elif [ $WHAT = x87sw ]; then SRCS=\"\$CORE tests/ppc/x87sw_test\"; BIN=x87sw_test
  elif [ $WHAT = replay ] || [ $WHAT = edges ]; then SRCS=\"\$CORE tests/ppc/jit_replay\"; BIN=jit_replay
  elif [ $WHAT = flagslive ]; then SRCS=\"\$CORE tests/ppc/flags_live_test\"; BIN=flags_live_test
  elif [ $WHAT = memfast ]; then SRCS=\"\$CORE tests/ppc/memfast_test\"; BIN=memfast_test
  elif [ $WHAT = apiskip ]; then SRCS=\"\$CORE tests/ppc/apiskip_test\"; BIN=apiskip_test
  elif [ $WHAT = callwatch ]; then SRCS=\"\$CORE tests/ppc/callwatch_test\"; BIN=callwatch_test
  elif [ $WHAT = natdeps ]; then SRCS=\"\$CORE tests/ppc/natdeps_test\"; BIN=natdeps_test
  elif [ $WHAT = natcheck ]; then SRCS=\"\$CORE tests/ppc/natcheck_test\"; BIN=natcheck_test
  elif [ $WHAT = mixrun ]; then SRCS=\"\$CORE tests/ppc/mixrun_test\"; BIN=mixrun_test
  elif [ $WHAT = seam ]; then SRCS=\"\$CORE tests/ppc/seam_test\"; BIN=seam_test
  elif [ $WHAT = fbforms ]; then SRCS=\"\$CORE tests/ppc/fbforms_test\"; BIN=fbforms_test
  elif [ $WHAT = purp ]; then SRCS=\"\$CORE tests/ppc/purp_test\"; BIN=purp_test
  elif [ $WHAT = unit ]; then SRCS=\"\$CORE tests/ppc/unit_test\"; BIN=unit_test
  elif [ $WHAT = optest ]; then SRCS=\"\$CORE tests/ppc/funit_op_test\"; BIN=funit_op_test
  elif [ $WHAT = sqrt ]; then SRCS=\"\$CORE tests/ppc/sqrt_test\"; BIN=sqrt_test
  elif [ $WHAT = blockcheck ]; then SRCS=\"\$CORE tests/ppc/jit_block_check\"; BIN=jit_block_check
  elif [ $WHAT = binkgen ]; then SRCS=\"\$CORE tests/ppc/binkgen_test\"; BIN=binkgen_test
  elif [ $WHAT = binkrows ]; then SRCS=\"\$CORE tests/ppc/binkrows_test\"; BIN=binkrows_test
  elif [ $WHAT = binkidct ]; then SRCS=\"\$CORE tests/ppc/binkidct_test\"; BIN=binkidct_test
  elif [ $WHAT = binkwait ]; then SRCS=\"\$CORE tests/ppc/binkwait_test\"; BIN=binkwait_test
  elif [ $WHAT = xmvconv ]; then SRCS=\"\$CORE tests/ppc/xmvconv_test\"; BIN=xmvconv_test
  elif [ $WHAT = jcalg ]; then SRCS=\"\$CORE tests/ppc/jcalg_test\"; BIN=jcalg_test
  elif [ $WHAT = xmvchk ]; then SRCS=\"\$CORE src/host/xmv/xmv_check tests/ppc/xmvchk_test\"; BIN=xmvchk_test
  elif [ $WHAT = xmvnat ]; then SRCS=\"\$CORE tests/ppc/xmvnat_test\"; BIN=xmvnat_test
  elif [ $WHAT = ibr ]; then SRCS=\"\$CORE tests/ppc/ibr_test\"; BIN=ibr_test
  elif [ $WHAT = lookup ]; then SRCS=\"\$CORE tests/ppc/lookup_test\"; BIN=lookup_test
  else echo unknown test $WHAT; exit 2; fi
  cd /tmp && for s in \$SRCS; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  \$CXX -o /tmp/\$BIN \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  if [ $WHAT = gates ]; then mkdir -p /tmp/work && cd /tmp && time qemu-ppc -cpu 750 /tmp/olive_gate /out/suite /tmp/work ${*:2}; [ -f /tmp/jitdump.bin ] && powerpc-linux-gnu-objdump -b binary -m powerpc -EB -D /tmp/jitdump.bin | tail -n +8; exit; fi
  if [ $WHAT = binkgen ]; then qemu-ppc -cpu 750 /tmp/binkgen_test /games; exit; fi
  if [ $WHAT = binkrows ]; then qemu-ppc -cpu 750 /tmp/binkrows_test /games; exit; fi
  if [ $WHAT = binkidct ]; then qemu-ppc -cpu 750 /tmp/binkidct_test /games; exit; fi
  if [ $WHAT = binkwait ]; then qemu-ppc -cpu 750 /tmp/binkwait_test /games; exit; fi
  if [ $WHAT = xmvconv ]; then qemu-ppc -cpu 750 /tmp/xmvconv_test /games; exit; fi
  if [ $WHAT = jcalg ]; then qemu-ppc -cpu 750 /tmp/jcalg_test /games; exit; fi
  if [ $WHAT = xmvchk ]; then qemu-ppc -cpu 750 /tmp/xmvchk_test /games; exit; fi
  if [ $WHAT = xmvnat ]; then qemu-ppc -cpu 750 /tmp/xmvnat_test /games; exit; fi
  if [ $WHAT = ibr ]; then qemu-ppc -cpu 750 /tmp/ibr_test /games; exit; fi
  if [ $WHAT = lookup ]; then qemu-ppc -cpu 750 /tmp/lookup_test; exit; fi
  if [ $WHAT = blockcheck ]; then qemu-ppc -cpu 750 /tmp/jit_block_check ${*:2}; exit; fi
  if [ $WHAT = jitdump ]; then qemu-ppc -cpu 750 /tmp/jit_dump ${*:2}; for d in /tmp/dump-*.bin; do echo \"==== \$d\"; powerpc-linux-gnu-objdump -b binary -m powerpc -EB -D \$d | tail -n +8; done; exit; fi
  if [ $WHAT = flagslive ]; then qemu-ppc -cpu 750 /tmp/flags_live_test ${*:2}; exit; fi
  if [ $WHAT = memfast ]; then qemu-ppc -cpu 750 /tmp/memfast_test bare || R=1; qemu-ppc -cpu 750 /tmp/memfast_test views || R=1; exit \${R:-0}; fi
  if [ $WHAT = seam ]; then qemu-ppc -cpu 750 /tmp/seam_test ${*:2}; exit; fi
  if [ $WHAT = fbforms ]; then qemu-ppc -cpu 750 /tmp/fbforms_test ${*:2}; exit; fi
  if [ $WHAT = apiskip ]; then qemu-ppc -cpu 750 /tmp/apiskip_test; exit; fi
  if [ $WHAT = callwatch ]; then qemu-ppc -cpu 750 /tmp/callwatch_test; exit; fi
  if [ $WHAT = natcheck ]; then qemu-ppc -cpu 750 /tmp/natcheck_test ${*:2}; exit; fi
  if [ $WHAT = natdeps ]; then for m in plain protect views; do qemu-ppc -cpu 750 /tmp/natdeps_test \$m || R=1; done; exit \${R:-0}; fi
  if [ $WHAT = mixrun ]; then qemu-ppc -cpu 750 /tmp/mixrun_test; exit; fi
  if [ $WHAT = purp ]; then qemu-ppc -cpu 750 /tmp/purp_test ${*:2}; exit; fi
  if [ $WHAT = unit ]; then cd /tmp && qemu-ppc -cpu 750 /tmp/unit_test ${*:2}; exit; fi
  if [ $WHAT = irpass ]; then qemu-ppc -cpu 750 /tmp/funit_pass_test ${*:2}; exit; fi
  if [ $WHAT = x87sw ]; then qemu-ppc -cpu 750 /tmp/x87sw_test ${*:2}; exit; fi
  if [ $WHAT = edges ]; then qemu-ppc -cpu 750 /tmp/jit_replay edges; exit; fi
  if [ $WHAT = optest ]; then qemu-ppc -cpu 750 /tmp/funit_op_test ${*:2}; exit; fi
  if [ $WHAT = sqrt ]; then qemu-ppc -cpu 750 /tmp/sqrt_test; exit; fi
  if [ $WHAT = fuzz ]; then time qemu-ppc -cpu 750 /tmp/jit_fuzz /out/replay-content/vectors.bin ${*:2}; exit; fi
  MODE=${2:-t1}; case \$MODE in t1) ;; ir) MODE=interp;; t2) MODE=jit:10;; t2:*) MODE=jit:\${MODE#t2:};; *) echo replay: t1, t2, t2:N or ir; exit 2;; esac
  time qemu-ppc -cpu 750 /tmp/jit_replay /out/replay-content/vectors.bin \$MODE ${3:-30}
"
