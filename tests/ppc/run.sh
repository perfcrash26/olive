#!/usr/bin/env bash
# JIT tests on PPC Linux (Docker image olive-ppctest: powerpc-linux-gnu cross compiler + qemu-ppc, CPU 750):
#   tests/ppc/run.sh encodings          emitted words vs GNU as
#   tests/ppc/run.sh replay [vectors]   oracle vectors through the JIT (default out/olive/replay-content/vectors.bin)
#   tests/ppc/run.sh gates [-e jit] [gate...]   the gate suite (out/olive/suite) on PPC, interpreter or JIT
#   tests/ppc/run.sh fuzz [iterations] [seed]   random blocks: interpreter vs JIT, bit for bit
#   tests/ppc/run.sh sqrt               E2: the fast exact fsqrt against softfloat
#   tests/ppc/run.sh fastcopy           fast_copy / fast_move against memcpy / memmove (dcbz line copies)
#   tests/ppc/run.sh blockcheck <xbe> <eip> <args> [cases]   one guest routine: JIT vs interpreter on random states
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="$(cd ../.. && pwd)/out/olive"
WHAT="${1:-replay}"; VEC="/out/replay-content/vectors.bin"; [ "$WHAT" = replay ] && [ -n "${2:-}" ] && VEC="$2"
docker --context "${CTX:-desktop-linux}" run --rm -e OLIVE_JIT_MAXBLOCK -e OLIVE_TRACE_KCALL -e OLIVE_JIT_PROFILE -e OLIVE_JIT_DUMP -e OLIVE_JIT_CODE_KB -e OLIVE_JIT_TRACE_OP -e OLIVE_JIT_X87RUN_MIN -e OLIVE_JIT_NOX87RUNS -e OLIVE_JIT_X87RUNC -e OLIVE_JIT_X87BLOCK -e OLIVE_JIT_X87COVER -e OLIVE_JIT_X87DIV -e OLIVE_JIT_X87LEAN -e OLIVE_JIT_X87LEANFM -e OLIVE_JIT_STOREFLAG -e OLIVE_JIT_CONDINLINE -e OLIVE_JIT_X87LIVE -e OLIVE_JIT_X87CHECK -e OLIVE_FUZZ_COND16 -e OLIVE_FUZZ_MMX -e OLIVE_FUZZ_X87LIVE -e OLIVE_JIT_INVALMOVE -e OLIVE_FUZZ_EDGE -e OLIVE_FUZZ_LEAN -e OLIVE_FUZZ_FLAGS -e OLIVE_FUZZ_MIX -e OLIVE_FUZZ_COVER -e OLIVE_FUZZ_X87 -e OLIVE_JIT_NOCONDREC -e OLIVE_JIT_X87INL -e OLIVE_FUZZ_ONLY -e OLIVE_FUZZ_VIEWS -e OLIVE_FUZZ_FASTMEM -e OLIVE_FUZZ_STRING -e OLIVE_DUMP_FASTMEM -e OLIVE_FUZZ_DUMP -e OLIVE_FUZZ_IDIOM -e OLIVE_JIT_CMPFOLLOW -e OLIVE_JIT_FOLLOWALL -e OLIVE_JIT_CMPPROBE -v "$PWD:/src:ro" -v "$OUT:/out" olive-ppctest bash -c "
  set -e
  export CXX='powerpc-linux-gnu-g++ -static -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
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
  if [ $WHAT = fastcopy ]; then
    \$CXX -I/src/src -o /tmp/fc /src/tests/ppc/fastcopy_test.cpp /src/src/common/fastcopy.cpp
    qemu-ppc -cpu 750 /tmp/fc
    exit
  fi
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750
  CORE=\"\$(/src/tools/srcs.sh cpu jit) tests/replay/replay\"
  if [ $WHAT = gates ]; then SRCS=\"\$(/src/tools/srcs.sh cpu jit core video gate) frontends/host/olive_gate\"; BIN=xbox_gate
  elif [ $WHAT = fuzz ]; then SRCS=\"\$CORE tests/ppc/jit_fuzz\"; BIN=jit_fuzz
  elif [ $WHAT = jitdump ]; then SRCS=\"\$CORE tests/ppc/jit_dump\"; BIN=jit_dump
  elif [ $WHAT = sqrt ]; then SRCS=\"\$CORE tests/ppc/sqrt_test\"; BIN=sqrt_test
  elif [ $WHAT = blockcheck ]; then SRCS=\"\$CORE tests/ppc/jit_block_check\"; BIN=jit_block_check
  else SRCS=\"\$CORE tests/ppc/jit_replay\"; BIN=jit_replay; fi
  cd /tmp && for s in \$SRCS; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o'
  \$CXX -o /tmp/\$BIN \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a
  if [ $WHAT = gates ]; then mkdir -p /tmp/work && cd /tmp && time qemu-ppc -cpu 750 /tmp/xbox_gate /out/suite /tmp/work ${*:2}; [ -f /tmp/jitdump.bin ] && powerpc-linux-gnu-objdump -b binary -m powerpc -EB -D /tmp/jitdump.bin | tail -n +8; exit; fi
  if [ $WHAT = blockcheck ]; then qemu-ppc -cpu 750 /tmp/jit_block_check ${*:2}; exit; fi
  if [ $WHAT = jitdump ]; then qemu-ppc -cpu 750 /tmp/jit_dump ${*:2}; for d in /tmp/dump-*.bin; do echo \"==== \$d\"; powerpc-linux-gnu-objdump -b binary -m powerpc -EB -D \$d | tail -n +8; done; exit; fi
  if [ $WHAT = sqrt ]; then qemu-ppc -cpu 750 /tmp/sqrt_test; exit; fi
  if [ $WHAT = fuzz ]; then time qemu-ppc -cpu 750 /tmp/jit_fuzz /out/replay-content/vectors.bin ${*:2}; exit; fi
  time qemu-ppc -cpu 750 /tmp/jit_replay $VEC 30
"
