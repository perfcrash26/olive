#!/bin/sh
# Build /tmp/libsoftfloat.a inside a host test container (one copy for every host script).
# usage: /src/tools/build-softfloat.sh [cc [flags]]   default: gcc; the PPC tests pass powerpc-linux-gnu-gcc -mcpu=750
set -eu
CC=${1:-gcc}
[ $# -gt 0 ] && shift
SF=/src/third_party/softfloat/source
mkdir -p /tmp/sf && cd /tmp/sf
for f in $SF/*.c $SF/8086/*.c; do
    case $f in *M.c|*bf16*|*MTo*|*ToF128M*|*ToExtF80M*) continue ;; esac
    echo $f
done | xargs -P8 -I{} sh -c "$CC -c -O2 $* -w -I/src/src -I/src/src/cpu/softfloat_platform -I$SF/include -I$SF/8086 {} -o \$(basename {} .c).o"
${AR:-ar} rcs /tmp/libsoftfloat.a /tmp/sf/*.o
