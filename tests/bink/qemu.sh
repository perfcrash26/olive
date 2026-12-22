#!/usr/bin/env bash
# The native Bink path in a whole game on the PowerPC JIT under qemu-ppc (olive_run, image olive-ppctest):
# bink_native.cpp built with FFmpeg 6.1.2 in the Wii U image's minimal configuration (docker/build-ffmpeg-bink.sh,
# here for powerpc-linux; cached in out/olive/bink-qemu/ffppc), the game run with OLIVE_BINK=check (the guest decodes
# and converts, every copied frame's planes and pixels compared with FFmpeg's and the native converter's: BINKCHECK
# lines, "check frames N differ N") or native. The Bink build comes from the XBE (src/hle/bink_detect.cpp).
#   tests/bink/qemu.sh <game dir: cdrom0 [hdd0]> <M instructions> [check|native] [xbe, default default.xbe]
set -euo pipefail
trap 'echo "!! tests/bink/qemu.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/../.."
GAME="$(cd "$1" && pwd)"; LIM=$2; MODE=${3:-check}; XBE=${4:-default.xbe}
WS="$(cd ../.. && pwd)"; OUT="$WS/out/olive/bink-qemu"; mkdir -p "$OUT"
echo "BINKQEMU --> $(date +%T) build FFmpeg (once) and olive_run for PPC, run $XBE $LIM M instructions, OLIVE_BINK=$MODE"
docker --context "${CTX:-desktop-linux}" run --rm -v "$PWD:/src:ro" -v "$WS/scratch/ffsrc:/ffsrc:ro" -v "$OUT:/out" -v "$GAME:/game:ro" olive-ppctest bash -c "
  set -e
  if [ ! -f /out/ffppc/lib/libavcodec.a ]; then
    command -v xz >/dev/null || (apt-get update -qq && apt-get install -y -qq xz-utils >/dev/null)
    echo '3b624649725ecdc565c903ca6643d41f33bd49239922e45c9b1442c63dca4e38  /ffsrc/ffmpeg-6.1.2.tar.xz' | sha256sum -c - >/dev/null
    mkdir -p /tmp/ffb && tar -xJf /ffsrc/ffmpeg-6.1.2.tar.xz -C /tmp/ffb && cd /tmp/ffb/ffmpeg-6.1.2
    ./configure --prefix=/out/ffppc --enable-cross-compile --cross-prefix=powerpc-linux-gnu- --arch=ppc --cpu=750 --target-os=linux \
      --disable-shared --enable-static --disable-programs --disable-doc --disable-autodetect --disable-debug --disable-runtime-cpudetect \
      --disable-altivec --disable-vsx --disable-power8 --disable-asm --disable-pthreads --disable-network --disable-everything \
      --disable-avdevice --disable-avfilter --disable-avformat --disable-swscale --disable-swresample --disable-postproc \
      --enable-decoder=bink >/dev/null
    grep -q '^#define CONFIG_BINK_DECODER 1$' config_components.h
    make -j8 >/dev/null && make install >/dev/null
  fi
  export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750 >/dev/null
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_run; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX \$([ {} = src/host/bink/bink_native ] && echo -DOLIVE_FFMPEG=1 -I/out/ffppc/include) -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o 2>/dev/null'
  \$CXX -o /tmp/olive_run_ppc \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a -L/out/ffppc/lib -lavcodec -lavutil -lm
  rm -rf /tmp/fs && mkdir -p /tmp/fs && ln -s /game/cdrom0 /tmp/fs/cdrom0 && { [ ! -d /game/hdd0 ] || cp -R /game/hdd0 /tmp/fs/hdd0; }
  cd /tmp && time OLIVE_JIT=1 OLIVE_NULLHW=1 OLIVE_BINK=$MODE qemu-ppc -cpu 750 /tmp/olive_run_ppc /game/cdrom0/$XBE $LIM --fs /tmp/fs 2>&1 |
    grep -E 'Bink|bink|BINK|stopped after|^real' | sed 's/^/BINKQEMU /'
"
