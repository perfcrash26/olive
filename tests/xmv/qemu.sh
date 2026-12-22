#!/usr/bin/env bash
# X2a, the WMV2 check in a whole game on the PowerPC JIT under qemu-ppc (olive_run, image olive-ppctest): FFmpeg 6.1.2
# with the bink and wmv2 decoders built for powerpc-linux (cached in out/olive/xmv-qemu/ffppc), olive_run built with it,
# the game run with OLIVE_XMVCHECK=1: each frame the guest's XMV player decodes is decoded again by FFmpeg and the
# planes compared (XMVCHECK lines; "XMVCHECK frames N differ N"). Extra environment (e.g. OLIVE_MARKERS) passes through.
#   tests/xmv/qemu.sh <game dir: cdrom0 [hdd0]> <M instructions> [xbe, default default.xbe]
set -euo pipefail
trap 'echo "!! tests/xmv/qemu.sh line $LINENO: $BASH_COMMAND failed" >&2' ERR
cd "$(dirname "$0")/../.."
GAME="$(cd "$1" && pwd)"; LIM=$2; XBE=${3:-default.xbe}
WS="$(cd ../.. && pwd)"; OUT="$WS/out/olive/xmv-qemu"; mkdir -p "$OUT"
echo "XMVQEMU --> $(date +%T) build FFmpeg (once) and olive_run for PPC, run $XBE $LIM M instructions, OLIVE_XMVCHECK=1"
docker --context "${CTX:-desktop-linux}" run --rm -e OLIVE_MARKERS -e OLIVE_NATIVECHECK -v "$PWD:/src:ro" -v "$WS/scratch/ffsrc:/ffsrc:ro" -v "$OUT:/out" -v "$GAME:/game:ro" olive-ppctest bash -c "
  set -e
  if [ ! -f /out/ffppc/lib/libavcodec.a ]; then
    command -v xz >/dev/null || (apt-get update -qq && apt-get install -y -qq xz-utils >/dev/null)
    echo '3b624649725ecdc565c903ca6643d41f33bd49239922e45c9b1442c63dca4e38  /ffsrc/ffmpeg-6.1.2.tar.xz' | sha256sum -c - >/dev/null
    mkdir -p /tmp/ffb && tar -xJf /ffsrc/ffmpeg-6.1.2.tar.xz -C /tmp/ffb && cd /tmp/ffb/ffmpeg-6.1.2
    ./configure --prefix=/out/ffppc --enable-cross-compile --cross-prefix=powerpc-linux-gnu- --arch=ppc --cpu=750 --target-os=linux \
      --disable-shared --enable-static --disable-programs --disable-doc --disable-autodetect --disable-debug --disable-runtime-cpudetect \
      --disable-altivec --disable-vsx --disable-power8 --disable-asm --disable-pthreads --disable-network --disable-everything \
      --disable-avdevice --disable-avfilter --disable-avformat --disable-swscale --disable-swresample --disable-postproc \
      --enable-decoder=bink,wmv2 >/dev/null
    grep -q '^#define CONFIG_WMV2_DECODER 1$' config_components.h
    make -j8 >/dev/null && make install >/dev/null
  fi
  export CXX='powerpc-linux-gnu-g++ -static -pthread -D_FILE_OFFSET_BITS=64 -std=c++17 -O2 -g -mcpu=750 -Wall -Wno-unused-parameter -Wno-invalid-offsetof'
  export SF=/src/third_party/softfloat/source
  AR=powerpc-linux-gnu-ar /src/tools/build-softfloat.sh powerpc-linux-gnu-gcc -mcpu=750 >/dev/null
  cd /tmp && for s in \$(/src/tools/srcs.sh cpu jit machine gpu) frontends/host/olive_run; do echo \$s; done |
    xargs -P8 -I{} sh -c 'mkdir -p /tmp/o/\$(dirname {}) && \$CXX \$(case {} in src/host/bink/bink_native|src/host/xmv/xmv_check) echo -DOLIVE_FFMPEG=1 -I/out/ffppc/include;; esac) -I/src/src -I/src/src/cpu/softfloat_platform -I\$SF/include -I\$SF/8086 -c /src/{}.cpp -o /tmp/o/{}.o 2>/dev/null'
  \$CXX -o /tmp/olive_run_ppc \$(find /tmp/o -name '*.o') /tmp/libsoftfloat.a -L/out/ffppc/lib -lavcodec -lavutil -lm
  rm -rf /tmp/fs && mkdir -p /tmp/fs && ln -s /game/cdrom0 /tmp/fs/cdrom0 && { [ ! -d /game/hdd0 ] || cp -R /game/hdd0 /tmp/fs/hdd0; }
  cd /tmp && time OLIVE_JIT=1 OLIVE_NULLHW=1 OLIVE_XMVCHECK=1 qemu-ppc -cpu 750 /tmp/olive_run_ppc /game/cdrom0/$XBE $LIM --fs /tmp/fs 2>&1 |
    grep -E 'XMV|xmv|stopped after|^real|native ' | sed 's/^/XMVQEMU /'
"
