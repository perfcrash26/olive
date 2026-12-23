#!/usr/bin/env bash
# Build a minimal static FFmpeg for olive and install it into $1 (inside the build image: docker/Dockerfile).
# Only libavcodec (the decoders in OLIVE_FFMPEG_DECODERS: the Dockerfile passes bink,wmv2; wmv2, the XMV one, adds
# +0.67 MB code and +0.55 MB zeroed RAM in the app) and libavutil: no formats, filters, scalers, threads or programs.
# The source tarball comes from the script's folder when present, else
# from ffmpeg.org; either way its SHA-256 is checked.
set -euo pipefail
PREFIX="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
V=6.1.2
SHA=3b624649725ecdc565c903ca6643d41f33bd49239922e45c9b1442c63dca4e38
WORK=/tmp/ffmpeg-build
mkdir -p "$WORK"
TB="$HERE/ffmpeg-$V.tar.xz"
if [[ ! -f "$TB" ]]; then TB="$WORK/ffmpeg-$V.tar.xz"; curl -fL -o "$TB" "https://ffmpeg.org/releases/ffmpeg-$V.tar.xz"; fi
echo "$SHA  $TB" | sha256sum -c -
tar -xJf "$TB" -C "$WORK"
source "$DEVKITPRO/wiiuvars.sh"
WUT_CFLAGS="$CPPFLAGS $CFLAGS" WUT_LDFLAGS="$LDFLAGS" WUT_LIBS="$LIBS"
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS LIBS
cd "$WORK/ffmpeg-$V"
./configure \
    --prefix="$PREFIX" \
    --enable-cross-compile --cross-prefix=powerpc-eabi- \
    --arch=ppc --cpu=750 --target-os=none \
    --pkg-config=powerpc-eabi-pkg-config \
    --extra-cflags="$WUT_CFLAGS" --extra-ldflags="$WUT_LDFLAGS" --extra-libs="$WUT_LIBS" \
    --optflags="-O3 -fomit-frame-pointer" \
    --disable-shared --enable-static \
    --disable-programs --disable-doc --disable-autodetect --disable-debug \
    --disable-runtime-cpudetect --disable-altivec --disable-vsx --disable-power8 \
    --disable-pthreads --disable-w32threads --disable-os2threads --disable-network \
    --disable-everything \
    --disable-avdevice --disable-avfilter --disable-avformat --disable-swscale --disable-swresample --disable-postproc \
    --enable-decoder="${OLIVE_FFMPEG_DECODERS:-bink}"
grep -q '^#define CONFIG_BINK_DECODER 1$' config_components.h
make -j"$(nproc)"
make install
echo "build-ffmpeg-bink: installed to $PREFIX"
