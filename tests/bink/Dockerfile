# Host (x86) test image for the native Bink module: olive-x86test plus the same minimal FFmpeg 6.1.2 as the Wii U build
# (libavcodec with the bink decoder, libavutil; no asm). Built by tests/bink/run.sh.
FROM olive-x86test
COPY ffmpeg-6.1.2.tar.xz /tmp/
RUN (command -v xz >/dev/null || (apt-get update && apt-get install -y --no-install-recommends xz-utils)) \
 && echo "3b624649725ecdc565c903ca6643d41f33bd49239922e45c9b1442c63dca4e38  /tmp/ffmpeg-6.1.2.tar.xz" | sha256sum -c - \
 && tar -xJf /tmp/ffmpeg-6.1.2.tar.xz -C /tmp && cd /tmp/ffmpeg-6.1.2 \
 && ./configure --prefix=/opt/ffmpeg --disable-shared --enable-static --disable-programs --disable-doc --disable-autodetect \
      --disable-debug --disable-x86asm --disable-pthreads --disable-network --disable-everything --disable-avdevice \
      --disable-avfilter --disable-avformat --disable-swscale --disable-swresample --disable-postproc --enable-decoder=bink \
 && make -j"$(nproc)" && make install && rm -rf /tmp/ffmpeg-6.1.2 /tmp/ffmpeg-6.1.2.tar.xz
