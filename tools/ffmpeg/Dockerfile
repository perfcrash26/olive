# olive's Wii U build image: the workspace's wut image plus a minimal static FFmpeg 6.1.2 (libavcodec with only the
# `bink` video decoder, and libavutil) for the native Bink path (src/video/bink_native.cpp, marker binknative).
# FFmpeg is LGPL 2.1 or later; this build enables no GPL / nonfree parts. Built by tools/ffmpeg/image.sh.
ARG BASE=wut-tools:latest
FROM ${BASE}
COPY . /src/ffmpeg-tools
RUN bash /src/ffmpeg-tools/build-ffmpeg-bink.sh "$DEVKITPRO/portlibs/wiiu" && rm -rf /tmp/ffmpeg-build /src/ffmpeg-tools
