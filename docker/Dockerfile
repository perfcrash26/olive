# olive's Wii U build image. From the repo root: docker build -t olive-wiiu docker
#
# devkitPro's devkitPPC image (devkitPPC, wut, wut-tools), pinned; CMake and Ninja; CafeGLSL's Wii U release (the GX2
# renderer's shader compiler), pinned; and a minimal static FFmpeg 6.1.2 with only the `bink` video decoder
# (build-ffmpeg-bink.sh; LGPL 2.1 or later, no GPL / nonfree parts).
FROM devkitpro/devkitppc@sha256:d50f8a886f2ce1d3c22685a774afb0845379876b47d9b41a9b729f4f63a54813

RUN apt-get update \
 && apt-get install -y --no-install-recommends cmake ninja-build make ca-certificates curl xz-utils \
 && rm -rf /var/lib/apt/lists/*

ENV DEVKITPRO=/opt/devkitpro \
    DEVKITPPC=/opt/devkitpro/devkitPPC
ENV PATH=${DEVKITPRO}/portlibs/wiiu/bin:${DEVKITPRO}/tools/bin:${DEVKITPPC}/bin:${PATH}

# CafeGLSL: /opt/cafeglsl/{include,lib}. The build fails when the download does not match the sha256.
ARG CAFEGLSL_VERSION=1.0.0-rc1
ARG CAFEGLSL_SHA256=4c18928e9f0c56d041352d6b676c8bdd5b9f89a9c0f61b25fa56207a45aec0fc
RUN curl -fsSL -o /tmp/cafeglsl.tar.xz \
      https://github.com/Exzap/CafeGLSL/releases/download/v${CAFEGLSL_VERSION}/cafeglsl-${CAFEGLSL_VERSION}-wiiu-ppc.tar.xz \
 && echo "${CAFEGLSL_SHA256}  /tmp/cafeglsl.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/cafeglsl \
 && tar -xJf /tmp/cafeglsl.tar.xz -C /opt/cafeglsl --strip-components=1 \
 && rm /tmp/cafeglsl.tar.xz \
 && test -f /opt/cafeglsl/lib/libcafeglsl.a

COPY build-ffmpeg-bink.sh /tmp/ffmpeg/
# the Bink and XMV (wmv2, marker xmvnative: +0.67 MB code) decoders; --build-arg OLIVE_FFMPEG_DECODERS=bink: Bink only
ARG OLIVE_FFMPEG_DECODERS=bink,wmv2
RUN OLIVE_FFMPEG_DECODERS="$OLIVE_FFMPEG_DECODERS" bash /tmp/ffmpeg/build-ffmpeg-bink.sh "$DEVKITPRO/portlibs/wiiu" && rm -rf /tmp/ffmpeg /tmp/ffmpeg-build

WORKDIR /src
