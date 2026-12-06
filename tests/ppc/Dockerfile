# JIT development image: 32-bit big-endian PowerPC Linux cross compiler + qemu user mode (fast PPC test loop
# before Cemu / the console) + binutils for checking emitted encodings.
FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++-powerpc-linux-gnu gcc-powerpc-linux-gnu binutils-powerpc-linux-gnu qemu-user make ca-certificates \
    && rm -rf /var/lib/apt/lists/*
