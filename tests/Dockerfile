# x86 CPU test image: 32-bit gcc for the native oracle, host g++ for the replay runner.
FROM debian:12
RUN apt-get update && apt-get install -y --no-install-recommends gcc-multilib g++ make ca-certificates && rm -rf /var/lib/apt/lists/*
