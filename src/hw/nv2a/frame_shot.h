// FrameShot (D1d): the colour surface of the guest's Nth finished frame, as Nv2a::surface_hash hashes it (the same
// bytes, so the shot's FNV-1a is the flip hash), kept for tools/frame-compare.py: an exact or a tolerance comparison
// of two runs' frames, chosen by the guest's own flip count (not by how far the GPU got at some vblank).
// File: "OLIVEFRM fmt=<hex> w=<w> h=<h> pitch=<p>\n" then pitch x h bytes of guest RAM. Unit test: tests/frameshot.
#pragma once
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <vector>

namespace olive {

struct FrameShot {
    uint32_t fmt = 0, w = 0, h = 0, pitch = 0;
    std::vector<uint8_t> bytes;  // pitch x h, or fewer where the surface runs past the end of RAM (as the hash)
    bool taken() const { return !bytes.empty(); }
};

// the bytes surface_hash covers: [at, at + span) with span = min(pitch x h, ram_size - at)
inline uint32_t shot_span(uint32_t at, uint32_t pitch, uint32_t h, uint32_t ram_size)
{
    if (at >= ram_size) return 0;
    return (uint32_t)std::min<uint64_t>((uint64_t)pitch * h, ram_size - at);
}

inline uint32_t surface_fnv(const uint8_t *p, uint32_t n)
{
    uint32_t hash = 2166136261u;
    for (uint32_t i = 0; i < n; i++) hash = (hash ^ p[i]) * 16777619u;
    return hash;
}

inline void take_frame_shot(FrameShot &s, const uint8_t *ram, uint32_t ram_size, uint32_t at, uint32_t fmt,
                            uint32_t pitch, uint32_t w, uint32_t h)
{
    const uint32_t span = shot_span(at, pitch, h, ram_size);
    s.fmt = fmt, s.w = w, s.h = h, s.pitch = pitch;
    s.bytes.assign(ram + at, ram + at + span);
}

// a short shot (the surface ran past RAM) is padded with zeros, so the file always has pitch x h bytes
inline bool write_frame_shot(const char *path, const FrameShot &s)
{
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "OLIVEFRM fmt=%x w=%u h=%u pitch=%u\n", (unsigned)s.fmt, (unsigned)s.w, (unsigned)s.h, (unsigned)s.pitch);
    bool ok = fwrite(s.bytes.data(), 1, s.bytes.size(), f) == s.bytes.size();
    for (size_t i = s.bytes.size(); ok && i < (size_t)s.pitch * s.h; i++) ok = fputc(0, f) != EOF;
    return fclose(f) == 0 && ok;
}

}  // namespace olive
