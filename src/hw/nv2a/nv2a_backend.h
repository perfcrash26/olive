// The NV2A's renderer interface: what the device hands a host renderer (host/gx2 on the Wii U; without one, or
// when it refuses, the software renderer in host/sw draws). The renderer reads the device's state through Nv2a's
// renderer view (kelvin_words, program, constants, inline_attrs, dma_object; nv2a.h).
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <vector>

namespace olive {

class Nv2a;

// a transformed vertex as the rasterizer sees it
enum { NV_A_D0, NV_A_D1, NV_A_B0, NV_A_B1, NV_A_FOG, NV_A_T0, NV_NATTR = NV_A_T0 + 4 };  // interpolated outputs
struct Nv2aVtx {
    int32_t x, y;  // screen position in 1/16 pixel
    float z, w;    // depth in surface units (0 .. 0xFFFF / 0xFFFFFF), clip w
    float a[NV_NATTR][4];
};

class Nv2aBackend {
public:
    virtual ~Nv2aBackend() = default;
    // draw culled triangles (3 vertices each) with the current PGRAPH state; false: unsupported, use software
    virtual bool draw(Nv2a &gpu, const std::vector<Nv2aVtx> &tris) = 0;
    // draw a primitive (BEGIN_END mode prim) from n vertices' untransformed program inputs (64 floats each), running
    // the current vertex program on the GPU; false: not taken (the CPU transforms them as usual)
    virtual bool draw_program(Nv2a &gpu, const float *in, size_t n, unsigned prim)
    {
        (void)gpu, (void)in, (void)n, (void)prim;
        return false;
    }
    // draw a primitive from n indices into the vertex arrays (ARRAY_ELEMENT / DRAW_ARRAYS), reading the arrays
    // themselves on the GPU; false: not taken (the indices are fetched and drawn as usual)
    // (imin / imax: the smallest and largest index, found by the parser)
    virtual bool draw_arrays(Nv2a &gpu, const uint32_t *idx, size_t n, unsigned prim, uint32_t imin, uint32_t imax)
    {
        (void)gpu, (void)idx, (void)n, (void)prim, (void)imin, (void)imax;
        return false;
    }
    // the GPU finished: its writes to guest RAM are visible to the CPU
    virtual void sync() = 0;
    virtual bool pending() const = 0;
    // the zeta surface was cleared: depth and/or stencil to the Z24S8 value zstencil
    virtual void clear_zeta(Nv2a &gpu, uint32_t zstencil, bool depth, bool stencil) = 0;
    // the pusher stopped: submit what is queued (draws no longer flush one by one)
    virtual void kick() {}
    // occlusion queries: the samples counted on the GPU since the last take (it waits for them itself: no write-back
    // of the targets), and dropping the ones begun before a CLEAR_REPORT_VALUE
    virtual uint32_t occlusion_take() { return 0; }
    virtual uint64_t gpu_wait_ticks() const { return 0; }  // time spent waiting for the GPU hardware (GX2DrawDone: queries, syncs)
    virtual void occlusion_clear() {}
    // clear the colour surface's rectangle x0..x1, y0..y1 (inclusive, already clipped) to the 32-bit value c
    // (guest byte order), writing only the bytes in mask m; false: not a surface the backend renders (CPU clears)
    virtual bool clear_color(Nv2a &gpu, int x0, int y0, int x1, int y1, uint32_t c, uint32_t m)
    {
        (void)gpu, (void)x0, (void)y0, (void)x1, (void)y1, (void)c, (void)m;
        return false;
    }
    // guest RAM [lo, hi) overlaps a surface the backend renders (its results reach RAM at sync); true if unsure
    virtual bool target_overlap(uint32_t lo, uint32_t hi) const { (void)lo, (void)hi; return true; }
    // a swizzled R5G6B5 target that is exactly guest RAM [lo, hi) cleared to one 16-bit value on its tiled copy
    virtual bool clear_whole16(uint32_t lo, uint32_t hi, uint32_t c16) { (void)lo, (void)hi, (void)c16; return false; }
};

}  // namespace olive
