// The software renderer's internals shared by its files: method offsets, float helpers.
#pragma once
#pragma GCC optimize("fp-contract=off")  // no fused multiply-add: the same pixels on every host
#include <float.h>
#include "common/log.h"
#include <math.h>

#include <cmath>
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hw/nv2a/nv2a.h"

namespace olive {

namespace {
enum : uint32_t {
    K_DMA_A = 0x184, K_DMA_B = 0x188, K_DMA_COLOR = 0x194, K_DMA_ZETA = 0x198, K_DMA_VERTEX_A = 0x19C,
    K_DMA_VERTEX_B = 0x1A0, K_CLIP_H = 0x200, K_CLIP_V = 0x204, K_SURFACE_FORMAT = 0x208, K_SURFACE_PITCH = 0x20C,
    K_COLOR_OFFSET = 0x210, K_ZETA_OFFSET = 0x214, K_ALPHA_ICW = 0x260, K_SPECFOG_CW0 = 0x288, K_SPECFOG_CW1 = 0x28C,
    K_FOG_COLOR = 0x2A8, K_ALPHA_TEST_ENABLE = 0x300, K_BLEND_ENABLE = 0x304, K_CULL_ENABLE = 0x308,
    K_DEPTH_TEST_ENABLE = 0x30C, K_ALPHA_FUNC = 0x33C, K_ALPHA_REF = 0x340, K_BLEND_SFACTOR = 0x344,
    K_BLEND_DFACTOR = 0x348, K_BLEND_COLOR = 0x34C, K_BLEND_EQUATION = 0x350, K_DEPTH_FUNC = 0x354,
    K_COLOR_MASK = 0x358, K_DEPTH_MASK = 0x35C, K_SHADE_MODE = 0x37C, K_CLIP_MIN = 0x394, K_CLIP_MAX = 0x398,
    K_CULL_FACE = 0x39C, K_FRONT_FACE = 0x3A0, K_COMBINER_FACTOR0 = 0xA60, K_COMBINER_FACTOR1 = 0xA80,
    K_ALPHA_OCW = 0xAA0, K_COLOR_ICW = 0xAC0, K_TRANSFORM_PROGRAM = 0xB00, K_TRANSFORM_CONSTANT = 0xB80,
    K_VERTEX_DATA2F = 0x1880, K_VERTEX_DATA4UB = 0x1940, K_VERTEX_DATA4F = 0x1A00, K_ARRAY_OFFSET = 0x1720,
    K_ARRAY_FORMAT = 0x1760, K_BEGIN_END = 0x17FC, K_ARRAY_ELEMENT16 = 0x1800, K_ARRAY_ELEMENT32 = 0x1808,
    K_DRAW_ARRAYS = 0x1810, K_INLINE_ARRAY = 0x1818, K_TEXTURE = 0x1B00, K_SPECFOG_FACTOR0 = 0x1E20,
    K_SPECFOG_FACTOR1 = 0x1E24, K_COLOR_OCW = 0x1E40, K_COMBINER_CONTROL = 0x1E60, K_SHADER_STAGE_PROGRAM = 0x1E70,
    K_TRANSFORM_EXECUTION_MODE = 0x1E94, K_PROGRAM_LOAD = 0x1E9C, K_PROGRAM_START = 0x1EA0, K_CONSTANT_LOAD = 0x1EA4,
};

inline float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
// the hardware keeps w away from 0 and infinity (keeping its sign)
inline float clamp_away_zero_inf(float t)
{
    if (t > 0 || f_bits(t) == 0) return clampf(t, bits_f(0x1F800000), bits_f(0x5F800000));
    return clampf(t, bits_f(0xDF800000), bits_f(0x9F800000));
}
// vertex program multiply: anything times zero is zero (even infinity or NaN); a NaN product is a positive NaN
// (nxdk_pgraph_tests Attrib float: -NaN * 1 shows white, while a moved -NaN colour shows black)
inline float vmul(float a, float b)
{
    // a zero or denormal factor (denormals are zero) gives zero: |x| < FLT_MIN is exactly "exponent bits 0", and is
    // false for NaN. Float compares only: on the Wii U a float's bits go through memory (no FPR -> GPR move)
    if (fabsf(a) < FLT_MIN || fabsf(b) < FLT_MIN) return 0.0f;
    float r = a * b;
    return r != r ? bits_f(0x7FC00000u) : r;
}
inline void argb_to_vec(uint32_t c, float v[4])
{
    v[0] = ((c >> 16) & 0xFF) / 255.0f;
    v[1] = ((c >> 8) & 0xFF) / 255.0f;
    v[2] = (c & 0xFF) / 255.0f;
    v[3] = (c >> 24) / 255.0f;
}
}  // namespace

bool warn_once(uint32_t key);  // true the first time a key is seen (a warning per unimplemented case)

}  // namespace olive
