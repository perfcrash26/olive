// GX2 present: the guest's front buffer (and the video overlay over it) drawn to the TV / gamepad scan buffer
// (gx2_renderer.h)
#ifdef __WIIU__
#include "host/gx2/gx2_internal.h"

namespace olive {

bool Gx2Renderer::present(const uint8_t *image, unsigned w, unsigned h, unsigned pitch, GX2ColorBuffer *dst, void *dst_ctx, bool again,
                          const Nv2a::Overlay *ov, const uint8_t *ov_image)
{
    Impl &P = *p_;
    if (P.failed || !image || !w || !h || !dst) return false;
    const OSTime pt0 = OSGetSystemTime();
    struct PresentTimer {
        uint64_t &acc; OSTime t0;
        ~PresentTimer() { acc += OSGetSystemTime() - t0; }
    } present_timer{present_ticks, pt0};
    static const uint8_t *last_image = nullptr, *last_src = nullptr;  // the previous call's frame and what was flushed
    again = again && image == last_image && last_src;
    if (!P.ctx && !P.init()) { P.failed = true; return false; }
    static const char *PRESENT_PS =
        // every output of VERTEX_SHADER up to v_t0, in order: the inputs pair up by position
        "#version 430 core\nin vec4 v_d0;\nin vec4 v_d1;\nin vec4 v_fog;\nin vec4 v_t0;\nlayout(binding = 0) uniform sampler2D tex0;\nout vec4 color;\n"
        "void main() { vec4 s = texture(tex0, v_t0.xy); color = vec4(s.b, s.g, s.r, 1.0); }\n";
    Program *prog = P.program(PRESENT_PS);
    if (!prog || prog->samplers[0] < 0) return false;
    // the guest's frame as a linear texture where it lies; else (pitch / alignment GX2 can't take) a copy
    GX2Texture tx;
    memset(&tx, 0, sizeof tx);
    GX2Surface &sf = tx.surface;
    sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
    sf.width = w;
    sf.height = h;
    sf.depth = 1;
    sf.mipLevels = 1;
    sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    sf.aa = GX2_AA_MODE1X;
    sf.use = GX2_SURFACE_USE_TEXTURE;
    sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&sf);
    const uint8_t *src = image;
    if (again) src = last_src, present_reuses++;  // copied and flushed for the first screen just before
    else if (sf.pitch * 4 != pitch || ((uintptr_t)image & (sf.alignment - 1))) {
        static uint8_t *copy = nullptr;
        static uint32_t copy_size = 0;
        if (copy_size < sf.imageSize) {
            GX2DrawDone();
            if (copy) MEMFreeToDefaultHeap(copy);
            copy = (uint8_t *)gpu_alloc(sf.imageSize, sf.alignment);
            copy_size = copy ? sf.imageSize : 0;
            if (!copy) return false;
        }
        for (unsigned y = 0; y < h; y++) memcpy(copy + (size_t)y * sf.pitch * 4, image + (size_t)y * pitch, w * 4);
        src = copy;
        present_copies++;
    }
    sf.image = (void *)src;
    tx.viewFirstMip = 0;
    tx.viewNumMips = 1;
    tx.viewFirstSlice = 0;
    tx.viewNumSlices = 1;
    tx.compMap = 0x00010203;
    GX2InitTextureRegs(&tx);
    if (!again) {
        DCFlushRange((void *)src, sf.imageSize);  // CPU-drawn parts (and the copy) reach memory
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), (void *)src, sf.imageSize);
    }
    last_image = image, last_src = src;
    GX2Sampler smp;
    GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_LINEAR);

    p_->state_valid = false;  // G3: another context (the screen's)
    GX2ContextState *ctx = (GX2ContextState *)dst_ctx;
    GX2ClearColor(dst, 0.0f, 0.0f, present_debug ? 0.5f : 0.0f, 1.0f);  // present_debug: blue bars
    GX2SetContextState(ctx);
    const float W = (float)dst->surface.width, H = (float)dst->surface.height;
    GX2SetColorBuffer(dst, GX2_RENDER_TARGET_0);
    GX2SetViewport(0, 0, W, H, 0.0f, 1.0f);
    GX2SetScissor(0, 0, dst->surface.width, dst->surface.height);
    GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, FALSE, FALSE);
    GX2SetDepthStencilControl(FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS, FALSE, FALSE, GX2_COMPARE_FUNC_ALWAYS,
                              GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_COMPARE_FUNC_ALWAYS, GX2_STENCIL_FUNCTION_KEEP, GX2_STENCIL_FUNCTION_KEEP,
                              GX2_STENCIL_FUNCTION_KEEP);
    GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, FALSE, TRUE);
    GX2SetTargetChannelMasks(GX2_CHANNEL_MASK_RGBA, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0, (GX2ChannelMask)0);
    float vs[4] = {2.0f / W, -2.0f / H, 0, 1.0f};
    uint8_t *vb = P.alloc(16, GX2_UNIFORM_BLOCK_ALIGNMENT);
    swap_copy(vb, vs, 16);
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), vb, 16);
    const float qw = H * 4.0f / 3.0f, fx0 = (W - qw) / 2, fx1 = fx0 + qw, fy0 = 0, fy1 = H;
    const float corner[6][4] = {{fx0, fy0, 0, 0}, {fx1, fy0, 1, 0}, {fx0, fy1, 0, 1},
                                {fx1, fy0, 1, 0}, {fx1, fy1, 1, 1}, {fx0, fy1, 0, 1}};
    float *vtx = (float *)P.alloc(6 * VTX_BYTES, 256);
    memset(vtx, 0, 6 * VTX_BYTES);
    for (int i = 0; i < 6; i++) {
        float *o = vtx + i * VTX_FLOATS;
        o[0] = corner[i][0], o[1] = corner[i][1], o[2] = 0.0f, o[3] = 1.0f;
        o[16] = corner[i][2], o[17] = corner[i][3], o[19] = 1.0f;  // a_t0 (offset 64)
    }
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
    GX2SetShaderMode(GX2_SHADER_MODE_UNIFORM_BLOCK);
    GX2SetFetchShader(&prog->fetch);
    GX2SetVertexShader(prog->vs);
    GX2SetPixelShader(prog->ps);
    if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
    GX2SetPixelTexture(&tx, prog->samplers[0]);
    GX2SetPixelSampler(&smp, prog->samplers[0]);
    GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
    if (ov && ov_image && ov->active) present_overlay(*ov, ov_image, tx, vb, fx0, qw / w, H / h, again);
    P.pending = true;  // the stream holds this draw's data until the next sync
    presents++;
    return true;
}

// The video overlay (PVIDEO) over the frame just drawn, as scanout composites it: the YUV 4:2:2 surface (two pixels
// per 32-bit texel) sampled nearest at the in-point and steps, BT.601 to RGB, inside the output rectangle (frame
// pixels, placed like the frame: x0 + x * sx, y * sy), and with keying on only where the frame holds the colour key
// (an alpha test). Called by present only while the guest has the overlay running.
void Gx2Renderer::present_overlay(const Nv2a::Overlay &ov, const uint8_t *image, GX2Texture &frame, uint8_t *vb, float x0,
                                  float sx, float sy, bool again)
{
    Impl &P = *p_;
    static const char *OVERLAY_PS =
        "#version 430 core\nin vec4 v_d0;\nin vec4 v_d1;\nin vec4 v_fog;\nin vec4 v_t0;\nin vec4 v_t1;\n"
        "layout(binding = 0) uniform sampler2D tex0;\nlayout(binding = 1) uniform sampler2D tex1;\nout vec4 color;\n"
        "void main() {\n"
        // the texel's bytes as r g b a; v_d1.y 1: UYVY (U Y0 V Y1) -> Y0 U Y1 V (YUY2)
        "  vec4 p = texture(tex0, v_t0.xy);\n  vec4 q = mix(p, p.grab, v_d1.y);\n"
        "  float y = mix(q.r, q.b, step(0.5, fract(v_t0.z * 0.5)));\n"  // v_t0.z: the source pixel's x (Y0 even, Y1 odd)
        "  float yy = 1.164 * (y - 0.0627451), u = q.g - 0.5019608, v = q.a - 0.5019608;\n"
        "  vec3 c = clamp(vec3(yy + 1.596 * v, yy - 0.392 * u - 0.813 * v, yy + 2.017 * u), 0.0, 1.0);\n"
        // the colour key against the frame's texel (B, G, R bytes as r g b); v_d1.x 0: no keying
        "  vec3 d = abs(texture(tex1, v_t1.xy).rgb - v_d0.rgb);\n"
        "  color = vec4(c, mix(1.0, step(max(d.r, max(d.g, d.b)), 0.002), v_d1.x));\n}\n";
    Program *prog = P.program(OVERLAY_PS);
    if (!prog || prog->samplers[0] < 0) return;
    const unsigned tw = std::min(ov.pitch / 4, 2048u), th = std::min(ov.in_h + (ov.t0 >> 3) + 1, 2048u);
    if (!tw) return;
    GX2Texture tx;
    memset(&tx, 0, sizeof tx);
    GX2Surface &sf = tx.surface;
    sf.dim = GX2_SURFACE_DIM_TEXTURE_2D;
    sf.width = tw;
    sf.height = th;
    sf.depth = 1;
    sf.mipLevels = 1;
    sf.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    sf.aa = GX2_AA_MODE1X;
    sf.use = GX2_SURFACE_USE_TEXTURE;
    sf.tileMode = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&sf);
    static const uint8_t *last_src = nullptr;
    const uint8_t *src = image;
    if (again && last_src) src = last_src;
    else if (sf.pitch * 4 != ov.pitch || ((uintptr_t)image & (sf.alignment - 1))) {
        static uint8_t *copy = nullptr;
        static uint32_t copy_size = 0;
        if (copy_size < sf.imageSize) {
            GX2DrawDone();
            if (copy) MEMFreeToDefaultHeap(copy);
            copy = (uint8_t *)gpu_alloc(sf.imageSize, sf.alignment);
            copy_size = copy ? sf.imageSize : 0;
            if (!copy) return;
        }
        for (unsigned y = 0; y < th; y++) memcpy(copy + (size_t)y * sf.pitch * 4, image + (size_t)y * ov.pitch, tw * 4);
        src = copy;
        overlay_copies++;
    }
    sf.image = (void *)src;
    tx.viewNumMips = 1;
    tx.viewNumSlices = 1;
    tx.compMap = 0x00010203;
    GX2InitTextureRegs(&tx);
    if (!(again && last_src)) {
        DCFlushRange((void *)src, sf.imageSize);
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE), (void *)src, sf.imageSize);
    }
    last_src = src;
    GX2Sampler smp;
    GX2InitSampler(&smp, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_POINT);
    // source pixels (x in Y samples) at the rectangle's edges: in-point plus the steps (20-bit fractions)
    const float s0 = ov.s0 / 16.0f, t0 = ov.t0 / 8.0f, s1 = s0 + ov.out_w * (ov.ds_dx / 1048576.0f),
                t1 = t0 + ov.out_h * (ov.dt_dy / 1048576.0f);
    const float fw = frame.surface.width, fh = frame.surface.height;
    const float ox0 = (float)ov.out_x, oy0 = (float)ov.out_y, ox1 = ox0 + ov.out_w, oy1 = oy0 + ov.out_h;
    const float key[3] = {(ov.key & 0xFF) / 255.0f, ((ov.key >> 8) & 0xFF) / 255.0f, ((ov.key >> 16) & 0xFF) / 255.0f};
    float *vtx = (float *)P.alloc(6 * VTX_BYTES, 256);
    memset(vtx, 0, 6 * VTX_BYTES);
    const int corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
    for (int i = 0; i < 6; i++) {
        float *o = vtx + i * VTX_FLOATS;
        const float fx = corner[i][0] ? ox1 : ox0, fy = corner[i][1] ? oy1 : oy0, sxp = corner[i][0] ? s1 : s0,
                    typ = corner[i][1] ? t1 : t0;
        o[0] = x0 + fx * sx, o[1] = fy * sy, o[2] = 0.0f, o[3] = 1.0f;
        o[4] = key[0], o[5] = key[1], o[6] = key[2], o[7] = 1.0f;     // a_d0: the colour key
        o[8] = ov.keyed ? 1.0f : 0.0f, o[9] = ov.uyvy ? 1.0f : 0.0f;  // a_d1
        o[16] = sxp / (2.0f * tw), o[17] = typ / th, o[18] = sxp, o[19] = 1.0f;  // a_t0: the surface; z: the Y sample
        o[20] = fx / fw, o[21] = fy / fh, o[23] = 1.0f;                       // a_t1: the frame (the key test)
    }
    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER), vtx, 6 * VTX_BYTES);
    GX2SetFetchShader(&prog->fetch);
    GX2SetVertexShader(prog->vs);
    GX2SetPixelShader(prog->ps);
    if (prog->vs_block >= 0) GX2SetVertexUniformBlock(prog->vs_block, 16, vb);
    GX2SetPixelTexture(&tx, prog->samplers[0]);
    GX2SetPixelSampler(&smp, prog->samplers[0]);
    if (prog->samplers[1] >= 0) GX2SetPixelTexture(&frame, prog->samplers[1]), GX2SetPixelSampler(&smp, prog->samplers[1]);
    GX2SetAlphaTest(ov.keyed ? TRUE : FALSE, GX2_COMPARE_FUNC_GREATER, 0.5f);
    GX2SetAttribBuffer(0, 6 * VTX_BYTES, VTX_BYTES, vtx);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 6, 0, 1);
    GX2SetAlphaTest(FALSE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    overlay_presents++;
}

}  // namespace olive
#endif
