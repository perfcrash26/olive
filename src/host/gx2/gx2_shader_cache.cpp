// W13: compiled GX2 shader pairs kept across runs. CafeGLSL compiles a new combiner / vertex program pair on the
// submitter in 1-10 ms; a game's scene changes compile hundreds at once while the guest spins on the GPU (~7 % of its
// battery). Pairs compiled in a run are appended to <game dir>/olive-shaders.bin at exit and loaded at the next start,
// keyed by a 64-bit hash of the whole GLSL key (vertex + pixel text) plus its length.
#ifdef __WIIU__
#include "host/gx2/gx2_internal.h"

#include <string.h>

namespace olive {

namespace {
constexpr char MAGIC[8] = {'O', 'L', 'V', 'S', 'H', 'D', '0', '1'};

struct Out {
    std::vector<uint8_t> b;
    void raw(const void *p, size_t n) { b.insert(b.end(), (const uint8_t *)p, (const uint8_t *)p + n); }
    void u32(uint32_t v) { raw(&v, 4); }
    void str(const char *s)
    {
        const uint32_t n = s ? (uint32_t)strlen(s) : 0;
        u32(n);
        raw(s ? s : "", n);
    }
};

struct In {
    const uint8_t *p, *e;
    bool ok = true;
    void raw(void *d, size_t n)
    {
        if (!ok || (size_t)(e - p) < n) { ok = false, memset(d, 0, n); return; }
        memcpy(d, p, n), p += n;
    }
    uint32_t u32() { uint32_t v; raw(&v, 4); return v; }
    char *str()
    {
        const uint32_t n = u32();
        if (!ok || (size_t)(e - p) < n) { ok = false; return nullptr; }
        char *s = (char *)malloc(n + 1);
        memcpy(s, p, n), s[n] = 0, p += n;
        return s;
    }
    template <class T> T *array(uint32_t n) { return n ? (T *)calloc(n, sizeof(T)) : nullptr; }
};

// the parts both shader kinds share, after regs / size / program / mode
template <class S> void put_common(Out &o, const S *s)
{
    o.u32(s->uniformBlockCount);
    for (uint32_t i = 0; i < s->uniformBlockCount; i++) {
        o.str(s->uniformBlocks[i].name);
        o.u32(s->uniformBlocks[i].offset), o.u32(s->uniformBlocks[i].size);
    }
    o.u32(s->uniformVarCount);
    for (uint32_t i = 0; i < s->uniformVarCount; i++) {
        const GX2UniformVar &v = s->uniformVars[i];
        o.str(v.name);
        o.u32(v.type), o.u32(v.count), o.u32(v.offset), o.u32((uint32_t)v.block);
    }
    o.u32(s->initialValueCount), o.raw(s->initialValues, s->initialValueCount * sizeof(GX2UniformInitialValue));
    o.u32(s->loopVarCount), o.raw(s->loopVars, s->loopVarCount * sizeof(GX2LoopVar));
    o.u32(s->samplerVarCount);
    for (uint32_t i = 0; i < s->samplerVarCount; i++) {
        o.str(s->samplerVars[i].name);
        o.u32(s->samplerVars[i].type), o.u32(s->samplerVars[i].location);
    }
}

template <class S> void get_common(In &in, S *s)
{
    s->uniformBlockCount = in.u32();
    if (s->uniformBlockCount > 64) { in.ok = false; return; }
    s->uniformBlocks = in.array<GX2UniformBlock>(s->uniformBlockCount);
    for (uint32_t i = 0; i < s->uniformBlockCount; i++) {
        s->uniformBlocks[i].name = in.str();
        s->uniformBlocks[i].offset = in.u32(), s->uniformBlocks[i].size = in.u32();
    }
    s->uniformVarCount = in.u32();
    if (s->uniformVarCount > 1024) { in.ok = false; return; }
    s->uniformVars = in.array<GX2UniformVar>(s->uniformVarCount);
    for (uint32_t i = 0; i < s->uniformVarCount; i++) {
        GX2UniformVar &v = s->uniformVars[i];
        v.name = in.str();
        v.type = (GX2ShaderVarType)in.u32(), v.count = in.u32(), v.offset = in.u32(), v.block = (int32_t)in.u32();
    }
    s->initialValueCount = in.u32();
    if (s->initialValueCount > 1024) { in.ok = false; return; }
    s->initialValues = in.array<GX2UniformInitialValue>(s->initialValueCount);
    if (s->initialValues) in.raw(s->initialValues, s->initialValueCount * sizeof(GX2UniformInitialValue));
    s->loopVarCount = in.u32();
    if (s->loopVarCount > 1024) { in.ok = false; return; }
    s->loopVars = in.array<GX2LoopVar>(s->loopVarCount);
    if (s->loopVars) in.raw(s->loopVars, s->loopVarCount * sizeof(GX2LoopVar));
    s->samplerVarCount = in.u32();
    if (s->samplerVarCount > 64) { in.ok = false; return; }
    s->samplerVars = in.array<GX2SamplerVar>(s->samplerVarCount);
    for (uint32_t i = 0; i < s->samplerVarCount; i++) {
        s->samplerVars[i].name = in.str();
        s->samplerVars[i].type = (GX2SamplerVarType)in.u32(), s->samplerVars[i].location = in.u32();
    }
}

void *get_program(In &in, uint32_t size)
{
    if (!size || size > (4u << 20) || (size_t)(in.e - in.p) < size) { in.ok = false; return nullptr; }
    void *m = gpu_alloc(size, GX2_SHADER_PROGRAM_ALIGNMENT);
    if (!m) { in.ok = false; return nullptr; }
    in.raw(m, size);
    return m;
}
}  // namespace

uint64_t shader_key_hash(const std::string &key)
{
    uint32_t a = 2166136261u, b = 0x811C9DC5u ^ 0x5bd1e995u;
    for (unsigned char c : key) a = (a ^ c) * 16777619u, b = (b ^ c) * 0x01000193u + 0x9E3779B9u;
    return (uint64_t)a << 32 | b;
}

std::vector<uint8_t> shader_pair_save(const GX2VertexShader *vs, const GX2PixelShader *ps)
{
    Out o;
    o.raw(&vs->regs, sizeof vs->regs);
    o.u32(vs->size), o.u32(vs->mode), o.raw(vs->program, vs->size);
    put_common(o, vs);
    o.u32(vs->attribVarCount);
    for (uint32_t i = 0; i < vs->attribVarCount; i++) {
        const GX2AttribVar &v = vs->attribVars[i];
        o.str(v.name);
        o.u32(v.type), o.u32(v.count), o.u32(v.location);
    }
    o.u32(vs->ringItemsize), o.u32(vs->hasStreamOut), o.raw(vs->streamOutStride, sizeof vs->streamOutStride);
    o.raw(&ps->regs, sizeof ps->regs);
    o.u32(ps->size), o.u32(ps->mode), o.raw(ps->program, ps->size);
    put_common(o, ps);
    return std::move(o.b);
}

// the structures stay allocated for the whole run, as CafeGLSL's own (programs are never freed)
bool shader_pair_load(const uint8_t *p, size_t n, GX2VertexShader **vs_out, GX2PixelShader **ps_out)
{
    In in{p, p + n};
    GX2VertexShader *vs = (GX2VertexShader *)calloc(1, sizeof *vs);
    GX2PixelShader *ps = (GX2PixelShader *)calloc(1, sizeof *ps);
    in.raw(&vs->regs, sizeof vs->regs);
    vs->size = in.u32(), vs->mode = (GX2ShaderMode)in.u32();
    vs->program = get_program(in, vs->size);
    get_common(in, vs);
    vs->attribVarCount = in.ok ? in.u32() : 0;
    if (vs->attribVarCount > 32) in.ok = false;
    if (in.ok) {
        vs->attribVars = in.array<GX2AttribVar>(vs->attribVarCount);
        for (uint32_t i = 0; i < vs->attribVarCount; i++) {
            GX2AttribVar &v = vs->attribVars[i];
            v.name = in.str();
            v.type = (GX2ShaderVarType)in.u32(), v.count = in.u32(), v.location = in.u32();
        }
    }
    vs->ringItemsize = in.u32(), vs->hasStreamOut = (BOOL)in.u32();
    in.raw(vs->streamOutStride, sizeof vs->streamOutStride);
    in.raw(&ps->regs, sizeof ps->regs);
    ps->size = in.u32(), ps->mode = (GX2ShaderMode)in.u32();
    if (in.ok) ps->program = get_program(in, ps->size);
    if (in.ok) get_common(in, ps);
    if (!in.ok || in.p != in.e) return false;  // leaks the partial pair: a corrupt cache file is rare and reported
    *vs_out = vs, *ps_out = ps;
    return true;
}

void Gx2Renderer::shader_cache_load(const std::string &path)
{
    shader_cache_path = path;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { shader_cache_state = "none yet"; return; }
    std::vector<uint8_t> all;
    uint8_t buf[16384];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) all.insert(all.end(), buf, buf + got);
    fclose(f);
    if (all.size() < sizeof MAGIC || memcmp(all.data(), MAGIC, sizeof MAGIC)) {
        shader_cache_state = "bad header: rewritten at exit";
        shader_cache_rewrite = true;
        return;
    }
    size_t at = sizeof MAGIC;
    while (at + 16 <= all.size()) {
        uint64_t h;
        uint32_t keylen, len;
        memcpy(&h, &all[at], 8), memcpy(&keylen, &all[at + 8], 4), memcpy(&len, &all[at + 12], 4);
        if (len > all.size() - at - 16) break;
        auto &e = p_->disk[h];
        e.keylen = keylen;
        e.blob.assign(all.begin() + at + 16, all.begin() + at + 16 + len);
        at += 16 + len;
        shader_cache_entries++;
    }
    if (at != all.size()) shader_cache_state = "truncated tail: rewritten at exit", shader_cache_rewrite = true;
    else shader_cache_state = "loaded";
    shader_cache_bytes = all.size();
}

void Gx2Renderer::shader_cache_save()
{
    std::vector<Impl::FreshPair> fresh;
    {
        std::lock_guard<std::mutex> g(p_->fresh_mx);
        fresh.swap(p_->fresh);
    }
    if (shader_cache_path.empty() || (fresh.empty() && !shader_cache_rewrite)) return;
    FILE *f = fopen(shader_cache_path.c_str(), shader_cache_rewrite ? "wb" : "ab");
    if (!f) return;
    if (shader_cache_rewrite || ftell(f) == 0) fwrite(MAGIC, 1, sizeof MAGIC, f);
    auto put = [f](uint64_t h, uint32_t keylen, const std::vector<uint8_t> &b) {
        const uint32_t len = (uint32_t)b.size();
        fwrite(&h, 8, 1, f), fwrite(&keylen, 4, 1, f), fwrite(&len, 4, 1, f);
        fwrite(b.data(), 1, b.size(), f);
    };
    if (shader_cache_rewrite)  // what loaded cleanly is kept
        for (auto &kv : p_->disk) put(kv.first, kv.second.keylen, kv.second.blob);
    for (auto &e : fresh) put(e.hash, e.keylen, e.blob), shader_cache_saved++;
    fflush(f);
    fclose(f);
    shader_cache_rewrite = false;
}

}  // namespace olive
#endif
