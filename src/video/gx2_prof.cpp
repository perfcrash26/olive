// GX2 renderer: the measurement markers texprof (M1: textures) and vtxprof (M2: vertex path). Called from draw_impl only
// with the marker on; the tables are plain counters the stats thread reads (bench_stats_prof.cpp)
#ifdef __WIIU__
#include "video/gx2_internal.h"

namespace olive {

static uint32_t mix3(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t h = (a ^ 0x9E3779B9u) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13) ^ b) * 0xC2B2AE35u;
    h = (h ^ (h >> 16) ^ c) * 0x27D4EB2Fu;
    return h ^ (h >> 15);
}

Gx2Renderer::TexProf *Gx2Renderer::texprof_at(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes)
{
    if (!texprof_tab) texprof_tab = (TexProf *)calloc(TEXPROF_N, sizeof(TexProf));
    if (!texprof_tab) return nullptr;
    const uint32_t wh = t.w << 16 | t.h, fmt = t.t[1];
    for (uint32_t i = mix3(tb, fmt, wh), n = 0; n < 16; n++, i++) {
        TexProf &e = texprof_tab[i & (TEXPROF_N - 1)];
        if (!e.used) {
            e.addr = tb, e.fmt = fmt, e.wh = wh, e.pitch = t.linear_layout ? t.pitch : 0, e.bytes = bytes, e.color = (uint8_t)t.color;
            __sync_synchronize();
            e.used = 1;
            return &e;
        }
        if (e.addr == tb && e.fmt == fmt && e.wh == wh) return &e;
    }
    texprof_full++;
    return nullptr;
}

// a texture hashed on the cache path: the not-watchable ones (every use hashed in full) with why and the target under them
void Gx2Renderer::texprof_hash(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, bool watchable, bool in_ram, bool has_watch, uint64_t ticks)
{
    if (watchable) return;
    TexProf *e = texprof_at(t, tb, bytes);
    if (!e) return;
    e->unw_n++, e->unw_ticks += ticks;
    uint8_t why = (in_ram ? 0 : 2) | (has_watch ? 0 : 4);
    for (auto &kv : p_->targets) {
        const Impl::Target &x = kv.second;
        if (tb < x.addr + x.bytes && x.addr < tb + bytes) {
            why |= 1;
            e->tg_addr = x.addr, e->tg_bytes = x.bytes, e->tg_fmt = x.cfmt | (x.swz ? 0x100 : 0) | x.gbpp << 12;
            e->tg_match = x.addr == tb ? (x.bytes == bytes ? 2 : 1) : 0;
            if (x.addr == tb) break;  // an exact base match is the interesting one
        }
    }
    e->unw_why = why;
}

// the I8 indices as a linear w x h byte image (the 8-bit upload a GPU palette lookup would need)
static void i8_linear(const uint8_t *ram, uint32_t mask, const Nv2a::TexView &t, uint8_t *out)
{
    const unsigned w = t.w, h = t.h;
    if (t.linear_layout) {
        for (unsigned v = 0; v < h; v++)
            for (unsigned u = 0; u < w; u++) out[v * w + u] = ram[(t.base + v * t.pitch + u) & mask];
        return;
    }
    // swizzled: u and v bits interleaved (as tex_decode's su / sv tables)
    static uint32_t su[4096], sv[4096];
    if (w > 4096 || h > 4096) return;
    for (unsigned u = 0; u < w; u++) {
        uint32_t o = 0, bit = 1;
        for (uint32_t m = 1; m < w || m < h; m <<= 1) {
            if (m < w) { if (u & m) o |= bit; bit <<= 1; }
            if (m < h) bit <<= 1;
        }
        su[u] = o;
    }
    for (unsigned v = 0; v < h; v++) {
        uint32_t o = 0, bit = 1;
        for (uint32_t m = 1; m < w || m < h; m <<= 1) {
            if (m < w) bit <<= 1;
            if (m < h) { if (v & m) o |= bit; bit <<= 1; }
        }
        sv[v] = o;
    }
    const uint32_t base = t.base;
    for (unsigned v = 0; v < h; v++) {
        uint8_t *o = out + v * w;
        const uint32_t row = base + sv[v];
        for (unsigned u = 0; u < w; u++) o[u] = ram[(row + su[u]) & mask];
    }
}

// a decode (cache miss): why, its time; I8: the 8-bit deswizzle time and the bytes that changed since the last decode
void Gx2Renderer::texprof_decode(Nv2a &g, const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, uint64_t palkey, uint64_t ticks)
{
    TexProf *e = texprof_at(t, tb, bytes);
    if (!e) return;
    const bool over_tg = p_->overlaps_target(tb, tb + bytes);
    int why = e->dec_n == 0 ? 0 : over_tg ? 3 : 1;
    e->dec_n++, e->dec_ticks += ticks;
    if (t.color == 0x0B && t.w <= 4096 && t.h <= 4096) {
        const uint32_t n = t.w * t.h;
        static std::vector<uint8_t> lin;
        if (lin.size() < n) lin.resize(n);
        const uint64_t t0 = __builtin_ppc_get_timebase();
        i8_linear(g.ram, g.ram_size - 1, t, lin.data());
        e->dswz_ticks += __builtin_ppc_get_timebase() - t0;
        if (e->shadow) {
            uint32_t d = 0;
            for (uint32_t i = 0; i < n; i++) d += lin[i] != e->shadow[i];
            e->chg_n++, e->chg_bytes += d;
            if (!d && why == 1) why = 2;  // the indices are the same: the palette changed
            memcpy(e->shadow, lin.data(), n);
        } else if (texprof_shadow_bytes + n <= (16u << 20) && (e->shadow = (uint8_t *)malloc(n))) {
            texprof_shadow_bytes += n;
            memcpy(e->shadow, lin.data(), n);
        }
        (void)palkey;
    }
    e->why[why]++;
}

// a stage bind through the texture cache: uses; I8: palette changes and the filtering / combiner use (TEXI8F)
void Gx2Renderer::texprof_bind(const Nv2a::TexView &t, uint32_t tb, uint32_t bytes, uint64_t palkey, bool atest, bool blend)
{
    TexProf *e = texprof_at(t, tb, bytes);
    if (!e) return;
    e->uses++;
    if (t.color != 0x0B) return;
    const uint32_t ph = (uint32_t)palkey ^ (uint32_t)(palkey >> 32);
    if (e->uses > 1 && ph != e->pal_last) e->pal_chg++;
    e->pal_last = ph;
    bool seen = false;
    for (unsigned i = 0; i < 16 && i < e->npal; i++) seen |= e->pals[i] == ph;
    if (!seen) {
        e->pals[e->npal & 15] = ph;
        if (e->npal < 255) e->npal++;
    }
    i8f_binds++;
    const unsigned mag = (t.filter >> 24) & 0xF, min = (t.filter >> 16) & 0xFF;
    i8f_mag[mag == 1 ? 0 : 1]++;
    i8f_min[min >= 3 && min <= 6 ? 2 : (min == 1 ? 0 : 1)]++;
    if (((t.t[1] >> 16) & 0xF) > 1) i8f_mips++;
    i8f_addr[t.address & 7]++;
    if (atest) i8f_atest++;
    if (t.t[3] & 4) i8f_akill++;
    if (t.t[3] & 3) i8f_ckey++;
    if (blend) i8f_blend++;
}

// a direct-array range: reused or copied (why), by draw kind; copied ranges diffed against their last copy (VBDYN)
void Gx2Renderer::vtxprof_range(Nv2a &g, uint32_t lo, uint32_t len, int why, uint32_t kind)
{
    vbr_n[why]++, vbr_bytes[why] += len;
    VbKind *k = nullptr;
    for (uint32_t i = mix3(kind, 0, 0), n = 0; n < VBKIND_N; n++, i++) {
        VbKind &x = vbk[i & (VBKIND_N - 1)];
        if (x.key == kind) { k = &x; break; }
        if (!x.key) { x.key = kind; k = &x; break; }
    }
    if (k) {
        k->ranges++;
        if (why != VBR_REUSED) k->copied++, k->bytes += len;
    }
    if (why == VBR_REUSED) return;
    if (!vbd_tab) vbd_tab = (VbDyn *)calloc(VBDYN_N, sizeof(VbDyn));
    if (!vbd_tab) return;
    VbDyn *e = nullptr;
    for (uint32_t i = mix3(lo, len, 1), n = 0; n < 16; n++, i++) {
        VbDyn &x = vbd_tab[i & (VBDYN_N - 1)];
        if (!x.used) {
            x.lo = lo, x.len = len;
            __sync_synchronize();
            x.used = 1;
            e = &x;
            break;
        }
        if (x.lo == lo && x.len == len) { e = &x; break; }
    }
    if (!e) { vbd_full++; return; }
    e->copies++;
    const uint8_t *src = g.ram + lo;
    if (e->shadow) {
        uint32_t d = 0;
        for (uint32_t i = 0; i < len; i++) d += src[i] != e->shadow[i];
        if (d) e->changed++, e->chg_bytes += d;
        else {
            vbr_same_n++, vbr_same_bytes += len;
            if (k) k->same++;
        }
        if (d) memcpy(e->shadow, src, len);
    } else if (vbd_shadow_bytes + len <= (16u << 20) && (e->shadow = (uint8_t *)malloc(len))) {
        vbd_shadow_bytes += len;
        memcpy(e->shadow, src, len);
    }
}

// a vertex program hash computed (its words were written): distinct programs in the window, the same one again
void Gx2Renderer::vtxprof_vp(uint64_t vh)
{
    for (uint32_t i = mix3((uint32_t)vh, (uint32_t)(vh >> 32), 2), n = 0; n < 16; n++, i++) {
        VpProf &x = vpp[i & (VPPROF_N - 1)];
        if (x.vh == vh) { x.uses++; return; }
        if (!x.vh) { x.vh = vh; x.uses++; return; }
    }
}

// a new constant block (why: 0 none yet, 1 stream wrapped, 2 layout, 3 contents): words, rows changed against the
// previous block (same layout), seen among the last 64 blocks
void Gx2Renderer::vtxprof_block(const uint32_t *words, size_t n, int why, const uint32_t *prev, size_t prev_n)
{
    vsc_new[why]++, vsc_words += n;
    if (prev && prev_n == n)
        for (size_t r = 0; r + 4 <= n; r += 4) vsc_rows += memcmp(words + r, prev + r, 16) != 0;
    uint64_t h = 1469598103934665603ull ^ n;
    for (size_t i = 0; i < n; i++) h = (h ^ words[i]) * 1099511628211ull;
    for (uint64_t x : vsc_ring)
        if (x == h) { vsc_seen++; break; }
    vsc_ring[vsc_ring_at++ & 63] = h;
}

}  // namespace olive
#endif
