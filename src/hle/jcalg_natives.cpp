// Library natives, JCALG1's depacker (group jcalg, off by default, marker jcalg): the token loop as an exact native at
// its head. Each token (a literal, a match, a mode change) is decoded on copies of the loop's state, checked against
// the budget and guest RAM, then committed; the native stops at the head before a token that does not fit, that ends
// the stream, the rare 256-literal block, a count of 0 or above 32 in a frame local, or memory it may not touch (the
// guest code runs those). The charge is the guest's instruction count of the tokens run (rep movsb counts one, as the
// interpreter). tests/ppc/jcalg_test.cpp.
#include "hle/native_util.h"
#include "hle/jcalg_natives.h"

namespace x86 {
namespace hle {
using namespace x86::jit;

namespace {
JcalgBuild g_jb;
uint32_t g_tree[1][3];
uint64_t g_paths[JC_PATHS], g_stops[JC_STOPS];
// the routine's first 0x3c bytes: frame, cld, pushes, the two arguments, the "JC" check, the stream start, edx's
// sentinel, [esp+0x14] = 8, ebx = 1, padding up to the loop head
const uint8_t ANCHOR[JCALG_HEAD] = {
    0x55, 0x8b, 0xec, 0x83, 0xc4, 0xf4, 0xfc, 0x53, 0x57, 0x56, 0x8b, 0x74, 0x24, 0x20, 0x8b, 0x7c, 0x24, 0x24, 0x66, 0x81,
    0x3e, 0x4a, 0x43, 0x0f, 0x85, 0xa8, 0x02, 0x00, 0x00, 0x83, 0xc6, 0x0a, 0x33, 0xdb, 0xba, 0x00, 0x00, 0x00, 0x80, 0xc7,
    0x44, 0x24, 0x14, 0x08, 0x00, 0x00, 0x00, 0x43, 0x8d, 0xa4, 0x24, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00};
constexpr uint32_t JCALG_FNV = 0xba19c09c;  // FNV-1a of the whole routine (no absolute operands: position independent)

uint32_t fnv1a(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
    return h;
}

// one token on copies of the loop state ([esp+0xc] literal base byte, [esp+0x10] literal bits, [esp+0x14] the far
// offset's low bits)
struct Tok {
    Memory *m;
    uint32_t esp;
    uint32_t eax, ecx, edx, ebx, esi, edi, ebp;
    uint32_t l0c, l10, l14;
    uint32_t n, lim;  // guest instructions so far, the most the token may cost
    uint32_t cf;      // CF out of the last adc eax, eax (a bit loop) or of add al
    bool bad;
    // the action to commit: 0 none, 1 literal byte, 2 copy
    int act;
    uint8_t lit;
    uint32_t coff, clen;
    unsigned path;
    // the tail's flag writer: op (LF_INC / LF_DEC / LF_SUB), a, b, r
    uint32_t fk, fa, fb, fr;

    // add edx, edx / jnz / (mov edx, [esi]; add esi, 4; stc; adc edx, edx): the bit is CF
    inline uint32_t getbit()
    {
        const uint32_t a = edx;
        edx = a << 1;
        if (edx) { n += 2; return a >> 31; }
        const uint8_t *p = m->translate(esi, 4);
        if (!p || overlaps(esi, 4, esp + 0xc, 12)) { bad = true; edx = 0x80000000u; return 0; }
        const uint32_t w = ld32(p);
        esi += 4, edx = (w << 1) | 1, n += 6;
        return w >> 31;
    }
    // ecx = k; xor eax, eax; loop: getbit; adc eax, eax; dec ecx; jnz (ecx ends 0)
    inline void bits(uint32_t k)
    {
        eax = 0;
        for (uint32_t i = 0; i < k; i++) {
            const uint32_t b = getbit();
            cf = eax >> 31, eax = eax << 1 | b, n += 3;
        }
        ecx = 0;
    }
    // ecx = 1; loop: getbit; adc ecx, ecx; getbit; jc loop
    inline uint32_t gamma()
    {
        uint32_t c = 1, more;
        do {
            c = c << 1 | getbit(), n++;
            more = getbit(), n++;
        } while (more && !bad && n <= lim);
        return c;
    }
};

// dst: [edi, +len) writable plain RAM or a watch, clear of the frame; src: readable
bool copy_ok(Tok &t, uint32_t src, uint32_t len)
{
    if (!len) return true;
    if (len > 0x1000000 || overlaps(t.edi, len, t.esp, 0x28) || overlaps(src, len, t.esp + 0xc, 12)) return false;
    uint8_t *d = t.m->translate(t.edi, len);
    return d && t.m->translate(src, len) && store_kind(*t.m, d, len) != 1;
}

// false: the guest runs this token (nothing changed)
bool token(Tok &t)
{
    t.n = 0, t.act = 0;
    uint32_t b = t.getbit();
    t.n += 1;  // jnc
    if (b) {   // 1: a literal of [esp+0x10] bits plus the base byte
        if (t.l10 - 1 >= 32) return g_stops[JC_S_COUNT]++, false;
        t.n += 4, t.bits(t.l10);
        const uint32_t s = (t.eax & 0xFF) + (t.l0c & 0xFF);
        t.cf = s >> 8, t.eax = (t.eax & ~0xFFu) | (s & 0xFF), t.n += 1;
        t.act = 1, t.lit = (uint8_t)s, t.n += 3, t.path = JC_LIT;
        return true;
    }
    b = t.getbit(), t.n += 1;
    if (b) {  // 01: a match, its length by gamma
        t.n += 2, t.ecx = t.gamma(), t.n += 3;
        t.ecx -= 2;
        if (!t.ecx) {  // the last offset again
            t.n += 4, t.eax = t.ebx, t.ecx = t.gamma(), t.n += 1;
            t.coff = t.eax, t.clen = t.ecx, t.path = JC_REP;
        } else {  // a far offset: (gamma - 3) << [esp+0x14] | [esp+0x14] bits, the length by gamma and the offset
            if (t.l14 - 1 >= 32) return g_stops[JC_S_COUNT]++, false;
            t.n += 7, t.ecx -= 1, t.eax = t.ecx;
            t.ebp = t.eax << (t.l14 & 31);
            t.bits(t.l14);
            t.n += 4, t.eax |= t.ebp, t.ebx = t.eax;
            t.ecx = t.gamma();
            uint32_t inc;
            t.n += 2;
            if (t.eax >= 0x10000) inc = 3;
            else if (t.n += 2, t.eax >= 0x37ff) inc = 2;
            else if (t.n += 2, t.eax >= 0x27f) inc = 1;
            else t.n += 2, inc = t.eax > 0x7f ? 0 : 4;
            t.n += inc, t.ecx += inc;
            t.coff = t.eax, t.clen = t.ecx, t.path = JC_FAR;
        }
        t.n += 6, t.act = 2;
        return true;
    }
    b = t.getbit(), t.n += 1;
    if (!b) {  // 000: a near match (7-bit offset, 2-bit length + 2); offset 0: the end, or new [esp+0x14] bits
        t.n += 5, t.bits(7);
        const uint32_t off = t.eax;
        t.n += 4, t.ebp = off, t.bits(2);
        t.n += 5, t.ecx = t.eax + 2, t.eax = off;
        if (off) {
            t.n += 2, t.ebx = off;
            t.coff = off, t.clen = t.ecx, t.act = 2, t.n += 6, t.path = JC_NEAR;
            return true;
        }
        t.n += 2;
        if (t.ecx == 2) return g_stops[JC_S_END]++, false;
        t.n += 3;
        t.bits(t.ecx + 1);
        t.n += 2, t.l14 = t.eax;
        t.fk = LF_DEC, t.fa = 1, t.fb = 0, t.fr = 0, t.path = JC_C0;
        return true;
    }
    // 001: a 4-bit short form
    t.n += 4, t.bits(4);
    t.n += 2, t.eax -= 1;
    if (!t.eax) {  // a zero byte
        t.act = 1, t.lit = 0, t.n += 3, t.path = JC_ZERO;
        return true;
    }
    t.n += 1;
    if ((int32_t)t.eax >= 0) {  // one byte from 1 .. 14 back
        t.n += 1, t.ecx = 1;
        t.coff = t.eax, t.clen = 1, t.act = 2, t.n += 6, t.path = JC_SHORT;
        return true;
    }
    b = t.getbit(), t.n += 1;
    if (b) return g_stops[JC_S_BLOCK]++, false;  // the 256-literal block (rare): the guest runs it
    // literal width: 7 bits plus a base byte, or 8 bits
    t.n += 5, t.bits(1);
    t.n += 5, t.eax += 7, t.l10 = t.eax, t.l0c = 0;
    if (t.eax == 8) {
        t.fk = LF_SUB, t.fa = 8, t.fb = 8, t.fr = 0, t.cf = 0, t.path = JC_E8;  // cmp eax, 8
        return true;
    }
    t.n += 3, t.bits(8);
    t.n += 2, t.l0c = t.eax & 0xFF;
    t.fk = LF_DEC, t.fa = 1, t.fb = 0, t.fr = 0, t.path = JC_E7;
    return true;
}
}  // namespace

bool jcalg_detect(BinkRead rd, void *ctx, const BinkRange *exec, size_t n, JcalgBuild &out)
{
    out = JcalgBuild();
    unsigned hits = 0;
    for (size_t i = 0; i < n; i++) {
        if (exec[i].hi <= exec[i].lo || exec[i].hi - exec[i].lo < JCALG_LEN) continue;
        const uint32_t span = exec[i].hi - exec[i].lo;
        const uint8_t *base = rd(ctx, exec[i].lo, span);
        if (!base) continue;
        for (const uint8_t *p = base, *end = base + span - JCALG_LEN + 1; p < end; p++) {
            p = (const uint8_t *)memchr(p, ANCHOR[0], (size_t)(end - p));
            if (!p) break;
            if (memcmp(p, ANCHOR, sizeof ANCHOR) || fnv1a(p, JCALG_LEN) != JCALG_FNV) continue;
            if (!hits++) out.fn = exec[i].lo + (uint32_t)(p - base);
        }
    }
    if (hits > 1) out.fn = 0, out.why = "the depacker found more than once";
    return out.found();
}
void jcalg_set_build(const JcalgBuild &b) { g_jb = b; }
const JcalgBuild &jcalg_build() { return g_jb; }
const uint64_t *jcalg_paths() { return g_paths; }
const uint64_t *jcalg_stops() { return g_stops; }
size_t jcalg_native_descs(const JcalgBuild &b, BinkRead rd, void *ctx, jit::NativeDesc out[1])
{
    if (!b.fn) return 0;
    const uint8_t *p = rd(ctx, b.fn, JCALG_LEN);
    if (!p) return 0;
    g_tree[0][0] = b.fn, g_tree[0][1] = b.fn + JCALG_LEN, g_tree[0][2] = fnv1a(p, JCALG_LEN);
    out[0] = NativeDesc{"jcalg_loop", "jcalg", b.fn + JCALG_HEAD, {}, native_jcalg_loop, NATIVE_DEFAULT_OFF | NATIVE_JUMP_TARGET};
    memcpy(out[0].sig, p + JCALG_HEAD, 16);
    out[0].tree = &g_tree[0], out[0].tree_n = 1;
    return 1;
}

// at the loop head (eip = entry + 0x3c): tokens until the budget, the end, or a token the guest must run
uint32_t native_jcalg_loop(Cpu &c, uint32_t budget)
{
    if (!g_jb.fn || (c.eflags & F_DF) || c.segbase[DS] || c.segbase[ES] || c.segbase[SS]) return 0;
    Memory &m = *c.mem;
    const uint32_t esp = c.r[ESP];
    uint8_t *L = m.translate(esp + 0xc, 12);
    if (!L) return 0;
    const int lk = store_kind(m, L, 12);
    if (lk == 1) return 0;
    Tok s;
    s.m = &m, s.esp = esp;
    s.eax = c.r[EAX], s.ecx = c.r[ECX], s.edx = c.r[EDX], s.ebx = c.r[EBX], s.esi = c.r[ESI], s.edi = c.r[EDI], s.ebp = c.r[EBP];
    s.l0c = L[0], s.l10 = ld32(L + 4), s.l14 = ld32(L + 8);
    const uint32_t l0c0 = s.l0c, l100 = s.l10, l140 = s.l14;
    uint32_t done = 0;
    for (;;) {
        Tok t = s;
        t.bad = false, t.lim = budget - done;
        if (!token(t)) break;
        if (t.bad) { g_stops[JC_S_MEM]++; break; }
        if (t.n > t.lim) { g_stops[JC_S_BUDGET]++; break; }
        if (t.act == 1) {
            uint8_t *d = m.translate(t.edi, 1);
            int k;
            if (!d || overlaps(t.edi, 1, esp, 0x28) || (k = store_kind(m, d, 1)) == 1) { g_stops[JC_S_MEM]++; break; }
            *d = t.lit;
            stored(m, d, 1, k);
            t.fk = LF_INC, t.fa = t.edi, t.fb = 0, t.fr = t.edi + 1;
            t.edi += 1;
        } else if (t.act == 2) {  // mov ebp, esi; mov esi, edi; sub esi, eax; rep movsb; mov esi, ebp
            const uint32_t src = t.edi - t.coff, len = t.clen;
            if (!copy_ok(t, src, len)) { g_stops[JC_S_MEM]++; break; }
            if (len) {
                uint8_t *d = m.translate(t.edi, len);
                const uint8_t *sp = m.translate(src, len);
                if (src < t.edi && src + len > t.edi) {
                    for (uint32_t i = 0; i < len; i++) d[i] = sp[i];  // overlapping: a byte at a time, as rep movsb
                } else if (src != t.edi) {
                    memmove(d, sp, len);
                }
                stored(m, d, len, store_kind(m, d, len));
            }
            t.fk = LF_SUB, t.fa = t.edi, t.fb = t.coff, t.fr = t.edi - t.coff;
            t.ebp = t.esi, t.edi += len, t.ecx = 0;
        }
        g_paths[t.path]++;
        done += t.n;
        s = t;
    }
    if (!done) return 0;
    c.r[EAX] = s.eax, c.r[ECX] = s.ecx, c.r[EDX] = s.edx, c.r[EBX] = s.ebx, c.r[ESI] = s.esi, c.r[EDI] = s.edi, c.r[EBP] = s.ebp;
    if (s.l0c != l0c0 || s.l10 != l100 || s.l14 != l140) {
        L[0] = (uint8_t)s.l0c, st32(L + 4, s.l10), st32(L + 8, s.l14);
        stored(m, L, 12, lk);
    }
    c.lf_kind = s.fk << 2 | 2, c.lf_a = s.fa, c.lf_b = s.fb, c.lf_r = s.fr;
    c.eflags = (c.eflags & ~F_CF) | (s.cf & 1);  // INC / DEC keep CF: the last adc's (or add al's)
    c.eip = g_jb.fn + JCALG_HEAD;
    return done;
}

}  // namespace hle
}  // namespace x86
