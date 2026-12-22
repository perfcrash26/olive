// Bink 1 found by its code (bink_detect.h). The pieces and their wildcards come from the five 1998-1999 builds at
// hand (two titles, their XDemos launchers and a demo; tests/bink/detect_test.cpp lists them): an operand is left out
// when it differs between them (absolute addresses, call offsets) or is an immediate the build sizes (BinkOpen's
// clear count); everything else, the HBINK field offsets included, must be the same bytes. tests/bink/detect.
#include "hle/bink_detect.h"

#include <string.h>

namespace x86 {
namespace hle {
namespace {

// a piece: its first bytes as the anchor (hex, ?? = any byte), its length, the 4-byte operands left out (offsets) and
// the FNV-1a of the rest of its bytes
struct Piece {
    const char *name;
    const char *anchor;
    uint32_t len;
    uint16_t wild[48];
    uint32_t fnv;
};

// ExpandBink (stdcall, 14 arguments): its entry
const Piece P_EXPAND = {"ExpandBink", "f7 44 24 38 00 00 10 00 53 8b 5c 24 24 55 8b 6c 24 3c 56 8b 74 24 24 57", 0x40, {}, 0xb2bffccc};
// BinkDoFrame's entry: `mov eax, [ebx + frame_off]; cmp eax, [ebx + 0xc]` (the frame already decoded)
const Piece P_DOFRAME = {"BinkDoFrame", "83 ec 14 53 8b 5c 24 1c 55 33 ed 3b dd 74 0b 8b 83", 0x1b, {}, 0x67553562};
// BinkDoFrame's call to ExpandBink (ebx = HBINK; FrameNum at 0x0c, the planes at 0xbc / 0xc4, plane sizes 0xcc / 0xd0,
// the change mask 0xdc): call at +0x54, the return site at +0x59 (`xor [ebx + 0xb8], 1`)
const Piece P_DFCALL = {"BinkDoFrame's ExpandBink call", "8b 53 0c 8b 54 97 fc 83 e2 01 52 8b 93 d0 00 00 00 56 52 8b 93 cc 00 00", 0x60, {0x55},
                        0xefd77723};
// BinkCopyToBuffer's call to the BINK32 full-frame converter (esi = HBINK): call at +0x3b, return site +0x40
const Piece P_CTBCALL = {"BinkCopyToBuffer's BINK32 call", "8b 96 d0 00 00 00 8b 86 cc 00 00 00 8b 8e 18 02 00 00 57 52 8b 96 14 02", 0x45,
                         {0x3c, 0x41}, 0xf548c2c9};
// the BINK32 full-frame converter: pushes its surface descriptor (+0xd: 4 bytes a pixel, the two row loops), calls the
// shared setup (+0x41)
const Piece P_COPY32 = {"BINK32 full-frame converter", "8b 44 24 30 8b 4c 24 2c 8b 54 24 24 68 ?? ?? ?? ?? 6a 00 50", 0x4c, {0xd, 0x42}, 0xe48f4a29};
const Piece P_SETUP = {"converter setup", "8b 54 24 10 83 ec 08 53 55 8b 6c 24 14 8b d9 8b 4c 24 38 56", 0x40, {}, 0xf8b875fe};
// the two BINK32 row loops (the descriptor's): MMX, 4 pixels an iteration, two row pairs a call
const Piece P_ROW[2] = {
    {"BINK32 row loop 1", "53 55 56 57 8b 3d ?? ?? ?? ?? 8b 15 ?? ?? ?? ?? 8b 2d ?? ?? ?? ?? 8b 1d", 0x22a,
     {0x6, 0xc, 0x12, 0x18, 0x26, 0x2d, 0x46, 0x4e, 0x5b, 0x63, 0x6b, 0x78, 0x80, 0x88, 0x99, 0xa1, 0x104, 0x116,
      0x11c, 0x122, 0x128, 0x12e, 0x13c, 0x143, 0x15c, 0x164, 0x171, 0x179, 0x181, 0x18e, 0x196, 0x19e, 0x1af, 0x1b7,
      0x21a},
     0xcb4fada0},
    {"BINK32 row loop 2", "53 55 56 57 8b 3d ?? ?? ?? ?? 8b 15 ?? ?? ?? ?? 8b 2d ?? ?? ?? ?? 8b 1d", 0x250,
     {0x6, 0xc, 0x12, 0x18, 0x26, 0x2d, 0x46, 0x4e, 0x5b, 0x63, 0x6b, 0x78, 0x80, 0x88, 0x99, 0xa1, 0xb6, 0xc2,
      0xd7, 0xe2, 0x14d, 0x15f, 0x165, 0x16b, 0x171, 0x177, 0x185, 0x18c, 0x1a5, 0x1ad, 0x1ba, 0x1c2, 0x1ca, 0x1d7,
      0x1df, 0x1e7, 0x1f8, 0x200, 0x215, 0x221, 0x236, 0x241},
     0xf64a7c26},
};
// the row functions whole (BINK_ROWFN_LEN, through `ret 4`): every 4-byte address operand, and the FNV-1a of the
// function with each replaced by what it must name (1-7: ub, ug, vg, vr, ysub, ymul, bias; 16 + k: pointer word k of
// the block at +0x6's address). The exact natives (bink_rows.cpp) take their addresses from this
const uint16_t ROWFN_WILD[2][48] = {
    {0x6, 0xc, 0x12, 0x18, 0x26, 0x2d, 0x46, 0x4e, 0x5b, 0x63, 0x6b, 0x78, 0x80, 0x88, 0x99, 0xa1, 0x104, 0x116, 0x11c,
     0x122, 0x128, 0x12e, 0x13c, 0x143, 0x15c, 0x164, 0x171, 0x179, 0x181, 0x18e, 0x196, 0x19e, 0x1af, 0x1b7, 0x21a,
     0x22c, 0x232, 0x238},
    {0x6, 0xc, 0x12, 0x18, 0x26, 0x2d, 0x46, 0x4e, 0x5b, 0x63, 0x6b, 0x78, 0x80, 0x88, 0x99, 0xa1, 0xb6, 0xc2, 0xd7,
     0xe2, 0x14d, 0x15f, 0x165, 0x16b, 0x171, 0x177, 0x185, 0x18c, 0x1a5, 0x1ad, 0x1ba, 0x1c2, 0x1ca, 0x1d7, 0x1df,
     0x1e7, 0x1f8, 0x200, 0x215, 0x221, 0x236, 0x241, 0x2ac, 0x2be, 0x2c4, 0x2ca},
};
const uint32_t ROWFN_FNV[2] = {0x39d369cb, 0xb3c03d91};
// the YUV table builder: `cmp [flag], edi; jne` (+0x17: the flag)
const Piece P_TABLES = {"YUV table builder", "a1 ?? ?? ?? ?? 83 ec 24 53 55 56 57 33 ff 3b c7 75 05 e8", 0x23, {0x1, 0x13, 0x19}, 0xa1e64bac};
// the IDCT (stdcall: destination, pitch, coefficients, quantiser index, prediction): whole, the dequant tables'
// address (+0x1d: `add edx, tables`) left out
const Piece P_IDCT = {"IDCT", "81 ec 2c 01 00 00 8b 94 24 3c 01 00 00 53 8b 9c 24 3c 01 00 00 55 56 c1 e2 08 57", BINK_IDCT_LEN, {0x1d},
                      0xc6c18599};
// the IDCT that stores (eax = coefficients, edx = the dequant row, [esp + 4] destination, [esp + 8] pitch): whole
const Piece P_IDCT_PUT = {"IDCT (store)", "81 ec 2c 01 00 00 53 55 56 8b d8 57 89 5c 24 10 8d 4c 24 3c c7 44 24 34 08 00 00 00", BINK_IDCT_PUT_LEN,
                          {}, 0x67b0f582};
// BinkWait (stdcall, HBINK): whole but for its six call targets and the global it reads twice (+0x1c1 / +0x1e4); two
// struct layouts (the 1998 and 1999 builds), the same length and tail
const Piece P_WAIT[2] = {
    {"BinkWait", "83 ec 08 56 8b 74 24 10 85 f6 74 1b 8b 86 30 02 00 00", BINK_WAIT_LEN, {0x3d, 0x52, 0x57, 0x80, 0x1c1, 0x1ce, 0x1e4, 0x1eb},
     0x463947f7},
    {"BinkWait", "83 ec 08 56 8b 74 24 10 85 f6 74 1b 8b 86 30 02 00 00", BINK_WAIT_LEN, {0x3d, 0x52, 0x57, 0x80, 0x1c1, 0x1ce, 0x1e4, 0x1eb},
     0x17034aff},
};
const Piece P_OPEN = {"BinkOpen", "55 8b ec 83 e4 f8 81 ec 44 04 00 00 53 56 57 33 c0 b9", 0x40, {0x12, 0x1b, 0x22, 0x39}, 0x03f06ae8};
const Piece P_CLOSE = {"BinkClose", "53 56 8b 74 24 0c 33 db 3b f3 0f 84 f3 00 00 00 6a 01 56 e8", 0x30, {0x14, 0x2b}, 0x2eddace0};

inline uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

struct Anchor {
    uint8_t b[32], any[32];
    uint32_t n = 0;
    explicit Anchor(const char *s)
    {
        for (const char *p = s; *p && n < 32;) {
            if (*p == ' ') { p++; continue; }
            auto hex = [](char c) { return c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10; };
            any[n] = p[0] == '?';
            b[n] = any[n] ? 0 : (uint8_t)(hex(p[0]) << 4 | hex(p[1]));
            n++, p += 2;
        }
    }
    bool at(const uint8_t *p) const
    {
        for (uint32_t i = 0; i < n; i++)
            if (!any[i] && p[i] != b[i]) return false;
        return true;
    }
};

bool wild(const Piece &pc, uint32_t k)
{
    for (uint16_t w : pc.wild) {
        if (!w) break;
        if (k - w < 4) return true;
    }
    return false;
}
// the piece's bytes at p, without its wildcards, against its FNV
bool same(const Piece &pc, const uint8_t *p)
{
    uint32_t h = 2166136261u;
    for (uint32_t k = 0; k < pc.len; k++)
        if (!wild(pc, k)) h = (h ^ p[k]) * 16777619u;
    return h == pc.fnv;
}

struct Scan {
    BinkRead rd;
    void *ctx;
    const BinkRange *r;
    size_t n;
    // every place the piece matches (up to max); returns the count, *first the first
    unsigned find(const Piece &pc, uint32_t *first, unsigned max = 2) const
    {
        const Anchor a(pc.anchor);
        unsigned hits = 0;
        for (size_t i = 0; i < n && hits < max; i++) {
            if (r[i].hi <= r[i].lo || r[i].hi - r[i].lo < pc.len) continue;
            const uint32_t span = r[i].hi - r[i].lo;
            const uint8_t *base = rd(ctx, r[i].lo, span);
            if (!base) continue;
            for (const uint8_t *p = base, *end = base + span - pc.len + 1; p < end && hits < max; p++) {
                p = (const uint8_t *)memchr(p, a.b[0], (size_t)(end - p));
                if (!p) break;
                if (a.at(p) && same(pc, p)) {
                    if (!hits) *first = r[i].lo + (uint32_t)(p - base);
                    hits++;
                }
            }
        }
        return hits;
    }
    const uint8_t *at(const Piece &pc, uint32_t va) const
    {
        const uint8_t *p = rd(ctx, va, pc.len);
        return p && Anchor(pc.anchor).at(p) && same(pc, p) ? p : nullptr;
    }
};

bool fail(BinkBuild &o, const char *why)
{
    o.why = why;
    return false;
}

}  // namespace

bool bink_detect(BinkRead rd, void *ctx, const BinkRange *ranges, size_t n, BinkBuild &o)
{
    o = BinkBuild();
    const Scan s{rd, ctx, ranges, n};
    uint32_t expand = 0, df = 0, dfc = 0, ctb = 0, tb = 0, op = 0, cl = 0;
    const unsigned ne = s.find(P_EXPAND, &expand);
    if (!ne) return false;  // no Bink 1 here
    o.expand = expand;
    if (ne > 1) return fail(o, "ExpandBink: more than one");
    if (s.find(P_DOFRAME, &df) != 1) return fail(o, "BinkDoFrame: not found or more than one");
    if (s.find(P_DFCALL, &dfc) != 1) return fail(o, "BinkDoFrame's ExpandBink call: not found or more than one");
    if (s.find(P_CTBCALL, &ctb) != 1) return fail(o, "BinkCopyToBuffer's BINK32 call: not found or more than one");
    if (s.find(P_TABLES, &tb) != 1) return fail(o, "YUV table builder: not found or more than one");
    if (s.find(P_OPEN, &op) != 1) return fail(o, "BinkOpen: not found or more than one");
    if (s.find(P_CLOSE, &cl) != 1) return fail(o, "BinkClose: not found or more than one");
    const uint8_t *D = s.at(P_DOFRAME, df), *C = s.at(P_DFCALL, dfc), *B = s.at(P_CTBCALL, ctb), *T = s.at(P_TABLES, tb);
    if (!D || !C || !B || !T) return fail(o, "a piece moved between reads");
    // DoFrame's call is ExpandBink's, inside DoFrame
    if (dfc <= df || dfc - df > 0x1000) return fail(o, "BinkDoFrame's ExpandBink call: not inside BinkDoFrame");
    o.expand_ret = dfc + 0x59;
    if (o.expand_ret + le32(C + 0x55) != expand) return fail(o, "BinkDoFrame's call: not to ExpandBink");
    o.frame_off = le32(D + 0x11);
    // CopyToBuffer's call: the converter, its descriptor, its setup
    o.copy32_ret = ctb + 0x40;
    o.copy32 = o.copy32_ret + le32(B + 0x3c);
    const uint8_t *K = s.at(P_COPY32, o.copy32);
    if (!K) return fail(o, "BINK32 full-frame converter: not at BinkCopyToBuffer's call");
    if (!s.at(P_SETUP, o.copy32 + 0x46 + le32(K + 0x42))) return fail(o, "converter setup: not at the converter's call");
    const uint32_t desc = le32(K + 0xd);
    const uint8_t *Dd = rd(ctx, desc, 20);
    if (!Dd) return fail(o, "BINK32 descriptor: not readable");
    for (int k = 0; k < 2; k++) {
        o.row[k] = le32(Dd + 8 + 8 * k), o.row_len[k] = P_ROW[k].len;
        const uint8_t *R = s.at(P_ROW[k], o.row[k]);
        if (!R) return fail(o, k ? "BINK32 row loop 2: not at the descriptor's address" : "BINK32 row loop 1: not at the descriptor's address");
        uint32_t h = 2166136261u;
        for (uint32_t q = 0; q < P_ROW[k].len; q++) h = (h ^ R[q]) * 16777619u;
        o.row_fnv[k] = h;
        // the tables and constants each loop reads (both halves of each loop; every reference the same)
        static const uint16_t UB[] = {0x4e, 0x6b}, UG[] = {0x46, 0x63}, VG[] = {0x80, 0x99}, VR[] = {0x88, 0xa1};
        static const uint16_t YS[] = {0x5b}, YM[] = {0x78}, BI[] = {0x2d};
        auto one = [&](const uint16_t *at, size_t m, uint32_t &v) {
            for (size_t i = 0; i < m; i++) {
                const uint32_t x = le32(R + at[i]);
                if (!v) v = x;
                else if (v != x) return false;
            }
            return true;
        };
        if (!one(UB, 2, o.ub) || !one(UG, 2, o.ug) || !one(VG, 2, o.vg) || !one(VR, 2, o.vr) || !one(YS, 1, o.ysub) ||
            !one(YM, 1, o.ymul) || !one(BI, 1, o.bias))
            return fail(o, "BINK32 row loops: their tables differ");
        // every other address the loop holds: those again, or the row pointers its setup left (8 words from +0x6's)
        const uint32_t rows = le32(R + 0x6);
        for (uint16_t w : P_ROW[k].wild) {
            if (!w) break;
            const uint32_t v = le32(R + w);
            if (v != o.ub && v != o.ug && v != o.vg && v != o.vr && v != o.ysub && v != o.ymul && v != o.bias && v - rows >= 0x20)
                return fail(o, "BINK32 row loops: an address that is no table, constant or row pointer");
        }
    }
    // the row functions whole, for their exact natives (no effect on the rest: a mismatch only leaves them out)
    for (int k = 0; k < 2; k++) {
        const uint8_t *R = rd(ctx, o.row[k], BINK_ROWFN_LEN[k]);
        if (!R) continue;
        const uint32_t g = le32(R + 0x6), named[7] = {o.ub, o.ug, o.vg, o.vr, o.ysub, o.ymul, o.bias};
        if (o.rowg && g != o.rowg) continue;  // both functions share one pointer block
        uint32_t h = 2166136261u, wi = 0;
        bool ok = true;
        for (uint32_t q = 0; q < BINK_ROWFN_LEN[k] && ok;) {
            if (wi < 48 && ROWFN_WILD[k][wi] && ROWFN_WILD[k][wi] == q) {
                const uint32_t v = le32(R + q);
                uint32_t code = 0;
                for (uint32_t i = 0; i < 7 && !code; i++)
                    if (v == named[i]) code = i + 1;
                if (!code && v - g < 0x18 && !((v - g) & 3)) code = 16 + (v - g) / 4;
                ok = code != 0;
                for (int b = 0; b < 4; b++) h = (h ^ (uint8_t)(code >> (8 * b))) * 16777619u;
                q += 4, wi++;
            } else {
                h = (h ^ R[q]) * 16777619u, q++;
            }
        }
        if (ok && h == ROWFN_FNV[k]) o.rowg = g, o.row_exact[k] = true;
    }
    // the IDCTs whole, for their exact natives (a mismatch only leaves one out)
    uint32_t id = 0, ip = 0;
    if (s.find(P_IDCT, &id) == 1 && s.at(P_IDCT, id)) o.idct = id;
    if (s.find(P_IDCT_PUT, &ip) == 1 && s.at(P_IDCT_PUT, ip)) o.idct_put = ip;
    // BinkWait whole (either layout), the global it reads the same both times (for its wait native; a mismatch leaves
    // it out)
    uint32_t wt = 0;
    for (const Piece &pw : P_WAIT)
        if (!o.wait && s.find(pw, &wt) == 1)
            if (const uint8_t *W = s.at(pw, wt))
                if (le32(W + 0x1c1) == le32(W + 0x1e4)) o.wait = wt;
    o.tables_flag = le32(T + 0x19);
    o.open = op, o.close = cl;
    return true;
}

}  // namespace hle
}  // namespace x86
