// Bink 1 (RAD Game Tools 1998-1999, `BIKf`..`BIKi` files) found by its code in any XBE, not by title id: where the
// native Bink path (bink_natives.cpp, marker binknative) hooks in. Titles link the library statically, in its own
// sections (BINK, BINK32, ...) or merged into .text, at their own addresses; the code is the same apart from the
// absolute addresses it holds and its call offsets. Each piece is a byte pattern with those 4-byte operands left out
// (an anchor to find it, then an FNV-1a of the whole piece without them); the addresses the natives need (return
// sites, YUV tables, constants, flags) are read from the matched code. Pure byte scanning, no JIT: tests/bink/detect.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace x86 {
namespace hle {

struct BinkBuild {
    uint32_t expand = 0, expand_ret = 0;   // ExpandBink; the return address of BinkDoFrame's call to it
    uint32_t copy32 = 0, copy32_ret = 0;   // the BINK32 full-frame converter; BinkCopyToBuffer's call's return address
    uint32_t open = 0, close = 0;          // BinkOpen, BinkClose
    uint32_t frame_off = 0;                // HBINK field: the frame DoFrame decoded last (DoFrame's "already done" test)
    uint32_t tables_flag = 0;              // nonzero once the YUV tables are built (the table builder's test)
    uint32_t ub = 0, ug = 0, vg = 0, vr = 0;  // the converter's tables (256 dwords: the word twice)
    uint32_t ysub = 0, ymul = 0, bias = 0;    // its MMX constants (4 words each)
    uint32_t row[2] = {}, row_len[2] = {}, row_fnv[2] = {};  // the two row loops (Bink times both, keeps the faster):
                                                             // FNV-1a of their bytes as loaded, checked on each copy
    // the row functions' exact natives (bink_rows.cpp, marker binkrows): rowg = their pointer block (6 words: rows 0 / 1
    // destination, Y rows 0 / 1, U, V); row_exact[k]: function k (through its `ret 4`) is the known code, every address
    // it holds one of the tables, constants or pointer words in its known place
    uint32_t rowg = 0;
    bool row_exact[2] = {};
    // the IDCTs (8x8 inverse DCT of dequantised coefficients; bink_idct.cpp, marker binkidct), their entries, each the
    // known code whole: idct adds to a prediction (BINK_IDCT_LEN, but for the dequant tables' address at +0x1d),
    // idct_put stores (BINK_IDCT_PUT_LEN)
    uint32_t idct = 0, idct_put = 0;
    // BinkWait (stdcall: HBINK; 1 = not time for the next frame yet), its entry, the known code whole but for its call
    // targets and one global (the two struct layouts of the 1998-1999 builds); its `return 1` tail at
    // + BINK_WAIT_TAIL (bink_wait.cpp, marker binkwait)
    uint32_t wait = 0;
    const char *why = nullptr;  // not usable: the first piece missing or inconsistent (nullptr: found, or no Bink at all)
    bool found() const { return expand && !why; }
};

// the row functions (the descriptor's two, BinkBuild::row): length through `ret 4`, and their two loops (row 0, row
// 1): head (the jb target) and exit (after the jb) as offsets from the function's entry; guest instructions a pass
constexpr uint32_t BINK_ROWFN_LEN[2] = {0x243, 0x2d5};
constexpr uint32_t BINK_ROW_HEAD[2][2] = {{0x31, 0x147}, {0x31, 0x190}}, BINK_ROW_EXIT[2][2] = {{0x114, 0x22a}, {0x15d, 0x2bc}};
constexpr uint32_t BINK_ROW_PASS[2] = {57, 73};
// the IDCTs' lengths (through their `ret 0x14` / `ret`)
constexpr uint32_t BINK_IDCT_LEN = 0x7a4, BINK_IDCT_PUT_LEN = 0x6ab;
// BinkWait's length (through its last `ret 4`) and its `return 1` tail: pop edi; pop ebx; mov eax, 1; pop esi;
// add esp, 8; ret 4
constexpr uint32_t BINK_WAIT_LEN = 0x1fd, BINK_WAIT_TAIL = 0x1ef;

// guest bytes [va, va + len) or nullptr
using BinkRead = const uint8_t *(*)(void *ctx, uint32_t va, uint32_t len);
struct BinkRange {
    uint32_t lo, hi;  // an executable section
};
// scans the ranges: true = a usable Bink 1 build (out filled). false: no ExpandBink anywhere (out.why null), or a
// build the natives do not know (out.why says which piece)
bool bink_detect(BinkRead rd, void *ctx, const BinkRange *ranges, size_t n, BinkBuild &out);

}  // namespace hle
}  // namespace x86
