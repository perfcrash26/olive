// Compiler: guest memory accesses (inline bodies: every emitter file includes them). Effective addresses into T0,
// then loads and stores by the cheapest path the block allows: under a hoisted base check, the segment window,
// the fastmem window (unmapped addresses fault into the access's slow path) or the checked RAM path; slow paths
// (deferred) are emitted after the block body and call h_read / h_write.
#pragma once
#include "jit/compiler.h"
#include "jit/helpers.h"

namespace x86 {
namespace jit {

inline bool Compiler::hoist_ok(u32 a)
{
    if ((a != T0 && a != HR(ea_base)) || !ea_hoist || j.ram_guest_ != 0 || j.excl_pages_ || seg_window()) return false;
    if (guard_reg != (int)ea_base) {
        ppc_addi(R12, HR(ea_base), (u32)-32768);
        ppc_addis(R0, 0, (j.ram_size_ - 65536) >> 16);
        ppc_cmpl(2, R12, R0, 0);
        guard_reg = (int)ea_base;
    }
    return true;
}

inline u32 Compiler::ea_addr(const Insn &in)
{
    if (in.base >= 0 && in.base != 4 && in.base != 5 && in.index < 0 && in.disp == 0 && in.seg == SEG_NONE) {
        ea_hoist = false;  // [reg]: no hoisted guard (the general guard lost, see olive-dead-ends.md)
        ea_base = (unsigned)in.base;
        return HR(in.base);
    }
    ea(in);
    return T0;
}

inline void Compiler::ea(const Insn &in, u32 dst)
{
    mf_count(4);
    bool have = false;
    ea_hoist = false;
    if (in.base >= 0 && in.index >= 0) {
        u32 bs = HR(in.base), ix = HR(in.index);
        if (in.scale == 1) ppc_addx(dst, bs, ix, 0, 0);
        else {
            unsigned s = in.scale == 2 ? 1 : in.scale == 4 ? 2 : 3;
            rlwinm(dst, ix, s, 0, 31 - s);
            ppc_addx(dst, dst, bs, 0, 0);
        }
        have = true;
    } else if (in.base >= 0) {
        u32 bs = HR(in.base);
        if (in.disp) addi32(dst, bs, in.disp);
        else mr(dst, bs);
        ea_hoist = dst == T0 && (in.base == 4 || in.base == 5) && in.seg == SEG_NONE &&
                   in.disp >= -32768 && in.disp <= 32752;
        ea_base = (unsigned)in.base;
        if (in.seg != SEG_NONE) { ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg); ppc_addx(dst, dst, R0, 0, 0); }
        return;
    } else if (in.index >= 0) {
        unsigned s = in.scale == 1 ? 0 : in.scale == 2 ? 1 : in.scale == 4 ? 2 : 3;
        rlwinm(dst, HR(in.index), s, 0, 31 - s);
        have = true;
    }
    if (have) addi32(dst, dst, in.disp);
    else li32(dst, (uint32_t)in.disp);
    if (in.seg != SEG_NONE) {  // only FS/GS have a base on the Xbox; others are checked to be 0 at entry
        ppc_lwz(R0, RCPU, OFF_SEGBASE + 4 * in.seg);
        ppc_addx(dst, dst, R0, 0, 0);
    }
}

// ---- guest memory: load n bytes at address `a` into `d`
// R12 = a - ram_guest; CR0.eq = 1 when [a, a+n) is fast RAM (bit 0 ignored: the 0x80000000 mirror)
// With a redirected window (Jit::exclude_window with the image's RAM offset): R12 = the RAM offset of a, the
// image's pages included (a + delta inside the window, branch-free), so the callers take R12 (ram_reg).
inline void Compiler::ram_offset(u32 a)
{
    const u32 me = 31 - ram_bits;
    if (j.excl_redirect_) {
        const u32 t = a == R11 ? R12 : R11;
        ppc_addis(t, a, (u32)(-(int32_t)(j.excl_lo_ >> 16)) & 0xFFFF);
        rlwinm(t, t, 20, 12, 31);                      // page index from the window start
        ppc_addi(t, t, (u32)-(int32_t)j.excl_pages_);  // negative inside
        ppc_srawix(t, t, 31, 0);                       // -1 inside, 0 outside
        ppc_addis(R0, 0, (j.excl_delta_ >> 16) & 0xFFFF);
        ppc_andx(t, t, R0, 0);
        ppc_addx(R12, a, t, 0, 0);
        ppc_rlwinmx(R0, R12, 0, 1, me, 1);
        return;
    }
    u32 src = a;
    if (j.excl_pages_) {  // the XBE's own pages live elsewhere (Machine xbe_remap): cr6.lt = inside them
        ppc_addis(R0, a, (u32)(-(int32_t)(j.excl_lo_ >> 16)) & 0xFFFF);
        rlwinm(R0, R0, 20, 12, 31);
        ppc_cmpli(6, R0, j.excl_pages_, 0);
    }
    if (j.ram_guest_) { ppc_addis(R12, a, (u32)(-(int32_t)(j.ram_guest_ >> 16)) & 0xFFFF); src = R12; }
    ppc_rlwinmx(R0, src, 0, j.views_ ? 0 : 1, me, 1);  // views: the mirror is the physical view (cold_fast)
    if (j.excl_pages_) ppc_crandc(2, 2, 24);  // cr0.eq (fast RAM) and not cr6.lt
}

inline void Compiler::seg_offset(u32 a)
{
    const u32 bits = (u32)__builtin_ctz(j.seg_size_);
    ppc_addis(R12, a, (u32)(-(int32_t)(j.seg_guest_ >> 16)) & 0xFFFF);
    ppc_rlwinmx(R0, R12, 0, 0, 31 - bits, 1);  // within the window: high bits 0
}

// the fastmem window offset of guest address a (H1 window views: bit 31 -> 0x08000000, the physical view)
inline void Compiler::fm_addr(u32 d, u32 a)
{
    rlwinm(d, a, 0, 4, 31);
    if (j.views_) ppc_rlwimix(d, a, 28, 4, 4, 0);
}

inline void Compiler::load(unsigned n, u32 a, u32 d, bool sign)
{
    if (hoist_ok(a)) {
        mf_count(1);  // a = base + disp, inside RAM by the guard: it is the RAM offset
        uint32_t *slow = bc_fwd(BO_FALSE, 4 * 2 + CR_LT);
        if (n == 4) ppc_lwbrx(d, RRAM, a);
        else if (n == 2) { ppc_lhbrx(d, RRAM, a); if (sign) ppc_extshx(d, d, 0); }
        else { ppc_lbzx(d, RRAM, a); if (sign) ppc_extsbx(d, d, 0); }
        deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
        return;
    }
    if (seg_window()) {
        mf_count(2);
        seg_offset(a);
        uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
        li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
        if (n == 4) ppc_lwbrx(d, R11, R12);
        else if (n == 2) { ppc_lhbrx(d, R11, R12); if (sign) ppc_extshx(d, d, 0); }
        else { ppc_lbzx(d, R11, R12); if (sign) ppc_extsbx(d, d, 0); }
        deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
        return;
    }
    if (fastmem_on()) {
        mf_count(0);
        const u32 ix = fm_index(a);  // the window offset (the 0x80000000 mirror and the HLE pool fold in)
        uint32_t *site = here();
        if (n == 4) ppc_lwbrx(d, RRAM, ix);
        else if (n == 2) { ppc_lhbrx(d, RRAM, ix); if (sign) ppc_extshx(d, d, 0); }
        else { ppc_lbzx(d, RRAM, ix); if (sign) ppc_extsbx(d, d, 0); }
        if (ix != R12) direct_site(site);
        deferred.push_back({nullptr, here(), cur_k, dirty, 0, n, sign, a, d});
        deferred.back().site = site;
        return;
    }
    const u32 me = 31 - ram_bits;
    mf_count(3);
    ram_offset(a);
    uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
    rlwinm(R12, ram_reg(a), 0, me + 1, 31);
    if (n == 4) ppc_lwbrx(d, RRAM, R12);
    else if (n == 2) { ppc_lhbrx(d, RRAM, R12); if (sign) ppc_extshx(d, d, 0); }
    else { ppc_lbzx(d, RRAM, R12); if (sign) ppc_extsbx(d, d, 0); }
    deferred.push_back({slow, here(), cur_k, dirty, 0, n, sign, a, d});
}

// the slow path's inline cases before the C helper: RAM through the 0x80000000 mirror or
// reached through a guard that failed (~35k stores a 5 s in one game), and the HLE window at
// 0x8F000000 (kernel pool, KPCR: ~185k stores a 5 s). Stores still go to C on a page with JIT code
inline void Compiler::cold_fast(const Deferred &df)
{
    std::vector<uint32_t *> to_c;
    if (j.ram_guest_ == 0 && !j.excl_pages_) {
        const u32 me = 31 - ram_bits;
        if (j.views_) {  // H1: the window offset in either view; cr0.eq: inside a RAM view (below RAM size, view bit aside)
            fm_addr(R12, df.a);
            ppc_rlwinmx(R0, R12, 0, 5, me, 1);  // bits 0-3 are 0; bit 4 picks the view
        } else {
            rlwinm(R12, df.a, 0, 1, 31);           // without the mirror bit
            ppc_rlwinmx(R0, R12, 0, 0, me, 1);     // cr0.eq: inside RAM
        }
        uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
        if (df.kind == 0) {
            if (df.n == 4) ppc_lwbrx(df.v, RRAM, R12);
            else if (df.n == 2) { ppc_lhbrx(df.v, RRAM, R12); if (df.sign) ppc_extshx(df.v, df.v, 0); }
            else { ppc_lbzx(df.v, RRAM, R12); if (df.sign) ppc_extsbx(df.v, df.v, 0); }
        } else {
            rlwinm(R0, R12, 20, j.views_ ? 16 : 12, 31);  // RAM page (views: window page)
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page
            to_c.push_back(bc_fwd(BO_FALSE, 4 * 7 + CR_EQ));
            heap_shift();
            if (df.n == 4) ppc_stwbrx(df.v, RRAM, R12);
            else if (df.n == 2) ppc_sthbrx(df.v, RRAM, R12);
            else ppc_stbx(df.v, RRAM, R12);
        }
        b_to(df.back);
        bind(no);
    }
    if (j.seg_host_) {
        seg_offset(df.a);
        uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
        li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
        if (df.kind == 0) {
            if (df.n == 4) ppc_lwbrx(df.v, R11, R12);
            else if (df.n == 2) { ppc_lhbrx(df.v, R11, R12); if (df.sign) ppc_extshx(df.v, df.v, 0); }
            else { ppc_lbzx(df.v, R11, R12); if (df.sign) ppc_extsbx(df.v, df.v, 0); }
        } else {
            if (df.n == 4) ppc_stwbrx(df.v, R11, R12);
            else if (df.n == 2) ppc_sthbrx(df.v, R11, R12);
            else ppc_stbx(df.v, R11, R12);
            ppc_cmp(7, R0, R0, 0);  // cr7.eq = 1: no JIT code in this window
        }
        b_to(df.back);
        bind(no);
    }
    for (uint32_t *p : to_c) bind(p);
}

inline void Compiler::emit_deferred()
{
    for (const Deferred &df : deferred) {
        if (df.br) bind(df.br);
        if (df.br2) bind(df.br2);
        if (df.bare) { emit_bare_paths(df); continue; }
        if (df.site) j.fault_sites_[(uint32_t)(uintptr_t)df.site] = (uint32_t)(uintptr_t)here();  // where a fault resumes
        cur_k = df.k;
        dirty = df.dirty;
        pend = df.pr.on, fkind = df.pr.kind, pend_a = df.pr.a, pend_b = df.pr.b, pend_r = df.pr.r, pend_undo = df.pr.undo;
        cold_fast(df);  // mirror RAM and the HLE window without the C call
        if (df.kind == 0) {
            mr(R4, df.a);
            li(R5, (int32_t)df.n);
            mr(R3, RCPU);
            call((const void *)h_read);
            check_fault();  // before the destination is written: it may be a cached guest register
            if (df.n == 2 && df.sign) ppc_extshx(df.v, R3, 0);
            else if (df.n == 1 && df.sign) ppc_extsbx(df.v, R3, 0);
            else mr(df.v, R3);
        } else {
            mr(R4, df.a);
            mr(R5, df.v);
            li(R6, (int32_t)df.n);
            li32(R7, (uint32_t)(uintptr_t)b);
            mr(R3, RCPU);
            call((const void *)h_write);
            check_fault();
            if (df.inval_exit) {
                ppc_cmpi(0, R3, 0, 0);
                stub(Stub::INVAL_NEXT, bc_fwd(BO_FALSE, CR_EQ), items[df.k].next);
            } else {
                ppc_cmpi(7, R3, 0, 0);
            }
        }
        b_to(df.back);
    }
    pend = false;
}

// W5: a bare store's cold code. checked: the copy a faulted site is patched to (the page check, then the store
// through the heap mapping: its granule may be read-only in the window); slow: h_write; fault: where the site's
// fault resumes (h_write_patch: patch the site to `checked`, then h_write)
inline void Compiler::store_call(const Deferred &df, bool patch_args, const uint32_t *checked)
{
    mr(R4, df.a);
    mr(R5, df.v);
    li(R6, (int32_t)df.n);
    li32(R7, (uint32_t)(uintptr_t)b);
    if (patch_args) {
        li32(R8, (uint32_t)(uintptr_t)df.site);
        li32(R9, (uint32_t)(uintptr_t)checked);
        li32(R10, items[df.k].eip);
    }
    mr(R3, RCPU);
    call(patch_args ? (const void *)h_write_patch : (const void *)h_write);
    check_fault();
    if (df.inval_exit) {
        ppc_cmpi(0, R3, 0, 0);
        stub(Stub::INVAL_NEXT, bc_fwd(BO_FALSE, CR_EQ), items[df.k].next);
    } else {
        ppc_cmpi(7, R3, 0, 0);
    }
    b_to(df.back);
}

inline void Compiler::emit_bare_paths(const Deferred &df)
{
    cur_k = df.k;
    dirty = df.dirty;
    pend = df.pr.on, fkind = df.pr.kind, pend_a = df.pr.a, pend_b = df.pr.b, pend_r = df.pr.r, pend_undo = df.pr.undo;
    const uint32_t *checked = here();
    if (df.direct) rlwinm(R12, df.a, 0, 4, 31);  // (the site did not mask)
    ppc_rlwinmx(R0, R12, 0, 0, 31 - ram_bits, 1);  // cr0.eq: the window offset is inside RAM
    uint32_t *s1 = bc_fwd(BO_FALSE, CR_EQ);
    rlwinm(R0, R12, 20, 12, 31);  // RAM page
    ppc_lbzx(R0, RPAGES, R0);
    ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code / watch on the page
    uint32_t *s2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
    heap_shift();
    if (df.n == 4) ppc_stwbrx(df.v, RRAM, R12);
    else if (df.n == 2) ppc_sthbrx(df.v, RRAM, R12);
    else ppc_stbx(df.v, RRAM, R12);
    b_to(df.back);
    bind(s1), bind(s2);
    cold_fast(df);  // mirror RAM / the HLE window
    store_call(df, false, nullptr);
    j.fault_sites_[(uint32_t)(uintptr_t)df.site] = (uint32_t)(uintptr_t)here();
    store_call(df, true, checked);
}

// store n bytes of `v` at `a`; sets cr7.eq = 0 when the running block was overwritten
inline void Compiler::store(unsigned n, u32 a, u32 v)
{
    const size_t d0 = deferred.size();
    store_access(n, a, v);
    if (b->nst < 0xFFFF) b->nst++;
    for (size_t i = d0; i < deferred.size(); i++) deferred[i].pr = pend_snap();
    item_stores++, last_store_end = here(), last_store_def = deferred.size() - 1;
}

inline void Compiler::store_access(unsigned n, u32 a, u32 v)
{
    const bool bare = fastmem_on() && j.code_protect() && !j.store_patched(items[cur_k].eip);
    if (bare) {  // W5: code protection: mask, cr7.eq = 1 (dropped again when the store ends the instruction), store
        mf_count(0);
        const u32 ix = fm_index(a);
        ppc_cmpl(7, ix, ix, 0);
        uint32_t *site = here();
        if (n == 4) ppc_stwbrx(v, RRAM, ix);
        else if (n == 2) ppc_sthbrx(v, RRAM, ix);
        else ppc_stbx(v, RRAM, ix);
        deferred.push_back({nullptr, here(), cur_k, dirty, 1, n, false, a, v});
        deferred.back().site = site;
        deferred.back().bare = true;
        deferred.back().direct = ix != R12;
        store_in_insn = true;
        return;
    }
    if (fastmem_on() && j.code_protect()) {  // W5: a site that faulted once: checked, through the heap mapping
        mf_count(0);
        rlwinm(R12, a, 0, 4, 31);
        ppc_rlwinmx(R0, R12, 0, 0, 31 - ram_bits, 1);  // cr0.eq: inside RAM
        uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
        rlwinm(R0, R12, 20, 12, 31);
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(7, R0, 0, 0);
        uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
        heap_shift();
        if (n == 4) ppc_stwbrx(v, RRAM, R12);
        else if (n == 2) ppc_sthbrx(v, RRAM, R12);
        else ppc_stbx(v, RRAM, R12);
        deferred.push_back({slow, here(), cur_k, dirty, 1, n, false, a, v, slow2});
        store_in_insn = true;
        return;
    }
    if (hoist_ok(a)) {
        mf_count(1);
        uint32_t *slow = bc_fwd(BO_FALSE, 4 * 2 + CR_LT);
        rlwinm(R0, a, 20, 12, 31);  // RAM page
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(7, R0, 0, 0);
        uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
        if (n == 4) ppc_stwbrx(v, RRAM, a);
        else if (n == 2) ppc_sthbrx(v, RRAM, a);
        else ppc_stbx(v, RRAM, a);
        uint32_t *back = here();
        deferred.push_back({slow, back, cur_k, dirty, 1, n, false, a, v, slow2});
        store_in_insn = true;
        return;
    }
    if (seg_window()) {
        mf_count(2);
        seg_offset(a);
        uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
        li32(R11, (uint32_t)(uintptr_t)j.seg_host_);
        if (n == 4) ppc_stwbrx(v, R11, R12);
        else if (n == 2) ppc_sthbrx(v, R11, R12);
        else ppc_stbx(v, R11, R12);
        ppc_cmp(7, R0, R0, 0);  // cr7.eq = 1: no JIT code in this window
        deferred.push_back({slow, here(), cur_k, dirty, 1, n, false, a, v});
        store_in_insn = true;
        return;
    }
    if (fastmem_on()) {
        mf_count(0);
        fm_addr(R12, a);
        fm_page();  // the page of the low 26 bits (other window parts: a RAM page's entry, at worst a slow store)
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page
        uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
        uint32_t *site = here();
        if (n == 4) ppc_stwbrx(v, RRAM, R12);
        else if (n == 2) ppc_sthbrx(v, RRAM, R12);
        else ppc_stbx(v, RRAM, R12);
        deferred.push_back({nullptr, here(), cur_k, dirty, 1, n, false, a, v, slow2});
        deferred.back().site = site;
        store_in_insn = true;
        return;
    }
    const u32 me = 31 - ram_bits;
    mf_count(3);
    ram_offset(a);
    uint32_t *slow = bc_fwd(BO_FALSE, CR_EQ);
    rlwinm(R12, ram_reg(a), 0, me + 1, 31);
    rlwinm(R0, R12, 20, 12, 31);  // RAM page
    ppc_lbzx(R0, RPAGES, R0);
    ppc_cmpi(7, R0, 0, 0);        // cr7.eq = 1: no code on the page (and nothing invalidated)
    uint32_t *slow2 = bc_fwd(BO_FALSE, 4 * 7 + CR_EQ);
    if (n == 4) ppc_stwbrx(v, RRAM, R12);
    else if (n == 2) ppc_sthbrx(v, RRAM, R12);
    else ppc_stbx(v, RRAM, R12);
    uint32_t *back = here();
    deferred.push_back({slow, back, cur_k, dirty, 1, n, false, a, v, slow2});
    store_in_insn = true;
}

inline void Compiler::heap_shift()
{
    if (j.code_protect()) ppc_addis(R12, R12, (u32)((((uintptr_t)j.ram_ - (uintptr_t)j.rram_) >> 16) & 0xFFFF));
}

inline void Compiler::fast_range(u32 a, unsigned len, bool for_store, std::vector<uint32_t *> &slow)
{
    const u32 me = 31 - ram_bits;
    if (j.views_ && j.mirror_inline && !j.excl_redirect_ && !j.excl_pages_ && j.ram_guest_ == 0) {
        // H1 window views: RAM in either view (the mirror is the physical one); R12 = the window offset, pages by window page
        auto one = [&](u32 r) {
            ppc_rlwinmx(R0, r, 0, 1, me, 1);  // cr0.eq: below the RAM size, the mirror bit aside
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
            fm_addr(R12, r);
            if (!for_store) return;
            fm_page();
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        };
        if (len > 1) ppc_addi(R11, a, len - 1), one(R11);
        one(a);
        return;
    }
    if (len > 1) {
        ppc_addi(R11, a, len - 1);
        ram_offset(R11);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        if (for_store) {
            rlwinm(R0, ram_reg(R11), 0, me + 1, 31);
            rlwinm(R0, R0, 20, 12, 31);
            ppc_lbzx(R0, RPAGES, R0);
            ppc_cmpi(0, R0, 0, 0);
            slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        }
    }
    ram_offset(a);
    slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
    rlwinm(R12, ram_reg(a), 0, me + 1, 31);
    if (for_store) {
        rlwinm(R0, R12, 20, 12, 31);
        ppc_lbzx(R0, RPAGES, R0);
        ppc_cmpi(0, R0, 0, 0);
        slow.push_back(bc_fwd(BO_FALSE, CR_EQ));
        heap_shift();
    }
}

}  // namespace jit
}  // namespace x86
