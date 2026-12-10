// Jit: write watches for other consumers (the texture cache), code protection (fastmem granules mapped read-only
// while they hold compiled code or a watch) and the window views. The store page tables these keep are what
// generated stores check (RPAGES).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "jit/block.h"
#include "jit/jit.h"

namespace x86 {
namespace jit {

void Jit::arm(uint32_t off, uint32_t len)
{
    if (!len || off >= ram_size_) return;
    uint32_t p1 = (uint32_t)std::min<uint64_t>((uint64_t)off + len - 1, ram_size_ - 1) >> 12;
    wlock();
    for (uint32_t p = off >> 12; p <= p1; p++) watch_[p] = 1, put_trap(p, true);
    wunlock();
}

uint64_t Jit::stamp(uint32_t off, uint32_t len) const
{
    if (!len || off >= ram_size_) return 0;
    uint32_t p1 = (uint32_t)std::min<uint64_t>((uint64_t)off + len - 1, ram_size_ - 1) >> 12;
    uint64_t s = 0;
    for (uint32_t p = off >> 12; p <= p1; p++) s += gen_[p];
    return s;
}

void Jit::bump(uint32_t off, uint32_t len, bool rearm)
{
    if (!len || off >= ram_size_) return;
    uint32_t p1 = (uint32_t)std::min<uint64_t>((uint64_t)off + len - 1, ram_size_ - 1) >> 12;
    wlock();
    for (uint32_t p = off >> 12; p <= p1; p++) {
        gen_[p]++;
        watch_[p] = rearm;
        put_trap(p, page_count_[p] || rearm);
    }
    wunlock();
}

bool Jit::set_views(uint32_t lo, uint32_t hi, uint32_t ram_off)
{
    if (!fastmem() || ram_guest_ != 0 || ram_size_ > 0x04000000u || ((lo | hi | ram_off) & 0x1FFFF) || hi <= lo ||
        hi > ram_size_ || ram_off + (hi - lo) > ram_size_)
        return false;
    if (protect_fn_) code_protect_off();
    wlock();
    excl_lo_ = 0, excl_pages_ = 0, excl_redirect_ = false;
    view_lo_ = lo >> 12, view_hi_ = hi >> 12, view_ram_ = ram_off >> 12;
    wview_.assign(0x10000, 0);
    views_ = true;
    for (uint32_t q = 0; q < wide_.size(); q++) wput(q, wide_[q]);
    ctx_.rpages = (uint32_t)(uintptr_t)wview_.data();
    wunlock();
    flush_all();
    return true;
}

void Jit::code_protect_off()
{
    wlock();
    for (uint32_t g = 0; g < gcount_.size(); g++)
        if (gcount_[g] && protect_fn_) protect_fn_(protect_ctx_, g << 17, false), stats.protect_changes++;
    protect_fn_ = nullptr, protect_ctx_ = nullptr;
    wunlock();
    flush_all();
}

bool Jit::set_code_protect(ProtectFn fn, void *ctx)
{
    if (!fastmem() || excl_pages_ || ram_guest_ != 0 || views_) return false;  // not plain fastmem stores (views: aliases)
    wlock();
    protect_fn_ = fn, protect_ctx_ = ctx;
    for (uint32_t g = 0; g < gcount_.size(); g++) {
        uint32_t n = 0;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) n += trap_[q] != 0;
        gcount_[g] = (uint8_t)n;
        if (n && fn) fn(ctx, g << 17, true), stats.protect_changes++;
    }
    wunlock();
    return true;
}

void Jit::trap_counts(uint32_t &pages, uint32_t &granules) const
{
    pages = granules = 0;
    for (uint32_t g = 0; g < gcount_.size(); g++) {
        uint32_t n = 0;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) n += trap_[q] != 0;
        pages += n, granules += n != 0;
    }
}

}  // namespace jit
}  // namespace x86
