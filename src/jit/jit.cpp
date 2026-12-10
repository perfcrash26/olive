// The JIT's interface methods: init, block lookup / compile / link / invalidation, flushes, the dispatcher (run).
// Write watches and code protection: jit_watch.cpp; reports: jit_report.cpp
#include <unordered_map>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <map>

#include "common/log.h"
#include "cpu/x86_decode.h"
#include "cpu/x86_interp.h"
#include "jit/abi.h"
#include "jit/block.h"
#include "jit/compiler.h"
#include "jit/tier.h"
#include "jit/helpers.h"
#include "jit/jit.h"
#include "jit/jit_prof.h"
#include "jit/x86_facts.h"
#include "jit/x87/fast.h"
#include "common/ledger.h"

#include <algorithm>

namespace x86 {
namespace jit {

uint32_t *g_emit;
bool g_range_error;
alignas(8) const double g_x87k[5] = {0x1p-900, 0x1p900, 0.0, 0x1p-126, 0x1.fffffep127};
HelperCtx g_h;

// ================================================================ Jit
bool Jit::init(Memory &mem, uint8_t *ram, uint32_t ram_guest, uint32_t ram_size, uint32_t code_bytes)
{
    if (const char *s = getenv("OLIVE_JIT_X87RUN_MIN")) x87_run_min = (unsigned)atoi(s);  // tests (1: every x87 instruction)
    if (getenv("OLIVE_JIT_NOX87RUNS")) x87_runs = false;
    if (const char *s = getenv("OLIVE_JIT_CMPFOLLOW")) {  // H1 (tests): 1 probe, 2 always taken, 3 always the fall-through
        const unsigned m = (unsigned)atoi(s);
        if (m >= 1 && m <= 3) cmp_follow_mode = m;
    }
    if (const char *s = getenv("OLIVE_JIT_FOLLOWALL")) follow_all = atoi(s) != 0;  // H1 tests: every jcc
    if (const char *s = getenv("OLIVE_JIT_CMPPROBE")) cmp_probe_n = (unsigned)atoi(s) ? (unsigned)atoi(s) : 1;
    if (const char *s = getenv("OLIVE_JIT_X87INL")) x87_inline_mask = (unsigned)atoi(s);  // tests: inline x87 forms
    mem_ = &mem;
    ram_ = ram;
    rram_ = ram;
    ctx_.rram = (uint32_t)(uintptr_t)ram;
    ram_guest_ = ram_guest;
    ram_size_ = ram_size;
    if (!code_.init(code_bytes)) return false;
    const uint32_t pages = ram_size >> 12;
    page_count_.assign(pages, 0);
    watch_.assign(pages, 0);
    gen_.assign(pages, 0);
    trap_.assign(pages, 0);
    wide_.assign(pages, 0);
    ctx_.rpages = (uint32_t)(uintptr_t)wide_.data();
    gcount_.assign((pages + 31) >> 5, 0);
    page_blocks_.assign(pages, {});
    mem.code_base = ram;
    mem.code_size = ram_size;
    mem.code_pages = trap_.data();
    mem.code_write = on_code_write;
    mem.code_ctx = this;
    ctx_.jit = this;
    code_.writable();
    emit_trampoline();
    code_.executable(code_.base, code_.used);
    return true;
}

Jit::~Jit()
{
    for (Block *b : all_) delete b;
    if (mem_ && mem_->code_ctx == this) {
        mem_->code_pages = nullptr;
        mem_->code_write = nullptr;
        mem_->code_ctx = nullptr;
    }
    code_.release();
}

void Jit::emit_trampoline()
{
    g_emit = (uint32_t *)(code_.base + code_.used);
    enter_ = g_emit;
    // enter(Cpu *r3, code r4, Ctx *r5): save r14-r31, f14-f29 and LR, set up the fixed registers (f14-f18: the x87
    // run constants, g_x87k; f19-f29: block runs' x87 stack and status, callee-saved so helper calls keep them), jump
    ppc_stwu(SP, SP, (u32)-256);  // 16-byte aligned (SVR4)
    mflr(R0);
    ppc_stw(R0, SP, 260);
    for (unsigned i = 0; i < 5; i++) ppc_stfd(14 + i, SP, 112 + 8 * i);
    for (unsigned i = 0; i < 11; i++) ppc_stfd(19 + i, SP, 160 + 8 * i);
    li32(R11, (uint32_t)(uintptr_t)g_x87k);
    for (unsigned i = 0; i < 5; i++) ppc_lfd(14 + i, R11, 8 * i);
    ppc_stmw(14, SP, 32);
    ppc_mfcr(R0);
    ppc_stw(R0, SP, 28);  // cr2-cr4 are callee-saved (the JIT uses cr2)
    mr(RCPU, R3);
    mr(RCTX, R5);
    ppc_lwz(RBUDGET, R5, CTX_BUDGET);
    for (unsigned i = 0; i < 8; i++) ppc_lwz(RG0 + i, R3, OFF_R + 4 * i);
    ppc_lwz(RRAM, R5, CTX_RRAM);  // the RAM base: the heap buffer, or the fastmem window (set_rram)
    ppc_lwz(RPAGES, R5, CTX_RPAGES);  // the store page table: wide_, or wview_ (window views)
    mtctr(R4);
    bctr();
    exit_ = g_emit;
    // exit: r3 = reason
    ppc_stw(RBUDGET, RCTX, CTX_BUDGET);
    for (unsigned i = 0; i < 8; i++) ppc_stw(RG0 + i, RCPU, OFF_R + 4 * i);
    ppc_lmw(14, SP, 32);
    for (unsigned i = 0; i < 5; i++) ppc_lfd(14 + i, SP, 112 + 8 * i);
    for (unsigned i = 0; i < 11; i++) ppc_lfd(19 + i, SP, 160 + 8 * i);
    ppc_lwz(R0, SP, 28);
    ppc_mtcrf(0xFF, R0);
    ppc_lwz(R0, SP, 260);
    mtlr(R0);
    ppc_addi(SP, SP, 256);
    blr();
    code_.used = (uint32_t)((uint8_t *)g_emit - code_.base);
    code_.used = (code_.used + 31) & ~31u;
    tramp_end_ = code_.used;
}

Jit::Block *Jit::lookup(uint32_t eip)
{
    Block *&f = fast_[fast_ix(eip)];
    if (f && f->eip == eip && f->valid) return stats.lk_fast++, f;
    auto it = blocks_.find(eip);
    if (it == blocks_.end()) return stats.lk_none++, nullptr;
    stats.lk_map++;
    f = it->second;
    return f;
}

Jit::Block *Jit::compile(Cpu &c, uint32_t eip)
{
    // code outside guest RAM (the HLE area holds the kernel thunks) runs in the interpreter, except when
    // allow_outside_ram (oracle tests: no self-modification tracking there)
    const uint8_t *h = mem_->translate(eip, 1);
    const bool in_ram = h && h >= ram_ && h < ram_ + ram_size_;
    if (!h || (!in_ram && !allow_outside_ram)) return nullptr;
    if (code_.used + 64 * 1024 > code_.size) flush_all();
#if defined(__powerpc__) || defined(__PPC__)
    struct Timed {
        uint64_t &sum;
        uint64_t t0 = __builtin_ppc_get_timebase();
        ~Timed() { sum += __builtin_ppc_get_timebase() - t0; }
    } timed{stats.compile_ticks};
#endif
    if (!compiled_once_.insert(eip).second) stats.recompiles++;
    Block *b = new Block();
    b->eip = eip;
    code_.writable();
    if (!Tier1::compile(*this, c, b)) { code_.seal(); delete b; return nullptr; }
    code_.executable(b->code, b->words * 4);
    stats.blocks++;
    stats.code_bytes += b->words * 4;
    stats.block_insns += b->ninsn;
    if (b->words * 4 > stats.max_block_bytes) stats.max_block_bytes = b->words * 4, stats.max_block_eip = eip;
    {
        const uint32_t bytes = b->words * 4;
        const int bin = bytes < 256 ? 0 : bytes < 1024 ? 1 : bytes < 4096 ? 2 : bytes < 16384 ? 3 : 4;
        stats.size_n[bin]++, stats.size_bytes[bin] += bytes;
    }
    if (dump_eip && eip == dump_eip) {  // debugging: raw code of one block
        if (FILE *f = fopen("/tmp/jitdump.bin", "wb")) { fwrite(b->code, 4, b->words, f); fclose(f); }
    }
    // the pages the guest code came from
    b->tracked = in_ram;
    if (in_ram) {
        uint32_t lo = (uint32_t)(h - ram_), hi = lo + (b->first_end - b->eip) - 1;
        if (hi >= ram_size_) hi = ram_size_ - 1;
        b->page_lo = lo >> 12;
        b->page_hi = hi >> 12;
        for (uint32_t p = b->page_lo; p <= b->page_hi; p++) {
            page_blocks_[p].push_back(b);
            if (page_count_[p] < 255) page_count_[p]++;
            trap_on(p);
        }
    }
    // successor pages: rewriting them drops this block too (its flag liveness assumed their code)
    for (auto &r : b->dep_ranges)
        for (uint32_t p = r.first >> 12; p <= (r.second - 1) >> 12; p++) b->dep_pages.push_back(p);
    std::sort(b->dep_pages.begin(), b->dep_pages.end());
    b->dep_pages.erase(std::unique(b->dep_pages.begin(), b->dep_pages.end()), b->dep_pages.end());
    for (uint32_t p : b->dep_pages) {
        if (p >= page_blocks_.size() || (b->tracked && p >= b->page_lo && p <= b->page_hi)) continue;
        page_blocks_[p].push_back(b);
        if (page_count_[p] < 255) page_count_[p]++;
        trap_on(p);
    }
    blocks_[eip] = b;
    all_.push_back(b);
    fast_[fast_ix(eip)] = b;
    return b;
}

void Jit::link(uint32_t *slot, Block *to)
{
    code_.writable();
    patch(slot, to->code);
    code_.executable(slot, 4);
    stats.links++;
}

void Jit::drop(Block *b)
{
    if (!b->valid) return;
    b->valid = false;
    stats.invalidations++;
    if (g_h.running == b) g_h.hit_running = true;
    auto it = blocks_.find(b->eip);
    if (it != blocks_.end() && it->second == b) blocks_.erase(it);
    Block *&f = fast_[fast_ix(b->eip)];
    if (f == b) f = nullptr;
    // unlink everything that jumps here, and our own outgoing links. drop() runs inside a store helper called
    // from generated code: the area must be executable again on return (console hang in the smc gate)
    for (Block::Exit *e : b->incoming) {
        if (e->linked != b) continue;
        code_.writable();
        patch(e->slot, e->stub);
        code_.executable(e->slot, 4);
        e->linked = nullptr;
    }
    b->incoming.clear();
    code_.seal();
    for (unsigned i = 0; i < b->nexits; i++) b->exits[i].linked = nullptr;
    auto unlist = [&](uint32_t p) {
        auto &v = page_blocks_[p];
        for (size_t i = 0; i < v.size(); i++)
            if (v[i] == b) { v[i] = v.back(); v.pop_back(); break; }
        page_count_[p] = (uint8_t)(v.size() > 255 ? 255 : v.size());
        retrap(p);
    };
    for (uint32_t p = b->page_lo; b->tracked && p <= b->page_hi; p++) unlist(p);
    for (uint32_t p : b->dep_pages)
        if (p < page_blocks_.size() && !(b->tracked && p >= b->page_lo && p <= b->page_hi)) unlist(p);
}

void Jit::patch_store_site(uint32_t *site, const uint32_t *checked, uint32_t eip)
{
    patched_eips_.insert(eip);
    const int32_t d = (int32_t)((const uint8_t *)checked - (const uint8_t *)site);
    if ((*site >> 26) == 18 || d < -(1 << 25) || d >= (1 << 25)) return;  // patched already (or out of reach: stays bare)
    code_.writable();
    *site = 0x48000000u | ((uint32_t)d & 0x03FFFFFCu);  // b checked
    code_.executable(site, 4);
    stats.store_patches++;
}

void Jit::patch_hot_sites()
{
    while (fq_tail_ != __atomic_load_n(&fq_head_, __ATOMIC_ACQUIRE)) {
        const uint32_t pc = fault_q_[fq_tail_ % FQ];
        fq_tail_++;
        auto it = fault_sites_.find(pc);  // still a site (a flush drops them; new code may reuse the address)
        if (it == fault_sites_.end()) continue;
        uint32_t *site = (uint32_t *)(uintptr_t)pc;
        const int32_t d = (int32_t)(it->second - pc);
        if ((*site >> 26) == 18 || d < -(1 << 25) || d >= (1 << 25)) continue;  // a branch already, or out of reach
        code_.writable();
        *site = 0x48000000u | ((uint32_t)d & 0x03FFFFFCu);  // b <slow stub>
        code_.executable(site, 4);
        stats.mmio_patches++;
    }
}

void Jit::invalidate(uint32_t off, uint32_t len)
{
    if (!len) return;
    uint32_t p0 = off >> 12, p1 = (off + len - 1) >> 12;
    if (p1 >= page_blocks_.size()) p1 = (uint32_t)page_blocks_.size() - 1;
    wlock();
    for (uint32_t p = p0; p <= p1; p++)
        if (watch_[p]) {  // a watched page was written: its generation moves on, the watch is spent
            gen_[p]++;
            watch_[p] = 0;
            put_trap(p, page_count_[p] != 0);
        }
    wunlock();
    for (uint32_t p = p0; p <= p1; p++) {
        if (!page_count_[p]) continue;
        std::vector<Block *> v = page_blocks_[p];  // copy: drop() edits the list
        for (Block *b : v) {
            bool hit = false;
            if (b->tracked) {
                const uint8_t *h = mem_->translate(b->eip, 1);
                uint32_t lo = (uint32_t)(h - ram_), hi = lo + (b->first_end - b->eip);
                hit = off < hi && off + len > lo;
            }
            for (auto &r : b->dep_ranges) hit |= off < r.second && off + len > r.first;
            if (hit) drop(b);
        }
    }
}

uint32_t Jit::code_area_size() const { return code_.size; }

void Jit::on_code_write(void *ctx, uint32_t off, uint32_t len) { ((Jit *)ctx)->invalidate(off, len); }

void Jit::flush_all()
{
#if defined(__powerpc__) || defined(__PPC__)
    struct Timed {
        uint64_t &sum;
        uint64_t t0 = __builtin_ppc_get_timebase();
        ~Timed() { sum += __builtin_ppc_get_timebase() - t0; }
    } timed{stats.flush_ticks};
#endif
    stats.flush_used = code_.used, stats.flush_blocks = all_.size();
    for (Block *b : all_) delete b;
    all_.clear();
    blocks_.clear();
    memset(fast_, 0, sizeof fast_);
    ctx_.last_exit = 0;
    repredict_ = 0;  // (its block is gone; the direction table stays)
    for (auto &v : page_blocks_) v.clear();
    memset(page_count_.data(), 0, page_count_.size());
    for (uint32_t p = 0; p < trap_.size(); p++) retrap(p);
    fault_sites_.clear();  // their code is gone (fastmem)
    code_.used = tramp_end_;  // keep the whole trampoline (its end is recorded where it is emitted)
    stats.flushes++;
}

uint64_t Jit::run(Cpu &c, uint64_t budget)
{
    olive::led::Scope led_run(olive::led::L_DISPATCH);
    if (budget > 0x40000000u) budget = 0x40000000u;
    c.fault = Fault::None;
    x87_fast_enter();  // FPSCR: round to nearest (SSE and x87 fast paths)
    ctx_.budget = (uint32_t)budget;
    g_h.jit = this;
    g_h.tsc_base = c.tsc + budget;
    // the JIT assumes flat CS/DS/ES/SS; anything else runs in the interpreter
    const bool flat = !c.segbase[CS] && !c.segbase[DS] && !c.segbase[ES] && !c.segbase[SS];
    typedef uint32_t (*EnterFn)(Cpu *, uint32_t *, Ctx *);
    EnterFn enter = (EnterFn)(void *)enter_;
    if (fq_tail_ != fq_head_) patch_hot_sites();  // MMIO sites the DSI handler queued
    while (ctx_.budget) {
        if (kcall_fn_ && c.eip - kcall_base_ < kcall_n_ * 4u && !((c.eip - kcall_base_) & 3)) {
            // a kernel thunk: the ud2 counts as an instruction but not in tsc, exactly as the fault path
            ctx_.budget--, g_h.tsc_base--;
            c.tsc = g_h.tsc_base - ctx_.budget;
            int r;
            {
                olive::led::Scope led_k(olive::led::L_KCALL);
                r = kcall_fn_(kcall_ctx_, c, (c.eip - kcall_base_) >> 2, budget - ctx_.budget);
            }
            if (r) {
                stats.kcalls_fast++;
                if (r == 2) break;
                continue;
            }
            ctx_.budget++, g_h.tsc_base++;
        }
        Block *b = flat ? lookup(c.eip) : nullptr;
        if (flat && !b) {
            olive::led::Scope led_c(olive::led::L_COMPILE);
            b = compile(c, c.eip);
        }
        // link the static exit that led here
        if (ctx_.last_exit) {
            Block::Exit *e = (Block::Exit *)(uintptr_t)ctx_.last_exit;
            ctx_.last_exit = 0;
            if (b && e->owner->valid && b->valid && e->target == b->eip && !e->linked) {
                link(e->slot, b);
                e->linked = b;
                b->incoming.push_back(e);
            }
        }
        if (b && b->ninsn > ctx_.budget && overrun) {
            // the slice ends inside this block: run it whole (up to max_block_insns - 1 more than asked) instead
            // of stepping to the end in the interpreter, which also compiled a new block at every address on the way
            const uint32_t extra = b->ninsn - ctx_.budget;
            ctx_.budget += extra;
            budget += extra;
            g_h.tsc_base += extra;
            stats.overruns++;
        }
        if (!b || b->ninsn > ctx_.budget) {
            // one instruction in the interpreter (no block, or the block would overrun the budget)
            olive::led::Scope led_i(olive::led::L_INTERP);
            if (profile && c.lf_kind) g_flagprof[2][511]++;
            if (profile && g_x87ch[0]) {  // IR4 step 0: does it read Cpu.fpu?
                Insn di;
                const uint8_t *bytes = mem_->translate(c.eip, 16);
                if (bytes && decode(bytes, 16, di) == DecodeResult::OK && x87ch_reader_kind(di, true) >= 0) x87ch_break(X87CH_DISPATCH);
            }
            materialize(c);
            c.tsc = g_h.tsc_base - ctx_.budget;
            step(c);
            ctx_.budget--;
            stats.interp_steps++;
            if (c.fault != Fault::None) break;
            continue;
        }
        stats.dispatches++;
        uint32_t r;
        {
            olive::led::Scope led_g(olive::led::L_GEN);
#if defined(__powerpc__) || defined(__PPC__)
            if (bench_timing) {  // I5 harness: the compiled code alone (HB1 timed the whole run(): dispatcher and exit sync too)
                uint32_t t0, t1;
                __asm__ volatile("mftb %0" : "=r"(t0));
                r = enter(&c, b->code, &ctx_);
                __asm__ volatile("mftb %0" : "=r"(t1));
                bench_ticks += t1 - t0;
            } else
#endif
            r = enter(&c, b->code, &ctx_);
        }
        if (repredict_) {  // H1: a probing block finished its count: its jcc's direction, then a recompile follows it
            Block *pb = (Block *)(uintptr_t)repredict_;
            repredict_ = 0;
            if (pb->valid && pb->probe_eip) {
                const uint64_t t = pb->probe[0], f = pb->probe[1], n = t + f;
                const uint8_t d = t * 8 >= n * 7 ? 1 : f * 8 >= n * 7 ? 2 : 3;
                jcc_pred_[pb->probe_eip] = d;
                stats.cmp_decided[d - 1]++;
                drop(pb);
            }
        }
        if (r == EXIT_FAULT) break;
    }
    if (profile) x87ch_break(X87CH_RUNEXIT);  // leaving run(): Cpu.fpu must be current
    if (profile && c.lf_kind) g_flagprof[2][510]++;
    materialize(c);
    const uint64_t ran = budget - ctx_.budget;
    // tsc: one per instruction that completed (a faulting one does not)
    c.tsc = g_h.tsc_base - ctx_.budget - (c.fault != Fault::None ? 1 : 0);
    return ran;
}

}  // namespace jit
}  // namespace x86
