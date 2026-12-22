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
#include "jit/funit/worker.h"
#include "jit/helpers.h"
#include "jit/jit.h"
#include "jit/jit_prof.h"
#include "jit/x86_facts.h"
#include "jit/x87/fast.h"
#include "common/ledger.h"

#include <algorithm>

#if defined(__powerpc__) || defined(__PPC__)
static inline uint64_t tb_now() { return __builtin_ppc_get_timebase(); }
#else
static inline uint64_t tb_now() { return 0; }
#endif

namespace x86 {
namespace jit {

uint32_t *g_emit;
bool g_range_error;
struct PurpLog {
    std::vector<PurpRec> *v;
    const uint32_t *base;
    uint8_t cur;
};
static PurpLog g_purp_log;
PurpLog *g_purp;
void purp_set(uint8_t p)
{
    if (!g_purp || p == g_purp->cur) return;
    const uint32_t w = (uint32_t)(g_emit - g_purp->base);
    if (!g_purp->v->empty() && g_purp->v->back().w == w) g_purp->v->back().p = p;  // nothing emitted under the last one
    else g_purp->v->push_back({w, p});
    g_purp->cur = p;
}
uint8_t purp_cur() { return g_purp ? g_purp->cur : (uint8_t)P_BODY; }
void purp_begin(std::vector<PurpRec> *v, const uint32_t *base)
{
    v->clear();
    v->push_back({0, P_BODY});
    g_purp_log = {v, base, P_BODY};
    g_purp = &g_purp_log;
}
void purp_end()
{
    if (g_purp && g_purp->v->size() > 1 && g_purp->v->back().w == (uint32_t)(g_emit - g_purp->base)) g_purp->v->pop_back();  // nothing after it
    g_purp = nullptr;
}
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
    if (const char *s = getenv("OLIVE_FUNIT")) funit = atoi(s) != 0, funit_ir = atoi(s) == 2;
    if (const char *s = getenv("OLIVE_FUNIT_HOT")) funit_hot = (unsigned)atoi(s) ? (unsigned)atoi(s) : 1;
    if (const char *s = getenv("OLIVE_FUNIT_IR_MAX")) fu_ir_max = atol(s);
    if (getenv("OLIVE_FUNIT_INLINE")) fu_inline = true;
    if (getenv("OLIVE_JIT_NOMASK")) fm_direct = true;
    if (getenv("OLIVE_JIT_T2MASK")) fm_direct_t2 = false;
    if (getenv("OLIVE_JIT_MIRRORKEEP")) mirror_drop = false;
    if (getenv("OLIVE_JIT_SLOWMIRROR")) mirror_inline = false;
    if (const char *s = getenv("OLIVE_FUNIT_ASYNC")) fu_async = atoi(s);
    if (const char *s = getenv("OLIVE_FUNIT_NOOPT")) fu_opt = atoi(s) == 0;
    if (const char *s = getenv("OLIVE_FUNIT_DUMP"))
        for (char *e = (char *)s; *e;) {
            fu_dump.push_back((uint32_t)strtoul(e, &e, 16));
            if (*e == ',') e++; else break;
        }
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
    delete fu_worker_;  // stops the worker first: its jobs hold no blocks
    fu_worker_ = nullptr;
    fu_excluded_.clear();
    if (profile && funit)
        for (Block *b : all_) fu_account(b, fu_tot_);
    for (Block *b : all_) delete b;
    if (mem_ && mem_->code_ctx == this) {
        mem_->code_pages = nullptr;
        mem_->code_write = nullptr;
        mem_->code_ctx = nullptr;
    }
    code_.release();
}

// funit step 5a: a slow memory access of an IR unit (bl from a stub; each unit has its own copy, in bl range):
// the volatile registers a unit allocates (r3-r9, f1-f11) and LR kept in Ctx around h_read / h_write. In: r12
// address, r11 size, (write) r0 value, r10 the unit. Out: r10 the helper's result; Cpu::fault as the helper left it.
// ram_size (loads): RAM in either view or through the mirror is read inline first, as tier 1's cold_fast (a patched
// unmasked site, marker mirrorkeep, comes here on every run); seg (both): the kernel window inline
void emit_slow_routine(bool wr, const Jit::SegWindow &seg, uint32_t ram_size, bool views)
{
    const uint32_t ds = (uint32_t)offsetof(Jit::Ctx, dsave), dfs = (uint32_t)offsetof(Jit::Ctx, dfsave);
    // a load by size (r11: 4, 2, 1) from r10 (+ base: 0 = none), into r10; r0 / r10 / cr0 only
    auto load_n = [](uint32_t base) {
        ppc_cmpi(0, 11, 2, 0);
        uint32_t *half = bc_fwd(BO_TRUE, CR_EQ), *byte = bc_fwd(BO_TRUE, CR_LT);
        ppc_lwbrx(10, base, 10);
        blr();
        bind(half);
        ppc_lhbrx(10, base, 10);
        blr();
        bind(byte);
        ppc_lbzx(10, base, 10);
        blr();
    };
    if (!wr && ram_size) {
        const uint32_t me = 31 - (uint32_t)__builtin_ctz(ram_size);
        if (views) {  // the window offset in either view; cr0.eq: inside a RAM view (bit 4 picks the view)
            rlwinm(10, 12, 0, 4, 31);
            ppc_rlwimix(10, 12, 28, 4, 4, 0);
            ppc_rlwinmx(0, 10, 0, 5, me, 1);
        } else {
            rlwinm(10, 12, 0, 1, 31);  // without the mirror bit
            ppc_rlwinmx(0, 10, 0, 0, me, 1);
        }
        uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
        load_n(RRAM);
        bind(no);
    }
    if (!wr && seg.host) {  // the kernel window
        ppc_addis(10, 12, (uint32_t)(-(int32_t)(seg.guest >> 16)) & 0xFFFF);
        ppc_rlwinmx(0, 10, 0, 0, 31 - (uint32_t)__builtin_ctz(seg.size), 1);  // cr0.eq: inside
        uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
        li32(0, (uint32_t)(uintptr_t)seg.host);
        ppc_addx(10, 10, 0, 0, 0);
        load_n(0);
        bind(no);
    }
    if (wr && seg.host) {  // the kernel window (pool, KPCR) without C, as tier 1's cold_fast
        ppc_stw(3, RCTX, ds + 4 * 3);
        ppc_stw(4, RCTX, ds + 4 * 4);
        ppc_addis(3, 12, (uint32_t)(-(int32_t)(seg.guest >> 16)) & 0xFFFF);
        ppc_rlwinmx(4, 3, 0, 0, 31 - (uint32_t)__builtin_ctz(seg.size), 1);  // cr0.eq: inside
        uint32_t *no = bc_fwd(BO_FALSE, CR_EQ);
        li32(4, (uint32_t)(uintptr_t)seg.host);
        ppc_cmpi(0, 11, 2, 0);
        uint32_t *half = bc_fwd(BO_TRUE, CR_EQ), *byte = bc_fwd(BO_TRUE, CR_LT);
        ppc_stwbrx(0, 4, 3);
        uint32_t *done4 = b_fwd();
        bind(half);
        ppc_sthbrx(0, 4, 3);
        uint32_t *done2 = b_fwd();
        bind(byte);
        ppc_stbx(0, 4, 3);
        bind(done4), bind(done2);
        ppc_lwz(3, RCTX, ds + 4 * 3);
        ppc_lwz(4, RCTX, ds + 4 * 4);
        li(10, 0);  // no code hit; Cpu::fault stays 0
        blr();
        bind(no);
        ppc_lwz(3, RCTX, ds + 4 * 3);
        ppc_lwz(4, RCTX, ds + 4 * 4);
    }
    for (unsigned r = 3; r <= 9; r++) ppc_stw(r, RCTX, ds + 4 * r);
    if (wr) mr(R5, R0);
    mflr(R0);
    ppc_stw(R0, RCTX, ds);
    for (unsigned f = 1; f <= 11; f++) ppc_stfd(f, RCTX, dfs + 8 * f);
    mr(R4, 12);
    if (wr) { mr(R6, 11); mr(R7, 10); } else mr(R5, 11);
    mr(R3, RCPU);
    call(wr ? (const void *)h_write : (const void *)h_read);
    mr(10, R3);
    for (unsigned r = 3; r <= 9; r++) ppc_lwz(r, RCTX, ds + 4 * r);
    for (unsigned f = 1; f <= 11; f++) ppc_lfd(f, RCTX, dfs + 8 * f);
    ppc_lwz(R0, RCTX, ds);
    mtlr(R0);
    blr();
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
    // funit step 5a: the deopt routine (r12 = Block::DeoptSite *): every register a unit allocates into Ctx, then
    // h_deopt writes the site's state into Cpu; the guest registers come back from Cpu, then the exit
    deopt_ = g_emit;
    {
        const uint32_t ds = (uint32_t)offsetof(Ctx, dsave), dfs = (uint32_t)offsetof(Ctx, dfsave);
        for (unsigned r = 3; r <= 9; r++) ppc_stw(r, RCTX, ds + 4 * r);
        ppc_stmw(14, RCTX, ds + 4 * 14);
        for (unsigned f = 1; f <= 29; f++)
            if (f <= 11 || f >= 19) ppc_stfd(f, RCTX, dfs + 8 * f);
        ppc_stw(RBUDGET, RCTX, CTX_BUDGET);
        mr(R5, R12);
        mr(R4, RCTX);
        mr(R3, RCPU);
        call((const void *)h_deopt);
        ppc_lwz(RBUDGET, RCTX, CTX_BUDGET);
        for (unsigned i = 0; i < 8; i++) ppc_lwz(RG0 + i, RCPU, OFF_R + 4 * i);
        b_to(exit_);
    }
    code_.used = (uint32_t)((uint8_t *)g_emit - code_.base);
    code_.used = (code_.used + 31) & ~31u;
    tramp_end_ = code_.used;
}

// debugging (t1dump, funitdump): [<tag>blk] eip ninsn words, [<tag>map] word:eip pairs, [<tag>cold] stub runs,
// [<tag>purp] word:purpose changes (ppc_asm.h Purp), [<tag>hex] the code words (log lines)
void Jit::dump_block(const char *tag, const Block *b)
{
    using olive::log;
    log(olive::LogCh::JIT, olive::LogLv::WARN, "[%sblk] %08x ninsn %u words %u body_end %u\n", tag, b->eip, b->ninsn, b->words, b->body_end);
    for (size_t i = 0; i < b->pc_eip.size(); i += 8) {
        char line[200];
        int n = 0;
        for (size_t q = i; q < b->pc_eip.size() && q < i + 8; q++) n += snprintf(line + n, sizeof line - (size_t)n, " %u:%08x", b->pc_eip[q].first, b->pc_eip[q].second);
        log(olive::LogCh::JIT, olive::LogLv::WARN, "[%smap] %08x%s\n", tag, b->eip, line);
    }
    for (const auto &r : b->cold) log(olive::LogCh::JIT, olive::LogLv::WARN, "[%scold] %08x %u-%u\n", tag, b->eip, r.first, r.second);
    for (size_t i = 0; i < b->purp.size(); i += 12) {
        char line[200];
        int n = 0;
        for (size_t q = i; q < b->purp.size() && q < i + 12; q++) n += snprintf(line + n, sizeof line - (size_t)n, " %u:%u", b->purp[q].w, b->purp[q].p);
        log(olive::LogCh::JIT, olive::LogLv::WARN, "[%spurp] %08x%s\n", tag, b->eip, line);
    }
    for (uint32_t w = 0; w < b->words; w += 8) {
        char line[96];
        int n = 0;
        for (uint32_t q = w; q < w + 8 && q < b->words; q++) n += snprintf(line + n, sizeof line - (size_t)n, " %08x", b->code[q]);
        log(olive::LogCh::JIT, olive::LogLv::WARN, "[%shex] %08x %u%s\n", tag, b->eip, w, line);
    }
}

// step 5b, the dispatcher's safe point: built units become hot entries (their tier-1 entry block dropped: the next
// lookup compiles there and installs the unit); refused ones stay tier 1
void Jit::fu_poll()
{
    std::vector<std::unique_ptr<Tier2::Job>> done;
    fu_worker_->take(done);
    for (auto &jb : done) {
        const uint32_t e = jb->entry;
        if (!jb->ok) {  // counted now (install would count it too): the entry stays tier 1
            for (int k = 0; k < 6; k++) stats.unit_ir_wticks[k] += jb->ticks[k];
            for (int k = 0; k < 4; k++) stats.unit_ir_wbticks[k] += jb->bticks[k];
            stats.unit_ir_why[jb->why_slot >= 0 && jb->why_slot < 8 ? jb->why_slot : 4]++;
            fu_refused_.insert(e), stats.unit_refused++;
            fu_worker_->asked.erase(e);
            continue;
        }
        fu_hot_.insert(e);
        auto it = blocks_.find(e);
        if (it != blocks_.end() && it->second->valid) drop(it->second);
        fu_worker_->ready[e] = std::move(jb);
    }
}

void Jit::fu_request_wait(Cpu &c, uint32_t eip)
{
    if (!fu_worker_) fu_worker_ = new UnitWorker(fu_async, fu_worker_core);
    Tier2::Job *jb = Tier2::request(*this, c, eip);
    if (!jb) { fu_refused_.insert(eip), stats.unit_refused++; return; }
    fu_worker_->push(jb, tb_now());
    while (fu_worker_->pending(eip)) fu_poll();  // spins with the worker thread (mode 1)
}

Jit::Block *Jit::lookup(uint32_t eip)
{
    const uint32_t ix = fast_ix(eip);
    Block *f = fast_[ix], *g = fast_[ix ^ 1];
    if (f && f->eip == eip && f->valid) return lk_kind_ = 0, stats.lk_fast++, f;
    if (g && g->eip == eip && g->valid) return lk_kind_ = 0, stats.lk_fast++, g;
    auto it = blocks_.find(eip);
    if (it == blocks_.end()) return lk_kind_ = 2, stats.lk_none++, nullptr;
    lk_kind_ = 1, stats.lk_map++;
    if ((f && f->valid) || (g && g->valid)) stats.lk_coll++;  // the pair held other eips (a collision)
    else stats.lk_stale++;
    fast_put(it->second);
    return it->second;
}

// item 7: the direct table is 2-way (slots ix and ix ^ 1, one cache line): the newest at ix, the one it displaces to
// ix ^ 1 (that way's old entry leaves the table; the hash map still has it). One block per eip in the pair
void Jit::fast_put(Block *b)
{
    const uint32_t ix = fast_ix(b->eip);
    if (fast_[ix ^ 1] && fast_[ix ^ 1]->eip == b->eip) fast_[ix ^ 1] = nullptr;
    if (fast_[ix] && fast_[ix]->eip != b->eip) fast_[ix ^ 1] = fast_[ix];
    fast_[ix] = b;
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
    bool done = false;
    if (funit && !fu_excluded_.empty()) {  // code of a unit's function that had not run when it was built: rebuild it
        auto ex = fu_excluded_.find(eip);
        if (ex != fu_excluded_.end()) {
            Block *u = ex->second;
            fu_excluded_.erase(ex);
            if (u->valid) drop(u), stats.unit_rebuilds++;
        }
    }
    if (funit && fu_hot_.count(eip) && !fu_refused_.count(eip)) {  // a hot function entry: its whole function
        // step 5b: a unit the worker built (refused at emit: tier 1 for good; guest bytes changed or no room: tier 1
        // until the entry is hot again), else built here
        bool refused = true;
        if (fu_async && funit_ir) {
            refused = false;
            fu_hot_.erase(eip);
            if (fu_worker_ && fu_worker_->ready.count(eip)) {
                auto it = fu_worker_->ready.find(eip);
                std::unique_ptr<Tier2::Job> jb = std::move(it->second);
                fu_worker_->ready.erase(it);
                done = Tier2::install(*this, c, b, *jb);
                refused = !done && !jb->why.empty();
                auto t = fu_worker_->asked.find(eip);
                if (done && t != fu_worker_->asked.end()) stats.unit_async++, stats.unit_async_lat += tb_now() - t->second;
                if (t != fu_worker_->asked.end()) fu_worker_->asked.erase(t);
            }
        } else
            done = Tier2::compile(*this, c, b);
        if (!done) {
            if (refused) fu_refused_.insert(eip), stats.unit_refused++;
            delete b;
            b = new Block();
            b->eip = eip;
        }
    }
    if (!done && !Tier1::compile(*this, c, b)) { code_.seal(); delete b; return nullptr; }
    code_.executable(b->code, b->words * 4);
    for (const auto &r : t1dump)
        if (!b->ir && eip >= r.first && eip < r.second) { dump_block("t1", b); break; }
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
    fast_put(b);
    for (uint32_t x : b->fu_excluded) fu_excluded_[x] = b;
    // a unit's other basic blocks: lookups there (returns from its calls) enter the unit; tier-1 blocks there go
    for (Block *a : b->aliases) {
        auto old = blocks_.find(a->eip);
        if (old != blocks_.end() && old->second->valid) stats.drop_replaced++;
        if (old != blocks_.end()) drop(old->second);
        blocks_[a->eip] = a;
        all_.push_back(a);
        fast_put(a);
        stats.unit_aliases++;
    }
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
    const uint32_t fx = fast_ix(b->eip);
    if (fast_[fx] == b) fast_[fx] = nullptr;
    if (fast_[fx ^ 1] == b) fast_[fx ^ 1] = nullptr;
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
    for (Block *a : b->aliases) stats.drop_alias += a->valid, drop(a);  // funit: its code is gone with the unit
    for (uint32_t x : b->fu_excluded) {
        auto ex = fu_excluded_.find(x);
        if (ex != fu_excluded_.end() && ex->second == b) fu_excluded_.erase(ex);
    }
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
        const uint32_t q = fault_q_[fq_tail_ % FQ], pc = q & ~3u;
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
        auto ds = direct_sites_.find(pc);
        if ((q & 1) && ds != direct_sites_.end()) {  // an unmasked load in the mirror: masked when compiled next
            fm_masked_.insert(ds->second.eip);
            if (!mirror_drop) continue;  // patched only (marker mirrorkeep)
            if (ds->second.b) drop(ds->second.b);
            else if (ds->second.unit) {  // by its entry: the Block may be gone (a refused install)
                auto u = blocks_.find(ds->second.unit);
                if (u != blocks_.end() && u->second->ir) {
                    drop(u->second);
                    uint8_t &n = fm_unit_drops_[ds->second.unit];
                    if (n < 255) n++;
                }
            }
        }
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
            if (hit && b->valid) {
                stats.drop_write++;
                if (!b->aliases.empty() || b->ubbs.size() || b->fu_excluded.size()) stats.drop_write_units++;
                if (fu_log)  // debugging: which unit a write dropped, and the write
                    olive::log(olive::LogCh::JIT, olive::LogLv::WARN, "[funit] drop %08x (%u aliases) by a write at ram %08x+%u\n", b->eip, (unsigned)b->aliases.size(), off, len);
            }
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
    fu_excluded_.clear();
    if (profile && funit)
        for (Block *b : all_) fu_account(b, fu_tot_);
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
    direct_sites_.clear();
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
    ctx_.hot = 0;
    unsigned why = LK_SLICE;  // item 7: why the dispatcher runs this time (Stats::lk_why)
    while (ctx_.budget) {
        if (ctx_.hot) {  // funit: a function entry's tier-1 block is hot: the next compile there builds its unit
            Block *h = (Block *)(uintptr_t)ctx_.hot;
            ctx_.hot = 0;
            if (fu_async && funit_ir) {  // step 5b: requested; tier 1 runs until the unit is built (fu_poll)
                if (!fu_worker_) fu_worker_ = new UnitWorker(fu_async, fu_worker_core);
                const uint32_t e = h->eip;
                if (fu_worker_->ok() && !fu_worker_->pending(e) && !fu_worker_->ready.count(e) && !fu_refused_.count(e)) {
                    if (Tier2::Job *jb = Tier2::request(*this, c, e)) fu_worker_->push(jb, tb_now());
                    else fu_refused_.insert(e), stats.unit_refused++;
                }
            } else {
                fu_hot_.insert(h->eip);
                drop(h);
            }
        }
        if (fu_worker_ && fu_worker_->any_done()) fu_poll();  // an atomic load when nothing finished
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
                why = LK_KCALL;
                continue;
            }
            ctx_.budget++, g_h.tsc_base++;
        }
        Block *b = flat ? lookup(c.eip) : nullptr;
        if (flat) stats.lk_why[why][lk_kind_]++;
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
            why = LK_INTERP;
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
        why = ctx_.last_exit ? LK_STATIC : ctx_.hot ? LK_HOT : LK_DYNAMIC;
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
