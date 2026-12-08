// The JIT's interface methods: init, block lookup / compile / link / invalidation, flushes, run, reports
#include <unordered_map>
#include "jit/jit_internal.h"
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
    if (getenv("OLIVE_JIT_X87RUNC")) x87_inline_run = false;  // run entry / commit through the C helpers (A/B, tests)
    if (const char *s = getenv("OLIVE_JIT_X87BLOCK")) x87_block = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_X87COVER")) x87_cover = atoi(s) != 0;  // compares / FNSTSW / FILD / FIST in block runs
    if (const char *s = getenv("OLIVE_JIT_X87DIV")) x87_div = atoi(s) != 0;  // B4: fdiv / fsqrt in x87 runs
    if (const char *s = getenv("OLIVE_JIT_X87LEAN")) x87_lean = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_X87LEANFM")) x87_lean_fm = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_STOREFLAG")) store_flags = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_CONDINLINE")) cond_inline = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_X87LIVE")) x87_live = atoi(s) != 0;  // IR4 slice 1a
    if (const char *s = getenv("OLIVE_JIT_X87CHECK")) x87_check = atoi(s) != 0;
    if (const char *s = getenv("OLIVE_JIT_INVALMOVE")) inval_move = atoi(s) != 0;  // compares / FNSTSW / FILD / FIST in block runs  // block runs (A/B, tests: 0 = plain runs)
    if (getenv("OLIVE_JIT_NOCONDREC")) cond_from_record = false;
    if (const char *s = getenv("OLIVE_JIT_CMPFOLLOW")) {  // H1 (tests): 0 off, 1 probe, 2 always taken, 3 always the fall-through
        cmp_follow_mode = (unsigned)atoi(s);
        cmp_follow = cmp_follow_mode != 0;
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
    ft_gran.assign((pages + 31) >> 5, 0);
    page_blocks_.assign(pages, {});
    mem.code_base = ram;
    mem.code_size = ram_size;
    mem.code_pages = trap_.data();
    mem.code_write = on_code_write;
    mem.code_ctx = this;
    ctx_.jit = this;
    memset(ctx_.x87, 0, sizeof ctx_.x87);  // IR4 slice 1a: the live copy starts empty
    code_.writable();
    emit_trampoline();
    code_.executable(code_.base, code_.used);
    return true;
}

uint32_t Jit::guest_at(uintptr_t a) const
{
    for (const Block *b : all_)
        if (b->valid && b->code && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) return b->eip;
    return 0;
}

bool Jit::block_info(uint32_t eip, uint32_t &ninsn, uint32_t &end)
{
    Block *b = lookup(eip);
    if (!b) return false;
    ninsn = b->ninsn, end = b->end;
    return true;
}

// sampler (pc_map): where in a live block `a` is: 1 the body of the guest instruction with opcode `op`, 2 its cold / slow
// paths and exits, 3 the block entry (before the first instruction); 0 not a live block
int Jit::code_op(uintptr_t a, uint32_t &eip, uint16_t &op) const
{
    eip = 0, op = 0;
    if (!in_code(a)) return 0;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            eip = b->eip;
            const uint32_t w = (uint32_t)((a - (uintptr_t)b->code) / 4);
            if (w >= b->body_end) return 2;
            if (b->pc_ops.empty() || w < b->pc_ops[0].first) return 3;
            size_t lo = 0, hi = b->pc_ops.size();
            while (hi - lo > 1) { const size_t mid = (lo + hi) / 2; if (b->pc_ops[mid].first <= w) lo = mid; else hi = mid; }
            op = b->pc_ops[lo].second;
            return 1;
        }
    return 0;
}

bool Jit::block_info(uint32_t eip, uint32_t &execs, uint32_t &ninsn, uint32_t &words) const
{
    for (const Block *b : all_)
        if (b->valid && b->eip == eip) {
            execs = b->execs, ninsn = b->ninsn, words = b->words;
            return true;
        }
    return false;
}

const uint32_t *Jit::block_code(uint32_t eip) const
{
    for (const Block *b : all_)
        if (b->valid && b->eip == eip) return b->code;
    return nullptr;
}

bool Jit::code_poll(uintptr_t a) const
{
    if (!in_code(a)) return false;
    for (const Block *b : all_)
        if (b->code && b->valid && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) return b->poll;
    return false;
}

int Jit::code_kind(uintptr_t a, uint32_t &eip) const
{
    eip = 0;
    if (!in_code(a)) return 0;
    for (const Block *b : all_)
        if (b->code && a - (uintptr_t)b->code < (uintptr_t)b->words * 4) {
            if (!b->valid) return 2;
            eip = b->eip;
            return 1;
        }
    if (enter_ && a >= (uintptr_t)enter_ && a < (uintptr_t)code_.base + tramp_end_) return 3;
    return 4;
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
    x87f_emit_stubs(x87f_stub_);  // x87flow's shared routines (emitted always: a few words, no effect unless used)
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
    Compiler cp(*this, c, b);
    cp.ram_bits = (uint32_t)__builtin_ctz(ram_size_);
    g_range_error = false;
    if (!cp.compile() || g_range_error) { code_.seal(); delete b; return nullptr; }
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

void Jit::set_trap_granule(bool on)
{
    wlock();
    trap_granule_ = on;
    for (uint32_t g = 0; g < gcount_.size(); g++) {
        uint32_t n = 0;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) n += trap_[q] != 0;
        gcount_[g] = (uint8_t)n;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) wput(q, on ? n != 0 : trap_[q] != 0);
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

void Jit::trap_counts(uint32_t &pages, uint32_t &granules) const
{
    pages = granules = 0;
    for (uint32_t g = 0; g < gcount_.size(); g++) {
        uint32_t n = 0;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) n += trap_[q] != 0;
        pages += n, granules += n != 0;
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

// x87 runs executed (compiled notes x block executions): how long they are, what ends them, what stays outside
// (C1 instrumentation). X87RUNS / X87END / X87OUT lines.
static void x87_form(char *s, size_t n, uint16_t op, uint8_t sub)
{
    if ((op == 0xD9 || op == 0xDB || op == 0xDF) && (sub & 8)) snprintf(s, n, "%02X%02X", op, 0xC0 | (sub & 7) << 3 | (sub >> 4 & 7));
    else if (op >= 0xD8 && op <= 0xDF) snprintf(s, n, "%02X/%u%c", op, sub & 7, (sub & 8) ? 'r' : 'm');
    else if (op >= 0x100) snprintf(s, n, "0F%02X", op & 0xFF);
    else snprintf(s, n, "%02X", op);
}
void Jit::report_x87(const std::vector<Block *> &v, void (*log)(const char *))
{
    static const char *why_name[] = {"block end", "jump target", "non-x87", "x87 form", "stack model"};
    const unsigned NW = sizeof why_name / sizeof *why_name;
    uint64_t in_runs = 0, outside = 0, runs = 0, hist[6] = {}, end_w[8] = {}, out_w[8] = {}, cand[4] = {};
    std::map<uint32_t, uint64_t> end_ops, out_ops;  // (why << 24 | op << 8 | sub) -> executions
    for (Block *b : v)
        for (const Block::X87Note &x : b->x87n) {
            const uint64_t e = b->execs;
            if (!e) continue;
            const unsigned w = x.why < NW ? x.why : 0;
            if (x.len) {
                runs += e, in_runs += e * x.len, end_w[w] += e;
                hist[x.len <= 3 ? 0 : x.len <= 4 ? 1 : x.len <= 8 ? 2 : x.len <= 16 ? 3 : x.len <= 32 ? 4 : 5] += e * x.len;
                end_ops[(uint32_t)w << 24 | (uint32_t)x.end_op << 8 | x.end_sub] += e;
            } else {
                outside += e, out_w[w] += e, cand[std::min<unsigned>(x.cand, 3)] += e;
                out_ops[(uint32_t)x.op << 8 | x.sub] += e;
            }
        }
    {  // flag folding by cause: the top consuming opcodes per site, and the records folded
        char l2[320];
        static const char *tname[3] = {"FLAGMAT call_materialize", "FLAGMAT h_cond", "FLAGMAT C folds"};
        for (int t = 0; t < 3; t++) {
            uint64_t sum = 0;
            for (int i = 0; i < 512; i++) sum += g_flagprof[t][i];
            int k = snprintf(l2, sizeof l2, "%s %llu:", tname[t], (unsigned long long)sum);
            std::vector<std::pair<uint32_t, int>> fv;
            for (int i = 0; i < 512; i++) if (g_flagprof[t][i]) fv.push_back({g_flagprof[t][i], i});
            std::sort(fv.rbegin(), fv.rend());
            for (size_t i = 0; i < fv.size() && i < 12 && k < (int)sizeof l2 - 24; i++)
                k += snprintf(l2 + k, sizeof l2 - (size_t)k, " %03x:%u", fv[i].second, fv[i].first);
            log(l2);
        }
        int k = snprintf(l2, sizeof l2, "FLAGMAT records folded (kind: call_materialize / h_cond):");
        for (int i = 0; i < 18 && k < (int)sizeof l2 - 32; i++)
            if (g_flagprof[3][i] || g_flagprof[3][32 + i]) k += snprintf(l2 + k, sizeof l2 - (size_t)k, " %d:%u/%u", i, g_flagprof[3][i], g_flagprof[3][32 + i]);
        log(l2);
    }
    const uint64_t tot = in_runs + outside;
    if (!tot) { log("X87RUNS none executed"); return; }
    {  // IR4 step 0
        const uint64_t st = (uint64_t)g_x87ch[1] + g_x87ch[2];
        char l2[480];
        snprintf(l2, sizeof l2,
                 "X87CHAIN %llu run starts: previous run's state still live %llu/1000 | chain broken by: fallback %u, helper %u, MMX %u, "
                 "FSAVE family %u, dispatcher interpreter %u, run() exit %u, inline x87 %u | prologue %u k, commit %u k instructions executed",
                 (unsigned long long)st, st ? (unsigned long long)(1000ull * g_x87ch[1] / st) : 0ull, g_x87ch[3], g_x87ch[4], g_x87ch[5],
                 g_x87ch[6], g_x87ch[7], g_x87ch[8], g_x87ch[9], g_x87ch[14] / 1000, g_x87ch[15] / 1000);
        log(l2);
        snprintf(l2, sizeof l2, "X87LIVE preloaded slots: from the live copy %u, decoded from Cpu.fpu.st %u | syncs %u converting %u slots",
                 g_x87ch[10], g_x87ch[11], g_x87_live_syncs, g_x87_live_slots);
        log(l2);
    }
    auto pm = [](uint64_t a, uint64_t b) { return (unsigned long long)(b ? a * 1000 / b : 0); };
    char line[1000];
    snprintf(line, sizeof line, "X87RUNS %llu k x87 insns: in runs %llu/1000 (%llu k runs, %llu.%llu insns per run), outside %llu/1000; "
             "run insns by run length 3:%llu 4:%llu 5-8:%llu 9-16:%llu 17-32:%llu 33+:%llu /1000",
             (unsigned long long)(tot / 1000), pm(in_runs, tot), (unsigned long long)(runs / 1000),
             (unsigned long long)(runs ? in_runs / runs : 0), (unsigned long long)(runs ? in_runs * 10 / runs % 10 : 0), pm(outside, tot),
             pm(hist[0], in_runs), pm(hist[1], in_runs), pm(hist[2], in_runs), pm(hist[3], in_runs), pm(hist[4], in_runs), pm(hist[5], in_runs));
    log(line);
    auto top = [&](const std::map<uint32_t, uint64_t> &m, uint64_t total, bool with_why, int k0, char *out, size_t cap) {
        std::vector<std::pair<uint64_t, uint32_t>> t;
        for (auto &kv : m) t.push_back({kv.second, kv.first});
        std::sort(t.rbegin(), t.rend());
        int k = k0;
        for (size_t i = 0; i < t.size() && i < 12 && k < (int)cap - 40; i++) {
            char f[16];
            x87_form(f, sizeof f, (uint16_t)(t[i].second >> 8 & 0xFFFF), (uint8_t)(t[i].second & 0xFF));
            if (with_why) k += snprintf(out + k, cap - k, " %s(%s):%llu", f, why_name[(t[i].second >> 24) % NW], pm(t[i].first, total));
            else k += snprintf(out + k, cap - k, " %s:%llu", f, pm(t[i].first, total));
        }
    };
    int k = snprintf(line, sizeof line, "X87END runs ended by (/1000 runs):");
    for (unsigned w = 0; w < NW; w++) k += snprintf(line + k, sizeof line - k, " %s %llu,", why_name[w], pm(end_w[w], runs));
    k += snprintf(line + k, sizeof line - k, " top:");
    top(end_ops, runs, true, k, line, sizeof line);
    log(line);
    k = snprintf(line, sizeof line, "X87OUT outside runs (/1000 of them): candidate run 0:%llu 1:%llu 2:%llu 3+:%llu, stopped by",
                 pm(cand[0], outside), pm(cand[1], outside), pm(cand[2], outside), pm(cand[3], outside));
    for (unsigned w = 0; w < NW; w++) k += snprintf(line + k, sizeof line - k, " %s %llu,", why_name[w], pm(out_w[w], outside));
    k += snprintf(line + k, sizeof line - k, " forms:");
    top(out_ops, outside, false, k, line, sizeof line);
    log(line);
}

void Jit::footprint_mark()
{
    foot_.clear();
    foot_.reserve(all_.size());
    for (Block *b : all_) foot_.push_back({b, b->execs});
}
void Jit::footprint_since(uint32_t &blocks, uint64_t &bytes, uint64_t &bytes10, uint64_t &bytes100, uint64_t &cache_bytes, uint64_t &exec_sum) const
{
    std::unordered_map<Block *, uint32_t> before;
    before.reserve(foot_.size());
    for (const auto &f : foot_) before[f.first] = f.second;
    blocks = 0, bytes = bytes10 = bytes100 = cache_bytes = exec_sum = 0;
    for (Block *b : all_) {
        cache_bytes += (uint64_t)b->words * 4;
        auto it = before.find(b);
        const uint32_t d = b->execs - (it == before.end() ? 0 : it->second);
        exec_sum += d;
        if (!d) continue;
        blocks++, bytes += (uint64_t)b->words * 4;
        if (d >= 10) bytes10 += (uint64_t)b->words * 4;
        if (d >= 100) bytes100 += (uint64_t)b->words * 4;
    }
}

void Jit::report_blocks(uint32_t lo, uint32_t hi, void (*log)(const char *))
{
    std::vector<Block *> v;
    for (Block *b : all_)
        if (b->execs && b->eip >= lo && b->eip < hi) v.push_back(b);
    std::sort(v.begin(), v.end(), [](Block *a, Block *b) { return a->eip < b->eip; });
    for (size_t i = 0; i < v.size(); i += 6) {
        char line[320];
        int k = snprintf(line, sizeof line, "BLKS");
        for (size_t j = i; j < v.size() && j < i + 6; j++)
            k += snprintf(line + k, sizeof line - (size_t)k, " %08x:%u:%u", v[j]->eip, v[j]->execs, v[j]->ninsn);
        log(line);
    }
}

void Jit::report_hot(void (*log)(const char *), int n)
{
    std::vector<Block *> v(all_.begin(), all_.end());
    {  // memory accesses executed by form (compiled counts x block executions): what fastmem converts and what not
        uint64_t t[5] = {}, insns = 0, nst = 0;
        for (Block *b : v) {
            for (int f = 0; f < 5; f++) t[f] += (uint64_t)b->execs * b->mf[f];
            insns += (uint64_t)b->execs * b->ninsn;
            nst += (uint64_t)b->execs * b->nst;
        }
        const uint64_t ls = t[0] + t[1] + t[2] + t[3];
        char line[300];
        snprintf(line, sizeof line, "MEMFORMS per 1000 guest insns: effective addresses %llu, through load/store %llu (fast %llu, hoisted %llu, segment %llu, checked %llu); stores %llu M; %llu M insns",
                 (unsigned long long)(insns ? t[4] * 1000 / insns : 0), (unsigned long long)(insns ? ls * 1000 / insns : 0),
                 (unsigned long long)(insns ? t[0] * 1000 / insns : 0), (unsigned long long)(insns ? t[1] * 1000 / insns : 0),
                 (unsigned long long)(insns ? t[2] * 1000 / insns : 0), (unsigned long long)(insns ? t[3] * 1000 / insns : 0),
                 (unsigned long long)(nst / 1000000), (unsigned long long)(insns / 1000000));
        log(line);
    }
    {  // X1 / C1 go check: executed call rel32 by the shape of the callee's block (a followed call would inline it)
        // leaf: the callee block ends in ret; fit: leaf, no native at its entry, caller + callee within max_block_insns
        uint64_t calls = 0, rets = 0, ind = 0, cls[5] = {}, fit = 0, fit_len = 0;  // cls: leaf, branchy, calls, other, unknown
        std::unordered_map<uint32_t, std::vector<uint64_t>> callers;  // X2 / C2: per call target, executions per call site
        for (Block *b : v) {
            if (!b->execs || b->insns.empty()) continue;
            const Insn &l = b->insns.back();
            if (l.op == 0xC3 || l.op == 0xC2) rets += b->execs;
            if (l.op == 0xFF && (l.reg == 2 || l.reg == 4)) ind += b->execs;
            if (l.op != 0xE8 || l.opsize != 4) continue;
            calls += b->execs;
            const uint32_t target = b->end + l.imm;
            callers[target].push_back(b->execs);
            auto it = blocks_.find(target);
            if (it == blocks_.end() || it->second->insns.empty()) { cls[4] += b->execs; continue; }
            const Block *t = it->second;
            const unsigned to = t->insns.back().op;
            const int k = (to == 0xC3 || to == 0xC2) ? 0 : ((to >= 0x70 && to <= 0x7F) || (to >= 0x180 && to <= 0x18F)) ? 1
                        : (to == 0xE8 || (to == 0xFF && t->insns.back().reg == 2)) ? 2 : 3;
            cls[k] += b->execs;
            if (k == 0 && native_index(target) < 0 && b->ninsn + t->ninsn + 2 <= max_block_insns)
                fit += b->execs, fit_len += (uint64_t)b->execs * t->ninsn;
        }
        auto pm = [&](uint64_t x) { return (unsigned long long)(calls ? x * 1000 / calls : 0); };
        // the calls whose return goes to one of the target's 1 / 2 busiest call sites: a per-ret-site 1- / 2-entry
        // inline cache's hit rate, if each target returns through one ret
        uint64_t top1 = 0, top2 = 0;
        for (auto &cv : callers) {
            std::sort(cv.second.rbegin(), cv.second.rend());
            top1 += cv.second[0];
            top2 += cv.second[0] + (cv.second.size() > 1 ? cv.second[1] : 0);
        }
        char line[400];
        snprintf(line, sizeof line, "CALLSHAPE calls %llu k, rets %llu k, ff call/jmp %llu k | callee block (/1000 calls): leaf %llu branchy %llu calls %llu other %llu unknown %llu | fit leaf %llu (avg %llu insns)",
                 (unsigned long long)(calls / 1000), (unsigned long long)(rets / 1000), (unsigned long long)(ind / 1000), pm(cls[0]), pm(cls[1]),
                 pm(cls[2]), pm(cls[3]), pm(cls[4]), pm(fit), (unsigned long long)(fit ? fit_len / fit : 0));
        log(line);
        snprintf(line, sizeof line, "CALLSITES %zu call targets | calls from the target's busiest site %llu, busiest 2 sites %llu (/1000 calls)",
                 callers.size(), pm(top1), pm(top2));
        log(line);
    }
    report_x87(v, log);
    std::sort(v.begin(), v.end(), [](Block *a, Block *b) { return (uint64_t)a->execs * a->ninsn > (uint64_t)b->execs * b->ninsn; });
    for (int i = 0; i < n && i < (int)v.size(); i++) {
        Block *b = v[i];
        char line[1000];
        int k = snprintf(line, sizeof line, "[hot] %08x x%u n%u w%u:", b->eip, b->execs, b->ninsn, b->words);
        for (uint16_t o : b->ops) if (k < 560) k += snprintf(line + k, sizeof line - k, " %03x", o);
        log(line);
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

void Jit::x87_sync(Cpu &c)
{
    uint32_t live;
    memcpy(&live, &ctx_.x87[X87_LIVE_MASK], 4);
    if (live) x87_live_sync(c, ctx_.x87, x87_check);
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
        if (x87flow && g_x87ch[0]) g_x87ch[0] |= 0x80000000u;  // x87flow: an x87 state still live crosses the dispatcher
        if (!b || b->ninsn > ctx_.budget) {
            // one instruction in the interpreter (no block, or the block would overrun the budget)
            olive::led::Scope led_i(olive::led::L_INTERP);
            if (profile && c.lf_kind) g_flagprof[2][511]++;
            x87_sync(c);  // IR4 slice 1a: the interpreter sees the whole guest FPU
            if ((profile || x87flow) && g_x87ch[0]) {  // IR4 step 0: does it read Cpu.fpu?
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
    if (profile || x87flow) x87ch_break(X87CH_RUNEXIT);  // leaving run(): Cpu.fpu must be current
    x87_sync(c);  // IR4 slice 1a: nothing outside the JIT sees the live copy
    if (profile && c.lf_kind) g_flagprof[2][510]++;
    materialize(c);
    const uint64_t ran = budget - ctx_.budget;
    // tsc: one per instruction that completed (a faulting one does not)
    c.tsc = g_h.tsc_base - ctx_.budget - (c.fault != Fault::None ? 1 : 0);
    return ran;
}

}  // namespace jit
}  // namespace x86
