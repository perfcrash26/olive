// Tier 1: x86 basic blocks compiled to PowerPC (32-bit, big-endian host: Wii U Espresso; tests run the same code
// on PPC Linux under qemu). Instructions the JIT does not translate run through the interpreter one at a time
// (x86::step), so every program the interpreter runs also runs here, with the same results and the same
// instruction counts: the gates compare both engines.
//
// Generated code keeps the x86 GPRs in r14-r21 within a block, flags as a lazy record in Cpu (lf_*: the last
// flag-producing operation and its operands; materialized only when something reads EFLAGS), guest RAM reads and
// writes inline with lwbrx/stwbrx, everything else (MMIO, the HLE area, page faults) through helpers.
#pragma once
#include <stdint.h>
#include <stdlib.h>

#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cpu/x86_cpu.h"
#include "cpu/x86_lazyflags.h"
#include "jit/native_api.h"

#include <string>

namespace x86 {
namespace jit {


// executable memory for generated code
struct CodeArea {
    uint8_t *base = nullptr;
    uint32_t size = 0, used = 0;
    bool init(uint32_t want);
    void writable();                         // before emitting / patching
    void executable(void *p, uint32_t n);    // after: flush data cache, invalidate instruction cache
    void seal();                             // back to executable with nothing written (Wii U: area is RW or RX)
    void release();
};

extern uint32_t g_slow_rd[65536], g_slow_wr[65536];
extern char g_natcheck_msg[64][160];  // natives.cpp: queued NATCHECK lines (marker nativecheck)
extern volatile uint32_t g_natcheck_n;  // jit.cpp: slow-path loads / stores by 64 KB region
extern uint64_t natcheck_pages;      // natives.cpp: RAM pages the native checks have filled and compared (tests)
extern bool natcheck_plant_full;     // natives.cpp, tests only: every check fills all RAM (the pre-12-21 cost)
constexpr size_t MAX_NATIVES = 32;  // natives installed at most (stats slots)
enum : unsigned { LK_SLICE, LK_STATIC, LK_DYNAMIC, LK_HOT, LK_KCALL, LK_INTERP };  // Stats::lk_why rows (item 7)
struct Stats {
    uint64_t kcalls_fast = 0;  // kernel calls handled in the dispatcher (set_kcall)
    uint64_t lk_fast = 0, lk_map = 0, lk_none = 0;  // E1: lookup() by the direct table, by the hash map, not compiled
    // item 7: the dispatcher's lookups by why it ran (Jit::LK_*: a slice's start, a static exit not linked yet, a dynamic
    // exit (the inline probe missed, or a helper / interpreter exit), a hot entry, a kernel call, an interpreter step)
    // x (direct table, hash map, none); map hits whose direct slot held another eip (a collision) / nothing or a dropped block
    uint64_t lk_why[6][3] = {};
    uint64_t lk_coll = 0, lk_stale = 0;
    // string-op histogram (profile mode, fast_string): [movs, stos][size bucket] calls and bytes; bucket 0: 0 bytes,
    // then < 16, < 64, < 256, < 1 K, < 4 K, < 16 K, larger. aligned32: destination (and source) 32-byte aligned
    uint64_t str_calls[2][8] = {}, str_bytes[2][8] = {}, str_aligned32[2] = {}, str_elem[2][3] = {};
    uint64_t blocks = 0, insns = 0, fallback_insns = 0, links = 0, invalidations = 0, flushes = 0,
             interp_steps = 0, dispatches = 0, overruns = 0, x87_runs = 0, x87_run_insns = 0,
             x87_lean_ops = 0, x87_lean_st = 0, x87_hoist_groups = 0, x87_div_ops = 0, x87_sqrt_ops = 0,
             rec_kept = 0, inval_moved = 0;  // G6: flag records kept across plain stores, store exits moved to the slow path  // lean x87: unguarded arith, m32 stores, load groups
    // H1: side jccs compiled, probing blocks compiled, probe decisions (follow taken / follow the fall-through / neither)
    uint64_t cmp_side = 0, cmp_probe = 0, cmp_decided[3] = {};
    uint64_t code_bytes = 0, block_insns = 0, max_block_bytes = 0, max_block_eip = 0;  // compiled code size
    uint64_t hot_bytes = 0;  // of code_bytes: the block bodies (the rest: slow paths, x87 cold code, exit stubs)
    uint64_t compile_ticks = 0, flush_ticks = 0;  // time base ticks (PowerPC hosts) in compile() and flush_all()
    // recompiles: compiles of a guest address compiled before (after a flush, or a dropped block); at the last
    // flush: the bytes in use and the blocks dropped
    uint64_t recompiles = 0, flush_used = 0, flush_blocks = 0;
    uint64_t units = 0, unit_blocks = 0, unit_insns = 0, unit_refused = 0, unit_aliases = 0, unit_skipped_bbs = 0, unit_rebuilds = 0;
    // drops (invalidations) by cause: a guest write to the code (units of them: the IR's or 2b's), a unit's alias
    // replacing the block at a return site, a unit's aliases going with it
    uint64_t drop_write = 0, drop_write_units = 0, drop_replaced = 0, drop_alias = 0;
    uint64_t unit_ir = 0, unit_ir_insns = 0;  // OLIVE_FUNIT=2: units the IR backend compiled
    uint64_t unit_stale = 0, unit_async = 0, unit_async_lat = 0;
    uint64_t unit_ir_wticks[6] = {}, unit_ir_wbticks[6] = {};  // step 5b: the worker's share (stages and backend phases), off core 1  // step 5b: built units dropped (guest bytes changed), installed, hot-to-install timebase ticks
    uint32_t unit_ir_why[8] = {};             // and its refusals: entry hook, lift, promote, lower, backend (types / ops), alloc, emit, decode
    uint64_t unit_ir_bticks[6] = {};          // the backend's part by phase: check + layout, liveness, fuse, allocate, emit, the rest
    uint64_t unit_ir_words = 0, unit_ir_stubw[6] = {};  // the IR's code words; of them out of line by kind (backend stubs())
    uint64_t unit_ir_ticks[6] = {};           // time base ticks (PowerPC hosts) by stage: scan, lift, verify, promote, lower, backend
    uint32_t unit_why[6] = {};  // funit refusals: truncated, one basic block, too long, no room, one block ran, compile failed  // funit: units compiled (basic blocks, instructions), refused
    // compiled block sizes: < 256 B, < 1 KB, < 4 KB, < 16 KB, larger: blocks and bytes
    uint64_t size_n[5] = {}, size_bytes[5] = {};
    uint64_t op_words[0x200] = {}, op_n[0x200] = {};  // block body words emitted per x86 opcode (decoder op), count
    uint64_t x87_fb[0x800] = {};  // x87 instructions the fast helper left to the interpreter, by form (h_x87)
    uint32_t x87_calls[0x800] = {};  // every x87 instruction through h_x87 (outside compiled runs), same key (checklist C2)
    uint64_t fallback_ops[0x200] = {};  // executed interpreter fallbacks per opcode (profiling)
    uint64_t native_calls = 0, native_refused = 0;  // native routines run / refused by their guards
    uint64_t protect_changes = 0, store_patches = 0;  // W5: granule permission changes, bare store sites patched
    uint64_t string_calls = 0;  // rep movs / stos through C (h_string)
    uint64_t mmio_patches = 0;  // fastmem sites that kept faulting (MMIO), patched into a branch to their slow stub
    uint64_t native_by[MAX_NATIVES] = {}, native_ref_by[MAX_NATIVES] = {};  // per installed routine (Jit::native_desc order)
    uint32_t api_skips[API_SKIP_SLOTS] = {}, api_calls[API_SKIP_SLOTS] = {};  // T3a: skipped / all calls per apiskip bit position (Jit::api_skip)
    uint32_t fallback_forms[0x200 * 16] = {};  // the same by form: op * 16 + reg * 2 + (memory operand)
    uint32_t fallback_x87r[8 * 64] = {};  // x87 register forms (D8-DF, mod 3) by (op - D8) * 64 + reg * 8 + rm (count_forms; item 5)
};

class Jit {
public:
    // ram: host pointer of the guest RAM window at ram_guest (also mirrored at ram_guest | 0x80000000); ram_size
    // a power of two <= 64 MB, ram_guest aligned to it. Loads and stores there are inline; the rest uses helpers.
    bool init(Memory &mem, uint8_t *ram, uint32_t ram_guest, uint32_t ram_size, uint32_t code_bytes = 24u << 20);
    // guest addresses [lo, lo + size) (lo 64 KB aligned, size in pages < 65536) are not the RAM window though they
    // fall inside it (the XBE image mapped to other pages, Machine xbe_remap): inline accesses there take the slow
    // path (Memory::translate). Before compiling anything.
    // a window of guest addresses not at their RAM offset (Machine xbe_remap). With ram_off (its RAM offset, both
    // 64 KB aligned): generated code adds the difference inline; without, accesses there go to the slow path.
    void exclude_window(uint32_t lo, uint32_t size, uint32_t ram_off = 0xFFFFFFFFu)
    {
        excl_lo_ = lo, excl_pages_ = (size + 4095) >> 12;
        excl_redirect_ = ram_off != 0xFFFFFFFFu && !((lo | ram_off) & 0xFFFF) && ram_guest_ == 0;
        excl_delta_ = ram_off - lo;
        if (protect_fn_) code_protect_off();  // W5: no fastmem stores with a window: protection would only fault
    }
    ~Jit();
    // run up to `budget` guest instructions; returns how many ran. Stops early on a fault (c.fault set, eip at
    // the faulting instruction, which counts as executed, as in the interpreter's run loop).
    uint64_t run(Cpu &c, uint64_t budget);
    // drop blocks translated from guest RAM [off, off+len) (offsets into ram); armed write watches there fire
    void invalidate(uint32_t off, uint32_t len);
    // write watch for other consumers (the texture cache): arm() makes the next guest write to each page of the
    // range go through the store helper, which bumps the page's generation and disarms it; stamp() sums the
    // generations of the range (changes when any page was written since); bump() is for host-side writers
    void arm(uint32_t off, uint32_t len);
    uint64_t stamp(uint32_t off, uint32_t len) const;
    // bump(rearm): also re-arm the watch (a host writer that keeps watching, e.g. a render target write-back).
    // The GPU thread calls these while the guest runs: watch_ / trap_ / gen_ changes take watch_lock_.
    void bump(uint32_t off, uint32_t len, bool rearm = false);
    void trap_counts(uint32_t &pages, uint32_t &granules) const;  // trapped 4 KB pages, granules holding one
    // W5 (O9 S2) code protection: every 128 KB granule of the fastmem window with a trapped page (JIT code or a write
    // watch) is mapped read-only through `fn` (the platform), so fastmem stores go bare (no page check): a store into
    // a read-only granule faults; a bare site's fault patches it to a checked copy (once; its eip is remembered across
    // recompiles) and resumes in its slow path. Set before the guest runs, with fastmem on (marker nocodeprotect: off)
    using ProtectFn = void (*)(void *ctx, uint32_t ram_off, bool read_only);
    bool set_code_protect(ProtectFn fn, void *ctx);  // false: not used (the JIT emits no fastmem stores, e.g. a window without views)
    void code_protect_off();  // granules back to read / write, every block dropped (they hold bare stores)
    bool code_protect() const { return protect_fn_ != nullptr; }
    bool store_patched(uint32_t eip) const { return patched_eips_.count(eip) != 0; }
    void patch_store_site(uint32_t *site, const uint32_t *checked, uint32_t eip);
    void flush_all();
    template <class F> void for_each_block(F fn) const { for (const auto &kv : blocks_) fn(*kv.second); }  // tests, reports
    // rep movs / stos straight on host memory when source and destination are plain RAM (h_string)
    bool fast_string(Cpu &c, bool movs, unsigned size, uint32_t n, bool down = false);  // down: EDI / ESI at the low end
    bool block_info(uint32_t eip, uint32_t &ninsn, uint32_t &end);  // tests / tools: a compiled block's x86 size
    Stats stats;
    uint32_t code_area_size() const;  // bytes of generated code the area holds before a flush
    unsigned block_align = 64;      // each block's code starts on this boundary (QEMU aligns TBs to the i-cache line); kit HF1 (32 vs 4): -2.7 % / -1.5 % in the two titles' kits; kit K1 (64 vs 32): -1.2 % / -0.6 % (run key blockalign)
    unsigned max_block_insns = 64;  // 1: every instruction is its own block (oracle tests)
    bool overrun = false;  // a slice may end up to a block past its budget (false: interpreter steps to the end; tests)
    bool x87_runs = true;          // x87 instructions with the stack in host FPRs, across the integer code between them
                                   // (block runs, x87/comp_block.cpp); lean, compares / FILD / FIST and fdiv / fsqrt included
    // H1: superblocks continue through the jcc of the x87 compare idiom (fnstsw ax; test ah, imm8 or sahf; jcc) in the
    // direction it takes (probed: the block's first cmp_probe_n executions count both ways, then it is recompiled to
    // follow a direction taken >= 7/8 of the time, the other one a side exit that commits the x87 run), and block runs
    // continue through followed jumps and those jccs
    unsigned cmp_follow_mode = 1;  // tests (env OLIVE_JIT_CMPFOLLOW): 1 probe, 2 always follow taken, 3 always the fall-through
    bool follow_all = false;       // tests (env OLIVE_JIT_FOLLOWALL=1): every jcc, not only the idiom's
    unsigned cmp_probe_n = 32;     // probed executions before the direction is decided (env OLIVE_JIT_CMPPROBE)
    uint32_t repredict_ = 0;       // written by generated code: the probing block whose count is complete
    bool funit_ir = false;         // OLIVE_FUNIT=2: units through the IR (lift, promote, lower, funit/backend.cpp), else as before
    bool funit = false;            // function units (funit/unit.cpp; env OLIVE_FUNIT=1): a call target compiles as its whole function
    std::unordered_set<uint32_t> fu_seeds_;    // funit: call targets tier 1 compiled (function entries)
    std::unordered_set<uint32_t> fu_refused_;  // funit: entries that stay tier-1 blocks
    std::unordered_set<uint32_t> fu_hot_;      // funit: entries whose tier-1 block reached funit_hot entries (compile as units)
    std::unordered_set<uint32_t> fu_ran_;      // funit: code segment starts tier 1 compiled (a unit takes only code that ran)
    long fu_ir_max = -1;    // debugging: IR units compiled at most (bisecting; env OLIVE_FUNIT_IR_MAX, run key funitirmax)
    uint32_t fu_lo = 0, fu_hi = 0xFFFFFFFFu;  // debugging: only entries in [fu_lo, fu_hi) through the IR (run key funitrange)
    std::vector<uint32_t> fu_only;  // debugging: only these entries through the IR (run key funitonly)
    // measurement (run marker funitcount): guest instructions run in IR units (block charges), and per out-of-line
    // site how often generated code took it (kind 0 / 1 slow memory, 2 a failed guard, 5 a budget exit)
    bool fu_noguard = false;  // measurement only: IR units without guards (run marker funitnoguard; exact only where none fires)
    std::vector<uint32_t> fu_guard_keep;  // with fu_noguard: guards at these eips stay (run key funitguardkeep)
    bool fu_opt = true;  // step 6a: funit::optimize on IR units (OLIVE_FUNIT_NOOPT=1, run marker funitnoopt: off)
    int fu_async = 0;  // step 5b: 0 units built in compile (core 1); 1 by the worker thread (OLIVE_FUNIT_ASYNC=1, run marker
                       // funitasync); 2 queued, built on core 1 at the safe point (deterministic A/B; OLIVE_FUNIT_ASYNC=2)
    unsigned fu_worker_core = 2;   // the worker thread's core (the frontend sets it)
    class UnitWorker *fu_worker_ = nullptr;
    void fu_poll();                // the dispatcher's safe point: finished units become hot entries
    void fu_request_wait(Cpu &c, uint32_t eip);  // tests: request the unit at eip, wait for it, then as fu_poll
    bool fu_inline = false;  // A/B: IR stubs write state back inline (before step 5a): run marker funitinline, OLIVE_FUNIT_INLINE
    const uint32_t *deopt_ = nullptr;  // funit step 5a: the shared deopt routine (r12 = Block::DeoptSite *)
    bool fu_count = false;
    uint32_t fu_ir_insns = 0;  // wraps; readers take differences
    uint32_t fu_ir_reported = 0;  // fu_ir_insns at the last report_unit_counts
    // fu_count: lines JITIRC (IR instructions, out-of-line sites taken) and JITGUARD (guard executions / fires by
    // GuardKind << 8 | condition op) since the last call; the counters restart (jit_report.cpp)
    void report_unit_counts(void (*log)(const char *));
    struct FuSite { uint32_t eip; uint8_t kind; uint32_t n; uint16_t op; };  // op: a guard's IR op (kinds 2 / 6)
    std::deque<FuSite> fu_sites;  // stable addresses: generated code increments n
    bool fu_log = false;    // debugging: log every IR unit compiled (run marker funitlog)
    std::vector<std::pair<uint32_t, uint32_t>> t1dump;  // debugging: tier-1 blocks compiled at eips in these [lo, hi) logged ([t1blk] / [t1map] / [t1hex]; run key t1dump=lo-hi,...)
    std::vector<uint32_t> fu_dump;  // debugging: the IR units at these entries logged (IR + code; env OLIVE_FUNIT_DUMP, run key funitdump; comma lists)
    // debugging: record each block's word purposes (ppc_asm.h Purp, Block::purp) with the code dumps, or always
    // (purp_rec: tests); off in release builds
    bool purp_rec = false;
#if defined(OLIVE_RELEASE) && OLIVE_RELEASE
    bool purp_on() const { return false; }
#else
    bool purp_on() const { return purp_rec || !t1dump.empty() || !fu_dump.empty(); }
#endif
    unsigned funit_hot = 64;                   // funit: entries of a function's tier-1 block before it becomes a unit (env OLIVE_FUNIT_HOT)
    bool native_on = true;         // native routines (recognized guest routines run as host code; marker nonative)
    bool native_check = false;     // diagnostics (marker nativecheck): each native's first calls compared with the interpreter
    uint32_t native_check_calls = 0;  // with native_check: how many first calls (0: each native's own check_calls)
    static constexpr uint32_t fast_mask = 16383;  // E1: the direct lookup table's index mask
    // I5 isolation harness (frontend marker blockbench): blocks at these entries are compiled with a call at their
    // entry that hands the guest state to bench_cap (registers synced, x87 current); empty = no hooks
    std::vector<uint32_t> bench_targets;
    bool (*bench_cap)(Cpu &c, uint32_t eip) = nullptr;  // true: leave run() at this block's entry (nothing of it run)
    bool bench_timing = false;  // harness: time only the generated code (enter() in run), not the dispatcher or the exit sync
    uint64_t bench_ticks = 0;   // time base ticks inside enter() while bench_timing
    // native routines and API skips (native_api.h; the tables come from the running title's profile, src/titles/title.h)
    void install_natives(const NativeDesc *d, size_t n);
    void install_api_skips(const ApiSkipDesc *d, size_t n, unsigned default_bits);  // api_skip = default_bits
    void native_switch(const std::string &name_or_group, bool on);  // markers: a native or group on / off (native_api.h)
    size_t native_count() const { return natives_.size(); }
    const NativeDesc &native_desc(int idx) const;
    const std::vector<ApiSkipDesc> &api_skip_table() const { return api_skips_; }
    uint32_t *api_shadow(size_t i) { return api_shadow_[i].data(); }
    // an enabled INPUTS_SAME skip's clear site or memo return site is at eip: tier 1 compiles its check there, so tier 2
    // leaves that address to tier 1 (no IR unit entry, no block inside a unit, no return-site alias)
    bool api_site_at(uint32_t eip) const
    {
        for (const ApiSkipDesc &x : api_skips_) {
            if (!(api_skip & x.bit) || !x.extra) continue;
            if (x.extra->ret_site == eip) return true;
            for (uint32_t k = 0; k < x.extra->clear_n; k++)
                if (x.extra->clear_at[k] == eip) return true;
        }
        return false;
    }
    bool native_all = false;  // isolation harness (bench_blocks): every installed native regardless of the switches
    int native_exclude = -1;  // isolation harness: this installed native off
    int native_index(uint32_t eip) const;  // the installed routine for a block at eip (address + bytes), or -1
    bool native_jump_target(uint32_t eip) const;  // an installed native flagged NATIVE_JUMP_TARGET is here (on or off)
    void native_deps(int idx, std::vector<std::pair<uint32_t, uint32_t>> &deps) const;  // code a native depends on (RAM offsets)
    unsigned x87_inline_mask = 15; // inline x87 forms outside runs (env OLIVE_JIT_X87INL: 1 fld m32, 2 m64, 4 reg moves, 8 arith;
                                   // 15 default: console -2 % in both titles' kits, no code churn; 0 for the C path)
    // T3a API skips (native_api.h ApiSkipDesc): the installed entries whose bit is set run; the title profile gives the
    // default (TitleProfile::api_skip_default, with its kit results in the title's profile.cpp), run key apiskip=<bits>
    // overrides
    unsigned api_skip = 0;
    bool count_forms = false;      // per-call statistics (x87 / fallback forms, fast_string refusals): markers forms / sampler
    uint32_t str_refused[5] = {};  // fast_string refusals: size, destination outside RAM, code page, source outside RAM, other
    // slow-path loads / stores by cause (count_forms): rd RAM, rd MMIO, wr RAM, wr code page, wr watched page, wr MMIO
    uint32_t slow_cls[6] = {};
    int page_kind(uint32_t ram_off) const  // 1: JIT code on the page, 2: a write watch only, 0: neither
    {
        const uint32_t p = ram_off >> 12;
        if (p >= trap_.size() || !trap_[p]) return 0;
        return p < page_count_.size() && page_count_[p] ? 1 : 2;
    }
    bool spin_detect = false;      // load / compare loop blocks sample the registers; a repeat ends the slice (spin_hint)
    bool spin_hint = false;        // set by generated code: the thread is busy-waiting (Machine::spin_skip at once)
    uint32_t spin_snap[9] = {}, spin_same = 0;
    unsigned x87_run_min = 3;      // shortest run compiled that way (block runs min(it, 2); tests: 1)
    bool allow_outside_ram = false;  // compile code outside the RAM window too (oracle tests)
    // a second inline window for segment-override (FS/GS) accesses, e.g. the KPCR / TLS in the kernel area. It must
    // never hold JIT-compiled code (stores skip the code-page check). size: a power of two, base aligned to it.
    struct SegWindow { uint8_t *host; uint32_t guest, size; };  // host null: none
    SegWindow seg_window() const { return {seg_host_, seg_guest_, seg_size_}; }
    void set_seg_window(uint8_t *host, uint32_t guest, uint32_t size) { seg_host_ = host; seg_guest_ = guest; seg_size_ = size; }
    // fastmem (olive A): generated code reaches guest RAM through `window` (the same bytes: guest RAM at +0, the HLE
    // pool at +0x0F000000, the rest unmapped). Set before the first run; C helpers keep the heap pointer
    void set_rram(uint8_t *window) { rram_ = window; ctx_.rram = (uint32_t)(uintptr_t)window; }
    // fast kernel calls: when the dispatcher reaches a kernel thunk (base + 4 * ordinal, ud2 + ordinal) it calls fn,
    // with the instructions run so far in this run() (the thunk's ud2 counted, as on the fault path). fn returns 0:
    // not handled (the usual fault exit); 1: handled, continue; 2: handled, leave run() (the thread blocked, yielded,
    // switched or stopped). fn must not run guest code (no nested run())
    typedef int (*KcallFn)(void *ctx, Cpu &c, uint32_t ordinal, uint64_t ran);
    void set_kcall(KcallFn fn, void *ctx, uint32_t base, uint32_t count) { kcall_fn_ = fn, kcall_ctx_ = ctx, kcall_base_ = base, kcall_n_ = count; }
    // H1 window views (instead of exclude_window, fastmem only): the window's virtual view at +0 already maps guest
    // [lo, hi) to RAM [ram_off, + hi - lo) (the remapped XBE image, 128 KB granules), and the physical view (the
    // 0x80000000 mirror) is RAM identity at +0x08000000. Generated code: window offset = (a & 0x0FFFFFFF) with bit 31
    // moved to 0x08000000; the store page table is window-indexed (wview_). Code protection stays off. Before compiling
    bool set_views(uint32_t lo, uint32_t hi, uint32_t ram_off);
    bool views() const { return views_; }
    bool fastmem() const { return rram_ && rram_ != ram_; }
    // the DSI handler (wiiu/olive): the slow path a faulting fast access resumes in, 0 if `pc` is not one (exception
    // context: a lookup only). Valid until a code flush (the code area is only reused after flush_all)
    uint32_t fault_stub(uint32_t pc) const
    {
        auto it = fault_sites_.find(pc);
        return it == fault_sites_.end() ? 0 : it->second;
    }
    size_t fault_sites() const { return fault_sites_.size(); }
    // MMIO site patching: a fastmem site that keeps faulting (a device register, e.g. DirectSound's
    // APU methods: ~600 k DSI faults a 5 s in a Bink intro, ~1.2 us each) becomes a plain branch to its slow stub
    // (the same code the fault resumes in). note_fault: from the DSI handler (exception context: counters and a queue
    // only); the dispatcher patches the queued sites (patch_hot_sites)
    // mirror: the address was in the 0x80000000 RAM mirror, which only a direct site (fm_direct) does not reach
    void note_fault(uint32_t pc, bool mirror = false)
    {
        // >= and back to 0 once queued: a count left by dropped code on the same host address (or a hash neighbour)
        // is then never past the trigger for good (kit hp1, a window-views title unmasked: 777 k faults a 30 s)
        uint16_t &n = fault_count_[(pc >> 2) & (FCOUNT - 1)];
        if (++n < (mirror ? mirror_hot : MMIO_HOT)) return;
        n = 0;
        const uint32_t h = fq_head_;
        if (h - fq_tail_ < FQ) fault_q_[h % FQ] = pc | (mirror ? 1u : 0u), __atomic_store_n(&fq_head_, h + 1, __ATOMIC_RELEASE);
    }
    void patch_hot_sites();
    // marker nomask: fastmem loads and bare stores use the guest address as the window index, unmasked. Exact only where
    // window + 0x80000000 .. 0x8FFFFFFF is unmapped (the app checks it): a mirror or HLE address then faults into the
    // access's slow path, and a load that keeps doing so is compiled masked again (its eip in fm_masked_)
    bool fm_direct = false;
    bool mirror_inline = true;  // marker slowmirror clears it: views' mirror and tier 2's kernel window stores through C
    uint16_t mirror_hot = 4;  // faults of a direct site on mirror addresses before that
    // a direct load that keeps meeting the mirror: its site is patched to its slow path (mirror RAM inline there) and,
    // when mirror_drop, its block / unit is dropped to compile masked. false (marker mirrorkeep, A/B): patched only,
    // masked when it compiles again for another reason (kit d3d1: the drops refilled the code area with window views)
    bool mirror_drop = true;
    // tier 2's slow routine may load RAM through the mirror / any view inline (tier 1's cold_fast conditions)
    bool mirror_ram_inline() const { return mirror_inline && ram_guest_ == 0 && !excl_pages_; }
    bool direct(uint32_t eip) const { return fm_direct && !fm_masked_.count(eip); }
    // tier 2's loads follow fm_direct only while this is set (tier 2's own default: direct_default_t2)
    bool fm_direct_t2 = true;
    bool direct_t2(uint32_t eip) const { return fm_direct_t2 && direct(eip); }
    // the console defaults: unmasked with the mirror's place unmapped. Tier 1 with window
    // views too (kits d3d1 / mk1: t1 +1.8-2.2 % on the windowed title); tier 2 not with views: its early mirror drops refill the code
    // area (mk1 whole run 19.6 vs 21.0, though +24 % after it; a tier-2 audit item). Kit hp1 predates the fixes.
    static bool direct_default(bool mirror_hole, bool views) { (void)views; return mirror_hole; }
    static bool direct_default_t2(bool views) { return !views; }
    size_t masked_again() const { return fm_masked_.size(); }
    // a unit dropped twice for mirror loads is compiled with every load masked: a big unit's paths each meet the mirror
    // on their first run, and one drop and recompile a path filled the code area (kit hp1: 6836 recompiles, a flush)
    bool unit_masked(uint32_t entry) const { auto it = fm_unit_drops_.find(entry); return it != fm_unit_drops_.end() && it->second >= 2; }
    void forget_masked() { fm_masked_.clear(), fm_unit_drops_.clear(); }  // tests: other guest code on the same host addresses (fault counts kept)
    void forget_faults() { fm_unit_drops_.clear(), fm_masked_.clear(), patched_eips_.clear(), memset(fault_count_, 0, sizeof fault_count_); }  // tests: every access starts bare again
    bool profile = false;            // count block executions (report_hot)
    uint32_t dump_eip = 0;           // write the code of the block at this eip to /tmp/jitdump.bin
    // the most executed blocks: "eip count ninsn ops..." lines
    void report_hot(void (*log)(const char *), int n);
    // N0: every executed block with its start in [lo, hi): "BLKS eip:executions:instructions" lines, 6 a line
    void report_blocks(uint32_t lo, uint32_t hi, void (*log)(const char *));
    // C1 (cache study): the compiled code a stretch of guest time runs (profile mode: block executions).
    // footprint_mark() snapshots every block's executions; footprint_since() counts the blocks that ran since then,
    // their code bytes (all and those above 10 / 100 executions) and the code cache in use
    void footprint_mark();
    void footprint_since(uint32_t &blocks, uint64_t &bytes, uint64_t &bytes10, uint64_t &bytes100, uint64_t &cache_bytes, uint64_t &exec_sum) const;
    // sampler (olive): is a host address inside the generated code
    bool in_code(uintptr_t a) const { return code_.base && a - (uintptr_t)code_.base < code_.size; }
    // where in the code area: 1 a live block (eip set), 2 a block no longer valid, 3 the enter / exit trampoline,
    // 4 none of these (0: not in the code area)
    int code_kind(uintptr_t a, uint32_t &eip) const;
    int code_op(uintptr_t a, uint32_t &eip, uint16_t &op) const;  // sampler: which guest opcode (pc_map)
    int code_part(uintptr_t a, uint32_t &eip) const;  // sampler: 0 not a live block, 1 tier 1, 2 an IR unit's body, 3 its stubs
    // sampler (3.1 per-word split): the live block at `a` as its dump names it (an alias's code counts in its unit) and the
    // word offset from that block's code; selected: the block is in the t1dump ranges / the funitdump list
    bool code_word(uintptr_t a, uint32_t &eip, uint32_t &w, bool &ir, bool &selected) const;
    uint32_t unit_end(uint32_t entry) const;          // sampler: a live IR unit's guest end (0: none)
    bool code_poll(uintptr_t a) const;    // I10: the address is in a live busy-wait (poll) block
    // I3: a live block's executions (profile mode), guest instructions and code words, by its entry address
    bool block_info(uint32_t eip, uint32_t &execs, uint32_t &ninsn, uint32_t &words) const;
    const uint32_t *block_code(uint32_t eip) const;  // I5 harness: a live block's code (nullptr if none)
    // B spike harness (function mode): the compiled code area in use, and a native routine's host code address
    void code_area(const uint8_t *&base, uint32_t &used) const { base = code_.base, used = code_.used; }
    void ctx_area(const void *&p, uint32_t &n) const { p = &ctx_, n = sizeof ctx_; }
    bool bench_compile(Cpu &c) { return (lookup(c.eip) ? true : compile(c, c.eip) != nullptr); }  // compile, run nothing
    const void *native_fn(int idx) const;
    bool pc_map = false;  // record each block's per-instruction code offsets (sampler cycle breakdown)

    struct Block;
    void dump_block(const char *tag, const Block *b);  // debugging: a block's code words and word -> guest map as log lines
    void report_x87(const std::vector<Block *> &v, void (*log)(const char *));  // X87RUNS / X87END / X87OUT (report_hot)

    // shared with generated code (offsets are baked into it)
    struct Ctx {
        uint32_t budget;        // instructions left
        uint32_t last_exit;     // static exit slot taken (to link), 0 if none
        uint32_t invalidated;   // set when a write dropped blocks during a helper call
        uint32_t spin_ctr;      // spin_detect: passes left before the next register sample
        Jit *jit;
        uint32_t rram;          // RRAM at entry: guest RAM's host base (the heap buffer, or the fastmem window)
        uint32_t rpages;        // RPAGES at entry: the store page table (wide_, or wview_ with window views)
        uint32_t scratch[8];    // generated-code temporaries (SSE operands and results)
        alignas(8) double x87[13];  // x87 runs: [0] inexact sum, [1] [2] last rounded value and error, [3 + r] slot r, [11] temp,
                                    // [12] the last memory operand's address (fdp; T4 belongs to integer code in a run),
                                    // and at +100 the condition bits of the run's last compare (C3 C2 C0)
        uint32_t hot;           // funit: a tier-1 block at a function entry that reached its entry count (Block *), 0 if none
        uint32_t spill[512];    // funit IR units (funit/backend.cpp): spilled values
        uint32_t save[32];      // and volatile registers around calls ([0]: cr, [31]: the x87 slots' base T0)
        alignas(8) double fspill[128];  // F64 values: spilled
        double fsave[14];              // volatile FPRs around calls
        double ftmp;                   // conversions
        uint32_t dsave[32];            // the deopt routine: GPRs by number
        alignas(8) double dfsave[32];  // and FPRs by number
    };

private:
    std::vector<NativeDesc> natives_;
    std::vector<uint8_t> native_ok_;  // per installed native: enabled by the defaults and the switches
    std::vector<std::string> native_on_, native_off_;
    std::vector<ApiSkipDesc> api_skips_;
    std::vector<std::vector<uint32_t>> api_shadow_;  // INPUTS_SAME: per entry [0] = valid, then the inputs' words as in RAM
    void native_update();
    Memory *mem_ = nullptr;
    uint8_t *ram_ = nullptr;
    static constexpr unsigned FCOUNT = 4096, FQ = 256, MMIO_HOT = 32;
    uint16_t fault_count_[FCOUNT] = {};  // by site address (collisions only move the threshold)
    uint32_t fault_q_[FQ] = {};
    uint32_t fq_head_ = 0, fq_tail_ = 0;
    KcallFn kcall_fn_ = nullptr;
    void *kcall_ctx_ = nullptr;
    uint32_t kcall_base_ = 0, kcall_n_ = 0;
    uint8_t *rram_ = nullptr;  // what RRAM holds in generated code: ram_, or the fastmem window (set_rram)
    std::unordered_map<uint32_t, uint32_t> fault_sites_;  // fastmem: fast access -> its slow path
    // b: the tier-1 block to compile again; unit: else the IR unit's entry (dropped, built again masked: as tier 1)
    struct DirectSite { uint32_t eip; Block *b; uint32_t unit; };
    std::unordered_map<uint32_t, DirectSite> direct_sites_;  // unmasked loads (fm_direct), by the access's address
    std::unordered_map<uint32_t, uint8_t> fm_unit_drops_;  // unit entries: drops for mirror loads (unit_masked)
    std::unordered_set<uint32_t> fm_masked_;  // guest eips whose loads met the mirror: masked from then on
    uint32_t ram_guest_ = 0, ram_size_ = 0;
    uint8_t *seg_host_ = nullptr;
    uint32_t seg_guest_ = 0, seg_size_ = 0;
    CodeArea code_;
    Ctx ctx_{};
    uint32_t *enter_ = nullptr, *exit_ = nullptr;  // trampoline
    uint32_t excl_lo_ = 0, excl_pages_ = 0;         // exclude_window
    bool excl_redirect_ = false;
    uint32_t excl_delta_ = 0;
    uint32_t tramp_end_ = 0;                        // its end (code area offset)
    std::unordered_map<uint32_t, Block *> blocks_;
    std::unordered_map<uint32_t, uint8_t> jcc_pred_;  // H1: a probed jcc's direction: 1 follow taken, 2 the fall-through, 3 neither
    uint64_t fu_tot_[6] = {};  // funit 3a (jitprof): counts of blocks a flush deleted: unit bb execs, insns, words, flag words; tier-1 insns, at entries
    void fu_account(const Block *b, uint64_t *t) const;
    std::unordered_map<uint32_t, Block *> fu_excluded_;  // funit: a unit's basic block that had not run -> the unit
    std::unordered_set<uint32_t> compiled_once_;  // every eip ever compiled (stats.recompiles)
    // the direct lookup table (dispatcher and inline indirect exits): index (eip ^ eip >> 12) & fast_mask (E1: 16384
    // entries; the old 4096 missed 45 % of a game's dispatcher lookups on collisions); item 7: 2-way, slots ix and ix ^ 1
    Block *fast_[16384] = {};
    uint32_t fast_ix(uint32_t eip) const { return (eip ^ (eip >> 12)) & fast_mask; }
    void fast_put(Block *b);  // item 7: insert into the 2-way pair (jit.cpp)
    std::vector<uint8_t> page_count_;            // blocks per RAM page
    std::vector<uint8_t> watch_;                 // armed write watches per page
    std::vector<uint32_t> gen_;                  // write generations per page (watched writes, bumps)
    std::vector<uint8_t> trap_;                  // what stores check (Memory::code_pages): blocks or a watch
    std::vector<uint8_t> wide_;                  // what generated stores check (RPAGES): trap_, or trap_ by granule
    // H1 window views: wide_ by window page (64 K pages of 4 KB): the virtual view (pages < 16 K, the image's pages
    // through the remap) and the physical view (+0x8000 pages); RPAGES points here when views_
    bool views_ = false;
    uint32_t view_lo_ = 0, view_hi_ = 0, view_ram_ = 0;  // pages: virtual [lo, hi) is RAM [ram, ...)
    std::vector<uint8_t> wview_;
    void wput(uint32_t q, uint8_t v)
    {
        wide_[q] = v;
        if (!views_) return;
        wview_[0x8000 + q] = v;  // physical view
        if (q < view_lo_ || q >= view_hi_) wview_[q] = v;  // virtual view, identity
        if (q >= view_ram_ && q - view_ram_ < view_hi_ - view_lo_) wview_[view_lo_ + q - view_ram_] = v;  // the image
    }
    std::vector<uint8_t> gcount_;                // W5: trapped pages per 128 KB granule (code protection)
    ProtectFn protect_fn_ = nullptr;             // W5: granule permission changes (nullptr: protection off)
    void *protect_ctx_ = nullptr;
    std::unordered_set<uint32_t> patched_eips_;  // W5: guest instructions whose bare store faulted once (kept over flushes)
    mutable uint32_t watch_lock_ = 0;
    void wlock() const { while (__atomic_exchange_n(&watch_lock_, 1u, __ATOMIC_ACQUIRE)) {} }
    void wunlock() const { __atomic_store_n(&watch_lock_, 0u, __ATOMIC_RELEASE); }
    void put_trap(uint32_t p, bool v)  // under watch_lock_
    {
        const bool old = trap_[p] != 0;
        trap_[p] = v;
        wput(p, v);
        if (!protect_fn_ || old == v) return;
        const uint32_t g = p >> 5;
        if (v ? gcount_[g]++ == 0 : --gcount_[g] == 0)  // the granule's first trapped page came / its last went
            protect_fn_(protect_ctx_, g << 17, v), stats.protect_changes++;
    }
    void retrap(uint32_t p) { wlock(); put_trap(p, page_count_[p] || watch_[p]); wunlock(); }
    void trap_on(uint32_t p) { wlock(); put_trap(p, true); wunlock(); }
    std::vector<std::vector<Block *>> page_blocks_;
    std::vector<Block *> all_;
    std::vector<std::pair<Block *, uint32_t>> foot_;  // footprint_mark: (block, executions)

    // the tier seam (tier.h): run looks blocks up; compile has a tier build one, then tracks and maps it
    uint8_t lk_kind_ = 0;  // the last lookup(): 0 direct table, 1 hash map, 2 none
    Block *lookup(uint32_t eip);
    Block *compile(Cpu &c, uint32_t eip);
    void link(uint32_t *slot, Block *to);
    void drop(Block *b);
    void emit_trampoline();
    static void on_code_write(void *ctx, uint32_t off, uint32_t len);
    friend struct Compiler;
    friend struct Tier1;
    friend struct Tier2;

public:
    void funit_report(void (*log)(const char *)) const;  // funit 3a (jitprof): boundary costs inside units (jit_report.cpp)
};

}  // namespace jit
}  // namespace x86
