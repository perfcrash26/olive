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
constexpr size_t MAX_NATIVES = 32;  // natives installed at most (stats slots)
struct Stats {
    uint64_t kcalls_fast = 0;  // kernel calls handled in the dispatcher (set_kcall)
    uint64_t lk_fast = 0, lk_map = 0, lk_none = 0;  // E1: lookup() by the direct table, by the hash map, not compiled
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
    // compiled block sizes: < 256 B, < 1 KB, < 4 KB, < 16 KB, larger: blocks and bytes
    uint64_t size_n[5] = {}, size_bytes[5] = {};
    uint64_t op_words[0x200] = {}, op_n[0x200] = {};  // block body words emitted per x86 opcode (decoder op), count
    uint64_t x87_fb[0x800] = {};  // x87 instructions the fast helper left to the interpreter, by form (h_x87)
    uint32_t x87_calls[0x800] = {};  // every x87 instruction through h_x87 (outside compiled runs), same key (checklist C2)
    uint64_t fallback_ops[0x200] = {};  // executed interpreter fallbacks per opcode (profiling)
    uint64_t native_calls = 0, native_refused = 0;  // native routines run / refused by their guards
    uint64_t false_traps = 0;  // W5 trapgranule: slow stores on a page whose 128 KB granule traps but the page does not
    uint64_t protect_changes = 0, store_patches = 0;  // W5: granule permission changes, bare store sites patched
    uint64_t mmio_patches = 0;  // fastmem sites that kept faulting (MMIO), patched into a branch to their slow stub
    uint64_t native_by[MAX_NATIVES] = {}, native_ref_by[MAX_NATIVES] = {};  // per installed routine (Jit::native_desc order)
    uint32_t api_skips[API_SKIP_SLOTS] = {}, api_calls[API_SKIP_SLOTS] = {};  // T3a: skipped / all calls per apiskip bit position (Jit::api_skip)
    uint32_t fallback_forms[0x200 * 16] = {};  // the same by form: op * 16 + reg * 2 + (memory operand)
    // E0 (marker fbtime): x87 instructions in the interpreter fallback (h_interp) and the C x87 helper (h_x87), by
    // form (as x87_fb): calls, time base ticks in all, ticks in the interpreter's exec() alone
    uint32_t fbx_n[0x800] = {}, hx_n[0x800] = {};
    uint64_t fbx_all[0x800] = {}, fbx_exec[0x800] = {}, hx_all[0x800] = {};
    // E0b (fbtime): every h_interp call (any opcode) and h_x87 call by guest address (open addressing, 512 slots; a
    // full table drops new addresses): which sites are hot, and whether they sit in loops
    struct FbEip { uint32_t eip; uint16_t op; uint8_t helper; uint32_t n; uint64_t ticks; };
    FbEip fb_eip[512] = {};
    uint64_t fb_str_bytes = 0, fb_str_calls = 0;  // B data (fbtime): string-helper bytes and calls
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
        excl_redirect_ = ram_off != 0xFFFFFFFFu && !((lo | ram_off) & 0xFFFF) && ram_guest_ == 0 && !getenv("OLIVE_JIT_NOREDIRECT");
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
    // W5 measurement (marker trapgranule): generated stores check whole 128 KB granules (any page in it with code or a
    // watch traps all 32), as write protection at the OS's 128 KB granularity would fault; C code keeps the per-page
    // table. The extra slow stores land in h_write (stats.false_traps). Behaviour-neutral: those stores only take the
    // slow path
    void set_trap_granule(bool on);
    bool false_trap(uint32_t ram_off) const { const uint32_t p = ram_off >> 12; return p < trap_.size() && wide_[p] && !trap_[p]; }
    void trap_counts(uint32_t &pages, uint32_t &granules) const;  // trapped 4 KB pages, granules holding one
    // W5 (O9 S2) code protection: every 128 KB granule of the fastmem window with a trapped page (JIT code or a write
    // watch) is mapped read-only through `fn` (the platform), so fastmem stores go bare (no page check): a store into
    // a read-only granule faults; a bare site's fault patches it to a checked copy (once; its eip is remembered across
    // recompiles) and resumes in its slow path. Set before the guest runs, with fastmem on (marker nocodeprotect: off)
    using ProtectFn = void (*)(void *ctx, uint32_t ram_off, bool read_only);
    bool set_code_protect(ProtectFn fn, void *ctx);  // false: not used (the JIT emits no fastmem stores, e.g. Halo's window)
    void code_protect_off();  // granules back to read / write, every block dropped (they hold bare stores)
    bool code_protect() const { return protect_fn_ != nullptr; }
    bool store_patched(uint32_t eip) const { return patched_eips_.count(eip) != 0; }
    void patch_store_site(uint32_t *site, const uint32_t *checked, uint32_t eip);
    // trapgranule detail: false traps per granule, the distinct store sites (helper return addresses) that took one
    std::vector<uint32_t> ft_gran;
    std::unordered_set<uint32_t> ft_sites;
    void note_false_trap(uint32_t ram_off, uint32_t site)
    {
        stats.false_traps++;
        if ((ram_off >> 17) < ft_gran.size()) ft_gran[ram_off >> 17]++;
        ft_sites.insert(site);
    }
    void granule_info(uint32_t g, uint32_t &code, uint32_t &watch) const  // pages with blocks / with a watch
    {
        code = watch = 0;
        for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) code += page_count_[q] != 0, watch += watch_[q] != 0;
    }
    void flush_all();
    // rep movs / stos straight on host memory when source and destination are plain RAM (h_string)
    bool fast_string(Cpu &c, bool movs, unsigned size, uint32_t n, bool down = false);  // down: EDI / ESI at the low end
    bool block_info(uint32_t eip, uint32_t &ninsn, uint32_t &end);  // tests / tools: a compiled block's x86 size
    Stats stats;
    uint32_t code_area_size() const;  // bytes of generated code the area holds before a flush
    unsigned block_align = 64;      // each block's code starts on this boundary (QEMU aligns TBs to the i-cache line); kit HF1 (32 vs 4): MvC2 -2.7 %, Halo -1.5 %; kit K1 (64 vs 32): -1.2 % / -0.6 % (marker noalignblocks: 4, run key blockalign)
    unsigned max_block_insns = 64;  // 1: every instruction is its own block (oracle tests)
    bool overrun = false;  // a slice may end up to a block past its budget (false: interpreter steps to the end; tests)
    bool x87_runs = true;          // consecutive x87 instructions with the stack in host FPRs (x87_run in jit.cpp)
    bool x87_inline_run = true;    // run entry / commit emitted inline (else the C helpers x87_run_enter / x87_run_commit: marker nox87inlinerun)
    bool x87_lean = true;          // block runs: guards / PE / C1 / address checks proved or cheapened (marker nox87lean,
                                   // env OLIVE_JIT_X87LEAN=0)
    bool x87_fdp_drop = false;     // E1 MEASUREMENT ONLY (marker x87fdpdrop): block runs skip the per-access fdp store (fdp then wrong at
                                   // commit / bail: not exact; prices the IR4 idea 3 rebuild before it is built)
    bool x87_noerr = false;        // MEASUREMENT ONLY (marker x87noerr): lean runs skip the rounding-error terms of add / sub /
                                   // mul (6 / 2 FP instructions + the PE sum): PE and C1 wrong; prices cheaper exact-x87 schemes
    bool x87_live = false;         // IR4 slice 1a: runs leave the values they wrote as doubles in the context (a live copy by
                                   // physical register, Cpu.fpu.st stale there) and the next run reads them back; everything
                                   // else syncs first (off by default: marker x87live, env OLIVE_JIT_X87LIVE=1)
    bool x87_check = false;        // debug: runs also write F80 values, and every sync compares (env OLIVE_JIT_X87CHECK=1)
    bool x87flow = false;          // H-A data (marker x87flow): run start / commit sites counted, edges between them (x87_flow.h)
    bool x87_ceil = false;         // H-A ceiling, TIMING ONLY, not exact (marker x87ceil): a run commit followed by no Cpu.fpu reader
                                   // up to a static block exit keeps only its doubles (live copy area), TOP and tags; the next
                                   // run's entry takes them without checks or F80 decode (frames wrong)
    // the context area of the live copy and the sync (C readers of Cpu.fpu.st call it; generated readers too)
    double *x87_area() { return ctx_.x87; }
    void x87_sync(Cpu &c);
    bool cond_inline = true;       // jcc / setcc / cmov evaluate 16-bit records and PF (jp / jnp) inline, not through h_cond
                                   // (marker nocondinline, env OLIVE_JIT_CONDINLINE=0)
    bool store_flags = true;       // plain stores keep a pending flag record in registers (marker nostoreflag, env
                                   // OLIVE_JIT_STOREFLAG=0)
    bool inval_move = true;        // a store's code-overwrite exit from its slow path, not a branch after it (marker
                                   // noinvalmove, env OLIVE_JIT_INVALMOVE=0)
    bool x87_lean_fm = true;       // lean runs reach memory through fastmem when it is on (marker nox87leanfm, env
                                   // OLIVE_JIT_X87LEANFM=0: the shared range checks instead)
    bool x87_cover = true;         // block runs also hold compares + FNSTSW AX and FILD / FIST(P) (marker nox87cover, env
                                   // OLIVE_JIT_X87COVER=0)
    bool x87_div = true;           // B4: x87 runs (block runs too) hold fdiv / fdivr (m32, m64, st(i), the p forms) and fsqrt, exact
                                   // (marker nox87div, env OLIVE_JIT_X87DIV=0)
    bool x87_block = true;         // x87 runs span integer instructions, the stack in callee-saved FPRs (comp_x87_block.cpp;
                                   // marker nox87block, env OLIVE_JIT_X87BLOCK=0: off = the plain runs)
    // H1: superblocks continue through the jcc of the x87 compare idiom (fnstsw ax; test ah, imm8 or sahf; jcc) in the
    // direction it takes (probed: the block's first cmp_probe_n executions count both ways, then it is recompiled to
    // follow a direction taken >= 7/8 of the time, the other one a side exit that commits the x87 run), and block runs
    // continue through followed jumps and those jccs (marker nocmpfollow, env OLIVE_JIT_CMPFOLLOW=0)
    bool cmp_follow = true;
    unsigned cmp_follow_mode = 1;  // tests (env OLIVE_JIT_CMPFOLLOW): 1 probe, 2 always follow taken, 3 always the fall-through
    bool follow_all = false;       // tests (env OLIVE_JIT_FOLLOWALL=1): every jcc, not only the idiom's
    unsigned cmp_probe_n = 32;     // probed executions before the direction is decided (env OLIVE_JIT_CMPPROBE)
    uint32_t repredict_ = 0;       // written by generated code: the probing block whose count is complete
    bool cond_from_record = true;  // jcc / setcc on flags from an earlier block: cmp / test records inline (else h_cond)
    bool string_df1 = true;        // single movs / stos with DF set through the fast path (else the interpreter)
    bool short_string = true;      // S1: rep movs / stos of 1..256 bytes inline (marker noshortstr: always h_string)
    bool push_rm = true;           // push r/m32 compiled (else the interpreter)
    bool cold_inline = true;       // slow paths try mirror RAM and the HLE window inline before the C helper (nocoldinline)
    bool native_on = true;         // native routines (recognized guest routines run as host code; marker nonative)
    bool native_check = false;     // diagnostics (marker nativecheck): each native's first calls compared with the interpreter
    uint32_t fast_mask = 16383;    // E1: the direct lookup table's index mask (marker nolookup2: 4095); set before the guest runs
    // I5 isolation harness (frontend marker blockbench): blocks at these entries are compiled with a call at their
    // entry that hands the guest state to bench_cap (registers synced, x87 current); empty = no hooks
    std::vector<uint32_t> bench_targets;
    bool (*bench_cap)(Cpu &c, uint32_t eip) = nullptr;  // true: leave run() at this block's entry (nothing of it run)
    bool bench_timing = false;  // harness: time only the generated code (enter() in run), not the dispatcher or the exit sync
    uint64_t bench_ticks = 0;   // time base ticks inside enter() while bench_timing
    bool mmx_jit = true;           // MMX integer forms compiled (Compiler::mmx_ext: Bink video; marker nommxjit: the interpreter)
    // native routines and API skips (native_api.h; the tables come from the running title's profile, src/hle/titles.h)
    NativeEnv nenv;  // what the native bodies read (dcbz, prefetch, the Bink hooks)
    void install_natives(const NativeDesc *d, size_t n);
    void install_api_skips(const ApiSkipDesc *d, size_t n, unsigned default_bits);  // api_skip = default_bits
    void native_switch(const std::string &name_or_group, bool on);  // markers: a native or group on / off (native_api.h)
    size_t native_count() const { return natives_.size(); }
    const NativeDesc &native_desc(int idx) const;
    const std::vector<ApiSkipDesc> &api_skip_table() const { return api_skips_; }
    uint32_t *api_shadow(size_t i) { return api_shadow_[i].data(); }
    bool native_all = false;  // isolation harness (bench_blocks): every installed native regardless of the switches
    int native_exclude = -1;  // isolation harness: this installed native off
    int native_index(uint32_t eip) const;  // the installed routine for a block at eip (address + bytes), or -1
    void native_deps(int idx, std::vector<std::pair<uint32_t, uint32_t>> &deps) const;  // code a native depends on (RAM offsets)
    unsigned x87_inline_mask = 15; // inline x87 forms outside runs (run key x87inl: 1 fld m32, 2 m64, 4 reg moves, 8 arith;
                                   // 15 default: console -2 % in MvC2 and Halo, no code churn; x87inl=0 for the C path)
    // T3a API skips (native_api.h ApiSkipDesc): the installed entries whose bit is set run; the title profile gives the
    // default (MvC2: 4 | 256, SetVertexShader repeats, kit AS1 -6.8 %, and 0x287ee0 repeats, kit t287k -6.1 %; display
    // hashes identical), run key apiskip=<bits> overrides
    unsigned api_skip = 0;
    bool byte_unary = true;        // E1: not / neg r/m8 compiled (marker nobyteunary: the interpreter, as before)
    bool mmx_store_helper = true;  // E1: MMX 8-byte stores off the fast path through h_store64, not the interpreter (marker nommxstore)
    bool fb_time = false;          // E0 (marker fbtime): time the x87 forms in h_interp / h_x87 (stats.fbx_*, hx_*) and every
                                   // fallback by guest address (stats.fb_eip)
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
    unsigned x87_run_min = 3;      // shortest run compiled that way (tests: 1)
    bool allow_outside_ram = false;  // compile code outside the RAM window too (oracle tests)
    // a second inline window for segment-override (FS/GS) accesses, e.g. the KPCR / TLS in the kernel area. It must
    // never hold JIT-compiled code (stores skip the code-page check). size: a power of two, base aligned to it.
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
    // MMIO site patching (marker nommiopatch): a fastmem site that keeps faulting (a device register, e.g. DirectSound's
    // APU methods: ~600 k DSI faults a 5 s in Halo's Bink intro, ~1.2 us each) becomes a plain branch to its slow stub
    // (the same code the fault resumes in). note_fault: from the DSI handler (exception context: counters and a queue
    // only); the dispatcher patches the queued sites (patch_hot_sites)
    bool mmio_patch = true;
    bool cf_runtime = true;  // marker nocfruntime: CF of an unknown-kind record (block starts) via the materializer
    bool mul_flags = true;  // marker nomulflags: mul / imul materialize the previous flags before writing CF / OF
    bool div64 = true;  // marker nodiv64: div / idiv with a 64-bit dividend through the interpreter instead of h_div64
    void note_fault(uint32_t pc)
    {
        if (!mmio_patch) return;
        uint16_t &n = fault_count_[(pc >> 2) & (FCOUNT - 1)];
        if (++n != MMIO_HOT) return;
        const uint32_t h = fq_head_;
        if (h - fq_tail_ < FQ) fault_q_[h % FQ] = pc, __atomic_store_n(&fq_head_, h + 1, __ATOMIC_RELEASE);
    }
    void patch_hot_sites();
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
    // sampler (olive): is a host address inside the generated code, and the guest eip of the live block whose code
    // holds it (0: none, e.g. the trampoline or a block dropped since)
    bool in_code(uintptr_t a) const { return code_.base && a - (uintptr_t)code_.base < code_.size; }
    uint32_t guest_at(uintptr_t a) const;
    // where in the code area: 1 a live block (eip set), 2 a block no longer valid, 3 the enter / exit trampoline,
    // 4 none of these (0: not in the code area)
    int code_kind(uintptr_t a, uint32_t &eip) const;
    int code_op(uintptr_t a, uint32_t &eip, uint16_t &op) const;  // sampler: which guest opcode (pc_map)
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
        alignas(8) double x87[24];  // [22]: x87ceil's flag (a ceiling commit left its values in the live copy area); [13 + p] / [21]: the x87 live copy (x87_live), see X87_LIVE below;  // x87 runs: [0] inexact sum, [1] [2] last rounded value and error, [3 + r] slot r, [11] temp,
                                    // [12] block runs: the last memory operand's address (fdp; T4 belongs to integer code there),
                                    // and at +100 the condition bits of the run's last compare (C3 C2 C0)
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
    uint32_t ram_guest_ = 0, ram_size_ = 0;
    uint8_t *seg_host_ = nullptr;
    uint32_t seg_guest_ = 0, seg_size_ = 0;
    CodeArea code_;
    Ctx ctx_{};
    uint32_t *enter_ = nullptr, *exit_ = nullptr;  // trampoline
    // x87flow (x87_flow.h): shared routines after the trampoline, reached with bl (generated code keeps nothing in LR):
    // [0] run start, [1] commit (r12 = the site's counters), [2] mark a dynamic edge. Uses r0 / r11 / r12, cr0
    uint32_t *x87f_stub_[3] = {};
    uint32_t excl_lo_ = 0, excl_pages_ = 0;         // exclude_window
    bool excl_redirect_ = false;
    uint32_t excl_delta_ = 0;
    uint32_t tramp_end_ = 0;                        // its end (code area offset)
    std::unordered_map<uint32_t, Block *> blocks_;
    std::unordered_map<uint32_t, uint8_t> jcc_pred_;  // H1: a probed jcc's direction: 1 follow taken, 2 the fall-through, 3 neither
    std::unordered_set<uint32_t> compiled_once_;  // every eip ever compiled (stats.recompiles)
    // the direct lookup table (dispatcher and inline indirect exits): index (eip ^ eip >> 12) & fast_mask (E1: 16384
    // entries; marker nolookup2: the old 4096, 45 % of MvC2's dispatcher lookups missed it on collisions)
    Block *fast_[16384] = {};
    uint32_t fast_ix(uint32_t eip) const { return (eip ^ (eip >> 12)) & fast_mask; }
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
    std::vector<uint8_t> gcount_;                // trapgranule: trapped pages per 128 KB granule
    bool trap_granule_ = false;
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
        if (!trap_granule_) wput(p, v);
        if ((!trap_granule_ && !protect_fn_) || old == v) return;
        const uint32_t g = p >> 5;
        if (v ? gcount_[g]++ == 0 : --gcount_[g] == 0) {  // the granule's first trapped page came / its last went
            if (trap_granule_)
                for (uint32_t q = g << 5; q < trap_.size() && q < (g + 1) << 5; q++) wput(q, v);
            if (protect_fn_) protect_fn_(protect_ctx_, g << 17, v), stats.protect_changes++;
        }
    }
    void retrap(uint32_t p) { wlock(); put_trap(p, page_count_[p] || watch_[p]); wunlock(); }
    void trap_on(uint32_t p) { wlock(); put_trap(p, true); wunlock(); }
    std::vector<std::vector<Block *>> page_blocks_;
    std::vector<Block *> all_;
    std::vector<std::pair<Block *, uint32_t>> foot_;  // footprint_mark: (block, executions)

    Block *lookup(uint32_t eip);
    Block *compile(Cpu &c, uint32_t eip);
    void link(uint32_t *slot, Block *to);
    void drop(Block *b);
    void emit_trampoline();
    static void on_code_write(void *ctx, uint32_t off, uint32_t len);
    friend struct Compiler;
};

}  // namespace jit
}  // namespace x86
