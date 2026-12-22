// Native routines and API skips, the JIT's side (native_api.h): the installed tables, the switches, the dispatch
// from generated code (h_native), the self-check against the interpreter (marker nativecheck). The routines and the
// title tables: src/hle.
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
#include "jit/helpers.h"
#include "jit/jit.h"
#include "jit/jit_prof.h"
#include "jit/x86_facts.h"
#include "jit/x87/fast.h"
#include "common/ledger.h"
#include <cstdarg>
#include <cstdio>
#include <cstring>

namespace x86 {
namespace jit {

int native_page_kind(uint32_t ram_off) { return g_h.jit->page_kind(ram_off); }
void native_invalidate(uint32_t ram_off, uint32_t len) { g_h.jit->invalidate(ram_off, len); }
void native_spin_hint() { if (g_h.jit) g_h.jit->spin_hint = true; }

void Jit::install_natives(const NativeDesc *d, size_t n)
{
    natives_.assign(d, d + std::min<size_t>(n, MAX_NATIVES));
    native_update();
}
void Jit::install_api_skips(const ApiSkipDesc *d, size_t n, unsigned default_bits)
{
    api_skips_.assign(d, d + n);
    api_shadow_.assign(n, {});
    for (size_t i = 0; i < n; i++) {
        uint32_t words = 0;
        for (uint32_t k = 0; k < d[i].ranges_n; k++) words += d[i].ranges[k][1] / 4;
        if (d[i].extra) words += d[i].extra->terms_n + 1;  // the derived inputs, the saved argument (memo)
        api_shadow_[i].assign(1 + words, 0);
    }
    api_skip = default_bits;
}
// a switch name matches a native by its name, its group, or a group above it ("title" matches "title.sub")
static bool group_match(const std::string &sw, const NativeDesc &d)
{
    if (sw == d.name || sw == d.group) return true;
    const size_t n = sw.size();
    return !strncmp(d.group, sw.c_str(), n) && d.group[n] == '.';
}
void Jit::native_switch(const std::string &name, bool on)
{
    (on ? native_on_ : native_off_).push_back(name);
    native_update();
}
void Jit::native_update()
{
    native_ok_.assign(natives_.size(), 0);
    for (size_t i = 0; i < natives_.size(); i++) {
        const NativeDesc &d = natives_[i];
        bool ok = !(d.flags & NATIVE_DEFAULT_OFF);
        for (const std::string &s : native_on_)
            if (s == d.name || s == d.group) ok = true;  // on: the exact name or group
        for (const std::string &s : native_off_)
            if (group_match(s, d)) ok = false;  // off: the name, the group or a group above it
        native_ok_[i] = ok;
    }
}
const NativeDesc &Jit::native_desc(int idx) const { return natives_[(size_t)idx]; }

// native self-check (marker nativecheck; Cemu, diagnostics): the first calls of each routine run twice from the same
// state, the native and then the interpreter over the same instructions (the oracle), and every difference in the
// registers, flags, x87 / MMX, XMM, MXCSR and guest RAM is logged; the interpreter's state is kept. Never for speed
// or hash runs. The native runs on a private view of guest RAM (a Memory copy whose RAM regions point into g_snap),
// filled a 4 KB page at a time when translate first hands the page out; the interpreter then runs on the real RAM
// through a second Memory copy whose write log (note_write, before each store) fills the pages it writes that the
// native left alone, with their bytes before the store. RAM can differ only on those pages, so only they are compared:
// a check costs the pages the call touches, not two copies of all RAM (12-21: 64 MB copied and compared a call
// stalled the console for minutes at a state load), and the machine's own Memory, which the GPU and APU threads
// read, is never repointed
namespace {
uint32_t g_checks[32], g_check_bad[32];
inline const NativeDesc &nd(uint32_t idx) { return g_h.jit->native_desc((int)idx); }
std::vector<uint8_t> g_snap, g_all_pages;  // the private view (RAM-sized), a page map of all ones (the write log)
std::vector<uint32_t> g_mark, g_touched;   // per page: the check that filled it; the pages filled in this check
uint32_t g_gen;
const uint8_t *g_ram;  // the real RAM (Memory::code_base) during a check
Memory *g_real;        // the machine's Memory during a check (its write hook, for JIT invalidation)
const std::vector<uint32_t> *g_trail;
void fill(uint32_t pg)
{
    if (g_mark[pg] == g_gen) return;
    g_mark[pg] = g_gen;
    g_touched.push_back(pg);
    natcheck_pages++;
    memcpy(g_snap.data() + ((size_t)pg << 12), g_ram + ((size_t)pg << 12), 4096);
}
void fill_range(uint32_t off, uint32_t len)
{
    const uint32_t size = (uint32_t)g_snap.size();
    if (off >= size) return;
    const uint32_t last = (len ? (off + len - 1 < size ? off + len - 1 : size - 1) : off) >> 12;
    for (uint32_t pg = off >> 12; pg <= last; pg++) fill(pg);
}
uint8_t *touch_view(void *, uint8_t *h, uint32_t len)  // the native's view: a pointer into g_snap fills its pages
{
    if (h >= g_snap.data() && h < g_snap.data() + g_snap.size()) fill_range((uint32_t)(h - g_snap.data()), len);
    return h;
}
void log_write(void *, uint32_t off, uint32_t len)  // the interpreter's stores, before each: the old bytes first
{
    fill_range(off, len);
    const Memory &r = *g_real;
    if (r.code_pages && r.code_write && (r.code_pages[off >> 12] || r.code_pages[(off + (len ? len : 1) - 1) >> 12]))
        r.code_write(r.code_ctx, off, len);  // the JIT's own write hook: stale blocks dropped as without the check
}
}  // namespace
uint64_t natcheck_pages;
bool natcheck_plant_full;
char g_natcheck_msg[64][160];  // queued NATCHECK lines: the frontend prints and clears them (bench/stats.cpp)
volatile uint32_t g_natcheck_n;
namespace {
void natcheck_line(const char *fmt, ...)
{
    const uint32_t i = g_natcheck_n;
    if (i >= 64) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_natcheck_msg[i], sizeof g_natcheck_msg[i], fmt, ap);
    va_end(ap);
    g_natcheck_n = i + 1;
}
void check_log(uint32_t idx, uint32_t call, const char *what, uint64_t nat, uint64_t ref)
{
    natcheck_line("NATCHECK %s call %u: %s native %08llx guest %08llx", nd(idx).name,
                  call, what, (unsigned long long)nat, (unsigned long long)ref);
}
uint32_t native_checked(Cpu *c, uint32_t idx, uint32_t budget)
{
    Memory &m = *c->mem;
    if (g_snap.size() != m.code_size) {
        g_snap.assign(m.code_size, 0), g_all_pages.assign((m.code_size + 4095) >> 12, 1), g_mark.assign(g_all_pages.size(), 0);
        g_gen = 0;
    }
    if (++g_gen == 0) std::fill(g_mark.begin(), g_mark.end(), 0), g_gen = 1;
    g_touched.clear();
    g_ram = m.code_base, g_real = &m;
    Memory view = m;  // the native's: RAM regions repointed into g_snap, filled on touch
    for (int i = 0; i < view.nregions; i++)
        if (view.regions[i].host >= m.code_base && view.regions[i].host < m.code_base + m.code_size)
            view.regions[i].host = g_snap.data() + (view.regions[i].host - m.code_base);
    view.touch = touch_view, view.touch_ctx = nullptr;
    if (natcheck_plant_full) fill_range(0, m.code_size);  // tests: the old way, all RAM a call
    const Cpu c0 = *c;
    c->mem = &view;
    const uint32_t n = nd(idx).fn(*c, budget);
    c->mem = &m;
    if (!n) return 0;  // refused: nothing changed
    Cpu cn = *c;
    *c = c0;
    c->eip = nd(idx).eip;  // (generated code does not store eip on block entry; natives set it, never read it)
    materialize(*c);
    Memory logged = m;  // the interpreter's: real RAM, every store logged before it lands
    logged.code_pages = g_all_pages.data(), logged.code_write = log_write, logged.code_ctx = nullptr;
    c->mem = &logged;
    uint32_t steps = 0;
    if (n == N_AS_BLOCK) {  // charged as the entry block: run to the native's exit
        do step(*c), steps++;
        while (c->fault == Fault::None && steps < 2000 && !(c->eip == cn.eip && c->r[ESP] == cn.r[ESP]));
    } else {
        static std::vector<uint32_t> trail;  // call-tree natives: the guest's branch targets (where eip did not run on)
        trail.clear();
        uint32_t prev = c->eip;
        while (c->fault == Fault::None && steps < n) {
            step(*c), steps++;
            if (nd(idx).tree && (c->eip < prev || c->eip > prev + 15)) trail.push_back(c->eip);
            prev = c->eip;
        }
        g_trail = &trail;
    }
    c->mem = &m;
    const uint32_t call = ++g_checks[idx];
    uint32_t bad = 0;
    auto diff = [&](const char *what, uint64_t a, uint64_t b) { if (a != b) { if (bad++ < 12) check_log(idx, call, what, a, b); } };
    if (c->fault != Fault::None) diff("guest fault at eip", 0, c->eip);
    materialize(cn);
    const char *rn[8] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
    for (int i = 0; i < 8; i++) diff(rn[i], cn.r[i], c->r[i]);
    diff("eip", cn.eip, c->eip);
    diff("eflags", cn.eflags & ~c->undef_flags, c->eflags & ~c->undef_flags);
    const Fpu &a = cn.fpu, &b = c->fpu;
    for (int i = 0; i < 8; i++) {
        char w[24];
        snprintf(w, sizeof w, "st[%d].sig", i);
        diff(w, a.st[i].sig, b.st[i].sig);
        snprintf(w, sizeof w, "st[%d].se", i);
        diff(w, a.st[i].se, b.st[i].se);
    }
    diff("fpu top", a.top, b.top), diff("fpu empty", a.empty, b.empty), diff("fpu cw", a.cw, b.cw);
    diff("fpu sw", a.sw & ~c->undef_fsw, b.sw & ~c->undef_fsw);
    diff("fpu fop", a.fop, b.fop), diff("fpu fip", a.fip, b.fip), diff("fpu fdp", a.fdp, b.fdp);
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++) {
            if ((c->approx_xmm >> (r * 4 + l)) & 1) continue;
            char w[24];
            snprintf(w, sizeof w, "xmm%d[%d]", r, l);
            diff(w, cn.xmm[r][l], c->xmm[r][l]);
        }
    diff("mxcsr", cn.mxcsr, c->mxcsr);
    std::sort(g_touched.begin(), g_touched.end());  // RAM: only the pages either side touched can differ
    for (uint32_t pg : g_touched) {
        const size_t o0 = (size_t)pg << 12, len = m.code_size - o0 < 4096 ? m.code_size - o0 : 4096;
        if (!memcmp(g_snap.data() + o0, m.code_base + o0, len)) continue;
        uint32_t o = (uint32_t)o0;
        while (!memcmp(g_snap.data() + o, m.code_base + o, 4)) o += 4;
        diff("ram word at", o, ld32(m.code_base + o));
        break;
    }
    if (n != N_AS_BLOCK) diff("instructions", n, steps);
    static int paths_logged;
    if (cn.eip != c->eip && nd(idx).tree && g_trail && paths_logged++ < 3) {  // the guest path where the exits differ
        char line[160];
        int k = 0;
        for (size_t i = 0; i < g_trail->size(); i++) {
            k += snprintf(line + k, sizeof line - k, " %x", (*g_trail)[i]);
            if (k > 130 || i + 1 == g_trail->size()) { natcheck_line("NATCHECK %s path%s", nd(idx).name, line); k = 0; }
        }
        natcheck_line("NATCHECK %s native n %u", nd(idx).name, n);
    }
    if (bad) g_check_bad[idx]++;
    if (call == (g_h.jit->native_check_calls ? g_h.jit->native_check_calls : nd(idx).check_calls) || bad)
        natcheck_line("NATCHECK %s: %u calls checked, %u differ", nd(idx).name, call,
                      g_check_bad[idx]);
    return n;  // the interpreter's state stays (charged as the native's count)
}
}  // namespace
uint32_t h_native(Cpu *c, uint32_t idx, uint32_t budget)
{
    olive::led::Scope led_(olive::led::L_H_NATIVE);
    Jit &j = *g_h.jit;
    j.stats.native_calls++;
    const NativeDesc &d = j.native_desc((int)idx);
    const uint32_t n = j.native_check && idx < MAX_NATIVES && g_checks[idx] < (j.native_check_calls ? j.native_check_calls : d.check_calls) && !(d.flags & NATIVE_NOT_EXACT) ? native_checked(c, idx, budget)
                                                                                                                       : d.fn(*c, budget);
    if (!n) j.stats.native_refused++;
    if (idx < MAX_NATIVES) j.stats.native_by[idx]++, j.stats.native_ref_by[idx] += !n;
    return n;
}
void Jit::native_deps(int idx, std::vector<std::pair<uint32_t, uint32_t>> &deps) const
{
    if (idx < 0) return;
    const NativeDesc &d = natives_[(size_t)idx];
    // the signature too: native_index compared all 16 bytes, the block's own range only covers the bytes it decoded
    if (const uint8_t *p = mem_->translate(d.eip, 16)) deps.push_back({(uint32_t)(p - ram_), (uint32_t)(p - ram_) + 16});
    for (uint32_t k = 0; k < d.tree_n; k++)
        if (const uint8_t *p = mem_->translate(d.tree[k][0], d.tree[k][1] - d.tree[k][0]))
            deps.push_back({(uint32_t)(p - ram_), (uint32_t)(p - ram_) + (d.tree[k][1] - d.tree[k][0])});
}
const void *Jit::native_fn(int idx) const
{
    return idx >= 0 && (size_t)idx < natives_.size() ? (const void *)natives_[(size_t)idx].fn : nullptr;
}
// installed, switched on or off: blocks take the same shape either way, so a run's slices end at the same instructions
bool Jit::native_jump_target(uint32_t eip) const
{
    for (const NativeDesc &d : natives_)
        if (d.eip == eip && (d.flags & NATIVE_JUMP_TARGET)) return true;
    return false;
}
int Jit::native_index(uint32_t eip) const
{
    if (!native_on || !mem_) return -1;
    for (size_t i = 0; i < natives_.size(); i++) {
        const NativeDesc &d = natives_[i];
        if (d.eip != eip) continue;
        // switched off: another entry at the same address may be on (a title's variants of one routine: D2 ibr / ibrceil)
        if (!(native_all || native_ok_[i]) || (int)i == native_exclude) continue;
        for (uint32_t k = 0; k < d.tree_n; k++) {  // a call-tree native: the whole tree's bytes (the block depends on them: native_deps)
            const uint32_t lo = d.tree[k][0], hi = d.tree[k][1];
            const uint8_t *p = mem_->translate(lo, hi - lo);
            if (!p) return -1;
            uint32_t fnv = 2166136261u;
            for (uint32_t q = 0; q < hi - lo; q++) fnv = (fnv ^ p[q]) * 16777619u;
            if (fnv != d.tree[k][2]) {
                static int said;
                if (said++ < 4) natcheck_line("NATIVE %s: tree bytes differ at %06x (fnv %08x)", d.name, lo, fnv);
                return -1;
            }
        }
        const uint8_t *h = mem_->translate(eip, 16);
        return h && !memcmp(h, d.sig, 16) ? (int)i : -1;
    }
    return -1;
}

}  // namespace jit
}  // namespace x86
