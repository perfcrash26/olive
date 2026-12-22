// The guest and GPU-thread PC samplers (content marker sampler) and their reports
#include "bench/internal.h"
#include "bench/off_cpu.h"

// ---- guest sampler (content marker "sampler", stage 4 groundwork): a 1 kHz alarm set from the emulator thread
// fires on its core and notes the host address the emulator was interrupted at, so the hot path pays nothing.
// Reported once after the test frame: generated code by guest block (the JIT maps code back), the emulator's own
// functions by address (map with the .elf: sampler_start is logged as the anchor), the OS.
OSAlarm g_samp_alarm;
uint32_t *g_samples;
static const uint32_t SAMP_MAX = 256 * 1024;
volatile uint32_t g_nsamp, g_samp_other;
OSThread *g_emu_os_thread;
bool g_sampling;
uint64_t g_samp_at;  // run key sampleat=<vblank>: both samplers start there (the buffers hold ~260 s)
// I4 / I2 (measurement plan step 2): each sample also says whether the interrupted context is the emulator thread's
// (bit 0 of the stored lr; another thread on core 1 is time taken from the emulator), and the first sampled seconds
// keep 24 words of the guest stack (from the guest esp: r18 inside generated code, the current thread's Cpu
// otherwise) so the report can charge every guest function on the call stack (inclusive time)
static const uint32_t STK_MAX = 48 * 1024, STK_W = 24;
uint32_t *g_stk;
// T1 / T5 (big-bets kit): per sample the current guest thread (ETHREAD) and, inside generated code, the guest data
// address of the memory access at the sampled pc or the one before it (a load stalls the instruction after it):
// X-form accesses on the fastmem window (rA = r29, the offset in rB) give the guest address directly. Bit 31: a store,
// bit 30: the access was the previous instruction, 0: no guest access there
uint32_t *g_sthr, *g_sea;
// off-CPU (kit offcpu): a sample that is not the emulator thread also records where that thread is (bench/off_cpu.h):
// its state, saved srr0 / lr and the first return address in our code on its stack; g_off_at: the sample's index
static const uint32_t OFF_MAX = 128 * 1024;
olive::offcpu::Rec *g_off;
uint32_t *g_off_at;
volatile uint32_t g_noff;
static void sample_off_cpu(const OSContext *c, uint32_t n)
{
    const uint32_t k = g_noff;
    if (!g_off || k >= OFF_MAX) return;
    OSThread *t = g_emu_os_thread;
    olive::offcpu::Rec &r = g_off[k];
    r.srr0 = t->context.srr0, r.lr = t->context.lr, r.ctx = (uint32_t)(uintptr_t)c;
    r.state = olive::offcpu::state_kind((uint32_t)t->state);
    const uint32_t a = (uint32_t)(uintptr_t)t->stackStart, b = (uint32_t)(uintptr_t)t->stackEnd;
    uint32_t lr[12];
    const int m = olive::offcpu::walk(t->context.gpr[1], std::min(a, b), std::max(a, b), lr, 12,
                                      [](uint32_t p) { return *(const uint32_t *)(uintptr_t)p; });
    r.ours = olive::offcpu::first_ours(lr, m);
    g_off_at[k] = n;
    g_noff = k + 1;
}
static uint32_t sample_ea(const OSContext *c, uint32_t pc)
{
    for (int back = 0; back < 2; back++) {
        const uint32_t w = *(const uint32_t *)(uintptr_t)(pc - 4 * back), op = w >> 26, ra = (w >> 16) & 31, rb = (w >> 11) & 31, xo = (w >> 1) & 0x3FF;
        if (op != 31 || ra != 29) continue;
        bool st;
        switch (xo) {
        case 534: case 790: case 23: case 87: case 279: case 343: st = false; break;   // lwbrx lhbrx lwzx lbzx lhzx lhax
        case 662: case 918: case 151: case 215: case 407: st = true; break;              // stwbrx sthbrx stwx stbx sthx
        default: continue;
        }
        return (c->gpr[rb] & 0x3FFFFFFFu) | (st ? 0x80000000u : 0) | (back ? 0x40000000u : 0) | 1u;  // bit 0: valid (addresses read as & ~3)
    }
    return 0;
}
void samp_cb(OSAlarm *, OSContext *c)
{
    // kept either way: in Cemu the callback never runs as the emulator thread; the count says how often it wasn't
    if (OSGetCurrentThread() != g_emu_os_thread) g_samp_other++;
    const bool emu = g_emu_os_thread && c == &g_emu_os_thread->context;
    const uint32_t n = g_nsamp;
    if (n < SAMP_MAX) {
        g_samples[2 * n] = c->srr0, g_samples[2 * n + 1] = (c->lr & ~1u) | (emu ? 1u : 0u);
        if (!emu && g_emu_os_thread) sample_off_cpu(c, n);
        if (g_sthr) {
            olive::Machine *m = g_m;
            g_sthr[n] = emu && m && m->cur ? m->cur->ethread : 0;
            g_sea[n] = emu && m && m->jit && m->jit->in_code(c->srr0) ? sample_ea(c, c->srr0) : 0;
        }
        if (g_stk && n < STK_MAX) {
            uint32_t *w = g_stk + n * STK_W;
            w[0] = 0;
            olive::Machine *m = g_m;
            if (emu && m) {
                const bool gen = m->jit && m->jit->in_code(c->srr0);
                const uint32_t esp = gen ? c->gpr[18] : (m->cur ? m->cur->cpu.r[x86::ESP] : 0);
                const uint8_t *s = esp ? m->mem.translate(esp, STK_W * 4) : nullptr;
                if (s) memcpy(w, s, STK_W * 4);
            }
        }
        g_nsamp = n + 1;
    }
}
void sampler_start()
{
    g_samples = (uint32_t *)malloc(SAMP_MAX * 8);  // pc, lr (bit 0: the emulator thread was the one interrupted)
    if (!g_samples) return;
    g_stk = (uint32_t *)calloc(STK_MAX, STK_W * 4);
    g_sthr = (uint32_t *)calloc(SAMP_MAX, 4), g_sea = (uint32_t *)calloc(SAMP_MAX, 4);
    g_off = (olive::offcpu::Rec *)calloc(OFF_MAX, sizeof(olive::offcpu::Rec)), g_off_at = (uint32_t *)calloc(OFF_MAX, 4);
    g_emu_os_thread = OSGetCurrentThread();
    OSCreateAlarm(&g_samp_alarm);
    OSSetPeriodicAlarm(&g_samp_alarm, OSGetTime() + OSMillisecondsToTicks(1), OSMicrosecondsToTicks(1000), samp_cb);
    g_sampling = true;
    WHBLogPrint("[olive] SAMPLE started (1 kHz on the emulator's core)");
    {  // the OS functions the samples may land in (their entry addresses, to name the ospc / oslr buckets)
        static const char *const names[][2] = {
            {"coreinit.rpl", "OSWaitCond"}, {"coreinit.rpl", "OSWaitEvent"}, {"coreinit.rpl", "OSSleepTicks"},
            {"coreinit.rpl", "OSLockMutex"}, {"coreinit.rpl", "OSUnlockMutex"}, {"coreinit.rpl", "OSYieldThread"},
            {"coreinit.rpl", "OSWaitSemaphore"}, {"coreinit.rpl", "OSSignalCond"}, {"coreinit.rpl", "OSSignalEvent"},
            {"coreinit.rpl", "OSSwitchSecCodeGenMode"}, {"coreinit.rpl", "DCFlushRange"}, {"coreinit.rpl", "DCInvalidateRange"},
            {"coreinit.rpl", "ICInvalidateRange"}, {"coreinit.rpl", "OSGetSystemTime"}, {"coreinit.rpl", "OSGetTime"},
            {"coreinit.rpl", "OSBlockMove"}, {"coreinit.rpl", "OSBlockSet"}, {"coreinit.rpl", "OSFastMutex_Lock"},
            {"coreinit.rpl", "OSFastMutex_Unlock"}, {"coreinit.rpl", "OSReceiveMessage"}, {"coreinit.rpl", "FSAReadFile"},
            {"coreinit.rpl", "OSTestThreadCancel"}, {"coreinit.rpl", "__OSLockScheduler"},
            {"gx2.rpl", "GX2DrawDone"}, {"gx2.rpl", "GX2Flush"}, {"gx2.rpl", "GX2WaitTimeStamp"},
        };
        for (const auto &e : names) {
            OSDynLoad_Module mod = nullptr;
            void *addr = nullptr;
            if (OSDynLoad_Acquire(e[0], &mod) == OS_DYNLOAD_OK && OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, e[1], &addr) == OS_DYNLOAD_OK)
                WHBLogPrintf("[olive] SAMPLE osfn %08x %s", (unsigned)(uintptr_t)addr, e[1]);
            OSSleepTicks(OSMillisecondsToTicks(20));  // UDP: spaced lines
        }
    }
}
// every coreinit export's address, 8 per line (SAMPLE osx): names any OS sample offline by the nearest export below
void log_os_exports()
{
    static const char *const names[] = {
#include "coreinit_names.inc"
    };
    OSDynLoad_Module mod = nullptr;
    if (OSDynLoad_Acquire("coreinit.rpl", &mod) != OS_DYNLOAD_OK) return;
    std::string line;
    int n = 0;
    for (const char *nm : names) {
        void *addr = nullptr;
        if (OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, nm, &addr) != OS_DYNLOAD_OK) continue;
        char b[96];
        snprintf(b, sizeof b, " %08x %s", (unsigned)(uintptr_t)addr, nm);
        line += b;
        if (++n == 8) {
            WHBLogPrintf("[olive] SAMPLE osx%s", line.c_str());
            line.clear(), n = 0;
            OSSleepTicks(OSMillisecondsToTicks(20));
        }
    }
    if (n) WHBLogPrintf("[olive] SAMPLE osx%s", line.c_str());
}
void sampler_stop()
{
    if (!g_sampling) return;
    OSCancelAlarm(&g_samp_alarm);  // before any exit (battery safety rule)
    g_sampling = false;
}
// the same for the GPU thread (core 2): its own alarm, set from that thread so it fires on its core; reported with
// the emulator's samples as SAMPLEG lines (host functions and the OS only: no generated code runs there)
OSAlarm g_gsamp_alarm;
uint32_t *g_gsamples;
volatile uint32_t g_ngsamp, g_gsamp_other;
OSThread *g_gpu_os_thread;
volatile bool g_gsampling;
void gsamp_cb(OSAlarm *, OSContext *c)
{
    if (g_samp_at) return;  // waiting for sampleat
    if (OSGetCurrentThread() != g_gpu_os_thread) g_gsamp_other++;
    const uint32_t n = g_ngsamp;
    if (n < SAMP_MAX) g_gsamples[2 * n] = c->srr0, g_gsamples[2 * n + 1] = c->lr, g_ngsamp = n + 1;
}
void gsampler_start()
{
    g_gsamples = (uint32_t *)malloc(SAMP_MAX * 8);
    if (!g_gsamples) return;
    g_gpu_os_thread = OSGetCurrentThread();
    OSCreateAlarm(&g_gsamp_alarm);
    OSSetPeriodicAlarm(&g_gsamp_alarm, OSGetTime() + OSMillisecondsToTicks(1), OSMicrosecondsToTicks(1000), gsamp_cb);
    g_gsampling = true;
    WHBLogPrint("[olive] SAMPLEG started (1 kHz on the GPU thread's core)");
}
void gsampler_stop()
{
    if (!g_gsampling) return;
    OSCancelAlarm(&g_gsamp_alarm);
    g_gsampling = false;
}
void gsampler_report()
{
    gsampler_stop();
    if (!g_gsamples) return;
    const uint32_t n = g_ngsamp;
    std::map<uint32_t, uint32_t> host, os_pc, os_lr, host_lr;  // host_lr: who called leaf functions (memcpy ...: checklist B4)
    uint32_t ours = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t pc = g_gsamples[2 * i], lr = g_gsamples[2 * i + 1];
        if (pc >= 0x02000000 && pc < 0x10000000) ours++, host[pc & ~63u]++, host_lr[lr & ~15u]++;
        else os_pc[pc & ~15u]++, os_lr[lr & ~15u]++;
    }
    WHBLogPrintf("[olive] SAMPLEG %u samples (%u with another current thread): emulator functions %u, OS %u", n,
                 (unsigned)g_gsamp_other, ours, n - ours);
    auto top = [](std::map<uint32_t, uint32_t> &h, const char *what, size_t most) {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (auto &kv : h) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < most; i += 8) {
            char b[256];
            int k = snprintf(b, sizeof b, "[olive] SAMPLEG %s", what);
            for (size_t j = i; j < v.size() && j < i + 8; j++) k += snprintf(b + k, sizeof b - k, " %08x:%u", v[j].second, (unsigned)v[j].first);
            WHBLogPrintf("%s", b);
            OSSleepTicks(OSMillisecondsToTicks(20));
        }
    };
    top(host, "host64", 640);  // I4: most of the histogram, not only the top
    top(os_pc, "ospc", 24);
    top(os_lr, "oslr", 40);
    top(host_lr, "ourlr", 40);
}
// a histogram's largest entries, 8 per SAMPLE <what> line (address:samples), at most <most>
static void log_top(std::map<uint32_t, uint32_t> &h, const char *what, size_t most)
{
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (auto &kv : h) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < most; i += 8) {
        char b[256];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE %s", what);
        for (size_t j = i; j < v.size() && j < i + 8; j++)
            k += snprintf(b + k, sizeof b - k, " %08x:%u", v[j].second, (unsigned)v[j].first);
        WHBLogPrintf("%s", b);
        OSSleepTicks(OSMillisecondsToTicks(20));  // UDP: do not drop lines in a burst (2 ms lost the bat8 report)
    }
}

// who was interrupted: the emulator thread, or another thread on core 1 (time the emulator did not get); inside live
// block bodies, the PowerPC instruction kind at the sampled pc
static void sample_threads(olive::Machine &m, uint32_t n)
{
    auto pct = [n](uint32_t x) { return n ? x * 1000ull / n : 0ull; };  // per mille
    uint32_t emu = 0, poll = 0, gen_emu = 0;
    std::map<uint32_t, uint32_t> other_pc;
    enum { K_STATE, K_CHECK, K_GMEM, K_OTHERMEM, K_FP, K_BRANCH, K_ALU, K_N };
    static const char *const kn[K_N] = {"state ld/st (r31 Cpu, r27 ctx)", "store check (r28 page table)", "guest memory (r29 / r11 / r12 base)",
                                        "other memory", "FP", "branch", "integer ALU"};
    uint32_t kk[K_N] = {}, kir[K_N] = {}, ir_body = 0, ir_stub = 0;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> ir_units;  // R12: IR unit entry -> samples in its bodies, stubs
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t pc = g_samples[2 * i], lr = g_samples[2 * i + 1];
        if (!(lr & 1)) { other_pc[pc & ~15u]++; continue; }
        emu++;
        uint32_t eip = 0;
        if (!m.jit || m.jit->code_kind(pc, eip) != 1) continue;
        gen_emu++;
        if (m.jit->code_poll(pc)) poll++;
        const uint32_t w = *(const uint32_t *)(uintptr_t)pc, op = w >> 26, ra = (w >> 16) & 31, xo = (w >> 1) & 0x3FF;
        const bool dform_mem = op >= 32 && op <= 55, xform_mem = op == 31 && (xo == 23 || xo == 87 || xo == 151 || xo == 215 || xo == 279 ||
                               xo == 407 || xo == 534 || xo == 662 || xo == 790 || xo == 918 || xo == 535 || xo == 663 || xo == 599 || xo == 727);
        int k;
        if (dform_mem || xform_mem) k = (ra == 31 || ra == 27) ? K_STATE : ra == 28 ? K_CHECK : (ra == 29 || ra == 11 || ra == 12) ? K_GMEM : K_OTHERMEM;
        else if (op == 59 || op == 63 || op == 4) k = K_FP;
        else if (op == 16 || op == 18 || op == 19) k = K_BRANCH;
        else k = K_ALU;
        kk[k]++;
        uint32_t ue = 0;
        const int part = m.jit->code_part(pc, ue);
        if (part == 2) ir_body++, kir[k]++, ir_units[ue].first++;
        else if (part == 3) ir_stub++, ir_units[ue].second++;
    }
    WHBLogPrintf("[olive] SAMPLE threads: emulator thread %llu permille, other threads on core 1 %llu permille | generated code (emulator) %llu, of it in poll blocks %llu",
                 pct(emu), pct(n - emu), pct(gen_emu), pct(poll));
    {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (auto &kv : other_pc) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        char b[300];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE other-thread pcs");
        for (size_t i = 0; i < v.size() && i < 12; i++) k += snprintf(b + k, sizeof b - k, " %08x:%u", v[i].second, v[i].first);
        WHBLogPrintf("%s", b);
    }
    {
        char b[400];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE ppc kinds in generated code (permille of all samples):");
        for (int i = 0; i < K_N; i++) k += snprintf(b + k, sizeof b - k, " %s %llu,", kn[i], pct(kk[i]));
        WHBLogPrintf("%s", b);
    }
    if (ir_body + ir_stub) {  // R12: inside IR units
        char b[400];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE IR units: bodies %llu permille, stubs %llu | ppc kinds in IR bodies:", pct(ir_body), pct(ir_stub));
        for (int i = 0; i < K_N; i++) k += snprintf(b + k, sizeof b - k, " %s %llu,", kn[i], pct(kir[i]));
        WHBLogPrintf("%s", b);
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (auto &kv : ir_units) v.push_back({kv.second.first + kv.second.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < 40; i += 8) {
            int q = snprintf(b, sizeof b, "[olive] SAMPLE IR top units (entry-end:body/stubs)");
            for (size_t j = i; j < v.size() && j < i + 8; j++)
                q += snprintf(b + q, sizeof b - q, " %08x-%08x:%u/%u", v[j].second, m.jit->unit_end(v[j].second), ir_units[v[j].second].first,
                              ir_units[v[j].second].second);
            WHBLogPrintf("%s", b);
            OSSleepTicks(OSMillisecondsToTicks(20));
        }
    }
}

// inclusive guest function time: every return address on the sampled guest stack that follows a direct call (E8
// rel32) charges the called function once per sample (stale stack words can add a little); with jitprof also the
// calls (executions of the block at the entry)
static void sample_callees(olive::Machine &m, uint32_t n)
{
    if (!g_stk) return;
    std::map<uint32_t, uint32_t> callee;
    uint32_t scanned = 0;
    const uint32_t ns = std::min<uint32_t>(n, STK_MAX);
    for (uint32_t i = 0; i < ns; i++) {
        if (!(g_samples[2 * i + 1] & 1)) continue;
        const uint32_t *w = g_stk + i * STK_W;
        uint32_t seen[STK_W];
        int nseen = 0;
        scanned++;
        for (uint32_t j = 0; j < STK_W; j++) {
            const uint32_t ra = __builtin_bswap32(w[j]);  // guest stack words are little-endian
            if (ra < 0x10005 || ra >= 0x04000000) continue;
            const uint8_t *cb = m.mem.translate(ra - 5, 5);
            if (!cb || cb[0] != 0xE8) continue;
            const uint32_t tgt = ra + (uint32_t)(cb[1] | cb[2] << 8 | cb[3] << 16 | (uint32_t)cb[4] << 24);
            bool dup = false;
            for (int q = 0; q < nseen; q++) dup |= seen[q] == tgt;
            if (dup) continue;
            seen[nseen++] = tgt;
            callee[tgt]++;
        }
    }
    WHBLogPrintf("[olive] SAMPLE callees: %u emulator samples with a stack (inclusive samples per called guest function follow)", scanned);
    log_top(callee, "callees", 240);
    if (m.jit && m.jit->profile) {
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (auto &kv : callee) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (size_t i = 0; i < v.size() && i < 240; i += 8) {
            char b[300];
            int k = snprintf(b, sizeof b, "[olive] SAMPLE calleecalls (eip:samples:entry executions)");
            for (size_t j = i; j < v.size() && j < i + 8; j++) {
                uint32_t ex = 0, ni = 0, wd = 0;
                m.jit->block_info(v[j].second, ex, ni, wd);
                k += snprintf(b + k, sizeof b - k, " %08x:%u:%u", v[j].second, v[j].first, ex);
            }
            WHBLogPrintf("%s", b);
            OSSleepTicks(OSMillisecondsToTicks(20));
        }
    }
}

// samples by guest thread (ETHREAD, its start routine): all emulator samples, generated code; guest data by 4 KB page
// (samples at a guest access): loads / stores, and which threads store; accesses inside the push-buffer range
static void sample_guest_data(olive::Machine &m, uint32_t n)
{
    if (!g_sthr) return;
    auto pct = [n](uint32_t x) { return n ? x * 1000ull / n : 0ull; };  // per mille
    std::map<uint32_t, std::pair<uint32_t, uint32_t>> thr;
    for (uint32_t i = 0; i < n; i++) {
        if (!(g_samples[2 * i + 1] & 1)) continue;
        uint32_t eip;
        auto &e = thr[g_sthr[i]];
        e.first++;
        if (m.jit && m.jit->code_kind(g_samples[2 * i], eip) == 1) e.second++;
    }
    char b[400];
    int k = snprintf(b, sizeof b, "[olive] SAMPLE gthreads (ethread/start/arg:emulator samples permille/of it generated code):");
    for (auto &kv : thr) {
        uint32_t st = 0, ar = 0;
        for (auto &t : m.threads) if (t->ethread == kv.first) st = t->start_addr, ar = t->start_arg;
        k += snprintf(b + k, sizeof b - k, " %08x/%08x/%08x:%llu/%llu", kv.first, st, ar, pct(kv.second.first), pct(kv.second.second));
        if (k > 330) { WHBLogPrintf("%s", b); k = snprintf(b, sizeof b, "[olive] SAMPLE gthreads"); }
    }
    WHBLogPrintf("%s", b);
    struct Pg { uint32_t ld = 0, st = 0; uint32_t thr[4] = {}; uint8_t nthr = 0; };
    std::map<uint32_t, Pg> pages;
    std::map<uint32_t, uint32_t> lines;
    uint32_t at_mem = 0, gen = 0, at_n = 0, after_n = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = g_sea[i];
        uint32_t eip;
        if (m.jit && m.jit->code_kind(g_samples[2 * i], eip) == 1) gen++;
        if (!e) continue;
        at_mem++;
        if (e & 0x40000000u) after_n++; else at_n++;
        const uint32_t a = e & 0x3FFFFFFCu;
        Pg &p = pages[a >> 12];
        if (e & 0x80000000u) {
            p.st++;
            bool have = false;
            for (int q = 0; q < p.nthr; q++) have |= p.thr[q] == g_sthr[i];
            if (!have && p.nthr < 4) p.thr[p.nthr++] = g_sthr[i];
        } else p.ld++;
        lines[a >> 6]++;
    }
    uint32_t pb_ld = 0, pb_st = 0;  // T3 offline check: sampled guest accesses inside the push-buffer command range
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t e = g_sea[i];
        if (!e || m.gpu.pb_hi <= m.gpu.pb_lo) continue;
        const uint32_t a = e & 0x07FFFFFCu, lo = m.gpu.pb_lo & 0x07FFFFFFu, hi = m.gpu.pb_hi & 0x07FFFFFFu;
        if (a >= lo && a <= hi) (e & 0x80000000u) ? pb_st++ : pb_ld++;
    }
    WHBLogPrintf("[olive] SAMPLE pbuf: sampled guest accesses inside the push-buffer range %08x-%08x: loads %u, stores %u",
                 m.gpu.pb_lo, m.gpu.pb_hi, pb_ld, pb_st);
    uint32_t shared = 0, shared_samples = 0;
    for (auto &kv : pages) if (kv.second.nthr >= 2) shared++, shared_samples += kv.second.ld + kv.second.st;
    WHBLogPrintf("[olive] SAMPLE gdata: %u generated-code samples, %u at a guest access (%u at the access, %u after it); %u pages, %u 64-byte lines touched; pages stored by >= 2 threads: %u (%u samples)",
                 gen, at_mem, at_n, after_n, (unsigned)pages.size(), (unsigned)lines.size(), shared, shared_samples);
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (auto &kv : pages) v.push_back({kv.second.ld + kv.second.st, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 160; i += 8) {
        int k2 = snprintf(b, sizeof b, "[olive] SAMPLE gpages (page:loads/stores/storing threads)");
        for (size_t j = i; j < v.size() && j < i + 8; j++) {
            const Pg &p = pages[v[j].second];
            k2 += snprintf(b + k2, sizeof b - k2, " %05x:%u/%u/%u", v[j].second, p.ld, p.st, p.nthr);
        }
        WHBLogPrintf("%s", b);
        OSSleepTicks(OSMillisecondsToTicks(20));
    }
}

// live-block samples by XBE section of the block's guest address (the XDK links D3D, DSOUND, ... into their own
// sections): the guest CPU time a high-level D3D could remove. Helpers called from those blocks count as emulator
// functions, not here.
static void sample_sections(olive::Machine &m, uint32_t n, const std::map<uint32_t, uint32_t> &blocks)
{
    auto pct = [n](uint32_t x) { return n ? x * 1000ull / n : 0ull; };  // per mille
    const auto &secs = m.xbe.sections;
    std::vector<uint32_t> per(secs.size() + 1);
    for (auto &kv : blocks) {
        size_t s = 0;
        while (s < secs.size() && !(kv.first >= secs[s].vaddr && kv.first - secs[s].vaddr < secs[s].vsize)) s++;
        per[s] += kv.second;
    }
    std::vector<std::pair<uint32_t, size_t>> v;
    for (size_t s = 0; s < per.size(); s++) if (per[s]) v.push_back({per[s], s});
    std::sort(v.rbegin(), v.rend());
    char b[400];
    int k = snprintf(b, sizeof b, "[olive] SAMPLE sections (live-block samples, permille of all samples):");
    for (size_t i = 0; i < v.size() && k < 360; i++)
        k += snprintf(b + k, sizeof b - k, " %s %llu", v[i].second < secs.size() ? secs[v[i].second].name.c_str() : "(none)",
                      pct(v[i].first));
    WHBLogPrintf("%s", b);
}

// 3.1 (tier-2 plan): samples per code word in the dumped blocks (t1dump ranges, funitdump units; the run's dump lines
// map each word to its guest instruction); a sample in an emulator function whose lr is in a dumped block charges the
// calling word (lr - 4: the bctrl / bl of a helper). Lines: sampw / samph tier-1 blocks, sampi / samphi IR units (a
// unit and a tier-1 block can share an eip)
static void sample_words(olive::Machine &m, uint32_t n)
{
    if (!m.jit || (m.jit->t1dump.empty() && m.jit->fu_dump.empty())) return;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> at[2], helper[2];  // [ir] (block eip, word) -> samples
    uint32_t t[8] = {};  // emu, sel tier 1, sel IR, other tier 1, other IR, helper from sel, helper from other gen, other C / OS
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t pc = g_samples[2 * i], lr = g_samples[2 * i + 1];
        if (!(lr & 1)) continue;
        t[0]++;
        uint32_t eip, w;
        bool ir, sel;
        if (m.jit->code_word(pc, eip, w, ir, sel)) {
            t[sel ? (ir ? 2 : 1) : (ir ? 4 : 3)]++;
            if (sel) at[ir][{eip, w}]++;
        } else if (m.jit->code_word((lr & ~1u) - 4, eip, w, ir, sel)) {
            t[sel ? 5 : 6]++;
            if (sel) helper[ir][{eip, w}]++;
        } else t[7]++;
    }
    WHBLogPrintf("[olive] [sampw] totals emu %u | dumped tier 1 %u, dumped IR %u | other tier 1 %u, other IR %u | helpers called from dumped %u, "
                 "from other generated %u | other emulator / OS %u", t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
    auto dump = [](const std::map<std::pair<uint32_t, uint32_t>, uint32_t> &h, const char *tag) {
        char b[300];
        int k = 0;
        uint32_t cur = 0, cnt = 0;
        for (auto &kv : h) {
            if (cnt == 12 || (cnt && kv.first.first != cur)) { WHBLogPrintf("%s", b); OSSleepTicks(OSMillisecondsToTicks(2)); cnt = 0; }
            if (!cnt) k = snprintf(b, sizeof b, "[olive] [%s] %08x", tag, cur = kv.first.first);
            k += snprintf(b + k, sizeof b - k, " %u:%u", kv.first.second, kv.second);
            cnt++;
        }
        if (cnt) WHBLogPrintf("%s", b);
    };
    dump(at[0], "sampw");
    dump(at[1], "sampi");
    dump(helper[0], "samph");
    dump(helper[1], "samphi");
}

// inside live blocks: by guest opcode, and the cold / slow paths and block entries
static void sample_ops(olive::Machine &m, uint32_t n)
{
    if (!(m.jit && m.jit->pc_map)) return;
    auto pct = [n](uint32_t x) { return n ? x * 1000ull / n : 0ull; };  // per mille
    std::map<uint32_t, uint32_t> ops;
    uint32_t parts[4] = {};
    for (uint32_t i = 0; i < n; i++) {
        uint32_t eip;
        uint16_t op;
        const int p = m.jit->code_op(g_samples[2 * i], eip, op);
        parts[p]++;
        if (p == 1) ops[op]++;
    }
    WHBLogPrintf("[olive] SAMPLE generated code by part (permille of all samples): instruction bodies %llu, cold / slow paths and exits %llu, block entries %llu",
                 pct(parts[1]), pct(parts[2]), pct(parts[3]));
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (auto &kv : ops) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 48; i += 12) {
        char b[300];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE ops (opcode:permille, 1xx = 0F xx)");
        for (size_t j = i; j < v.size() && j < i + 12; j++) k += snprintf(b + k, sizeof b - k, " %03x:%llu", v[j].second, pct(v[j].first));
        WHBLogPrintf("%s", b);
        OSSleepTicks(OSMillisecondsToTicks(20));
    }
}

// jitprof: the 200 most-sampled blocks with their executions, guest instructions and code words: cycles per guest
// instruction per block = samples x 1 ms / (executions x instructions)
static void sample_block_cycles(olive::Machine &m, const std::map<uint32_t, uint32_t> &blocks)
{
    if (!(m.jit && m.jit->profile)) return;
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (auto &kv : blocks) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 200; i += 6) {
        char b[300];
        int k = snprintf(b, sizeof b, "[olive] SAMPLE blkcyc");
        for (size_t j = i; j < v.size() && j < i + 6; j++) {
            uint32_t ex = 0, ni = 0, wd = 0;
            m.jit->block_info(v[j].second, ex, ni, wd);
            k += snprintf(b + k, sizeof b - k, " %08x:%u:%u:%u:%u", v[j].second, v[j].first, ex, ni, wd);
        }
        WHBLogPrintf("%s", b);
        OSSleepTicks(OSMillisecondsToTicks(20));
    }
}

// every live block in the XDK library sections (all but .text; D3D first of all): the per-function split of the
// guest's D3D time, which the top-200 list covers only ~70 % of
static void sample_lib_blocks(olive::Machine &m, const std::map<uint32_t, uint32_t> &blocks)
{
    std::map<uint32_t, uint32_t> lib;
    for (auto &kv : blocks) {
        for (auto &s : m.xbe.sections)
            if (kv.first >= s.vaddr && kv.first - s.vaddr < s.vsize) {
                if (s.name != ".text") lib[kv.first] = kv.second;
                break;
            }
    }
    log_top(lib, "libblocks", 1200);
}

// the OS share over time (samples are 1 ms apart, in order): per 5000 samples the OS / generated / our-C permille and
// the slice's busiest OS pc (startup pacing and drains vs the steady part)
static void sample_os_time(olive::Machine &m, uint32_t n)
{
    char b[400];
    int k = snprintf(b, sizeof b, "[olive] SAMPLE ostime (per 5 s: os/gen/ours permille @top os pc)");
    for (uint32_t s0 = 0; s0 < n; s0 += 5000) {
        const uint32_t s1 = std::min<uint32_t>(n, s0 + 5000);
        uint32_t os = 0, gen = 0, own = 0;
        std::map<uint32_t, uint32_t> pcs;
        for (uint32_t i = s0; i < s1; i++) {
            const uint32_t pc = g_samples[2 * i];
            uint32_t eip = 0;
            if (m.jit && m.jit->code_kind(pc, eip)) gen++;
            else if (pc >= 0x02000000 && pc < 0x10000000) own++;
            else os++, pcs[pc & ~15u]++;
        }
        uint32_t tp = 0, tc = 0;
        for (auto &q : pcs) if (q.second > tc) tc = q.second, tp = q.first;
        const uint32_t d = s1 - s0;
        k += snprintf(b + k, sizeof b - k, " %u/%u/%u@%08x", os * 1000 / d, gen * 1000 / d, own * 1000 / d, (unsigned)tp);
        if (k > (int)sizeof b - 40) { WHBLogPrintf("%s", b); k = snprintf(b, sizeof b, "[olive] SAMPLE ostime"); }
    }
    WHBLogPrintf("%s", b);
}

// off-CPU report: SAMPLE offcpu (states), offours (state @ first return address in our code: map with the .elf),
// offpc (where the emulator thread stopped: map with SAMPLE osx), offctx (whose context the core was in: thread names
// where the context is an OSThread's), offtime (per 5 s: off-CPU permille, of it ready / waiting / running)
static void sample_off_cpu_report(uint32_t n)
{
    using namespace olive::offcpu;
    const uint32_t k = g_noff;
    if (!g_off || !n) return;
    Tally t;
    for (uint32_t i = 0; i < k; i++) t.add(g_off[i]);
    WHBLogPrintf("[olive] SAMPLE offcpu %u of %u samples (at most %u kept): ready %u, waiting %u, running %u, none %u, other %u",
                 (unsigned)k, (unsigned)n, (unsigned)OFF_MAX, (unsigned)t.by_state[ST_READY], (unsigned)t.by_state[ST_WAITING], (unsigned)t.by_state[ST_RUNNING],
                 (unsigned)t.by_state[ST_NONE], (unsigned)t.by_state[ST_OTHER]);
    char b[400];
    int w = snprintf(b, sizeof b, "[olive] SAMPLE offours");
    for (auto &e : Tally::top(t.by_ours, 24)) {
        w += snprintf(b + w, sizeof b - w, " %s@%08x:%u", state_name[e.second.first], (unsigned)e.second.second, (unsigned)e.first);
        if (w > 300) WHBLogPrintf("%s", b), w = snprintf(b, sizeof b, "[olive] SAMPLE offours");
    }
    WHBLogPrintf("%s", b);
    w = snprintf(b, sizeof b, "[olive] SAMPLE offpc");
    for (auto &e : Tally::top(t.by_srr0, 16)) w += snprintf(b + w, sizeof b - w, " %08x:%u", (unsigned)e.second, (unsigned)e.first);
    WHBLogPrintf("%s", b);
    for (auto &e : Tally::top(t.by_ctx, 8)) {
        OSThread *th = (OSThread *)(uintptr_t)e.second;  // the context is the first member of an OSThread
        const char *name = th && th->tag == OS_THREAD_TAG ? OSGetThreadName(th) : nullptr;
        WHBLogPrintf("[olive] SAMPLE offctx %08x:%u %s", (unsigned)e.second, (unsigned)e.first, name ? name : "(not a thread)");
    }
    w = snprintf(b, sizeof b, "[olive] SAMPLE offtime (per 5 s: off permille ready/waiting/running)");
    for (uint32_t s0 = 0, i = 0; s0 < n; s0 += 5000) {
        const uint32_t s1 = std::min<uint32_t>(n, s0 + 5000);
        uint32_t st[ST_N] = {}, all = 0;
        for (; i < k && g_off_at[i] < s1; i++) all++, st[g_off[i].state]++;
        const uint32_t d = s1 - s0;
        w += snprintf(b + w, sizeof b - w, " %u:%u/%u/%u", all * 1000 / d, st[ST_READY] * 1000 / d, st[ST_WAITING] * 1000 / d, st[ST_RUNNING] * 1000 / d);
        if (w > 330) WHBLogPrintf("%s", b), w = snprintf(b, sizeof b, "[olive] SAMPLE offtime");
    }
    WHBLogPrintf("%s", b);
}

// Lines for offline mapping (raw counts out of the total): our code in 64-byte buckets (map with the .elf;
// sampler_start is the anchor), the OS by pc and by caller (lr: inside our code, the function that called it),
// guest blocks by eip, and the code area split into live blocks / dropped blocks / trampoline / other.
void sampler_report(olive::Machine &m)
{
    sampler_stop();
    const uint32_t n = g_nsamp;
    std::map<uint32_t, uint32_t> blocks, host, os_pc, os_lr, host_lr;  // host_lr: who called our hot functions (memcpy ...)
    uint32_t kinds[5] = {}, ours = 0, os = 0;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t pc = g_samples[2 * i], lr = g_samples[2 * i + 1];
        uint32_t eip = 0;
        const int kind = m.jit ? m.jit->code_kind(pc, eip) : 0;
        if (kind) {
            kinds[kind]++;
            if (kind == 1) blocks[eip]++;
        } else if (pc >= 0x02000000 && pc < 0x10000000) ours++, host[pc & ~63u]++, host_lr[lr & ~15u]++;
        else os++, os_pc[pc & ~15u]++, os_lr[lr & ~15u]++;
    }
    const uint32_t in_code = kinds[1] + kinds[2] + kinds[3] + kinds[4];
    auto pct = [n](uint32_t x) { return n ? x * 1000ull / n : 0ull; };  // per mille
    WHBLogPrintf("[olive] SAMPLE %u samples (%u with another current thread): generated code %llu permille (%llu permille in no "
                 "live block), emulator functions %llu, OS %llu | sampler_start at %08x",
                 n, (unsigned)g_samp_other, pct(in_code), pct(in_code - kinds[1]), pct(ours), pct(os), (unsigned)(uintptr_t)&sampler_start);
    WHBLogPrintf("[olive] SAMPLE code area: live blocks %u, dropped blocks %u, trampoline %u, other %u", kinds[1], kinds[2],
                 kinds[3], kinds[4]);
    sample_threads(m, n);
    sample_callees(m, n);
    sample_guest_data(m, n);
    sample_sections(m, n, blocks);
    sample_ops(m, n);
    sample_words(m, n);
    // run key sampleblocks=<n>: how many of the most-sampled blocks to list (default 200; the full tail for coverage)
    log_top(blocks, "blocks", g_run_keys.count("sampleblocks") ? strtoul(g_run_keys["sampleblocks"].c_str(), nullptr, 10) : 200);
    sample_block_cycles(m, blocks);
    sample_lib_blocks(m, blocks);
    log_top(host, "host64", 640);  // most of the histogram, not only the top
    log_top(os_pc, "ospc", 24);
    log_top(os_lr, "oslr", 40);
    log_top(host_lr, "ourlr", 40);
    sample_os_time(m, n);
    sample_off_cpu_report(n);
    gsampler_report();
}
