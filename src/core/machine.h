// The emulated Xbox: guest memory map, XBE loading, threads and the high-level-emulated kernel (xboxkrnl).
#pragma once
#include <stdint.h>

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <array>
#include <vector>

#include "cpu/x86_interp.h"
#include "audio/ac97.h"
#include "core/usb.h"
#include "video/nv2a.h"
#include "core/vfs.h"
#include "hle/titles.h"

#include <functional>

namespace x86 { namespace jit { class Jit; } }

namespace olive {

// ---- guest memory map
constexpr uint32_t RAM_SIZE = 64u << 20;        // retail Xbox
constexpr uint32_t PAGE = 4096;
constexpr uint32_t CONTIG_BASE = 0x80000000u;   // contiguous memory: alias of physical RAM
constexpr uint32_t FB_APERTURE = 0xF0000000u;   // the NV2A frame-buffer aperture (BAR1): RAM again (D3DLOCK_TILED views)
constexpr uint32_t HLE_BASE = 0x8F000000u;      // emulator-owned: thunks, kernel data, KPCR, kernel pool
constexpr uint32_t HLE_SIZE = 4u << 20;
constexpr uint32_t THUNK_BASE = HLE_BASE;       // 4 bytes per kernel ordinal: ud2 + ordinal
constexpr uint32_t MAX_ORDINAL = 400;
constexpr uint32_t THUNK_THREAD_EXIT = THUNK_BASE + 4 * MAX_ORDINAL;  // return address of thread start routines
constexpr uint32_t THUNK_IRQ_DONE = THUNK_BASE + 4 * (MAX_ORDINAL + 1);  // return address of ISRs / DPCs
constexpr uint32_t KPCR_ADDR = HLE_BASE + 0x2000;
constexpr uint32_t KDATA_BASE = HLE_BASE + 0x3000;  // kernel data exports
constexpr uint32_t POOL_BASE = HLE_BASE + 0x10000;  // kernel pool (ETHREADs, ExAllocatePool)

// ---- kernel structure offsets (measured with nxdk's compiler against its xboxkrnl.h; tests/xbe/offsets)
namespace off {
constexpr uint32_t KPCR_ExceptionList = 0x00, KPCR_StackBase = 0x04, KPCR_StackLimit = 0x08, KPCR_Self = 0x18,
                   KPCR_SelfPcr = 0x1C, KPCR_Prcb = 0x20, KPCR_Irql = 0x24, KPCR_CurrentThread = 0x28,
                   KPCR_size = 0x290;
constexpr uint32_t DH_Type = 0, DH_SignalState = 4, DH_WaitListHead = 8, DH_size = 16;
constexpr uint32_t KTHREAD_StackBase = 28, KTHREAD_StackLimit = 32, KTHREAD_KernelStack = 36, KTHREAD_TlsData = 40,
                   KTHREAD_State = 44, KTHREAD_Priority = 50, KTHREAD_HasTerminated = 119, KTHREAD_size = 272;
constexpr uint32_t ETHREAD_CreateTime = 272, ETHREAD_ExitStatus = 288, ETHREAD_UniqueThread = 300,
                   ETHREAD_StartAddress = 304, ETHREAD_size = 320;
constexpr uint32_t KSEMAPHORE_Limit = 16;
constexpr uint32_t KMUTANT_OwnerThread = 24, KMUTANT_Abandoned = 28;
constexpr uint32_t CS_LockCount = 16, CS_RecursionCount = 20, CS_OwningThread = 24;
}  // namespace off

// dispatcher object types (DISPATCHER_HEADER.Type)
enum : uint8_t { EventNotificationObject = 0, EventSynchronizationObject = 1, MutantObject = 2, ProcessObject = 3,
                 QueueObject = 4, SemaphoreObject = 5, ThreadObject = 6, TimerNotificationObject = 8,
                 TimerSynchronizationObject = 9 };

struct XbeInfo {
    uint32_t base = 0, image_size = 0, entry = 0, thunk_table = 0, tls_dir = 0, stack_size = 0;
    std::string title;
    bool debug_keys = false;
    struct Section { std::string name; uint32_t vaddr, vsize; };
    std::vector<Section> sections;  // from the headers (the sampler attributes guest samples to them: D3D, DSOUND, .text ...)
};

struct Thread {
    x86::Cpu cpu;
    uint32_t ethread = 0;  // guest ETHREAD (KTHREAD at offset 0)
    uint32_t id = 0, handle = 0;
    uint32_t stack_lo = 0, stack_hi = 0;
    uint32_t seh = 0xFFFFFFFFu;  // fs:[0] while not running
    uint32_t spin_snap[14] = {};  // Machine::spin_skip: the state at the end of its last slice, and how often it repeated
    uint32_t spin_hits = 0;
    // user-mode APCs queued to this thread (I/O completion routines: NtReadFile / NtWriteFile ApcRoutine): routine,
    // context, IoStatusBlock. They run when the thread makes a user-mode alertable wait (that wait returns
    // STATUS_USER_APC). Not in save states.
    std::vector<std::array<uint32_t, 3>> user_apcs;
    bool terminated = false;
    uint8_t suspend = 0;  // suspend count (NtSuspendThread / NtResumeThread); runnable at 0
    bool yield = false;  // end the time slice (a contended lock is retried later)
    uint32_t cs_owner = 0;  // RtlEnterCriticalSection retried: the owner's ETHREAD (priority donation), 0 none
    // a kernel call that blocks (wait / delay) completes later
    enum class Wait { None, Delay, Any, All } wait = Wait::None;
    std::vector<uint32_t> wait_objs;
    bool wait_done = false;         // completed by an event pulse; wait_status holds the result
    uint32_t wait_status = 0;
    uint64_t wake_at = UINT64_MAX;  // virtual time in 100 ns units
    uint32_t pending_pop = 0;       // bytes to pop (return address + stdcall arguments) when the wait completes
    bool alertable = false;
    uint64_t executed = 0;  // instructions run (profiling; not in save states)
    uint64_t run_ticks = 0;  // T1 (profiling): core-1 time base ticks in jit->run for this thread
    uint32_t start_addr = 0, start_arg = 0;  // the guest start routine and its first argument (naming threads in reports)
    std::vector<uint32_t> kcalls;  // T1 (profiling, marker gthreads): kernel calls by ordinal
    int32_t base_increment = 0;  // KeSetBasePriorityThread: priority relative to the process base (8)
    int32_t priority = 8;        // scheduling priority (1..31); higher runs first
};

class Machine {
public:
    Machine();
    ~Machine();

    bool load_xbe(const uint8_t *data, size_t size, std::string &err);
    // runs until all threads end, HalReturnToFirmware, a fatal fault, or max_instructions
    int run(uint64_t max_instructions);
    // the same, resumable: returns false once the machine has stopped
    bool run_until(uint64_t max_instructions);
    // profiling with gpu.prof_clock (when set): kernel ticks, guest code (JIT / interpreter, with the MMIO it does),
    // kernel calls, scheduler loop iterations
    uint64_t tick_ticks = 0, cpu_ticks = 0, kcall_ticks = 0, sched_loops = 0, apu_ticks = 0;  // apu: the mixer
    uint64_t apu_frames = 0, apu_voices = 0;  // F3: mixer frames and voices advanced on this thread (PROF line)
    uint64_t kcall_ord_ticks[MAX_ORDINAL] = {};  // kcall_ticks by kernel export ordinal, and the calls
    uint32_t kcall_ord_calls[MAX_ORDINAL] = {};
    uint64_t file_reads = 0, file_read_bytes = 0, file_host_reads = 0;  // NtReadFile on host files, and the host reads
    uint64_t file_writes = 0, file_write_bytes = 0, file_extend_bytes = 0;  // NtWriteFile on host files; gaps zero-filled

    // output of DbgPrint and the emulator's own diagnostics
    void (*log)(const char *line) = nullptr;
    void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

    // ---- guest memory access (little-endian)
    x86::Memory mem;
    uint8_t *ptr(uint32_t addr, uint32_t len) { return mem.translate(addr, len); }
    // the physical address behind a guest address: the contiguous alias and low memory are identity, except the
    // XBE image when it is mapped to other pages (xbe_remap)
    uint32_t phys_of(uint32_t va) const
    {
        if ((va >> 28) == 0xF && (va & 0x0FFFFFFFu) < RAM_SIZE) return va & 0x0FFFFFFFu;  // the GPU aperture
        const uint32_t a = va & 0x7FFFFFFFu;
        if (xbe_remap && !(va & 0x80000000u) && a - xbe.base < xbe_span) return xbe_phys + (a - xbe.base);
        return a;
    }
    // XBE image on its own physical pages (high RAM) instead of identity at its base: titles that claim fixed
    // physical memory under their image (Halo: XPhysicalAlloc at 0x61000 and 0x3a6000). Per title / OLIVE_XBE_REMAP.
    bool xbe_remap = false;
    // the running title's profile (src/hle/titles.h; from the XBE certificate at load_xbe), nullptr: generic only
    const olive::hle::TitleProfile *title = nullptr;
    uint32_t title_id = 0;
    void install_title();  // the profile's natives and API skips into the JIT (load_xbe / enable_jit, whichever is later)
    int xbe_remap_force = -1;  // before load_xbe: 0 / 1 overrides the per-title choice (content marker xberemap)
    uint32_t xbe_phys = 0, xbe_span = 0;
    // after writing guest memory through ptr(): lets the JIT drop blocks compiled from those bytes
    void wrote(const uint8_t *h, uint32_t len) { if (mem.code_pages && len) mem.note_write(h, len); }
    uint8_t rd8(uint32_t a);
    uint16_t rd16(uint32_t a);
    uint32_t rd32(uint32_t a);
    void wr8(uint32_t a, uint8_t v);
    void wr16(uint32_t a, uint16_t v);
    void wr32(uint32_t a, uint32_t v);
    void wr64(uint32_t a, uint64_t v) { wr32(a, (uint32_t)v); wr32(a + 4, (uint32_t)(v >> 32)); }
    uint64_t rd64(uint32_t a) { return rd32(a) | (uint64_t)rd32(a + 4) << 32; }
    std::string rdstr(uint32_t a, size_t max = 4096);
    void zero(uint32_t a, uint32_t len);

    // ---- allocators
    // physical pages (top down); virt: the address is also used as a virtual one (identity), so with xbe_remap the
    // image's virtual range is skipped
    uint32_t phys_alloc(uint32_t size, uint32_t align, uint32_t lo = 0, uint32_t hi = RAM_SIZE, bool virt = false);
    void phys_free(uint32_t addr);
    uint32_t phys_size(uint32_t addr);
    uint32_t free_pages() const { uint32_t n = 0; for (uint8_t u : page_used_) n += !u; return n; }
    std::string page_map() const  // one character per 256 KB of RAM: '.' all free, '#' all used, '+' mixed
    {
        std::string s;
        for (size_t i = 0; i < page_used_.size(); i += 64) {
            unsigned u = 0;
            for (size_t j = i; j < i + 64 && j < page_used_.size(); j++) u += page_used_[j] != 0;
            s += u == 0 ? '.' : u == 64 ? '#' : '+';
        }
        return s;
    }
    bool phys_reserve(uint32_t addr, uint32_t size);
    uint32_t pool_alloc(uint32_t size);  // kernel pool (HLE area)
    void pool_free(uint32_t addr);
    uint32_t pool_size(uint32_t addr) const;  // 0 if addr does not start a pool block

    // ---- objects and handles
    uint32_t handle_new(uint32_t object);
    uint32_t handle_object(uint32_t handle);
    bool handle_close(uint32_t handle);

    // ---- threads
    Thread *create_thread(uint32_t stack_size, uint32_t tls_size, uint32_t start, uint32_t arg1, uint32_t arg2,
                          bool system_routine_call, bool suspended);
    Thread *cur = nullptr;
    std::vector<std::unique_ptr<Thread>> threads;
    Thread *apc_owner = nullptr;  // the thread whose user APCs are running (they run on irq_ctx_), see run_user_apcs
    bool debug_service(Thread &t);  // INT 2Dh (DbgPrint and friends) with no debugger attached
    void terminate_thread(Thread *t, uint32_t status);

    // ---- time
    // floor(x * num / den) for an x that mostly grows a little between calls, exact: a 32-bit step instead of a
    // 64-bit division (__udivdi3, ~5 % of core 1 in Bink videos with ~150 k scheduler loops a 5 s)
    struct StepDiv {
        uint32_t num, den;
        uint64_t x = 0, q = 0;
        uint32_t r = 0;  // x * num = q * den + r
        uint32_t lim = 0;  // the largest step that fits 32 bits (set at the first call)
        uint64_t at(uint64_t nx)
        {
            if (!lim) lim = (0xFFFFFFFFu - den) / num;
            if (nx >= x && nx - x <= lim) {
                const uint32_t a = r + (uint32_t)(nx - x) * num;
                q += a / den, r = a % den;
            } else {
                const uint64_t p = nx * num;
                q = p / den, r = (uint32_t)(p % den);
            }
            x = nx;
            return q;
        }
    };
    uint64_t instructions = 0;
    mutable StepDiv t100_{10, 733};  // 733 MHz, ~1 instruction/cycle
    uint64_t time_100ns() const { return boot_time + t100_.at(instructions); }
    StepDiv tick_ms_{1, 10000}, apu_due_{3, 20000};  // KeTickCount (100 ns -> ms); APU frames (x 48000 / 32 / 10^7)
    StepDiv acpi_{3579545, 10000000};  // the ACPI PM timer (QueryPerformanceCounter; Bink reads it often)
    bool spin_skip = false;      // skip guest time over busy waits (run_until); play modes only, tests keep exact timing
    bool wait_fast = true;       // a wait satisfied at the call returns without ending the slice (marker nowaitfast: off; console Halo intro 3.4x)
    bool count_kcalls = false;   // T1 (marker gthreads): Thread::kcalls filled
    bool gpu_pipeline = false;   // pipelined frames: skips may run ahead of the GPU thread by one frame (Nv2a::pipeline_skip_ok)
    uint64_t spin_skipped = 0;   // instructions of guest time skipped that way
    // idle skips and idle drains by the event the skip goes to: vblank, timer, audio / USB tick, a thread timeout (IDLE line)
    uint64_t idle_skip_n[4] = {}, idle_drain_n[4] = {};
    uint64_t boot_time = 0;

    // ---- hardware
    Nv2a gpu;
    Ac97 ac97;
    Ohci usb;  // USB0 with the gamepad on port 1
    bool stop_on_pcm = false;  // gate check pcm@N: stop once N samples were played
    struct Av {
        uint32_t mode = 0, format = 0, pitch = 0, fb = 0, saved = 0;
    } av;
    // connected interrupts by bus level (KINTERRUPT objects), queued DPCs (KDPC objects)
    std::map<uint32_t, uint32_t> interrupts;
    std::vector<uint32_t> dpc_queue;
    // armed kernel timers (KTIMER): due time (100 ns), period (ms, 0 = one-shot), DPC to queue (0 = none)
    struct Timer {
        uint64_t due = 0;
        uint32_t period_ms = 0, dpc = 0;
    };
    std::map<uint32_t, Timer> timers;
    uint64_t next_timer() const;  // earliest due time (UINT64_MAX if none)
    void fire_timers();           // signal expired timers, queue their DPCs, re-arm periodic ones
    // Asynchronous disc reads (marker asyncread). A disc read that needs the host file system goes to a host worker
    // (io_submit; none: read at once on this thread) and completes for the guest at a virtual time from a drive
    // model (1 ms + 16 MB/s), so guest-visible results do not depend on host speed. Meanwhile the guest runs: an
    // asynchronous handle gets STATUS_PENDING (the game waits on its event or polls the status block), a synchronous
    // one blocks only the calling thread. At the due time the emulator waits for the worker if it is still reading.
    struct HostRead {
        std::string path;
        uint64_t pos = 0;
        uint32_t len = 0;
        std::vector<uint8_t> data;
        int32_t got = -1;
        std::atomic<bool> done{false};
    };
    struct PendingRead {
        uint64_t due = 0, pos = 0;
        uint32_t file_id = 0, obj = 0, buf = 0, len = 0, iosb = 0, event = 0, apc = 0, apc_ctx = 0;
        Thread *t = nullptr;
        bool sync = false, ra = false;  // ra: a fill of the file's read-ahead window, then len bytes from it
        std::shared_ptr<HostRead> job;
    };
    bool async_reads = false;
    std::vector<PendingRead> pending_reads;
    std::function<void(std::shared_ptr<HostRead>)> io_submit;  // the frontend's worker; empty: read at once
    void (*io_wait)() = nullptr;                                // called while waiting for the worker
    uint64_t io_async_reads = 0, io_wait_ticks = 0, io_waits = 0;  // statistics (io_wait_ticks: prof_clock)
    // complete the pending reads due by upto (in issue order), and every one of file_id (0: none) at once
    void io_complete(uint64_t upto, uint32_t file_id = 0);
    // I/O manager: IRPs waiting for a device's StartIo (IoStartPacket while it is busy)
    std::map<uint32_t, std::deque<uint32_t>> io_queues;
    std::vector<uint8_t> hdd_part0;  // raw \Device\Harddisk0\Partition0 (partition table, config sectors), 512 KB
    struct Smbus {
        uint8_t regs[256][256] = {};  // last written value per device / register
        unsigned smc_ver_index = 0;
    } smbus;
    uint64_t next_vblank = 0, vblanks = 0;
    std::function<void(Machine &)> on_vblank;  // e.g. host screenshots
    std::function<void(Thread &)> on_step;     // before each interpreted instruction (host debugging; slow)
    // run a guest routine (ISR / DPC) to completion on the interrupt context; false on a fault
    bool call_guest(uint32_t fn, const std::vector<uint32_t> &args);
    bool call_guest_run(uint32_t fn, const std::vector<uint32_t> &args);  // call_guest without the timing
    uint64_t callg_ticks = 0, callg_n = 0;  // guest callbacks from the tick (prof_clock)
    uint32_t guest_ret = 0;  // EAX of the last call_guest
    void hardware_tick();
    void deliver_gpu_irq() { deliver_irq(3); }
    void deliver_irq(uint32_t level);  // run the ISR connected at this bus level
    void run_dpcs();
    uint32_t irql();               // the current IRQL (KPCR)
    void deliver_pending_irqs();
    uint32_t pending_irqs_ = 0;    // bus levels whose interrupt waits for a lower IRQL
    uint64_t quantum_end_ = 0;     // instruction count at which the running thread's time slice ends
    Thread *thread_of(uint32_t kthread);
    void mcpx_note(uint32_t addr, bool write);  // first access to an unemulated MCPX device
    uint32_t apu_read(uint32_t off, unsigned n);
    void apu_write(uint32_t off, unsigned n, uint32_t v);
    std::vector<uint32_t> apu_regs_ = std::vector<uint32_t>(0x20000, 0);
    bool apu_seen_ = false, gp_ack_logged_ = false;
    bool apu_irq_ = false;
    void apu_update_irq();
    void apu_voice_off(uint32_t v);
    // voice processor (apu.cpp): front-end methods, voice lists, the 32-sample frame mixer
    struct ApuVoice {  // per-voice state the hardware keeps outside the voice struct
        double frac = 0;  // resampling position between sample frames
        uint8_t ssl_index = 0, ssl_seg = 0;  // streams: the SSL (A / B) being played and its segment
        uint8_t ssl_count[2] = {0, 0};
        uint32_t ssl_base[2] = {0, 0};
        bool adpcm_valid = false;  // the decoded ADPCM block (not saved: decoded again)
        int32_t step_pitch = INT32_MIN;  // G4: the pitch step_val was computed for (not saved: computed again)
        double step_val = 1.0;
        uint32_t adpcm_block = 0, adpcm_stream_page = 0;
        int16_t adpcm[2][65] = {};
        struct Fetch {  // the sample layout for this frame (voice_fetch_setup; not saved)
            bool ok = false, stream = false;
            uint32_t container = 0, ssize = 0, spb = 1, ch = 1, base = 0, phys = 0, len = 0, sge = 0;
            uint32_t page = ~0u;  // the 4 KB page cached in host
            const uint8_t *host = nullptr;
            // A1 (apu_capture): the sample bytes a job reads, copied when the walk ran (core 1): up to 4 runs of
            // bytes by fetch offset, stored in the job's cap[] (cap_base set by voice_render). The hardware reads
            // sample memory at frame time; the core-0 render runs up to 32 frames later, after the game rewrote it
            uint8_t ncap = 0;
            uint32_t cap_lo[4] = {};
            uint16_t cap_len[4] = {}, cap_off[4] = {};
            const uint8_t *cap_base = nullptr;
        } f;
    };
    std::map<uint32_t, ApuVoice> apu_voices_;
    struct MixTrace { float peak = 0, env = 0, gain[32] = {}; uint32_t frames = 0; };  // OLIVE_TRACE_APUMIX
    std::map<uint32_t, MixTrace> mix_trace_;
    uint32_t mix_frames_ = 0;
    float mix_peak_ = 0;
    uint64_t apu_frames_ = 0;  // 32-sample frames run (XGSCNT)
    uint32_t apu_ssl_page_ = 0, apu_sge_handle_ = 0;
    std::vector<int16_t> apu_out;  // mixed output (L, R interleaved, 48 kHz) not yet taken by the host
    bool apu_keep_output = false;  // host sink attached: collect samples in apu_out
    uint64_t apu_words = 0, apu_nonzero = 0, apu_hash_limit = 0;  // samples mixed; FNV-1a over the first apu_hash_limit
    uint32_t apu_hash = 2166136261u;
    uint32_t apu_rd32(uint32_t pa);
    void apu_wr32(uint32_t pa, uint32_t v);
    uint32_t voice_addr(uint32_t v) const;
    void apu_notify(uint32_t v, unsigned n);
    uint32_t voice_link(uint32_t v);
    void set_voice_link(uint32_t v, uint32_t next);
    void voice_unlink(uint32_t v);
    void voice_on(uint32_t arg);
    void voice_release(uint32_t v);
    void apu_method(uint32_t m, uint32_t arg);
    void voice_fetch_setup(uint32_t va, ApuVoice &st);
    bool voice_sample(ApuVoice &st, uint32_t n, float out[2]);
    float voice_envelope(uint32_t v, uint32_t va);
    void voice_mix(uint32_t v, float mix[32][32], float out[32][2]);
    uint32_t apu_mp_bins_ = 0, apu_mp_seen_ = 0;  // mixbins multipass voices read (last frame, this frame)
    void apu_frame();
    // the mix split in two (checklist N4, scratch/xbox-apu-core0-design.md): voice_advance changes the guest-visible voice
    // state exactly as voice_mix and records what the samples need; voice_render does voice_mix's sample work from that.
    // apu_split = true: apu_frame uses the pair (the same output); later the render side moves to core 0
    struct VoiceJob {
        uint32_t v = 0;
        uint8_t kind = 0;  // 0 nothing mixed (ended at once), 1 samples, 2 multipass (reads a mixbin)
        uint8_t nsamp = 0;  // output samples written before the walk ended (the rest stay 0)
        uint8_t mp_bin = 0;
        bool mp_clear = false, stereo = false;
        uint32_t epoch = 0;  // apu_epoch_ when the job started (a change: the render side's ADPCM cache is stale)
        uint8_t fetch_idx[32] = {};  // which fetch setup each sample uses
        uint8_t reset_at[32] = {};   // 1: the ADPCM cache was invalidated before this sample (a new segment)
        uint8_t b_ok[32] = {};
        uint32_t a_idx[32] = {}, b_idx[32] = {};
        double frac[32] = {};
        ApuVoice::Fetch fetch[8];  // the fetch setups the frame crossed (segment changes; capped: later ones reuse the last)
        uint8_t nfetch = 0;
        unsigned bins[8] = {};
        float gain[8] = {};
        uint32_t mp_bins = 0;  // apu_mp_bins_ during this frame (routes into bins a multipass voice reads)
        // E1 (voice_fast2): a frame with no end, loop point, segment change or invalid fetch inside it: the per-sample
        // arrays above are not written; voice_render regenerates them from the start position and the step (the same
        // double arithmetic as voice_advance's walk), fetch 0 throughout, every b valid
        bool gen = false;
        bool gen_loop = false;  // K1 (voice_loopfast): a looping buffer's frame that crosses its end: wrap to lbo past ebo
        uint32_t cbo0 = 0, ebo = 0, lbo = 0;
        double frac0 = 0, step = 0;
        static constexpr unsigned CAP_MAX = 1536;  // A1: captured sample bytes (MvC2's mix voice: 132 a frame)
        uint16_t cap_used = 0;
        uint8_t cap[CAP_MAX];
    };
    bool apu_capture = true;  // A1 (marker noapucapture): jobs carry their sample bytes (voice_advance copies them)
    uint64_t apu_cap_jobs = 0, apu_cap_bytes = 0, apu_cap_full = 0;  // core 1: jobs captured, bytes, runs that did not fit
    uint64_t apu_cap_miss = 0;  // render side: bytes read live from guest memory although the job was captured
    void voice_capture(VoiceJob &j, uint8_t k, uint32_t n0, uint32_t n1);  // sample indices n0..n1 of fetch k
    bool apu_split = false;
    // K data: voice frames by fast-path outcome: 0 taken, 1 fast path off, 2 no valid fetch, 3 pitch step >= 4096,
    // 4 a loop point inside the frame, 5 the end inside the frame (one-shot), 6 a stream segment end inside the frame
    uint64_t apu_gen_why[7] = {};
    bool voice_fast = true;  // G4 (marker novoicefast): voice_advance reads the voice block through one pointer, the pitch step reused
    bool voice_fast2 = true; // E1 (marker noapufast2): plain frames leave the per-sample index arrays to voice_render (core 0)
    bool voice_loopfast = true;  // K1 (marker noapuloopfast): frames that wrap at a loop point take the E1 path too
    std::vector<VoiceJob> apu_jobs_;
    std::map<uint32_t, uint32_t> apu_epoch_;  // per voice: bumped at voice on and when a segment change drops the ADPCM cache
    struct RenderVoice { uint32_t epoch = ~0u; ApuVoice rs; };
    std::map<uint32_t, RenderVoice> apu_render_;
    void voice_advance(uint32_t v, VoiceJob &j);
    void voice_render(const VoiceJob &j, float mix[32][32], float out[32][2]);
    void apu_output(const float out[32][2], std::vector<int16_t> *dst);  // the folded mix -> 16-bit samples, hash, counters
    // step 2: a host thread renders (apu_handoff takes the frame's jobs: true = taken; it swaps the vector, so the
    // emulator keeps reusing capacity). apu_render_frame is what that thread runs, in frame order
    std::function<bool(std::vector<VoiceJob> &)> apu_handoff;
    void apu_render_frame(const std::vector<VoiceJob> &jobs, std::vector<int16_t> *dst);
    void apu_tick(uint64_t now);
    uint8_t *phys_ptr(uint32_t pa, uint32_t len);  // guest physical -> host (RAM, or the HLE pool window)
    // port I/O (IN / OUT): ACPI PM block at 0x8000 (timer at 0x8008, GPIO 0x80C0-0x80DF); anything else is logged
    uint32_t port_in(uint16_t port, int size);
    void port_out(uint16_t port, int size, uint32_t val);
    uint8_t gpio_[32] = {};
    std::map<uint16_t, bool> ports_seen_;
    bool screenshot_ppm(const char *path);
    void overlay_pixel(const Nv2a::Overlay &ov, uint32_t dx, uint32_t dy, uint8_t rgb[3]);  // PVIDEO, for screenshots
    // displayed image: guest pointer, width, height, pitch, bytes per pixel (false if no mode is set)
    bool display(uint32_t &addr, unsigned &w, unsigned &h, unsigned &pitch, unsigned &bpp);
    uint32_t display_hash();  // FNV-1a over the visible pixels (host vs console comparison)

    // ---- object namespace: symbolic links (lower-case name -> target), e.g. "\\??\\d:" -> "\\Device\\CdRom0"
    std::map<std::string, std::string> symlinks;
    Vfs vfs;  // file systems (xbox/vfs.h)
    std::string host_path_of(const std::string &guest);  // "d:\\x.bik" or an NT path -> host path ("" if none)
    bool trace_io = false;  // log every file open (gate option trace=io)

    // ---- CPU engine: the interpreter, or the tier-1 JIT (PowerPC hosts) with the same results and counts
    std::unique_ptr<x86::jit::Jit> jit;
    bool enable_jit();  // false on non-PowerPC hosts or if the code area is unavailable
    // fastmem (olive A, wiiu only): the host buffers a window aliases, and the window itself (set before enable_jit:
    // guest RAM at +0, the HLE pool at +0x0F000000); the JIT then reaches guest RAM through it (Jit::set_rram)
    uint8_t *ram_host() const { return ram_base_; }
    uint8_t *hle_host() const { return hle_base_; }
    uint8_t *fast_window = nullptr;
    // H1 window views (marker nofmviews): the platform maps window [off, off + size) of the virtual view onto RAM
    // [ram_off, ...) in 128 KB granules (false: not possible); used for the remapped XBE image with fastmem
    std::function<bool(uint32_t off, uint32_t ram_off, uint32_t size)> fast_remap;
    bool fm_views = true;
    bool cs_donate = true;  // marker nocsdonate: a thread retrying a contended critical section runs its owner first
    void xbe_window();  // the JIT's view of a remapped XBE: window views, else the exclude window

    // ---- state
    XbeInfo xbe;
    bool stopped = false;
    int exit_code = 0;

    // kernel call plumbing (kernel.cpp)
    void kernel_call(Thread &t, uint32_t ordinal);
    // fast kernel calls (Jit::set_kcall, marker nokcallfast): whitelisted handlers that never run guest code, run from
    // the JIT's dispatcher without leaving it (same order and time as run_until's path: hashes unchanged)
    int kcall_fast(x86::Cpu &c, uint32_t ordinal, uint64_t ran);
    bool kcall_fast_on = true;
    std::vector<uint8_t> kcall_fast_ok_;
    bool wait_satisfied(Thread &t, uint32_t &status);
    void finish_call(Thread &t, uint32_t eax, uint32_t pop_bytes);

    // save states (savestate.cpp): the whole machine in one file; load after load_xbe of the same title
    bool save_state(const char *path, std::string &err);
    bool load_state(const char *path, std::string &err);
    template <class A> void state(A &a);

private:
    uint32_t mcpx_seen_ = 0;
    // 128 KB: guest RAM and the HLE pool start on a mapping block (fastmem aliases them into one window, OSMapMemory)
    static constexpr uint32_t RAM_ALIGN = 0x20000;
    std::vector<uint8_t> ram_, hle_;
    uint8_t *hle_base_ = nullptr;  // the HLE pool (HLE_SIZE + 16 bytes), RAM_ALIGN-aligned inside hle_
    uint8_t *ram_base_ = nullptr;  // RAM_ALIGN-aligned start of guest RAM inside ram_
    std::vector<uint8_t> page_used_;               // per 4 KB physical page: 0 free, 1 used
    std::map<uint32_t, uint32_t> phys_blocks_;     // start -> size
    std::map<uint32_t, uint32_t> pool_blocks_;
    uint32_t pool_top_ = POOL_BASE;
    std::map<uint32_t, uint32_t> handles_;
    uint32_t next_handle_ = 0x100;
    uint32_t next_thread_id_ = 1;
    std::unique_ptr<Thread> irq_ctx_;
    size_t rr_ = 0;

    void switch_to(Thread *t);
    void attach_cpu(x86::Cpu &c);  // memory, port I/O and MSR callbacks of a guest CPU
    void setup_kernel_data();
};

}  // namespace olive
