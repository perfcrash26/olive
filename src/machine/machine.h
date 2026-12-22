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
#include "hw/ac97/ac97.h"
#include "hw/apu/apu.h"
#include "common/prof.h"
#include "common/stepdiv.h"
#include "hw/device.h"
#include "hw/mcpx/pm.h"
#include "hw/smbus/smbus.h"
#include "hw/usb/ohci.h"
#include "hw/nv2a/nv2a.h"
#include "host/fs/vfs.h"
#include "titles/title.h"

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
    struct Section { std::string name; uint32_t vaddr, vsize, flags; };  // flags: the header's (4 = executable)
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
    // the profiling clock (common/prof.h; null: off), set once by the frontend: the machine's and the GPU's timers
    prof::Clock prof_clock = nullptr;
    void set_prof_clock(prof::Clock c) { prof_clock = c, gpu.prof_clock = c; }
    // profiling (with prof_clock): kernel ticks, guest code (JIT / interpreter, with the MMIO it does), kernel calls,
    // scheduler loop iterations
    uint64_t tick_ticks = 0, cpu_ticks = 0, kcall_ticks = 0, sched_loops = 0, apu_ticks = 0;  // apu: the APU's tick (mixer)
    uint64_t kcall_ord_ticks[MAX_ORDINAL] = {};  // kcall_ticks by kernel export ordinal, and the calls
    uint32_t kcall_ord_calls[MAX_ORDINAL] = {};
    uint64_t file_reads = 0, file_read_bytes = 0, file_host_reads = 0;  // NtReadFile on host files, and the host reads
    uint64_t file_writes = 0, file_write_bytes = 0, file_extend_bytes = 0;  // NtWriteFile on host files; gaps zero-filled

    // output of DbgPrint and the emulator's own diagnostics
    void (*log)(const char *line) = nullptr;
#if OLIVE_RELEASE  // release builds: no log lines (common/log.h)
    template <class... A> void logf(const char *, A &&...) {}
#else
    void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#endif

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
    // physical memory under their image (profile quirk Q_XBE_REMAP). Per title / OLIVE_XBE_REMAP.
    bool xbe_remap = false;
    // the running title's profile (src/titles/title.h; from the XBE certificate at load_xbe), nullptr: generic only
    const olive::titles::TitleProfile *title = nullptr;
    uint32_t title_id = 0;
    void install_title();  // the profile's natives and API skips into the JIT (load_xbe / enable_jit, whichever is later), its GPU trap list
    // library natives found by their code in the loaded XBE (src/hle: Bink 1, bink_detect), installed after the
    // title's by install_title; detect_libraries runs in load_xbe once the sections are in memory
    std::vector<x86::jit::NativeDesc> lib_natives;
    void detect_libraries();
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

    // ---- time (guest time is the instruction count: 733 MHz, ~1 instruction / cycle)
    uint64_t instructions = 0;
    mutable StepDiv t100_{10, 733};  // 733 MHz, ~1 instruction/cycle
    uint64_t time_100ns() const { return boot_time + t100_.at(instructions); }
    StepDiv tick_ms_{1, 10000};  // KeTickCount (100 ns -> ms)
    bool spin_skip = false;      // skip guest time over busy waits (run_until); play modes only, tests keep exact timing
    bool gpu_pipeline = false;   // pipelined frames: skips may run ahead of the GPU thread by one frame (Nv2a::pipeline_skip_ok)
    uint64_t spin_skipped = 0;   // instructions of guest time skipped that way
    // idle skips and idle drains by the event the skip goes to: vblank, timer, audio / USB tick, a thread timeout (IDLE line)
    uint64_t idle_skip_n[4] = {}, idle_drain_n[4] = {};
    uint64_t boot_time = 0;

    // ---- hardware
    Nv2a gpu;
    Ac97 ac97;
    Ohci usb;  // USB0 with the gamepad on port 1
    Apu apu;   // the voice processor and mixer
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
    // (kern::io_complete completes them)
    // I/O manager: IRPs waiting for a device's StartIo (IoStartPacket while it is busy)
    std::map<uint32_t, std::deque<uint32_t>> io_queues;
    std::vector<uint8_t> hdd_part0;  // raw \Device\Harddisk0\Partition0 (partition table, config sectors), 512 KB
    Smbus smbus;  // SMC, temperature sensor, video encoder (hw/smbus)
    uint64_t next_vblank = 0, vblanks = 0;
    std::function<void(Machine &)> on_vblank;  // e.g. host screenshots
    std::function<void(Thread &)> on_step;     // before each interpreted instruction (host debugging; slow)
    std::function<uint64_t(Thread &, uint64_t)> jit_run;  // host testing: runs a slice in place of jit->run (OLIVE_JIT_CHECK)
    // run a guest routine (ISR / DPC) to completion on the interrupt context; false on a fault
    bool call_guest(uint32_t fn, const std::vector<uint32_t> &args);
    bool call_guest_run(uint32_t fn, const std::vector<uint32_t> &args);  // call_guest without the timing
    uint64_t callg_ticks = 0, callg_n = 0;  // guest callbacks from the tick (prof_clock)
    uint32_t guest_ret = 0;  // EAX of the last call_guest
    void hardware_tick();
    void deliver_gpu_irq() { deliver_irq(Nv2a::IRQ); }
    void deliver_irq(uint32_t level);  // run the ISR connected at this bus level
    void run_dpcs();
    uint32_t irql() { return rd8(KPCR_ADDR + off::KPCR_Irql); }  // the current IRQL (KPCR)
    void deliver_pending_irqs();
    uint32_t pending_irqs_ = 0;    // bus levels whose interrupt waits for a lower IRQL
    uint64_t quantum_end_ = 0;     // instruction count at which the running thread's time slice ends
    Thread *thread_of(uint32_t kthread);
    void mcpx_note(uint32_t addr, bool write);  // first access to an unemulated MCPX device
    uint8_t *phys_ptr(uint32_t pa, uint32_t len);  // guest physical -> host (RAM, or the HLE pool window)
    // port I/O (IN / OUT): the ACPI PM block (pm); anything else is logged
    Pm pm;
    uint32_t port_in(uint16_t port, int size);
    void port_out(uint16_t port, int size, uint32_t val);
    std::map<uint16_t, bool> ports_seen_;
    bool screenshot_ppm(const char *path);
    void overlay_pixel(const Nv2a::Overlay &ov, uint32_t dx, uint32_t dy, uint8_t rgb[3]);  // PVIDEO, for screenshots
    // displayed image: guest pointer, width, height, pitch, bytes per pixel (false if no mode is set)
    bool display(uint32_t &addr, unsigned &w, unsigned &h, unsigned &pitch, unsigned &bpp);
    uint32_t display_hash();  // FNV-1a over the visible pixels (host vs console comparison)

    // ---- object namespace: symbolic links (lower-case name -> target), e.g. "\\??\\d:" -> "\\Device\\CdRom0"
    std::map<std::string, std::string> symlinks;
    Vfs vfs;  // file systems (host/fs/vfs.h)
    bool trace_io = false;  // log every file open (gate option trace=io)

    // ---- CPU engine: the interpreter, or the tier-1 JIT (PowerPC hosts) with the same results and counts
    std::unique_ptr<x86::jit::Jit> jit;
    bool enable_jit();  // false on non-PowerPC hosts or if the code area is unavailable
    // fastmem (olive A, wiiu only): the host buffers a window aliases, and the window itself (set before enable_jit:
    // guest RAM at +0, the HLE pool at +0x0F000000); the JIT then reaches guest RAM through it (Jit::set_rram)
    uint8_t *ram_host() const { return ram_base_; }
    uint8_t *hle_host() const { return hle_base_; }
    uint8_t *fast_window = nullptr;
    bool fast_mirror_hole = false;  // window + 0x80000000 .. 0x8FFFFFFF is unmapped (Jit::fm_direct needs it)
    // H1 window views: the platform maps window [off, off + size) of the virtual view onto RAM
    // [ram_off, ...) in 128 KB granules (false: not possible); used for the remapped XBE image with fastmem
    std::function<bool(uint32_t off, uint32_t ram_off, uint32_t size)> fast_remap;
    void xbe_window();  // the JIT's view of a remapped XBE: window views, else the exclude window

    // ---- state
    XbeInfo xbe;
    bool stopped = false;
    int exit_code = 0;

    // the kernel's entry points are kernel/kernel.h; its whitelist of fast calls (kern::call_fast) per ordinal
    std::vector<uint8_t> kcall_fast_ok_;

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
    // run_until's parts (machine.cpp; inlined into it)
    __attribute__((always_inline)) inline Thread *pick_thread(uint64_t &soonest);  // soonest: the earliest thread timeout
    __attribute__((always_inline)) inline bool idle_skip(uint64_t wake, uint64_t max_instructions);
    __attribute__((always_inline)) inline void run_slice(Thread *next, uint64_t (*clk)());
    __attribute__((always_inline)) inline void report_fault(Thread &th);
    __attribute__((always_inline)) inline void spin_check(Thread *next, uint64_t max_instructions);
    void attach_cpu(x86::Cpu &c);  // memory, port I/O and MSR callbacks of a guest CPU (bus.cpp)
    void map_devices();            // the devices' MMIO windows (bus.cpp)
};

}  // namespace olive
