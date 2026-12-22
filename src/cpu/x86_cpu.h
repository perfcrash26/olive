// x86-32 guest CPU state and guest memory access (little-endian guest on any host).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

namespace x86 {

enum Reg { EAX, ECX, EDX, EBX, ESP, EBP, ESI, EDI };
constexpr unsigned ES = 0, CS = 1, SS = 2, DS = 3, FS = 4, GS = 5, SEG_NONE = 7;

constexpr uint32_t F_CF = 1u << 0, F_PF = 1u << 2, F_AF = 1u << 4, F_ZF = 1u << 6, F_SF = 1u << 7,
                   F_TF = 1u << 8, F_IF = 1u << 9, F_DF = 1u << 10, F_OF = 1u << 11, F_NT = 1u << 14,
                   F_RF = 1u << 16, F_AC = 1u << 18, F_ID = 1u << 21;
constexpr uint32_t F_ARITH = F_CF | F_PF | F_AF | F_ZF | F_SF | F_OF;
constexpr uint32_t F_POPF_MASK = F_ARITH | F_TF | F_IF | F_DF | F_NT | F_AC | F_ID;  // POPF-writable (ring 0, IOPL kept)

enum class Fault : uint8_t {
    None,
    DE,      // divide error
    UD,      // invalid opcode
    GP,      // general protection
    PF,      // memory access outside mapped guest memory
    BP,      // INT3
    INT,     // INT n (int_no)
    HLT,     // HLT executed
    UNIMPL,  // decoded but not implemented yet
};

static inline uint16_t bswap16(uint16_t v) { return (uint16_t)((v >> 8) | (v << 8)); }
static inline uint32_t bswap32(uint32_t v) { return __builtin_bswap32(v); }

// Little-endian loads/stores from host memory; on a big-endian host these compile to lhbrx/lwbrx/sthbrx/stwbrx.
static inline uint16_t ld16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = bswap16(v);
#endif
    return v; }
static inline uint32_t ld32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4);
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = bswap32(v);
#endif
    return v; }
static inline void st16(uint8_t *p, uint16_t v) {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = bswap16(v);
#endif
    memcpy(p, &v, 2); }
static inline void st32(uint8_t *p, uint32_t v) {
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = bswap32(v);
#endif
    memcpy(p, &v, 4); }

// Guest memory: a few linear regions backed by host buffers. The Xbox build maps 64 MB RAM (+ MMIO hooks later).
struct Memory {
    struct Region { uint32_t base, size; uint8_t *host; };
    Region regions[8];
    int nregions = 0;

    void map(uint32_t base, uint32_t size, uint8_t *host) { regions[nregions++] = {base, size, host}; }
    // a region looked up before the existing ones (an exception inside a larger mapping)
    void map_front(uint32_t base, uint32_t size, uint8_t *host)
    {
        for (int i = nregions++; i > 0; i--) regions[i] = regions[i - 1];
        regions[0] = {base, size, host};
    }
    // memory-mapped I/O: accesses outside the RAM regions that fall in an MMIO window go to callbacks
    struct Mmio {
        uint32_t base, size;
        void *ctx;
        uint32_t (*read)(void *ctx, uint32_t addr, unsigned size);
        void (*write)(void *ctx, uint32_t addr, unsigned size, uint32_t val);
    };
    Mmio mmios[8];
    void *io_ctx = nullptr;  // passed back through Cpu::mem to the port I/O callbacks
    int nmmio = 0;
    void map_mmio(const Mmio &m) { mmios[nmmio++] = m; }
    const Mmio *find_mmio(uint32_t addr) const
    {
        for (int i = 0; i < nmmio; i++)
            if (addr - mmios[i].base < mmios[i].size) return &mmios[i];
        return nullptr;
    }

    // JIT code watch: one byte per 4 KB page of [code_base, code_base + code_size) (guest RAM), nonzero when a
    // compiled block was translated from that page. Writers call note_write so stale blocks are dropped.
    uint8_t *code_base = nullptr, *code_pages = nullptr;
    uint32_t code_size = 0;
    void (*code_write)(void *ctx, uint32_t ram_offset, uint32_t len) = nullptr;
    void *code_ctx = nullptr;
    void note_write(const uint8_t *h, uint32_t len)
    {
        uint32_t off = (uint32_t)(h - code_base);
        if (!code_pages || off >= code_size) return;
        if (code_pages[off >> 12] || code_pages[(off + len - 1) >> 12]) code_write(code_ctx, off, len);
    }

    // nativecheck's private view (jit/natives.cpp): called with each host pointer translate hands out, it fills the
    // pages behind it on first touch. Null everywhere else
    uint8_t *(*touch)(void *ctx, uint8_t *h, uint32_t len) = nullptr;
    void *touch_ctx = nullptr;

    // host pointer for [addr, addr+len) if it lies inside one region, else nullptr
    uint8_t *translate(uint32_t addr, uint32_t len) const {
        for (int i = 0; i < nregions; i++) {
            const Region &r = regions[i];
            uint32_t off = addr - r.base;
            if (off < r.size && len <= r.size - off) return __builtin_expect(touch != nullptr, 0) ? touch(touch_ctx, r.host + off, len) : r.host + off;
        }
        return nullptr;
    }
};

// x87 register: 64-bit significand with explicit integer bit, sign + 15-bit exponent
struct F80 {
    uint64_t sig;
    uint16_t se;
};

struct Fpu {
    F80 st[8];       // physical registers R0-R7; ST(i) = st[(top + i) & 7]
    uint16_t cw;     // control word
    uint16_t sw;     // status word without TOP (bits 11-13 kept 0)
    uint8_t top;
    uint8_t empty;   // bit per physical register
    uint16_t fop;    // last instruction pointers (FSTENV/FSAVE/FXSAVE)
    uint16_t fcs, fds;
    uint32_t fip, fdp;
};

struct Cpu {
    uint32_t r[8];
    uint32_t eip;
    uint32_t eflags;  // bit 1 always set
    // JIT lazy flags (cpu/jit/jit.h): kind 0 = eflags is current; the interpreter never sees a pending record
    uint32_t lf_kind, lf_a, lf_b, lf_r;
    uint16_t sel[6];
    uint32_t segbase[6];  // flat on Xbox except FS (KPCR/TIB)
    uint32_t cr[5];
    uint64_t tsc;
    Fpu fpu;
    uint32_t xmm[8][4];  // SSE registers (lane 0 = low dword)
    uint32_t mxcsr;

    Memory *mem;

    // result of the last step()
    Fault fault;
    uint8_t int_no;
    uint32_t fault_addr;
    // what the last instruction left architecturally undefined (tests compare with these masked out)
    uint32_t undef_flags;
    uint8_t undef_regs;  // bit per GPR whose value is undefined
    bool undef_mem;      // the memory result is undefined (16-bit SHLD/SHRD with count > 16)
    uint16_t undef_fsw;  // x87 status bits left undefined
    uint8_t approx_st;   // bit per ST(i) holding an approximate result (transcendentals computed via double)
    uint8_t undef_st;    // bit per ST(i) whose value is architecturally undefined
    uint32_t approx_xmm; // bit per XMM lane (reg * 4 + lane) holding an approximate result (RCPPS/RSQRTPS)

    // port I/O (Xbox kernel drivers; games almost never) - may be null
    uint32_t (*io_in)(Cpu *, uint16_t port, int size) = nullptr;
    void (*io_out)(Cpu *, uint16_t port, int size, uint32_t val) = nullptr;
    // model-specific registers (ring 0): return false for an unknown MSR (-> #GP)
    bool (*rdmsr)(Cpu *, uint32_t index, uint64_t *val) = nullptr;
    bool (*wrmsr)(Cpu *, uint32_t index, uint64_t val) = nullptr;

    void reset() {
        memset(this, 0, offsetof(Cpu, mem));
        eflags = 2;
        fpu.cw = 0x037F;  // FNINIT state
        fpu.empty = 0xFF;
        mxcsr = 0x1F80;
    }
};

}  // namespace x86
