// Compile guest blocks of an XBE with the JIT (console settings) and write each block's generated code:
//   jit_dump <default.xbe> <eip-hex>...    -> /tmp/dump-<eip>.bin (PowerPC words) + one summary line per block
// The XBE's sections are copied to their virtual addresses in a 64 MB RAM at guest 0 (no XBE remap: guest image
// accesses take the plain inline path here, where the console adds the remap delta). Each block runs once from a
// zeroed register file (so it is compiled), with a small budget.
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "jit/jit.h"
#include "cpu/x86_cpu.h"

// OLIVE_DUMP_FASTMEM=1 (review 12, bet A): the console's code shape: guest RAM in a memfd behind a 256 MB fastmem window
// (as tests/ppc/jit_fuzz OLIVE_FUZZ_FASTMEM), code protection on (W5 bare stores); unmapped window accesses resume
// in their slow path from this handler, as the console's DSI handler does
static x86::jit::Jit *g_dj;
static void dump_segv(int, siginfo_t *, void *uc)
{
    ucontext_t *u = (ucontext_t *)uc;
    unsigned long *gr = (unsigned long *)u->uc_mcontext.uc_regs->gregs;
    const uint32_t stub = g_dj ? g_dj->fault_stub((uint32_t)gr[32]) : 0;
    if (!stub) _exit(3);
    g_dj->note_fault((uint32_t)gr[32]);
    gr[32] = stub;
}
static void no_protect(void *, uint32_t, bool) {}
static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: jit_dump default.xbe eip...\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> x;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) x.insert(x.end(), buf, buf + n);
    fclose(f);
    const uint32_t RAM = 64u << 20;
    static uint8_t ram_static[(64u << 20) + 64];
    uint8_t *ram = ram_static, *win = nullptr;
    const bool fm = getenv("OLIVE_DUMP_FASTMEM") != nullptr;
    if (fm) {
        const int fd = memfd_create("olive-ram", 0);
        if (fd < 0 || ftruncate(fd, RAM) != 0) return 2;
        ram = (uint8_t *)mmap(nullptr, RAM, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        win = (uint8_t *)mmap(nullptr, 0x10000000u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (ram == MAP_FAILED || win == MAP_FAILED || mmap(win, RAM, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED) return 2;
        struct sigaction sa;
        memset(&sa, 0, sizeof sa);
        sa.sa_sigaction = dump_segv;
        sa.sa_flags = SA_SIGINFO | SA_NODEFER;
        sigaction(SIGSEGV, &sa, nullptr);
        sigaction(SIGBUS, &sa, nullptr);
    }
    const uint32_t base = le32(&x[0x104]), nsec = le32(&x[0x11C]), sec = le32(&x[0x120]);
    for (uint32_t i = 0; i < nsec; i++) {
        const uint8_t *h = &x[sec - base + i * 0x38];
        const uint32_t va = le32(h + 4), raw = le32(h + 12), rsize = le32(h + 16);
        if (va + (uint64_t)rsize <= RAM && raw + (uint64_t)rsize <= x.size()) memcpy(ram + va, &x[raw], rsize);
    }
    x86::Memory mem;
    mem.map(0, RAM, ram);
    mem.map(0x80000000u, RAM, ram);
    static x86::jit::Jit jit;
    if (!jit.init(mem, ram, 0, RAM, 8u << 20)) { fprintf(stderr, "jit init failed\n"); return 2; }
    if (fm) {
        g_dj = &jit;
        jit.set_rram(win);
        jit.set_code_protect(no_protect, nullptr);
        printf("jit_dump: fastmem window, code protection on (the console's code shape)\n");
    }
    // the console runner's settings (wiiu/olive: C x87 path + x87 runs, slice overrun)
    jit.x87_runs = true;
    jit.overrun = true;
    for (int a = 2; a < argc; a++) {
        const uint32_t eip = (uint32_t)strtoul(argv[a], nullptr, 16);
        static x86::Cpu c;
        memset(&c, 0, sizeof c);
        c.eflags = 2;
        c.r[4] = RAM - 0x10000;  // esp
        c.eip = eip;
        c.mem = &mem;
        jit.flush_all();  // each block compiled fresh (a successor compiled by an earlier run would not dump)
        jit.dump_eip = eip;
        remove("/tmp/jitdump.bin");
        jit.run(c, 16);
        char path[64];
        snprintf(path, sizeof path, "/tmp/dump-%08x.bin", eip);
        FILE *d = fopen("/tmp/jitdump.bin", "rb");
        if (!d) { printf("BLOCK %08x not compiled\n", eip); continue; }
        fseek(d, 0, SEEK_END);
        const long words = ftell(d) / 4;
        fclose(d);
        rename("/tmp/jitdump.bin", path);
        uint32_t ni = 0, end = 0;
        jit.block_info(eip, ni, end);
        printf("BLOCK %08x %ld words %u insns end %08x\n", eip, words, ni, end);
    }
    return 0;
}
