// The console's fastmem window on a PPC Linux host, for tests (jit_fuzz, funit_op_test): the JIT's RAM is a memfd
// seen through a 256 MB window (RAM at +0). With views (H1): [FW_VLO, FW_VHI) also maps RAM FW_VRAM, and the
// physical view at +0x08000000 maps RAM again. Unmapped window accesses fault; the handler resumes them in the
// access's slow path, as the console's DSI handler does. One window per process.
#pragma once
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include "jit/jit.h"

static const uint32_t FW_VLO = 0x400000, FW_VHI = 0x600000, FW_VRAM = 0xA00000;
static x86::jit::Jit *g_fw_jit;
static uint8_t *g_fw_win;
static unsigned long g_fw_mirror_faults;
static inline void fw_no_protect(void *, uint32_t, bool) {}  // code protection without protecting: the bare stores' code shape

static void fw_segv(int, siginfo_t *si, void *uc)
{
    ucontext_t *u = (ucontext_t *)uc;
    unsigned long *gr = (unsigned long *)u->uc_mcontext.uc_regs->gregs;
    const uint32_t stub = g_fw_jit ? g_fw_jit->fault_stub((uint32_t)gr[32]) : 0;  // PT_NIP
    if (!stub) {
        fprintf(stderr, "fastmem window: a fault outside a fastmem site: pc %08lx insn %08x prev %08x %08x addr %p (window %p, code %d)\n",
                gr[32], *(uint32_t *)gr[32], ((uint32_t *)gr[32])[-2], ((uint32_t *)gr[32])[-1], si->si_addr, (void *)g_fw_win,
                g_fw_jit ? (int)g_fw_jit->in_code((uint32_t)gr[32]) : -1);
        fflush(stdout);
        _exit(3);
    }
    // as the console's DSI handler: hot sites get patched (a mirror address: only an unmasked site faults there)
    const bool mirror = ((uint32_t)(uintptr_t)si->si_addr - (uint32_t)(uintptr_t)g_fw_win) >> 28 == 8;
    if (mirror) g_fw_mirror_faults++;
    g_fw_jit->note_fault((uint32_t)gr[32], mirror);
    gr[32] = stub;
}

// the RAM (ram_size bytes, the JIT's heap: map it in the guest Memory and pass it to Jit::init), or nullptr. After
// Jit::init: jit.set_rram(g_fw_win), and with views jit.set_views(FW_VLO, FW_VHI, FW_VRAM).
static uint8_t *fastmem_window(x86::jit::Jit &jit, uint32_t ram_size, bool views)
{
    const int fd = memfd_create("olive-ram", 0);
    if (fd < 0 || ftruncate(fd, ram_size) != 0) return nullptr;
    // 64 KB aligned, as on the console: a store that faulted goes to the heap by addis (Compiler::heap_shift)
    uint8_t *heap = (uint8_t *)mmap(nullptr, ram_size + 0x10000u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (heap == MAP_FAILED) return nullptr;
    heap = (uint8_t *)(((uintptr_t)heap + 0xFFFF) & ~(uintptr_t)0xFFFF);
    heap = (uint8_t *)mmap(heap, ram_size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    const int none = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
    const bool direct = getenv("OLIVE_JIT_NOMASK") != nullptr;
    auto reserve = [&](uint32_t at) { return (uint8_t *)mmap((void *)(uintptr_t)at, 0x10000000u, PROT_NONE, none, -1, 0); };
    uint8_t *win = (uint8_t *)MAP_FAILED;
    if (!direct) {
        win = (uint8_t *)mmap(nullptr, 0x10010000u, PROT_NONE, none, -1, 0);
        if (win != MAP_FAILED) win = (uint8_t *)(((uintptr_t)win + 0xFFFF) & ~(uintptr_t)0xFFFF);
    }
    // unmasked (Jit::fm_direct): a window whose mirror place (+0x80000000) is free too, reserved
    else for (uint32_t w = 0x20000000u; w < 0xF0000000u && win == MAP_FAILED; w += 0x10000000u) {
        uint8_t *const a = reserve(w), *const b = reserve(w + 0x80000000u);
        if (a == (uint8_t *)(uintptr_t)w && b == (uint8_t *)(uintptr_t)(w + 0x80000000u)) { win = a; break; }
        munmap(a, 0x10000000u), munmap(b, 0x10000000u);
    }
    if (heap == MAP_FAILED || win == MAP_FAILED) return nullptr;
    const int rw = PROT_READ | PROT_WRITE, fl = MAP_SHARED | MAP_FIXED;
    if (mmap(win, ram_size, rw, fl, fd, 0) == MAP_FAILED) return nullptr;
    if (views && (mmap(win + FW_VLO, FW_VHI - FW_VLO, rw, fl, fd, FW_VRAM) == MAP_FAILED ||
                  mmap(win + 0x08000000u, ram_size, rw, fl, fd, 0) == MAP_FAILED))
        return nullptr;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = fw_segv;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    g_fw_jit = &jit;
    g_fw_win = win;
    return heap;
}
