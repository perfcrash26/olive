// Self-modifying code gate: code written at run time, rewritten and run again; a store into the block that is
// running; code read from a file (kernel writes into guest memory). The JIT must drop stale translations.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>
#include <nxdk/mount.h>
#include <xboxkrnl/xboxkrnl.h>

typedef uint32_t (*fn0)(void);
static int pass, fail;
#define CHECK(name, cond) do { if (cond) pass++; else { fail++; DbgPrint("smc: FAIL %s (line %d)\n", name, __LINE__); } } while (0)

// mov eax, imm32 ; ret
static void emit_ret_imm(uint8_t *p, uint32_t v) { p[0] = 0xB8; memcpy(p + 1, &v, 4); p[5] = 0xC3; }

// patches the immediate of an instruction later in this same function, then runs it (x86 sees the new value)
static __attribute__((noinline)) uint32_t patch_self(uint8_t *code)
{
    // code: mov byte [ecx+8], 0x77 ; nop ; ... ; mov eax, 0x11 ; ret  (built by the caller)
    return ((fn0)code)();
}

int main(void)
{
    uint8_t *buf = (uint8_t *)MmAllocateContiguousMemoryEx(4096, 0, 0x3FFFFFF, 4096, PAGE_EXECUTE_READWRITE);
    CHECK("alloc", buf != NULL);
    if (!buf) return 1;

    // 1) generate, run, rewrite, run again (many times: the JIT compiles the second version only after the first)
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 200; i++) {
        emit_ret_imm(buf, i * 7 + 1);
        sum += ((fn0)buf)();
    }
    CHECK("rewrite loop", sum == 7 * 199 * 200 / 2 + 200);

    // 2) a loop body rewritten between calls: add eax, imm8 inside a counted loop
    //    xor eax,eax ; mov ecx,100 ; L: add eax,1 ; dec ecx ; jnz L ; ret
    static const uint8_t loop[] = {0x31, 0xC0, 0xB9, 100, 0, 0, 0, 0x83, 0xC0, 0x01, 0x49, 0x75, 0xFA, 0xC3};
    memcpy(buf + 64, loop, sizeof loop);
    uint32_t r1 = ((fn0)(buf + 64))();
    buf[64 + 9] = 3;  // add eax, 3
    uint32_t r2 = ((fn0)(buf + 64))();
    CHECK("loop body rewrite", r1 == 100 && r2 == 300);

    // 3) a store into the running block: mov byte [ebx+off], 0x22 changes the next instruction's immediate
    //    mov ebx, buf+128 ; mov byte [ebx+9], 0x22 ; mov eax, 0x00000011 ; ret
    uint8_t *p = buf + 128;
    uint32_t base = (uint32_t)(uintptr_t)p;
    p[0] = 0xBB; memcpy(p + 1, &base, 4);           // mov ebx, imm32        (5 bytes, 0..4)
    p[5] = 0xC6; p[6] = 0x43; p[7] = 9; p[8] = 0x22;  // mov byte [ebx+9], 22h (4 bytes, 5..8)
    p[9] = 0xB8; p[10] = 0x11; p[11] = 0; p[12] = 0; p[13] = 0;  // mov eax, 11h -> its first byte becomes 22h?
    // the store hits byte 9 (the B8 opcode) -> 22h is "and ah, [eax+...]": avoid that; patch the immediate instead
    p[7] = 10;                                       // mov byte [ebx+10], 22h: imm32 low byte
    p[14] = 0xC3;
    uint32_t r3 = patch_self(p);
    CHECK("store into running block", r3 == 0x22);
    // run again: the patched code stays patched
    uint32_t r4 = patch_self(p);
    CHECK("patched code stays", r4 == 0x22);

    // 4) code written by the kernel: a file read into executable memory
    //    write mov eax, 0x5A5A ; ret to E:\code.bin, read it over the running test code, call
    nxMountDrive('E', "\\Device\\Harddisk0\\Partition1\\");
    uint8_t img[6];
    emit_ret_imm(img, 0x5A5A);
    HANDLE h = CreateFileA("E:\\code.bin", GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, 0, NULL);
    DWORD n = 0;
    CHECK("write file", h != INVALID_HANDLE_VALUE && WriteFile(h, img, 6, &n, NULL) && n == 6);
    CloseHandle(h);
    emit_ret_imm(buf + 256, 1);
    uint32_t r5 = ((fn0)(buf + 256))();  // compiled with the old contents
    h = CreateFileA("E:\\code.bin", GENERIC_READ, 0, NULL, OPEN_EXISTING, 0, NULL);
    CHECK("read file", h != INVALID_HANDLE_VALUE && ReadFile(h, buf + 256, 6, &n, NULL) && n == 6);
    CloseHandle(h);
    uint32_t r6 = ((fn0)(buf + 256))();
    CHECK("kernel-written code", r5 == 1 && r6 == 0x5A5A);

    DbgPrint("smc: %08x %08x %08x %08x %08x\n", (unsigned)sum, (unsigned)r2, (unsigned)r3, (unsigned)r4, (unsigned)r6);
    DbgPrint("smc: SMC %s %d/%d\n", fail ? "FAIL" : "PASS", pass, pass + fail);
    HalReturnToFirmware(HalQuickRebootRoutine);
    return 0;
}
