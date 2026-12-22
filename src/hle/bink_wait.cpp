// Library natives, Bink 1: BinkWait's `return 1` tail as a wait (bink_wait.h; group binkwait, marker binkwait).
#include "hle/native_util.h"
#include "hle/bink_wait.h"

namespace x86 {
namespace hle {
using namespace x86::jit;

namespace {
uint32_t g_tree[1][3];  // BinkWait before the tail: lo, hi, FNV-1a
}  // namespace

// pop edi; pop ebx; mov eax, 1; pop esi; add esp, 8; ret 4. Refused (nothing changed) when the 6 instructions do not
// fit the budget or the 24 stack bytes it reads are not RAM; else charged the whole budget (the poll waits the slice out) and
// the scheduler told the thread is busy-waiting
uint32_t native_bink_wait(Cpu &c, uint32_t budget)
{
    const uint32_t esp = c.r[ESP];
    if (budget < BINK_WAIT_TAIL_INSNS || esp > 0xFFFFFFFFu - 24) return 0;
    const uint8_t *s = c.mem->translate(esp, 24);
    if (!s) return 0;
    c.r[EDI] = ld32(s), c.r[EBX] = ld32(s + 4), c.r[ESI] = ld32(s + 8), c.r[EAX] = 1;
    const uint32_t a = esp + 12;  // add esp, 8: its flags are the last
    c.lf_kind = LF_ADD << 2 | 2, c.lf_a = a, c.lf_b = 8, c.lf_r = a + 8;
    c.eip = ld32(s + 20);
    c.r[ESP] = esp + 28;  // 3 pops, add esp, 8, ret 4 (the return address and the HBINK argument)
    native_spin_hint();
    return budget;
}

size_t bink_wait_descs(const BinkBuild &b, BinkRead rd, void *ctx, NativeDesc out[1])
{
    if (!b.wait) return 0;
    const uint8_t *p = rd(ctx, b.wait, BINK_WAIT_LEN + 2);
    if (!p) return 0;
    uint32_t h = 2166136261u;
    for (uint32_t q = 0; q < BINK_WAIT_TAIL; q++) h = (h ^ p[q]) * 16777619u;
    g_tree[0][0] = b.wait, g_tree[0][1] = b.wait + BINK_WAIT_TAIL, g_tree[0][2] = h;
    out[0] = NativeDesc{"bink_wait", "binkwait", b.wait + BINK_WAIT_TAIL, {}, native_bink_wait, NATIVE_DEFAULT_OFF | NATIVE_NOT_EXACT};
    memcpy(out[0].sig, p + BINK_WAIT_TAIL, 16);
    out[0].tree = g_tree, out[0].tree_n = 1;
    return 1;
}

}  // namespace hle
}  // namespace x86
