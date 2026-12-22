// The call watch (src/test/call_watch.h) on the interpreter: a game script calls library routines in [SEC, SEC_END).
//  S(v) (stdcall): saves ecx on the stack (a different value every call), DEVF = v, calls INNER (DEVG = DEVF; inside the library: not an entry of its own), pushes v through
//    the push-buffer pointer PBP (a mirror address into PB) and advances it. Called with 5, 5, 7, 7: the 2nd and 4th
//    change nothing but the push buffer and its pointer.
//  T: CNT += 1 (changes memory every call). Called twice.
//   tests/ppc/run.sh callwatch     prints "CALLWATCH: PASS" / "FAIL"
#include <stdio.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "test/call_watch.h"

using namespace x86;

static const uint32_t RAM = 16u << 20, CODE = 0x100000, STOP = 0x110000, STACK = 0x180000;
static const uint32_t SEC = 0x300000, SEC_END = 0x301000, S_AT = SEC, INNER = SEC + 0x80, T_AT = SEC + 0x100;
static const uint32_t DEVF = 0x200000, DEVG = 0x200004, CNT = 0x200040, PBP = 0x200080, PB = 0x400000;
static uint8_t ram[RAM];
static Memory mm;
static int g_fails;

struct Asm {
    std::vector<uint8_t> b;
    uint32_t at;
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) { for (int k = 0; k < 4; k++) u8((uint8_t)(v >> (8 * k))); }
    void bytes(std::initializer_list<uint8_t> l) { b.insert(b.end(), l); }
    uint32_t pc() const { return at + (uint32_t)b.size(); }
    void call(uint32_t to) { u8(0xE8), u32(to - (pc() + 4)); }
    void put() const { memcpy(ram + at, b.data(), b.size()); }
};

static void expect(bool ok, const char *what, unsigned long long got)
{
    if (!ok) printf("CALLWATCH FAIL %s (%llu)\n", what, got), g_fails++;
}

int main()
{
    mm.map(0, RAM, ram), mm.map(0x80000000u, RAM, ram);
    memset(ram, 0xCC, RAM);
    auto word = [](uint32_t a, uint32_t v) { for (int k = 0; k < 4; k++) ram[a + k] = (uint8_t)(v >> (8 * k)); };  // guest order
    word(STACK, STOP), word(DEVF, 0), word(DEVG, 0), word(CNT, 0), word(PBP, 0x80000000u | PB);
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;

    Asm g{{}, CODE};  // the game: S(5) S(5) S(7) S(7) T T, then ret to STOP
    uint32_t k = 0;
    for (uint32_t v : {5u, 5u, 7u, 7u}) g.u8(0xB9), g.u32(0x1000 + k++), g.u8(0x68), g.u32(v), g.call(S_AT);  // mov ecx, k; push v; call S
    g.call(T_AT), g.call(T_AT), g.u8(0xC3);
    g.put();
    Asm s{{}, S_AT};
    s.bytes({0x51, 0x51, 0x59, 0x59});  // push ecx x2; pop ecx x2 (a stack word that differs every call; INNER's return address lands on the first)
    s.bytes({0x8B, 0x44, 0x24, 0x04});  // mov eax, [esp + 4]
    s.u8(0xA3), s.u32(DEVF);            // mov [DEVF], eax
    s.call(INNER);
    s.bytes({0x8B, 0x15}), s.u32(PBP);  // mov edx, [PBP]
    s.bytes({0x89, 0x02});              // mov [edx], eax
    s.bytes({0x83, 0xC2, 0x04});        // add edx, 4
    s.bytes({0x89, 0x15}), s.u32(PBP);  // mov [PBP], edx
    s.bytes({0xC2, 0x04, 0x00});        // ret 4
    s.put();
    Asm in{{}, INNER};
    in.bytes({0x8B, 0x0D}), in.u32(DEVF);  // mov ecx, [DEVF]
    in.bytes({0x89, 0x0D}), in.u32(DEVG);  // mov [DEVG], ecx
    in.u8(0xC3);
    in.put();
    Asm t{{}, T_AT};
    t.bytes({0xFF, 0x05}), t.u32(CNT);  // inc dword [CNT]
    t.u8(0xC3);
    t.put();

    olive::callwatch::Watch w;
    w.lo = SEC, w.hi = SEC_END, w.push_lo = PB, w.push_hi = PB + 0x1000;
    w.attach(mm, ram, RAM);
    Cpu c;
    c.reset();
    c.fault = Fault::None;  // (reset() leaves it)
    c.mem = &mm, c.eip = CODE, c.r[ESP] = STACK;
    long n = 0;
    while (n < 1000 && c.fault == Fault::None && c.eip != STOP) {
        w.before(0, c.eip, c.r[ESP], c.r[ESP]);  // RAM offset = the address here
        step(c), n++;
    }
    w.before(0, c.eip, c.r[ESP], c.r[ESP]);  // the ret to STOP ends nothing; a call still open would show
    w.detach(mm);

    expect(c.eip == STOP, "the script ran to its end", c.eip);
    expect(w.entries.size() == 2, "entries (S, T; INNER is inside S)", w.entries.size());
    const olive::callwatch::Entry &es = w.entries[S_AT], &et = w.entries[T_AT];
    expect(es.calls == 4, "S calls", es.calls);
    expect(es.insns == 4 * 15, "S instructions (15 a call, INNER's included)", es.insns);
    expect(es.same == 2 && es.same_insns == 2 * 15, "S calls that changed nothing", es.same);
    expect(es.push_bytes == 4 * 4 && es.same_push == 2 * 4, "S push-buffer bytes", es.push_bytes);
    expect(et.calls == 2 && et.same == 0, "T: CNT changes every call", et.same);
    const auto r = w.ranked();
    expect(!r.empty() && r[0].first == S_AT, "S ranked first", r.empty() ? 0 : r[0].first);
    printf("CALLWATCH S %llu calls, %llu same (%llu insns); T %llu calls, %llu same\n", (unsigned long long)es.calls,
           (unsigned long long)es.same, (unsigned long long)es.same_insns, (unsigned long long)et.calls, (unsigned long long)et.same);
    printf("CALLWATCH: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails != 0;
}
