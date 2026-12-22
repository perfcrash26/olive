// API skips of kind INPUTS_SAME (native_api.h) in tier 1 and with tier-2 units around them: a guest script calls two
// state routines while it changes their inputs. A skip is right only when the routine would store what it already
// stored, so the end state (memory, registers) must be the interpreter's, and each tier must skip the same calls.
//  A (thiscall, ecx = the device): inputs IN[0..3], a gate term ([[PTR] + 4] & 2: zero = the routine's early exit),
//    clear site G (another routine storing the same state).
//  B (stdcall (device, dirty), ret 8): inputs IN2[0..1], a null-test term on [ZP], the memo at the return site R in W
//    (B returns dirty; with IN2[1] & 0x10 it returns dirty | 0x400f; it clears IN2[0] bit 0x40, an input).
//  C (stdcall (state, value), ret 8): STATE_TABLE, TBL[state] = value (bound 8); D (ecx = stage, edx = type, value):
//    STATE_TABLE with the index ecx * 32 + edx (bound 64); E (value): DEVICE_FIELD, [[DEVP] + 0x10] = value.
//  F (value, ret 4): ALWAYS (a ceiling, timing only): every call returns at once. F's one store is to a word the script
//    reads into ebx and then clears: memory still matches the interpreter, ebx must be 0x77 there and 0 in the JIT.
//   tests/ppc/run.sh apiskip     prints "APISKIP: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "fastmem_window.h"
#include "jit/native_api.h"

using namespace x86;

static const uint32_t RAM = 16u << 20, CODE = 0x100000, FA = 0x101000, FB = 0x102000, G = 0x103000, W = 0x104000, STOP = 0x110000,
                      STACK = 0x180000;
static const uint32_t IN = 0x200000, IN2 = 0x200040, OUT = 0x200100, OUT2 = 0x200140, PTR = 0x200200, OBJ = 0x200300, ZP = 0x200400,
                      RES = 0x200500, DIRTY = 0x200600, LOG = 0x200700;
static const uint32_t DEV = 0x293100, DEV3 = 0x293200;
static const uint32_t FC = 0x105000, FD = 0x106000, FE = 0x107000, TBL = 0x200800, TBL2 = 0x200900, DEVP = 0x200A00,
                      DOBJ = 0x200B00, DOBJ2 = 0x200B80, ZEND = 0x200C00, FF = 0x108000, SCR = 0x200B40;
static jit::Jit J;
static uint8_t ram_a[RAM], *ram_b, tmpl[RAM];
static Memory ma, mb;

struct Asm {
    std::vector<uint8_t> b;
    uint32_t at;
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) { for (int k = 0; k < 4; k++) u8((uint8_t)(v >> (8 * k))); }
    void bytes(std::initializer_list<uint8_t> l) { b.insert(b.end(), l); }
    uint32_t pc() const { return at + (uint32_t)b.size(); }
    void call(uint32_t to) { u8(0xE8), u32(to - (pc() + 4)); }
    void movi(uint32_t a, uint32_t v) { bytes({0xC7, 0x05}), u32(a), u32(v); }  // mov dword [a], v
    void ldx(uint32_t a) { bytes({0x8B, 0x15}), u32(a); }                       // mov edx, [a]
    void stx(uint32_t a) { bytes({0x89, 0x15}), u32(a); }                       // mov [a], edx
    void put(uint8_t *ram) const { memcpy(ram + at, b.data(), b.size()); }
};

static unsigned g_log = 0;
static void call_a(Asm &m, uint32_t dev = DEV) { m.u8(0xB9), m.u32(dev), m.call(FA); }
static void call_w(Asm &m) { m.call(W), m.u8(0xA1), m.u32(RES), m.u8(0xA3), m.u32(LOG + 4 * g_log++); }  // log what B returned

int main()
{
    if (!(ram_b = fastmem_window(J, RAM, false))) { printf("APISKIP: FAIL (window)\n"); return 2; }
    for (int i = 0; i < 2; i++) {
        Memory &m = i ? mb : ma;
        uint8_t *r = i ? ram_b : ram_a;
        m.map(0, RAM, r), m.map(0x80000000u, RAM, r);
    }
    if (!J.init(mb, ram_b, 0, RAM, 8u << 20)) { printf("APISKIP: FAIL (init)\n"); return 2; }
    J.set_rram(g_fw_win);
    J.funit_ir = true;

    memset(tmpl, 0xCC, RAM);
    tmpl[STOP] = 0x0F, tmpl[STOP + 1] = 0x0B;
    for (int k = 0; k < 4; k++) tmpl[STACK + k] = (uint8_t)(STOP >> (8 * k));
    auto word = [](uint32_t a, uint32_t v) { for (int k = 0; k < 4; k++) tmpl[a + k] = (uint8_t)(v >> (8 * k)); };  // guest order (little-endian)
    for (uint32_t a = IN; a < ZEND; a += 4) word(a, 0);
    word(DEVP, DOBJ);
    word(IN, 1), word(IN + 4, 2), word(IN + 8, 3), word(IN + 12, 4);
    word(PTR, OBJ), word(OBJ + 4, 2), word(ZP, 0x1234), word(DIRTY, 0x55);

    // A: the gate, then OUT[i] = IN[i]
    Asm a{{}, FA};
    a.u8(0xA1), a.u32(PTR);           // mov eax, [PTR]
    a.bytes({0x8B, 0x40, 0x04});      // mov eax, [eax + 4]
    a.bytes({0xA8, 0x02, 0x74, 48});  // test al, 2; jz the ret
    for (uint32_t i = 0; i < 4; i++) a.ldx(IN + 4 * i), a.stx(OUT + 4 * i);
    a.u8(0xC3);
    // B: OUT2 = IN2, OUT2[2] = [ZP] == 0, IN2[0] &= ~0x40, returns dirty (| 0x400f with IN2[1] & 0x10)
    Asm bb{{}, FB};
    bb.bytes({0x8B, 0x44, 0x24, 0x08});  // mov eax, [esp + 8]
    bb.ldx(IN2), bb.stx(OUT2), bb.ldx(IN2 + 4), bb.stx(OUT2 + 4);
    bb.bytes({0xF6, 0xC2, 0x10, 0x74, 0x05, 0x0D, 0x0F, 0x40, 0x00, 0x00});  // test dl, 0x10; jz +5; or eax, 0x400f
    bb.ldx(ZP);
    bb.bytes({0x85, 0xD2, 0x0F, 0x94, 0xC2, 0x0F, 0xB6, 0xD2});  // test edx, edx; sete dl; movzx edx, dl
    bb.stx(OUT2 + 8);
    bb.bytes({0x81, 0x25}), bb.u32(IN2), bb.u32(~0x40u);  // and dword [IN2], ~0x40
    bb.bytes({0xC2, 0x08, 0x00});                         // ret 8
    // G: stores the state A's copy stands for (two blocks: a one-block leaf would stay tier 1 anyway)
    Asm g{{}, G};
    g.bytes({0x74, 0x00});
    for (uint32_t i = 0; i < 4; i++) g.movi(OUT + 4 * i, 0xDEADBEEF);
    g.u8(0xC3);
    // W: B(DEV, [DIRTY]); R: [RES] = eax
    Asm w{{}, W};
    w.bytes({0xFF, 0x35}), w.u32(DIRTY);  // push dword [DIRTY]
    w.u8(0x68), w.u32(DEV);               // push DEV
    w.call(FB);
    const uint32_t R = w.pc();
    w.u8(0xA3), w.u32(RES), w.u8(0xC3);

    // the script; hits: the calls a right skip may skip (A 6, B 5)
    Asm m{{}, CODE};
    m.bytes({0x74, 0x00});                      // jz +0: two blocks
    call_a(m), call_a(m);                       // miss, hit
    m.movi(IN + 4, 9), call_a(m), call_a(m);    // an input changed: miss, hit
    m.call(G), call_a(m);                       // G drops the copy: miss (OUT logged: a wrong skip leaves G's words)
    m.u8(0xA1), m.u32(OUT), m.u8(0xA3), m.u32(LOG + 0x80);
    call_a(m);                                  // hit
    m.movi(OBJ + 4, 0), call_a(m);              // gated: runs (does nothing), the copy stays
    m.movi(OBJ + 4, 2), call_a(m);              // hit
    m.movi(OBJ + 4, 6), call_a(m);              // the term is masked: hit
    call_a(m, DEV3), call_a(m), call_a(m);      // another device forgets the copy: run, miss, hit
    call_w(m), call_w(m);                       // miss (pending, valid at R), hit
    m.movi(ZP, 0x5678), call_w(m);              // still not null: hit
    m.movi(ZP, 0), call_w(m), call_w(m);        // null: miss, hit
    m.movi(IN2, 0x40), call_w(m);               // miss; B clears the bit: the copy is not valid at R
    call_w(m), call_w(m);                       // miss, hit
    m.movi(IN2 + 4, 0x10), call_w(m), call_w(m);  // B returns another value: not valid at R, twice
    m.movi(IN2 + 4, 0), call_w(m);              // miss
    m.movi(DIRTY, 0x66), call_w(m);             // hit: eax = the new argument
    // C, D, E (hits: C 3, D 1, E 3)
    auto call_c = [&](uint32_t st, uint32_t v) { m.u8(0x68), m.u32(v), m.u8(0x68), m.u32(st), m.call(FC); };
    auto call_d = [&](uint32_t stage, uint32_t type, uint32_t v) { m.u8(0xB9), m.u32(stage), m.u8(0xBA), m.u32(type), m.u8(0x68), m.u32(v), m.call(FD); };
    auto call_e = [&](uint32_t v) { m.u8(0x68), m.u32(v), m.call(FE); };
    call_c(1, 5), call_c(1, 5), call_c(2, 5), call_c(2, 5);  // run, hit, run (another state), hit
    call_c(9, 7), call_c(9, 7);                              // index past the bound: both run
    call_c(1, 6), call_c(1, 6);                              // another value: run, hit
    call_d(1, 3, 0x11), call_d(1, 3, 0x11);                  // run, hit
    call_d(2, 3, 0x11), call_d(2, 3, 0x11);                  // index 67, past the bound: both run
    call_e(0x22), call_e(0x22);                              // run, hit
    m.movi(DOBJ + 0x10, 0), call_e(0x22), call_e(0x22);      // the field changed: run, hit
    m.movi(DEVP, DOBJ2), call_e(0x22), call_e(0x22);         // another device: run, hit
    for (int i = 0; i < 3; i++) m.u8(0x68), m.u32(i), m.call(FF);  // F: all three skipped
    m.bytes({0x8B, 0x1D}), m.u32(SCR);                             // mov ebx, [SCR]: F's store, if it ran
    m.movi(SCR, 0);
    m.bytes({0x31, 0xC0, 0x31, 0xD2, 0x31, 0xC9, 0xC3});  // xor eax / edx / ecx (a skip leaves scratch registers), ret
    Asm c{{}, FC};
    c.bytes({0x8B, 0x44, 0x24, 0x04, 0x8B, 0x54, 0x24, 0x08});  // mov eax, [esp + 4]; mov edx, [esp + 8]
    c.bytes({0x89, 0x14, 0x85}), c.u32(TBL);                   // mov [TBL + eax * 4], edx
    c.bytes({0xC2, 0x08, 0x00});                               // ret 8
    Asm dd{{}, FD};
    dd.bytes({0xC1, 0xE1, 0x05, 0x01, 0xD1, 0x8B, 0x44, 0x24, 0x04});  // shl ecx, 5; add ecx, edx; mov eax, [esp + 4]
    dd.bytes({0x89, 0x04, 0x8D}), dd.u32(TBL2);                       // mov [TBL2 + ecx * 4], eax
    dd.bytes({0xC2, 0x04, 0x00});                                     // ret 4
    Asm e{{}, FE};
    e.bytes({0x8B, 0x44, 0x24, 0x04, 0x8B, 0x0D}), e.u32(DEVP);  // mov eax, [esp + 4]; mov ecx, [DEVP]
    e.bytes({0x89, 0x41, 0x10, 0xC2, 0x04, 0x00});              // mov [ecx + 0x10], eax; ret 4
    Asm f{{}, FF};
    f.bytes({0x74, 0x00});                       // two blocks
    f.movi(SCR, 0x77), f.bytes({0xC2, 0x04, 0x00});  // ret 4
    for (const Asm *x : {&a, &bb, &g, &w, &m, &c, &dd, &e, &f}) x->put(tmpl);

    static jit::ApiSkipTerm ta[1] = {{PTR, 4, jit::ApiSkipTerm::TERM_DEREF | jit::ApiSkipTerm::TERM_GATE, 2}};
    static jit::ApiSkipTerm tb[1] = {{ZP, 0, jit::ApiSkipTerm::TERM_ZERO, ~0u}};
    static const uint32_t ra[1][2] = {{IN, 16}}, rb[1][2] = {{IN2, 8}}, clear_a[1] = {G};
    static jit::ApiSkipExtra xa = {ta, 1, 0, {}, 0, clear_a, 1};
    static jit::ApiSkipExtra xb = {tb, 1, R, {}, 8};
    memcpy(xb.ret_sig, tmpl + R, 16);
    jit::ApiSkipDesc d[6] = {
        {"A", FA, {}, 1, jit::ApiSkipDesc::INPUTS_SAME, 0, 1, 4, 0, 0, 0, 0, 20, 0, ra, 1, DEV, &xa},
        {"B", FB, {}, 2, jit::ApiSkipDesc::INPUTS_SAME, 8, 0, 4, 0, 0, 0, 0, 20, 0, rb, 1, DEV, &xb},
        {"C", FC, {}, 4, jit::ApiSkipDesc::STATE_TABLE, 8, 0, 8, 8, TBL, 0, 4, 4, 3},
        {"D", FD, {}, 8, jit::ApiSkipDesc::STATE_TABLE, 4, 1, 4, 64, TBL2, 0, 0, 5, 0},
        {"E", FE, {}, 16, jit::ApiSkipDesc::DEVICE_FIELD, 4, 0, 4, 0, DEVP, 0x10, 0, 4, 0},
        {"F", FF, {}, 32, jit::ApiSkipDesc::ALWAYS, 4, 0, 4, 0, 0, 0, 0, 3, 0},
    };
    for (int i = 0; i < 6; i++) memcpy(d[i].sig, tmpl + d[i].eip, 16);
    J.install_api_skips(d, 6, 63);

    long fails = 0;
    const uint64_t want[6] = {6, 5, 3, 1, 3, 3};
    for (int tier = 1; tier <= 2; tier++) {
        J.flush_all();
        J.fu_refused_.clear();
        J.funit = tier == 2;
        if (tier == 2)
            for (uint32_t e : {CODE, W, G, FA, FB, FC, FD, FE, FF}) J.fu_hot_.insert(e);
        for (int run = 0; run < 2; run++) {
            memcpy(ram_a, tmpl, RAM), memcpy(ram_b, tmpl, RAM);
            for (int i = 0; i < 2; i++) J.api_shadow(i)[0] = 0;  // no copy
            Cpu x, y;
            x.reset();
            x.eip = CODE, x.r[ESP] = STACK, x.fault = Fault::None;  // (reset() leaves fault)
            y = x, x.mem = &ma, y.mem = &mb;
            long n = 0;
            while (n < 100000 && x.fault == Fault::None) step(x), n++;
            uint64_t h[6];
            for (int i = 0; i < 6; i++) h[i] = J.stats.api_skips[i];
            const uint64_t u0 = J.stats.unit_ir;
            J.run(y, 100000);
            uint64_t hits[6];
            for (int i = 0; i < 6; i++) hits[i] = J.stats.api_skips[i] - h[i];
            const char *bad = nullptr;
            if (x.eip != STOP || y.eip != STOP) bad = "did not reach the end", printf("  interpreter %08x fault %d after %ld, jit %08x fault %d\n", x.eip, (int)x.fault, n, y.eip, (int)y.fault);
            else if (x.r[x86::EBX] != 0x77 || y.r[x86::EBX] != 0) bad = "F ran (ALWAYS must skip every call)";
            else if ((x.r[x86::EBX] = 0, memcmp(x.r, y.r, sizeof x.r))) bad = "registers differ";
            else if (memcmp(ram_a, ram_b, RAM)) bad = "memory differs (a wrong skip)";
            if (bad) {
                fails++;
                printf("APISKIP FAIL tier %d run %d: %s\n", tier, run, bad);
                for (uint32_t o = IN; o < ZEND; o += 4)
                    if (memcmp(ram_a + o, ram_b + o, 4)) printf("  %06x: %08x, want %08x\n", o, *(uint32_t *)(ram_b + o), *(uint32_t *)(ram_a + o));
            }
            for (int i = 0; i < 6; i++)
                if (run && hits[i] != want[i]) fails++, printf("APISKIP FAIL tier %d: %c skipped %llu calls, want %llu\n", tier, 'A' + i,
                                                               (unsigned long long)hits[i], (unsigned long long)want[i]);
            if (tier == 2 && run && J.stats.unit_ir == u0 && !J.stats.unit_ir) fails++, printf("APISKIP FAIL tier 2: no unit\n");
            printf("APISKIP tier %d run %d: skipped A %llu B %llu C %llu D %llu E %llu F %llu, %llu units\n", tier, run, (unsigned long long)hits[0],
                   (unsigned long long)hits[1], (unsigned long long)hits[2], (unsigned long long)hits[3], (unsigned long long)hits[4], (unsigned long long)hits[5],
                   (unsigned long long)J.stats.unit_ir);
        }
    }
    printf("APISKIP: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
