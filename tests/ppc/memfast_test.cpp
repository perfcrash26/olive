// Which memory accesses run inline: each form of the table (integer, MMX, SSE, x87, short string copies) on each kind of
// RAM address (RAM, the 0x80000000 mirror, with window views the remapped image's range and its mirror, the kernel
// window at 0x8F000000), in tier 1 and as a tier-2 unit. Checks:
//  - the state and all memory are the interpreter's;
//  - the second run calls no C helper (g_slow_rd / g_slow_wr, the interpreter, the string helper), but for the forms
//    marked T2_C in tier 2. The first may: a bare store's fault patches its site;
//  - a store to a page with JIT code does call the helper (it must invalidate).
//   tests/ppc/run.sh memfast     the console's windows: code protection (bare stores), views. Prints "MEMFAST: PASS" / "FAIL"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cpu/x86_interp.h"
#include "fastmem_window.h"

using namespace x86;

static const uint32_t RAM = 16u << 20, CODE = 0x100000, STOP = 0x110000, STACK = 0x180000, DATA = 0x200000, SRC = 0x210000;
static const uint32_t HLE = 0x8F000000u, HLE_SIZE = 0x20000;
static jit::Jit J;
static uint8_t ram_a[RAM], *ram_b, *hle_a, *hle_b, tmpl[RAM];
static Memory ma, mb;

enum { STORE = 1, INT = 2, STR = 4, ALIGN16 = 8, T2_C = 16 };
struct Form { const char *name; std::vector<uint8_t> code; unsigned len, flags; };  // address in ebx (strings: edi, source esi)
static const std::vector<Form> forms = {
    {"mov [m], r32", {0x89, 0x03}, 4, STORE | INT},
    {"mov [m], r16", {0x66, 0x89, 0x03}, 2, STORE | INT},
    {"mov [m], r8", {0x88, 0x03}, 1, STORE | INT},
    {"mov r32, [m]", {0x8B, 0x03}, 4, INT},
    {"movzx r32, m8", {0x0F, 0xB6, 0x03}, 1, INT},
    {"add [m], r32", {0x01, 0x03}, 4, STORE | INT},
    {"movq [m], mm", {0x0F, 0x7F, 0x03}, 8, STORE},
    {"movntq [m], mm", {0x0F, 0xE7, 0x03}, 8, STORE},
    {"movq mm, [m]", {0x0F, 0x6F, 0x0B}, 8, 0},
    {"movd [m], mm", {0x0F, 0x7E, 0x03}, 4, STORE},
    {"movd mm, [m]", {0x0F, 0x6E, 0x0B}, 4, 0},
    {"punpckldq mm, [m]", {0x0F, 0x62, 0x0B}, 8, 0},
    {"movaps [m], xmm", {0x0F, 0x29, 0x03}, 16, STORE | ALIGN16},
    {"movups [m], xmm", {0x0F, 0x11, 0x03}, 16, STORE},
    {"movaps xmm, [m]", {0x0F, 0x28, 0x0B}, 16, ALIGN16},
    {"movss [m], xmm", {0xF3, 0x0F, 0x11, 0x03}, 4, STORE},
    {"movss xmm, [m]", {0xF3, 0x0F, 0x10, 0x0B}, 4, 0},
    {"movlps [m], xmm", {0x0F, 0x13, 0x03}, 8, STORE},
    {"movlps xmm, [m]", {0x0F, 0x12, 0x0B}, 8, 0},
    {"addps xmm, [m]", {0x0F, 0x58, 0x0B}, 16, ALIGN16},
    {"mulss xmm, [m]", {0xF3, 0x0F, 0x59, 0x0B}, 4, 0},
    {"fld / fstp m32", {0xD9, 0x03, 0xD9, 0x1B}, 4, STORE},
    {"fld / fstp m64", {0xDD, 0x03, 0xDD, 0x1B}, 8, STORE},
    {"rep movsd", {0xF3, 0xA5}, 32, STORE | STR | T2_C},
    {"rep movsb", {0xF3, 0xA4}, 8, STORE | STR | T2_C},
    {"rep stosd", {0xF3, 0xAB}, 32, STORE | STR | T2_C},
    {"movsd", {0xA5}, 4, STORE | STR | T2_C},
};

// the x87 registers in use (the JIT leaves popped ones as they were)
static bool x87_same(const Cpu &a, const Cpu &b)
{
    for (int i = 0; i < 8; i++)
        if (!(a.fpu.empty >> i & 1) && memcmp(&a.fpu.st[i], &b.fpu.st[i], 10)) return false;
    return true;
}
// the window's granule read-only, as the console (Jit::set_code_protect)
static void protect(void *, uint32_t off, bool ro) { mprotect(g_fw_win + off, 0x20000, ro ? PROT_READ : PROT_READ | PROT_WRITE); }
static unsigned long slow_calls()
{
    unsigned long n = (unsigned long)J.stats.string_calls;
    for (uint32_t i = 0; i < 65536; i++) n += jit::g_slow_rd[i] + jit::g_slow_wr[i];
    for (uint64_t f : J.stats.fallback_ops) n += (unsigned long)f;
    return n;
}

int main(int argc, char **argv)
{
    const bool views = argc > 1 && !strcmp(argv[1], "views");
    // the console's defaults (Jit::direct_default / _t2): unmasked with the mirror's place unmapped; tier 2 not with views
    if (!jit::Jit::direct_default(true, false) || !jit::Jit::direct_default(true, true) || jit::Jit::direct_default(false, false) ||
        jit::Jit::direct_default(false, true) || !jit::Jit::direct_default_t2(false) || jit::Jit::direct_default_t2(true)) {
        printf("MEMFAST: FAIL (default policy)\n");
        return 2;
    }
    if (!(ram_b = fastmem_window(J, RAM, views))) { printf("MEMFAST: FAIL (window)\n"); return 2; }
    // the kernel window, also seen through the fastmem window at +0x0F000000, as on the console
    const int fd = memfd_create("olive-hle", 0), rw = PROT_READ | PROT_WRITE;
    if (fd < 0 || ftruncate(fd, HLE_SIZE) != 0) return 2;
    hle_a = (uint8_t *)calloc(1, HLE_SIZE), hle_b = (uint8_t *)mmap(nullptr, HLE_SIZE, rw, MAP_SHARED, fd, 0);
    if (hle_b == MAP_FAILED || mmap(g_fw_win + (HLE & 0x0FFFFFFF), HLE_SIZE, rw, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED) return 2;
    for (int i = 0; i < 2; i++) {
        Memory &m = i ? mb : ma;
        uint8_t *r = i ? ram_b : ram_a;
        m.map(0, RAM, r), m.map(0x80000000u, RAM, r), m.map(HLE, HLE_SIZE, i ? hle_b : hle_a);
        if (views) m.map_front(FW_VLO, FW_VHI - FW_VLO, r + FW_VRAM);
    }
    if (!J.init(mb, ram_b, 0, RAM, 8u << 20)) { printf("MEMFAST: FAIL (init)\n"); return 2; }
    J.set_rram(g_fw_win);
    J.set_seg_window(hle_b, HLE, HLE_SIZE);
    if (views ? !J.set_views(FW_VLO, FW_VHI, FW_VRAM) : !J.set_code_protect(protect, nullptr)) { printf("MEMFAST: FAIL (mode)\n"); return 2; }
    J.funit_ir = true;
    J.mirror_hot = 1;  // unmasked (OLIVE_JIT_NOMASK): a load that met the mirror once is masked for the second run

    for (uint32_t i = 0; i < RAM; i += 4) { const float v = (float)(int32_t)(i * 2654435761u >> 12); uint32_t b; memcpy(&b, &v, 4); for (int k = 0; k < 4; k++) tmpl[i + k] = (uint8_t)(b >> (8 * k)); }
    tmpl[STOP] = 0x0F, tmpl[STOP + 1] = 0x0B;
    for (int k = 0; k < 4; k++) tmpl[STACK + k] = (uint8_t)(STOP >> (8 * k));

    // code: 1 with the test code at CODE, 2 with it in the remapped image (views)
    struct Place { const char *name; uint32_t at; bool hle; int code; };
    std::vector<Place> places = {{"RAM", DATA, false, 0}, {"mirror", 0x80000000u | DATA, false, 0}, {"kernel window", HLE + 0x1000, true, 0},
                                 {"code page", CODE + 0x800, false, 1}, {"code page's mirror", 0x80000000u | (CODE + 0x800), false, 1}};
    if (views) {  // image addresses are other RAM, but their mirror numbers are the RAM at that offset
        places.push_back({"image", FW_VLO + 0x3000, false, 0});
        places.push_back({"mirror of the image's RAM", 0x80000000u | (FW_VRAM + 0x3000), false, 0});
        places.push_back({"mirror at the image's number", 0x80000000u | (FW_VLO + 0x3000), false, 0});
        places.push_back({"code page in the image", FW_VLO + 0x800, false, 2});
        places.push_back({"that page's mirror", 0x80000000u | (FW_VRAM + 0x800), false, 2});
        places.push_back({"mirror at that page's number", 0x80000000u | (FW_VLO + 0x800), false, 0});
    }
    long cases = 0, fails = 0, units = 0;
    unsigned long t1_faults = 0;  // tier 1's mirror faults (unmasked: some, whatever tier 2 does)
    auto fail = [&](const Form &f, const Place &p, uint32_t off, int tier, const char *what, unsigned long n) {
        if (++fails <= 40) printf("MEMFAST FAIL %-18s tier %d, %s + %x: %s (%lu)\n", f.name, tier, p.name, off, what, n);
    };
    // keep 1: the fault counts stay from case to case (the console never clears them: new code reuses host addresses
    // of dropped / flushed code), only the masked eips are forgotten, so every case starts unmasked again
    for (int keep = 0; keep < (J.fm_direct ? 2 : 1); keep++)
    for (int tier = 1; tier <= 2; tier++)
        for (int in_image = 0; in_image <= (views ? 1 : 0); in_image++)
        for (const Form &f : forms)
            for (const Place &p : places) {
                const uint32_t code = in_image ? FW_VLO : CODE, code_ram = in_image ? FW_VRAM : CODE;
                if (p.code && p.code != in_image + 1) continue;
                if (p.hle && !(f.flags & INT)) continue;       // inline there: integer forms only
                if (p.code && !(f.flags & STORE)) continue;
                for (uint32_t off : {0u, 1u, 0xFFCu, 0x1000u - f.len}) {
                    if (p.hle && (f.flags & INT) && off + f.len > 0x1000) continue;
                    if (f.flags & ALIGN16 && off & 15) continue;
                    if (p.code && off) continue;
                    if (!p.code && p.at % 0x1000 && off + f.len > 0x800) continue;
                    memcpy(ram_a, tmpl, RAM);
                    uint8_t *c = ram_a + code_ram;
                    memset(c, 0xCC, 0x40);
                    *c++ = 0x74, *c++ = 0x00;  // jz +0: two basic blocks (a one-block leaf stays tier 1)
                    memcpy(c, f.code.data(), f.code.size()), c[f.code.size()] = 0xC3;
                    memcpy(ram_b, ram_a, RAM);
                    memset(hle_a, 0x5A, HLE_SIZE), memset(hle_b, 0x5A, HLE_SIZE);
                    if (keep) J.forget_masked();
                    else J.forget_faults();
                    J.flush_all();
                    J.fu_refused_.clear();
                    J.funit = tier == 2;
                    if (tier == 2) J.fu_hot_.insert(code);
                    Cpu start;
                    start.reset();
                    start.eip = code, start.r[ESP] = STACK, start.r[EAX] = 0x12345678, start.r[EBX] = p.at + off;
                    start.r[EDI] = p.at + off, start.r[ESI] = 0x80000000u | (SRC + off);
                    start.r[ECX] = f.len / (f.code.back() == 0xA4 ? 1 : 4);
                    start.fpu.cw = 0x027F;
                    for (int r = 0; r < 8; r++)
                        for (int l = 0; l < 4; l++) { const float v = 1.5f * (float)(r * 4 + l + 1); memcpy(&start.xmm[r][l], &v, 4); }
                    const uint64_t u0 = J.stats.unit_ir;
                    Cpu a = start, b = start;
                    a.mem = &ma, b.mem = &mb;
                    for (int run = 0; run < 3; run++) {
                        a = start, b = start, a.mem = &ma, b.mem = &mb;
                        const unsigned long mf0 = g_fw_mirror_faults;
                        long na = 0;
                        while (na < 100 && a.fault == Fault::None) step(a), na++;
                        const unsigned long s0 = slow_calls();
                        const long nb = (long)J.run(b, 100);
                        const unsigned long s = slow_calls() - s0 - 1;  // the ud2 at STOP is interpreted
                        cases++;
                        if (a.eip != STOP || b.eip != STOP || na != nb || memcmp(a.r, b.r, sizeof a.r) || memcmp(a.xmm, b.xmm, sizeof a.xmm) ||
                            !x87_same(a, b) || a.fpu.top != b.fpu.top || a.fpu.empty != b.fpu.empty)
                            fail(f, p, off, tier, "registers differ", b.eip);
                        if (memcmp(ram_a, ram_b, RAM) || memcmp(hle_a, hle_b, HLE_SIZE)) fail(f, p, off, tier, "memory differs", 0);
                        if (p.code) {
                            if (!run && !s && !(f.flags & T2_C && tier == 2)) fail(f, p, off, tier, "a store to a code page ran inline", 0);
                        } else if (run && s && !(tier == 2 && f.flags & T2_C)) fail(f, p, off, tier, "C helper calls", s);
                        // unmasked: an access that met the mirror is masked from the next run on (mirror_hot 1)
                        if (run && g_fw_mirror_faults != mf0) fail(f, p, off, tier, keep ? "mirror faults again (kept counts)" : "mirror faults again", g_fw_mirror_faults - mf0);
                        // OLIVE_JIT_T2MASK (Jit::fm_direct_t2 false): tier 2 masked, so it never meets the mirror unmasked
                        if (tier == 2 && !J.fm_direct_t2 && g_fw_mirror_faults != mf0) fail(f, p, off, tier, "tier 2 unmasked (t2mask)", g_fw_mirror_faults - mf0);
                        if (tier == 1) t1_faults += g_fw_mirror_faults - mf0;
                    }
                    // a unit is compiled at most twice: unmasked, then once masked again (never again in the faulting form)
                    if (tier == 2 && J.stats.unit_ir - u0 > 2) fail(f, p, off, tier, "unit compiled again and again", J.stats.unit_ir - u0);
                    if (tier == 2) {
                        if (J.stats.unit_ir == u0) fail(f, p, off, tier, "not a unit", 0);
                        else units++;
                    }
                }
            }
    if (J.fm_direct) {  // a unit whose four paths each load from the mirror, one path a run: compiled 3 times at most
        // (unmasked, after the first drop, then every load masked after the second); unfixed: once a path, 5. Patched
        // only (mirrorkeep): once
        static const uint8_t paths[] = {0x83, 0xF9, 0x00, 0x74, 0x0F, 0x83, 0xF9, 0x01, 0x74, 0x0E, 0x83, 0xF9, 0x02, 0x74, 0x0E,
                                        0x8B, 0x43, 0x0C, 0xEB, 0x0C, 0x8B, 0x03, 0xEB, 0x08, 0x8B, 0x43, 0x04, 0xEB, 0x03,
                                        0x8B, 0x43, 0x08, 0xC3};
        memcpy(ram_a, tmpl, RAM);
        memcpy(ram_a + CODE, paths, sizeof paths);
        memcpy(ram_b, ram_a, RAM);
        J.forget_faults();
        J.flush_all();
        J.fu_refused_.clear();
        J.funit = true;
        J.fu_hot_.insert(CODE);
        const uint64_t u0 = J.stats.unit_ir;
        for (int run = 0; run < 8; run++) {
            Cpu a, b;
            a.reset();
            a.fault = Fault::None;  // (reset() leaves it)
            a.eip = CODE, a.r[ESP] = STACK, a.r[EBX] = 0x80000000u | DATA, a.r[ECX] = (uint32_t)(run & 3);
            a.fpu.cw = 0x027F;
            b = a, a.mem = &ma, b.mem = &mb;
            long na = 0;
            while (na < 100 && a.fault == Fault::None) step(a), na++;
            const long nb = (long)J.run(b, 100);
            cases++;
            if (a.eip != STOP || b.eip != STOP || na != nb || memcmp(a.r, b.r, sizeof a.r)) {
                if (++fails <= 400) printf("MEMFAST FAIL four-path unit, run %d: registers differ (eip %08x %08x, n %ld %ld, eax %08x %08x)\n", run, a.eip, b.eip, na, nb, a.r[EAX], b.r[EAX]);
            }
        }
        // OLIVE_JIT_MIRRORKEEP (Jit::mirror_drop false): the sites are only patched, the unit compiled once
        const uint64_t most = J.mirror_drop ? 3 : 1;
        if (J.stats.unit_ir - u0 > most || J.stats.unit_ir == u0) {
            fails++;
            printf("MEMFAST FAIL four-path unit compiled %lu times (want 1-%lu)\n", (unsigned long)(J.stats.unit_ir - u0), (unsigned long)most);
        }
    }
    if (J.fm_direct && !t1_faults) printf("MEMFAST FAIL tier 1 never met the mirror unmasked\n"), fails++;
    printf("MEMFAST %s: %ld runs, %ld as units, %ld failures\n", views ? "views" : "bare", cases, units, fails);
    printf("MEMFAST: %s\n", fails ? "FAIL" : "PASS");
    return fails != 0;
}
