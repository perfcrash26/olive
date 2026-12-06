// A guest routine through the JIT and through the interpreter from the same random state, compared:
//   jit_block_check <default.xbe> <eip-hex> <args> [cases]
// args: the routine's stack arguments as a letter string (o = a 64-byte output buffer, a / b = 64-byte input buffers of
// random floats), e.g. "oab" for stdcall (pOut, pA, pB). The return address points at ud2, which stops both runs.
// A digit letter passes that number itself (a count). Extra words after [cases]: ADDR=VAL pokes a 32-bit word before each
// case (VAL hex, or @k[+off]: buffer k's address, BUF + 0x100 k + off), rnd:ADDR:LEN fills memory with random bytes
// per case (e.g. lookup tables). Natives are off (the compiled guest code is what is checked). Mismatches: output words,
// GPRs, XMM lanes, MMX registers / x87 tags and TOP, the poked words.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "cpu/x86_cpu.h"
#include "cpu/x86_interp.h"
#include "cpu/x86_lazyflags.h"
#include "jit/jit.h"

static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static void st32le(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }
static uint32_t rng = 0x2468ace1u;
static uint32_t rnd() { rng ^= rng << 13, rng ^= rng >> 17, rng ^= rng << 5; return rng; }
static uint32_t rfloat()  // mostly plain values, sometimes zero / -0 / tiny / huge
{
    const uint32_t s = (rnd() & 1) << 31, m = rnd() & 0x7FFFFF;
    switch (rnd() % 12) {
    case 0: return s;
    case 1: return s | m;                     // denormal
    case 2: return s | ((rnd() % 20 + 1) << 23) | m;
    case 3: return s | ((rnd() % 20 + 230) << 23) | m;
    default: return s | ((rnd() % 60 + 97) << 23) | m;
    }
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: jit_block_check default.xbe eip args [cases]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    std::vector<uint8_t> x;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) x.insert(x.end(), buf, buf + n);
    fclose(f);
    const uint32_t RAM = 64u << 20;
    static uint8_t ram[(64u << 20) + 64];
    const uint32_t base = le32(&x[0x104]), nsec = le32(&x[0x11C]), sec = le32(&x[0x120]);
    for (uint32_t i = 0; i < nsec; i++) {
        const uint8_t *h = &x[sec - base + i * 0x38];
        const uint32_t va = le32(h + 4), raw = le32(h + 12), rsize = le32(h + 16);
        if (va + (uint64_t)rsize <= RAM && raw + (uint64_t)rsize <= x.size()) memcpy(ram + va, &x[raw], rsize);
    }
    const uint32_t eip = (uint32_t)strtoul(argv[2], nullptr, 16);
    const char *args = argv[3];
    const int cases = argc > 4 ? atoi(argv[4]) : 2000;
    struct Poke { uint32_t a, v; };
    struct Fill { uint32_t a, n; };
    std::vector<Poke> pokes;
    std::vector<Fill> fills;
    const uint32_t STOP = 0x03ff0000, SP = 0x03fe0000, BUF = 0x03f00000;
    ram[STOP] = 0x0F, ram[STOP + 1] = 0x0B;  // ud2
    for (int i = 5; i < argc; i++) {
        const char *s = argv[i];
        if (!strncmp(s, "rnd:", 4)) {
            char *e;
            const uint32_t a = (uint32_t)strtoul(s + 4, &e, 16), n = (uint32_t)strtoul(e + 1, nullptr, 16);
            fills.push_back({a, n});
        } else if (const char *eq = strchr(s, '=')) {
            const uint32_t a = (uint32_t)strtoul(s, nullptr, 16);
            uint32_t v;
            if (eq[1] == '@') {
                char *e;
                v = BUF + 0x100 * (uint32_t)strtoul(eq + 2, &e, 10);
                if (*e == '+') v += (uint32_t)strtoul(e + 1, nullptr, 16);
            } else v = (uint32_t)strtoul(eq + 1, nullptr, 16);
            pokes.push_back({a, v});
        }
    }
    x86::Memory mem;
    mem.map(0, RAM, ram);
    mem.map(0x80000000u, RAM, ram);
    static x86::jit::Jit jit;
    if (!jit.init(mem, ram, 0, RAM, 8u << 20)) { fprintf(stderr, "jit init failed\n"); return 2; }
    jit.x87_runs = true;
    jit.overrun = true;
    jit.native_on = false;
    const size_t nargs = strlen(args);
    int bad = 0, ran = 0;
    for (int k = 0; k < cases; k++) {
        // the state: stack (ret = STOP, the argument pointers), buffers, random GPRs / XMM
        static uint8_t img[0x400];
        for (int i = 0; i < 0x400; i += 4) st32le(img + i, rfloat());
        x86::Cpu c0;
        memset(&c0, 0, sizeof c0);
        c0.eflags = 2;
        c0.mxcsr = 0x1F80;
        c0.fpu.cw = 0x027F, c0.fpu.empty = 0xFF;
        for (int i = 0; i < 8; i++) c0.r[i] = rnd();
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 4; l++) c0.xmm[r][l] = rfloat();
        for (int i = 0; i < 8; i++) c0.fpu.st[i].sig = (uint64_t)rnd() << 32 | rnd(), c0.fpu.st[i].se = (uint16_t)rnd();
        c0.r[4] = SP;
        c0.eip = eip;
        c0.mem = &mem;
        uint8_t *const sp = ram + SP;
        st32le(sp, STOP);
        for (size_t a = 0; a < nargs; a++)
            st32le(sp + 4 + 4 * a, args[a] >= '0' && args[a] <= '9' ? (uint32_t)(args[a] - '0') : BUF + 0x100 * (uint32_t)a);
        std::vector<uint8_t> fillv;
        for (const Fill &f : fills)
            for (uint32_t i = 0; i < f.n; i++) fillv.push_back((uint8_t)rnd());
        auto setup = [&]() {
            memcpy(ram + BUF, img, sizeof img);
            size_t q = 0;
            for (const Fill &f : fills) { memcpy(ram + f.a, &fillv[q], f.n); q += f.n; }
            for (const Poke &p : pokes) st32le(ram + p.a, p.v);
        };
        // the JIT
        setup();
        x86::Cpu cj = c0;
        jit.flush_all();
        jit.run(cj, 5000);
        x86::jit::materialize(cj);
        static uint8_t outj[0x400];
        memcpy(outj, ram + BUF, sizeof outj);
        std::vector<uint32_t> pj;
        for (const Poke &p : pokes) pj.push_back(le32(ram + p.a));
        // the interpreter
        setup();
        x86::Cpu ci = c0;
        for (int s = 0; s < 5000 && ci.eip != STOP && ci.fault == x86::Fault::None; s++) x86::step(ci);
        x86::jit::materialize(ci);
        if (cj.eip != STOP || ci.eip != STOP) { if (bad++ < 5) printf("case %d: did not reach the stop (jit %08x interp %08x)\n", k, cj.eip, ci.eip); continue; }
        ran++;
        int d = 0;
        for (int i = 0; i < 0x400; i += 4)
            if (memcmp(outj + i, ram + BUF + i, 4) && d++ < 4)
                printf("case %d: buf+%03x jit %08x interp %08x\n", k, i, le32(outj + i), le32(ram + BUF + i));
        for (int i = 0; i < 8; i++)
            if (cj.r[i] != ci.r[i] && d++ < 8) printf("case %d: r%d jit %08x interp %08x\n", k, i, cj.r[i], ci.r[i]);
        for (int r = 0; r < 8; r++)
            for (int l = 0; l < 4; l++)
                if (cj.xmm[r][l] != ci.xmm[r][l] && !((ci.approx_xmm >> (r * 4 + l)) & 1) && d++ < 12)
                    printf("case %d: xmm%d[%d] jit %08x interp %08x\n", k, r, l, cj.xmm[r][l], ci.xmm[r][l]);
        for (size_t i = 0; i < pokes.size(); i++)
            if (pj[i] != le32(ram + pokes[i].a) && d++ < 12) printf("case %d: [%08x] jit %08x interp %08x\n", k, pokes[i].a, pj[i], le32(ram + pokes[i].a));
        for (int i = 0; i < 8; i++)
            if ((cj.fpu.st[i].sig != ci.fpu.st[i].sig || cj.fpu.st[i].se != ci.fpu.st[i].se) && d++ < 12)
                printf("case %d: st%d jit %04x:%016llx interp %04x:%016llx\n", k, i, cj.fpu.st[i].se, (unsigned long long)cj.fpu.st[i].sig,
                       ci.fpu.st[i].se, (unsigned long long)ci.fpu.st[i].sig);
        if ((cj.fpu.top != ci.fpu.top || cj.fpu.empty != ci.fpu.empty) && d++ < 12)
            printf("case %d: fpu top %u/%u empty %02x/%02x\n", k, cj.fpu.top, ci.fpu.top, cj.fpu.empty, ci.fpu.empty);
        if (cj.mxcsr != ci.mxcsr && d++ < 14) printf("case %d: mxcsr jit %08x interp %08x\n", k, cj.mxcsr, ci.mxcsr);
        if ((cj.eflags & ~ci.undef_flags) != (ci.eflags & ~ci.undef_flags) && d++ < 16)
            printf("case %d: eflags jit %08x interp %08x\n", k, cj.eflags, ci.eflags);
        if (d) bad++;
    }
    printf("BLOCKCHECK %08x: %d cases ran, %d differ\n", eip, ran, bad);
    return bad ? 1 : 0;
}
