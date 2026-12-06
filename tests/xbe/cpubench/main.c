// CPU gate and benchmark: kernels shaped like compiled game code. Each prints a checksum; the gate compares
// them (both engines must give the same numbers). Also builds natively (gcc -m32 -DHOST) to cross-check.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef HOST
#include <xboxkrnl/xboxkrnl.h>
#define OUT(...) DbgPrint(__VA_ARGS__)
#else
#define OUT(...) printf(__VA_ARGS__)
#endif

static uint32_t rng = 12345;
static uint32_t rnd(void) { rng = rng * 1103515245u + 12345u; return rng >> 8; }

static uint32_t crc_table[256];
static uint32_t crc32_buf(const uint8_t *p, size_t n)
{
    if (!crc_table[1])
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crc_table[i] = c;
        }
    uint32_t c = 0xFFFFFFFFu;
    while (n--) c = crc_table[(c ^ *p++) & 0xFF] ^ (c >> 8);
    return ~c;
}

static int cmp_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static uint32_t fib(uint32_t n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }

// bytecode VM: a switch on opcodes compiles to a jump table (indirect jumps)
static uint32_t vm_run(const uint8_t *code, int len, int iters)
{
    uint32_t stack[64], sp = 0, acc = 0;
    for (int i = 0; i < 64; i++) stack[i] = (uint32_t)i * 0x01010101u;
    for (int it = 0; it < iters; it++) {
        for (int pc = 0; pc < len; pc++) {
            switch (code[pc]) {
            case 0: stack[sp++ & 63] = acc; break;
            case 1: acc = stack[--sp & 63] + acc; break;
            case 2: acc ^= acc << 3; break;
            case 3: acc += 0x9E3779B9u; break;
            case 4: acc = (acc >> 5) | (acc << 27); break;
            case 5: acc *= 2654435761u; break;
            case 6: acc -= stack[(sp - 1) & 63]; break;
            case 7: acc = ~acc; break;
            default: acc++; break;
            }
        }
    }
    return acc ^ sp;
}

// tiny LZ77: compress then decompress, return crc of both
static int lz_compress(const uint8_t *in, int n, uint8_t *out)
{
    int o = 0, i = 0;
    while (i < n) {
        int best = 0, dist = 0;
        for (int j = i - 1; j >= 0 && j >= i - 255; j--) {
            int l = 0;
            while (l < 255 && i + l < n && in[j + l] == in[i + l]) l++;
            if (l > best) { best = l; dist = i - j; }
        }
        if (best >= 3) { out[o++] = 0xFF; out[o++] = (uint8_t)dist; out[o++] = (uint8_t)best; i += best; }
        else { uint8_t c = in[i++]; out[o++] = c; if (c == 0xFF) out[o++] = 0; }
    }
    return o;
}
static int lz_decompress(const uint8_t *in, int n, uint8_t *out)
{
    int o = 0, i = 0;
    while (i < n) {
        uint8_t c = in[i++];
        if (c != 0xFF) { out[o++] = c; continue; }
        uint8_t d = in[i++];
        if (d == 0) { out[o++] = 0xFF; continue; }
        uint8_t l = in[i++];
        for (int k = 0; k < l; k++, o++) out[o] = out[o - d];
    }
    return o;
}

static uint8_t buf[1 << 20], buf2[1 << 20];
static int ints[50000];
static float fa[48][48], fb[48][48], fc[48][48];
static int32_t ia[64][64], ib[64][64], ic[64][64];

int main(void)
{
    // crc over 1 MB of pseudo-random data
    for (size_t i = 0; i < sizeof buf; i++) buf[i] = (uint8_t)rnd();
    OUT("cpubench: crc32 %08x\n", (unsigned)crc32_buf(buf, sizeof buf));

    // qsort (libc: function pointer calls)
    for (int i = 0; i < 50000; i++) ints[i] = (int)rnd() - 0x400000;
    qsort(ints, 50000, sizeof(int), cmp_int);
    OUT("cpubench: qsort %08x\n", (unsigned)crc32_buf((const uint8_t *)ints, sizeof ints));

    // integer matrix multiply
    for (int i = 0; i < 64; i++)
        for (int j = 0; j < 64; j++) { ia[i][j] = (int32_t)(rnd() & 0xFFF) - 2048; ib[i][j] = (int32_t)(rnd() & 0xFFF) - 2048; }
    for (int r = 0; r < 4; r++)
        for (int i = 0; i < 64; i++)
            for (int j = 0; j < 64; j++) {
                int32_t s = 0;
                for (int k = 0; k < 64; k++) s += ia[i][k] * ib[k][j];
                ic[i][j] = s + r;
            }
    OUT("cpubench: imatmul %08x\n", (unsigned)crc32_buf((const uint8_t *)ic, sizeof ic));

    // float matrix multiply (scalar float math)
    for (int i = 0; i < 48; i++)
        for (int j = 0; j < 48; j++) { fa[i][j] = (float)(rnd() % 1000) / 100.0f; fb[i][j] = (float)(rnd() % 1000) / 250.0f; }
    for (int i = 0; i < 48; i++)
        for (int j = 0; j < 48; j++) {
            float s = 0;
            for (int k = 0; k < 48; k++) s += fa[i][k] * fb[k][j];
            fc[i][j] = s;
        }
    OUT("cpubench: fmatmul %08x\n", (unsigned)crc32_buf((const uint8_t *)fc, sizeof fc));

    // double transcendental math (x87 on i386)
    double acc = 0;
    for (int i = 1; i < 4000; i++) acc += sin(i * 0.001) * cos(i * 0.002) + sqrt((double)i) / (1.0 + log((double)i));
    OUT("cpubench: dmath %d\n", (int)(acc * 1000.0));

    // 64-bit arithmetic: add/sub with carry, multiply, divide (library helpers)
    uint64_t h = 0x123456789ABCDEFull;
    int64_t sacc = 0;
    for (int i = 0; i < 20000; i++) {
        h = h * 6364136223846793005ull + 1442695040888963407ull;
        sacc += (int64_t)(h >> 17) - (int64_t)(h & 0xFFFFFFFF);
        if ((i & 63) == 0) sacc /= ((int64_t)(i & 0xFF) + 3);
    }
    OUT("cpubench: int64 %08x%08x %08x%08x\n", (unsigned)(h >> 32), (unsigned)h, (unsigned)((uint64_t)sacc >> 32), (unsigned)sacc);

    // bytecode VM (jump table)
    uint8_t code[200];
    for (int i = 0; i < 200; i++) code[i] = (uint8_t)(rnd() % 9);
    OUT("cpubench: vm %08x\n", (unsigned)vm_run(code, 200, 3000));

    // recursion
    OUT("cpubench: fib %u\n", (unsigned)fib(24));

    // strings
    char s[256];
    uint32_t sh = 0;
    for (int i = 0; i < 3000; i++) {
        snprintf(s, sizeof s, "item %d of %u: %x %s", i, (unsigned)rnd(), (unsigned)(i * 2654435761u), i & 1 ? "odd" : "even");
        sh = sh * 31 + (uint32_t)strlen(s) + (uint32_t)(strstr(s, "odd") != NULL) + (uint32_t)(strcmp(s, "item 5") > 0);
    }
    OUT("cpubench: strings %08x\n", (unsigned)sh);

    // memcpy / memset over 1 MB
    for (int r = 0; r < 8; r++) {
        memcpy(buf2, buf, sizeof buf);
        memset(buf + r * 4096, r, 4096);
    }
    OUT("cpubench: mem %08x\n", (unsigned)crc32_buf(buf2, sizeof buf2) ^ crc32_buf(buf, sizeof buf));

    // LZ round trip over 64 KB of compressible data
    for (int i = 0; i < 65536; i++) buf[i] = (uint8_t)("the quick brown fox "[(i / 3) % 20] + (i % 7 == 0));
    int cn = lz_compress(buf, 65536, buf2);
    int dn = lz_decompress(buf2, cn, buf + 65536);
    OUT("cpubench: lz %d %d %08x\n", cn, dn, (unsigned)crc32_buf(buf + 65536, dn));

    OUT("cpubench: DONE\n");
#ifndef HOST
    HalReturnToFirmware(HalQuickRebootRoutine);
#endif
    return 0;
}
