// x86-32 decoder (x86_decode.h): prefixes, the one-byte and 0F opcode maps, ModRM / SIB / displacement / immediates, and
// the mnemonic names for logs
#include "cpu/x86_decode.h"
#include "cpu/x86_cpu.h"

#include <stdio.h>

namespace x86 {

// Operand-layout class per opcode:
//   .  no ModRM, no immediate     M  ModRM               b  imm8          z  imm16/32 (operand size)
//   w  imm16                       B  ModRM + imm8        Z  ModRM + imm16/32
//   o  moffs (address size)        e  imm16 + imm8 (ENTER) a  far pointer (imm16/32 + sel16)
//   g  group 3 byte (imm8 if /0,/1) G group 3 (imm16/32 if /0,/1)
//   P  prefix   E  0F escape   x  invalid on a Pentium III
static const char k_map1[257] =
    "MMMMbz..MMMMbz.E"  // 00
    "MMMMbz..MMMMbz.."  // 10
    "MMMMbzP.MMMMbzP."  // 20
    "MMMMbzP.MMMMbzP."  // 30
    "................"  // 40
    "................"  // 50
    "..MMPPPPzZbB...."  // 60
    "bbbbbbbbbbbbbbbb"  // 70
    "BZBBMMMMMMMMMMMM"  // 80
    "..........a....."  // 90
    "oooo....bz......"  // A0
    "bbbbbbbbzzzzzzzz"  // B0
    "BBw.MMBZe.w..b.."  // C0
    "MMMMbb..MMMMMMMM"  // D0
    "bbbbbbbbzzab...."  // E0
    "P.PP..gG......MM"; // F0

static const char k_map2[257] =
    "MMMMxx.x..x.xMxx"  // 00
    "MMMMMMMMMMMMMMMM"  // 10
    "MMMMxxxxMMMMMMMM"  // 20
    "......xxxxxxxxxx"  // 30
    "MMMMMMMMMMMMMMMM"  // 40
    "MMMMMMMMMMMMMMMM"  // 50
    "MMMMMMMMMMMMMMMM"  // 60
    "BBBBMMM.xxxxxxMM"  // 70
    "zzzzzzzzzzzzzzzz"  // 80
    "MMMMMMMMMMMMMMMM"  // 90
    "...MBMxx...MBMMM"  // A0
    "MMMMMMMMxMBMMMMM"  // B0
    "MMBMBBBM........"  // C0
    "xMMMMMMMMMMMMMMM"  // D0
    "MMMMMMMMMMMMMMMM"  // E0
    "xMMMMMMMMMMMMMMx"; // F0

static_assert(sizeof(k_map1) == 257 && sizeof(k_map2) == 257, "opcode maps must have 256 entries");

DecodeResult decode(const uint8_t *p, size_t avail, Insn &in)
{
    const size_t lim = avail < 15 ? avail : 15;
    size_t i = 0;
    in = Insn{};
    in.opsize = 4;
    in.adsize = 4;
    in.seg = SEG_NONE;
    in.base = in.index = -1;
    in.scale = 1;

#define NEED(n)                                                                       \
    do {                                                                              \
        if (i + (n) > lim) return avail < 15 ? DecodeResult::NEED_MORE : DecodeResult::INVALID; \
    } while (0)

    // prefixes
    for (;;) {
        NEED(1);
        uint8_t b = p[i];
        switch (b) {
        case 0x66: in.opsize = 2; in.opsize_prefix = true; i++; continue;
        case 0x67: in.adsize = 2; i++; continue;
        case 0xF0: in.lock = true; i++; continue;
        case 0xF2: case 0xF3: in.rep = b; i++; continue;
        case 0x26: in.seg = ES; i++; continue;
        case 0x2E: in.seg = CS; i++; continue;
        case 0x36: in.seg = SS; i++; continue;
        case 0x3E: in.seg = DS; i++; continue;
        case 0x64: in.seg = FS; i++; continue;
        case 0x65: in.seg = GS; i++; continue;
        }
        break;
    }

    NEED(1);
    uint8_t b = p[i++];
    char kind;
    if (b == 0x0F) {
        NEED(1);
        b = p[i++];
        in.op = 0x100 | b;
        kind = k_map2[b];
    } else {
        in.op = b;
        kind = k_map1[b];
    }
    if (kind == 'x') return DecodeResult::INVALID;

    bool modrm = kind == 'M' || kind == 'B' || kind == 'Z' || kind == 'g' || kind == 'G';
    if (modrm) {
        NEED(1);
        uint8_t m = p[i++];
        in.has_modrm = true;
        in.mod = m >> 6;
        in.reg = (m >> 3) & 7;
        in.rm = m & 7;
        if (in.mod != 3) {
            if (in.adsize == 4) {
                if (in.rm == 4) {
                    NEED(1);
                    uint8_t sib = p[i++];
                    in.scale = (uint8_t)(1u << (sib >> 6));
                    uint8_t idx = (sib >> 3) & 7, base = sib & 7;
                    in.index = idx == 4 ? -1 : (int8_t)idx;
                    if (base == 5 && in.mod == 0) {
                        in.base = -1;
                        NEED(4);
                        in.disp = (int32_t)ld32(p + i);
                        i += 4;
                    } else {
                        in.base = (int8_t)base;
                    }
                } else if (in.rm == 5 && in.mod == 0) {
                    NEED(4);
                    in.disp = (int32_t)ld32(p + i);
                    i += 4;
                } else {
                    in.base = (int8_t)in.rm;
                }
                if (in.mod == 1) {
                    NEED(1);
                    in.disp = (int8_t)p[i++];
                } else if (in.mod == 2) {
                    NEED(4);
                    in.disp = (int32_t)ld32(p + i);
                    i += 4;
                }
                in.ss_default = in.base == ESP || in.base == EBP;
            } else {
                static const int8_t b16[8] = {EBX, EBX, EBP, EBP, ESI, EDI, EBP, EBX};
                static const int8_t x16[8] = {ESI, EDI, ESI, EDI, -1, -1, -1, -1};
                if (in.mod == 0 && in.rm == 6) {
                    NEED(2);
                    in.disp = (int16_t)ld16(p + i);
                    i += 2;
                } else {
                    in.base = b16[in.rm];
                    in.index = x16[in.rm];
                    in.ss_default = in.rm == 2 || in.rm == 3 || in.rm == 6;
                    if (in.mod == 1) {
                        NEED(1);
                        in.disp = (int8_t)p[i++];
                    } else if (in.mod == 2) {
                        NEED(2);
                        in.disp = (int16_t)ld16(p + i);
                        i += 2;
                    }
                }
            }
        }
    }

    unsigned isz = 0, isz2 = 0;
    switch (kind) {
    case 'b': case 'B': isz = 1; break;
    case 'z': case 'Z': isz = in.opsize; break;
    case 'w': isz = 2; break;
    case 'o': isz = in.adsize; break;
    case 'e': isz = 2; isz2 = 1; break;
    case 'a': isz = in.opsize; isz2 = 2; break;
    case 'g': isz = in.reg < 2 ? 1 : 0; break;
    case 'G': isz = in.reg < 2 ? in.opsize : 0; break;
    }
    if (isz) {
        NEED(isz);
        in.imm = isz == 1 ? p[i] : isz == 2 ? ld16(p + i) : ld32(p + i);
        i += isz;
        in.imm_size = (uint8_t)isz;
    }
    if (isz2) {
        NEED(isz2);
        in.imm2 = isz2 == 1 ? p[i] : ld16(p + i);
        i += isz2;
    }
#undef NEED
    in.len = (uint8_t)i;
    return DecodeResult::OK;
}

const char *op_name(const Insn &in)
{
    static const char *const g1[8] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
    static const char *const g2[8] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"};
    static const char *const g3[8] = {"test", "test", "not", "neg", "mul", "imul", "div", "idiv"};
    static const char *const g5[8] = {"inc", "dec", "call", "callf", "jmp", "jmpf", "push", "(bad)"};
    static const char *const cc[16] = {"o", "no", "b", "ae", "e", "ne", "be", "a",
                                       "s", "ns", "p", "np", "l", "ge", "le", "g"};
    static char buf[24];
    unsigned o = in.op;
    if (o < 0x40 && (o & 7) < 6) return g1[(o >> 3) & 7];
    if (o >= 0x80 && o <= 0x83) return g1[in.reg];
    if (o == 0xC0 || o == 0xC1 || (o >= 0xD0 && o <= 0xD3)) return g2[in.reg];
    if (o == 0xF6 || o == 0xF7) return g3[in.reg];
    if (o == 0xFE || o == 0xFF) return g5[in.reg];
    if (o >= 0x70 && o <= 0x7F) { snprintf(buf, sizeof buf, "j%s", cc[o & 15]); return buf; }
    if (o >= 0x180 && o <= 0x18F) { snprintf(buf, sizeof buf, "j%s", cc[o & 15]); return buf; }
    if (o >= 0x190 && o <= 0x19F) { snprintf(buf, sizeof buf, "set%s", cc[o & 15]); return buf; }
    if (o >= 0x140 && o <= 0x14F) { snprintf(buf, sizeof buf, "cmov%s", cc[o & 15]); return buf; }
    switch (o) {
    case 0x27: return "daa"; case 0x2F: return "das"; case 0x37: return "aaa"; case 0x3F: return "aas";
    case 0x60: return "pusha"; case 0x61: return "popa"; case 0x68: case 0x6A: return "push";
    case 0x69: case 0x6B: case 0x1AF: return "imul";
    case 0x84: case 0x85: case 0xA8: case 0xA9: return "test";
    case 0x86: case 0x87: return "xchg"; case 0x88: case 0x89: case 0x8A: case 0x8B: return "mov";
    case 0x8D: return "lea"; case 0x8F: return "pop"; case 0x90: return "nop";
    case 0x98: return "cwde"; case 0x99: return "cdq"; case 0x9C: return "pushf"; case 0x9D: return "popf";
    case 0x9E: return "sahf"; case 0x9F: return "lahf";
    case 0xA4: case 0xA5: return "movs"; case 0xA6: case 0xA7: return "cmps"; case 0xAA: case 0xAB: return "stos";
    case 0xAC: case 0xAD: return "lods"; case 0xAE: case 0xAF: return "scas";
    case 0xC2: case 0xC3: return "ret"; case 0xC6: case 0xC7: return "mov"; case 0xC8: return "enter";
    case 0xC9: return "leave"; case 0xCC: return "int3"; case 0xCD: return "int";
    case 0xD4: return "aam"; case 0xD5: return "aad"; case 0xD7: return "xlat";
    case 0xE0: return "loopne"; case 0xE1: return "loope"; case 0xE2: return "loop"; case 0xE3: return "jecxz";
    case 0xE8: return "call"; case 0xE9: case 0xEB: return "jmp"; case 0xF4: return "hlt"; case 0xF5: return "cmc";
    case 0xF8: return "clc"; case 0xF9: return "stc"; case 0xFC: return "cld"; case 0xFD: return "std";
    case 0x1A2: return "cpuid"; case 0x131: return "rdtsc";
    case 0x1A3: return "bt"; case 0x1AB: return "bts"; case 0x1B3: return "btr"; case 0x1BB: return "btc";
    case 0x1BA: { static const char *const g8[8] = {"?", "?", "?", "?", "bt", "bts", "btr", "btc"}; return g8[in.reg]; }
    case 0x1A4: case 0x1A5: return "shld"; case 0x1AC: case 0x1AD: return "shrd";
    case 0x1B0: case 0x1B1: return "cmpxchg"; case 0x1C7: return "cmpxchg8b";
    case 0x1B6: case 0x1B7: return "movzx"; case 0x1BE: case 0x1BF: return "movsx";
    case 0x1BC: return "bsf"; case 0x1BD: return "bsr"; case 0x1C0: case 0x1C1: return "xadd";
    }
    if (o >= 0x40 && o <= 0x47) return "inc";
    if (o >= 0x48 && o <= 0x4F) return "dec";
    if (o >= 0x50 && o <= 0x57) return "push";
    if (o >= 0x58 && o <= 0x5F) return "pop";
    if (o >= 0x91 && o <= 0x97) return "xchg";
    if (o >= 0xB0 && o <= 0xBF) return "mov";
    if (o >= 0x1C8 && o <= 0x1CF) return "bswap";
    if (o >= 0xD8 && o <= 0xDF) {
        if (in.mod == 3) snprintf(buf, sizeof buf, "%02x/%u r%u", o, in.reg, in.rm);
        else snprintf(buf, sizeof buf, "%02x/%u mem", o, in.reg);
        return buf;
    }
    snprintf(buf, sizeof buf, "op_%03x", o);
    return buf;
}

}  // namespace x86
