// x86-32 instruction decoder (Pentium III: i386 integer, x87, MMX, SSE1). Shared by the interpreter and the JIT tiers.
// Decoding is by opcode map, not mnemonic: Insn::op is 0x000-0x0FF for one-byte opcodes and 0x100-0x1FF for 0F xx.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace x86 {

struct Insn {
    uint16_t op;       // opcode (0x1xx = 0F map)
    uint8_t len;       // total length including prefixes
    uint8_t opsize;    // 2 or 4: size of "v" operands (66 prefix)
    uint8_t adsize;    // 2 or 4: address size (67 prefix)
    uint8_t seg;       // segment override or SEG_NONE
    uint8_t rep;       // 0, 0xF2 or 0xF3 (last one wins, as on hardware)
    bool lock;
    bool opsize_prefix;  // 66 seen (SSE uses it as a mandatory prefix)
    bool has_modrm;
    uint8_t mod, reg, rm;
    // memory operand (mod != 3): offset = base + index*scale + disp, wrapped to adsize
    int8_t base, index;  // -1 = none (16-bit addressing uses the same fields: BX/BP/SI/DI)
    uint8_t scale;       // 1, 2, 4, 8
    bool ss_default;     // default segment is SS (EBP/ESP based)
    int32_t disp;
    uint32_t imm;   // first immediate (sign- or zero-extension is up to the executor; raw value here)
    uint32_t imm2;  // second immediate: ENTER's level byte, far pointer selector
    uint8_t imm_size;
};

enum class DecodeResult { OK, NEED_MORE, INVALID };

// Decode one instruction from `bytes` (`avail` bytes readable). Prefix limit and 15-byte limit enforced.
DecodeResult decode(const uint8_t *bytes, size_t avail, Insn &out);

// Mnemonic-ish name for logs and test reports (never used for dispatch).
const char *op_name(const Insn &in);

}  // namespace x86
