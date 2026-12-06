#pragma once
#include <stddef.h>
#include <stdint.h>

struct ReplayResult {
    uint32_t run, pass, fail, unimpl, forms_failing;
    bool bad_file;
};

namespace x86 { struct Cpu; struct Memory; }
// Optional engine under test (default: the interpreter). setup gets the vector memory once: the scratch area
// (host pointer, guest base, size) is the RAM-like window for a JIT's fast paths.
extern void (*g_replay_engine)(x86::Cpu &);
extern void (*g_replay_setup)(x86::Memory &mem, uint8_t *scr, uint32_t scr_base, uint32_t scr_size);

// Runs every vector in `data` (a vectors.bin image). `log` gets one line per report entry.
ReplayResult replay_vectors(const uint8_t *data, size_t size, void (*log)(const char *), int max_fail_logs);
