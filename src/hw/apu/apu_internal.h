// The APU's internals shared by its files: register and voice-struct offsets, PIO methods, envelope states, the
// attenuation. Not an interface outside src/hw/apu.
#pragma once
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <string>

#include "hw/apu/apu.h"

namespace olive {

namespace {
constexpr uint32_t PAPU_ISTS = 0x1000, PAPU_IEN = 0x1004, PAPU_FECV = 0x1110, PAPU_FEAV = 0x1118, PAPU_FENADDR = 0x115C,
                   PAPU_FEMEMADDR = 0x1324, PAPU_FEMEMDATA = 0x1334, PAPU_SECTL = 0x2000, PAPU_XGSCNT = 0x200C,
                   PAPU_VPVADDR = 0x202C, PAPU_VPSGEADDR = 0x2030, PAPU_VPSSLADDR = 0x2034, PAPU_GPSADDR = 0x2040;
constexpr uint32_t PAPU_TVL[3] = {0x2054, 0x2060, 0x206C};  // top of the 2D, 3D and multipass voice lists
constexpr uint32_t ISTS_GINTSTS = 1, ISTS_FETINTSTS = 1 << 4, ISTS_FENINTSTS = 1 << 5, ISTS_FEVINTSTS = 1 << 6;
// front-end traps (software methods): FECTL mode / reason, the decoded method and parameter, the enables
constexpr uint32_t PAPU_FECTL = 0x1100, PAPU_FEDECMETH = 0x1300, PAPU_FEDECPARAM = 0x1304, PAPU_FETFORCE1 = 0x1504;
constexpr uint32_t FECTL_FEMETHMODE = 0xE0, FECTL_FEMETHMODE_TRAPPED = 0xE0, FECTL_FETRAPREASON = 0xF00,
                   FECTL_FETRAPREASON_REQUESTED = 0xF00, FETFORCE1_SE2FE_IDLE_VOICE = 1u << 15, SE2FE_IDLE_VOICE = 0x8000;
constexpr uint32_t VP_BASE = 0x20000;
// PIO methods (VP_BASE + method)
constexpr uint32_t PIO_FREE = 0x10, PIO_SET_ANTECEDENT = 0x120, PIO_VOICE_ON = 0x124, PIO_VOICE_OFF = 0x128,
                   PIO_VOICE_RELEASE = 0x12C, PIO_VOICE_PAUSE = 0x140, PIO_SET_CURRENT_SSL = 0x190,
                   PIO_SUBMIX_HEADROOM = 0x200, PIO_HRTF_HEADROOM = 0x280, PIO_HRTF_SUBMIXES = 0x2C0,
                   PIO_SET_CURRENT_VOICE = 0x2F8, PIO_SSL_A = 0x320, PIO_SSL_B = 0x35C, PIO_INBUF_SGE = 0x804,
                   PIO_INBUF_SGE_OFFSET = 0x808;
// voice struct (0x80 bytes at VPVADDR + handle * 0x80)
constexpr uint32_t PAVS_SIZE = 0x80, V_VBIN = 0x00, V_FMT = 0x04, V_ENV0 = 0x08, V_ENVA = 0x0C, V_PSL_START = 0x20,
                   V_PSH_SAMPLE = 0x24, V_ECNT = 0x34, V_PAR_STATE = 0x54, V_PAR_OFFSET = 0x58, V_PAR_NEXT = 0x5C,
                   V_VOLA = 0x60, V_VOLB = 0x64, V_VOLC = 0x68, V_LFO_ENV = 0x6C, V_PITCH_LINK = 0x7C;
constexpr uint32_t STATE_PAUSED = 1u << 18, STATE_ACTIVE = 1u << 21;
enum Env { ENV_OFF, ENV_DELAY, ENV_ATTACK, ENV_HOLD, ENV_DECAY, ENV_SUSTAIN, ENV_RELEASE, ENV_FORCE_RELEASE };
constexpr unsigned FRAME = 32, NBINS = 32;
const bool mix_trace = getenv("OLIVE_TRACE_APUMIX") != nullptr;  // per-voice levels and gains once a second

}  // namespace

float attenuate(uint32_t vol);  // 12-bit attenuation in 1/64 dB -> gain; 0xFFF is silence (mixer.cpp)

// voice v's struct in guest memory
inline uint32_t Apu::voice_addr(uint32_t v) const { return regs_[PAPU_VPVADDR >> 2] + v * PAVS_SIZE; }

}  // namespace olive
