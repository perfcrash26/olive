// NV2A register offsets and helpers shared by the device's files (nv2a.cpp, pfifo.cpp, gpu_thread.cpp). Not an
// interface outside src/hw/nv2a.
#pragma once
#include "hw/nv2a/nv2a.h"

namespace olive {

// block bases inside the MMIO window
enum : uint32_t {
    PFIFO = 0x002000, PTIMER = 0x009000, PFB = 0x100000, PGRAPH = 0x400000, PRAMDAC = 0x680000, PRAMIN = 0x700000,
    USER = 0x800000,
};
// PFIFO registers (block offsets)
enum : uint32_t {
    PF_INTR_0 = 0x100, PF_INTR_EN_0 = 0x140, PF_RAMHT = 0x210, PF_RUNOUT_STATUS = 0x400, PF_MODE = 0x504,
    PF_CACHE1_PUSH0 = 0x1200, PF_CACHE1_PUSH1 = 0x1204, PF_CACHE1_STATUS = 0x1214, PF_CACHE1_DMA_PUSH = 0x1220,
    PF_CACHE1_DMA_STATE = 0x1228, PF_CACHE1_DMA_INSTANCE = 0x122C, PF_CACHE1_DMA_CTL = 0x1230,
    PF_CACHE1_DMA_PUT = 0x1240, PF_CACHE1_DMA_GET = 0x1244, PF_CACHE1_REF = 0x1248, PF_CACHE1_DMA_SUBROUTINE = 0x124C,
    PF_CACHE1_PULL0 = 0x1250, PF_CACHE1_DMA_DCOUNT = 0x12A0, PF_CACHE1_DMA_GET_JMP_SHADOW = 0x12A4,
    PF_CACHE1_DMA_RSVD_SHADOW = 0x12A8, PF_CACHE1_DMA_DATA_SHADOW = 0x12AC,
};
// PGRAPH registers (block offsets)
enum : uint32_t {
    PG_INTR = 0x100, PG_NSOURCE = 0x108, PG_INTR_EN = 0x140, PG_STATUS = 0x700, PG_TRAPPED_ADDR = 0x704,
    PG_TRAPPED_DATA_LOW = 0x708, PG_FIFO = 0x720, PG_INTR_ERROR = 1u << 20,
};

// the pusher must wait (inline: the pusher's loop and pusher_ready test it per word / per PUT write)
inline bool Nv2a::pusher_stalled() const
{
    // PGRAPH FIFO access off (the interrupt handler has it), or a software-method interrupt not yet acknowledged
    // FLIP_STALL: until the vblank handler has flipped (read index != write index), as in xemu
    if (waiting_for_flip_ && flip_get(24) == flip_get(20)) return true;
    return !(pgraph_[PG_FIFO >> 2] & 1) || (pgraph_intr_ & PG_INTR_ERROR);
}

}  // namespace olive
