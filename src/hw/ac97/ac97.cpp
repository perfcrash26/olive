// MCPX AC97 audio controller (hw/ac97/ac97.h): registers, the PCM-out / S/PDIF descriptor walks and their interrupts
#include "hw/ac97/ac97.h"

namespace olive {

namespace {
// per bus-master register block offsets
enum : uint32_t { BDBAR = 0x0, CIV = 0x4, LVI = 0x5, SR = 0x6, PICB = 0x8, PIV = 0xA, CR = 0xB };
// status bits: DMA halted, current = last valid, last valid buffer completed, buffer completed, FIFO error
enum : uint16_t { SR_DCH = 1, SR_CELV = 2, SR_LVBCI = 4, SR_BCIS = 8, SR_FIFOE = 16 };
// control bits: run, reset, interrupt enables (last valid, on completion, FIFO error)
enum : uint8_t { CR_RPBM = 1, CR_RR = 2, CR_LVBIE = 4, CR_IOCE = 8, CR_FEIE = 16 };
constexpr uint32_t GLOB_CNT = 0x12C, GLOB_STA = 0x130;
constexpr uint64_t RATE = 48000, TICKS = 10000000;  // samples per second, 100 ns units per second
}  // namespace

uint32_t Ac97::ram32(uint32_t pa) const
{
    pa &= (ram_size - 1) & ~3u;
    return ram[pa] | ram[pa + 1] << 8 | ram[pa + 2] << 16 | (uint32_t)ram[pa + 3] << 24;
}

uint32_t Ac97::read(uint32_t off, unsigned size)
{
    off &= 0x1FF;
    if (off == GLOB_STA)  // primary codec ready and the channels' interrupt bits (DSOUND's ISR tests 0x40 / 0x10 first)
        return r32(GLOB_STA) | 0x100 | (chan_irq(ch_[0]) ? 0x40 : 0) | (chan_irq(ch_[1]) ? 0x10 : 0);
    if (size == 1) return r8(off);
    if (size == 2) return r16(off);
    return r32(off);
}

void Ac97::reset_channel(Channel &c)
{
    for (uint32_t a = c.base + CIV; a < c.base + 0x10; a++) regs_[a] = 0;
    w16(c.base + SR, SR_DCH);
    c.active = false;
    c.fresh = true;
}

void Ac97::write(uint32_t off, unsigned size, uint32_t val)
{
    off &= 0x1FF;
    for (Channel &c : ch_) {
        // status: the event bits are write-1-to-clear (also when written as part of a wider access)
        uint32_t sr = c.base + SR;
        if (off <= sr && sr < off + size) {
            uint16_t v = (uint16_t)(val >> (8 * (sr - off)));
            if (size == 1) v &= 0xFF;
            w16(sr, r16(sr) & ~(v & (SR_LVBCI | SR_BCIS | SR_FIFOE)));
            // the rest of a wider write (e.g. a 32-bit write starting at LVI) still lands
            for (unsigned i = 0; i < size; i++) {
                uint32_t a = off + i;
                if (a != sr && a != sr + 1) regs_[a] = (uint8_t)(val >> (8 * i));
            }
            return;
        }
        uint32_t cr = c.base + CR;
        if (off <= cr && cr < off + size) {
            for (unsigned i = 0; i < size; i++) regs_[off + i] = (uint8_t)(val >> (8 * i));
            if (regs_[cr] & CR_RR) {
                reset_channel(c);
                regs_[cr] &= ~CR_RR;
            }
            return;
        }
    }
    for (unsigned i = 0; i < size && off + i < sizeof regs_; i++) regs_[off + i] = (uint8_t)(val >> (8 * i));
}

bool Ac97::load(Channel &c)
{
    uint32_t d = r32(c.base + BDBAR) + 8 * r8(c.base + CIV);
    c.addr = ram32(d);
    uint16_t len = (uint16_t)ram32(d + 4);
    w16(c.base + PICB, len);
    regs_[c.base + PIV] = (uint8_t)((r8(c.base + CIV) + 1) & 31);
    return len != 0;
}

void Ac97::play(Channel &c, unsigned frames, bool pcm)
{
    uint64_t left = 2ull * frames;  // stereo 16-bit
    while (left && c.active) {
        uint16_t picb = r16(c.base + PICB);
        uint64_t n = picb < left ? picb : left;
        for (uint64_t i = 0; i < n && pcm; i++) {
            uint32_t pa = (c.addr + 2 * (uint32_t)i) & (ram_size - 1);
            uint8_t lo = ram[pa], hi = ram[(pa + 1) & (ram_size - 1)];
            if (keep_output) out.push_back((int16_t)(lo | hi << 8));
            if (!hash_limit || words < hash_limit) {
                hash = (hash ^ lo) * 16777619u;
                hash = (hash ^ hi) * 16777619u;
            }
            words++;
            if (hash_limit && words == hash_limit) hash_done = true;
        }
        c.addr += 2 * (uint32_t)n;
        left -= n;
        picb = (uint16_t)(picb - n);
        w16(c.base + PICB, picb);
        while (c.active && r16(c.base + PICB) == 0) {
            // buffer done: completion interrupt if asked, then the next descriptor or a halt after the last valid one
            uint32_t d = r32(c.base + BDBAR) + 8 * r8(c.base + CIV);
            uint16_t ctl = (uint16_t)(ram32(d + 4) >> 16);
            uint16_t sr = r16(c.base + SR);
            if (ctl & 0x8000) sr |= SR_BCIS;
            if (r8(c.base + CIV) == (r8(c.base + LVI) & 31)) {  // LVI is 5 bits, as CIV (a full-byte compare never matched: endless loop)
                sr |= SR_LVBCI | SR_DCH | SR_CELV;
                c.active = false;
            } else {
                regs_[c.base + CIV] = (uint8_t)((r8(c.base + CIV) + 1) & 31);
                load(c);
            }
            w16(c.base + SR, sr);
        }
    }
}

bool Ac97::chan_irq(const Channel &c) const
{
    uint16_t sr = r16(c.base + SR);
    uint8_t cr = r8(c.base + CR);
    return ((cr & CR_IOCE) && (sr & SR_BCIS)) || ((cr & CR_LVBIE) && (sr & SR_LVBCI)) || ((cr & CR_FEIE) && (sr & SR_FIFOE));
}

bool Ac97::irq() const
{
    for (const Channel &c : ch_)
        if (chan_irq(c)) return true;
    return false;
}

bool Ac97::tick(uint64_t now)
{
    if (!ram) return false;
    if (!started_) { last_ = now; started_ = true; }
    if (now <= last_) return irq();
    uint64_t acc = (now - last_) * RATE + frac_;
    last_ = now;
    unsigned frames;
    if (acc <= 0xFFFFFFFFu) {  // the usual step: a 32-bit division (64-bit was __udivdi3 every tick)
        frames = (uint32_t)acc / (uint32_t)TICKS, frac_ = (uint32_t)acc % (uint32_t)TICKS;
    } else {
        frames = (unsigned)(acc / TICKS), frac_ = acc % TICKS;
    }
    for (unsigned k = 0; k < 2; k++) {
        Channel &c = ch_[k];
        if (!(r8(c.base + CR) & CR_RPBM)) continue;  // paused
        if (!c.active) {
            // start: the first time at CIV, after a halt once a new last-valid index was written
            if (c.fresh) {
                c.fresh = false;
                c.active = load(c);
            } else if ((r8(c.base + LVI) & 31) != r8(c.base + CIV)) {
                regs_[c.base + CIV] = (uint8_t)((r8(c.base + CIV) + 1) & 31);
                c.active = load(c);
            }
            if (c.active) w16(c.base + SR, r16(c.base + SR) & ~(SR_DCH | SR_CELV));
        }
        play(c, frames, k == 0);
    }
    return irq();
}

}  // namespace olive
