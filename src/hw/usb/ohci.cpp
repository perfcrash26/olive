// MCPX USB OHCI controller (hw/usb/ohci.h): registers, the 1 ms frame with its endpoint and transfer descriptors, and
// the gamepad's enumeration (descriptors, SETUP requests) and input reports
#include "hw/usb/ohci.h"
#include "common/log.h"  // OLIVE_RELEASE

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace olive {

namespace {
bool trace() { static const bool t = !OLIVE_RELEASE && getenv("OLIVE_TRACE_USB") != nullptr; return t; }  // release builds: off
enum : unsigned {
    REVISION = 0, CONTROL, COMMAND, ISTATUS, IENABLE, IDISABLE, HCCA, PERIOD_CUR, CTRL_HEAD, CTRL_CUR, BULK_HEAD, BULK_CUR,
    DONE_HEAD, FM_INTERVAL, FM_REMAINING, FM_NUMBER, PERIODIC_START, LS_THRESHOLD, RH_DESC_A, RH_DESC_B, RH_STATUS,
    RH_PORT0,
};
// interrupt status bits: writeback done head, start of frame, root hub status change; master enable
enum : uint32_t { WDH = 1u << 1, SF = 1u << 2, RHSC = 1u << 6, MIE = 1u << 31 };
// port status: connected, enabled, suspended, reset, powered, low speed; change bits
enum : uint32_t { CCS = 1, PES = 2, PSS = 4, PRS = 16, PPS = 256, LSDA = 512, CSC = 1u << 16, PESC = 1u << 17,
                  PSSC = 1u << 18, OCIC = 1u << 19, PRSC = 1u << 20 };
constexpr uint64_t FRAME = 10000;  // 1 ms in 100 ns units
constexpr unsigned PAD_PORT = 2;    // root port 3: controller port 1 on an Xbox (player 1)

// Duke controller descriptors (as xemu's usb-xid presents them)
const uint8_t DEV_DESC[18] = {18, 1, 0x10, 0x01, 0, 0, 0, 0x40, 0x5E, 0x04, 0x02, 0x02, 0x00, 0x01, 0, 0, 0, 1};
const uint8_t CFG_DESC[32] = {9, 2, 32, 0, 1, 1, 0, 0x80, 50,
                              9, 4, 0, 0, 2, 0x58, 0x42, 0, 0,
                              7, 5, 0x81, 3, 0x20, 0, 4,
                              7, 5, 0x02, 3, 0x20, 0, 4};
const uint8_t XID_DESC[16] = {0x10, 0x42, 0x00, 0x01, 0x01, 0x01, 20, 6, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
}  // namespace

bool GuestPad::operator==(const GuestPad &o) const
{
    return digital == o.digital && !memcmp(analog, o.analog, sizeof analog) && !memcmp(thumb, o.thumb, sizeof thumb);
}

uint32_t Ohci::rd32(uint32_t pa) const
{
    Ohci &o = const_cast<Ohci &>(*this);
    pa &= ~3u;
    return o.mem8(pa) | o.mem8(pa + 1) << 8 | o.mem8(pa + 2) << 16 | (uint32_t)o.mem8(pa + 3) << 24;
}
void Ohci::wr32(uint32_t pa, uint32_t v)
{
    pa &= ~3u;
    for (int i = 0; i < 4; i++) mem8(pa + i) = (uint8_t)(v >> (8 * i));
}

void Ohci::reset()
{
    memset(r_, 0, sizeof r_);
    r_[REVISION] = 0x10;
    r_[FM_INTERVAL] = 0x2EDF;
    r_[LS_THRESHOLD] = 0x628;
    r_[RH_DESC_A] = 4 | (1u << 9) | (1u << 12);  // 4 ports, no power switching, no over-current protection
    done_head_ = 0;
    for (auto &p : port_) p = PPS;
    if (pad_connected) port_[PAD_PORT] |= CCS | CSC;  // the gamepad shows up as a connection change
    dev_addr_ = pending_addr_ = config_ = 0;
    sent_once_ = false;
}

uint32_t Ohci::read32(uint32_t off)
{
    if (!r_[REVISION]) reset();
    unsigned i = (off & 0xFFC) >> 2;
    if (i == IDISABLE) return r_[IENABLE];
    if (i == DONE_HEAD) return done_head_;
    if (i >= RH_PORT0 && i < RH_PORT0 + 4) return port_[i - RH_PORT0];
    return i < sizeof r_ / 4 ? r_[i] : 0;
}

void Ohci::write32(uint32_t off, uint32_t v)
{
    if (!r_[REVISION]) reset();
    unsigned i = (off & 0xFFC) >> 2;
    switch (i) {
    case COMMAND:
        if (v & 1) { reset(); return; }  // host controller reset (done at once)
        r_[COMMAND] |= v & ~1u;
        return;
    case ISTATUS: r_[ISTATUS] &= ~v; return;
    case IENABLE: r_[IENABLE] |= v; return;
    case IDISABLE: r_[IENABLE] &= ~v; return;
    case REVISION: case DONE_HEAD: case FM_REMAINING: case FM_NUMBER: return;
    case RH_STATUS: return;
    default: break;
    }
    if (i >= RH_PORT0 && i < RH_PORT0 + 4) {
        if (trace()) printf("[usb] port %u write %08x (was %08x)\n", i - RH_PORT0 + 1, v, port_[i - RH_PORT0]);
        uint32_t &p = port_[i - RH_PORT0];
        p &= ~(v & (CSC | PESC | PSSC | OCIC | PRSC));  // change bits: write 1 to clear
        if (v & 1) p &= ~PES;                          // clear port enable
        if ((v & 2) && (p & CCS)) p |= PES;            // set port enable
        if ((v & 16) && (p & CCS)) {                   // port reset: finishes at once, enabled
            p |= PES | PRSC;
            if (i == RH_PORT0 + PAD_PORT) dev_addr_ = pending_addr_ = config_ = 0, sent_once_ = false;
        }
        return;
    }
    if (i < sizeof r_ / 4) r_[i] = v;
}

bool Ohci::irq() const
{
    return (r_[IENABLE] & MIE) && (r_[ISTATUS] & r_[IENABLE] & ~MIE);
}

bool Ohci::tick(uint64_t now)
{
    if (!ram || !r_[REVISION]) return false;
    if (!started_) { last_ = now; started_ = true; }
    for (int f = 0; now >= last_ + FRAME && f < 8; f++) {  // at most 8 frames per call (idle skips are long)
        last_ += FRAME;
        if (((r_[CONTROL] >> 6) & 3) == 2) frame();  // operational
    }
    if (now >= last_ + FRAME) last_ = now - (now - last_) % FRAME;
    for (uint32_t p : port_)
        if (p & (CSC | PESC | PRSC)) r_[ISTATUS] |= RHSC;
    return irq();
}

void Ohci::frame()
{
    frames++;
    r_[FM_NUMBER] = (r_[FM_NUMBER] + 1) & 0xFFFF;
    uint32_t hcca = r_[HCCA] & ~0xFFu;
    if (hcca) {
        uint32_t w = rd32(hcca + 0x80);
        wr32(hcca + 0x80, (w & 0xFFFF0000u) | r_[FM_NUMBER]);
    }
    r_[ISTATUS] |= SF;
    // periodic list (interrupt endpoints) from the HCCA table
    if ((r_[CONTROL] & 4) && hcca) {
        uint32_t ed = rd32(hcca + 4 * (r_[FM_NUMBER] & 31));
        for (int n = 0; ed && n < 64; n++) {
            process_ed(ed & ~0xFu, true);
            ed = rd32((ed & ~0xFu) + 12);
        }
    }
    // control and bulk lists, while their "filled" flags are set
    for (int list = 0; list < 2; list++) {
        uint32_t enable = list ? 0x20 : 0x10, filled = list ? 4 : 2;
        if (!(r_[CONTROL] & enable) || !(r_[COMMAND] & filled)) continue;
        uint32_t ed = r_[list ? BULK_HEAD : CTRL_HEAD];
        bool any = false;
        for (int n = 0; ed && n < 64; n++) {
            any |= process_ed(ed & ~0xFu, false);
            ed = rd32((ed & ~0xFu) + 12);
        }
        if (!any) r_[COMMAND] &= ~filled;
    }
    // completed TDs: the done queue goes to the HCCA at the end of the frame
    if (done_head_ && hcca && !(r_[ISTATUS] & WDH)) {
        wr32(hcca + 0x84, done_head_);
        done_head_ = 0;
        r_[ISTATUS] |= WDH;
    }
}

bool Ohci::process_ed(uint32_t ed, bool periodic)
{
    uint32_t info = rd32(ed), tail = rd32(ed + 4) & ~0xFu, head = rd32(ed + 8);
    if ((info & (1u << 14)) || (head & 1)) return false;  // skipped or halted
    unsigned fa = info & 0x7F, en = (info >> 7) & 0xF, d = (info >> 11) & 3;
    bool any = false;
    for (int n = 0; n < (periodic ? 1 : 16); n++) {
        uint32_t td = head & ~0xFu;
        if (!td || td == tail) break;
        uint32_t tinfo = rd32(td), cbp = rd32(td + 4), next = rd32(td + 8), be = rd32(td + 12);
        unsigned pid = (d == 1 || d == 2) ? (d == 1 ? 1 : 2) : (tinfo >> 19) & 3;  // 0 setup, 1 out, 2 in
        unsigned len = cbp ? (((be & ~0xFFFu) == (cbp & ~0xFFFu)) ? be - cbp + 1 : (0x1000 - (cbp & 0xFFF)) + (be & 0xFFF) + 1) : 0;
        if (len > 4096) len = 4096;
        std::vector<uint8_t> buf(len);
        auto addr_of = [&](unsigned k) { uint32_t a = cbp + k; return ((a & ~0xFFFu) != (cbp & ~0xFFFu)) ? (be & ~0xFFFu) | (a & 0xFFF) : a; };
        if (pid != 2) for (unsigned k = 0; k < len; k++) buf[k] = mem8(addr_of(k));
        int moved = fa == dev_addr_ && pad_connected ? device_packet(en, pid, buf.data(), len) : -2;
        if (moved == -1) break;  // NAK: try again in a later frame
        uint32_t cc = 0;
        if (moved == -2) { cc = 5; moved = 0; }  // device not responding
        if (pid == 2) for (int k = 0; k < moved; k++) mem8(addr_of(k)) = buf[k];
        if (trace() && periodic && pid == 2 && moved > 0 && (buf[2] || buf[4]))
            printf("[usb] ep%u IN %d bytes to %08x (TD %08x len %u): %02x %02x %02x %02x %02x %02x\n", en, moved, cbp, td, len,
                   buf[0], buf[1], buf[2], buf[3], buf[4], buf[5]);
        uint32_t new_cbp = (unsigned)moved >= len ? 0 : addr_of(moved);
        if (pid == 2 && (unsigned)moved < len && !(tinfo & (1u << 18)) && cc == 0) cc = 9;  // short, no rounding
        // data toggle: from the TD when it says so, else the ED carry; flips after the packet
        bool toggle = (tinfo & (1u << 25)) ? (tinfo >> 24) & 1 : (head >> 1) & 1;
        toggle = !toggle;
        tinfo = (tinfo & 0x00FFFFFFu & ~(3u << 24)) | (cc << 28) | (2u | toggle) << 24;
        wr32(td, tinfo);
        wr32(td + 4, new_cbp);
        wr32(td + 8, done_head_);
        done_head_ = td;
        head = (next & ~0xFu) | (toggle ? 2u : 0u) | (cc ? 1u : 0u);  // an error halts the endpoint
        wr32(ed + 8, head);
        any = true;
        if (cc) break;
    }
    return any;
}

void Ohci::setup(const uint8_t *s)
{
    memcpy(setup_, s, 8);
    ctrl_in_.clear();
    ctrl_in_pos_ = 0;
    uint8_t type = s[0], req = s[1];
    uint16_t value = (uint16_t)(s[2] | s[3] << 8), length = (uint16_t)(s[6] | s[7] << 8);
    if (trace()) printf("[usb] setup addr %u: type %02x req %02x value %04x index %04x length %u\n", dev_addr_, type, req, value, (unsigned)(s[4] | s[5] << 8), length);
    auto give = [&](const uint8_t *d, size_t n) { ctrl_in_.assign(d, d + (n < length ? n : length)); };
    if (type == 0x80 && req == 6) {  // GET_DESCRIPTOR
        if ((value >> 8) == 1) give(DEV_DESC, sizeof DEV_DESC);
        else if ((value >> 8) == 2) give(CFG_DESC, sizeof CFG_DESC);
    } else if (type == 0x00 && req == 5) {  // SET_ADDRESS: takes effect after the status stage
        pending_addr_ = (uint8_t)(value & 0x7F);
    } else if (type == 0x00 && req == 9) {  // SET_CONFIGURATION
        config_ = (uint8_t)value;
    } else if (type == 0x80 && req == 0) {  // GET_STATUS
        static const uint8_t st[2] = {0, 0};
        give(st, 2);
    } else if (type == 0xC1 && req == 6 && value == 0x4200) {  // XID descriptor
        give(XID_DESC, sizeof XID_DESC);
    } else if (type == 0xC1 && req == 1) {  // XID capabilities: every input / output field is supported
        uint8_t caps[20];
        memset(caps, 0xFF, sizeof caps);
        caps[0] = 0;
        caps[1] = (value == 0x0100) ? 20 : 6;
        give(caps, caps[1]);
    } else if (type == 0xA1 && req == 1) {  // HID-style GET_REPORT: the input report
        uint8_t rep[20] = {0, 20, pad.digital};
        memcpy(rep + 4, pad.analog, 8);
        for (int k = 0; k < 4; k++) { rep[12 + 2 * k] = (uint8_t)pad.thumb[k]; rep[13 + 2 * k] = (uint8_t)(pad.thumb[k] >> 8); }
        give(rep, 20);
    }
}

int Ohci::device_packet(unsigned ep, unsigned pid, uint8_t *data, unsigned len)
{
    if (ep == 0) {
        if (pid == 0) {  // SETUP
            if (len >= 8) setup(data);
            return (int)len;
        }
        bool dev_to_host = setup_[0] & 0x80;
        if (pid == 2 && dev_to_host) {  // data stage IN
            size_t n = ctrl_in_.size() - ctrl_in_pos_;
            if (n > len) n = len;
            memcpy(data, ctrl_in_.data() + ctrl_in_pos_, n);
            ctrl_in_pos_ += n;
            return (int)n;
        }
        // status stage (or an OUT data stage we ignore): a SET_ADDRESS completes here
        if (len == 0 && pending_addr_) { dev_addr_ = pending_addr_; pending_addr_ = 0; }
        return (int)len;
    }
    if (ep == 1 && pid == 2) {  // interrupt IN: the input report when it changed (else NAK)
        if (sent_once_ && pad == sent_) return -1;
        uint8_t rep[20] = {0, 20, pad.digital, 0};
        memcpy(rep + 4, pad.analog, 8);
        for (int k = 0; k < 4; k++) { rep[12 + 2 * k] = (uint8_t)pad.thumb[k]; rep[13 + 2 * k] = (uint8_t)(pad.thumb[k] >> 8); }
        unsigned n = len < 20 ? len : 20;
        memcpy(data, rep, n);
        sent_ = pad;
        sent_once_ = true;
        reports++;
        if (trace() && (reports < 5 || pad.digital || pad.analog[0])) printf("[usb] input report %llu sent\n", (unsigned long long)reports);
        return (int)n;
    }
    if (ep == 2 && pid == 1) {  // interrupt OUT: rumble (0, 6, left16, right16)
        if (len >= 6) { rumble[0] = (uint16_t)(data[2] | data[3] << 8); rumble[1] = (uint16_t)(data[4] | data[5] << 8); }
        return (int)len;
    }
    return -2;
}

}  // namespace olive
