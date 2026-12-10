// Wii U controllers -> the guest pad (pad_wiiu.h): the GamePad (VPAD) and every KPAD controller read and merged, and
// the save-state hotkey
#include "pad_wiiu.h"

#include <padscore/kpad.h>
#include <padscore/wpad.h>
#include <vpad/input.h>

#include <string.h>

namespace {
// one controller's state in Xbox terms, before merging
struct Raw {
    bool up, down, left, right, start, back, l3, r3, a, b, x, y, black, white, lt, rt;
    float lx, ly, rx, ry;  // -1..1, up positive
};

void add(olive::GuestPad &p, const Raw &r)
{
    p.digital |= (r.up ? 1 : 0) | (r.down ? 2 : 0) | (r.left ? 4 : 0) | (r.right ? 8 : 0) | (r.start ? 16 : 0) |
                 (r.back ? 32 : 0) | (r.l3 ? 64 : 0) | (r.r3 ? 128 : 0);
    const bool an[8] = {r.a, r.b, r.x, r.y, r.black, r.white, r.lt, r.rt};
    for (int i = 0; i < 8; i++)
        if (an[i]) p.analog[i] = 255;
    const float st[4] = {r.lx, r.ly, r.rx, r.ry};
    for (int i = 0; i < 4; i++) {
        float v = st[i] < -1.0f ? -1.0f : st[i] > 1.0f ? 1.0f : st[i];
        const int16_t s = (int16_t)(v * 32767.0f);
        if ((s < 0 ? -s : s) > (p.thumb[i] < 0 ? -p.thumb[i] : p.thumb[i])) p.thumb[i] = s;  // the larger deflection
    }
}

VPADStatus vs;
bool vs_ok;
bool hk_pressed, hk_combo_was;  // the save hotkey (an edge), the combo's previous state
KPADStatus ks[4];
bool ks_ok[4];
}  // namespace

namespace pad_wiiu {

void init()
{
    KPADInit();
    WPADEnableURCC(TRUE);  // Pro Controllers
}

void shutdown() { KPADShutdown(); }

olive::GuestPad read()
{
    olive::GuestPad p;
    VPADStatus fresh;
    VPADReadError ve = VPAD_READ_SUCCESS;
    if (VPADRead(VPAD_CHAN_0, &fresh, 1, &ve) == 1 && ve == VPAD_READ_SUCCESS) vs = fresh, vs_ok = true;
    else if (ve != VPAD_READ_NO_SAMPLES) vs_ok = false;  // GamePad gone
    bool combo = false;
    if (vs_ok) {
        const uint32_t h = vs.hold;
        if (vs.trigger & VPAD_BUTTON_TV) hk_pressed = true;
        combo |= (h & VPAD_BUTTON_STICK_L) && (h & VPAD_BUTTON_STICK_R) && (h & VPAD_BUTTON_MINUS);
        Raw r{};
        r.up = h & VPAD_BUTTON_UP, r.down = h & VPAD_BUTTON_DOWN, r.left = h & VPAD_BUTTON_LEFT, r.right = h & VPAD_BUTTON_RIGHT;
        r.start = h & VPAD_BUTTON_PLUS, r.back = h & VPAD_BUTTON_MINUS, r.l3 = h & VPAD_BUTTON_STICK_L, r.r3 = h & VPAD_BUTTON_STICK_R;
        r.a = h & VPAD_BUTTON_A, r.b = h & VPAD_BUTTON_B, r.x = h & VPAD_BUTTON_X, r.y = h & VPAD_BUTTON_Y;
        r.black = h & VPAD_BUTTON_R, r.white = h & VPAD_BUTTON_L, r.lt = h & VPAD_BUTTON_ZL, r.rt = h & VPAD_BUTTON_ZR;
        r.lx = vs.leftStick.x, r.ly = vs.leftStick.y, r.rx = vs.rightStick.x, r.ry = vs.rightStick.y;
        add(p, r);
    }
    for (int ch = 0; ch < 4; ch++) {
        KPADStatus k;
        KPADError ke = KPAD_ERROR_OK;
        if (KPADReadEx((KPADChan)ch, &k, 1, &ke) == 1 && ke == KPAD_ERROR_OK) ks[ch] = k, ks_ok[ch] = true;
        else if (ke != KPAD_ERROR_NO_SAMPLES) ks_ok[ch] = false;  // disconnected
        if (!ks_ok[ch]) continue;
        const KPADStatus &s = ks[ch];
        Raw r{};
        if (s.extensionType == WPAD_EXT_PRO_CONTROLLER) {
            const uint32_t h = s.pro.hold;
            combo |= (h & WPAD_PRO_BUTTON_STICK_L) && (h & WPAD_PRO_BUTTON_STICK_R) && (h & WPAD_PRO_BUTTON_MINUS);
            r.up = h & WPAD_PRO_BUTTON_UP, r.down = h & WPAD_PRO_BUTTON_DOWN, r.left = h & WPAD_PRO_BUTTON_LEFT;
            r.right = h & WPAD_PRO_BUTTON_RIGHT, r.start = h & WPAD_PRO_BUTTON_PLUS, r.back = h & WPAD_PRO_BUTTON_MINUS;
            r.l3 = h & WPAD_PRO_BUTTON_STICK_L, r.r3 = h & WPAD_PRO_BUTTON_STICK_R;
            r.a = h & WPAD_PRO_BUTTON_A, r.b = h & WPAD_PRO_BUTTON_B, r.x = h & WPAD_PRO_BUTTON_X, r.y = h & WPAD_PRO_BUTTON_Y;
            r.black = h & WPAD_PRO_TRIGGER_R, r.white = h & WPAD_PRO_TRIGGER_L, r.lt = h & WPAD_PRO_TRIGGER_ZL, r.rt = h & WPAD_PRO_TRIGGER_ZR;
            r.lx = s.pro.leftStick.x, r.ly = s.pro.leftStick.y, r.rx = s.pro.rightStick.x, r.ry = s.pro.rightStick.y;
        } else if (s.extensionType == WPAD_EXT_CLASSIC || s.extensionType == WPAD_EXT_MPLUS_CLASSIC) {
            const uint32_t h = s.classic.hold;
            r.up = h & WPAD_CLASSIC_BUTTON_UP, r.down = h & WPAD_CLASSIC_BUTTON_DOWN, r.left = h & WPAD_CLASSIC_BUTTON_LEFT;
            r.right = h & WPAD_CLASSIC_BUTTON_RIGHT, r.start = h & WPAD_CLASSIC_BUTTON_PLUS, r.back = h & WPAD_CLASSIC_BUTTON_MINUS;
            r.a = h & WPAD_CLASSIC_BUTTON_A, r.b = h & WPAD_CLASSIC_BUTTON_B, r.x = h & WPAD_CLASSIC_BUTTON_X, r.y = h & WPAD_CLASSIC_BUTTON_Y;
            r.black = h & WPAD_CLASSIC_BUTTON_R, r.white = h & WPAD_CLASSIC_BUTTON_L, r.lt = h & WPAD_CLASSIC_BUTTON_ZL, r.rt = h & WPAD_CLASSIC_BUTTON_ZR;
            r.lx = s.classic.leftStick.x, r.ly = s.classic.leftStick.y, r.rx = s.classic.rightStick.x, r.ry = s.classic.rightStick.y;
        } else continue;  // a bare Wii Remote is not a pad here
        add(p, r);
    }
    if (combo && !hk_combo_was) hk_pressed = true;
    hk_combo_was = combo;
    return p;
}

bool save_hotkey()
{
    const bool h = hk_pressed;
    hk_pressed = false;
    return h;
}

}  // namespace pad_wiiu
