// The video overlay (PVIDEO) registers of olive::Nv2a as the XDK drives them: UpdateOverlay (the writes a movie
// player's frame makes), the overlay on screen while BUFFER_0_USE is set and STOP is not, and EnableOverlay(FALSE),
// which writes STOP and then spins until BUFFER reads 0 (a STOP that left BUFFER set hung the title there).
//   tests/pvideo/run.sh     prints "pvideo: PASS" / "FAIL"
#include <stdio.h>

#include "hw/nv2a/nv2a.h"

using olive::Nv2a;
static int g_fail;
static void expect(bool ok, const char *what)
{
    if (!ok) printf("pvideo FAIL %s\n", what), g_fail++;
}

// UpdateOverlay: a 640x480 YUY2 surface at addr shown 1:1 at 0,0 (what a movie player writes, in its order)
static void update_overlay(Nv2a &g, uint32_t addr)
{
    g.write(0x8704, 4, 0);           // STOP off
    g.write(0x8B00, 4, 0);           // colour key
    g.write(0x8920, 4, addr);        // buffer 0 offset
    g.write(0x8930, 4, 0);           // point in
    g.write(0x8928, 4, 0x01E00280);  // size in
    g.write(0x8938, 4, 0x00100000);  // ds/dx
    g.write(0x8940, 4, 0x00100000);  // dt/dy
    g.write(0x8948, 4, 0);           // point out
    g.write(0x8950, 4, 0x01E00280);  // size out
    g.write(0x8958, 4, 0x00010500);  // format: pitch 1280, YUY2
    g.write(0x8908, 4, 0x07FFFFFF);  // limit
    g.write(0x8140, 4, g.read(0x8140, 4) | 1);  // INTR_EN
    g.write(0x8700, 4, 1);           // BUFFER_0_USE
}

// EnableOverlay(FALSE): STOP if a buffer is in use, then wait (bounded here) until BUFFER reads 0, then reset buffer 0
static bool enable_overlay_false(Nv2a &g)
{
    if (g.read(0x8700, 4)) g.write(0x8704, 4, 1);
    for (int i = 0; i < 1000; i++)
        if (!g.read(0x8700, 4)) {
            g.write(0x8100, 4, 0x11), g.write(0x8920, 4, 0), g.write(0x8928, 4, 0xFFFFFFFFu), g.write(0x8930, 4, 0);
            g.write(0x8900, 4, 0), g.write(0x8910, 4, 0x1000), g.write(0x8918, 4, 0x1000);
            return true;
        }
    return false;
}

int main()
{
    static uint8_t ram[64u << 20];
    Nv2a g;
    g.ram = ram, g.ram_size = sizeof ram;
    expect(!g.overlay().active, "never started: off");
    expect(enable_overlay_false(g), "EnableOverlay(FALSE) on an idle overlay returns");
    expect(!g.overlay().active, "after the init: off");

    update_overlay(g, 0x02454000);
    Nv2a::Overlay o = g.overlay();
    expect(o.active && o.addr == 0x02454000 && o.pitch == 1280 && !o.uyvy && o.in_w == 640 && o.in_h == 480 &&
               o.out_w == 640 && o.out_h == 480 && o.ds_dx == 0x100000 && !o.keyed,
           "UpdateOverlay: on, the surface as written");
    g.vblank(1), g.vblank(2);
    expect(g.overlay().active && g.read(0x8700, 4) == 1, "stays on across vblanks");
    update_overlay(g, 0x024EA000);
    expect(g.overlay().active && g.overlay().addr == 0x024EA000, "the next frame's surface");

    expect(enable_overlay_false(g), "EnableOverlay(FALSE) with the overlay on returns (STOP releases BUFFER)");
    expect(g.read(0x8700, 4) == 0 && !g.overlay().active, "stopped: BUFFER 0, off");
    g.vblank(3);
    expect(!g.overlay().active, "stays off");

    g.write(0x8704, 4, 0);  // STOP 0 alone (UpdateOverlay's first write) does not start it
    expect(!g.overlay().active, "STOP 0 without BUFFER: off");
    update_overlay(g, 0x02454000);
    expect(g.overlay().active && g.overlay().addr == 0x02454000, "started again by the next UpdateOverlay");

    // a byte write of STOP (bit 0) releases BUFFER too
    g.write(0x8704, 1, 1);
    expect(g.read(0x8700, 4) == 0 && !g.overlay().active, "byte STOP releases BUFFER");

    printf("pvideo: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
