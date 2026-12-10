// Title profiles: what olive knows about one game beyond the generic emulator. Everything that knows a single game
// lives under src/titles/<title>/ (its natives, API skips, switches and quirks); generic code sees only this header.
// The machine finds the running title's profile by the XBE certificate's title id (find_title) and installs its
// native routines and API skips into the JIT; generic code asks the profile about behaviour (has(Quirk)) instead of
// naming a game. A title without a profile runs with the generic emulator only. docs/TITLES.md: adding a title.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "jit/native_api.h"

namespace x86 {
namespace jit {
class Jit;
}
}  // namespace x86

namespace olive {
namespace titles {

// behaviour the generic code asks a title about (TitleProfile::has)
enum Quirk : uint32_t {
    Q_XBE_REMAP = 1u << 0,  // claims fixed physical memory under its image: the machine puts the image on other pages
};

// a content marker owned by a title: switches a native group (or one native) of the title on. Its row is in
// src/titles/<title>/settings.inc; tools/check-settings.py counts these tables as the marker's read
struct TitleSwitch {
    const char *marker;
    const char *natives_on;  // Jit::native_switch(natives_on, true)
};

// NV2A software-method traps (NOP with a parameter) the title raises only to signal: with the experiment marker
// trapnowait they do not wait for the GPU thread. A trap matches when its parameter equals param or its low 5 bits
// equal cmd; ~0u: none
struct SignalTraps {
    uint32_t param = ~0u, cmd = ~0u;
};

// One title. Each title's profile.cpp fills one in (fields not set keep these defaults); registry.cpp lists them.
struct TitleProfile {
    const char *name = "";
    uint32_t title_ids[4] = {};  // XBE certificate title ids (0 ends the list)
    // natives (library natives with this build's entries, then the title's own) and API skips, installed into the
    // JIT by Machine::install_title
    const x86::jit::NativeDesc *natives = nullptr;
    size_t natives_n = 0;
    const x86::jit::ApiSkipDesc *api_skips = nullptr;
    size_t api_skips_n = 0;
    unsigned api_skip_default = 0;  // the apiskip bits on by default (hash-checked on the console)
    const TitleSwitch *switches = nullptr;  // the title's own markers
    size_t switches_n = 0;
    uint32_t quirks = 0;            // Quirk bits
    SignalTraps signal_traps;       // for marker trapnowait
    // the title's own statistics lines, with the frontend's 5 s report (log: one line; tb_per_ms: timebase ticks a
    // millisecond); nullptr: none
    void (*report)(void (*log)(const char *line), uint32_t tb_per_ms) = nullptr;
    bool has(Quirk q) const { return (quirks & q) != 0; }
};

const TitleProfile *find_title(uint32_t title_id);  // nullptr: no profile
void list_titles(void (*fn)(const TitleProfile &, void *), void *ctx);
// the frontend's markers, before the game is chosen: every registered title's switches whose marker is set (a
// native group reaches only the natives of its own title, the ones Machine::install_title installs)
void apply_switches(x86::jit::Jit &jit, bool (*marker)(const char *name));

}  // namespace titles
}  // namespace olive
