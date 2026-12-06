// Title profiles: what olive knows about one game beyond the generic emulator. The machine finds the running title's
// profile by the XBE certificate's title id (find_title) and installs its native routines and API skips into the
// JIT; frontends switch groups of them on / off (Jit::native_switch). A title without a profile runs with the
// generic emulator only. docs/TITLES.md: adding a title.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "jit/native_api.h"

namespace olive {
namespace hle {

struct TitleProfile {
    const char *name;
    uint32_t title_ids[4];  // XBE certificate title ids (0 ends the list)
    const x86::jit::NativeDesc *natives;
    size_t natives_n;
    const x86::jit::ApiSkipDesc *api_skips;
    size_t api_skips_n;
    unsigned api_skip_default;  // the apiskip bits on by default (hash-checked on the console)
    bool xbe_remap;             // the title claims fixed physical memory under its image: put the image on other pages
};

const TitleProfile *find_title(uint32_t title_id);  // nullptr: no profile
void list_titles(void (*fn)(const TitleProfile &, void *), void *ctx);

}  // namespace hle
}  // namespace olive
