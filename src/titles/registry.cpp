// The title registry (title.h): every title's profile, in a fixed order. Adding a title: its folder under src/titles,
// one line here, its files in src/sources.list (docs/TITLES.md)
#include "titles/title.h"
#include "jit/jit.h"

namespace olive {
namespace titles {
extern const TitleProfile g_mvc2_profile;  // mvc2/profile.cpp
extern const TitleProfile g_halo_profile;  // halo/profile.cpp

namespace {
const TitleProfile *const g_titles[] = {&g_mvc2_profile, &g_halo_profile};
}

const TitleProfile *find_title(uint32_t title_id)
{
    for (const TitleProfile *t : g_titles)
        for (uint32_t id : t->title_ids)
            if (id && id == title_id) return t;
    return nullptr;
}

void list_titles(void (*fn)(const TitleProfile &, void *), void *ctx)
{
    for (const TitleProfile *t : g_titles) fn(*t, ctx);
}

void apply_switches(x86::jit::Jit &jit, bool (*marker)(const char *name))
{
    for (const TitleProfile *t : g_titles)
        for (size_t i = 0; i < t->switches_n; i++)
            if (marker(t->switches[i].marker)) jit.native_switch(t->switches[i].natives_on, true);
}

}  // namespace titles
}  // namespace olive
