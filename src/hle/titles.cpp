// The title registry (titles.h)
#include "hle/titles.h"

namespace olive {
namespace hle {
extern const TitleProfile g_mvc2_profile;  // titles/mvc2.cpp
extern const TitleProfile g_halo_profile;  // titles/halo.cpp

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

}  // namespace hle
}  // namespace olive
