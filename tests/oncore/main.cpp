// on_core::run (frontends/wiiu_common/on_core.h) with a host thread standing in for the Wii U spawner:
// 1. core < 0: fn runs here, the spawner is never called
// 2. core 0 / 2: the spawner gets that core, fn runs on the spawned thread (not here), its result (true and false)
//    comes back, *ran_on is the core
// 3. a spawner that fails: fn runs here, once
#include "../../frontends/wiiu_common/on_core.h"

#include <initializer_list>
#include <stdio.h>
#include <thread>

static int calls, fails;
static std::thread::id ran_id;
static bool want;
static bool fn()
{
    calls++, ran_id = std::this_thread::get_id();
    return want;
}

static void check(bool ok, const char *what)
{
    if (!ok) fails++, printf("oncore: FAIL %s\n", what);
}

int main()
{
    int spawned_core = -9, spawns = 0, ran = -9;
    auto spawn = [&](int core, on_core::Job *j) {
        spawns++, spawned_core = core;
        std::thread t(on_core::job_entry, j);
        t.join();
        return true;
    };
    auto no_spawn = [&](int, on_core::Job *) {
        spawns++;
        return false;
    };
    const std::thread::id here = std::this_thread::get_id();

    for (int w = 0; w < 2; w++) {  // 1
        want = w, calls = 0, spawns = 0;
        const bool r = on_core::run(-1, fn, spawn, &ran);
        check(r == (bool)w && calls == 1 && spawns == 0 && ran == -1 && ran_id == here, "core -1 runs here");
    }
    for (int core : {0, 2})  // 2
        for (int w = 0; w < 2; w++) {
            want = w, calls = 0, spawns = 0;
            const bool r = on_core::run(core, fn, spawn, &ran);
            check(r == (bool)w && calls == 1 && spawns == 1 && spawned_core == core && ran == core && ran_id != here,
                  "core n runs on the spawned thread");
        }
    for (int w = 0; w < 2; w++) {  // 3
        want = w, calls = 0, spawns = 0;
        const bool r = on_core::run(2, fn, no_spawn, &ran);
        check(r == (bool)w && calls == 1 && spawns == 1 && ran == -1 && ran_id == here, "failed spawn runs here");
    }
    printf(fails ? "oncore: FAIL (%d)\n" : "oncore: PASS\n", fails);
    return fails ? 1 : 0;
}
