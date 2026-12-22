// Run a function on another core and wait for it. audio_ax uses it to call AXInit / AXQuit from a thread on that core:
// the AX interrupt thread and its alarms run on the core that initialised AX (console 12-18: on the emulator's core
// they took 12-19 % of it). The logic is platform free (tests/oncore); the Wii U spawner is in audio_ax.cpp.
#pragma once

namespace on_core {
struct Job {
    bool (*fn)();
    bool result;
};
inline void job_entry(Job *j) { j->result = j->fn(); }

// spawn(core, job): starts a thread on that core that calls job_entry(job), waits for it, returns false if it could
// not start one. core < 0 or a failed spawn: fn runs here. *ran_on: the core it ran on (-1: here). fn runs once.
template <class Spawn>
bool run(int core, bool (*fn)(), Spawn spawn, int *ran_on)
{
    if (core >= 0) {
        Job j{fn, false};
        if (spawn(core, &j)) {
            *ran_on = core;
            return j.result;
        }
    }
    *ran_on = -1;
    return fn();
}
}  // namespace on_core
