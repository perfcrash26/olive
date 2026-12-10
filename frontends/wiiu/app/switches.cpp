// The Wii U app's switches (src/common/settings.inc): content markers and battery run keys applied to the machine,
// the JIT, the GPU and audio. main.cpp calls these in its startup order (after enable_jit; the device switches before
// the guest runs). A title's own markers are in its profile (src/titles/title.h: TitleSwitch).
#include "app/app.h"
#include "common/fastcopy.h"
#include "hle/bink_natives.h"
#include "kernel/kernel.h"
#include "host/bink/bink_native.h"
#include "wiiu_common/audio_ax.h"

#include <ctype.h>

// native Bink: the host path of the .bik file the guest opened last ("" for none); the first few lookups that do not
// find exactly one list what is open (BINKFILES lines)
static std::string open_bik_path()
{
    std::string found, all;
    unsigned n = 0, files = 0;
    for (auto &kv : g_m->vfs.files) {  // ids grow with each open: the last match is the newest
        const std::string &p = kv.second.host_path;
        files++;
        if (kv.second.dir || p.size() < 4) continue;
        std::string ext = p.substr(p.size() - 4);
        for (auto &ch : ext) ch = (char)tolower((unsigned char)ch);
        if (ext != ".bik") continue;
        if (p != found) n++, all += " " + p;
        found = p;
    }
    static unsigned logged;
    if (n != 1 && logged < 4) {
        logged++;
        WHBLogPrintf("[olive] BINKFILES %u .bik of %u open files:%s", n, files, all.c_str());
    }
    return found;
}

// the JIT's A/B switches (default on) and the title profile's native groups; after enable_jit
void apply_jit_switches(olive::Machine &m)
{
    if (g_jit) {  // A/B switches for the JIT changes (default on)
        m.jit->spin_detect = m.spin_skip;
        if (g_run_keys.count("blockalign")) {  // A/B: 16 / 32 / 64 / 128
            const unsigned a = (unsigned)strtoul(g_run_keys["blockalign"].c_str(), nullptr, 10);
            if (a >= 4 && a <= 128 && !(a & (a - 1))) m.jit->block_align = a;
        }
        if (g_run_keys.count("blockmax")) {  // A/B: guest instructions per block at most (default 64)
            const unsigned n = (unsigned)strtoul(g_run_keys["blockmax"].c_str(), nullptr, 10);
            if (n >= 8 && n <= 256) m.jit->max_block_insns = n;
        }
        if (marker("nonative")) m.jit->native_on = false;
        // native groups of the title profiles (src/titles: native_api.h switch rules): the titles' own markers switch
        // theirs on; run key nativeoff switches any native or group off by name
        olive::titles::apply_switches(*m.jit, marker);
        if (g_run_keys.count("nativeoff")) {  // natives off by name (comma list)
            const std::string &s = g_run_keys["nativeoff"];
            for (size_t i = 0; i < s.size();) {
                const size_t e = s.find(',', i) == std::string::npos ? s.size() : s.find(',', i);
                m.jit->native_switch(s.substr(i, e - i), false);
                i = e + 1;
            }
        }
        if (marker("nativecheck")) m.jit->native_check = true;  // diagnostics: natives against the interpreter
        // run key apiskip: API calls skipped by mask (titles' API skip tables; not hash-exact)
        if (g_run_keys.count("apiskip")) m.jit->api_skip = (unsigned)strtoul(g_run_keys["apiskip"].c_str(), nullptr, 0);
    }
}

// native Bink video (needs the JIT: the hooks are natives)
void apply_bink_switches(olive::Machine &m)
{
    // native Bink video (marker binknative, off by default: video frames and hashes change; binkcheck: the guest still
    // decodes and converts, the decoder's planes and pixels are compared, BINKCHECK lines)
    if (g_jit && (marker("binknative") || marker("binkcheck"))) {
        olive::bink::Config bc;
        bc.check = marker("binkcheck");
        if (g_run_keys.count("binkcore")) bc.core = atoi(g_run_keys["binkcore"].c_str());
        bc.open_bik = open_bik_path;  // a video joined mid-way (save state); else BinkOpen's name:
        bc.resolve = [](const std::string &g) { return olive::kern::host_path_of(*g_m, g); };
        if (g_run_keys.count("binkdump")) {  // debug: frames written as sd:/wiiu/olive/binkdump-<frame>.ppm
            bc.dump_dir = "/vol/external01/wiiu/olive";
            const std::string &s = g_run_keys["binkdump"];
            for (size_t i = 0; i < s.size(); i = s.find(',', i) == std::string::npos ? s.size() : s.find(',', i) + 1)
                bc.dump.push_back((uint32_t)atoi(s.c_str() + i));
        }
        bc.clock_us = [] { return (uint64_t)OSTicksToMicroseconds(OSGetSystemTime()); };
        olive::bink::configure(bc);
        x86::hle::bink_set_hooks(&olive::bink::hooks());
        m.jit->native_switch("bink", true);
        if (olive::bink::available())
            WHBLogPrintf("[olive] binknative: FFmpeg bink decoder on core %d%s", bc.core, bc.check ? " (binkcheck: compare only)" : "");
        else WHBLogPrint("[olive] binknative: this build has no FFmpeg, the guest decodes");
    }
}

// JIT statistics switches read at report time
void apply_jit_report_switches(olive::Machine &m)
{
    if (g_jit) {
        // per-call statistics only when asked for. Not with the sampler: count_forms puts x87 runs on the C helpers
        // (x87_inline), so sampler profiles would not show the code normal runs execute (checklist F1)
        m.jit->count_forms = marker("forms");
    }
}

// GPU front end, renderer, audio and kernel scheduling switches
void apply_device_switches(olive::Machine &m)
{
    if (g_run_keys.count("copymode")) olive::g_fastcopy = atoi(g_run_keys["copymode"].c_str());
    if (marker("nofastcopy")) olive::g_fastcopy = olive::FASTCOPY_OFF;
    if (marker("nosyncnoflush")) gx2_renderer()->sync_noflush = false, WHBLogPrint("[olive] nosyncnoflush on (A/B)");
    if (marker("nopresentonce")) gx2_renderer()->present_once = false, WHBLogPrint("[olive] nopresentonce on (A/B)");
    if (marker("nopacerebase")) g_pace_rebase = false, WHBLogPrint("[olive] nopacerebase: catch up after slow stretches");
    if (marker("nostretch")) audio_ax::set_stretch(false), WHBLogPrint("[olive] nostretch: no time stretching");
    if (marker("audiowide")) audio_ax::set_limits(0.90f, 1.03f), WHBLogPrint("[olive] audiowide: playback ratio 0.90 .. 1.03");
    if (marker("audiodump")) g_audio_dump = true, WHBLogPrint("[olive] audiodump: device output to audio-ac97.raw / audio-apu.raw");
    if (marker("trapprof")) m.gpu.trapprof = true, WHBLogPrint("[olive] trapprof on (B3 data)");
    if (marker("trapnowait")) m.gpu.trap_nowait = true, WHBLogPrint("[olive] trapnowait on (D1 experiment)");
    if (marker("pipeline")) m.gpu_pipeline = true, WHBLogPrint("[olive] gpu pipeline on");  // checklist A: one frame in flight
}
