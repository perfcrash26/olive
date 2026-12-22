// The Wii U app's switches (src/common/settings.inc): content markers and battery run keys applied to the machine,
// the JIT, the GPU and audio. main.cpp calls these in its startup order (after enable_jit; the device switches before
// the guest runs). A title's own markers are in its profile (src/titles/title.h: TitleSwitch).
#include "app/app.h"
#include "common/fastcopy.h"
#include "jit/x87/fast.h"
#include "hle/bink_natives.h"
#include "kernel/kernel.h"
#include "host/bink/bink_native.h"
#include "host/xmv/xmv_native.h"
#include "hle/xmv_natives.h"
#include "wiiu_common/audio_ax.h"

#include <ctype.h>
#include <algorithm>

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
        if (marker("funit")) m.jit->funit = true;  // function units (src/jit/funit/unit.cpp)
        if (marker("funitir")) m.jit->funit = m.jit->funit_ir = true;  // and through the IR backend (funit/backend.cpp)
        if (g_run_keys.count("funitrange")) {  // debugging: lo-hi (hex), only those entries through the IR
            const std::string &r = g_run_keys["funitrange"];
            const size_t d = r.find('-');
            if (d != std::string::npos) m.jit->fu_lo = (uint32_t)strtoul(r.substr(0, d).c_str(), nullptr, 16), m.jit->fu_hi = (uint32_t)strtoul(r.substr(d + 1).c_str(), nullptr, 16);
        }
        if (g_run_keys.count("funitonly")) {  // debugging: a comma list of hex entries, only those through the IR
            const std::string &r = g_run_keys["funitonly"];
            for (size_t i = 0; i < r.size();) {
                const size_t e = r.find(',', i) == std::string::npos ? r.size() : r.find(',', i);
                m.jit->fu_only.push_back((uint32_t)strtoul(r.substr(i, e - i).c_str(), nullptr, 16));
                i = e + 1;
            }
        }
        if (marker("funitinline")) m.jit->fu_inline = true;
        if (marker("funitnoopt")) m.jit->fu_opt = false;
        if (marker("funitnoguard")) m.jit->fu_noguard = true;  // measurement: IR units without guards (D1 / D3)
        if (g_run_keys.count("funitguardkeep")) {  // with funitnoguard: the guards at these hex eips stay (they fire)
            const std::string &r = g_run_keys["funitguardkeep"];
            for (size_t i = 0; i < r.size();) {
                const size_t e = r.find(',', i) == std::string::npos ? r.size() : r.find(',', i);
                m.jit->fu_guard_keep.push_back((uint32_t)strtoul(r.substr(i, e - i).c_str(), nullptr, 16));
                i = e + 1;
            }
        }  // step 6a A/B: IR units without funit::optimize
        if (marker("funitasync")) m.jit->fu_async = 1;  // step 5b: IR units built by a worker thread (core 2; funitcore0: core 0)
        if (marker("funitqueue")) m.jit->fu_async = 2;  // step 5b A/B: the worker's path, built on core 1 (deterministic)
        if (marker("funitcore0")) m.jit->fu_worker_core = 0;  // A/B: the IR stubs write back inline (before step 5a)
        if (marker("funitcount")) m.jit->fu_count = true;  // measurement: IR share and out-of-line site hits (JITIRC)
        if (marker("funitlog")) m.jit->fu_log = true;  // debugging: every IR unit logged
        if (g_run_keys.count("funitirmax")) m.jit->fu_ir_max = atol(g_run_keys["funitirmax"].c_str());  // debugging: bisect
        if (g_run_keys.count("funitdump")) {  // debugging: a comma list of hex entries, those IR units logged
            const std::string &r = g_run_keys["funitdump"];
            for (size_t i = 0; i < r.size();) {
                const size_t e = r.find(',', i) == std::string::npos ? r.size() : r.find(',', i);
                m.jit->fu_dump.push_back((uint32_t)strtoul(r.substr(i, e - i).c_str(), nullptr, 16));
                i = e + 1;
            }
            m.jit->pc_map = true;
        }
        if (g_run_keys.count("t1dump")) {  // debugging: a comma list of lo-hi (hex), tier-1 blocks compiled there logged
            const std::string &r = g_run_keys["t1dump"];
            for (size_t i = 0; i < r.size();) {
                const size_t e = r.find(',', i) == std::string::npos ? r.size() : r.find(',', i);
                const std::string p = r.substr(i, e - i);
                const size_t d = p.find('-');
                if (d != std::string::npos) m.jit->t1dump.push_back({(uint32_t)strtoul(p.substr(0, d).c_str(), nullptr, 16), (uint32_t)strtoul(p.substr(d + 1).c_str(), nullptr, 16)});
                i = e + 1;
            }
            m.jit->pc_map = true;
        }
        if (g_run_keys.count("funithot")) m.jit->funit_hot = std::max(1u, (unsigned)strtoul(g_run_keys["funithot"].c_str(), nullptr, 10));
        // native groups of the title profiles (src/titles: native_api.h switch rules): the titles' own markers switch
        // theirs on; run key nativeoff switches any native or group off by name
        olive::titles::apply_switches(*m.jit, marker);
        olive::g_index_ring = &m.gpu.idx_ring;  // D2: the draw-call natives' index ring (they run only when switched on)
        if (marker("xmvconv")) m.jit->native_switch("xmv", true);  // the XMV colour converters (library natives, exact)
        if (marker("binkrows")) m.jit->native_switch("binkrow", true);  // the Bink 1 row loops (library natives, exact)
        if (marker("binkidct")) m.jit->native_switch("binkidct", true);  // the Bink 1 IDCT (library native, exact)
        if (marker("binkwait")) m.jit->native_switch("binkwait", true);  // BinkWait's wait: the rest of the slice (library native)
        if (marker("jcalg")) m.jit->native_switch("jcalg", true);  // the JCALG1 depacker's token loop (library native, exact)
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
        // the XBE's Bink 1 build, found by its code at load (src/hle/bink_detect.cpp)
        const x86::hle::BinkBuild &bb = x86::hle::bink_build();
        if (bb.found()) WHBLogPrintf("[olive] binknative: Bink 1 in this XBE (ExpandBink %08x, BINK32 copy %08x)", bb.expand, bb.copy32);
        else if (bb.why) WHBLogPrintf("[olive] binknative: Bink in this XBE is another build (%s): the guest decodes", bb.why);
        else WHBLogPrint("[olive] binknative: no Bink 1 in this XBE");
    }
    // native XMV video (marker xmvnative, off by default: the decoded pixels differ from the guest's decode; the rest
    // stays as the guest's decode leaves it): FFmpeg's wmv2 on the emulator thread, per frame (src/host/xmv)
    if (g_jit && marker("xmvnative")) {
        olive::xmvnat::set_clock([] { return (uint64_t)OSTicksToMicroseconds(OSGetSystemTime()); });
        x86::hle::xmv_set_decode_hook(olive::xmvnat::decode);
        m.jit->native_switch("xmvnative", true);
        const x86::hle::XmvSite &xs = x86::hle::xmv_site();
        WHBLogPrintf("[olive] xmvnative: %s; frame decode %s", olive::xmvnat::available() ? "FFmpeg wmv2" : "this build has no FFmpeg wmv2, the guest decodes",
                     xs.entry ? "found" : "not in this XBE");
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
    if (marker("gpuframes2")) m.gpu.frame_depth = 2, WHBLogPrint("[olive] gpuframes2: two frames in flight (A/B)");
    if (marker("pipeline")) m.gpu_pipeline = true, WHBLogPrint("[olive] gpu pipeline on");  // checklist A: one frame in flight
}
