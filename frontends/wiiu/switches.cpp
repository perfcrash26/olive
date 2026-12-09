// The Wii U app's switches (src/common/settings.inc): content markers and battery run keys applied to the machine,
// the JIT, the GPU and audio. main.cpp calls these in its startup order (after enable_jit; the device switches before
// the guest runs). Title-specific natives are switched by group (src/hle/titles.h, Jit::native_switch).
#include "app.h"
#include "common/fastcopy.h"
#include "video/bink_native.h"
#include "../wiiu_common/audio_ax.h"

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
        if (marker("nostringdf")) m.jit->string_df1 = false;
        if (marker("setvs")) m.jit->native_switch("mv.setvs", true);
        if (marker("noalignblocks")) m.jit->block_align = 4;  // A/B: block entries packed (4-byte aligned)
        if (g_bat_keys.count("blockalign")) {  // A/B: 16 / 32 / 64 / 128
            const unsigned a = (unsigned)strtoul(g_bat_keys["blockalign"].c_str(), nullptr, 10);
            if (a >= 4 && a <= 128 && !(a & (a - 1))) m.jit->block_align = a;
        }
        if (g_bat_keys.count("blockmax")) {  // A/B: guest instructions per block at most (default 64)
            const unsigned n = (unsigned)strtoul(g_bat_keys["blockmax"].c_str(), nullptr, 10);
            if (n >= 8 && n <= 256) m.jit->max_block_insns = n;
        }  // B1 A/B: SetVertexShader as one host routine
        if (marker("setvspf")) m.jit->nenv.prefetch = true;  // SV4: the SetVertexShader routine prefetches at entry
        if (marker("noshortstr")) m.jit->short_string = false;  // S1 A/B: short string copies through h_string
        if (marker("nopushrm")) m.jit->push_rm = false;
        if (marker("nocoldinline")) m.jit->cold_inline = false;
        if (marker("nonative")) m.jit->native_on = false;
        // native groups of the title profiles (src/hle/titles: native_api.h switch rules)
        if (marker("noxgnative")) m.jit->native_switch("xg", false);
        if (marker("nonativedcbz")) m.jit->nenv.dcbz = false;
        if (marker("noxgcopy")) m.jit->native_switch("xgcopy", false);
        if (marker("nocrtnative")) m.jit->native_switch("crt", false);  // MSVC C runtime natives (Halo floor) A/B
        if (marker("nohalonative")) m.jit->native_switch("halo", false);  // Halo natives batch A/B
        if (marker("halosetrs")) m.jit->native_switch("halo.setrs", true);  // ST2b A/B: Halo SetRenderState + vertex copy natives back on
        if (marker("mvnative")) m.jit->native_switch("mv.batch2", true);  // MvC2 natives batch 2 (off by default: slower on the console)
        if (g_bat_keys.count("nativeoff")) {  // N0: natives off by name (comma list)
            const std::string &s = g_bat_keys["nativeoff"];
            for (size_t i = 0; i < s.size();) {
                const size_t e = s.find(',', i) == std::string::npos ? s.size() : s.find(',', i);
                m.jit->native_switch(s.substr(i, e - i), false);
                i = e + 1;
            }
        }
        if (marker("nommxjit")) m.jit->mmx_jit = false;  // MMX integer forms through the interpreter (Bink A/B)
        if (marker("nomvviewport")) m.jit->native_switch("mvviewport", false);  // single MvC2 natives off (console bisect)
        if (marker("nomvattr")) m.jit->native_switch("mvattr1", false), m.jit->native_switch("mvattr2", false);
        if (marker("nomvxform")) m.jit->native_switch("mvxform", false), m.jit->native_switch("mvxform_thunk", false);
        if (marker("nomvftol")) m.jit->native_switch("mvftol", false);
        if (marker("nomvrot3")) m.jit->native_switch("mvrot3", false);
        if (marker("nativecheck")) m.jit->native_check = true;  // diagnostics: natives against the interpreter
        if (marker("trapgranule")) m.jit->set_trap_granule(true);  // W5: count stores 128 KB protection would fault
        if (marker("nox87inlinerun")) m.jit->x87_inline_run = false;  // C1.1 A/B: run entry / commit through the C helpers
        if (marker("nox87block")) m.jit->x87_block = false;
        if (marker("nocmpfollow")) m.jit->cmp_follow = false;  // H1 A/B: no superblocks through the x87 compare idiom
        if (marker("nox87cover")) m.jit->x87_cover = false;
        if (marker("nox87div")) m.jit->x87_div = false;  // B4 A/B: fdiv / fsqrt through the C helper (they end x87 runs)
        if (marker("nox87lean")) m.jit->x87_lean = false;  // lean x87 A/B
        if (marker("nox87leanfm")) m.jit->x87_lean_fm = false;
        if (marker("nostoreflag")) m.jit->store_flags = false;  // G6 A/B
        if (marker("nocondinline")) m.jit->cond_inline = false;
        if (marker("nolookup2")) m.jit->fast_mask = 4095;  // E1 A/B: the 4096-entry direct lookup table
        if (marker("x87fdpdrop")) m.jit->x87_fdp_drop = true;  // E1: measurement only, not exact
        if (marker("x87flow")) m.jit->x87flow = true, WHBLogPrint("[olive] x87flow on (H-A data)");
        if (marker("x87ceil")) m.jit->x87_ceil = true, WHBLogPrint("[olive] x87ceil on (H-A ceiling, timing only, not exact)");
        if (marker("x87noerr")) m.jit->x87_noerr = true;  // measurement only, not exact: lean x87 without rounding-error terms
        if (marker("x87live")) m.jit->x87_live = true;  // IR4 slice 1a A/B (off by default)  // inline 16-bit / PF conditions A/B
        if (marker("nocfruntime")) m.jit->cf_runtime = false;  // CF of unknown-kind records through the materializer (A/B)
        if (marker("nomulflags")) m.jit->mul_flags = false;  // mul / imul through call_materialize (A/B)
        if (marker("nodiv64")) m.jit->div64 = false;  // 64-bit-dividend div / idiv through the interpreter (A/B)
        if (marker("nommiopatch")) m.jit->mmio_patch = false;  // hot MMIO fastmem sites stay on the DSI fault path (A/B)
        if (marker("noinvalmove")) m.jit->inval_move = false;  // lean runs without fastmem accesses  // x87 coverage batch A/B  // J stage 1 A/B: x87 runs stop at integer instructions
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
        if (g_bat_keys.count("binkcore")) bc.core = atoi(g_bat_keys["binkcore"].c_str());
        bc.open_bik = open_bik_path;  // a video joined mid-way (save state); else BinkOpen's name:
        bc.resolve = [](const std::string &g) { return g_m->host_path_of(g); };
        if (g_bat_keys.count("binkdump")) {  // debug: frames written as sd:/wiiu/olive/binkdump-<frame>.ppm
            bc.dump_dir = "/vol/external01/wiiu/olive";
            const std::string &s = g_bat_keys["binkdump"];
            for (size_t i = 0; i < s.size(); i = s.find(',', i) == std::string::npos ? s.size() : s.find(',', i) + 1)
                bc.dump.push_back((uint32_t)atoi(s.c_str() + i));
        }
        bc.clock_us = [] { return (uint64_t)OSTicksToMicroseconds(OSGetSystemTime()); };
        olive::bink::configure(bc);
        m.jit->nenv.bink = &olive::bink::hooks();
        m.jit->native_switch("bink", true);
        if (olive::bink::available())
            WHBLogPrintf("[olive] binknative: FFmpeg bink decoder on core %d%s", bc.core, bc.check ? " (binkcheck: compare only)" : "");
        else WHBLogPrint("[olive] binknative: this build has no FFmpeg, the guest decodes");
    }
}

// JIT statistics and x87 A/Bs read at report time
void apply_jit_report_switches(olive::Machine &m)
{
    if (g_jit) {
        if (g_bat_keys.count("x87inl")) m.jit->x87_inline_mask = (unsigned)atoi(g_bat_keys["x87inl"].c_str());
        // per-call statistics only when asked for. Not with the sampler: count_forms puts x87 runs on the C helpers
        // (x87_inline), so sampler profiles would not show the code normal runs execute (checklist F1)
        m.jit->count_forms = marker("forms");
        m.jit->fb_time = marker("fbtime");  // E0: x87 forms in the interpreter fallback / C helper, timed (FBX87 lines)
        if (marker("nommxstore")) m.jit->mmx_store_helper = false;  // E1 A/B: MMX stores off the fast path through the interpreter
        if (marker("nobyteunary")) m.jit->byte_unary = false;  // E1 A/B: not / neg r/m8 through the interpreter
        if (marker("nofastsqrt")) x86::jit::g_x87_fast_sqrt = false;  // E2 A/B: fsqrt through softfloat (twice when inexact)
        if (g_bat_keys.count("x87runmin")) {  // E3 A/B: the shortest x87 run compiled as a run (default 3; block runs min(it, 2)); 1 = single x87 instructions too
            const unsigned n = (unsigned)strtoul(g_bat_keys["x87runmin"].c_str(), nullptr, 10);
            if (n >= 1 && n <= 8) m.jit->x87_run_min = n;
        }
    }
}

// GPU front end, renderer, audio and kernel scheduling switches
void apply_device_switches(olive::Machine &m)
{
    if (marker("nomethodsamp")) m.gpu.method_samp = false;  // D5b A/B: every method call timed
    if (marker("noctxcache")) m.gpu.ctx_cache = false;
    if (marker("noplainrun")) m.gpu.plain_run = false;
    if (marker("nodxtfast")) m.gpu.dxt_fast = false;  // F: DXT textures per texel (the old path)
    if (marker("noxformrun")) m.gpu.xform_run = false;
    if (marker("nokelvinrun")) m.gpu.kelvin_run = false;  // P1 A/B: the other Kelvin methods through pull / pgraph_method / kelvin_method
    if (marker("nomarkchanged")) m.gpu.mark_changed = false;  // P3 A/B: every Kelvin store marked for the split
    if (marker("nodirtyfast")) m.gpu.dirty_fast = false;
    if (marker("noinlinefast")) m.gpu.inline_fast = false;
    if (g_bat_keys.count("copymode")) olive::g_fastcopy = atoi(g_bat_keys["copymode"].c_str());
    if (marker("nofastcopy")) olive::g_fastcopy = olive::FASTCOPY_OFF;
    if (marker("novoicefast")) m.voice_fast = false;
    if (marker("noapufast2")) m.voice_fast2 = false;  // E1 A/B: voice_advance writes every per-sample index
    if (marker("noapuloopfast")) m.voice_loopfast = false;  // K1 A/B: loop-crossing frames take the slow walk
    if (marker("noac97sta")) m.ac97.sta_irq = false, WHBLogPrint("[olive] noac97sta: GLOB_STA without the channel interrupt bits");
    if (marker("nowaitfast")) m.wait_fast = false, WHBLogPrint("[olive] nowaitfast: every wait ends the slice");
    if (marker("noflipoverlap")) m.gpu.flip_overlap = false, WHBLogPrint("[olive] noflipoverlap: FLIP_STALL stalls (O2b off)");
    if (marker("noflipstall")) m.gpu.no_flip_stall = true, WHBLogPrint("[olive] noflipstall on (O2a experiment)");
    if (marker("gceilnodraw")) m.gpu.gceil_nodraw = true, WHBLogPrint("[olive] gceilnodraw on (G ceiling, timing only)");
    if (marker("gceilnowait")) gx2_renderer()->gceil_nowait = true, WHBLogPrint("[olive] gceilnowait on (G ceiling, timing only)");
    if (marker("gceilnotex")) gx2_renderer()->gceil_notex = true, WHBLogPrint("[olive] gceilnotex on (G ceiling, timing only)");
    if (marker("nosyncnoflush")) gx2_renderer()->sync_noflush = false, WHBLogPrint("[olive] nosyncnoflush on (A/B)");
    if (marker("nopresentonce")) gx2_renderer()->present_once = false, WHBLogPrint("[olive] nopresentonce on (A/B)");
    if (marker("texprof")) gx2_renderer()->texprof = true, WHBLogPrint("[olive] texprof on (M1 data)");
    if (marker("vtxprof")) gx2_renderer()->vtxprof = true, WHBLogPrint("[olive] vtxprof on (M2 data)");
    if (marker("texceil8")) gx2_renderer()->texceil8 = true, WHBLogPrint("[olive] texceil8 on (M1 ceiling, timing only)");
    if (marker("vbceil")) gx2_renderer()->vbceil = true, WHBLogPrint("[olive] vbceil on (M2 ceiling, timing only)");
    if (marker("nopacerebase")) g_pace_rebase = false, WHBLogPrint("[olive] nopacerebase: catch up after slow stretches");
    if (marker("nostretch")) audio_ax::set_stretch(false), WHBLogPrint("[olive] nostretch: no time stretching");
    if (marker("audiowide")) audio_ax::set_limits(0.90f, 1.03f), WHBLogPrint("[olive] audiowide: playback ratio 0.90 .. 1.03");
    if (marker("audiodump")) g_audio_dump = true, WHBLogPrint("[olive] audiodump: device output to audio-ac97.raw / audio-apu.raw");
    if (marker("nortclean")) gx2_renderer()->rt_clean = false, WHBLogPrint("[olive] nortclean: clean render targets hashed / decoded as textures again");
    if (marker("nogx2cache")) gx2_renderer()->gx2_cache = false, WHBLogPrint("[olive] nogx2cache: GX2 state every draw (G3 off)");
    if (marker("trapprof")) m.gpu.trapprof = true, WHBLogPrint("[olive] trapprof on (B3 data)");
    if (marker("trapnowait")) m.gpu.trap_nowait = true, WHBLogPrint("[olive] trapnowait on (D1 experiment)");
    if (marker("pipeline")) m.gpu_pipeline = true, WHBLogPrint("[olive] gpu pipeline on");  // checklist A: one frame in flight
}
