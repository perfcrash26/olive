// Gates: the regression tests every step must pass on the PC, in Cemu and on the console (tools/gate.sh,
// wiiu/olivesuite). tests/gates/gates.txt has one gate per line:
//
//   name  kind  file  max-million-instructions  checks...
//
// kind xbe: boot the XBE. Checks: exit=N (stopped by the title with code N), log=TEXT (a log line contains TEXT,
// quote it if it has spaces), nolog=TEXT, hash@N=HEX (display hash at vertical blank N; the run stops there),
// ref@N=FILE (the frame at vertical blank N matches content/FILE, a binary PPM, within tol=T per channel; default 2; over=N lets N pixels exceed it, default 0),
// state@N=1 (at vblank N save a state and finish the run in a fresh machine loaded from it: the other checks then
// test save states), fs=DIR (unpack fs/DIR.tar, built from tests/gates/fs/DIR, into a fresh work folder and use it as the file-system root: cdrom0/ = D:, hdd0/pN/).
// kind cpu: replay an oracle vectors file; check fail=0.
// Options apply to both: engine=interp (default), jit, or tier2 (the JIT with IR units; OLIVE_FUNIT_HOT). renderer=gx2 / gx2red=1: Wii U suite only
// (GateRun::setup).
#pragma once
#include <stdint.h>

#include <thread>

#include <memory>
#include <string>
#include <vector>

#include "hw/usb/ohci.h"

namespace olive {

class Machine;

struct Gate {
    std::string name, kind, file;
    uint64_t max_minstr = 0;
    std::vector<std::pair<std::string, std::string>> checks;  // key, value
    std::string get(const std::string &key) const;
};

bool parse_gates(const std::string &text, std::vector<Gate> &out, std::string &err);

class GateRun {
public:
    // content: folder with the gate files (XBEs, vectors, fs/); work: writable scratch folder
    // engine: "interp", "jit" or "tier2" (PowerPC hosts)
    GateRun(const Gate &g, const std::string &content, const std::string &work, void (*log)(const char *),
            const std::string &engine = "interp");
    ~GateRun();
    // runs up to `budget` guest instructions; true once the gate has finished (then see pass / detail)
    bool step(uint64_t budget);
    Machine *machine() { return m_.get(); }
    const std::vector<std::string> &lines() const { return lines_; }  // guest + kernel log of this gate

    static std::string shot_dir;  // if set, hash gates also save a PPM screenshot there
    // if set, called with each new machine before the XBE loads (the Wii U suite attaches the GX2 renderer for
    // gates with renderer=gx2; other hosts ignore that option)
    static void (*setup)(Machine &, const Gate &);
    bool done = false, pass = false;
    std::string detail;
    uint64_t instructions = 0;

private:
    const Gate &g_;
    std::unique_ptr<Machine> m_;
    std::string engine_, root_;
    std::vector<uint8_t> data_;  // the XBE
    uint64_t state_at_ = 0;      // state@N: at vblank N, save and continue in a fresh machine from the state
    bool state_swapped_ = false;
    bool make_machine(std::string &why);
    // OLIVE_GPU_THREAD (host test runs): each machine's GPU runs on its own thread (stage 2a)
    std::thread gpu_;
    void stop_gpu();
    void (*log_)(const char *);
    std::vector<std::string> lines_;
    uint64_t shot_at_ = 0;
    std::vector<std::pair<uint64_t, GuestPad>> presses_;  // scripted gamepad input (press@V=...)
    uint32_t hash_ = 0;
    bool hashed_ = false;
    // ref@N=FILE: the frame at vertical blank N against a reference PPM (content/FILE), per-channel tolerance tol=T
    std::vector<uint8_t> ref_;
    unsigned ref_w_ = 0, ref_h_ = 0, ref_max_ = 0, ref_tol_ = 2;
    uint32_t ref_over_ = 0, ref_allow_ = 0;
    std::string ref_err_;
    void compare_ref(Machine &mm);
    static GateRun *cur_;
    static void on_log(const char *s);
    void finish();
};

bool read_file(const std::string &path, std::vector<uint8_t> &out);

}  // namespace olive
