// Gates (test/gate.h): the gates.txt parser, unpacking a gate's file tree, and one gate run (machine set-up, stepping,
// reference compare, the PASS / FAIL line)
#include "test/gate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>

#include "../../tests/replay/replay.h"
#include "machine/machine.h"
#include "jit/jit.h"

namespace olive {

std::string Gate::get(const std::string &key) const
{
    for (auto &c : checks)
        if (c.first == key) return c.second;
    return {};
}

bool parse_gates(const std::string &text, std::vector<Gate> &out, std::string &err)
{
    out.clear();
    size_t pos = 0;
    int lineno = 0;
    while (pos < text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(pos, eol - pos);
        pos = eol + 1;
        lineno++;
        // tokens: whitespace separated; key="quoted value" keeps spaces
        std::vector<std::string> tok;
        size_t i = 0;
        while (i < line.size()) {
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r')) i++;
            if (i >= line.size() || line[i] == '#') break;
            std::string t;
            while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r') {
                if (line[i] == '"') {
                    i++;
                    while (i < line.size() && line[i] != '"') t += line[i++];
                    i++;
                } else t += line[i++];
            }
            tok.push_back(t);
        }
        if (tok.empty()) continue;
        if (tok.size() < 4) { err = "gates line " + std::to_string(lineno) + ": need name kind file Minstr"; return false; }
        Gate g;
        g.name = tok[0];
        g.kind = tok[1];
        g.file = tok[2];
        g.max_minstr = strtoull(tok[3].c_str(), nullptr, 0);
        for (size_t j = 4; j < tok.size(); j++) {
            size_t eq = tok[j].find('=');
            if (eq == std::string::npos) { err = "gates line " + std::to_string(lineno) + ": bad check " + tok[j]; return false; }
            g.checks.push_back({tok[j].substr(0, eq), tok[j].substr(eq + 1)});
        }
        out.push_back(g);
    }
    return true;
}

bool read_file(const std::string &path, std::vector<uint8_t> &out)
{
    out.clear();
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    static uint8_t buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.insert(out.end(), buf, buf + n);
    fclose(f);
    return true;
}

// Gate file trees travel as one ustar archive each (tools/build-suite.sh): Cemu mixes up WUHB content folders
// that share a name (fs/a/cdrom0 listed fs/b/cdrom0).
static bool untar(const std::string &tar, const std::string &root, Vfs::CopyStats &cs)
{
    std::vector<uint8_t> d;
    if (!read_file(tar, d)) { cs.error = "missing " + tar; return false; }
    size_t pos = 0;
    while (pos + 512 <= d.size()) {
        const char *h = (const char *)&d[pos];
        if (!h[0]) break;  // end-of-archive blocks
        std::string name(h, strnlen(h, 100)), prefix(h + 345, strnlen(h + 345, 155));
        if (!prefix.empty()) name = prefix + "/" + name;
        uint64_t size = strtoull(std::string(h + 124, 12).c_str(), nullptr, 8);
        char type = h[156];
        pos += 512;
        if (pos + size > d.size()) { cs.error = "truncated " + tar; return false; }
        while (name.compare(0, 2, "./") == 0) name = name.substr(2);
        if (name.find("..") != std::string::npos) { cs.error = "bad name " + name; return false; }
        std::string out = root + "/" + name;
        if (type == '5') {
            if (!Vfs::mkdirs(out)) { cs.error = "mkdir " + out; return false; }
        } else if (type == '0' || type == 0) {
            Vfs::mkdirs(out.substr(0, out.rfind('/')));
            FILE *f = fopen(out.c_str(), "wb");
            if (!f || (size && fwrite(&d[pos], 1, size, f) != size)) {
                if (f) fclose(f);
                cs.error = "write " + out;
                return false;
            }
            fclose(f);
            cs.files++;
            cs.bytes += size;
        }
        pos += (size + 511) & ~511ull;
    }
    return true;
}

GateRun *GateRun::cur_ = nullptr;
std::string GateRun::shot_dir;
void (*GateRun::setup)(Machine &, const Gate &);

void GateRun::on_log(const char *s)
{
    if (!cur_) return;
    cur_->lines_.push_back(s);
    if (cur_->log_) cur_->log_(s);
}

GateRun::GateRun(const Gate &g, const std::string &content, const std::string &work, void (*log)(const char *),
                 const std::string &engine)
    : g_(g), log_(log)
{
    std::vector<uint8_t> data;
    if (!read_file(content + "/" + g.file, data)) {
        done = true;
        detail = "cannot read " + g.file;
        return;
    }
    if (g.kind == "cpu") {
        // the replay runs to completion here; cpu gates are short
        static std::vector<std::string> *sink;
        static std::vector<std::string> lines;
        lines.clear();
        sink = &lines;
        ReplayResult r = replay_vectors(data.data(), data.size(), [](const char *s) { sink->push_back(s); }, 10);
        for (auto &l : lines)
            if (log_) log_(l.c_str());
        char b[160];
        snprintf(b, sizeof b, "%u run, %u pass, %u fail, %u unimplemented", r.run, r.pass, r.fail, r.unimpl);
        detail = b;
        pass = !r.bad_file && r.fail == 0 && r.unimpl == 0 && r.run > 0;
        instructions = r.run;
        done = true;
        return;
    }
    if (g.kind != "xbe") {
        done = true;
        detail = "unknown gate kind " + g.kind;
        return;
    }
    engine_ = engine;
    data_ = std::move(data);
    std::string fs = g.get("fs");
    root_ = work + "/" + g.name;
    Vfs::remove_tree(root_);
    Vfs::mkdirs(root_);
    if (!fs.empty()) {
        Vfs::CopyStats cs;
        bool ok = untar(content + "/fs/" + fs + ".tar", root_, cs);
        char b[200];
        snprintf(b, sizeof b, "[gate] fs/%s: %u files, %llu bytes copied%s%s", fs.c_str(), cs.files,
                 (unsigned long long)cs.bytes, ok ? "" : ", failed: ", cs.error.c_str());
        on_log(b);
        if (!ok) {
            done = true;
            detail = "cannot copy fs/" + fs + ": " + cs.error;
            return;
        }
    }
    for (auto &c : g.checks) {
        if (c.first.compare(0, 5, "hash@") == 0) shot_at_ = strtoull(c.first.c_str() + 5, nullptr, 0);
        if (c.first.compare(0, 6, "state@") == 0) state_at_ = strtoull(c.first.c_str() + 6, nullptr, 0);
        if (c.first.compare(0, 4, "ref@") == 0) {
            shot_at_ = strtoull(c.first.c_str() + 4, nullptr, 0);
            std::vector<uint8_t> f;
            unsigned w = 0, h = 0, mx = 0;
            int off = 0;
            if (!read_file(content + "/" + c.second, f)) ref_err_ = "cannot read " + c.second;
            else if (sscanf((const char *)f.data(), "P6 %u %u %u%n", &w, &h, &mx, &off) != 3 || mx != 255 ||
                     f.size() < (size_t)off + 1 + (size_t)w * h * 3)
                ref_err_ = c.second + " is not a binary 8-bit PPM";
            else {
                ref_.assign(f.begin() + off + 1, f.begin() + off + 1 + (size_t)w * h * 3);
                ref_w_ = w;
                ref_h_ = h;
            }
        }
        if (c.first == "tol") ref_tol_ = (unsigned)atoi(c.second.c_str());
        if (c.first == "over") ref_allow_ = (uint32_t)atoi(c.second.c_str());
    }
    // press@V=A+START+UP: hold those gamepad buttons from vblank V on
    for (auto &c : g.checks)
        if (c.first.compare(0, 6, "press@") == 0) {
            GuestPad p;
            std::string v = c.second + "+";
            for (size_t a = 0, b; (b = v.find('+', a)) != std::string::npos; a = b + 1) {
                std::string k = v.substr(a, b - a);
                static const char *dig[8] = {"UP", "DOWN", "LEFT", "RIGHT", "START", "BACK", "LTHUMB", "RTHUMB"};
                static const char *ana[8] = {"A", "B", "X", "Y", "BLACK", "WHITE", "LT", "RT"};
                for (int i = 0; i < 8; i++) {
                    if (k == dig[i]) p.digital |= (uint8_t)(1u << i);
                    if (k == ana[i]) p.analog[i] = 255;
                }
                if (k == "LX+") p.thumb[0] = 32767;
                if (k == "LY+") p.thumb[1] = 32767;
            }
            presses_.push_back({strtoull(c.first.c_str() + 6, nullptr, 0), p});
        }
    std::string why;
    if (!make_machine(why)) {
        done = true;
        detail = why;
    }
}

// a machine for this gate, with the XBE loaded (again after a state@N save: the state is then loaded into it)
void GateRun::stop_gpu()
{
    if (!gpu_.joinable()) return;
    m_->gpu.quiesce();
    m_->gpu.gpu_thread_stop();
    gpu_.join();
}

bool GateRun::make_machine(std::string &why)
{
    if (m_) stop_gpu();
    m_.reset(new Machine());
    if (getenv("OLIVE_GPU_THREAD")) {
        m_->gpu.threaded = true;
        Machine *mm = m_.get();
        gpu_ = std::thread([mm] { mm->gpu.gpu_thread_loop(); });
    }
    cur_ = this;
    m_->log = on_log;
    if ((engine_ == "jit" || engine_ == "tier2") && !m_->enable_jit()) { why = "no JIT on this host"; return false; }
    if (engine_ == "tier2") {  // tier 2: hot functions as IR units (OLIVE_FUNIT=2, synchronous); OLIVE_FUNIT_HOT: the entry count
        m_->jit->funit = m_->jit->funit_ir = true;
        if (const char *h = getenv("OLIVE_FUNIT_HOT")) m_->jit->funit_hot = (unsigned)atoi(h);
    }
    if (setup) setup(*m_, g_);
    for (auto &c : g_.checks)  // fliphash@N: the colour surface of the guest's Nth finished frame (Nv2a::hash_flip)
        if (c.first.compare(0, 9, "fliphash@") == 0) m_->gpu.hash_flip = (uint32_t)strtoul(c.first.c_str() + 9, nullptr, 0);
    m_->vfs.root = root_;
    m_->trace_io = g_.get("trace") == "io";
    for (auto &c : g_.checks)
        if (c.first.compare(0, 4, "pcm@") == 0) {  // hash of the first N PCM-out samples, then stop
            m_->ac97.hash_limit = strtoull(c.first.c_str() + 4, nullptr, 0);
            m_->stop_on_pcm = true;
        }
    if (shot_at_ || !presses_.empty())
        m_->on_vblank = [this](Machine &mm) {
            for (auto &pr : presses_)
                if (mm.vblanks >= pr.first) mm.usb.pad = pr.second;
            if (!shot_at_ || hashed_ || mm.vblanks < shot_at_) return;
            mm.gpu.quiesce();  // threaded GPU: the frame as drawn so far
            mm.gpu.backend_sync();  // GPU-rendered pixels back in guest RAM
            hash_ = mm.display_hash();
            if (!ref_.empty()) compare_ref(mm);
            if (!shot_dir.empty()) mm.screenshot_ppm((shot_dir + "/" + g_.name + ".ppm").c_str());
            hashed_ = true;
            mm.stopped = true;
        };
    if (!m_->load_xbe(data_.data(), data_.size(), why)) { why = "load failed: " + why; return false; }
    return true;
}

GateRun::~GateRun()
{
    if (m_) stop_gpu();
    if (cur_ == this) cur_ = nullptr;
}

bool GateRun::step(uint64_t budget)
{
    if (done) return true;
    cur_ = this;
    uint64_t limit = g_.max_minstr * 1000000ull;
    uint64_t target = m_->instructions + budget;
    if (target > limit) target = limit;
    bool running = m_->run_until(target);
    if (running && state_at_ && !state_swapped_ && !m_->stopped && m_->vblanks >= state_at_) {
        // state@N: save, start a fresh machine from the state, and let it finish the gate
        state_swapped_ = true;
        std::string path = root_ + "/gate.xst", why;
        char b[160];
        if (!m_->save_state(path.c_str(), why) || !make_machine(why) || !m_->load_state(path.c_str(), why)) {
            done = true;
            detail = "state@" + std::to_string(state_at_) + ": " + why;
            return true;
        }
        snprintf(b, sizeof b, "[gate] state saved and loaded into a fresh machine at vblank %llu", (unsigned long long)m_->vblanks);
        on_log(b);
    }
    instructions = m_->instructions;
    if (!running || m_->stopped || m_->instructions >= limit) finish();
    return done;
}

void GateRun::compare_ref(Machine &mm)
{
    uint32_t fb;
    unsigned w, h, pitch, bpp;
    if (!mm.display(fb, w, h, pitch, bpp) || bpp != 4) { ref_err_ = "no 32-bit display"; return; }
    if (w != ref_w_ || h != ref_h_) {
        ref_err_ = "frame " + std::to_string(w) + "x" + std::to_string(h) + ", reference " + std::to_string(ref_w_) + "x" +
                   std::to_string(ref_h_);
        return;
    }
    for (unsigned y = 0; y < h; y++)
        for (unsigned x = 0; x < w; x++) {
            uint32_t p = mm.rd32((fb & 0x7FFFFFFFu) + y * pitch + x * 4);
            const uint8_t *r = &ref_[((size_t)y * w + x) * 3];
            const uint8_t c[3] = {(uint8_t)(p >> 16), (uint8_t)(p >> 8), (uint8_t)p};
            unsigned d = 0;
            for (int k = 0; k < 3; k++) d = std::max(d, (unsigned)abs((int)c[k] - (int)r[k]));
            if (d > ref_max_) ref_max_ = d;
            if (d > ref_tol_) ref_over_++;
        }
}

void GateRun::finish()
{
    done = true;
    pass = true;
    std::string why;
    bool limit_hit = !m_->stopped && m_->instructions >= g_.max_minstr * 1000000ull;
    for (auto &c : g_.checks) {
        const std::string &k = c.first, &v = c.second;
        bool ok = true;
        char b[200];
        if (k == "exit") {
            ok = !limit_hit && !hashed_ && m_->exit_code == atoi(v.c_str());
            snprintf(b, sizeof b, "exit=%d%s", m_->exit_code, limit_hit ? " (instruction limit)" : "");
        } else if (k == "log" || k == "nolog") {
            bool found = false;
            for (auto &l : lines_) found |= l.find(v) != std::string::npos;
            ok = (k == "log") == found;
            snprintf(b, sizeof b, "%s \"%s\" %s", k.c_str(), v.c_str(), found ? "found" : "missing");
        } else if (k.compare(0, 5, "hash@") == 0) {
            ok = hashed_ && strtoul(v.c_str(), nullptr, 16) == hash_;
            if (hashed_) snprintf(b, sizeof b, "%s=%08x", k.c_str(), hash_);
            else snprintf(b, sizeof b, "%s not reached (vblanks %llu)", k.c_str(), (unsigned long long)m_->vblanks);
        } else if (k.compare(0, 9, "fliphash@") == 0) {
            const uint32_t fh = m_->gpu.flip_hash.load();
            ok = fh && strtoul(v.c_str(), nullptr, 16) == fh;
            if (fh) snprintf(b, sizeof b, "%s=%08x", k.c_str(), fh);
            else snprintf(b, sizeof b, "%s not reached (%u flips)", k.c_str(), m_->gpu.guest_flips.load());
        } else if (k.compare(0, 4, "ref@") == 0) {
            ok = hashed_ && ref_err_.empty() && ref_over_ <= ref_allow_;
            if (!ref_err_.empty()) snprintf(b, sizeof b, "%s: %s", k.c_str(), ref_err_.c_str());
            else if (hashed_) snprintf(b, sizeof b, "%s max diff %u, %u pixels over %u", k.c_str(), ref_max_, ref_over_, ref_tol_);
            else snprintf(b, sizeof b, "%s not reached (vblanks %llu)", k.c_str(), (unsigned long long)m_->vblanks);
        } else if (k.compare(0, 4, "pcm@") == 0) {
            ok = m_->ac97.hash_done && strtoul(v.c_str(), nullptr, 16) == m_->ac97.hash;
            if (m_->ac97.hash_done) snprintf(b, sizeof b, "%s=%08x", k.c_str(), m_->ac97.hash);
            else snprintf(b, sizeof b, "%s not reached (%llu samples)", k.c_str(), (unsigned long long)m_->ac97.words);
        } else if (k.compare(0, 6, "press@") == 0) {
            continue;
        } else if (k == "fs" || k == "engine" || k == "trace" || k == "jit" || k == "renderer" || k.compare(0, 3, "gx2") == 0 || k == "tol" || k == "over" || k.compare(0, 6, "state@") == 0 || (g_.kind == "cpu" && k == "fail")) {
            continue;
        } else {
            ok = false;
            snprintf(b, sizeof b, "unknown check %s", k.c_str());
        }
        if (!ok) {
            pass = false;
            why += why.empty() ? "" : "; ";
            why += b;
        }
    }
    // a gate never passes on a kernel stop the checks did not ask for (unimplemented export, fault, bug check)
    if (!hashed_ && m_->stopped && m_->exit_code != 0 && g_.get("exit").empty()) {
        pass = false;
        why += why.empty() ? "" : "; ";
        why += "stopped with exit=" + std::to_string(m_->exit_code);
    }
    char b[320];
    int n = snprintf(b, sizeof b, "%llu instructions, %llu vblanks", (unsigned long long)m_->instructions,
                     (unsigned long long)m_->vblanks);
    if (m_->jit) {
        const auto &s = m_->jit->stats;
        n += snprintf(b + n, sizeof b - n, ", jit %llu blocks %llu insns %llu fallback %llu steps %llu links %llu inval %llu dispatches",
                 (unsigned long long)s.blocks, (unsigned long long)s.insns, (unsigned long long)s.fallback_insns,
                 (unsigned long long)s.interp_steps, (unsigned long long)s.links, (unsigned long long)s.invalidations,
                 (unsigned long long)s.dispatches);
        if (m_->jit->funit_ir)
            n += snprintf(b + n, sizeof b - n, ", units %llu refused %llu", (unsigned long long)s.unit_ir, (unsigned long long)s.unit_refused);
        if (s.flushes) { char fb[48]; snprintf(fb, sizeof fb, "[jit] %llu code flushes", (unsigned long long)s.flushes); on_log(fb); }
        // the opcodes that most often ran through the interpreter
        std::string top = "[jit] top fallbacks:";
        bool used[0x200] = {};
        for (int k = 0; k < 12; k++) {
            int best = -1;
            for (int o = 0; o < 0x200; o++)
                if (!used[o] && s.fallback_ops[o] && (best < 0 || s.fallback_ops[o] > s.fallback_ops[best])) best = o;
            if (best < 0) break;
            used[best] = true;
            char t[40];
            snprintf(t, sizeof t, " %03x:%llu", best, (unsigned long long)s.fallback_ops[best]);
            top += t;
        }
        on_log(top.c_str());
        if (m_->jit->profile) m_->jit->report_hot(on_log, 12);
    }
    detail = pass ? std::string(b) : why + " (" + b + ")";
}

}  // namespace olive
