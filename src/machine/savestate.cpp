// Save states: the whole machine (guest RAM, the HLE area, threads, kernel bookkeeping, devices) in one file, so a
// test can start right before the point it looks at instead of replaying the game from boot.
// Not saved: compiled code (the JIT / tier 2 caches are dropped on load and rebuild), host-side sinks (audio out),
// debugging hooks. Open files are saved by path (relative to the file-system root) and position and reopened.
// Portable between hosts (x86-64 PC, the Wii U's 32-bit big-endian PowerPC): every value is written little-endian at a
// fixed width (size_t as 64 bits, floats as their bits), structs field by field; guest memory is guest bytes.
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include <deque>
#include <map>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "jit/jit.h"
#include "kernel/kernel.h"
#include "machine/machine.h"

namespace olive {

namespace {
constexpr char MAGIC[8] = {'X', 'B', 'X', 'S', 'T', 'A', 'T', 'E'};
constexpr uint32_t VERSION = 7;
}  // namespace

// one archive type for both directions: io() writes when saving and reads when loading
struct StateArchive {
    FILE *f = nullptr;
    bool load = false, ok = true;
    uint32_t version = 0;  // of the file being read (fields added later are skipped for older files)

    void raw(void *p, size_t n)  // bytes as they are (guest memory, byte arrays)
    {
        if (!ok || !n) return;
        ok = (load ? fread(p, 1, n, f) : fwrite(p, 1, n, f)) == n;
    }
    void le(uint64_t &v, unsigned bytes)  // an integer, little-endian, `bytes` wide
    {
        uint8_t b[8];
        if (!load)
            for (unsigned i = 0; i < bytes; i++) b[i] = (uint8_t)(v >> (8 * i));
        raw(b, bytes);
        if (load) {
            v = 0;
            for (unsigned i = 0; i < bytes; i++) v |= (uint64_t)b[i] << (8 * i);
        }
    }
    template <class T> typename std::enable_if<std::is_integral<T>::value>::type io(T &v)
    {
        // fixed-width integers have the same size on every host; size_t members go through io_size
        uint64_t x = (uint64_t)v;
        le(x, sizeof(T));
        if (load) v = (T)x;
    }
    template <class T> typename std::enable_if<std::is_enum<T>::value>::type io(T &v)
    {
        int64_t x = (int64_t)v;
        io(x);
        if (load) v = (T)x;
    }
    void io_size(size_t &v)  // 64 bits on every host
    {
        uint64_t x = v;
        le(x, 8);
        if (load) v = (size_t)x;
    }
    void io(float &v) { uint32_t b; memcpy(&b, &v, 4); io(b); memcpy(&v, &b, 4); }
    void io(double &v) { uint64_t b; memcpy(&b, &v, 8); io(b); memcpy(&v, &b, 8); }
    template <class T, size_t N> void io(T (&a)[N])
    {
        if (std::is_same<T, uint8_t>::value || std::is_same<T, int8_t>::value || std::is_same<T, char>::value) raw(a, N);
        else
            for (auto &e : a) io(e);
    }
    void io(std::string &s)
    {
        uint64_t n = s.size();
        io(n);
        if (load) s.resize(ok && n < (1u << 30) ? n : 0);
        raw(&s[0], s.size());
    }
    template <class T> void io(std::vector<T> &v)
    {
        uint64_t n = v.size();
        io(n);
        if (load) v.resize(ok && n < (1u << 30) ? n : 0);
        if (std::is_same<T, uint8_t>::value) raw(v.data(), v.size());
        else
            for (auto &e : v) io(e);
    }
    template <class T> void io(std::deque<T> &v)
    {
        uint64_t n = v.size();
        io(n);
        if (load) v.resize(ok && n < (1u << 30) ? n : 0);
        for (auto &e : v) io(e);
    }
    template <class M> void io_map(M &m)
    {
        uint64_t n = m.size();
        io(n);
        if (load) {
            m.clear();
            for (uint64_t i = 0; i < n && ok; i++) {
                typename M::key_type k{};
                typename M::mapped_type v{};
                io(k);
                io(v);
                m.emplace(std::move(k), std::move(v));
            }
        } else {
            for (auto &kv : m) {
                typename M::key_type k = kv.first;
                io(k);
                io(kv.second);
            }
        }
    }
    template <class K, class V> void io(std::map<K, V> &m) { io_map(m); }
    template <class K, class V> void io(std::unordered_map<K, V> &m) { io_map(m); }
    template <class A, class B> void io(std::pair<A, B> &p) { io(p.first); io(p.second); }
    // structs, field by field
    void io(Machine::Timer &t) { io(t.due); io(t.period_ms); io(t.dpc); }
    void io(Apu::Voice &v) { io(v.frac); io(v.ssl_index); io(v.ssl_seg); io(v.ssl_count); io(v.ssl_base); }
    void io(GuestPad &p) { io(p.digital); io(p.analog); io(p.thumb); }
    void io(Nv2aVtx &v) { io(v.x); io(v.y); io(v.z); io(v.w); io(v.a); }
    void io(x86::F80 &v) { io(v.sig); io(v.se); }
    void io(x86::Fpu &f) { io(f.st); io(f.cw); io(f.sw); io(f.top); io(f.empty); io(f.fop); io(f.fcs); io(f.fds); io(f.fip); io(f.fdp); }
    void io(x86::Cpu &c)
    {
        io(c.r); io(c.eip); io(c.eflags); io(c.lf_kind); io(c.lf_a); io(c.lf_b); io(c.lf_r);
        io(c.sel); io(c.segbase); io(c.cr); io(c.tsc); io(c.fpu); io(c.xmm); io(c.mxcsr);
        io(c.fault); io(c.int_no); io(c.fault_addr); io(c.undef_flags); io(c.undef_regs); io(c.undef_mem);
        io(c.undef_fsw); io(c.approx_st); io(c.undef_st); io(c.approx_xmm);
    }
};

// ---------------------------------------------------------------- devices
template <class A> void Nv2a::state(A &a)
{
    a.io(regs_);
    fb_start_.store(reg(PCRTC_START), std::memory_order_relaxed);
    if (a.load) pvideo_resync();
    a.io(dac_index_); a.io(dac_comp_); a.io(in_vblank_); a.io(edge_);
    a.io(ramin_);
    a.io(pfifo_); a.io(pgraph_);
    a.io(pfifo_intr_); a.io(pfifo_intr_en_); a.io(pgraph_intr_); a.io(pgraph_intr_en_);
    a.io(pusher_busy_);
    for (auto &sb : sub_) { a.io(sb.instance); a.io(sb.grclass); }
    ctx_sub_ = -1;
    inl_valid_ = false;
    a.io(kelvin_); a.io(c62_); a.io(c9f_); a.io(beta_); a.io(zpass_count_);
    a.io(clip19_);
    a.io(vp_); a.io(vc_); a.io(vp_load_); a.io(vp_word_); a.io(vc_load_); a.io(vc_word_);
    vc_wrote_all();  // the constants and the program may have been restored
    vp_gen_++;
    split_resync();
    a.io(inline_attr_);
    a.io(prim_); a.io(prim_mode_); a.io(inline_buf_);
    a.io(palette);
    a.io(methods); a.io(pushed_words); a.io(triangles); a.io(pixels);
    a.io(lod_); a.io(zrep_);
    if (a.version >= 4) a.io(waiting_for_flip_);
    fetch_dirty_ = true;  // arrays and PRAMIN came from the state
    vbatch_.clear();      // flushed before a save
}

template <class A> void Ac97::state(A &a)
{
    a.io(regs_);
    for (auto &c : ch_) { a.io(c.base); a.io(c.active); a.io(c.fresh); a.io(c.addr); }
    a.io(last_); a.io(frac_); a.io(started_);
    a.io(words); a.io(hash); a.io(hash_limit); a.io(hash_done);
    if (a.load) out.clear();
}

template <class A> void Ohci::state(A &a)
{
    a.io(r_); a.io(port_); a.io(done_head_); a.io(last_); a.io(started_);
    a.io(dev_addr_); a.io(pending_addr_); a.io(config_);
    a.io(ctrl_in_); a.io_size(ctrl_in_pos_); a.io(setup_);
    a.io(sent_); a.io(sent_once_);
    a.io(pad); a.io(pad_connected); a.io(rumble); a.io(frames); a.io(reports);
}

template <class A> void Smbus::state(A &a)
{
    for (auto &row : regs_) a.io(row);
    a.io(smc_ver_index_);
}

template <class A> void Apu::state_regs(A &a)
{
    a.io(regs_); a.io(seen_);
    if (a.version >= 3) a.io(irq_);
}

template <class A> void Apu::state_voices(A &a)
{
    if (a.version >= 5) { a.io(frames_); a.io(ssl_page_); a.io(sge_handle_); a.io(voices_); }
    vcache_clear();  // voices_ may be a new map now
}

// ---------------------------------------------------------------- the machine
template <class A> void Machine::state(A &a)
{
    // guest memory
    a.raw(ram_base_, RAM_SIZE);
    {  // the HLE pool, as the vector it was (length, then HLE_SIZE + 16 bytes): files stay compatible
        uint64_t n = HLE_SIZE + 16;
        a.io(n);
        if (n != HLE_SIZE + 16) a.ok = false;
        a.raw(hle_base_, HLE_SIZE + 16);
    }
    a.io(page_used_); a.io(phys_blocks_); a.io(pool_blocks_); a.io(pool_top_);
    a.io(handles_); a.io(next_handle_); a.io(next_thread_id_); a.io_size(rr_); a.io(mcpx_seen_);
    // time
    a.io(instructions); a.io(boot_time); a.io(next_vblank); a.io(vblanks);
    // kernel
    a.io(interrupts); a.io(dpc_queue);
    a.io(timers);
    a.io(io_queues);
    a.io(hdd_part0);
    a.io(symlinks);
    a.io(xbe.base); a.io(xbe.image_size); a.io(xbe.entry); a.io(xbe.thunk_table); a.io(xbe.tls_dir);
    a.io(xbe.stack_size); a.io(xbe.title); a.io(xbe.debug_keys);
    a.io(stopped); a.io(exit_code);
    // devices
    gpu.state(a);
    ac97.state(a);
    usb.state(a);
    smbus.state(a);
    a.io(av.mode); a.io(av.format); a.io(av.pitch); a.io(av.fb); a.io(av.saved);
    apu.state_regs(a);
    if (a.version >= 6) a.io(pending_irqs_);
    if (a.version >= 7) a.io(quantum_end_);
    apu.state_voices(a);
    pm.state(a);
    // threads
    uint64_t n = threads.size();
    a.io(n);
    int64_t cur_index = -1;
    for (size_t i = 0; i < threads.size(); i++)
        if (threads[i].get() == cur) cur_index = (int64_t)i;
    a.io(cur_index);
    if (a.load) {
        threads.clear();
        for (uint64_t i = 0; i < n && a.ok; i++) threads.push_back(std::make_unique<Thread>());
    }
    for (auto &tp : threads) {
        Thread &t = *tp;
        if (a.load) t.cpu.reset();
        a.io(t.cpu);
        if (a.load) attach_cpu(t.cpu);
        a.io(t.ethread); a.io(t.id); a.io(t.handle); a.io(t.stack_lo); a.io(t.stack_hi); a.io(t.seh);
        a.io(t.terminated); a.io(t.suspend); a.io(t.yield); a.io(t.wait); a.io(t.wait_objs);
        a.io(t.wait_done); a.io(t.wait_status); a.io(t.wake_at); a.io(t.pending_pop); a.io(t.alertable);
        if (a.version >= 7) { a.io(t.base_increment); a.io(t.priority); }
    }
    if (a.load) cur = cur_index >= 0 && (size_t)cur_index < threads.size() ? threads[(size_t)cur_index].get() : nullptr;
    // open files (by path; reopened on load)
    uint64_t nf = vfs.files.size();
    a.io(nf);
    if (a.load) {
        for (auto &kv : vfs.files)
            if (kv.second.fd >= 0) ::close(kv.second.fd);
        vfs.files.clear();
        vfs.next_id = 1;
    }
    auto file = [&](uint32_t id, OpenFile &f) {
        // host paths relative to the file-system root, so a state moves between hosts (PC /fs, Wii U SD card)
        std::string rel = f.host_path;
        if (!a.load && !vfs.root.empty() && rel.compare(0, vfs.root.size(), vfs.root) == 0) rel = rel.substr(vfs.root.size());
        a.io(f.nt_path); a.io(rel);
        if (a.load) f.host_path = rel.empty() || rel[0] == '/' ? vfs.root + rel : rel;
        a.io(f.dir); a.io(f.read_only); a.io(f.delete_on_close); a.io(f.pos);
        a.io(f.mask); a.io(f.mask_set); a.io(f.entries); a.io_size(f.next); a.io(f.refs);
        (void)id;
    };
    if (a.load) {
        for (uint64_t i = 0; i < nf && a.ok; i++) {
            uint32_t id = 0;
            a.io(id);
            OpenFile f;
            file(id, f);
            if (!f.dir && !Vfs::stat(f.host_path).exists) logf("[state] cannot reopen %s", f.host_path.c_str());
            vfs.files.emplace(id, std::move(f));
            if (id >= vfs.next_id) vfs.next_id = id + 1;  // new files must not reuse a restored file's id
        }
    } else {
        for (auto &kv : vfs.files) {
            uint32_t id = kv.first;
            a.io(id);
            file(id, kv.second);
        }
    }
}

bool Machine::save_state(const char *path, std::string &err)
{
    kern::io_complete(*this, UINT64_MAX);  // asynchronous reads in flight end now (a state holds none)
    gpu.quiesce();  // threaded GPU: nothing queued (it stays idle: only this thread gives it work)
    gpu.flush_vertex_batch();  // queued batch vertices into prim_ (saved)
    gpu.backend_sync();  // GPU-rendered pixels into guest RAM first
    gpu.apply_zeta_clear();
    FILE *f = fopen(path, "wb");
    if (!f) { err = std::string("cannot create ") + path; return false; }
    StateArchive a;
    a.f = f;
    a.raw((void *)MAGIC, sizeof MAGIC);
    uint32_t v = VERSION;
    a.io(v);
    a.version = VERSION;
    state(a);
    bool ok = a.ok && fclose(f) == 0;
    if (!ok) err = std::string("write failed: ") + path;
    else logf("[state] saved %s at vblank %llu, %llu instructions", path, (unsigned long long)vblanks,
              (unsigned long long)instructions);
    return ok;
}

bool Machine::load_state(const char *path, std::string &err)
{
    pending_reads.clear();
    FILE *f = fopen(path, "rb");
    if (!f) { err = std::string("cannot open ") + path; return false; }
    StateArchive a;
    a.f = f;
    a.load = true;
    char magic[8];
    uint32_t v = 0;
    a.raw(magic, sizeof magic);
    a.io(v);
    if (!a.ok || memcmp(magic, MAGIC, 8) || v < 2 || v > VERSION) {
        fclose(f);
        err = std::string(path) + ": not a version 2-" + std::to_string(VERSION) + " state file";
        return false;
    }
    a.version = v;
    gpu.quiesce();
    std::string title = xbe.title;
    state(a);
    fclose(f);
    if (!a.ok) { err = std::string(path) + ": truncated"; return false; }
    if (!title.empty() && title != xbe.title) logf("[state] note: state is for '%s', loaded XBE is '%s'", xbe.title.c_str(), title.c_str());
    // compiled code no longer matches memory: drop it (both engines watch code writes)
    if (mem.code_write) mem.code_write(mem.code_ctx, 0, RAM_SIZE);
    gpu.backend_sync();
    gpu.drop_zeta_clear();  // guest RAM is the state's now
    gpu.idx_ring.reset();   // D2: the parser has drained (quiesce); a word in the state's push buffer starts at seq 0
    logf("[state] loaded %s: vblank %llu, %llu instructions, %zu threads", path, (unsigned long long)vblanks,
         (unsigned long long)instructions, threads.size());
    return true;
}

}  // namespace olive
