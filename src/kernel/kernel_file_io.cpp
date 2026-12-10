// Kernel HLE: file reads and writes: NtReadFile / NtWriteFile / NtFlushBuffersFile, the raw disk start (partition 0)
// and raw partition volumes, and asynchronous disc reads (marker asyncread)
#include "kernel/kernel_internal.h"
#include "common/prof.h"

namespace olive {
namespace kern {

// guest buffer <-> host: RAM is one contiguous mapping, everything else goes byte by byte
void guest_write(Machine &m, uint32_t dst, const uint8_t *src, uint32_t n)
{
    if (uint8_t *p = m.ptr(dst, n)) { memcpy(p, src, n); m.wrote(p, n); return; }
    for (uint32_t i = 0; i < n; i++) m.wr8(dst + i, src[i]);
}
void guest_read(Machine &m, uint8_t *dst, uint32_t src, uint32_t n)
{
    if (uint8_t *p = m.ptr(src, n)) { memcpy(dst, p, n); return; }
    for (uint32_t i = 0; i < n; i++) dst[i] = m.rd8(src + i);
}
uint32_t io_offset(Machine &m, OpenFile &f, uint32_t byte_offset)
{
    if (!byte_offset) return 0;
    uint64_t o = m.rd64(byte_offset);
    if ((o >> 32) == 0xFFFFFFFFu) return 0;  // FILE_USE_FILE_POINTER_POSITION / FILE_WRITE_TO_END_OF_FILE
    f.pos = o;
    return 0;
}

// raw volume handles: an open of "\Device\Harddisk0\PartitionN" itself (the partition is a host folder)
int raw_partition(const OpenFile *f)
{
    std::string p = lower(f->nt_path);
    const std::string pre = "\\device\\harddisk0\\partition";
    if (!f->dir || p.size() != pre.size() + 1 || p.compare(0, pre.size(), pre) || !isdigit((unsigned char)p.back())) return -1;
    return p.back() - '0';
}

// a raw volume's header (the first 64 KB a format writes: the FATX superblock), kept beside the partition folder
// as <folder>.fatxhdr, so a later boot sees the partition formatted (XAPI formats again when it reads no header)
constexpr uint32_t RAW_HDR_MAX = 64 * 1024;
void read_small(const std::string &path, std::vector<uint8_t> &out)
{
    out.clear();
    FILE *fp = fopen(path.c_str(), "rb");
    if (!fp) return;
    out.resize(RAW_HDR_MAX);
    out.resize(fread(out.data(), 1, out.size(), fp));
    fclose(fp);
}
void keep_raw_header(const std::string &folder, uint64_t at, const uint8_t *p, uint32_t len)
{
    if (at >= RAW_HDR_MAX) return;
    std::vector<uint8_t> hdr;
    read_small(folder + ".fatxhdr", hdr);
    const uint32_t n = (uint32_t)std::min<uint64_t>(len, RAW_HDR_MAX - at);
    if (hdr.size() < at + n) hdr.resize((size_t)(at + n), 0);
    memcpy(hdr.data() + at, p, n);
    if (FILE *fp = fopen((folder + ".fatxhdr").c_str(), "wb")) {
        fwrite(hdr.data(), 1, hdr.size(), fp);
        fclose(fp);
    }
}
// \Device\Harddisk0\Partition0, the raw start of the disk: a retail partition table ("****PARTINFO****", 14
// entries of {Name[16], Flags, LBAStart, LBASize, Reserved}), the rest zeros. Writes are kept in
// hdd0/part0.bin: XAPI keeps its cache-partition table here (which title owns X: Y: Z:) and formats a utility
// partition whenever the table names another title, so without it every boot erased the game's cache (770 MB)
static std::string part0_path(Machine &m) { return m.vfs.root + "/hdd0/part0.bin"; }
static void part0_save(Machine &m)
{
    if (FILE *fp = fopen(part0_path(m).c_str(), "wb")) {
        fwrite(m.hdd_part0.data(), 1, m.hdd_part0.size(), fp);
        fclose(fp);
    }
}
std::vector<uint8_t> &partition0(Machine &m)
{
    std::vector<uint8_t> &d = m.hdd_part0;
    if (!d.empty()) return d;
    d.assign(512 * 1024, 0);
    if (FILE *fp = fopen(part0_path(m).c_str(), "rb")) {
        const size_t got = fread(d.data(), 1, d.size(), fp);
        fclose(fp);
        if (got == d.size() && !memcmp(d.data(), "****PARTINFO****", 16)) return d;
        memset(d.data(), 0, d.size());
    }
    memcpy(d.data(), "****PARTINFO****", 16);
    struct E { const char *name; uint32_t lba, size; };
    const uint32_t swap = 0x177000, store = 0x400, sys = store + 3 * swap, music = sys + 0xFA000;
    const E e[5] = {{"XBOX SHELL      ", music, 0x9896B0}, {"XBOX DATA       ", sys, 0xFA000},
                    {"XBOX GAME SWAP 1", store, swap}, {"XBOX GAME SWAP 2", store + swap, swap},
                    {"XBOX GAME SWAP 3", store + 2 * swap, swap}};
    for (int i = 0; i < 14; i++) {
        uint8_t *p = d.data() + 48 + i * 32;
        if (i < 5) {
            memcpy(p, e[i].name, 16);
            const uint32_t v[3] = {0x80000000u, e[i].lba, e[i].size};  // PE_PARTFLAGS_IN_USE
            for (int w = 0; w < 3; w++)
                for (int b = 0; b < 4; b++) p[16 + w * 4 + b] = (uint8_t)(v[w] >> (8 * b));
        } else {
            memset(p, ' ', 16);
        }
    }
    return d;
}
K(NtReadFile)
{
    // (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock*, Buffer, Length, ByteOffset*)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    if (raw_partition(f) == 0) {
        std::vector<uint8_t> &d = partition0(k.m);
        io_offset(k.m, *f, k.arg(7));
        uint32_t len = k.arg(6), n = f->pos >= d.size() ? 0 : (uint32_t)std::min<uint64_t>(len, d.size() - f->pos);
        if (n) guest_write(k.m, k.arg(5), d.data() + f->pos, n);
        f->pos += n;
        uint32_t st = (n == 0 && len) ? STATUS_END_OF_FILE : STATUS_SUCCESS;
        iosb(k.m, k.arg(4), st, n);
        if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
        queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
        return st;
    }
    if (raw_partition(f) > 0) {  // the raw volume: its kept header (FATX superblock, see NtWriteFile), else zeros
        io_offset(k.m, *f, k.arg(7));
        const uint32_t len = k.arg(6);
        std::vector<uint8_t> buf(len, 0);
        std::vector<uint8_t> hdr;
        read_small(f->host_path + ".fatxhdr", hdr);
        for (uint32_t i = 0; i < len && f->pos + i < hdr.size(); i++) buf[i] = hdr[(size_t)(f->pos + i)];
        guest_write(k.m, k.arg(5), buf.data(), len);
        f->pos += len;
        iosb(k.m, k.arg(4), STATUS_SUCCESS, len);
        if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
        queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
        return STATUS_SUCCESS;
    }
    if (f->dir) { iosb(k.m, k.arg(4), STATUS_INVALID_DEVICE_REQUEST, 0); return STATUS_INVALID_DEVICE_REQUEST; }
    io_offset(k.m, *f, k.arg(7));
    uint32_t len = k.arg(6);
    int fd = k.m.vfs.fd(*f);
    ssize_t n = 0;
    k.m.file_reads++;
    static constexpr uint32_t RA = 128 * 1024;
    const std::string droot = k.m.vfs.root + "/cdrom0/";
    const bool disc = f->host_path.compare(0, droot.size(), droot) == 0;  // D: (read-only)
    if (disc && len && k.m.async_reads) {  // marker asyncread: a read that needs the host completes later
        const bool small = len < RA / 2;
        if (!small || f->pos < f->ra_pos || f->pos + len > f->ra_pos + f->ra_len) {
            Machine &m = k.m;
            Machine::PendingRead p;
            const uint32_t obj = m.handle_object(k.arg(0));
            p.file_id = m.rd32(obj + 8), p.obj = obj, p.t = (k.t.id == 0 && m.apc_owner) ? m.apc_owner : &k.t, p.sync = f->sync_io, p.ra = small, p.pos = f->pos;
            p.buf = k.arg(5), p.len = len, p.iosb = k.arg(4), p.event = k.arg(1) ? m.handle_object(k.arg(1)) : 0;
            p.apc = k.arg(2), p.apc_ctx = k.arg(3);
            auto job = std::make_shared<Machine::HostRead>();
            job->path = f->host_path, job->pos = f->pos, job->len = small ? RA : len;
            p.due = m.time_100ns() + 10000 + (uint64_t)job->len * 5 / 8;  // the drive model: 1 ms + 16 MB/s
            p.job = job;
            m.file_host_reads++, m.io_async_reads++;
            if (m.io_submit) m.io_submit(job);
            else {  // no worker (host tools, the suite): read now, complete at the same virtual time
                job->data.resize(job->len);
                ssize_t got = ::lseek(fd, (off_t)job->pos, SEEK_SET) >= 0 ? ::read(fd, job->data.data(), job->len) : -1;
                job->got = (int32_t)got;
                job->done.store(true, std::memory_order_release);
            }
            if (m.trace_io) m.logf("[io] read %s at %llu len %u async (due +%llu us, %s) vblank %llu", f->nt_path.c_str(), (unsigned long long)f->pos, len,
                                   (unsigned long long)((p.due - m.time_100ns()) / 10), p.sync ? "thread waits" : "pending", (unsigned long long)m.vblanks);
            m.pending_reads.push_back(std::move(p));
            if (k.arg(1)) set_signal(m, m.handle_object(k.arg(1)), 0);  // the event and the file signal at completion
            set_signal(m, obj, 0);
            iosb(m, k.arg(4), STATUS_PENDING, 0);
            if (f->sync_io) {  // the calling thread waits; io_complete gives it the status
                k.block(Thread::Wait::Delay, {}, m.pending_reads.back().due);
                return 0;
            }
            return STATUS_PENDING;
        }
    }
    if (disc && len && len < RA / 2) {  // a small read of the disc: through the read-ahead window
        if (f->pos < f->ra_pos || f->pos + len > f->ra_pos + f->ra_len) {
            f->ra.resize(RA);
            ssize_t got = ::lseek(fd, (off_t)f->pos, SEEK_SET) >= 0 ? ::read(fd, f->ra.data(), RA) : -1;
            k.m.file_host_reads++;
            f->ra_pos = f->pos, f->ra_len = got > 0 ? (uint32_t)got : 0;
        }
        if (f->pos >= f->ra_pos && f->pos < f->ra_pos + f->ra_len) {
            n = (ssize_t)std::min<uint64_t>(len, f->ra_pos + f->ra_len - f->pos);
            guest_write(k.m, k.arg(5), f->ra.data() + (f->pos - f->ra_pos), (uint32_t)n);
        }
    } else {
        std::vector<uint8_t> buf(len);
        n = len ? (::lseek(fd, (off_t)f->pos, SEEK_SET) >= 0 ? ::read(fd, buf.data(), len) : -1) : 0;
        if (len) k.m.file_host_reads++;
        if (n < 0) n = 0;
        guest_write(k.m, k.arg(5), buf.data(), (uint32_t)n);
    }
    k.m.file_read_bytes += (uint64_t)n;
    if (k.m.trace_io) k.m.logf("[io] read %s at %llu len %u got %d vblank %llu", f->nt_path.c_str(), (unsigned long long)f->pos, len, (int)n, (unsigned long long)k.m.vblanks);
    f->pos += (uint64_t)n;
    uint32_t st = (n == 0 && len) ? STATUS_END_OF_FILE : STATUS_SUCCESS;
    iosb(k.m, k.arg(4), st, (uint32_t)n);
    if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
    queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
    return st;
}
K(NtWriteFile)
{
    // (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock*, Buffer, Length, ByteOffset*)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    if (raw_partition(f) == 0) {
        std::vector<uint8_t> &d = partition0(k.m);
        io_offset(k.m, *f, k.arg(7));
        uint32_t len = k.arg(6), n = f->pos >= d.size() ? 0 : (uint32_t)std::min<uint64_t>(len, d.size() - f->pos);
        if (n) guest_read(k.m, d.data() + f->pos, k.arg(5), n);
        if (n) part0_save(k.m);
        f->pos += n;
        iosb(k.m, k.arg(4), STATUS_SUCCESS, n);
        if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
        queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
        return STATUS_SUCCESS;
    }
    if (raw_partition(f) > 0 && !f->read_only) {
        // raw volume write: a FATX superblock at offset 0 means the volume is being formatted, so the folder is
        // emptied; the rest of the format (cluster table, root directory) has no folder equivalent
        uint32_t bo = k.arg(7), len = k.arg(6);
        if (bo && k.m.rd64(bo) == 0 && len >= 4 && k.m.rd32(k.arg(5)) == 0x58544146u) {  // "FATX"
            std::vector<std::string> names;
            Vfs::list(f->host_path, names);
            for (auto &n : names) Vfs::remove_tree(f->host_path + "/" + n);
            k.m.logf("[kernel] partition %d formatted (folder emptied)", raw_partition(f));
        }
        {  // the header part of the volume is kept, so the next boot reads it back (no format every boot)
            const uint64_t at = bo ? k.m.rd64(bo) : f->pos;
            if (at < RAW_HDR_MAX) {
                const uint32_t n = (uint32_t)std::min<uint64_t>(len, RAW_HDR_MAX - at);
                std::vector<uint8_t> d(n);
                guest_read(k.m, d.data(), k.arg(5), n);
                keep_raw_header(f->host_path, at, d.data(), n);
            }
            f->pos = at + len;
        }
        iosb(k.m, k.arg(4), STATUS_SUCCESS, len);
        if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
        queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
        return STATUS_SUCCESS;
    }
    if (f->dir) { iosb(k.m, k.arg(4), STATUS_INVALID_DEVICE_REQUEST, 0); return STATUS_INVALID_DEVICE_REQUEST; }
    if (f->read_only) { iosb(k.m, k.arg(4), STATUS_MEDIA_WRITE_PROTECTED, 0); return STATUS_MEDIA_WRITE_PROTECTED; }
    uint32_t bo = k.arg(7);
    if (bo && k.m.rd32(bo) == 0xFFFFFFFFu && k.m.rd32(bo + 4) == 0xFFFFFFFFu) {  // FILE_WRITE_TO_END_OF_FILE
        struct stat s;
        if (::fstat(k.m.vfs.fd(*f), &s) == 0) f->pos = (uint64_t)s.st_size;
    } else io_offset(k.m, *f, bo);
    uint32_t len = k.arg(6);
    std::vector<uint8_t> buf(len);
    guest_read(k.m, buf.data(), k.arg(5), len);
    int fd = k.m.vfs.fd(*f);
    {  // a write past the end of file: the gap first (hosts that cannot seek past it, see host_extend)
        struct stat s;
        if (len && ::fstat(fd, &s) == 0 && f->pos > (uint64_t)s.st_size) {
            k.m.file_extend_bytes += f->pos - (uint64_t)s.st_size;
            host_extend(fd, (uint64_t)s.st_size, f->pos);
        }
    }
    ssize_t n = len ? (::lseek(fd, (off_t)f->pos, SEEK_SET) >= 0 ? ::write(fd, buf.data(), len) : -1) : 0;
    if (n < 0) {
        k.m.logf("[kernel] write to %s failed (errno %d)", f->host_path.c_str(), errno);
        iosb(k.m, k.arg(4), STATUS_ACCESS_DENIED, 0);
        return STATUS_ACCESS_DENIED;
    }
    k.m.file_writes++, k.m.file_write_bytes += (uint64_t)n;
    f->pos += (uint64_t)n;
    iosb(k.m, k.arg(4), STATUS_SUCCESS, (uint32_t)n);
    if (k.arg(1)) set_signal(k.m, k.m.handle_object(k.arg(1)), 1);
    queue_io_apc(k, k.arg(2), k.arg(3), k.arg(4));
    return STATUS_SUCCESS;
}
K(NtFlushBuffersFile)
{
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    if (f->fd >= 0) ::fsync(f->fd);  // a closed descriptor has nothing buffered
    iosb(k.m, k.arg(1), STATUS_SUCCESS, 0);
    return STATUS_SUCCESS;
}

// asynchronous disc reads (marker asyncread): the guest-visible end of a read, at its due time or when the guest
// touches the file again (the reads of a file complete in order)
void io_complete(Machine &m, uint64_t upto, uint32_t file_id)
{
    for (size_t i = 0; i < m.pending_reads.size();) {
        if (m.pending_reads[i].due > upto && m.pending_reads[i].file_id != file_id) { i++; continue; }
        Machine::PendingRead p = std::move(m.pending_reads[i]);
        m.pending_reads.erase(m.pending_reads.begin() + (ptrdiff_t)i);
        Machine::HostRead &j = *p.job;
        if (!j.done.load(std::memory_order_acquire)) {  // the worker is still reading: this thread waits
            uint64_t (*const clk)() = prof::on(m.prof_clock);
            const uint64_t t0 = clk ? clk() : 0;
            while (!j.done.load(std::memory_order_acquire))
                if (m.io_wait) m.io_wait();
            if (clk) m.io_wait_ticks += clk() - t0;
            m.io_waits++;
        }
        const uint32_t got = j.got > 0 ? (uint32_t)j.got : 0;
        auto it = m.vfs.files.find(p.file_id);
        uint32_t n = 0;
        if (p.ra) {  // the read-ahead window, then the request from it
            if (it != m.vfs.files.end()) {
                OpenFile &f = it->second;
                f.ra = std::move(j.data);
                f.ra_pos = p.pos, f.ra_len = got;
            }
            n = std::min(p.len, got);
            if (n) {
                const std::vector<uint8_t> &src = it != m.vfs.files.end() ? it->second.ra : j.data;
                guest_write(m, p.buf, src.data(), n);
            }
        } else {
            n = std::min(p.len, got);
            if (n) guest_write(m, p.buf, j.data.data(), n);
        }
        m.file_read_bytes += n;
        if (it != m.vfs.files.end()) it->second.pos = p.pos + n;
        const uint32_t st = (n == 0 && p.len) ? STATUS_END_OF_FILE : STATUS_SUCCESS;
        iosb(m, p.iosb, st, n);
        if (p.event) set_signal(m, p.event, 1);
        set_signal(m, p.obj, 1);
        if (p.apc && p.t && !p.t->terminated) p.t->user_apcs.push_back({p.apc, p.apc_ctx, p.iosb});
        if (p.sync && p.t && p.t->wait == Thread::Wait::Delay) p.t->wait_done = true, p.t->wait_status = st;
        if (m.trace_io) m.logf("[io] read done %u bytes (status %08x) vblank %llu", n, st, (unsigned long long)m.vblanks);
    }
}

}  // namespace kern
}  // namespace olive
