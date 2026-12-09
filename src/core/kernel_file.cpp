// Kernel HLE: file I/O (core/vfs.h maps devices to host folders), raw partitions, directory objects
#include "core/kernel_internal.h"
#include "common/prof.h"

namespace olive {
namespace kern {

// ---------------------------------------------------------------- file I/O (xbox/vfs.h maps devices to host folders)

uint64_t nt_time(int64_t unix_s) { return (uint64_t)(unix_s + 11644473600ll) * 10000000ull; }
void iosb(Machine &m, uint32_t p, uint32_t status, uint32_t info)
{
    if (!p) return;
    m.wr32(p, status);
    m.wr32(p + 4, info);
}
// a read-only (disc) path: a 0-byte file without an extension is an empty folder. Some disc extractors write a
// disc's empty folders as 0-byte files (MvC2's Media\Sounds: DirectMusic's SetSearchDirectory failed there and the
// game ran without its sound-effects engine); a real disc file without extension or data is not plausible
static HostStat disc_stat(const Vfs &v, const std::string &host, bool ro)
{
    HostStat st = ro ? v.stat_ro(host) : Vfs::stat(host);  // the disc's metadata is cached (Vfs::ro_cache)
    if (!ro || !st.exists || st.dir || st.size) return st;
    const size_t slash = host.find_last_of('/');
    if (host.find('.', slash == std::string::npos ? 0 : slash + 1) != std::string::npos) return st;
    st.dir = true;
    return st;
}
// an open file: fstat, because a path stat can report a stale size while the file is open (Cemu)
HostStat file_stat(const Vfs &v, const OpenFile &f)
{
    HostStat st = disc_stat(v, f.host_path, f.read_only);
    struct stat s;
    if (!(f.read_only && v.ro_cache) && f.fd >= 0 && ::fstat(f.fd, &s) == 0) st.size = (uint64_t)s.st_size;
    return st;
}
OpenFile *file_of(Machine &m, uint32_t handle)
{
    uint32_t obj = m.handle_object(handle);
    if (!obj || m.rd32(obj) != FILE_MAGIC) return nullptr;
    if (!m.pending_reads.empty()) m.io_complete(0, m.rd32(obj + 8));  // a file with reads in flight: those complete first
    auto it = m.vfs.files.find(m.rd32(obj + 8));
    return it == m.vfs.files.end() ? nullptr : &it->second;
}
// "\??\x:" style prefixes -> device paths, through the symbolic links (repeated: links may point at links)
std::string follow_links(Machine &m, std::string p)
{
    for (int depth = 0; depth < 8; depth++) {
        std::string l = lower(p);
        bool hit = false;
        for (auto &kv : m.symlinks) {
            const std::string &key = kv.first;
            if (l.compare(0, key.size(), key) == 0 && (l.size() == key.size() || l[key.size()] == '\\')) {
                p = kv.second + "\\" + p.substr(key.size());
                hit = true;
                break;
            }
        }
        if (!hit) break;
    }
    return p;
}
// OBJECT_ATTRIBUTES -> NT path (links followed)
std::string oa_path(Machine &m, uint32_t oa)
{
    uint32_t root = m.rd32(oa);
    std::string name = ansi(m, m.rd32(oa + 4));
    std::string p;
    if (root == OB_DOS_DEVICES) p = "\\??\\" + name;
    else if (root) {
        OpenFile *d = file_of(m, root);
        p = (d ? d->nt_path : std::string("\\?")) + "\\" + name;
    } else p = name;
    return follow_links(m, p);
}
std::string parent_of(const std::string &host)
{
    size_t s = host.rfind('/');
    return s == std::string::npos ? std::string(".") : host.substr(0, s);
}
uint32_t new_file_object(Call &k, OpenFile &&f)
{
    uint32_t id = k.m.vfs.next_id++;
    k.m.vfs.files[id] = std::move(f);
    uint32_t obj = k.m.pool_alloc(16);
    k.m.wr32(obj, FILE_MAGIC);
    k.m.wr32(obj + 4, 1);  // signaled: all I/O completes synchronously
    k.m.wr32(obj + 8, id);
    return k.m.handle_new(obj);
}
void close_file(Machine &m, uint32_t id)
{
    if (!m.pending_reads.empty()) m.io_complete(0, id);
    auto it = m.vfs.files.find(id);
    if (it == m.vfs.files.end()) return;
    OpenFile &f = it->second;
    if (--f.refs) return;
    if (f.fd >= 0) ::close(f.fd);
    if (f.delete_on_close) {
        if (f.dir) ::rmdir(f.host_path.c_str());
        else ::unlink(f.host_path.c_str());
    }
    m.vfs.files.erase(it);
}
// Set a file's length without truncating an existing file: Cemu's FSA SetFileLength traps (via
// ftruncate or opening an existing file with O_TRUNC). Shrinking deletes the file and writes the kept bytes into
// a new one; growing writes a zero byte at the new end.
int open_truncated(const std::string &path)
{
    ::unlink(path.c_str());
    return ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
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

// grow an open host file to len with zeros. A write past the end of file makes the gap on most hosts; the Wii U's
// SD card (wut devoptab / FSA) refuses that (EINVAL), so the gap is then written out in 1 MB pieces (slow, once:
// Halo's 770 MB of cache files at first boot)
bool host_extend(int fd, uint64_t size, uint64_t len)
{
    static const uint8_t z1 = 0;
    if (::lseek(fd, (off_t)(len - 1), SEEK_SET) >= 0 && ::write(fd, &z1, 1) == 1) return true;
    static std::vector<uint8_t> zeros(1 << 20);
    if (::lseek(fd, (off_t)size, SEEK_SET) < 0) return false;
    for (uint64_t at = size; at < len;) {
        const size_t n = (size_t)std::min<uint64_t>(zeros.size(), len - at);
        if (::write(fd, zeros.data(), n) != (ssize_t)n) return false;
        at += n;
    }
    return true;
}

bool host_set_length(Vfs &vfs, OpenFile &f, uint64_t len)
{
    struct stat s;
    if (vfs.fd(f) < 0 || ::fstat(f.fd, &s) != 0) return false;
    uint64_t size = (uint64_t)s.st_size;
    if (len == size) return true;
    if (len > size) return host_extend(f.fd, size, len);
    std::vector<uint8_t> keep((size_t)len);
    if (len && (::lseek(f.fd, 0, SEEK_SET) < 0 || ::read(f.fd, keep.data(), (size_t)len) != (ssize_t)len)) return false;
    ::close(f.fd);
    f.fd = open_truncated(f.host_path);
    if (f.fd < 0) return false;
    return !len || ::write(f.fd, keep.data(), (size_t)len) == (ssize_t)len;
}
uint32_t create_file(Call &k, uint32_t handle_out, uint32_t oa, uint32_t io, uint32_t disp, uint32_t opts)
{
    Machine &m = k.m;
    std::string nt = oa_path(m, oa), host;
    bool ro = false;
    if (!m.vfs.map(nt, host, ro)) {
        m.logf("[kernel] NtCreateFile %s: no such device", nt.c_str());
        iosb(m, io, STATUS_OBJECT_PATH_NOT_FOUND, 0);
        return STATUS_OBJECT_PATH_NOT_FOUND;
    }
    HostStat st = disc_stat(m.vfs, host, ro);
    if (st.dir && ro && !m.vfs.stat_ro(host).dir) m.logf("[io] %s: a 0-byte file on the disc, opened as an empty folder", nt.c_str());
    uint32_t info = FILE_OPENED;
    auto fail = [&](uint32_t s) {
        if (m.trace_io) m.logf("[io] open %s -> %s: status %08x", nt.c_str(), host.c_str(), s);
        iosb(m, io, s, 0);
        return s;
    };
    if (m.trace_io) m.logf("[io] open %s -> %s (exists %d dir %d size %llu) disposition %u options %#x", nt.c_str(), host.c_str(), st.exists, st.dir, (unsigned long long)st.size, disp, opts);
    if (st.exists) {
        if (disp == FILE_CREATE) return fail(STATUS_OBJECT_NAME_COLLISION);
        if (st.dir && (opts & FILE_NON_DIRECTORY_FILE)) return fail(STATUS_FILE_IS_A_DIRECTORY);
        if (!st.dir && (opts & FILE_DIRECTORY_FILE)) return fail(STATUS_NOT_A_DIRECTORY);
        if (disp == FILE_SUPERSEDE || disp == FILE_OVERWRITE || disp == FILE_OVERWRITE_IF) {
            if (ro) return fail(STATUS_MEDIA_WRITE_PROTECTED);
            if (st.dir) return fail(STATUS_FILE_IS_A_DIRECTORY);
            int fd = open_truncated(host);
            if (fd < 0) return fail(STATUS_ACCESS_DENIED);
            ::close(fd);
            info = disp == FILE_SUPERSEDE ? FILE_SUPERSEDED : FILE_OVERWRITTEN;
        }
    } else {
        if (disp == FILE_OPEN || disp == FILE_OVERWRITE) {
            return fail((ro ? m.vfs.stat_ro(parent_of(host)) : Vfs::stat(parent_of(host))).dir ? STATUS_OBJECT_NAME_NOT_FOUND : STATUS_OBJECT_PATH_NOT_FOUND);
        }
        if (!Vfs::stat(parent_of(host)).dir) return fail(STATUS_OBJECT_PATH_NOT_FOUND);
        if (ro) return fail(STATUS_MEDIA_WRITE_PROTECTED);
        if (opts & FILE_DIRECTORY_FILE) {
            if (::mkdir(host.c_str(), 0777) != 0) return fail(STATUS_ACCESS_DENIED);
        } else {
            int fd = ::open(host.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
            if (fd < 0) return fail(STATUS_ACCESS_DENIED);
            ::close(fd);
        }
        info = FILE_CREATED;
        st = Vfs::stat(host);
    }
    OpenFile f;
    f.nt_path = nt;
    while (f.nt_path.size() > 1 && f.nt_path.back() == '\\') f.nt_path.pop_back();
    f.host_path = host;
    f.dir = st.dir;
    f.read_only = ro;
    f.delete_on_close = (opts & FILE_DELETE_ON_CLOSE) != 0;
    f.sync_io = (opts & 0x30) != 0;  // FILE_SYNCHRONOUS_IO_ALERT / _NONALERT
    if (!f.dir) {
        if (m.vfs.fd(f) < 0) return fail(STATUS_ACCESS_DENIED);
    }
    uint32_t h = new_file_object(k, std::move(f));
    m.wr32(handle_out, h);
    if (m.trace_io) m.logf("[io] opened %s: handle %#x", nt.c_str(), h);
    iosb(m, io, STATUS_SUCCESS, info);
    return STATUS_SUCCESS;
}
K(NtCreateFile)
{
    // (FileHandle*, DesiredAccess, ObjectAttributes*, IoStatusBlock*, AllocationSize*, FileAttributes, ShareAccess,
    //  CreateDisposition, CreateOptions)
    return create_file(k, k.arg(0), k.arg(2), k.arg(3), k.arg(7), k.arg(8));
}
K(NtOpenFile)
{
    // (FileHandle*, DesiredAccess, ObjectAttributes*, IoStatusBlock*, ShareAccess, OpenOptions)
    return create_file(k, k.arg(0), k.arg(2), k.arg(3), FILE_OPEN, k.arg(5));
}
K(IoCreateFile)
{
    // NtCreateFile's arguments plus Options
    return create_file(k, k.arg(0), k.arg(2), k.arg(3), k.arg(7), k.arg(8));
}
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
static int raw_partition(const OpenFile *f);
// \Device\Harddisk0\Partition0, the raw start of the disk: a retail partition table ("****PARTINFO****", 14
// entries of {Name[16], Flags, LBAStart, LBASize, Reserved}), the rest zeros. Writes are kept in
// hdd0/part0.bin: XAPI keeps its cache-partition table here (which title owns X: Y: Z:) and formats a utility
// partition whenever the table names another title, so without it every boot erased Halo's 770 MB cache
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
// raw volume handles: an open of "\Device\Harddisk0\PartitionN" itself (the partition is a host folder)
static int raw_partition(const OpenFile *f)
{
    std::string p = lower(f->nt_path);
    const std::string pre = "\\device\\harddisk0\\partition";
    if (!f->dir || p.size() != pre.size() + 1 || p.compare(0, pre.size(), pre) || !isdigit((unsigned char)p.back())) return -1;
    return p.back() - '0';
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
// times, sizes and attributes of a host path, written as FILE_NETWORK_OPEN_INFORMATION (56 bytes)
void write_net_open(Machine &m, uint32_t p, const HostStat &st, bool ro)
{
    uint64_t t = nt_time(st.mtime);
    for (int i = 0; i < 4; i++) m.wr64(p + 8 * i, t);
    m.wr64(p + 32, (st.size + 4095) & ~4095ull);
    m.wr64(p + 40, st.size);
    m.wr32(p + 48, (st.dir ? ATTR_DIRECTORY : ATTR_NORMAL) | (ro ? ATTR_READONLY : 0));
    m.wr32(p + 52, 0);
}
K(NtQueryInformationFile)
{
    // (FileHandle, IoStatusBlock*, FileInformation, Length, FileInformationClass)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    Machine &m = k.m;
    uint32_t p = k.arg(2), len = k.arg(3), cls = k.arg(4);
    HostStat st = file_stat(k.m.vfs, *f);
    uint32_t need;
    switch (cls) {
    case 4: need = 40; break;   // FileBasicInformation
    case 5: need = 24; break;   // FileStandardInformation
    case 6: need = 8; break;    // FileInternalInformation
    case 7: need = 4; break;    // FileEaInformation
    case 14: need = 8; break;   // FilePositionInformation
    case 16: need = 4; break;   // FileModeInformation
    case 17: need = 4; break;   // FileAlignmentInformation
    case 34: need = 56; break;  // FileNetworkOpenInformation
    default:
        m.logf("[kernel] NtQueryInformationFile class %u not implemented", cls);
        iosb(m, k.arg(1), STATUS_INVALID_INFO_CLASS, 0);
        return STATUS_INVALID_INFO_CLASS;
    }
    if (len < need) { iosb(m, k.arg(1), STATUS_INFO_LENGTH_MISMATCH, 0); return STATUS_INFO_LENGTH_MISMATCH; }
    m.zero(p, need);
    switch (cls) {
    case 4: {
        uint64_t t = nt_time(st.mtime);
        for (int i = 0; i < 4; i++) m.wr64(p + 8 * i, t);
        m.wr32(p + 32, (st.dir ? ATTR_DIRECTORY : ATTR_NORMAL) | (f->read_only ? ATTR_READONLY : 0));
        break;
    }
    case 5:
        m.wr64(p, (st.size + 4095) & ~4095ull);
        m.wr64(p + 8, st.size);
        m.wr32(p + 16, 1);
        m.wr8(p + 20, f->delete_on_close);
        m.wr8(p + 21, st.dir);
        break;
    case 6: m.wr64(p, std::hash<std::string>()(lower(f->host_path))); break;
    case 14: m.wr64(p, f->pos); break;
    case 16: m.wr32(p, 0x20); break;  // FILE_SYNCHRONOUS_IO_NONALERT
    case 34: write_net_open(m, p, st, f->read_only); break;
    default: break;
    }
    iosb(m, k.arg(1), STATUS_SUCCESS, need);
    return STATUS_SUCCESS;
}
K(NtSetInformationFile)
{
    // (FileHandle, IoStatusBlock*, FileInformation, Length, FileInformationClass)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    Machine &m = k.m;
    uint32_t p = k.arg(2), cls = k.arg(4), st = STATUS_SUCCESS;
    switch (cls) {
    case 4: break;  // FileBasicInformation: times / attributes are not kept
    case 14: f->pos = m.rd64(p); break;
    case 19:        // FileAllocationInformation: shrinking below the end of file truncates
    case 20: {      // FileEndOfFileInformation
        if (f->read_only || m.vfs.fd(*f) < 0) { st = STATUS_ACCESS_DENIED; break; }
        uint64_t v = m.rd64(p);
        struct stat s;
        if (cls == 19 && ::fstat(f->fd, &s) == 0 && v >= (uint64_t)s.st_size) break;
        if (!host_set_length(m.vfs, *f, v)) {
            m.logf("[kernel] setting the length of %s to %llu failed (errno %d)", f->host_path.c_str(), (unsigned long long)v, errno);
            st = STATUS_ACCESS_DENIED;
        }
        break;
    }
    case 13: {  // FileDispositionInformation
        if (f->read_only) { st = STATUS_CANNOT_DELETE; break; }
        bool del = m.rd8(p) != 0;
        if (del && f->dir) {
            std::vector<std::string> names;
            Vfs::list(f->host_path, names);
            if (!names.empty()) { st = STATUS_DIRECTORY_NOT_EMPTY; break; }
        }
        f->delete_on_close = del;
        break;
    }
    case 10: {  // FileRenameInformation {ReplaceIfExists, RootDirectory, FileName ANSI_STRING}
        uint32_t root = m.rd32(p + 4);
        std::string name = ansi(m, p + 8), nt;
        if (root == OB_DOS_DEVICES) nt = "\\??\\" + name;
        else if (root) { OpenFile *d = file_of(m, root); nt = (d ? d->nt_path : "\\?") + "\\" + name; }
        else if (!name.empty() && name[0] == '\\') nt = name;
        else nt = f->nt_path.substr(0, f->nt_path.rfind('\\')) + "\\" + name;  // same directory
        nt = follow_links(m, nt);
        std::string host;
        bool ro;
        if (!m.vfs.map(nt, host, ro) || ro || f->read_only) { st = STATUS_ACCESS_DENIED; break; }
        if (Vfs::stat(host).exists && !m.rd8(p)) { st = STATUS_OBJECT_NAME_COLLISION; break; }
        if (::rename(f->host_path.c_str(), host.c_str()) != 0) {
            // the Wii U's FSA refuses to rename an open file: close, rename, reopen
            m.vfs.release(*f);
            bool ok = ::rename(f->host_path.c_str(), host.c_str()) == 0;
            if (!ok) { st = STATUS_ACCESS_DENIED; break; }
        }
        f->host_path = host;
        f->nt_path = nt;
        break;
    }
    default:
        m.logf("[kernel] NtSetInformationFile class %u not implemented", cls);
        st = STATUS_INVALID_INFO_CLASS;
    }
    iosb(m, k.arg(1), st, 0);
    return st;
}
K(NtQueryDirectoryFile)
{
    // (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock*, FileInformation, Length, FileInformationClass,
    //  FileMask* ANSI_STRING, RestartScan)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    Machine &m = k.m;
    uint32_t io = k.arg(4), p = k.arg(5), len = k.arg(6), cls = k.arg(7);
    if (!f->dir) { iosb(m, io, STATUS_INVALID_PARAMETER, 0); return STATUS_INVALID_PARAMETER; }
    bool first = !f->mask_set;
    if (first) {  // the mask of the first call stays for the whole enumeration
        std::string mk = k.arg(8) ? ansi(m, k.arg(8)) : std::string();
        f->mask = mk.empty() ? "*" : mk;
        f->mask_set = true;
    }
    if (first || (k.arg(9) & 0xFF)) {
        std::vector<std::string> names;
        if (f->read_only) m.vfs.list_ro(f->host_path, names);
        else Vfs::list(f->host_path, names);
        f->entries.clear();
        for (auto &n : names)
            if (wildcard_match(f->mask.c_str(), n.c_str())) f->entries.push_back(n);
        f->next = 0;
    }
    uint32_t name_at;
    switch (cls) {
    case 1: name_at = 64; break;  // FileDirectoryInformation
    case 2: name_at = 68; break;  // FileFullDirectoryInformation (+ EaSize)
    case 12: name_at = 12; break;  // FileNamesInformation {Next, FileIndex, FileNameLength, FileName}
    default:
        m.logf("[kernel] NtQueryDirectoryFile class %u not implemented", cls);
        iosb(m, io, STATUS_INVALID_INFO_CLASS, 0);
        return STATUS_INVALID_INFO_CLASS;
    }
    if (f->next >= f->entries.size()) {
        uint32_t s = f->entries.empty() && first ? STATUS_NO_SUCH_FILE : STATUS_NO_MORE_FILES;
        iosb(m, io, s, 0);
        return s;
    }
    if (len < name_at) { iosb(m, io, STATUS_BUFFER_TOO_SMALL, 0); return STATUS_BUFFER_TOO_SMALL; }
    const std::string &n = f->entries[f->next];
    HostStat st = disc_stat(m.vfs, f->host_path + "/" + n, f->read_only);
    m.zero(p, name_at);
    m.wr32(p + 4, (uint32_t)f->next);
    if (cls == 12) m.wr32(p + 8, (uint32_t)n.size());
    else {
        write_net_open(m, p + 8, st, f->read_only);  // times, sizes and attributes share this layout at +8
        m.wr32(p + 56, (st.dir ? ATTR_DIRECTORY : ATTR_NORMAL) | (f->read_only ? ATTR_READONLY : 0));
        m.wr32(p + 60, (uint32_t)n.size());
    }
    uint32_t room = len - name_at, cnt = (uint32_t)n.size() < room ? (uint32_t)n.size() : room;
    guest_write(m, p + name_at, (const uint8_t *)n.data(), cnt);
    f->next++;
    uint32_t s = cnt < n.size() ? STATUS_BUFFER_OVERFLOW : STATUS_SUCCESS;
    iosb(m, io, s, name_at + cnt);
    if (k.arg(1)) set_signal(m, m.handle_object(k.arg(1)), 1);
    return s;
}
K(NtQueryFullAttributesFile)
{
    // (ObjectAttributes*, FILE_NETWORK_OPEN_INFORMATION*)
    std::string nt = oa_path(k.m, k.arg(0)), host;
    bool ro;
    if (!k.m.vfs.map(nt, host, ro)) return STATUS_OBJECT_PATH_NOT_FOUND;
    HostStat st = disc_stat(k.m.vfs, host, ro);
    if (k.m.trace_io) k.m.logf("[io] attr %s exists %d vblank %llu", nt.c_str(), st.exists, (unsigned long long)k.m.vblanks);
    if (!st.exists) return (ro ? k.m.vfs.stat_ro(parent_of(host)) : Vfs::stat(parent_of(host))).dir ? STATUS_OBJECT_NAME_NOT_FOUND : STATUS_OBJECT_PATH_NOT_FOUND;
    write_net_open(k.m, k.arg(1), st, ro);
    return STATUS_SUCCESS;
}
K(NtDeleteFile)
{
    std::string nt = oa_path(k.m, k.arg(0)), host;
    bool ro;
    if (!k.m.vfs.map(nt, host, ro)) return STATUS_OBJECT_PATH_NOT_FOUND;
    HostStat st = Vfs::stat(host);
    if (!st.exists) return STATUS_OBJECT_NAME_NOT_FOUND;
    if (ro) return STATUS_CANNOT_DELETE;
    if (st.dir) return ::rmdir(host.c_str()) == 0 ? STATUS_SUCCESS : STATUS_DIRECTORY_NOT_EMPTY;
    return ::unlink(host.c_str()) == 0 ? STATUS_SUCCESS : STATUS_ACCESS_DENIED;
}
K(NtQueryVolumeInformationFile)
{
    // (FileHandle, IoStatusBlock*, FsInformation, Length, FsInformationClass)
    OpenFile *f = file_of(k.m, k.arg(0));
    if (!f) return STATUS_INVALID_HANDLE;
    Machine &m = k.m;
    uint32_t p = k.arg(2), len = k.arg(3), cls = k.arg(4), need;
    // FATX: 16 KB clusters of 32 sectors; report a 4 GB partition with 2 GB free (the DVD: full)
    uint64_t total = (4ull << 30) / 16384, avail = f->read_only ? 0 : (2ull << 30) / 16384;
    const char *fs = f->read_only ? "CDFS" : "FATX";
    switch (cls) {
    case 1: need = 18; break;  // FileFsVolumeInformation
    case 3: need = 24; break;  // FileFsSizeInformation
    case 4: need = 8; break;   // FileFsDeviceInformation
    case 5: need = 16; break;  // FileFsAttributeInformation (+ name)
    case 7: need = 32; break;  // FileFsFullSizeInformation
    default:
        m.logf("[kernel] NtQueryVolumeInformationFile class %u not implemented", cls);
        iosb(m, k.arg(1), STATUS_INVALID_INFO_CLASS, 0);
        return STATUS_INVALID_INFO_CLASS;
    }
    if (len < need) { iosb(m, k.arg(1), STATUS_INFO_LENGTH_MISMATCH, 0); return STATUS_INFO_LENGTH_MISMATCH; }
    m.zero(p, need);
    switch (cls) {
    case 1: m.wr32(p + 8, 0x12345678); break;
    case 3: m.wr64(p, total); m.wr64(p + 8, avail); m.wr32(p + 16, 32); m.wr32(p + 20, 512); break;
    case 4: m.wr32(p, f->read_only ? 3 : 8); break;  // FILE_DEVICE_CD_ROM_FILE_SYSTEM / DISK_FILE_SYSTEM
    case 5:
        m.wr32(p, 2);
        m.wr32(p + 4, 42);
        m.wr32(p + 8, 4);
        for (int i = 0; i < 4; i++) m.wr8(p + 12 + i, (uint8_t)fs[i]);
        break;
    case 7:
        m.wr64(p, total); m.wr64(p + 8, avail); m.wr64(p + 16, avail); m.wr32(p + 24, 32); m.wr32(p + 28, 512);
        break;
    default: break;
    }
    iosb(m, k.arg(1), STATUS_SUCCESS, need);
    return STATUS_SUCCESS;
}
K(NtDeviceIoControlFile)
{
    // (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock*, IoControlCode, InputBuffer, InputLength,
    //  OutputBuffer, OutputLength)
    OpenFile *f = file_of(k.m, k.arg(0));
    int part = f ? raw_partition(f) : -1;
    uint32_t out = k.arg(8), outlen = k.arg(9);
    // retail 8 GB disk layout: offset and length of partitions 1 (E:) .. 5 (Z:)
    static const uint64_t layout[6][2] = {{0, 0x1DD156000ull}, {0xABE80000ull, 0x1312D6000ull}, {0x8CA80000ull, 0x1F400000ull},
                                          {0x80000ull, 0x2EE00000ull}, {0x2EE80000ull, 0x2EE00000ull}, {0x5DC80000ull, 0x2EE00000ull}};
    if (part >= 0 && part <= 5 && k.arg(5) == 0x70000 && outlen >= 24) {  // IOCTL_DISK_GET_DRIVE_GEOMETRY
        k.m.wr64(out, layout[0][1] / 512);  // Cylinders
        k.m.wr32(out + 8, 12);              // FixedMedia
        k.m.wr32(out + 12, 1);              // TracksPerCylinder
        k.m.wr32(out + 16, 1);              // SectorsPerTrack
        k.m.wr32(out + 20, 512);            // BytesPerSector
        iosb(k.m, k.arg(4), STATUS_SUCCESS, 24);
        return STATUS_SUCCESS;
    }
    if (part >= 0 && part <= 5 && k.arg(5) == 0x74004 && outlen >= 28) {  // IOCTL_DISK_GET_PARTITION_INFO
        k.m.wr64(out, layout[part][0]);
        k.m.wr64(out + 8, layout[part][1]);
        k.m.wr32(out + 16, 0);              // HiddenSectors
        k.m.wr32(out + 20, (uint32_t)part); // PartitionNumber
        k.m.wr8(out + 24, 0);               // PartitionType
        k.m.wr8(out + 25, 0);
        k.m.wr8(out + 26, 1);               // RecognizedPartition
        k.m.wr8(out + 27, 0);
        iosb(k.m, k.arg(4), STATUS_SUCCESS, 28);
        return STATUS_SUCCESS;
    }
    if (k.arg(5) == 0x4D014 && k.arg(6)) {  // IOCTL_SCSI_PASS_THROUGH_DIRECT (the DVD drive)
        // SCSI_PASS_THROUGH_DIRECT: DataTransferLength 12, DataBuffer 20, Cdb 28. XAPI's media check reads the Xbox
        // DVD authentication mode page (MODE SENSE(10), page 0x3E): a mode header (8 bytes), then PartitionArea 10,
        // CDFValid 11, Authentication 12. Answer as an authenticated game disc (as Cxbx-Reloaded does).
        uint32_t spt = k.arg(6), buf = k.m.rd32(spt + 20), len = k.m.rd32(spt + 12);
        uint8_t op = k.m.rd8(spt + 28), page = k.m.rd8(spt + 30) & 0x3F;
        if (buf && len >= 13) {
            if (op == 0x5A && page == 0x3E) {
                k.m.wr8(buf + 10, 1);
                k.m.wr8(buf + 11, 1);
                k.m.wr8(buf + 12, 1);
            } else {
                k.m.logf("[kernel] SCSI pass-through op %#x page %#x (%u bytes): answered with zeros", op, page, len);
            }
        }
        k.m.wr8(spt + 2, 0);  // ScsiStatus: good
        iosb(k.m, k.arg(4), STATUS_SUCCESS, 0);
        return STATUS_SUCCESS;
    }
    k.m.logf("[kernel] NtDeviceIoControlFile code %#x: not supported", k.arg(5));
    iosb(k.m, k.arg(4), STATUS_INVALID_DEVICE_REQUEST, 0);
    return STATUS_INVALID_DEVICE_REQUEST;
}
K(NtFsControlFile)
{
    // (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock*, FsControlCode, ...): lock / unlock / dismount volume
    // (FSCTL 6 / 7 / 8) succeed; the host file system has no cached volume state to flush or drop
    if (k.arg(5) == 0x90018 || k.arg(5) == 0x9001C || k.arg(5) == 0x90020) {
        iosb(k.m, k.arg(4), STATUS_SUCCESS, 0);
        return STATUS_SUCCESS;
    }
    k.m.logf("[kernel] NtFsControlFile code %#x: not supported", k.arg(5));
    iosb(k.m, k.arg(4), STATUS_INVALID_DEVICE_REQUEST, 0);
    return STATUS_INVALID_DEVICE_REQUEST;
}
// object directories: only \?? (the drive letters) can be listed
K(NtOpenDirectoryObject)
{
    // (DirectoryHandle*, ObjectAttributes*)
    uint32_t oa = k.arg(1), root = k.m.rd32(oa);
    std::string name = lower(ansi(k.m, k.m.rd32(oa + 4)));
    if (!(root == OB_DOS_DEVICES && name.empty()) && name != "\\??") {
        k.m.logf("[kernel] NtOpenDirectoryObject %s: only \\?? is supported", name.c_str());
        return STATUS_OBJECT_NAME_NOT_FOUND;
    }
    uint32_t obj = k.m.pool_alloc(16);
    k.m.wr32(obj, ODIR_MAGIC);
    k.m.wr32(k.arg(0), k.m.handle_new(obj));
    return STATUS_SUCCESS;
}
K(NtQueryDirectoryObject)
{
    // (DirectoryHandle, Buffer, Length, RestartScan, Context*, ReturnLength*)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj || k.m.rd32(obj) != ODIR_MAGIC) return STATUS_INVALID_HANDLE;
    std::vector<std::string> names;
    for (auto &kv : k.m.symlinks)
        if (kv.first.compare(0, 4, "\\??\\") == 0) names.push_back(kv.first.substr(4));
    uint32_t idx = (k.arg(3) & 0xFF) ? 0 : k.m.rd32(k.arg(4));
    if (idx >= names.size()) return STATUS_NO_MORE_ENTRIES;
    std::string n = names[idx];
    for (char &c : n) c = (char)toupper((unsigned char)c);
    uint32_t need = 12 + (uint32_t)n.size(), p = k.arg(1);
    k.m.wr32(k.arg(4), idx + 1);
    if (k.arg(5)) k.m.wr32(k.arg(5), need);
    if (k.arg(2) < need) return STATUS_BUFFER_TOO_SMALL;
    k.m.wr16(p, (uint16_t)n.size());
    k.m.wr16(p + 2, (uint16_t)n.size());
    k.m.wr32(p + 4, p + 12);
    k.m.wr32(p + 8, 0);
    guest_write(k.m, p + 12, (const uint8_t *)n.data(), (uint32_t)n.size());
    return STATUS_SUCCESS;
}

// SMBus (HalReadSMBusValue / HalWriteSMBusValue): the system management controller (PIC, 0x20), the ADM1032
// temperature sensor (0x98) and the video encoder (Conexant, 0x8A). Register map after xemu's smbus_xbox_smc.c.

}  // namespace kern
}  // namespace olive

namespace olive {
// a guest path as the guest passes it to CreateFile ("d:\bink\intro.bik", or an NT path) -> host path ("" if no device)
std::string Machine::host_path_of(const std::string &guest)
{
    std::string p = guest.size() >= 2 && guest[1] == ':' ? "\\??\\" + guest : guest;
    std::string host;
    bool ro = false;
    return vfs.map(kern::follow_links(*this, p), host, ro) ? host : std::string();
}
}  // namespace olive

namespace olive {
// asynchronous disc reads (marker asyncread): the guest-visible end of a read, at its due time or when the guest
// touches the file again (the reads of a file complete in order)
void Machine::io_complete(uint64_t upto, uint32_t file_id)
{
    using namespace kern;
    for (size_t i = 0; i < pending_reads.size();) {
        if (pending_reads[i].due > upto && pending_reads[i].file_id != file_id) { i++; continue; }
        PendingRead p = std::move(pending_reads[i]);
        pending_reads.erase(pending_reads.begin() + (ptrdiff_t)i);
        HostRead &j = *p.job;
        if (!j.done.load(std::memory_order_acquire)) {  // the worker is still reading: this thread waits
            uint64_t (*const clk)() = prof::on(gpu.prof_clock);
            const uint64_t t0 = clk ? clk() : 0;
            while (!j.done.load(std::memory_order_acquire))
                if (io_wait) io_wait();
            if (clk) io_wait_ticks += clk() - t0;
            io_waits++;
        }
        const uint32_t got = j.got > 0 ? (uint32_t)j.got : 0;
        auto it = vfs.files.find(p.file_id);
        uint32_t n = 0;
        if (p.ra) {  // the read-ahead window, then the request from it
            if (it != vfs.files.end()) {
                OpenFile &f = it->second;
                f.ra = std::move(j.data);
                f.ra_pos = p.pos, f.ra_len = got;
            }
            n = std::min(p.len, got);
            if (n) {
                const std::vector<uint8_t> &src = it != vfs.files.end() ? it->second.ra : j.data;
                guest_write(*this, p.buf, src.data(), n);
            }
        } else {
            n = std::min(p.len, got);
            if (n) guest_write(*this, p.buf, j.data.data(), n);
        }
        file_read_bytes += n;
        if (it != vfs.files.end()) it->second.pos = p.pos + n;
        const uint32_t st = (n == 0 && p.len) ? STATUS_END_OF_FILE : STATUS_SUCCESS;
        iosb(*this, p.iosb, st, n);
        if (p.event) set_signal(*this, p.event, 1);
        set_signal(*this, p.obj, 1);
        if (p.apc && p.t && !p.t->terminated) p.t->user_apcs.push_back({p.apc, p.apc_ctx, p.iosb});
        if (p.sync && p.t && p.t->wait == Thread::Wait::Delay) p.t->wait_done = true, p.t->wait_status = st;
        if (trace_io) logf("[io] read done %u bytes (status %08x) vblank %llu", n, st, (unsigned long long)vblanks);
    }
}
}  // namespace olive
