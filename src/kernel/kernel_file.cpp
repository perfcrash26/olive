// Kernel HLE: file objects (host/fs/vfs.h maps devices to host folders): guest paths through the symbolic links,
// NtCreateFile / NtOpenFile / IoCreateFile, closing, host file lengths. Reads and writes: kernel_file_io.cpp;
// information, directories, volumes and device controls: kernel_file_info.cpp
#include "kernel/kernel_internal.h"

namespace olive {
namespace kern {

void iosb(Machine &m, uint32_t p, uint32_t status, uint32_t info)
{
    if (!p) return;
    m.wr32(p, status);
    m.wr32(p + 4, info);
}
// a read-only (disc) path: a 0-byte file without an extension is an empty folder. Some disc extractors write a
// disc's empty folders as 0-byte files (a game's sound folder: DirectMusic's SetSearchDirectory failed there and the
// game ran without its sound-effects engine); a real disc file without extension or data is not plausible
HostStat disc_stat(const Vfs &v, const std::string &host, bool ro)
{
    HostStat st = ro ? v.stat_ro(host) : Vfs::stat(host);  // the disc's metadata is cached (Vfs::stat_ro)
    if (!ro || !st.exists || st.dir || st.size) return st;
    const size_t slash = host.find_last_of('/');
    if (host.find('.', slash == std::string::npos ? 0 : slash + 1) != std::string::npos) return st;
    st.dir = true;
    return st;
}
OpenFile *file_of(Machine &m, uint32_t handle)
{
    uint32_t obj = m.handle_object(handle);
    if (!obj || m.rd32(obj) != FILE_MAGIC) return nullptr;
    if (!m.pending_reads.empty()) io_complete(m, 0, m.rd32(obj + 8));  // a file with reads in flight: those complete first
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
    if (!m.pending_reads.empty()) io_complete(m, 0, id);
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
// a fresh host file at path (an existing one is deleted first: Cemu's FSA traps on O_TRUNC of an existing file)
int open_truncated(const std::string &path)
{
    ::unlink(path.c_str());
    return ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0666);
}

// grow an open host file to len with zeros. A write past the end of file makes the gap on most hosts; the Wii U's
// SD card (wut devoptab / FSA) refuses that (EINVAL), so the gap is then written out in 1 MB pieces (slow, once:
// a game's 770 MB of cache files at first boot)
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
// Set a file's length without truncating an existing file: Cemu's FSA SetFileLength traps (via ftruncate or opening
// an existing file with O_TRUNC). Shrinking deletes the file and writes the kept bytes into a new one; growing
// writes zeros up to the new end.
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

// a guest path as the guest passes it to CreateFile ("d:\bink\intro.bik", or an NT path) -> host path ("" if no device)
std::string host_path_of(Machine &m, const std::string &guest)
{
    std::string p = guest.size() >= 2 && guest[1] == ':' ? "\\??\\" + guest : guest;
    std::string host;
    bool ro = false;
    return m.vfs.map(follow_links(m, p), host, ro) ? host : std::string();
}

}  // namespace kern
}  // namespace olive
