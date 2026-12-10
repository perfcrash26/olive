// Kernel HLE: file information and directories: NtQueryInformationFile / NtSetInformationFile, directory listings,
// attributes, deletes, volume information, device and file-system controls, and the object directory \??
#include "kernel/kernel_internal.h"

namespace olive {
namespace kern {

// an open file: fstat, because a path stat can report a stale size while the file is open (Cemu)
static HostStat file_stat(const Vfs &v, const OpenFile &f)
{
    HostStat st = disc_stat(v, f.host_path, f.read_only);
    struct stat s;
    if (!f.read_only && f.fd >= 0 && ::fstat(f.fd, &s) == 0) st.size = (uint64_t)s.st_size;
    return st;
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

}  // namespace kern
}  // namespace olive
