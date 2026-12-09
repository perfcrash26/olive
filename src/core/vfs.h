// Guest file systems on host directories. NT device paths map onto folders under one root:
//   \Device\CdRom0                  -> <root>/cdrom0       (read-only)
//   \Device\Harddisk0\PartitionN    -> <root>/hdd0/pN      (N = 1..6; created on first use)
// Lookups are case-insensitive per path component (FATX and the DVD file system are), directory listings are
// sorted by lower-case name so results match across host file systems (Linux ext4, Wii U FAT).
#pragma once
#include <stdint.h>

#include <map>
#include <string>
#include <vector>

namespace olive {

struct HostStat {
    bool exists = false, dir = false;
    uint64_t size = 0;
    int64_t mtime = 0;  // seconds since 1970
};

struct OpenFile {
    std::string nt_path, host_path;
    int fd = -1;            // host descriptor, opened on demand (Vfs::fd); -1 while closed
    uint64_t last_use = 0;  // for closing the least recently used descriptor
    bool dir = false, read_only = false, delete_on_close = false;
    bool sync_io = true;  // opened for synchronous I/O (FILE_SYNCHRONOUS_IO_*; not in save states: true is safe)
    uint64_t pos = 0;
    // read-ahead for the disc's files (read-only): small reads served from one buffered window (each host read
    // is a trip through the Wii U's file system process)
    std::vector<uint8_t> ra;
    uint64_t ra_pos = 0;
    uint32_t ra_len = 0;
    // directory enumeration (NtQueryDirectoryFile)
    std::string mask;
    bool mask_set = false;
    std::vector<std::string> entries;
    size_t next = 0;
    uint32_t refs = 1;
};

class Vfs {
public:
    Vfs() = default;
    Vfs(const Vfs &) = delete;
    Vfs &operator=(const Vfs &) = delete;
    ~Vfs();  // closes the host descriptors of files the guest left open (a suite runs many machines in one process)
    std::string root;  // host folder holding cdrom0/ and hdd0/

    // NT path (after symbolic links) -> host path; false if no device matches
    bool map(const std::string &nt_path, std::string &host, bool &read_only) const;

    static HostStat stat(const std::string &p);
    // Read-only (disc) metadata cache (marker nodisccache: off). The disc never changes, so stat results and
    // directory listings under a read-only device are kept: each lookup on the Wii U's SD card is a trip through the
    // file system process (~1 ms), and games probe the same disc paths again and again (MvC2: Media\Sounds ~150 times
    // a load, its shaders at boot). The device folders are made once per Vfs (map() made them on every lookup).
    bool ro_cache = true;
    HostStat stat_ro(const std::string &p) const;                             // stat, cached when ro_cache
    bool list_ro(const std::string &dir, std::vector<std::string> &names) const;  // list, cached when ro_cache
    static bool list(const std::string &dir, std::vector<std::string> &names);  // sorted, without . and ..
    static bool mkdirs(const std::string &p);
    static bool remove_tree(const std::string &p);
    struct CopyStats {
        unsigned files = 0;
        uint64_t bytes = 0;
        std::string error;
    };
    static bool copy_tree(const std::string &from, const std::string &to, CopyStats *cs = nullptr);

    // open files by id (the guest file object holds the id)
    std::map<uint32_t, OpenFile> files;
    uint32_t next_id = 1;

    // Host descriptors are limited (the Wii U's FSA refuses opens past a small number), so at
    // most MAX_FDS stay open: the least recently used one is closed and reopened on its next use (positions are
    // kept in OpenFile::pos, so this is invisible to the guest).
    static constexpr unsigned MAX_FDS = 16;
    int fd(OpenFile &f);       // open (read-write unless read-only, else read-only) if closed; -1 on failure
    void release(OpenFile &f); // close the host descriptor (the file stays open for the guest)
    uint64_t use_clock = 0;

private:
    mutable std::map<std::string, HostStat> ro_stat_;
    mutable std::map<std::string, std::vector<std::string>> ro_list_;
    mutable std::map<std::string, bool> made_;  // device folders already made
};

// FATX-style wildcard match (case-insensitive, * and ?; "*.*" matches every name)
bool wildcard_match(const char *pat, const char *name);

}  // namespace olive
