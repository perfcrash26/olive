// Guest file systems on host directories (host/fs/vfs.h): NT device paths -> host folders, the open-file table, stat
// and listing (cached for the read-only disc), folder trees
#include "host/fs/vfs.h"

#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>

namespace olive {

static std::string lower(std::string s)
{
    for (char &c : s) c = (char)tolower((unsigned char)c);
    return s;
}

int Vfs::fd(OpenFile &f)
{
    f.last_use = ++use_clock;
    if (f.fd >= 0 || f.dir) return f.fd;
    for (;;) {
        unsigned n = 0;
        OpenFile *lru = nullptr;
        for (auto &kv : files) {
            OpenFile &o = kv.second;
            if (o.fd < 0 || &o == &f) continue;
            n++;
            if (!lru || o.last_use < lru->last_use) lru = &o;
        }
        if (lru && n >= MAX_FDS) { release(*lru); continue; }
        f.fd = f.read_only ? -1 : ::open(f.host_path.c_str(), O_RDWR);
        if (f.fd < 0) f.fd = ::open(f.host_path.c_str(), O_RDONLY);
        if (f.fd >= 0 || !lru) return f.fd;
        release(*lru);  // the host may allow fewer than MAX_FDS: free one more and retry
    }
}

Vfs::~Vfs()
{
    for (auto &kv : files) release(kv.second);
}

void Vfs::release(OpenFile &f)
{
    if (f.fd >= 0) ::close(f.fd);
    f.fd = -1;
}

bool Vfs::map(const std::string &nt, std::string &host, bool &read_only) const
{
    std::string l = lower(nt);
    std::string dev, rest;
    auto starts = [&](const char *p) { return l.compare(0, strlen(p), p) == 0; };
    if (starts("\\device\\cdrom0")) {
        dev = "/cdrom0";
        rest = nt.substr(14);
        read_only = true;
    } else if (starts("\\device\\harddisk0\\partition") && l.size() > 27 && isdigit((unsigned char)l[27])) {
        dev = std::string("/hdd0/p") + l[27];
        rest = nt.substr(28);
        read_only = false;
    } else {
        return false;
    }
    if (!rest.empty() && rest[0] != '\\') return false;  // e.g. \Device\CdRom01
    {
        bool &made = made_[root + dev];  // once per device (a stat each lookup on the SD card otherwise)
        if (!made) mkdirs(root + dev), made = true;
    }
    // NT separators -> '/', drop empty and "." components, resolve ".."
    std::vector<std::string> parts;
    size_t i = 0;
    while (i < rest.size()) {
        size_t j = rest.find('\\', i);
        if (j == std::string::npos) j = rest.size();
        std::string c = rest.substr(i, j - i);
        // NT names never hold these; a component like "a/../.." would otherwise reach the host as a path outside the root
        if (c.find_first_of(std::string("/:\0", 3)) != std::string::npos) return false;
        if (c == "..") { if (!parts.empty()) parts.pop_back(); }
        else if (!c.empty() && c != ".") parts.push_back(c);
        i = j + 1;
    }
    std::string p = root + dev;
    for (auto &c : parts) {
        std::string next = p + "/" + c;
        if (!(read_only ? stat_ro(next) : stat(next)).exists) {  // case-insensitive component match
            std::vector<std::string> names;
            if (read_only ? list_ro(p, names) : list(p, names))
                for (auto &n : names)
                    if (!strcasecmp(n.c_str(), c.c_str())) { next = p + "/" + n; break; }
        }
        p = next;
    }
    host = p;
    return true;
}


HostStat Vfs::stat(const std::string &p)
{
    HostStat r;
    struct stat st;
    if (::stat(p.c_str(), &st) != 0) return r;
    r.exists = true;
    r.dir = S_ISDIR(st.st_mode);
    r.size = r.dir ? 0 : (uint64_t)st.st_size;
    r.mtime = (int64_t)st.st_mtime;
    return r;
}

HostStat Vfs::stat_ro(const std::string &p) const
{
    auto it = ro_stat_.find(p);
    if (it != ro_stat_.end()) return it->second;
    return ro_stat_[p] = stat(p);
}

bool Vfs::list_ro(const std::string &dir, std::vector<std::string> &names) const
{
    auto it = ro_list_.find(dir);
    if (it == ro_list_.end()) {
        if (!list(dir, names)) return false;  // a failed listing is not kept (not a folder: callers stat first)
        ro_list_[dir] = names;
        return true;
    }
    names = it->second;
    return true;
}

bool Vfs::list(const std::string &dir, std::vector<std::string> &names)
{
    names.clear();
    DIR *d = opendir(dir.c_str());
    if (!d) return false;
    while (struct dirent *e = readdir(d)) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        names.push_back(e->d_name);
    }
    closedir(d);
    std::sort(names.begin(), names.end(), [](const std::string &a, const std::string &b) {
        return strcasecmp(a.c_str(), b.c_str()) < 0;
    });
    return true;
}

bool Vfs::mkdirs(const std::string &p)
{
    if (p.empty()) return false;
    if (stat(p).dir) return true;
    size_t s = p.rfind('/');
    if (s != std::string::npos && s > 0) mkdirs(p.substr(0, s));
    return ::mkdir(p.c_str(), 0777) == 0 || stat(p).dir;
}

bool Vfs::remove_tree(const std::string &p)
{
    HostStat st = stat(p);
    if (!st.exists) return true;
    if (st.dir) {
        std::vector<std::string> names;
        list(p, names);
        for (auto &n : names) remove_tree(p + "/" + n);
        return ::rmdir(p.c_str()) == 0;
    }
    return ::unlink(p.c_str()) == 0;
}

bool Vfs::copy_tree(const std::string &from, const std::string &to, CopyStats *cs)
{
    HostStat st = stat(from);
    if (!st.exists) { if (cs) cs->error = "missing " + from; return false; }
    if (st.dir) {
        if (!mkdirs(to)) { if (cs) cs->error = "mkdir " + to; return false; }
        std::vector<std::string> names;
        list(from, names);
        bool ok = true;
        for (auto &n : names) ok &= copy_tree(from + "/" + n, to + "/" + n, cs);
        return ok;
    }
    int in = ::open(from.c_str(), O_RDONLY);
    if (in < 0) { if (cs) cs->error = "open " + from; return false; }
    int out = ::open(to.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (out < 0) { ::close(in); if (cs) cs->error = "create " + to; return false; }
    static char buf[65536];
    ssize_t n;
    uint64_t total = 0;
    bool ok = true;
    while ((n = ::read(in, buf, sizeof buf)) > 0) {
        if (::write(out, buf, (size_t)n) != n) { ok = false; break; }
        total += (uint64_t)n;
    }
    ::close(in);
    ::close(out);
    ok = ok && n >= 0 && total == st.size;
    if (cs) {
        cs->files++;
        cs->bytes += total;
        if (!ok) cs->error = "copy " + from + " (" + std::to_string(total) + " of " + std::to_string(st.size) + " bytes)";
    }
    return ok;
}

bool wildcard_match(const char *p, const char *n)
{
    if (!strcmp(p, "*.*") || !strcmp(p, "*")) return true;
    // iterative glob with backtracking on the last '*'
    const char *star = nullptr, *ss = nullptr;
    while (*n) {
        if (*p == '?' || tolower((unsigned char)*p) == tolower((unsigned char)*n)) { p++; n++; }
        else if (*p == '*') { star = p++; ss = n; }
        else if (star) { p = star + 1; n = ++ss; }
        else return false;
    }
    while (*p == '*') p++;
    return !*p;
}

}  // namespace olive
