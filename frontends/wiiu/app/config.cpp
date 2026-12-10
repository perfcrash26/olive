// Content markers and run keys (app/config.h)
#include "app/config.h"
#include "host/fs/vfs.h"
#include "test/gate.h"  // olive::read_file
#include <stdio.h>

std::vector<std::string> g_run_markers;
std::map<std::string, std::string> g_run_keys;

bool marker(const char *name)
{
    for (const std::string &s : g_run_markers)
        if (s == name) return true;
    char path[96];
    snprintf(path, sizeof path, "/vol/content/%s", name);
    return olive::Vfs::stat(path).exists;
}

std::string config_add_run(const std::string &r)
{
    std::string name;
    size_t p = 0;
    while (p < r.size()) {
        size_t q = r.find(' ', p);
        if (q == std::string::npos) q = r.size();
        if (q > p) {
            const std::string w = r.substr(p, q - p);
            const size_t eq = w.find('=');
            if (name.empty()) name = w;
            else if (eq != std::string::npos) g_run_keys[w.substr(0, eq)] = w.substr(eq + 1);
            else g_run_markers.push_back(w);
        }
        p = q + 1;
    }
    return name;
}

bool config_add_markers_file(const std::string &path)
{
    std::vector<uint8_t> mk;
    if (!olive::read_file(path, mk)) return false;
    std::string s((const char *)mk.data(), mk.size()), cur;
    for (char ch : s + "\n") {
        if (ch == '\n' || ch == '\r' || ch == ' ') {
            if (!cur.empty()) g_run_markers.push_back(cur), cur.clear();
        } else cur += ch;
    }
    return true;
}
