// Game loading: the game folder (fsroot.txt, run key game=, or the game selection screen), the XBE, and the save state
// for marker loadstate
#include "app/app.h"
#include "app/game_select.h"
#include "bench/run_end.h"

// a folder name from a file or run key: one path element, no ".."
static bool plain_name(const std::string &s) { return !s.empty() && s.find('/') == std::string::npos && s.find("..") == std::string::npos; }

// the game's files under sd:/wiiu/olive/<folder>: cdrom0/ = D:, hdd0/pN/ = partitions, its state.xst, save states and
// the shader cache
static void use_folder(olive::Machine &m, const std::string &folder, std::string &state_path)
{
    m.vfs.root = "/vol/external01/wiiu/olive/" + folder;
    state_path = m.vfs.root + "/state.xst";
    g_save_dir = m.vfs.root;
}

bool load_game(olive::Machine &m, bool &state_loaded)
{
    state_loaded = false;
    m.vfs.root = "/vol/external01/wiiu/olive/fs";
    // the save state for marker loadstate: sd:/wiiu/olive/state.xst, or the game folder's state.xst
    std::string state_path = "/vol/external01/wiiu/olive/state.xst";
    {  // content file fsroot.txt: this title's folder under sd:/wiiu/olive/ instead of fs (one folder per game)
        std::vector<uint8_t> fr;
        if (olive::read_file("/vol/content/fsroot.txt", fr) && !fr.empty()) {
            std::string name((const char *)fr.data(), fr.size());
            while (!name.empty() && (name.back() == '\n' || name.back() == '\r' || name.back() == ' ')) name.pop_back();
            if (plain_name(name)) use_folder(m, name, state_path);
        }
        // battery key game=<folder>: this run's game from sd:/wiiu/olive/<folder>/ (cdrom0/default.xbe), so one kit
        // can cover several games
        auto g = g_run_keys.find("game");
        if (g != g_run_keys.end() && plain_name(g->second)) use_folder(m, g->second, state_path);
        WHBLogPrintf("[olive] game files: %s", m.vfs.root.c_str());
    }
    {  // battery key state=<file>: another save state in the same folder (e.g. a hotkey capture save-<vblank>.xst)
        auto it = g_run_keys.find("state");
        if (it != g_run_keys.end() && plain_name(it->second)) state_path = g_save_dir + "/" + it->second;
    }
    // state=boot: this run boots the game (no save state) in a kit whose runs load one
    const auto st = g_run_keys.find("state");
    const bool boot = olive::runend::boot_run(st == g_run_keys.end() ? nullptr : &st->second);
    std::vector<uint8_t> d;
    std::string err;
    if (marker("xberemap")) m.xbe_remap_force = 1;  // test: the XBE image on other pages for any title
    // a play build without a bundled game: choose one of the game folders on the SD card
    std::string xbe_path = "/vol/content/default.xbe";
    if (g_run_keys.count("game")) xbe_path = m.vfs.root + "/cdrom0/default.xbe";  // the run's own game
    if (!olive::Vfs::stat(xbe_path.c_str()).exists) {
        std::string folder, title;
        if (game_select(folder, title)) {
            use_folder(m, folder, state_path);
            xbe_path = m.vfs.root + "/cdrom0/default.xbe";
            // the game folder's markers.txt: per-game settings (one marker per line, e.g. spinskip)
            config_add_markers_file(m.vfs.root + "/markers.txt");
            WHBLogPrintf("[olive] game chosen: %s (%s), %zu markers", title.c_str(), m.vfs.root.c_str(), g_run_markers.size());
        }
    }
    const bool loaded = olive::read_file(xbe_path, d) && m.load_xbe(d.data(), d.size(), err);
    // content marker "loadstate": start from state_path (a save state, e.g. made on the PC with olive_run --save-at)
    if (loaded && marker("loadstate") && !boot) {
        state_loaded = m.load_state(state_path.c_str(), err);
        if (state_loaded) WHBLogPrintf("[olive] state loaded: %s, vblank %llu", state_path.c_str(), (unsigned long long)m.vblanks);
        else WHBLogPrintf("[olive] load state %s: %s", state_path.c_str(), err.c_str());
    }
    if (!loaded) WHBLogPrintf("[olive] load failed: %s", d.empty() ? "no /vol/content/default.xbe" : err.c_str());
    return loaded;
}
