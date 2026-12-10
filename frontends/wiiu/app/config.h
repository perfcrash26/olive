// The app's configuration: content markers and run keys (every name is listed in src/common/settings.inc).
// A marker is on when a file of that name is in /vol/content, when it is a word of this launch's battery run
// (bench/battery.cpp) or a line of the chosen game folder's markers.txt. A run key is a "key=value" word of the run.
#pragma once
#include <map>
#include <string>
#include <vector>

extern std::vector<std::string> g_run_markers;         // markers from the battery run and markers.txt
extern std::map<std::string, std::string> g_run_keys;  // run keys (presses=, reportat=, hash=, game=, ...)

bool marker(const char *name);
// the words of a battery run line: the first is the run's name (returned), "key=value" words are run keys, the rest
// markers
std::string config_add_run(const std::string &run);
// a markers.txt file: one marker per word (spaces or lines); false when the file cannot be read
bool config_add_markers_file(const std::string &path);
