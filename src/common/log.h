// olive's library logging: a channel and a level per line, one sink set by the frontend. The default
// sink writes the line to stderr unchanged (host tools); frontends may route it elsewhere (the Wii U app: UDP).
// Machine::logf stays the per-machine hook for lines the frontends always show ([xbe], [kernel] summaries).
// OLIVE_RELEASE=1 (the release build, README "Release builds") turns log() / logv() and Machine::logf into no-ops.
#pragma once
#include <cstdarg>

#ifndef OLIVE_RELEASE
#define OLIVE_RELEASE 0
#endif

namespace olive {
enum class LogCh : unsigned char { CPU, JIT, KERNEL, GPU, APU, FRONTEND, BENCH, COUNT };
enum class LogLv : unsigned char { TRACE, INFO, WARN, ERROR };
using LogSink = void (*)(LogCh, LogLv, const char *line);  // line ends with '\n' when the caller wrote one

void log_set_sink(LogSink sink);           // nullptr: the default (stderr)
void log_set_level(LogCh ch, LogLv min);   // lines below min are dropped (default: all pass)
bool log_on(LogCh ch, LogLv lv);
#if OLIVE_RELEASE  // release builds (CMake OLIVE_RELEASE): no log lines; arguments are still evaluated, formats dropped
inline void logv(LogCh, LogLv, const char *, va_list) {}
template <class... A> inline void log(LogCh, LogLv, const char *, A &&...) {}
#else
void logv(LogCh ch, LogLv lv, const char *fmt, va_list ap);
void log(LogCh ch, LogLv lv, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
#endif
}  // namespace olive
