// olive's library logging: a channel and a level per line, one sink set by the frontend. The default
// sink writes the line to stderr unchanged (host tools); frontends may route it elsewhere (the Wii U app: UDP).
// Machine::logf stays the per-machine hook for lines the frontends always show ([xbe], [kernel] summaries).
#pragma once
#include <cstdarg>

namespace olive {
enum class LogCh : unsigned char { CPU, JIT, KERNEL, GPU, APU, FRONTEND, BENCH, COUNT };
enum class LogLv : unsigned char { TRACE, INFO, WARN, ERROR };
using LogSink = void (*)(LogCh, LogLv, const char *line);  // line ends with '\n' when the caller wrote one

void log_set_sink(LogSink sink);           // nullptr: the default (stderr)
void log_set_level(LogCh ch, LogLv min);   // lines below min are dropped (default: all pass)
bool log_on(LogCh ch, LogLv lv);
void logv(LogCh ch, LogLv lv, const char *fmt, va_list ap);
void log(LogCh ch, LogLv lv, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
}  // namespace olive
