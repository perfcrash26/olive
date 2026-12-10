// olive's library logging (common/log.h): the sink a frontend sets, stderr by default
#include "common/log.h"
#include <cstdio>

namespace olive {
static LogSink g_sink;
static LogLv g_min[(unsigned)LogCh::COUNT];  // all TRACE: everything passes

void log_set_sink(LogSink sink) { g_sink = sink; }
void log_set_level(LogCh ch, LogLv min) { g_min[(unsigned)ch] = min; }
bool log_on(LogCh ch, LogLv lv) { return lv >= g_min[(unsigned)ch]; }

#if !OLIVE_RELEASE  // release builds: log() / logv() are no-ops in common/log.h
void logv(LogCh ch, LogLv lv, const char *fmt, va_list ap)
{
    if (!log_on(ch, lv)) return;
    if (!g_sink) { vfprintf(stderr, fmt, ap); return; }
    char buf[1024];
    vsnprintf(buf, sizeof buf, fmt, ap);
    g_sink(ch, lv, buf);
}

void log(LogCh ch, LogLv lv, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    logv(ch, lv, fmt, ap);
    va_end(ap);
}
#endif
}  // namespace olive
