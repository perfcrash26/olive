// The Wii U app's log: WHBLog* lines go to UDP (WHBLogUdp) and the Cafe OS log, and in bench runs to the card log.
// Release builds (CMake OLIVE_RELEASE, the published "olive Exp#" apps; README "Release builds") compile every line
// out: the log calls below become no-ops that still evaluate their arguments, so no format string is left, and the
// UDP / Cafe log handlers are never installed.
#pragma once
#include <whb/log.h>
#include <whb/log_cafe.h>
#include <whb/log_udp.h>

#if OLIVE_RELEASE
namespace app_log {
template <class... A> inline BOOL off(A &&...) { return TRUE; }
}  // namespace app_log
#define WHBLogPrint(...) app_log::off(__VA_ARGS__)
#define WHBLogPrintf(...) app_log::off(__VA_ARGS__)
#define WHBLogWrite(...) app_log::off(__VA_ARGS__)
#define WHBLogWritef(...) app_log::off(__VA_ARGS__)
#define WHBLogUdpInit() TRUE
#define WHBLogUdpDeinit() TRUE
#define WHBLogCafeInit() TRUE
#define WHBLogCafeDeinit() TRUE
#endif
