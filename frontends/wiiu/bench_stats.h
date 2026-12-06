// The statistics report's parts (bench_stats*.cpp), internal to the bench code
#pragma once
#include "app.h"

void stats_gpu(olive::Machine &m, PerfState &ps);    // bench_stats_gpu.cpp
void stats_cpu(olive::Machine &m, PerfState &ps);    // bench_stats_cpu.cpp
void stats_video(olive::Machine &m, PerfState &ps);  // bench_stats_video.cpp
void stats_prof(olive::Machine &m);                  // bench_stats_prof.cpp (markers texprof, vtxprof, x87flow)
void d3dwatch_report();                              // bench_stats.cpp
void d3dtrace_report(olive::Machine &m);
void frames_report();
