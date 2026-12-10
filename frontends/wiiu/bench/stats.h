// The statistics report's parts (bench/stats*.cpp), internal to the bench code
#pragma once
#include "bench/internal.h"

void stats_gpu(olive::Machine &m, PerfState &ps);    // stats_gpu.cpp
void stats_cpu(olive::Machine &m, PerfState &ps);    // stats_cpu.cpp
void stats_video(olive::Machine &m, PerfState &ps);  // stats_video.cpp
void stats_trapprof(olive::Machine &m);              // stats_gpu.cpp (marker trapprof)
void frames_report();
