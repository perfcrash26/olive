cmake_minimum_required(VERSION 3.20)
project(olive C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "folder holding default.xbe (bundled as /vol/content)")
include(${CMAKE_CURRENT_SOURCE_DIR}/../../src/olive.cmake)
add_executable(olive main.cpp present_gx2.cpp platform_memory.cpp apu_thread.cpp threads.cpp bench_battery.cpp bench_script.cpp
               bench_sampler.cpp bench_stats.cpp bench_stats_gpu.cpp bench_stats_cpu.cpp bench_stats_video.cpp bench_stats_prof.cpp bench_blocks.cpp game_select.cpp switches.cpp ../wiiu_common/audio_ax.cpp ../wiiu_common/audio_stretch.cpp ../wiiu_common/pad_wiiu.cpp)
target_compile_options(olive PRIVATE ${OLIVE_CXX})
target_link_libraries(olive PRIVATE olive_core)
wut_create_rpx(olive)
set(APP_NAME "olive" CACHE STRING "Wii U Menu tile title")
wut_create_wuhb(olive CONTENT ${CONTENT_DIR} NAME "${APP_NAME}" SHORTNAME "${APP_NAME}" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../wiiu_common/icon.png")
