cmake_minimum_required(VERSION 3.20)
project(olive C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "folder holding default.xbe (bundled as /vol/content)")
include(${CMAKE_CURRENT_SOURCE_DIR}/../../src/olive.cmake)
# app/: the app (threads, graphics, audio, pads, game loading, switches); bench/: batteries, test reports, statistics,
# samplers and measurement harnesses (docs/BENCHES.md)
set(OLIVE_APP_SRC main.cpp app/config.cpp app/emu_loop.cpp app/game_load.cpp app/present_gx2.cpp app/platform_memory.cpp app/apu_thread.cpp
    app/threads.cpp app/game_select.cpp app/switches.cpp)
set(OLIVE_BENCH_SRC bench/bench.cpp bench/battery.cpp bench/probes.cpp bench/script.cpp bench/sampler.cpp bench/blocks.cpp
    bench/stats.cpp bench/stats_gpu.cpp bench/stats_cpu.cpp bench/stats_video.cpp)
if(OLIVE_RELEASE)  # release builds: no bench code (bench/bench.h: empty hooks)
    set(OLIVE_BENCH_SRC)
endif()
add_executable(olive ${OLIVE_APP_SRC} ${OLIVE_BENCH_SRC}
               ../wiiu_common/audio_ax.cpp ../wiiu_common/audio_stretch.cpp ../wiiu_common/pad_wiiu.cpp)
target_include_directories(olive PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_compile_options(olive PRIVATE ${OLIVE_CXX})
set(OLIVE_VERSION "dev" CACHE STRING "version shown on the game menu, e.g. Exp5 (tools/build-wiiu.sh: VERSION=)")
# a build with logging is never the release: VERSION=Exp5 without RELEASE=1 shows Exp5_diag
set(OLIVE_VERSION_SHOWN "${OLIVE_VERSION}")
if(NOT OLIVE_RELEASE AND OLIVE_VERSION MATCHES "^Exp" AND NOT OLIVE_VERSION MATCHES "_diag$")
    set(OLIVE_VERSION_SHOWN "${OLIVE_VERSION}_diag")
endif()
if(OLIVE_RELEASE AND OLIVE_VERSION MATCHES "_diag$")
    message(FATAL_ERROR "OLIVE_VERSION ${OLIVE_VERSION}: a release build (OLIVE_RELEASE) cannot be a diag version")
endif()
target_compile_definitions(olive PRIVATE OLIVE_VERSION="${OLIVE_VERSION_SHOWN}")
target_link_libraries(olive PRIVATE olive_machine)
wut_create_rpx(olive)
set(APP_NAME "olive" CACHE STRING "Wii U Menu tile title")
wut_create_wuhb(olive CONTENT ${CONTENT_DIR} NAME "${APP_NAME}" SHORTNAME "${APP_NAME}" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../wiiu_common/icon.png")
