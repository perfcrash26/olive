cmake_minimum_required(VERSION 3.20)
# jitbench live (scratch/olive-ir4-x87-regions.md): back-to-back x87 runs across linked blocks, x87 live copy on / off.
# Built by tools/build-wiiu.sh jitbenchl <content> [title] [out-name]; the content folder is unused (the guest code is synthetic).
project(jitbenchl C CXX ASM)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "folder holding default.xbe (bundled as /vol/content)")
include(${CMAKE_CURRENT_SOURCE_DIR}/../../../src/olive.cmake)
add_executable(jitbenchl main.cpp)
target_compile_options(jitbenchl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wno-class-memaccess>)
target_link_libraries(jitbenchl PRIVATE olive_jit)
wut_create_rpx(jitbenchl)
set(APP_NAME "olive jitbench live" CACHE STRING "Wii U Menu tile title")
wut_create_wuhb(jitbenchl CONTENT ${CONTENT_DIR} NAME "${APP_NAME}" SHORTNAME "${APP_NAME}" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../../../frontends/wiiu_common/icon.png")
