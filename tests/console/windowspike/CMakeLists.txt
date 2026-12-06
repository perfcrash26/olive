cmake_minimum_required(VERSION 3.20)
project(windowspike C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "unused (build-wiiu.sh passes one)")
add_executable(windowspike main.cpp)
target_compile_options(windowspike PRIVATE -O2 -Wall)
wut_create_rpx(windowspike)
wut_create_wuhb(windowspike NAME "olive window spike" SHORTNAME "olive window spike" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../../../frontends/wiiu_common/icon.png")
