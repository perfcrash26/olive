cmake_minimum_required(VERSION 3.20)
project(fastmemspike C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "unused (build-wiiu.sh passes one)")
add_executable(fastmemspike main.cpp)
target_compile_options(fastmemspike PRIVATE -O2 -Wall)
wut_create_rpx(fastmemspike)
wut_create_wuhb(fastmemspike NAME "olive fastmem spike" SHORTNAME "olive fastmem spike" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../../../frontends/wiiu_common/icon.png")
