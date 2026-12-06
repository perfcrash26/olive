cmake_minimum_required(VERSION 3.20)
project(espbench C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CONTENT_DIR "" CACHE PATH "unused (build-wiiu.sh passes one)")
add_executable(espbench main.cpp)
target_compile_options(espbench PRIVATE -O2 -Wall)
wut_create_rpx(espbench)
wut_create_wuhb(espbench NAME "olive espbench" SHORTNAME "olive espbench" AUTHOR "olive"
                ICON "${CMAKE_CURRENT_SOURCE_DIR}/../../../frontends/wiiu_common/icon.png")
