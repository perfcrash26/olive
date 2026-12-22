# olive's libraries, shared by every Wii U app (include(.../src/olive.cmake)). Dependencies only one way:
#   olive_cpu  <-  olive_jit  <-  olive_machine  ->  olive_gpu
# olive_machine: the machine, the kernel HLE and the MCPX devices (src/machine, src/kernel, src/hw/{apu,ac97,usb},
# src/host/fs, src/test); olive_gpu: the NV2A device and its renderers (src/hw/nv2a, src/host/{sw,gx2,bink}).
# Includes are root-relative to src/ ("machine/machine.h").
# OLIVE_RELEASE (tools/build-wiiu.sh: RELEASE=1): the release build of a published "olive Exp#" app: no log lines (UDP,
# card), no bench code (batteries, statistics, samplers), no profiling timers or ledger.
# Off by default: every other build (the "Exp# diag" builds, kits, gates) keeps logging.
option(OLIVE_RELEASE "release build: logging, bench code and profiling compiled out" OFF)
if(OLIVE_RELEASE)
    add_compile_definitions(OLIVE_RELEASE=1 OLIVE_PROFILE=0)
endif()
set(OLIVE_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)
set(OLIVE_SRC ${OLIVE_ROOT}/src)
# the source groups of src/sources.list (the one list, shared with the host builds): OLIVE_cpu, OLIVE_jit, ...
file(STRINGS ${OLIVE_SRC}/sources.list OLIVE_LIST REGEX "^[a-z0-9]+ ")
foreach(line ${OLIVE_LIST})
    string(REPLACE " " ";" parts "${line}")
    list(GET parts 0 group)
    list(GET parts 1 path)
    list(APPEND OLIVE_${group} ${OLIVE_ROOT}/${path}.cpp)
endforeach()
set(OLIVE_OPT "-O2" CACHE STRING "optimization level of the olive libraries (tools/build-wiiu.sh: OPT=-O3 for A/B kits)")
set(OLIVE_CXX $<$<COMPILE_LANGUAGE:CXX>:${OLIVE_OPT} -fno-rtti -Wall>)
set(CAFEGLSL_ROOT "/opt/cafeglsl" CACHE PATH "CafeGLSL Wii U release (in the build image, docker/Dockerfile)")

set(SF ${OLIVE_ROOT}/third_party/softfloat/source)
file(GLOB SF_SRC ${SF}/*.c ${SF}/8086/*.c)
list(FILTER SF_SRC EXCLUDE REGEX "(M\\.c$|bf16|MTo|ToF128M|ToExtF80M)")
add_library(softfloat STATIC ${SF_SRC})
target_include_directories(softfloat PUBLIC ${OLIVE_SRC}/cpu/softfloat_platform ${SF}/include ${SF}/8086)
target_compile_options(softfloat PRIVATE -O2 -w)

add_library(olive_cpu STATIC ${OLIVE_cpu})
target_include_directories(olive_cpu PUBLIC ${OLIVE_SRC})
target_compile_options(olive_cpu PRIVATE ${OLIVE_CXX})
target_link_libraries(olive_cpu PUBLIC softfloat)

add_library(olive_jit STATIC ${OLIVE_jit})
target_compile_options(olive_jit PRIVATE ${OLIVE_CXX})
target_link_libraries(olive_jit PUBLIC olive_cpu)

add_library(olive_gpu STATIC ${OLIVE_gpu} ${OLIVE_gx2})
target_include_directories(olive_gpu PUBLIC ${OLIVE_SRC} ${CAFEGLSL_ROOT}/include)
target_compile_options(olive_gpu PRIVATE ${OLIVE_CXX})
target_link_libraries(olive_gpu PUBLIC ${CAFEGLSL_ROOT}/lib/libcafeglsl.a m)

add_library(olive_machine STATIC ${OLIVE_machine} ${OLIVE_gate})
target_compile_options(olive_machine PRIVATE ${OLIVE_CXX})
target_link_libraries(olive_machine PUBLIC olive_jit olive_gpu)

# FFmpeg (libavcodec with the `bink` decoder, and `wmv2` when the image was built with it; libavutil; LGPL 2.1+) for
# the native Bink and XMV paths, when the build image has it (docker/Dockerfile). Without it both build their stubs;
# without wmv2 xmv_native refuses every frame.
option(OLIVE_FFMPEG "native Bink video through FFmpeg when the libraries are found" ON)
if(OLIVE_FFMPEG)
    find_library(OLIVE_AVCODEC_LIB avcodec)
    find_library(OLIVE_AVUTIL_LIB avutil)
    find_path(OLIVE_AVCODEC_INC libavcodec/avcodec.h)
endif()
if(OLIVE_FFMPEG AND OLIVE_AVCODEC_LIB AND OLIVE_AVUTIL_LIB AND OLIVE_AVCODEC_INC)
    message(STATUS "olive: FFmpeg ${OLIVE_AVCODEC_LIB}: native Bink available (marker binknative)")
    set_source_files_properties(${OLIVE_ROOT}/src/host/bink/bink_native.cpp ${OLIVE_ROOT}/src/host/xmv/xmv_native.cpp
                                PROPERTIES COMPILE_DEFINITIONS OLIVE_FFMPEG=1)
    target_include_directories(olive_gpu PRIVATE ${OLIVE_AVCODEC_INC})
    target_link_libraries(olive_gpu PUBLIC ${OLIVE_AVCODEC_LIB} ${OLIVE_AVUTIL_LIB} m)
else()
    message(STATUS "olive: no FFmpeg: native Bink off (stub)")
endif()
