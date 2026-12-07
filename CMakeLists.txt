cmake_minimum_required(VERSION 3.28)

# Build for the GPU in this machine unless the caller picks architectures (CI does).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to build for")
endif()

project(FrameFlow VERSION 0.1.0 LANGUAGES CXX CUDA)

option(FRAMEFLOW_BUILD_TESTS "Build the unit tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
# No C++20 modules here; scanning for them slows builds and confuses Visual Studio IntelliSense.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
include(FetchContent)

# NVIDIA Video Codec API headers (MIT licence, maintained by FFmpeg). Only headers: the codec libraries
# themselves ship with the NVIDIA driver and are loaded at run time, so the project builds without them.
FetchContent_Declare(nvcodecheaders
    GIT_REPOSITORY https://github.com/FFmpeg/nv-codec-headers.git
    GIT_TAG n12.2.72.0
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(nvcodecheaders)
add_library(nvcodec_headers INTERFACE)
target_include_directories(nvcodec_headers SYSTEM INTERFACE ${nvcodecheaders_SOURCE_DIR}/include)

# Warnings for our own code only.
add_library(frameflow_warnings INTERFACE)
if(MSVC)
    target_compile_options(frameflow_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W3>)
else()
    target_compile_options(frameflow_warnings INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>)
endif()

# ---------------------------------------------------------------------------
# Core: CPU-only images, reference image processing, queues, statistics.
# ---------------------------------------------------------------------------
add_library(frameflow_core STATIC
    src/core/Image.cpp
    src/core/ImageCpu.cpp
    src/core/Stats.cpp)
target_include_directories(frameflow_core PUBLIC src)
target_link_libraries(frameflow_core PUBLIC Threads::Threads PRIVATE frameflow_warnings)

# ---------------------------------------------------------------------------
# GPU: device images and CUDA image-processing kernels.
# ---------------------------------------------------------------------------
add_library(frameflow_gpu STATIC
    src/gpu/ImageKernels.cu)
target_link_libraries(frameflow_gpu PUBLIC frameflow_core CUDA::cudart PRIVATE frameflow_warnings)

# ---------------------------------------------------------------------------
# Codec: NVDEC decoder and NVENC encoder, loaded from the driver at run time.
# ---------------------------------------------------------------------------
add_library(frameflow_codec STATIC
    src/codec/SharedLibrary.cpp
    src/codec/CodecApi.cpp
    src/codec/NvDecoder.cpp
    src/codec/NvEncoder.cpp
    src/codec/Bitstream.cpp)
# No link to the CUDA driver library: driver functions come through cudaGetDriverEntryPointByVersion,
# so the binaries (and the CPU tests) start on machines without an NVIDIA driver, such as CI runners.
target_link_libraries(frameflow_codec
    PUBLIC frameflow_gpu nvcodec_headers ${CMAKE_DL_LIBS}
    PRIVATE frameflow_warnings)
if(WIN32)
    # nvEncodeAPI.h includes windows.h: keep its min/max macros from breaking std::min / std::max.
    target_compile_definitions(frameflow_codec PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# ---------------------------------------------------------------------------
# Pipeline: decode -> process -> encode on three threads with bounded queues.
# ---------------------------------------------------------------------------
add_library(frameflow_pipeline STATIC
    src/pipeline/Pipeline.cpp
    src/pipeline/Processor.cpp)
target_link_libraries(frameflow_pipeline PUBLIC frameflow_codec PRIVATE frameflow_warnings)

# stb_image_write (header-only): PNG snapshots of decoded frames.
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 6b5799bae8a1fe3792691ef4b72ae26434c3e799)
FetchContent_MakeAvailable(stb)
add_library(stb INTERFACE)
target_include_directories(stb SYSTEM INTERFACE ${stb_SOURCE_DIR})

add_executable(frameflow src/app/main.cpp)
target_link_libraries(frameflow PRIVATE frameflow_pipeline stb frameflow_warnings)
set_target_properties(frameflow PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT frameflow)

add_executable(frameflow_bench src/bench/main.cpp)
target_link_libraries(frameflow_bench PRIVATE frameflow_pipeline frameflow_warnings)
set_target_properties(frameflow_bench PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

install(TARGETS frameflow frameflow_bench RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# Tests: CPU tests run anywhere. GPU tests (label "gpu") skip without a CUDA device;
# codec tests (label "codec") also skip when the driver's NVDEC/NVENC libraries are missing.
# ---------------------------------------------------------------------------
if(FRAMEFLOW_BUILD_TESTS)
    enable_testing()
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)

    add_executable(frameflow_tests tests/test_image_cpu.cpp tests/test_queue.cpp tests/test_bitstream.cpp)
    target_link_libraries(frameflow_tests PRIVATE frameflow_codec GTest::gtest_main frameflow_warnings)
    gtest_discover_tests(frameflow_tests DISCOVERY_MODE PRE_TEST)

    add_executable(frameflow_gpu_tests tests/test_kernels.cpp tests/test_codec.cpp tests/test_pipeline.cpp)
    target_link_libraries(frameflow_gpu_tests PRIVATE frameflow_pipeline GTest::gtest_main frameflow_warnings)
    gtest_discover_tests(frameflow_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)
endif()
