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
    src/core/Motion.cpp
    src/core/Detection.cpp
    src/core/Stats.cpp)
target_include_directories(frameflow_core PUBLIC src)
target_link_libraries(frameflow_core PUBLIC Threads::Threads PRIVATE frameflow_warnings)

# ---------------------------------------------------------------------------
# GPU: device images and CUDA image-processing kernels.
# ---------------------------------------------------------------------------
add_library(frameflow_gpu STATIC
    src/gpu/ImageKernels.cu
    src/gpu/MotionDetector.cu
    src/gpu/DetectionKernels.cu)
# No fused multiply-add in the motion model, so it rounds exactly like the CPU reference it is tested against.
set_source_files_properties(src/gpu/MotionDetector.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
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
# ML: YOLOX object detection on ONNX Runtime's CUDA execution provider. Optional: ONNX Runtime and
# cuDNN are separate downloads (see the README). Without them a stub is built and the tests skip.
# ---------------------------------------------------------------------------
set(FRAMEFLOW_ONNXRUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/onnxruntime-win-x64-gpu_cuda13-1.32.0"
    CACHE PATH "ONNX Runtime GPU package (with lib/cmake/onnxruntime)")
set(FRAMEFLOW_CUDNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cudnn/cudnn-windows-x86_64-9.29.0.40_cuda13-archive/bin/x64"
    CACHE PATH "Directory with the cuDNN 9 DLLs, added to PATH at run time")
find_package(onnxruntime CONFIG QUIET PATHS "${FRAMEFLOW_ONNXRUNTIME_DIR}/lib/cmake/onnxruntime" NO_DEFAULT_PATH)

if(onnxruntime_FOUND)
    message(STATUS "ONNX Runtime found: object detection enabled")
    # The package only exports RelWithDebInfo; its C API works with any configuration.
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        MAP_IMPORTED_CONFIG_RELEASE RelWithDebInfo
        MAP_IMPORTED_CONFIG_DEBUG RelWithDebInfo
        MAP_IMPORTED_CONFIG_MINSIZEREL RelWithDebInfo)
    add_library(frameflow_ml STATIC src/ml/ObjectDetector.cpp)
    target_link_libraries(frameflow_ml PUBLIC frameflow_gpu PRIVATE onnxruntime::onnxruntime frameflow_warnings)
    target_compile_definitions(frameflow_ml PRIVATE FRAMEFLOW_CUDNN_DIR="${FRAMEFLOW_CUDNN_DIR}")
    target_compile_definitions(frameflow_ml PUBLIC FRAMEFLOW_WITH_ONNXRUNTIME)
    file(GLOB FRAMEFLOW_ONNXRUNTIME_DLLS "${FRAMEFLOW_ONNXRUNTIME_DIR}/lib/onnxruntime*.dll")
else()
    message(STATUS "ONNX Runtime not found in ${FRAMEFLOW_ONNXRUNTIME_DIR}: object detection disabled")
    add_library(frameflow_ml STATIC src/ml/ObjectDetectorStub.cpp)
    target_link_libraries(frameflow_ml PUBLIC frameflow_gpu PRIVATE frameflow_warnings)
    set(FRAMEFLOW_ONNXRUNTIME_DLLS "")
endif()

# ONNX Runtime's DLLs (core and CUDA provider) must sit next to the executables that use them.
function(frameflow_copy_runtime target)
    if(FRAMEFLOW_ONNXRUNTIME_DLLS)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${FRAMEFLOW_ONNXRUNTIME_DLLS} $<TARGET_FILE_DIR:${target}>
            VERBATIM)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Pipeline: decode -> process -> encode on three threads with bounded queues.
# ---------------------------------------------------------------------------
add_library(frameflow_pipeline STATIC
    src/pipeline/Pipeline.cpp
    src/pipeline/Processor.cpp)
target_link_libraries(frameflow_pipeline PUBLIC frameflow_codec frameflow_ml PRIVATE frameflow_warnings)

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
frameflow_copy_runtime(frameflow)

add_executable(frameflow_bench src/bench/main.cpp)
target_link_libraries(frameflow_bench PRIVATE frameflow_pipeline frameflow_warnings)
set_target_properties(frameflow_bench PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
frameflow_copy_runtime(frameflow_bench)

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

    add_executable(frameflow_tests tests/test_image_cpu.cpp tests/test_queue.cpp tests/test_bitstream.cpp
        tests/test_motion_cpu.cpp tests/test_detection_cpu.cpp)
    target_link_libraries(frameflow_tests PRIVATE frameflow_codec GTest::gtest_main frameflow_warnings)
    gtest_discover_tests(frameflow_tests DISCOVERY_MODE PRE_TEST)

    add_executable(frameflow_gpu_tests tests/test_kernels.cpp tests/test_codec.cpp tests/test_pipeline.cpp
        tests/test_motion_gpu.cpp tests/test_detection_gpu.cpp)
    target_link_libraries(frameflow_gpu_tests PRIVATE frameflow_pipeline GTest::gtest_main frameflow_warnings)
    # Detection tests use the model and the sample image when they are present.
    target_compile_definitions(frameflow_gpu_tests PRIVATE FRAMEFLOW_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(frameflow_gpu_tests PRIVATE stb)
    frameflow_copy_runtime(frameflow_gpu_tests)
    gtest_discover_tests(frameflow_gpu_tests DISCOVERY_MODE PRE_TEST PROPERTIES LABELS gpu)
endif()
