#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace ff::gpu {

class CudaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

inline void check(cudaError_t error, const char* expression, const char* file, int line) {
    if (error != cudaSuccess) {
        throw CudaError(std::string(file) + ":" + std::to_string(line) + ": " + expression +
                        " failed: " + cudaGetErrorString(error));
    }
}

/// True if a CUDA device is present and usable.
[[nodiscard]] inline bool hasCudaDevice() noexcept {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

/// Non-blocking CUDA stream. Each pipeline stage owns one, so their work can overlap.
class Stream {
public:
    Stream() {
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate", __FILE__, __LINE__);
    }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }
    void synchronize() const { check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize", __FILE__, __LINE__); }

private:
    cudaStream_t stream_ = nullptr;
};

/// Pair of CUDA events measuring GPU time of the work enqueued between start() and stop().
class GpuTimer {
public:
    GpuTimer() {
        check(cudaEventCreate(&start_), "cudaEventCreate", __FILE__, __LINE__);
        if (const cudaError_t error = cudaEventCreate(&stop_); error != cudaSuccess) {
            cudaEventDestroy(start_);
            check(error, "cudaEventCreate", __FILE__, __LINE__);
        }
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t stream) { check(cudaEventRecord(start_, stream), "cudaEventRecord", __FILE__, __LINE__); }
    /// Waits for the GPU and returns milliseconds since start().
    float stop(cudaStream_t stream) {
        check(cudaEventRecord(stop_, stream), "cudaEventRecord", __FILE__, __LINE__);
        check(cudaEventSynchronize(stop_), "cudaEventSynchronize", __FILE__, __LINE__);
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start_, stop_), "cudaEventElapsedTime", __FILE__, __LINE__);
        return ms;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

} // namespace ff::gpu

#define FF_CUDA_CHECK(expr) ::ff::gpu::check((expr), #expr, __FILE__, __LINE__)
