#pragma once

#include "core/Image.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

#include <optional>
#include <string>

namespace ff::pipeline {

struct ProcessingOptions {
    std::optional<Size> resize; ///< Output size; none keeps the input size.
    float blurSigma = 0.0f;     ///< > 0: Gaussian blur (denoise).
    float sharpenAmount = 0.0f; ///< > 0: unsharp mask with sigma sharpenSigma.
    float sharpenSigma = 1.0f;

    [[nodiscard]] bool passthrough() const noexcept { return !resize && blurSigma <= 0.0f && sharpenAmount <= 0.0f; }
    /// Human-readable list of the steps, e.g. "resize 1280x720, sharpen 0.8".
    [[nodiscard]] std::string describe() const;
};

/// Applies the processing steps to NV12 frames on the GPU:
/// NV12 -> RGBA -> [resize] -> [blur] -> [sharpen] -> NV12. Owns its intermediate buffers, so one
/// Processor serves one stream of frames at a time. With no steps, frames are copied unchanged.
class Processor {
public:
    Processor(Size input, const ProcessingOptions& options);

    [[nodiscard]] Size inputSize() const noexcept { return input_; }
    [[nodiscard]] Size outputSize() const noexcept { return output_; }

    /// Enqueues the work on `stream`; returns before it has run.
    void process(gpu::Nv12View in, gpu::Nv12View out, cudaStream_t stream);

private:
    ProcessingOptions options_;
    Size input_;
    Size output_;
    gpu::DeviceRgba rgbaIn_;     ///< Input size.
    gpu::DeviceRgba buffers_[3]; ///< Output size: rotated between the steps.
};

} // namespace ff::pipeline
