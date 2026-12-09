#pragma once

#include "core/Detection.h"
#include "core/Image.h"
#include "core/Motion.h"
#include "gpu/DeviceImage.h"
#include "gpu/MotionDetector.h"
#include "ml/ObjectDetector.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ff::pipeline {

struct ProcessingOptions {
    std::optional<Size> resize; ///< Output size; none keeps the input size.
    float blurSigma = 0.0f;     ///< > 0: Gaussian blur (denoise).
    float sharpenAmount = 0.0f; ///< > 0: unsharp mask with sigma sharpenSigma.
    float sharpenSigma = 1.0f;
    bool detectMotion = false; ///< Run the motion detector on every input frame.
    bool drawMotion = true;    ///< Draw the motion boxes onto the output.
    MotionParams motion;
    std::filesystem::path objectModel; ///< YOLOX ONNX model; empty: no object detection.
    bool drawObjects = true;           ///< Draw the detected objects onto the output.
    ml::DetectorOptions detector;

    [[nodiscard]] bool detectObjects() const noexcept { return !objectModel.empty(); }
    [[nodiscard]] bool passthrough() const noexcept {
        return !resize && blurSigma <= 0.0f && sharpenAmount <= 0.0f && !detectMotion && !detectObjects();
    }
    /// Human-readable list of the steps, e.g. "resize 1280x720, sharpen 0.8".
    [[nodiscard]] std::string describe() const;
};

/// What the analysis steps found in one frame, in input pixels.
struct FrameAnalysis {
    std::vector<MotionBox> motion;
    std::vector<Detection> objects;
};

/// Applies the processing steps to NV12 frames on the GPU:
/// [motion detection] [object detection] NV12 -> RGBA -> [resize] -> [blur] -> [sharpen] -> [draw boxes]
/// -> NV12. Analysis runs on the input frame. Owns its intermediate buffers, so one Processor serves one
/// stream of frames at a time. With no steps, frames are copied unchanged.
class Processor {
public:
    Processor(Size input, const ProcessingOptions& options);
    ~Processor();
    Processor(const Processor&) = delete;
    Processor& operator=(const Processor&) = delete;

    [[nodiscard]] Size inputSize() const noexcept { return input_; }
    [[nodiscard]] Size outputSize() const noexcept { return output_; }

    /// Enqueues the work on `stream`. With object detection it also waits for the GPU part way through,
    /// because inference runs on ONNX Runtime's own stream.
    void process(gpu::Nv12View in, gpu::Nv12View out, cudaStream_t stream);

    /// Analysis of the last processed frame. Waits for `stream`.
    [[nodiscard]] FrameAnalysis analysis(cudaStream_t stream) const;

    /// The object detector, for its timings; null without object detection.
    [[nodiscard]] const ml::ObjectDetector* objectDetector() const noexcept { return objects_.get(); }

private:
    ProcessingOptions options_;
    Size input_;
    Size output_;
    gpu::DeviceRgba rgbaIn_;     ///< Input size.
    gpu::DeviceRgba buffers_[3]; ///< Output size: rotated between the steps.
    std::unique_ptr<gpu::MotionDetector> motion_;
    std::unique_ptr<ml::ObjectDetector> objects_;
    std::vector<Detection> lastObjects_;
};

} // namespace ff::pipeline
