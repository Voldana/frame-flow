#pragma once

#include "core/Detection.h"
#include "core/Stats.h"
#include "gpu/DeviceBuffer.h"
#include "gpu/DeviceImage.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <memory>
#include <vector>

namespace ff::ml {

struct DetectorOptions {
    float scoreThreshold = 0.35f; ///< Objectness x class score needed to keep a box.
    float nmsThreshold = 0.45f;   ///< IoU above which a weaker box of the same class is dropped.
    int maxCandidates = 4096;     ///< Boxes kept from the decoder before non-maximum suppression.
};

/// YOLOX object detector running on ONNX Runtime's CUDA execution provider, entirely on the GPU:
///   1. a CUDA kernel letterboxes the NV12 frame straight into the model's input tensor (BGR, planar);
///   2. ONNX Runtime runs the model with input and output bound to GPU memory (IoBinding), so neither
///      the frame nor the 8400 x 85 output tensor is copied to the host;
///   3. a CUDA kernel decodes the output (one thread per anchor) and compacts the candidates above the
///      score threshold; only those few candidates go to the host for non-maximum suppression.
class ObjectDetector {
public:
    /// Loads the model. Throws if the CUDA execution provider cannot start (for example cuDNN missing).
    explicit ObjectDetector(const std::filesystem::path& model, const DetectorOptions& options = {});
    ~ObjectDetector();
    ObjectDetector(const ObjectDetector&) = delete;
    ObjectDetector& operator=(const ObjectDetector&) = delete;

    /// Detects objects in `frame`; boxes are in frame pixels, best score first. Synchronizes `stream`.
    std::vector<Detection> detect(gpu::Nv12View frame, cudaStream_t stream);

    /// The detections of the last detect(), in device memory (for drawing without another upload).
    [[nodiscard]] const Detection* deviceDetections() const noexcept { return kept_.get(); }
    [[nodiscard]] int lastCount() const noexcept { return lastCount_; }

    [[nodiscard]] int inputSize() const noexcept { return inputSize_; }
    [[nodiscard]] int classes() const noexcept { return classes_; }

    /// Per-stage timings of every detect() call so far, in milliseconds.
    [[nodiscard]] const TimingStats& preprocessMs() const noexcept { return preprocessMs_; }
    [[nodiscard]] const TimingStats& inferenceMs() const noexcept { return inferenceMs_; }
    [[nodiscard]] const TimingStats& postprocessMs() const noexcept { return postprocessMs_; }

private:
    struct Session; ///< ONNX Runtime objects, kept out of this header.

    DetectorOptions options_;
    std::unique_ptr<Session> session_;
    int inputSize_ = 0;
    int classes_ = 0;
    gpu::DeviceBuffer<float> input_;
    gpu::DeviceBuffer<float> output_;
    gpu::DeviceBuffer<Detection> candidates_;
    gpu::DeviceBuffer<int> candidateCount_;
    gpu::DeviceBuffer<Detection> kept_;
    int lastCount_ = 0;
    TimingStats preprocessMs_;
    TimingStats inferenceMs_;
    TimingStats postprocessMs_;
};

} // namespace ff::ml
