// Built instead of ObjectDetector.cpp when ONNX Runtime was not found at configure time, so the rest of
// FrameFlow builds and runs without it; asking for object detection then fails with a clear message.

#include "ml/ObjectDetector.h"

#include <stdexcept>

namespace ff::ml {

struct ObjectDetector::Session {};

ObjectDetector::ObjectDetector(const std::filesystem::path&, const DetectorOptions& options) : options_(options) {
    throw std::runtime_error("FrameFlow was built without ONNX Runtime: object detection is unavailable. "
                             "See the README (Object detection) to enable it.");
}

ObjectDetector::~ObjectDetector() = default;

std::vector<Detection> ObjectDetector::detect(gpu::Nv12View, cudaStream_t) {
    return {};
}

} // namespace ff::ml
