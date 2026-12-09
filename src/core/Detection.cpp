#include "core/Detection.h"

#include "core/DetectionMath.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ff {
namespace {

constexpr std::array<std::string_view, kCocoClasses> kCocoNames = {
    "person",        "bicycle",      "car",           "motorcycle",    "airplane",     "bus",
    "train",         "truck",        "boat",          "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench",        "bird",          "cat",           "dog",          "horse",
    "sheep",         "cow",          "elephant",      "bear",          "zebra",        "giraffe",
    "backpack",      "umbrella",     "handbag",       "tie",           "suitcase",     "frisbee",
    "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat", "baseball glove",
    "skateboard",    "surfboard",    "tennis racket", "bottle",        "wine glass",   "cup",
    "fork",          "knife",        "spoon",         "bowl",          "banana",       "apple",
    "sandwich",      "orange",       "broccoli",      "carrot",        "hot dog",      "pizza",
    "donut",         "cake",         "chair",         "couch",         "potted plant", "bed",
    "dining table",  "toilet",       "tv",            "laptop",        "mouse",        "remote",
    "keyboard",      "cell phone",   "microwave",     "oven",          "toaster",      "sink",
    "refrigerator",  "book",         "clock",         "vase",          "scissors",     "teddy bear",
    "hair drier",    "toothbrush"};

} // namespace

std::string_view cocoClassName(int classId) noexcept {
    return classId >= 0 && classId < kCocoClasses ? kCocoNames[static_cast<std::size_t>(classId)] : "unknown";
}

float intersectionOverUnion(const Detection& a, const Detection& b) noexcept {
    const float left = std::max(a.x, b.x);
    const float top = std::max(a.y, b.y);
    const float right = std::min(a.x + a.width, b.x + b.width);
    const float bottom = std::min(a.y + a.height, b.y + b.height);
    const float intersection = std::max(0.0f, right - left) * std::max(0.0f, bottom - top);
    const float unionArea = a.width * a.height + b.width * b.height - intersection;
    return unionArea > 0.0f ? intersection / unionArea : 0.0f;
}

std::vector<Detection> nonMaximumSuppression(std::vector<Detection> detections, float iouThreshold) {
    std::sort(detections.begin(), detections.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    std::vector<bool> removed(detections.size(), false);
    for (std::size_t i = 0; i < detections.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        kept.push_back(detections[i]);
        for (std::size_t j = i + 1; j < detections.size(); ++j) {
            if (!removed[j] && detections[j].classId == detections[i].classId &&
                intersectionOverUnion(detections[i], detections[j]) > iouThreshold) {
                removed[j] = true;
            }
        }
    }
    return kept;
}

float letterboxScale(Size frame, int inputSize) noexcept {
    return std::min(static_cast<float>(inputSize) / static_cast<float>(frame.width),
                    static_cast<float>(inputSize) / static_cast<float>(frame.height));
}

std::vector<float> letterboxToPlanarBgr(const ImageNv12& frame, int inputSize) {
    const auto plane = static_cast<std::size_t>(inputSize) * static_cast<std::size_t>(inputSize);
    std::vector<float> tensor(3 * plane);
    const float scale = letterboxScale(frame.size, inputSize);
    const auto pitch = static_cast<std::size_t>(frame.size.width);
    for (int y = 0; y < inputSize; ++y) {
        for (int x = 0; x < inputSize; ++x) {
            float b = 0.0f;
            float g = 0.0f;
            float r = 0.0f;
            letterboxPixel(frame.luma().data(), frame.chroma().data(), pitch, frame.size.width, frame.size.height,
                           scale, x, y, b, g, r);
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(inputSize) +
                                  static_cast<std::size_t>(x);
            tensor[i] = b;
            tensor[plane + i] = g;
            tensor[2 * plane + i] = r;
        }
    }
    return tensor;
}

int yoloxAnchorCount(int inputSize) noexcept {
    int count = 0;
    for (const int stride : {8, 16, 32}) {
        count += (inputSize / stride) * (inputSize / stride);
    }
    return count;
}

std::vector<Detection> decodeYolox(std::span<const float> output, int inputSize, int classes, float scale,
                                   float scoreThreshold) {
    const int anchors = yoloxAnchorCount(inputSize);
    const auto rowSize = static_cast<std::size_t>(5 + classes);
    if (output.size() != static_cast<std::size_t>(anchors) * rowSize) {
        throw std::invalid_argument("decodeYolox: output size does not match the input size and class count");
    }
    std::vector<Detection> detections;
    for (int a = 0; a < anchors; ++a) {
        int gridX = 0;
        int gridY = 0;
        int stride = 0;
        yoloxAnchor(a, inputSize, gridX, gridY, stride);
        Detection d;
        d.score = yoloxDecodeRow(output.data() + static_cast<std::size_t>(a) * rowSize, classes, gridX, gridY, stride,
                                 scale, d.classId, d.x, d.y, d.width, d.height);
        if (d.score > scoreThreshold) {
            detections.push_back(d);
        }
    }
    return detections;
}

} // namespace ff
