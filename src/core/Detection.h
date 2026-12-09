#pragma once

// Object detection types and the CPU reference implementations of YOLOX pre- and post-processing.
//
// YOLOX (Apache-2.0) models exported to ONNX take a square BGR image, values 0-255 (no
// normalization), resized so the longer side fits and padded with grey (114) on the right and bottom
// ("letterbox"). They output one row per anchor: box centre and size relative to the anchor's grid
// cell and stride, an objectness score and one score per class (sigmoids already applied).

#include "core/Image.h"

#include <span>
#include <string_view>
#include <vector>

namespace ff {

struct Detection {
    float x = 0.0f; ///< Left, top, width and height in pixels of the analysed frame.
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    int classId = 0;
    float score = 0.0f;
};

/// Name of a COCO class (the 80 classes YOLOX models are trained on), or "unknown".
[[nodiscard]] std::string_view cocoClassName(int classId) noexcept;
inline constexpr int kCocoClasses = 80;

/// Intersection over union of two boxes.
[[nodiscard]] float intersectionOverUnion(const Detection& a, const Detection& b) noexcept;

/// Greedy non-maximum suppression per class: keeps the best-scoring box and drops boxes of the same class
/// that overlap it by more than `iouThreshold`. Returns detections sorted by score, best first.
[[nodiscard]] std::vector<Detection> nonMaximumSuppression(std::vector<Detection> detections, float iouThreshold);

/// Scale from frame pixels to model input pixels for a letterbox of `inputSize`.
[[nodiscard]] float letterboxScale(Size frame, int inputSize) noexcept;

/// CPU reference: NV12 frame -> planar BGR float tensor [3, inputSize, inputSize], bilinear resampling,
/// grey padding (114). Matches the GPU kernel.
[[nodiscard]] std::vector<float> letterboxToPlanarBgr(const ImageNv12& frame, int inputSize);

/// CPU reference: decodes a raw YOLOX output [anchors, 5 + classes] (strides 8, 16, 32) into
/// detections in frame pixels, keeping those whose objectness x class score exceeds `scoreThreshold`.
[[nodiscard]] std::vector<Detection> decodeYolox(std::span<const float> output, int inputSize, int classes,
                                                 float scale, float scoreThreshold);

/// Number of anchors of a YOLOX model with this input size (strides 8, 16 and 32).
[[nodiscard]] int yoloxAnchorCount(int inputSize) noexcept;

} // namespace ff
