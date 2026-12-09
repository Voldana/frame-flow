#pragma once

// Motion detection shared by the CPU reference and the GPU implementation.
//
// The frame's luma is averaged over cells (4x4 pixels by default). Each cell keeps a running
// background model, a mean and a variance updated with an exponential moving average. A cell is
// foreground when it differs from its mean by more than `threshold` standard deviations (and by at
// least `minDifference` levels). Foreground cells leave their model untouched; a cell that stays
// foreground for longer than `absorbAfterFrames` is taken into the background (a stopped object, or a
// "ghost" where an object stood during warm-up). The foreground mask is cleaned with a 3x3
// morphological opening (erosion, then dilation), which removes specks smaller than 3x3 cells, and
// its 8-connected components become bounding boxes.
//
// Only luma is used: an object with the same brightness as the background is invisible to it,
// whatever its colour.

#include "core/Image.h"
#include "core/PixelMath.h"

#include <cmath>
#include <vector>

namespace ff {

struct MotionParams {
    int cell = 4;                ///< Cell size in pixels.
    float learningRate = 0.03f;  ///< How fast the background adapts (background cells).
    int absorbAfterFrames = 150; ///< Foreground this long (5 s at 30 fps) becomes background.
    float threshold = 3.0f;      ///< Standard deviations from the mean that count as motion.
    float minDifference = 12.0f; ///< ...and at least this many luma levels.
    float initialVariance = 64.0f;
    float minVariance = 9.0f; ///< Floor, so a perfectly still background does not flag every tiny change.
    int warmupFrames = 15;    ///< Frames used only to learn the background.
    int minAreaCells = 6;     ///< Smaller components are ignored.
    int maxBoxes = 64;
};

/// A moving region, in pixels of the analysed frame.
struct MotionBox {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    int areaCells = 0; ///< Foreground cells in the component (not the box area).

    friend bool operator==(const MotionBox&, const MotionBox&) = default;
};

/// Updates one cell's background model with the cell's mean luma and returns whether it is
/// foreground. During warm-up the model learns but nothing is reported as foreground.
///
/// Foreground cells do not touch their model at all. Two simpler alternatives fail:
/// - updating the variance with the object's large difference inflates it until a moving object no
///   longer counts as motion;
/// - slowly nudging the mean towards the object leaves a trail: once the object moves on, the bare
///   background no longer matches the drifted mean and looks like motion.
/// Instead, a cell that has been foreground for longer than absorbAfterFrames is reset to what it sees.
FF_HD inline bool updateBackground(float value, float& mean, float& variance, int& foregroundFrames,
                                   const MotionParams& p, bool warmup) {
    const float difference = value - mean;
    const bool foreground = !warmup && fabsf(difference) > fmaxf(p.threshold * sqrtf(variance), p.minDifference);
    if (!foreground) {
        foregroundFrames = 0;
        mean = mean + p.learningRate * difference;
        variance = fmaxf(variance + p.learningRate * (difference * difference - variance), p.minVariance);
        return false;
    }
    if (++foregroundFrames > p.absorbAfterFrames) {
        foregroundFrames = 0;
        mean = value;
        variance = p.initialVariance;
        return false;
    }
    return true;
}

/// Boxes sorted top to bottom, then left to right: the GPU finds components in no particular order.
void sortBoxes(std::vector<MotionBox>& boxes);

/// CPU reference implementation, used to test the GPU one.
class MotionDetectorCpu {
public:
    MotionDetectorCpu(Size frame, const MotionParams& params);

    /// Feeds the next frame and returns its moving regions.
    std::vector<MotionBox> detect(const ImageNv12& frame);

    [[nodiscard]] Size grid() const noexcept { return grid_; }
    /// Foreground mask of the last frame after the opening, one byte (0 or 1) per cell.
    [[nodiscard]] const std::vector<std::uint8_t>& mask() const noexcept { return mask_; }

private:
    MotionParams params_;
    Size frame_;
    Size grid_;
    long long frames_ = 0;
    std::vector<float> mean_;
    std::vector<float> variance_;
    std::vector<int> foregroundFrames_;
    std::vector<std::uint8_t> mask_;
};

} // namespace ff
